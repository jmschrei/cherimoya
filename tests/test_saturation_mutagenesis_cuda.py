"""Tests of the fast saturation mutagenesis path on a GPU: its Triton kernels
against the same engine in float64 on the CPU, and what `dtype` changes.

Errors are of the change in a prediction that each edit makes, as the L2 norm
of the difference over that of the change.
"""

import warnings

import pytest
import torch

from cherimoya import Cherimoya
from cherimoya import _saturation_mutagenesis_engine as engine
from cherimoya import saturation_mutagenesis as module
from cherimoya.saturation_mutagenesis import saturation_mutagenesis

from . import deep_lift_shap_engine_helpers as tiny


pytestmark = [pytest.mark.cuda, pytest.mark.triton]

ERROR_MAX = 3e-3


@pytest.fixture(autouse=True)
def whichever_is_faster(monkeypatch):
	"""The fast path is used where it applies, whatever the paths' speed."""

	monkeypatch.setattr(module, "_FAST_MIN_SECONDS", 0)
	monkeypatch.setattr(module, "_FAST_MAX_RELATIVE_TIME", float("inf"))


def _model(n_filters, n_layers=3, expansion=2, signal_groups=None,
	n_control_tracks=0):
	model = Cherimoya(n_filters=n_filters, n_layers=n_layers,
		expansion=expansion, signal_groups=signal_groups,
		n_control_tracks=n_control_tracks, compile=False, random_state=0)
	return tiny.redraw_weights(model, 0)


def _effects(built, X, first, last, exact):
	"""The changes in the predictions for all edits of [first, last)."""

	with torch.no_grad(), engine._without_tf32():
		reference = engine._Reference(built.weights, X.to(built.device), True,
			built.kernels)
		positions = torch.arange(first, last, device=built.device
			).repeat_interleave(3)
		characters = (reference.base[positions] + torch.arange(1, 4,
			device=built.device).repeat(last - first)) % 4
		run = built._effects_triton if built.kernels else engine._effects_torch
		profiles, logcounts, scores = run(reference, positions, characters,
			first, last, exact=exact)
	return [y.double().cpu() for y in (profiles - reference.profile,
		logcounts - reference.logcounts, scores)]


def _check(model, X, first, last, exact, settings=None):
	built = engine.Engine(model, device="cuda")
	assert built.kernels
	if settings is not None:
		built.mlp_settings = [settings]

	ours = _effects(built, X, first, last, exact)
	theirs = _effects(engine.Engine(model.double()), X, first, last, exact)
	for a, b in zip(ours, theirs):
		assert float((a - b).norm() / b.norm()) <= ERROR_MAX


@pytest.mark.parametrize("n_filters, expansion", [(8, 2), (16, 1), (48, 2),
	(64, 2), (128, 2), (256, 2)])
@pytest.mark.parametrize("exact", [False, True])
def test_the_kernels_match_float64(n_filters, expansion, exact):
	X = tiny.random_onehot(1, 700, 0)[0]
	for first in 0, 340, 690:
		_check(_model(n_filters, expansion=expansion), X, first, first + 10,
			exact)


@pytest.mark.parametrize("n_layers", [1, 2, 9, 10])
def test_the_number_of_blocks(n_layers):
	"""Ten blocks have more coefficients than the kernels' smallest tile."""

	X = tiny.random_onehot(1, 2400, 0)[0]
	_check(_model(16, n_layers=n_layers), X, 1200, 1210, False)


def _need(gigabytes):
	torch.cuda.empty_cache()
	if torch.cuda.mem_get_info()[0] < gigabytes * 1e9:
		pytest.skip("needs {} GB of free GPU memory".format(gigabytes))


def test_activations_of_more_than_32_bits_of_values():
	"""The last edits of a batch are predicted as they are without the rest."""

	_need(40)
	L, first, last = 2**16, 2**15, 2**15 + engine.CUDA_POSITIONS
	model, X = _model(128, n_layers=14), tiny.random_onehot(1, L, 0)[0]
	built = engine.Engine(model, profile=False, device="cuda")
	with torch.no_grad():
		reference = engine._Reference(built.weights, X.cuda(), False, True)
		positions = torch.arange(first, last, device="cuda"
			).repeat_interleave(3)
		characters = (reference.base[positions] + torch.arange(1, 4,
			device="cuda").repeat(last - first)) % 4
		# The last block reads one dilation, 2**13, past each end of its window.
		low, high = reference.windows(first, last, False)[-1]
		assert len(positions) * (high - low + 2 * 2**13) * 128 > 2**31

		run = lambda some: built._effects_triton(reference, positions[some],
			characters[some], first, last, profile=False)[1:]
		every, few = run(slice(None)), run(slice(-30, None))

	effects = few[0] - reference.logcounts
	assert float(effects.abs().min()) > 0
	assert float((every[0][-30:] - few[0]).norm() / effects.norm()) <= 1e-4
	assert torch.allclose(every[1][-30:], few[1], rtol=1e-4, atol=0)


def test_fields_of_more_than_32_bits_of_values():
	"""Field 16 begins 2**31 values into the fields."""

	_need(12)
	L, C, J = 2**20, 128, 17
	fields = torch.zeros(J, L, C, dtype=torch.float16, device="cuda")
	fields[-1, :2] = torch.arange(2 * C, device="cuda").view(2, C)
	c = torch.zeros(1, 32, device="cuda")
	c[0, J - 1] = 1
	y = torch.empty(1, 2, C, dtype=torch.float16, device="cuda")
	engine._fields_kernel[(1, 1)](c, fields, y, J, 1, 0, 2*C, L, 2, 0, 1.0,
		C=C, STRIDE=32, BLOCK_J=32, BLOCK_V=32, BLOCK_X=256, num_warps=4)
	assert torch.equal(y[0], fields[-1, :2])


@pytest.mark.parametrize("settings", engine.MLP_SETTINGS)
def test_every_tile_size(settings):
	X = tiny.random_onehot(1, 700, 0)[0]
	_check(_model(64), X, 340, 350, False, settings=settings)


def test_a_tile_that_does_not_fit_is_replaced(monkeypatch):
	model, X = _model(64), tiny.random_onehot(1, 700, 0)[0]
	built, tried = engine.Engine(model, device="cuda"), []

	class Kernel:
		def __getitem__(self, grid):
			def launch(*args, **kwargs):
				tried.append((kwargs["BLOCK_M"], kwargs["BLOCK_H"]))
				if tried[-1] == engine.MLP_SETTINGS[0]:
					raise engine.OutOfResources("shared memory", 2, 1)
				return kernel[grid](*args, **kwargs)
			return launch

	kernel = engine._mlp_kernel
	monkeypatch.setattr(engine, "_mlp_kernel", Kernel())
	_effects(built, X, 340, 350, False)
	assert tried[:2] == list(engine.MLP_SETTINGS[:2])
	assert tried.count(engine.MLP_SETTINGS[0]) == 1


def test_several_groups():
	X = tiny.random_onehot(1, 700, 0)[0]
	_check(_model(32, signal_groups=[1, 2]), X, 340, 350, False)


@pytest.mark.parametrize("output, group", [("logcounts", None),
	("logcounts", 1), ("profile", 1), ("negative_entropy", None)])
def test_control_tracks_and_groups(output, group):
	model = _model(32, signal_groups=[1, 2], n_control_tracks=1)
	X = tiny.random_onehot(1, 700, 0)
	assert engine.Engine(model, device="cuda").kernels
	kwargs = {"output": output, "group": group, "start": 340, "end": 360}
	with warnings.catch_warnings():
		warnings.simplefilter("error", RuntimeWarning)
		ours = saturation_mutagenesis(model, X, device="cuda", **kwargs)

	theirs = saturation_mutagenesis(model, X, device="cpu", fast=False,
		**kwargs)
	assert float((ours - theirs).norm() / theirs.norm()) <= 5e-3


def test_autocast_does_not_change_the_fast_path():
	model, X = _model(32), tiny.random_onehot(1, 700, 0)
	kwargs = {"start": 340, "end": 360, "device": "cuda"}
	with warnings.catch_warnings():
		warnings.simplefilter("error", RuntimeWarning)
		with torch.autocast("cuda", torch.bfloat16):
			ours = saturation_mutagenesis(model, X, **kwargs)
		assert torch.equal(ours, saturation_mutagenesis(model, X, **kwargs))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
@pytest.mark.parametrize("fast", [False, True])
def test_a_gpu_that_is_not_the_current_one(fast):
	model, X = _model(32), tiny.random_onehot(1, 700, 0)
	kwargs = {"start": 340, "end": 360, "fast": fast}
	theirs = saturation_mutagenesis(model, X, device="cuda:0", **kwargs)
	with warnings.catch_warnings():
		warnings.simplefilter("error", RuntimeWarning)
		ours = saturation_mutagenesis(model, X, device="cuda:1", **kwargs)

	assert torch.cuda.current_device() == 0
	assert float((ours - theirs).norm() / theirs.norm()) <= 1e-5


def test_a_hidden_width_the_kernels_do_not_take_runs_in_pytorch():
	built = engine.Engine(tiny.tiny_model("B"), device="cuda")
	assert not built.kernels
	X = tiny.sequences("B")[0]
	ours = _effects(built, X, 90, 100, False)
	theirs = _effects(engine.Engine(tiny.tiny_model("B")), X, 90, 100, False)
	for a, b in zip(ours, theirs):
		assert float((a - b).norm() / b.norm()) <= ERROR_MAX


@pytest.mark.parametrize("output", ["logcounts", "profile",
	"negative_entropy"])
def test_the_dtype_does_not_change_the_fast_path(output):
	model, X = _model(128, n_layers=4), tiny.random_onehot(2, 700, 0)
	kwargs = {"output": output, "start": 300, "end": 340, "device": "cuda"}
	with warnings.catch_warnings():
		warnings.simplefilter("error", RuntimeWarning)
		ours = [saturation_mutagenesis(model, X, dtype=dtype, **kwargs)
			for dtype in (None, "float32", torch.float16, "bfloat16")]

	assert all(torch.equal(ours[0], y) for y in ours[1:])
	kwargs["device"] = "cpu"
	theirs = saturation_mutagenesis(model, X, fast=False, **kwargs)
	assert float((ours[0] - theirs).norm() / theirs.norm()) <= 5e-3
