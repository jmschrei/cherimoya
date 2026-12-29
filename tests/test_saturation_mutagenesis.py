"""Tests of `cherimoya.saturation_mutagenesis.saturation_mutagenesis`, which
runs tangermeme's function (the default path) or the engine in
`cherimoya._saturation_mutagenesis_engine` (the fast path), on the CPU, with
the tiny models of `deep_lift_shap_engine_helpers`.
"""

import warnings

import pytest
import torch
import tangermeme.saturation_mutagenesis

from cherimoya import ControlWrapper
from cherimoya import LogCountWrapper
from cherimoya import ProfileWrapper
from cherimoya import saturation_mutagenesis as module
from cherimoya._saturation_mutagenesis_engine import Engine
from cherimoya.saturation_mutagenesis import saturation_mutagenesis
from cherimoya.wrappers import NegativeEntropyWrapper

from . import deep_lift_shap_engine_helpers as tiny


WRAPPERS = {"logcounts": LogCountWrapper, "profile": ProfileWrapper,
	"negative_entropy": NegativeEntropyWrapper}
REL_L2_MAX = 5e-3


@pytest.fixture(scope="module")
def model():
	return tiny.tiny_model("A")


@pytest.fixture(scope="module")
def X():
	return tiny.sequences("A")[:2]


@pytest.fixture(autouse=True)
def whichever_is_faster(monkeypatch):
	"""The fast path is used where it applies, whatever the paths' speed."""

	monkeypatch.setattr(module, "_FAST_MIN_SECONDS", 0)
	monkeypatch.setattr(module, "_FAST_MAX_RELATIVE_TIME", float("inf"))


@pytest.fixture
def engines(monkeypatch):
	"""The engines that `saturation_mutagenesis` builds, in order."""

	built = []

	def counting(*args, **kwargs):
		built.append(Engine(*args, **kwargs))
		return built[-1]

	monkeypatch.setattr(module, "Engine", counting)
	return built


def _ours(model, X, **kwargs):
	kwargs = {"start": 100, "end": 130, "device": "cpu", **kwargs}
	with warnings.catch_warnings():
		warnings.simplefilter("error", RuntimeWarning)
		return saturation_mutagenesis(model, X, **kwargs)


def _stock(model, X, output="logcounts", group=0, **kwargs):
	kwargs = {"start": 100, "end": 130, "device": "cpu", **kwargs}
	wrapper = WRAPPERS[output](ControlWrapper(model), group=group)
	return tangermeme.saturation_mutagenesis.saturation_mutagenesis(wrapper, X,
		**kwargs)


def _relative(ours, theirs):
	assert ours.shape == theirs.shape and ours.dtype == theirs.dtype
	return float((ours - theirs).norm() / theirs.norm())


@pytest.mark.parametrize("raw_outputs", [False, True])
def test_fast_false_is_tangermemes_function(model, X, engines, raw_outputs):
	ours = _ours(model, X, fast=False, raw_outputs=raw_outputs)
	theirs = _stock(model, X, raw_outputs=raw_outputs)
	assert engines == []
	for a, b in zip(ours, theirs):
		assert torch.equal(a, b)


@pytest.mark.parametrize("output", list(WRAPPERS))
@pytest.mark.parametrize("hypothetical", [False, True])
def test_the_paths_agree(model, X, engines, output, hypothetical):
	kwargs = {"output": output, "hypothetical": hypothetical}
	ours = _ours(model, X, **kwargs)
	assert len(engines) == 1
	assert ours.shape == (2, 4, 30)
	assert _relative(ours, _stock(model, X, **kwargs)) <= REL_L2_MAX


@pytest.mark.parametrize("output, group", [("logcounts", 0), ("logcounts", 1),
	("logcounts", None), ("profile", 1), ("profile", None),
	("negative_entropy", 1)])
def test_groups_and_control_tracks(engines, output, group):
	"""Config B has an unstranded and a stranded group, and a control track."""

	model, X = tiny.tiny_model("B"), tiny.sequences("B")[:2]
	ours = _ours(model, X, output=output, group=group)
	assert len(engines) == 1
	assert _relative(ours, _stock(model, X, output=output, group=group)
		) <= REL_L2_MAX


def test_the_raw_outputs_agree():
	model, X = tiny.tiny_model("B"), tiny.sequences("B")[:2]
	ours = _ours(model, X, group=None, raw_outputs=True)
	theirs = _stock(model, X, group=None, raw_outputs=True)
	assert type(ours) is type(theirs)
	(y0, y_hat), (y0_, y_hat_) = ours, theirs
	assert y0.shape == (2, 2) and y_hat.shape == (2, 4, 30, 2)
	assert torch.allclose(y0, y0_, atol=1e-5)
	assert _relative(y_hat - y0[:, None, None], y_hat_ - y0_[:, None, None]
		) <= REL_L2_MAX

	same = X[:, :, 100:130] == 1
	assert torch.equal(y_hat[same], y0[torch.where(same)[0]])


@pytest.mark.parametrize("start, end", [(0, 5), (250, -1), (0, -1)])
def test_the_edited_span(model, X, engines, start, end):
	ours = _ours(model, X[:1], start=start, end=end)
	assert len(engines) == 1
	assert _relative(ours, _stock(model, X[:1], start=start, end=end)
		) <= REL_L2_MAX


@pytest.mark.parametrize("dtype", [torch.int8, torch.float32, torch.bool])
def test_the_dtype_of_X_does_not_matter(model, X, engines, dtype):
	assert torch.equal(_ours(model, X.to(dtype)), _ours(model, X))
	assert len(engines) == 2


def test_an_unknown_character_takes_the_default_path(model, X, engines):
	X = X.clone()
	X[1, :, 110] = 0
	assert torch.equal(_ours(model, X), _stock(model, X))
	assert engines == []


def test_a_hook_takes_the_default_path(X, engines):
	model, calls = tiny.tiny_model("A"), []
	model.blocks[0].register_forward_hook(lambda *args: calls.append(1))
	_ours(model, X)
	assert engines == [] and calls


def _off(change):
	"""An engine whose predictions are `change` of the first and of them."""

	class Off(Engine):
		def run(self, *args):
			first = None
			for characters, positions, profile, y in super().run(*args):
				first = y if first is None else first
				yield characters, positions, profile, change(first, y)

	return Off


@pytest.mark.parametrize("change, match", [
	(lambda y0, y: y + 1, "differed from the default path's"),
	(lambda y0, y: y0 + 0*y, "differed from the default path's"),
	(lambda y0, y: y0 + (y - y0) / 2, "effects of its edits differed")])
def test_wrong_predictions_take_the_default_path(model, X, monkeypatch, change,
	match):
	monkeypatch.setattr(module, "Engine", _off(change))
	with pytest.warns(RuntimeWarning, match=match):
		ours = saturation_mutagenesis(model, X, start=100, end=130,
			device="cpu")
	assert torch.equal(ours, _stock(model, X))


def test_a_wrong_prediction_for_the_unedited_sequence(model, X, monkeypatch):
	"""An error too small for the comparison with the default path."""

	monkeypatch.setattr(module, "Engine", _off(lambda y0, y: y + 0.01))
	with pytest.warns(RuntimeWarning, match="unedited sequence differed"):
		ours = saturation_mutagenesis(model, X, start=100, end=130,
			device="cpu")
	assert torch.equal(ours, _stock(model, X))


def test_a_short_job_does_not_try_the_fast_path(model, X, engines,
	monkeypatch):
	monkeypatch.setattr(module, "_FAST_MIN_SECONDS", float("inf"))
	assert torch.equal(_ours(model, X), _stock(model, X))
	assert engines == []


@pytest.mark.parametrize("slow", ["default", "fast"])
def test_the_slower_path_is_not_used(model, X, monkeypatch, slow):
	monkeypatch.setattr(module, "_FAST_MAX_RELATIVE_TIME", 1.0)
	original, calls = module._timed, []

	def timed(function, device):
		"""The default path is timed first, `_TRIAL_RUNS` times."""

		calls.append(function)
		default = len(calls) <= module._TRIAL_RUNS
		return original(function, device)[0], 100.0 if default == (
			slow == "default") else 0.001

	monkeypatch.setattr(module, "_timed", timed)
	ours, theirs = _ours(model, X), _stock(model, X)
	assert torch.equal(ours, theirs) == (slow == "fast")


def _model_with_effects_of(size, X):
	"""A model whose largest effect on the log-counts is `size`."""

	model = tiny.tiny_model("A")
	y0, y_hat = _stock(model, X, raw_outputs=True)
	with torch.no_grad():
		model.linear.weight *= size / float((y_hat - y0).abs().max())
	return model


def test_the_check_follows_the_size_of_the_effects(X, monkeypatch):
	model = _model_with_effects_of(0.005, X[:1])
	_ours(model, X[:1])

	monkeypatch.setattr(module, "Engine", _off(lambda y0, y: y0 + 0*y))
	with pytest.warns(RuntimeWarning, match="effects of its edits differed"):
		saturation_mutagenesis(model, X[:1], start=100, end=130, device="cpu")


def test_autocast_does_not_change_the_fast_path(model, X, engines):
	with torch.autocast("cpu", torch.bfloat16):
		ours = _ours(model, X)
	assert len(engines) == 1
	assert torch.equal(ours, _ours(model, X))


@pytest.mark.parametrize("dtype", [None, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("raw_outputs", [False, True])
@pytest.mark.parametrize("min_seconds", [0, float("inf")])
def test_both_paths_return_float32(model, X, engines, monkeypatch, dtype,
	raw_outputs, min_seconds):
	monkeypatch.setattr(module, "_FAST_MIN_SECONDS", min_seconds)
	ours = _ours(model, X.double(), dtype=dtype, raw_outputs=raw_outputs)
	assert len(engines) == (min_seconds == 0)
	for y in ours if raw_outputs else [ours]:
		assert y.dtype == torch.float32


@pytest.mark.parametrize("made_in", [False, True])
@pytest.mark.parametrize("run_in", [False, True])
def test_inference_mode_does_not_change_the_fast_path(model, X, engines,
	made_in, run_in):
	with torch.inference_mode(made_in):
		other = tiny.tiny_model("A")
	with torch.inference_mode(run_in):
		ours = _ours(other, X.clone())
	assert len(engines) == 1
	assert torch.equal(ours, _ours(model, X))


def test_a_model_that_does_not_respond_stays_on_the_fast_path(X, engines):
	model = tiny.tiny_model("A")
	torch.nn.init.zeros_(model.linear.weight)
	assert torch.equal(_ours(model, X), torch.zeros(2, 4, 30))
	assert len(engines) == 1


def test_predictions_that_are_not_finite_take_the_default_path(model, X,
	monkeypatch):
	class Overflowing(Engine):
		def run(self, *args):
			for characters, positions, profile, logcounts in super().run(*args):
				yield characters, positions, profile, logcounts * float("inf")

	monkeypatch.setattr(module, "Engine", Overflowing)
	with pytest.warns(RuntimeWarning, match="not finite"):
		ours = saturation_mutagenesis(model, X, start=100, end=130,
			device="cpu")
	assert torch.equal(ours, _stock(model, X))


def test_the_model_and_the_input_are_left_alone(X):
	model = tiny.tiny_model("A").train()
	state = {k: v.clone() for k, v in model.state_dict().items()}
	before = X.clone()
	_ours(model, X)
	assert model.training and torch.equal(X, before)
	assert all(torch.equal(v, state[k]) for k, v in model.state_dict().items())


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("kwargs, match", [({"output": "counts"}, "output"),
	({"group": 1}, "group"), ({"start": 50, "end": 50}, "start and end"),
	({"end": 257}, "start and end")])
def test_arguments_out_of_range_raise(model, X, fast, kwargs, match):
	with pytest.raises(ValueError, match=match):
		_ours(model, X, fast=fast, **kwargs)
