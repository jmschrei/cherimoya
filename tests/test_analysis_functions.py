"""Tests of what `deep_lift_shap`, `pisa`, `saturation_mutagenesis` and
`variant_effect` share: the models, devices and contexts they can be called
with."""

import subprocess
import sys
import threading
import types

import numpy
import pandas
import pytest
import torch

from cherimoya import Cherimoya
from cherimoya import ControlWrapper
from cherimoya import LogCountWrapper
from cherimoya._saturation_mutagenesis_engine import _without_tf32
from cherimoya.deep_lift_shap import deep_lift_shap
from cherimoya.pisa import pisa
from cherimoya.saturation_mutagenesis import saturation_mutagenesis
from cherimoya.variant_effect import variant_effect

from . import deep_lift_shap_engine_helpers as tiny


KWARGS = dict(n_shuffles=2, random_state=0, warning_threshold=None)
ATTRIBUTIONS = {"deep_lift_shap": deep_lift_shap, "pisa": pisa}


@pytest.fixture(scope="module")
def model():
	return tiny.tiny_model("A")


@pytest.fixture(scope="module")
def X():
	return tiny.sequences("A")[:5]


@pytest.fixture
def engines(monkeypatch):
	"""The engines built, with any job long enough for the fast path."""

	built = []
	for name in ATTRIBUTIONS:
		module = sys.modules["cherimoya." + name]

		def counting(*args, _engine=module.Engine, **kwargs):
			built.append(_engine(*args, **kwargs))
			return built[-1]

		monkeypatch.setattr(module, "_FAST_MIN_SECONDS", 0.0)
		monkeypatch.setattr(module, "Engine", counting)
	return built


def _variants(chrom="1"):
	return pandas.DataFrame({"CHROM": [chrom], "POS": [401], "REF": ["A"],
		"ALT": ["C"]})


def _genome(name="1"):
	X = torch.zeros(4, 800, dtype=torch.int8)
	X[0] = 1
	return {name: X}


def test_every_module_imports_without_triton():
	"""Triton is only installed on Linux."""

	code = ("import sys; sys.modules['triton'] = None; "
		"import cherimoya.deep_lift_shap, cherimoya.pisa, "
		"cherimoya.saturation_mutagenesis, cherimoya.variant_effect, "
		"cherimoya.training, cherimoya.performance")
	subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("wrap", [ControlWrapper,
	lambda model: LogCountWrapper(ControlWrapper(model))])
@pytest.mark.parametrize("function", [deep_lift_shap, pisa,
	saturation_mutagenesis, lambda model, X: variant_effect(model, _variants(),
		_genome(), in_window=256)])
def test_a_wrapped_model_is_refused_by_name(model, X, wrap, function):
	with pytest.raises(TypeError, match="without a wrapper"):
		function(wrap(model), X)


@pytest.mark.parametrize("name", ATTRIBUTIONS)
@pytest.mark.parametrize("fast", [True, False])
def test_attributions_in_inference_mode(model, X, engines, name, fast):
	function = ATTRIBUTIONS[name]
	expected = function(model, X, device="cpu", fast=fast, **KWARGS)
	with torch.inference_mode():
		ours = function(model, X.clone(), device="cpu", fast=fast, **KWARGS)
	assert torch.equal(ours, expected)
	assert len(engines) == 2 * fast


@pytest.mark.parametrize("name", ATTRIBUTIONS)
def test_a_model_and_references_made_in_inference_mode(model, X, name):
	function = ATTRIBUTIONS[name]
	references = X[:, None].roll(7, dims=-1).to(torch.int8)
	expected = function(model, X, references=references, device="cpu", **KWARGS)
	with torch.inference_mode():
		made_inside = tiny.tiny_model("A")
		ours = function(made_inside, X, references=references.clone(),
			device="cpu", **KWARGS)
	assert torch.equal(ours, expected)
	assert torch.equal(function(made_inside, X, references=references,
		device="cpu", **KWARGS), expected)


@pytest.mark.cuda
@pytest.mark.parametrize("function", [saturation_mutagenesis,
	lambda model, X, **kwargs: variant_effect(model, _variants(), _genome(),
		in_window=256, **kwargs)])
def test_a_model_moved_in_inference_mode_can_still_be_trained(X, function):
	model = tiny.tiny_model("A")
	with torch.inference_mode():
		function(model, X[:1], device="cuda")
	model(X.float())[1].sum().backward()
	assert model.linear.weight.grad is not None


@pytest.mark.parametrize("name", ATTRIBUTIONS)
def test_a_model_with_a_hook_takes_the_default_path(X, engines, name):
	model, calls = tiny.tiny_model("A"), []
	model.blocks[0].register_forward_hook(lambda *args: calls.append(1))
	ATTRIBUTIONS[name](model, X, device="cpu", **KWARGS)
	assert engines == [] and len(calls) > 0


@pytest.mark.parametrize("name", ATTRIBUTIONS)
def test_autocast_takes_the_default_path(model, X, engines, name):
	function = ATTRIBUTIONS[name]
	with torch.autocast("cpu", torch.bfloat16):
		ours, theirs = (function(model, X, device="cpu", fast=fast, **KWARGS)
			for fast in (True, False))
	assert engines == []
	assert torch.equal(ours, theirs)


@pytest.mark.triton
@pytest.mark.parametrize("name", ATTRIBUTIONS)
def test_a_compiled_model_under_autocast(X, monkeypatch, name):
	monkeypatch.setenv("TORCHDYNAMO_DISABLE", "0")
	ys = []
	with torch._dynamo.config.patch(disable=False):
		for compile in (False, True):
			torch._dynamo.reset()
			model = Cherimoya(n_filters=32, n_layers=2, compile=compile,
				compile_mode="default", random_state=0)
			torch.nn.init.ones_(model.fconv.weight)
			torch.nn.init.ones_(model.linear.weight)
			with torch.autocast("cuda", torch.bfloat16):
				ys.append(ATTRIBUTIONS[name](model, X, device="cuda", **KWARGS))
	torch._dynamo.reset()
	assert float((ys[0] - ys[1]).norm() / ys[0].norm()) <= 0.05


@pytest.mark.cuda
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
@pytest.mark.parametrize("name", ATTRIBUTIONS)
@pytest.mark.parametrize("fast", [True, False])
def test_attributions_on_a_gpu_that_is_not_the_current_one(X, engines, name,
	fast):
	theirs, ours = (ATTRIBUTIONS[name](tiny.tiny_model("A"), X, device=device,
		fast=fast, **KWARGS) for device in ("cuda:0", "cuda:1"))
	assert torch.cuda.current_device() == 0
	assert len(engines) == 2 * fast
	assert float((ours - theirs).norm() / theirs.norm()) <= 1e-4


def test_numpy_integers_index_groups_and_channels(model, X):
	zero = numpy.int64(0)
	assert torch.equal(
		deep_lift_shap(model, X, group=zero, device="cpu", **KWARGS),
		deep_lift_shap(model, X, device="cpu", **KWARGS))
	assert torch.equal(pisa(model, X, channel=zero, device="cpu", **KWARGS),
		pisa(model, X, device="cpu", **KWARGS))
	with pytest.raises(ValueError, match="group must be an int"):
		deep_lift_shap(model, X, group=True, device="cpu", **KWARGS)


def test_variant_effect_refuses_a_window_without_an_output(model):
	short = 2 * model.trimming
	with pytest.raises(ValueError, match="longer than {}".format(short)):
		variant_effect(model, _variants(), _genome(), in_window=short,
			device="cpu")


def test_variant_effect_takes_integer_chromosome_names(model):
	effects = [variant_effect(model, _variants(chrom), _genome(name),
		in_window=256, device="cpu")[0] for chrom, name in
		(("1", "1"), (1, 1), ("1", 1))]
	effects.append(variant_effect(model, _variants(),
		types.MappingProxyType(_genome(1)), in_window=256, device="cpu")[0])
	assert len(effects[0]) == 1
	assert all(torch.equal(effects[0], effect) for effect in effects[1:])


def test_overlapping_threads_restore_the_tf32_flags():
	"""The first thread leaves while the second is still inside."""

	matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
	before = matmul.allow_tf32, cudnn.allow_tf32
	first_in, second_in, first_out = (threading.Event() for _ in range(3))
	seen = []

	def first():
		with _without_tf32():
			first_in.set()
			second_in.wait(10)
		first_out.set()

	def second():
		first_in.wait(10)
		with _without_tf32():
			second_in.set()
			first_out.wait(10)
			seen.append((matmul.allow_tf32, cudnn.allow_tf32))

	matmul.allow_tf32 = cudnn.allow_tf32 = True
	try:
		threads = [threading.Thread(target=f) for f in (first, second)]
		for thread in threads:
			thread.start()
		for thread in threads:
			thread.join()
		assert seen == [(False, False)]
		assert matmul.allow_tf32 and cudnn.allow_tf32
	finally:
		matmul.allow_tf32, cudnn.allow_tf32 = before
