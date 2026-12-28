"""Tests for a model's prediction pass on a GPU: the stem and head kernels, the
window of the last block, and what it falls back to."""

import copy
import os
import subprocess
import sys

import pytest
import torch

from cherimoya import CheriBlock
from cherimoya import Cherimoya
from cherimoya import cheri


pytestmark = [pytest.mark.cuda, pytest.mark.triton]

if torch.cuda.is_available():
	_block_kernels = pytest.importorskip("cherimoya._block_kernels")

DTYPES = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}


def _model(n_filters=64, **kwargs):
	kwargs = {"n_layers": 3, "signal_groups": [2], **kwargs}
	model = Cherimoya(n_filters=n_filters, compile=False, verbose=False,
		random_state=0, **kwargs)
	return model.cuda().eval()


def _sequences(n, length, seed=0):
	g = torch.Generator().manual_seed(seed)
	idxs = torch.randint(0, 4, (n, length), generator=g)
	return torch.nn.functional.one_hot(idxs, 4).float().transpose(1, 2)


def _predict(model, X, X_ctl=None, dtype=None):
	with torch.no_grad(), torch.autocast("cuda", dtype,
		enabled=dtype is not None):
		return model(X, X_ctl)


def _error(y, expected):
	expected = expected.detach().double().cpu()
	return ((y.detach().double().cpu() - expected).norm()
		/ expected.norm()).item()


def _cpu(block, X):
	block = copy.deepcopy(block).cpu()
	with torch.no_grad():
		return block(X.cpu())


def _module_path(model):
	"""A copy of the model whose stem has a hook, so it runs as modules."""

	model = copy.deepcopy(model)
	model.iconv.register_forward_hook(lambda *args: None)
	return model


@pytest.mark.parametrize("dtype", ["fp32", "bf16", "fp16"])
@pytest.mark.parametrize("n_filters, kwargs, length", [
	(64, {}, 2114),
	(64, {"n_control_tracks": 2}, 1501),
	(128, {"signal_groups": [1, 2, 1]}, 1500),
	(40, {"signal_groups": [1]}, 400),
	(256, {}, 700),
])
def test_predictions_match_the_module_path(n_filters, kwargs, length, dtype):
	model = _model(n_filters, **kwargs)
	n_ctl = kwargs.get("n_control_tracks", 0)
	X = _sequences(3, length).cuda()
	X_ctl = torch.rand(3, n_ctl, length, device="cuda") if n_ctl else None

	with torch.no_grad():
		assert model._can_use_products(X, X_ctl)
		assert not _module_path(model)._can_use_products(X, X_ctl)

	y = _predict(model, X, X_ctl, DTYPES[dtype])
	expected = _predict(_module_path(model), X, X_ctl, DTYPES[dtype])
	tolerance = {"fp32": 1e-3, "fp16": 3e-3, "bf16": 2e-2}[dtype]
	for a, b in zip(y, expected):
		assert a.shape == b.shape
		assert a.dtype == b.dtype
	assert _error(y[0], expected[0]) < tolerance
	assert (y[1] - expected[1]).abs().max().item() < tolerance


@pytest.mark.parametrize("n_filters", [16, 64, 100, 256])
@pytest.mark.parametrize("one_hot", [True, False])
def test_stem_has_the_precision_of_float32(n_filters, one_hot):
	X = _sequences(3, 333).cuda()
	if not one_hot:
		X = torch.randn_like(X)
	conv = torch.nn.Conv1d(4, n_filters, 21, padding=10).cuda()
	y = _block_kernels.stem(X, conv.weight.detach(), conv.bias.detach())
	expected = torch.nn.functional.gelu(conv.cpu().double()(X.cpu().double()),
		approximate="tanh").transpose(1, 2)
	assert _error(y, expected) < 2e-6


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("start, end", [(0, 500), (70, 410), (3, 10)])
def test_window_is_the_rows_of_the_whole_output(start, end, dtype):
	block = CheriBlock(64, 8).cuda().eval()
	X = torch.randn(3, 500, 64, device="cuda", dtype=dtype)
	with torch.no_grad():
		window = block._forward_inference(X, start, end)
		assert torch.equal(window, block(X)[:, start:end])


def test_h200_settings_do_not_change_the_output(monkeypatch):
	block = CheriBlock(64, 8).cuda().eval()
	X = torch.randn(3, 500, 64, device="cuda")
	with torch.no_grad():
		y = block(X)
		monkeypatch.setattr(cheri, "_is_h200", lambda index: False)
		assert _error(block(X), y) < 1e-3


def test_input_is_not_modified_and_repeats_give_the_same_bits():
	model = _model()
	X = _sequences(4, 900).cuda()
	X0 = X.clone()
	first, second = _predict(model, X), _predict(model, X)
	assert torch.equal(X, X0)
	assert all(torch.equal(a, b) for a, b in zip(first, second))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("length", [1, 1000, 1023, 1024, 1100, 8168])
def test_mean_positions(length, dtype):
	x = torch.randn(4, length + 20, 32, device="cuda", dtype=dtype)[:, 10:-10]
	y = _block_kernels.mean_positions(x)
	assert y.dtype == torch.float32
	assert _error(y, x.double().mean(dim=1)) < 1e-6


def test_mean_positions_takes_little_memory():
	x = torch.randn(8, 8168, 128, device="cuda", dtype=torch.bfloat16)
	before = torch.cuda.memory_allocated()
	torch.cuda.reset_peak_memory_stats()
	_block_kernels.mean_positions(x)
	assert torch.cuda.max_memory_allocated() - before < x.nbytes / 8


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cached_weights_give_the_bits_of_cast_ones(dtype):
	block = CheriBlock(64, 8).cuda().eval()
	X = torch.randn(3, 500, 64, device="cuda", dtype=dtype)
	with torch.no_grad():
		assert block._cast_weights(X)[0] is block._w1_eval_bf16
		cached = block(X)
		assert torch.equal(cached, block.train()(X))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("n_filters", [64, 128, 200, 256])
def test_a_batch_of_one_matches_the_batch(n_filters, dtype):
	block = CheriBlock(n_filters, 8).cuda().eval()
	X = torch.randn(3, 500, n_filters, device="cuda", dtype=dtype)
	with torch.no_grad():
		assert _error(block(X[:1]), block(X)[:1]) < 1e-2


@pytest.mark.parametrize("n_filters", [64, 256])
def test_large_activations_stay_finite(n_filters):
	block = CheriBlock(n_filters, 1).cuda().eval()
	block.linear1.weight.data.mul_(1e4)
	block.train().eval()
	X = torch.randn(2, 300, n_filters, device="cuda")
	with torch.no_grad():
		y = block(X)
	expected = _cpu(block, X)
	assert torch.isfinite(y).all()
	assert _error(y, expected) < 2e-2


@pytest.mark.parametrize("name", ["iconv", "igelu", "fconv", "blocks.2"])
def test_hooks_are_called(name):
	model = _model()
	calls = []
	model.get_submodule(name).register_forward_hook(
		lambda *args: calls.append(name))
	_predict(model, _sequences(2, 400).cuda())
	assert calls == [name]


def test_replaced_gelu_and_long_heads_run_as_modules():
	X = _sequences(2, 400).cuda()
	model = _model()
	model.igelu = torch.nn.ReLU()
	many = _model(signal_groups=[1] * 20)
	with torch.no_grad():
		assert not model._can_use_products(X, None)
		assert not many._can_use_products(X, None)


@pytest.mark.parametrize("training, grad", [(False, False), (True, False),
	(True, True)])
@pytest.mark.parametrize("difference", [-300, -1, 1, 50])
def test_control_tracks_of_another_length_raise(difference, training, grad):
	model = _model(n_control_tracks=2).train(training)
	X = _sequences(2, 1500).cuda()
	X_ctl = torch.rand(2, 2, 1500 + difference, device="cuda")
	with torch.set_grad_enabled(grad):
		with pytest.raises(RuntimeError, match="Sizes of tensors must match"):
			model(X, X_ctl)


def test_gradients_in_evaluation_mode_use_the_module_path():
	model = _model()
	X = _sequences(2, 400).cuda()
	assert not model._can_use_products(X, None)
	model(X)[0].sum().backward()
	assert model.iconv.weight.grad is not None


def test_peak_memory():
	model = _model(128)
	X = _sequences(64, 2114).cuda()
	_predict(model, X)
	torch.cuda.synchronize()
	torch.cuda.reset_peak_memory_stats()
	before = torch.cuda.memory_allocated()
	_predict(model, X)
	activations = 64 * 2114 * 128 * 4
	assert torch.cuda.max_memory_allocated() - before < 3.2 * activations


COMPILED_MODEL = """
import torch
from cherimoya import Cherimoya

X = torch.zeros(24, 4, 2114, device="cuda")
X[:, 0] = 1

def build(**kwargs):
	return Cherimoya(n_filters=64, n_layers=2, signal_groups=[2],
		verbose=False, **kwargs).cuda().eval()

with torch.no_grad():
	graphs = torch._dynamo.explain(build(compile=False)._forward_impl)(X)
	assert graphs.graph_count == 1, (graphs.graph_count, graphs.break_reasons)

	model = build(compile_mode="default")
	model(X), model(X[:16])
	with torch.compiler.set_stance("fail_on_recompile"):
		for n in (8, 5, 20, 24):
			assert model(X[:n])[0].shape[0] == n
print("ok")
"""


def test_batch_sizes_share_a_compiled_graph():
	env = {k: v for k, v in os.environ.items()
		if k not in ("TORCH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE")}
	result = subprocess.run([sys.executable, "-c", COMPILED_MODEL], env=env,
		capture_output=True, text=True)
	assert result.stdout.strip().endswith("ok"), result.stderr[-2000:]
	assert "assuming every input is mutated" not in result.stderr


COMPILED_LENGTHS = """
import torch
from cherimoya import Cherimoya

def build(n_filters, **kwargs):
	return Cherimoya(n_filters=n_filters, n_layers=2, expansion=1,
		signal_groups=[1], trimming=100, verbose=False, random_state=0,
		**kwargs).cuda().eval()

for n_filters in 64, 40, 17:
	compiled = build(n_filters, compile_mode="default")
	eager = build(n_filters, compile=False)
	for n, length in (8, 900), (8, 500), (1, 500), (3, 500), (1, 700), (2, 900):
		idxs = torch.randint(0, 4, (n, length), device="cuda")
		X = torch.nn.functional.one_hot(idxs, 4).float().transpose(1, 2)
		with torch.no_grad():
			y, expected = compiled(X)[0], eager(X)[0]
		assert y.shape == expected.shape
		assert (y - expected).norm() / expected.norm() < 2e-3
print("ok")
"""


def test_compiled_predictions_at_several_lengths():
	"""The second length makes the compiler treat the length as symbolic."""

	env = {k: v for k, v in os.environ.items()
		if k not in ("TORCH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE")}
	result = subprocess.run([sys.executable, "-c", COMPILED_LENGTHS], env=env,
		capture_output=True, text=True)
	assert result.stdout.strip().endswith("ok"), result.stderr[-2000:]
