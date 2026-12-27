# test_block_kernels.py
# Contact: Jacob Schreiber <jacob.schreiber@gmail.com>

"""Tests of the training pass that runs a block as one function.

Its results are compared with the module path's through the error each has
against float64, because the two add up the same terms in different orders.
"""

import copy
import os
import subprocess
import sys

import pytest
import torch

from cherimoya import CheriBlock
from cherimoya import Cherimoya
from cherimoya import cheri
from cherimoya.cheri import CONV_NORM_EPS
from cherimoya.cheri import HAS_TRITON
from cherimoya.cheri import _cheri_conv

if HAS_TRITON:
	from cherimoya import _block_kernels


pytestmark = [
	pytest.mark.cuda,
	pytest.mark.triton,
	pytest.mark.skipif(not HAS_TRITON or not torch.cuda.is_available(),
		reason="needs CUDA and Triton"),
]

DTYPES = [torch.float32, torch.bfloat16, torch.float16]


def _error(x, y):
	return ((x.double() - y).norm() / y.norm()).item()


def _gradients(f, X, parameters, dy):
	X = X.detach().requires_grad_()
	y = f(X)
	return [y.detach()] + list(torch.autograd.grad(y, [X] + parameters, dy))


def _parameters(block):
	return [block.conv.conv_weight, block.linear1.weight, block.linear2.weight]


def _module_path(block, X, dtype):
	"""The block through its submodules, which evaluation mode uses."""

	block.eval()
	with torch.autocast("cuda", dtype if dtype != torch.float32
		else torch.bfloat16, enabled=dtype != torch.float32):
		y = block(X)
	block.train()
	return y


def _float64_path(block, X):
	y = _cheri_conv(X, block.conv.conv_weight, block.dilation)
	mean = y.mean(dim=(1, 2), keepdim=True)
	var = (y * y).mean(dim=(1, 2), keepdim=True) - mean * mean
	y = (y - mean) * (var + CONV_NORM_EPS).rsqrt()
	y = block.linear2(block.activation(block.linear1(y)))
	return X + y * block.residual_scale


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("C, L, dilation, expansion", [
	(16, 300, 2, 2),
	(40, 1000, 1, 2),
	(64, 2114, 256, 4),
	(128, 2114, 8, 2),
	(128, 65, 6, 1),
	(200, 500, 3, 2),
	(256, 2113, 64, 2),
])
def test_block_errors_match_the_module_path(C, L, dilation, expansion, dtype):
	torch.manual_seed(0)
	block = CheriBlock(C, dilation, expansion=expansion).cuda()
	with torch.no_grad():
		block.linear1.weight.mul_(4)
		block.linear2.weight.mul_(4)
	exact = copy.deepcopy(block).double()

	X = torch.randn(3, L, C, device="cuda", dtype=dtype)
	dy = torch.randn_like(X)
	assert block._can_use_training_path(X)

	reference = _gradients(lambda X: _float64_path(exact, X), X.double(),
		_parameters(exact), dy.double())
	modules = _gradients(lambda X: _module_path(block, X, dtype), X,
		_parameters(block), dy)
	fused = _gradients(block, X, _parameters(block), dy)

	for x, y, z in zip(fused, modules, reference):
		assert x.dtype == y.dtype
		assert _error(x, z) <= 1.5 * _error(y, z)


@pytest.mark.parametrize("C", [128, 256])
def test_block_window_matches_the_whole_block(C):
	"""Rows outside the window are left out, and their gradient is zero."""

	torch.manual_seed(0)
	block = CheriBlock(C, 4).cuda()
	X = torch.randn(3, 500, C, device="cuda")
	dy = torch.randn_like(X)
	dy[:, :70] = 0
	dy[:, 410:] = 0

	whole = _gradients(block, X, _parameters(block), dy)
	window = _gradients(lambda X: block._forward_training(X, 70, 410), X,
		_parameters(block), dy)

	torch.testing.assert_close(window[0][:, 70:410], whole[0][:, 70:410],
		rtol=1e-3, atol=1e-5)
	for x, y in zip(window[1:], whole[1:]):
		assert _error(x, y.double()) < 1e-3


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("O, start, end", [(2, 557, 1557), (1, 0, 2114),
	(5, 10, 2100)])
def test_head_errors_match_conv1d(O, start, end, dtype):
	torch.manual_seed(0)
	X = torch.randn(3, 2114, 64, device="cuda", dtype=dtype)
	w = torch.randn(O, 64, 75, device="cuda") * 0.05
	b = torch.randn(O, device="cuda")
	dy = torch.randn(3, O, end - start, device="cuda", dtype=dtype)

	def conv(X, w, b):
		y = torch.nn.functional.conv1d(X.transpose(1, 2), w.to(X.dtype),
			b.to(X.dtype), padding=37)
		return y[:, :, start:end]

	p = [w.requires_grad_(), b.requires_grad_()]
	q = [w.detach().double().requires_grad_(), b.detach().double().requires_grad_()]
	reference = _gradients(lambda X: conv(X, *q), X.double(), q, dy.double())
	fused = _gradients(lambda X: _block_kernels.HeadFunc.apply(X, *p, start,
		end), X, p, dy)

	# cuDNN computes some of these in IEEE float32 and some in TF32, by shape.
	bound = {torch.float32: 1e-3, torch.float16: 1e-3, torch.bfloat16: 6e-3}
	for x, y in zip(fused, reference):
		assert _error(x, y) < bound[dtype]


@pytest.mark.parametrize("dtype", DTYPES)
def test_stem_errors_match_conv1d(dtype):
	torch.manual_seed(0)
	X = torch.randn(3, 4, 500, device="cuda", dtype=dtype)
	w = torch.randn(64, 4, 21, device="cuda", requires_grad=True)
	b = torch.randn(64, device="cuda", requires_grad=True)
	dy = torch.randn(3, 500, 64, device="cuda", dtype=dtype)

	w64, b64 = (t.detach().double().requires_grad_() for t in (w, b))
	z = torch.nn.functional.conv1d(X.double(), w64, b64, padding=10)
	reference = [z] + list(torch.autograd.grad(z.transpose(1, 2), (w64, b64),
		dy.double()))
	y = _block_kernels.StemFunc.apply(X, w, b)
	fused = [y.transpose(1, 2)] + list(torch.autograd.grad(y, (w, b), dy))

	bound = {torch.float32: 1e-3, torch.float16: 1e-3, torch.bfloat16: 6e-3}
	for x, y in zip(fused, reference):
		assert _error(x, y) < bound[dtype]


def _model(**kwargs):
	return Cherimoya(**{"n_filters": 64, "n_layers": 3, "compile": False,
		"verbose": False, "random_state": 0, **kwargs}).cuda()


def _model_gradients(model, X, X_ctl, dtype=torch.float32):
	model.zero_grad()
	with torch.autocast("cuda", torch.bfloat16, enabled=dtype != torch.float32):
		y_profile, y_counts = model(X, X_ctl)
	(y_profile.float().square().mean() + y_counts.float().square().sum()).backward()
	grads = {name: p.grad.clone() for name, p in model.named_parameters()
		if p.grad is not None}
	return y_profile.detach(), y_counts.detach(), grads


@pytest.mark.parametrize("dtype, bound", [(torch.float32, 2e-3),
	(torch.bfloat16, 5e-2)])
@pytest.mark.parametrize("n_control_tracks", [0, 2])
@pytest.mark.parametrize("signal_groups", [[2], [1, 1, 2]])
def test_model_matches_the_module_path(signal_groups, n_control_tracks, dtype,
	bound):
	model = _model(signal_groups=signal_groups,
		n_control_tracks=n_control_tracks)
	X = torch.nn.functional.one_hot(torch.randint(0, 4, (4, 600),
		device="cuda"), 4).float().transpose(1, 2)
	X_ctl = (torch.rand(4, n_control_tracks, 600, device="cuda")
		if n_control_tracks else None)

	assert model._can_use_products(X, X_ctl)
	p0, c0, g0 = _model_gradients(model, X, X_ctl, dtype)
	p1, c1, g1 = _model_gradients(model.eval(), X, X_ctl, dtype)

	assert p0.shape == p1.shape and p0.dtype == p1.dtype
	assert c0.shape == c1.shape and c0.dtype == c1.dtype
	assert _error(p0, p1.double()) < bound
	assert _error(c0, c1.double()) < bound
	assert g0.keys() == g1.keys()
	for name in g0:
		assert g0[name].dtype == g1[name].dtype
		assert _error(g0[name], g1[name].double()) < bound, name


def test_model_training_keeps_less_memory():
	model = _model(n_filters=128, n_layers=9)
	X = torch.zeros(16, 4, 2114, device="cuda")
	X[:, 0] = 1

	def held(model):
		before = torch.cuda.memory_allocated()
		y = model(X)
		return torch.cuda.memory_allocated() - before, y

	fused, y = held(model.train())
	del y
	modules, y = held(model.eval())
	assert fused < 0.3 * modules


def test_same_input_gives_the_same_bits():
	model = _model(n_filters=128)
	X = torch.rand(4, 4, 600, device="cuda")
	first = _model_gradients(model, X, None)
	second = _model_gradients(model, X, None)
	assert torch.equal(first[0], second[0])
	assert torch.equal(first[1], second[1])
	for name in first[2]:
		assert torch.equal(first[2][name], second[2][name]), name


def test_inputs_are_not_modified():
	block = CheriBlock(64, 2).cuda()
	X = torch.randn(3, 300, 64, device="cuda", requires_grad=True)
	dy = torch.randn_like(X)
	before = [t.detach().clone() for t in [X, dy] + _parameters(block)]
	block(X).backward(dy)
	for x, y in zip([X, dy] + _parameters(block), before):
		assert torch.equal(x, y)


def test_dispatch():
	"""Anything a module path would show has to run the module path."""

	block = CheriBlock(64, 2).cuda()
	X = torch.randn(3, 300, 64, device="cuda")
	assert block._can_use_training_path(X)
	assert not block.eval()._can_use_training_path(X)
	block.train()
	with torch.no_grad():
		assert not block._can_use_training_path(X)
	assert not block._can_use_training_path(X.double())
	assert not block._can_use_training_path(X.cpu())
	assert not CheriBlock(8, 2).cuda()._can_use_training_path(X[..., :8])
	assert not CheriBlock(264, 2).cuda()._can_use_training_path(
		torch.randn(1, 50, 264, device="cuda"))

	calls = []
	handle = block.activation.register_forward_hook(
		lambda *args: calls.append(1))
	assert not block._can_use_training_path(X)
	block(X)
	assert calls == [1]
	handle.remove()
	assert block._can_use_training_path(X)

	model = _model()
	X = torch.rand(2, 4, 400, device="cuda")
	assert model._can_use_products(X, None)
	assert not model._can_use_products(X.clone().requires_grad_(), None)
	handle = model.blocks[-1].register_forward_hook(lambda *args: None)
	assert not model._can_use_products(X, None)
	handle.remove()
	assert not _model(signal_groups=[1] * 20)._can_use_products(X, None)


class _Scale(torch.nn.Module):
	def forward(self, X):
		return X * 2


@pytest.mark.parametrize("index", [0, 2])
def test_replaced_blocks_are_called(index):
	model = _model()
	model.blocks[index] = _Scale()
	X = torch.rand(2, 4, 400, device="cuda")
	p0, c0, _ = _model_gradients(model, X, None)
	# A hook on each block sends the model down the module path.
	for block in model.blocks:
		for module in block.modules():
			module.register_forward_hook(lambda *args: None)
	assert not model._can_use_products(X, None)
	p1, c1, _ = _model_gradients(model, X, None)
	assert _error(p0, p1.double()) < 2e-3
	assert _error(c0, c1.double()) < 2e-3


def test_replaced_head_runs_as_a_module():
	model = _model()
	model.fconv = torch.nn.Conv1d(64, 2, 75, padding=37, padding_mode="circular"
		).cuda()
	assert not model._can_use_products(torch.rand(2, 4, 400,
		device="cuda"), None)


def _run_compiled(script):
	"""Run a script in another process, in which torch.compile is enabled."""

	env = {k: v for k, v in os.environ.items()
		if k not in ("TORCH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE")}
	root = os.path.dirname(os.path.dirname(cheri.__file__))
	env["PYTHONPATH"] = os.pathsep.join([root, env.get("PYTHONPATH", "")])

	return subprocess.run([sys.executable, "-c", script], env=env,
		capture_output=True, text=True)


TRACE_MODEL = """
import torch
from cherimoya import Cherimoya
model = Cherimoya(n_filters=64, n_layers=3, compile=False, verbose=False).cuda()
X = torch.rand(2, 4, 400, device="cuda")
for mode in (True, False):
	explanation = torch._dynamo.explain(model.train(mode)._forward_impl)(X)
	print(explanation.graph_count, explanation.graph_break_count)
"""


def test_model_traces_as_one_graph():
	"""In training mode and, with gradients enabled, in evaluation mode.

	Compiling is disabled in this process, so another one traces the model."""

	result = _run_compiled(TRACE_MODEL)

	assert result.returncode == 0, result.stderr
	assert result.stdout.split()[-4:] == ["1", "0", "1", "0"]


COMPARE_COMPILED = """
import torch
from cherimoya import Cherimoya

X = torch.nn.functional.one_hot(torch.randint(0, 4, (128, 2114),
	device="cuda"), 4).float().transpose(1, 2)
for n_outputs, n_filters, batch_size, training in ((2, 32, 64, True),
	(3, 32, 64, True), (1, 128, 128, True), (1, 128, 128, False),
	(2, 128, 128, False)):
	outputs = []
	for compiled in (False, True):
		model = Cherimoya(n_filters=n_filters, n_layers=1,
			signal_groups=[n_outputs], trimming=557, compile=compiled,
			compile_mode="default", random_state=0, verbose=False).cuda()
		with torch.set_grad_enabled(training):
			y = model.train(training)(X[:batch_size])[0]
		outputs.append(y.detach().double())
	error = (outputs[1] - outputs[0]).norm() / outputs[0].norm()
	print(error.item())
"""


def test_compiled_profile_matches_eager():
	"""At sizes for which the compiler pads the rows of the head's product.

	Compiling is disabled in this process, so another one runs the models."""

	result = _run_compiled(COMPARE_COMPILED)

	assert result.returncode == 0, result.stderr
	errors = [float(x) for x in result.stdout.split()[-5:]]
	assert max(errors) < 2e-3
