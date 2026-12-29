"""Tests for batches so large that the position of a value in a tensor does
not fit in 32 bits."""

import os
import subprocess
import sys

import pytest
import torch

from cherimoya import CheriBlock
from cherimoya import Cherimoya


pytestmark = [pytest.mark.cuda, pytest.mark.triton]

if torch.cuda.is_available():
	kernels = pytest.importorskip("cherimoya._conv_norm_kernels")

LENGTH = 2114


def _need(gigabytes):
	torch.cuda.empty_cache()
	free = torch.cuda.mem_get_info()[0] / 1e9
	if free < gigabytes:
		pytest.skip("needs {} GB of free GPU memory".format(gigabytes))


@pytest.fixture(autouse=True)
def release_memory():
	yield
	torch.cuda.empty_cache()


def _sequences(n):
	g = torch.Generator(device="cuda").manual_seed(0)
	idxs = torch.randint(0, 4, (n, 1, LENGTH), generator=g, device="cuda")
	return torch.zeros(n, 4, LENGTH, device="cuda").scatter_(1, idxs, 1)


def _error(y, expected):
	expected = expected.double()
	return ((y.double() - expected).norm() / expected.norm()).item()


def test_the_limit_is_the_range_of_32_bits():
	assert not kernels.needs_wide_positions(2**10, 2**14, 2**7)
	assert kernels.needs_wide_positions(2**10 + 1, 2**14, 2**7)
	assert not kernels.needs_wide_positions(7936, LENGTH, 128)
	assert kernels.needs_wide_positions(7937, LENGTH, 128)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("n", [7936, 7937])
def test_predictions_on_both_sides_of_the_limit(n, dtype):
	"""The last sequences' predictions match a small batch's, and a tensor
	allocated before the batch keeps its values."""

	_need(50)
	model = Cherimoya(n_filters=128, n_layers=1, signal_groups=[1],
		compile=False, verbose=False, random_state=0).cuda().eval()

	# PyTorch keeps this memory and cuts the later tensors from it, so that
	# the addresses before them belong to `before`.
	block = torch.empty(int(45e9), dtype=torch.uint8, device="cuda")
	del block
	before = torch.ones(int(20e9), dtype=torch.uint8, device="cuda")

	X = _sequences(n)
	with torch.no_grad(), torch.autocast("cuda", torch.bfloat16,
		enabled=dtype == torch.bfloat16):
		y = model(X)
		expected = model(X[-64:])

	# Not inside the assert: to explain a failed `before == 1`, pytest iterates
	# over `before`, which makes a Python object of each of its values.
	unchanged = bool((before == 1).all())
	assert unchanged
	for y_, expected_ in zip(y, expected):
		assert _error(y_[-64:], expected_) < 1e-5


@pytest.mark.parametrize("dilation", [1, 64])
@pytest.mark.parametrize("n_filters", [100, 128, 256])
def test_gradients_past_the_limit(n_filters, dilation):
	"""Every kernel a block's training pass uses, for a batch whose input has
	more than 2**31 values. Only the last examples are not zero, so the
	gradients of the weights are those of a small batch."""

	_need(50)
	n = 2**31 // (LENGTH * n_filters) + 33
	block = CheriBlock(n_filters, dilation, expansion=1).cuda()
	g = torch.Generator(device="cuda").manual_seed(0)
	small = torch.randn(32, LENGTH, n_filters, dtype=torch.bfloat16,
		device="cuda", generator=g)
	dy = torch.randn(32, LENGTH, n_filters, dtype=torch.bfloat16,
		device="cuda", generator=g)

	def run(x, dy):
		block.zero_grad()
		x.requires_grad_()
		with torch.autocast("cuda", torch.bfloat16):
			y = block(x)

		y.backward(dy)
		return (y[-32:].detach().clone(), x.grad[-32:].clone(),
			*[p.grad.clone() for p in block.parameters()])

	expected = run(small.clone(), dy)

	large, large_dy = (torch.zeros(n, LENGTH, n_filters, dtype=torch.bfloat16,
		device="cuda") for _ in range(2))
	large[-32:], large_dy[-32:] = small, dy
	for y_, expected_ in zip(run(large, large_dy), expected):
		assert _error(y_, expected_) < 5e-3


COMPILED_MODEL = """
import torch
from cherimoya import Cherimoya

model = Cherimoya(n_filters=128, n_layers=1, signal_groups=[1], verbose=False,
	compile_mode="default", random_state=0).cuda().eval()
X = torch.zeros(7937, 4, 2114, device="cuda")
X[:, 0] = 1
X[-8:, 0], X[-8:, 1] = 0, 1
with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
	for n in 8, 16, 7937, 7936, 8:
		y = model(X[-n:])[1][-8:].clone()
		expected = y if n == 8 else expected
		assert (y - expected).abs().max() < 1e-4, n
print("ok")
"""


def test_a_compiled_model_crosses_the_limit():
	_need(50)
	env = {k: v for k, v in os.environ.items()
		if k not in ("TORCH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE")}
	result = subprocess.run([sys.executable, "-c", COMPILED_MODEL], env=env,
		capture_output=True, text=True)
	assert result.stdout.strip().endswith("ok"), result.stderr[-2000:]
