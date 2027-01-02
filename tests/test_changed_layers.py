"""Tests that a CheriBlock with replaced layers or hooks computes what its layers
do, whichever path the block would otherwise take."""

import copy

import pytest
import torch

from cherimoya import CheriBlock
from cherimoya import Cherimoya


DEVICES = ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda,
	pytest.mark.triton])]


class _LowRank(torch.nn.Module):
	"""A replacement for a linear layer that has no `weight`."""

	def __init__(self, n_in, n_out):
		super().__init__()
		self.down = torch.nn.Linear(n_in, 4, bias=False)
		self.up = torch.nn.Linear(4, n_out, bias=False)

	def forward(self, X):
		return self.up(self.down(X))


class _Doubled(torch.nn.Linear):
	def forward(self, X):
		return 2 * super().forward(X)


def _linear(kind, n_in, n_out, **kwargs):
	return lambda block: setattr(block, "linear1", kind(n_in, n_out, **kwargs))


def _new_parameter(block):
	block.linear1.weight = torch.nn.Parameter(torch.randn(64, 32))


CHANGES = {
	"activation": lambda block: setattr(block, "activation", torch.nn.ReLU()),
	"exact_gelu": lambda block: setattr(block, "activation", torch.nn.GELU()),
	"linear": _linear(torch.nn.Linear, 32, 64, bias=False),
	"bias": _linear(torch.nn.Linear, 32, 64),
	"subclass": _linear(_Doubled, 32, 64, bias=False),
	"low_rank": _linear(_LowRank, 32, 64),
	"parameter": _new_parameter,
	"residual_scale": lambda block: setattr(block, "residual_scale", 0.9),
	"hook": lambda block: block.linear1.register_forward_hook(
		lambda module, args, output: 2 * output),
	"conv_hook": lambda block: block.conv.register_forward_hook(
		lambda module, args, output: 2 * output),
}


def _block(device):
	block = CheriBlock(32, 2, generator=torch.Generator().manual_seed(0))
	with torch.no_grad():
		for parameter in block.parameters():
			parameter.mul_(10)
	return block.to(device)


def _layers(block, X):
	"""The output from calls of the layers, and the part the block adds."""

	added = block.linear2(block.activation(block.linear1(block.conv(X))))
	return X + added * block.residual_scale, added * block.residual_scale


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("after_eval", [False, True])
@pytest.mark.parametrize("name", CHANGES)
def test_a_changed_block_computes_what_its_layers_do(name, after_eval, device):
	torch.manual_seed(0)
	block = _block(device)
	X = torch.randn(2, 200, 32, device=device)
	if after_eval:
		block.eval()
	before, _ = _layers(block, X)
	CHANGES[name](block)
	block.to(device)
	if not after_eval:
		block.eval()

	expected, added = _layers(block, X)
	with torch.no_grad():
		error = (block(X) - expected).norm() / added.norm()
	assert error < 1e-2
	assert (before - expected).norm() / added.norm() > (
		1e-4 if name == "exact_gelu" else 5e-2)


def test_weights_that_reuse_the_memory_of_earlier_ones_are_noticed():
	"""A freed weight's id can go to a later one with the same version."""

	X = torch.zeros(1, 8, 32)
	for _ in range(20):
		block = _block("cpu")
		block.linear1 = torch.nn.Linear(32, 64, bias=False)
		block.eval()
		for _ in range(5):
			block.linear1 = torch.nn.Linear(32, 64, bias=False)
			w1, _ = block._cast_weights(X)
			assert torch.equal(w1, block.linear1.weight.to(w1.dtype))


@pytest.mark.parametrize("device", DEVICES)
def test_a_hook_that_is_removed_leaves_no_trace(device):
	block = _block(device).eval()
	X = torch.randn(2, 200, 32, device=device)
	with torch.no_grad():
		expected = block(X)
		block.activation.register_forward_hook(
			lambda *args: torch.zeros_like(args[2])).remove()
		assert torch.equal(block(X), expected)


@pytest.mark.parametrize("device", DEVICES)
def test_a_changed_model_predicts_the_same_with_and_without_gradients(device):
	"""The last block, of which a model only computes a window, included."""

	model = Cherimoya(n_filters=32, n_layers=3, signal_groups=[2],
		compile=False, verbose=False, random_state=0).to(device)
	original = copy.deepcopy(model).eval()
	for block in model.blocks:
		block.residual_scale = 20
		block.activation = torch.nn.ReLU()
	model.eval()

	X = torch.nn.functional.one_hot(torch.randint(4, (2, 400)), 4)
	X = X.transpose(1, 2).float().to(device)
	expected = model(X)
	with torch.no_grad():
		predicted, unchanged = model(X), original(X)
	for y, e, u in zip(predicted, expected, unchanged):
		assert (y - e).norm() / e.norm() < 1e-3
		assert (u - e).norm() / e.norm() > 1e-2
