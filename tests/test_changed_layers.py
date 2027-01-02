"""Tests that a CheriBlock with replaced layers or hooks computes what its layers
do, whichever path the block would otherwise take."""

import copy

import pytest
import torch
import torch.nn.utils.prune

from cherimoya import CheriBlock
from cherimoya import Cherimoya
from cherimoya.cheri import FusedDilatedConvNorm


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


def _widths(block):
	block.linear1 = torch.nn.Linear(32, 40, bias=False)
	block.linear2 = torch.nn.Linear(40, 32, bias=False)


def _instance_forward(block):
	forward = block.linear1.forward
	block.linear1.forward = lambda X: 2 * forward(X)


def _pruned_bias(block):
	"""Pruning makes the bias a plain attribute, not a parameter."""

	block.linear1 = torch.nn.Linear(32, 64)
	torch.nn.utils.prune.random_unstructured(block.linear1, "bias", 0.5)


CHANGES = {
	"activation": lambda block: setattr(block, "activation", torch.nn.ReLU()),
	"exact_gelu": lambda block: setattr(block, "activation", torch.nn.GELU()),
	"linear": _linear(torch.nn.Linear, 32, 64, bias=False),
	"bias": _linear(torch.nn.Linear, 32, 64),
	"pruned_bias": _pruned_bias,
	"subclass": _linear(_Doubled, 32, 64, bias=False),
	"low_rank": _linear(_LowRank, 32, 64),
	"parameter": _new_parameter,
	"widths": _widths,
	"dilation": lambda block: setattr(block, "conv",
		FusedDilatedConvNorm(32, 7)),
	"instance_forward": _instance_forward,
	"channel_scale": lambda block: setattr(block, "residual_scale",
		torch.nn.Parameter(torch.linspace(0.1, 1, 32))),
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


def test_a_cached_weight_is_noticed_when_a_later_one_gets_its_id():
	"""The id of a freed weight can go to a later one of the same version."""

	# An `assert` in the loop would keep weights alive, and no id would recur.
	X = torch.zeros(1, 8, 32)
	n_stale = 0
	for _ in range(50):
		block = CheriBlock(32, 2)
		block.linear1 = torch.nn.Linear(32, 64, bias=False)
		block.eval()
		for _ in range(5):
			block.linear1 = torch.nn.Linear(32, 64, bias=False)
			w1, _ = block._cast_weights(X)
			n_stale += not torch.equal(w1, block.linear1.weight.to(w1.dtype))
	assert n_stale == 0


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


def _model(**kwargs):
	return Cherimoya(n_filters=32, n_layers=2, signal_groups=[2],
		compile=False, verbose=False, random_state=0, **kwargs)


def _sequences():
	X = torch.nn.functional.one_hot(torch.randint(4, (2, 400)), 4)
	return X.transpose(1, 2).float()


def test_a_prediction_leaves_the_mode_of_a_new_layer():
	"""Dropout that is added in evaluation mode, for Monte Carlo estimates,
	stays on."""

	model, X = _model().eval(), _sequences()
	dropout = torch.nn.Dropout(0.5)
	model.blocks[0].activation = torch.nn.Sequential(
		torch.nn.GELU(approximate="tanh"), dropout)
	with torch.no_grad():
		first, second = model(X)[0], model(X)[0]
	assert dropout.training
	assert not torch.equal(first, second)


@pytest.mark.parametrize("device", DEVICES)
def test_a_learned_scale_is_trained_and_read_after_an_edit(device):
	block = _block(device)
	block.residual_scale = torch.nn.Parameter(torch.tensor(0.1, device=device))
	X = torch.randn(2, 200, 32, device=device)
	block(X).square().sum().backward()
	assert block.residual_scale.grad.abs() > 0

	block.eval()
	with torch.no_grad():
		block(X)
		block.residual_scale.fill_(0.9)
		expected, added = _layers(block, X)
		assert (block(X) - expected).norm() / added.norm() < 1e-2


def test_a_change_after_eval_renews_or_clears_the_cached_weights():
	"""What the inference kernels would read, checked without a GPU."""

	model, X = _model().eval(), _sequences()
	block = model.blocks[0]
	block.residual_scale = 0.9
	_, w2 = block._cast_weights(torch.zeros(1, 8, 32))
	assert torch.equal(w2, (block.linear2.weight * 0.9).to(w2.dtype))

	# With gradients, since predictions on the CPU have a path of their own.
	model(X)
	assert torch.equal(block._w2_eval_native, block.linear2.weight * 0.9)

	hook = block.linear1.register_forward_hook(lambda *args: None)
	model(X)
	assert not block._can_skip_submodules()
	assert block._w2_eval_native is None
	hook.remove()
	model(X)
	assert torch.equal(block._w2_eval_native, block.linear2.weight * 0.9)
