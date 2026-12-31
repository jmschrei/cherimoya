"""Tests for `cherimoya._cpu_inference`, the path of predictions on the CPU
without gradients: it gives what the model's modules give, and is left alone
where it would not."""

import copy

import pytest
import torch

from cherimoya import Cherimoya
from cherimoya import CheriBlock
from cherimoya import _cpu_inference
from cherimoya.cheri import FusedDilatedConvNorm


CONFIGS = {
	"default": {},
	"controls": {"n_control_tracks": 2, "signal_groups": [1, 2]},
	"wide": {"n_filters": 24, "expansion": 3},
	"odd": {"n_filters": 5, "expansion": 1, "residual_scale": 0.4},
	"no trimming": {"trimming": 0},
	"little trimming": {"trimming": 10},
	"no blocks": {"n_layers": 0},
	"dilation above the length": {"n_layers": 9, "trimming": 20},
}


def _model(**kwargs):
	kwargs = {"n_filters": 16, "n_layers": 3, "trimming": 50, "compile": False,
		"random_state": 0, **kwargs}
	model = Cherimoya(**kwargs).eval()

	# Blocks far from the identity, so that an error in one shows.
	with torch.no_grad():
		for block in model.blocks:
			block.conv.conv_weight.mul_(50)
			block.linear1.weight.mul_(10)
			block.linear2.weight.mul_(50)
	return model


def _inputs(model, n=5, length=200):
	gen = torch.Generator().manual_seed(0)
	X = torch.nn.functional.one_hot(torch.randint(4, (n, length),
		generator=gen), 4).transpose(1, 2).float()
	if model.n_control_tracks == 0:
		return X, None
	return X, torch.randint(9, (n, model.n_control_tracks, length),
		generator=gen).float()


@pytest.fixture
def taken(monkeypatch):
	"""The number of sequences of each call to the path."""

	calls, forward = [], _cpu_inference.forward

	def counting(model, X, X_ctl):
		calls.append(len(X))
		return forward(model, X, X_ctl)

	monkeypatch.setattr(_cpu_inference, "forward", counting)
	return calls


def _assert_close(a, b, tol=1e-5):
	"""Equal to within `tol` times the largest value."""

	for x, y in zip(a, b):
		assert x.shape == y.shape and x.dtype == y.dtype
		torch.testing.assert_close(x, y, rtol=0, atol=tol * float(y.abs().max()))


@pytest.mark.parametrize("chunk", [1, 3 * 200 * 16, 2**22])
@pytest.mark.parametrize("config", CONFIGS)
def test_the_path_gives_what_the_modules_give(config, chunk, taken,
	monkeypatch):
	monkeypatch.setattr(_cpu_inference, "CHUNK_ELEMENTS", chunk)
	model = _model(**CONFIGS[config])
	inputs = _inputs(model)
	kept = copy.deepcopy(inputs)

	with torch.no_grad():
		ours = model(*inputs)
		theirs = model._forward_impl(*inputs)

	assert taken == [5]
	_assert_close(ours, theirs)
	assert torch.equal(inputs[0], kept[0])
	assert inputs[1] is None or torch.equal(inputs[1], kept[1])


def test_gradients_take_the_modules(taken):
	model = _model()
	X, _ = _inputs(model)
	ours = model(X)
	assert taken == [] and ours[0].requires_grad
	with torch.no_grad():
		_assert_close(model(X), ours)
	assert taken == [5]


@pytest.mark.parametrize("mode", ["inference mode", "training", "compiled"])
def test_modes_that_take_the_path(taken, mode):
	model = _model(compile=mode == "compiled").train(mode == "training")
	X, _ = _inputs(model)
	with torch.no_grad():
		expected = model._forward_impl(X)
	with torch.inference_mode(mode == "inference mode"), torch.no_grad():
		_assert_close(model(X), expected)
	assert taken == [5]


def test_edited_weights_are_used():
	model = _model()
	X, _ = _inputs(model)
	with torch.no_grad():
		before = model(X)[0]
		model.blocks[0].linear1.weight.add_(0.1)
		after = model(X)[0]
		assert not torch.allclose(before, after)
		_assert_close([after], model._forward_impl(X)[:1])


class _Half(CheriBlock):
	def forward(self, X):
		return super().forward(X) / 2


class _Subclass(Cherimoya):
	def _forward_impl(self, X, X_ctl=None):
		y = super()._forward_impl(X, X_ctl)
		return y[0] + 1, y[1]


def _with_block(model):
	block = _Half(16, 1).eval()
	model.blocks[1] = block


def _with_relu(model):
	model.blocks[1].activation = torch.nn.ReLU()


def _with_bias(model):
	model.blocks[1].linear1 = torch.nn.Linear(16, 32)


def _with_head(model):
	model.fconv = torch.nn.Conv1d(16, 1, 75, padding=37, padding_mode="circular")


def _with_stem_activation(model):
	model.igelu = torch.nn.ReLU()


def _with_stem(model):
	model.iconv = torch.nn.Conv1d(4, 16, 21, padding=10, padding_mode="circular")


def _with_second_bias(model):
	model.blocks[1].linear2 = torch.nn.Linear(32, 16)


class _Conv(FusedDilatedConvNorm):
	def forward(self, X):
		return super().forward(X) * 2


def _with_conv(model):
	model.blocks[1].conv = _Conv(16, 2)
	torch.nn.init.ones_(model.blocks[1].conv.conv_weight)


def _with_learned_scale(model):
	model.blocks[1].residual_scale = torch.nn.Parameter(torch.tensor([0.3]))


def _with_forward_of_a_block(model):
	model.blocks[1].forward = lambda X: X * 2


def _with_forward_of_a_layer(model):
	forward = model.blocks[1].linear1.forward
	model.blocks[1].linear1.forward = lambda X: forward(X) * 2


@pytest.mark.parametrize("change", [_with_block, _with_relu, _with_bias,
	_with_head, _with_stem_activation, _with_stem, _with_second_bias,
	_with_conv, _with_learned_scale, _with_forward_of_a_block,
	_with_forward_of_a_layer])
def test_replaced_layers_run_as_they_are(taken, change):
	model = _model()
	change(model)
	X, _ = _inputs(model)
	with torch.no_grad():
		assert all(map(torch.equal, model(X), model._forward_impl(X)))
	assert taken == []


def _set_block_dilation(model):
	model.blocks[1].dilation = 7


def _set_conv_dilation(model):
	model.blocks[1].conv.dilation = 7


def _set_scale(model):
	model.blocks[1].residual_scale = 0.4


def _set_n_layers(model):
	model.n_layers = 1


@pytest.mark.parametrize("change", [_set_block_dilation, _set_conv_dilation,
	_set_scale, _set_n_layers])
def test_edited_attributes_mean_what_they_do_to_the_modules(taken, change):
	model = _model()
	change(model)
	X, _ = _inputs(model)
	with torch.no_grad():
		_assert_close(model(X), model._forward_impl(X))
	assert taken == [5]


@pytest.mark.parametrize("shape", [(5, 2, 400), (5, 2, 150), (1, 2, 200)])
def test_controls_that_do_not_match_raise(taken, shape):
	model = _model(**CONFIGS["controls"])
	X, _ = _inputs(model)
	with torch.no_grad(), pytest.raises(RuntimeError, match="must match"):
		model(X, torch.zeros(shape))
	assert taken == []


def test_a_subclass_with_its_own_forward_runs_it(taken):
	model = _Subclass(n_filters=16, n_layers=2, trimming=50, compile=False)
	X, _ = _inputs(model)
	with torch.no_grad():
		assert all(map(torch.equal, model(X), model._forward_impl(X)))
	assert taken == []


def test_hooks_are_called(taken):
	model, calls = _model(), []
	X, _ = _inputs(model)
	handle = model.blocks[1].linear1.register_forward_hook(
		lambda *args: calls.append(1))
	with torch.no_grad():
		model(X)
		assert calls == [1] and taken == []

		handle.remove()
		model.register_forward_hook(lambda *args: calls.append(2))
		model(X)
	assert calls == [1, 2] and taken == [5]


@pytest.mark.parametrize("register", [
	torch.nn.modules.module.register_module_forward_hook,
	torch.nn.modules.module.register_module_forward_pre_hook])
def test_hooks_on_every_module_are_called(taken, register):
	model, seen = _model(), []
	X, _ = _inputs(model)
	handle = register(lambda module, *args: seen.append(module))
	try:
		with torch.no_grad():
			model(X)
	finally:
		handle.remove()
	assert taken == [] and model.blocks[1].linear2 in seen


@pytest.mark.parametrize("layer", ["iconv", "blocks.1", "blocks.1.conv",
	"blocks.1.activation"])
def test_a_hook_on_any_layer_is_called(taken, layer):
	model, calls = _model(), []
	X, _ = _inputs(model)
	model.get_submodule(layer).register_forward_pre_hook(
		lambda *args: calls.append(1))
	with torch.no_grad():
		model(X)
	assert calls == [1] and taken == []


def test_autocast_takes_the_modules(taken):
	model = _model()
	X, _ = _inputs(model)
	with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
		assert all(map(torch.equal, model(X), model._forward_impl(X)))
	assert taken == []


def test_transforms_that_forbid_writing_in_place(taken):
	model = _model()
	X, _ = _inputs(model)
	with torch.no_grad():
		expected = model(X)
		assert taken == [5]
		mapped = torch.func.vmap(lambda x: model(x[None]))(X)
		_assert_close([y[:, 0] for y in mapped], expected)

		_, tangent = torch.func.jvp(lambda x: model(x)[1], (X,),
			(torch.ones_like(X),))
		assert bool(tangent.any())

		with torch.autograd.forward_ad.dual_level():
			dual = torch.autograd.forward_ad.make_dual(X, torch.ones_like(X))
			y = torch.autograd.forward_ad.unpack_dual(model(dual)[1])
			_assert_close([y.tangent], [tangent])

		exported = torch.export.export(model, (X[:2],), dynamic_shapes={
			"X": {0: torch.export.Dim("n")}}).module()
		_assert_close(exported(X), expected)
	assert taken == [5]
