"""Tests for the batched Muon step and the weight average's grouped update."""

import copy

import pytest
import torch

from torch.optim import Muon

from cherimoya import Cherimoya
from cherimoya import EMA
from cherimoya._muon import _BatchedMuon
from cherimoya._muon import _orthogonalize


SHAPES = [(32, 16), (16, 32), (32, 16), (16, 16), (8, 24)]
SETTINGS = dict(lr=0.025, weight_decay=0.03)


def _params(device, seed=0):
	g = torch.Generator().manual_seed(seed)
	return [torch.nn.Parameter(torch.randn(*s, generator=g).to(device))
		for s in SHAPES]


def _run(optimizer, params, n_steps, seed=1):
	g = torch.Generator().manual_seed(seed)
	for _ in range(n_steps):
		for p in params:
			p.grad = torch.randn(*p.shape, generator=g).to(p.device)
		optimizer.step()


def _double_step(p, grad, lr, weight_decay):
	"""One first step of Muon in float64."""

	a, b, c = 3.4445, -4.775, 2.0315
	buffer = 0.05 * grad.double()
	X = grad.double() + 0.95 * (buffer - grad.double())
	X = X.T if p.shape[0] > p.shape[1] else X
	X = X / X.norm()
	for _ in range(5):
		G = X @ X.T
		X = a * X + (b * G + c * G @ G) @ X
	X = X.T if p.shape[0] > p.shape[1] else X
	scale = max(1, p.shape[0] / p.shape[1]) ** 0.5
	return p.double() * (1 - lr * weight_decay) - lr * scale * X


def test_cpu_steps_match_torch_bitwise():
	a, b = _params("cpu"), _params("cpu")
	_run(Muon(a, **SETTINGS), a, 3)
	_run(_BatchedMuon(b, **SETTINGS), b, 3)
	assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_orthogonalize_does_not_modify_its_input():
	X = torch.randn(2, 4, 8, dtype=torch.bfloat16)
	X0 = X.clone()
	_orthogonalize(X, (3.4445, -4.775, 2.0315), 5, 1e-7)
	assert torch.equal(X, X0)


@pytest.mark.cuda
def test_cuda_step_has_the_error_of_torch():
	a, b = _params("cuda"), _params("cuda")
	start = [p.detach().clone() for p in a]
	_run(Muon(a, **SETTINGS), a, 1)
	_run(_BatchedMuon(b, **SETTINGS), b, 1)

	for p0, p, x, y in zip(start, a, a, b):
		expected = _double_step(p0, p.grad, **SETTINGS)
		step = (expected - p0.double()).norm()
		error_torch = (x.detach().double() - expected).norm() / step
		error = (y.detach().double() - expected).norm() / step
		assert error < 0.05
		assert error < 1.5 * error_torch + 1e-3


@pytest.mark.cuda
def test_cuda_repeated_steps_give_the_same_bits():
	a, b = _params("cuda"), _params("cuda")
	_run(_BatchedMuon(a, **SETTINGS), a, 3)
	_run(_BatchedMuon(b, **SETTINGS), b, 3)
	assert all(torch.equal(x, y) for x, y in zip(a, b))


@pytest.mark.cuda
@pytest.mark.parametrize("first, second", [(Muon, _BatchedMuon),
	(_BatchedMuon, Muon)])
def test_cuda_state_dict_loads_across_versions(first, second):
	a = _params("cuda")
	optimizer = first(a, **SETTINGS)
	_run(optimizer, a, 2)

	b = [torch.nn.Parameter(p.detach().clone()) for p in a]
	resumed = second(b, **SETTINGS)
	resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))
	_run(optimizer, a, 1, seed=2)
	_run(resumed, b, 1, seed=2)
	for x, y in zip(a, b):
		assert torch.allclose(x, y, atol=2e-3)


@pytest.mark.cuda
def test_cuda_parameters_without_a_gradient_are_left_alone():
	params = _params("cuda")
	start = [p.detach().clone() for p in params]
	optimizer = _BatchedMuon(params, **SETTINGS)
	optimizer.step()
	assert all(torch.equal(p, q) for p, q in zip(params, start))

	params[0].grad = torch.randn_like(params[0])
	optimizer.step()
	assert not torch.equal(params[0], start[0])
	assert all(torch.equal(p, q) for p, q in zip(params[1:], start[1:]))


@pytest.mark.parametrize("device", ["cpu",
	pytest.param("cuda", marks=pytest.mark.cuda)])
def test_ema_update_matches_one_parameter_at_a_time(device):
	model = Cherimoya(n_filters=16, n_layers=2, compile=False,
		verbose=False).to(device)
	ema = EMA(model, decay=0.9)
	expected = {name: p.clone() for name, p in ema.shadow.items()}

	for _ in range(3):
		with torch.no_grad():
			for p in model.parameters():
				p.add_(0.01)
		ema.update(model)
		for name, p in model.named_parameters():
			if name in expected:
				expected[name].mul_(0.9).add_(p.detach(), alpha=1.0 - 0.9)

	assert all(torch.equal(ema.shadow[n], expected[n]) for n in expected)
