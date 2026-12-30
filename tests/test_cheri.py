"""Tests for the CheriBlock and the fused dilated conv + norm dispatcher."""

import copy
import pytest
import torch

from numpy.testing import assert_array_almost_equal

from cherimoya import Cherimoya
from cherimoya.cheri import (
	CheriBlock,
	FusedDilatedConvNorm,
	_cheri_conv_norm_cpu,
	fused_dilated_conv_norm,
)


def _make_inputs(N=2, L=64, C=8, dilation=2, seed=0):
	g = torch.Generator().manual_seed(seed)
	x = torch.randn(N, L, C, generator=g)
	w = torch.randn(3, C, generator=g) * 0.1
	return x, w, dilation


# --------- CPU fallback (always runnable) ---------------------------------

def test_cpu_fallback_shape_and_dtype():
	x, w, d = _make_inputs()
	y = _cheri_conv_norm_cpu(x, w, d)
	assert y.shape == x.shape
	assert y.dtype == x.dtype


def test_cpu_fallback_per_example_zero_mean_unit_var():
	"""The fused norm should produce zero-mean, near-unit-variance per
	example. The variance is `var_conv / (var_conv + eps)` so it
	approaches 1 only when `var_conv >> eps`. We pick weights large
	enough to get there."""

	g = torch.Generator().manual_seed(0)
	x = torch.randn(4, 128, 16, generator=g)
	w = torch.randn(3, 16, generator=g)
	y = _cheri_conv_norm_cpu(x, w, dilation=4)
	flat = y.reshape(y.shape[0], -1)
	assert torch.allclose(flat.mean(dim=1), torch.zeros(4), atol=1e-4)
	assert torch.allclose(flat.var(dim=1, unbiased=False),
		torch.ones(4), atol=2e-3)


def test_cpu_fallback_dilation_uses_correct_taps():
	"""Verify the 3-tap dilated convolution against a manual reference."""
	x, w, d = _make_inputs(N=1, L=10, C=2, dilation=3)
	N, L, C = x.shape
	expected_conv = torch.zeros_like(x)
	for c in range(C):
		for i in range(L):
			lo = i - d
			hi = i + d
			val = w[1, c] * x[0, i, c]
			if lo >= 0:
				val = val + w[0, c] * x[0, lo, c]
			if hi < L:
				val = val + w[2, c] * x[0, hi, c]
			expected_conv[0, i, c] = val

	flat = expected_conv.reshape(1, -1).float()
	mean = flat.mean(dim=1, keepdim=True)
	var = flat.var(dim=1, keepdim=True, unbiased=False)
	expected = ((flat - mean) * (var + 1e-3).rsqrt()).reshape(N, L, C)

	y = _cheri_conv_norm_cpu(x, w, d)
	assert torch.allclose(y, expected, atol=1e-4)


def test_cpu_fallback_is_differentiable():
	x, w, d = _make_inputs()
	x = x.detach().requires_grad_(True)
	w = w.detach().requires_grad_(True)
	y = _cheri_conv_norm_cpu(x, w, d)
	y.sum().backward()
	assert x.grad is not None
	assert w.grad is not None
	assert torch.isfinite(x.grad).all()
	assert torch.isfinite(w.grad).all()


def test_dispatcher_uses_cpu_path_for_cpu_tensor():
	"""On CPU input, the dispatcher must produce the same output as the
	fallback regardless of whether Triton is installed."""
	x, w, d = _make_inputs()
	y_disp = fused_dilated_conv_norm(x, w, d)
	y_cpu = _cheri_conv_norm_cpu(x, w, d)
	assert torch.equal(y_disp, y_cpu)


# --------- CheriBlock ------------------------------------------------------

def test_cheri_block_forward_shape_preserved():
	block = CheriBlock(n_filters=16, dilation=4)
	x = torch.randn(3, 64, 16)
	y = block(x)
	assert y.shape == x.shape


def test_cheri_block_default_expansion_is_two():
	block = CheriBlock(n_filters=16, dilation=1)
	assert block.expansion == 2
	assert block.linear1.out_features == 32
	assert block.linear2.in_features == 32


@pytest.mark.parametrize("expansion", [1, 2, 4])
def test_cheri_block_expansion_configurable(expansion):
	block = CheriBlock(n_filters=8, dilation=1, expansion=expansion)
	assert block.linear1.out_features == 8 * expansion
	assert block.linear2.in_features == 8 * expansion
	x = torch.randn(2, 32, 8)
	assert block(x).shape == x.shape


def test_cheri_block_residual_uses_fixed_scale():
	"""The residual scale is a fixed scalar. Zeroing the inner MLP
	output (by zeroing both linear weights) collapses the block to the
	identity since X + 0 * residual_scale == X."""

	block = CheriBlock(n_filters=8, dilation=1)
	with torch.no_grad():
		block.linear1.weight.zero_()
		block.linear2.weight.zero_()
	x = torch.randn(2, 32, 8)
	y = block(x)
	assert torch.allclose(y, x, atol=1e-5)


def test_cheri_block_default_residual_scale():
	block = CheriBlock(n_filters=8, dilation=1)
	assert block.residual_scale == 0.15


def test_cheri_block_residual_scale_is_not_a_parameter():
	"""residual_scale is a plain Python float, not a learnable Parameter."""
	block = CheriBlock(n_filters=8, dilation=1, residual_scale=0.3)
	assert isinstance(block.residual_scale, float)
	param_names = {n for n, _ in block.named_parameters()}
	assert 'residual_scale' not in param_names


@pytest.mark.parametrize("residual_scale", [0.0, 0.05, 0.15, 1.0])
def test_cheri_block_residual_scale_controls_output(residual_scale):
	"""For a given input, the output should be exactly
	X + residual_scale * X_mlp, with X_mlp recomputed from the block's own
	layers."""

	block = CheriBlock(n_filters=8, dilation=1, residual_scale=residual_scale)
	x = torch.randn(2, 32, 8)
	y = block(x)
	if residual_scale == 0.0:
		assert torch.allclose(y, x, atol=1e-6)
	else:
		x_conv = fused_dilated_conv_norm(x, block.conv.conv_weight, block.dilation)
		x_mlp = block.linear2(block.activation(block.linear1(x_conv)))
		expected = x + x_mlp * residual_scale
		assert torch.allclose(y, expected, atol=1e-6)


def test_cheri_block_backward_produces_finite_grads():
	block = CheriBlock(n_filters=8, dilation=2)
	x = torch.randn(2, 32, 8, requires_grad=True)
	y = block(x).sum()
	y.backward()
	for name, p in block.named_parameters():
		assert p.grad is not None, name
		assert torch.isfinite(p.grad).all(), name
	assert torch.isfinite(x.grad).all()


# --------- GPU / Triton parity --------------------------------------------

@pytest.mark.cuda
@pytest.mark.triton
def test_triton_matches_cpu_fallback():
	"""The Triton kernel must match the CPU fallback up to FP error.

	This is the key correctness check that the CPU fallback is a valid
	stand-in when Triton is not available.
	"""

	torch.manual_seed(0)
	x = torch.randn(2, 128, 16)
	w = torch.randn(3, 16) * 0.1

	y_cpu = _cheri_conv_norm_cpu(x, w, dilation=4)

	x_gpu = x.cuda()
	w_gpu = w.cuda()
	y_gpu = fused_dilated_conv_norm(x_gpu, w_gpu, 4).cpu()

	assert torch.allclose(y_cpu, y_gpu, atol=1e-3)


@pytest.mark.cuda
@pytest.mark.triton
@pytest.mark.parametrize("grad", [True, False])
def test_cheri_block_accepts_a_non_contiguous_input_on_cuda(grad):
	"""The kernels index memory as contiguous. A transposed view, as a
	caller holding (N, C, L) tensors would pass, must give the same result
	as its contiguous copy, on the training and the inference path."""

	torch.manual_seed(0)
	block = CheriBlock(n_filters=32, dilation=2).cuda().eval()
	x = torch.randn(2, 32, 64, device='cuda').transpose(1, 2)
	assert not x.is_contiguous()

	with torch.set_grad_enabled(grad):
		y = block(x)
		y_ref = block(x.contiguous())

	assert torch.equal(y, y_ref)


@pytest.mark.cuda
def test_cheri_block_runs_on_cuda():
	block = CheriBlock(n_filters=16, dilation=2).cuda()
	x = torch.randn(2, 64, 16, device='cuda')
	y = block(x)
	assert y.shape == x.shape
	assert y.is_cuda


# --------- Inference fast-path invariants ---------------------------------

def _block_forward(block, x, *, no_grad):
	"""Run a block forward optionally under torch.no_grad()."""
	if no_grad:
		with torch.no_grad():
			return block(x)
	return block(x)


@pytest.mark.parametrize("n_filters,expansion", [(8, 1), (16, 2), (32, 4)])
def test_cheri_block_no_grad_matches_grad_cpu(n_filters, expansion):
	"""On CPU, the no_grad and grad-enabled forward paths must produce
	the same output: the inference megakernel is CUDA-only, so CPU input
	uses the same code in both grad modes."""

	torch.manual_seed(0)
	block = CheriBlock(n_filters=n_filters, dilation=2, expansion=expansion)
	x = torch.randn(2, 64, n_filters)

	y_grad = _block_forward(block, x, no_grad=False)
	y_nograd = _block_forward(block, x, no_grad=True)

	assert torch.allclose(y_grad.detach(), y_nograd, atol=1e-6, rtol=1e-5)


def test_cheri_block_no_grad_forward_is_stable_across_calls():
	"""Repeated forwards under no_grad must be deterministic with respect
	to themselves. A future weight-cache that lazily casts parameters
	(e.g., fp32 -> bf16) must not yield drifting outputs across calls."""

	torch.manual_seed(0)
	block = CheriBlock(n_filters=16, dilation=2)
	x = torch.randn(2, 64, 16)

	with torch.no_grad():
		y1 = block(x)
		y2 = block(x)
		y3 = block(x.clone())

	assert torch.equal(y1, y2)
	assert torch.equal(y1, y3)


def test_cheri_block_residual_scale_attribute_preserved_after_no_grad_forward():
	"""Some fused inference kernels fold residual_scale into the second
	linear weight. The public `residual_scale` attribute must remain the
	original float regardless of whether such folding has occurred
	internally, so users can introspect / save the model unchanged."""

	block = CheriBlock(n_filters=16, dilation=1, residual_scale=0.07)
	x = torch.randn(2, 32, 16)
	with torch.no_grad():
		_ = block(x)
	assert block.residual_scale == 0.07
	assert torch.isfinite(block.linear2.weight).all()


def test_cheri_block_load_state_dict_reflects_in_subsequent_no_grad_forward():
	"""Critical for any internal weight cache: after `load_state_dict`,
	the next no_grad forward must use the newly loaded weights, not a
	stale cached copy of the previous weights.

	This is the canonical bug-shape for a Triton inference path that
	keeps a bf16 cast of the linears keyed by parameter identity.
	"""

	torch.manual_seed(0)
	block_a = CheriBlock(n_filters=16, dilation=2)
	torch.manual_seed(1)
	block_b = CheriBlock(n_filters=16, dilation=2)
	x = torch.randn(2, 64, 16)

	with torch.no_grad():
		y_a_before = block_a(x)
		y_b = block_b(x)

	block_a.load_state_dict(block_b.state_dict())

	with torch.no_grad():
		y_a_after = block_a(x)

	assert torch.allclose(y_a_after, y_b, atol=1e-6, rtol=1e-5)
	assert not torch.allclose(y_a_after, y_a_before, atol=1e-3)


def test_cheri_block_in_place_param_update_reflects_in_subsequent_no_grad_forward():
	"""An optimizer step performs in-place updates on parameters
	(`p.data.add_`, `p.mul_`, etc.). The same cache-invalidation concern
	as `load_state_dict` applies. Simulate an in-place update and verify
	the next no_grad forward sees the new weights."""

	torch.manual_seed(0)
	block = CheriBlock(n_filters=16, dilation=2)
	x = torch.randn(2, 64, 16)

	with torch.no_grad():
		y_before = block(x)

	with torch.no_grad():
		block.linear1.weight.mul_(0.5)
		block.linear2.weight.mul_(0.5)

	with torch.no_grad():
		y_after = block(x)

	assert not torch.allclose(y_after, y_before, atol=1e-3)


@pytest.mark.parametrize("n_filters,expansion", [(8, 1), (16, 1), (16, 2)])
def test_cheri_block_small_hidden_works_under_no_grad(n_filters, expansion):
	"""CheriBlock must support any (n_filters, expansion) combination
	regardless of grad mode. A fused inference kernel that requires
	hidden % 16 == 0 must transparently fall back when that constraint
	is not met — users cannot retrain a deployed model just because the
	inference path was tightened."""

	block = CheriBlock(n_filters=n_filters, dilation=1, expansion=expansion)
	x = torch.randn(2, 32, n_filters)

	with torch.no_grad():
		y = block(x)
	assert y.shape == x.shape
	assert torch.isfinite(y).all()



@pytest.mark.cuda
@pytest.mark.triton
@pytest.mark.parametrize("dtype,atol", [
	(torch.float32, 1e-4),
	(torch.float16, 5e-3),
	(torch.bfloat16, 1e-2),
])
def test_cheri_block_no_grad_matches_grad_cuda(dtype, atol):
	"""On CUDA, no_grad forward must match grad-enabled forward within a
	dtype-appropriate tolerance. This is the central invariant of any
	inference-only fast path: it must not silently produce different
	outputs from existing trained-model checkpoints.

	For fp32 inputs the kernel runs the MLP's dots in bf16, and the result
	is still held to 1e-4. Reduced-precision input dtypes get matching
	tolerances.
	"""

	torch.manual_seed(0)
	block = CheriBlock(n_filters=32, dilation=2).cuda().to(dtype)
	x = torch.randn(2, 128, 32, device='cuda', dtype=dtype)

	y_grad = block(x)
	with torch.no_grad():
		y_nograd = block(x)

	diff = (y_grad.float() - y_nograd.float()).abs().max().item()
	assert diff <= atol, f"max-abs-diff={diff} exceeded {atol} for dtype={dtype}"


@pytest.mark.cuda
@pytest.mark.triton
def test_cheri_block_no_grad_matches_grad_cuda_n_filters_128():
	"""Production models default to n_filters=128 (hidden=256). Verify the
	inference path holds parity at the actual deployment width, since
	autotuned kernels behave differently across shapes."""

	torch.manual_seed(0)
	block = CheriBlock(n_filters=128, dilation=4).cuda()
	x = torch.randn(2, 256, 128, device='cuda')

	y_grad = block(x)
	with torch.no_grad():
		y_nograd = block(x)

	diff = (y_grad - y_nograd).abs().max().item()
	assert diff <= 1e-4, f"max-abs-diff={diff}"


def _made_in_inference_mode():
	"""A model made in inference mode, and the same one made without it."""

	kwargs = dict(n_filters=16, n_layers=2, compile=False, verbose=False,
		random_state=0)
	with torch.inference_mode():
		model = Cherimoya(**kwargs)
	return model, Cherimoya(**kwargs)


def _two_sequences(device="cpu"):
	X = torch.zeros(2, 4, 2114, device=device)
	X[0, 1], X[1, 2, ::2] = 1, 1
	return X


@pytest.mark.parametrize("run_in", [torch.no_grad, torch.inference_mode])
@pytest.mark.parametrize("wrapped", [False, True])
def test_a_model_made_in_inference_mode_and_converted(run_in, wrapped):
	"""Converted to float64 and back, itself or as a part of another module."""

	model, expected = _made_in_inference_mode()
	module = torch.nn.Sequential(model) if wrapped else model
	module.double().float().eval()
	X = _two_sequences()
	with run_in():
		y = model(X)
	with torch.no_grad():
		for y_, expected_ in zip(y, expected.eval()(X)):
			assert torch.equal(y_, expected_)


def test_a_model_made_in_inference_mode_and_converted_can_train():
	model, expected = _made_in_inference_mode()
	models = model.double().float(), expected
	X = _two_sequences()
	for m in models:
		profile, logcounts = m.train()(X)
		(profile.square().mean() + logcounts.sum()).backward()
		torch.optim.SGD(m.parameters(), lr=0.01).step()
	for w, w_ in zip(*(m.parameters() for m in models)):
		# The loss does not use the parameters that weight the two losses.
		assert w.requires_grad and (w.grad is None) == (w_.grad is None)
		assert w.grad is None or torch.equal(w.grad, w_.grad)
		assert torch.equal(w, w_)


def test_a_model_converted_in_inference_mode():
	"""Its weights stay inference tensors, as PyTorch makes them."""

	model, expected = _made_in_inference_mode()
	X = _two_sequences()
	with torch.inference_mode():
		y = model.double().float().eval()(X)
		assert all(w.is_inference() for w in model.parameters())
	with torch.no_grad():
		for y_, expected_ in zip(y, expected.eval()(X)):
			assert torch.equal(y_, expected_)


def test_a_block_made_in_inference_mode_and_converted():
	with torch.inference_mode():
		block = CheriBlock(n_filters=8, dilation=2)
	block.double().eval()
	x = torch.randn(2, 64, 8, dtype=torch.float64)
	with torch.no_grad():
		assert torch.isfinite(block(x)).all()


def test_a_conversion_keeps_the_parameters():
	"""An optimizer made before the conversion still holds them."""

	model = Cherimoya(n_filters=16, n_layers=2, compile=False, verbose=False)
	before = list(model.parameters())
	model.double()
	assert all(a is b for a, b in zip(before, model.parameters()))


@pytest.mark.cuda
@pytest.mark.triton
def test_a_model_made_in_inference_mode_and_moved_cuda():
	model, expected = _made_in_inference_mode()
	model, expected = model.cuda().eval(), expected.cuda().eval()
	X = _two_sequences("cuda")
	with torch.no_grad():
		for y, expected_ in zip(model(X), expected(X)):
			assert torch.equal(y, expected_)


@pytest.mark.cuda
@pytest.mark.triton
def test_cheri_block_load_state_dict_invalidates_cache_cuda():
	"""GPU version of the load_state_dict cache-invalidation check. A
	bf16 weight cache keyed by Parameter identity *and* `_version` is
	the standard trap here — `load_state_dict` does in-place copies
	which bump `_version` but not `id`."""

	torch.manual_seed(0)
	block_a = CheriBlock(n_filters=32, dilation=2).cuda().eval()
	torch.manual_seed(1)
	block_b = CheriBlock(n_filters=32, dilation=2).cuda().eval()
	x = torch.randn(2, 128, 32, device='cuda')

	with torch.no_grad():
		_ = block_a(x)
		y_b = block_b(x)

	block_a.load_state_dict(block_b.state_dict())

	with torch.no_grad():
		y_a_after = block_a(x)

	diff = (y_a_after - y_b).abs().max().item()
	assert diff <= 1e-4, f"cache not invalidated by load_state_dict; diff={diff}"


@pytest.mark.cuda
@pytest.mark.triton
def test_cheri_block_in_place_update_invalidates_cache_cuda():
	"""GPU version of the in-place update cache-invalidation check. In
	eval mode, so that the megakernel reads the cached weight casts."""

	torch.manual_seed(0)
	block = CheriBlock(n_filters=32, dilation=2).cuda().eval()
	x = torch.randn(2, 128, 32, device='cuda')

	with torch.no_grad():
		y_before = block(x)
		block.linear1.weight.mul_(0.5)
		block.linear2.weight.mul_(0.5)
		y_after = block(x)

	assert not torch.allclose(y_after, y_before, atol=1e-3)


@pytest.mark.cuda
@pytest.mark.triton
def test_cheri_block_triton_backward_matches_cpu_autograd():
	"""The Triton _bwd_* kernels (which produced every gradient in every
	existing trained checkpoint) must agree with the CPU autograd
	reference. This is the canonical regression guard for the training
	backward path — divergence means the gradient signal that trained
	deployed models cannot be reproduced.

	Tolerance budget: importing cherimoya sets
	`torch.set_float32_matmul_precision('high')`, so the linear1/linear2
	backward on GPU uses TF32 matmul (~1e-3 precision). That noise
	propagates through to dy entering the conv+norm bwd, pushing the
	realistic floor for conv_weight grad to ~5e-4 relative.

	There is no warmup: the backward kernel declares `restore_value` for
	the buffer its autotune trials overwrite, so the first call, which
	autotunes, must already return the right gradient.
	"""

	torch.manual_seed(0)
	cpu_block = CheriBlock(n_filters=32, dilation=2)
	gpu_block = CheriBlock(n_filters=32, dilation=2).cuda()
	gpu_block.load_state_dict(cpu_block.state_dict())

	x_cpu = torch.randn(2, 128, 32, requires_grad=True)
	x_gpu = x_cpu.detach().cuda().requires_grad_(True)

	y_cpu = cpu_block(x_cpu)
	y_gpu = gpu_block(x_gpu)

	y_cpu.sum().backward()
	y_gpu.sum().backward()

	assert torch.allclose(y_cpu, y_gpu.cpu(), atol=1e-4, rtol=1e-4)

	assert torch.allclose(cpu_block.linear1.weight.grad,
		gpu_block.linear1.weight.grad.cpu(), atol=1e-3, rtol=1e-3), \
		"linear1 grad diverged"
	assert torch.allclose(cpu_block.linear2.weight.grad,
		gpu_block.linear2.weight.grad.cpu(), atol=1e-3, rtol=1e-3), \
		"linear2 grad diverged"
	assert torch.allclose(cpu_block.conv.conv_weight.grad,
		gpu_block.conv.conv_weight.grad.cpu(), atol=1e-3, rtol=1e-3), \
		"conv_weight grad diverged"
	assert torch.allclose(x_cpu.grad, x_gpu.grad.cpu(),
		atol=1e-3, rtol=1e-3), "input grad diverged"


@pytest.mark.cuda
@pytest.mark.triton
def test_inference_megakernel_matches_cpu_fallback():
	"""The new fused inference megakernel must produce outputs that
	agree with the pure-PyTorch CPU fallback up to bf16-dot precision.
	CPU vs CUDA-no_grad is the strongest possible forward-parity check
	because the two implementations share no kernel code at all — any
	algorithmic bug in the megakernel surfaces here."""

	torch.manual_seed(0)
	cpu_block = CheriBlock(n_filters=32, dilation=2)
	gpu_block = CheriBlock(n_filters=32, dilation=2).cuda()
	gpu_block.load_state_dict(cpu_block.state_dict())

	x = torch.randn(2, 128, 32)

	with torch.no_grad():
		y_cpu = cpu_block(x)
		y_gpu = gpu_block(x.cuda())

	diff = (y_cpu - y_gpu.cpu()).abs().max().item()
	assert diff <= 1e-2, f"CPU vs CUDA-megakernel max-abs-diff={diff:.3e}"


@pytest.mark.cuda
@pytest.mark.triton
def test_inference_megakernel_matches_previous_triton_forward():
	"""The new inference megakernel must agree with the existing Triton
	fwd kernel (called via FusedDilatedConvNormFunc through the training
	path) when applied to the same weights. Two separate block instances
	are used so any weight-cache interaction in a single block is ruled
	out — this isolates the kernel comparison from path-selection
	plumbing."""

	torch.manual_seed(0)
	block_grad = CheriBlock(n_filters=32, dilation=2).cuda()
	block_nograd = CheriBlock(n_filters=32, dilation=2).cuda()
	block_nograd.load_state_dict(block_grad.state_dict())

	x = torch.randn(2, 128, 32, device='cuda')

	y_train = block_grad(x)
	with torch.no_grad():
		y_inf = block_nograd(x)

	diff = (y_train - y_inf).abs().max().item()
	assert diff <= 1e-2, \
		f"training-Triton vs inference-megakernel max-abs-diff={diff:.3e}"


@pytest.mark.cuda
@pytest.mark.triton
def test_inference_megakernel_zero_linears_is_identity():
	"""Fixed-value test that does not depend on either kernel's
	precision: with both MLP weights set to zero, the block must reduce
	to X -> X exactly (zero dot anything is zero even in bf16; accum
	stays zero; residual passes through bit-identically)."""

	block = CheriBlock(n_filters=32, dilation=2).cuda()
	with torch.no_grad():
		block.linear1.weight.zero_()
		block.linear2.weight.zero_()

	x = torch.randn(2, 128, 32, device='cuda')
	with torch.no_grad():
		y = block(x)

	assert torch.equal(y, x), \
		f"zero-MLP path not bit-identical; diff={(y - x).abs().max().item()}"


@pytest.mark.cuda
@pytest.mark.triton
@pytest.mark.parametrize("n_filters,expansion", [(8, 1), (16, 1)])
def test_cheri_block_small_hidden_no_grad_matches_grad_cuda(n_filters, expansion):
	"""When the inference fast path's shape constraints aren't met (e.g.,
	hidden % 16 != 0), the block must fall back to a path that is
	numerically equivalent to the grad-enabled forward — not raise, not
	degrade silently."""

	block = CheriBlock(n_filters=n_filters, dilation=1,
		expansion=expansion).cuda()
	x = torch.randn(2, 64, n_filters, device='cuda')

	y_grad = block(x)
	with torch.no_grad():
		y_nograd = block(x)

	diff = (y_grad - y_nograd).abs().max().item()
	assert diff <= 1e-4, f"fallback path diverged: diff={diff}"


# --------- FusedDilatedConvNorm module wrapper -----------------------------

def test_fused_module_matches_raw_function():
	"""The wrapper must add module dispatch and nothing else — the
	output has to be bit-identical to calling the function directly."""

	torch.manual_seed(0)
	mod = FusedDilatedConvNorm(n_filters=8, dilation=2)
	x = torch.randn(2, 64, 8)

	y_mod = mod(x)
	y_fn = fused_dilated_conv_norm(x, mod.conv_weight, mod.dilation)

	assert torch.equal(y_mod, y_fn), \
		f"wrapper diverged; diff={(y_mod - y_fn).abs().max().item()}"


def test_fused_module_registers_conv_weight_as_parameter():
	"""The depthwise weight must remain a trainable Parameter after
	moving onto the submodule, with its original (3, C) shape."""

	mod = FusedDilatedConvNorm(n_filters=16, dilation=1)

	assert isinstance(mod.conv_weight, torch.nn.Parameter)
	assert mod.conv_weight.shape == (3, 16)
	assert mod.conv_weight.requires_grad
	assert [n for n, _ in mod.named_parameters()] == ['conv_weight']


def test_fused_module_rejects_wrong_rank_and_channels():
	"""The asserts in `forward` should catch mis-shaped inputs rather
	than letting them reach the kernel."""

	mod = FusedDilatedConvNorm(n_filters=8, dilation=1)

	with pytest.raises(AssertionError):
		mod(torch.randn(64, 8))

	with pytest.raises(AssertionError):
		mod(torch.randn(2, 64, 4))


def test_fused_module_is_differentiable():
	"""Gradients must flow to both the input and the conv weight —
	the wrapper must not detach anything."""

	mod = FusedDilatedConvNorm(n_filters=8, dilation=2)
	x = torch.randn(2, 32, 8, requires_grad=True)

	mod(x).sum().backward()

	assert x.grad is not None and torch.isfinite(x.grad).all()
	assert mod.conv_weight.grad is not None
	assert torch.isfinite(mod.conv_weight.grad).all()


def _gradient_penalty(function, inputs):
	"""The gradient of the squared norm of a gradient, in the inputs."""

	grads = torch.autograd.grad(function(*inputs).square().sum(), inputs,
		create_graph=True)
	return torch.autograd.grad(sum(g.square().sum() for g in grads), inputs)


def test_second_derivatives_are_correct_on_cpu():
	def reference(x, w):
		y = torch.nn.functional.pad(x, (0, 0, 2, 2))
		y = w[0] * y[:, :-4] + w[1] * x + w[2] * y[:, 4:]
		mean = y.mean(dim=(1, 2), keepdim=True)
		var = y.var(dim=(1, 2), keepdim=True, unbiased=False)
		return (y - mean) / (var + 1e-3).sqrt()

	x, w, dilation = _make_inputs()
	inputs = [t.requires_grad_() for t in (x, w)]
	doubles = [t.detach().double().requires_grad_() for t in (x, w)]
	grads = _gradient_penalty(
		lambda x, w: fused_dilated_conv_norm(x, w, dilation).sin(), inputs)
	expected = _gradient_penalty(lambda x, w: reference(x, w).sin(), doubles)
	for a, b in zip(grads, expected):
		assert (a.double() - b).norm() < 1e-4 * b.norm()


@pytest.mark.cuda
@pytest.mark.triton
@pytest.mark.parametrize("n_filters", [8, 64, 320])
@pytest.mark.parametrize("training", [True, False])
def test_second_derivatives_raise_on_cuda(n_filters, training):
	block = CheriBlock(n_filters, 2).cuda().train(training)
	x = torch.randn(2, 96, n_filters, device="cuda", requires_grad=True)
	inputs = [x, *block.parameters()]

	expected = torch.autograd.grad(block(x).square().sum(), inputs)
	grads = torch.autograd.grad(block(x).square().sum(), inputs,
		create_graph=True)
	assert all(torch.equal(a, b) for a, b in zip(grads, expected))

	penalty = sum(g.square().sum() for g in grads)
	with pytest.raises(RuntimeError, match="second derivatives"):
		penalty.backward(retain_graph=True)
	for tensor in inputs:
		with pytest.raises(RuntimeError, match="second derivatives"):
			torch.autograd.grad(penalty, tensor, retain_graph=True)


@pytest.mark.cuda
@pytest.mark.triton
@pytest.mark.parametrize("training", [True, False])
def test_second_derivatives_of_a_model_raise_on_cuda(training):
	model = Cherimoya(n_filters=64, n_layers=2, signal_groups=[1], trimming=50,
		compile=False, verbose=False).cuda().train(training)
	X = torch.rand(2, 4, 300, device="cuda")
	model(X)[0].sum().backward()
	params = [p for p in model.parameters() if p.grad is not None]
	loss = model(X)[0].square().sum()
	grads = torch.autograd.grad(loss, params, create_graph=True)
	penalty = sum(g.square().sum() for g in grads)
	for param in params:
		with pytest.raises(RuntimeError, match="second derivatives"):
			torch.autograd.grad(penalty, param, retain_graph=True)


def test_cheri_block_exposes_fused_module_as_child():
	"""DeepLIFT finds hook targets by walking `named_modules`. If the
	fused op is not a registered child of the block, an attribution run
	silently falls back to plain autograd for that op."""

	block = CheriBlock(n_filters=16, dilation=2)

	assert isinstance(block.conv, FusedDilatedConvNorm)

	found = [m for m in block.modules()
		if isinstance(m, FusedDilatedConvNorm)]
	assert len(found) == 1, "expected exactly one fused node in the tree"

	assert dict(block.named_modules())['conv'] is block.conv


def test_cheri_block_conv_weight_registered_under_submodule():
	"""The live parameter must sit on the submodule, even though the
	serialized form keeps the historical name."""

	block = CheriBlock(n_filters=16, dilation=2)
	names = [n for n, _ in block.named_parameters()]

	assert 'conv.conv_weight' in names
	assert 'conv_weight' not in names


def test_cheri_block_forward_uses_the_fused_submodule():
	"""A hook on `block.conv` must actually fire during the grad-enabled
	forward. This is precisely what DeepLIFT relies on."""

	block = CheriBlock(n_filters=16, dilation=2)
	x = torch.randn(2, 64, 16)

	calls = []
	block.conv.register_forward_hook(
		lambda mod, inp, out: calls.append(out.shape))

	block(x)

	assert len(calls) == 1, f"fused submodule hook fired {len(calls)} times"
	assert calls[0] == x.shape


@pytest.mark.cuda
@pytest.mark.triton
def test_fused_submodule_hook_skipped_by_inference_path_cuda():
	"""Document the one place the submodule is bypassed.

	The megakernel calls the fused op directly instead of going through
	``self.conv``, so a hook on the submodule does not fire under
	``no_grad`` on CUDA. Attribution is unaffected — DeepLIFT needs
	gradients and so takes the training path, which is asserted here
	alongside — but anyone hooking the block to capture activations at
	inference would otherwise get silence and no explanation."""

	block = CheriBlock(n_filters=16, dilation=2).cuda().eval()
	x = torch.randn(2, 64, 16, device='cuda')

	calls = []
	block.conv.register_forward_hook(lambda mod, inp, out: calls.append(1))

	with torch.no_grad():
		assert block._can_use_inference_path(x), \
			"megakernel did not dispatch; this test proves nothing"
		block(x)

	assert calls == [], "megakernel unexpectedly routed through self.conv"

	block(x)
	assert len(calls) == 1, f"training path hook fired {len(calls)} times"


# --------- Checkpoint compatibility (conv_weight <-> conv.conv_weight) ----

LEGACY_KEYS = ['conv_weight', 'linear1.weight', 'linear2.weight']


def _build(nested, seed=0):
	"""A block, or two blocks under a parent, plus the expected key list."""

	torch.manual_seed(seed)
	if not nested:
		return CheriBlock(n_filters=16, dilation=2), LEGACY_KEYS

	parent = torch.nn.Sequential(
		CheriBlock(n_filters=8, dilation=1),
		CheriBlock(n_filters=8, dilation=2),
	)
	keys = ['{}.{}'.format(i, k) for i in range(2) for k in LEGACY_KEYS]
	return parent, keys


def _respell(state_dict, spelling):
	"""Rewrite a saved state dict into one of the accepted spellings.

	``state_dict()`` only ever emits ``legacy``; the others are what a
	naive ``nn.Module`` walk, or a hand-assembled dict, would produce.
	"""

	out = {}
	for key, value in state_dict.items():
		if not key.endswith('conv_weight') or key.endswith('conv.conv_weight'):
			out[key] = value
			continue

		new_key = key[:-len('conv_weight')] + 'conv.conv_weight'
		if spelling == 'legacy':
			out[key] = value
		elif spelling == 'submodule':
			out[new_key] = value
		elif spelling == 'both':
			out[new_key] = value
			out[key] = torch.zeros_like(value)
		else:
			raise ValueError(spelling)

	return out


def _conv_weights(module):
	return [p for n, p in module.named_parameters() if n.endswith('conv_weight')]


@pytest.mark.parametrize("nested", [False, True], ids=["standalone", "nested"])
def test_state_dict_emits_legacy_keys_in_original_order(nested):
	"""The on-disk format is frozen: a checkpoint written today keys the
	depthwise weight exactly as every previously trained model does, in
	the same position, so older installs can still read it."""

	module, expected = _build(nested)

	assert list(module.state_dict().keys()) == expected


@pytest.mark.parametrize("nested", [False, True], ids=["standalone", "nested"])
def test_state_dict_survives_a_trip_through_torch_save(tmp_path, nested):
	"""...including through disk, which is how checkpoints actually
	travel between versions."""

	module, expected = _build(nested)

	path = tmp_path / "block.torch"
	torch.save(module.state_dict(), path)
	loaded = torch.load(path, weights_only=True)

	assert list(loaded.keys()) == expected

	fresh, _ = _build(nested, seed=1)
	fresh.load_state_dict(loaded)

	for restored, original in zip(_conv_weights(fresh), _conv_weights(module)):
		assert torch.equal(restored, original)


@pytest.mark.parametrize("nested", [False, True], ids=["standalone", "nested"])
@pytest.mark.parametrize("spelling", ["legacy", "submodule", "both"])
def test_checkpoint_loads_from_any_spelling(spelling, nested):
	"""Every spelling of the depthwise key must land on the submodule.

	``legacy`` is what pre-refactor checkpoints and this version's own
	``state_dict()`` contain; ``submodule`` is what a bare
	``named_parameters()`` walk produces; ``both`` is a malformed dict
	carrying each, where the submodule key has to win rather than being
	clobbered by the stale one."""

	source, _ = _build(nested)
	state_dict = _respell(source.state_dict(), spelling)

	target, _ = _build(nested, seed=1)
	target.load_state_dict(state_dict, strict=(spelling != 'both'))

	for restored, original in zip(_conv_weights(target), _conv_weights(source)):
		assert torch.equal(restored, original), \
			"{} spelling did not reach the submodule".format(spelling)
		assert not torch.equal(restored, torch.zeros_like(restored))


def test_loaded_checkpoint_reproduces_the_original_output():
	"""The end-to-end consequence: a block restored from a checkpoint
	computes what the block that wrote it computed."""

	torch.manual_seed(0)
	block = CheriBlock(n_filters=16, dilation=2)
	x = torch.randn(2, 64, 16)
	expected = block(x)

	torch.manual_seed(1)
	restored = CheriBlock(n_filters=16, dilation=2)
	restored.load_state_dict(block.state_dict())

	assert torch.allclose(restored(x), expected, atol=1e-6)


@pytest.mark.cuda
@pytest.mark.triton
def test_inference_path_reads_migrated_conv_weight_cuda():
	"""The no_grad fused path reaches for `self.conv.conv_weight`
	directly. Verify it picks up a weight installed via a legacy
	checkpoint, so migration and the fast path agree."""

	torch.manual_seed(0)
	block = CheriBlock(n_filters=16, dilation=2).cuda()
	x = torch.randn(2, 64, 16, device='cuda')

	legacy = {k: v.clone() for k, v in block.state_dict().items()}
	assert 'conv_weight' in legacy

	torch.manual_seed(1)
	restored = CheriBlock(n_filters=16, dilation=2).cuda()
	restored.load_state_dict(legacy)
	restored.eval()

	with torch.no_grad():
		y_restored = restored(x)
	block.eval()
	with torch.no_grad():
		y_expected = block(x)

	diff = (y_restored - y_expected).abs().max().item()
	assert diff <= 1e-4, f"inference path saw a stale weight: diff={diff}"


# --------- conv_weight alias and initialization order --------------------

def test_cheri_block_conv_weight_alias_reads_submodule():
	"""`block.conv_weight` was public API before the refactor. It must
	still resolve, and to the same object rather than a copy."""

	block = CheriBlock(n_filters=16, dilation=2)

	assert block.conv_weight is block.conv.conv_weight
	assert isinstance(block.conv_weight, torch.nn.Parameter)

	assert [n for n, _ in block.named_parameters()] == [
		'conv.conv_weight', 'linear1.weight', 'linear2.weight']


def test_cheri_block_conv_weight_alias_is_read_only():
	"""Assigning through the alias would leave the submodule holding the
	old parameter, so it must fail loudly rather than silently diverge."""

	block = CheriBlock(n_filters=16, dilation=2)
	original = block.conv.conv_weight

	with pytest.raises((AttributeError, KeyError)):
		block.conv_weight = torch.nn.Parameter(torch.zeros(3, 16))

	assert block.conv.conv_weight is original


def test_cheri_block_init_matches_legacy_rng_order():
	"""Initialization must draw from the RNG in the same order as it did
	before `conv_weight` moved onto a submodule, so a given seed rebuilds
	the same block. Values recorded from v0.2.1."""

	torch.manual_seed(0)
	block = CheriBlock(n_filters=8, dilation=1, expansion=2)

	assert_array_almost_equal(block.conv.conv_weight.detach().numpy(), [
		[-0.031542,  0.007219, -0.027066, -0.004142, -0.004975, -0.024640,
		  0.012513, -0.024463],
		[-0.002585, -0.001092,  0.008167,  0.022527,  0.038701,  0.020154,
		  0.020093, -0.008670],
		[-0.024852,  0.025691,  0.004875,  0.010607, -0.000291, -0.044714,
		  0.029321, -0.024381]], 4)

	assert_array_almost_equal(block.linear1.weight.detach().numpy()[0], [
		 0.012885,  0.078600, -0.002488,  0.005907,  0.007653, -0.010994,
		-0.019881,  0.026919], 4)

	assert_array_almost_equal(block.linear2.weight.detach().numpy()[0], [
		 0.006855, -0.032090, -0.011746,  0.012008,  0.008756, -0.001929,
		 0.006605, -0.003750, -0.028541,  0.011851, -0.023164,  0.000715,
		 0.004320, -0.018322,  0.031197, -0.063074], 4)


def test_cheri_block_generator_seeds_initialization():
	"""A seeded generator must fully determine the block's weights. Every
	parameter the block owns is overwritten by a `trunc_normal_` draw, so
	whatever the global RNG was last seeded with is irrelevant."""

	torch.manual_seed(999)
	a = CheriBlock(n_filters=8, dilation=1,
		generator=torch.Generator().manual_seed(7))

	torch.manual_seed(111)
	b = CheriBlock(n_filters=8, dilation=1,
		generator=torch.Generator().manual_seed(7))

	for (name, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
		assert torch.equal(pa, pb), (
			"{} differs between two blocks built from the same generator "
			"seed".format(name))


def test_a_copied_block_does_not_trust_the_weight_cache_of_the_original():
	"""A copy's version counters start again, so as many edits as the original
	had seen would make its cache look current."""

	block = CheriBlock(16, 1)
	with torch.no_grad():
		block.linear1.weight.mul_(2)
		block.linear2.weight.mul_(2)
	block.eval()
	edits = block._weight_versions()

	copied = copy.deepcopy(block)
	with torch.no_grad():
		for weight, n in zip((copied.linear1.weight, copied.linear2.weight),
			edits):
			for _ in range(n):
				weight.add_(1)

	w1, w2 = copied._cast_weights(torch.zeros(1, 8, 16))
	assert torch.equal(w1, copied.linear1.weight.to(torch.bfloat16))
