# cheri.py
# Author: Jacob Schreiber <jmschreiber91@gmail.com>

"""
The Cheri block — Cherimoya's adaptation of the ConvNeXt block to genomics.

Each block performs a 3-tap dilated depthwise convolution fused with a
per-example layer normalization, followed by an MLP expansion path with a
fixed scalar residual scale. The block has four forward implementations,
selected automatically based on input device, mode and grad state:

  1. CPU fallback — pure PyTorch, used whenever the input is on CPU or
     Triton is unavailable. Used in both grad-enabled and no_grad modes
     and is the differentiable reference.

  2. Training Triton path — `FusedDilatedConvNormFunc` fuses the conv
     and per-example layer norm into a custom Triton fwd+bwd kernel; the
     MLP runs as normal PyTorch ops. Used on CUDA whenever gradients are
     required, and is the path every existing trained checkpoint was
     produced through.

  3. Inference megakernel — fuses conv+norm+MLP+residual into two GPU
     passes (no separate per-op launches). Used on CUDA when
     `torch.is_grad_enabled() == False` and `hidden % 16 == 0`. Casts
     the MLP weights to bf16 for fp32 input as a precision/speed tradeoff
     (~2x faster; see below for the measured difference).
     Falls back to the training path when its shape constraints don't
     hold so that any existing model configuration keeps working.

  4. Training function — the whole block as one differentiable function
     (`_block_kernels.py`), used on CUDA in training mode with gradients
     enabled and no hooks. Keeps only the block's input for the backward.

The four paths compute the same function but do not agree bitwise. On
the default 9-layer, 128-filter model over 2114bp, the largest max-abs
difference on the profile logits is 2.5e-04 at fp32 against a logit
scale of 0.73, 5.9e-04 under fp16 autocast and 5.0e-03 under bf16
autocast. `docs/architecture.rst` carries the full table.
"""

import itertools

import torch
import torch.nn.functional as F

from ._autograd import first_derivative_only


try:
	import triton
	import triton.language as tl
	HAS_TRITON = True
except ImportError:
	HAS_TRITON = False


CONV_NORM_EPS = 1e-3


def _cheri_conv(x, w, dilation):
	"""The 3-tap depthwise dilated convolution, without the normalization.

	The convolution half of the fused op, split out so that the Triton
	path's CPU reference and anything that has to reconstruct the conv
	output -- the DeepLIFT rule in `cherimoya.deep_lift_shap` does -- share
	one definition of the weight layout and the padding rather than two
	that can drift apart.

	Parameters
	----------
	x: torch.Tensor, shape=(N, L, C)
		The input tensor, channels last.

	w: torch.Tensor, shape=(3, C)
		Depthwise convolution weights for the left, center, and right taps.

	dilation: int
		Spacing between the three taps. The kernel reads from positions
		(i - dilation, i, i + dilation) for each output position i, with
		zero padding outside the sequence.

	Returns
	-------
	y: torch.Tensor, shape=(N, L, C)
		The convolved tensor, in the same dtype as `x`.
	"""

	weight = w.t().unsqueeze(1).contiguous()
	x_t = x.transpose(1, 2).contiguous()
	y_t = F.conv1d(x_t, weight, padding=dilation, dilation=dilation,
		groups=x.shape[-1])
	return y_t.transpose(1, 2).contiguous()


def _cheri_conv_norm_cpu(x, w, dilation, eps=CONV_NORM_EPS):
	"""Pure PyTorch implementation of the fused dilated conv + norm.

	Performs a 3-tap depthwise dilated convolution followed by a per-example
	layer normalization across the (length, channels) plane. This is the
	fallback used on CPU and on platforms where Triton is unavailable. It
	participates in autograd automatically because it is built from
	standard differentiable PyTorch ops.

	Parameters
	----------
	x: torch.Tensor, shape=(N, L, C)
		The input tensor.

	w: torch.Tensor, shape=(3, C)
		Depthwise convolution weights for the left, center, and right taps.

	dilation: int
		Spacing between the three taps. The kernel reads from positions
		(i - dilation, i, i + dilation) for each output position i, with
		zero padding outside the sequence.

	eps: float, optional
		Numerical-stability constant added to the variance before taking
		the reciprocal square root. Default is 1e-3.

	Returns
	-------
	y: torch.Tensor, shape=(N, L, C)
		The convolved and normalized output, in the same dtype as `x`.
	"""

	N, L, C = x.shape

	y = _cheri_conv(x, w, dilation)

	flat = y.reshape(N, -1).float()
	mean = flat.mean(dim=1, keepdim=True)
	var = flat.var(dim=1, keepdim=True, unbiased=False)
	rstd = (var + eps).rsqrt()
	flat = (flat - mean) * rstd
	return flat.reshape(N, L, C).to(y.dtype)


if HAS_TRITON:
	from . import _conv_norm_kernels
	from ._conv_norm_kernels import _is_h200
	from ._conv_norm_kernels import needs_wide_positions
	from . import _block_kernels

	###
	# FWD-BWD KERNELS FOR TRAINING AND GRADIENTS
	###
	
	def _autotune_configs():
		num_warps = [4, 8, 16]
		num_stages = [2, 3, 4, 5]
		configs = []

		# Launch options, not kernel arguments: in the kwargs dict they are
		# overridden by the Config's own defaults, so every config was the
		# same.
		for num_warp, num_stage in itertools.product(num_warps, num_stages):
			configs.append(triton.Config({}, num_warps=num_warp,
				num_stages=num_stage))

		return configs


	@triton.autotune(
		configs=_autotune_configs(),
		key=['C', 'L']
	)
	@triton.jit
	def _fwd_stats_kernel(
		X_ptr, W_ptr, Y_ptr, Sum_ptr, Sq_sum_ptr,
		stride_xn, num_chunks, dilation,
		L: tl.constexpr,
		C: tl.constexpr,
		BLOCK_C: tl.constexpr,
		BLOCK_L: tl.constexpr
	):
		pid_n = tl.program_id(0).to(tl.int64)
		pid_l = tl.program_id(1)
		offs_c = tl.arange(0, BLOCK_C)[None, :]
		mask_c = offs_c < C

		w_idx = W_ptr + offs_c
		w0 = tl.load(w_idx,       mask=mask_c, other=0.0)
		w1 = tl.load(w_idx + C,   mask=mask_c, other=0.0)
		w2 = tl.load(w_idx + C*2, mask=mask_c, other=0.0)

		l_start = pid_l * BLOCK_L
		offs = l_start + tl.arange(0, BLOCK_L)[:, None]
		offs_l = offs - dilation
		offs_r = offs + dilation

		mask = (offs < L) & mask_c
		mask_l = (offs_l >= 0) & mask
		mask_r = (offs_r < L) & mask

		x_idx = X_ptr + pid_n * stride_xn + offs_c
		x1 = tl.load(x_idx + offs*C,   mask=mask,   other=0.0)
		x0 = tl.load(x_idx + offs_l*C, mask=mask_l, other=0.0)
		x2 = tl.load(x_idx + offs_r*C, mask=mask_r, other=0.0)

		conv = x0*w0 + x1*w1 + x2*w2

		y_idx = Y_ptr + pid_n * stride_xn + offs * C + offs_c
		tl.store(y_idx, conv, mask=mask)

		conv = conv.to(tl.float32)

		block_sum = tl.sum(conv)
		block_sq_sum = tl.sum(conv * conv)

		chunk = pid_n * num_chunks + pid_l
		tl.store(Sum_ptr + chunk, block_sum)
		tl.store(Sq_sum_ptr + chunk, block_sq_sum)


	@triton.jit
	def _fwd_finalize_kernel(
		Sum_ptr, Sq_sum_ptr, Mean_ptr, Rstd_ptr,
		eps,
		L: tl.constexpr,
		C: tl.constexpr,
	):
		pid_n = tl.program_id(0).to(tl.int64)

		running_sum = tl.load(Sum_ptr + pid_n)
		running_sq_sum = tl.load(Sq_sum_ptr + pid_n)

		count = L * C
		mean = running_sum / count
		var = (running_sq_sum / count) - (mean * mean)
		rstd = 1.0 / tl.sqrt(var + eps)

		tl.store(Mean_ptr + pid_n, mean)
		tl.store(Rstd_ptr + pid_n, rstd)


	@triton.jit
	def _fwd_apply_kernel(
		Y_ptr, Mean_ptr, Rstd_ptr,
		stride_yn,
		L: tl.constexpr,
		C: tl.constexpr,
		BLOCK_C: tl.constexpr,
		BLOCK_L: tl.constexpr,
	):
		pid_n = tl.program_id(0).to(tl.int64)
		pid_l = tl.program_id(1)
		offs_c = tl.arange(0, BLOCK_C)[None, :]
		mask_c = offs_c < C

		mean = tl.load(Mean_ptr + pid_n)
		rstd = tl.load(Rstd_ptr + pid_n)

		l_start = pid_l * BLOCK_L
		offs = l_start + tl.arange(0, BLOCK_L)[:, None]
		mask = (offs < L) & mask_c

		y_idx = Y_ptr + pid_n * stride_yn + offs * C + offs_c
		conv = tl.load(y_idx, mask=mask, other=0.0).to(tl.float32)
		x_hat = (conv - mean) * rstd

		tl.store(y_idx, x_hat, mask=mask)


	@triton.autotune(
		configs=_autotune_configs(),
		key=['C', 'L']
	)
	@triton.jit
	def _bwd_stats_kernel(
		dY_ptr, X_ptr, W_ptr, Mean_ptr, Rstd_ptr,
		Conv_ptr, Sum_dy_ptr, Sum_dy_xhat_ptr,
		stride_xn, num_chunks, dilation,
		L: tl.constexpr,
		C: tl.constexpr,
		BLOCK_C: tl.constexpr,
		BLOCK_L: tl.constexpr
	):
		pid_n = tl.program_id(0).to(tl.int64)
		pid_l = tl.program_id(1)
		offs_c = tl.arange(0, BLOCK_C)[None, :]
		mask_c = offs_c < C

		w_idx = W_ptr + offs_c
		w0 = tl.load(w_idx,       mask=mask_c, other=0.0)
		w1 = tl.load(w_idx + C,   mask=mask_c, other=0.0)
		w2 = tl.load(w_idx + C*2, mask=mask_c, other=0.0)

		mean = tl.load(Mean_ptr + pid_n)
		rstd = tl.load(Rstd_ptr + pid_n)

		l_start = pid_l * BLOCK_L
		offs = l_start + tl.arange(0, BLOCK_L)[:, None]
		offs_l = offs - dilation
		offs_r = offs + dilation

		mask = (offs < L) & mask_c
		mask_l = (offs_l >= 0) & mask
		mask_r = (offs_r < L) & mask

		x_idx = X_ptr + pid_n * stride_xn + offs_c
		x0 = tl.load(x_idx + offs_l*C, mask=mask_l, other=0.0)
		x1 = tl.load(x_idx + offs*C,   mask=mask,   other=0.0)
		x2 = tl.load(x_idx + offs_r*C, mask=mask_r, other=0.0)

		conv = x0*w0 + x1*w1 + x2*w2

		conv_idx = Conv_ptr + pid_n * stride_xn + offs * C + offs_c
		tl.store(conv_idx, conv, mask=mask)

		x_hat = (conv.to(tl.float32) - mean) * rstd

		dy_idx = dY_ptr + pid_n * stride_xn + offs * C + offs_c
		dy = tl.load(dy_idx, mask=mask, other=0.0).to(tl.float32)

		chunk = pid_n * num_chunks + pid_l
		tl.store(Sum_dy_ptr + chunk, tl.sum(dy))
		tl.store(Sum_dy_xhat_ptr + chunk, tl.sum(dy * x_hat))


	# `restore_value` is required, not an optimization: this kernel
	# writes `d_conv` back over the `conv` it reads, so it is not
	# idempotent and autotune's repeated benchmark trials would each
	# read the previous one's output.
	@triton.autotune(
		configs=_autotune_configs(),
		key=['C', 'L'],
		restore_value=['Conv_ptr']
	)
	@triton.jit
	def _bwd_apply_kernel(
		dY_ptr, X_ptr, Mean_ptr, Rstd_ptr,
		Sum_dy_ptr, Sum_dy_xhat_ptr,
		Conv_ptr, dW_ptr,
		stride_xn, num_chunks, dilation,
		L: tl.constexpr,
		C: tl.constexpr,
		BLOCK_C: tl.constexpr,
		BLOCK_L: tl.constexpr
	):
		pid_n = tl.program_id(0).to(tl.int64)
		pid_l = tl.program_id(1)
		offs_c = tl.arange(0, BLOCK_C)[None, :]
		mask_c = offs_c < C

		mean = tl.load(Mean_ptr + pid_n)
		rstd = tl.load(Rstd_ptr + pid_n)

		sum_dy_val = tl.load(Sum_dy_ptr + pid_n)
		sum_dy_xhat_val = tl.load(Sum_dy_xhat_ptr + pid_n)
		count = L * C

		l_start = pid_l * BLOCK_L
		offs = l_start + tl.arange(0, BLOCK_L)[:, None]
		offs_l = offs - dilation
		offs_r = offs + dilation
		mask = (offs < L) & mask_c
		mask_l = (offs_l >= 0) & mask
		mask_r = (offs_r < L) & mask

		buf_idx = Conv_ptr + pid_n * stride_xn + offs * C + offs_c
		conv = tl.load(buf_idx, mask=mask, other=0.0).to(tl.float32)
		x_hat = (conv - mean) * rstd

		dy = tl.load(dY_ptr + pid_n * stride_xn + offs * C + offs_c, mask=mask, other=0.0).to(tl.float32)

		d_conv = (rstd / count) * (count * dy - sum_dy_val - x_hat * sum_dy_xhat_val)
		tl.store(buf_idx, d_conv, mask=mask)

		x_idx = X_ptr + pid_n * stride_xn + offs_c
		x0 = tl.load(x_idx + offs_l*C, mask=mask_l, other=0.0).to(tl.float32)
		x1 = tl.load(x_idx + offs*C,   mask=mask,   other=0.0).to(tl.float32)
		x2 = tl.load(x_idx + offs_r*C, mask=mask_r, other=0.0).to(tl.float32)

		dw0 = tl.sum(d_conv * x0, axis=0)[None, :]
		dw1 = tl.sum(d_conv * x1, axis=0)[None, :]
		dw2 = tl.sum(d_conv * x2, axis=0)[None, :]

		dw_idx = dW_ptr + (pid_n * num_chunks + pid_l) * (3 * C) + offs_c
		tl.store(dw_idx,         dw0, mask=mask_c)
		tl.store(dw_idx + C,     dw1, mask=mask_c)
		tl.store(dw_idx + 2 * C, dw2, mask=mask_c)


	@triton.autotune(
		configs=_autotune_configs(),
		key=['C', 'L']
	)
	@triton.jit
	def _bwd_dx_kernel(
		dConv_ptr, W_ptr, dX_ptr,
		stride_xn, dilation,
		L: tl.constexpr,
		C: tl.constexpr,
		BLOCK_C: tl.constexpr,
		BLOCK_L: tl.constexpr
	):
		pid_n = tl.program_id(0).to(tl.int64)
		pid_l = tl.program_id(1)
		offs_c = tl.arange(0, BLOCK_C)[None, :]
		mask_c = offs_c < C

		w_idx = W_ptr + offs_c
		w0 = tl.load(w_idx,       mask=mask_c, other=0.0).to(tl.float32)
		w1 = tl.load(w_idx + C,   mask=mask_c, other=0.0).to(tl.float32)
		w2 = tl.load(w_idx + C*2, mask=mask_c, other=0.0).to(tl.float32)

		l_start = pid_l * BLOCK_L
		offs = l_start + tl.arange(0, BLOCK_L)[:, None]
		offs_p = offs + dilation
		offs_m = offs - dilation
		mask = (offs < L) & mask_c

		dc_base = dConv_ptr + pid_n * stride_xn + offs_c
		dc_c = tl.load(dc_base + offs * C,   mask=mask,                 other=0.0).to(tl.float32)
		dc_p = tl.load(dc_base + offs_p * C, mask=(offs_p < L) & mask,  other=0.0).to(tl.float32)
		dc_m = tl.load(dc_base + offs_m * C, mask=(offs_m >= 0) & mask, other=0.0).to(tl.float32)

		# dx[p] = d_conv[p]*w1 + d_conv[p+d]*w0 + d_conv[p-d]*w2
		dx = dc_c * w1 + dc_p * w0 + dc_m * w2
		tl.store(dX_ptr + pid_n * stride_xn + offs * C + offs_c, dx, mask=mask)


	class FusedDilatedConvNormFunc(torch.autograd.Function):
		"""Triton-backed fused dilated convolution + per-example layer norm.

		Implements the same operation as :func:`_cheri_conv_norm_cpu` but
		uses a custom Triton kernel to fuse the convolution, statistics
		reduction, and normalization steps into a small number of GPU
		passes. Only callable on CUDA tensors.

		Most inputs run the kernels in `_conv_norm_kernels.py`, which are
		not autotuned. For the others, the first call on a given (C, L)
		shape triggers Triton autotune, which makes it slower than the
		calls after it but not less accurate: the backward kernel declares
		``restore_value`` for the scratch buffer it overwrites, so the
		benchmark trials cannot corrupt the gradient it returns. No warmup
		is needed before reading gradients.

		The backward kernels are not themselves differentiable, so a second
		derivative raises an error. The CPU path supports them.
		"""

		@staticmethod
		def forward(ctx, x, w, dilation):
			ctx.dilation = dilation
			ctx.fixed_warps = _conv_norm_kernels.supports(x, w)
			if ctx.fixed_warps:
				y, total = _conv_norm_kernels.forward(x, w, dilation, CONV_NORM_EPS)
				ctx.save_for_backward(x, w, total)
				return y

			N, L, C = x.shape
			BLOCK_C = triton.next_power_of_2(C)
			BLOCK_L = 64
			eps = CONV_NORM_EPS

			NUM_PARTIALS = triton.cdiv(L, BLOCK_L)

			# A sum per chunk, added up in a fixed order below, so that the same
			# input gives the same bits whichever chunk finishes first.
			sum_buf = torch.empty((N, NUM_PARTIALS), dtype=torch.float32, device=x.device)
			sq_sum_buf = torch.empty((N, NUM_PARTIALS), dtype=torch.float32, device=x.device)

			mean = torch.empty((N,), dtype=torch.float32, device=x.device)
			rstd = torch.empty((N,), dtype=torch.float32, device=x.device)

			y = torch.empty_like(x)

			_fwd_stats_kernel[(N, NUM_PARTIALS)](
				x, w, y, sum_buf, sq_sum_buf,
				x.stride(0), NUM_PARTIALS, dilation,
				L, C, BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L
			)

			_fwd_finalize_kernel[(N,)](
				sum_buf.sum(dim=1), sq_sum_buf.sum(dim=1), mean, rstd,
				eps,
				L, C,
			)

			_fwd_apply_kernel[(N, NUM_PARTIALS)](
				y, mean, rstd,
				y.stride(0),
				L, C, BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L
			)

			ctx.save_for_backward(x, w, mean, rstd)
			return y

		@staticmethod
		@first_derivative_only
		def backward(ctx, dy):
			dy = dy.contiguous()

			if ctx.fixed_warps:
				x, w, total = ctx.saved_tensors
				dx, dw = _conv_norm_kernels.backward(dy, x, w, total,
					ctx.dilation, CONV_NORM_EPS)
				return dx, dw, None

			x, w, mean, rstd = ctx.saved_tensors
			N, L, C = x.shape
			BLOCK_C = triton.next_power_of_2(C)
			BLOCK_L = 64

			NUM_CHUNKS = triton.cdiv(L, BLOCK_L)

			sum_dy = torch.empty((N, NUM_CHUNKS), dtype=torch.float32, device=x.device)
			sum_dy_xhat = torch.empty((N, NUM_CHUNKS), dtype=torch.float32, device=x.device)

			buf = torch.empty((N, L, C), dtype=torch.float32, device=x.device)
			dx = torch.empty_like(x)
			dw = torch.empty((N * NUM_CHUNKS, 3 * C), dtype=torch.float32, device=x.device)

			_bwd_stats_kernel[(N, NUM_CHUNKS)](
				dy, x, w, mean, rstd,
				buf, sum_dy, sum_dy_xhat,
				x.stride(0), NUM_CHUNKS, ctx.dilation,
				L, C, BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L
			)

			_bwd_apply_kernel[(N, NUM_CHUNKS)](
				dy, x, mean, rstd,
				sum_dy.sum(dim=1), sum_dy_xhat.sum(dim=1),
				buf, dw,
				x.stride(0), NUM_CHUNKS, ctx.dilation,
				L, C, BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L
			)

			_bwd_dx_kernel[(N, NUM_CHUNKS)](
				buf, w, dx,
				x.stride(0), ctx.dilation,
				L, C, BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L
			)

			dw = dw.view(N * NUM_CHUNKS, 3, C).sum(dim=0)
			return dx.to(x.dtype), dw.to(x.dtype), None


	###
	# FWD-ONLY KERNELS FOR INFERENCE, E.G., SATURATION MUTAGENESIS
	###

	@triton.jit
	def _fwd_inf_gelu(x):
		# gelu(x) = 0.5*x*(1+tanh(u)); 1+tanh(u) = 2/(1+exp(-2u));
		# 2u = 2*sqrt(2/pi)*x*(1+0.044715*x^2). The constants include the
		# log2(e) of an exp2. The square of a reciprocal square root takes
		# fewer instructions than a division, and is 0 where exp2 is inf.
		r = tl.rsqrt(1.0 + tl.exp2(-2.3022082 * x * (1.0 + 0.044715 * x * x)))
		return x * r * r


	@triton.autotune(
		configs=[triton.Config({}, num_warps=nw, num_stages=ns)
		         for nw, ns in itertools.product([4, 8, 16], [2, 3, 4, 5])],
		key=['C', 'L', 'WRITE_Y'],
	)
	@triton.jit
	def _fwd_inf_stats_kernel(
		X_ptr, W_ptr, Y_ptr, Sum_ptr, Sq_ptr,
		stride_xn, dilation,
		NUM_PARTIALS, N,
		L: tl.constexpr,
		C: tl.constexpr,
		BLOCK_C: tl.constexpr,
		BLOCK_L: tl.constexpr,
		WRITE_Y: tl.constexpr,
		WIDE: tl.constexpr,
	):
		pid_l = tl.program_id(0)
		pid_n = tl.program_id(1)
		if WIDE:
			pid_n = pid_n.to(tl.int64)
		offs_c = tl.arange(0, BLOCK_C)[None, :]
		mask_c = offs_c < C

		w_idx = W_ptr + offs_c
		w0 = tl.load(w_idx,       mask=mask_c, other=0.0)
		w1 = tl.load(w_idx + C,   mask=mask_c, other=0.0)
		w2 = tl.load(w_idx + C*2, mask=mask_c, other=0.0)

		offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)[:, None]
		offs_l = offs - dilation
		offs_r = offs + dilation

		mask = (offs < L) & mask_c
		mask_l = (offs_l >= 0) & mask
		mask_r = (offs_r < L) & mask

		x_idx = X_ptr + pid_n * stride_xn + offs_c
		x1 = tl.load(x_idx + offs*C,   mask=mask,   other=0.0)
		x0 = tl.load(x_idx + offs_l*C, mask=mask_l, other=0.0)
		x2 = tl.load(x_idx + offs_r*C, mask=mask_r, other=0.0)

		conv = x0*w0 + x1*w1 + x2*w2

		if WRITE_Y:
			tl.store(Y_ptr + pid_n * stride_xn + offs * C + offs_c, conv, mask=mask)

		conv = conv.to(tl.float32)
		tl.store(Sum_ptr + pid_n * NUM_PARTIALS + pid_l, tl.sum(conv))
		tl.store(Sq_ptr  + pid_n * NUM_PARTIALS + pid_l, tl.sum(conv * conv))


	# Mega-kernel: layer-norm + MLP + residual fused into one M-tile pass.
	# BLOCK_HK must divide H, enforced by a static_assert inside the kernel.
	# We prune the autotune config list per call to drop any BLOCK_HK that
	# does not divide H, so the static_assert can never fire.
	def _fwd_inf_prune_norm_mlp_configs(configs, named_args, **kwargs):
		H = kwargs['H']
		return [c for c in configs if H % c.kwargs['BLOCK_HK'] == 0]


	@triton.autotune(
		configs=[
			triton.Config({'BLOCK_M': bm, 'BLOCK_HK': bhk},
			              num_warps=nw, num_stages=ns)
			for bm, bhk, nw, ns in itertools.product(
				[32, 64, 128], [16, 32, 64], [4, 8], [2, 3, 4])
		],
		key=['C', 'H', 'RECOMPUTE_CONV'],
		prune_configs_by={'early_config_prune': _fwd_inf_prune_norm_mlp_configs},
	)
	@triton.jit
	def _fwd_inf_norm_mlp_kernel(
		Y_ptr, Sum_ptr, Sq_ptr, W1_ptr, W2_ptr, Res_ptr, Out_ptr,
		M, start, n_rows,
		dilation, ConvW_ptr, eps,
		L, NUM_PARTIALS,
		C: tl.constexpr,
		H: tl.constexpr,
		BLOCK_P: tl.constexpr,
		BLOCK_C: tl.constexpr,
		BLOCK_M: tl.constexpr,
		BLOCK_HK: tl.constexpr,
		RECOMPUTE_CONV: tl.constexpr,
		WIDE: tl.constexpr,
	):
		pid_m = tl.program_id(0)
		if WIDE:
			pid_m = pid_m.to(tl.int64)

		# Row m of the output is row `start + m % n_rows` of example
		# `m // n_rows`. A tile's rows can come from several examples.
		offs_o = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
		mask_m = offs_o < M
		n_idx = offs_o // n_rows
		l_idx = start + offs_o - n_idx * n_rows
		offs_m = n_idx * L + l_idx

		offs_c = tl.arange(0, BLOCK_C)
		mask_c = offs_c < C
		offs_hk = tl.arange(0, BLOCK_HK)

		offs_p = tl.arange(0, BLOCK_P)
		mask_p = offs_p < NUM_PARTIALS
		mean = tl.zeros((BLOCK_M,), dtype=tl.float32)
		rstd = tl.zeros((BLOCK_M,), dtype=tl.float32)
		first = pid_m * BLOCK_M // n_rows
		last = (pid_m * BLOCK_M + BLOCK_M - 1) // n_rows
		for n in range(first, last + 1):
			mask_n = mask_p & (n * n_rows < M)
			base = n * NUM_PARTIALS + offs_p
			mu = tl.sum(tl.load(Sum_ptr + base, mask=mask_n, other=0.0)) / (L * C)
			sq = tl.sum(tl.load(Sq_ptr + base, mask=mask_n, other=0.0)) / (L * C)
			mean = tl.where(n_idx == n, mu, mean)
			rstd = tl.where(n_idx == n, 1.0 / tl.sqrt(sq - mu * mu + eps), rstd)

		mask_lc = mask_m[:, None] & mask_c[None, :]
		if RECOMPUTE_CONV:
			# Recompute conv from X (Y_ptr aliases X here) — avoids the
			# y_unnorm DRAM round-trip; X reads are mostly L2 hits from
			# the stats pass.
			w_idx = ConvW_ptr + offs_c
			cw0 = tl.load(w_idx,       mask=mask_c, other=0.0)
			cw1 = tl.load(w_idx + C,   mask=mask_c, other=0.0)
			cw2 = tl.load(w_idx + C*2, mask=mask_c, other=0.0)

			mask_left  = (l_idx >= dilation)[:, None] & mask_lc
			mask_right = (l_idx + dilation < L)[:, None] & mask_lc

			x_base = Y_ptr + offs_c[None, :]
			x_c = tl.load(x_base + offs_m[:, None] * C, mask=mask_lc, other=0.0)
			conv = (x_c * cw1[None, :]).to(tl.float32)
			x_l = tl.load(x_base + (offs_m[:, None] - dilation) * C, mask=mask_left, other=0.0)
			conv += (x_l * cw0[None, :]).to(tl.float32)
			x_r = tl.load(x_base + (offs_m[:, None] + dilation) * C, mask=mask_right, other=0.0)
			conv += (x_r * cw2[None, :]).to(tl.float32)
		else:
			conv = tl.load(Y_ptr + offs_m[:, None] * C + offs_c[None, :],
			                mask=mask_lc, other=0.0).to(tl.float32)

		x_norm = (conv - mean[:, None]) * rstd[:, None]
		x_dot = x_norm.to(W1_ptr.dtype.element_ty)

		# Above 128 filters, the residual and the MLP's output together do not
		# fit in the registers, so the MLP's output is added to the residual.
		res_ptr = (Y_ptr if RECOMPUTE_CONV else Res_ptr) + offs_m[:, None] * C
		if BLOCK_C > 128:
			acc = tl.load(res_ptr + offs_c[None, :], mask=mask_lc,
			              other=0.0).to(tl.float32)
		else:
			acc = tl.zeros((BLOCK_M, BLOCK_C), dtype=tl.float32)

		tl.static_assert(H % BLOCK_HK == 0)
		for h_start in range(0, H, BLOCK_HK):
			hk = h_start + offs_hk
			w1 = tl.load(W1_ptr + hk[None, :] * C + offs_c[:, None],
			             mask=mask_c[:, None], other=0.0)
			w2 = tl.load(W2_ptr + offs_c[None, :] * H + hk[:, None],
			             mask=mask_c[None, :], other=0.0)
			z = tl.dot(x_dot, w1, out_dtype=tl.float32)
			h_post = _fwd_inf_gelu(z).to(W1_ptr.dtype.element_ty)
			acc = tl.dot(h_post, w2, acc, out_dtype=tl.float32)

		out = acc.to(Out_ptr.dtype.element_ty)
		if BLOCK_C <= 128:
			out += tl.load(res_ptr + offs_c[None, :], mask=mask_lc, other=0.0)
		tl.store(Out_ptr + offs_o[:, None] * C + offs_c[None, :],
		         out.to(Out_ptr.dtype.element_ty), mask=mask_lc)


	# --- Host launch helpers for the inference path ---

	# BLOCK_M, BLOCK_HK, num_warps and num_stages of `_fwd_inf_norm_mlp_kernel`
	# on an H200, by RECOMPUTE_CONV and BLOCK_C: the fastest of a sweep, so
	# that the first call does not have to compile and time every setting.
	_FWD_INF_H200_SETTINGS = {
		(False, 64): (64, 64, 4, 2),
		(False, 128): (64, 32, 4, 3),
		(False, 256): (128, 32, 8, 3),
		(True, 64): (64, 64, 4, 2),
		(True, 128): (64, 32, 4, 3),
		(True, 256): (64, 32, 4, 2),
	}

	# The same for a batch of one with more than 128 filters. Its tiles are
	# smaller, since one example does not fill the GPU.
	_FWD_INF_H200_SINGLE_SETTINGS = (32, 64, 4, 3)

	# The kernels without the autotuner. torch.compile cannot trace the
	# attribute lookup.
	_fwd_inf_stats_kernel_fixed = _fwd_inf_stats_kernel.fn
	_fwd_inf_norm_mlp_kernel_fixed = _fwd_inf_norm_mlp_kernel.fn

	def _fwd_inf_run_stats(x, w, dilation, write_y):
		"""3-tap conv + per-N stats. write_y=False skips the y_unnorm
		allocation (the caller's mega-kernel will recompute conv from X)."""

		N, L, C = x.shape
		BLOCK_L = 64
		NUM_PARTIALS = triton.cdiv(L, BLOCK_L)

		sum_buf = torch.empty((N, NUM_PARTIALS), dtype=torch.float32, device=x.device)
		sq_buf  = torch.empty((N, NUM_PARTIALS), dtype=torch.float32, device=x.device)

		if write_y:
			y_dtype = torch.bfloat16 if x.dtype == torch.float32 else x.dtype
			y = torch.empty(x.shape, dtype=y_dtype, device=x.device)
			y_arg = y
		else:
			y, y_arg = None, x

		BLOCK_C = triton.next_power_of_2(C)
		kernel, settings = _fwd_inf_stats_kernel, {}
		if BLOCK_C in (64, 128, 256) and _is_h200(x.device.index):
			kernel = _fwd_inf_stats_kernel_fixed
			settings = dict(num_stages=2,
				num_warps=8 if write_y and BLOCK_C == 256 else 4)

		kernel[(NUM_PARTIALS, N)](
			x, w, y_arg, sum_buf, sq_buf,
			x.stride(0), dilation,
			NUM_PARTIALS, N,
			L, C,
			BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L,
			WRITE_Y=write_y, WIDE=needs_wide_positions(N, L, C), **settings
		)
		return y, sum_buf, sq_buf


	def _fwd_inf_run_norm_mlp(y, sums, squares, x_res, w1, w2, conv_w, dilation,
		recompute_conv, start, end):
		"""Fused (norm + MLP + residual) kernel over the rows
		[start, end) of each example. Autotunes BLOCK_M, BLOCK_HK, num_warps
		and num_stages on (C, H, RECOMPUTE_CONV), except where
		`_FWD_INF_H200_SETTINGS` gives them."""

		N, L, C = x_res.shape
		H = w1.shape[0]
		n_rows = end - start
		NUM_PARTIALS = sums.shape[1]
		out = torch.empty((N, n_rows, C), dtype=x_res.dtype, device=x_res.device)

		BLOCK_C = triton.next_power_of_2(C)
		kernel, settings = _fwd_inf_norm_mlp_kernel, {}
		if _is_h200(x_res.device.index):
			names = 'BLOCK_M', 'BLOCK_HK', 'num_warps', 'num_stages'
			values = _FWD_INF_H200_SETTINGS.get((recompute_conv, BLOCK_C))
			if N == 1 and BLOCK_C == 256:
				values = _FWD_INF_H200_SINGLE_SETTINGS
			if values is not None and H % values[1] == 0:
				kernel = _fwd_inf_norm_mlp_kernel_fixed
				settings = dict(zip(names, values))

		grid = lambda meta: (triton.cdiv(N * n_rows, meta['BLOCK_M']),)
		if settings:
			grid = grid(settings)
		kernel[grid](
			x_res if recompute_conv else y, sums, squares, w1, w2, x_res, out,
			N * n_rows, start, n_rows,
			dilation, conv_w, CONV_NORM_EPS,
			L, NUM_PARTIALS,
			C=C, H=H,
			BLOCK_P=triton.next_power_of_2(NUM_PARTIALS),
			BLOCK_C=BLOCK_C, RECOMPUTE_CONV=recompute_conv,
			WIDE=needs_wide_positions(N, L, C), **settings
		)
		return out


	def _fwd_inf_forward(X, conv_w, dilation, w1, w2, start, end):
		"""Full fused inference forward, of which rows [start, end) of the
		output are computed and returned. Caller must pre-cast w1/w2 to the
		dot dtype and fold residual_scale into w2.

		fp16/bf16: skip y_unnorm materialization (mega kernel recomputes
		           conv).
		fp32:      materialize y as bf16 (3 fp32 X re-reads exceed the
		           savings)."""

		X = X.contiguous()
		recompute_conv = (X.dtype != torch.float32)
		y, sums, squares = _fwd_inf_run_stats(X, conv_w, dilation,
			write_y=not recompute_conv)
		return _fwd_inf_run_norm_mlp(y, sums, squares, X, w1, w2, conv_w,
			dilation, recompute_conv, start, end)


def fused_dilated_conv_norm(x, w, dilation):
	"""Fused 3-tap dilated depthwise conv plus per-example layer norm.

	Dispatches to the Triton kernel when `x` is a CUDA tensor and Triton
	is available, otherwise to a pure-PyTorch fallback. The two
	implementations are numerically equivalent up to floating-point error.

	Parameters
	----------
	x: torch.Tensor, shape=(N, L, C)
		The input tensor.

	w: torch.Tensor, shape=(3, C)
		Depthwise convolution weights for the left, center, and right taps.

	dilation: int
		Spacing between the three taps.

	Returns
	-------
	y: torch.Tensor, shape=(N, L, C)
		The convolved and normalized output.
	"""

	# The kernel indexes memory as contiguous and reads the wrong elements
	# of any other layout. `.contiguous()` is free when it already is.
	if HAS_TRITON and x.is_cuda:
		return FusedDilatedConvNormFunc.apply(x.contiguous(), w, dilation)
	return _cheri_conv_norm_cpu(x, w, dilation)


class FusedDilatedConvNorm(torch.nn.Module):
	"""nn.Module wrapper around the fused dilated conv + per-example norm.

	This wrapper adds only Python-level module dispatch -- the underlying
	kernel and its launches are unchanged, and the op stays fused. Owning
	the operation as a module (rather than calling the autograd Function
	inline) gives attribution methods that walk the module tree, such as
	DeepLIFT, a concrete node to hook or substitute.

	One asymmetry to know about: the inference megakernel computes the
	convolution and normalization itself rather than through this module,
	so hooks registered here fire on the CPU and Triton training paths but
	not under ``no_grad`` on CUDA. Attribution runs need gradients and so always take the training
	path; code capturing activations at inference time does not.

	Parameters
	----------
	n_filters: int
		The number of channels (the C dimension).

	dilation: int
		Spacing between the three taps.
	"""

	def __init__(self, n_filters, dilation):
		super().__init__()
		self.n_filters = n_filters
		self.dilation = dilation

		# Allocated here but *not* initialized here. CheriBlock applies
		# trunc_normal_ after building linear1/linear2 so that the
		# sequence of RNG draws matches pre-submodule versions exactly
		# and a given seed reproduces the same block. Do not fold the
		# init back into this constructor.
		self.conv_weight = torch.nn.Parameter(torch.randn(3, n_filters))

	def forward(self, X):
		assert X.ndim == 3, f"expected (N, L, C), got {tuple(X.shape)}"
		assert X.shape[-1] == self.n_filters, (
			f"channel dim {X.shape[-1]} != n_filters {self.n_filters}")
		return fused_dilated_conv_norm(X, self.conv_weight, self.dilation)


def _has_hooks(modules):
	"""Whether any of the modules has a forward or backward hook."""

	return any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks
		or m._backward_pre_hooks for m in modules)


def _rename_conv_key(module, destination, prefix, _local_metadata):
	"""Emit the depthwise weight under its pre-submodule name.

	The parameter now lives on ``block.conv``, so a naive state dict
	would key it as ``conv.conv_weight``. Thousands of trained models
	and any number of installed copies of this package expect
	``conv_weight``, and a released version reading a checkpoint with
	the new key fails outright rather than degrading. Renaming on the
	way out keeps the on-disk format frozen, so checkpoints stay
	readable in both directions; `CheriBlock._load_from_state_dict`
	handles the other half by accepting either name on the way in.

	The rename rebuilds the dict rather than pop-and-reassign so that
	the key keeps its original position, leaving the serialized key
	order byte-for-byte what it has always been.
	"""

	new_key = prefix + 'conv.conv_weight'
	if new_key not in destination:
		return

	old_key = prefix + 'conv_weight'
	items = [(old_key if k == new_key else k, v)
		for k, v in destination.items()]

	destination.clear()
	destination.update(items)


def _renew_converted_weights(module):
	"""Replace the parameters that a conversion left without a version counter.

	A parameter made under ``torch.inference_mode()`` has no version counter.
	Moving or converting it outside of that mode gives it new memory, after
	which it reports that it is not an inference tensor but still has no
	counter, and views of it raise. A new parameter over the same memory has
	one.
	"""

	for child in module.modules():
		for name, w in child._parameters.items():
			if w is None or w.is_inference():
				continue
			try:
				w._version
			except RuntimeError:
				child._parameters[name] = torch.nn.Parameter(w.data,
					requires_grad=w.requires_grad)


class CheriBlock(torch.nn.Module):
	"""A single Cheri Block.

	The Cheri Block is the core building block of the Cherimoya model. It
	adapts the ConvNeXt block to noisy genomics data, with the goal of
	mixing spatial and channel information cheaply while remaining stable
	to train.

	The block performs the following operations on an input of shape
	(N, L, C):

	1. A 3-tap depthwise dilated convolution that mixes spatial information
	   independently for each channel.
	2. A per-example layer normalization across the (length, channel)
	   plane. The convolution and normalization are fused into one kernel.
	3. A pointwise expansion linear projection from C to ``expansion * C``
	   channels.
	4. A GELU non-linearity.
	5. A pointwise contraction linear projection back to C channels.
	6. A residual connection where the MLP output is scaled by a fixed
	   constant (``residual_scale``) before being added to the input. The
	   small constant keeps the residual path near-identity at
	   initialization, which stabilizes training of deep stacks.

	Forward dispatch
	----------------
	The block selects one of four implementations per forward call:

	* CPU input → pure-PyTorch path (always; differentiable reference).
	* CUDA input + ``torch.is_grad_enabled()`` + training mode → the whole
	  block as one differentiable function (``_block_kernels.BlockFunc``),
	  which keeps only the block's input for the backward. See
	  ``_can_use_training_path``.
	* CUDA input + ``torch.is_grad_enabled()`` otherwise → training Triton
	  path (``FusedDilatedConvNormFunc`` for conv+norm, PyTorch MLP).
	* CUDA input + no_grad + ``expansion * n_filters % 16 == 0`` →
	  fully fused inference megakernel (~2x faster, bf16 MLP dots).
	  Any case that fails these conditions falls back to the training
	  path, so existing model configurations keep working unchanged.

	Existing trained checkpoints are bit-compatible: the init order and
	the forward semantics of the training path are unchanged, and the
	depthwise weight is read and written under its historical
	``conv_weight`` key even though it now lives on the ``conv``
	submodule. The inference megakernel produces outputs that differ
	from the training path by at most ~1.4e-04 max-abs on the default
	model's profile logits at fp32; this drift comes from bf16 weight
	casts in the MLP and is the precision/speed tradeoff documented in
	``_cast_weights``.

	Parameters
	----------
	n_filters: int
		The number of channels (the C dimension).

	dilation: int
		Dilation rate for the depthwise convolution. The kernel reads
		from positions (i - dilation, i, i + dilation) at each output
		position i, with zero padding outside the sequence.

	expansion: int, optional
		The factor by which the inner MLP expands the channel dimension.
		The first projection maps ``n_filters -> expansion * n_filters``
		and the second projects back. Default is 2.

	residual_scale: float, optional
		Fixed scalar applied to the MLP output before it is added back
		to the residual stream. Default is 0.15.

	generator: torch.Generator or None, optional
		The generator to draw the weight initialization from. Every
		parameter the block owns is overwritten by one of the
		``trunc_normal_`` calls below, so passing a seeded generator
		makes the block's initial weights a pure function of that seed
		and independent of the global RNG state. If None, the global
		RNG is used. Default is None.
	"""

	def __init__(self, n_filters, dilation, expansion=2, residual_scale=0.15,
		generator=None):
		super().__init__()
		self.n_filters = n_filters
		self.dilation = dilation
		self.expansion = expansion
		self.residual_scale = residual_scale

		hidden = expansion * n_filters

		self.conv = FusedDilatedConvNorm(n_filters, dilation)
		self.linear1 = torch.nn.Linear(n_filters, hidden, bias=False)
		self.linear2 = torch.nn.Linear(hidden, n_filters, bias=False)
		self.activation = torch.nn.GELU(approximate='tanh')

		torch.nn.init.trunc_normal_(self.conv.conv_weight, std=0.02,
			generator=generator)
		torch.nn.init.trunc_normal_(self.linear1.weight, std=0.02,
			generator=generator)
		torch.nn.init.trunc_normal_(self.linear2.weight, std=0.02,
			generator=generator)

		# Eval-time weight caches, materialized at .eval() time and cleared
		# at .train() time. Non-persistent buffers so they move with
		# .to(device) but stay out of state_dict. The inference megakernel
		# reads these as stable inputs (they live outside the compiled
		# region), avoiding the cudagraph cache-overwrite pattern that an
		# in-graph cache would trigger.
		#   _w1_eval_bf16, _w2_eval_bf16: bf16 casts, used when X is fp32
		#       (megakernel downcasts the MLP dot to bf16 for fp32 input)
		#       or bf16.
		#   _w2_eval_native: linear2.weight * residual_scale at the param's
		#       native dtype, used when X.dtype matches the parameters
		#       (X stays in the native dtype through the MLP). Avoids the
		#       per-call multiply that the inline cast would otherwise do.
		self.register_buffer('_w1_eval_bf16', None, persistent=False)
		self.register_buffer('_w2_eval_bf16', None, persistent=False)
		self.register_buffer('_w2_eval_native', None, persistent=False)

		# A plain attribute, not a buffer: a tuple of ints that must
		# stay out of the state dict.
		self._eval_cache_version = None

		# The tensors behind the three buffers, kept while training so that
		# the next evaluation writes to the same memory. A CUDA graph reads
		# weights at fixed addresses, and `torch.compile` records it again
		# when they move.
		self._eval_memory = None

		# Refresh the eval cache after this block's parameters are
		# loaded directly via load_state_dict (standalone CheriBlock
		# use). When the block is nested inside Cherimoya, the parent's
		# own post-hook handles the refresh after the full recursion.
		def _refresh(m, _keys):
			if not m.training:
				m.train(False)
		self.register_load_state_dict_post_hook(_refresh)

		# Write the depthwise weight out under its historical name so
		# that checkpoints saved here stay readable by installs that
		# predate the FusedDilatedConvNorm submodule. See
		# `_rename_conv_key` for the details.
		self.register_state_dict_post_hook(_rename_conv_key)

	@property
	def conv_weight(self):
		"""The depthwise convolution weight, of shape ``(3, n_filters)``.

		Read-only alias for ``self.conv.conv_weight``. The parameter used
		to live directly on the block and moved onto the
		``FusedDilatedConvNorm`` submodule so that attribution methods
		which walk the module tree have a node to hook. Code that reaches
		for ``block.conv_weight`` keeps working and gets the same object
		back; assign through ``block.conv.conv_weight`` instead.
		"""

		return self.conv.conv_weight

	def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
		"""Load parameters, migrating checkpoints that predate ``self.conv``.

		Older CheriBlocks held the depthwise weight directly on the block
		as ``conv_weight``; it now lives on the ``FusedDilatedConvNorm``
		submodule as ``conv.conv_weight``. Checkpoints are written in the
		old format (see `_rename_conv_key`), so this covers both those and
		any state dict produced by a bare ``named_parameters`` walk.
		"""

		old_key = prefix + 'conv_weight'
		new_key = prefix + 'conv.conv_weight'

		if old_key in state_dict and new_key not in state_dict:
			state_dict[new_key] = state_dict.pop(old_key)

		super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

	def _apply(self, fn, recurse=True):
		"""What ``.to()``, ``.cuda()`` and the like call to convert a module."""

		super()._apply(fn, recurse)
		_renew_converted_weights(self)
		self._eval_memory = None
		return self

	def __setstate__(self, state):
		# The version counters of a copy's weights start again from 0, so later
		# edits could bring them back to the original's and make the cache look
		# current. The empty tuple differs from every value that
		# `_weight_versions` returns, None included.
		super().__setstate__(state)
		self._eval_cache_version = ()

	def train(self, mode=True):
		"""Set training mode and (un)populate the eval-time bf16 cache.

		Entering eval mode materializes bf16 casts of the MLP weights
		so the inference megakernel can read them as stable inputs.
		Entering train mode clears them, but keeps their memory for the
		next time. A ``load_state_dict`` call while in eval mode
		automatically refreshes the cache via the post-hook registered in
		``__init__``.
		"""

		super().train(mode)
		if mode:
			self._w1_eval_bf16 = None
			self._w2_eval_bf16 = None
			self._w2_eval_native = None
			self._eval_cache_version = None
		else:
			with torch.no_grad():
				w2_folded = self.linear2.weight * self.residual_scale
				(self._w1_eval_bf16, self._w2_eval_bf16,
					self._w2_eval_native) = self._in_eval_memory((
					self.linear1.weight.to(torch.bfloat16, copy=True),
					w2_folded.to(torch.bfloat16), w2_folded))
			self._eval_cache_version = self._weight_versions()
		return self

	def _in_eval_memory(self, tensors):
		"""The tensors, copied to the memory of the last evaluation's if it
		fits. Memory from `torch.inference_mode` cannot be written outside of
		it."""

		held = self._eval_memory
		if held is None or any(h.shape != t.shape or h.dtype != t.dtype
				or h.device != t.device or (h.is_inference()
				and not torch.is_inference_mode_enabled())
				for h, t in zip(held, tensors)):
			self._eval_memory = tensors
			return tensors

		for h, t in zip(held, tensors):
			h.copy_(t)
		return held

	def _weight_versions(self):
		"""The version counters of the two weights the cache derives from.

		``Tensor._version`` advances on every in-place write that does
		not go through ``.data`` — an optimizer step, a hand-edited
		weight, an EMA swap — so comparing it is how ``_cast_weights``
		tells a live cache from a stale one. Weights created under
		``torch.inference_mode()`` have no version counter; for them this
		returns None, so the cache counts as current, and an in-place edit
		made inside inference mode is not seen.
		"""

		w1, w2 = self.linear1.weight, self.linear2.weight
		if w1.is_inference() or w2.is_inference():
			return None
		return (w1._version, w2._version)

	def _can_use_inference_path(self, X):
		"""Return True iff the no_grad fused inference kernel can be used
		for this input. Requires CUDA + Triton, gradients to be disabled,
		the MLP hidden width to be a multiple of 16 (the smallest BLOCK_HK
		value the kernel autotunes over), and at least 16 filters (Triton's
		smallest reduction width for a dot). Any other case falls back to
		the existing path, which is bit-identical to before."""

		hidden = self.expansion * self.n_filters
		return (HAS_TRITON
			and X.is_cuda
			and not torch.is_grad_enabled()
			and hidden % 16 == 0
			and self.n_filters >= 16)

	def _can_use_training_path(self, X):
		"""Return True iff the block runs as one differentiable function.

		That function computes the same terms as the module path and adds
		some of them up in another order, so the two differ by
		floating-point rounding. It keeps no intermediate tensor and calls
		none of the submodules, so it is only used in training mode, with
		gradients enabled, and when no submodule has a hook or has been
		replaced by another type. The GPU and the shape of the input decide
		the rest, in `_block_kernels.supports`."""

		return (HAS_TRITON
			and self.training
			and torch.is_grad_enabled()
			and type(self.conv) is FusedDilatedConvNorm
			and type(self.linear1) is torch.nn.Linear
			and type(self.linear2) is torch.nn.Linear
			and type(self.activation) is torch.nn.GELU
			and self.activation.approximate == 'tanh'
			and not _has_hooks(self.children())
			and self.linear1.bias is None and self.linear2.bias is None
			and _block_kernels.supports(X, self.conv.conv_weight,
				self.linear1.weight))

	def _forward_training(self, X, start, end):
		"""Rows [start, end) of the block's output, as one function."""

		return _block_kernels.BlockFunc.apply(X.contiguous(),
			self.conv.conv_weight, self.linear1.weight, self.linear2.weight,
			self.dilation, self.residual_scale, CONV_NORM_EPS, start, end)

	def _forward_inference(self, X, start, end):
		"""Rows [start, end) of the output, from the inference kernels."""

		w1, w2 = self._cast_weights(X)
		return _fwd_inf_forward(X, self.conv.conv_weight, self.dilation, w1, w2,
			start, end)

	def _cast_weights(self, X):
		"""Return the MLP weights cast to the dot dtype, with
		residual_scale folded into the second weight.

		In eval mode the cast is precomputed at ``train(False)`` time and
		read from a non-persistent buffer — the tensors live outside the
		compiled region so they survive cudagraph replays. Two cache
		entries cover the common cases:

		- fp32 or bf16 input (bf16 dot): returns the bf16 casts.
		- input dtype matches param dtype (e.g. bf16 model + bf16 input):
		  returns the parameter directly for w1 and the precomputed
		  residual-folded buffer for w2.

		Any other case falls back to an inline cast, and so does a cache
		whose parameters have been written since it was built — which
		would otherwise put the MLP on one snapshot of the weights and
		the depthwise convolution, read live, on another. Call
		``.eval()`` again to rebuild the cache and get the fast path
		back; ``Cherimoya.forward`` does this for its blocks before
		every call. Under ``torch.compile`` the check is skipped and
		the cache is trusted, so a block compiled on its own does not
		see in-place weight writes made after ``.eval()``.

		For fp32 input we downcast to bf16: roughly 2x dot throughput on
		Hopper at the cost of ~1.4e-04 max-abs on the default model's
		profile logits versus the training path, against a logit scale
		of 0.73."""

		# Under torch.compile the version check is skipped: dynamo reads
		# `_version` as a data-dependent value and breaks the graph on
		# the comparison, which inside the block loop of
		# `Cherimoya._forward_impl` sends the whole forward to eager.
		# `Cherimoya.forward` rebuilds stale caches before entering the
		# compiled region instead.
		fresh = torch.compiler.is_compiling() or (
			self._eval_cache_version is not None
			and self._eval_cache_version == self._weight_versions())

		if (X.dtype in (torch.float32, torch.bfloat16) and fresh
			and self._w1_eval_bf16 is not None):
			return self._w1_eval_bf16, self._w2_eval_bf16

		if (self._w2_eval_native is not None and fresh
			and X.dtype == self.linear1.weight.dtype):
			return self.linear1.weight, self._w2_eval_native

		dt = torch.bfloat16 if X.dtype == torch.float32 else X.dtype
		w1 = self.linear1.weight.to(dt)
		w2 = (self.linear2.weight * self.residual_scale).to(dt)
		return w1, w2

	def forward(self, X):
		"""Run the block on an input of shape (N, L, C)."""

		if self._can_use_inference_path(X):
			return self._forward_inference(X, 0, X.shape[1])

		if self._can_use_training_path(X):
			return self._forward_training(X, 0, X.shape[1])

		X_conv = self.conv(X)
		X_mlp = self.linear2(self.activation(self.linear1(X_conv)))
		return X + X_mlp * self.residual_scale
