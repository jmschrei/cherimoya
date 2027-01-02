# cheri.py
# Author: Jacob Schreiber <jmschreiber91@gmail.com>

"""
The Cheri block, an adaptation of the ConvNeXt block to genomics.

A block has four implementations of one function, and picks one from the
device, the mode and whether gradients are enabled; see :class:`CheriBlock`.
They differ by rounding, by the amounts in `docs/architecture.rst`.
"""

import itertools

import torch
import torch.nn.functional as F

from ._autograd import first_derivative_only
from ._utils import _has_hooks


try:
	import triton
	import triton.language as tl
	HAS_TRITON = True
except ImportError:
	HAS_TRITON = False


CONV_NORM_EPS = 1e-3


def _cheri_conv(x, w, dilation):
	"""The 3-tap depthwise dilated convolution of (N, L, C), zero padded.

	The CPU path and the DeepLIFT rule in `cherimoya.deep_lift_shap` share it."""

	weight = w.t().unsqueeze(1).contiguous()
	x_t = x.transpose(1, 2).contiguous()
	y_t = F.conv1d(x_t, weight, padding=dilation, dilation=dilation,
		groups=x.shape[-1])
	return y_t.transpose(1, 2).contiguous()


def _cheri_conv_norm_cpu(x, w, dilation, eps=CONV_NORM_EPS):
	"""The PyTorch implementation of `fused_dilated_conv_norm`, for the CPU and
	for machines without Triton."""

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
	from ._block_kernels import _gelu

	###
	# FWD-BWD KERNELS FOR TRAINING AND GRADIENTS
	###
	
	def _autotune_configs():
		num_warps = [4, 8, 16]
		num_stages = [2, 3, 4, 5]
		configs = []

		# Launch options go outside the dict of kernel arguments, where the
		# Config's own defaults would override them.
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


	# `restore_value` is required: this kernel writes `d_conv` over the `conv`
	# it reads, so each of autotune's benchmark trials would otherwise read the
	# output of the one before.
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
		"""The fused dilated convolution and per-example layer norm, in Triton.

		It computes what :func:`_cheri_conv_norm_cpu` does and takes only CUDA
		tensors. Most inputs run the kernels in `_conv_norm_kernels.py`, which
		are not autotuned. For the others, the first call on each (C, L) shape
		is slower, because Triton times its settings, but it returns correct
		values and gradients, so no warmup is needed.

		A second derivative raises an error. The CPU path supports them.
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


	# The layer norm, MLP and residual in one pass over tiles of positions.
	# BLOCK_HK must divide H, which the kernel asserts, so the settings where it
	# does not are dropped before autotuning.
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
			# Recompute the convolution from X, which Y_ptr is here, rather than
			# read a stored one from memory. The reads of X are mostly L2 hits
			# after the stats pass.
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
			h_post = _gelu(z).to(W1_ptr.dtype.element_ty)
			acc = tl.dot(h_post, w2, acc, out_dtype=tl.float32)

		out = acc.to(Out_ptr.dtype.element_ty)
		if BLOCK_C <= 128:
			out += tl.load(res_ptr + offs_c[None, :], mask=mask_lc, other=0.0)
		tl.store(Out_ptr + offs_o[:, None] * C + offs_c[None, :],
		         out.to(Out_ptr.dtype.element_ty), mask=mask_lc)


	# Launch helpers for the inference path.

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
		"""The 3-tap convolution and the sums of each example's chunks. Without
		`write_y` the convolution is not stored, and the next kernel computes it
		again from X."""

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
		"""The norm, MLP and residual over the rows [start, end) of each example.
		Autotuned on (C, H, RECOMPUTE_CONV), except where
		`_FWD_INF_H200_SETTINGS` gives the settings."""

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
		"""Rows [start, end) of a block's output. `w1` and `w2` are already in the
		dtype of the matrix products, with residual_scale folded into `w2`.

		For fp16 and bf16 the convolution is computed twice rather than stored.
		For fp32 it is stored as bf16, since reading X three more times costs more
		than that saves."""

		X = X.contiguous()
		recompute_conv = (X.dtype != torch.float32)
		y, sums, squares = _fwd_inf_run_stats(X, conv_w, dilation,
			write_y=not recompute_conv)
		return _fwd_inf_run_norm_mlp(y, sums, squares, X, w1, w2, conv_w,
			dilation, recompute_conv, start, end)


def fused_dilated_conv_norm(x, w, dilation):
	"""Fused 3-tap dilated depthwise conv plus per-example layer norm.

	Runs a Triton kernel when `x` is a CUDA tensor and Triton is available, and
	PyTorch operations otherwise. The two agree up to rounding.

	Parameters
	----------
	x: torch.Tensor, shape=(N, L, C)
		The input tensor.

	w: torch.Tensor, shape=(3, C)
		Weights of the left, center, and right taps.

	dilation: int
		Spacing between the three taps. Positions outside the sequence are read
		as zero.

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
	"""The fused dilated convolution and per-example norm, as a module.

	It calls :func:`fused_dilated_conv_norm`. As a module it is a node that
	attribution methods which walk the module tree, such as DeepLIFT, can hook
	or replace. :class:`CheriBlock` calls it whenever it has a hook.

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

		# `CheriBlock` initializes this after it builds linear1 and linear2. Do
		# not move that here: the order of the random draws decides which block a
		# seed gives.
		self.conv_weight = torch.nn.Parameter(torch.randn(3, n_filters))

	def forward(self, X):
		assert X.ndim == 3, f"expected (N, L, C), got {tuple(X.shape)}"
		assert X.shape[-1] == self.n_filters, (
			f"channel dim {X.shape[-1]} != n_filters {self.n_filters}")
		return fused_dilated_conv_norm(X, self.conv_weight, self.dilation)


def _rename_conv_key(module, destination, prefix, _local_metadata):
	"""Name the depthwise weight ``conv_weight`` in a state dict.

	That is its key in checkpoints, and released versions fail to load any
	other. The dict is rebuilt so that the key keeps its position."""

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
	Once moved or converted outside of that mode it still has none, although it
	reports that it is not an inference tensor, and views of it raise. A new
	parameter over the same memory has one.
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

	Adapts the ConvNeXt block to noisy genomics data: spatial and channel
	information are mixed cheaply, and deep stacks remain stable to train. On an
	input of shape (N, L, C) it performs:

	1. A 3-tap depthwise dilated convolution, which mixes positions within each
	   channel.
	2. A layer normalization of each example across its (length, channel) plane.
	3. A linear projection from C to ``expansion * C`` channels.
	4. A GELU non-linearity.
	5. A linear projection back to C channels.
	6. A residual connection, in which the MLP output is scaled by
	   ``residual_scale`` before it is added to the input. A small constant
	   keeps the block near the identity at initialization.

	Each call runs one of four implementations, which agree up to rounding:

	* On a CPU, or without Triton, PyTorch operations.
	* On CUDA without gradients, two fused kernels, when there are at least 16
	  filters and ``expansion * n_filters`` is a multiple of 16. For an fp32
	  input their matrix products are in bf16, which trades precision for speed.
	* On CUDA in training mode with gradients, the whole block as one
	  differentiable function that keeps only the block's input for the backward
	  pass, when the kernels support the input.
	* On CUDA otherwise, a fused kernel for the convolution and normalization
	  and PyTorch operations for the rest.

	The second and third do not call the submodules. A block whose submodules have
	hooks or were replaced by other kinds, or whose ``residual_scale`` is a tensor,
	runs as the fourth.

	Parameters
	----------
	n_filters: int
		The number of channels (the C dimension).

	dilation: int
		Dilation of the depthwise convolution, which reads positions
		(i - dilation, i, i + dilation) for each output position i, with zeros
		outside the sequence.

	expansion: int, optional
		The factor by which the MLP expands the channel dimension. Default is 2.

	residual_scale: float, optional
		Fixed scalar applied to the MLP output before it is added to the input.
		Default is 0.15.

	generator: torch.Generator or None, optional
		The generator to draw the initial weights from. All of the block's
		weights come from it, so a seeded one makes them independent of the
		global random state. If None, the global state is used. Default is
		None.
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

		# The MLP weights as the inference kernels read them, filled by `.eval()`
		# and cleared by `.train()`. They are made outside the compiled region,
		# since a CUDA graph would overwrite a cache filled inside it, and are
		# non-persistent buffers so that they move with `.to(device)` but stay out
		# of the state dict. The bf16 casts are for an input in fp32 or bf16. The
		# native one is linear2.weight * residual_scale in the parameters' dtype,
		# for an input in that dtype.
		self.register_buffer('_w1_eval_bf16', None, persistent=False)
		self.register_buffer('_w2_eval_bf16', None, persistent=False)
		self.register_buffer('_w2_eval_native', None, persistent=False)

		# A plain attribute, not a buffer: it must stay out of the state dict.
		self._eval_cache_version = None

		# The two weights that the buffers came from. Holding them keeps their
		# ids, which `_weight_versions` compares, from being given to others.
		self._eval_cache_weights = None

		# The tensors behind the three buffers, kept while training so that
		# the next evaluation writes to the same memory. A CUDA graph reads
		# weights at fixed addresses, and `torch.compile` records it again
		# when they move.
		self._eval_memory = None

		# Refresh the cache after a state dict is loaded into this block alone.
		# `Cherimoya` has a hook of its own, which runs after all of its blocks
		# are loaded.
		def _refresh(m, _keys):
			if not m.training:
				m.train(False)
		self.register_load_state_dict_post_hook(_refresh)

		self.register_state_dict_post_hook(_rename_conv_key)

	@property
	def conv_weight(self):
		"""The depthwise convolution weight, of shape ``(3, n_filters)``.

		Read-only alias for ``self.conv.conv_weight``, to which a new weight is
		assigned.
		"""

		return self.conv.conv_weight

	def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
		"""Accept the depthwise weight as ``conv_weight``, the key that
		`_rename_conv_key` gives it, and as ``conv.conv_weight``."""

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
		"""Set the mode, and fill the cache of MLP weights on entering evaluation
		mode or clear it, keeping its memory, on entering training mode."""

		super().train(mode)
		self._refresh_eval_cache()
		return self

	def _refresh_eval_cache(self):
		"""Fill the cache of MLP weights if the inference kernels can use it, and
		clear it otherwise."""

		if self.training or not self._can_skip_submodules():
			self._w1_eval_bf16 = None
			self._w2_eval_bf16 = None
			self._w2_eval_native = None
			self._eval_cache_version = None
			self._eval_cache_weights = None
		else:
			with torch.no_grad():
				w2_folded = self.linear2.weight * self.residual_scale
				(self._w1_eval_bf16, self._w2_eval_bf16,
					self._w2_eval_native) = self._in_eval_memory((
					self.linear1.weight.to(torch.bfloat16, copy=True),
					w2_folded.to(torch.bfloat16), w2_folded))
			self._eval_cache_version = self._weight_versions()
			self._eval_cache_weights = (self.linear1.weight,
				self.linear2.weight)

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
		"""What the cache derives from: the two weights, as their version counters
		and ids, and the residual scale. None if the kernels that read the cache
		cannot run this block.

		A counter advances on every in-place write that does not go through
		``.data``, such as an optimizer step or an EMA swap, so a cache whose
		counters differ is stale. Weights created under
		``torch.inference_mode()`` have none, and None is returned: the cache
		then counts as current, and an edit made inside that mode is not seen.
		"""

		if not self._can_skip_submodules():
			return None

		w1, w2 = self.linear1.weight, self.linear2.weight
		if w1.is_inference() or w2.is_inference():
			return None
		return (w1._version, w2._version, id(w1), id(w2), self.residual_scale)

	def _has_original_layers(self):
		"""Whether the submodules are what `__init__` builds, apart from the values
		and the hidden width of their weights, and residual_scale is a number, so
		that the weights tell what the block computes."""

		# This runs several times per call of a block, and `self.conv` is slower.
		get = self._modules.get
		conv, activation = get('conv'), get('activation')
		linear1, linear2 = get('linear1'), get('linear2')
		return (type(conv) is FusedDilatedConvNorm
			and conv.dilation == self.dilation
			and type(linear1) is type(linear2) is torch.nn.Linear
			and linear1._parameters.get('bias', 0) is None
			and linear2._parameters.get('bias', 0) is None
			and type(activation) is torch.nn.GELU
			and activation.approximate == 'tanh'
			and isinstance(self.residual_scale, (int, float))
			and 'forward' not in conv.__dict__
			and 'forward' not in linear1.__dict__
			and 'forward' not in linear2.__dict__
			and 'forward' not in activation.__dict__)

	def _can_skip_submodules(self):
		"""Whether the kernels, which read the weights and call no submodule, give
		what calling the submodules would."""

		return self._has_original_layers() and not _has_hooks(self.children())

	def _can_use_inference_path(self, X):
		"""Whether the inference kernels can run this input. 16 is the smallest
		BLOCK_HK that the kernel autotunes over, and Triton's smallest reduction
		width for a dot."""

		return (HAS_TRITON
			and X.is_cuda
			and not torch.is_grad_enabled()
			and self.n_filters >= 16
			and self._can_skip_submodules()
			and self.linear1.weight.shape[0] % 16 == 0)

	def _can_use_training_path(self, X):
		"""Whether the block runs as one differentiable function.

		The GPU and the shapes of the input and weights are checked in
		`_block_kernels.supports`."""

		return (HAS_TRITON
			and self.training
			and torch.is_grad_enabled()
			and self._can_skip_submodules()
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
		"""The MLP weights in the dtype of the matrix products, with
		residual_scale folded into the second.

		They come from the cache where it has that dtype and is current, and are
		cast here otherwise. A stale cache would put the MLP on one snapshot of
		the weights and the convolution, which is read live, on another. The
		products are in bf16 for an fp32 input, which is faster and less
		precise."""

		# Under torch.compile the cache is trusted, since comparing `_version`
		# breaks the graph and sends the whole forward to eager.
		# `Cherimoya.forward` rebuilds stale caches before the compiled region; a
		# block compiled on its own does not see in-place weight writes made after
		# `.eval()`.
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
