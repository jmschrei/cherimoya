# _conv_norm_kernels.py
# Contact: Jacob Schreiber <jacob.schreiber@gmail.com>

"""Triton kernels for the training pass of the fused convolution and norm.

These return the same bits as the autotuned kernels in `cheri.py` do when those
run at the `num_warps` listed in `_WARPS`, with fewer passes over memory and no
scratch buffer the size of the input. The bits depend on the order in which
each sum is added up, which Triton derives from the block shape and
`num_warps`, and on which products are fused with the additions that use them.
Both are therefore fixed here: `num_warps` is a table instead of being chosen
by autotuning, and every fused multiply-add is written out.
"""

import torch
import triton
import triton.language as tl


fma = tl.math.fma

# `num_warps` of the forward sums, the backward sums and the weight gradient,
# by whether the input is a 16-bit type and by the block width.
_WARPS = {
	(False, 64): (4, 4, 4),
	(False, 128): (4, 4, 16),
	(False, 256): (8, 8, 16),
	(True, 64): (4, 4, 4),
	(True, 128): (4, 4, 4),
	(True, 256): (4, 8, 8),
}

# The smallest dilation at which an H200 computes the two gradients faster as
# two kernels than as one, by the same key. One kernel is as fast at every
# dilation up to 256 for the keys that are absent.
_H200_SPLIT_DILATION = {
	(False, 128): 256,
	(False, 256): 256,
	(True, 128): 32,
	(True, 256): 8,
}

_TRITON_VERSION = tuple(int(part) for part in triton.__version__.split(".")[:2])

# Whether `tl.sum` adds up the rows of one thread in pairs or one by one.
_PAIRWISE_SUMS = _TRITON_VERSION >= (3, 9)

# Rows per tile, tiles per program and `num_warps` of `_dx_rolling_kernel`.
_ROLL_ROWS = 8
_ROLL_STEPS = 8
_ROLL_WARPS = 8

# Length positions per program of `_apply_kernel`, and its `num_warps`.
_APPLY_ROWS = 32
_APPLY_WARPS = 4


@triton.jit
def _load_weights(W_ptr, offs_c, mask_c, C: tl.constexpr):
	w0 = tl.load(W_ptr + offs_c, mask=mask_c, other=0.0)
	w1 = tl.load(W_ptr + offs_c + C, mask=mask_c, other=0.0)
	w2 = tl.load(W_ptr + offs_c + C*2, mask=mask_c, other=0.0)
	return w0, w1, w2


@triton.jit
def _load_rows(ptr, offs, mask_c, L: tl.constexpr, C: tl.constexpr):
	"""Rows `offs` as float32, zero outside the sequence."""
	mask = (offs >= 0) & (offs < L) & mask_c
	return tl.load(ptr + offs*C, mask=mask, other=0.0).to(tl.float32)


@triton.jit
def _load_moments(Total_ptr, pid_n, N, eps, zero, count):
	"""The mean and reciprocal standard deviation of one example.

	Adding `zero`, a 0.0 the compiler cannot see, keeps the last operation of
	each from being fused into the arithmetic that uses it, which would round
	once where the existing kernels round twice.
	"""
	mean = tl.load(Total_ptr + pid_n) / count
	var = (tl.load(Total_ptr + N + pid_n) / count) - (mean * mean)
	return mean + zero, 1.0 / tl.sqrt(var + eps) + zero


@triton.jit
def _d_conv(conv, dy, mean, rstd, sum_dy, sum_dy_xhat, count):
	"""The gradient with respect to the output of the convolution."""
	x_hat = (conv - mean) * rstd
	return (rstd / count) * (count * dy - sum_dy - x_hat * sum_dy_xhat)


@triton.jit
def _forward_sums_kernel(
	X_ptr, W_ptr, Partial_ptr, Unused_ptr,
	stride_xn, N, num_chunks, dilation, never,
	L: tl.constexpr,
	C: tl.constexpr,
	BLOCK_C: tl.constexpr,
	BLOCK_L: tl.constexpr,
	LEFT_FIRST: tl.constexpr
):
	pid_n = tl.program_id(0).to(tl.int64)
	pid_l = tl.program_id(1)
	offs_c = tl.arange(0, BLOCK_C)[None, :]
	mask_c = offs_c < C
	w0, w1, w2 = _load_weights(W_ptr, offs_c, mask_c, C)

	offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)[:, None]
	mask = (offs < L) & mask_c
	mask_l = (offs - dilation >= 0) & mask
	mask_r = (offs + dilation < L) & mask

	x_idx = X_ptr + pid_n * stride_xn + offs_c
	x0 = tl.load(x_idx + (offs - dilation)*C, mask=mask_l, other=0.0).to(tl.float32)
	x1 = tl.load(x_idx + offs*C, mask=mask, other=0.0).to(tl.float32)
	x2 = tl.load(x_idx + (offs + dilation)*C, mask=mask_r, other=0.0).to(tl.float32)

	if LEFT_FIRST:
		conv = fma(x2, w2, fma(x1, w1, x0*w0))
	else:
		conv = fma(x2, w2, fma(x0, w0, x1*w1))

	# `never` is negative, so nothing is written. Without a second use of
	# `conv`, Triton lays the block out for the sums alone, which changes the
	# order they are added up in. The store names a tensor of its own because
	# torch.compile treats every tensor a kernel stores to as modified.
	unused = Unused_ptr + pid_n * stride_xn + offs*C + offs_c
	tl.store(unused, conv, mask=mask & (never >= 0))

	partial = Partial_ptr + pid_n * num_chunks + pid_l
	tl.store(partial, tl.sum(conv))
	tl.store(partial + N * num_chunks, tl.sum(conv * conv))


@triton.jit
def _apply_kernel(
	X_ptr, W_ptr, Total_ptr, Y_ptr,
	stride_xn, N, dilation, eps, zero,
	L: tl.constexpr,
	C: tl.constexpr,
	BLOCK_C: tl.constexpr,
	BLOCK_L: tl.constexpr,
	LEFT_FIRST: tl.constexpr
):
	pid_n = tl.program_id(0).to(tl.int64)
	pid_l = tl.program_id(1)
	offs_c = tl.arange(0, BLOCK_C)[None, :]
	mask_c = offs_c < C
	w0, w1, w2 = _load_weights(W_ptr, offs_c, mask_c, C)
	mean, rstd = _load_moments(Total_ptr, pid_n, N, eps, zero, L * C)

	offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)[:, None]
	x_idx = X_ptr + pid_n * stride_xn + offs_c
	x0 = _load_rows(x_idx, offs - dilation, mask_c, L, C)
	x1 = _load_rows(x_idx, offs, mask_c, L, C)
	x2 = _load_rows(x_idx, offs + dilation, mask_c, L, C)

	if LEFT_FIRST:
		conv = fma(x2, w2, fma(x1, w1, x0*w0))
	else:
		conv = fma(x2, w2, fma(x0, w0, x1*w1))

	# The convolution is rounded to the output's dtype before it is normalized.
	conv = conv.to(Y_ptr.dtype.element_ty).to(tl.float32)
	y_idx = Y_ptr + pid_n * stride_xn + offs*C + offs_c
	tl.store(y_idx, (conv - mean) * rstd, mask=(offs < L) & mask_c)


@triton.jit
def _backward_sums_kernel(
	dY_ptr, X_ptr, W_ptr, Total_ptr, Partial_ptr, Unused_ptr,
	stride_xn, N, num_chunks, dilation, eps, zero, never,
	L: tl.constexpr,
	C: tl.constexpr,
	BLOCK_C: tl.constexpr,
	BLOCK_L: tl.constexpr
):
	pid_n = tl.program_id(0).to(tl.int64)
	pid_l = tl.program_id(1)
	offs_c = tl.arange(0, BLOCK_C)[None, :]
	mask_c = offs_c < C
	w0, w1, w2 = _load_weights(W_ptr, offs_c, mask_c, C)
	mean, rstd = _load_moments(Total_ptr, pid_n, N, eps, zero, L * C)

	offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)[:, None]
	mask = (offs < L) & mask_c
	x_idx = X_ptr + pid_n * stride_xn + offs_c
	x0 = _load_rows(x_idx, offs - dilation, mask, L, C)
	x1 = _load_rows(x_idx, offs, mask_c, L, C)
	x2 = _load_rows(x_idx, offs + dilation, mask_c, L, C)
	conv = fma(x2, w2, fma(x0, w0, x1*w1))

	# Never written, as in `_forward_sums_kernel`.
	unused = Unused_ptr + pid_n * stride_xn + offs*C + offs_c
	tl.store(unused, conv, mask=mask & (never >= 0))

	x_hat = (conv - mean) * rstd
	dy = _load_rows(dY_ptr + pid_n * stride_xn + offs_c, offs, mask_c, L, C)

	partial = Partial_ptr + pid_n * num_chunks + pid_l
	tl.store(partial, tl.sum(dy))
	tl.store(partial + N * num_chunks, tl.sum(dy * x_hat))


@triton.jit
def _gradient_rows(
	x_idx, dy_idx, dx_idx, offs, w0, w1, w2, dilation,
	mean, rstd, sum_dy, sum_dy_xhat, mask_c,
	L: tl.constexpr,
	C: tl.constexpr,
	WITH_DX: tl.constexpr
):
	"""The three taps of `x` and `d_conv` at rows `offs`, storing their dx."""
	count = L * C
	x0 = _load_rows(x_idx, offs - dilation, mask_c & (offs < L), L, C)
	x1 = _load_rows(x_idx, offs, mask_c, L, C)
	x2 = _load_rows(x_idx, offs + dilation, mask_c, L, C)
	dy = _load_rows(dy_idx, offs, mask_c, L, C)
	conv = fma(x2, w2, fma(x0, w0, x1*w1))
	center = _d_conv(conv, dy, mean, rstd, sum_dy, sum_dy_xhat, count)

	if WITH_DX:
		x3 = _load_rows(x_idx, offs + 2*dilation, mask_c, L, C)
		dy = _load_rows(dy_idx, offs + dilation, mask_c, L, C)
		conv = fma(x3, w2, fma(x1, w0, x2*w1))
		right = _d_conv(conv, dy, mean, rstd, sum_dy, sum_dy_xhat, count)
		right = tl.where((offs + dilation < L) & mask_c, right, 0.0)

		x3 = _load_rows(x_idx, offs - 2*dilation, mask_c, L, C)
		dy = _load_rows(dy_idx, offs - dilation, mask_c, L, C)
		conv = fma(x1, w2, fma(x3, w0, x0*w1))
		left = _d_conv(conv, dy, mean, rstd, sum_dy, sum_dy_xhat, count)
		left = tl.where((offs - dilation >= 0) & mask_c, left, 0.0)

		dx = fma(left, w2, fma(center, w1, right*w0))
		tl.store(dx_idx + offs*C, dx, mask=(offs < L) & mask_c)

	return x0, x1, x2, center


@triton.jit
def _gradient_kernel(
	dY_ptr, X_ptr, W_ptr, Total_ptr, dTotal_ptr, dX_ptr, dW_ptr,
	stride_xn, N, num_chunks, dilation, eps, zero,
	L: tl.constexpr,
	C: tl.constexpr,
	BLOCK_C: tl.constexpr,
	BLOCK_L: tl.constexpr,
	ROWS: tl.constexpr,
	WITH_DX: tl.constexpr,
	PAIRWISE: tl.constexpr
):
	"""One chunk's part of dw and, if `WITH_DX`, the chunk's dx.

	The chunk is read `ROWS` rows at a time, so few values are held at once.
	`ROWS` is the number of threads the block of the existing kernel has along
	the length, which makes each step one row per thread. Adding the steps
	together in the order `tl.sum` adds the rows of one thread, and summing
	the `ROWS` rows that are left, is then how `tl.sum` adds up the whole
	chunk. That order is pairs, then pairs of pairs, if `PAIRWISE`, and one
	row after the other if not.
	"""
	pid_n = tl.program_id(0).to(tl.int64)
	pid_l = tl.program_id(1)
	offs_c = tl.arange(0, BLOCK_C)[None, :]
	mask_c = offs_c < C
	w0, w1, w2 = _load_weights(W_ptr, offs_c, mask_c, C)
	mean, rstd = _load_moments(Total_ptr, pid_n, N, eps, zero, L * C)
	sum_dy = tl.load(dTotal_ptr + pid_n)
	sum_dy_xhat = tl.load(dTotal_ptr + N + pid_n)

	x_idx = X_ptr + pid_n * stride_xn + offs_c
	dy_idx = dY_ptr + pid_n * stride_xn + offs_c
	dx_idx = dX_ptr + pid_n * stride_xn + offs_c
	rows = pid_l * BLOCK_L + tl.arange(0, ROWS)[:, None]

	# `a`, `b` and `c` hold the finished sums of 2, 4 and 8 steps that wait
	# for their partner.
	empty = tl.zeros([ROWS, BLOCK_C], tl.float32)
	a0 = empty; a1 = empty; a2 = empty
	b0 = empty; b1 = empty; b2 = empty
	c0 = empty; c1 = empty; c2 = empty
	dw0 = empty; dw1 = empty; dw2 = empty

	for i in tl.static_range(0, BLOCK_L // ROWS, 2):
		x0, x1, x2, d_conv = _gradient_rows(x_idx, dy_idx, dx_idx,
			rows + i*ROWS, w0, w1, w2, dilation, mean, rstd, sum_dy,
			sum_dy_xhat, mask_c, L, C, WITH_DX)
		z0, z1, z2, d_conv2 = _gradient_rows(x_idx, dy_idx, dx_idx,
			rows + (i + 1)*ROWS, w0, w1, w2, dilation, mean, rstd, sum_dy,
			sum_dy_xhat, mask_c, L, C, WITH_DX)

		if PAIRWISE:
			dw0 = fma(d_conv, x0, d_conv2*z0)
			dw1 = fma(d_conv, x1, d_conv2*z1)
			dw2 = fma(d_conv, x2, d_conv2*z2)

			if (i // 2) % 2 == 0:
				a0 = dw0; a1 = dw1; a2 = dw2
			else:
				dw0 = a0 + dw0; dw1 = a1 + dw1; dw2 = a2 + dw2
				if (i // 2) % 4 == 1:
					b0 = dw0; b1 = dw1; b2 = dw2
				else:
					dw0 = b0 + dw0; dw1 = b1 + dw1; dw2 = b2 + dw2
					if (i // 2) % 8 == 3:
						c0 = dw0; c1 = dw1; c2 = dw2
					else:
						dw0 = c0 + dw0; dw1 = c1 + dw1; dw2 = c2 + dw2
		else:
			if i == 0:
				dw0 = fma(d_conv, x0, d_conv2*z0)
				dw1 = fma(d_conv, x1, d_conv2*z1)
				dw2 = fma(d_conv, x2, d_conv2*z2)
			else:
				dw0 = fma(d_conv2, z0, fma(d_conv, x0, dw0))
				dw1 = fma(d_conv2, z1, fma(d_conv, x1, dw1))
				dw2 = fma(d_conv2, z2, fma(d_conv, x2, dw2))

	dw_idx = dW_ptr + (pid_n * num_chunks + pid_l) * (3*C) + offs_c
	tl.store(dw_idx, tl.sum(dw0, axis=0)[None, :], mask=mask_c)
	tl.store(dw_idx + C, tl.sum(dw1, axis=0)[None, :], mask=mask_c)
	tl.store(dw_idx + 2*C, tl.sum(dw2, axis=0)[None, :], mask=mask_c)


@triton.jit
def _dx_rolling_kernel(
	dY_ptr, X_ptr, W_ptr, Total_ptr, dTotal_ptr, dX_ptr,
	stride_xn, N, dilation, eps, zero,
	L: tl.constexpr,
	C: tl.constexpr,
	BLOCK_C: tl.constexpr,
	ROWS: tl.constexpr,
	STEPS: tl.constexpr
):
	"""dx at `STEPS` tiles of `ROWS` rows, one dilation apart.

	Consecutive tiles share two of the three `d_conv` they need, so each is
	computed once instead of three times. The tiles of all programs cover
	the sequence once when `dilation` is a multiple of `ROWS`.
	"""
	pid_n = tl.program_id(0).to(tl.int64)
	pid_tile = tl.program_id(1)
	pid_span = tl.program_id(2)
	offs_c = tl.arange(0, BLOCK_C)[None, :]
	mask_c = offs_c < C
	w0, w1, w2 = _load_weights(W_ptr, offs_c, mask_c, C)
	count = L * C
	mean, rstd = _load_moments(Total_ptr, pid_n, N, eps, zero, count)
	sum_dy = tl.load(dTotal_ptr + pid_n)
	sum_dy_xhat = tl.load(dTotal_ptr + N + pid_n)

	x_idx = X_ptr + pid_n * stride_xn + offs_c
	dy_idx = dY_ptr + pid_n * stride_xn + offs_c
	dx_idx = dX_ptr + pid_n * stride_xn + offs_c
	offs = (pid_span * STEPS * dilation + pid_tile * ROWS
		+ tl.arange(0, ROWS)[:, None])

	x0 = _load_rows(x_idx, offs - 2*dilation, mask_c, L, C)
	x1 = _load_rows(x_idx, offs - dilation, mask_c, L, C)
	x2 = _load_rows(x_idx, offs, mask_c, L, C)
	x3 = _load_rows(x_idx, offs + dilation, mask_c, L, C)

	dy = _load_rows(dy_idx, offs - dilation, mask_c, L, C)
	conv = fma(x2, w2, fma(x0, w0, x1*w1))
	left = _d_conv(conv, dy, mean, rstd, sum_dy, sum_dy_xhat, count)
	left = tl.where((offs - dilation >= 0) & mask_c, left, 0.0)

	dy = _load_rows(dy_idx, offs, mask_c, L, C)
	conv = fma(x3, w2, fma(x1, w0, x2*w1))
	center = _d_conv(conv, dy, mean, rstd, sum_dy, sum_dy_xhat, count)

	for _ in tl.static_range(0, STEPS):
		x4 = _load_rows(x_idx, offs + 2*dilation, mask_c, L, C)
		dy = _load_rows(dy_idx, offs + dilation, mask_c, L, C)
		conv = fma(x4, w2, fma(x2, w0, x3*w1))
		right = _d_conv(conv, dy, mean, rstd, sum_dy, sum_dy_xhat, count)
		right = tl.where((offs + dilation < L) & mask_c, right, 0.0)

		dx = fma(left, w2, fma(center, w1, right*w0))
		tl.store(dx_idx + offs*C, dx, mask=(offs < L) & mask_c)

		left = center
		center = right
		x2 = x3
		x3 = x4
		offs = offs + dilation


# torch.compile cannot trace the device lookup, and would compile every block of
# a model apart because of it.
@torch.compiler.assume_constant_result
def _is_h200(index):
	return "H200" in torch.cuda.get_device_name(index)


def needs_wide_positions(N, L, C):
	"""Whether a kernel needs 64-bit positions for an (N, L, C) tensor.

	Program ids are 32-bit, and so are the positions computed from them. A
	position past the end of that range wraps to a negative one, which reads or
	writes memory before the tensor. The training kernels always use 64 bits.
	The prediction kernels are slower with them, so those take a compile-time
	flag, `WIDE`, that is set from this.
	"""

	return bool(N * L * C > 2**31)


def supports(x, w):
	"""Whether these kernels cover the dtypes and the shape of the inputs.

	They cover none under Triton 3.8, which fuses the multiply-adds of the
	autotuned forward kernel in an order that varies along the channels.

	Parameters
	----------
	x: torch.Tensor, shape=(N, L, C)
		The input tensor.

	w: torch.Tensor, shape=(3, C)
		The depthwise convolution weights.

	Returns
	-------
	supported: bool
		True if `x` is a 16-bit or 32-bit float, `w` is a 32-bit float and
		the number of filters is a multiple of 8 from 40 to 256, and an example
		is a multiple of 16 values.
	"""

	# Triton spreads a block over the threads differently when the stride or the
	# width is not a multiple of these.
	C = x.shape[-1]
	return (_TRITON_VERSION != (3, 8)
		and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
		and w.dtype == torch.float32 and 32 < C <= 256 and C % 8 == 0
		and x.stride(0) % 16 == 0)


def _plan(x):
	"""The block width, the row of `_WARPS` and its key for an input."""

	BLOCK_C = triton.next_power_of_2(x.shape[-1])
	key = (x.dtype != torch.float32, BLOCK_C)
	return BLOCK_C, _WARPS[key], key


def forward(x, w, dilation, eps):
	"""Convolve and normalize, without storing the convolution.

	Parameters
	----------
	x: torch.Tensor, shape=(N, L, C)
		The input tensor.

	w: torch.Tensor, shape=(3, C)
		The depthwise convolution weights.

	dilation: int
		Spacing between the three taps.

	eps: float
		The constant added to the variance.

	Returns
	-------
	y: torch.Tensor, shape=(N, L, C)
		The convolved and normalized output, in the dtype of `x`.

	total: torch.Tensor, shape=(2, N)
		The sum of the convolution and of its square, per example.
	"""

	N, L, C = x.shape
	BLOCK_L = 64
	BLOCK_C, (num_warps, _, _), _ = _plan(x)
	num_chunks = triton.cdiv(L, BLOCK_L)

	# Which product the compiler leaves unfused in the existing kernel depends
	# on how many elements of the block each thread holds.
	left_first = BLOCK_L * BLOCK_C // (32 * num_warps) < 64

	partial = torch.empty((2, N, num_chunks), dtype=torch.float32, device=x.device)
	unused = torch.empty((1,), dtype=x.dtype, device=x.device)
	_forward_sums_kernel[(N, num_chunks)](
		x, w, partial, unused,
		x.stride(0), N, num_chunks, dilation, -1,
		L, C, BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L, LEFT_FIRST=left_first,
		num_warps=num_warps
	)
	total = partial.sum(dim=2)

	y = torch.empty_like(x)
	_apply_kernel[(N, triton.cdiv(L, _APPLY_ROWS))](
		x, w, total, y,
		x.stride(0), N, dilation, eps, 0.0,
		L, C, BLOCK_C=BLOCK_C, BLOCK_L=_APPLY_ROWS, LEFT_FIRST=left_first,
		num_warps=_APPLY_WARPS
	)
	return y, total


def backward(dy, x, w, total, dilation, eps):
	"""The gradients of :func:`forward` with respect to `x` and `w`.

	Parameters
	----------
	dy: torch.Tensor, shape=(N, L, C)
		The gradient with respect to the output.

	x: torch.Tensor, shape=(N, L, C)
		The input tensor.

	w: torch.Tensor, shape=(3, C)
		The depthwise convolution weights.

	total: torch.Tensor, shape=(2, N)
		The sums that :func:`forward` returned.

	dilation: int
		Spacing between the three taps.

	eps: float
		The constant added to the variance.

	Returns
	-------
	dx: torch.Tensor, shape=(N, L, C)
		The gradient with respect to `x`, in its dtype.

	dw: torch.Tensor, shape=(3, C)
		The gradient with respect to `w`, in the dtype of `x`.
	"""

	N, L, C = x.shape
	BLOCK_L = 64
	BLOCK_C, (_, sum_warps, num_warps), key = _plan(x)
	num_chunks = triton.cdiv(L, BLOCK_L)

	partial = torch.empty((2, N, num_chunks), dtype=torch.float32, device=x.device)
	unused = torch.empty((1,), dtype=x.dtype, device=x.device)
	_backward_sums_kernel[(N, num_chunks)](
		dy, x, w, total, partial, unused,
		x.stride(0), N, num_chunks, dilation, eps, 0.0, -1,
		L, C, BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L,
		num_warps=sum_warps
	)
	d_total = partial.sum(dim=2)

	dx = torch.empty_like(x)
	dw = torch.empty((N * num_chunks, 3 * C), dtype=torch.float32, device=x.device)

	# Triton gives each thread 16 bytes of a row, so this is how many threads
	# the block has along the length.
	rows = num_warps * 32 * (16 // x.element_size()) // BLOCK_C
	split = (key in _H200_SPLIT_DILATION
		and dilation >= _H200_SPLIT_DILATION[key]
		and dilation % _ROLL_ROWS == 0 and _is_h200(x.device.index))

	_gradient_kernel[(N, num_chunks)](
		dy, x, w, total, d_total, dx, dw,
		x.stride(0), N, num_chunks, dilation, eps, 0.0,
		L, C, BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L, ROWS=rows, WITH_DX=not split,
		PAIRWISE=_PAIRWISE_SUMS,
		num_warps=num_warps
	)

	if split:
		spans = triton.cdiv(L, _ROLL_STEPS * dilation)
		_dx_rolling_kernel[(N, dilation // _ROLL_ROWS, spans)](
			dy, x, w, total, d_total, dx,
			x.stride(0), N, dilation, eps, 0.0,
			L, C, BLOCK_C=BLOCK_C, ROWS=_ROLL_ROWS, STEPS=_ROLL_STEPS,
			num_warps=_ROLL_WARPS
		)

	return dx, dw.view(N * num_chunks, 3, C).sum(dim=0).to(x.dtype)
