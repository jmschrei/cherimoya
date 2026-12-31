# _block_kernels.py
# Contact: Jacob Schreiber <jacob.schreiber@gmail.com>

"""The training pass of a whole Cheri Block, and of the stem and profile head.

PyTorch keeps six tensors the size of a block's input for the backward of that
block. The functions here keep the input and two sums per example, and compute
the rest again in the backward. They compute the same terms as the PyTorch
layers do and add some of them up in another order, so results differ from
those layers' by floating-point rounding.

The forward of a block is one kernel, which never writes the hidden layer to
memory. The backward leaves the matrix products to cuBLAS, which runs them
several times faster than a kernel that chains them does, and fuses what lies
between them. The stem and the profile head are convolutions with few input or
output channels, which are faster as one matrix product.
"""

import operator

import torch
import triton
import triton.language as tl

from ._autograd import first_derivative_only
from ._conv_norm_kernels import _apply_kernel
from ._conv_norm_kernels import _forward_sums_kernel
from ._conv_norm_kernels import _load_moments
from ._conv_norm_kernels import _load_rows
from ._conv_norm_kernels import _load_weights
from ._conv_norm_kernels import needs_wide_positions


fma = tl.math.fma

# Rows and hidden units per tile, `num_warps` and `num_stages` of
# `_block_forward_kernel`, by whether the input is a 16-bit type and by the
# block width, of which 64 stands for the narrower ones too. Each needs at most
# 96 KiB of shared memory. Wider blocks run out of registers, and are faster as
# separate products.
_FORWARD_SETTINGS = {
	(False, 64): (64, 64, 4, 1),
	(False, 128): (64, 32, 4, 2),
	(True, 64): (64, 128, 4, 1),
	(True, 128): (64, 64, 4, 2),
}

# Rows per tile and `num_warps` of `_hidden_kernel`.
_HIDDEN_ROWS = 8
_HIDDEN_WARPS = 4

# The largest number of columns, output channels times taps, for which
# `HeadFunc` is faster than cuDNN.
_MAX_HEAD_COLUMNS = 1024


@triton.jit
def _round_tf32(x):
	"""float32 rounded to the nearest TF32, as cuBLAS rounds its operands."""
	bits = x.to(tl.uint32, bitcast=True)
	bits = (bits + 0xFFF + ((bits >> 13) & 1)) & 0xFFFFE000
	return bits.to(tl.float32, bitcast=True)


@triton.jit
def _operand(x, like_ptr, TF32: tl.constexpr):
	"""An operand of a product, in the dtype of `like_ptr`."""
	x = x.to(like_ptr.dtype.element_ty)
	if TF32:
		x = _round_tf32(x)
	return x


@triton.jit
def _gelu(x):
	"""The tanh GELU, for kernels without a backward."""
	# gelu(x) = 0.5*x*(1+tanh(u)); 1+tanh(u) = 2/(1+exp(-2u));
	# 2u = 2*sqrt(2/pi)*x*(1+0.044715*x^2). The constants include the
	# log2(e) of an exp2. The square of a reciprocal square root takes
	# fewer instructions than a division, and is 0 where exp2 is inf.
	r = tl.rsqrt(1.0 + tl.exp2(-2.3022082 * x * (1.0 + 0.044715 * x * x)))
	return x * r * r


@triton.jit
def _gelu_gate(z):
	"""(1 + tanh(u)) / 2 of the tanh GELU, whose value is `z` times this."""
	e = 1.0 + tl.exp(-1.5957691216057308 * z * (1.0 + 0.044715*z*z))
	return tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=f,f", [e],
		dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _block_forward_kernel(
	X_ptr, W_ptr, Total_ptr, W1_ptr, W2_ptr, Y_ptr,
	stride_xn, N, dilation, start, end, eps, scale,
	L: tl.constexpr,
	C: tl.constexpr,
	H: tl.constexpr,
	BLOCK_C: tl.constexpr,
	BLOCK_L: tl.constexpr,
	BLOCK_H: tl.constexpr,
	TF32: tl.constexpr,
	PRECISION: tl.constexpr
):
	"""Rows [start, end) of the block's output, from its input."""
	pid_n = tl.program_id(0).to(tl.int64)
	pid_l = tl.program_id(1)
	dtype = X_ptr.dtype.element_ty
	offs_c = tl.arange(0, BLOCK_C)[None, :]
	rows_c = tl.arange(0, BLOCK_C)[:, None]
	mask_c = offs_c < C
	offs = start + pid_l * BLOCK_L + tl.arange(0, BLOCK_L)[:, None]
	mask = (offs < end) & mask_c

	w0, w1, w2 = _load_weights(W_ptr, offs_c, mask_c, C)
	mean, rstd = _load_moments(Total_ptr, pid_n, N, eps, 0.0, L * C)
	x_idx = X_ptr + pid_n * stride_xn + offs_c
	x0 = _load_rows(x_idx, offs - dilation, mask_c, L, C)
	x1 = _load_rows(x_idx, offs, mask_c, L, C)
	x2 = _load_rows(x_idx, offs + dilation, mask_c, L, C)
	conv = fma(x2, w2, fma(x0, w0, x1*w1)).to(dtype).to(tl.float32)
	x_hat = tl.where(mask, (conv - mean) * rstd, 0.0)
	x_hat = _operand(x_hat, X_ptr, TF32)

	out = tl.zeros((BLOCK_L, BLOCK_C), dtype=tl.float32)
	for h in tl.range(0, H, BLOCK_H):
		offs_h = h + tl.arange(0, BLOCK_H)[None, :]
		rows_h = h + tl.arange(0, BLOCK_H)[:, None]
		up = tl.load(W1_ptr + offs_h*C + rows_c,
			mask=(rows_c < C) & (offs_h < H), other=0.0)
		down = tl.load(W2_ptr + offs_c*H + rows_h,
			mask=mask_c & (rows_h < H), other=0.0)
		z = tl.dot(x_hat, up, input_precision=PRECISION, out_dtype=tl.float32)
		z = z.to(dtype).to(tl.float32)
		z = _operand(z * _gelu_gate(z), X_ptr, TF32)
		out = tl.dot(z, down, out, input_precision=PRECISION,
			out_dtype=tl.float32)

	out = x1 + out.to(dtype).to(tl.float32) * scale
	y_idx = Y_ptr + pid_n * stride_xn + offs*C + offs_c
	tl.store(y_idx, out.to(dtype), mask=mask)


@triton.jit
def _hidden_kernel(
	Z_ptr, dH_ptr, Row_ptr, Partial_ptr,
	N, num_chunks,
	L: tl.constexpr,
	H: tl.constexpr,
	BLOCK_H: tl.constexpr,
	BLOCK_L: tl.constexpr
):
	"""The GELU and its backward, in place, and the sums the norm needs.

	`Z_ptr` goes from the GELU's input to its output and `dH_ptr` from the
	gradient at its output to `dz`, the one at its input. The gradient at the
	norm's output is `dz @ w1`, so its sum is that of `dz` times the sum of
	each row of `w1`, and the sum of its product with the norm's output is
	that of `dz * z`.
	"""
	pid_n = tl.program_id(0).to(tl.int64)
	pid_l = tl.program_id(1)
	dtype = Z_ptr.dtype.element_ty
	offs_h = tl.arange(0, BLOCK_H)[None, :]
	offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)[:, None]
	mask = (offs < L) & (offs_h < H)
	idx = (pid_n * L + offs) * H + offs_h

	z = tl.load(Z_ptr + idx, mask=mask, other=0.0).to(tl.float32)
	dh = tl.load(dH_ptr + idx, mask=mask, other=0.0).to(tl.float32)
	row = tl.load(Row_ptr + offs_h, mask=offs_h < H, other=0.0)

	gate = _gelu_gate(z)
	h = z * gate
	slope = 1.5957691216057308 * fma(0.134145*z, z, 1.0)
	dz = (dh * fma(h * (1.0 - gate), slope, gate)).to(dtype)
	tl.store(Z_ptr + idx, h.to(dtype), mask=mask)
	tl.store(dH_ptr + idx, dz, mask=mask)

	dz = dz.to(tl.float32)
	partial = Partial_ptr + pid_n * num_chunks + pid_l
	tl.store(partial, tl.sum(dz * row))
	tl.store(partial + N * num_chunks, tl.sum(dz * z))


@triton.jit
def _load_window(ptr, offs, start, end, mask_c, C: tl.constexpr):
	"""Rows `offs` of a tensor that holds rows [start, end), else zero."""
	mask = (offs >= start) & (offs < end) & mask_c
	return tl.load(ptr + (offs - start)*C, mask=mask, other=0.0).to(tl.float32)


@triton.jit
def _block_gradient_kernel(
	dX_hat_ptr, dY_ptr, X_ptr, W_ptr, Total_ptr, dTotal_ptr, dX_ptr, dW_ptr,
	stride_xn, stride_gn, N, dilation, num_tiles, num_spans, start, end, eps,
	L: tl.constexpr,
	C: tl.constexpr,
	BLOCK_C: tl.constexpr,
	ROWS: tl.constexpr,
	STEPS: tl.constexpr
):
	"""The block's dx and a part of dw, at `STEPS` tiles of `ROWS` rows.

	The tiles are one dilation apart, so that each step loads one tile of the
	input and one of the gradient and has the others from the steps before it.
	The tiles of all programs cover the sequence once when `dilation` is a
	multiple of `ROWS`.
	"""
	pid_n = tl.program_id(0).to(tl.int64)
	pid_tile = tl.program_id(1)
	pid_span = tl.program_id(2)
	dtype = X_ptr.dtype.element_ty
	offs_c = tl.arange(0, BLOCK_C)[None, :]
	mask_c = offs_c < C
	w0, w1, w2 = _load_weights(W_ptr, offs_c, mask_c, C)
	mean, rstd = _load_moments(Total_ptr, pid_n, N, eps, 0.0, L * C)

	# The gradient at the convolution's output is rstd * g + a * conv + b.
	a = -rstd * rstd * tl.load(dTotal_ptr + N + pid_n) / (L * C)
	b = -rstd * tl.load(dTotal_ptr + pid_n) / (L * C) - a * mean

	x_idx = X_ptr + pid_n * stride_xn + offs_c
	g_idx = dX_hat_ptr + pid_n * stride_gn + offs_c
	offs = (pid_span * STEPS * dilation + pid_tile * ROWS
		+ tl.arange(0, ROWS)[:, None])

	x0 = _load_rows(x_idx, offs - 2*dilation, mask_c, L, C)
	x1 = _load_rows(x_idx, offs - dilation, mask_c, L, C)
	x2 = _load_rows(x_idx, offs, mask_c, L, C)
	x3 = _load_rows(x_idx, offs + dilation, mask_c, L, C)

	g = _load_window(g_idx, offs - dilation, start, end, mask_c, C)
	left = fma(g, rstd, fma(fma(x2, w2, fma(x0, w0, x1*w1)), a, b))
	left = tl.where((offs >= dilation) & mask_c, left, 0.0)
	g = _load_window(g_idx, offs, start, end, mask_c, C)
	center = fma(g, rstd, fma(fma(x3, w2, fma(x1, w0, x2*w1)), a, b))
	center = tl.where((offs < L) & mask_c, center, 0.0)

	dw0 = tl.zeros([ROWS, BLOCK_C], tl.float32)
	dw1 = tl.zeros([ROWS, BLOCK_C], tl.float32)
	dw2 = tl.zeros([ROWS, BLOCK_C], tl.float32)

	for _ in tl.static_range(0, STEPS):
		dw0 = fma(center, x1, dw0)
		dw1 = fma(center, x2, dw1)
		dw2 = fma(center, x3, dw2)

		x4 = _load_rows(x_idx, offs + 2*dilation, mask_c, L, C)
		g = _load_window(g_idx, offs + dilation, start, end, mask_c, C)
		right = fma(g, rstd, fma(fma(x4, w2, fma(x2, w0, x3*w1)), a, b))
		right = tl.where((offs + dilation < L) & mask_c, right, 0.0)

		dx = fma(left, w2, fma(center, w1, right*w0)).to(dtype).to(tl.float32)
		mask = (offs < L) & mask_c
		idx = pid_n * stride_xn + offs*C + offs_c
		dy = tl.load(dY_ptr + idx, mask=mask, other=0.0).to(tl.float32)
		tl.store(dX_ptr + idx, (dx + dy).to(dtype), mask=mask)

		left = center
		center = right
		x1 = x2
		x2 = x3
		x3 = x4
		offs = offs + dilation

	part = (pid_n * num_tiles + pid_tile) * num_spans + pid_span
	dw_idx = dW_ptr + part * (3*C) + offs_c
	tl.store(dw_idx, tl.sum(dw0, axis=0)[None, :], mask=mask_c)
	tl.store(dw_idx + C, tl.sum(dw1, axis=0)[None, :], mask=mask_c)
	tl.store(dw_idx + 2*C, tl.sum(dw2, axis=0)[None, :], mask=mask_c)


# torch.compile cannot trace the device lookup, and would compile every block of
# a model apart because of it.
@torch.compiler.assume_constant_result
def _has_tf32(index):
	"""Whether a GPU runs TF32 products, as Ampere and newer ones do."""
	return torch.cuda.get_device_capability(index) >= (8, 0)


def _pad_rows(x, before, after):
	if before == 0 and after == 0:
		return x
	return torch.nn.functional.pad(x, (0, 0, before, after))


def _round_weight(w):
	"""`w` rounded to TF32 as `_round_tf32` rounds it."""

	bits = w.view(torch.int32)
	return ((bits + 0xFFF + ((bits >> 13) & 1)) & -0x2000).view(torch.float32)


def _product(a, b):
	"""``a @ b``, summed and returned in float32."""

	if a.dtype == torch.float32:
		return torch.mm(a, b)
	return torch.mm(a, b, out_dtype=torch.float32)


def supports(x, w, w1):
	"""Whether :class:`BlockFunc` covers the dtypes and the shape of the inputs.

	Parameters
	----------
	x: torch.Tensor, shape=(N, L, C)
		The input tensor.

	w: torch.Tensor, shape=(3, C)
		The depthwise convolution weights.

	w1: torch.Tensor, shape=(H, C)
		The weights of the first linear layer.

	Returns
	-------
	supported: bool
		True on an NVIDIA GPU if `x` is a 16-bit or 32-bit float, `w` is a
		32-bit float and there are 16 to 256 filters and one to four times as
		many hidden units. The GPU has to be Ampere (compute capability 8.0) or
		newer.
	"""

	C = x.shape[-1]
	return (torch.version.cuda is not None and x.is_cuda
		and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
		and w.dtype == torch.float32 and 16 <= C <= 256
		and C <= w1.shape[0] <= 4*C
		and _has_tf32(x.device.index))


def _normalize(x, w, total, dilation, eps):
	"""The convolved and normalized input, from the sums of the convolution."""

	N, L, C = x.shape
	x_hat = torch.empty_like(x)
	_apply_kernel[(N, triton.cdiv(L, 32))](
		x, w, total, x_hat,
		x.stride(0), N, dilation, eps, 0.0,
		L, C, BLOCK_C=triton.next_power_of_2(C), BLOCK_L=32, LEFT_FIRST=False,
		num_warps=4
	)
	return x_hat


def _forward(x, w, w1, w2, dilation, scale, eps, start, end):
	N, L, C = x.shape
	H = w1.shape[0]
	BLOCK_C = triton.next_power_of_2(C)
	num_chunks = triton.cdiv(L, 64)

	partial = torch.empty((2, N, num_chunks), dtype=torch.float32, device=x.device)
	unused = torch.empty((1,), dtype=x.dtype, device=x.device)
	_forward_sums_kernel[(N, num_chunks)](
		x, w, partial, unused,
		x.stride(0), N, num_chunks, dilation, -1,
		L, C, BLOCK_C=BLOCK_C, BLOCK_L=64, LEFT_FIRST=False,
		num_warps=8 if BLOCK_C > 128 else 4
	)
	total = partial.sum(dim=2)

	if BLOCK_C > 128:
		x_hat = _normalize(x, w, total, dilation, eps)[:, start:end]
		hidden = torch.mm(x_hat.reshape(-1, C), w1.t())
		del x_hat
		hidden = torch.nn.functional.gelu(hidden, approximate='tanh')
		out = torch.mm(hidden, w2.t()).view(N, end - start, C)
		del hidden
		out = x[:, start:end] + out * scale
		return _pad_rows(out, start, L - end), total

	tf32 = x.dtype == torch.float32 and torch.backends.cuda.matmul.allow_tf32
	if tf32:
		w1, w2 = _round_weight(w1), _round_weight(w2)

	y = torch.empty_like(x)
	BLOCK_L, BLOCK_H, num_warps, num_stages = _FORWARD_SETTINGS[
		(x.dtype != torch.float32, max(BLOCK_C, 64))]
	BLOCK_H = min(BLOCK_H, triton.next_power_of_2(H))
	_block_forward_kernel[(N, triton.cdiv(end - start, BLOCK_L))](
		x, w, total, w1, w2, y,
		x.stride(0), N, dilation, start, end, eps, scale,
		L, C, H, BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L, BLOCK_H=BLOCK_H,
		TF32=tf32, PRECISION="tf32" if tf32 else "ieee",
		num_warps=num_warps, num_stages=num_stages
	)
	return y, total


def _gradient_setting(dilation, BLOCK_C):
	"""ROWS, STEPS and `num_warps` of `_block_gradient_kernel`."""

	rows = 1
	while rows < 4 and dilation % (2*rows) == 0:
		rows *= 2
	if rows < 4:
		return rows, 8, 4
	if BLOCK_C == 128:
		return rows, 8 if dilation < 256 else 16, 8
	return rows, 16, 4


def _backward(dy, x, w, w1, w2, total, dilation, scale, eps, start, end):
	N, L, C = x.shape
	H = w1.shape[0]
	rows = end - start
	BLOCK_C = triton.next_power_of_2(C)
	dtype = x.dtype
	low1, low2 = w1.to(dtype), (w2 * scale).to(dtype)

	x_hat = _normalize(x, w, total, dilation, eps)[:, start:end].reshape(-1, C)
	d_out = dy[:, start:end].reshape(-1, C)
	hidden = torch.mm(x_hat, low1.t())
	d_hidden = torch.mm(d_out, low2)

	num_chunks = triton.cdiv(rows, _HIDDEN_ROWS)
	partial = torch.empty((2, N, num_chunks), dtype=torch.float32, device=x.device)
	_hidden_kernel[(N, num_chunks)](
		hidden, d_hidden, w1.sum(dim=1, dtype=torch.float32), partial,
		N, num_chunks,
		rows, H, BLOCK_H=triton.next_power_of_2(H), BLOCK_L=_HIDDEN_ROWS,
		num_warps=_HIDDEN_WARPS
	)
	d_total = partial.sum(dim=2)

	dw2 = _product(d_out.t(), hidden) * scale
	del hidden
	dw1 = _product(d_hidden.t(), x_hat)
	del x_hat
	dx_hat = torch.mm(d_hidden, low1)
	del d_hidden

	ROWS, STEPS, num_warps = _gradient_setting(dilation, BLOCK_C)
	tiles, spans = dilation // ROWS, triton.cdiv(L, STEPS * dilation)
	dx = torch.empty_like(x)
	dw = torch.empty((N * tiles * spans, 3 * C), dtype=torch.float32,
		device=x.device)
	_block_gradient_kernel[(N, tiles, spans)](
		dx_hat, dy, x, w, total, d_total, dx, dw,
		x.stride(0), rows * C, N, dilation, tiles, spans, start, end, eps,
		L, C, BLOCK_C=BLOCK_C, ROWS=ROWS, STEPS=STEPS,
		num_warps=num_warps
	)
	return dx, dw.sum(dim=0).view(3, C), dw1.to(w1.dtype), dw2.to(w2.dtype)


class BlockFunc(torch.autograd.Function):
	"""A whole Cheri Block that keeps only its input for the backward.

	Rows of the output outside of [start, end) are not computed, and the
	gradient there is taken to be zero.
	"""

	@staticmethod
	def forward(ctx, x, w, w1, w2, dilation, scale, eps, start, end):
		y, total = _forward(x, w, w1.to(x.dtype), w2.to(x.dtype), dilation,
			scale, eps, start, end)
		ctx.save_for_backward(x, w, w1, w2, total)
		ctx.dilation, ctx.scale, ctx.eps = dilation, scale, eps
		ctx.start, ctx.end = start, end
		return y

	@staticmethod
	@first_derivative_only
	def backward(ctx, dy):
		x, w, w1, w2, total = ctx.saved_tensors
		grads = _backward(dy.contiguous(), x, w, w1, w2, total, ctx.dilation,
			ctx.scale, ctx.eps, ctx.start, ctx.end)
		return (*grads, None, None, None, None, None)


def _head_products(x, w, b, start, end):
	"""Positions [start, end) of a same-padded convolution of (N, L, C) input."""

	N, L, C = x.shape
	O, _, K = w.shape
	first, last = start - K//2, end + K//2
	P = last - first

	u = _pad_rows(x[:, max(first, 0):min(last, L)], max(-first, 0),
		max(last - L, 0))
	columns = w.to(x.dtype).transpose(1, 2).reshape(O*K, C)
	products = _product(u.reshape(N*P, C), columns.t())
	# torch.compile can pad the rows of `products` in memory, so the diagonals
	# are taken with views, which follow its strides.
	y = products.view(N, P, O, K).unfold(1, K, 1).diagonal(dim1=3, dim2=4)
	y = y.sum(dim=3).transpose(1, 2) + b.to(torch.float32)[None, :, None]
	return y.to(x.dtype)


class HeadFunc(torch.autograd.Function):
	"""Positions [start, end) of a same-padded convolution of (N, L, C) input.

	The product of every input position with every tap is one matrix product,
	and an output position is the sum of a diagonal of it.
	"""

	@staticmethod
	def forward(ctx, x, w, b, start, end):
		y = _head_products(x, w, b, start, end)
		ctx.save_for_backward(x, w, b)
		ctx.start, ctx.end = start, end
		return y

	@staticmethod
	@first_derivative_only
	def backward(ctx, dy):
		x, w, b = ctx.saved_tensors
		N, L, C = x.shape
		O, _, K = w.shape
		first, last = ctx.start - K//2, ctx.end + K//2
		P = last - first
		before, after = max(-first, 0), max(last - L, 0)

		# Position p of the input meets output position p - k at tap k, which is
		# a window of the gradient once the taps are flipped.
		d_products = torch.nn.functional.pad(dy, (K - 1, K - 1)).unfold(2, K, 1)
		d_products = d_products.permute(0, 2, 1, 3).reshape(N*P, O*K)
		columns = w.to(x.dtype).flip(2).transpose(1, 2).reshape(O*K, C)
		dx = torch.mm(d_products, columns).view(N, P, C)[:, before:P - after]
		dx = _pad_rows(dx, max(first, 0), max(L - last, 0))
		u = _pad_rows(x[:, max(first, 0):min(last, L)], before, after)
		dw = _product(d_products.t(), u.reshape(N*P, C))
		dw = dw.view(O, K, C).transpose(1, 2).flip(2).to(w.dtype)
		db = dy.sum(dim=(0, 2), dtype=torch.float32).to(b.dtype)
		return dx, dw, db, None, None


def supports_ends(x, w):
	"""Whether :class:`StemFunc` and :class:`HeadFunc` are used for a model.

	Parameters
	----------
	x: torch.Tensor, shape=(N, A, L)
		The input to the model.

	w: torch.Tensor, shape=(O, C, K)
		The weights of the profile head.

	Returns
	-------
	supported: bool
		True if `x` is on an NVIDIA GPU and needs no gradient, and the head has
		few enough outputs to be faster as a matrix product than in cuDNN.
	"""

	return (torch.version.cuda is not None and x.is_cuda
		and not x.requires_grad and w.shape[0] * w.shape[2] <= _MAX_HEAD_COLUMNS)


@triton.jit
def _stem_kernel(
	X_ptr, W_ptr, B_ptr, Y_ptr,
	stride_xn,
	L: tl.constexpr,
	A: tl.constexpr,
	K: tl.constexpr,
	C: tl.constexpr,
	BLOCK_L: tl.constexpr,
	BLOCK_W: tl.constexpr,
	BLOCK_C: tl.constexpr,
	TF32: tl.constexpr,
	WIDE: tl.constexpr
):
	"""The GELU of a same-padded convolution of (N, A, L) input, as (N, L, C)."""
	pid_l = tl.program_id(0)
	pid_n = tl.program_id(1)
	if WIDE:
		pid_n = pid_n.to(tl.int64)
	offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)[:, None]
	offs_c = tl.arange(0, BLOCK_C)[None, :]

	b = tl.load(B_ptr + offs_c, mask=offs_c < C, other=0.0).to(tl.float32)
	z = tl.zeros((BLOCK_L, BLOCK_C), dtype=tl.float32) + b

	# Column j of a window is channel j // K at tap j % K.
	for j in range(0, A*K, BLOCK_W):
		offs_w = j + tl.arange(0, BLOCK_W)
		channel = (offs_w // K)[None, :]
		position = offs + (offs_w % K)[None, :] - K // 2
		mask = (offs < L) & (channel < A) & (position >= 0) & (position < L)
		windows = tl.load(X_ptr + pid_n * stride_xn + channel*L + position,
			mask=mask, other=0.0).to(tl.float32)

		rows_w = offs_w[:, None]
		w = tl.load(W_ptr + offs_c*A*K + rows_w,
			mask=(rows_w < A*K) & (offs_c < C), other=0.0).to(tl.float32)

		# What TF32 leaves of each operand is a product of its own. One-hot
		# input leaves nothing.
		if TF32:
			high = _round_tf32(w)
			windows_high = _round_tf32(windows)
			z = tl.dot(windows_high, high, z, input_precision="tf32")
			z = tl.dot(windows_high, w - high, z, input_precision="tf32")
			z = tl.dot(windows - windows_high, high, z, input_precision="tf32")
		else:
			z = tl.dot(windows, w, z, input_precision="ieee")

	y = z * _gelu_gate(z)
	tl.store(Y_ptr + (pid_n * L + offs)*C + offs_c, y.to(Y_ptr.dtype.element_ty),
		mask=(offs < L) & (offs_c < C))


def stem(x, w, b):
	"""The tanh GELU of the output of :class:`StemFunc`, without gradients.

	One kernel, so that nothing but the output is allocated. The product has
	the precision of float32.
	"""

	N, A, L = x.shape
	C, _, K = w.shape
	x, w = x.contiguous(), w.contiguous()
	# The kernel is compiled for one length. When torch.compile traces the
	# length as a symbol, an output allocated before it is fixed keeps symbolic
	# strides, which the blocks cannot read.
	L = operator.index(L)
	y = torch.empty((N, L, C), dtype=x.dtype, device=x.device)
	BLOCK_L, BLOCK_W = (128, 32) if C <= 128 else (64, 16)
	if N == 1:
		# One example does not fill the GPU with larger tiles.
		BLOCK_L, BLOCK_W = 16, 32
	_stem_kernel[(triton.cdiv(L, BLOCK_L), N)](
		x, w, b, y,
		A * L, L, A, K, C,
		BLOCK_L=BLOCK_L, BLOCK_W=BLOCK_W,
		BLOCK_C=max(16, triton.next_power_of_2(C)),
		TF32=_has_tf32(x.device.index),
		WIDE=needs_wide_positions(N, L, max(A, C)), num_warps=4
	)
	return y


def head(x, w, b, start, end):
	"""The output of :class:`HeadFunc`, for a pass without gradients.

	The outputs are computed a few at a time, so that their products take no
	more than 1.5 times the memory of a float32 `x`, or twice that of a
	16-bit one, unless one output alone takes more. The split does not depend
	on the batch size, for which torch.compile would compile again.
	"""

	O, C, K = w.shape
	size = max(1, (3 * C // 2 if x.dtype == torch.float32 else C) // K)
	y = [_head_products(x, w[i:i+size], b[i:i+size], start, end)
		for i in range(0, O, size)]
	return torch.cat(y, dim=1) if len(y) > 1 else y[0]


def mean_positions(x):
	"""The mean of a (N, L, C) input over its positions, in float32.

	PyTorch allocates a buffer about the size of the input to reduce 1,024
	positions or more on a GPU, so a longer input is summed in pieces.
	"""

	L, size = x.shape[1], 256
	if L < 1024:
		return torch.mean(x, dim=1, dtype=torch.float32)

	n = L // size
	pieces = x[:, :n*size].unflatten(1, (n, size))
	y = pieces.sum(dim=2, dtype=torch.float32).sum(dim=1)
	if L % size:
		y = y + x[:, n*size:].sum(dim=1, dtype=torch.float32)
	return y / L


def _windows(x, K):
	"""The K positions around each position of (N, A, L) input, as rows."""

	N, A, L = x.shape
	x = torch.nn.functional.pad(x, (K//2, K//2)).unfold(2, K, 1)
	return x.permute(0, 2, 1, 3).reshape(N*L, A*K)


class StemFunc(torch.autograd.Function):
	"""A same-padded convolution of (N, A, L) input into (N, L, C) output.

	The input gets no gradient.
	"""

	@staticmethod
	def forward(ctx, x, w, b):
		N, A, L = x.shape
		C, _, K = w.shape
		y = _product(_windows(x, K), w.to(x.dtype).reshape(C, A*K).t())
		ctx.save_for_backward(x, w, b)
		return (y + b.to(torch.float32)).to(x.dtype).view(N, L, C)

	@staticmethod
	@first_derivative_only
	def backward(ctx, dy):
		x, w, b = ctx.saved_tensors
		C, A, K = w.shape
		dy = dy.reshape(-1, C)
		dw = _product(dy.t(), _windows(x, K)).view(C, A, K).to(w.dtype)
		return None, dw, dy.sum(dim=0, dtype=torch.float32).to(b.dtype)
