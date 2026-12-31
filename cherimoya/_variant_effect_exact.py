# _variant_effect_exact.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""
Log-counts of sequences that differ in length.

The model's own kernels are compiled again for each length of sequence, and an
insertion or deletion changes the length. The kernels here take the length of
each sequence as they run, so sequences of any lengths share a batch. They make
the model's prediction of the log-counts, and differ from the model in that

* the stem reads the characters of the sequences rather than their one-hot
  encoding;
* the matrix products are in float16, which rounds to 11 bits where the
  model's bfloat16 rounds to 8;
* the profile is not computed, and the last block gives each position's part of
  the log-counts in place of its output, which saves its second matrix product.

This module needs a GPU and Triton. It is private: `cherimoya.variant_effect`
runs it as its exact path.
"""

import torch

from ._standard_model import not_standard
from .cheri import CONV_NORM_EPS
from .cheri import HAS_TRITON

if HAS_TRITON:
	import triton
	import triton.language as tl

	from ._block_kernels import _gelu
	from ._block_kernels import _has_tf32
	from ._block_kernels import _round_tf32


HIDDEN_ROWS = 32
"""Hidden units per tile. It must divide the number of hidden units."""

STATS_ROWS = 64
"""Positions per partial sum of a convolution."""

MLP_SETTINGS = (dict(BLOCK_L=64, num_warps=4, num_stages=3),
	dict(BLOCK_L=128, num_warps=8, num_stages=3))
"""Up to 128 filters and above, the fastest of a sweep on an H200."""


def supports(model, device):
	"""Why the kernels cannot run a model, or None if they can."""

	if not HAS_TRITON or device.type != "cuda":
		return "they need a GPU and Triton"
	reason = not_standard(model, profile=False)
	if reason is not None:
		return reason
	if any(p.dtype != torch.float32 for p in model.parameters()):
		return "a parameter is not float32"

	# Triton's smallest matrix product is 16 wide.
	C, H = model.n_filters, model.blocks[0].linear1.weight.shape[0]
	if C < 16 or C & (C - 1) or H % HIDDEN_ROWS:
		return "the numbers of filters and hidden units are not supported"
	return None


if HAS_TRITON:

	# The lengths and dilations take many values, and Triton compiles a kernel
	# again for each combination of integer arguments that are and are not
	# divisible by 16, unless they are named as `do_not_specialize`.
	#
	# Where a sequence starts in a batch's activations is computed in 64 bits,
	# since a batch can hold more than 2**31 values.

	@triton.jit(do_not_specialize=["Lmax"])
	def _stem_kernel(X_ptr, W_ptr, B_ptr, Y_ptr, Lmax,
		K: tl.constexpr, C: tl.constexpr, TF32: tl.constexpr,
		BLOCK_L: tl.constexpr, BLOCK_W: tl.constexpr):
		"""The GELU of the stem's convolution, of (N, Lmax) characters."""

		k, n = tl.program_id(0), tl.program_id(1)
		c = tl.arange(0, C)[None, :]
		i = k * BLOCK_L + tl.arange(0, BLOCK_L)[:, None]
		z = tl.zeros([BLOCK_L, C], dtype=tl.float32) + tl.load(B_ptr + c)

		# Column j of a window is whether tap j // 4 is on character j % 4.
		for first in range(0, 4 * K, BLOCK_W):
			j = first + tl.arange(0, BLOCK_W)
			p = i + (j // 4)[None, :] - K // 2
			x = tl.load(X_ptr + n * Lmax + p, mask=(p >= 0) & (p < Lmax),
				other=4)
			x = (x == (j % 4)[None, :]).to(tl.float32)
			w = tl.load(W_ptr + j[:, None] * C + c, mask=j[:, None] < 4 * K,
				other=0.0)

			# What TF32 leaves of the weights is a product of its own.
			if TF32:
				high = _round_tf32(w)
				z = tl.dot(x, high, z, input_precision="tf32")
				z = tl.dot(x, w - high, z, input_precision="tf32")
			else:
				z = tl.dot(x, w, z, input_precision="ieee")
		base = n.to(tl.int64) * Lmax * C + c
		tl.store(Y_ptr + base + i * C, _gelu(z), mask=i < Lmax)


	@triton.jit(do_not_specialize=["dilation", "Lmax", "P"])
	def _conv_kernel(X_ptr, W_ptr, Y_ptr, Length_ptr, Sum_ptr, Square_ptr,
		dilation, Lmax, P, C: tl.constexpr, ROWS: tl.constexpr):
		"""A block's convolution, and the sums of it and of its square over
		each ROWS positions of each sequence."""

		k, n = tl.program_id(0), tl.program_id(1)
		c = tl.arange(0, C)[None, :]
		i = k * ROWS + tl.arange(0, ROWS)[:, None]
		L = tl.load(Length_ptr + n)
		mask = i < L
		left, right = mask & (i >= dilation), i + dilation < L

		base = n.to(tl.int64) * Lmax * C + c
		x = X_ptr + base + i * C
		y = tl.load(x, mask=mask, other=0.0) * tl.load(W_ptr + C + c)
		y += tl.load(x - dilation * C, mask=left, other=0.0) * tl.load(W_ptr
			+ c)
		y += tl.load(x + dilation * C, mask=right, other=0.0) * tl.load(W_ptr
			+ 2 * C + c)
		tl.store(Y_ptr + base + i * C, y.to(tl.float16), mask=mask)
		tl.store(Sum_ptr + n * P + k, tl.sum(y))
		tl.store(Square_ptr + n * P + k, tl.sum(y * y))


	@triton.jit(do_not_specialize=["Lmax", "P", "trimming", "P_out"])
	def _mlp_kernel(X_ptr, Y_ptr, W1_ptr, W2_ptr, U_ptr, Lin_ptr, Length_ptr,
		Sum_ptr, Square_ptr, Out_ptr, eps, Lmax, P, trimming, P_out,
		C: tl.constexpr, H: tl.constexpr, LAST: tl.constexpr,
		BLOCK_L: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_P: tl.constexpr):
		"""The normalization and MLP of a block, added to its input.

		The last block gives the sum over each tile of the positions' parts of
		the log-counts instead, over what `trimming` leaves of a sequence."""

		k, n = tl.program_id(0), tl.program_id(1)
		cc = tl.arange(0, C)
		c = cc[None, :]
		i1 = k * BLOCK_L + tl.arange(0, BLOCK_L)
		if LAST:
			i1 += trimming
		i = i1[:, None]
		L = tl.load(Length_ptr + n)
		mask = i < L

		p = tl.arange(0, BLOCK_P)
		mean = tl.sum(tl.load(Sum_ptr + n * P + p, mask=p < P, other=0.0)
			) / (L * C)
		square = tl.sum(tl.load(Square_ptr + n * P + p, mask=p < P, other=0.0)
			) / (L * C)
		rstd = tl.rsqrt(square - mean * mean + eps)

		base = n.to(tl.int64) * Lmax * C + c
		y = tl.load(Y_ptr + base + i * C, mask=mask, other=0.0)
		y = ((y.to(tl.float32) - mean) * rstd).to(tl.float16)

		# Above 128 filters, the block's input and its output together do not fit
		# in the registers, so the output is added to the input.
		if LAST or C > 128:
			x = tl.load(X_ptr + base + i * C, mask=mask, other=0.0)
		if LAST:
			part = tl.sum(x * tl.load(Lin_ptr + c), axis=1)
		elif C > 128:
			out = x
		else:
			out = tl.zeros([BLOCK_L, C], dtype=tl.float32)

		for first in range(0, H, BLOCK_H):
			h = first + tl.arange(0, BLOCK_H)
			w1 = tl.load(W1_ptr + h[None, :] * C + cc[:, None])
			z = _gelu(tl.dot(y, w1, out_dtype=tl.float32))
			if LAST:
				part += tl.sum(z * tl.load(U_ptr + h)[None, :], axis=1)
			else:
				w2 = tl.load(W2_ptr + c * H + h[:, None])
				out = tl.dot(z.to(tl.float16), w2, out, out_dtype=tl.float32)

		if LAST:
			tl.store(Out_ptr + n * P_out + k,
				tl.sum(tl.where(i1 < L - trimming, part, 0.0)))
		else:
			if C <= 128:
				out += tl.load(X_ptr + base + i * C, mask=mask, other=0.0)
			tl.store(Out_ptr + base + i * C, out, mask=mask)


class LogCounts:
	"""A model's log-counts, with all-zero control tracks.

	Parameters
	----------
	model: cherimoya.Cherimoya
		A model for which `supports` returns None.

	group: int or None
		The signal group whose log-count is predicted, or None for the average.

	device: torch.device
		The GPU, which must be the current one.
	"""

	def __init__(self, model, group, device):
		full = lambda w: w.detach().to(device).contiguous()
		half = lambda w: w.detach().to(device, torch.float16).contiguous()
		C = self.C = model.n_filters
		self.trimming, self.tf32 = model.trimming, _has_tf32(device.index)

		linear, bias = full(model.linear.weight)[:, :C], full(model.linear.bias)
		self.linear = full(linear.mean(dim=0) if group is None
			else linear[group])
		self.bias = bias.mean() if group is None else bias[group]

		self.K = model.iconv.weight.shape[2]
		self.stem = full(model.iconv.weight.permute(2, 1, 0).reshape(-1, C))
		self.stem_bias = full(model.iconv.bias)
		self.blocks = [(block.dilation, full(block.conv.conv_weight),
			half(block.linear1.weight),
			half(block.linear2.weight * block.residual_scale))
			for block in model.blocks]
		last = model.blocks[-1]
		self.u = full(self.linear @ (full(last.linear2.weight)
			* last.residual_scale))

	@torch.no_grad()
	def __call__(self, codes, lengths):
		"""Predict the log-counts of a batch of sequences.

		Parameters
		----------
		codes: torch.Tensor, shape=(N, Lmax), dtype=torch.uint8
			The characters of the sequences, with 4 for an unknown one and
			after the end of a sequence.

		lengths: torch.Tensor, shape=(N,)
			The length of each sequence.

		Returns
		-------
		y: torch.Tensor, shape=(N,)
			The log-counts.
		"""

		(N, Lmax), C, H = codes.shape, self.C, len(self.u)
		codes, lengths = codes.contiguous(), lengths.to(torch.int32)
		new = lambda *shape, dtype=torch.float32: torch.empty(shape,
			device=codes.device, dtype=dtype)

		block_l = 128 if C <= 128 else 64
		mlp = MLP_SETTINGS[C > 128]
		P = triton.cdiv(Lmax, STATS_ROWS)
		x, out = new(N, Lmax, C), new(N, Lmax, C)
		y = new(N, Lmax, C, dtype=torch.float16)
		sums, squares = new(N, P), new(N, P)
		_stem_kernel[(triton.cdiv(Lmax, block_l), N)](codes, self.stem,
			self.stem_bias, x, Lmax, K=self.K, C=C, TF32=self.tf32,
			BLOCK_L=block_l, BLOCK_W=32, num_warps=4)

		for i, (dilation, w, w1, w2) in enumerate(self.blocks):
			last = i == len(self.blocks) - 1
			_conv_kernel[(P, N)](x, w, y, lengths, sums, squares, dilation,
				Lmax, P, C=C, ROWS=STATS_ROWS, num_warps=8, num_stages=2)

			rows = Lmax - 2 * self.trimming if last else Lmax
			P_out = triton.cdiv(rows, mlp['BLOCK_L'])
			if last:
				out = new(N, P_out)
			_mlp_kernel[(P_out, N)](x, y, w1, w2, self.u, self.linear, lengths,
				sums, squares, out, CONV_NORM_EPS, Lmax, P, self.trimming,
				P_out, C=C, H=H, LAST=last, BLOCK_H=HIDDEN_ROWS,
				BLOCK_P=triton.next_power_of_2(P), **mlp)
			x, out = out, x

		return x.sum(dim=1) / (lengths - 2 * self.trimming) + self.bias
