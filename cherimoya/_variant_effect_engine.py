# _variant_effect_engine.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""
A variant effect engine that shares the activations of the reference.

Many variants fall in each stretch of a genome, and each changes the
activations only in a window of positions that grows by each block's dilation.
The engine

* runs the model on long stretches of the reference, the `references`, each
  shared by every variant in it. A block's normalization pools over the
  sequence, so each 64 positions of a reference are normalized by the mean and
  variance of about `in_window` positions around them;
* for each variant, runs each block on the window the variant reaches, with the
  mean and variance as the changes in that window leave them;
* leaves out what those two numbers change outside of the window, and returns
  the changes in them, two `features` per block. The caller fits a linear
  correction on them from variants that were scored exactly.

The references and the variants go through the blocks together, so that the
activations of a single block are kept. The last block's output is only summed
over positions and multiplied by the weights of the log-counts, so its second
matrix product becomes a product with one vector, and only the half of its
hidden units that weigh the most are computed.

Each variant is held as its difference from the reference, the `delta`, in
float16, so that rounding is relative to the effect of the variant rather than
to the activations. Row q of a variant's window is the position q - reach of
the alternate sequence relative to the variant. An alternate allele is aligned
to the reference by its first base: every inserted base is a difference from
the reference's activations at the variant, and the positions right of the
alleles are differences from the same bases in the genome.

This module needs a GPU and Triton. It is private: `cherimoya.variant_effect`
runs it as its fast path.
"""

import numpy
import torch
import torch.nn.functional as F

from .cheri import CONV_NORM_EPS
from .cheri import HAS_TRITON
from .cheri import CheriBlock
from .cheri import FusedDilatedConvNorm
from .cheri import _cheri_conv_norm_cpu
from .cheri import _has_hooks
from .cherimoya import Cherimoya
from .cherimoya import _is_same_padded

if HAS_TRITON:
	import triton
	import triton.language as tl


MAX_ALLELE = 50
"""The longest allele the engine scores."""

DELTA_SCALE = 256.0
"""What deltas are multiplied by in float16, so that small ones stay above its
smallest normal number."""

STATS_ROWS = 64
"""How many positions of a reference share a mean and a variance."""

MAX_VARIANTS = 8192
MAX_ELEMENTS = 2**30 + 2**28
"""The most variants in a batch, and the most elements of their deltas. The
kernels index with int32."""

LENGTHS = 34816, 9216, 4608, 2304
"""The lengths of reference to choose from. Longer ones overlap less, and
shorter ones cover less that has no variant."""

MAX_ROWS = 24 * 34816
"""The most positions of references in a batch at 128 filters."""

CHUNK = 2048
"""How many variants share the buffer of the convolutions' deltas."""

HIDDEN_ROWS = 32
"""Hidden units per tile. It must divide the number of hidden units."""


def _is_tanh_gelu(module):
	return type(module) is torch.nn.GELU and module.approximate == 'tanh'


def reach(model):
	"""How far to each side a substitution changes the activations."""

	return model.iconv.weight.shape[2] // 2 + sum(block.dilation
		for block in model.blocks)


def not_standard(model):
	"""Why the weights do not tell what a model computes, or None if they do.

	Each module must be the one that `Cherimoya` builds, without hooks.
	"""

	if type(model) is not Cherimoya:
		return "the model is not a Cherimoya"
	if len(model.blocks) == 0:
		return "the model has no blocks"
	if any(type(block) is not CheriBlock for block in model.blocks):
		return "a block is not a CheriBlock"
	if not all(type(block.conv) is FusedDilatedConvNorm
			and _is_tanh_gelu(block.activation)
			and type(block.linear1) is type(block.linear2) is torch.nn.Linear
			and block.linear1.bias is None and block.linear2.bias is None
			for block in model.blocks):
		return "a layer of a block was replaced"
	if not (_is_same_padded(model.iconv) and _is_tanh_gelu(model.igelu)
			and type(model.linear) is torch.nn.Linear
			and model.linear.bias is not None):
		return "the stem or the count head was replaced"
	if _has_hooks(model.modules()):
		return "a module has a hook"
	return None


def supports(model, in_window, device):
	"""Why the engine cannot run a model, or None if it can."""

	if not HAS_TRITON or device.type != "cuda":
		return "it needs a GPU and Triton"
	reason = not_standard(model)
	if reason is not None:
		return reason
	if any(p.dtype != torch.float32 for p in model.parameters()):
		return "a parameter is not float32"

	C, H = model.n_filters, model.blocks[0].linear1.weight.shape[0]
	if C < 16 or C & (C - 1) or H % HIDDEN_ROWS:
		return "the numbers of filters and hidden units are not supported"

	# A variant's window has to lie within the exact path's, and the deltas that
	# enter the last block within the positions the log-counts average.
	right = in_window - in_window // 2
	if min(in_window // 2, right - MAX_ALLELE) < reach(model):
		return "in_window is too short for the model"
	if (min(in_window // 2, right - MAX_ALLELE) - model.trimming
			< reach(model) - model.blocks[-1].dilation):
		return "the model's output is too short"
	return None


def logcounts(model, X):
	"""The log-counts a standard model predicts for one-hot sequences with
	all-zero control tracks, in PyTorch operations only.

	The model's own kernels are compiled for each length of sequence, which
	takes longer than this does when there are few sequences of a length."""

	x = model.igelu(model.iconv(X)).transpose(1, 2)
	for block in model.blocks:
		y = _cheri_conv_norm_cpu(x, block.conv.conv_weight, block.dilation)
		y = block.linear2(block.activation(block.linear1(y)))
		x = x + y * block.residual_scale

	x = x[:, model.trimming:x.shape[1] - model.trimming].float().mean(dim=1)
	if model.n_control_tracks > 0:
		x = F.pad(x, (0, 1))
	return model.linear(x)


if HAS_TRITON:

	# Triton compiles a kernel again for each combination of integer arguments
	# that are and are not divisible by 16. The windows and the dilations take
	# many combinations, so the kernels name them as `do_not_specialize`.

	@triton.jit
	def _gelu(x):
		"""The tanh GELU, x * sigmoid(2 * a * (x + b * x**3))."""

		r = tl.rsqrt(1.0 + tl.exp2(-2.3022082 * x * (1.0 + 0.044715 * x * x)))
		return x * r * r


	@triton.jit
	def _convolve(x_ptr, i, dilation, w_ptr, c, mask, L, C: tl.constexpr):
		"""Rows i of the depthwise convolution of an (L, C) reference."""

		x = x_ptr + i * C + c
		left, right = mask & (i >= dilation), mask & (i + dilation < L)
		x1 = tl.load(x, mask=mask, other=0.0).to(tl.float32)
		x0 = tl.load(x - dilation * C, mask=left, other=0.0).to(tl.float32)
		x2 = tl.load(x + dilation * C, mask=right, other=0.0).to(tl.float32)
		y = (x0 * tl.load(w_ptr + c) + x1 * tl.load(w_ptr + C + c)
			+ x2 * tl.load(w_ptr + 2 * C + c))
		return y, x1


	@triton.jit(do_not_specialize=["dilation"])
	def _reference_sums_kernel(X_ptr, W_ptr, Sum_ptr, Square_ptr, dilation, P,
		L: tl.constexpr, C: tl.constexpr, ROWS: tl.constexpr):
		"""Sums of a block's convolution, and of its square, over each ROWS
		positions of each reference."""

		k, r = tl.program_id(0), tl.program_id(1)
		i = k * ROWS + tl.arange(0, ROWS)[:, None]
		y, _ = _convolve(X_ptr + r * L * C, i, dilation, W_ptr,
			tl.arange(0, C)[None, :], i < L, L, C)
		y = tl.where(i < L, y, 0.0)
		tl.store(Sum_ptr + r * P + k, tl.sum(y))
		tl.store(Square_ptr + r * P + k, tl.sum(y * y))


	@triton.jit(do_not_specialize=["dilation"])
	def _reference_kernel(X_ptr, W_ptr, W1_ptr, W2_ptr, U_ptr, Lin_ptr,
		Mean_ptr, Rstd_ptr, Y_ptr, Centered_ptr, Hidden_ptr, Projected_ptr,
		RowSum_ptr, RowSquare_ptr, dilation, P,
		L: tl.constexpr, C: tl.constexpr, H: tl.constexpr, ROWS: tl.constexpr,
		LAST: tl.constexpr, BLOCK_L: tl.constexpr, BLOCK_H: tl.constexpr):
		"""A block on the references, keeping what the variants need: the
		convolution less its mean, the hidden units before the GELU, and the
		former's sums over filters.

		The last block gives each position's part of the log-counts in place of
		its output."""

		T = W1_ptr.dtype.element_ty
		r = tl.program_id(1)
		i1 = tl.program_id(0) * BLOCK_L + tl.arange(0, BLOCK_L)
		i, cc = i1[:, None], tl.arange(0, C)
		c, mask, mask1 = cc[None, :], i < L, i1 < L
		o, o1 = r * L + i, r * L + i1
		p = r * P + tl.program_id(0) * BLOCK_L // ROWS

		y, x = _convolve(X_ptr + r * L * C, i, dilation, W_ptr, c, mask, L, C)
		y = tl.where(mask, y - tl.load(Mean_ptr + p), 0.0)
		tl.store(Centered_ptr + o * C + c, y.to(tl.float16), mask=mask)
		tl.store(RowSum_ptr + o1, tl.sum(y, axis=1), mask=mask1)
		tl.store(RowSquare_ptr + o1, tl.sum(y * y, axis=1), mask=mask1)

		y = (y * tl.load(Rstd_ptr + p)).to(T)
		if LAST:
			projected = tl.sum(x * tl.load(Lin_ptr + c), axis=1)
		else:
			out = tl.zeros([BLOCK_L, C], dtype=tl.float32)

		for first in range(0, H, BLOCK_H):
			h = first + tl.arange(0, BLOCK_H)
			w1 = tl.load(W1_ptr + h[None, :] * C + cc[:, None])
			z = tl.dot(y, w1, out_dtype=tl.float32)
			tl.store(Hidden_ptr + o * H + h[None, :], z.to(tl.float16),
				mask=mask)
			if LAST:
				projected += tl.sum(_gelu(z) * tl.load(U_ptr + h)[None, :],
					axis=1)
			else:
				w2 = tl.load(W2_ptr + c * H + h[:, None])
				out = tl.dot(_gelu(z).to(T), w2, out, out_dtype=tl.float32)

		if LAST:
			tl.store(Projected_ptr + o1, projected, mask=mask1)
		else:
			tl.store(Y_ptr + o * C + c, (out + x).to(Y_ptr.dtype.element_ty),
				mask=mask)


	@triton.jit
	def _aligned(p, v, n_ref, n_alt, INDEL: tl.constexpr):
		"""The reference's position for position p of the alternate."""

		if INDEL:
			p = tl.where(p < v + n_alt, tl.minimum(p, v), p - n_alt + n_ref)
		return p


	@triton.jit
	def _convolve_delta(X_ptr, Ref_ptr, W_ptr, q, c, v, n_ref, n_alt, first, E,
		REACH, dilation, scale, mask, L, C: tl.constexpr, INDEL: tl.constexpr):
		"""Rows q of the delta of the convolution of one variant, and the
		positions of the reference they are differences from. X holds the rows
		[first, first + E) of the delta of the convolution's input."""

		w0, w1 = tl.load(W_ptr + c), tl.load(W_ptr + C + c)
		w2 = tl.load(W_ptr + 2 * C + c)
		k = q - first
		x = X_ptr + k * C + c
		in0 = mask & (k >= dilation) & (k - dilation < E)
		in1 = mask & (k >= 0) & (k < E)
		in2 = mask & (k + dilation >= 0) & (k + dilation < E)
		y = tl.load(x, mask=in1, other=0.0).to(tl.float32) * w1
		y += tl.load(x - dilation*C, mask=in0, other=0.0).to(tl.float32) * w0
		y += tl.load(x + dilation*C, mask=in2, other=0.0).to(tl.float32) * w2

		p = v - REACH + q
		m = _aligned(p, v, n_ref, n_alt, INDEL)
		if INDEL:
			# Where the alleles lie between a position and its neighbor, the
			# two sequences have different bases that far away.
			ref = Ref_ptr + c
			a = _aligned(p - dilation, v, n_ref, n_alt, INDEL)
			b = _aligned(p + dilation, v, n_ref, n_alt, INDEL)
			at_a = mask & (a != m - dilation) & (m >= dilation)
			at_b = mask & (b != m + dilation) & (m + dilation < L)
			xa = tl.load(ref + a*C, mask=at_a, other=0.0).to(tl.float32)
			xm = tl.load(ref + (m - dilation)*C, mask=at_a, other=0.0)
			y += scale * (xa - xm.to(tl.float32)) * w0
			xb = tl.load(ref + b*C, mask=at_b, other=0.0).to(tl.float32)
			xm = tl.load(ref + (m + dilation)*C, mask=at_b, other=0.0)
			y += scale * (xb - xm.to(tl.float32)) * w2

		return tl.where(mask, y, 0.0), m


	@triton.jit(do_not_specialize=["low", "rows", "first", "E", "dilation",
		"P", "REACH"])
	def _delta_kernel(X_ptr, Ref_ptr, Centered_ptr, W_ptr, V_ptr, D_ptr,
		Sum_ptr, Square_ptr, low, rows, first, E, REACH, dilation, scale,
		inverse, P, L: tl.constexpr, C: tl.constexpr, INDEL: tl.constexpr,
		STORE: tl.constexpr, BLOCK_L: tl.constexpr):
		"""The delta of a block's convolution on each variant's window, and what
		it adds to the convolution's sum and to its sum of squares."""

		k, n = tl.program_id(0), tl.program_id(1)
		c = tl.arange(0, C)[None, :]
		i = k * BLOCK_L + tl.arange(0, BLOCK_L)[:, None]
		mask = i < rows
		r, v = tl.load(V_ptr + n * 4) * L, tl.load(V_ptr + n * 4 + 1)
		n_ref, n_alt = tl.load(V_ptr + n*4 + 2), tl.load(V_ptr + n*4 + 3)

		y, m = _convolve_delta(X_ptr + n * E * C, Ref_ptr + r * C, W_ptr,
			low + i, c, v, n_ref, n_alt, first, E, REACH, dilation, scale, mask,
			L, C, INDEL)
		if STORE:
			tl.store(D_ptr + (n * rows + i) * C + c, y.to(tl.float16), mask=mask)

		y *= inverse
		y0 = tl.load(Centered_ptr + (r + m) * C + c, mask=mask, other=0.0)
		tl.store(Sum_ptr + n * P + k, tl.sum(y))
		tl.store(Square_ptr + n * P + k,
			tl.sum(y * (2.0 * y0.to(tl.float32) + y)))


	@triton.jit(do_not_specialize=["P", "PR", "b", "n_features", "in_window"])
	def _statistics_kernel(Sum_ptr, Square_ptr, V_ptr, RowSum_ptr,
		RowSquare_ptr, Var_ptr, Feature_ptr, Mean_ptr, Drstd_ptr, Rstd_ptr,
		P, PR, in_window, b, n_features, eps, L: tl.constexpr, C: tl.constexpr,
		ROWS: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_A: tl.constexpr,
		INDEL: tl.constexpr):
		"""The change in the mean and in the reciprocal standard deviation that
		each variant makes, and the latter's new value. The convolution is taken
		less the reference's mean, so its mean over the reference is zero."""

		n = tl.program_id(0)
		p = n * P + tl.arange(0, BLOCK_P)
		mask = tl.arange(0, BLOCK_P) < P
		total = tl.sum(tl.load(Sum_ptr + p, mask=mask, other=0.0))
		square = tl.sum(tl.load(Square_ptr + p, mask=mask, other=0.0))
		r, v = tl.load(V_ptr + n * 4), tl.load(V_ptr + n * 4 + 1)
		var = tl.load(Var_ptr + r * PR + v // ROWS)
		count, extra = 1.0 * in_window * C, 0.0

		if INDEL:
			# The alternate has n_alt copies of the variant's position in place
			# of the n_ref positions of the reference allele.
			n_ref, n_alt = tl.load(V_ptr + n*4 + 2), tl.load(V_ptr + n*4 + 3)
			at = r * L + v
			o = tl.arange(0, BLOCK_A)
			total += (n_alt * tl.load(RowSum_ptr + at)
				- tl.sum(tl.load(RowSum_ptr + at + o, mask=o < n_ref,
					other=0.0)))
			square += (n_alt * tl.load(RowSquare_ptr + at)
				- tl.sum(tl.load(RowSquare_ptr + at + o, mask=o < n_ref,
					other=0.0)))
			extra = 1.0 * C * (n_alt - n_ref)
			count += extra

		rstd = tl.rsqrt(var)
		mean = total / count
		change = ((square - extra * (var - eps)) / count - mean * mean) / var
		ratio = -change / (1.0 + change + tl.sqrt(1.0 + change))
		tl.store(Feature_ptr + n * n_features + 2 * b, mean * rstd)
		tl.store(Feature_ptr + n * n_features + 2 * b + 1, ratio)
		tl.store(Mean_ptr + n, mean)
		tl.store(Drstd_ptr + n, rstd * ratio)
		tl.store(Rstd_ptr + n, rstd * (1.0 + ratio))


	@triton.jit(do_not_specialize=["low", "rows", "first", "E", "REACH"])
	def _mlp_kernel(X_ptr, D_ptr, Centered_ptr, Hidden_ptr, W1_ptr, W2_ptr,
		V_ptr, Mean_ptr, Drstd_ptr, Rstd_ptr, M, low, rows, first, E, REACH,
		scale, inverse, L: tl.constexpr, C: tl.constexpr, H: tl.constexpr,
		INDEL: tl.constexpr, BLOCK_L: tl.constexpr, BLOCK_H: tl.constexpr):
		"""Adds the delta of a block's MLP to that of the block's input."""

		j = (tl.program_id(0) * BLOCK_L + tl.arange(0, BLOCK_L))[:, None]
		cc = tl.arange(0, C)
		c, mask = cc[None, :], j < M
		n, i = tl.where(mask, j // rows, 0), j % rows
		r, v = tl.load(V_ptr + n * 4) * L, tl.load(V_ptr + n * 4 + 1)
		n_ref, n_alt = tl.load(V_ptr + n*4 + 2), tl.load(V_ptr + n*4 + 3)
		m = r + _aligned(v - REACH + low + i, v, n_ref, n_alt, INDEL)

		y0 = tl.load(Centered_ptr + m * C + c, mask=mask, other=0.0)
		dy = tl.load(D_ptr + j * C + c, mask=mask, other=0.0).to(tl.float32)
		dy = ((dy - tl.load(Mean_ptr + n) * scale) * tl.load(Rstd_ptr + n)
			+ y0.to(tl.float32) * (tl.load(Drstd_ptr + n) * scale))
		dy = tl.where(mask, dy, 0.0).to(tl.float16)

		out = tl.zeros([BLOCK_L, C], dtype=tl.float32)
		for start in range(0, H, BLOCK_H):
			h = start + tl.arange(0, BLOCK_H)
			w1 = tl.load(W1_ptr + h[None, :] * C + cc[:, None])
			w2 = tl.load(W2_ptr + c * H + h[:, None])
			z = tl.load(Hidden_ptr + m * H + h[None, :], mask=mask,
				other=0.0).to(tl.float32)
			dz = tl.dot(dy, w1, out_dtype=tl.float32) * inverse
			dz = (_gelu(z + dz) - _gelu(z)) * scale
			out = tl.dot(dz.to(tl.float16), w2, out, out_dtype=tl.float32)

		x = X_ptr + (n * E + low - first + i) * C + c
		out += tl.load(x, mask=mask, other=0.0)
		tl.store(x, out.to(tl.float16), mask=mask)


	@triton.jit(do_not_specialize=["low", "stop", "P", "first", "E", "REACH",
		"dilation"])
	def _last_kernel(X_ptr, Ref_ptr, Centered_ptr, Hidden_ptr, W_ptr, W1_ptr,
		U_ptr, V_ptr, Mean_ptr, Drstd_ptr, Rstd_ptr, Out_ptr, low, stop, P,
		first, E, REACH, dilation, scale, inverse,
		L: tl.constexpr, C: tl.constexpr, H: tl.constexpr, INDEL: tl.constexpr,
		BLOCK_L: tl.constexpr, BLOCK_H: tl.constexpr):
		"""What the MLP of the last block adds to the change in the summed
		log-count weights, over the positions that the log-counts average."""

		k, n = tl.program_id(0), tl.program_id(1)
		q = low + (k * BLOCK_L + tl.arange(0, BLOCK_L))[:, None]
		cc = tl.arange(0, C)
		c = cc[None, :]
		r, v = tl.load(V_ptr + n * 4) * L, tl.load(V_ptr + n * 4 + 1)
		n_ref, n_alt = tl.load(V_ptr + n*4 + 2), tl.load(V_ptr + n*4 + 3)
		mask = q < stop
		if INDEL:
			mask = q < stop + n_alt - n_ref

		dy, m = _convolve_delta(X_ptr + n * E * C, Ref_ptr + r * C, W_ptr, q,
			c, v, n_ref, n_alt, first, E, REACH, dilation, scale, mask, L, C,
			INDEL)
		y0 = tl.load(Centered_ptr + (r + m) * C + c, mask=mask, other=0.0)
		dy = ((dy - tl.load(Mean_ptr + n) * scale) * tl.load(Rstd_ptr + n)
			+ y0.to(tl.float32) * (tl.load(Drstd_ptr + n) * scale))
		dy = tl.where(mask, dy, 0.0).to(tl.float16)

		out = 0.0
		for start in range(0, H, BLOCK_H):
			h = start + tl.arange(0, BLOCK_H)
			w1 = tl.load(W1_ptr + h[None, :] * C + cc[:, None])
			z = tl.load(Hidden_ptr + (r + m) * H + h[None, :], mask=mask,
				other=0.0).to(tl.float32)
			dz = tl.dot(dy, w1, out_dtype=tl.float32) * inverse
			out += tl.sum((_gelu(z + dz) - _gelu(z))
				* tl.load(U_ptr + h)[None, :])
		tl.store(Out_ptr + n * P + k, out)


class _Variants:
	"""The variants of a batch that share a width, and their deltas.

	`table` has a row per variant: its reference, its position there, and the
	lengths of its two alleles.
	"""

	def __init__(self, table, alt, first, n_rows, n_features, C):
		new = lambda *shape: torch.empty(shape, device=table.device)
		self.table, self.alt, self.first = table, alt, first
		self.N, self.width, self.E = len(table), alt.shape[1], n_rows
		self.indel = self.width > 1
		self.X = torch.zeros(self.N, n_rows, C, dtype=torch.float16,
			device=table.device)
		self.features = new(self.N, n_features)
		self.mean, self.drstd, self.rstd = new(3, self.N)


def _aligned_torch(p, v, n_ref, n_alt):
	return torch.where(p < v + n_alt, torch.minimum(p, v), p - n_alt + n_ref)


class Engine:
	"""Scores variants against references that they share.

	Parameters
	----------
	model: cherimoya.Cherimoya
		A model for which `supports` returns None.

	group: int or None
		The signal group whose log-count is scored, or None for the average.

	in_window: int
		The length of the reference sequence that a variant is defined on.

	device: torch.device
		The GPU, which must be the current one.
	"""

	def __init__(self, model, group, in_window, device):
		C, blocks = model.n_filters, model.blocks
		half = lambda w: w.detach().to(device, torch.float16).contiguous()
		full = lambda w: w.detach().to(device).contiguous()

		self.C, self.in_window, self.device = C, in_window, device
		self.reach, self.trimming = reach(model), model.trimming
		self.n_out = in_window - 2 * model.trimming
		self.block_l = 64 if C <= 128 else 32
		self.halvings = 0

		linear = model.linear.weight.detach()[:, :C]
		self.linear = full(linear.mean(dim=0) if group is None
			else linear[group])

		self.blocks = [(block.dilation, full(block.conv.conv_weight),
			half(block.linear1.weight),
			half(block.linear2.weight * block.residual_scale))
			for block in blocks]

		# The hidden units of the last block that weigh the most. A unit's
		# weight is how it enters the log-counts times the size of its input's
		# weights.
		w1, w2 = full(blocks[-1].linear1.weight), self.blocks[-1][3]
		u = (full(blocks[-1].linear2.weight) * blocks[-1].residual_scale
			).t() @ self.linear
		n = max(1, len(u) // 2 // HIDDEN_ROWS) * HIDDEN_ROWS
		kept = (u.abs() * w1.norm(dim=1)).topk(n).indices.sort().values
		self.u = u[kept].contiguous()
		self.blocks[-1] = (*self.blocks[-1][:2], half(w1[kept]), w2)

		# What each character adds to the stem at each offset, with zeros for
		# an unknown one, and the change that each substitution makes.
		self.iconv, self.bias = full(model.iconv.weight), full(model.iconv.bias)
		K = self.K = self.iconv.shape[2]
		table = torch.zeros(K, 5, C, device=device)
		table[:, :4] = self.iconv.permute(2, 1, 0)
		self.table = table.reshape(5 * K, C)
		flipped = table.flip(0)[:, :4]
		self.substitutions = (flipped[:, None] - flipped[:, :, None]
			).permute(1, 2, 0, 3).reshape(16, K, C)

	@property
	def edge(self):
		"""The fewest positions a reference needs to each side of a variant. A
		window is as wide as the longest allele of its batch needs, and a
		deletion moves its last rows further right."""

		return self.reach + 2 * MAX_ALLELE + 1

	@property
	def max_variants(self):
		"""The most variants a batch can hold."""

		rows = 2 * self.reach + 1 + MAX_ALLELE
		return max(1, min(MAX_VARIANTS, MAX_ELEMENTS // (rows * self.C)))

	def pack(self, positions, length, limit):
		"""Place references of one length over the variants of a chromosome.

		Parameters
		----------
		positions: numpy.ndarray, shape=(n,)
			The variants' positions, in order.

		length: int
			The length of the references.

		limit: int
			The length of the chromosome.

		Returns
		-------
		starts: numpy.ndarray, shape=(R,)
			Where each reference starts.

		firsts: numpy.ndarray, shape=(R + 1,)
			The first variant of each reference, and then n.
		"""

		# Statistics are only pooled over `in_window` positions where there are
		# that many around the variant.
		edge = self.edge
		if length >= 4 * self.in_window:
			edge = max(edge, self.in_window // 2 + STATS_ROWS)

		starts, firsts, i, n = [], [], 0, len(positions)
		while i < n:
			j = numpy.searchsorted(positions, positions[i] + length - 2 * edge,
				"left")
			j = min(int(j), i + self.max_variants)
			middle = (int(positions[i]) + int(positions[j - 1])) // 2
			starts.append(min(max(middle - length // 2, 0), limit - length))
			firsts.append(i)
			i = j
		return numpy.array(starts), numpy.array(firsts + [n])

	def _start(self, x, codes, table, alt):
		"""The delta of the stem's output for the variants of one width."""

		half, width = self.K // 2, alt.shape[1]
		reach = self.reach - self.blocks[-1][0]
		batch = _Variants(table, alt, self.reach - reach, 2 * reach + width,
			2 * len(self.blocks), self.C)
		ref, v, n_ref, n_alt = table.long()[:, :, None].unbind(dim=1)

		span = torch.arange(-half, half + width, device=self.device)
		if not batch.indel:
			before = x[ref, v + span]
			after = before + self.substitutions[codes[ref, v][:, 0].long() * 4
				+ alt[:, 0].long()]
		else:
			before = x[ref, _aligned_torch(v + span, v, n_ref, n_alt)]
			wide = torch.arange(-2*half, 2*half + width, device=self.device)
			bases = codes[ref, _aligned_torch(v + wide, v, n_ref, n_alt)].long()
			inserted = alt.long().gather(1, wide.clamp(0, width - 1).expand(
				len(alt), -1))
			bases = torch.where((wide >= 0) & (wide < n_alt), inserted, bases)
			index = bases.unfold(1, self.K, 1) + 5 * torch.arange(self.K,
				device=self.device)
			after = F.embedding_bag(index.reshape(-1, self.K), self.table,
				mode="sum").view(*before.shape) + self.bias

		gelu = lambda x: F.gelu(x, approximate='tanh')
		batch.X[:, reach - half:reach + half + width] = (gelu(after)
			- gelu(before)) * DELTA_SCALE
		return batch

	def _statistics(self, sums, squares, L):
		"""The mean and variance of the positions around each STATS_ROWS."""

		P = sums.shape[1]
		k = torch.arange(P, device=self.device)
		half = self.in_window // (2 * STATS_ROWS)
		low, high = (k - half).clamp(min=0), (k + half + 1).clamp(max=P)
		n = ((high * STATS_ROWS).clamp(max=L) - low * STATS_ROWS) * self.C

		def around(x):
			x = F.pad(x.double().cumsum(dim=1), (1, 0))
			return (x[:, high] - x[:, low]) / n

		mean = around(sums)
		var = around(squares) - mean * mean + CONV_NORM_EPS
		return mean.float().contiguous(), var.float().contiguous()

	@torch.no_grad()
	def run(self, codes, variants):
		"""Score the variants of a batch of references.

		Parameters
		----------
		codes: torch.Tensor, shape=(R, L), dtype=torch.uint8
			The characters of the references, with 4 for an unknown one. Each
			variant needs `edge` positions of its reference to each side.

		variants: list of tuples
			Pairs of a table, of shape (N, 4) and dtype int32, with the
			reference, position, and lengths of the reference and alternate
			alleles of each variant, and the characters of the alternate
			alleles, of shape (N, width) and dtype uint8. A width of 1 is for
			single-base substitutions only.

		Returns
		-------
		results: list of tuples
			For each pair, the changes in the log-count, of shape (N,), and the
			features, of shape (N, 2 * n_blocks).
		"""

		R, L = codes.shape
		C, H = self.C, self.blocks[0][2].shape[0]
		P = triton.cdiv(L, STATS_ROWS)
		new = lambda *shape, dtype=torch.float32: torch.empty(shape,
			device=self.device, dtype=dtype)

		X = (codes[:, None] == torch.arange(4, device=self.device,
			dtype=torch.uint8)[None, :, None]).float()
		x = F.conv1d(X, self.iconv, self.bias, padding=self.K // 2)
		x = x.transpose(1, 2).contiguous()
		del X

		batches = [self._start(x, codes, *pair) for pair in variants]
		x = F.gelu(x, approximate='tanh').half()
		y = torch.empty_like(x)
		centered = new(R, L, C, dtype=torch.float16)
		hidden = new(R * L * H, dtype=torch.float16)
		row_sums, row_squares, projected = new(3, R, L)

		n_rows = max((min(b.N, CHUNK) * (2 * self.reach + b.width)
			for b in batches), default=0)
		D = new(n_rows * C, dtype=torch.float16)
		scales = dict(scale=DELTA_SCALE, inverse=1 / DELTA_SCALE)
		reach = self.K // 2

		for b, (dilation, w, w1, w2) in enumerate(self.blocks):
			last, H = b == len(self.blocks) - 1, w1.shape[0]
			sums, squares = new(2, R, P)
			_reference_sums_kernel[(P, R)](x, w, sums, squares, dilation, P,
				L=L, C=C, ROWS=STATS_ROWS, num_warps=4)
			mean, var = self._statistics(sums, squares, L)
			_reference_kernel[(triton.cdiv(L, self.block_l), R)](x, w, w1, w2,
				self.u, self.linear, mean, var.rsqrt(), y, centered, hidden,
				projected, row_sums, row_squares, dilation, P,
				L=L, C=C, H=H, ROWS=STATS_ROWS, LAST=last,
				BLOCK_L=self.block_l, BLOCK_H=HIDDEN_ROWS, num_warps=4,
				num_stages=3)
			reach += dilation

			for batch in batches:
				low, rows = self.reach - reach, 2 * reach + batch.width
				P_ = triton.cdiv(rows, 64)
				sums, squares = new(2, min(batch.N, CHUNK), P_)
				shared = dict(L=L, C=C, INDEL=batch.indel)
				for i in range(0, batch.N, CHUNK):
					s = slice(i, i + CHUNK)
					X, table = batch.X[s], batch.table[s]
					changes = batch.mean[s], batch.drstd[s], batch.rstd[s]
					N = len(X)

					_delta_kernel[(P_, N)](X, x, centered, w, table, D, sums,
						squares, low, rows, batch.first, batch.E, self.reach,
						dilation, P=P_, STORE=not last, BLOCK_L=64,
						num_warps=4, **scales, **shared)
					_statistics_kernel[(N,)](sums, squares, table, row_sums,
						row_squares, var, batch.features[s], *changes, P_, P,
						self.in_window, b, batch.features.shape[1],
						CONV_NORM_EPS, ROWS=STATS_ROWS,
						BLOCK_P=triton.next_power_of_2(P_), BLOCK_A=
						triton.next_power_of_2(MAX_ALLELE), num_warps=1,
						**shared)
					if not last:
						_mlp_kernel[(triton.cdiv(N * rows, self.block_l),)](X,
							D, centered, hidden, w1, w2, table, *changes,
							N * rows, low, rows, batch.first, batch.E,
							self.reach, H=H, BLOCK_L=self.block_l,
							BLOCK_H=HIDDEN_ROWS, num_warps=4, num_stages=3,
							**scales, **shared)

			if not last:
				x, y = y, x

		return [(self._finish(batch, x, centered, hidden, projected),
			batch.features) for batch in batches]

	def _finish(self, batch, x, centered, hidden, projected):
		"""The changes in the log-count of the variants of one width."""

		dilation, w, w1, _ = self.blocks[-1]
		L = x.shape[1]
		left = self.in_window // 2 - self.trimming
		right = self.n_out - left

		# The rows of the longest alternate allele's positions
		low, stop = self.reach - left, self.reach + right
		n_rows = self.n_out + (batch.width - 1 if batch.indel else 0)
		P = triton.cdiv(n_rows, self.block_l)
		out = torch.empty(batch.N, P, device=self.device)
		_last_kernel[(P, batch.N)](batch.X, x, centered, hidden, w, w1, self.u,
			batch.table, batch.mean, batch.drstd, batch.rstd, out, low, stop, P,
			batch.first, batch.E, self.reach, dilation, DELTA_SCALE,
			1 / DELTA_SCALE, L=L, C=self.C, H=w1.shape[0], INDEL=batch.indel,
			BLOCK_L=self.block_l, BLOCK_H=HIDDEN_ROWS, num_warps=4,
			num_stages=3)
		change = out.sum(dim=1) + (batch.X.sum(dim=1, dtype=torch.float32)
			/ DELTA_SCALE) @ self.linear
		if not batch.indel:
			return change / self.n_out

		# The deltas are differences from an alternate that has n_alt copies of
		# the variant's position in place of the reference allele.
		ref, v, n_ref, n_alt = batch.table.long().unbind(dim=1)
		total = F.pad(projected.double().cumsum(dim=1), (1, 0))
		between = lambda start, end: total[ref, end] - total[ref, start]
		change = change + (n_alt * between(v, v + 1) - between(v, v + n_ref))

		before, extra = between(v - left, v + right), n_alt - n_ref
		return ((change - before * extra / self.n_out)
			/ (self.n_out + extra)).float()
