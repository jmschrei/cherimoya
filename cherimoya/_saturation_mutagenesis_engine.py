# _saturation_mutagenesis_engine.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""
A saturation mutagenesis engine that reuses the activations of the unedited
sequence.

A substitution reaches a window of positions around it that grows by each
block's dilation. A block's normalization pools over the whole sequence, so
every position outside of that window changes too, but only through two numbers
per block: the changes in the mean and in the reciprocal standard deviation.
The engine

* runs the model once on the unedited sequence, the reference, and keeps the
  activations of each block;
* computes, for each block, how every later activation responds to those two
  numbers, to first order. These responses are the `fields`, two per block;
* for each edit, runs each block in full on the window the edit reaches, with
  the edit's own mean and reciprocal standard deviation, and takes every other
  position as the fields times the edit's changes, its `coefficients`;
* runs the edits whose statistics change the most again with the window set to
  the whole sequence, where nothing is approximated.

Each edit is held as its difference from the reference, the `delta`, so that
rounding is relative to the effect of the edit rather than to the activations.
That is why the Triton kernels hold deltas in float16 whatever the dtype of the
model. Neighboring positions are edited in one batch and share a window, so
that every product is dense.

On a GPU the blocks run as Triton kernels. `_effects_torch` is the same
computation in PyTorch, for the CPU and for float64.

This module is private. `cherimoya.saturation_mutagenesis` runs it as its fast
path.
"""

import contextlib
import math
import threading

import torch
import torch.nn.functional as F

from .cheri import CONV_NORM_EPS
from .cheri import HAS_TRITON
from .cheri import CheriBlock
from .cheri import FusedDilatedConvNorm
from .cheri import _has_hooks
from .cherimoya import Cherimoya
from .cherimoya import _is_same_padded

if HAS_TRITON:
	import triton
	import triton.language as tl

	from triton.runtime.errors import OutOfResources


EXACT_FRACTION = 0.05
"""The fraction of the edits of a sequence, those with the largest changes in
the normalization statistics, that run on the whole sequence."""

CUDA_POSITIONS = 128
CPU_POSITIONS = 16
"""The most neighboring positions edited in one batch, on each device."""

EXACT_EDITS = 64
"""The most edits in one batch that runs on the whole sequence."""

COEFFICIENT_SCALE = 64.0
FIELD_SCALE = 4.0
"""What the kernels multiply coefficients and fields by before casting them to
float16, so that small values stay above its smallest normal number. Deltas are
held multiplied by the product of the two."""

MLP_SETTINGS = ((64, 32), (32, 32), (32, 16), (16, 16))
"""Rows and hidden units per tile of `_mlp_kernel`, in the order they are
tried. The first needs too many registers above 128 filters."""


def _is_tanh_gelu(module):
	return type(module) is torch.nn.GELU and module.approximate == 'tanh'


def supports(model):
	"""Why the engine cannot run a model, or None if it can.

	The engine reads the weights rather than calling the modules, so each module
	must be the one that `Cherimoya` builds, without hooks.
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
	if not (_is_same_padded(model.iconv) and _is_same_padded(model.fconv)
			and _is_tanh_gelu(model.igelu)
			and type(model.linear) is torch.nn.Linear
			and model.linear.bias is not None):
		return "the stem or a head was replaced"
	if model.trimming < 0:
		return "the trimming is negative"
	if _has_hooks(model.modules()):
		return "a module has a hook"
	return None


_tf32_lock = threading.Lock()
_tf32_users = 0
_tf32_before = None


@contextlib.contextmanager
def _without_tf32():
	"""Run float32 products and convolutions without TF32.

	The flags are the process's, so with several threads in here the first one
	in saves them and the last one out restores them."""

	global _tf32_users, _tf32_before

	matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
	with _tf32_lock:
		if _tf32_users == 0:
			_tf32_before = matmul.allow_tf32, cudnn.allow_tf32
			matmul.allow_tf32 = cudnn.allow_tf32 = False
		_tf32_users += 1
	try:
		yield
	finally:
		with _tf32_lock:
			_tf32_users -= 1
			if _tf32_users == 0:
				matmul.allow_tf32, cudnn.allow_tf32 = _tf32_before


def _gelu(x):
	return F.gelu(x, approximate='tanh')


def _gelu_grad(x):
	a, b = 0.7978845608028654, 0.044715
	t = torch.tanh(a * (x + b * x**3))
	return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * a * (1 + 3 * b * x * x)


def _conv(x, w, dilation):
	"""The 3-tap depthwise convolution of (N, L, C) input, zero padded."""

	y = x * w[1]
	if dilation < x.shape[1]:
		y[:, dilation:] += x[:, :-dilation] * w[0]
		y[:, :-dilation] += x[:, dilation:] * w[2]
	return y


def _head(x, w, first, start, end):
	"""Outputs [start, end) of the profile convolution, without its bias.

	`x`, of shape (N, rows, C), holds the positions from `first` on, and every
	other position is zero. The convolution is a matrix product with each tap,
	and a sum over the diagonals of the result.
	"""

	N, O, C, K = len(x), *w.shape
	low, high = start - K//2, end + K//2
	x = x[:, max(0, low - first):max(0, high - first)]
	first = max(first, low)

	y = x.reshape(-1, C) @ w.transpose(1, 2).reshape(O*K, C).t().to(x.dtype)
	y = F.pad(y.view(N, -1, O*K), (0, 0, first - low,
		high - first - x.shape[1]))
	y = y.as_strided((N, O, end - start, K), (y.shape[1]*O*K, K, O*K, O*K + 1))
	return y.sum(dim=3, dtype=torch.promote_types(x.dtype, torch.float32))


def _cumulative(x):
	"""Sums of (L, ...) input over the positions before each one, in float64."""

	y = x.reshape(len(x), -1).t().double().cumsum(dim=1)
	return F.pad(y, (1, 0)).t().reshape(len(x) + 1, *x.shape[1:]).contiguous()


class _Weights:
	"""The weights of a model as the engine uses them.

	`w2` has the residual scale folded in. The heads' weights leave out the
	control tracks, which are held fixed and so do not change with an edit.
	Under all-zero control tracks they do not enter the predictions either.
	"""

	def __init__(self, model, channels, groups, device):
		C = model.n_filters
		dtype = model.iconv.weight.dtype
		cast = lambda w: w.detach().to(device).contiguous()

		self.dtype, self.C, self.trimming = dtype, C, model.trimming
		self.iconv, self.iconv_bias = cast(model.iconv.weight), cast(
			model.iconv.bias)
		self.fconv = cast(model.fconv.weight[channels, :C])
		self.fconv_bias = cast(model.fconv.bias[channels])
		self.linear = cast(model.linear.weight[groups, :C])
		self.linear_bias = cast(model.linear.bias[groups])
		self.blocks = [(block.dilation, cast(block.conv.conv_weight),
			cast(block.linear1.weight),
			cast(block.linear2.weight * block.residual_scale))
			for block in model.blocks]


class _Reference:
	"""The activations and fields of one sequence, which its edits share."""

	@_without_tf32()
	def __init__(self, weights, X, profile, kernels):
		w = self.weights = weights
		C, L = w.C, X.shape[-1]
		self.L, self.start, self.end = L, w.trimming, L - w.trimming
		X = X.to(w.dtype)
		self.base = X.argmax(dim=0)

		self.stem = F.conv1d(X[None], w.iconv, w.iconv_bias,
			padding=w.iconv.shape[2] // 2)[0].t().contiguous()
		x = _gelu(self.stem)
		fields = x.new_zeros((0, L, C))

		self.blocks = []
		for dilation, wc, w1, w2 in w.blocks:
			y = _conv(x[None], wc, dilation)[0]
			y = y.double()
			centered = y - y.mean()
			variance = centered.square().mean() + CONV_NORM_EPS
			rstd = variance.rsqrt()
			centered = centered.to(w.dtype)

			hidden = (centered * rstd.to(w.dtype)) @ w1.t()
			f = _conv(fields, wc, dilation)
			by_position = f.transpose(0, 1)
			block = {
				'dilation': dilation, 'centered': centered, 'hidden': hidden,
				'variance': variance, 'rstd': rstd, 'fields': fields,
				# Sums over the positions outside of a window are the total
				# less a difference of two of these.
				'sums': _cumulative(f.sum(dim=-1).t()),
				'products': _cumulative(2 * torch.einsum('jlc,lc->lj', f,
					centered)),
				'gram': _cumulative(by_position @ by_position.transpose(1, 2)),
			}
			if kernels:
				block['variance'], block['rstd'] = variance.item(), rstd.item()
				block['fields'] = (fields * FIELD_SCALE).to(torch.float16)
			self.blocks.append(block)

			r = rstd.to(w.dtype)
			dz = torch.cat([r * f, (-r).expand(1, L, C), centered[None]])
			fields = F.pad(fields, (0, 0, 0, 0, 0, 2)) + (
				(dz @ w1.t()) * _gelu_grad(hidden)) @ w2.t()
			x = x + _gelu(hidden) @ w2.t()

		self.fields = fields
		self.logcounts = self._count(x[None])[0] + w.linear_bias
		self.field_logcounts = self._count(fields)
		if profile:
			head = lambda t: _head(t, w.fconv, 0, self.start, self.end)
			self.profile = head(x[None])[0] + w.fconv_bias[:, None]
			self.field_profiles = head(fields)

	def _count(self, x):
		return x[:, self.start:self.end].mean(dim=1) @ self.weights.linear.t()

	def windows(self, first, last, exact):
		"""The positions [low, high) that edits of positions [first, last) reach
		in the input of each block, and in the output of the last one."""

		half = self.weights.iconv.shape[2] // 2
		low, high = max(0, first - half), min(self.L, last + half)
		windows = [(0, self.L) if exact else (low, high)]
		for block in self.blocks:
			low, high = windows[-1]
			windows.append((max(0, low - block['dilation']),
				min(self.L, high + block['dilation'])))
		return windows

	def head_window(self, low, high):
		"""The part of a window of the last block that the heads read."""

		half = self.weights.fconv.shape[2] // 2
		low, high = max(low, self.start - half), min(high, self.end + half)
		return low, max(low, high)

	def predictions(self, delta, coefficients, low, high, scale, profile):
		"""The predictions of a batch of edits.

		The heads are linear, so what an edit adds to them is its coefficients
		times what each field does over all positions, plus what the window
		holds, less the fields within the window.
		"""

		w, s, e = self.weights, self.start, self.end
		V, J, O = len(delta), len(self.fields), len(w.fconv)
		c = coefficients.to(w.dtype)

		first, last = max(s, low), min(e, high)
		logcounts = self.field_logcounts
		if last > first:
			inside = lambda x: x[:, first-low:last-low].sum(dim=1,
				dtype=w.dtype) / (e - s) @ w.linear.t()
			logcounts = logcounts - inside(self.fields[:, low:high])
			logcounts = c @ logcounts + inside(delta) / scale
		else:
			logcounts = c @ logcounts

		logcounts = self.logcounts + logcounts
		if not profile:
			return None, logcounts

		half = w.fconv.shape[2] // 2
		first, last = max(s, low - half), min(e, high + half)
		fields = self.field_profiles
		if high > low and last > first:
			fields = fields.clone()
			fields[:, :, first-s:last-s] -= _head(self.fields[:, low:high],
				w.fconv, low, first, last)

		y = (c @ fields.flatten(1)).view(V, O, e - s)
		if high > low and last > first:
			y[:, :, first-s:last-s] += _head(delta, w.fconv, low, first,
				last) / scale
		return self.profile + y, logcounts


@_without_tf32()
def _effects_torch(reference, positions, characters, first, last, exact=False,
	profile=True):
	"""The predictions of a batch of edits, computed in PyTorch.

	Parameters
	----------
	reference: _Reference
		The sequence that is edited.

	positions: torch.Tensor, shape=(V,)
		The position of each edit.

	characters: torch.Tensor, shape=(V,)
		The character each edit substitutes in.

	first, last: int
		The edits are of positions [first, last).

	exact: bool, optional
		Whether the window is the whole sequence. Default is False.

	profile: bool, optional
		Whether to predict the profile. Default is True.


	Returns
	-------
	profiles: torch.Tensor or None, shape=(V, n_channels, out_length)
		The predicted profile logits.

	logcounts: torch.Tensor, shape=(V, n_groups)
		The predicted log-counts.

	scores: torch.Tensor, shape=(V,)
		The size of the change in the statistics, over all blocks.
	"""

	w, L, V = reference.weights, reference.L, len(positions)
	C, n = w.C, L * w.C
	windows = reference.windows(first, last, exact)

	low, high = windows[0]
	K = w.iconv.shape[2]
	taps = positions[:, None] - torch.arange(low, high,
		device=positions.device)[None] + K//2
	inside = (taps >= 0) & (taps < K)
	taps, by_tap = taps.clamp(0, K - 1), w.iconv.permute(1, 2, 0)
	change = (by_tap[characters[:, None], taps]
		- by_tap[reference.base[positions][:, None], taps]) * inside[..., None]
	stem = reference.stem[low:high]
	delta = _gelu(stem + change) - _gelu(stem)

	c = delta.new_zeros((V, 0), dtype=torch.float64)
	scores = 0
	for i, block in enumerate(reference.blocks):
		d, wc, w1, w2 = w.blocks[i]
		(low, high), (low1, high1) = windows[i], windows[i + 1]
		e0, e1 = max(0, low1 - d), min(L, high1 + d)

		x = (c.to(w.dtype) @ block['fields'][:, e0:e1].flatten(1)).view(V,
			e1 - e0, C)
		x[:, low-e0:high-e0] = delta
		dy = _conv(x, wc, d)[:, low1-e0:high1-e0]
		centered = block['centered'][low1:high1]

		outside = lambda t: t[-1] - t[high1] + t[low1]
		total = dy.sum(dim=(1, 2), dtype=torch.float64) + c @ outside(
			block['sums'])
		squares = (dy * (2 * centered + dy)).sum(dim=(1, 2),
			dtype=torch.float64) + c @ outside(block['products']) + (
			(c @ outside(block['gram'])) * c).sum(dim=1)
		dmean = total / n
		ratio = torch.expm1(-0.5 * torch.log1p((squares / n - dmean**2)
			/ block['variance']))
		drstd = block['rstd'] * ratio
		scores = scores + (dmean * block['rstd'])**2 + ratio**2
		c = torch.cat([c, dmean[:, None], drstd[:, None]], dim=1)

		low, high = low1, high1
		if i == len(reference.blocks) - 1:
			low, high = reference.head_window(low1, high1)

		dmean, drstd, rstd = (t.to(w.dtype)[:, None, None] for t in (dmean,
			drstd, block['rstd'] + drstd))
		dz = (dy[:, low-low1:high-low1] - dmean) * rstd + (
			block['centered'][low:high] * drstd)
		hidden = block['hidden'][low:high]
		delta = x[:, low-e0:high-e0] + (_gelu(hidden + dz @ w1.t())
			- _gelu(hidden)) @ w2.t()

	return reference.predictions(delta, c, low, high, 1.0, profile) + (scores,)


if HAS_TRITON:
	# Triton compiles a kernel again for each combination of integer arguments
	# that are and are not divisible by 16. The sizes of the windows take most
	# combinations, so the kernels name theirs as `do_not_specialize`. The
	# exceptions are `n_values` and `M`, which are divisible by 16 in most
	# launches and whose kernels run faster when compiled for that.
	#
	# Positions within a batch's activations and within the fields are computed
	# in 64 bits. Both can hold more than 2**31 values for long sequences.

	@triton.jit
	def _kernel_gelu(x):
		r = tl.rsqrt(1.0 + tl.exp2(-2.3022082 * x * (1.0 + 0.044715 * x * x)))
		return x * r * r


	@triton.jit
	def _load_taps(W_ptr, offs_c, C: tl.constexpr):
		mask = offs_c < C
		return (tl.load(W_ptr + offs_c, mask=mask, other=0.0),
			tl.load(W_ptr + C + offs_c, mask=mask, other=0.0),
			tl.load(W_ptr + 2*C + offs_c, mask=mask, other=0.0))


	@triton.jit
	def _kernel_conv(X_ptr, n, row, offs_c, w0, w1, w2, E, dilation, mask,
		C: tl.constexpr):
		"""The convolution at some rows of X, which has E rows per edit."""

		ptr = X_ptr + (n*E + row)*C + offs_c
		y = tl.load(ptr, mask=mask, other=0.0).to(tl.float32) * w1
		y += tl.load(ptr - dilation*C, mask=mask & (row >= dilation),
			other=0.0).to(tl.float32) * w0
		y += tl.load(ptr + dilation*C, mask=mask & (row + dilation < E),
			other=0.0).to(tl.float32) * w2
		return y


	@triton.jit(do_not_specialize=["first", "E"])
	def _stem_kernel(
		P_ptr, Char_ptr, Base_ptr, W_ptr, Stem_ptr, X_ptr,
		first, E, scale,
		A: tl.constexpr, K: tl.constexpr, C: tl.constexpr,
		BLOCK_C: tl.constexpr, BLOCK_L: tl.constexpr
	):
		"""The delta of the stem's output at rows [first, first + E)."""

		n = tl.program_id(0).to(tl.int64)
		position = tl.load(P_ptr + n)
		new, old = tl.load(Char_ptr + n), tl.load(Base_ptr + position)

		row = tl.program_id(1)*BLOCK_L + tl.arange(0, BLOCK_L)[:, None]
		offs_c = tl.arange(0, BLOCK_C)[None, :]
		tap = position - (row + first) + K // 2
		mask = (row < E) & (offs_c < C)
		inside = mask & (tap >= 0) & (tap < K)

		w = W_ptr + offs_c*A*K + tap
		change = (tl.load(w + new*K, mask=inside, other=0.0)
			- tl.load(w + old*K, mask=inside, other=0.0))
		stem = tl.load(Stem_ptr + (row + first)*C + offs_c, mask=inside,
			other=0.0)
		y = (_kernel_gelu(stem + change) - _kernel_gelu(stem)) * scale
		tl.store(X_ptr + (n*E + row)*C + offs_c,
			tl.where(inside, y, 0.0).to(X_ptr.dtype.element_ty), mask=mask)


	@triton.jit(do_not_specialize=["J", "V", "row", "L", "E",
		"first"])
	def _fields_kernel(
		Coef_ptr, F_ptr, X_ptr,
		J, V, row, n_values, L, E, first, scale,
		C: tl.constexpr, STRIDE: tl.constexpr, BLOCK_J: tl.constexpr,
		BLOCK_V: tl.constexpr, BLOCK_X: tl.constexpr
	):
		"""Coefficients times fields, at the n_values / C rows from `row` on."""

		n = (tl.program_id(1)*BLOCK_V + tl.arange(0, BLOCK_V)[:, None]).to(
			tl.int64)
		o = tl.program_id(0)*BLOCK_X + tl.arange(0, BLOCK_X)[None, :]
		j = tl.arange(0, BLOCK_J)

		c = tl.load(Coef_ptr + n*STRIDE + j[None, :],
			mask=(n < V) & (j[None, :] < J), other=0.0)
		f = tl.load(F_ptr + j[:, None].to(tl.int64)*(L*C) + row*C + o,
			mask=(j[:, None] < J) & (o < n_values), other=0.0)
		y = tl.dot((c * scale).to(F_ptr.dtype.element_ty), f,
			out_dtype=tl.float32)
		tl.store(X_ptr + n*(E*C) + (row - first)*C + o,
			y.to(X_ptr.dtype.element_ty), mask=(n < V) & (o < n_values))


	@triton.jit(do_not_specialize=["low", "rows", "E", "first",
		"dilation", "P"])
	def _sums_kernel(
		X_ptr, W_ptr, Centered_ptr, Sum_ptr, Square_ptr,
		low, rows, E, first, dilation, P, inverse_scale,
		C: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_L: tl.constexpr
	):
		"""What the window adds to the sum of the convolution's output and to
		the sum of its squared distance from the reference's mean."""

		pid_l, n = tl.program_id(0), tl.program_id(1).to(tl.int64)
		offs_c = tl.arange(0, BLOCK_C)[None, :]
		i = pid_l*BLOCK_L + tl.arange(0, BLOCK_L)[:, None]
		mask = (i < rows) & (offs_c < C)

		w0, w1, w2 = _load_taps(W_ptr, offs_c, C)
		dy = _kernel_conv(X_ptr, n, low - first + i, offs_c, w0, w1, w2, E,
			dilation, mask, C) * inverse_scale
		centered = tl.load(Centered_ptr + (low + i)*C + offs_c, mask=mask,
			other=0.0)
		dy = tl.where(mask, dy, 0.0)
		tl.store(Sum_ptr + n*P + pid_l, tl.sum(dy))
		tl.store(Square_ptr + n*P + pid_l, tl.sum(dy * (2.0*centered + dy)))


	@triton.jit
	def _load_outside(ptr, offs, mask, low, high, L, stride):
		"""The sum over the positions outside of [low, high)."""

		y = tl.load(ptr + L*stride + offs, mask=mask, other=0.0)
		y -= tl.load(ptr + high*stride + offs, mask=mask, other=0.0)
		y += tl.load(ptr + low*stride + offs, mask=mask, other=0.0)
		return y.to(tl.float32)


	@triton.jit(do_not_specialize=["P", "J", "low", "high", "L"])
	def _coefficients_kernel(
		Sum_ptr, Square_ptr, Coef_ptr, Rstd_ptr, Score_ptr,
		OutSum_ptr, OutProduct_ptr, OutGram_ptr,
		P, J, low, high, L, count, rstd, variance,
		STRIDE: tl.constexpr, BLOCK_J: tl.constexpr, BLOCK_P: tl.constexpr
	):
		"""Each edit's changes in a block's mean and reciprocal standard
		deviation, written as coefficients J and J + 1."""

		n = tl.program_id(0)
		p = tl.arange(0, BLOCK_P)
		total = tl.sum(tl.load(Sum_ptr + n*P + p, mask=p < P, other=0.0))
		squares = tl.sum(tl.load(Square_ptr + n*P + p, mask=p < P, other=0.0))

		if J > 0:
			j = tl.arange(0, BLOCK_J)
			mask = j < J
			c = tl.load(Coef_ptr + n*STRIDE + j, mask=mask, other=0.0)
			total += tl.sum(c * _load_outside(OutSum_ptr, j, mask, low, high, L,
				J))
			squares += tl.sum(c * _load_outside(OutProduct_ptr, j, mask, low,
				high, L, J))
			gram = _load_outside(OutGram_ptr, j[:, None]*J + j[None, :],
				mask[:, None] & mask[None, :], low, high, L, J*J)
			squares += tl.sum(tl.sum(gram * c[None, :], axis=1) * c)

		dmean = total / count
		change = (squares / count - dmean*dmean) / variance
		# 1 / sqrt(1 + change) - 1, without cancellation.
		ratio = -change / (1.0 + change + tl.sqrt(1.0 + change))
		tl.store(Coef_ptr + n*STRIDE + J, dmean)
		tl.store(Coef_ptr + n*STRIDE + J + 1, rstd * ratio)
		tl.store(Rstd_ptr + n, rstd * (1.0 + ratio))
		tl.store(Score_ptr + n, tl.load(Score_ptr + n) + dmean*dmean*rstd*rstd
			+ ratio*ratio)


	@triton.jit(do_not_specialize=["rows", "low", "E", "first",
		"dilation", "J", "E_out", "first_out"])
	def _mlp_kernel(
		X_ptr, W_ptr, Centered_ptr, Hidden_ptr, W1_ptr, W2_ptr, Coef_ptr,
		Rstd_ptr, Y_ptr,
		M, rows, low, E, first, dilation, J, E_out, first_out, scale,
		inverse_scale,
		C: tl.constexpr, H: tl.constexpr, STRIDE: tl.constexpr,
		BLOCK_C: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr
	):
		"""The delta of a block's output at the `rows` rows from `low` on."""

		T = W1_ptr.dtype.element_ty
		m = tl.program_id(0)*BLOCK_M + tl.arange(0, BLOCK_M)
		n, i = (m // rows)[:, None].to(tl.int64), (m % rows)[:, None]
		c = tl.arange(0, BLOCK_C)
		offs_c = c[None, :]
		mask_m = (m < M)[:, None]
		mask = mask_m & (offs_c < C)
		row = low - first + i

		w0, w1, w2 = _load_taps(W_ptr, offs_c, C)
		dy = _kernel_conv(X_ptr, n, row, offs_c, w0, w1, w2, E, dilation, mask,
			C)
		dmean = tl.load(Coef_ptr + n*STRIDE + J, mask=mask_m, other=0.0)
		drstd = tl.load(Coef_ptr + n*STRIDE + J + 1, mask=mask_m, other=0.0)
		rstd = tl.load(Rstd_ptr + n, mask=mask_m, other=0.0)
		centered = tl.load(Centered_ptr + (low + i)*C + offs_c, mask=mask,
			other=0.0)
		dz = (dy - dmean*scale)*rstd + centered*(drstd*scale)
		dz = tl.where(mask, dz, 0.0).to(T)

		y = tl.load(X_ptr + (n*E + row)*C + offs_c, mask=mask,
			other=0.0).to(tl.float32)
		for start in range(0, H, BLOCK_H):
			h = start + tl.arange(0, BLOCK_H)
			a = tl.load(W1_ptr + h[None, :]*C + c[:, None],
				mask=c[:, None] < C, other=0.0)
			b = tl.load(W2_ptr + offs_c*H + h[:, None], mask=offs_c < C,
				other=0.0)
			hidden = tl.load(Hidden_ptr + (low + i)*H + h[None, :], mask=mask_m,
				other=0.0)
			change = tl.dot(dz, a, out_dtype=tl.float32) * inverse_scale
			g = (_kernel_gelu(hidden + change) - _kernel_gelu(hidden)) * scale
			y = tl.dot(g.to(T), b, y, out_dtype=tl.float32)

		tl.store(Y_ptr + (n*E_out + low - first_out + i)*C + offs_c,
			y.to(Y_ptr.dtype.element_ty), mask=mask)


class Engine:
	"""Predictions of every single-base edit of a sequence.

	Parameters
	----------
	model: cherimoya.Cherimoya
		A model for which `supports` returns None. It is not moved or changed.
		Its weights' dtype is that of the computation in PyTorch, which is all
		of it for float64 and on the CPU.

	channels, groups: slice, optional
		The profile channels and the signal groups to predict. Default is all.

	profile: bool, optional
		Whether to predict the profile. Default is True.

	device: str or torch.device, optional
		The device to compute on. Default is 'cpu'.
	"""

	def __init__(self, model, channels=slice(None), groups=slice(None),
		profile=True, device='cpu'):
		reason = supports(model)
		if reason is not None:
			raise ValueError(reason)

		self.device, self.profile = torch.device(device), profile
		self.weights = w = _Weights(model, channels, groups, self.device)

		# Each output channel takes memory for every edit in a batch.
		cuda = self.device.type == 'cuda'
		size = CUDA_POSITIONS if cuda else CPU_POSITIONS
		if profile:
			size = max(1, size // max(1, len(w.fconv) // 8))
		self.batch_positions = size

		H = w.blocks[0][2].shape[0]
		self.kernels = (HAS_TRITON and cuda and w.dtype == torch.float32
			and H % 16 == 0)
		if self.kernels:
			self.half_weights = [(w1.half(), w2.half())
				for _, _, w1, w2 in w.blocks]
			self.mlp_settings = [(rows, hidden) for rows, hidden in MLP_SETTINGS
				if H % hidden == 0 and (rows < 64 or w.C <= 128)]

	@torch.no_grad()
	def run(self, X, start=0, end=None):
		"""Predict a sequence and each of its edits.

		Parameters
		----------
		X: torch.Tensor, shape=(4, length)
			A one-hot encoded sequence.

		start, end: int, optional
			The edits are of positions [start, end). Default is all of them.


		Yields
		------
		characters, positions: torch.Tensor or None, shape=(V,)
			What each edit of a batch substitutes in, and where. None for the
			first batch, which is the unedited sequence. An edit can be in two
			batches, of which the later one is exact.

		profiles: torch.Tensor or None, shape=(V, n_channels, out_length)
			The predicted profile logits.

		logcounts: torch.Tensor, shape=(V, n_groups)
			The predicted log-counts.
		"""

		L = X.shape[-1]
		end = L if end is None else end
		effects = self._effects_triton if self.kernels else _effects_torch

		reference = _Reference(self.weights, X.to(self.device), self.profile,
			self.kernels)
		yield None, None, (reference.profile[None] if self.profile
			else None), reference.logcounts[None]

		positions = torch.arange(start, end, device=self.device
			).repeat_interleave(3)
		characters = (reference.base[positions] + torch.arange(1, 4,
			device=self.device).repeat(end - start)) % 4

		scores = []
		for first in range(start, end, self.batch_positions):
			last = min(first + self.batch_positions, end)
			batch = slice(3*(first - start), 3*(last - start))
			y = effects(reference, positions[batch], characters[batch],
				first, last, profile=self.profile)
			scores.append(y[2])
			yield characters[batch], positions[batch], y[0], y[1]

		n_exact = math.ceil(EXACT_FRACTION * len(positions))
		chosen = torch.cat(scores).topk(n_exact).indices
		size = max(1, min(EXACT_EDITS, 3*self.batch_positions,
			EXACT_EDITS * 4096 // L))
		for batch in chosen.split(size):
			y = effects(reference, positions[batch], characters[batch], 0, L,
				exact=True, profile=self.profile)
			yield characters[batch], positions[batch], y[0], y[1]

	@_without_tf32()
	def _effects_triton(self, reference, positions, characters, first, last,
		exact=False, profile=True):
		"""`_effects_torch` in Triton kernels, with deltas in float16."""

		w, L, V = reference.weights, reference.L, len(positions)
		C, n_blocks = w.C, len(reference.blocks)
		scale = COEFFICIENT_SCALE * FIELD_SCALE
		windows = reference.windows(first, last, exact)
		BLOCK_C = max(16, triton.next_power_of_2(C))
		STRIDE = triton.next_power_of_2(2 * n_blocks)

		empty = lambda *shape, dtype=torch.float32: torch.empty(shape,
			dtype=dtype, device=self.device)
		c, rstd = empty(V, STRIDE), empty(V)
		scores = torch.zeros(V, device=self.device)

		# x holds the rows [e0, e1) that the next block's convolution reads.
		def reads(i):
			d, (low, high) = reference.blocks[i]['dilation'], windows[i + 1]
			return max(0, low - d), min(L, high + d)

		e0, e1 = reads(0)
		x = empty(V, e1 - e0, C, dtype=torch.float16)
		_stem_kernel[(V, triton.cdiv(e1 - e0, 32))](
			positions, characters, reference.base, w.iconv, reference.stem, x,
			e0, e1 - e0, scale,
			A=4, K=w.iconv.shape[2], C=C, BLOCK_C=BLOCK_C, BLOCK_L=32,
			num_warps=4
		)

		for i, block in enumerate(reference.blocks):
			d, wc, w1, _ = w.blocks[i]
			E, J, (low, high) = e1 - e0, 2*i, windows[i + 1]

			P = triton.cdiv(high - low, 64)
			sums, squares = empty(V, P), empty(V, P)
			_sums_kernel[(P, V)](
				x, wc, block['centered'], sums, squares,
				low, high - low, E, e0, d, P, 1 / scale,
				C=C, BLOCK_C=BLOCK_C, BLOCK_L=64, num_warps=4
			)
			_coefficients_kernel[(V,)](
				sums, squares, c, rstd, scores,
				block['sums'], block['products'], block['gram'],
				P, J, low, high, L, float(L * C), block['rstd'],
				block['variance'],
				STRIDE=STRIDE, BLOCK_J=triton.next_power_of_2(max(J, 1)),
				BLOCK_P=triton.next_power_of_2(P), num_warps=1
			)

			window = low, high
			if i + 1 < n_blocks:
				o0, o1 = reads(i + 1)
			else:
				low, high = o0, o1 = reference.head_window(low, high)

			y = empty(V, o1 - o0, C, dtype=torch.float16)
			if high > low:
				self._launch_mlp(V * (high - low),
					x, wc, block['centered'], block['hidden'],
					*self.half_weights[i], c, rstd, y,
					V * (high - low), high - low, low, E, e0, d, J, o1 - o0, o0,
					scale, 1 / scale,
					C=C, H=w1.shape[0], STRIDE=STRIDE, BLOCK_C=BLOCK_C)

			if i + 1 < n_blocks:
				for r0, r1 in ((o0, window[0]), (window[1], o1)):
					if r1 > r0:
						_fields_kernel[(triton.cdiv((r1 - r0)*C, 256),
							triton.cdiv(V, 32))](
							c, reference.blocks[i + 1]['fields'], y,
							J + 2, V, r0, (r1 - r0)*C, L, o1 - o0, o0,
							COEFFICIENT_SCALE,
							C=C, STRIDE=STRIDE,
							BLOCK_J=max(16, triton.next_power_of_2(J + 2)),
							BLOCK_V=32, BLOCK_X=256, num_warps=4
						)

			x, e0, e1 = y, o0, o1

		return reference.predictions(x, c[:, :2*n_blocks], e0, e1, scale,
			profile) + (scores,)

	def _launch_mlp(self, M, *args, **kwargs):
		"""Launch `_mlp_kernel` with the first tile size that fits the GPU."""

		while True:
			rows, hidden = self.mlp_settings[0]
			try:
				return _mlp_kernel[(triton.cdiv(M, rows),)](*args, **kwargs,
					BLOCK_M=rows, BLOCK_H=hidden, num_warps=4)
			except OutOfResources:
				if len(self.mlp_settings) == 1:
					raise
				self.mlp_settings = self.mlp_settings[1:]
