# _deep_lift_shap_engine.py
# Author: Eugenio Mattei

"""
The fast path of `cherimoya.deep_lift_shap.deep_lift_shap`, for the log-counts
and the profile of a Cherimoya model.

It computes the multipliers of `tangermeme.deep_lift_shap.deep_lift_shap` with
a forward and a backward written out by hand:

* The forward runs over each sequence once, then its K references. Every
  operation is row-wise, so the K copies of a sequence that tangermeme
  forwards are the same row.
* The backward runs over the sequence half of each pair only. tangermeme's
  rule for a sequence row reads the reference row's activations but never
  its gradient.
* The rules are tangermeme's, called as tensor functions, but for the one
  written out in `profile_head_rule`. The references are tangermeme's too,
  drawn with the same seeds.

Rows are laid out as ``[x_0, ..., x_{S-1}, r_00, ..., r_{S-1,K-1}]``: S
sequences, then the K references of each. `split_rows` views them as
sequences (S, 1, ...) and references (S, K, ...), so that a sequence row
broadcasts over its K pairs without being copied.
"""

import contextlib
import logging
import time
import types
import warnings

from typing import NamedTuple

import numpy
import torch
import torch.nn.functional as F

from tangermeme._deep_lift_utils import _layer_normalization_grad
from tangermeme._deep_lift_utils import _layer_normalization_stats
from tangermeme._deep_lift_utils import _layer_normalization_terms
from tangermeme._deep_lift_utils import _log_softmax
from tangermeme._deep_lift_utils import _rescale
from tangermeme._deep_lift_utils import _softmax
from tangermeme.deep_lift_shap import hypothetical_attributions
from tangermeme.ersatz import dinucleotide_shuffle
from tqdm import tqdm

from ._attribution_steps import Rejected
from ._attribution_steps import available_memory
from ._attribution_steps import compile_pass
from ._attribution_steps import run_steps
from .cheri import CONV_NORM_EPS
from .cheri import _cheri_conv
from .cheri import _cheri_conv_norm_cpu


logger = logging.getLogger(__name__)

ICONV_PADDING = 10
FCONV_PADDING = 37

OUTPUTS = ("logcounts", "profile", "negative_entropy")

CPU_SEQS_PER_STEP = 8
MAX_SEQS_PER_STEP = 32

MEM_BUDGET = 12e9
FREE_MEMORY_FRACTION = 0.6
"""On CUDA a step is planned for at most `MEM_BUDGET` bytes and this fraction
of the device memory the process can use."""

RELATIVE_DELTA_MAX = 0.01
"""`Engine.run` warns when the mean convergence delta exceeds this fraction
of the mean |y_x - y_r|, the bound `deep_lift_shap` checks per batch."""


class BlockWeights(NamedTuple):
	"""One CheriBlock's tensors."""

	cw: torch.Tensor  # (3, C) depthwise taps; row 0 reads l - d, row 2 l + d
	W1: torch.Tensor  # (H, C) linear1, no bias
	W2: torch.Tensor  # (C, H) linear2, no bias
	d: int  # dilation, 2**i


def read_blocks(model, get):
	"""The `BlockWeights` of every block, each tensor passed through `get`."""

	return tuple(BlockWeights(get(b.conv.conv_weight), get(b.linear1.weight),
		get(b.linear2.weight), int(b.dilation)) for b in model.blocks)


class BlockSaved(NamedTuple):
	"""What one block's backward rules read. Nothing else is kept: the
	normalized stream and the GELU's output are recomputed."""

	y: torch.Tensor  # (R, L, C) depthwise conv output, the norm's input
	u: torch.Tensor  # (R, L, H) linear1 output, the GELU's input
	mu: torch.Tensor  # (R,) the rule's mean of y over the (L, C) plane
	v: torch.Tensor  # (R,) the rule's inverse std, (var + eps) ** -0.5


class Result(NamedTuple):
	"""`Engine.run`'s output: CPU tensors in the model's dtype."""

	attr: torch.Tensor  # (N, 4, L) hypothetical attributions, averaged
	deltas: torch.Tensor  # (N, K) convergence deltas
	y_x: torch.Tensor  # (N,) the attributed output of each sequence
	y_r: torch.Tensor  # (N, K) the attributed output of each reference


def dw3(h, cw, d):
	"""The 3-tap dilated depthwise convolution of h (..., L, C) with cw (3, C), zero
	padded, as a shift-add. Reversing the taps gives its transpose.
	"""

	L = h.shape[-2]
	hp = F.pad(h, (0, 0, d, d))
	return (hp[..., :L, :] * cw[0] + hp[..., d:d + L, :] * cw[1]
		+ hp[..., 2 * d:2 * d + L, :] * cw[2])


def forward_save(z0, blocks, rs, eps):
	"""Run the stem GELU and the blocks on z0 (R, C, L), iconv's output, and return
	the final residual stream (R, L, C) and a `BlockSaved` per block.

	On the CPU it is the model's CPU path, operation for operation. On CUDA the
	stream is normalized with the rule's own statistics, where the model's
	Triton kernel computes the variance as E[y^2] - mean^2. The saved mu and v
	are the rule's on either device.
	"""

	h = F.gelu(z0, approximate="tanh").transpose(1, 2).contiguous()
	saved = []
	for cw, W1, W2, d in blocks:
		y = dw3(h, cw, d) if h.is_cuda else _cheri_conv(h, cw, d)
		mu, v = _layer_normalization_stats(y, 2, eps)
		yhat = ((y - mu) * v if h.is_cuda
			else _cheri_conv_norm_cpu(h, cw, d, eps))

		# The block's residual, in the model's operation order.
		u = F.linear(yhat, W1)
		h = h + F.linear(F.gelu(u, approximate="tanh"), W2) * rs

		# Saved flat. Saved as (R, 1, 1), they change how Inductor fuses the
		# rule's reductions, and the attributions of a trained 128-filter
		# model moved by up to 1.6e-4 (relative L2) with the rounding.
		saved.append(BlockSaved(y, u, mu.view(-1), v.view(-1)))

	return h, saved


def split_rows(t, S, K):
	"""The rows of `t`, laid out as the module docstring says, as sequences
	(S, 1, ...) and references (S, K, ...). Both are views, so `t` must be
	contiguous along its rows.
	"""

	return t[:S].unsqueeze(1), t[S:].view(S, K, *t.shape[1:])


def gelu_rescale(G, z, S, K):
	"""The rescale rule through GELU(tanh): from G (S, K, ...), each pair's gradient
	at the GELU's output, to the one at its input, z (S + S*K, ...) over the joint
	rows. Where the input barely moves, `_rescale` takes the plain gradient.
	"""

	zx, zr = split_rows(z, S, K)
	gx, gr = split_rows(F.gelu(z, approximate="tanh"), S, K)
	gradient = torch.ops.aten.gelu_backward(G, zx.expand_as(G),
		approximate="tanh")
	return _rescale(zx - zr, gx - gr, gradient, G)


def ln_rule(Gn, y, mu, v, S, K):
	"""`conv_norm_op`'s normalization rule: from Gn (S, K, L, C), each pair's
	gradient at the normalization's output, to the one at its input, y
	(S + S*K, L, C) over the joint rows, whose statistics are mu and v (S + S*K,).
	"""

	yx, yr = split_rows(y, S, K)
	mx, mr = (t[..., None, None] for t in split_rows(mu, S, K))
	vx, vr = (t[..., None, None] for t in split_rows(v, S, K))
	terms = _layer_normalization_terms(yx, mx, vx, yr, mr, vr, 2)
	return _layer_normalization_grad(Gn, *terms, 2)


def _pair_rule(rule, x, r, grad):
	"""The sequence half of the gradient that a tangermeme module rule gives P
	pairs, (P, M), from their inputs x and r and the gradient at their outputs,
	(P, M) each. The rule gets the two halves stacked, as from tangermeme's hook.
	"""

	module = types.SimpleNamespace(input=torch.cat([x, r]), dim=-1)
	grad_in, = rule(module, None, (torch.cat([grad, grad]),))
	return grad_in[:len(x)]


def profile_head_rule(logits, S, K, output):
	"""The profile objective of each row, (S + S*K,), and each pair's DeepLIFT
	gradient at the logits, (S*K, M), from the flattened logits (S + S*K, M).

	The objective is that of `ProfileWrapper` or `NegativeEntropyWrapper`, as
	`output` says. Their product takes tangermeme's `_bilinear` midpoint rule:
	each operand's gradient is the mean of the other operand's sequence and
	reference values.
	"""

	if output == "profile":
		logits = logits - logits.mean(dim=-1, keepdim=True)

	M = logits.shape[-1]

	def pairs(t):
		"""The rows as each pair's sequence and reference rows, (S*K, M) each."""

		return (h.expand(S, K, M).reshape(S * K, M) for h in split_rows(t, S, K))

	p = torch.softmax(logits, dim=-1)
	zx, zr = pairs(logits)
	px, pr = pairs(p)

	if output == "profile":
		y = (logits * p).sum(dim=-1)
		grad = 0.5 * (px + pr) + _pair_rule(_softmax, zx, zr, 0.5 * (zx + zr))
		grad = grad - grad.mean(dim=-1, keepdim=True)
	else:
		lp = torch.log_softmax(logits, dim=-1)
		lx, lr = pairs(lp)
		y = (p * lp).sum(dim=-1)
		grad = (_pair_rule(_softmax, zx, zr, 0.5 * (lx + lr))
			+ _pair_rule(_log_softmax, zx, zr, 0.5 * (px + pr)))

	return y, grad


def backward_pass(G0, saved, z0, blocks, rs, S, K):
	"""The backward over the S*K pairs, from G0, the gradient at the final residual
	stream, to the one at iconv's output, (S*K, C, L). G0 is (S, K, L, C), or
	(L, C) when every pair shares it. On CUDA this function runs compiled.
	"""

	L, C = G0.shape[-2:]
	G = G0.expand(S, K, L, C)
	for s, block in zip(reversed(saved), reversed(blocks)):
		Gu = gelu_rescale(torch.matmul(G * rs, block.W2), s.u, S, K)
		Gy = ln_rule(torch.matmul(Gu, block.W1), s.y, s.mu, s.v, S, K)
		G = G + dw3(Gy, block.cw.flip(0), block.d)

	Gz = gelu_rescale(G.transpose(-1, -2), z0, S, K)
	return Gz.reshape(S * K, *Gz.shape[-2:]).contiguous()


def epilogue(m, X1h, y_x, y_r, S, K):
	"""Each sequence's hypothetical attributions averaged over its K references,
	(S, 4, L), and each pair's convergence delta, (S, K).

	m (S*K, 4, L) holds the multipliers, X1h (S + S*K, 4, L) the joint one-hot
	rows, and y_x (S,) and y_r (S, K) the attributed outputs. On CUDA this
	function runs compiled.
	"""

	x, r = split_rows(X1h, S, K)
	m = m.view(S, K, *m.shape[1:])
	delta = ((y_x[:, None] - y_r) - ((x - r) * m).sum(dim=(-2, -1))).abs()
	hyp, = hypothetical_attributions((m.flatten(0, 1),),
		(x.expand_as(r).flatten(0, 1),), (r.flatten(0, 1),))
	return hyp.view(S, K, *hyp.shape[1:]).mean(dim=1), delta


def step_bytes(S, K, L, C, H, n_blocks, itemsize=4, n_channels=0):
	"""An estimate of the bytes one step of S sequences with K references each
	allocates on the device, for a profile head of `n_channels` channels or, at 0,
	the log-counts.

	Transients are counted as if none were reused, and those of the forward and
	the backward never coexist, so it overestimates by the smaller of the two.
	cuDNN's workspace and the weights are not counted.
	"""

	# Per row: z0 and each block's y and u, the forward's transients, the
	# one-hot and its int8 copy, and the logits and their softmaxes. Per pair:
	# the backward's transients, the multipliers, and the profile head's
	# gradient at the stream and its rule's transients.
	rows, pairs = S * (K + 1), S * K
	per_row = (itemsize * L * (C + n_blocks * (C + H))
		+ itemsize * L * (4 * C + H) + itemsize * 4 * L + 4 * L
		+ itemsize * 3 * n_channels * L)
	per_pair = (itemsize * L * (3 * C + 2 * H) + itemsize * 4 * L
		+ bool(n_channels) * itemsize * L * C + itemsize * 8 * n_channels * L)
	return rows * per_row + pairs * per_pair


def _joint_rows(X, references, S, pin_memory):
	"""A step's joint rows as one int8 one-hot (S + S*K, 4, L), from X (n, 4, L) and
	references (n, K, 4, L). With n < S, the last sequence and its references are
	repeated.
	"""

	n, K = references.shape[:2]
	rows = torch.empty(S + S * K, *X.shape[1:], dtype=torch.int8,
		pin_memory=pin_memory)
	rows[:n] = X
	rows[n:S] = X[-1]
	refs = rows[S:].view(S, K, *X.shape[1:])
	refs[:n] = references
	refs[n:] = references[-1]
	return rows


class Engine:
	"""DeepLIFT/SHAP attributions of a Cherimoya model's log-count or profile, as
	``deep_lift_shap(Wrapper(ControlWrapper(model), group), X,
	hypothetical=True, ...)`` computes them.

	The engine works in steps of S whole sequences. A last step with fewer is
	padded, so that every step has the same shapes and nothing is compiled
	again.


	Parameters
	----------
	model: cherimoya.Cherimoya
		The model, with float32 parameters, or float64 ones for tests. It is
		not changed.

	output: str, optional
		"logcounts", "profile" or "negative_entropy": the wrapper's output.
		Default is "logcounts".

	group: int or None, optional
		The signal group to attribute, as the wrapper takes it. None
		attributes the first group's log-count, or the profile of every
		group together. Default is 0.

	device: str or torch.device or None, optional
		Where the steps run. None means the model's device. Default is None.

	n_shuffles: int, optional
		The number of dinucleotide-shuffled references drawn per sequence
		when none are passed to `run`. Default is 20.

	random_state: int, optional
		The base seed of those references. Default is 0.

	warning_threshold: float or None, optional
		`run` warns once if a convergence delta exceeds it. None means no
		such warning. Default is 1e-3.

	seqs_per_step: int or None, optional
		S. None means `CPU_SEQS_PER_STEP` on the CPU, and as many as the memory
		allows on CUDA, up to `MAX_SEQS_PER_STEP`. Default is None.
	"""

	def __init__(self, model, output="logcounts", group=0, device=None,
		n_shuffles=20, random_state=0, warning_threshold=1e-3,
		seqs_per_step=None):

		if device is None:
			device = model.iconv.weight.device

		self.device = torch.device(device)

		def get(t):
			return t.detach().to(self.device)

		self.W0, self.b0 = get(model.iconv.weight), get(model.iconv.bias)
		self.blocks = read_blocks(model, get)
		self.Wl, self.bl = get(model.linear.weight), get(model.linear.bias)
		self.output = output

		# The profile convolution's taps on the stream, for the attributed
		# channels; the control tracks' are multiplied by zeros.
		groups = list(model.signal_groups)
		if group is None:
			start, end = 0, sum(groups)
		else:
			start = sum(groups[:group])
			end = start + groups[group]

		self.Wf = get(model.fconv.weight[start:end, :model.n_filters])
		self.bf = get(model.fconv.bias[start:end])
		self.rs = float(model.residual_scale)
		self.T = int(model.trimming)
		self.C, self.H = model.n_filters, model.expansion * model.n_filters
		self.n_ctl = model.n_control_tracks
		self.group = 0 if group is None else group

		self.n_shuffles, self.random_state = n_shuffles, random_state
		self.warning_threshold = warning_threshold
		self.seqs_per_step = seqs_per_step

		passes = (forward_save, backward_pass, epilogue)
		if self.device.type == "cuda":
			passes = tuple(compile_pass(fn) for fn in passes)

		self.forward, self.backward, self.epilogue = passes

	def run(self, X, references=None, verbose=False, n_accept=0, accept=None):
		"""The hypothetical attributions of X averaged over each sequence's
		references, with each pair's convergence delta and outputs.

		One warning is given if a delta exceeds `warning_threshold`, and one
		if the mean delta exceeds `RELATIVE_DELTA_MAX` of the mean output
		difference, where tangermeme checks both per batch.


		Parameters
		----------
		X: torch.Tensor, shape=(N, 4, L)
			The one-hot sequences, without unknown characters.

		references: torch.Tensor or None, optional
			(N, K, 4, L) one-hot references, or None to draw `n_shuffles`
			per sequence. Default is None.

		verbose: bool, optional
			Whether to show a progress bar. Default is False.

		n_accept: int, optional
			How many sequences `accept` judges. Default is 0.

		accept: callable or None, optional
			Given the attributions of the first `n_accept` sequences as soon as
			they are done, whether to go on. If not, the result holds only the
			sequences done by then. Default is None, to go on.


		Returns
		-------
		result: Result
			The attributions (N, 4, L), deltas and outputs.
		"""

		X = X.to(device="cpu", dtype=torch.int8)
		if references is not None:
			references = references.to(device="cpu", dtype=torch.int8)

		K = self.n_shuffles if references is None else references.shape[1]
		N, _, L = X.shape
		dtype = self.W0.dtype
		attr = torch.empty(N, 4, L, dtype=dtype)
		y_x = torch.empty(N, dtype=dtype)
		y_r = torch.empty(N, K, dtype=dtype)
		deltas = torch.empty(N, K, dtype=dtype)
		progress = tqdm(total=N, unit="seq", disable=not verbose)

		def consume(a, b, out):
			for kept, values in zip((y_x, y_r, deltas, attr), out):
				kept[a:b] = values[:b - a]

			progress.update(b - a)
			if accept is not None and a < n_accept <= b:
				if not accept(attr[:n_accept]):
					raise Rejected(b)

		# The gradient of the attributed count at the final residual stream,
		# which every pair shares: the head averages positions [T, L - T)
		# and applies the count Linear, and the control tracks' feature is a
		# constant.
		G0 = torch.zeros(L, self.C, dtype=dtype, device=self.device)
		if self.output == "logcounts":
			G0[self.T:L - self.T] = (self.Wl[self.group, :self.C]
				/ (L - 2 * self.T))

		began = time.perf_counter()
		device = (torch.cuda.device(self.device) if self.device.type == "cuda"
			else contextlib.nullcontext())
		try:
			with device:
				self._steps(X, references, K, G0, consume)
		except Rejected as rejected:
			n = rejected.n_done
			return Result(attr[:n], deltas[:n], y_x[:n], y_r[:n])
		finally:
			progress.close()

		seconds = time.perf_counter() - began
		logger.info("fast DeepLIFT/SHAP: %d sequences x %d references in "
			"%.1f s (%.0f pairs/s)", N, K, seconds, N * K / seconds)

		threshold = self.warning_threshold
		if threshold is not None and bool((deltas > threshold).any()):
			warnings.warn("Convergence deltas too high: {} of {} pairs > {:g}, "
				"the largest {:.4g}".format(int((deltas > threshold).sum()),
				deltas.numel(), threshold, float(deltas.max())),
				RuntimeWarning, stacklevel=2)

		relative = float(deltas.double().mean() / (y_x[:, None]
			- y_r).double().abs().mean().clamp_min(1e-12))
		if relative > RELATIVE_DELTA_MAX:
			warnings.warn("Convergence deltas are {:.1%} of the output "
				"differences over {} pairs, above {:.0%}: the attributions do "
				"not sum to the change in the output".format(relative,
				deltas.numel(), RELATIVE_DELTA_MAX), RuntimeWarning,
				stacklevel=2)

		return Result(attr, deltas, y_x, y_r)

	def _step_size(self, N, K, L):
		"""S for N sequences: `seqs_per_step` if given, and otherwise what
		`step_bytes` estimates fits on a GPU, or a constant on the CPU."""

		if self.seqs_per_step is not None:
			S = self.seqs_per_step
		elif self.device.type == "cuda":
			available = available_memory(self.device)
			per_sequence = step_bytes(1, K, L, self.C, self.H,
				len(self.blocks), self.W0.dtype.itemsize,
				0 if self.output == "logcounts" else len(self.Wf))
			S = int(min(MEM_BUDGET, FREE_MEMORY_FRACTION * available)
				// per_sequence)
			S = max(1, min(MAX_SEQS_PER_STEP, S))
			logger.info("%d sequences per step (%.2f GB each, %.1f GB "
				"available)", S, per_sequence / 1e9, available / 1e9)
		else:
			S = CPU_SEQS_PER_STEP

		return min(S, N)

	def _references(self, X, references, a, b, K):
		"""The references of the sequences [a, b), (b - a, K, 4, L) int8: those passed
		in, or reference k of each drawn with the seed random_state + k, as
		tangermeme's `deep_lift_shap` draws it.
		"""

		if references is not None:
			return references[a:b]

		rows = X[a:b].repeat_interleave(K, dim=0)
		seeds = self.random_state + numpy.tile(numpy.arange(K), b - a)
		drawn = dinucleotide_shuffle(rows, n=1, random_state=seeds)[:, 0]
		return drawn.view(b - a, K, *X.shape[1:])

	def _head(self, hL):
		"""The attributed log-count of each row from the final residual stream hL
		(R, L, C). The control tracks are zeros, so their count feature is
		log(0 + 1) = 0.
		"""

		L = hL.shape[1]
		H = hL.transpose(1, 2).contiguous()
		pooled = torch.mean(H[:, :, self.T:L - self.T].to(self.Wl.dtype), dim=2)
		if self.n_ctl:
			pooled = torch.cat([pooled, pooled.new_zeros(len(pooled), 1)],
				dim=-1)

		return F.linear(pooled, self.Wl, self.bl)[:, self.group]

	def _profile_head(self, hL, S, K):
		"""The profile objective of each row and each pair's gradient at the final
		residual stream, (S, K, L, C), from the stream hL (R, L, C).

		The rules run in float64, on the float32 logits. Their secants divide
		the change in a softmax or a log-softmax by the change in a logit,
		and near a flat profile, as an untrained model predicts, both are
		small differences of numbers near -log(n), which float32 mostly
		loses.
		"""

		R, L, C = hL.shape
		H = hL.transpose(1, 2).contiguous()
		logits = F.conv1d(H, self.Wf, self.bf, padding=FCONV_PADDING)
		n = len(self.Wf)
		y, grad = profile_head_rule(logits[:, :, self.T:L - self.T]
			.reshape(R, -1).double(), S, K, self.output)
		y, grad = y.to(hL.dtype), grad.to(hL.dtype)

		G = grad.new_zeros(S * K, n, L)
		G[:, :, self.T:L - self.T] = grad.view(S * K, n, -1)
		G = torch.nn.grad.conv1d_input((S * K, C, L), self.Wf, G,
			padding=FCONV_PADDING)
		return y, G.transpose(1, 2).reshape(S, K, L, C)

	def _step(self, inputs, S, K, G0):
		"""One step's results on the device, from its joint rows. Each large intermediate
		is released as soon as the next stage no longer needs it.
		"""

		X1h = inputs.to(self.W0.dtype)
		z0 = F.conv1d(X1h, self.W0, self.b0, padding=ICONV_PADDING)
		hL, saved = self.forward(z0, self.blocks, self.rs, CONV_NORM_EPS)
		if self.output == "logcounts":
			y = self._head(hL)
		else:
			y, G0 = self._profile_head(hL, S, K)

		del hL
		Gz = self.backward(G0, saved, z0, self.blocks, self.rs, S, K)
		del G0
		del saved, z0

		m = torch.nn.grad.conv1d_input((S * K, 4, X1h.shape[-1]), self.W0, Gz,
			padding=ICONV_PADDING)
		del Gz
		y_x, y_r = y[:S], y[S:].view(S, K)
		attr, delta = self.epilogue(m, X1h, y_x, y_r, S, K)
		return y_x, y_r, delta, attr

	def _steps(self, X, references, K, G0, consume):
		"""Every step, in order; consume(a, b, out) receives the results of the
		sequences [a, b) of each, (y_x, y_r, delta, attr), on the host.
		"""

		N, _, L = X.shape

		def prepare(a, S):
			b = min(a + S, N)
			return b, _joint_rows(X[a:b], self._references(X, references, a, b,
				K), S, pin_memory=self.device.type == "cuda")

		run_steps(N, self._step_size(N, K, L), prepare,
			lambda rows, S: self._step(rows, S, K, G0), consume, self.device,
			"sequences per step", logger)
