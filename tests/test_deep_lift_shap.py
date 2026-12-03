"""Tests for the DeepLIFT rules in ``cherimoya.deep_lift_shap``."""

import types
import warnings

import pytest
import torch
import torch.nn.functional as F

from numpy.testing import assert_array_almost_equal

from tangermeme._deep_lift_utils import _nonlinear
from tangermeme.deep_lift_shap import BilinearOp
from tangermeme.deep_lift_shap import deep_lift_shap
from tangermeme.deep_lift_shap import integrated_gradients_op
from tangermeme.ersatz import dinucleotide_shuffle
from tangermeme.utils import random_one_hot

from cherimoya import Cherimoya
from cherimoya import LogCountWrapper
from cherimoya import NegativeEntropyWrapper
from cherimoya import ProfileWrapper
from cherimoya.deep_lift_shap import attribution_ops
from cherimoya.deep_lift_shap import conv_norm_op
from cherimoya.deep_lift_shap import log_softmax_op
from cherimoya.cheri import CONV_NORM_EPS
from cherimoya.cheri import FusedDilatedConvNorm


@pytest.fixture(autouse=True)
def _deterministic():
	"""Seeded, deterministic kernels for these tests only. Set at import,
	they applied to every test in the session."""
	enabled = torch.are_deterministic_algorithms_enabled()
	warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
	torch.manual_seed(0)
	torch.use_deterministic_algorithms(True, warn_only=True)
	yield
	torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


CHANNELS, LENGTH, DILATION = 8, 64, 2


class _Isolated(torch.nn.Module):
	"""proj -> one FusedDilatedConvNorm -> dense.

	The rule only matters when the normalization's statistics move between
	a sequence and its reference. A production model reduces over hundreds
	of thousands of elements per statistic and barely moves them, so one
	block over a short window is what makes the difference measurable --
	and is what these tests need in order to fail when the rule is wrong.
	"""

	def __init__(self):
		super().__init__()
		self.proj = torch.nn.Conv1d(4, CHANNELS, 1)
		self.conv = FusedDilatedConvNorm(CHANNELS, DILATION)
		self.dense = torch.nn.Linear(LENGTH * CHANNELS, 1)

	def forward(self, X):
		# `.contiguous()` is not optional. The Triton kernel is handed only
		# `x.stride(0)` and indexes the rest as `offs * C + offs_c`, so it
		# assumes an (N, L, C) tensor laid out contiguously; a bare
		# `transpose(1, 2)` view has strides (L*C, 1, L) and the kernel
		# reads the wrong elements, silently and only on CUDA. The model
		# itself calls `.contiguous()` at both of its transposes for the
		# same reason.
		h = self.conv(self.proj(X).transpose(1, 2).contiguous())
		return self.dense(h.reshape(h.shape[0], -1))


class _Decomposed(_Isolated):
	"""`_Isolated` with the fused op written as conv + `nn.LayerNorm`.

	The independent oracle. It reaches the closed-form rule through
	tangermeme's ordinary module dispatch rather than through
	`conv_norm_op`, so the two agreeing is evidence about the rule and not
	about the private helper both would otherwise share.
	"""

	def __init__(self):
		super().__init__()
		fused = self.conv
		self.conv = _PureConvNorm(fused.conv_weight, fused.dilation)


class _PureConvNorm(torch.nn.Module):
	def __init__(self, conv_weight, dilation):
		super().__init__()
		self.conv_weight = conv_weight
		self.dilation = dilation
		self.norm = torch.nn.LayerNorm([LENGTH, CHANNELS], eps=CONV_NORM_EPS,
			elementwise_affine=False)

	def forward(self, X):
		weight = self.conv_weight.t().unsqueeze(1)
		y = F.conv1d(X.transpose(1, 2), weight, padding=self.dilation,
			dilation=self.dilation, groups=X.shape[-1]).transpose(1, 2)
		return self.norm(y)


def _build(cls, dtype=torch.float32):
	torch.manual_seed(0)
	return cls().to(dtype).eval()


@pytest.fixture
def X():
	return random_one_hot((2, 4, LENGTH), random_state=0).type(torch.float32)


@pytest.fixture
def references(X):
	return dinucleotide_shuffle(X, n=2, random_state=0)


def _worst_delta(model, X, references, ops, batch_size=8, device='cpu'):
	"""The largest convergence delta over every example-reference pair."""

	with warnings.catch_warnings(record=True) as caught:
		warnings.simplefilter("always")
		deep_lift_shap(model, X, references=references, device=device,
			batch_size=batch_size, warning_threshold=1e-30,
			additional_nonlinear_ops=ops)

	message = str([w for w in caught
		if issubclass(w.category, RuntimeWarning)][0].message)
	body = message.split('[')[1].split(']')[0].replace('\n', '')
	return max(float(value) for value in body.split(','))


# --------- conv_norm_op vs the decomposed reference ------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_conv_norm_op_matches_the_decomposed_model(X, references, dtype):
	# The rule exists to reach the same answer as rewriting the model into
	# `F.conv1d` + `nn.LayerNorm`, without giving up the fused kernel.
	fused, decomposed = _build(_Isolated, dtype), _build(_Decomposed, dtype)
	X, references = X.to(dtype), references.to(dtype)

	with torch.no_grad():
		assert_array_almost_equal(fused(X), decomposed(X), 6)

	X_attr = deep_lift_shap(fused, X, references=references, device='cpu',
		additional_nonlinear_ops={FusedDilatedConvNorm: conv_norm_op})
	X_attr_decomposed = deep_lift_shap(decomposed, X, references=references,
		device='cpu')

	assert_array_almost_equal(X_attr, X_attr_decomposed, 6)


# --------- convergence ------------------------------------------------------


def test_conv_norm_op_converges(X, references):
	delta = _worst_delta(_build(_Isolated), X, references,
		{FusedDilatedConvNorm: conv_norm_op})

	assert delta < 1e-5


def test_conv_norm_op_improves_on_registering_nothing(X, references):
	# Treating the fused op as linear is what happens with no rule, and it
	# is wrong by more than the prediction itself on a model this size.
	model = _build(_Isolated)

	unregistered = _worst_delta(model, X, references, None)
	registered = _worst_delta(model, X, references,
		{FusedDilatedConvNorm: conv_norm_op})

	with torch.no_grad():
		scale = float(model(X).abs().mean())

	assert unregistered > scale / 10
	assert registered < unregistered / 1e4


@pytest.mark.parametrize("K", [4, 8])
def test_integrated_gradients_also_converges(X, references, K):
	# The path integral is the other way to attribute this op without a
	# rewrite. It converges too, so the delta alone does not choose
	# between them -- the reasons to prefer the closed form are that it is
	# exact rather than quadrature, and that it costs one extra
	# convolution rather than K evaluations of the whole module.
	delta = _worst_delta(_build(_Isolated), X, references,
		{FusedDilatedConvNorm: integrated_gradients_op(K=K)})

	assert delta < 1e-5


def test_closed_form_and_integrated_gradients_differ_by_method(X, references):
	"""The gap between the two rules does not shrink with more nodes.

	A path integral and the closed-form multiplier are different
	quantities for a layer that couples positions, not one approximating
	the other. Quadrature error would fall as K rises; a difference in
	method does not, and that is what distinguishes them. Doubling K and
	getting the same gap is the assertion.
	"""

	model = _build(_Isolated)

	X_attr = deep_lift_shap(model, X, references=references, device='cpu',
		additional_nonlinear_ops={FusedDilatedConvNorm: conv_norm_op})
	gaps = []
	for K in (4, 8):
		X_attr_ig = deep_lift_shap(model, X, references=references,
			device='cpu', additional_nonlinear_ops={
				FusedDilatedConvNorm: integrated_gradients_op(K=K)})
		gaps.append(float((X_attr - X_attr_ig).abs().max()))

	scale = float(X_attr.abs().max())

	# Different enough to matter, and unchanged by doubling K.
	assert gaps[0] > scale / 100
	assert_array_almost_equal(gaps[0], gaps[1], 6)


# --------- the rest of the surface ------------------------------------------


@pytest.mark.parametrize("batch_size", [1, 3, 8, 1000])
def test_conv_norm_op_is_batch_size_invariant(X, references, batch_size):
	model = _build(_Isolated)
	ops = {FusedDilatedConvNorm: conv_norm_op}

	X_attr = deep_lift_shap(model, X, references=references, device='cpu',
		batch_size=batch_size, additional_nonlinear_ops=ops)
	X_attr_ = deep_lift_shap(model, X, references=references, device='cpu',
		batch_size=8, additional_nonlinear_ops=ops)

	assert_array_almost_equal(X_attr, X_attr_, 6)


def test_conv_norm_op_regression(X, references):
	X_attr = deep_lift_shap(_build(_Isolated), X, references=references,
		device='cpu', additional_nonlinear_ops={
			FusedDilatedConvNorm: conv_norm_op})

	assert X_attr.shape == X.shape
	assert X_attr.dtype == torch.float32
	assert_array_almost_equal(X_attr[:, :, :4], [
		[[ 0.0000, -0.0000,  0.0000,  0.0106],
		 [-0.0000, -0.0000,  0.0173,  0.0000],
		 [-0.0000,  0.0000,  0.0000,  0.0000],
		 [-0.0000,  0.0132, -0.0000, -0.0000]],

		[[ 0.0000, -0.0136, -0.0000,  0.0067],
		 [ 0.0000, -0.0000,  0.0000, -0.0000],
		 [ 0.0000,  0.0000, -0.0096,  0.0000],
		 [ 0.0000,  0.0000, -0.0000, -0.0000]]], 4)


# --------- a real model ----------------------------------------------------


@pytest.fixture
def small_model():
	torch.manual_seed(0)
	return Cherimoya(n_filters=8, n_layers=2, verbose=False,
		compile=False).eval()


@pytest.mark.parametrize("wrapper", [LogCountWrapper, ProfileWrapper,
	NegativeEntropyWrapper])
def test_attribution_ops_converges_on_a_real_model(small_model, wrapper):
	length = 2 * small_model.trimming + 64
	X = random_one_hot((2, 4, length), random_state=0).type(torch.float32)
	references = dinucleotide_shuffle(X, n=2, random_state=0)
	model = wrapper(small_model)

	with torch.no_grad():
		scale = float(model(X).abs().mean())

	delta = _worst_delta(model, X, references, attribution_ops())

	assert delta < scale / 1e4


@pytest.mark.parametrize("wrapper", [LogCountWrapper, ProfileWrapper,
	NegativeEntropyWrapper])
def test_attribution_ops_converges_on_one_signal_group(wrapper):
	"""Selecting one group of a multi-group model with `group=` keeps the
	attributions summing to the change in that group's prediction."""

	torch.manual_seed(0)
	grouped_model = Cherimoya(n_filters=8, n_layers=2, signal_groups=[1, 2],
		verbose=False, compile=False).eval()
	length = 2 * grouped_model.trimming + 64
	X = random_one_hot((2, 4, length), random_state=0).type(torch.float32)
	references = dinucleotide_shuffle(X, n=2, random_state=0)
	model = wrapper(grouped_model, group=1)

	with torch.no_grad():
		scale = float(model(X).abs().mean())

	delta = _worst_delta(model, X, references, attribution_ops())

	assert delta < scale / 1e4


def test_attribution_ops_fixes_the_profile_head(small_model):
	"""The profile head converges without a rule of its own.

	`_ProfileLogitScaling` multiplies the logits by their own softmax,
	which is shape-preserving but not elementwise: changing one logit
	moves the softmax weight at every position. It is written as a
	`torch.nn.Softmax` and a tangermeme `BilinearOp`, which tangermeme
	already has rules for, so `attribution_ops` needs no entry for it and
	the conv-norm rule alone is enough.
	"""

	length = 2 * small_model.trimming + 64
	X = random_one_hot((2, 4, length), random_state=0).type(torch.float32)
	references = dinucleotide_shuffle(X, n=2, random_state=0)
	model = ProfileWrapper(small_model)

	with torch.no_grad():
		scale = float(model(X).abs().mean())

	conv_only = _worst_delta(model, X, references,
		{FusedDilatedConvNorm: conv_norm_op})
	both = _worst_delta(model, X, references, attribution_ops())

	assert conv_only < scale / 1e4
	assert both < scale / 1e4


class _LinearProfile(torch.nn.Module):
	"""A linear stand-in for a Cherimoya with one profile channel.

	The logit at each position is a weight on the base there, and the count
	head is zero. Being linear, the model adds nothing to a convergence
	delta, so any error comes from `ProfileWrapper`'s own tail. Because a
	logit depends only on its own base, a test can choose which logits
	change between a sequence and its reference.
	"""

	def __init__(self):
		super().__init__()
		self.weight = torch.nn.Parameter(torch.tensor([2.0, 0.0, 1.0, 1.0],
			dtype=torch.float64), requires_grad=False)

	def forward(self, X, X_ctl=None):
		logits = (X * self.weight[:, None]).sum(dim=1, keepdim=True)
		return logits, torch.zeros(X.shape[0], 1, dtype=X.dtype)


def test_profile_wrapper_converges_where_logits_do_not_move():
	"""Regression test for #83: attributions sum to the change in output
	when some centered logits are the same in a sequence and its reference.

	The profile head's softmax couples positions, so a position whose logit
	does not move still changes its output. `_ProfileLogitScaling` was
	registered with tangermeme's elementwise rescale rule, which gives each
	position's change in output to that position's own logit and falls back
	to the gradient where the logit moved by less than 1e-6, so the change
	at an unmoved position was dropped: a conservation error of 0.032 here.

	The reference edits the first three bases, changing their logits by -2,
	+1 and +1. The mean is unchanged, so the centered logit is unchanged at
	every other position, while the softmax normalizer is not.
	"""

	X = torch.zeros(1, 4, 8, dtype=torch.float64)
	X[0, [0, 1, 1, 2, 3, 0, 2, 3], range(8)] = 1    # ACCGTAGT
	references = torch.zeros(1, 1, 4, 8, dtype=torch.float64)
	references[0, 0, [1, 2, 3, 2, 3, 0, 2, 3], range(8)] = 1    # CGTGTAGT

	model = ProfileWrapper(_LinearProfile())
	logits = model.model(torch.cat([X, references[:, 0]]))[0]
	assert logits[0].mean() == logits[1].mean()

	multipliers = deep_lift_shap(model, X, references=references,
		raw_outputs=True, device='cpu', warning_threshold=float("inf"),
		additional_nonlinear_ops=attribution_ops())

	with torch.no_grad():
		output_diff = float(model(X) - model(references[:, 0]))
	contribution = float(((X - references[:, 0]) * multipliers[:, 0]).sum())

	assert abs(output_diff - contribution) < 1e-12


@pytest.mark.cuda
def test_conv_norm_op_matches_the_decomposed_model_on_cuda(X, references):
	"""The rule has to reach the same answer against the Triton kernel.

	`FusedDilatedConvNorm` dispatches to Triton on CUDA whenever gradients
	are enabled, which attribution always needs, so the forward and
	backward the rule is correcting there are a different implementation
	from the one on CPU. Agreement with the decomposed model is the
	assertion rather than the convergence delta, because it is the
	stronger of the two: a rule can converge and still be a different
	attribution.

	The convergence delta is deliberately not asserted here. On this
	fixture it lands at 1.0e-07 in most processes and at 3.3e-04 in a
	few, and `_Decomposed`, which launches no Triton kernel, does the
	same, so the variation comes from PyTorch's CUDA path rather than
	from the rule or the fused kernel. The attributions match the
	decomposed model in every process. So the delta is not a usable
	assertion on CUDA, while agreement is, and agreement is the stronger
	claim anyway.

	Takes several seconds, almost entirely CUDA context creation and the
	one-time Triton autotune; the work itself is the same size as its CPU
	counterpart above.
	"""

	X_attr = deep_lift_shap(_build(_Isolated), X, references=references,
		device='cuda', additional_nonlinear_ops={
			FusedDilatedConvNorm: conv_norm_op})
	X_attr_decomposed = deep_lift_shap(_build(_Decomposed), X,
		references=references, device='cuda')

	assert X_attr.shape == X.shape
	assert_array_almost_equal(X_attr.cpu(), X_attr_decomposed.cpu(), 6)


# --------- log_softmax_op --------------------------------------------------


def _log_softmax_rule(x, x_ref, g, dim=-1):
	"""log_softmax_op's gradient for the sequence half, given the upstream
	gradient g on both halves."""

	module = types.SimpleNamespace(input=torch.cat([x, x_ref]), dim=dim)
	grad, = log_softmax_op(module, None, (torch.cat([g, g]),))
	return grad[:len(x)]


@pytest.mark.parametrize("scale", [1e-3, 1.0, 30.0])
def test_log_softmax_op_sums_to_the_change_in_output(scale):
	"""sum_j grad_j (x_j - x_ref_j) = sum_j g_j (lp_j - lp_ref_j), exactly,
	for logits far apart and close together, in float64."""

	gen = torch.Generator().manual_seed(0)
	x = torch.randn(6, 50, generator=gen, dtype=torch.float64) * 5
	x_ref = x + torch.randn(6, 50, generator=gen, dtype=torch.float64) * scale
	g = torch.randn(6, 50, generator=gen, dtype=torch.float64)

	grad = _log_softmax_rule(x, x_ref, g)
	lhs = (grad * (x - x_ref)).sum(dim=-1)
	rhs = (g * (torch.log_softmax(x, -1) - torch.log_softmax(x_ref, -1))).sum(
		dim=-1)
	torch.testing.assert_close(lhs, rhs, rtol=1e-10, atol=1e-12)


def test_log_softmax_op_is_the_gradient_when_nothing_moves():
	"""At x = x_ref every secant falls back to the derivative at the
	reference, and the rule is the ordinary vector-Jacobian product,
	g - softmax(x) * sum(g)."""

	gen = torch.Generator().manual_seed(1)
	x = torch.randn(4, 30, generator=gen, dtype=torch.float64)
	g = torch.randn(4, 30, generator=gen, dtype=torch.float64)

	expected = g - torch.softmax(x, -1) * g.sum(dim=-1, keepdim=True)
	torch.testing.assert_close(_log_softmax_rule(x, x, g), expected)


def test_log_softmax_op_does_not_underflow():
	"""A logit 1,000 below the others has a probability of exp(-1000),
	zero in float32, and its rule stays finite."""

	x = torch.zeros(1, 8)
	x[0, 0] = -1000.0
	x_ref = torch.zeros(1, 8)
	grad = _log_softmax_rule(x, x_ref, torch.ones(1, 8))
	assert bool(torch.isfinite(grad).all())


def test_log_softmax_op_rejects_the_batch_axis():
	module = types.SimpleNamespace(input=torch.zeros(4, 3), dim=0)
	with pytest.raises(ValueError, match="batch axis"):
		log_softmax_op(module, None, (torch.zeros(4, 3),))


@pytest.fixture(params=["tangermeme", "local"])
def log_softmax_source(request, monkeypatch):
	"""Runs a test through tangermeme's copy of the rule, when the
	installed tangermeme has one, and through the local fallback."""

	import cherimoya.deep_lift_shap as dls
	if request.param == "tangermeme":
		if dls._tangermeme_log_softmax is None:
			pytest.skip("the installed tangermeme has no LogSoftmax rule")
	else:
		monkeypatch.setattr(dls, "_tangermeme_log_softmax", None)
	return request.param


def test_log_softmax_op_dim_none_follows_torch(log_softmax_source):
	"""With dim=None torch normalizes a 3-D input over its first axis,
	the batch axis here, and a 4-D input over its second."""

	module = types.SimpleNamespace(input=torch.zeros(4, 3, 5), dim=None)
	with pytest.raises(ValueError, match="batch axis"):
		log_softmax_op(module, None, (torch.zeros(4, 3, 5),))

	gen = torch.Generator().manual_seed(2)
	x, x_ref, g = (torch.randn(3, 6, 2, 5, generator=gen, dtype=torch.float64)
		for _ in range(3))
	assert torch.equal(_log_softmax_rule(x, x_ref, g, dim=None),
		_log_softmax_rule(x, x_ref, g, dim=1))


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
def test_log_softmax_op_keeps_the_gradient_dtype(log_softmax_source, dtype):
	x, x_ref, g = (torch.randn(2, 9).to(dtype) for _ in range(3))
	assert _log_softmax_rule(x, x_ref, g).dtype == dtype


def test_log_softmax_op_matches_tangermeme(monkeypatch):
	"""The local fallback and tangermeme's rule agree."""

	import cherimoya.deep_lift_shap as dls
	if dls._tangermeme_log_softmax is None:
		pytest.skip("the installed tangermeme has no LogSoftmax rule")

	gen = torch.Generator().manual_seed(3)
	x, x_ref, g = (torch.randn(5, 40, generator=gen, dtype=torch.float64) * 4
		for _ in range(3))
	theirs = _log_softmax_rule(x, x_ref, g)
	monkeypatch.setattr(dls, "_tangermeme_log_softmax", None)
	torch.testing.assert_close(_log_softmax_rule(x, x_ref, g), theirs,
		rtol=1e-12, atol=1e-14)


def test_negative_entropy_needs_log_softmax_op(small_model):
	"""Without `log_softmax_op` the log-softmax is treated as linear and
	the negative entropy's attributions do not sum to its change."""

	length = 2 * small_model.trimming + 64
	X = random_one_hot((2, 4, length), random_state=0).type(torch.float32)
	references = dinucleotide_shuffle(X, n=2, random_state=0)
	model = NegativeEntropyWrapper(small_model)

	ops = attribution_ops()
	with_rule = _worst_delta(model, X, references, ops)
	# Deleting the entry is not enough once tangermeme registers the rule
	# itself; mapping the module to its plain gradient treats it as linear.
	ops[torch.nn.LogSoftmax] = _linear
	without_rule = _worst_delta(model, X, references, ops)

	assert without_rule > 100 * with_rule


def _linear(module, grad_input, grad_output):
	"""A rule that keeps the ordinary gradient, as for a linear module."""
	return grad_input


_linear._reads = ()


class _Log(torch.nn.Module):
	def forward(self, x):
		return torch.log(x)


class _SoftmaxThenLogEntropy(torch.nn.Module):
	"""`_ProfileNegativeEntropy` with the log-softmax written as a softmax
	followed by a log, which tangermeme's rescale rule covers."""

	def __init__(self):
		super().__init__()
		self.softmax = torch.nn.Softmax(dim=-1)
		self.log = _Log()
		self.product = BilinearOp("...,...->...")

	def forward(self, logits):
		p = self.softmax(logits)
		return self.product(p, self.log(p))


def test_log_softmax_op_beats_a_softmax_then_a_log(small_model):
	"""In exact arithmetic `log_softmax_op` equals tangermeme's softmax
	rule followed by the rescale rule at a log: the log's secant cancels
	the softmax rule's last one. In floating point the composition breaks
	once some probabilities are tiny. The two secants have their own 1e-6
	fallbacks, which no longer fire together, and the log's secant divides
	by changes in probabilities near zero. Scaling the profile head's
	weights by 400 sharpens the profile until its smallest probabilities
	are about 1e-16, which is where that happens. At a scale of 200 on this
	model the two still agree."""

	with torch.no_grad():
		small_model.fconv.weight.mul_(400)

	length = 2 * small_model.trimming + 64
	X = random_one_hot((2, 4, length), random_state=0).type(torch.float32)
	references = dinucleotide_shuffle(X, n=2, random_state=0)

	model = NegativeEntropyWrapper(small_model)
	with torch.no_grad():
		scale = float(model(X).abs().mean())

	ops = attribution_ops()
	with_rule = _worst_delta(model, X, references, ops)

	model.entropy = _SoftmaxThenLogEntropy()
	ops[_Log] = _nonlinear
	composed = _worst_delta(model, X, references, ops)

	assert with_rule < scale / 1e4
	assert composed > 1000 * with_rule


def test_log_softmax_op_declares_it_reads_only_the_input():
	assert log_softmax_op._reads == ("input",)


def test_conv_norm_op_declares_it_reads_only_the_input():
	# tangermeme clones only what a rule declares it reads; the rule
	# recomputes the convolution rather than reading the cached output.
	assert conv_norm_op._reads == ("input",)


def test_attribution_ops_returns_a_fresh_dict():
	first, second = attribution_ops(), attribution_ops()

	assert first == second
	assert first is not second

	first[torch.nn.ReLU] = None
	assert torch.nn.ReLU not in attribution_ops()
