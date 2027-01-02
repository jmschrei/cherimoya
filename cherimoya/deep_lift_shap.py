# deep_lift_shap.py
# Author: Jacob Schreiber <jmschreiber91@gmail.com>

"""
DeepLIFT/SHAP attributions of a Cherimoya model, and the DeepLIFT rule for
the layer of a Cherimoya model that needs one.

`deep_lift_shap` attributes a Cherimoya model's log-counts, profile or the
profile's negative entropy::

    from cherimoya import Cherimoya
    from cherimoya.deep_lift_shap import deep_lift_shap

    model = Cherimoya.load("model.torch", compile=False)
    X_attr = deep_lift_shap(model, X, output="logcounts", random_state=0)

It registers the rule itself. A tangermeme function called directly, such as
`tangermeme.pisa.pisa`, takes `attribution_ops()` as
`additional_nonlinear_ops`. Without it tangermeme treats the model's
`FusedDilatedConvNorm` as linear, and the attributions come back with no
guarantee that they sum to the change in the prediction.

Build the model with `compile=False` when you intend to attribute it. The
backward hooks DeepLIFT installs replace gradients, which Inductor cannot
trace through, so the compiled model graph-breaks and pays for the guards
without getting the fusion.
"""

from __future__ import annotations

import torch
import tangermeme.deep_lift_shap

from tangermeme._deep_lift_utils import _layer_normalization_grad
from tangermeme._deep_lift_utils import _layer_normalization_stats
from tangermeme._deep_lift_utils import _layer_normalization_terms
from tangermeme.ersatz import dinucleotide_shuffle

from ._deep_lift_shap_engine import Engine
from ._fast_path import _agreement  # noqa: F401
from ._fast_path import _can_use_fast_path
from ._fast_path import _times_input
from ._fast_path import attribute_checked
from ._fast_path import takes_references
from .cheri import CONV_NORM_EPS
from .cheri import FusedDilatedConvNorm
from .cheri import _cheri_conv
from .wrappers import _check_model
from .wrappers import _check_output
from .wrappers import _outside_inference_mode
from .wrappers import _running_on
from .wrappers import _wrap_output


def conv_norm_op(module, grad_input, grad_output):
	"""The DeepLIFT rule for `FusedDilatedConvNorm`.

	The fused op is a depthwise convolution followed by a normalization over the
	whole (length, channels) plane of each example. The convolution is linear, so
	only the normalization needs a rule, and it is the one tangermeme has for
	`torch.nn.LayerNorm`, without an affine weight. The rule evaluates that
	multiplier at the convolution's output, recomputed from the input the forward
	hook cached, and pushes the result back through the convolution with autograd.
	The attributions are those of a model that has a separate convolution and
	`torch.nn.LayerNorm`, while the fused kernel still runs the forward and
	backward passes.


	Parameters
	----------
	module: FusedDilatedConvNorm
		The module being corrected. tangermeme's backward hook has put
		`module.input` on it, the observed batch concatenated with the
		reference batch along the first axis.

	grad_input: tuple of torch.Tensor
		The gradient with respect to the module's input that torch would
		otherwise propagate. Unused.

	grad_output: tuple of torch.Tensor
		The gradient of the model output with respect to this module's
		output.


	Returns
	-------
	grad_input: tuple of one torch.Tensor
		The replacement gradient with respect to the module's input.
	"""

	X = module.input

	# Only `F.conv1d` is re-entered here, and hooks attach to modules
	# rather than to functions, so nothing needs to be switched off first.
	with torch.enable_grad():
		X_ = X.detach().requires_grad_()
		y = _cheri_conv(X_, module.conv_weight, module.dilation)

		y_x, y_ref = y.detach().chunk(2)
		mu, v = _layer_normalization_stats(y_x, 2, CONV_NORM_EPS)
		mu_ref, v_ref = _layer_normalization_stats(y_ref, 2, CONV_NORM_EPS)
		terms = _layer_normalization_terms(y_x, mu, v, y_ref, mu_ref, v_ref, 2)
		multipliers = torch.cat([_layer_normalization_grad(g, *terms, 2)
			for g in grad_output[0].chunk(2)])

		grad, = torch.autograd.grad(y, X_, grad_outputs=multipliers)

	return (grad,)


# tangermeme clones only the activations a rule declares it reads, and both the
# input and the output for a rule that declares nothing.
conv_norm_op._reads = ("input",)


def attribution_ops() -> dict:
	"""The rules DeepLIFT needs to attribute a Cherimoya model correctly.

	Pass the result as `additional_nonlinear_ops` to
	`tangermeme.deep_lift_shap.deep_lift_shap` or `tangermeme.pisa.pisa`. A
	fresh dictionary is returned each call, so adding a rule of your own to it
	does not affect the next caller.

	The one entry gives `FusedDilatedConvNorm` the rule `conv_norm_op`. The
	profile heads need none, because `ProfileWrapper` and
	`NegativeEntropyWrapper` are built from modules that tangermeme has rules
	for. Do not add a rule for `_ProfileLogitScaling`, the module in
	`ProfileWrapper` that holds them: it would take their place, and an
	elementwise rule cannot represent a softmax, which couples every position to
	every other.


	Returns
	-------
	ops: dict
		A mapping from module type onto the function that corrects it.
	"""

	return {
		FusedDilatedConvNorm: conv_norm_op,
	}


_CHECK_SEQUENCES = 4
"""`deep_lift_shap` attributes the first this many sequences with the default
path before it decides on the fast path: half to pay the default path's
first-call costs, half to time it, and all to check the fast path against."""

_FAST_MIN_SECONDS = 30.0
"""`deep_lift_shap` takes the fast path only for a job that the default path
would take at least this many seconds to finish, because on a GPU the fast
path compiles its passes the first time a process runs it."""


def _make_wrapper(model, output, group):
	"""The wrapped model that `cherimoya attribute` attributes for `output`."""

	_check_output(output)
	if output == "logcounts" and group is None and len(model.signal_groups) > 1:
		raise ValueError("deep_lift_shap attributes one output; set `group` "
			"to one of the model's {} signal groups".format(
			len(model.signal_groups)))

	return _wrap_output(model, output, group)


def deep_lift_shap(model, X, output="logcounts", group=0, batch_size=32,
	references=dinucleotide_shuffle, n_shuffles=20, hypothetical=False,
	warning_threshold=0.001, dtype=None, device=None, random_state=None,
	verbose=False, fast=True):
	"""DeepLIFT/SHAP attributions of a Cherimoya model's log-counts, profile, or
	the profile's negative entropy.

	With `fast`, large jobs take a fast path that is several times faster on a
	GPU. It is not an approximation: it applies the same rules to the same
	references, and its attributions equal the default path's up to
	floating-point rounding. The default path is tangermeme's `deep_lift_shap`.

	The model is wrapped as `cherimoya attribute` wraps it: in
	`ControlWrapper`, which gives it all-zero control tracks, and then in the
	wrapper of `output`, with `attribution_ops()` registered.

	The fast path applies to a `Cherimoya` without hooks that runs in float32
	and not under `torch.autocast`, for more than four sequences. The default
	path attributes the first four, and also the rest when the whole job would
	take it less than thirty seconds, since compiling the fast path can take
	longer than it saves. Otherwise the fast path attributes every sequence and
	is checked against those four. When a Pearson correlation is below 0.9999
	or a relative L2 distance above 1e-2, or when the fast path raises, a
	`RuntimeWarning` gives the reason and the default path attributes the rest.


	Parameters
	----------
	model: cherimoya.Cherimoya
		The model, without a wrapper. It is left on its device and unchanged.

	X: torch.Tensor, shape=(n, 4, length)
		The one-hot sequences, such as those `extract_loci` returns. An
		unknown character in any of them raises an error.

	output: str, optional
		"logcounts", to attribute the log-count prediction of `group`;
		"profile", to attribute the profile through `ProfileWrapper`; or
		"negative_entropy", to attribute the negative entropy of the
		profile, ``sum(p * log(p))`` of its softmax, through
		`NegativeEntropyWrapper`. Default is "logcounts".

	group: int or None, optional
		The index into ``model.signal_groups`` of the group to attribute.
		None attributes the profiles of every group together. For
		"logcounts" it raises an error on a model with several groups, since
		DeepLIFT/SHAP attributes one output. Default is 0.

	batch_size: int, optional
		The number of sequence-reference pairs per batch on the default
		path. The fast path sizes its steps from the memory free on the
		device. Default is 32.

	references: callable or torch.Tensor, optional
		`dinucleotide_shuffle`; a tensor of shape ``(n, n_references, 4,
		length)``; or another function that takes ``(X, n=...,
		random_state=...)`` and returns ``(n_examples, n, 4, length)``
		references, which always uses the default path. Default is
		`dinucleotide_shuffle`.

	n_shuffles: int, optional
		The number of references drawn per sequence when `references` is a
		function. Default is 20.

	hypothetical: bool, optional
		Whether to return the hypothetical attributions of every character
		at every position, rather than those multiplied by `X`. Default is
		False.

	warning_threshold: float or None, optional
		A `RuntimeWarning` is given when a sequence-reference pair's
		convergence delta exceeds this: per batch on the default path, once
		per call on the fast path. None gives no such warning. Default is
		0.001.

	dtype: str or torch.dtype or None, optional
		The dtype to compute in, or None for the model's. Only float32 uses
		the fast path. Default is None.

	device: str or torch.device or None, optional
		The device to compute on. None means "cuda" when CUDA is available
		and "cpu" otherwise. Default is None.

	random_state: int or None, optional
		The seed of the references. Reference k of every sequence is the
		dinucleotide shuffle drawn with the seed ``random_state + k``, on
		either path. Default is None, for references that differ between
		calls.

	verbose: bool, optional
		Whether to show progress bars. Default is False.

	fast: bool, optional
		Whether to use the fast path where it applies. False always uses
		tangermeme's `deep_lift_shap`. Default is True.


	Returns
	-------
	attributions: torch.Tensor, shape=(n, 4, length)
		The attributions, averaged over each sequence's references, on the
		CPU.
	"""

	_check_model(model)
	model = _outside_inference_mode(model)
	wrapper = _make_wrapper(model, output, group)
	if device is None:
		device = "cuda" if torch.cuda.is_available() else "cpu"
	X = _outside_inference_mode(X)
	references = _outside_inference_mode(references)
	threshold = float("inf") if warning_threshold is None else warning_threshold

	def default(X_, references_, seed):
		with _running_on(device):
			return tangermeme.deep_lift_shap.deep_lift_shap(wrapper, X_,
				batch_size=batch_size, references=references_,
				n_shuffles=n_shuffles, hypothetical=True,
				warning_threshold=threshold,
				additional_nonlinear_ops=attribution_ops(), dtype=dtype,
				device=device, random_state=seed, verbose=verbose)

	def fast_path(references_, seed, accept):
		with _running_on(device):
			engine = Engine(model, output=output, group=group, device=device,
				n_shuffles=n_shuffles, random_state=seed,
				warning_threshold=warning_threshold)
			return engine.run(X, references_, verbose=verbose,
				n_accept=_CHECK_SEQUENCES, accept=accept).attr

	if (fast and dtype in (None, "float32", torch.float32)
			and _can_use_fast_path(model, device)
			and isinstance(X, torch.Tensor) and len(X) > _CHECK_SEQUENCES
			and takes_references(references)):
		attributions = attribute_checked("deep_lift_shap", X, references,
			random_state, _CHECK_SEQUENCES, _FAST_MIN_SECONDS, default,
			fast_path)
	else:
		attributions = default(X, references, random_state)

	return attributions if hypothetical else _times_input(attributions,
		X.cpu())
