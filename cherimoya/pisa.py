# pisa.py
# Author: Jacob Schreiber <jmschreiber91@gmail.com>

"""
PISA attributions of a Cherimoya model's profile.

`pisa` attributes the profile logits of one channel at every output
position: for each position, the DeepLIFT/SHAP attributions of the logit
there to every input nucleotide::

    from cherimoya import Cherimoya
    from cherimoya.pisa import pisa

    model = Cherimoya.load("model.torch", compile=False)
    X_attr = pisa(model, X, channel=0, random_state=0)

The result has shape ``(n, out_length, 4, length)``: about 34 MB per
sequence in float32 for a model with the default trimming over 2,114 bp.
"""

from __future__ import annotations

import contextlib

from numbers import Integral

import torch
import tangermeme.pisa

from tangermeme.ersatz import dinucleotide_shuffle

from ._fast_path import _can_use_fast_path
from ._fast_path import _times_input
from ._fast_path import attribute_checked
from ._fast_path import takes_references
from ._pisa_engine import Engine
from .deep_lift_shap import attribution_ops
from .wrappers import ControlWrapper
from .wrappers import _check_model
from .wrappers import _outside_inference_mode
from .wrappers import _running_on


_CHECK_SEQUENCES = 2
"""`pisa` attributes the first this many sequences with the default path
before it decides on the fast path: the first to pay the default path's
first-call costs, the second to time it, and both to check the fast path
against."""

_FAST_MIN_SECONDS = 30.0
"""`pisa` takes the fast path only for a job that the default path would
take at least this many seconds to finish. On a GPU the fast path warms up
the first time a process runs it, compiling its passes: on an H200, a first
call took 8 to 15 seconds longer than a second with warm compile caches,
and 41 to 48 seconds longer the first time a model's width was compiled, in
our measurements."""


class _ProfileChannelWrapper(torch.nn.Module):
	"""The profile logits of one channel, (batch, out_length), the
	per-position output tangermeme's `pisa` attributes, of a Cherimoya model
	given all-zero control tracks by `ControlWrapper`."""

	def __init__(self, model, channel):
		super().__init__()
		self.model = ControlWrapper(model)
		self.channel = channel

	def forward(self, X):
		return self.model(X)[0][:, self.channel]


def _check_channel(model, channel):
	"""Raise a ValueError unless `channel` is an index into the model's
	profile channels."""

	n_channels = sum(model.signal_groups)
	if (isinstance(channel, bool) or not isinstance(channel, Integral)
			or not 0 <= channel < n_channels):
		raise ValueError("channel must be an int in [0, {}) for a model with "
			"signal_groups={}, got {!r}".format(n_channels,
			list(model.signal_groups), channel))


def pisa(model, X, channel=0, batch_size=32, references=dinucleotide_shuffle,
	n_shuffles=20, hypothetical=False, warning_threshold=0.001, device=None,
	random_state=None, verbose=False, fast=True):
	"""PISA attributions of a Cherimoya model's profile logits.

	PISA (pairwise influence by sequence attribution) runs DeepLIFT/SHAP
	once for every output position, giving the attributions of the
	prediction at each position to every input nucleotide. Here the output
	is the profile logits of one channel, as the model returns them before
	any softmax, with all-zero control tracks, the input `ControlWrapper`
	gives a model trained with controls. `attribution_ops()` is registered
	for the model's fused convolution and normalization.

	There are two paths. The default path is tangermeme's `pisa`, which
	attributes through backward hooks on the model's modules. The fast path
	computes the same attributions from a forward and a backward pass
	written out for Cherimoya's architecture, with tangermeme's DeepLIFT
	rules and references: each sequence is forwarded once with its
	references, rather than many times for each reference; the terms of the
	rules that depend only on the activations are computed once for each
	sequence-reference pair rather than once for each output position; and
	the backward pass runs over the sequence half of each pair only. It runs
	several times faster on a GPU. The two paths agree up to floating-point
	rounding, which on a GPU is the rounding of TF32, which ``import
	cherimoya`` turns on for matrix products.

	The fast path is used when `fast` is True, `model` is a `Cherimoya`
	without hooks that has float32 parameters and is not called under
	`torch.autocast`, `X` is a tensor of more than two sequences, and
	`references` is `dinucleotide_shuffle` or a tensor. All of `X` and the
	references are then checked as tangermeme checks them, so an unknown
	character raises before either path runs, and the first two sequences
	are attributed with the default path, the second of them timed. When the
	whole job would take the default path less than thirty seconds at that
	rate, the default path attributes the rest, since the fast path's first
	compile on a GPU can take longer than it saves. Otherwise the fast path
	attributes every sequence, and its attributions of the first two are
	compared with the default path's as soon as they are done. When they disagree beyond rounding,
	with a Pearson correlation below 0.9999 or a relative L2 distance above
	1e-2 on either of them, or when the fast path raises, a
	`RuntimeWarning` gives the reason and the default path attributes the
	rest.

	Both paths draw the same references: with `random_state`, those of every
	sequence are ``dinucleotide_shuffle(X[i:i+1], n=n_shuffles,
	random_state=random_state)``, as tangermeme's `pisa` draws them. With
	`random_state` None, a seed is drawn once per call when the fast path
	may be used.


	Parameters
	----------
	model: cherimoya.Cherimoya
		The model. It is not moved or changed.

	X: torch.Tensor, shape=(n, 4, length)
		The one-hot sequences, such as those `extract_loci` returns, without
		unknown characters.

	channel: int, optional
		The profile channel to attribute, an index into the model's
		``sum(signal_groups)`` profile channels: for a model with one
		stranded group, 0 for the + strand and 1 for the - strand. Default
		is 0.

	batch_size: int, optional
		The number of output positions per backward pass on the default
		path. The fast path sizes its chunks of output positions from the
		memory free on the device. Default is 32.

	references: callable or torch.Tensor, optional
		`dinucleotide_shuffle`; another function that takes ``(X, n=...,
		random_state=...)`` and returns ``(n_examples, n, 4, length)``
		references, which uses the default path; or a tensor of shape
		``(n, n_references, 4, length)``. Default is `dinucleotide_shuffle`.

	n_shuffles: int, optional
		The number of references drawn per sequence when `references` is a
		function. Default is 20.

	hypothetical: bool, optional
		Whether to return the hypothetical attributions of every character
		at every position, rather than those multiplied by `X`. Default is
		False.

	warning_threshold: float or None, optional
		A `RuntimeWarning` is given when a convergence delta exceeds this:
		per chunk of output positions on the default path, once per call on
		the fast path. None gives no such warning. Default is 0.001.

	device: str or torch.device or None, optional
		The device to compute on. None means "cuda" when CUDA is available
		and "cpu" otherwise. Default is None.

	random_state: int or None, optional
		The seed of the references. Default is None.

	verbose: bool, optional
		Whether to show progress bars. Default is False.

	fast: bool, optional
		Whether to use the fast path where it applies. False always uses
		tangermeme's `pisa`. Default is True.


	Returns
	-------
	attributions: torch.Tensor, shape=(n, out_length, 4, length)
		The attributions of each output position, averaged over each
		sequence's references, on the CPU. ``out_length`` is ``length - 2 *
		model.trimming``, the length of the profile the model predicts.
	"""

	_check_model(model)
	_check_channel(model, channel)
	model = _outside_inference_mode(model)
	wrapper = _ProfileChannelWrapper(model, channel)
	if device is None:
		device = "cuda" if torch.cuda.is_available() else "cpu"
	X = _outside_inference_mode(X)
	references = _outside_inference_mode(references)
	threshold = float("inf") if warning_threshold is None else warning_threshold
	dtype = next(model.parameters()).dtype

	# tangermeme's pisa takes gradients with respect to X and the references
	# as they are given, so they must be floating point.
	def default(X_, references_, seed):
		# tangermeme goes back through one graph several times, which a forward
		# that was compiled under autocast does not allow.
		uncompiled = (torch.compiler.set_stance("force_eager")
			if torch.is_autocast_enabled(torch.device(device).type)
			else contextlib.nullcontext())

		with uncompiled, _running_on(device):
			if isinstance(references_, torch.Tensor):
				references_ = references_.to(dtype)

			return tangermeme.pisa.pisa(wrapper, X_.to(dtype),
				batch_size=batch_size, references=references_,
				n_shuffles=n_shuffles, hypothetical=True,
				warning_threshold=threshold,
				additional_nonlinear_ops=attribution_ops(), device=device,
				random_state=seed, verbose=verbose)

	def fast_path(references_, seed, accept):
		with _running_on(device):
			engine = Engine(model, channel=channel, device=device,
				n_shuffles=n_shuffles, random_state=seed,
				warning_threshold=warning_threshold)
			return engine.run(X, references_, verbose=verbose,
				n_accept=_CHECK_SEQUENCES, accept=accept).attr

	if (fast and _can_use_fast_path(model, device)
			and isinstance(X, torch.Tensor) and len(X) > _CHECK_SEQUENCES
			and takes_references(references)):
		attributions = attribute_checked("pisa", X, references, random_state,
			_CHECK_SEQUENCES, _FAST_MIN_SECONDS, default, fast_path)
	else:
		attributions = default(X, references, random_state)

	return attributions if hypothetical else _times_input(attributions,
		X.cpu()[:, None])
