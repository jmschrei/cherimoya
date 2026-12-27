# saturation_mutagenesis.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""
In silico saturation mutagenesis of a Cherimoya model.

`saturation_mutagenesis` predicts every single-base substitution of each
sequence and returns how much each one changes the log-counts, the profile or
the profile's negative entropy::

    from cherimoya import Cherimoya
    from cherimoya.saturation_mutagenesis import saturation_mutagenesis

    model = Cherimoya.load("model.torch")
    X_attr = saturation_mutagenesis(model, X, output="logcounts")
"""

from __future__ import annotations

import warnings

import torch
import tangermeme.saturation_mutagenesis

from tangermeme.predict import predict
from tangermeme.saturation_mutagenesis import SaturationMutagenesisRawResult
from tangermeme.saturation_mutagenesis import _attribution_score
from tangermeme.saturation_mutagenesis import _check_span
from tqdm import tqdm

from ._saturation_mutagenesis_engine import Engine
from ._saturation_mutagenesis_engine import supports
from .wrappers import ControlWrapper
from .wrappers import LogCountWrapper
from .wrappers import NegativeEntropyWrapper
from .wrappers import ProfileWrapper
from .wrappers import _check_group


_WRAPPERS = {
	"logcounts": LogCountWrapper, "profile": ProfileWrapper,
	"negative_entropy": NegativeEntropyWrapper,
}

_DTYPES = {
	None: torch.float32, "float32": torch.float32, "float16": torch.float16,
	"bfloat16": torch.bfloat16,
}

_CHECK_EDITS = 63
"""How many edits of the first sequence, spread over the edited span, are
predicted with the model as well to check the fast path."""

_CHECK_TOLERANCE = {
	torch.float32: 3e-2, torch.float16: 3e-2, torch.bfloat16: 1e-1,
}
"""The largest difference between the two paths' predictions that the check
accepts, relative to the largest prediction or to 1, by the dtype the model
runs in. It allows for the rounding of the model's own forward pass."""


class _Predictions(torch.nn.Module):
	"""A stand-in for a model whose predictions are given as its input."""

	def forward(self, y, X_ctl=None):
		return y


def _is_one_hot(X):
	"""Whether every position of (n, 4, length) input is a known character."""

	return (isinstance(X, torch.Tensor) and X.ndim == 3 and X.shape[1] == 4
		and len(X) > 0
		and bool(((X == 0) | (X == 1)).all())
		and bool((X.sum(dim=1) == 1).all()))


def _fast(model, X, output, group, start, end, device, verbose, check):
	"""`saturation_mutagenesis` on the fast path.

	`check` takes the predictions of the first sequence and of its edits, and
	raises when they are wrong.


	Returns
	-------
	y0: torch.Tensor, shape=(n, n_targets)
		The predictions for the sequences.

	y_hat: torch.Tensor, shape=(n, 4, end - start, n_targets)
		The predictions for their edits, with `y0` where an edit is to the
		character that is there already.
	"""

	profile = output != "logcounts"
	channels = groups = slice(None)
	if group is not None:
		channels = slice(*_check_group(model, group))
		groups = slice(group, group + 1)

	engine = Engine(model, channels=channels, groups=groups, profile=profile,
		device=device)
	objective = _WRAPPERS[output](_Predictions())

	y0, y_hat = [], []
	for i in tqdm(range(len(X)), disable=not verbose):
		for characters, positions, *y in engine.run(X[i], start, end):
			y = objective(y)
			if characters is None:
				y0_i = y
				y_hat_i = y.repeat(4, end - start, 1)
			else:
				y_hat_i[characters, positions - start] = y

		if not bool(torch.isfinite(y_hat_i).all()):
			raise FloatingPointError("a prediction is not finite")

		y0.append(y0_i.cpu())
		y_hat.append(y_hat_i.cpu())
		if i == 0:
			check(y0[0], y_hat[0])

	return torch.cat(y0), torch.stack(y_hat)


def saturation_mutagenesis(model, X, output="logcounts", group=0, start=0,
	end=-1, batch_size=32, hypothetical=False, raw_outputs=False, dtype=None,
	device=None, verbose=False, fast=True):
	"""In silico saturation mutagenesis of a Cherimoya model.

	Every single-base substitution of each sequence is predicted, and each is
	scored by how much it changes the log-counts, the profile, or the profile's
	negative entropy. The model is wrapped as `cherimoya attribute` wraps it:
	in `ControlWrapper`, which gives it all-zero control tracks, and then in
	`LogCountWrapper`, `ProfileWrapper` or `NegativeEntropyWrapper` for `group`.

	There are two paths. The default path is tangermeme's
	`saturation_mutagenesis`, which runs the model on every edited sequence.
	The fast path runs the model once on each unedited sequence and computes
	only what an edit changes. An edit reaches a window of positions that grows
	with each block's dilation, and the fast path computes that window in full.
	It changes every other position as well, through the mean and standard
	deviation that each block normalizes by, and there the fast path uses the
	first-order effect of the change in those two numbers. The five percent of
	each sequence's edits that change them the most are then computed again in
	full.

	The fast path is therefore an approximation, unlike those of
	`cherimoya.deep_lift_shap.deep_lift_shap` and `cherimoya.pisa.pisa`. The
	default path has an error of its own, since rounding, which is relative to
	the activations, is large next to the effect of most edits. The fast path
	computes differences from the unedited sequence, whose rounding is relative
	to the effect. It computes in the same precision whatever `dtype` is: with
	float16 differences on a GPU, and in float32 on the CPU.

	The fast path is used when `fast` is True, `model` is a `Cherimoya` with
	float32 parameters, no hooks and no replaced modules, and `X` has no unknown
	characters. Its predictions for the first sequence and 63 of that
	sequence's edits are compared with the model's. When they differ by more
	than the model's rounding explains, or when the fast path raises, a
	`RuntimeWarning` gives the reason and the default path is used.


	Parameters
	----------
	model: cherimoya.Cherimoya
		The model. Its weights are not changed.

	X: torch.Tensor, shape=(n, 4, length)
		The one-hot sequences, such as those `extract_loci` returns.

	output: str, optional
		"logcounts", for the log-count prediction of `group`; "profile", for
		the profile through `ProfileWrapper`; or "negative_entropy", for the
		negative entropy of the profile through `NegativeEntropyWrapper`.
		Default is "logcounts".

	group: int or None, optional
		The index into ``model.signal_groups`` of the group to score. None
		uses every group: the profiles together, or the average over the
		groups' log-counts. Default is 0.

	start: int, optional
		The first position to edit. Default is 0.

	end: int, optional
		The position after the last one to edit. A negative value counts from
		the end, so that -1 includes the last position. Default is -1.

	batch_size: int, optional
		The number of edited sequences per batch on the default path. The
		fast path sizes its own batches. Default is 32.

	hypothetical: bool, optional
		Whether to return the scores of every character at every position,
		rather than those multiplied by `X`. Default is False.

	raw_outputs: bool, optional
		Whether to return the predictions rather than the attributions. Default
		is False.

	dtype: str or torch.dtype or None, optional
		The dtype to run the model in, with autocasting, or None for the
		model's. The fast path does not use it. Default is None.

	device: str or torch.device or None, optional
		The device to compute on. None means "cuda" when CUDA is available and
		"cpu" otherwise. Default is None.

	verbose: bool, optional
		Whether to show a progress bar. Default is False.

	fast: bool, optional
		Whether to use the fast path where it applies. False always uses
		tangermeme's `saturation_mutagenesis`. Default is True.


	Returns
	-------
	attributions: torch.Tensor, shape=(n, 4, end - start)
		For each character at each position, the change in the prediction, less
		the mean of the changes over the four characters, on the CPU. This is
		returned when `raw_outputs` is False.

	y0: torch.Tensor, shape=(n, n_targets)
		The predictions for `X`. ``n_targets`` is the number of groups for
		"logcounts" with a `group` of None, and otherwise 1. This and `y_hat`
		are returned when `raw_outputs` is True.

	y_hat: torch.Tensor, shape=(n, 4, end - start, n_targets)
		The predictions for each edit.
	"""

	if output not in _WRAPPERS:
		raise ValueError("output must be one of {}.".format(", ".join(
			"`{}`".format(o) for o in _WRAPPERS)))

	wrapper = _WRAPPERS[output](ControlWrapper(model), group=group)
	if device is None:
		device = "cuda" if torch.cuda.is_available() else "cpu"

	def check(y0, y_hat):
		"""Raise unless the model predicts the same for the first sequence and
		some of its edits."""

		width = y_hat.shape[1]
		edits = torch.linspace(0, 4*width - 1, _CHECK_EDITS).long().unique()
		characters, positions = edits // width, edits % width
		rows = torch.arange(len(edits))

		X_ = X[:1].cpu().repeat(len(edits) + 1, 1, 1)
		X_[rows, :, start + positions] = 0
		X_[rows, characters, start + positions] = 1
		theirs = predict(wrapper, X_, batch_size=batch_size, dtype=dtype,
			device=device).double()
		ours = torch.cat([y_hat[characters, positions], y0]).double()

		error = float((ours - theirs).abs().max())
		tolerance = _CHECK_TOLERANCE[precision] * max(1.0,
			float(theirs.abs().max()))
		if not error <= tolerance:
			raise ValueError("its predictions differed from the model's by up "
				"to {:.3g}, more than the tolerance of {:.3g}".format(error,
				tolerance))

	precision = _DTYPES.get(dtype, dtype)
	if (fast and supports(model) is None and precision in _CHECK_TOLERANCE
			and all(p.dtype == torch.float32 for p in model.parameters())
			and _is_one_hot(X)):
		stop = _check_span(start, end, X.shape[-1])
		try:
			y0, y_hat = _fast(model, X, output, group, start, stop, device,
				verbose, check)
			if raw_outputs:
				return SaturationMutagenesisRawResult(y0=y0, y_hat=y_hat)

			attributions = _attribution_score(y0, y_hat, None)
			return (attributions if hypothetical
				else attributions * X[:, :, start:stop].cpu())
		except Exception as exc:
			warnings.warn("saturation_mutagenesis is using the default path "
				"because the fast path raised {}: {}. Pass fast=False to skip "
				"the fast path.".format(type(exc).__name__,
				str(exc).strip().split("\n")[0]), RuntimeWarning, stacklevel=2)

	return tangermeme.saturation_mutagenesis.saturation_mutagenesis(wrapper, X,
		start=start, end=end, batch_size=batch_size, hypothetical=hypothetical,
		raw_outputs=raw_outputs, dtype=dtype, device=device, verbose=verbose)
