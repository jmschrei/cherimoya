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

Reusing the activations that edited sequences share is also the idea of
ContextOnce (Yang et al., 2026, https://arxiv.org/abs/2612.37554), which is an
exact scheme for convolutional layers. The normalization of a Cherimoya block
pools over the whole sequence, so the fast path here is a different method, and
an approximation.
"""

from __future__ import annotations

import contextlib
import time
import warnings

import torch
import tangermeme.saturation_mutagenesis

from tangermeme._compat import _preserve_model_state
from tangermeme.predict import predict
from tangermeme.saturation_mutagenesis import SaturationMutagenesisRawResult
from tangermeme.saturation_mutagenesis import _attribution_score
from tangermeme.saturation_mutagenesis import _check_span
from torch.autograd.graph import saved_tensors_hooks
from tqdm import tqdm

from ._saturation_mutagenesis_engine import Engine
from ._saturation_mutagenesis_engine import _without_tf32
from ._saturation_mutagenesis_engine import supports
from .wrappers import ControlWrapper
from .wrappers import LogCountWrapper
from .wrappers import NegativeEntropyWrapper
from .wrappers import ProfileWrapper
from .wrappers import _check_group
from .wrappers import _check_model


_WRAPPERS = {
	"logcounts": LogCountWrapper, "profile": ProfileWrapper,
	"negative_entropy": NegativeEntropyWrapper,
}

_FAST_MIN_SECONDS = 0.1
"""The fast path is not tried for a job that would take the default path less
than this many seconds, which is about what trying it takes."""

_FAST_MAX_RELATIVE_TIME = 1.0
"""The fast path is used only when it takes at most this fraction of the time
the default path takes on the same sequence."""

_TRIAL_BATCHES = 2
_TRIAL_RUNS = 2
_TRIAL_FAST_RUNS = 3
"""How the paths are timed on the first sequence: the default path on this many
batches of edits, this many times, and the fast path on every edit, at most
this many times on a GPU, where the first run can compile kernels."""

_TOLERANCES = {
	None: 3e-2, "float32": 3e-2, "float16": 1e-2, "bfloat16": 5e-2,
	torch.float32: 3e-2, torch.float16: 1e-2, torch.bfloat16: 5e-2,
}
"""The largest difference accepted between the two paths' predictions, relative
to the largest prediction or to 1, by `dtype`. It allows for the rounding of
the default path, where the blocks multiply float32 activations in bfloat16 on
a GPU. The fast path is used for these dtypes only."""

_CHECK_SPREAD = 31
_CHECK_LARGEST = 16
"""How many edits of the first sequence are predicted with the model as well to
check the fast path: some spread over the edited span, and those with the
largest effects."""

_CHECK_Y0 = 1e-3
"""The largest error the check accepts in the prediction for the unedited
sequence, relative to that prediction or to 1."""

_CHECK_EFFECTS = 5e-2
_CHECK_ROUNDING = 3e-4
"""The largest root mean square error the check accepts in the effects of
either set of edits: the first times the root mean square of the effects, plus
the second, which allows for the rounding of predictions."""

_CHECK_BATCH = 16
"""The batch size of the check."""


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


def _edited(X, characters, positions):
	"""Copies of a (1, 4, length) sequence with one edit each, on the CPU."""

	X = X.cpu().repeat(len(characters), 1, 1)
	rows = torch.arange(len(characters))
	X[rows, :, positions] = 0
	X[rows, characters, positions] = 1
	return X


def _timed(function, device):
	"""The result of a function and the seconds that it took."""

	if device.type == "cuda":
		torch.cuda.synchronize(device)
	began = time.perf_counter()
	y = function()
	if device.type == "cuda":
		torch.cuda.synchronize(device)
	return y, time.perf_counter() - began


def _forward(model, X, device):
	"""The model's predictions in float32 throughout, with all-zero control
	tracks.

	On a GPU, without gradients, the blocks multiply float32 activations in
	bfloat16, whose rounding is larger than the effects of many edits. With
	gradients they do not, so they are enabled here although none are used, and
	what autograd saves for a backward pass is dropped.
	"""

	# Autograd cannot save tensors that were made in inference mode, so that
	# mode is left, unless the model itself was made in it.
	made_in_inference = any(p.is_inference() for p in model.parameters())
	profiles, logcounts = [], []
	with (torch.inference_mode(made_in_inference),
			_preserve_model_state(model, device), _without_tf32()):
		for X_ in X.split(_CHECK_BATCH):
			X_, X_ctl = X_.to(device, torch.float32, copy=True), None
			if model.n_control_tracks > 0:
				X_ctl = X_.new_zeros(len(X_), model.n_control_tracks,
					X_.shape[-1])

			with torch.enable_grad(), saved_tensors_hooks(lambda t: None,
				lambda t: None):
				y = model._forward_impl(X_, X_ctl)

			profiles.append(y[0].detach())
			logcounts.append(y[1].detach())

	return torch.cat(profiles), torch.cat(logcounts)


def _widened(y):
	"""16-bit floats as float32, which the fast path returns."""

	return y.float() if y.dtype in (torch.float16, torch.bfloat16) else y


def _check(predictions, X, y0, y_hat, start):
	"""Raise unless the model predicts the same for a sequence and for some of
	its edits.

	The effects of the edits are compared rather than their predictions, so
	that the bound follows how much the model responds to edits. The edits with
	the largest effects and those spread over the span are compared apart,
	because errors in small effects do not show next to large ones.


	Parameters
	----------
	predictions: function
		Gives the model's predictions, of shape (N, n_targets), for sequences.

	X: torch.Tensor, shape=(1, 4, length)
		The sequence.

	y0: torch.Tensor, shape=(n_targets,)
		The fast path's predictions for it.

	y_hat: torch.Tensor, shape=(4, width, n_targets)
		The fast path's predictions for the edits of `width` positions from
		`start` on.
	"""

	n, width = 4 * y_hat.shape[1], y_hat.shape[1]
	spread = torch.linspace(0, n - 1, _CHECK_SPREAD).long()
	largest = (y_hat - y0).abs().amax(dim=-1).flatten().topk(min(n,
		_CHECK_LARGEST)).indices
	edits = torch.cat([spread, largest])
	characters, positions = edits // width, edits % width

	theirs = predictions(torch.cat([_edited(X, characters, start + positions),
		X.cpu()])).cpu().double()
	theirs, theirs0 = theirs[:-1], theirs[-1]

	y0 = y0.double()
	error = float((y0 - theirs0).abs().max())
	bound = _CHECK_Y0 * max(1.0, float(theirs0.abs().max()))
	if not error <= bound:
		raise ValueError("its prediction for the unedited sequence differed "
			"from the model's by {:.3g}, more than the {:.3g} allowed".format(
			error, bound))

	rms = lambda x: x.square().mean(dim=0).sqrt()
	effects = theirs - theirs0
	errors = y_hat[characters, positions].double() - y0 - effects
	for some in slice(len(spread)), slice(len(spread), None):
		error = rms(errors[some])
		bound = _CHECK_EFFECTS * rms(effects[some]) + _CHECK_ROUNDING
		if not bool((error <= bound).all()):
			worst = int((error / bound).argmax())
			raise ValueError("the effects of its edits differed from the "
				"model's by a root mean square of {:.3g}, more than the {:.3g} "
				"allowed".format(float(error[worst]), float(bound[worst])))


def _fast(model, wrapper, X, output, group, start, end, batch_size, dtype,
	device, verbose):
	"""`saturation_mutagenesis` on the fast path, when it is the faster one.

	Both paths are run on the first sequence, the default path on a few batches
	of its edits. Raises when the two disagree or the check fails.


	Returns
	-------
	result: tuple or None
		None when the default path is faster, and otherwise two tensors. The
		first, of shape (n, n_targets), has the predictions for the sequences.
		The second, of shape (n, 4, end - start, n_targets), has those for their
		edits, with the first where an edit is to the character that is there
		already.
	"""

	characters, positions = torch.where(X[0, :, start:end].cpu() == 0)
	n_edits = len(characters)
	some = torch.linspace(0, n_edits - 1, min(n_edits,
		_TRIAL_BATCHES * batch_size)).long()
	characters, positions = characters[some], positions[some]

	def default(n):
		return predict(wrapper, _edited(X[:1], characters[:n],
			start + positions[:n]), batch_size=batch_size, dtype=dtype,
			device=device)

	default(batch_size)
	runs = [_timed(lambda: default(None), device) for _ in range(_TRIAL_RUNS)]
	theirs = runs[0][0].double()
	seconds = min(run[1] for run in runs) * n_edits / len(some)
	if seconds * len(X) < _FAST_MIN_SECONDS:
		return None

	profile = output != "logcounts"
	channels = groups = slice(None)
	if group is not None:
		channels = slice(*_check_group(model, group))
		groups = slice(group, group + 1)

	engine = Engine(model, channels=channels, groups=groups, profile=profile,
		device=device)
	objective = _WRAPPERS[output](_Predictions())

	def predictions(X):
		profiles, logcounts = _forward(model, X, device)
		return objective((profiles[:, channels], logcounts[:, groups]))

	def run(x):
		for characters, positions, *y in engine.run(x, start, end):
			y = objective(y)
			if characters is None:
				y0 = y
				y_hat = y.repeat(4, end - start, 1)
			else:
				y_hat[characters, positions - start] = y

		if not bool(torch.isfinite(y_hat).all()):
			raise FloatingPointError("a prediction is not finite")
		return y0.cpu(), y_hat.cpu()

	for _ in range(_TRIAL_FAST_RUNS if device.type == "cuda" else 1):
		first, fast_seconds = _timed(lambda: run(X[0]), device)
		if fast_seconds <= seconds * _FAST_MAX_RELATIVE_TIME:
			break
	else:
		return None

	y0, y_hat = first
	error = float((y_hat[characters, positions] - theirs).abs().max())
	bound = _TOLERANCES[dtype] * max(1.0, float(theirs.abs().max()))
	if not error <= bound:
		raise ValueError("its predictions differed from the default path's by "
			"up to {:.3g}, more than the {:.3g} allowed".format(error, bound))

	_check(predictions, X[:1], y0[0], y_hat, start)
	rest = [run(x) for x in tqdm(X[1:], disable=not verbose, initial=1,
		total=len(X))]
	y0, y_hat = zip(first, *rest)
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
	`saturation_mutagenesis` with its own defaults, which predicts every edited
	sequence with the model. The fast path runs the model once on each unedited
	sequence and computes only what an edit changes. An edit reaches a window of
	positions that grows with each block's dilation, and the fast path computes
	that window in full. It changes every other position as well, through the
	mean and standard deviation that each block normalizes by, and there the
	fast path uses the first-order effect of the change in those two numbers.
	The five percent of each sequence's edits that change them the most are then
	computed again in full.

	The fast path is therefore an approximation, unlike those of
	`cherimoya.deep_lift_shap.deep_lift_shap` and `cherimoya.pisa.pisa`. The
	default path has an error of its own, since rounding, which is relative to
	the activations, is large next to the effect of most edits. The fast path
	computes differences from the unedited sequence, whose rounding is relative
	to the effect. It computes in the same precision whatever `dtype` is: with
	float16 differences on a GPU, and in float32 on the CPU.

	The fast path can be used when `fast` is True, `model` is a `Cherimoya` with
	float32 parameters, no hooks and no replaced modules, and `X` has no unknown
	characters. Both paths are then timed on the first sequence, the default
	path on a few batches of its edits, and the faster one is used. The default
	path tends to be faster when few positions are edited, and is used without
	timing the fast path when the whole job would take it less than a tenth of
	a second. As the choice depends on the timing, two calls near the point
	where the paths are equally fast can take different ones; `fast=False`
	always takes the default path.

	The fast path must also agree with the model on the first sequence. Its
	predictions are compared with the default path's on those batches, allowing
	for the rounding of `dtype`. Then 47 edits, 31 spread over the edited span
	and the 16 with the largest effects, are predicted with the model in float32
	throughout, and their effects must agree to within five percent of their
	size and what rounding explains. When the fast path disagrees or raises, a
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
		The number of edited sequences per batch on the default path, whose
		speed depends on it. The fast path sizes its own batches. Default is
		32.

	hypothetical: bool, optional
		Whether to return the scores of every character at every position,
		rather than those multiplied by `X`. Default is False.

	raw_outputs: bool, optional
		Whether to return the predictions rather than the attributions. Default
		is False.

	dtype: str or torch.dtype or None, optional
		The dtype to run the model in, with autocasting, or None for the
		model's. The fast path computes in the same precision whatever it is,
		and what is returned is in float32 for a 16-bit `dtype`, whichever path
		is used, unless `fast` is False. Default is None.

	device: str or torch.device or None, optional
		The device to compute on. None means "cuda" when CUDA is available and
		"cpu" otherwise. Default is None.

	verbose: bool, optional
		Whether to show a progress bar. Default is False.

	fast: bool, optional
		Whether to use the fast path where it applies and is faster. False
		always uses tangermeme's `saturation_mutagenesis`. Default is True.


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

	_check_model(model)
	if output not in _WRAPPERS:
		raise ValueError("output must be one of {}.".format(", ".join(
			"`{}`".format(o) for o in _WRAPPERS)))

	wrapper = _WRAPPERS[output](ControlWrapper(model), group=group)
	if device is None:
		device = "cuda" if torch.cuda.is_available() else "cpu"

	# Triton launches kernels on the current device.
	device = torch.device(device)
	current = (torch.cuda.device(device) if device.type == "cuda"
		else contextlib.nullcontext())

	fast = (fast and supports(model) is None and dtype in _TOLERANCES
		and all(p.dtype == torch.float32 for p in model.parameters())
		and _is_one_hot(X))

	with current:
		if fast:
			stop = _check_span(start, end, X.shape[-1])
			try:
				with torch.autocast(device.type, enabled=False):
					y = _fast(model, wrapper, X, output, group, start, stop,
						batch_size, dtype, device, verbose)

				if y is not None and raw_outputs:
					return SaturationMutagenesisRawResult(*y)
				if y is not None:
					attributions = _attribution_score(*y, None)
					return (attributions if hypothetical else attributions
						* X[:, :, start:stop].to("cpu", torch.int8))
			except Exception as exc:
				warnings.warn("saturation_mutagenesis is using the default path "
					"because the fast path raised {}: {}. Pass fast=False to "
					"skip the fast path.".format(type(exc).__name__,
					str(exc).strip().split("\n")[0]), RuntimeWarning,
					stacklevel=2)

		y = tangermeme.saturation_mutagenesis.saturation_mutagenesis(wrapper,
			X, start=start, end=end, batch_size=batch_size,
			hypothetical=hypothetical, raw_outputs=raw_outputs, dtype=dtype,
			device=device, verbose=verbose)

	# Which path ran can depend on timing, and the dtype should not.
	if not fast:
		return y
	return (SaturationMutagenesisRawResult(*map(_widened, y)) if raw_outputs
		else _widened(y))
