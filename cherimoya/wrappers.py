# wrappers.py
# Author: Jacob Schreiber <jmschreiber91@gmail.com>

"""
A set of wrappers to help in using Cherimoya models.
"""

import contextlib
import copy

from numbers import Integral

import torch

from tangermeme.deep_lift_shap import BilinearOp


class ControlWrapper(torch.nn.Module):
	"""A wrapper that supplies an all-zero control track when none is given.

	Cherimoya models trained with control tracks expect a control tensor at
	every forward pass, but attribution and marginalization tools call the model
	with the sequence alone. This wrapper bridges that gap: when no control is
	passed it checks whether the model expects one and, if so, synthesizes a
	control track of all zeroes with the matching shape, dtype, and device. Models
	without control tracks are forwarded through unchanged. The wrapper returns the
	model's full ``(profile, log-count)`` output, so it is meant to be the inner
	wrapper that :class:`ProfileWrapper`, :class:`LogCountWrapper`, or
	:class:`ExpectedCountsWrapper` are layered on top of. This is a port of
	``bpnetlite.bpnet.ControlWrapper`` so that Cherimoya does not depend on
	bpnet-lite for this behavior.


	Parameters
	----------
	model: cherimoya.Cherimoya
		A Cherimoya model, which makes predictions for basepair resolution profiles
		and also for log counts.
	"""

	def __init__(self, model):
		super().__init__()
		self.model = model

	@property
	def signal_groups(self):
		"""The wrapped model's signal groups.

		``torch.nn.Module`` does not forward attribute lookups to
		submodules, so an outer wrapper that needs to know how the
		model's channels are grouped — :class:`ExpectedCountsWrapper`
		does, to split the profile head — would otherwise find nothing
		here and fail with ``AttributeError``. Forwarding it is what
		makes this class the transparent inner wrapper its docstring
		describes.
		"""

		return self.model.signal_groups

	def forward(self, X, X_ctl=None):
		if X_ctl is not None:
			return self.model(X, X_ctl)

		if self.model.n_control_tracks == 0:
			return self.model(X)

		X_ctl = torch.zeros(X.shape[0], self.model.n_control_tracks,
			X.shape[-1], dtype=X.dtype, device=X.device)
		return self.model(X, X_ctl)


def _check_model(model):
	"""Raise a TypeError for a model in a wrapper, which the functions of this
	package that take a model add themselves."""

	if not (hasattr(model, "signal_groups")
			and hasattr(model, "n_control_tracks")):
		raise TypeError("model must be a Cherimoya, got a {}. Pass the model "
			"without a wrapper; control tracks and the choice of output are "
			"handled by the function.".format(type(model).__name__))


def _outside_inference_mode(x):
	"""A tensor or a model, or a copy that can take part in a gradient if it was
	made in `torch.inference_mode`."""

	made_inside = (x.is_inference() if isinstance(x, torch.Tensor)
		else isinstance(x, torch.nn.Module)
			and any(p.is_inference() for p in x.parameters()))
	if not made_inside:
		return x

	with torch.inference_mode(False):
		return x.clone() if isinstance(x, torch.Tensor) else copy.deepcopy(x)


@contextlib.contextmanager
def _running_on(device):
	"""Triton launches kernels on the current device. `torch.inference_mode`
	turns off the gradients that attributions need, and a model moved inside it
	could not be trained afterwards."""

	current = (torch.cuda.device(device)
		if torch.device(device).type == "cuda" else contextlib.nullcontext())
	with current, torch.inference_mode(False):
		yield


def _check_group(model, group):
	"""Validate a signal-group index against ``model.signal_groups``.

	Returns the group's ``(start, end)`` channel range in the profile head.
	``model`` may be a :class:`ControlWrapper`, which forwards
	``signal_groups`` from the model it wraps.
	"""

	signal_groups = model.signal_groups
	if isinstance(group, bool) or not isinstance(group, Integral):
		raise ValueError("group must be an int or None, got {!r}"
			.format(group))
	if not 0 <= group < len(signal_groups):
		raise ValueError("group must be in [0, {}) for a model with "
			"signal_groups={}, got {}".format(len(signal_groups),
			list(signal_groups), group))

	start = sum(signal_groups[:group])
	return start, start + signal_groups[group]


class _ProfileLogitScaling(torch.nn.Module):
	"""The non-linear part of :class:`ProfileWrapper`, written as modules.

	The wrapper multiplies its mean-centered logits by their own softmax.
	That product is shape-preserving but not elementwise: the softmax
	normalizes over every position, so changing one logit changes the
	output at all of them. A DeepLIFT rule that treats the operation as
	elementwise, such as tangermeme's rescale rule, gives each position's
	change in output to that position's logit alone. Its multiplier,
	the change in output over the change in logit, grows without bound as
	a logit's change shrinks, and where a logit does not move at all the
	change in output there is lost.

	So the operation is a ``torch.nn.Softmax`` followed by a tangermeme
	``BilinearOp`` for the product. tangermeme has a rule for each, so this
	module needs no entry in
	:func:`cherimoya.deep_lift_shap.attribution_ops`. A rule registered for
	this module itself takes the place of those two, because a module's
	backward hook replaces the gradient its children computed.
	"""

	def __init__(self):
		super().__init__()
		self.softmax = torch.nn.Softmax(dim=-1)
		self.product = BilinearOp("...,...->...")

	def forward(self, logits):
		y_softmax = self.softmax(logits)
		return self.product(logits, y_softmax)


class ProfileWrapper(torch.nn.Module):
	"""A wrapper that returns the weighted-softmax of the profile logits.

	This wrapper takes the predicted profile logits and returns the dot product
	between them and their softmaxed values, summed across positions. The
	mean-centering and softmax weighting collapse the per-position profile into
	a single number per example whose attribution reflects the predicted profile
	*shape*. This is a port of ``bpnetlite.bpnet.ProfileWrapper`` so that
	Cherimoya does not depend on bpnet-lite for attribution.

	By default every profile channel is flattened together, so for a model
	with several signal groups the softmax runs over all groups at once and
	the output summarizes all of them. Passing ``group`` restricts the
	calculation to that group's channels, so the mean-centering and softmax
	run over its ``channels x length`` only, the same joint normalization the
	group gets in the training loss.


	Parameters
	----------
	model: cherimoya.Cherimoya
		A Cherimoya model, which makes predictions for basepair resolution profiles
		and also for log counts.

	group: int or None, optional
		The index into ``model.signal_groups`` of the group to attribute. If
		None, use every profile channel. Default is None.
	"""

	def __init__(self, model, group=None):
		super().__init__()
		self.model = model
		self.group = group
		self.flatten = torch.nn.Flatten()
		self.scaling = _ProfileLogitScaling()

		if group is not None:
			self._start, self._end = _check_group(model, group)

	def forward(self, X, X_ctl=None):
		logits = self.model(X, X_ctl=X_ctl)[0]
		if self.group is not None:
			logits = logits[:, self._start:self._end]

		logits = self.flatten(logits)
		logits = logits - torch.mean(logits, dim=-1, keepdims=True)
		return self.scaling(logits).sum(dim=-1, keepdims=True)


class _ProfileNegativeEntropy(torch.nn.Module):
	"""The non-linear part of :class:`NegativeEntropyWrapper`, written as
	modules: ``sum(softmax(logits) * log_softmax(logits))``.

	The softmax and the log-softmax are a ``torch.nn.Softmax`` and a
	``torch.nn.LogSoftmax``, and their product is a tangermeme
	``BilinearOp``. tangermeme has a rule for each of the three, the
	log-softmax's since version 1.7.0.
	"""

	def __init__(self):
		super().__init__()
		self.softmax = torch.nn.Softmax(dim=-1)
		self.log_softmax = torch.nn.LogSoftmax(dim=-1)
		self.product = BilinearOp("...,...->...")

	def forward(self, logits):
		return self.product(self.softmax(logits), self.log_softmax(logits))


class NegativeEntropyWrapper(torch.nn.Module):
	"""A wrapper that returns the negative entropy of the profile.

	The profile logits are flattened and softmaxed, and the wrapper returns
	``sum(p * log(p))``, the negative Shannon entropy of the predicted
	profile in nats, one number per example. It is highest, zero, for a
	profile with all of its mass at one position, and lowest, ``-log(n)``,
	for a uniform profile over ``n`` positions, so its attributions show
	what makes the predicted profile peaked rather than flat. The log-softmax
	is invariant to a shift of the logits, so they are not mean-centered.

	As in :class:`ProfileWrapper`, every profile channel is flattened
	together by default, and passing ``group`` restricts the softmax to that
	group's ``channels x length``.


	Parameters
	----------
	model: cherimoya.Cherimoya
		A Cherimoya model, which makes predictions for basepair resolution profiles
		and also for log counts.

	group: int or None, optional
		The index into ``model.signal_groups`` of the group to attribute. If
		None, use every profile channel. Default is None.
	"""

	def __init__(self, model, group=None):
		super().__init__()
		self.model = model
		self.group = group
		self.flatten = torch.nn.Flatten()
		self.entropy = _ProfileNegativeEntropy()

		if group is not None:
			self._start, self._end = _check_group(model, group)

	def forward(self, X, X_ctl=None):
		logits = self.model(X, X_ctl=X_ctl)[0]
		if self.group is not None:
			logits = logits[:, self._start:self._end]

		logits = self.flatten(logits)
		return self.entropy(logits).sum(dim=-1, keepdims=True)


class LogCountWrapper(torch.nn.Module):
	"""A wrapper that extracts the log count predictions.

	This wraps a Cherimoya and slices out the second prediction, which is for the
	log counts. This is useful when you only care about the log count predictions,
	such as for feature attribution or design methods.

	The count head makes one prediction per signal group, so by default the
	output has shape ``(batch_size, len(signal_groups))``. Passing ``group``
	returns only that group's column, with shape ``(batch_size, 1)``.


	Parameters
	----------
	model: cherimoya.Cherimoya
		A Cherimoya model, which makes predictions for basepair resolution profiles
		and also for log counts.

	group: int or None, optional
		The index into ``model.signal_groups`` of the group to return. If None,
		return every group. Default is None.
	"""

	def __init__(self, model, group=None):
		super().__init__()
		self.model = model
		self.group = group

		if group is not None:
			_check_group(model, group)

	def forward(self, X, X_ctl=None):
		y_logcounts = self.model(X, X_ctl=X_ctl)[1]
		if self.group is not None:
			y_logcounts = y_logcounts[:, self.group:self.group+1]

		return y_logcounts


class ExpectedCountsWrapper(torch.nn.Module):
	"""A wrapper that provides the expected counts per basepair.

	This wrapper combines the profile predictions and the log count predictions to
	give the expected number of reads mapping to each position. This is done by
	exponentiating the log count predictions and multiplying them by the softmaxed
	logit profiles. Essentially, we are distributing counts (not log counts) by the
	predicted probability distribution across positions.

	The distribution is performed jointly within each signal group. A group's
	profile channels and positions are softmaxed together so that the probabilities
	sum to one across the *entire* group, and the group's counts are then spread
	across all of its channels and positions. For a stranded ``(+, -)`` pair this
	means the expected counts summed over both strands and all positions equals the
	predicted count for that group. The count head is trained against
	``log(count + 1)``, so :func:`torch.expm1` is used to recover the counts.


	Parameters
	----------
	model: cherimoya.Cherimoya
		A Cherimoya model, which makes predictions for basepair resolution profiles
		and also for log counts.
	"""

	def __init__(self, model):
		super().__init__()
		self.model = model

	def forward(self, X, X_ctl=None):
		y_logits, y_logcounts = self.model(X, X_ctl=X_ctl)
		y_counts = torch.expm1(y_logcounts)

		y_expected = []
		y_logit_groups = torch.split(y_logits, self.model.signal_groups, dim=1)
		for i, logits in enumerate(y_logit_groups):
			batch_size, n_channels, length = logits.shape
			probs = torch.softmax(logits.reshape(batch_size, -1), dim=-1)
			probs = probs.reshape(batch_size, n_channels, length)
			y_expected.append(probs * y_counts[:, i, None, None])

		return torch.cat(y_expected, dim=1)


_OUTPUTS = {
	"logcounts": LogCountWrapper, "profile": ProfileWrapper,
	"negative_entropy": NegativeEntropyWrapper,
}
"""The wrapper of each `output` that the analysis functions and the command
line take."""


def _check_output(output):
	if output not in tuple(_OUTPUTS):
		raise ValueError("output must be one of {}.".format(", ".join(
			"`{}`".format(o) for o in _OUTPUTS)))


def _wrap_output(model, output, group):
	"""The wrapper of an output over `ControlWrapper(model)`."""

	_check_output(output)
	return _OUTPUTS[output](ControlWrapper(model), group=group)
