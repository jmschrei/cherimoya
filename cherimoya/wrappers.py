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

	Models trained with control tracks expect a control at every forward pass,
	but attribution and marginalization tools call a model with the sequence
	alone. A model without control tracks is called as it is. The output is the
	model's full ``(profile, log-count)``, so this is the inner wrapper for
	:class:`ProfileWrapper`, :class:`LogCountWrapper` and the others. Adapted
	from ``bpnetlite.bpnet.ControlWrapper``.


	Parameters
	----------
	model: cherimoya.Cherimoya
		The model to wrap.
	"""

	def __init__(self, model):
		super().__init__()
		self.model = model

	@property
	def signal_groups(self):
		"""The wrapped model's signal groups."""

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
	"""Raise a TypeError for a model that is already in a wrapper, which the
	functions of this package that take a model add themselves."""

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
	"""The ``(start, end)`` channels of a signal group in the profile head, or a
	ValueError if the model has no such group."""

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
	"""The product of the logits and their softmax, written as modules.

	Changing one logit changes the softmax at every position, so a DeepLIFT rule
	that treats the product as elementwise, such as tangermeme's rescale rule,
	gives wrong multipliers: they grow without bound as a logit's change shrinks,
	and the change in output where a logit does not move is lost. tangermeme has
	a rule for each of the two modules here, so this one needs no entry in
	:func:`cherimoya.deep_lift_shap.attribution_ops`. A rule registered for it
	would replace theirs."""

	def __init__(self):
		super().__init__()
		self.softmax = torch.nn.Softmax(dim=-1)
		self.product = BilinearOp("...,...->...")

	def forward(self, logits):
		y_softmax = self.softmax(logits)
		return self.product(logits, y_softmax)


class ProfileWrapper(torch.nn.Module):
	"""A wrapper that returns the weighted-softmax of the profile logits.

	The logits are flattened, mean-centered, multiplied by their softmax and
	summed, which gives one number per example whose attributions reflect the
	*shape* of the predicted profile. Adapted from
	``bpnetlite.bpnet.ProfileWrapper``.

	By default the softmax runs over the channels of every signal group at once.
	With ``group`` it runs over that group's channels and positions only, as in
	the training loss.


	Parameters
	----------
	model: cherimoya.Cherimoya
		The model to wrap, or a :class:`ControlWrapper` around it.

	group: int or None, optional
		The index into ``model.signal_groups`` of the group to use. If None, use
		every profile channel. Default is None.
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
	"""``softmax(logits) * log_softmax(logits)``, written as modules that
	tangermeme has a DeepLIFT rule for."""

	def __init__(self):
		super().__init__()
		self.softmax = torch.nn.Softmax(dim=-1)
		self.log_softmax = torch.nn.LogSoftmax(dim=-1)
		self.product = BilinearOp("...,...->...")

	def forward(self, logits):
		return self.product(self.softmax(logits), self.log_softmax(logits))


class NegativeEntropyWrapper(torch.nn.Module):
	"""A wrapper that returns the negative entropy of the profile.

	The logits are flattened and softmaxed to ``p``, and ``sum(p * log(p))``, in
	nats, is returned for each example. It is highest, zero, for a profile with
	all of its mass at one position, and lowest, ``-log(n)``, for a uniform one
	over ``n`` positions, so its attributions show what makes the predicted
	profile peaked.

	By default the softmax runs over the channels of every signal group at once.
	With ``group`` it runs over that group's channels and positions only.


	Parameters
	----------
	model: cherimoya.Cherimoya
		The model to wrap, or a :class:`ControlWrapper` around it.

	group: int or None, optional
		The index into ``model.signal_groups`` of the group to use. If None, use
		every profile channel. Default is None.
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
	"""A wrapper that returns the log count predictions.

	The output has shape ``(batch_size, len(signal_groups))``, or
	``(batch_size, 1)`` when ``group`` is given.


	Parameters
	----------
	model: cherimoya.Cherimoya
		The model to wrap, or a :class:`ControlWrapper` around it.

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

	The predicted counts of each signal group are spread over its channels and
	positions by the softmax of its profile logits, taken over all of them
	jointly. The expected counts of a stranded ``(+, -)`` pair, summed over both
	strands, are therefore the predicted count of the pair. The count head
	predicts ``log(count + 1)``, so :func:`torch.expm1` recovers the counts.


	Parameters
	----------
	model: cherimoya.Cherimoya
		The model to wrap, or a :class:`ControlWrapper` around it.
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
