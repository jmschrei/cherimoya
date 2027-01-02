# losses.py
# Authors: Jacob Schreiber <jmschreiber91@gmail.com>


"""
The loss Cherimoya models are trained with: a multinomial negative
log-likelihood of the profile and a mean-squared error of the log counts, which
are returned separately for the caller to weight.
"""

import functools

import torch

from bpnetlite.losses import MNLLLoss

from ._utils import _to_float
from ._utils import _validate_signal_groups


@functools.lru_cache(maxsize=32)
@torch.inference_mode(False)
def _group_indexes(signal_groups, device):
	"""Where each signal group's channels are, as tensors on `device`: the group
	of each channel; for each distinct group size, that size and the channels of
	its groups; and the indexes that put the groups, listed size by size, back in
	order.

	They are cached because building them on a GPU at every training step makes
	the CPU wait for it. Autograd cannot save tensors made in inference mode, so
	they are made outside of it even when the first call is in it."""

	sizes = torch.tensor(signal_groups)
	group_of_channel = torch.repeat_interleave(torch.arange(len(sizes)), sizes)
	size_of_channel = sizes[group_of_channel]

	distinct = sorted(set(signal_groups))
	channels = [(size, torch.nonzero(size_of_channel == size).flatten()
		.to(device)) for size in distinct]
	order = torch.argsort(torch.cat([torch.nonzero(sizes == size).flatten()
		for size in distinct]))

	return group_of_channel.to(device), channels, order.to(device)


def _pool_groups(x, signal_groups):
	"""The sums over each signal group's channels of an (n, channels) tensor,
	(n, n_groups)."""

	group_of_channel, _, _ = _group_indexes(tuple(signal_groups), x.device)
	pooled = torch.zeros(len(x), len(signal_groups), device=x.device,
		dtype=x.dtype)
	return pooled.index_add_(1, group_of_channel, x)


def _group_depths(y, signal_groups, reduce=None):
	"""The batch-mean observed counts of each signal group, floored at 1.

	The profile loss scales with read depth, which dividing by these undoes.
	`reduce` is applied to the means before the floor: data-parallel training
	averages them across devices."""

	depths, lo = [], 0
	for width in signal_groups:
		depths.append(y[:, lo:lo + width].sum(dim=(1, 2)).float().mean())
		lo += width

	depths = torch.stack(depths)
	if reduce is not None:
		depths = reduce(depths)

	return depths.clamp(min=1.0)


def _mixture_loss(y, y_hat_logits, y_hat_logcounts, labels=None,
		signal_groups=None):
	"""The profile and count losses of each signal group.

	The profile loss of a group is one multinomial over all of its channels and
	positions, so the balance between the two strands of a ``(+, -)`` pair is
	trained too. :class:`~cherimoya.wrappers.ExpectedCountsWrapper` spreads a
	group's predicted counts by the same distribution.


	Parameters
	----------
	y: torch.Tensor, shape=(n, n_outputs, length)
		The observed counts at each position, in any dtype. A dtype other than
		float32 or float64 is converted to float32.

	y_hat_logits: torch.Tensor, shape=(n, n_outputs, length)
		The predicted logits at each position. They are normalized here, so do
		not apply a softmax to them first.

	y_hat_logcounts: torch.Tensor, shape=(n, n_count_outputs)
		The predicted log counts, one per group, or one per channel when
		`signal_groups` is None.

	labels: torch.Tensor, shape=(n,), optional
		Whether each example is a peak (1) or not (0). If given, the profile
		loss is over the peaks alone; the count loss is always over every
		example. Default is None.

	signal_groups: list of int or None, optional
		The number of channels in each group, which must sum to ``y.shape[1]``.
		If None, every channel is a group of its own. Default is None.


	Returns
	-------
	profile_loss: torch.Tensor, shape=(n_groups,)
		The multinomial negative log-likelihood of each group, averaged across
		examples.

	count_loss: torch.Tensor, shape=(n_groups,)
		The squared error of each group's log(count + 1), averaged across
		examples.
	"""

	profile_terms, count_terms = _mixture_loss_terms(y, y_hat_logits,
		y_hat_logcounts, labels=labels, signal_groups=signal_groups)
	return _reduce_mixture_terms(profile_terms, count_terms)


def _mixture_loss_terms(y, y_hat_logits, y_hat_logcounts, labels=None,
		signal_groups=None):
	"""The per-example terms that `_mixture_loss` averages, each (n, n_groups).
	With `labels`, the profile terms are of the peaks alone.

	Averaging the terms of several batches together with `_reduce_mixture_terms`
	gives the same bits as `_mixture_loss` over all of their examples."""

	y = _to_float(y)
	y_per_track = y.sum(dim=-1)

	if signal_groups is not None:
		_validate_signal_groups(signal_groups)
		if sum(signal_groups) != y_per_track.shape[-1]:
			raise ValueError(
				"sum(signal_groups)={} does not match y.shape[1]={}"
				.format(sum(signal_groups), y_per_track.shape[-1]))

	if labels is not None:
		y_prof = y[labels == 1]
		logits_prof = y_hat_logits[labels == 1]
	else:
		y_prof = y
		logits_prof = y_hat_logits

	pooled = signal_groups is not None and any(g != 1 for g in signal_groups)
	if not pooled:
		log_probs = torch.nn.functional.log_softmax(logits_prof, dim=-1)
		profile_terms = MNLLLoss(log_probs, y_prof)
	else:
		_, channels, order = _group_indexes(tuple(signal_groups), y.device)

		# The groups of one size are scored together, each as one row.
		n, _, length = logits_prof.shape
		profile_terms = []
		for size, idxs in channels:
			shape = n, len(idxs) // size, size * length
			logits_g, y_g = logits_prof, y_prof
			if len(channels) > 1:
				logits_g, y_g = logits_g[:, idxs], y_g[:, idxs]
			log_probs = torch.nn.functional.log_softmax(
				logits_g.reshape(shape), dim=-1)
			profile_terms.append(MNLLLoss(log_probs, y_g.reshape(shape)))

		profile_terms = (profile_terms[0] if len(channels) == 1
			else torch.cat(profile_terms, dim=1)[:, order])

	if pooled:
		y_per_track = _pool_groups(y_per_track, signal_groups)

	count_terms = (torch.log(y_per_track + 1) - y_hat_logcounts) ** 2
	return profile_terms, count_terms


def _reduce_mixture_terms(profile_terms, count_terms):
	"""The means over examples of `_mixture_loss_terms`' terms, which are
	`_mixture_loss`' two losses."""

	return profile_terms.mean(dim=0), count_terms.mean(dim=0)
