# losses.py
# Authors: Jacob Schreiber <jmschreiber91@gmail.com>


"""
This module contains the mixture loss function used for training Cherimoya
models, which is comprised of a multinomial log likelihood component and a
mean-squared error component. These losses are provided independently, so
other code can implement different ways of combining them into a single loss.
"""

import functools

import torch

from bpnetlite.losses import MNLLLoss

from ._utils import _to_float
from ._utils import _validate_signal_groups


@functools.lru_cache(maxsize=32)
@torch.inference_mode(False)
def _group_indexes(signal_groups, device):
	"""Where each signal group's channels are, as tensors on `device`.

	They are cached because the loss is computed at every training step, and
	building them on a GPU makes the CPU wait for it. Autograd cannot save
	tensors made in inference mode, so they are made outside of it even when
	the first call is in it.


	Parameters
	----------
	signal_groups: tuple of int
		The number of channels in each group, in order.

	device: torch.device
		The device to put the tensors on.


	Returns
	-------
	group_of_channel: torch.LongTensor, shape=(sum(signal_groups),)
		The group each channel belongs to.

	channels: list of (int, torch.LongTensor)
		For each distinct group size, that size and the channels of all the
		groups of that size, group by group.

	order: torch.LongTensor, shape=(len(signal_groups),)
		The indexes that put the groups, listed size by size as in
		`channels`, back in their original order.
	"""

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
	"""Batch-mean observed counts for each signal group.

	The profile MNLL is a sum of per-read log-likelihoods, so it scales with
	read depth; dividing each group's term by its own depth makes the
	weighted term depth-invariant. The channel axis of ``y`` is ordered by
	group, so a group's depth is a sum over its own channels only.

	Summing over every group at once instead would rescale all groups by the
	same number and leave their weights relative to each other untouched,
	which is not a normalization across groups at all.


	Parameters
	----------
	y: torch.tensor, shape=(batch_size, n_channels, length)
		The observed counts.

	signal_groups: list of int
		Channels belonging to each group, in order.

	reduce: callable or None, optional
		Applied to the per-group means before the floor. Data-parallel
		training passes one that averages them across devices, so that the
		depths are those of the whole global batch. Default is None.


	Returns
	-------
	depths: torch.tensor, shape=(n_groups,)
		Batch-mean counts per group, floored at 1 so the division is safe on
		a batch where a group has no reads.
	"""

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
	"""A function that takes in predictions and truth and returns the loss.

	This function takes in the observed integer read counts, the predicted logits,
	and the predicted logcounts, and returns per-*group* profile and count
	losses. Each signal group is scored as a **single multinomial over its
	channels and length jointly**: the group's channels are concatenated,
	one ``log_softmax`` is taken over the flattened ``channels * length``
	axis, and one MNLL is computed against the group's observed counts. This
	matches how :class:`~cherimoya.wrappers.ExpectedCountsWrapper` distributes
	a group's predicted counts across its channels and positions, so for a
	stranded ``(+, -)`` pair the relative magnitude between the two strands
	is part of the trained objective rather than an unconstrained per-channel
	gauge. (A per-channel normalization leaves that relative offset free,
	which lets a trained model collapse nearly all of a group's predicted
	signal onto a single strand at inference — the joint normalization here
	is what prevents that.) A single-channel (unstranded) group reduces
	exactly to a per-length multinomial, so accessibility models are
	unaffected. The count loss is per-group by construction (one prediction
	per group). When ``signal_groups`` is None the function falls back to
	per-channel losses (every channel is its own group), which matches the
	pre-grouping behavior.


	Parameters
	----------
	y: torch.Tensor, shape=(n, n_outputs, length)
		The observed counts for each example across each strand/output and at each
		position. This should likely be sparse integers, in any dtype. A dtype
		other than float32 or float64 is converted to float32.

	y_hat_logits: torch.Tensor, shape=(n, n_outputs, length)
		The predicted *logits* for each example across each strand/output and at
		each position. This will be normalized internally, so DO NOT run a softmax
		on your model.

	y_hat_logcounts: torch.Tensor, shape=(n, n_count_outputs)
		The predicted *log counts* for each example. ``n_count_outputs`` is
		``n_groups`` when ``signal_groups`` is given (per-group count head)
		or ``n_outputs`` otherwise (per-channel count head); the truth
		is derived from ``y`` accordingly.


	labels: torch.Tensor, shape=(n,), optional
		Whether the example is from a peak (1) or a non-peak (0). If provided, the
		profile loss will only be calculated on the peak examples. The count loss
		will always be calculated on the entire set of examples. If not provided,
		the profile loss will also be calculated on the entire set of examples.
		Default is None.

	signal_groups: list of int or None, optional
		Group sizes for the channel dimension of ``y``. When given, each
		group's channels are normalized jointly (a single multinomial over
		the group's ``channels * length``) and the true counts are pooled
		per group: a stranded ``(+, -)`` pair contributes one profile-loss
		term and one count-target. ``sum(signal_groups)`` must equal
		``y.shape[1]``. When None, every channel is treated as its own
		group (legacy behavior). Default is None.


	Returns
	-------
	profile_loss: torch.Tensor, shape=(n_groups,) or (n_outputs,)
		The per-group multinomial log likelihood (one joint multinomial
		over the group's channels and length, mean across examples). Falls
		back to per-channel shape ``(n_outputs,)`` when ``signal_groups``
		is None.

	count_loss: torch.Tensor, shape=(n_count_outputs,)
		The per-group (or per-track) mean-squared error on log(count+1),
		averaged across examples.
	"""

	profile_terms, count_terms = _mixture_loss_terms(y, y_hat_logits,
		y_hat_logcounts, labels=labels, signal_groups=signal_groups)
	return _reduce_mixture_terms(profile_terms, count_terms)


def _mixture_loss_terms(y, y_hat_logits, y_hat_logcounts, labels=None,
		signal_groups=None):
	"""The per-example terms that `_mixture_loss` averages.

	Validation keeps these for each batch and averages them over the whole
	set with `_reduce_mixture_terms`, which gives the same values, bit for
	bit, as `_mixture_loss` over the whole set, without holding its logits.
	The arguments are those of `_mixture_loss`.


	Returns
	-------
	profile_terms: torch.Tensor, shape=(n, n_groups) or (n, n_outputs)
		The multinomial log likelihood of each example, per group, or per
		channel when ``signal_groups`` is None. Only the examples ``labels``
		marks as peaks are included when ``labels`` is given.

	count_terms: torch.Tensor, shape=(n, n_count_outputs)
		The squared error on log(count+1) of each example.
	"""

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
