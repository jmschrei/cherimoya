# _fast_path.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""
What the analysis functions share to choose between their fast path and the
default one, which is tangermeme's, or the exact one in `variant_effect`.
"""

import contextlib
import threading
import time
import warnings

import numpy
import torch

from tangermeme.ersatz import dinucleotide_shuffle
from tangermeme.utils import validate_input

from ._utils import _has_hooks
from .cherimoya import Cherimoya


_CHECK_PEARSON_MIN = 0.9999
_CHECK_REL_L2_MAX = 1e-2
"""The fast path's attributions of a sequence agree with the default path's
when their Pearson correlation is at least `_CHECK_PEARSON_MIN` and their
relative L2 distance at most `_CHECK_REL_L2_MAX`."""


_tf32_lock = threading.Lock()
_tf32_users = 0
_tf32_before = None


@contextlib.contextmanager
def _without_tf32():
	"""Run float32 products and convolutions without TF32.

	The flags are the process's, so with several threads in here the first one
	in saves them and the last one out restores them."""

	global _tf32_users, _tf32_before

	matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
	with _tf32_lock:
		if _tf32_users == 0:
			_tf32_before = matmul.allow_tf32, cudnn.allow_tf32
			matmul.allow_tf32 = cudnn.allow_tf32 = False
		_tf32_users += 1
	try:
		yield
	finally:
		with _tf32_lock:
			_tf32_users -= 1
			if _tf32_users == 0:
				matmul.allow_tf32, cudnn.allow_tf32 = _tf32_before


def _can_use_fast_path(model, device):
	"""Whether a fast path may stand in for calls to the model. It computes in
	float32, whatever the caller's autocast, and calls no module, so a hook
	would not run."""

	return (isinstance(model, Cherimoya)
		and all(p.dtype == torch.float32 for p in model.parameters())
		and not _has_hooks(model.modules())
		and not torch.is_autocast_enabled(torch.device(device).type))


def _agreement(ours, stock):
	"""The lowest Pearson correlation and the highest relative L2 distance,
	||ours - stock|| / ||stock||, between the attributions of each sequence
	(n, 4, length), in float64. A NaN in either gives NaN."""

	a, b = ours.double().flatten(1), stock.double().flatten(1)
	rel = (a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1e-30)
	ac = a - a.mean(dim=1, keepdim=True)
	bc = b - b.mean(dim=1, keepdim=True)
	r = (ac * bc).sum(dim=1) / (ac.norm(dim=1) * bc.norm(dim=1)).clamp_min(
		1e-300)
	return float(r.min()), float(rel.max())


def _disagreement(ours, stock):
	"""Why the attributions of the first sequences are too far from the default
	path's, or None if they are not."""

	pearson, rel_l2 = _agreement(ours, stock)
	if pearson >= _CHECK_PEARSON_MIN and rel_l2 <= _CHECK_REL_L2_MAX:
		return None

	return ("its attributions of the first {} sequences had a Pearson "
		"correlation as low as {:.6f} and a relative L2 distance as high as "
		"{:.3g} with the default path's".format(len(stock), pearson, rel_l2))


def _times_input(attributions, X):
	"""The product of new attributions and X, in place where its dtype allows,
	so that the largest tensor of a job is not held twice."""

	if torch.result_type(attributions, X) == attributions.dtype:
		return attributions.mul_(X)
	return attributions * X


def raised(exc):
	"""How a warning says that a path raised an error."""

	return "raised {}: {}".format(type(exc).__name__,
		str(exc).strip().split("\n")[0])


def takes_references(references):
	"""Whether the engines of the attribution functions take the references."""

	return (references is dinucleotide_shuffle
		or isinstance(references, torch.Tensor))


def attribute_checked(name, X, references, random_state, n_check, min_seconds,
	default, fast):
	"""Attribute X with the fast path where it is worth it and agrees with the
	default path on the first sequences, and with the default path otherwise.


	Parameters
	----------
	name: str
		The public function, for the warning. It is the caller of this one.

	X: torch.Tensor, shape=(n, 4, length)
		More than `n_check` sequences.

	references: torch.Tensor or callable
		The references, as `takes_references` accepts them.

	random_state: int or None
		The seed of the references. None draws one, because the two paths draw
		the same references only with a seed.

	n_check: int
		How many sequences the default path attributes first: half to pay its
		first-call costs, half to time it, and all to check the fast path.

	min_seconds: float
		The fast path is tried when the default path would take at least this
		long.

	default: callable
		Given sequences, their references and a seed, the default path's
		attributions.

	fast: callable
		Given the references or None, a seed, and `accept`, the fast path's
		attributions of X. It stops when `accept`, given its attributions of
		the first sequences, returns False.
	"""

	given = isinstance(references, torch.Tensor)

	# The default path checks only the sequences it is given, so the whole
	# input is checked here, before either path runs, as tangermeme checks
	# it: an unknown character in a sequence the check does not attribute
	# raises the same error with fast=True as with fast=False.
	validate_input(X, "X", shape=(-1, -1, -1), ohe=True)
	if given:
		validate_input(references, "references", shape=(X.shape[0], -1,
			X.shape[1], X.shape[2]), ohe=True, allow_N=True, ohe_dim=-2)

	if random_state is None:
		random_state = int(numpy.random.randint(0, 9_999_999))

	def default_part(a, b=None):
		return default(X[a:b], references[a:b] if given else references,
			random_state)

	half = n_check // 2
	checked = [default_part(0, half)]
	began = time.perf_counter()
	checked.append(default_part(half, n_check))
	seconds = time.perf_counter() - began
	checked = torch.cat(checked)

	if seconds * (len(X) - half) / (n_check - half) >= min_seconds:
		try:
			attributions = fast(references if given else None, random_state,
				lambda attr: _disagreement(attr, checked) is None)
			reason = _disagreement(attributions[:n_check], checked)
			if reason is None:
				return attributions
		except Exception as exc:
			reason = "it " + raised(exc)

		warnings.warn("{} is using the default path because the fast path {}. "
			"Pass fast=False to skip the fast path.".format(name, reason),
			RuntimeWarning, stacklevel=3)

	return torch.cat([checked, default_part(n_check)])
