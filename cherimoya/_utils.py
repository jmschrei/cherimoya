# _utils.py
# Author: Jacob Schreiber <jmschreiber91@gmail.com>

"""
Small helpers that several modules share. This module imports only PyTorch.
"""

import torch


# The signed dtype as wide as each unsigned one that PyTorch supports only in
# part. PyTorch 2.9 cannot index or flip a tensor of these on the CPU.
_SIGNED = {
	torch.uint16: torch.int16,
	torch.uint32: torch.int32,
	torch.uint64: torch.int64,
}


def _validate_signal_groups(groups, label='signal_groups'):
	"""Validate a signal-group spec used by the model, loss, and data path.

	Every entry must be a positive integer (size 0 is meaningless — a
	group with no channels can't be permuted, summed, or matched
	against a count head) and the list itself must be non-empty (an
	empty list means "zero output channels", which would produce a
	degenerate model). Raises a ``ValueError`` with a clear message
	naming the bad value so the user can fix the JSON or kwarg.


	Parameters
	----------
	groups : sequence
		The candidate ``signal_groups`` / ``control_groups`` value to
		validate.

	label : str, optional
		The kwarg or field name to mention in the error message — lets
		the same helper produce useful errors from different call sites
		(``signal_groups``, ``control_groups``, etc.). Default is
		``'signal_groups'``.
	"""

	if not isinstance(groups, (list, tuple)):
		raise ValueError(
			"{} must be a list of positive ints; got {!r}"
			.format(label, groups))
	if len(groups) == 0:
		raise ValueError(
			"{} must be non-empty; got an empty list".format(label))
	for g in groups:
		if (not isinstance(g, int)) or isinstance(g, bool) or g < 1:
			raise ValueError(
				"{} entries must be positive ints; got {!r} in {!r}"
				.format(label, g, list(groups)))


def _signed_view(x):
	"""`x` with the bits of an unsigned dtype read as the signed dtype as wide.

	Moving values around does not depend on what their bits mean, so index or
	flip this and call `.view` with the original dtype on the result. A tensor
	of any other dtype is returned as it is.
	"""

	return x.view(_SIGNED[x.dtype]) if x.dtype in _SIGNED else x


def _to_float(x):
	"""`x` as float32, or as it is when already float32 or float64.

	Signals and controls can be held in a narrower dtype, in which arithmetic
	overflows, so each batch or slice of them is converted where it is used.
	"""

	return x if x.dtype in (torch.float32, torch.float64) else x.float()


def _sum_counts(y, dim, chunk_bytes=2**26):
	"""`y.sum(dim=dim)`, taken in float32 for a `y` in a narrower dtype.

	A float16 sum overflows past 65,504, and PyTorch sums an integer tensor by
	first copying all of it to int64, four times the memory of uint16. A `y`
	that is not float32 or float64 is instead converted and summed a slice of
	rows at a time.


	Parameters
	----------
	y: torch.Tensor, shape=(n, ...)
		The counts to sum.

	dim: int or tuple of int
		The dimensions to sum over, which must not include the first.

	chunk_bytes: int, optional
		The most bytes of float32 values held at a time, rounded up to one
		row. Default is 2**26 (64 MiB).


	Returns
	-------
	counts: torch.Tensor
		The sums, in float32, or in float64 when `y` is.
	"""

	if y.dtype in (torch.float32, torch.float64) or len(y) == 0:
		return _to_float(y).sum(dim=dim)

	step = max(1, chunk_bytes // max(1, y[0].numel() * 4))
	return torch.cat([y[start:start+step].float().sum(dim=dim)
		for start in range(0, len(y), step)])


def _is_same_padded(module):
	"""Whether a module is a plain convolution that keeps the length."""

	return (type(module) is torch.nn.Conv1d
		and module.kernel_size[0] % 2 == 1
		and module.padding == (module.kernel_size[0] // 2,)
		and module.stride == (1,) and module.dilation == (1,)
		and module.groups == 1 and module.padding_mode == 'zeros'
		and module.bias is not None)


def _has_hooks(modules):
	"""Whether any of the modules has a forward or backward hook."""

	return any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks
		or m._backward_pre_hooks for m in modules)
