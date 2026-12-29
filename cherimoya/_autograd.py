# _autograd.py
# Author: Jacob Schreiber <jmschreiber91@gmail.com>

"""
An error for second derivatives through functions whose backward runs kernels
that autograd does not track.
"""

import functools

import torch


class _NoSecondDerivative(torch.autograd.Function):
	"""Returns the first `n` tensors, as a function of all of them that raises
	an error when it is differentiated."""

	@staticmethod
	def forward(ctx, n, *tensors):
		return tuple(None if t is None else t.detach() for t in tensors[:n])

	@staticmethod
	def backward(ctx, *grads):
		raise RuntimeError("Cherimoya's GPU kernels do not support second "
			"derivatives. Move the model and its input to the CPU to compute "
			"them.")


def first_derivative_only(backward):
	"""Make second derivatives through an autograd Function raise an error.

	`torch.autograd.function.once_differentiable` returns gradients that are not
	connected to the inputs of the function, so `torch.autograd.grad` with those
	inputs leaves them out of a second derivative without an error. Here they
	stay connected to the saved tensors and to the incoming gradients.

	Parameters
	----------
	backward: function
		The backward of a `torch.autograd.Function`, returning a tuple.

	Returns
	-------
	wrapper: function
		The backward with the error added. It adds nothing unless the backward
		is run with `create_graph=True`.
	"""

	@functools.wraps(backward)
	def wrapper(ctx, *grads):
		# torch.compile raises an error of its own.
		if torch.compiler.is_compiling() or not torch.is_grad_enabled():
			return backward(ctx, *grads)

		with torch.no_grad():
			outputs = backward(ctx, *grads)

		return _NoSecondDerivative.apply(len(outputs), *outputs,
			*ctx.saved_tensors, *grads)

	return wrapper
