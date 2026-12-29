# _muon.py
# Author: Jacob Schreiber <jmschreiber91@gmail.com>

"""
Muon for a model whose projection matrices come in few shapes. The matrices of
one shape are orthogonalized together, as one batched matrix product where
`torch.optim.Muon` launches one per matrix.
"""

import math

import torch

from torch.optim import Muon


def _orthogonalize(X, coefficients, n_steps, eps):
	"""The Newton-Schulz iteration of `torch.optim.Muon` on a batch.

	Parameters
	----------
	X: torch.Tensor, shape=(B, M, N)
		The matrices to orthogonalize, with M <= N.

	coefficients: tuple of three floats
		The coefficients of the iteration's polynomial.

	n_steps: int
		The number of iterations.

	eps: float
		The smallest norm a matrix is divided by.

	Returns
	-------
	X: torch.Tensor, shape=(B, M, N)
		The orthogonalized matrices, in bfloat16.
	"""

	a, b, c = coefficients
	X = X.to(torch.bfloat16)
	X = X / torch.linalg.vector_norm(X, dim=(1, 2), keepdim=True).clamp(min=eps)

	for _ in range(n_steps):
		gram = torch.bmm(X, X.mT)
		update = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
		X = torch.baddbmm(X, update, X, beta=a)

	return X


class _BatchedMuon(Muon):
	"""`torch.optim.Muon` with its default learning rate adjustment, batched.

	The hyperparameters and the state are those of `torch.optim.Muon`, so
	either can load the other's state dict. Parameters on a CPU are stepped by
	`torch.optim.Muon` itself. On a GPU the operations are the same, but a
	batched matrix product is not guaranteed to round as a single one does.
	"""

	@torch.no_grad()
	def step(self, closure=None):
		"""Performs a single optimization step."""

		params = [p for group in self.param_groups for p in group['params']]
		if not all(p.is_cuda for p in params):
			return super().step(closure)

		loss = None
		if closure is not None:
			with torch.enable_grad():
				loss = closure()

		for group in self.param_groups:
			params = [p for p in group['params'] if p.grad is not None]
			if len(params) > 0:
				self._step_group(group, params)

		return loss

	def _step_group(self, group, params):
		lr, momentum = float(group['lr']), group['momentum']
		grads = [p.grad for p in params]

		buffers = []
		for p in params:
			state = self.state[p]
			if 'momentum_buffer' not in state:
				state['momentum_buffer'] = torch.zeros_like(p,
					memory_format=torch.preserve_format)
			buffers.append(state['momentum_buffer'])

		torch._foreach_lerp_(buffers, grads, 1 - momentum)
		updates = buffers
		if group['nesterov']:
			updates = torch._foreach_lerp(grads, buffers, momentum)

		torch._foreach_mul_(params, 1 - lr * group['weight_decay'])

		# A tall matrix is orthogonalized as its transpose, so it shares a batch
		# with wide ones of the transposed shape.
		batches = {}
		for p, update in zip(params, updates):
			tall = p.shape[0] > p.shape[1]
			update = update.mT if tall else update
			batches.setdefault(update.shape, []).append((p, update, tall))

		for batch in batches.values():
			X = _orthogonalize(torch.stack([update for _, update, _ in batch]),
				group['ns_coefficients'], group['ns_steps'], group['eps'])

			for is_tall in (True, False):
				idxs = [i for i, (_, _, tall) in enumerate(batch)
					if tall == is_tall]
				if len(idxs) == 0:
					continue

				targets = [batch[i][0] for i in idxs]
				steps = [X[i].mT if is_tall else X[i] for i in idxs]
				steps = [step.to(p.dtype) for step, p in zip(steps, targets)]

				n_rows, n_columns = targets[0].shape
				scale = math.sqrt(max(1, n_rows / n_columns))
				torch._foreach_add_(targets, steps, alpha=-lr * scale)
