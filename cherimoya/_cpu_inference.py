# _cpu_inference.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""
Predictions on the CPU without gradients.

The model runs on a few sequences at a time, and every block writes to the
same two buffers and adds to the activations in place. Run a whole batch at a
time, the blocks spend most of their time getting memory for new tensors from
the operating system. This is private: `Cherimoya.forward` uses it where
`Cherimoya._can_use_cpu_path` allows.
"""

import torch

from .cheri import CONV_NORM_EPS


CHUNK_ELEMENTS = 2**22
"""The most activations of one layer, sequences times positions times filters,
computed at a time, rounded up to one sequence."""


def _block(block, x, y, h):
	"""Add a block's output to its input x, (N, L, C). y, of the same shape, and
	h, (N * L, H), are overwritten."""

	d, w, C = block.conv.dilation, block.conv.conv_weight, x.shape[2]

	torch.mul(x, w[1], out=y)
	if d < x.shape[1]:
		y[:, d:].addcmul_(x[:, :-d], w[0])
		y[:, :-d].addcmul_(x[:, d:], w[2])

	flat = y.view(len(y), -1)
	var, mean = torch.var_mean(flat, dim=1, keepdim=True, unbiased=False)
	flat.sub_(mean).mul_((var + CONV_NORM_EPS).rsqrt_())

	torch.mm(y.view(-1, C), block.linear1.weight.t(), out=h)
	torch.ops.aten.gelu_(h, approximate='tanh')
	x.view(-1, C).addmm_(h, block.linear2.weight.t(),
		alpha=block.residual_scale)


def forward(model, X, X_ctl):
	"""The profile logits and log-counts that `model(X, X_ctl)` returns."""

	(N, _, L), C = X.shape, model.n_filters
	size = max(1, CHUNK_ELEMENTS // (L * C))
	start, end = model.trimming, L - model.trimming

	# The positions that the kept outputs of the profile head read.
	reach = model.fconv.kernel_size[0] // 2
	first, last = max(start - reach, 0), min(end + reach, L)

	profiles, logcounts, y = [], [], None
	for i in range(0, N, size):
		x = model.igelu(model.iconv(X[i:i + size]))
		x = x.transpose(1, 2).contiguous()
		if y is None or y.shape != x.shape:
			y = torch.empty_like(x)
			h = x.new_empty(len(x) * L, 1)
		for j in range(model.n_layers):
			block = model.blocks[j]
			H = len(block.linear1.weight)
			if h.shape[1] != H:
				h = x.new_empty(len(x) * L, H)
			_block(block, x, y, h)

		pooled = x[:, start:end].mean(dim=1)
		x = x[:, first:last].transpose(1, 2)
		if X_ctl is not None:
			ctl = X_ctl[i:i + size]
			total = ctl[:, :, start:end].float().sum(dim=(1, 2))
			pooled = torch.cat([pooled, torch.log(total[:, None] + 1)], dim=1)
			x = torch.cat([x, ctl[:, :, first:last]], dim=1)

		profiles.append(model.fconv(x)[:, :, start - first:end - first])
		logcounts.append(model.linear(pooled))

	return torch.cat(profiles), torch.cat(logcounts)
