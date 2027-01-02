# cherimoya.py
# Author: Jacob Schreiber <jmschreiber91@gmail.com>

"""
An implementation of the Cherimoya deep learning model, a compact
architecture for predicting genomic modalities from sequence alone.
"""

import contextlib
import gc

import torch

from . import _cpu_inference
from ._utils import _has_hooks
from ._utils import _is_same_padded
from ._utils import _validate_signal_groups
from .cheri import CheriBlock
from .cheri import FusedDilatedConvNorm
from .cheri import HAS_TRITON
from .cheri import _renew_converted_weights
from .losses import _group_depths  # noqa: F401

if HAS_TRITON:
	from . import _block_kernels


torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision('high')


@contextlib.contextmanager
def _paused_gc():
	"""Hold off Python's garbage collector.

	It can free a compiled kernel, which CUDA refuses while a CUDA graph is
	being recorded, and the recording fails. `torch.compile` records inside
	some of the calls to a compiled forward and its backward."""

	enabled = gc.isenabled()
	gc.disable()
	try:
		yield
	finally:
		if enabled:
			gc.enable()


class EMA:
	"""Exponential moving average of a model's parameters.

	A shadow copy of every floating-point parameter is updated as ``shadow =
	decay * shadow + (1 - decay) * parameter`` after each training step. The
	shadow weights are used at evaluation time, where they tend to give more
	stable predictions than the live weights.

	Call :meth:`update` after every optimizer step, :meth:`apply_shadow` before
	an evaluation to swap the shadow weights in, and :meth:`restore` after it to
	put the training weights back.

	Parameters
	----------
	model: torch.nn.Module
		The model whose parameters will be tracked.

	decay: float, optional
		The decay factor. Larger values place less weight on each update.
		Default is 0.999.
	"""

	def __init__(self, model, decay=0.999):
		self.decay = decay
		self.shadow = {}
		self._backup = {}
		for name, p in model.named_parameters():
			if p.requires_grad and p.is_floating_point():
				self.shadow[name] = p.detach().clone()

	@torch.no_grad()
	def update(self, model):
		"""Update the shadow weights using the current model parameters."""

		pairs = [(self.shadow[name], p.detach()) for name, p
			in model.named_parameters() if name in self.shadow]
		if len(pairs) == 0:
			return

		shadows, params = zip(*pairs)
		torch._foreach_mul_(shadows, self.decay)
		torch._foreach_add_(shadows, params, alpha=1.0 - self.decay)

	@torch.no_grad()
	def apply_shadow(self, model):
		"""Swap the model's parameters with the shadow weights.

		The training weights are kept until :meth:`restore` puts them back.
		Calling this twice without a :meth:`restore` between is an error.
		"""

		assert not self._backup
		for name, p in model.named_parameters():
			if name in self.shadow:
				self._backup[name] = p.detach().clone()
				# Not `p.data.copy_`, which does not advance the version counter
				# that `CheriBlock` finds a stale cache of its weights by.
				p.copy_(self.shadow[name])

	@torch.no_grad()
	def restore(self, model):
		"""Put the original training weights back into the model."""

		for name, p in model.named_parameters():
			if name in self._backup:
				p.copy_(self._backup[name])
		self._backup = {}


class Cherimoya(torch.nn.Module):
	"""The Cherimoya sequence-to-function model.

	Parameters
	----------
	n_filters: int, optional
		The number of channels of the convolutional backbone. Default is 128.

	n_layers: int, optional
		The number of Cheri Blocks. Block ``i`` has dilation ``2**i``. Default
		is 9.

	signal_groups: list of int, optional
		The number of channels in each signal group, a set of channels of one
		modality that share an orientation. An unstranded track is a group of 1
		and a stranded ``(+, -)`` pair a group of 2. The model predicts one
		profile per channel and one count per group. Default is ``[1]``, a
		single unstranded track.

	n_control_tracks: int, optional
		The number of control tracks, summed across control groups. If 0, the
		model takes only the sequence. Default is 0.

	expansion: int, optional
		The factor by which the MLP in each Cheri Block expands the channel
		dimension. Default is 2.

	residual_scale: float, optional
		Fixed scalar applied to the MLP output of each Cheri Block before it is
		added to the block's input. Default is 0.15.

	name: str or None, optional
		The name that training gives the files it writes. If None, it is
		``"cherimoya.{n_filters}.{n_layers}"``. Default is None.

	trimming: int or None, optional
		The number of positions to trim from each side of the input to give the
		output profile. If None, it is ``46 + sum(2**i for i in
		range(n_layers))``. Default is None.

	verbose: bool, optional
		Unused, and accepted because the config in every checkpoint passes it.
		Printing the training log is an option of
		:func:`cherimoya.training.fit`. Default is True.

	compile: bool, optional
		Whether to wrap the forward in ``torch.compile``. A runtime
		setting, not saved in the checkpoint. Default is True.

	compile_mode: str, optional
		The ``mode`` passed to ``torch.compile``; ignored when `compile`
		is False. Default is ``'max-autotune'``.

	random_state: int or None, optional
		Seed for the weight initialization, which determines every starting
		weight regardless of the global random state. It is not saved in the
		checkpoint. If None, the global state is used. Default is None.
	"""

	def __init__(self, n_filters=128, n_layers=9, signal_groups=None,
		n_control_tracks=0, expansion=2, residual_scale=0.15, name=None,
		trimming=None, verbose=True, compile=True,
		compile_mode='max-autotune', random_state=None):
		super(Cherimoya, self).__init__()

		# One generator feeds every weight draw, including those in the blocks. It
		# is local so that a seed here does not reseed the caller's global random
		# state. Conv1d and Linear still advance that state with their own
		# initialization, which is overwritten below.
		generator = (None if random_state is None
			else torch.Generator().manual_seed(random_state))

		if signal_groups is None:
			signal_groups = [1]
		signal_groups = list(signal_groups)
		_validate_signal_groups(signal_groups)

		self.signal_groups = signal_groups
		self.n_outputs = sum(signal_groups)
		self.n_groups = len(signal_groups)

		self.n_filters = n_filters
		self.n_layers = n_layers
		self.n_control_tracks = n_control_tracks
		self.expansion = expansion
		self.residual_scale = residual_scale

		self.name = name or "cherimoya.{}.{}".format(n_filters, n_layers)
		self.trimming = trimming if trimming is not None else (
			46 + sum(2**i for i in range(n_layers)))

		self.iconv = torch.nn.Conv1d(4, n_filters, kernel_size=21, padding=10)
		self.igelu = torch.nn.GELU(approximate='tanh')

		self.blocks = torch.nn.ModuleList([
			CheriBlock(n_filters, 2**i, expansion=expansion,
				residual_scale=residual_scale, generator=generator)
			for i in range(self.n_layers)
		])

		self.fconv = torch.nn.Conv1d(n_filters+n_control_tracks,
			self.n_outputs, kernel_size=75, padding=37)

		n_count_control = 1 if n_control_tracks > 0 else 0
		self.linear = torch.nn.Linear(n_filters+n_count_control, self.n_groups)

		self.lw0 = torch.nn.Parameter(torch.ones(self.n_groups))
		self.lw1 = torch.nn.Parameter(torch.ones(self.n_groups))

		torch.nn.init.trunc_normal_(self.iconv.weight, std=0.02,
			generator=generator)
		torch.nn.init.trunc_normal_(self.fconv.weight, std=0.02,
			generator=generator)
		torch.nn.init.trunc_normal_(self.linear.weight, std=0.02,
			generator=generator)

		torch.nn.init.zeros_(self.iconv.bias)
		torch.nn.init.zeros_(self.fconv.bias)
		torch.nn.init.zeros_(self.linear.bias)

		# Refresh the blocks' caches of their weights once all are loaded, so that
		# a state dict can be loaded in evaluation mode.
		def _refresh_block_caches(module, _keys):
			for block in module.blocks:
				if not block.training:
					block.train(False)
		self.register_load_state_dict_post_hook(_refresh_block_caches)

		# Settings of the running process rather than the architecture, so they
		# are not in `_init_kwargs` or the checkpoint.
		self._compile      = bool(compile)
		self._compile_mode = compile_mode
		self._set_forward_fn()

	def _set_forward_fn(self):
		self._forward_fn = (
			torch.compile(self._forward_impl, mode=self._compile_mode)
			if self._compile else self._forward_impl
		)

	def __getstate__(self):
		# The compiled forward runs the weights of the model it was made from,
		# so `copy.deepcopy` leaves it out and the copy makes its own.
		state = super().__getstate__()
		state.pop('_forward_fn', None)
		return state

	def __setstate__(self, state):
		super().__setstate__(state)
		self._set_forward_fn()

	def _init_kwargs(self):
		"""Return the kwargs needed to reconstruct this model."""
		return {
			'n_filters': self.n_filters,
			'n_layers': self.n_layers,
			'signal_groups': list(self.signal_groups),
			'n_control_tracks': self.n_control_tracks,
			'expansion': self.expansion,
			'residual_scale': self.residual_scale,
			'name': self.name,
			'trimming': self.trimming,
			'verbose': False,
		}

	def save(self, path):
		"""Save the model to a file.

		The file holds the constructor arguments and the state dict, and can be
		loaded with ``weights_only=True``.

		Parameters
		----------
		path: str
			The destination file path.
		"""

		torch.save(self._checkpoint(), path)

	def _checkpoint(self):
		"""The object :meth:`save` writes, which training's checkpoints hold too."""

		return {
			'config': self._init_kwargs(),
			'state_dict': self.state_dict(),
		}

	@classmethod
	def load(cls, path, device='cpu', compile=True,
		compile_mode='max-autotune'):
		"""Load a model previously saved with :meth:`save`.

		Parameters
		----------
		path: str
			The checkpoint file path.

		device: str or torch.device, optional
			Device to map the parameters onto. Default is ``'cpu'``.

		compile: bool, optional
			Whether to wrap the forward in ``torch.compile``. False gives an
			eager forward, for debugging or tracing the model, or when a compiled
			one raises an error about overwritten CUDA graph outputs. Default is
			True.

		compile_mode: str, optional
			The ``mode`` passed to ``torch.compile``; ignored when `compile` is
			False. ``'max-autotune-no-cudagraphs'`` autotunes the same kernels
			without capturing CUDA graphs, and avoids that error too.
			``'reduce-overhead'`` compiles faster, without autotuning, for a
			smaller speedup. Default is ``'max-autotune'``.

		Returns
		-------
		model: Cherimoya
			The reconstructed model, placed on ``device``.
		"""

		payload = torch.load(path, map_location=device, weights_only=True)
		model = cls(**payload['config'], compile=compile,
			compile_mode=compile_mode)
		model.load_state_dict(payload['state_dict'])
		return model.to(device)

	def _apply(self, fn, recurse=True):
		"""What ``.to()``, ``.cuda()`` and the like call to convert a module."""

		super()._apply(fn, recurse)
		_renew_converted_weights(self)
		return self

	def forward(self, X, X_ctl=None):
		"""Predict the profile and the counts of a batch of sequences.

		Parameters
		----------
		X: torch.tensor, shape=(batch_size, 4, length)
			The one-hot encoded sequences.

		X_ctl: torch.tensor or None, shape=(batch_size, n_control_tracks, length)
			The control signal at each position, for a model with control tracks.
			Default is None.

		Returns
		-------
		y_profile: torch.tensor, shape=(batch_size, sum(signal_groups), out_length)
			The profile logits of each channel, trimmed to the output length.

		y_counts: torch.tensor, shape=(batch_size, len(signal_groups))
			The predicted log-count of each signal group.
		"""

		if X.shape[-1] <= 2 * self.trimming:
			raise ValueError("The model trims {} positions from each end, which "
				"leaves nothing of an input of {}. Give it longer sequences "
				"(`in_window` on the command line).".format(self.trimming,
					X.shape[-1]))

		if torch.compiler.is_compiling():
			return self._forward_fn(X, X_ctl)

		if self._can_use_cpu_path(X, X_ctl):
			return _cpu_inference.forward(self, X, X_ctl)

		# After an in-place edit of the weights, such as an EMA swap, a block's
		# cache of them is stale. It is rebuilt here because a block does not
		# check it under `torch.compile`.
		for block in self.modules():
			if (isinstance(block, CheriBlock) and not block.training
				and block._eval_cache_version != block._weight_versions()):
				block._refresh_eval_cache()

		with _paused_gc() if self._compile else contextlib.nullcontext():
			return self._forward_fn(X, X_ctl)

	def _can_use_cpu_path(self, X, X_ctl):
		"""Whether `_cpu_inference.forward` computes what the modules would: on
		the CPU in float32, without gradients, with the layers that `__init__`
		builds, no hooks on them and no `forward` set on one. It writes in place,
		which tracing, `torch.func` and forward-mode derivatives do not allow."""

		if X.device.type != 'cpu' or torch.is_grad_enabled():
			return False

		is_gelu = lambda m: type(m) is torch.nn.GELU and m.approximate == 'tanh'
		is_linear = lambda m: type(m) is torch.nn.Linear and m.bias is None
		hooks = torch.nn.modules.module
		layers = [m for m in self.modules() if m is not self]

		return (type(self)._forward_impl is Cherimoya._forward_impl
			and not torch.is_autocast_enabled('cpu')
			and not torch.jit.is_tracing()
			and not torch._C._are_functorch_transforms_active()
			and torch.autograd.forward_ad._current_level < 0
			and X.ndim == 3 and len(X) > 0 and self.trimming >= 0
			and (X_ctl is None or (len(X_ctl) == len(X)
				and X_ctl.shape[2:] == X.shape[2:]))
			and _is_same_padded(self.iconv) and _is_same_padded(self.fconv)
			and is_gelu(self.igelu)
			and all(type(block) is CheriBlock
				and type(block.conv) is FusedDilatedConvNorm
				and is_linear(block.linear1) and is_linear(block.linear2)
				and is_gelu(block.activation)
				and isinstance(block.residual_scale, (int, float))
				for block in self.blocks)
			and all(x.dtype == torch.float32 and x.device.type == 'cpu'
				for x in (X, *self.parameters()))
			and not any('forward' in vars(m) for m in layers)
			and not _has_hooks(layers)
			and not hooks._global_forward_hooks
			and not hooks._global_forward_pre_hooks)

	def _can_use_products(self, X, X_ctl):
		"""Whether the stem and the profile head run as matrix products.

		The stem, its GELU, the head and the last block are then not called as
		modules, so none of them can have a hook. Control tracks of another length
		than the sequence are left to the modules, which raise an error."""

		return (HAS_TRITON
			and (self.training or not torch.is_grad_enabled())
			and _is_same_padded(self.iconv)
			and _is_same_padded(self.fconv)
			and type(self.igelu) is torch.nn.GELU
			and self.igelu.approximate == 'tanh'
			and not _has_hooks([self.iconv, self.igelu, self.fconv,
				*list(self.blocks)[-1:]])
			and self.trimming >= 0
			and (torch.is_autocast_enabled('cuda')
				or X.dtype == self.iconv.weight.dtype)
			and (X_ctl is None or (not X_ctl.requires_grad
				and X_ctl.shape[2] == X.shape[2]))
			and _block_kernels.supports_ends(X, self.fconv.weight))

	def _forward_products(self, X, X_ctl, start, end):
		"""`_forward_impl` on (N, L, C) tensors throughout, with the stem and the
		profile head as matrix products. The head and the last block only compute
		the positions that the outputs read."""

		if torch.is_autocast_enabled('cuda'):
			X = X.to(torch.get_autocast_dtype('cuda'))

		inference = not torch.is_grad_enabled()
		head = _block_kernels.head if inference else _block_kernels.HeadFunc.apply

		L, reach = X.shape[2], self.fconv.weight.shape[2] // 2
		if inference:
			X = _block_kernels.stem(X, self.iconv.weight, self.iconv.bias)
		else:
			X = self.igelu(_block_kernels.StemFunc.apply(X, self.iconv.weight,
				self.iconv.bias))

		# Position `offset` of the sequence is the first one X holds.
		offset = 0
		for i in range(self.n_layers):
			block = self.blocks[i]
			if i == self.n_layers - 1 and type(block) is CheriBlock:
				first, last = max(start - reach, 0), min(end + reach, L)
				if block._can_use_inference_path(X):
					X = block._forward_inference(X, first, last)
					offset = first
					break
				if block._can_use_training_path(X):
					X = block._forward_training(X, first, last)
					break
			X = block(X)

		X_w_ctl = X
		if X_ctl is not None:
			X_ctl_ = X_ctl[:, :, offset:offset + X.shape[1]].transpose(1, 2)
			X_w_ctl = torch.cat([X, X_ctl_.to(X.dtype)], dim=2)
		y_profile = head(X_w_ctl, self.fconv.weight, self.fconv.bias,
			start - offset, end - offset)

		X = X[:, start - offset:end - offset]
		if inference:
			X = _block_kernels.mean_positions(X)
		else:
			X = torch.mean(X, dim=1, dtype=torch.float32)
		if X_ctl is not None:
			X_ctl = torch.sum(X_ctl[:, :, start:end].float(), dim=(1, 2))
			X = torch.cat([X, torch.log(X_ctl.unsqueeze(-1) + 1)], dim=-1)

		return y_profile, self.linear(X)

	def _forward_impl(self, X, X_ctl=None):
		"""The forward pass that `forward` runs, compiled or not."""

		start, end = self.trimming, X.shape[2] - self.trimming

		if self._can_use_products(X, X_ctl):
			return self._forward_products(X, X_ctl, start, end)

		X = self.igelu(self.iconv(X))
		X = X.transpose(1, 2).contiguous()
		for i in range(self.n_layers):
			X = self.blocks[i](X)

		X = X.transpose(1, 2).contiguous()
		if X_ctl is None:
			X_w_ctl = X
		else:
			X_w_ctl = torch.cat([X, X_ctl], dim=1)

		# When training on a GPU, the head gets only the positions the kept
		# outputs read. That needs a same-padded head, whose padding reaches just
		# the outputs that are dropped or the ends of the sequence. A shorter
		# input can change the last bits, so evaluation mode and passes without
		# gradients use the whole one.
		first, last = 0, X.shape[2]
		if (self.training and torch.is_grad_enabled() and X.is_cuda
			and _is_same_padded(self.fconv)):
			reach = self.fconv.kernel_size[0] // 2
			first, last = max(start - reach, 0), min(end + reach, last)
		y_profile = self.fconv(X_w_ctl[:, :, first:last])[:, :,
			start - first:end - first]

		X = torch.mean(X[:, :, start:end].float(), dim=2)
		if X_ctl is not None:
			X_ctl = torch.sum(X_ctl[:, :, start:end].float(), dim=(1, 2))
			X_ctl = X_ctl.unsqueeze(-1)
			# Not an nn.Module for DeepLIFT to hook: attribution holds the
			# control tracks fixed between a sequence and its references, so the
			# difference across this operation is zero.
			X = torch.cat([X, torch.log(X_ctl+1)], dim=-1)

		y_counts = self.linear(X)
		return y_profile, y_counts
