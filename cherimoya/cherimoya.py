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
from .cheri import CheriBlock
from .cheri import FusedDilatedConvNorm
from .cheri import HAS_TRITON
from .cheri import _has_hooks
from .cheri import _renew_converted_weights
from .io import _validate_signal_groups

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


def _is_same_padded(module):
	"""Whether a module is a plain convolution that keeps the length."""

	return (type(module) is torch.nn.Conv1d
		and module.kernel_size[0] % 2 == 1
		and module.padding == (module.kernel_size[0] // 2,)
		and module.stride == (1,) and module.dilation == (1,)
		and module.groups == 1 and module.padding_mode == 'zeros'
		and module.bias is not None)


class EMA:
	"""Exponential moving average of a model's parameters.

	Maintains a shadow copy of every floating-point parameter that is
	updated as ``shadow = decay * shadow + (1 - decay) * parameter`` after
	each training step. The shadow weights are typically used at
	evaluation time, where they tend to produce smoother and more stable
	predictions than the raw running weights.

	Typical usage during training:

	1. Create an EMA wrapper after the model is constructed.
	2. Call :meth:`update` after every optimizer step.
	3. Call :meth:`apply_shadow` before evaluation to swap the shadow
	   weights into the model.
	4. Call :meth:`restore` after evaluation to put the training weights
	   back.

	Parameters
	----------
	model: torch.nn.Module
		The model whose parameters will be tracked.

	decay: float, optional
		The decay factor of the moving average. Larger values place more
		weight on the running shadow and less on each new update. Default
		is 0.999.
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

		The original weights are kept in an internal backup so they can
		be restored after evaluation. Calling this method twice in a row
		without an intervening :meth:`restore` is an error.
		"""

		assert not self._backup
		for name, p in model.named_parameters():
			if name in self.shadow:
				self._backup[name] = p.detach().clone()
				# Not `p.data.copy_`: a `.data` write is the one that
				# does not advance the version counter, which is how
				# `CheriBlock` spots a stale eval cache.
				p.copy_(self.shadow[name])

	@torch.no_grad()
	def restore(self, model):
		"""Put the original training weights back into the model."""

		for name, p in model.named_parameters():
			if name in self._backup:
				p.copy_(self._backup[name])
		self._backup = {}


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


class Cherimoya(torch.nn.Module):
	"""The Cherimoya sequence-to-function model.

	Parameters
	----------
	n_filters: int, optional
		Width of the convolutional backbone (the channel dimension).
		Default is 128.

	n_layers: int, optional
		Number of stacked Cheri Blocks. Block ``i`` uses dilation
		``2**i``. Default is 9.

	signal_groups: list of int, optional
		The number of channels in each signal group. A signal group is
		one biological modality whose channels share an orientation: a
		single-channel (unstranded) track is a group of size 1, a
		stranded ``(+, -)`` pair is a group of size 2. The profile head
		emits one channel per signal channel (total
		``sum(signal_groups)`` outputs); the count head emits one
		prediction per *group* (total ``len(signal_groups)``). Default
		is ``[1]`` — a single unstranded track.

	n_control_tracks: int, optional
		Number of control input tracks (the total channel count
		summed across all control groups, if any). If 0, the model
		takes only the one-hot sequence as input. Default is 0.

	expansion: int, optional
		Channel-expansion factor for the MLP inside each Cheri Block. The
		inner projection maps ``n_filters -> expansion * n_filters`` and
		then back. Default is 2.

	residual_scale: float, optional
		Fixed scalar applied to the MLP output of each Cheri Block before
		it is added back to the residual stream. Default is 0.15.

	name: str or None, optional
		Display name used when saving model files. Defaults to
		``"cherimoya.{n_filters}.{n_layers}"``.

	trimming: int or None, optional
		Number of base pairs to trim from each side of the input when
		producing the output profile. If None, defaults to
		``46 + sum(2**i for i in range(n_layers))``.

	verbose: bool, optional
		Unused. It was the switch for the training log's stdout output,
		which moved to :func:`cherimoya.training.fit`, and is kept because
		every saved checkpoint's config passes it. Default is True.

	compile: bool, optional
		Whether to wrap the forward in ``torch.compile``. A runtime
		setting, not saved in the checkpoint. Default is True.

	compile_mode: str, optional
		The ``mode`` passed to ``torch.compile``; ignored when `compile`
		is False. Default is ``'max-autotune'``.

	random_state: int or None, optional
		Seed for the weight initialization. Every parameter in the model
		is either overwritten by one of the ``trunc_normal_`` calls
		below, zeroed, or set to one, so a given seed fully determines
		the starting weights regardless of the global RNG state. The
		seed is *not* stored in the checkpoint: it describes how a model
		was initialized, not its architecture, and a loaded model takes
		its weights from the state dict rather than from init. If None,
		the global RNG is used and the initialization is not
		reproducible. Default is None.
	"""

	def __init__(self, n_filters=128, n_layers=9, signal_groups=None,
		n_control_tracks=0, expansion=2, residual_scale=0.15, name=None,
		trimming=None, verbose=True, compile=True,
		compile_mode='max-autotune', random_state=None):
		super(Cherimoya, self).__init__()

		# One generator feeds every weight draw in the model, including
		# those inside the blocks. A local generator rather than
		# `torch.manual_seed` so that asking for a reproducible model
		# does not reseed the caller's global RNG stream. Construction
		# still advances that stream -- Conv1d/Linear run their own
		# default init first -- but every value it produces is then
		# overwritten below.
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

		# After load_state_dict completes (and the full recursion has
		# updated every nested CheriBlock's Linear weights), refresh
		# each block's eval-time bf16 weight cache if we're in eval
		# mode. This makes `model.eval(); model.load_state_dict(...)`
		# work as expected for the inference megakernel path.
		def _refresh_block_caches(module, _keys):
			for block in module.blocks:
				if not block.training:
					block.train(False)
		self.register_load_state_dict_post_hook(_refresh_block_caches)

		# Compile is opt-out via the `compile` kwarg, and the compile mode
		# is configurable via `compile_mode` (passed through to
		# `torch.compile(mode=...)`). Both are runtime knobs, not
		# architecture, so neither goes through `_init_kwargs` and they
		# are not persisted in checkpoints. `forward` (defined below) is
		# a thin trampoline that calls `self._forward_fn`, so the choice
		# picked here also governs subclasses that do
		# `super().forward(...)`.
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

		The checkpoint stores the constructor arguments needed to rebuild
		the model along with its parameter state dict. This format can be
		loaded with ``weights_only=True`` and is robust to changes in
		source layout.

		Parameters
		----------
		path: str
			The destination file path.
		"""

		torch.save(self._checkpoint(), path)

	def _checkpoint(self):
		"""The object :meth:`save` writes: the config and the state dict.

		Training writes its checkpoints from this too, so that every file
		holds the same thing however it was produced.
		"""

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
			Whether the loaded model should wrap its forward in
			``torch.compile``. Default is ``True`` (matches pre-2026-05
			behavior). Pass ``False`` to get an eager forward — useful
			for scripts that hit the cudagraph cache-overwrite error or
			that need to debug / trace the model.

		compile_mode: str, optional
			The ``mode`` passed through to ``torch.compile`` when
			``compile=True``. Default is ``'max-autotune'``. Common
			alternatives:

			- ``'max-autotune-no-cudagraphs'`` — same kernel autotuning,
			  but disables CUDA graph capture. The safe choice if you
			  hit a cudagraph error but still want autotuned kernels.
			- ``'reduce-overhead'`` — lighter compile, smaller speedup,
			  no autotune sweep.

			Ignored when ``compile=False``.

		Returns
		-------
		model: Cherimoya
			The reconstructed model, placed on ``device``.
		"""

		payload = torch.load(path, map_location=device, weights_only=True)
		# The compile / compile_mode kwargs are runtime knobs that
		# `_init_kwargs` intentionally excludes from the saved config,
		# so they're always supplied here rather than read from the
		# checkpoint.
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
		"""A forward pass of the model.

		Dispatches to ``self._forward_fn`` (which is either the compiled or
		eager forward, set in ``__init__`` according to the ``compile``
		kwarg). Kept as a class-level method so that subclasses overriding
		``forward`` can still call ``super().forward(...)``.

		On the CPU without gradients, `_cpu_inference.forward` runs instead
		where `_can_use_cpu_path` allows it, compiled model or not.

		Before dispatching, any ``CheriBlock`` in the model, including one
		inside another module, whose eval-time weight cache is older than
		its weights (e.g. after an EMA swap in eval mode) has the cache
		rebuilt. The check runs here, outside the compiled region, because
		``CheriBlock`` skips it under ``torch.compile``.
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

		for block in self.modules():
			if (isinstance(block, CheriBlock) and not block.training
				and block._eval_cache_version != block._weight_versions()):
				block.train(False)

		with _paused_gc() if self._compile else contextlib.nullcontext():
			return self._forward_fn(X, X_ctl)

	def _can_use_cpu_path(self, X, X_ctl):
		"""Return True iff `_cpu_inference.forward` computes what the modules
		would: on the CPU in float32, without gradients, with the layers that
		`__init__` builds, no hooks on them and no `forward` set on one. It
		writes in place, which tracing, `torch.func` and forward-mode
		derivatives do not allow."""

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
		"""Return True iff the stem and the profile head run as products.

		This is for training mode, and for passes without gradients. The stem,
		its GELU, the head and the last block are not called as modules, so
		none of them can have a hook. Control tracks of another length than
		the sequence are left to the modules, which raise an error.
		`_block_kernels.supports_ends` decides the rest from the input and the
		size of the head."""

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
		"""`_forward_impl` on (N, L, C) tensors throughout.

		The stem and the profile head are matrix products, and the head is
		only computed over [start, end). The last block only computes the
		rows of its output that the two outputs read."""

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
		"""A forward pass of the model.

		This method takes in a nucleotide sequence X and, for a model
		with control tracks, the per-position control signal X_ctl, and
		makes predictions for the profile and for the counts. The model
		derives what it needs from X_ctl itself.

		Parameters
		----------
		X: torch.tensor, shape=(batch_size, 4, length)
			The one-hot encoded batch of sequences.

		X_ctl: torch.tensor or None, shape=(batch_size, n_control_tracks, length)
			A value representing the signal of the control at each position in
			the sequence. If no controls, pass in None. Default is None.

		Returns
		-------
		y_profile: torch.tensor, shape=(batch_size, sum(signal_groups), out_length)
			Per-channel profile logits trimmed to the output length —
			one channel per signal channel across all groups.

		y_counts: torch.tensor, shape=(batch_size, len(signal_groups))
			Per-group log-count predictions — one prediction per signal
			group, so a stranded ``(+, -)`` pair contributes a single
			shared count.
		"""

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

		# When training on a GPU, only the positions the kept outputs read.
		# The padding of a same-padded head reaches just the outputs that are
		# dropped, or the ends of the sequence; any other head gets the whole
		# sequence. A shorter input can change the last bits, so evaluation
		# mode and passes without gradients use the whole one too.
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
			# Called inline rather than through an nn.Module. A module here
			# would give DeepLIFT a node to hook, but it would have nothing
			# to do: this input depends only on the control tracks, which
			# attribution holds fixed between a sequence and its references,
			# so the difference across the node is exactly zero and the
			# rescale rule has no multiplier to correct.
			X = torch.cat([X, torch.log(X_ctl+1)], dim=-1)

		y_counts = self.linear(X)
		return y_profile, y_counts
