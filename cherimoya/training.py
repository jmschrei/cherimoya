# training.py
# Author: Jacob Schreiber <jmschreiber91@gmail.com>

"""
Training a Cherimoya model with PyTorch Lightning.

:class:`CherimoyaModule` holds one training step, the validation pass and
the checkpointing hooks, and :func:`fit` builds the `Trainer` around it.
On one device the step does what the pre-Lightning ``Cherimoya.fit`` loop
did, in the same order; on several devices the global batch is split
across them by :class:`~cherimoya.io.ShardedEpochSampler` and DDP averages
the gradients, so every step sees the examples one device would have.
"""

import copy
import logging
import math
import os
import sys
import time
import warnings

import numpy
import torch

import lightning
from lightning.fabric.utilities.data import sized_len
from lightning.pytorch.callbacks import EarlyStopping
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.plugins.io import TorchCheckpointIO
from sklearn.metrics import average_precision_score
from sklearn.metrics import roc_auc_score

from bpnetlite.logging import Logger
from torch.optim import Muon
from torch.optim.lr_scheduler import ConstantLR
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.optim.lr_scheduler import LinearLR
from torch.optim.lr_scheduler import SequentialLR

from .cherimoya import EMA
from .cherimoya import _group_depths
from .io import ShardedEpochSampler
from .losses import _mixture_loss
from .performance import calculate_performance_measures


_PRECISION = {
	'float32': '32-true',
	'bfloat16': 'bf16-mixed',
	'float16': '16-mixed',
}

# The columns of the training log, `{name}.log`, which is also the table
# printed under `verbose`. `{name}.detailed.log` adds a profile Pearson, count
# Pearson, AUROC and AUPRC column per signal group.
_LOG_COLUMNS = ["Epoch", "Iteration", "Training Time", "Validation Time",
	"Training MNLL", "Training Count MSE", "Validation MNLL",
	"Validation Profile Pearson", "Validation Count Pearson",
	"Validation Count MSE", "Validation Count Pearson (Peaks+Negatives)",
	"Validation Count MSE (Peaks+Negatives)", "Validation AUROC",
	"Validation AUPRC", "Saved?"]

_INPUT_DTYPE = {
	'bf16-mixed': torch.bfloat16,
	'16-mixed': torch.float16,
}

# Warnings Lightning raises about a layout that is deliberate here: the
# checkpoint is written into a directory that usually holds other files,
# the logs are written by the module rather than a Lightning logger, the
# step count is small next to Lightning's logging interval, and the worker
# count is the one the user chose. The sync_dist advice is for values that
# differ across ranks, and the validation Pearsons are computed from the
# gathered predictions, so every rank already holds the same ones. The srun
# warning is raised on any machine where SLURM's `srun` exists but did not
# launch the process, and the last two by Lightning's own code under newer
# torch; none says anything about the run.
_QUIET = [
	"Checkpoint directory .* exists and is not empty",
	".*but have no logger configured.*",
	"The number of training batches .* is smaller than the logging interval",
	".*does not have many workers.*",
	"It is recommended to use `self.log\\('valid_.*sync_dist=True.*",
	"The `srun` command is available on your system but is not used.*",
	".*isinstance\\(treespec, LeafSpec\\)` is deprecated.*",
	".*torch.distributed.nn.functional.all_gather is deprecated.*",
]

# Lightning's loggers, whose INFO messages (devices available, the
# distributed setup, why fitting stopped, a LitLogger advertisement) are
# held back during fit so that the output is what the training loop always
# printed: the per-epoch table under `verbose`, and nothing otherwise.
_LIGHTNING_LOGGERS = ["lightning.pytorch", "lightning.fabric"]


def _split_parameters(model):
	"""Route each trainable parameter to one of the three optimizers.

	Muon takes 2D projection weights inside Cheri Blocks
	(linear1/linear2.weight). ``conv_weight`` is 2D but lives on the
	depth-wise dilated path, not a projection matmul, and is routed to
	AdamW -- note the test is a substring, so it matches whether the
	parameter sits directly on the block or on its ``conv`` submodule.
	``lw0`` / ``lw1`` are the Kendall loss-balancing weights and are
	routed by exact name to SGD. Everything else goes to AdamW.

	Every parameter lands in exactly one bucket, so the three lists
	partition ``model.named_parameters()``.

	Parameters
	----------
	model: torch.nn.Module
			The model whose parameters are being routed.

	Returns
	-------
	muon_params: list
			2D projection weights, for the Muon optimizer.

	adam_params: list
			Everything not claimed by the other two, for AdamW.

	lw_params: list
			The Kendall loss-balancing weights, for SGD.
	"""

	muon_params = []
	adam_params = []
	lw_params = []
	for name, p in model.named_parameters():
		if name in ("lw0", "lw1"):
			lw_params.append(p)
		elif (
			p.ndim == 2
			and "weight" in name
			and name != "linear.weight"
			and "conv_weight" not in name
		):
			muon_params.append(p)
		else:
			adam_params.append(p)

	return muon_params, adam_params, lw_params


def _shard_bounds(n, rank, world_size):
	"""The `[start, stop)` rows of `n` that `rank` validates on."""

	sizes = [n // world_size + (r < n % world_size) for r in range(world_size)]
	start = sum(sizes[:rank])
	return start, start + sizes[rank]


class _ContiguousShardSampler(torch.utils.data.Sampler):
	"""This rank's contiguous block of the validation set, with no padding.

	Lightning's own `DistributedSampler` pads the shards to equal length by
	repeating examples, which would count them twice in the metrics.
	"""

	def __init__(self, n, rank, world_size):
		self.start, self.stop = _shard_bounds(n, rank, world_size)

	def __len__(self):
		return self.stop - self.start

	def __iter__(self):
		return iter(range(self.start, self.stop))


def _is_loader_factory(training_data):
	"""Whether `training_data` builds the training loader itself, rather
	than being the dataset the module builds a loader around.

	Anything callable that is not a `torch.utils.data.Dataset` counts as a
	function, so a dataset that defines `__call__` must subclass `Dataset`.
	"""

	return (callable(training_data)
		and not isinstance(training_data, torch.utils.data.Dataset))


def _check_training_data(training_data):
	"""Refuse training data that is neither a function nor a dataset the
	module can build a loader around.

	A loader, an iterable-style dataset, or an object without both a
	length and indexing, such as a generator of batches, would otherwise be
	indexed with `(epoch, index)` pairs, or fail on `len()`, with nothing
	pointing at the fix.
	"""

	if isinstance(training_data, (torch.utils.data.DataLoader,
		torch.utils.data.IterableDataset)):
		kind = type(training_data).__name__
	elif (not _is_loader_factory(training_data)
		and not (hasattr(training_data, "__len__")
			and hasattr(training_data, "__getitem__"))):
		kind = type(training_data).__name__
	else:
		return

	raise TypeError("training_data is a {}; pass a dataset that accepts "
		"(epoch, index) pairs, or a function f(rank, world_size) that builds "
		"that device's loader. `lambda rank, world_size: loader` is right "
		"only on one device, since every rank would then train on the whole "
		"of each batch.".format(kind))


class _CherimoyaCheckpointIO(TorchCheckpointIO):
	"""Write checkpoints in the `Cherimoya.save` format.

	`CherimoyaModule.on_save_checkpoint` puts the config and the EMA state
	dict under the `cherimoya` key; only that is written, so the file
	loads with `Cherimoya.load` and nothing else in Lightning's checkpoint
	reaches disk.
	"""

	def save_checkpoint(self, checkpoint, path, storage_options=None):
		torch.save(checkpoint['cherimoya'], path)


class CherimoyaModule(lightning.LightningModule):
	"""A Lightning module that trains a Cherimoya model.

	Each training step zeroes the three optimizers, runs the model, weights
	the per-group profile and count losses, and steps the optimizers, the
	schedulers and the EMA, in that order. Optimization is manual because
	the parameters are split across three optimizers (see
	:func:`_split_parameters`).

	At the end of every epoch the EMA shadow weights are swapped in and
	validated. Each device validates a contiguous block of the validation
	set, and the per-locus statistics are gathered so that the metrics are
	computed over the whole set, exactly as on one device.

	Saved checkpoints hold the EMA shadow in the :meth:`Cherimoya.save`
	format.

	Parameters
	----------
	model: Cherimoya
		The model to train.

	training_data: PeakNegativeSampler or callable
		The training dataset, or a function that builds the training
		loader. A dataset must accept `(epoch, index)` pairs, which is how
		:class:`~cherimoya.io.ShardedEpochSampler` addresses it, and the
		module builds the loader around it. A function is called as
		`training_data(rank, world_size)` once the devices are known, and
		returns what Lightning iterates over; see :func:`fit`. Anything
		callable that is not a `torch.utils.data.Dataset` is taken to be a
		function, so a dataset that defines `__call__` must subclass
		`Dataset`. A loader, an iterable-style dataset, or anything else
		without both a length and indexing, raises `TypeError`.

	X_valid: torch.tensor, shape=(n, 4, length)
		Validation sequences.

	y_valid: torch.tensor, shape=(n, sum(signal_groups), output_length)
		Validation signal.

	X_ctl_valid: torch.tensor or None, shape=(n, n_control_tracks, length)
		Validation controls, or None if the model takes none. Default is
		None.

	labels_valid: torch.tensor or None, shape=(n,)
		1 for each validation peak and 0 for each negative. The profile
		measures, the count Pearson and MSE, and the checkpoint criterion
		are computed on the peaks alone. With negatives, the last four log
		columns hold the count Pearson and MSE over peaks and negatives
		together, and the AUROC and AUPRC of the predicted log counts
		separating the two; without them, they are NaN. If None, every
		example is a peak. Default is None.

	batch_size: int, optional
		The global batch size, split evenly across devices, and the batch
		size each device validates with. When `training_data` is a
		function, it is only the latter. Default is 64.

	num_workers: int, optional
		Data-loading workers per device, for the loader the module builds
		around a dataset. Not passed to a function. Default is 1.

	n_warmup_steps: int, optional
		Steps of linear learning-rate warmup, from 1% of each rate. Default
		is 0.

	n_decay_steps: int or None, optional
		Steps of cosine decay for the Muon and AdamW rates after warmup.
		Past it the cosine rises again. If None, the decay spans the rest
		of the run, Lightning's estimate of its steps less the warmup,
		which needs a training loader with a `len()`; a function whose
		loader has none raises `ValueError` without it. The `lw` rate is
		held constant instead. Default is None.

	steps_per_epoch: int or None, optional
		The number of batches each rank's loader must yield per epoch when
		`training_data` is a function, checked when the loader has a
		`len()`. A caller that laid out `n_warmup_steps` and
		`n_decay_steps` from its own count of steps passes that count, so
		a loader that yields a different number per rank raises rather
		than training under schedules of the wrong length. Ignored for a
		dataset. Default is None.

	muon_lr, muon_wd: float, optional
		Muon learning rate and weight decay. Defaults are 0.025 and 0.03.

	adam_lr, adam_wd: float, optional
		AdamW learning rate and weight decay. Defaults are 0.001 and 0.

	lw_lr, lw_wd, lw_momentum: float, optional
		SGD learning rate, weight decay and momentum for `lw0` and `lw1`.
		Defaults are 0.001, 0 and 0.9.

	loss_weights: tuple or None, optional
		Fixed `(profile, count)` weights replacing the learned Kendall
		weights. The profile term is first divided by each group's
		batch-mean read depth, and `lw0` / `lw1` stop receiving gradient.
		If None, the Kendall weights are learned until the mean magnitude
		of `lw0`'s gradient at the end of an epoch drops below 1, and are
		held fixed after that. Default is None.

	ema_decay: float, optional
		Decay of the EMA of the weights. Default is 0.999.

	verbose: bool, optional
		Whether to print the training log as it is written: the header when
		fitting starts, then one row per epoch, above the progress bar when
		there is one. Default is False.
	"""

	def __init__(self, model, training_data, X_valid, y_valid,
		X_ctl_valid=None, labels_valid=None, batch_size=64, num_workers=1,
		n_warmup_steps=0, n_decay_steps=None, muon_lr=0.025, muon_wd=0.03,
		adam_lr=0.001, adam_wd=0.0, lw_lr=0.001, lw_wd=0.0, lw_momentum=0.9,
		loss_weights=None, ema_decay=0.999, steps_per_epoch=None,
		verbose=False):
		super().__init__()
		self.automatic_optimization = False

		_check_training_data(training_data)

		self.model = model
		self.training_data = training_data
		self.X_valid = X_valid
		self.y_valid = y_valid
		self.X_ctl_valid = X_ctl_valid
		self.labels_valid = (torch.ones(len(X_valid)) if labels_valid is None
			else labels_valid)
		self._has_negatives = bool((self.labels_valid == 0).any())

		self.batch_size = batch_size
		self.num_workers = num_workers
		self.n_warmup_steps = n_warmup_steps
		self.n_decay_steps = n_decay_steps
		self.muon_lr, self.muon_wd = muon_lr, muon_wd
		self.adam_lr, self.adam_wd = adam_lr, adam_wd
		self.lw_lr, self.lw_wd, self.lw_momentum = lw_lr, lw_wd, lw_momentum
		self.loss_weights = loss_weights
		self.ema_decay = ema_decay
		self.steps_per_epoch = steps_per_epoch
		self.verbose = verbose

		# Fixed weights take `lw0`/`lw1` out of the loss entirely. Turning
		# off their gradient here, before DDP wraps the model, is what lets
		# DDP leave them out of its gradient reduction.
		if loss_weights is not None:
			self.model.lw0.requires_grad = False
			self.model.lw1.requires_grad = False
		self._lw_frozen = loss_weights is not None

		self.ema = None
		self.final_checkpoint = None
		self._lw0_grad = None
		self._iteration = 0
		self._epoch_start_iteration = 0
		self._best_valid = float("-inf")
		self._valid_outputs = []
		self._valid_row = None

	def train_dataloader(self):
		if _is_loader_factory(self.training_data):
			loader = self.training_data(self.global_rank,
				self.trainer.world_size)
			self._check_loader_length(loader)
			return loader

		sampler = ShardedEpochSampler(len(self.training_data), self.batch_size,
			rank=self.global_rank, world_size=self.trainer.world_size)

		return torch.utils.data.DataLoader(self.training_data, sampler=sampler,
			batch_size=sampler.local_batch_size, num_workers=self.num_workers,
			pin_memory=self.device.type != "cpu",
			persistent_workers=self.num_workers > 0)

	def _check_loader_length(self, loader):
		"""Refuse a loader function's loaders when their lengths would make
		training hang, take no steps, or run under the wrong schedules.

		DDP waits in every step for each rank's gradients, so a rank that
		runs out of batches first would leave the others waiting until the
		collective times out. Every rank joins the gather whatever its
		loader, and every rank then sees the same counts, so a refusal is
		raised on every rank together rather than leaving the others in a
		collective. Loaders without a length are not checked, which needs
		every rank's loader to lack one.
		"""

		world_size = self.trainer.world_size
		length = sized_len(loader)
		length = -1 if length is None else length

		if world_size > 1:
			counts = self.trainer.strategy.all_gather(torch.tensor(length,
				device=self.device))
			counts = [int(count) for count in counts.flatten()]
		else:
			counts = [length]

		if -1 in counts:
			if any(count != -1 for count in counts):
				raise ValueError("The training loaders yield {} batches on "
					"ranks 0 to {}, -1 for a loader without a len(); either "
					"every rank's loader has a length or none does."
					.format(counts, world_size - 1))
			return

		if len(set(counts)) > 1:
			raise ValueError("The training loaders yield {} batches on "
				"ranks 0 to {}; every rank must yield the same number."
				.format(counts, world_size - 1))

		if counts[0] == 0:
			raise ValueError("The training loader yields no batches, so no "
				"training step could be taken.")

		if self.steps_per_epoch is not None and counts[0] != self.steps_per_epoch:
			raise ValueError("The training loader yields {} batches per "
				"epoch on each rank, but the learning-rate schedules were laid "
				"out for {}; a loader for rank r of world_size devices must "
				"yield its share of every global batch, as many batches as "
				"the loader for one device.".format(counts[0],
					self.steps_per_epoch))

	def val_dataloader(self):
		tensors = [self.X_valid]
		if self.X_ctl_valid is not None:
			tensors.append(self.X_ctl_valid)

		dataset = torch.utils.data.TensorDataset(*tensors)
		sampler = _ContiguousShardSampler(len(dataset), self.global_rank,
			self.trainer.world_size)
		return torch.utils.data.DataLoader(dataset, sampler=sampler,
			batch_size=self.batch_size)

	def configure_optimizers(self):
		muon_params, adam_params, lw_params = _split_parameters(self.model)

		muon = Muon(muon_params, lr=self.muon_lr, weight_decay=self.muon_wd)
		adam = torch.optim.AdamW(adam_params, lr=self.adam_lr,
			weight_decay=self.adam_wd)
		lw = torch.optim.SGD(lw_params, lr=self.lw_lr, weight_decay=self.lw_wd,
			momentum=self.lw_momentum)

		def schedule(optimizer, after):
			warmup = LinearLR(optimizer, start_factor=0.01,
				total_iters=self.n_warmup_steps)
			return SequentialLR(optimizer, schedulers=[warmup, after(optimizer)],
				milestones=[self.n_warmup_steps])

		n_decay_steps = self.n_decay_steps
		if n_decay_steps is None:
			# Lightning cannot count the steps of a loader without a length,
			# and reports -1 or infinity; a decay laid out from either would
			# be one step long or never move.
			n_steps = self.trainer.estimated_stepping_batches
			if not (math.isfinite(n_steps) and n_steps > 0):
				raise ValueError("The training loader has no len(), so the "
					"length of the learning-rate decay cannot be worked out; "
					"pass n_decay_steps.")

			n_decay_steps = max(1, n_steps - self.n_warmup_steps)

		def cosine(optimizer):
			return CosineAnnealingLR(optimizer, T_max=n_decay_steps,
				eta_min=1e-5)

		# The Kendall weights are warmed up but not decayed.
		def constant(optimizer):
			return ConstantLR(optimizer, factor=1.0, total_iters=1)

		schedulers = [schedule(muon, cosine), schedule(adam, cosine),
			schedule(lw, constant)]

		return [muon, adam, lw], schedulers

	def setup(self, stage):
		# Under DDP, torch.compile splits the graph at DDP's gradient buckets.
		# With the model's CUDA-graph compile mode, that path fails when one
		# rank recompiles for a validation batch of its own size, leaving the
		# others waiting on it until the NCCL timeout, so it is turned off
		# and the forward compiles as it does on one device. DDP still
		# averages the gradients through its own hooks.
		if self.trainer.world_size > 1:
			import torch._dynamo
			torch._dynamo.config.optimize_ddp = False

			# Each rank must draw the same epochs to take its slice of them.
			# An unseeded sampler draws its own seed on every rank, so rank
			# 0's is used everywhere. Epochs are prepared lazily, so none
			# has been drawn from the old seed yet.
			if hasattr(self.training_data, "_base_seed"):
				self.training_data._base_seed = self.trainer.strategy.broadcast(
					self.training_data._base_seed, src=0)

			if len(self.X_valid) < self.trainer.world_size:
				raise ValueError("The validation set has {} examples, fewer "
					"than the {} devices, each of which validates a block of "
					"it.".format(len(self.X_valid), self.trainer.world_size))

	def on_fit_start(self):
		self.ema = EMA(self.model, decay=self.ema_decay)

		# The training logs, in the format they have always had. They print
		# nothing themselves; `verbose` prints through `self.print` so that
		# rows go above the progress bar.
		groups = range(self.model.n_groups)
		self._log = Logger(_LOG_COLUMNS, verbose=False)
		self._detailed_log = Logger(_LOG_COLUMNS
			+ ["ProfilePearson_g{}".format(i) for i in groups]
			+ ["CountPearson_g{}".format(i) for i in groups]
			+ ["AUROC_g{}".format(i) for i in groups]
			+ ["AUPRC_g{}".format(i) for i in groups], verbose=False)
		self._log.start()
		self._detailed_log.start()

		if self.verbose:
			self.print("\t".join(_LOG_COLUMNS))

	def _loss(self, y, profile_loss, count_loss):
		"""The scalar training loss from the per-group loss terms."""

		if self.loss_weights is not None:
			w0, w1 = self.loss_weights

			# The depths divide the loss, so a device's share of the batch
			# must use the depths of the whole global batch or the averaged
			# gradient would not be the one-device gradient. Every device
			# holds the same number of examples, so the mean of their means
			# is the global mean.
			reduce = None
			if self.trainer.world_size > 1:
				reduce = lambda d: self.all_gather(d).mean(dim=0)

			depths = _group_depths(y, self.model.signal_groups, reduce=reduce)
			return (w0 * profile_loss / depths).sum() + (w1 * count_loss).sum()

		lw0, lw1 = self.model.lw0, self.model.lw1
		if self._lw_frozen:
			lw0, lw1 = lw0.detach(), lw1.detach()

		loss = ((1.0 / (2.0 * lw0 ** 2)) * profile_loss).sum()
		loss = loss + ((1.0 / (2.0 * lw1 ** 2)) * count_loss).sum()

		if self._lw_frozen:
			# DDP expects a gradient for every parameter it tracks, so
			# frozen weights stay in the graph with a gradient of zero.
			return loss + 0.0 * (self.model.lw0.sum() + self.model.lw1.sum())

		return loss + (torch.log(lw0) ** 2).sum() + (torch.log(lw1) ** 2).sum()

	def training_step(self, batch, batch_idx):
		if len(batch) not in (3, 4):
			raise ValueError("A training batch holds {} items; it must be "
				"(X, y, label), or (X, X_ctl, y, label) with controls."
				.format(len(batch)))

		X, y = batch[0].float(), batch[-2]
		X_ctl = batch[1] if len(batch) == 4 else None

		muon, adam, lw = self.optimizers()
		for optimizer in (muon, adam, lw):
			optimizer.zero_grad()

		y_hat_logits, y_hat_logcounts = self.model(X, X_ctl)
		profile_loss, count_loss = _mixture_loss(y, y_hat_logits.float(),
			y_hat_logcounts.float(), signal_groups=self.model.signal_groups)

		self.manual_backward(self._loss(y, profile_loss, count_loss))

		# Lightning clears the gradients before validating, so the epoch-end
		# check on the Kendall weights reads the last step's value from here.
		if not self._lw_frozen:
			self._lw0_grad = self.model.lw0.grad.abs().mean().detach()

		# Lightning runs the whole step under the precision plugin's
		# autocast; the optimizers keep the precision they choose
		# themselves, as they did outside it.
		with torch.autocast(device_type=self.device.type, enabled=False):
			muon.step()
			adam.step()
			if not self._lw_frozen:
				lw.step()

		# The `lw` rate is only read while the Kendall weights are learned,
		# and stepping its schedule without its optimizer makes PyTorch warn.
		muon_scheduler, adam_scheduler, lw_scheduler = self.lr_schedulers()
		muon_scheduler.step()
		adam_scheduler.step()
		if not self._lw_frozen:
			lw_scheduler.step()

		self.ema.update(self.model)
		self._iteration += 1

		self.log("train_profile_mnll", profile_loss.mean().detach(),
			on_step=False, on_epoch=True, sync_dist=True, batch_size=len(X))
		self.log("train_count_mse", count_loss.mean().detach(),
			on_step=False, on_epoch=True, sync_dist=True, batch_size=len(X))

	def on_train_epoch_start(self):
		self._epoch_tic = time.time()
		self._epoch_start_iteration = self._iteration

	def on_validation_epoch_start(self):
		self._train_time = time.time() - self._epoch_tic
		self._valid_tic = time.time()
		self._valid_outputs = []
		self.ema.apply_shadow(self.model)

	def validation_step(self, batch, batch_idx):
		# Validation inputs, controls included, are cast to the training
		# dtype, as `tangermeme.predict` did in the loop this replaces.
		dtype = _INPUT_DTYPE.get(self.trainer.precision, torch.float32)
		X = batch[0].to(dtype)
		X_ctl = batch[1].to(dtype) if len(batch) == 2 else None

		y_hat_logits, y_hat_logcounts = self.model(X, X_ctl)
		self._valid_outputs.append((y_hat_logits.cpu(), y_hat_logcounts.cpu()))

	def _gather_rows(self, x):
		"""Every rank's rows of `x`, concatenated in rank order.

		`all_gather` needs equal shapes, so each rank pads its block to the
		largest block's length and the padding is dropped afterwards.
		"""

		world_size = self.trainer.world_size
		if world_size == 1:
			return x

		n = len(self.X_valid)
		bounds = [_shard_bounds(n, r, world_size) for r in range(world_size)]
		longest = max(stop - start for start, stop in bounds)

		padded = torch.zeros(longest, *x.shape[1:], dtype=x.dtype)
		padded[:len(x)] = x
		gathered = self.all_gather(padded.to(self.device)).cpu()

		return torch.cat([gathered[r, :stop - start]
			for r, (start, stop) in enumerate(bounds)])

	def on_validation_epoch_end(self):
		signal_groups = self.model.signal_groups
		start, stop = _shard_bounds(len(self.X_valid), self.global_rank,
			self.trainer.world_size)

		y = self.y_valid[start:stop]
		peaks = self.labels_valid[start:stop] == 1
		y_hat_logits = torch.cat([logits for logits, _ in self._valid_outputs])
		y_hat_logcounts = torch.cat([counts for _, counts in self._valid_outputs])
		self._valid_outputs = []

		# A rank whose block holds no peaks adds nothing to the losses.
		profile_loss = count_loss = torch.zeros(len(signal_groups))
		if peaks.any():
			profile_loss, count_loss = _mixture_loss(y[peaks],
				y_hat_logits[peaks], y_hat_logcounts[peaks],
				signal_groups=signal_groups)
		profile_pearson = calculate_performance_measures(y_hat_logits, y,
			y_hat_logcounts, measures=['profile_pearson'],
			signal_groups=signal_groups)['profile_pearson']

		# The losses are means over this rank's peaks, so the mean over the
		# whole set weights each rank by its peak count.
		if self.trainer.world_size > 1:
			losses = torch.stack([profile_loss, count_loss]) * peaks.sum()
			losses = self.all_gather(losses.to(self.device)).sum(dim=0)
			profile_loss, count_loss = (losses / (self.labels_valid == 1).sum()
				).cpu()

		peaks = self.labels_valid == 1
		profile_pearson = self._gather_rows(profile_pearson)[peaks]
		y_hat_logcounts = self._gather_rows(y_hat_logcounts)
		observed = self._gather_rows(y.sum(dim=-1))

		# The count measures need only per-channel totals, so pass those as
		# a profile of length one.
		count_pearson = calculate_performance_measures(
			torch.zeros(*observed[peaks].shape, 1),
			observed[peaks].unsqueeze(-1), y_hat_logcounts[peaks],
			measures=['count_pearson'],
			signal_groups=signal_groups)['count_pearson']

		profile_pearson = numpy.nan_to_num(profile_pearson)
		count_pearson = numpy.nan_to_num(count_pearson)

		n_groups = len(signal_groups)
		all_pearson = all_mse = auroc = auprc = numpy.full(n_groups, numpy.nan)
		if self._has_negatives:
			measures = calculate_performance_measures(
				torch.zeros(*observed.shape, 1), observed.unsqueeze(-1),
				y_hat_logcounts, measures=['count_pearson', 'count_mse'],
				signal_groups=signal_groups)
			all_pearson = numpy.nan_to_num(measures['count_pearson'])
			all_mse = measures['count_mse'].numpy()
			scores = y_hat_logcounts.float().numpy()
			auroc = numpy.array([roc_auc_score(peaks, scores[:, i])
				for i in range(n_groups)])
			auprc = numpy.array([average_precision_score(peaks, scores[:, i])
				for i in range(n_groups)])

		# Each group's profile Pearson averages over its channels and loci.
		per_group_profile, lo = [], 0
		for width in signal_groups:
			per_group_profile.append(float(profile_pearson[:, lo:lo+width].mean()))
			lo += width

		valid_count_pearson = count_pearson.mean()

		# The validation half of this epoch's log row, with the types the
		# log has always written: the count Pearson stays a numpy float32.
		self._valid_row = [time.time() - self._valid_tic,
			profile_loss.mean().item(), float(numpy.mean(per_group_profile)),
			valid_count_pearson, count_loss.mean().item(),
			(valid_count_pearson > self._best_valid).item(),
			float(all_pearson.mean()), float(all_mse.mean()),
			float(auroc.mean()), float(auprc.mean())]
		self._valid_groups = per_group_profile + [float(v) for v in
			count_pearson.tolist()] + auroc.tolist() + auprc.tolist()

		self._best_valid = max(self._best_valid, valid_count_pearson)

		self.ema.restore(self.model)

	def on_train_epoch_end(self):
		# A loader that can be iterated only once, such as a generator,
		# yields nothing after the first epoch, which would otherwise pass
		# silently and log the last epoch's validation row again.
		if self._iteration == self._epoch_start_iteration:
			raise ValueError("The training loader yielded no batches in "
				"epoch {}; a loader function must return a loader that can "
				"be iterated once per epoch.".format(self.current_epoch))

		# Validation has already run for this epoch. The checkpoint and
		# early-stopping callbacks read `valid_count_pearson` from here, and
		# the latest validation Pearsons sit to the right of the progress
		# bar through the next epoch.
		valid_time, profile_mnll, profile_pearson, count_pearson, count_mse, \
			saved, *negative_row = self._valid_row
		self.log("valid_profile_pearson", profile_pearson, prog_bar=True)
		self.log("valid_count_pearson", torch.tensor(count_pearson),
			prog_bar=True)
		for key, value in zip(["valid_count_pearson_all",
			"valid_count_mse_all", "valid_auroc", "valid_auprc"], negative_row):
			self.log(key, value)

		metrics = self.trainer.callback_metrics
		row = [self.current_epoch, self._iteration, self._train_time,
			valid_time, metrics['train_profile_mnll'].item(),
			metrics['train_count_mse'].item(), profile_mnll, profile_pearson,
			count_pearson, count_mse] + negative_row + [saved]

		# Written by rank 0 after every epoch, as the log always was.
		if self.trainer.is_global_zero:
			name = self.model.name
			self._log.add(row)
			self._detailed_log.add(row + self._valid_groups)
			self._log.save("{}.log".format(name))
			self._detailed_log.save("{}.detailed.log".format(name))

		# `print` goes through the progress bar when there is one, which
		# writes the line above the bar, and prints on rank 0 only. The row
		# is formatted as the training log has always printed it.
		if self.verbose:
			self.print("\t".join(map(str, [round(x, 4) if isinstance(x, float)
				else x for x in row])))

		# The gradient has been averaged across devices, so every rank
		# makes the same call.
		if not self._lw_frozen and self._lw0_grad < 1:
			self._lw_frozen = True

	def on_train_end(self):
		self.ema.apply_shadow(self.model)

		# Written here rather than after `Trainer.fit` returns, because
		# Lightning moves the model to the CPU when fitting ends, and the file
		# should store the tensors where training left them, as
		# `Cherimoya.save` on the trained model always has.
		if self.final_checkpoint is not None:
			self.trainer.save_checkpoint(self.final_checkpoint,
				weights_only=True)

	def on_save_checkpoint(self, checkpoint):
		# The EMA weights are what gets saved, in exactly the object
		# `Cherimoya.save` writes. The copy is deep because the swap back
		# overwrites the parameters in place, and a deep copy of the state
		# dict keeps its `_metadata`, which `load_state_dict` reads.
		swap = self.ema is not None and not self.ema._backup
		if swap:
			self.ema.apply_shadow(self.model)

		checkpoint['cherimoya'] = copy.deepcopy(self.model._checkpoint())

		if swap:
			self.ema.restore(self.model)


def _show_progress_bar(progress_bar):
	"""Whether to draw the progress bar: as asked, or, when `progress_bar` is
	None, only if stdout is a terminal or a Jupyter kernel. A bar redirected
	to a file writes a carriage-return redraw on every step."""

	if progress_bar is not None:
		return bool(progress_bar)

	return sys.stdout.isatty() or 'ipykernel' in sys.modules


def fit(model, training_data, X_valid, y_valid, X_ctl_valid=None,
	max_epochs=50, early_stopping=None, dtype='float32', accelerator='auto',
	devices=1, verbose=False, progress_bar=None, **kwargs):
	"""Train a Cherimoya model and write its checkpoints and metrics.

	Four files are written next to ``model.name``: ``{name}.torch``, the
	EMA weights from the epoch with the highest mean validation count
	Pearson; ``{name}.final.torch``, the EMA weights at the end of
	training; ``{name}.log``, one tab-separated row per epoch of training
	and validation measures; and ``{name}.detailed.log``, the same with
	one profile Pearson, count Pearson, AUROC and AUPRC column per signal
	group. The validation measures that use negatives are NaN unless
	``labels_valid`` (see :class:`CherimoyaModule`) marks some examples as
	negatives.

	Parameters
	----------
	model: Cherimoya
		The model to train.

	training_data: PeakNegativeSampler or callable
		The training dataset, or a function that builds the training
		loader in its place. The function is called as
		``training_data(rank, world_size)`` on every device, once Lightning
		knows how many there are, and returns an iterable of batches, such
		as a ``torch.utils.data.DataLoader``. Anything else it needs, the
		batch size or the number of workers among them, is bound
		beforehand, e.g. with :func:`functools.partial`. Each batch is a
		tuple ``(X, y, label)``, or ``(X, X_ctl, y, label)`` with
		controls, as :class:`~cherimoya.io.PeakNegativeSampler` yields;
		the label is not read. Each of the ``world_size`` devices takes
		its own ``1 / world_size`` share of every global batch, so the
		loader for ``rank`` yields only that share, every rank must yield
		the same number of batches, and every rank's batch must be the
		same size at every step, so a trailing partial batch is dropped;
		the batch counts are checked when the loaders have a length, and
		either all of them or none must have one. Every rank must also
		draw the same examples for each epoch, so seed the loader
		explicitly: rank 0's seed is given to the other ranks only for a
		dataset. The loader is built once and iterated once per epoch, so
		it must be re-iterable, unlike a generator; an epoch that yields
		no batches raises. Lightning calls ``set_epoch`` on the loader's
		sampler before every epoch, if it has one. The learning-rate decay
		is laid out from ``len()`` of the loader unless ``n_decay_steps``
		is passed, and a loader without a length raises without it.
		``batch_size`` is then only the batch size validation runs with.
		Anything callable that is not a ``torch.utils.data.Dataset`` is
		taken to be a function. A ``DataLoader``, an iterable-style
		dataset, or anything else without both a length and indexing, such
		as a generator of batches, is refused; on one device
		it can be wrapped as ``lambda rank, world_size: loader``, but on
		more every rank would train on the whole of each batch, so build
		each rank's share instead, e.g. with
		:class:`~cherimoya.io.ShardedEpochSampler`.

	X_valid, y_valid, X_ctl_valid: torch.tensor
		The validation set; see :class:`CherimoyaModule`.

	max_epochs: int, optional
		The number of passes over the training data. Default is 50.

	early_stopping: int or None, optional
		Stop after this many epochs without an improvement in the
		validation count Pearson. If None, train for `max_epochs`. Default
		is None.

	dtype: str, optional
		``'float32'``, ``'bfloat16'`` or ``'float16'``. The two half
		precisions run the forward pass under autocast, and ``'float16'``
		also scales the loss. Default is ``'float32'``.

	accelerator: str, optional
		The Lightning accelerator, e.g. ``'gpu'``, ``'cpu'`` or
		``'auto'``. Default is ``'auto'``.

	devices: int, optional
		The number of devices. More than one trains with DDP, with the
		global batch split evenly across them, and sets
		``torch._dynamo.config.optimize_ddp`` to False in the training
		process (see :meth:`CherimoyaModule.setup`). -1 uses every visible
		device. Lightning starts the other processes by re-running the
		current command, so more than one requires a script rather than a
		Jupyter notebook. Default is 1.

	verbose: bool, optional
		Whether to print the per-epoch table of training and validation
		measures (see :class:`CherimoyaModule`) and to allow a progress bar.
		Lightning's own messages are not shown either way, only its
		warnings. Default is False.

	progress_bar: bool or None, optional
		Whether to draw Lightning's progress bar when `verbose` is set. None
		draws it only when stdout is a terminal or a Jupyter kernel, so that
		output redirected to a file holds just the table. Several runs that
		share one terminal overwrite each other's bars; pass False for them.
		Default is None.

	**kwargs
		Passed to :class:`CherimoyaModule`.

	Returns
	-------
	trainer: lightning.Trainer
		The trainer after fitting. ``trainer.lightning_module.model`` holds
		the EMA weights, and ``trainer.checkpoint_callback.best_model_score``
		the best validation count Pearson.
	"""

	if dtype not in _PRECISION:
		raise ValueError("dtype must be one of {}, got {!r}".format(
			list(_PRECISION), dtype))

	module = CherimoyaModule(model, training_data, X_valid, y_valid,
		X_ctl_valid=X_ctl_valid, verbose=verbose, **kwargs)

	if len(X_valid) == 0:
		raise ValueError("The validation set is empty, so no checkpoint could "
			"be chosen.")

	if (not _is_loader_factory(training_data)
		and len(training_data) < module.batch_size):
		raise ValueError("The training set has {} examples, fewer than one "
			"batch of {}, so no training step could be taken.".format(
				len(training_data), module.batch_size))

	name = model.name
	module.final_checkpoint = "{}.final.torch".format(name)
	directory = os.path.dirname(name) or os.getcwd()

	checkpoint = ModelCheckpoint(dirpath=directory,
		filename=os.path.basename(name), monitor='valid_count_pearson',
		mode='max', save_weights_only=True, save_on_train_epoch_end=True,
		enable_version_counter=False)
	checkpoint.FILE_EXTENSION = ".torch"

	callbacks = [checkpoint]
	if early_stopping is not None:
		callbacks.append(EarlyStopping(monitor='valid_count_pearson',
			mode='max', patience=early_stopping,
			check_on_train_epoch_end=True))

	# Both cover building the Trainer as well as fitting, since Lightning
	# warns and logs while the Trainer is constructed, and both are undone
	# when fitting ends.
	loggers = [logging.getLogger(name) for name in _LIGHTNING_LOGGERS]
	levels = [logger.level for logger in loggers]
	for logger in loggers:
		logger.setLevel(logging.WARNING)

	try:
		with warnings.catch_warnings():
			for message in _QUIET:
				warnings.filterwarnings("ignore", message=message)

			trainer = lightning.Trainer(accelerator=accelerator,
				devices=devices, strategy='ddp' if devices != 1 else 'auto',
				precision=_PRECISION[dtype], max_epochs=max_epochs,
				logger=False, callbacks=callbacks,
				plugins=[_CherimoyaCheckpointIO()], benchmark=True,
				inference_mode=False, num_sanity_val_steps=0,
				use_distributed_sampler=False,
				enable_progress_bar=verbose and _show_progress_bar(progress_bar),
				enable_model_summary=False, default_root_dir=directory)
			trainer.fit(module)
	finally:
		for logger, level in zip(loggers, levels):
			logger.setLevel(level)

	return trainer
