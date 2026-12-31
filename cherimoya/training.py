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

import collections
import copy
import logging
import os
import sys
import time
import warnings

from concurrent.futures import ThreadPoolExecutor

import numpy
import torch

import lightning
from lightning.pytorch.callbacks import EarlyStopping
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.plugins.io import TorchCheckpointIO
from lightning.pytorch.strategies import DDPStrategy
from lightning.pytorch.utilities import move_data_to_device
from lightning.pytorch.utilities.exceptions import SIGTERMException
from sklearn.metrics import average_precision_score
from sklearn.metrics import roc_auc_score

from bpnetlite.logging import Logger
from torch.optim.lr_scheduler import ConstantLR
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.optim.lr_scheduler import LinearLR
from torch.optim.lr_scheduler import SequentialLR

from ._muon import _BatchedMuon
from ._utils import _signed_view
from ._utils import _to_float
from .cherimoya import EMA
from .cherimoya import _paused_gc
from .io import PeakNegativeSampler
from .io import ShardedEpochSampler
from .losses import _group_depths
from .losses import _mixture_loss
from .losses import _mixture_loss_terms
from .losses import _reduce_mixture_terms
from .performance import calculate_performance_measures


_PRECISION = {
	'float32': '32-true',
	'bfloat16': 'bf16-mixed',
	'float16': '16-mixed',
}

# The most bytes of logits a validation batch's measures are taken over at
# a time. The measures' temporaries come to a few times this.
_VALID_SLICE_BYTES = 2**26

_LOG_COLUMNS = ["Epoch", "Iteration", "Training Time", "Validation Time",
	"Training MNLL", "Training Count MSE", "Validation MNLL",
	"Validation Profile Pearson", "Validation Count Pearson",
	"Validation Count MSE", "Validation Count Pearson (Peaks+Negatives)",
	"Validation Count MSE (Peaks+Negatives)", "Validation AUROC",
	"Validation AUPRC", "Saved?"]

_RESUME_SUFFIX = ".resume.ckpt"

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


def _limit_threads(n):
	"""Let PyTorch's CPU operations in the calling thread use at most `n`."""

	# A thread takes up the shared count when it first asks for it, which
	# would undo a count set before that.
	torch.set_num_threads(min(n, torch.get_num_threads()))


class _ThreadedLoader(torch.utils.data.DataLoader):
	"""A `DataLoader` without workers whose batches a thread makes ahead.

	A worker process would have to pass each batch back, which takes longer
	than making it when there are many tracks. The sampler's work is copies
	and flips of arrays, most of which run without Python's lock.
	"""

	_AHEAD = 2
	_MAX_THREADS = 4

	def __iter__(self):
		batches = super().__iter__()

		# Memory is pinned through the current GPU, which is set per thread.
		setup = ((torch.cuda.set_device, (torch.cuda.current_device(),))
			if self.pin_memory and torch.cuda.is_available() else (None, ()))

		pool = ThreadPoolExecutor(1, "cherimoya-loader", *setup)
		try:
			# Splitting these small copies over many threads is far slower. The
			# limit also changes what MKL and new threads use, so this thread's
			# count is set again after.
			n_threads = torch.get_num_threads()
			pool.submit(_limit_threads, self._MAX_THREADS).result()
			torch.set_num_threads(n_threads)

			ahead = collections.deque(pool.submit(next, batches, None)
				for _ in range(self._AHEAD))
			while (batch := ahead.popleft().result()) is not None:
				ahead.append(pool.submit(next, batches, None))
				yield batch
		finally:
			pool.shutdown(cancel_futures=True)


class _CherimoyaCheckpointIO(TorchCheckpointIO):
	"""Write checkpoints in the `Cherimoya.save` format.

	`CherimoyaModule.on_save_checkpoint` puts the config and the EMA state
	dict under the `cherimoya` key; only that is written, so the file
	loads with `Cherimoya.load` and nothing else in Lightning's checkpoint
	reaches disk. The one exception is the resume file, which is Lightning's
	whole checkpoint without that key, written to a temporary file and
	renamed so that a crash while writing leaves the previous one intact.
	"""

	def save_checkpoint(self, checkpoint, path, storage_options=None):
		if os.fspath(path).endswith(_RESUME_SUFFIX):
			checkpoint = {key: value for key, value in checkpoint.items()
				if key != 'cherimoya'}
			torch.save(checkpoint, "{}.tmp".format(path))
			os.replace("{}.tmp".format(path), path)
		else:
			torch.save(checkpoint['cherimoya'], path)


class _ResumeCheckpoint(ModelCheckpoint):
	"""Write the resume file at the end of every epoch but the last.

	Lightning does not enter the fit loop, and so never calls `on_train_end`,
	when it is resumed at an epoch that was the last one, so a run that died
	while writing its final checkpoint would be resumed into a run that
	finishes without one. A file written after an epoch that ends the run, by
	`max_epochs` or by early stopping, is left unwritten: the run resumes
	from the epoch before and repeats this one.
	"""

	def on_train_epoch_end(self, trainer, pl_module):
		if (not trainer.should_stop
				and trainer.current_epoch + 1 < trainer.max_epochs):
			super().on_train_epoch_end(trainer, pl_module)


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
	format. A run can also write a resume file, which holds what it takes
	to continue training from the end of an epoch (see :func:`fit`).

	Parameters
	----------
	model: Cherimoya
		The model to train.

	training_data: PeakNegativeSampler
		The training dataset. It must accept `(epoch, index)` pairs, which
		is how :class:`~cherimoya.io.ShardedEpochSampler` addresses it.

	X_valid: torch.tensor, shape=(n, 4, length)
		Validation sequences.

	y_valid: torch.tensor, shape=(n, sum(signal_groups), output_length)
		Validation signal, in any dtype. It stays in host memory in that
		dtype and is converted to float32 a slice at a time.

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
		The global batch size, split evenly across devices. Also the batch
		size each device validates with. Default is 64.

	num_workers: int, optional
		Data-loading workers per device. With 1, a :class:`PeakNegativeSampler`
		is read by a thread rather than a process. Default is 1.

	n_warmup_steps: int, optional
		Steps of linear learning-rate warmup, from 1% of each rate. Default
		is 0.

	n_decay_steps: int or None, optional
		Steps of cosine decay for the Muon and AdamW rates after warmup.
		Past it the cosine rises again. If None, the decay spans the rest
		of the run, Lightning's estimate of its steps less the warmup. The
		`lw` rate is held constant instead. Default is None.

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
		loss_weights=None, ema_decay=0.999, verbose=False):
		super().__init__()
		self.automatic_optimization = False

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
		self.verbose = verbose

		self._lw_frozen = (loss_weights is not None
			or not self.model.lw0.requires_grad)
		self.ema = None
		self.final_checkpoint = None
		self._lw0_grad = None
		self._iteration = 0
		self._best_valid = float("-inf")
		self._valid_outputs = []
		self._valid_row = None
		self._resumed = None

	def train_dataloader(self):
		sampler = ShardedEpochSampler(len(self.training_data), self.batch_size,
			rank=self.global_rank, world_size=self.trainer.world_size)

		# Lightning starts worker prefetching before it sets the epoch.
		sampler.set_epoch(self.trainer.fit_loop.epoch_progress.current.processed)

		# A dataset that runs mostly Python code would hold up the training loop
		# from a thread, so only the sampler is read by one.
		dataset = self.training_data
		threaded = self.num_workers == 1 and type(dataset) is PeakNegativeSampler
		loader = _ThreadedLoader if threaded else torch.utils.data.DataLoader
		num_workers = 0 if threaded else self.num_workers

		# The sampler keeps the epoch it is in. As in a worker process, that is
		# a copy's, so the caller's sampler and other fits of it are unaffected.
		if threaded:
			dataset = copy.copy(dataset)

		return loader(dataset, sampler=sampler,
			batch_size=sampler.local_batch_size, num_workers=num_workers,
			pin_memory=self.device.type != "cpu",
			persistent_workers=num_workers > 0)

	def val_dataloader(self):
		# Each batch carries the indexes of its rows, with which
		# `validation_step` takes their observed signal and labels: a slice
		# when, as the sampler gives them, the rows are consecutive.
		tensors = [self.X_valid]
		if self.X_ctl_valid is not None:
			tensors.append(self.X_ctl_valid)
		tensors.append(torch.arange(len(self.X_valid)))

		dataset = torch.utils.data.TensorDataset(*tensors)
		sampler = _ContiguousShardSampler(len(dataset), self.global_rank,
			self.trainer.world_size)
		return torch.utils.data.DataLoader(dataset, sampler=sampler,
			batch_size=self.batch_size)

	def configure_optimizers(self):
		muon_params, adam_params, lw_params = _split_parameters(self.model)

		muon = _BatchedMuon(muon_params, lr=self.muon_lr,
			weight_decay=self.muon_wd)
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
			n_decay_steps = max(1, self.trainer.estimated_stepping_batches
				- self.n_warmup_steps)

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
		# Fixed weights take `lw0`/`lw1` out of the loss entirely. Turning
		# off their gradient here, before DDP wraps the model, is what lets
		# DDP leave them out of its gradient reduction.
		if self.loss_weights is not None:
			self.model.lw0.requires_grad = False
			self.model.lw1.requires_grad = False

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

		groups = range(self.model.n_groups)
		self._log = Logger(_LOG_COLUMNS, verbose=False)
		self._detailed_log = Logger(_LOG_COLUMNS
			+ ["ProfilePearson_g{}".format(i) for i in groups]
			+ ["CountPearson_g{}".format(i) for i in groups]
			+ ["AUROC_g{}".format(i) for i in groups]
			+ ["AUPRC_g{}".format(i) for i in groups], verbose=False)
		self._log.start()
		self._detailed_log.start()

		if self._resumed is not None:
			self.ema.shadow = {name: value.to(self.device) for name, value
				in self._resumed['ema'].items()}
			self._iteration = self._resumed['iteration']
			self._best_valid = self._resumed['best_valid']
			self._lw_frozen = self._resumed['lw_frozen']
			self._lw0_grad = self._resumed['lw0_grad']
			self._log.data = self._resumed['log']
			self._detailed_log.data = self._resumed['detailed_log']
			if self._resumed['base_seed'] is not None:
				self.training_data._base_seed = self._resumed['base_seed']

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
		# Signals and controls reach the device in the dtype the training data
		# holds them in.
		X, y = batch[0].float(), _to_float(batch[-2])
		X_ctl = _to_float(batch[1]) if len(batch) == 4 else None

		muon, adam, lw = self.optimizers()
		for optimizer in (muon, adam, lw):
			optimizer.zero_grad()

		y_hat_logits, y_hat_logcounts = self.model(X, X_ctl)
		profile_loss, count_loss = _mixture_loss(y, y_hat_logits.float(),
			y_hat_logcounts.float(), signal_groups=self.model.signal_groups)

		loss = self._loss(y, profile_loss, count_loss)
		with _paused_gc():
			self.manual_backward(loss)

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

	def on_validation_epoch_start(self):
		self._train_time = time.time() - self._epoch_tic
		self._valid_tic = time.time()
		self._valid_outputs = []
		self.ema.apply_shadow(self.model)

	def validation_step(self, batch, batch_idx):
		dtype = _INPUT_DTYPE.get(self.trainer.precision, torch.float32)
		X = batch[0].to(dtype)
		X_ctl = batch[1].to(dtype) if len(batch) == 3 else None
		idxs = batch[-1].cpu()

		y_hat_logits, y_hat_logcounts = self.model(X, X_ctl)

		# The measures are computed on the model's device, to which each slice
		# of the observed signal is moved in the dtype it is held in. They
		# are taken over slices of at most `_VALID_SLICE_BYTES` of logits and
		# only what each row contributes is kept, rather than the logits of
		# the whole validation set, which with many tracks are as large as
		# its signal, or the measures' temporaries over a whole batch. Every
		# measure is computed row by row and the losses are means of
		# per-example terms, so the epoch's values are those of the whole set
		# at once.
		signal_groups = self.model.signal_groups
		start, stop = int(idxs[0]), int(idxs[-1]) + 1
		if stop - start == len(idxs):
			y = self.y_valid[start:stop]
			labels = self.labels_valid[start:stop]
		else:
			y = _signed_view(self.y_valid)[idxs].view(self.y_valid.dtype)
			labels = self.labels_valid[idxs]

		row_bytes = y_hat_logits[0].numel() * y_hat_logits.element_size()
		step = max(1, _VALID_SLICE_BYTES // row_bytes)
		for lo in range(0, len(y), step):
			y_ = _to_float(y[lo:lo+step].to(y_hat_logits.device))
			logits_ = y_hat_logits[lo:lo+step]
			logcounts_ = y_hat_logcounts[lo:lo+step]
			peaks = labels[lo:lo+step] == 1

			# Selecting the peaks copies the rows, which a slice of peaks
			# alone does not need.
			terms = None
			if peaks.all():
				terms = _mixture_loss_terms(y_, logits_, logcounts_,
					signal_groups=signal_groups)
			elif peaks.any():
				terms = _mixture_loss_terms(y_[peaks], logits_[peaks],
					logcounts_[peaks], signal_groups=signal_groups)

			profile_pearson = calculate_performance_measures(logits_, y_,
				logcounts_, measures=['profile_pearson'],
				signal_groups=signal_groups)['profile_pearson']

			self._valid_outputs.append(move_data_to_device((profile_pearson,
				logcounts_, y_.sum(dim=-1), terms), "cpu"))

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

		peaks = self.labels_valid[start:stop] == 1
		profile_pearson, y_hat_logcounts, observed, terms = zip(
			*self._valid_outputs)
		self._valid_outputs = []

		profile_pearson = torch.cat(profile_pearson)
		y_hat_logcounts = torch.cat(y_hat_logcounts)
		observed = torch.cat(observed)

		profile_loss = count_loss = torch.zeros(len(signal_groups))
		terms = [batch for batch in terms if batch is not None]
		if len(terms) > 0:
			profile_terms, count_terms = zip(*terms)
			profile_loss, count_loss = _reduce_mixture_terms(
				torch.cat(profile_terms), torch.cat(count_terms))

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
		observed = self._gather_rows(observed)

		if not observed.isfinite().all():
			raise ValueError("The validation signal has NaN or infinite values.")

		# The Pearsons below turn NaN into 0, which in the first epoch would
		# save these weights as the best so far.
		if not y_hat_logcounts.isfinite().all():
			raise RuntimeError("Training diverged: the model predicts NaN or "
				"infinite counts after epoch {0}. Check the signal and the "
				"training and validation controls for NaN, infinite or extreme "
				"values, or lower the learning rates. {1}".format(self.current_epoch, "No checkpoint was saved."
					if self._best_valid == float("-inf") else "{}.torch holds "
					"the best earlier epoch.".format(self.model.name)))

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

		per_group_profile, lo = [], 0
		for width in signal_groups:
			per_group_profile.append(float(profile_pearson[:, lo:lo+width].mean()))
			lo += width

		valid_count_pearson = count_pearson.mean()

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

		if self.trainer.is_global_zero:
			name = self.model.name
			self._log.add(row)
			self._detailed_log.add(row + self._valid_groups)
			self._log.save("{}.log".format(name))
			self._detailed_log.save("{}.detailed.log".format(name))

		# `self.print` writes above the progress bar when there is one, and prints on rank 0 only.
		if self.verbose:
			self.print("\t".join(map(str, [round(x, 4) if isinstance(x, float)
				else x for x in row])))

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

		checkpoint['cherimoya_resume'] = dict(settings=self._resume_settings(),
			ema=self.ema.shadow, iteration=self._iteration,
			best_valid=float(self._best_valid), lw_frozen=self._lw_frozen,
			lw0_grad=self._lw0_grad, log=_plain(self._log.data),
			detailed_log=_plain(self._detailed_log.data),
			base_seed=getattr(self.training_data, "_base_seed", None))

	def on_load_checkpoint(self, checkpoint):
		state = checkpoint['cherimoya_resume']
		current = self._resume_settings()
		changed = ["{}: {!r} in the resume file, {!r} now".format(key,
			state['settings'][key], value) for key, value in current.items()
			if state['settings'][key] != value]

		if changed:
			raise ValueError("The resume file was written by a run with "
				"different settings, which Lightning would silently "
				"overwrite with the saved optimizer and schedule state:\n"
				"{}\nDelete the file to start over.".format("\n".join(changed)))

		self._resumed = state

	def _resume_settings(self):
		"""What a resumed run must share with the run that wrote the file."""

		config = self.model._init_kwargs()
		del config['name']

		return dict(config=config, n_training=len(self.training_data),
			n_validation=len(self.X_valid), batch_size=self.batch_size,
			n_warmup_steps=self.n_warmup_steps,
			n_decay_steps=self.n_decay_steps, muon_lr=self.muon_lr,
			muon_wd=self.muon_wd, adam_lr=self.adam_lr, adam_wd=self.adam_wd,
			lw_lr=self.lw_lr, lw_wd=self.lw_wd, lw_momentum=self.lw_momentum,
			loss_weights=None if self.loss_weights is None
				else list(self.loss_weights),
			ema_decay=self.ema_decay, precision=str(self.trainer.precision),
			max_epochs=self.trainer.max_epochs)


def _plain(log):
	"""A log's columns with numpy scalars as Python numbers, which
	`torch.load` accepts under its default of loading weights only."""

	return {name: [value.item() if hasattr(value, "item") else value
		for value in column] for name, column in log.items()}


def _show_progress_bar(progress_bar):
	"""Whether to draw the progress bar: as asked, or, when `progress_bar` is
	None, only if stdout is a terminal or a Jupyter kernel. A bar redirected
	to a file writes a carriage-return redraw on every step."""

	if progress_bar is not None:
		return bool(progress_bar)

	return sys.stdout.isatty() or 'ipykernel' in sys.modules


def _strategy(devices, resume):
	"""The Lightning strategy for `devices` devices.

	DDP regroups its gradient buckets after its first step, and with more
	than two devices the averaged gradients depend on the grouping, so the
	first step of a resumed run, whose DDP has not regrouped, would differ
	from the run it continues. `find_unused_parameters` stops the
	regrouping, at the cost of a pass over the autograd graph each step.
	"""

	if devices == 1:
		return 'auto'
	if resume and devices > 2:
		return DDPStrategy(find_unused_parameters=True)
	return 'ddp'


def fit(model, training_data, X_valid, y_valid, X_ctl_valid=None,
	max_epochs=50, early_stopping=None, dtype='float32', accelerator='auto',
	devices=1, verbose=False, progress_bar=None, resume=False, **kwargs):
	"""Train a Cherimoya model and write its checkpoints and metrics.

	Four files are written next to ``model.name``: ``{name}.torch``, the
	EMA weights from the epoch with the highest mean validation count
	Pearson; ``{name}.final.torch``, the EMA weights at the end of
	training; ``{name}.log``, one tab-separated row per epoch of training
	and validation measures; and ``{name}.detailed.log``, the same with
	one profile Pearson, count Pearson, AUROC and AUPRC column per signal
	group. The validation measures that use negatives are NaN unless
	``labels_valid`` (see :class:`CherimoyaModule`) marks some examples as
	negatives. The folder of ``model.name`` is created if it does not exist.

	A ``RuntimeError`` is raised if the model predicts NaN or infinite counts
	in a validation pass, and a ``ValueError`` if the validation signal has
	such values. If the process receives SIGTERM, training stops after the
	current step and ``SystemExit`` is raised with code 143. With several
	devices this holds when the first process alone receives it; Lightning can
	hang when the others do too.

	With ``resume=True`` a fifth file, ``{name}.resume.ckpt``, is rewritten
	at the end of every epoch and removed when the run finishes. It is not
	a model file and ``Cherimoya.load`` does not read it. If it exists when
	``fit`` is called, training continues from the epoch it was written at.

	Parameters
	----------
	model: Cherimoya
		The model to train.

	training_data: PeakNegativeSampler
		The training dataset.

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

	resume: bool, optional
		Whether to write ``{name}.resume.ckpt`` after every epoch and to
		continue from it when it exists. A run that dies is continued by
		calling `fit` again with the same arguments. Settings that shape
		the training must match the run that wrote the file, or a
		``ValueError`` names the ones that differ. An epoch in progress when
		the run died is repeated from its start. On a CPU with one, two or
		four devices the resumed run ends with the weights of one that did
		not die; on a GPU it differs by about as much as two uninterrupted
		runs do. On more than two devices DDP is kept from regrouping its
		gradient buckets (``find_unused_parameters``), which changed the
		step time by 0 to 2% on four GPUs for a 128-filter model. The number
		of devices is not recorded; a run resumed on a different number
		ends nearer the original run than one on the new number, but
		identical to neither. Default is False, which writes only the files
		above.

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

	loss_balance = (model.lw0, model.lw1)
	requires_grad = [weight.requires_grad for weight in loss_balance]

	module = CherimoyaModule(model, training_data, X_valid, y_valid,
		X_ctl_valid=X_ctl_valid, verbose=verbose, **kwargs)

	if len(X_valid) == 0:
		raise ValueError("The validation set is empty, so no checkpoint could "
			"be chosen.")

	if len(training_data) < module.batch_size:
		raise ValueError("The training set has {} examples, fewer than one "
			"batch of {}, so no training step could be taken.".format(
				len(training_data), module.batch_size))

	n_peaks = int((module.labels_valid == 1).sum())
	if n_peaks < 3:
		warnings.warn("The validation set has {} peaks. The best epoch is chosen "
			"by a correlation across them, which needs at least 3 to be "
			"meaningful.".format(n_peaks))

	name = model.name
	module.final_checkpoint = "{}.final.torch".format(name)
	directory = os.path.dirname(name) or os.getcwd()
	os.makedirs(directory, exist_ok=True)

	checkpoint = ModelCheckpoint(dirpath=directory,
		filename=os.path.basename(name), monitor='valid_count_pearson',
		mode='max', save_weights_only=True, save_on_train_epoch_end=True,
		enable_version_counter=False)
	checkpoint.FILE_EXTENSION = ".torch"

	callbacks = [checkpoint]

	resume_file = "{}{}".format(name, _RESUME_SUFFIX)
	if resume:
		callbacks.append(_ResumeCheckpoint(dirpath=directory,
			filename="{}.resume".format(os.path.basename(name)),
			save_top_k=1, every_n_epochs=1, save_on_train_epoch_end=True,
			enable_version_counter=False))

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
				devices=devices, strategy=_strategy(devices, resume),
				precision=_PRECISION[dtype], max_epochs=max_epochs,
				logger=False, callbacks=callbacks,
				plugins=[_CherimoyaCheckpointIO()], benchmark=True,
				inference_mode=False, num_sanity_val_steps=0,
				use_distributed_sampler=False,
				enable_progress_bar=verbose and _show_progress_bar(progress_bar),
				enable_model_summary=False, default_root_dir=directory)
			trainer.fit(module, ckpt_path=resume_file if resume
				and os.path.exists(resume_file) else None)
	except (SIGTERMException, RuntimeError) as exception:
		# A scheduler also stops the data loader's workers, for which PyTorch
		# raises a RuntimeError, often before Lightning stops the training.
		if (isinstance(exception, RuntimeError)
			and not (module._trainer and module.trainer.received_sigterm)):
			raise

		if module.global_rank == 0:
			print("Training was stopped by SIGTERM before it finished.{}".format(
				" Run the same command again to continue from {}.".format(
				resume_file) if resume and os.path.exists(resume_file) else ""),
				file=sys.stderr)

		# Lightning's exception has no exit code, so the process would exit 0.
		raise SystemExit(143) from exception
	finally:
		# Fixed loss weights turn these off for this fit alone.
		for weight, value in zip(loss_balance, requires_grad):
			weight.requires_grad = value

		for logger, level in zip(loggers, levels):
			logger.setLevel(level)

	# A run of one epoch does not write the file.
	if resume and trainer.is_global_zero and os.path.exists(resume_file):
		os.remove(resume_file)

	return trainer
