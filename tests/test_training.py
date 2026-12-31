# test_training.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

import contextlib
import gc
import os
import signal
import threading
import time
import warnings

from concurrent.futures import ThreadPoolExecutor

import numpy
import pandas
import pytest
import torch

from torch.optim import Muon
from torch.optim.lr_scheduler import (LinearLR, CosineAnnealingLR, ConstantLR,
	SequentialLR)

from tangermeme.predict import predict

from bpnetlite.losses import MNLLLoss

from cherimoya import Cherimoya, EMA
from cherimoya.cherimoya import _group_depths
from cherimoya.io import PeakNegativeSampler, channel_permutation_from_groups
from cherimoya.io import _to_float
from cherimoya.losses import _mixture_loss
from cherimoya.performance import calculate_performance_measures
from cherimoya.training import fit
from cherimoya.training import _split_parameters
from cherimoya.training import _shard_bounds
from cherimoya.training import _strategy
from cherimoya.training import _ThreadedLoader
from cherimoya.training import CherimoyaModule


torch.manual_seed(0)


BATCH_SIZE = 4

LOG_NAMES = {'train_profile_mnll': 'Training MNLL',
	'train_count_mse': 'Training Count MSE',
	'valid_profile_mnll': 'Validation MNLL',
	'valid_count_mse': 'Validation Count MSE',
	'valid_profile_pearson': 'Validation Profile Pearson',
	'valid_count_pearson': 'Validation Count Pearson'}
LOG_COLUMNS = ["Epoch", "Iteration", "Training Time", "Validation Time",
	"Training MNLL", "Training Count MSE", "Validation MNLL",
	"Validation Profile Pearson", "Validation Count Pearson",
	"Validation Count MSE", "Validation Count Pearson (Peaks+Negatives)",
	"Validation Count MSE (Peaks+Negatives)", "Validation AUROC",
	"Validation AUPRC", "Saved?"]
N_WARMUP_STEPS = 3
N_DECAY_STEPS = 5
LR = dict(muon_lr=0.025, muon_wd=0.03, adam_lr=1e-3, adam_wd=0.0,
	lw_lr=1e-3, lw_wd=0.0, lw_momentum=0.9)


def _model(signal_groups, n_controls=0):
	return Cherimoya(n_filters=8, n_layers=2, signal_groups=signal_groups,
		n_control_tracks=n_controls, verbose=False, compile=False,
		random_state=0)


def _data(signal_groups, counts, n_controls=0):
	"""A training sampler and a validation set for a tiny model.

	12 peaks at negative ratio 0.5 give 18 examples per epoch: four full
	batches of 4 and a partial batch of 2, which both paths must drop.
	`counts` is the largest count in the signal; small counts give a small
	MNLL and hence a small `lw0` gradient, which freezes the Kendall
	weights after the first epoch. Control tracks, when asked for, hold
	values bf16 cannot represent exactly, so that casting them shows.
	"""

	model = _model(signal_groups)
	n_out = sum(signal_groups)
	L = 46 + 2 * model.trimming + 8
	out_L = L - 2 * model.trimming

	g = torch.Generator().manual_seed(0)

	def one_hot(n):
		idx = torch.randint(0, 4, (n, L), generator=g)
		return torch.nn.functional.one_hot(idx, 4).permute(0, 2, 1).float()

	def signal(n):
		return torch.randint(0, counts + 1, (n, n_out, out_L),
			generator=g).float()

	peak_sequences, peak_signals = one_hot(12), signal(12)
	negative_sequences, negative_signals = one_hot(6), signal(6)
	X_valid = one_hot(7)[:, :, 2:-2]
	y_valid = signal(7)[:, :, 2:-2]

	def controls(n):
		return (torch.rand(n, n_controls, L, generator=g) * 3 if n_controls
			else None)

	peak_controls, negative_controls = controls(12), controls(6)
	X_ctl_valid = controls(7)
	if X_ctl_valid is not None:
		X_ctl_valid = X_ctl_valid[:, :, 2:-2]

	sampler = PeakNegativeSampler(peak_sequences=peak_sequences,
		peak_signals=peak_signals, negative_sequences=negative_sequences,
		negative_signals=negative_signals, peak_controls=peak_controls,
		negative_controls=negative_controls, in_window=L - 4,
		out_window=out_L - 4, max_jitter=2, negative_ratio=0.5,
		reverse_complement=True, random_state=0,
		signal_perm=channel_permutation_from_groups(signal_groups))

	return sampler, X_valid, y_valid, X_ctl_valid


def _reference_fit(model, training_data, X_valid, y_valid, X_ctl_valid,
	max_epochs, loss_weights=None, dtype='float32'):
	"""The training and validation loop `Cherimoya.fit` ran before the move
	to Lightning, kept here as the thing the Lightning module must match.
	Checkpointing and log files are left out; everything that touches a
	weight or a logged number is as it was."""

	if loss_weights is not None:
		model.lw0.requires_grad = False
		model.lw1.requires_grad = False

	muon_params, adam_params, lw_params = _split_parameters(model)

	muon_optimizer = Muon(muon_params, lr=LR['muon_lr'],
		weight_decay=LR['muon_wd'])
	muon_scheduler = SequentialLR(muon_optimizer, schedulers=[
		LinearLR(muon_optimizer, start_factor=0.01,
			total_iters=N_WARMUP_STEPS),
		CosineAnnealingLR(muon_optimizer, T_max=N_DECAY_STEPS, eta_min=1e-5)],
		milestones=[N_WARMUP_STEPS])

	adam_optimizer = torch.optim.AdamW(adam_params, lr=LR['adam_lr'],
		weight_decay=LR['adam_wd'])
	adam_scheduler = SequentialLR(adam_optimizer, schedulers=[
		LinearLR(adam_optimizer, start_factor=0.01,
			total_iters=N_WARMUP_STEPS),
		CosineAnnealingLR(adam_optimizer, T_max=N_DECAY_STEPS, eta_min=1e-5)],
		milestones=[N_WARMUP_STEPS])

	lw_optimizer = torch.optim.SGD(lw_params, lr=LR['lw_lr'],
		weight_decay=LR['lw_wd'], momentum=LR['lw_momentum'])
	lw_scheduler = SequentialLR(lw_optimizer, schedulers=[
		LinearLR(lw_optimizer, start_factor=0.01, total_iters=N_WARMUP_STEPS),
		ConstantLR(lw_optimizer, factor=1.0, total_iters=1)],
		milestones=[N_WARMUP_STEPS])

	loader = torch.utils.data.DataLoader(training_data, batch_size=BATCH_SIZE)
	ema = EMA(model, decay=0.999)
	dtype = getattr(torch, dtype)
	rows, frozen_after = [], None

	for epoch in range(max_epochs):
		profile_loss_sum, count_loss_sum, n_batches = 0.0, 0.0, 0

		for data in loader:
			X, y = data[0], data[-2]
			X_ctl = data[1] if len(data) == 4 else None
			if X.shape[0] != BATCH_SIZE:
				continue

			X = X.float()
			muon_optimizer.zero_grad()
			adam_optimizer.zero_grad()
			lw_optimizer.zero_grad()
			model.train()

			with torch.autocast(device_type='cpu', dtype=dtype):
				y_hat_logits, y_hat_logcounts = model(X, X_ctl)
			profile_loss, count_loss = _mixture_loss(y, y_hat_logits.float(),
				y_hat_logcounts.float(), signal_groups=model.signal_groups)

			if loss_weights is None:
				w0 = (1.0 / (2.0 * model.lw0 ** 2))
				w1 = (1.0 / (2.0 * model.lw1 ** 2))
				loss = ((w0 * profile_loss).sum() + (w1 * count_loss).sum())

				if model.lw0.requires_grad == True:
					loss += (torch.log(model.lw0) ** 2).sum()
					loss += (torch.log(model.lw1) ** 2).sum()
			else:
				w0, w1 = loss_weights
				depths = _group_depths(y, model.signal_groups)
				loss = ((w0 * profile_loss / depths).sum()
					+ (w1 * count_loss).sum())

			loss.backward()

			muon_optimizer.step()
			adam_optimizer.step()
			lw_optimizer.step()

			muon_scheduler.step()
			adam_scheduler.step()
			lw_scheduler.step()

			ema.update(model)

			profile_loss_sum = profile_loss_sum + profile_loss.mean().detach()
			count_loss_sum = count_loss_sum + count_loss.mean().detach()
			n_batches += 1

		if (loss_weights is None and model.lw0.requires_grad == True
			and model.lw0.grad is not None
			and torch.abs(model.lw0.grad).mean() < 1):
			model.lw0.requires_grad = False
			model.lw1.requires_grad = False
			frozen_after = epoch

		with torch.no_grad():
			model.eval()
			ema.apply_shadow(model)

			y_hat_logits, y_hat_logcounts = predict(model, X_valid,
				args=None if X_ctl_valid is None else (X_ctl_valid,),
				batch_size=BATCH_SIZE, dtype=dtype, device='cpu')
			valid_profile_loss, valid_count_loss = _mixture_loss(y_valid,
				y_hat_logits, y_hat_logcounts,
				signal_groups=model.signal_groups)
			measures = calculate_performance_measures(y_hat_logits, y_valid,
				y_hat_logcounts, measures=['profile_pearson', 'count_pearson'],
				signal_groups=model.signal_groups)

			valid_profile_corr = numpy.nan_to_num(measures['profile_pearson'])
			valid_count_per_group = numpy.nan_to_num(measures['count_pearson'])

			per_group_profile_corr, offset = [], 0
			for g in model.signal_groups:
				chunk = valid_profile_corr[:, offset:offset+g]
				per_group_profile_corr.append(float(chunk.mean()))
				offset += g

			rows.append({
				'train_profile_mnll': (profile_loss_sum / n_batches).item(),
				'train_count_mse': (count_loss_sum / n_batches).item(),
				'valid_profile_mnll': valid_profile_loss.mean().item(),
				'valid_count_mse': valid_count_loss.mean().item(),
				'valid_profile_pearson': float(numpy.mean(
					per_group_profile_corr)),
				'valid_count_pearson': float(valid_count_per_group.mean()),
			})

			ema.restore(model)

	return ema, rows, frozen_after


def _lightning_fit(tmp_path, model, training_data, X_valid, y_valid,
	max_epochs, loss_weights=None, dtype='float32', X_ctl_valid=None):
	model.name = str(tmp_path / "lit")
	trainer = fit(model, training_data, X_valid, y_valid,
		X_ctl_valid=X_ctl_valid,
		max_epochs=max_epochs, dtype=dtype, accelerator='cpu', devices=1,
		batch_size=BATCH_SIZE, num_workers=0, n_warmup_steps=N_WARMUP_STEPS,
		n_decay_steps=N_DECAY_STEPS, loss_weights=loss_weights, **LR)
	return trainer.lightning_module


@pytest.mark.parametrize(
	"signal_groups,counts,loss_weights,freezes,dtype,n_controls", [
	([1], 4, None, False, 'float32', 0),
	([1, 2], 4, None, False, 'float32', 0),
	([1], 0, None, True, 'float32', 0),
	([1, 2], 4, (1.333, 0.274), False, 'float32', 0),
	([1, 2], 4, (1.333, 0.274), False, 'float32', 2),
	([1, 2], 4, None, False, 'bfloat16', 0),
	([1, 2], 4, (1.333, 0.274), False, 'bfloat16', 2),
])
def test_lightning_matches_the_reference_loop_bitwise_on_cpu(tmp_path,
	signal_groups, counts, loss_weights, freezes, dtype, n_controls):
	max_epochs = 3

	ref_model = _model(signal_groups, n_controls)
	lit_model = _model(signal_groups, n_controls)
	for (name, p), q in zip(ref_model.named_parameters(),
			lit_model.parameters()):
		assert torch.equal(p, q), name

	ref_data, X_valid, y_valid, X_ctl_valid = _data(signal_groups, counts,
		n_controls)
	lit_data, _, _, _ = _data(signal_groups, counts, n_controls)

	ema, rows, frozen_after = _reference_fit(ref_model, ref_data, X_valid,
		y_valid, X_ctl_valid, max_epochs, loss_weights=loss_weights,
		dtype=dtype)
	module = _lightning_fit(tmp_path, lit_model, lit_data, X_valid, y_valid,
		max_epochs, loss_weights=loss_weights, dtype=dtype,
		X_ctl_valid=X_ctl_valid)

	assert (frozen_after is not None) == freezes
	assert module._lw_frozen == (freezes or loss_weights is not None)
	if loss_weights is not None:
		assert torch.equal(module.model.lw0, torch.ones(len(signal_groups)))
		assert torch.equal(module.model.lw1, torch.ones(len(signal_groups)))

	assert module.ema.shadow.keys() == ema.shadow.keys()
	for name, value in ema.shadow.items():
		assert torch.equal(module.ema.shadow[name], value), name
	for name, p in ref_model.named_parameters():
		live = module.ema._backup.get(name, dict(
			module.model.named_parameters())[name])
		assert torch.equal(live, p), name

	log = pandas.read_csv(tmp_path / "lit.log", sep="\t",
		float_precision='round_trip')
	assert len(log) == max_epochs
	for epoch, row in enumerate(rows):
		for key, value in row.items():
			logged = numpy.float32(log[LOG_NAMES[key]].iloc[epoch])
			assert logged == numpy.float32(value), (epoch, key)
		assert log['Iteration'].iloc[epoch] == 4 * (epoch + 1)
		assert log['Epoch'].iloc[epoch] == epoch


@pytest.mark.parametrize("dtype,expected", [('float32', torch.float32),
	('bfloat16', torch.bfloat16)])
def test_validation_casts_inputs_to_the_training_dtype(tmp_path, dtype,
	expected):
	"""The loop this replaces validated through `tangermeme.predict`, which
	casts the sequences and the controls to `dtype`. Under autocast the
	cast rarely changes an output, so the bitwise test above cannot pin
	it; this checks what reaches the model."""

	training_data, X_valid, y_valid, X_ctl_valid = _data([1], 4, n_controls=2)
	model = _model([1], n_controls=2)

	seen = []
	forward = model.forward

	def spy(X, X_ctl=None):
		if not torch.is_grad_enabled():
			seen.append((X.dtype, X_ctl.dtype))
		return forward(X, X_ctl)

	model.forward = spy
	_lightning_fit(tmp_path, model, training_data, X_valid, y_valid,
		max_epochs=1, dtype=dtype, X_ctl_valid=X_ctl_valid)

	assert seen and set(seen) == {(expected, expected)}


def _assert_same_payload(a, b):
	assert a.keys() == b.keys() == {'config', 'state_dict'}
	assert a['config'] == b['config']
	assert type(a['state_dict']) is type(b['state_dict'])
	assert list(a['state_dict']) == list(b['state_dict'])
	for key in a['state_dict']:
		assert torch.equal(a['state_dict'][key], b['state_dict'][key]), key
	assert a['state_dict']._metadata == b['state_dict']._metadata


@pytest.mark.parametrize("n_controls", [0, 2])
def test_fit_writes_the_best_and_final_ema_checkpoints(tmp_path, monkeypatch,
	n_controls):
	"""Training writes its checkpoints through Lightning, and the files must
	be exactly what `Cherimoya.save` writes for the EMA weights -- the same
	config, keys, tensors and state-dict metadata -- so that nothing about
	saving or loading changes for anyone reading them."""

	shadows = []
	epoch_end = CherimoyaModule.on_train_epoch_end

	def record(self):
		shadows.append({k: v.clone() for k, v in self.ema.shadow.items()})
		epoch_end(self)

	monkeypatch.setattr(CherimoyaModule, "on_train_epoch_end", record)

	signal_groups = [1, 2]
	training_data, X_valid, y_valid, X_ctl_valid = _data(signal_groups, 4,
		n_controls)
	module = _lightning_fit(tmp_path, _model(signal_groups, n_controls),
		training_data, X_valid, y_valid, max_epochs=3,
		X_ctl_valid=X_ctl_valid)

	module.model.save(str(tmp_path / "reference.torch"))
	reference = torch.load(tmp_path / "reference.torch", weights_only=True)

	final = torch.load(tmp_path / "lit.final.torch", weights_only=True)
	_assert_same_payload(final, reference)

	log = pandas.read_csv(tmp_path / "lit.log", sep="\t")
	assert bool(log['Saved?'].iloc[0])

	best = torch.load(tmp_path / "lit.torch", weights_only=True)
	if bool(log['Saved?'].iloc[-1]):
		_assert_same_payload(best, reference)
	else:
		assert best['config'] == reference['config']
		assert best['state_dict']._metadata == reference['state_dict']._metadata

	saved = numpy.flatnonzero(log['Saved?'].astype(bool))[-1]
	best_model = Cherimoya.load(str(tmp_path / "lit.torch"), compile=False)
	parameters = dict(best_model.named_parameters())
	for name, value in shadows[saved].items():
		assert torch.equal(parameters[name], value), name

	for filename in ("lit.torch", "lit.final.torch"):
		model = Cherimoya.load(str(tmp_path / filename), compile=False)
		assert model.signal_groups == signal_groups
		assert model.n_control_tracks == n_controls


def test_fit_writes_the_training_logs_in_their_format(tmp_path):
	"""`{name}.log` and `{name}.detailed.log` keep the columns and layout
	they have always had: tab-separated, the summary columns in order, and
	the detailed log adding one ProfilePearson, CountPearson, AUROC and
	AUPRC column per signal group. Without negatives the columns that need
	them are empty, which pandas reads as NaN. Nothing else is written beside the checkpoints."""

	signal_groups = [1, 2]
	training_data, X_valid, y_valid, _ = _data(signal_groups, 4)
	_lightning_fit(tmp_path, _model(signal_groups), training_data, X_valid,
		y_valid, max_epochs=2)

	summary = (tmp_path / "lit.log").read_text().splitlines()
	detailed = (tmp_path / "lit.detailed.log").read_text().splitlines()
	assert summary[0].split("\t") == LOG_COLUMNS
	assert detailed[0].split("\t") == LOG_COLUMNS + ["ProfilePearson_g0",
		"ProfilePearson_g1", "CountPearson_g0", "CountPearson_g1",
		"AUROC_g0", "AUROC_g1", "AUPRC_g0", "AUPRC_g1"]
	assert len(summary) == len(detailed) == 3
	assert summary[1].split("\t")[10:] == ["", "", "", "", "True"]
	for line_s, line_d in zip(summary[1:], detailed[1:]):
		assert line_d.split("\t")[:len(LOG_COLUMNS)] == line_s.split("\t")

	assert sorted(p.name for p in tmp_path.iterdir()) == ["lit.detailed.log",
		"lit.final.torch", "lit.log", "lit.torch"]


@pytest.mark.parametrize("signal_groups", [[1], [1, 2]])
def test_validation_negatives_add_measures_and_leave_the_rest(tmp_path,
	signal_groups):
	"""Negatives among the validation rows leave every peak-only log column
	as it was without them, and the four columns that use them match the
	measures computed from the final EMA weights."""

	from sklearn.metrics import average_precision_score
	from sklearn.metrics import roc_auc_score

	training_data, X_valid, y_valid, _ = _data(signal_groups, 4)
	g = torch.Generator().manual_seed(1)
	X_neg = X_valid[torch.randperm(len(X_valid), generator=g)[:5]].flip(-1)
	y_neg = torch.randint(0, 2, (5, *y_valid.shape[1:]), generator=g).float()

	order = torch.randperm(12, generator=g)
	X_all = torch.cat([X_valid, X_neg])[order]
	y_all = torch.cat([y_valid, y_neg])[order]
	labels = torch.cat([torch.ones(7), torch.zeros(5)])[order]

	logs = {}
	for name, X, y, kwargs in [("peaks", X_valid, y_valid, {}),
		("all", X_all, y_all, {"labels_valid": labels})]:
		model = _model(signal_groups)
		model.name = str(tmp_path / name)
		fit(model, training_data, X, y, max_epochs=2, accelerator='cpu',
			batch_size=BATCH_SIZE, num_workers=0, **kwargs)
		logs[name] = pandas.read_csv(tmp_path / "{}.log".format(name),
			sep="\t")

	peak_columns = LOG_COLUMNS[4:10] + ["Saved?"]
	pandas.testing.assert_frame_equal(logs["peaks"][peak_columns],
		logs["all"][peak_columns])
	assert logs["peaks"][LOG_COLUMNS[10:14]].isna().all().all()

	model = Cherimoya.load(str(tmp_path / "all.final.torch"), device='cpu')
	_, y_hat_logcounts = predict(model, X_all, batch_size=BATCH_SIZE,
		device='cpu')

	ends = numpy.cumsum([0] + signal_groups)
	observed = torch.stack([y_all[:, a:b].sum(dim=(1, 2))
		for a, b in zip(ends[:-1], ends[1:])], dim=1)
	target = torch.log(observed + 1)

	expected = [
		numpy.mean([numpy.corrcoef(target[:, i], y_hat_logcounts[:, i])[0, 1]
			for i in range(len(signal_groups))]),
		((target - y_hat_logcounts) ** 2).mean().item(),
		numpy.mean([roc_auc_score(labels, y_hat_logcounts[:, i])
			for i in range(len(signal_groups))]),
		numpy.mean([average_precision_score(labels, y_hat_logcounts[:, i])
			for i in range(len(signal_groups))]),
	]

	last = logs["all"][LOG_COLUMNS[10:14]].iloc[-1].to_numpy()
	numpy.testing.assert_allclose(last, expected, rtol=1e-4, atol=1e-5)


def test_early_stopping_ends_the_run(tmp_path):
	training_data, X_valid, y_valid, _ = _data([1], 4)
	model = _model([1])
	model.name = str(tmp_path / "early")

	trainer = fit(model, training_data, X_valid, torch.zeros_like(y_valid),
		max_epochs=10, early_stopping=2, accelerator='cpu',
		batch_size=BATCH_SIZE, num_workers=0)

	log = pandas.read_csv(tmp_path / "early.log", sep="\t")
	assert len(log) == 3
	assert list(log['Saved?']) == [True, False, False]
	assert trainer.current_epoch == 3


@pytest.mark.parametrize("loss_weights", [None, (1.333, 0.274)])
def test_fit_does_not_warn_about_the_scheduler_order(tmp_path, loss_weights):
	"""With fixed `loss_weights` the `lw` optimizer never steps, so stepping
	its schedule made PyTorch warn that a scheduler stepped before its
	optimizer."""

	training_data, X_valid, y_valid, _ = _data([1, 2], 4)
	with warnings.catch_warnings(record=True) as caught:
		warnings.simplefilter("always")
		_lightning_fit(tmp_path, _model([1, 2]), training_data, X_valid,
			y_valid, max_epochs=1, loss_weights=loss_weights)

	messages = [str(w.message) for w in caught]
	assert not [m for m in messages if "lr_scheduler.step()" in m]


def test_fit_refuses_a_training_set_smaller_than_one_batch(tmp_path):
	training_data, X_valid, y_valid, _ = _data([1], 4)
	model = _model([1])
	model.name = str(tmp_path / "small")

	with pytest.raises(ValueError, match="fewer than one batch"):
		fit(model, training_data, X_valid, y_valid, accelerator='cpu',
			batch_size=64, num_workers=0)


def test_fit_rejects_an_unknown_dtype(tmp_path):
	training_data, X_valid, y_valid, _ = _data([1], 4)
	with pytest.raises(ValueError, match="dtype"):
		fit(_model([1]), training_data, X_valid, y_valid, dtype='float64',
			accelerator='cpu', batch_size=BATCH_SIZE)


@pytest.mark.parametrize("n,world_size", [(7, 1), (7, 2), (7, 3), (8, 4),
	(2, 4)])
def test_validation_shards_cover_every_row_once(n, world_size):
	rows = []
	for rank in range(world_size):
		start, stop = _shard_bounds(n, rank, world_size)
		rows.extend(range(start, stop))
	assert rows == list(range(n))


@pytest.mark.parametrize("world_size,expected", [(1, True), (2, False)])
def test_setup_turns_off_dynamo_ddp_graph_splitting_under_ddp(world_size,
	expected):
	"""Under DDP, torch.compile splits the graph at DDP's gradient buckets
	(`torch._dynamo.config.optimize_ddp`). With the model's CUDA-graph
	compile mode, that path failed when one rank recompiled for a
	validation batch of its own size, and the other ranks waited on it until
	the NCCL timeout. Training on several devices turns it off; one device
	leaves the setting alone.

	The setting is patched with torch's own `config.patch`: since pytest
	9.2.0, `monkeypatch.undo()` deletes a setting that the config module
	serves from `__getattr__` rather than restoring it."""

	import torch._dynamo

	training_data, X_valid, y_valid, _ = _data([1], 4)
	module = CherimoyaModule(_model([1]), training_data, X_valid, y_valid)
	module._trainer = _fake_trainer(world_size)
	with torch._dynamo.config.patch(optimize_ddp=True):
		module.setup("fit")
		assert torch._dynamo.config.optimize_ddp is expected


def _fake_trainer(world_size, rank_zero_value=None):
	"""A stand-in for the trainer `setup` reads. Its `broadcast` returns
	`rank_zero_value`, as if rank 0 held it, or the value passed."""

	import types

	def broadcast(obj, src=0):
		return obj if rank_zero_value is None else rank_zero_value

	return types.SimpleNamespace(world_size=world_size,
		strategy=types.SimpleNamespace(broadcast=broadcast))


def test_setup_gives_every_rank_the_first_rank_s_sampler_seed():
	"""An unseeded sampler draws its own seed on each rank, so each would
	take its slice of a different epoch and some peaks would be seen twice
	and others never. Under DDP the first rank's seed is used everywhere."""

	training_data, X_valid, y_valid, _ = _data([1], 4)
	training_data._base_seed = 99
	module = CherimoyaModule(_model([1]), training_data, X_valid, y_valid)
	module._trainer = _fake_trainer(2, rank_zero_value=1234)
	module.setup("fit")

	assert training_data._base_seed == 1234


def test_setup_refuses_fewer_validation_examples_than_devices():
	training_data, X_valid, y_valid, _ = _data([1], 4)
	module = CherimoyaModule(_model([1]), training_data, X_valid, y_valid)
	module._trainer = _fake_trainer(len(X_valid) + 1)

	with pytest.raises(ValueError, match="fewer than the 8 devices"):
		module.setup("fit")


def test_fit_refuses_an_empty_validation_set(tmp_path):
	training_data, X_valid, y_valid, _ = _data([1], 4)
	model = _model([1])
	model.name = str(tmp_path / "empty")

	with pytest.raises(ValueError, match="validation set is empty"):
		fit(model, training_data, X_valid[:0], y_valid[:0], accelerator='cpu',
			batch_size=BATCH_SIZE, num_workers=0)


@pytest.mark.cuda
def test_checkpoints_record_the_training_device(tmp_path):
	"""The loop this replaces saved both checkpoints from the model on the
	GPU, so the files' tensors were stored as CUDA tensors, which is what
	`torch.load` without a `map_location` hands back. Lightning moves the
	model to the CPU when fitting ends, so the final checkpoint has to be
	written before that for the file to be the same."""

	training_data, X_valid, y_valid, _ = _data([1], 4)
	model = Cherimoya(n_filters=16, n_layers=2, signal_groups=[1],
		verbose=False, compile=False, random_state=0)
	model.name = str(tmp_path / "gpu")
	fit(model, training_data, X_valid, y_valid, max_epochs=1,
		accelerator='gpu', devices=1, batch_size=BATCH_SIZE, num_workers=0)

	for filename in ("gpu.torch", "gpu.final.torch"):
		locations = set()

		def record(storage, location):
			locations.add(location)
			return storage

		torch.load(tmp_path / filename, map_location=record, weights_only=True)
		assert locations == {"cuda:0"}, filename


def test_verbose_prints_the_epoch_table(tmp_path, capsys):
	"""`verbose` prints the table the training log always printed: its header,
	then one row per epoch, the rows `{name}.log` records."""

	training_data, X_valid, y_valid, _ = _data([1, 2], 4)
	model = _model([1, 2])
	model.name = str(tmp_path / "table")
	fit(model, training_data, X_valid, y_valid, max_epochs=2, accelerator='cpu',
		batch_size=BATCH_SIZE, num_workers=0, verbose=True, progress_bar=False)

	lines = capsys.readouterr().out.splitlines()
	start = lines.index("\t".join(LOG_COLUMNS))
	rows = [line.split("\t") for line in lines[start + 1:]
		if line.count("\t") == len(LOG_COLUMNS) - 1]
	assert len(rows) == 2

	log = pandas.read_csv(tmp_path / "table.log", sep="\t", dtype=str)
	for epoch, row in enumerate(rows):
		assert row[0] == log['Epoch'][epoch] == str(epoch)
		assert row[1] == log['Iteration'][epoch]
		assert float(row[4]) == pytest.approx(float(log['Training MNLL'][epoch]),
			abs=1e-4)
		assert row[8] == log['Validation Count Pearson'][epoch]
		assert row[-1] == log['Saved?'][epoch]


def test_quiet_without_verbose(tmp_path, capsys):
	training_data, X_valid, y_valid, _ = _data([1], 4)
	model = _model([1])
	model.name = str(tmp_path / "quiet")
	fit(model, training_data, X_valid, y_valid, max_epochs=1, accelerator='cpu',
		batch_size=BATCH_SIZE, num_workers=0)

	assert "Validation Count Pearson" not in capsys.readouterr().out


@pytest.mark.parametrize("progress_bar,expected", [(True, True),
	(False, False)])
def test_progress_bar_can_be_forced(tmp_path, progress_bar, expected):
	training_data, X_valid, y_valid, _ = _data([1], 4)
	model = _model([1])
	model.name = str(tmp_path / "bar")
	trainer = fit(model, training_data, X_valid, y_valid, max_epochs=1,
		accelerator='cpu', batch_size=BATCH_SIZE, num_workers=0, verbose=True,
		progress_bar=progress_bar)

	assert (trainer.progress_bar_callback is not None) is expected


def test_progress_bar_by_default_only_for_a_terminal_or_a_notebook(
	monkeypatch):
	"""A bar redirected to a file writes a redraw per step, so by default it
	is drawn only when someone is watching: a terminal or a Jupyter kernel.
	Under pytest stdout is captured, which is neither."""

	import sys
	from cherimoya.training import _show_progress_bar

	monkeypatch.delitem(sys.modules, 'ipykernel', raising=False)
	assert _show_progress_bar(None) is False

	monkeypatch.setitem(sys.modules, 'ipykernel', object())
	assert _show_progress_bar(None) is True



def test_decay_spans_the_run_by_default(tmp_path):
	"""Without `n_decay_steps` the cosine covers the steps after warmup,
	10 here (three epochs of four full batches, less two of warmup), rather
	than one step, past which it would climb back to the full rate."""

	training_data, X_valid, y_valid, _ = _data([1], 4)
	model = _model([1])
	model.name = str(tmp_path / "decay")
	trainer = fit(model, training_data, X_valid, y_valid, max_epochs=3,
		accelerator='cpu', batch_size=BATCH_SIZE, num_workers=0,
		n_warmup_steps=2)

	for scheduler in trainer.lightning_module.lr_schedulers()[:2]:
		assert scheduler._schedulers[1].T_max == 10


# --------- optimizer routing ---------------------------------------------

def _routing(model):
	"""Return (name -> buckets) plus the raw lists, for readable asserts."""

	from cherimoya.training import _split_parameters

	muon, adam, lw = _split_parameters(model)
	by_id = {}
	for bucket, params in (('muon', muon), ('adam', adam), ('lw', lw)):
		for p in params:
			by_id.setdefault(id(p), []).append(bucket)

	names = {}
	for name, p in model.named_parameters():
		names[name] = by_id.get(id(p), [])

	return names, muon, adam, lw


@pytest.fixture
def routed_model():
	import torch
	from cherimoya import Cherimoya

	torch.manual_seed(0)
	return Cherimoya(n_filters=16, n_layers=3, signal_groups=[1, 2],
		n_control_tracks=2, verbose=False)


def test_optimizer_routes_projection_weights_to_muon(routed_model):
	"""The MLP projections inside each block are what Muon is for."""

	names, muon, adam, lw = _routing(routed_model)

	projections = [n for n in names
		if n.endswith('linear1.weight') or n.endswith('linear2.weight')]
	assert len(projections) == 6, "expected 2 projections per block"

	for name in projections:
		assert names[name] == ['muon'], f"{name} -> {names[name]}"


def test_optimizer_routes_depthwise_conv_weight_to_adamw(routed_model):
	"""``conv_weight`` is 2D and matches "weight", so it would land in
	Muon without the explicit exclusion. It sits on the depth-wise path
	rather than being a projection matmul, so it belongs in AdamW. The
	exclusion is a substring test, which is what lets it keep working
	now that the parameter lives on the ``conv`` submodule."""

	names, muon, adam, lw = _routing(routed_model)

	conv = [n for n in names if n.endswith('conv_weight')]
	assert len(conv) == 3, f"expected one per block, got {conv}"

	for name in conv:
		assert names[name] == ['adam'], f"{name} -> {names[name]}"


def test_optimizer_routes_loss_balancing_weights_to_sgd(routed_model):
	"""lw0/lw1 are matched by exact name, not by shape."""

	names, muon, adam, lw = _routing(routed_model)

	assert names.get('lw0') == ['lw']
	assert names.get('lw1') == ['lw']
	assert len(lw) == 2


def test_optimizer_routes_output_head_to_adamw(routed_model):
	"""``linear.weight`` is the output head and is excluded by exact
	name, so it must not be swept into Muon with the projections."""

	names, _, _, _ = _routing(routed_model)

	assert names['linear.weight'] == ['adam']


def test_optimizer_routing_assigns_every_parameter_exactly_once(routed_model):
	"""The three buckets must partition the parameters -- no parameter
	trained by two optimizers, and none left untrained."""

	names, muon, adam, lw = _routing(routed_model)

	duplicated = {n: b for n, b in names.items() if len(b) > 1}
	assert not duplicated, f"parameters in more than one optimizer: {duplicated}"

	unrouted = [n for n, b in names.items() if not b]
	assert not unrouted, f"parameters in no optimizer: {unrouted}"

	total = len(muon) + len(adam) + len(lw)
	assert total == len(names), f"{total} routed vs {len(names)} parameters"


def test_optimizer_routing_has_no_duplicate_parameter_objects(routed_model):
	"""Guards against a parameter being registered twice on the model
	(e.g. an alias accidentally re-registering it), which would hand the
	same tensor to an optimizer twice and double its updates."""

	import torch

	model = routed_model
	names, muon, adam, lw = _routing(model)

	for bucket, params in (('muon', muon), ('adam', adam), ('lw', lw)):
		ids = [id(p) for p in params]
		assert len(ids) == len(set(ids)), f"{bucket} lists a parameter twice"

	all_named = list(model.named_parameters(remove_duplicate=False))
	assert len(all_named) == len(list(model.named_parameters()))

	for params in (muon, adam, lw):
		torch.optim.AdamW(params)


def test_optimizer_routing_is_stable_without_control_tracks():
	"""Routing must not depend on the control-track configuration."""

	import torch
	from cherimoya import Cherimoya

	torch.manual_seed(0)
	model = Cherimoya(n_filters=16, n_layers=3, signal_groups=[1],
		n_control_tracks=0, verbose=False)
	names, muon, adam, lw = _routing(model)

	assert not [n for n, b in names.items() if len(b) != 1]
	for name in names:
		if name.endswith('linear1.weight') or name.endswith('linear2.weight'):
			assert names[name] == ['muon'], f"{name} -> {names[name]}"
		elif name.endswith('conv_weight'):
			assert names[name] == ['adam'], f"{name} -> {names[name]}"


#	Runs that fail or are stopped

@pytest.mark.parametrize("bad_epoch,saved,value", [(0, False, "nan"),
	(0, False, "inf"), (2, True, "nan")])
def test_fit_stops_when_the_model_predicts_nan_or_inf(tmp_path, monkeypatch,
	bad_epoch, saved, value):
	"""A NaN Pearson counts as 0, which in the first epoch would make NaN
	weights the best so far."""

	original = CherimoyaModule.on_validation_epoch_start

	def diverge(self):
		if self.current_epoch == bad_epoch:
			self.ema.shadow["linear.bias"].fill_(float(value))
		original(self)

	monkeypatch.setattr(CherimoyaModule, "on_validation_epoch_start", diverge)

	message = "best earlier epoch" if saved else "No checkpoint was saved"
	with pytest.raises(RuntimeError, match="after epoch {}.*{}".format(
		bad_epoch, message)):
		_resumable_fit(tmp_path, resume=False)

	assert ("run.torch" in _files(tmp_path)) == saved
	if saved:
		model = Cherimoya.load(str(tmp_path / "run.torch"), device="cpu")
		assert all(p.isfinite().all() for p in model.parameters())


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_fit_refuses_a_validation_signal_that_is_not_finite(tmp_path, value):
	model = _model([1])
	training_data, X_valid, y_valid, _ = _data([1], 4)
	model.name = str(tmp_path / "run")
	y_valid[3, 0, 5] = value

	with pytest.raises(ValueError, match="validation signal"):
		fit(model, training_data, X_valid, y_valid, max_epochs=1,
			accelerator='cpu', batch_size=BATCH_SIZE, num_workers=0)


@pytest.mark.parametrize("resume", [False, True])
def test_sigterm_ends_a_fit_with_a_failing_exit_code(tmp_path, monkeypatch,
	capsys, resume):
	original = CherimoyaModule.on_train_epoch_start

	def terminate(self):
		original(self)
		if self.current_epoch == 1:
			os.kill(os.getpid(), signal.SIGTERM)

	monkeypatch.setattr(CherimoyaModule, "on_train_epoch_start", terminate)

	with pytest.raises(SystemExit) as error:
		_resumable_fit(tmp_path, resume=resume)

	assert error.value.code == 143
	message = capsys.readouterr().err
	assert "stopped by SIGTERM" in message
	assert ("run.resume.ckpt" in message) == resume
	assert ("run.resume.ckpt" in _files(tmp_path)) == resume


@pytest.mark.parametrize("stopped", [False, True])
def test_a_data_loader_worker_killed_with_the_fit(tmp_path, monkeypatch,
	stopped):
	"""A scheduler signals the workers too, whose end PyTorch reports as a
	`RuntimeError`. Without a SIGTERM to the fit it is an error as usual."""

	def fail(self, batch, batch_idx):
		if stopped:
			os.kill(os.getpid(), signal.SIGTERM)
		raise RuntimeError("DataLoader worker is killed by signal")

	monkeypatch.setattr(CherimoyaModule, "training_step", fail)

	with pytest.raises(SystemExit if stopped else RuntimeError) as error:
		_resumable_fit(tmp_path, resume=False)

	if stopped:
		assert error.value.code == 143


def test_fit_creates_the_folder_of_the_model_name(tmp_path):
	_resumable_fit(tmp_path / "new" / "folder", resume=False, max_epochs=1)

	assert "run.log" in _files(tmp_path / "new" / "folder")


@pytest.mark.parametrize("n_peaks", [2, 3])
def test_fit_warns_about_fewer_than_three_validation_peaks(tmp_path, n_peaks):
	labels = torch.zeros(7)
	labels[:n_peaks] = 1

	with warnings.catch_warnings(record=True) as caught:
		warnings.simplefilter("always")
		_resumable_fit(tmp_path, resume=False, max_epochs=1,
			labels_valid=labels)

	assert any("validation set has 2 peaks" in str(w.message)
		for w in caught) == (n_peaks == 2)


def test_a_model_can_be_fit_again_after_fixed_loss_weights(tmp_path):
	"""Fixed loss weights stop the gradient of `lw0` and `lw1` for that fit
	alone."""

	model = _model([1])
	training_data, X_valid, y_valid, _ = _data([1], 4)
	model.name = str(tmp_path / "run")
	kwargs = dict(max_epochs=1, accelerator='cpu', batch_size=BATCH_SIZE,
		num_workers=0)

	fit(model, training_data, X_valid, y_valid, loss_weights=(1, 1), **kwargs)
	assert model.lw0.requires_grad and model.lw1.requires_grad

	before = model.lw0.detach().clone()
	fit(model, training_data, X_valid, y_valid, **kwargs)
	assert not torch.equal(model.lw0, before)


def test_a_refused_fit_does_not_freeze_the_loss_balancing_weights(tmp_path):
	model = _model([1])
	training_data, X_valid, y_valid, _ = _data([1], 4)
	model.name = str(tmp_path / "run")

	with pytest.raises(ValueError, match="fewer than one batch"):
		fit(model, training_data, X_valid, y_valid, loss_weights=(1, 1),
			batch_size=1000)

	assert model.lw0.requires_grad and model.lw1.requires_grad


def test_fit_leaves_frozen_loss_balancing_weights_alone(tmp_path):
	model = _model([1])
	training_data, X_valid, y_valid, _ = _data([1], 4)
	model.name = str(tmp_path / "run")
	model.lw0.requires_grad = model.lw1.requires_grad = False
	before = model.lw0.clone(), model.lw1.clone()

	fit(model, training_data, X_valid, y_valid, max_epochs=1,
		accelerator='cpu', batch_size=BATCH_SIZE, num_workers=0)

	assert torch.equal(model.lw0, before[0])
	assert torch.equal(model.lw1, before[1])
	assert not model.lw0.requires_grad and not model.lw1.requires_grad


#	Resuming a fit

RESUME_EPOCHS = 4


class _Crash(Exception):
	pass


@contextlib.contextmanager
def _dies(monkeypatch, hook, epoch=None):
	"""A node dying: `hook` of `CherimoyaModule` raises, at the start of
	`epoch` if one is given, and the patch is gone again afterwards."""

	original = getattr(CherimoyaModule, hook)

	def die(self, *args):
		if epoch is None or self.current_epoch == epoch:
			raise _Crash()
		original(self, *args)

	with monkeypatch.context() as patch:
		patch.setattr(CherimoyaModule, hook, die)
		with pytest.raises(_Crash):
			yield


def _resumable_fit(directory, signal_groups=(1, 2), counts=4, **kwargs):
	"""A fresh model and dataset every call, as a restarted process has."""

	model = _model(list(signal_groups))
	training_data, X_valid, y_valid, _ = _data(list(signal_groups), counts)
	model.name = str(directory / "run")

	settings = dict(max_epochs=RESUME_EPOCHS, accelerator='cpu', devices=1,
		batch_size=BATCH_SIZE, num_workers=0, n_warmup_steps=N_WARMUP_STEPS,
		n_decay_steps=N_DECAY_STEPS, resume=True, **LR)
	settings.update(kwargs)
	return fit(model, training_data, X_valid, y_valid, **settings)


def _files(directory):
	return sorted(os.listdir(directory))


def _assert_same_run(a, b):
	"""The EMA, live weights, counters, logs and checkpoints of two runs."""

	module_a, module_b = a.lightning_module, b.lightning_module

	assert module_a._iteration == module_b._iteration
	assert module_a._lw_frozen == module_b._lw_frozen
	assert (module_a.trainer.checkpoint_callback.best_model_score
		== module_b.trainer.checkpoint_callback.best_model_score)

	for name, value in module_a.ema.shadow.items():
		assert torch.equal(module_b.ema.shadow[name], value), name
	for name, value in module_a.ema._backup.items():
		assert torch.equal(module_b.ema._backup[name], value), name

	for suffix in ("log", "detailed.log"):
		logs = [pandas.read_csv(os.path.join(os.path.dirname(
			m.model.name), "run." + suffix), sep="\t",
			float_precision='round_trip') for m in (module_a, module_b)]
		columns = [c for c in logs[0].columns if "Time" not in c]
		for column in columns:
			x, y = (log[column].to_numpy(numpy.float32) for log in logs)
			assert numpy.array_equal(x, y, equal_nan=True), (suffix, column)

	for suffix in ("torch", "final.torch"):
		payloads = [torch.load(os.path.join(os.path.dirname(m.model.name),
			"run." + suffix), weights_only=True) for m in (module_a, module_b)]
		for payload in payloads:
			payload['config']['name'] = None
		_assert_same_payload(*payloads)


@pytest.mark.parametrize("counts,early_stopping,dtype", [
	(4, None, 'float32'),
	(0, None, 'float32'),
	(4, 3, 'float32'),
	(4, None, 'bfloat16'),
])
def test_a_resumed_fit_is_the_uninterrupted_fit(tmp_path, monkeypatch,
	counts, early_stopping, dtype):
	"""A run that dies at the start of an epoch and is run again with the
	same arguments finishes with exactly the weights, EMA, counters, logs and
	checkpoints of one that did not die. `counts=0` freezes the Kendall
	weights after the first epoch, so their freeze is restored too."""

	kwargs = dict(counts=counts, early_stopping=early_stopping, dtype=dtype)
	(tmp_path / "whole").mkdir()
	(tmp_path / "died").mkdir()

	whole = _resumable_fit(tmp_path / "whole", **kwargs)

	with _dies(monkeypatch, "on_train_epoch_start", epoch=2):
		_resumable_fit(tmp_path / "died", **kwargs)
	assert "run.resume.ckpt" in _files(tmp_path / "died")

	resumed = _resumable_fit(tmp_path / "died", **kwargs)

	_assert_same_run(whole, resumed)
	assert resumed.lightning_module._iteration == 4 * (whole.current_epoch)


def test_a_resumed_fit_with_a_loader_worker_is_the_uninterrupted_fit(tmp_path,
	monkeypatch):
	"""Lightning starts a worker prefetching before it sets the sampler's
	epoch, so a resumed run with `num_workers=1`, the default, must start
	its sampler at the epoch it resumes at rather than at epoch 0."""

	(tmp_path / "whole").mkdir()
	(tmp_path / "died").mkdir()

	whole = _resumable_fit(tmp_path / "whole", num_workers=1)

	with _dies(monkeypatch, "on_train_epoch_start", epoch=2):
		_resumable_fit(tmp_path / "died", num_workers=1)

	resumed = _resumable_fit(tmp_path / "died", num_workers=1)
	_assert_same_run(whole, resumed)


class _Dataset(torch.utils.data.Dataset):
	"""Records the thread that reads it, and can fail at an index."""

	def __init__(self, n=40, fails_at=None):
		self.n, self.fails_at, self.read = n, fails_at, []

	def __len__(self):
		return self.n

	def __getitem__(self, i):
		if i == self.fails_at:
			raise ValueError("example {} is broken".format(i))
		self.read.append((i, threading.current_thread().name))
		return torch.tensor(i)


@pytest.fixture
def loader_threads():
	"""The loader threads started since the test began."""

	before = set(threading.enumerate())
	return lambda: [t for t in threading.enumerate() if t not in before
		and t.name.startswith("cherimoya-loader")]


def test_the_threaded_loader_gives_the_batches_in_order(loader_threads):
	dataset = _Dataset()
	loader = _ThreadedLoader(dataset, batch_size=4)
	for _ in range(2):
		assert torch.equal(torch.cat(list(loader)), torch.arange(40))
	assert {name for _, name in dataset.read} == {"cherimoya-loader_0"}
	assert loader_threads() == []


def test_the_threaded_loader_reads_a_few_batches_ahead(loader_threads):
	dataset = _Dataset()
	batches = iter(_ThreadedLoader(dataset, batch_size=4))
	next(batches)
	deadline = time.time() + 10
	while len(dataset.read) < 12 and time.time() < deadline:
		time.sleep(0.01)
	time.sleep(0.1)
	assert len(dataset.read) == 12

	batches.close()
	assert loader_threads() == []
	assert len(dataset.read) == 12


def test_the_threaded_loader_raises_the_error_of_an_example(loader_threads):
	batches = iter(_ThreadedLoader(_Dataset(fails_at=9), batch_size=4))
	assert len(next(batches)) == len(next(batches)) == 4
	with pytest.raises(ValueError, match="example 9 is broken"):
		next(batches)
	assert loader_threads() == []


@pytest.mark.parametrize("n_threads,expected", [(3, 3), (6, 4)])
def test_the_threaded_loader_limits_its_own_threads_alone(n_threads, expected):
	counts = []

	class Counted(_Dataset):
		def __getitem__(self, i):
			counts.append(torch.get_num_threads())
			return super().__getitem__(i)

	original = torch.get_num_threads()
	try:
		torch.set_num_threads(n_threads)
		for _ in _ThreadedLoader(Counted(), batch_size=4):
			assert torch.get_num_threads() == n_threads
			with ThreadPoolExecutor(1) as new_thread:
				assert (new_thread.submit(torch.get_num_threads).result()
					== n_threads)
	finally:
		torch.set_num_threads(original)
	assert set(counts) == {expected}


def test_a_fit_leaves_the_sampler_and_no_thread(tmp_path, loader_threads):
	model = _model([1])
	data, X_valid, y_valid, _ = _data([1], 4)
	model.name = str(tmp_path / "run")

	epoch, labels = data._epoch, data._labels
	examples = [data[i] for i in range(len(data))]
	data._last_idx = -1
	fit(model, data, X_valid, y_valid, max_epochs=3, accelerator="cpu",
		batch_size=BATCH_SIZE, num_workers=1)

	assert data._epoch == epoch and data._labels is labels
	for i, example in enumerate(examples):
		assert all(torch.equal(torch.as_tensor(a), torch.as_tensor(b))
			for a, b in zip(data[i], example))
	assert loader_threads() == []


class _OwnSampler(PeakNegativeSampler):
	pass


@pytest.mark.parametrize("num_workers,own,threaded", [(0, False, False),
	(1, False, True), (2, False, False), (1, True, False)])
def test_one_worker_is_a_thread_for_the_sampler(tmp_path, monkeypatch,
	num_workers, own, threaded):
	"""A dataset of another type keeps its process."""

	used, original = [], CherimoyaModule.train_dataloader

	def recorded(self):
		if own:
			self.training_data.__class__ = _OwnSampler
		used.append(original(self))
		return used[-1]

	monkeypatch.setattr(CherimoyaModule, "train_dataloader", recorded)
	fitted = _resumable_fit(tmp_path, resume=False, num_workers=num_workers)
	assert (type(used[0]) is _ThreadedLoader) == threaded
	assert used[0].num_workers == (0 if threaded else num_workers)

	(tmp_path / "expected").mkdir()
	monkeypatch.setattr(CherimoyaModule, "train_dataloader", original)
	_assert_same_run(_resumable_fit(tmp_path / "expected", resume=False),
		fitted)


@pytest.mark.cuda
def test_the_threaded_loader_pins_memory():
	batch, *_ = _ThreadedLoader(_Dataset(), batch_size=4, pin_memory=True)
	assert batch.is_pinned()


@pytest.mark.parametrize("devices,resume,expected", [
	(1, False, 'auto'), (1, True, 'auto'),
	(2, False, 'ddp'), (2, True, 'ddp'),
	(4, False, 'ddp'), (4, True, 'find_unused_parameters'),
	(8, True, 'find_unused_parameters'),
])
def test_resume_on_more_than_two_devices_keeps_ddp_from_regrouping(devices,
	resume, expected):
	"""DDP regroups its gradient buckets after its first step, and with
	more than two devices the averaged gradients depend on the grouping, so
	a resumed run must not regroup. That is `find_unused_parameters`, used
	only when resuming on more than two devices, so that nothing else
	changes."""

	strategy = _strategy(devices, resume)
	if expected == 'find_unused_parameters':
		assert strategy._ddp_kwargs['find_unused_parameters'] is True
	else:
		assert strategy == expected


@pytest.mark.parametrize("kwargs", [dict(),
	dict(counts=0, early_stopping=1, max_epochs=6)])
def test_a_fit_that_died_writing_its_final_checkpoint_still_finishes(tmp_path,
	monkeypatch, kwargs):
	"""Lightning skips `on_train_end` when it resumes at the last epoch, so
	no resume file is written after the epoch that ends a run, by
	`max_epochs` or by early stopping, and the run is resumed one epoch
	earlier."""

	(tmp_path / "whole").mkdir()
	(tmp_path / "died").mkdir()

	whole = _resumable_fit(tmp_path / "whole", **kwargs)
	if "early_stopping" in kwargs:
		assert whole.current_epoch < kwargs["max_epochs"]

	with _dies(monkeypatch, "on_train_end"):
		_resumable_fit(tmp_path / "died", **kwargs)
	assert "run.final.torch" not in _files(tmp_path / "died")

	resumed = _resumable_fit(tmp_path / "died", **kwargs)

	_assert_same_run(whole, resumed)


@pytest.mark.parametrize("max_epochs", [1, RESUME_EPOCHS])
def test_resume_leaves_no_resume_file_when_a_fit_finishes(tmp_path,
	max_epochs):
	_resumable_fit(tmp_path, max_epochs=max_epochs)

	assert _files(tmp_path) == ["run.detailed.log", "run.final.torch",
		"run.log", "run.torch"]


def test_fit_writes_no_resume_file_by_default(tmp_path, monkeypatch):
	"""Without `resume`, a fit writes the files it always has, and not even
	while it runs."""

	seen = []
	original = CherimoyaModule.on_train_epoch_start

	def look(self):
		seen.extend(_files(tmp_path))
		original(self)

	monkeypatch.setattr(CherimoyaModule, "on_train_epoch_start", look)
	_resumable_fit(tmp_path, resume=False)

	assert not [name for name in seen if "resume" in name]
	assert _files(tmp_path) == ["run.detailed.log", "run.final.torch",
		"run.log", "run.torch"]


def test_the_resume_file_is_not_a_model_and_loads_weights_only(tmp_path,
	monkeypatch):
	with _dies(monkeypatch, "on_train_epoch_start", epoch=2):
		_resumable_fit(tmp_path)

	assert _files(tmp_path) == ["run.detailed.log", "run.log",
		"run.resume.ckpt", "run.torch"]

	resume = torch.load(tmp_path / "run.resume.ckpt", weights_only=True)
	assert 'config' not in resume and 'cherimoya' not in resume
	assert {'state_dict', 'optimizer_states', 'lr_schedulers',
		'cherimoya_resume'} <= resume.keys()

	with pytest.raises(KeyError):
		Cherimoya.load(str(tmp_path / "run.resume.ckpt"), compile=False)

	best = torch.load(tmp_path / "run.torch", weights_only=True)
	assert best.keys() == {'config', 'state_dict'}


def test_resume_restores_an_unseeded_samplers_seed(tmp_path, monkeypatch):
	"""Without a `random_state` a sampler draws its seed in each process, so
	the resumed run takes the dead run's, or its epochs would differ."""

	model = _model([1])
	training_data, X_valid, y_valid, _ = _data([1], 4)
	training_data._base_seed = 12345
	model.name = str(tmp_path / "run")
	settings = dict(max_epochs=RESUME_EPOCHS, accelerator='cpu',
		batch_size=BATCH_SIZE, num_workers=0, resume=True)

	with _dies(monkeypatch, "on_train_epoch_start", epoch=2):
		fit(model, training_data, X_valid, y_valid, **settings)

	fresh, _, _, _ = _data([1], 4)
	fresh._base_seed = 99
	model = _model([1])
	model.name = str(tmp_path / "run")
	fit(model, fresh, X_valid, y_valid, **settings)

	assert fresh._base_seed == 12345


@pytest.mark.parametrize("change,key", [
	(dict(muon_lr=0.01), "muon_lr"),
	(dict(max_epochs=RESUME_EPOCHS + 2), "max_epochs"),
	(dict(batch_size=2 * BATCH_SIZE), "batch_size"),
	(dict(n_decay_steps=N_DECAY_STEPS + 1), "n_decay_steps"),
	(dict(loss_weights=(1.0, 1.0)), "loss_weights"),
	(dict(dtype='bfloat16'), "precision"),
	(dict(signal_groups=(1,)), "config"),
])
def test_resume_refuses_settings_that_changed(tmp_path, monkeypatch, change,
	key):
	"""Lightning would load the saved optimizer and schedule state over the
	new settings without a word, so the mismatch is an error naming it."""

	with _dies(monkeypatch, "on_train_epoch_start", epoch=2):
		_resumable_fit(tmp_path)

	with pytest.raises(ValueError, match=key):
		_resumable_fit(tmp_path, **change)

	assert "run.resume.ckpt" in _files(tmp_path)


def test_resume_refuses_a_different_training_set(tmp_path, monkeypatch):
	with _dies(monkeypatch, "on_train_epoch_start", epoch=2):
		_resumable_fit(tmp_path)

	model = _model([1, 2])
	training_data, X_valid, y_valid, _ = _data([1, 2], 4)
	model.name = str(tmp_path / "run")

	with pytest.raises(ValueError, match="n_validation"):
		fit(model, training_data, X_valid[:-1], y_valid[:-1],
			max_epochs=RESUME_EPOCHS, accelerator='cpu',
			batch_size=BATCH_SIZE, num_workers=0, resume=True,
			n_warmup_steps=N_WARMUP_STEPS, n_decay_steps=N_DECAY_STEPS, **LR)


@pytest.mark.parametrize("signal_groups", [[1], [2, 1]])
def test_validation_keeps_no_logits(tmp_path, signal_groups, monkeypatch):
	"""Each validation batch leaves behind only what its rows contribute to
	the measures, a few values per row and channel, rather than its logits,
	which are as large as its signal and, kept for the whole validation
	set, set the peak memory of a run with many tracks."""

	from cherimoya.training import CherimoyaModule

	training_data, X_valid, y_valid, _ = _data(signal_groups, 4)
	labels = torch.tensor([1., 0., 1., 1., 0., 1., 1.])

	def tensors(value):
		if isinstance(value, torch.Tensor):
			return [value]
		if isinstance(value, (list, tuple)):
			return [t for item in value for t in tensors(item)]
		return []

	kept = []
	original = CherimoyaModule.on_validation_epoch_end

	def capture(self):
		kept.extend(tensors(self._valid_outputs))
		original(self)

	monkeypatch.setattr(CherimoyaModule, "on_validation_epoch_end", capture)

	model = _model(signal_groups)
	model.name = str(tmp_path / "m")
	fit(model, training_data, X_valid, y_valid, labels_valid=labels,
		max_epochs=1, accelerator='cpu', batch_size=BATCH_SIZE,
		num_workers=0)

	assert len(kept) > 0
	assert max(t.numel() for t in kept) <= BATCH_SIZE * sum(signal_groups)


@pytest.mark.parametrize("signal_groups", [[1], [2, 1]])
@pytest.mark.parametrize("rows_per_slice", [1, 3])
def test_validation_in_slices_matches_whole_batches(tmp_path, signal_groups,
	rows_per_slice, monkeypatch):
	"""Taking the validation measures over slices of one row, or of three,
	which split batches of 4 unevenly and mix peaks and negatives, logs the
	same values, bit for bit, as taking them over whole batches, and no
	measure sees more rows than a slice."""

	import cherimoya.training

	training_data, X_valid, y_valid, _ = _data(signal_groups, 4)
	labels = torch.tensor([1., 0., 1., 1., 0., 1., 1.])

	logs = {}
	for name in ("whole", "sliced"):
		rows = []
		if name == "sliced":
			row_bytes = sum(signal_groups) * y_valid.shape[-1] * 4
			monkeypatch.setattr(cherimoya.training, "_VALID_SLICE_BYTES",
				row_bytes * rows_per_slice)
			original = cherimoya.training.calculate_performance_measures

			# The count measures at the end of the epoch take every row,
			# with profiles of length one.
			def recording(logits, *args, **kwargs):
				if logits.shape[-1] > 1:
					rows.append(len(logits))
				return original(logits, *args, **kwargs)

			monkeypatch.setattr(cherimoya.training,
				"calculate_performance_measures", recording)

		model = _model(signal_groups)
		model.name = str(tmp_path / name)
		fit(model, training_data, X_valid, y_valid, labels_valid=labels,
			max_epochs=2, accelerator='cpu', batch_size=BATCH_SIZE,
			num_workers=0)
		logs[name] = pandas.read_csv(tmp_path / "{}.log".format(name),
			sep="\t")

	columns = [c for c in logs["whole"].columns if not c.endswith("Time")]
	pandas.testing.assert_frame_equal(logs["whole"][columns],
		logs["sliced"][columns], check_exact=True)
	assert 0 < max(rows) <= rows_per_slice


@pytest.mark.parametrize("signal_dtype", ['uint16', 'int32', 'float16'])
@pytest.mark.parametrize("dtype,loss_weights", [('float32', None),
	('float32', (1.333, 0.274)), ('bfloat16', None)])
def test_fit_does_not_depend_on_the_dtype_of_the_signals(tmp_path,
	signal_dtype, dtype, loss_weights):
	"""The weights and the log are those of float32 signals, bit for bit,
	whichever dtype holds the counts and controls. The largest count is 2,000,
	which every dtype here holds and whose totals pass float16's range."""

	groups, results = [1, 2], []
	for name in ('float32', signal_dtype):
		data, X_valid, y_valid, X_ctl_valid = _data(groups, 2000, n_controls=2)

		# The controls are fractional, so they are rounded in both runs.
		for key in ('peak_signals', 'negative_signals', 'peak_controls',
			'negative_controls'):
			setattr(data, key, getattr(data, key).round().astype(name))
		y_valid = torch.from_numpy(y_valid.numpy().astype(name))
		X_ctl_valid = torch.from_numpy(X_ctl_valid.round().numpy().astype(name))

		folder = tmp_path / name
		folder.mkdir()
		module = _lightning_fit(folder, _model(groups, 2), data, X_valid,
			y_valid, 2, loss_weights=loss_weights, dtype=dtype,
			X_ctl_valid=X_ctl_valid)
		log = pandas.read_csv(folder / "lit.detailed.log", sep="\t")
		results.append((module.ema.shadow, log.drop(columns=["Training Time",
			"Validation Time"])))

	(weights0, log0), (weights, log) = results
	for name, value in weights0.items():
		assert value.isfinite().all()
		assert torch.equal(weights[name], value), name
	pandas.testing.assert_frame_equal(log, log0, check_exact=True)


def test_validation_of_scattered_rows_takes_any_signal_dtype(tmp_path):
	"""`validation_step` indexes the signals when a loader gives it rows that
	are not consecutive."""

	training_data, X_valid, y_valid, _ = _data([1], 4)
	outputs = []
	for y in (y_valid, torch.from_numpy(y_valid.numpy().astype('uint16'))):
		module = CherimoyaModule(_model([1]), training_data, X_valid, y)
		module._trainer = type("Trainer", (), dict(precision='32-true'))()
		idxs = torch.tensor([4, 0, 5])
		with torch.no_grad():
			module.validation_step([X_valid[idxs], idxs], 0)
		outputs.append(module._valid_outputs[0])

	assert torch.equal(outputs[0][0], outputs[1][0])
	assert torch.equal(outputs[1][2], y_valid[idxs].sum(dim=-1))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("signal_dtype", ['uint8', 'uint16', 'float16'])
def test_signals_become_float32_on_the_gpu(tmp_path, monkeypatch,
	signal_dtype):
	"""Pinned training batches, and the validation signal, reach the GPU in
	the dtype the signals are held in and become the float32 values there."""

	data, X_valid, y_valid, _ = _data([1, 2], 200)
	data.peak_signals = data.peak_signals.astype(signal_dtype)
	data.negative_signals = data.negative_signals.astype(signal_dtype)

	seen = []

	def recording(x):
		out = _to_float(x)
		if x.device.type == 'cuda':
			seen.append((x.dtype, x.cpu(), out.dtype, out.cpu()))
		return out

	monkeypatch.setattr("cherimoya.training._to_float", recording)

	model = _model([1, 2])
	model.name = str(tmp_path / "gpu")
	fit(model, data, X_valid, torch.from_numpy(y_valid.numpy().astype(
		signal_dtype)), max_epochs=1, accelerator='gpu', devices=1,
		batch_size=BATCH_SIZE, num_workers=0)

	# Four training batches and two validation batches.
	assert len(seen) == 6
	for held, x, dtype, out in seen:
		assert held == getattr(torch, signal_dtype)
		assert dtype == torch.float32
		assert torch.equal(x.double(), out.double())
	assert all(p.isfinite().all() for p in model.parameters())


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("signal_groups", [[1], [2, 1]])
@pytest.mark.parametrize("precision", ['32-true', 'bf16-mixed', '16-mixed'])
@pytest.mark.parametrize("scale", [1, 0.37129])
def test_validation_scores_on_the_gpu(monkeypatch, signal_groups, precision,
	scale):
	"""The profile measures are taken on the GPU, in float32 whatever the
	training dtype, and only each row's results come back to the host. They
	are those of scoring the same logits in float32 on the CPU."""

	import cherimoya.training

	_, X_valid, y_valid, _ = _data(signal_groups, 4)
	y_valid = y_valid * scale
	labels = torch.tensor([1., 0., 1., 1., 0., 1., 1.])
	module = CherimoyaModule(_model(signal_groups).cuda().eval(), None,
		X_valid, y_valid, labels_valid=labels)
	module._trainer = type("Trainer", (), dict(precision=precision))()

	seen = []
	original = cherimoya.training.calculate_performance_measures

	def recording(logits, y, *args, **kwargs):
		seen.append((logits.device.type, y.device.type, logits.float().cpu()))
		return original(logits, y, *args, **kwargs)

	monkeypatch.setattr(cherimoya.training, "calculate_performance_measures",
		recording)

	half = torch.float16 if precision == '16-mixed' else torch.bfloat16
	with torch.no_grad(), torch.autocast("cuda", half,
			enabled=precision != '32-true'):
		module.validation_step([X_valid.cuda(), torch.arange(7).cuda()], 0)

	(logits_device, y_device, logits), = seen
	assert logits_device == y_device == "cuda"

	(pearson, logcounts, observed, terms), = module._valid_outputs
	profile_terms, count_terms = terms
	assert all(x.device.type == "cpu" for x in (pearson, logcounts, observed,
		profile_terms, count_terms))

	expected = original(logits, y_valid, logcounts.float(),
		measures=['profile_pearson'], signal_groups=signal_groups)
	assert torch.allclose(pearson, expected['profile_pearson'], atol=1e-5)
	# Sums of whole numbers are exact, and others depend on their order.
	assert torch.allclose(observed, y_valid.sum(dim=-1), atol=0,
		rtol=0 if scale == 1 else 1e-6)

	peaks, offset = labels == 1, 0
	for i, width in enumerate(signal_groups):
		channels = slice(offset, offset + width)
		log_probs = torch.log_softmax(logits[peaks, channels].flatten(1), -1)
		assert torch.allclose(profile_terms[:, i], MNLLLoss(log_probs,
			y_valid[peaks, channels].flatten(1)), rtol=1e-4, atol=1e-4)
		offset += width


def test_the_backward_runs_without_garbage_collection(tmp_path, monkeypatch):
	seen = []
	backward = CherimoyaModule.manual_backward

	def watched(self, loss):
		seen.append(gc.isenabled())
		backward(self, loss)

	monkeypatch.setattr(CherimoyaModule, "manual_backward", watched)
	_resumable_fit(tmp_path)
	assert seen and not any(seen)
	assert gc.isenabled()


class _LinearBlock(torch.nn.Module):
	def __init__(self, n_filters):
		super().__init__()
		self.linear = torch.nn.Linear(n_filters, n_filters)

	def forward(self, X):
		return X + self.linear(X)


def test_a_model_with_custom_blocks_can_be_fit(tmp_path):
	model = _model([1])
	model.blocks = torch.nn.ModuleList([_LinearBlock(model.n_filters)
		for _ in model.blocks])
	model.name = str(tmp_path / "run")
	before = model.blocks[0].linear.weight.detach().clone()

	training_data, X_valid, y_valid, _ = _data([1], 4)
	fit(model, training_data, X_valid, y_valid, max_epochs=1,
		accelerator='cpu', batch_size=BATCH_SIZE, num_workers=0)

	assert not torch.equal(model.blocks[0].linear.weight, before)
