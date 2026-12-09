# test_training.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

import functools
import warnings

import numpy
import pandas
import pytest
import torch

from torch.optim import Muon
from torch.optim.lr_scheduler import (LinearLR, CosineAnnealingLR, ConstantLR,
	SequentialLR)

from tangermeme.predict import predict

from cherimoya import Cherimoya, EMA
from cherimoya.cherimoya import _group_depths
from cherimoya.io import PeakNegativeSampler, ShardedEpochSampler
from cherimoya.io import channel_permutation_from_groups
from cherimoya.losses import _mixture_loss
from cherimoya.performance import calculate_performance_measures
from cherimoya.training import fit, _split_parameters, _shard_bounds
from cherimoya.training import CherimoyaModule


torch.manual_seed(0)


BATCH_SIZE = 4

# The training log's column for each measure the reference loop records.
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


# These train two tiny models for three epochs, once through Lightning and
# once through the reference loop, and each takes several seconds. They are
# the check that the move to Lightning left training unchanged, which no
# smaller test can show.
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

	# After training the module holds the EMA weights and keeps the live
	# ones in the EMA's backup.
	assert module.ema.shadow.keys() == ema.shadow.keys()
	for name, value in ema.shadow.items():
		assert torch.equal(module.ema.shadow[name], value), name
	for name, p in ref_model.named_parameters():
		live = module.ema._backup.get(name, dict(
			module.model.named_parameters())[name])
		assert torch.equal(live, p), name

	# The training log, read back with every digit it wrote.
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

	# The EMA shadow at the end of every epoch, when the best checkpoint is
	# written.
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

	# After training the model holds the EMA weights, which is what the
	# final checkpoint, and the best one if the last epoch was saved, were
	# written from.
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

	# The best checkpoint holds the EMA weights of the last epoch that
	# improved, whichever epoch that was.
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

	# Negatives interleaved with the peaks, not only after them.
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

	# An all-zero validation target has an undefined count Pearson, which
	# is logged as 0 every epoch, so nothing after the first epoch counts
	# as an improvement and two epochs of patience end the run at three.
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


def _sampler_loader(sampler, rank, world_size, batch_size=BATCH_SIZE):
	"""The loader `CherimoyaModule` builds around a dataset, built outside
	it, as a `training_data` function would."""

	shard = ShardedEpochSampler(len(sampler), batch_size, rank=rank,
		world_size=world_size)
	return torch.utils.data.DataLoader(sampler, sampler=shard,
		batch_size=shard.local_batch_size)


class _Stream(torch.utils.data.IterableDataset):
	"""Examples from a sampler with no length, as a reader streaming from
	disk would give them."""

	def __init__(self, sampler):
		self.sampler = sampler

	def __iter__(self):
		for idx in range(len(self.sampler) // BATCH_SIZE * BATCH_SIZE):
			yield self.sampler[(0, idx)]


def _iterations(name):
	"""The `Iteration` column of the training log `fit` wrote for `name`."""

	return pandas.read_csv("{}.log".format(name), sep="\t")[
		"Iteration"].tolist()


@pytest.mark.parametrize("n_controls", [0, 2])
def test_fit_trains_from_a_loader_function_as_from_the_dataset(tmp_path,
	n_controls):
	"""A function building the same loader the module would build around
	the dataset trains to the same weights, so the module adds nothing to
	the batches a function hands it."""

	dataset_model = _model([1, 2], n_controls)
	loader_model = _model([1, 2], n_controls)
	dataset, X_valid, y_valid, X_ctl_valid = _data([1, 2], 4, n_controls)
	loader_dataset, _, _, _ = _data([1, 2], 4, n_controls)

	calls = []
	def training_loader(rank, world_size):
		calls.append((rank, world_size))
		return _sampler_loader(loader_dataset, rank, world_size)

	(tmp_path / "dataset").mkdir()
	(tmp_path / "loader").mkdir()
	_lightning_fit(tmp_path / "dataset", dataset_model, dataset, X_valid,
		y_valid, 2, X_ctl_valid=X_ctl_valid)
	_lightning_fit(tmp_path / "loader", loader_model, training_loader,
		X_valid, y_valid, 2, X_ctl_valid=X_ctl_valid)

	expected = torch.load(tmp_path / "dataset" / "lit.final.torch")
	trained = torch.load(tmp_path / "loader" / "lit.final.torch")
	assert calls == [(0, 1)]
	assert _iterations(tmp_path / "loader" / "lit") == _iterations(
		tmp_path / "dataset" / "lit") == [4, 8]
	for key, value in expected['state_dict'].items():
		assert torch.equal(trained['state_dict'][key], value), key


def test_fit_binds_a_loader_function_s_other_arguments_with_partial(
	tmp_path):
	"""Everything but the rank and the world size is bound beforehand, and
	the module's `batch_size` does not reach the function."""

	dataset, X_valid, y_valid, _ = _data([1], 4)
	model = _model([1])
	model.name = str(tmp_path / "partial")

	calls = []
	def training_loader(rank, world_size, batch_size):
		calls.append((rank, world_size, batch_size))
		return _sampler_loader(dataset, rank, world_size, batch_size)

	fit(model, functools.partial(training_loader, batch_size=6), X_valid,
		y_valid, max_epochs=1, accelerator='cpu', batch_size=64,
		num_workers=0)

	assert calls == [(0, 1, 6)]
	assert _iterations(model.name) == [len(dataset) // 6]


def test_fit_does_not_size_a_loader_function_against_the_batch(tmp_path):
	"""The one-batch check reads the dataset's length, which a function
	does not have; a function is trusted to yield whole batches."""

	dataset, X_valid, y_valid, _ = _data([1], 4)
	model = _model([1])
	model.name = str(tmp_path / "unchecked")

	fit(model, lambda rank, world_size: _sampler_loader(dataset, rank,
		world_size), X_valid, y_valid, max_epochs=1, accelerator='cpu',
		batch_size=64, num_workers=0)

	assert _iterations(model.name) == [len(dataset) // BATCH_SIZE]


def test_fit_refuses_a_loader_without_a_length_and_no_decay_steps(tmp_path):
	"""Lightning cannot count the steps of a loader without a length, so the
	decay has nothing to be laid out over and the run is refused rather
	than trained with a schedule one step long."""

	dataset, X_valid, y_valid, _ = _data([1], 4)
	model = _model([1])
	model.name = str(tmp_path / "unsized")

	with pytest.raises(ValueError, match="n_decay_steps"):
		fit(model, lambda rank, world_size: torch.utils.data.DataLoader(
			_Stream(dataset), batch_size=BATCH_SIZE), X_valid, y_valid,
			max_epochs=1, accelerator='cpu', num_workers=0)


def test_fit_trains_from_a_loader_without_a_length_given_decay_steps(
	tmp_path):
	dataset, X_valid, y_valid, _ = _data([1], 4)
	model = _model([1])
	model.name = str(tmp_path / "unsized")

	fit(model, lambda rank, world_size: torch.utils.data.DataLoader(
		_Stream(dataset), batch_size=BATCH_SIZE), X_valid, y_valid,
		max_epochs=2, accelerator='cpu', num_workers=0, n_decay_steps=8)

	assert _iterations(model.name) == [4, 8]


def test_fit_refuses_a_dataloader_in_place_of_a_function(tmp_path):
	"""A DataLoader is neither a dataset nor a function, and would otherwise
	be indexed as if it were a dataset."""

	dataset, X_valid, y_valid, _ = _data([1], 4)
	model = _model([1])
	model.name = str(tmp_path / "loader")

	with pytest.raises(TypeError, match="only on one device"):
		fit(model, _sampler_loader(dataset, 0, 1), X_valid, y_valid,
			accelerator='cpu', num_workers=0)


@pytest.mark.parametrize("kind", ["DataLoader", "_Stream", "generator"])
def test_module_refuses_training_data_that_is_neither_function_nor_dataset(
	kind):
	"""A loader, an iterable dataset or a generator of batches would
	otherwise be indexed with (epoch, index) pairs or fail on len()."""

	dataset, X_valid, y_valid, _ = _data([1], 4)
	training_data = {"DataLoader": lambda: _sampler_loader(dataset, 0, 1),
		"_Stream": lambda: _Stream(dataset),
		"generator": lambda: (b for b in _sampler_loader(dataset, 0, 1))}[kind]()

	with pytest.raises(TypeError, match=kind):
		CherimoyaModule(_model([1]), training_data, X_valid, y_valid)


_DDP_SCRIPT = """
import sys

import torch

from cherimoya import Cherimoya
from cherimoya.training import fit
from tests.commands.plugins import random_loader, random_validation


class Stream(torch.utils.data.IterableDataset):
	def __init__(self, loader):
		self.loader = loader

	def __iter__(self):
		return iter(self.loader)


def streaming_loader(rank, world_size):
	return torch.utils.data.DataLoader(Stream(random_loader(rank,
		world_size)), batch_size=None)


if __name__ == "__main__":
	model = Cherimoya(n_filters=8, n_layers=2, signal_groups=[1],
		trimming=44, compile=False, name="ddp")
	X_valid, y_valid, _, _ = random_validation()
	training_data = (random_loader if sys.argv[1] == "sized"
		else streaming_loader)
	fit(model, training_data, X_valid, y_valid, max_epochs=2,
		accelerator="cpu", devices=2, n_decay_steps=8, batch_size=4,
		num_workers=0)
"""


@pytest.mark.parametrize("kind", ["sized", "streaming"])
def test_fit_trains_from_a_loader_function_on_two_cpu_devices(tmp_path,
	kind):
	"""A real DDP run on two CPU processes, with a loader that has a length
	and with a streaming one that does not. Lightning starts the second
	process by re-running the command, so the run is a script of its own
	rather than this test process."""

	import os
	import pathlib
	import subprocess
	import sys

	if not torch.distributed.is_available() or \
		not torch.distributed.is_gloo_available():
		pytest.skip("DDP on the CPU needs the gloo backend")

	repository = str(pathlib.Path(__file__).resolve().parents[1])
	script = tmp_path / "ddp.py"
	script.write_text(_DDP_SCRIPT)
	env = dict(os.environ, PYTHONPATH=repository, TORCH_COMPILE_DISABLE="1")
	out = subprocess.run([sys.executable, str(script), kind], cwd=tmp_path,
		env=env, capture_output=True, text=True, timeout=600)

	assert out.returncode == 0, out.stderr[-3000:]
	assert (tmp_path / "ddp.final.torch").exists()
	assert _iterations(tmp_path / "ddp") == [4, 8]


def test_fit_refuses_a_loader_that_can_be_iterated_only_once(tmp_path):
	"""A generator yields nothing after the first epoch, which would
	otherwise log the first epoch's row again for every later one."""

	dataset, X_valid, y_valid, _ = _data([1], 4)
	model = _model([1])
	model.name = str(tmp_path / "once")

	def training_loader(rank, world_size):
		return (batch for batch in _sampler_loader(dataset, rank, world_size))

	with pytest.raises(ValueError, match="epoch 1"):
		fit(model, training_loader, X_valid, y_valid, max_epochs=2,
			accelerator='cpu', num_workers=0, n_decay_steps=8)


def test_fit_refuses_batches_in_the_wrong_layout(tmp_path):
	"""A batch without its label would otherwise have its sequences read
	as the signal."""

	dataset, X_valid, y_valid, _ = _data([1], 4)
	model = _model([1])
	model.name = str(tmp_path / "layout")

	class Unlabeled:
		def __init__(self, loader):
			self.loader = loader

		def __len__(self):
			return len(self.loader)

		def __iter__(self):
			return (batch[:2] for batch in self.loader)

	def training_loader(rank, world_size):
		return Unlabeled(_sampler_loader(dataset, rank, world_size))

	with pytest.raises(ValueError, match="2 items"):
		fit(model, training_loader, X_valid, y_valid, max_epochs=1,
			accelerator='cpu', num_workers=0)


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


def _fake_trainer(world_size, rank_zero_value=None, global_rank=0,
	gathered=None):
	"""A stand-in for the trainer `setup` and `train_dataloader` read. Its
	`broadcast` returns `rank_zero_value`, as if rank 0 held it, or the
	value passed, and its `all_gather` returns `gathered`, as if each rank
	had sent its entry, or the value passed once per rank."""

	import types

	def broadcast(obj, src=0):
		return obj if rank_zero_value is None else rank_zero_value

	def all_gather(tensor):
		if gathered is not None:
			return torch.tensor(gathered)
		return tensor.repeat(world_size)

	return types.SimpleNamespace(world_size=world_size,
		global_rank=global_rank,
		strategy=types.SimpleNamespace(broadcast=broadcast,
			all_gather=all_gather))


def test_train_dataloader_calls_a_loader_function_with_the_rank():
	"""Each device's loader is built for its own rank and the world size."""

	dataset, X_valid, y_valid, _ = _data([1], 4)
	calls = []
	def training_loader(rank, world_size):
		calls.append((rank, world_size))
		return _sampler_loader(dataset, rank, world_size)

	module = CherimoyaModule(_model([1]), training_loader, X_valid, y_valid,
		batch_size=BATCH_SIZE)
	module.trainer = _fake_trainer(2, global_rank=1)
	loader = module.train_dataloader()

	assert calls == [(1, 2)]
	assert len(loader) == len(dataset) // BATCH_SIZE


def test_train_dataloader_refuses_loaders_of_different_lengths():
	"""A rank that runs out of batches first would leave the others waiting
	in DDP until it times out."""

	dataset, X_valid, y_valid, _ = _data([1], 4)
	module = CherimoyaModule(_model([1]), lambda rank, world_size:
		_sampler_loader(dataset, rank, world_size), X_valid, y_valid,
		batch_size=BATCH_SIZE)
	module.trainer = _fake_trainer(2, gathered=[4, 3])

	with pytest.raises(ValueError, match="same number"):
		module.train_dataloader()


def test_train_dataloader_accepts_loaders_without_a_length_on_every_rank():
	"""A DataLoader over an iterable dataset defines `__len__` but cannot
	answer it; on several devices such loaders are left unchecked rather
	than failing on `len()`."""

	dataset, X_valid, y_valid, _ = _data([1], 4)
	loader = torch.utils.data.DataLoader(_Stream(dataset),
		batch_size=BATCH_SIZE)
	module = CherimoyaModule(_model([1]), lambda rank, world_size: loader,
		X_valid, y_valid, batch_size=BATCH_SIZE)
	module.trainer = _fake_trainer(2)

	assert module.train_dataloader() is loader


def test_train_dataloader_refuses_loaders_with_a_length_on_some_ranks():
	"""If only some ranks could compare their batch counts, the others would
	be left behind in the gather; every rank sees -1 for the loader without
	a length and refuses together."""

	dataset, X_valid, y_valid, _ = _data([1], 4)
	module = CherimoyaModule(_model([1]), lambda rank, world_size:
		_sampler_loader(dataset, rank, world_size), X_valid, y_valid,
		batch_size=BATCH_SIZE)
	module.trainer = _fake_trainer(2, gathered=[-1, 4])

	with pytest.raises(ValueError, match="or none does"):
		module.train_dataloader()


def test_train_dataloader_refuses_a_loader_without_batches():
	"""An empty loader would otherwise let `fit` return without taking a
	step or writing a checkpoint."""

	_, X_valid, y_valid, _ = _data([1], 4)
	module = CherimoyaModule(_model([1]), lambda rank, world_size: [],
		X_valid, y_valid, batch_size=BATCH_SIZE)
	module.trainer = _fake_trainer(1)

	with pytest.raises(ValueError, match="yields no batches"):
		module.train_dataloader()


def test_train_dataloader_refuses_a_loader_of_another_length_than_the_steps():
	"""A loader that splits the examples rather than each batch yields
	fewer batches per rank than the schedules were laid out for."""

	dataset, X_valid, y_valid, _ = _data([1], 4)
	module = CherimoyaModule(_model([1]), lambda rank, world_size:
		_sampler_loader(dataset, rank, world_size), X_valid, y_valid,
		batch_size=BATCH_SIZE, steps_per_epoch=len(dataset) // BATCH_SIZE + 1)
	module.trainer = _fake_trainer(1)

	with pytest.raises(ValueError, match="laid out for"):
		module.train_dataloader()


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

	# 16 filters rather than 8: the Triton kernels need at least 16 channels.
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

	# The printed row is the log's row, rounded as the log has always
	# printed it.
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
#
# These use `_split_parameters` rather than restating the rule, so an edit
# to the routing logic is caught here instead of silently diverging from a
# copy.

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

	# remove_duplicate=False exposes any tensor reachable under two names.
	all_named = list(model.named_parameters(remove_duplicate=False))
	assert len(all_named) == len(list(model.named_parameters()))

	# ...and each optimizer must accept its bucket without complaint.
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
