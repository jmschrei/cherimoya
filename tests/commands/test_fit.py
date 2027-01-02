"""Wiring tests for `cherimoya fit` — confirms parameters flow into the
right downstream calls without actually training."""

import argparse
import json
import os

from unittest import mock

import pytest


@pytest.fixture(autouse=True)
def restore_num_threads():
	"""`fit.run` sets PyTorch's thread count for the whole process, so each
	test puts it back for the tests that follow."""

	import torch

	n_threads = torch.get_num_threads()
	yield
	torch.set_num_threads(n_threads)


@pytest.fixture
def fit_json(tmp_path):
	"""Write a minimal JSON that satisfies merge_parameters' required keys."""
	from cherimoya_cli.defaults import default_fit_parameters

	cfg = dict(default_fit_parameters)
	cfg['sequences'] = 'fake.fa'
	cfg['loci'] = 'fake.bed'
	cfg['negatives'] = 'fake_negatives.bed'
	cfg['signals'] = ['fake.bw']
	cfg['name'] = 'fit_wiring_test'
	cfg['device'] = 'cpu'
	cfg['num_workers'] = 3
	cfg['batch_size'] = 16

	path = tmp_path / "fit.json"
	path.write_text(json.dumps(cfg))
	return str(path)


class _FakeDataset:
	"""Stands in for the `PeakNegativeSampler` behind `PeakGenerator`."""

	peak_sequences = __import__('torch').zeros(4, 4, 16)
	negative_sequences = __import__('torch').zeros(4, 4, 16)

	def __len__(self):
		return 8


class _FakeLoader(list):
	dataset = _FakeDataset()


def _run_capturing_training_fit(fit_json, n_on_chroms=1):
	"""Run `fit.run` up to the training call and return its arguments.

	Data loading is faked and `cherimoya.training.fit` raises once it has
	recorded what it was given, so nothing trains.
	"""

	import torch

	from cherimoya_cli.commands import fit as fit_cmd

	captured = {}

	class _StopFit(Exception):
		pass

	def fake_fit(model, training_data, *args, **kwargs):
		captured.update(kwargs, model=model, training_data=training_data,
			valid=args)
		raise _StopFit()

	def fake_peak_generator(**kwargs):
		captured['peak_generator'] = kwargs
		captured['num_threads'] = torch.get_num_threads()
		return _FakeLoader([None] * 4)

	def fake_extract_loci(**kwargs):
		captured.setdefault('extract', {})[kwargs['loci']] = kwargs
		n = 2 if kwargs['loci'] == 'fake_negatives.bed' else 1
		return torch.zeros(n, 4, 16), torch.zeros(n, 1, 8)

	with mock.patch("cherimoya.io.PeakGenerator",
				side_effect=fake_peak_generator), \
			mock.patch("tangermeme.io._interleave_loci",
				return_value=[None] * n_on_chroms), \
			mock.patch("tangermeme.io.extract_loci",
				side_effect=fake_extract_loci), \
			mock.patch("cherimoya.training.fit", side_effect=fake_fit):
		with pytest.raises(_StopFit):
			fit_cmd.run(argparse.Namespace(parameters=fit_json))

	return captured


def test_fit_forwards_the_loader_settings_to_training(fit_json):
	"""`num_workers` and `batch_size` go to the training module, which
	builds the loader, and the dataset rather than PeakGenerator's loader
	is what it receives."""

	captured = _run_capturing_training_fit(fit_json)

	assert captured['num_workers'] == 3
	assert captured['batch_size'] == 16
	assert isinstance(captured['training_data'], _FakeDataset)


@pytest.mark.parametrize("negatives,labels", [("fake_negatives.bed",
	[1, 0, 0]), (None, None)])
def test_fit_validates_on_the_negatives_too(fit_json, negatives, labels):
	"""The validation negatives follow the peaks and are labeled 0."""

	cfg = json.loads(open(fit_json).read())
	cfg['negatives'] = negatives
	open(fit_json, 'w').write(json.dumps(cfg))

	captured = _run_capturing_training_fit(fit_json)
	X_valid, y_valid = captured['valid']
	assert len(X_valid) == len(y_valid) == len(labels or [1])
	if labels is None:
		assert captured['labels_valid'] is None
	else:
		assert captured['labels_valid'].tolist() == labels


@pytest.mark.parametrize("device,accelerator", [("cpu", "cpu"),
	("cuda", "gpu")])
def test_fit_maps_device_to_a_lightning_accelerator(fit_json, device,
	accelerator):
	cfg = json.loads(open(fit_json).read())
	cfg['device'] = device
	cfg['devices'] = 2
	open(fit_json, 'w').write(json.dumps(cfg))

	captured = _run_capturing_training_fit(fit_json)
	assert captured['accelerator'] == accelerator
	assert captured['devices'] == 2


@pytest.mark.parametrize("value", [None, False, True])
def test_fit_forwards_progress_bar(fit_json, value):
	cfg = json.loads(open(fit_json).read())
	cfg['progress_bar'] = value
	open(fit_json, 'w').write(json.dumps(cfg))

	assert _run_capturing_training_fit(fit_json)['progress_bar'] is value


def test_fit_json_without_progress_bar_merges_to_none(tmp_path):
	from cherimoya_cli.defaults import default_fit_parameters
	from cherimoya_cli.utils import merge_parameters

	cfg = dict(default_fit_parameters)
	cfg.update(sequences='fake.fa', loci='fake.bed', negatives='fake.bed',
		signals=['fake.bw'])
	del cfg['progress_bar']
	path = tmp_path / "fit.json"
	path.write_text(json.dumps(cfg))

	assert merge_parameters(str(path), default_fit_parameters)[
		'progress_bar'] is None


@pytest.mark.parametrize("value", [False, True])
def test_fit_forwards_resume(fit_json, value):
	cfg = json.loads(open(fit_json).read())
	cfg['resume'] = value
	open(fit_json, 'w').write(json.dumps(cfg))

	assert _run_capturing_training_fit(fit_json)['resume'] is value


def test_resume_is_off_by_default(tmp_path):
	"""A fit JSON that leaves `resume` out, and a pipeline's fit block, run
	as they always have, writing no resume file."""

	from cherimoya_cli.defaults import default_fit_parameters
	from cherimoya_cli.defaults import default_pipeline_parameters
	from cherimoya_cli.utils import merge_parameters

	assert default_fit_parameters['resume'] is False
	assert default_pipeline_parameters['fit_parameters']['resume'] is False

	cfg = dict(default_fit_parameters)
	cfg.update(sequences='fake.fa', loci='fake.bed', negatives='fake.bed',
		signals=['fake.bw'])
	del cfg['resume']
	path = tmp_path / "fit.json"
	path.write_text(json.dumps(cfg))

	assert merge_parameters(str(path), default_fit_parameters)['resume'] is False


def test_fit_schedules_count_the_partial_batch(fit_json):
	"""8 examples in batches of 16 is one step per epoch for the schedule,
	as a DataLoader counts it, with the default 2 warmup epochs and the
	20,000-step floor stretching the run to 20,000 epochs."""

	captured = _run_capturing_training_fit(fit_json)
	assert captured['n_warmup_steps'] == 2
	assert captured['max_epochs'] == 20000
	assert captured['n_decay_steps'] == 20000 - 2


def test_fit_launched_ranks_inherit_the_drawn_seed(fit_json, monkeypatch):
	"""A rank Lightning launches after the first re-runs `fit`, and must
	use the seed rank 0 drew rather than drawing its own."""

	cfg = json.loads(open(fit_json).read())
	cfg['random_state'] = None
	open(fit_json, 'w').write(json.dumps(cfg))

	monkeypatch.setenv("LOCAL_RANK", "1")
	monkeypatch.setenv("PL_GLOBAL_SEED", "1234")

	captured = _run_capturing_training_fit(fit_json)
	assert captured['peak_generator']['random_state'] == 1234


def test_fit_first_rank_ignores_a_seed_left_in_the_environment(fit_json,
	monkeypatch, capsys):
	cfg = json.loads(open(fit_json).read())
	cfg['random_state'] = None
	open(fit_json, 'w').write(json.dumps(cfg))

	monkeypatch.delenv("LOCAL_RANK", raising=False)
	monkeypatch.setenv("PL_GLOBAL_SEED", "1234")

	captured = _run_capturing_training_fit(fit_json)
	drawn = captured['peak_generator']['random_state']
	assert "Drew random_state={}".format(drawn) in capsys.readouterr().out


def _srun_seed(fit_json, monkeypatch, procid, step):
	cfg = json.loads(open(fit_json).read())
	cfg['random_state'] = None
	open(fit_json, 'w').write(json.dumps(cfg))

	monkeypatch.delenv("LOCAL_RANK", raising=False)
	monkeypatch.setenv("SLURM_NTASKS", "2")
	monkeypatch.setenv("SLURM_JOB_ID", "4242")
	monkeypatch.setenv("SLURM_STEP_ID", str(step))
	monkeypatch.setenv("SLURM_PROCID", str(procid))

	captured = _run_capturing_training_fit(fit_json)
	return captured['peak_generator']['random_state']


def test_fit_srun_ranks_derive_the_same_seed(fit_json, monkeypatch, capsys):
	"""`srun` starts every rank at once, so no rank can inherit another's
	draw. Each derives the seed from the job step, so they agree, and a new
	`srun` gets a new seed."""

	first = _srun_seed(fit_json, monkeypatch, procid=0, step=0)
	assert "Derived random_state={}".format(first) in capsys.readouterr().out

	assert _srun_seed(fit_json, monkeypatch, procid=1, step=0) == first
	assert _srun_seed(fit_json, monkeypatch, procid=0, step=1) != first


def test_default_fit_parameters_default_num_workers_is_one():
	from cherimoya_cli.defaults import (
		default_fit_parameters,
		default_pipeline_parameters,
	)
	assert default_fit_parameters['num_workers'] == 1
	assert default_pipeline_parameters['fit_parameters']['num_workers'] == 1


def test_default_fit_parameters_default_num_threads_is_four():
	from cherimoya_cli.defaults import (
		default_fit_parameters,
		default_pipeline_parameters,
	)
	assert default_fit_parameters['num_threads'] == 4
	assert default_pipeline_parameters['fit_parameters']['num_threads'] == 4


@pytest.mark.parametrize("num_threads", [1, 3])
def test_fit_sets_the_thread_count_before_loading_data(fit_json, num_threads):
	"""The thread count is in force when the training data is loaded, so
	PyTorch's thread pool starts at that size."""

	import torch

	cfg = json.loads(open(fit_json).read())
	cfg['num_threads'] = num_threads
	open(fit_json, 'w').write(json.dumps(cfg))

	captured = _run_capturing_training_fit(fit_json)
	assert captured['num_threads'] == num_threads
	assert torch.get_num_threads() == num_threads


@pytest.mark.parametrize("devices,own,expected", [(1, None, None),
	(2, None, "3"), (-1, None, "3"), (2, "8", "8")])
def test_fit_keeps_lightning_from_replacing_the_thread_count(fit_json,
	monkeypatch, devices, own, expected):
	from lightning.fabric.utilities.distributed import (
		_set_num_threads_if_needed)

	import torch

	monkeypatch.setenv("OMP_NUM_THREADS", own or "")
	if own is None:
		monkeypatch.delenv("OMP_NUM_THREADS")

	with open(fit_json) as f:
		cfg = json.load(f)
	cfg.update(num_threads=3, devices=devices)
	with open(fit_json, "w") as f:
		json.dump(cfg, f)

	_run_capturing_training_fit(fit_json)
	assert os.environ.get("OMP_NUM_THREADS") == expected
	if devices != 1:
		_set_num_threads_if_needed(2)
		assert torch.get_num_threads() == 3


def test_fit_null_num_threads_keeps_the_thread_count(fit_json):
	import torch

	torch.set_num_threads(2)

	cfg = json.loads(open(fit_json).read())
	cfg['num_threads'] = None
	open(fit_json, 'w').write(json.dumps(cfg))

	assert _run_capturing_training_fit(fit_json)['num_threads'] == 2


def test_default_fit_parameters_disable_early_stopping():
	"""Early stopping is off by default in both the fit defaults and the
	fit block of the pipeline defaults, matching `cherimoya.training.fit`'s
	``early_stopping=None``. A non-None default here would cut the cosine
	learning rate schedule -- laid out over ``max_epochs`` -- short."""

	from cherimoya_cli.defaults import (
		default_fit_parameters,
		default_pipeline_parameters,
	)
	assert default_fit_parameters['early_stopping'] is None
	assert default_pipeline_parameters['fit_parameters']['early_stopping'] is None


def test_fit_json_without_early_stopping_merges_to_none(tmp_path):
	"""A hand-written fit JSON that omits ``early_stopping`` must merge to
	None rather than raising 'Must provide value', since merge_parameters
	rejects a missing key whose default is None unless it is whitelisted."""

	from cherimoya_cli.defaults import default_fit_parameters
	from cherimoya_cli.utils import merge_parameters

	cfg = dict(default_fit_parameters)
	cfg['sequences'] = 'fake.fa'
	cfg['loci'] = 'fake.bed'
	cfg['negatives'] = 'fake_negatives.bed'
	cfg['signals'] = ['fake.bw']
	del cfg['early_stopping']

	path = tmp_path / "fit.json"
	path.write_text(json.dumps(cfg))

	assert merge_parameters(str(path), default_fit_parameters)['early_stopping'] is None


def test_fit_forwards_grouped_signals_to_peak_generator(tmp_path):
	"""When the JSON gives a grouped signals spec, fit.run must
	forward the inferred signal_groups (and control_groups) to
	PeakGenerator. Without this the structured form would be flattened
	to "all unstranded" downstream."""

	from cherimoya_cli.commands import fit as fit_cmd
	from cherimoya_cli.defaults import default_fit_parameters

	cfg = dict(default_fit_parameters)
	cfg['sequences'] = 'fake.fa'
	cfg['loci'] = 'fake.bed'
	cfg['negatives'] = 'fake_negatives.bed'
	cfg['signals'] = ['atac.bw', ['ctcf.+.bw', 'ctcf.-.bw']]
	cfg['controls'] = [['ctl.+.bw', 'ctl.-.bw']]
	cfg['name'] = 'fit_wiring_groups_test'
	cfg['device'] = 'cpu'

	path = tmp_path / "fit.json"
	path.write_text(json.dumps(cfg))

	captured = {}

	class _StopFit(Exception):
		pass

	def fake_peak_generator(**kwargs):
		captured.update(kwargs)
		raise _StopFit()

	with mock.patch(
			"cherimoya.io.PeakGenerator", side_effect=fake_peak_generator):
		try:
			fit_cmd.run(argparse.Namespace(parameters=str(path)))
		except _StopFit:
			pass
		except Exception:
			if not captured:
				raise

	assert captured.get('signal_groups') == [1, 2], (
		"signal_groups not forwarded; got {!r}".format(
			captured.get('signal_groups')))
	assert captured.get('control_groups') == [2], (
		"control_groups not forwarded; got {!r}".format(
			captured.get('control_groups')))


def test_fit_does_not_flatten_signals_for_downstream_evaluate(tmp_path):
	"""fit.run hands ``parameters['signals']`` to PeakGenerator and
	(at the end of training) deepcopies the same dict into the
	evaluate JSON. If fit silently re-writes ``signals`` to its flat
	form, a stranded pair ``[[+, -]]`` becomes ``[+, -]`` in the
	evaluate JSON, which then re-parses as two *unstranded* channels
	— the same bug the grouping API was added to prevent. Pin the
	contract by snapshotting what PeakGenerator actually receives."""

	from cherimoya_cli.commands import fit as fit_cmd
	from cherimoya_cli.defaults import default_fit_parameters

	original_signals = [['ctcf.+.bw', 'ctcf.-.bw']]
	cfg = dict(default_fit_parameters)
	cfg['sequences'] = 'fake.fa'
	cfg['loci'] = 'fake.bed'
	cfg['negatives'] = 'fake_negatives.bed'
	cfg['signals'] = original_signals
	cfg['name'] = str(tmp_path / 'fit_eval_roundtrip')
	cfg['device'] = 'cpu'

	path = tmp_path / "fit.json"
	path.write_text(json.dumps(cfg))

	captured = {}

	class _StopFit(Exception):
		pass

	def fake_peak_generator(**kwargs):
		captured.update(kwargs)
		raise _StopFit()

	with mock.patch(
			"cherimoya.io.PeakGenerator", side_effect=fake_peak_generator):
		try:
			fit_cmd.run(argparse.Namespace(parameters=str(path)))
		except _StopFit:
			pass
		except Exception:
			if not captured:
				raise

	assert captured.get('signals') == original_signals, (
		"fit flattened the structured signals form before PeakGenerator: "
		"got {!r}".format(captured.get('signals')))


def _run_capturing_peak_generator(path):
	"""Run fit.run and return the kwargs PeakGenerator was called with.

	Execution stops at that call, which is far enough to see every
	parameter the sampler is given but short of any real IO.
	"""

	from cherimoya_cli.commands import fit as fit_cmd

	captured = {}

	class _StopFit(Exception):
		pass

	def fake_peak_generator(**kwargs):
		captured.update(kwargs)
		raise _StopFit()

	with mock.patch("cherimoya.io.PeakGenerator",
			side_effect=fake_peak_generator):
		try:
			fit_cmd.run(argparse.Namespace(parameters=str(path)))
		except _StopFit:
			pass
		except Exception:
			if not captured:
				raise

	assert captured, "PeakGenerator was never called"
	return captured


def test_default_fit_parameters_random_state_is_zero():
	"""Training is seeded by default. The nested pipeline copy stays
	None so that `_extract_set` lets the top-level value through — a 0
	there would shadow whatever the user set at the top level."""

	from cherimoya_cli.defaults import (
		default_fit_parameters,
		default_pipeline_parameters,
	)
	assert default_fit_parameters['random_state'] == 0
	assert default_pipeline_parameters['random_state'] == 0
	assert default_pipeline_parameters['fit_parameters']['random_state'] is None


def test_pipeline_random_state_reaches_the_fit_json():
	"""The top-level pipeline seed must survive `_extract_set` into the
	fit JSON, since that is the dict the fit step actually reads."""

	from cherimoya_cli.defaults import (
		default_fit_parameters,
		default_pipeline_parameters,
	)
	from cherimoya_cli.utils import _extract_set

	parameters = dict(default_pipeline_parameters)
	parameters['random_state'] = 7

	extracted = _extract_set(parameters, default_fit_parameters,
		'fit_parameters')
	assert extracted['random_state'] == 7


def test_fit_forwards_random_state_to_peak_generator(fit_json):
	"""The sampler's draw order is the half of reproducibility that was
	already wired; confirm an explicit seed still reaches it."""

	import json as _json

	cfg = _json.loads(open(fit_json).read())
	cfg['random_state'] = 42
	open(fit_json, 'w').write(_json.dumps(cfg))

	captured = _run_capturing_peak_generator(fit_json)
	assert captured.get('random_state') == 42


def test_fit_accepts_a_json_without_random_state(tmp_path):
	"""merge_parameters rejects a missing key whose default is None, so
	before the default became 0 a hand-written JSON that left the seed
	out failed outright rather than falling back to it."""

	from cherimoya_cli.defaults import default_fit_parameters

	cfg = dict(default_fit_parameters)
	del cfg['random_state']
	cfg['sequences'] = 'fake.fa'
	cfg['loci'] = 'fake.bed'
	cfg['negatives'] = 'fake_negatives.bed'
	cfg['signals'] = ['fake.bw']
	cfg['name'] = 'fit_random_state_default_test'
	cfg['device'] = 'cpu'

	path = tmp_path / "fit.json"
	path.write_text(json.dumps(cfg))

	captured = _run_capturing_peak_generator(path)
	assert captured.get('random_state') == 0


def test_fit_draws_and_announces_a_null_random_state(fit_json, capsys):
	"""A null seed means "pick one and tell me", not "stay unseeded".
	The drawn value has to be printed regardless of `verbose`, because
	a run that dies before the evaluate JSON is written leaves no other
	record of it."""

	import json as _json

	cfg = _json.loads(open(fit_json).read())
	cfg['random_state'] = None
	cfg['verbose'] = False
	open(fit_json, 'w').write(_json.dumps(cfg))

	captured = _run_capturing_peak_generator(fit_json)

	drawn = captured.get('random_state')
	assert isinstance(drawn, int), (
		"a null random_state must be resolved to an integer before the "
		"sampler is built; got {!r}".format(drawn))

	out = capsys.readouterr().out
	assert "Drew random_state={}".format(drawn) in out


def test_fit_seeds_the_model_initialization(fit_json):
	"""The seed has to reach the model as well as the sampler — the
	initialization is the larger source of run-to-run variance, and it
	was the half that nothing seeded before."""

	import torch

	from cherimoya_cli.commands import fit as fit_cmd

	captured = {}

	class _StopFit(Exception):
		pass

	def fake_extract_loci(**kwargs):
		return torch.zeros(1, 4, 16), torch.zeros(1, 1, 8)

	def fake_model(**kwargs):
		captured.update(kwargs)
		raise _StopFit()

	with mock.patch("cherimoya.io.PeakGenerator",
				return_value=_FakeLoader([None] * 4)), \
			mock.patch("tangermeme.io._interleave_loci", return_value=[None]), \
			mock.patch("tangermeme.io.extract_loci",
				side_effect=fake_extract_loci), \
			mock.patch("cherimoya.Cherimoya", side_effect=fake_model):
		try:
			fit_cmd.run(argparse.Namespace(parameters=fit_json))
		except _StopFit:
			pass
		except Exception:
			if not captured:
				raise

	assert captured, "Cherimoya was never constructed"
	assert captured.get('random_state') == 0


# --------- the minimum step count ----------------------------------------

def test_default_min_total_steps_is_twenty_thousand():
	"""An epoch is one pass over the peaks, so `max_epochs` alone buys a
	step count proportional to peak count. The floor is on by default in
	both the fit defaults and the fit block of the pipeline defaults."""

	from cherimoya_cli.defaults import (
		default_fit_parameters,
		default_pipeline_parameters,
	)
	assert default_fit_parameters['min_total_steps'] == 20000
	assert (default_pipeline_parameters['fit_parameters']['min_total_steps']
		== 20000)


def test_min_steps_extends_a_short_run():
	"""14 batches of peaks over 20 epochs is 280 steps, far under the
	floor, so the run is extended to the epoch count that reaches it."""

	from cherimoya_cli.commands.fit import _max_epochs_for_min_steps

	assert _max_epochs_for_min_steps(20, 14, 20000) == 1429
	assert 1429 * 14 >= 20000


def test_min_steps_rounds_up_rather_than_landing_short():
	"""The division has to round up: 20 epochs of 999 is 19,980, and an
	epoch count that lands one step under the floor would defeat it."""

	from cherimoya_cli.commands.fit import _max_epochs_for_min_steps

	assert _max_epochs_for_min_steps(20, 999, 20000) == 21
	assert 21 * 999 >= 20000


def test_min_steps_leaves_a_long_enough_run_alone():
	"""An accessibility-shaped experiment has thousands of batches per
	epoch and already clears the floor, so nothing changes. Equality
	counts as clearing it."""

	from cherimoya_cli.commands.fit import _max_epochs_for_min_steps

	assert _max_epochs_for_min_steps(20, 2700, 20000) == 20
	assert _max_epochs_for_min_steps(20, 1000, 20000) == 20


def test_min_steps_null_disables_the_floor():
	"""`min_total_steps: null` is the escape hatch for a short run, e.g. a
	smoke test that sets max_epochs to 1."""

	from cherimoya_cli.commands.fit import _max_epochs_for_min_steps

	assert _max_epochs_for_min_steps(20, 14, None) == 20
	assert _max_epochs_for_min_steps(1, 14, None) == 1


def test_min_steps_tolerates_an_empty_training_set():
	"""`len(training_data)` can be zero if every locus was filtered out.
	Dividing by it would raise before the clearer error downstream."""

	from cherimoya_cli.commands.fit import _max_epochs_for_min_steps

	assert _max_epochs_for_min_steps(20, 0, 20000) == 20


def test_fit_json_without_min_total_steps_merges_to_the_default(tmp_path):
	"""A fit JSON written before this parameter existed still runs, and
	picks up the floor rather than failing on the missing key."""

	from cherimoya_cli.defaults import default_fit_parameters
	from cherimoya_cli.utils import merge_parameters

	cfg = dict(default_fit_parameters)
	del cfg['min_total_steps']
	path = tmp_path / "fit.json"
	path.write_text(json.dumps(cfg))

	assert merge_parameters(str(path), default_fit_parameters
		)['min_total_steps'] == 20000


# --------- fixed loss weights ---------------------------------------------

def test_default_loss_weights_is_none():
	"""The Kendall weights stay the default. Turning the fixed weights on
	is opt-in, in both the fit defaults and the fit block of the pipeline
	defaults."""

	from cherimoya_cli.defaults import (
		default_fit_parameters,
		default_pipeline_parameters,
	)
	assert default_fit_parameters['loss_weights'] is None
	assert default_pipeline_parameters['fit_parameters']['loss_weights'] is None


def test_fit_json_without_loss_weights_merges_to_none(tmp_path):
	"""``loss_weights`` defaults to None, and ``merge_parameters`` rejects a
	missing key whose default is None unless it is whitelisted. A fit JSON
	written before this parameter existed must still run."""

	from cherimoya_cli.defaults import default_fit_parameters
	from cherimoya_cli.utils import merge_parameters

	cfg = dict(default_fit_parameters)
	del cfg['loss_weights']
	path = tmp_path / "fit.json"
	path.write_text(json.dumps(cfg))

	assert merge_parameters(str(path), default_fit_parameters
		)['loss_weights'] is None


def test_fit_json_loss_weights_survives_as_a_pair(tmp_path):
	"""JSON has no tuple, so the pair arrives as a list; ``fit`` unpacks it
	either way and the values must not be coerced or reordered."""

	from cherimoya_cli.defaults import default_fit_parameters
	from cherimoya_cli.utils import merge_parameters

	cfg = dict(default_fit_parameters)
	cfg['loss_weights'] = [1.333, 0.274]
	path = tmp_path / "fit.json"
	path.write_text(json.dumps(cfg))

	merged = merge_parameters(str(path), default_fit_parameters)
	w0, w1 = merged['loss_weights']
	assert (w0, w1) == (1.333, 0.274)


# --------- the verbose loss-balance line ----------------------------------

def test_loss_balance_summary_reports_the_sgd_optimizer_by_default():
	"""With the Kendall weights in use, `lw_optimizer` is training `lw0`
	and `lw1`, so its hyperparameters are what the run is governed by."""

	from cherimoya_cli.commands.fit import _loss_balance_summary

	summary = _loss_balance_summary(None, 0.01, 0.0, 0.9)
	assert summary == "SGD Optimizer (lw): lr=0.01, wd=0.0, momentum=0.9"


def test_loss_balance_summary_reports_the_fixed_weights():
	"""When `loss_weights` is given, `lw0` and `lw1` stop receiving
	gradient, so the SGD hyperparameters describe an optimizer that does
	nothing. The constants actually balancing the two losses are reported
	instead, and none of the SGD values leak into the line."""

	from cherimoya_cli.commands.fit import _loss_balance_summary

	summary = _loss_balance_summary((1.333, 0.274), 0.01, 0.0, 0.9)
	assert "1.333" in summary
	assert "0.274" in summary
	assert "SGD" not in summary
	assert "momentum" not in summary


def test_loss_balance_summary_accepts_the_pair_as_a_list():
	"""JSON has no tuple, so `parameters['loss_weights']` arrives as a
	list and must be reported the same way a tuple is."""

	from cherimoya_cli.commands.fit import _loss_balance_summary

	assert (_loss_balance_summary([1.333, 0.274], 0.01, 0.0, 0.9)
		== _loss_balance_summary((1.333, 0.274), 0.01, 0.0, 0.9))


@pytest.mark.parametrize("loss_weights,expected,forbidden", [
	(None, "SGD Optimizer (lw): lr=", "Fixed Loss Weights"),
	([1.333, 0.274], "Fixed Loss Weights: profile=1.333, count=0.274",
		"SGD Optimizer (lw)"),
])
def test_fit_banner_names_the_loss_balancing_in_force(fit_json, capsys,
	loss_weights, expected, forbidden):
	"""End to end through `fit.run`: with `verbose` on, the banner must
	name whichever scheme the run uses -- the `lw_*` optimizer when the
	weights are learned, the constants when they are fixed and that
	optimizer is inert. Training is cut off at `cherimoya.training.fit`,
	which is the call the banner immediately precedes."""

	import json as _json

	import torch

	from cherimoya_cli.commands import fit as fit_cmd

	cfg = _json.loads(open(fit_json).read())
	cfg['loss_weights'] = loss_weights
	cfg['verbose'] = True
	cfg['n_layers'] = 2
	cfg['n_filters'] = 8
	open(fit_json, 'w').write(_json.dumps(cfg))

	class _StopFit(Exception):
		pass

	def fake_extract_loci(**kwargs):
		return torch.zeros(1, 4, 16), torch.zeros(1, 1, 8)

	with mock.patch("cherimoya.io.PeakGenerator",
				return_value=_FakeLoader([None] * 4)), \
			mock.patch("tangermeme.io._interleave_loci", return_value=[None]), \
			mock.patch("tangermeme.io.extract_loci",
				side_effect=fake_extract_loci), \
			mock.patch("cherimoya.training.fit", side_effect=_StopFit()):
		with pytest.raises(_StopFit):
			fit_cmd.run(argparse.Namespace(parameters=fit_json))

	out = capsys.readouterr().out
	assert expected in out
	assert forbidden not in out


@pytest.mark.parametrize("ratio,shown", [(0.25, "1:0.25 "), (1, "1:1 "),
	(0, "1:0 ")])
def test_fit_prints_a_negative_ratio_of_any_number(fit_json, capsys, ratio,
	shown):
	with open(fit_json) as f:
		cfg = json.load(f)
	cfg.update(negative_ratio=ratio, verbose=True)
	with open(fit_json, "w") as f:
		json.dump(cfg, f)

	_run_capturing_training_fit(fit_json)
	assert "Negative Ratio: " + shown in capsys.readouterr().out


def _run_fit_evaluations(fit_json, tmp_path, monkeypatch):
	"""Run `fit.run` through its evaluate step with training and data
	loading faked, and return the evaluate JSONs it passed on, in order."""

	import types

	import torch

	from cherimoya_cli.commands import fit as fit_cmd

	monkeypatch.chdir(tmp_path)
	evaluated = []

	def fake_extract_loci(**kwargs):
		return torch.zeros(1, 4, 16), torch.zeros(1, 1, 8)

	def fake_evaluate(args):
		evaluated.append((args.parameters, json.loads(open(args.parameters).read())))

	with mock.patch("cherimoya.io.PeakGenerator",
				return_value=_FakeLoader([None] * 4)), \
			mock.patch("tangermeme.io._interleave_loci", return_value=[None]), \
			mock.patch("tangermeme.io.extract_loci",
				side_effect=fake_extract_loci), \
			mock.patch("cherimoya.training.fit",
				return_value=types.SimpleNamespace(is_global_zero=True)), \
			mock.patch("cherimoya_cli.commands.evaluate.run",
				side_effect=fake_evaluate):
		fit_cmd.run(argparse.Namespace(parameters=fit_json))

	return evaluated


def test_fit_evaluates_the_validation_and_test_chromosomes(fit_json, tmp_path,
	monkeypatch):
	from cherimoya_cli.defaults import test_chroms, validation_chroms

	evaluated = _run_fit_evaluations(fit_json, tmp_path, monkeypatch)

	assert [(name, cfg['chroms'], cfg['performance_filename'], cfg['model'])
		for name, cfg in evaluated] == [
		("fit_wiring_test.validation.evaluate.json", validation_chroms,
			"fit_wiring_test.validation.performance.tsv", "fit_wiring_test.torch"),
		("fit_wiring_test.test.evaluate.json", test_chroms,
			"fit_wiring_test.test.performance.tsv", "fit_wiring_test.torch"),
	]


def test_fit_skips_the_test_evaluation_without_test_chromosomes(fit_json,
	tmp_path, monkeypatch):
	cfg = json.loads(open(fit_json).read())
	cfg['test_chroms'] = None
	open(fit_json, 'w').write(json.dumps(cfg))

	evaluated = _run_fit_evaluations(fit_json, tmp_path, monkeypatch)
	assert [name for name, _ in evaluated] == [
		"fit_wiring_test.validation.evaluate.json"]


@pytest.mark.parametrize("key", ["validation_chroms", "test_chroms"])
def test_fit_refuses_chromosomes_shared_between_splits(fit_json, key):
	from cherimoya_cli.commands import fit as fit_cmd

	cfg = json.loads(open(fit_json).read())
	cfg[key] = cfg[key] + ["chr2"]
	open(fit_json, 'w').write(json.dumps(cfg))

	with pytest.raises(ValueError, match="training_chroms and {} share "
		r"\['chr2'\]".format(key)):
		fit_cmd.run(argparse.Namespace(parameters=fit_json))


def test_fit_builds_the_model_with_the_compile_setting(fit_json):
	cfg = json.loads(open(fit_json).read())
	cfg['compile'] = False
	cfg['n_filters'], cfg['n_layers'] = 8, 2
	open(fit_json, 'w').write(json.dumps(cfg))

	model = _run_capturing_training_fit(fit_json)['model']
	assert model._compile is False


def test_fit_centers_validation_peaks_as_training_does(fit_json):
	"""With `summits`, the validation peaks are centered on the summit like
	the training peaks; the negatives, which have no summit, are not."""

	cfg = json.loads(open(fit_json).read())
	cfg['summits'] = True
	open(fit_json, 'w').write(json.dumps(cfg))

	captured = _run_capturing_training_fit(fit_json)
	assert captured['peak_generator']['summits'] is True
	assert captured['extract']['fake.bed']['summits'] is True
	assert captured['extract']['fake_negatives.bed'].get('summits', False) is False


def test_fit_validates_without_negatives_on_the_validation_chromosomes(
	fit_json):
	"""A negatives file with nothing on the validation chromosomes leaves
	the validation set to the peaks rather than failing in extract_loci."""

	captured = _run_capturing_training_fit(fit_json, n_on_chroms=0)
	X_valid, _ = captured['valid']
	assert len(X_valid) == 1
	assert captured['labels_valid'] is None
	assert 'fake_negatives.bed' not in captured['extract']


def test_fit_releases_the_training_data_before_evaluating(fit_json, tmp_path,
	monkeypatch):
	"""The evaluation after training reads the saved model and extracts its
	own loci, so the training dataset and the validation tensors, which
	the trainer holds through its module, are no longer alive when it
	starts. Held, they stack under the evaluation's own arrays and set the
	run's peak memory."""

	import gc
	import weakref

	import torch

	from cherimoya_cli.commands import fit as fit_cmd

	monkeypatch.chdir(tmp_path)
	refs, alive = {}, []

	class _Dataset(_FakeDataset):
		pass

	class _Trainer:
		is_global_zero = True

		def __init__(self, held):
			self.held = held

	def fake_peak_generator(**kwargs):
		loader = _FakeLoader([None] * 4)
		loader.dataset = _Dataset()
		refs['training_data'] = weakref.ref(loader.dataset)
		return loader

	def fake_extract_loci(**kwargs):
		n = 2 if kwargs['loci'] == 'fake_negatives.bed' else 1
		values = torch.zeros(n, 4, 16), torch.zeros(n, 1, 8)
		refs[kwargs['loci']] = [weakref.ref(value) for value in values]
		return values

	def fake_fit(model, training_data, *args, **kwargs):
		refs['valid'] = [weakref.ref(value) for value in args]
		return _Trainer([model, training_data, args])

	def fake_evaluate(args):
		gc.collect()
		alive.append(sorted(name for name, ref in refs.items()
			if (ref() is not None if not isinstance(ref, list) else
				any(r() is not None for r in ref))))

	# Plain functions rather than mocks, which would hold every argument
	# they were called with.
	with mock.patch("cherimoya.io.PeakGenerator", new=fake_peak_generator), \
			mock.patch("tangermeme.io._interleave_loci",
				new=lambda *args, **kwargs: [None]), \
			mock.patch("tangermeme.io.extract_loci", new=fake_extract_loci), \
			mock.patch("cherimoya.training.fit", new=fake_fit), \
			mock.patch("cherimoya_cli.commands.evaluate.run",
				new=fake_evaluate):
		fit_cmd.run(argparse.Namespace(parameters=fit_json))

	assert alive == [[], []]


def test_fit_releases_the_training_data_on_other_ranks(fit_json, tmp_path,
	monkeypatch):
	"""A rank other than 0 does not evaluate, and lets the training and
	validation tensors go before it returns. Lightning's trainer holds them
	in reference cycles, which returning alone does not free, and the
	rank's process stays alive while rank 0 evaluates. The fake trainer
	holds them in a cycle too, and automatic collection is off while the
	command runs, so only the command's own collection can free them."""

	import gc
	import weakref

	import torch

	from cherimoya_cli.commands import fit as fit_cmd

	monkeypatch.chdir(tmp_path)
	refs, evaluated = {}, []

	class _Dataset(_FakeDataset):
		pass

	class _Trainer:
		is_global_zero = False

		def __init__(self, held):
			self.held = held
			self.cycle = self

	def fake_peak_generator(**kwargs):
		loader = _FakeLoader([None] * 4)
		loader.dataset = _Dataset()
		refs['training_data'] = [weakref.ref(loader.dataset)]
		return loader

	def fake_extract_loci(**kwargs):
		n = 2 if kwargs['loci'] == 'fake_negatives.bed' else 1
		values = torch.zeros(n, 4, 16), torch.zeros(n, 1, 8)
		refs[kwargs['loci']] = [weakref.ref(value) for value in values]
		return values

	def fake_fit(model, training_data, *args, **kwargs):
		refs['valid'] = [weakref.ref(value) for value in args]
		return _Trainer([model, training_data, args])

	gc.collect()
	gc.disable()
	try:
		# Plain functions rather than mocks, which would hold every argument
		# they were called with.
		with mock.patch("cherimoya.io.PeakGenerator",
					new=fake_peak_generator), \
				mock.patch("tangermeme.io._interleave_loci",
					new=lambda *args, **kwargs: [None]), \
				mock.patch("tangermeme.io.extract_loci",
					new=fake_extract_loci), \
				mock.patch("cherimoya.training.fit", new=fake_fit), \
				mock.patch("cherimoya_cli.commands.evaluate.run",
					new=lambda args: evaluated.append(args)):
			fit_cmd.run(argparse.Namespace(parameters=fit_json))

		alive = sorted(name for name, weak in refs.items()
			if any(ref() is not None for ref in weak))
	finally:
		gc.enable()

	assert evaluated == []
	assert alive == []


@pytest.mark.parametrize("signal_dtype,control_dtype", [(None, None),
	("uint16", "float16")])
def test_fit_reads_every_signal_in_the_requested_dtypes(fit_json,
	signal_dtype, control_dtype):
	"""The training set, the validation peaks and the validation negatives
	are all read in the dtypes the JSON gives, float32 when it gives none."""

	cfg = json.loads(open(fit_json).read())
	for key, value in (("signal_dtype", signal_dtype), ("control_dtype",
		control_dtype)):
		del cfg[key]
		if value is not None:
			cfg[key] = value
	open(fit_json, 'w').write(json.dumps(cfg))

	captured = _run_capturing_training_fit(fit_json)
	expected = (signal_dtype or "float32", control_dtype or "float32")

	assert (captured['peak_generator']['signal_dtype'],
		captured['peak_generator']['control_dtype']) == expected
	assert len(captured['extract']) == 2
	for kwargs in captured['extract'].values():
		assert (kwargs['signal_dtype'], kwargs['in_signal_dtype']) == expected


def test_fit_holds_figwig_signals_in_the_dtype_of_their_tracks(fit_json,
	tmp_path):
	"""The training and the validation data are held in the same dtype, and
	the controls, bigWigs here, are looked at on their own."""

	import numpy

	from figwig import write_figwig

	path = str(tmp_path / "x.fw")
	write_figwig(path, {"chr1": 100}, [dict(name="a", dtype="uint8"),
		dict(name="b", dtype="uint16")], "chr1", [0],
		numpy.ones((1, 2, 100), dtype=numpy.uint8))

	cfg = json.loads(open(fit_json).read())
	assert (cfg["signal_dtype"], cfg["control_dtype"]) == ("auto", "auto")
	cfg["signals"], cfg["controls"] = [path], ["ctl.bw"]
	open(fit_json, 'w').write(json.dumps(cfg))

	captured = _run_capturing_loader_dtypes(fit_json)
	assert captured == [("uint16", "float32")] * 3


def _run_capturing_loader_dtypes(fit_json):
	"""The `(signal, control)` dtypes of each of `fit.run`'s three reads."""

	import torch

	from cherimoya_cli.commands import fit as fit_cmd

	seen = []

	class _StopFit(Exception):
		pass

	def fake_peak_generator(**kwargs):
		seen.append((kwargs["signal_dtype"], kwargs["control_dtype"]))
		return _FakeLoader([None] * 4)

	def fake_extract_loci(**kwargs):
		seen.append((kwargs["signal_dtype"], kwargs["in_signal_dtype"]))
		return torch.zeros(1, 4, 16), torch.zeros(1, 2, 8), torch.zeros(1, 1, 16)

	with mock.patch("cherimoya.io.PeakGenerator",
				side_effect=fake_peak_generator), \
			mock.patch("tangermeme.io._interleave_loci", return_value=[None]), \
			mock.patch("tangermeme.io.extract_loci",
				side_effect=fake_extract_loci), \
			mock.patch("cherimoya.training.fit", side_effect=_StopFit):
		with pytest.raises(_StopFit):
			fit_cmd.run(argparse.Namespace(parameters=fit_json))

	return seen


def test_fit_takes_an_empty_list_of_controls_for_none(fit_json):
	with open(fit_json) as infile:
		cfg = json.load(infile)
	cfg["controls"] = []
	with open(fit_json, "w") as outfile:
		json.dump(cfg, outfile)
	assert _run_capturing_peak_generator(fit_json)["controls"] is None
