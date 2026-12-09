# This file is named for cherimoya_cli/commands/fit.py. It checks that
# parameters reach the right downstream calls, with data loading and training
# faked, and the evaluate step that runs after training.
"""Wiring tests for `cherimoya fit` — confirms parameters flow into the
right downstream calls without actually training."""

import argparse
import json
import pathlib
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

	# Include every key from the defaults so merge_parameters' "missing
	# required" check passes (it errors when a key is absent and its
	# default is None outside a small whitelist). Then override the
	# values we care about for the test.
	cfg = dict(default_fit_parameters)
	cfg['sequences'] = 'fake.fa'
	cfg['loci'] = 'fake.bed'
	cfg['negatives'] = 'fake_negatives.bed'
	cfg['signals'] = ['fake.bw']
	cfg['name'] = 'fit_wiring_test'
	cfg['device'] = 'cpu'
	cfg['num_workers'] = 3   # the value we want to verify is forwarded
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

	# One validation peak, and two validation negatives.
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
	# One unstranded ATAC group + one stranded TF group; per-group
	# counts mean signal_groups=[1, 2].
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

	# PeakGenerator must see the *structured* signals form. If fit had
	# pre-flattened it the assertion below would fail with
	# `signals == ['ctcf.+.bw', 'ctcf.-.bw']` (two unstranded tracks).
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
		# (sequences, signals); controls are absent in the fixture JSON.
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
#
# These import `_max_epochs_for_min_steps` from the fit command rather than
# restating the rule, so an edit to it is caught here instead of silently
# diverging from a copy.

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
#
# `_loss_balance_summary` is tested directly, where the rule lives; the
# banner test below checks that `fit.run` prints its line.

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


def _set(fit_json, **values):
	path = pathlib.Path(fit_json)
	cfg = json.loads(path.read_text())
	cfg.update(values)
	path.write_text(json.dumps(cfg))


@pytest.fixture
def plugin_calls():
	from tests.commands import plugins

	plugins.CALLS.clear()
	yield plugins.CALLS
	plugins.CALLS.clear()


def test_default_fit_parameters_load_no_data_functions():
	"""Both keys default to null, which keeps fit's own data loading."""

	from cherimoya_cli.defaults import default_fit_parameters

	assert default_fit_parameters['training_loader'] is None
	assert default_fit_parameters['validation_data'] is None
	assert default_fit_parameters['steps_per_epoch'] is None


def test_fit_trains_from_the_named_training_loader(fit_json, plugin_calls):
	"""A `training_loader` replaces PeakGenerator, and training receives
	the function itself, to call once per device."""

	from tests.commands import plugins

	_set(fit_json, training_loader="tests.commands.plugins:training_loader")

	captured = _run_capturing_training_fit(fit_json)

	assert 'peak_generator' not in captured
	assert captured['training_data'] is plugins.training_loader


def test_fit_binds_the_training_loader_s_kwargs(fit_json, plugin_calls):
	"""The kwargs are bound to the function, and the schedules are laid out
	from the length of the loader it builds for one device."""

	_set(fit_json, training_loader={
		"target": "tests.commands.plugins:training_loader",
		"kwargs": {"n_batches": 5, "tag": "a"}}, min_total_steps=None)

	captured = _run_capturing_training_fit(fit_json)
	captured['training_data'](3, 4)

	assert plugin_calls == [("training_loader", 0, 1, 5, "a"),
		("training_loader", 3, 4, 5, "a")]
	assert captured['n_warmup_steps'] == 5 * 2
	assert captured['n_decay_steps'] == 5 * (20 - 2)


@pytest.mark.parametrize("controls", [False, True])
def test_fit_validates_on_the_named_validation_data(fit_json, plugin_calls,
	controls):
	"""A `validation_data` replaces the validation reads, and what it
	returns is what training validates on."""

	_set(fit_json, controls=["fake_control.bw"] if controls else None,
		in_window=16, out_window=8, validation_data={
			"target": "tests.commands.plugins:validation_data",
			"kwargs": {"n_peaks": 3, "n_negatives": 2, "controls": controls}})

	captured = _run_capturing_training_fit(fit_json)
	X_valid, y_valid = captured['valid']

	assert 'extract' not in captured
	assert plugin_calls == [("validation_data", 3, 2, controls)]
	assert len(X_valid) == len(y_valid) == 5
	assert captured['labels_valid'].tolist() == [1, 1, 1, 0, 0]
	assert (captured['X_ctl_valid'] is not None) == controls


def test_fit_refuses_validation_data_without_four_items(fit_json):
	"""Both functions are named so that nothing reads the fake files."""

	_set(fit_json, training_loader="tests.commands.plugins:training_loader",
		validation_data="tests.commands.plugins:validation_pair")

	from cherimoya_cli.commands import fit as fit_cmd

	with pytest.raises(ValueError, match="got 2 items"):
		fit_cmd.run(argparse.Namespace(parameters=fit_json))


def test_fit_trains_from_the_named_functions_alone(tmp_path, monkeypatch):
	"""With both functions named, a fit runs end to end without any of the
	data files: `signals` only declares the tracks, and the evaluation
	that would read them is switched off."""

	from cherimoya_cli.commands import fit as fit_cmd
	from cherimoya_cli.defaults import default_fit_parameters

	cfg = dict(default_fit_parameters)
	cfg.update(sequences=None, loci=None, signals=["absent.bw"],
		name=str(tmp_path / "plugged"), device="cpu", compile=False,
		n_filters=8, n_layers=2, in_window=128, out_window=40, batch_size=4,
		num_workers=0, max_epochs=1, min_total_steps=None,
		n_warmup_epochs=0, validation_chroms=None, test_chroms=None,
		training_loader="tests.commands.plugins:random_loader",
		validation_data="tests.commands.plugins:random_validation")
	path = tmp_path / "fit.json"
	path.write_text(json.dumps(cfg))
	monkeypatch.chdir(tmp_path)

	fit_cmd.run(argparse.Namespace(parameters=str(path)))

	assert (tmp_path / "plugged.torch").exists()
	assert (tmp_path / "plugged.final.torch").exists()
	assert len((tmp_path / "plugged.log").read_text().splitlines()) == 2


def _run_with_both_functions(fit_json, **values):
	"""Run `fit.run` with both functions named, so nothing reads the fake
	files, and the given keys overriding the JSON."""

	_set(fit_json, **{"training_loader":
		"tests.commands.plugins:training_loader", "validation_data":
		"tests.commands.plugins:validation_data", "in_window": 16,
		"out_window": 8, **values})
	return _run_capturing_training_fit(fit_json)


def test_fit_refuses_a_training_loader_without_a_length(fit_json):
	"""The schedules are laid out from the loader's length, so a loader
	without one is refused with a message naming the key."""

	from cherimoya_cli.commands import fit as fit_cmd

	_set(fit_json, training_loader="tests.commands.plugins:unsized_loader",
		validation_data="tests.commands.plugins:validation_data")

	with pytest.raises(ValueError, match="training_loader returned a loader "
		"without len"):
		fit_cmd.run(argparse.Namespace(parameters=fit_json))


def test_fit_lays_out_the_schedules_from_steps_per_epoch(fit_json,
	plugin_calls):
	"""With `steps_per_epoch` set, the loader is not built to be measured,
	so one without a length is accepted, and training is told the count to
	check each device's loader against."""

	captured = _run_with_both_functions(fit_json,
		training_loader="tests.commands.plugins:unsized_loader",
		steps_per_epoch=7, min_total_steps=None)

	assert captured['n_warmup_steps'] == 7 * 2
	assert captured['n_decay_steps'] == 7 * (20 - 2)
	assert captured['steps_per_epoch'] == 7


def test_fit_refuses_a_training_loader_without_batches(fit_json):
	"""An empty loader would otherwise give schedules zero steps long."""

	from cherimoya_cli.commands import fit as fit_cmd

	_set(fit_json, training_loader="tests.commands.plugins:empty_loader",
		validation_data="tests.commands.plugins:validation_data")

	with pytest.raises(ValueError, match="yields 0 batches"):
		fit_cmd.run(argparse.Namespace(parameters=fit_json))


def test_fit_resolves_validation_data_before_reading_the_training_data(
	fit_json):
	"""A mistyped spec fails before the training data, which can take long
	to read, is loaded."""

	from cherimoya_cli.commands import fit as fit_cmd

	_set(fit_json, validation_data="tests.commands.plugins:absent")

	with mock.patch("cherimoya.io.PeakGenerator") as peak_generator, \
		pytest.raises(AttributeError, match="absent"):
		fit_cmd.run(argparse.Namespace(parameters=fit_json))
	peak_generator.assert_not_called()


@pytest.mark.parametrize("values,match", [
	({"signals": ["a.bw", "b.bw"]}, r"y of shape \(3, 1, 8\)"),
	({"in_window": 32}, r"X of shape \(3, 4, 16\)"),
	({"out_window": 4}, r"y of shape \(3, 1, 8\)"),
])
def test_fit_refuses_validation_data_unlike_the_declared_shapes(fit_json,
	values, match):
	"""Tracks or windows the model was not built for would fail only in the
	first validation pass, after a whole epoch of training."""

	from cherimoya_cli.commands import fit as fit_cmd

	_set(fit_json, training_loader="tests.commands.plugins:training_loader",
		validation_data="tests.commands.plugins:validation_data",
		**{"in_window": 16, "out_window": 8, **values})

	with pytest.raises(ValueError, match=match):
		fit_cmd.run(argparse.Namespace(parameters=fit_json))


@pytest.mark.parametrize("labels,match", [
	([0, 0], "no peaks"),
	([1, 2], "other than 0 and 1"),
])
def test_fit_refuses_validation_labels_that_are_not_peaks_and_negatives(
	fit_json, labels, match):
	"""The validation measures are computed over the peaks the labels mark,
	so labels that are not 0 or 1, or mark no peak, are refused."""

	from cherimoya_cli.commands import fit as fit_cmd

	_set(fit_json, training_loader="tests.commands.plugins:training_loader",
		in_window=16, out_window=8, validation_data={
			"target": "tests.commands.plugins:labelled_validation",
			"kwargs": {"labels": labels}})

	with pytest.raises(ValueError, match=match):
		fit_cmd.run(argparse.Namespace(parameters=fit_json))


@pytest.mark.parametrize("controls,returned,match", [
	(["fake_control.bw"], False, "no controls"),
	(None, True, "declare none"),
	(["a.bw", "b.bw"], True, r"X_ctl of shape \(3, 1, 16\)"),
])
def test_fit_refuses_validation_controls_unlike_the_declared_ones(fit_json,
	controls, returned, match):
	"""Controls the model was not built for would fail only in the first
	validation pass, after a whole epoch of training."""

	from cherimoya_cli.commands import fit as fit_cmd

	_set(fit_json, controls=controls, in_window=16, out_window=8,
		training_loader="tests.commands.plugins:training_loader",
		validation_data={"target": "tests.commands.plugins:validation_data",
			"kwargs": {"controls": returned}})

	with pytest.raises(ValueError, match=match):
		fit_cmd.run(argparse.Namespace(parameters=fit_json))


def test_fit_refuses_validation_data_of_different_lengths(fit_json):
	from cherimoya_cli.commands import fit as fit_cmd

	_set(fit_json, training_loader="tests.commands.plugins:training_loader",
		validation_data="tests.commands.plugins:mismatched_validation")

	with pytest.raises(ValueError, match="different lengths"):
		fit_cmd.run(argparse.Namespace(parameters=fit_json))


def test_fit_verbose_with_functions_names_them_instead_of_files(fit_json,
	capsys):
	"""Under `verbose`, the functions are named in place of the files they
	replace, and the sampler's negative ratio, which they ignore, is not
	printed."""

	captured = _run_with_both_functions(fit_json, verbose=True)
	out = capsys.readouterr().out

	assert "Loading training loader with:  tests.commands.plugins:" \
		"training_loader" in out
	assert "Loading validation data with:  tests.commands.plugins:" \
		"validation_data" in out
	assert "Loading peaks from" not in out
	assert "Negative Ratio" not in out
	assert "Validation Set Size:  2" in out
	assert 'peak_generator' not in captured
