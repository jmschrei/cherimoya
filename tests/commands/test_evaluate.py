"""Tests for the cherimoya evaluate CLI's TSV output shape.

The evaluate command writes one row per signal group, in
signal_groups order, with the seven peak columns it always wrote followed
by five that use negatives (NaN without them). Single-group models
continue to emit exactly one data row (byte-identical in the peak
columns to the legacy `.mean()`-over-everything behavior); multi-group
models emit N rows.

These tests mock `tangermeme.io.extract_loci` so they don't need any
bigWig / FASTA fixtures.
"""

import argparse
import json
from unittest import mock

import pytest
import torch

from tangermeme.predict import predict

from cherimoya import Cherimoya


PEAK_COLUMNS = ['profile_mnll', 'profile_jsd', 'profile_pearson',
	'profile_spearman', 'count_pearson', 'count_spearman', 'count_mse']
NEGATIVE_COLUMNS = ['all_count_pearson', 'all_count_spearman',
	'all_count_mse', 'auroc', 'auprc']


def _build_and_save(tmp_path, signal_groups, name="m"):
	"""Build a tiny grouped Cherimoya and save it to tmp_path. Returns
	the checkpoint path."""
	model = Cherimoya(n_filters=8, n_layers=2, signal_groups=signal_groups,
		verbose=False, compile=False, random_state=0)
	ckpt = tmp_path / "{}.torch".format(name)
	model.save(str(ckpt))
	return ckpt, model


def _make_fake_extract_loci(n_loci, n_signal_ch, in_window, out_window,
		seed=0, n_negatives=3):
	"""Return a stand-in for tangermeme's extract_loci that yields
	deterministic synthetic peaks, or `n_negatives` negatives when the
	loci are "negatives.bed". Calls draw from one generator, so the peaks
	of a first call do not depend on whether negatives follow. evaluate.py
	always calls extract_loci with `return_mask` *unset* (default
	False), so the return is just (X, y) or (X, y, X_ctl)."""
	g = torch.Generator().manual_seed(seed)

	def fake(loci, sequences, signals, in_signals, chroms, in_window,
			out_window, exclusion_lists, max_jitter, ignore, verbose,
			summits=False, signal_dtype='float32', in_signal_dtype='float32'):
		n = n_negatives if loci == "negatives.bed" else n_loci
		X = torch.randn(n, 4, in_window, generator=g)
		y = torch.randint(0, 5, (n, n_signal_ch, out_window),
			generator=g).float()
		if in_signals is not None:
			X_ctl = torch.zeros(n, len(in_signals), in_window)
			return X, y, X_ctl
		return X, y
	return fake


def _run_evaluate(tmp_path, ckpt, signals, n_signal_ch, controls=None,
		in_window=2 * 49 + 64, out_window=64, n_loci=4, negatives=None,
		n_negatives_on_chroms=3, **overrides):
	"""Run cherimoya evaluate end-to-end against the mocked
	extract_loci, returning the parsed TSV (header, rows)."""
	perf_path = tmp_path / "perf.tsv"
	cfg = {
		"sequences": "ignored.fa",
		"loci": "ignored.bed",
		"signals": signals,
		"controls": controls,
		"chroms": ["chr1"],
		"in_window": in_window,
		"out_window": out_window,
		"model": str(ckpt),
		"performance_filename": str(perf_path),
		"device": "cpu",
		"dtype": "float32",
		"batch_size": 4,
		"compile": False,
		"verbose": False,
		"reverse_complement_average": False,
		"exclusion_lists": None,
		"skip": False,
	}
	if negatives is not None:
		cfg["negatives"] = negatives
	cfg.update(overrides)
	json_path = tmp_path / "evaluate.json"
	json_path.write_text(json.dumps(cfg))

	from cherimoya_cli.commands import evaluate as evaluate_cmd

	fake = _make_fake_extract_loci(
		n_loci=n_loci, n_signal_ch=n_signal_ch,
		in_window=in_window, out_window=out_window)
	def fake_interleave(loci, chroms):
		return [None] * (n_negatives_on_chroms if loci == "negatives.bed"
			else n_loci)

	with mock.patch("tangermeme.io.extract_loci", side_effect=fake), \
			mock.patch("tangermeme.io._interleave_loci",
				side_effect=fake_interleave):
		evaluate_cmd.run(argparse.Namespace(parameters=str(json_path)))

	lines = perf_path.read_text().splitlines()
	header = lines[0].split("\t")
	rows = [line.split("\t") for line in lines[1:]]
	return header, rows


# --- Single group: byte-identical layout to the legacy one-row TSV --------

def test_evaluate_single_unstranded_writes_one_row(tmp_path):
	ckpt, model = _build_and_save(tmp_path, [1])
	header, rows = _run_evaluate(tmp_path, ckpt,
		signals=["atac.bw"], n_signal_ch=1)

	assert header == PEAK_COLUMNS + NEGATIVE_COLUMNS
	assert len(rows) == 1, (
		"single-group model must emit exactly one data row; got {}"
		.format(len(rows)))
	for v in rows[0][:len(PEAK_COLUMNS)]:
		assert float(v) == float(v), v
	assert rows[0][len(PEAK_COLUMNS):] == ["nan"] * len(NEGATIVE_COLUMNS)


def test_evaluate_single_stranded_pair_writes_one_row(tmp_path):
	"""A stranded BPNet-style experiment is still ONE signal group, so
	the TSV is still one row. The two strands are pooled into a single
	per-group profile metric and share a single per-group count."""
	ckpt, _ = _build_and_save(tmp_path, [2])
	header, rows = _run_evaluate(tmp_path, ckpt,
		signals=[["tf.+.bw", "tf.-.bw"]], n_signal_ch=2)
	assert len(rows) == 1


# --- Multi-group: N rows, one per signal group, in declaration order ------

def test_evaluate_mixed_groups_writes_one_row_per_group(tmp_path):
	"""signal_groups=[1, 2] yields two rows: row 0 is the unstranded
	ATAC group, row 1 is the stranded TF group. Row order is the
	contract — no extra group identifier column."""
	ckpt, _ = _build_and_save(tmp_path, [1, 2])
	header, rows = _run_evaluate(tmp_path, ckpt,
		signals=["atac.bw", ["tf.+.bw", "tf.-.bw"]], n_signal_ch=3)

	assert header == PEAK_COLUMNS + NEGATIVE_COLUMNS
	assert len(rows) == 2


def test_evaluate_three_groups_writes_three_rows(tmp_path):
	ckpt, _ = _build_and_save(tmp_path, [1, 2, 1])
	header, rows = _run_evaluate(tmp_path, ckpt,
		signals=[
			"atac.bw",
			["tf1.+.bw", "tf1.-.bw"],
			"tf2.bw",
		],
		n_signal_ch=4)
	assert len(rows) == 3


# --- Byte-identical to a hand-computed single-group .mean() ---------------

def test_evaluate_single_group_value_equals_legacy_full_mean(tmp_path):
	"""For a single-group model the per-group row should equal the
	value the legacy `measures[name].mean()` code path produced. This
	is what 'existing one-group models yielding the exact same TSV'
	means in practice."""
	from cherimoya.performance import calculate_performance_measures

	ckpt, _ = _build_and_save(tmp_path, [1])
	header, rows = _run_evaluate(tmp_path, ckpt,
		signals=["atac.bw"], n_signal_ch=1, n_loci=8)

	model = Cherimoya.load(str(ckpt), compile=False).eval()
	fake = _make_fake_extract_loci(
		n_loci=8, n_signal_ch=1,
		in_window=2 * model.trimming + 64, out_window=64)
	X, y = fake(loci=None, sequences=None, signals=["atac.bw"],
		in_signals=None, chroms=None,
		in_window=2 * model.trimming + 64, out_window=64,
		exclusion_lists=None, max_jitter=0, ignore=None, verbose=False)

	y_hat_logits, y_hat_logcounts = predict(model, X, args=None,
		batch_size=4, device="cpu", dtype="float32", verbose=False)

	measures = calculate_performance_measures(
		y_hat_logits, y, y_hat_logcounts,
		signal_groups=[1])
	measure_names = ['profile_mnll', 'profile_jsd', 'profile_pearson',
		'profile_spearman', 'count_pearson', 'count_spearman', 'count_mse']
	expected = [measures[name].mean().item() for name in measure_names]

	assert [float(v) for v in rows[0][:len(PEAK_COLUMNS)]] == pytest.approx(
		expected, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("signal_groups,signals,n_signal_ch", [
	([1], ["atac.bw"], 1),
	([1, 2], ["atac.bw", ["tf.+.bw", "tf.-.bw"]], 3),
])
def test_evaluate_negatives_add_columns_and_leave_the_peak_ones(tmp_path,
	signal_groups, signals, n_signal_ch):
	"""Negatives leave the peak columns as they are without them, and the
	five columns that use them are computed over peaks and negatives, per
	group."""
	from sklearn.metrics import average_precision_score
	from sklearn.metrics import roc_auc_score

	from cherimoya.performance import spearman_corr

	ckpt, _ = _build_and_save(tmp_path, signal_groups)
	_, peak_rows = _run_evaluate(tmp_path, ckpt, signals=signals,
		n_signal_ch=n_signal_ch, n_loci=8)
	header, rows = _run_evaluate(tmp_path, ckpt, signals=signals,
		n_signal_ch=n_signal_ch, n_loci=8, negatives="negatives.bed")

	assert header == PEAK_COLUMNS + NEGATIVE_COLUMNS
	for row, peak_row in zip(rows, peak_rows):
		assert row[:len(PEAK_COLUMNS)] == peak_row[:len(PEAK_COLUMNS)]

	model = Cherimoya.load(str(ckpt), compile=False).eval()
	in_window = 2 * model.trimming + 64
	fake = _make_fake_extract_loci(n_loci=8, n_signal_ch=n_signal_ch,
		in_window=in_window, out_window=64)
	kwargs = dict(sequences=None, signals=None, in_signals=None, chroms=None,
		in_window=in_window, out_window=64, exclusion_lists=None,
		max_jitter=0, ignore=None, verbose=False)
	X_peaks, y_peaks = fake(loci="peaks.bed", **kwargs)
	X_negatives, y_negatives = fake(loci="negatives.bed", **kwargs)
	X = torch.cat([X_peaks, X_negatives])
	y = torch.cat([y_peaks, y_negatives])
	labels = [1] * len(X_peaks) + [0] * len(X_negatives)

	_, y_hat_logcounts = predict(model, X, args=None, batch_size=4,
		device="cpu", dtype="float32", verbose=False)

	ends = [0]
	for g in signal_groups:
		ends.append(ends[-1] + g)
	for i, row in enumerate(rows):
		target = torch.log(y[:, ends[i]:ends[i + 1]].sum(dim=(1, 2)) + 1)
		pred = y_hat_logcounts[:, i]
		expected = [
			torch.corrcoef(torch.stack([target, pred]))[0, 1].item(),
			spearman_corr(target, pred).item(),
			((target - pred) ** 2).mean().item(),
			roc_auc_score(labels, pred),
			average_precision_score(labels, pred),
		]
		assert [float(v) for v in row[len(PEAK_COLUMNS):]] == pytest.approx(
			expected, rel=1e-5, abs=1e-6)


def test_evaluate_without_loci_writes_nothing(tmp_path, capsys):
	"""Chromosomes with no loci, e.g. a test set the peaks don't reach, give
	a message rather than a crash or an empty TSV."""
	ckpt, _ = _build_and_save(tmp_path, [1])

	with pytest.raises(FileNotFoundError):
		_run_evaluate(tmp_path, ckpt, signals=["atac.bw"], n_signal_ch=1,
			n_loci=0)

	assert not (tmp_path / "perf.tsv").exists()
	assert "No loci on chromosomes ['chr1']" in capsys.readouterr().out


def test_evaluate_reverse_complement_average_swaps_strands_within_groups(
	tmp_path):
	"""For groups [1, 2] the reverse complement keeps the ATAC channel and
	swaps the TF's two strands. Flipping the whole channel axis would put
	the ATAC prediction on the TF's minus strand."""
	from cherimoya.io import channel_permutation_from_groups
	from cherimoya.performance import calculate_performance_measures

	ckpt, _ = _build_and_save(tmp_path, [1, 2])
	_, rows = _run_evaluate(tmp_path, ckpt,
		signals=["atac.bw", ["tf.+.bw", "tf.-.bw"]], n_signal_ch=3, n_loci=8,
		reverse_complement_average=True)

	model = Cherimoya.load(str(ckpt), compile=False).eval()
	in_window = 2 * model.trimming + 64
	fake = _make_fake_extract_loci(n_loci=8, n_signal_ch=3,
		in_window=in_window, out_window=64)
	X, y = fake(loci="peaks.bed", sequences=None, signals=None,
		in_signals=None, chroms=None, in_window=in_window, out_window=64,
		exclusion_lists=None, max_jitter=0, ignore=None, verbose=False)

	def forward(X):
		return predict(model, X, args=None, batch_size=4, device="cpu",
			dtype="float32", verbose=False)

	logits, logcounts = forward(X)
	logits_rc, logcounts_rc = forward(torch.flip(X, dims=(-1, -2)))
	perm = channel_permutation_from_groups([1, 2])
	logits = (logits + logits_rc[:, perm].flip(-1)) / 2
	logcounts = (logcounts + logcounts_rc) / 2

	measures = calculate_performance_measures(logits, y, logcounts,
		signal_groups=[1, 2])
	for i, (lo, hi) in enumerate([(0, 1), (1, 3)]):
		expected = [measures["profile_mnll"][:, lo:hi].mean().item(),
			measures["count_pearson"][i].item()]
		assert [float(rows[i][0]), float(rows[i][4])] == pytest.approx(
			expected, rel=1e-5)


def test_evaluate_without_negatives_on_its_chromosomes(tmp_path):
	"""Negatives that miss the evaluated chromosomes, e.g. a negatives file
	covering only training and validation, leave the peak columns and put
	nan in the five that need negatives."""
	ckpt, _ = _build_and_save(tmp_path, [1])
	header, rows = _run_evaluate(tmp_path, ckpt, signals=["atac.bw"],
		n_signal_ch=1, negatives="negatives.bed", n_negatives_on_chroms=0)

	assert header == PEAK_COLUMNS + NEGATIVE_COLUMNS
	assert rows[0][len(PEAK_COLUMNS):] == ["nan"] * len(NEGATIVE_COLUMNS)


@pytest.mark.parametrize("reverse_complement_average", [False, True])
@pytest.mark.parametrize("rows_per_slice,rows_per_chunk", [(1, 4), (3, 4),
	(12, 12)])
def test_evaluate_in_chunks_matches_one_chunk(tmp_path, monkeypatch,
	reverse_complement_average, rows_per_slice, rows_per_chunk):
	"""Predicting and scoring the loci a chunk at a time writes the same
	values, bit for bit, as doing it in one chunk: with budgets that give
	profile slices of one locus, of three, and chunks of three batches.
	With 10 peaks and 3 negatives in batches of 4, a chunk straddles the
	peaks and the negatives. No call predicts more than a chunk or scores
	more than a slice."""

	import cherimoya.performance
	from cherimoya_cli.commands import evaluate as evaluate_cmd

	signal_groups, signals, n_channels = [1, 2], ["a.bw", ["b+.bw",
		"b-.bw"]], 3
	ckpt, _ = _build_and_save(tmp_path, signal_groups)
	kwargs = dict(signals=signals, n_signal_ch=n_channels, n_loci=10,
		negatives="negatives.bed",
		reverse_complement_average=reverse_complement_average)

	_, whole = _run_evaluate(tmp_path, ckpt, **kwargs)

	monkeypatch.setattr(evaluate_cmd, "_CHUNK_BYTES",
		n_channels * 64 * 4 * rows_per_slice, raising=False)

	predicted, scored = [], []
	original_measures = cherimoya.performance.calculate_performance_measures

	def recording_predict(model, X, *args, **kw):
		predicted.append(len(X))
		return predict(model, X, *args, **kw)

	def recording_measures(logps, *args, **kw):
		if logps.shape[-1] > 1:
			scored.append(len(logps))
		return original_measures(logps, *args, **kw)

	monkeypatch.setattr("tangermeme.predict.predict", recording_predict)
	monkeypatch.setattr(cherimoya.performance,
		"calculate_performance_measures", recording_measures)

	_, chunked = _run_evaluate(tmp_path, ckpt, **kwargs)

	assert chunked == whole
	assert max(predicted) == rows_per_chunk
	assert 0 < max(scored) <= rows_per_slice


@pytest.mark.parametrize("reverse_complement_average", [False, True])
@pytest.mark.parametrize("dtype", ['uint16', 'float16'])
def test_evaluate_does_not_depend_on_the_signal_dtype(tmp_path, dtype,
	reverse_complement_average):
	"""Holding the signals and the controls in another dtype writes the same
	TSV, for totals past the range of float16."""

	n_loci, in_window, out_window = 6, 2 * 49 + 64, 64
	model = Cherimoya(n_filters=8, n_layers=2, signal_groups=[1, 2],
		n_control_tracks=2, verbose=False, compile=False, random_state=0)
	ckpt = tmp_path / "m.torch"
	model.save(str(ckpt))

	seen = []

	def fake(**kwargs):
		seen.append((kwargs["signal_dtype"], kwargs["in_signal_dtype"]))
		rng = torch.Generator().manual_seed(len(kwargs["loci"]))
		X = torch.randn(n_loci, 4, in_window, generator=rng)
		y = torch.randint(0, 2049, (n_loci, 3, out_window), generator=rng)
		X_ctl = torch.randint(0, 5, (n_loci, 2, in_window), generator=rng)
		return (X, torch.from_numpy(y.numpy().astype(seen[-1][0])),
			torch.from_numpy(X_ctl.numpy().astype(seen[-1][1])))

	from cherimoya_cli.commands import evaluate as evaluate_cmd

	written = []
	for name in (None, dtype):
		cfg = dict(sequences="ignored.fa", loci="ignored.bed",
			negatives="negatives.bed", signals=["a.bw", ["b+.bw", "b-.bw"]],
			controls=[["c+.bw", "c-.bw"]], in_window=in_window,
			out_window=out_window, model=str(ckpt), device="cpu", batch_size=4,
			compile=False, performance_filename=str(tmp_path / "perf.tsv"),
			reverse_complement_average=reverse_complement_average)
		if name is not None:
			cfg.update(signal_dtype=name, control_dtype=name)
		(tmp_path / "evaluate.json").write_text(json.dumps(cfg))

		with mock.patch("tangermeme.io.extract_loci", side_effect=fake), \
				mock.patch("tangermeme.io._interleave_loci",
					return_value=[None] * n_loci):
			evaluate_cmd.run(argparse.Namespace(
				parameters=str(tmp_path / "evaluate.json")))
		written.append((tmp_path / "perf.tsv").read_text())

	assert seen == [("float32", "float32")] * 2 + [(dtype, dtype)] * 2
	assert "nan" not in written[0]
	assert written[1] == written[0]


def test_evaluate_takes_an_empty_list_of_controls_for_none(tmp_path):
	ckpt, _ = _build_and_save(tmp_path, [1])
	without, empty = [_run_evaluate(tmp_path, ckpt, ["a.bw"], 1,
		controls=controls) for controls in (None, [])]
	assert without == empty
