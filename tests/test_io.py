"""Tests for PeakNegativeSampler that don't require BigWig / FASTA files."""

from unittest import mock

import numpy
import pandas
import pytest
import torch

from cherimoya.io import (PeakGenerator, PeakNegativeSampler,
	ShardedEpochSampler, normalize_signal_groups, channel_permutation_from_groups,
	_validate_signal_groups)
from cherimoya.io import _filter_counts
from cherimoya.io import _figwig_track
from cherimoya.io import _open_signals
from cherimoya.io import _resolve_dtype
from cherimoya.io import _sum_counts
from cherimoya.io import _take_rows_inplace


def _make_sampler(n_peaks=8, n_negs=8, in_window=20, out_window=10,
		max_jitter=4, controls=False, **kwargs):
	in_len = in_window + 2 * max_jitter
	out_len = out_window + 2 * max_jitter

	peak_seqs = torch.zeros(n_peaks, 4, in_len)
	for i in range(n_peaks):
		peak_seqs[i, 0, :] = float(i + 1)

	g = torch.Generator().manual_seed(12345)
	peak_signals = torch.randint(0, 5, (n_peaks, 1, out_len),
		generator=g).float()

	neg_seqs = torch.zeros(n_negs, 4, in_len)
	for i in range(n_negs):
		neg_seqs[i, 0, :] = -(float(i + 1))
	neg_signals = torch.randint(0, 5, (n_negs, 1, out_len),
		generator=g).float()

	peak_ctl = torch.zeros(n_peaks, 1, in_len) if controls else None
	neg_ctl = torch.zeros(n_negs, 1, in_len) if controls else None

	kwargs.setdefault('random_state', 0)

	sampler = PeakNegativeSampler(
		peak_sequences=peak_seqs,
		peak_signals=peak_signals,
		negative_sequences=neg_seqs,
		negative_signals=neg_signals,
		peak_controls=peak_ctl,
		negative_controls=neg_ctl,
		in_window=in_window,
		out_window=out_window,
		max_jitter=max_jitter,
		**kwargs,
	)
	return sampler


# --------- Basic shape / length contract ----------------------------------

def test_len_combines_peaks_and_negative_ratio():
	sampler = _make_sampler(n_peaks=10, n_negs=20, negative_ratio=0.1)
	assert len(sampler) == 11


def test_getitem_returns_correct_shapes_no_controls():
	sampler = _make_sampler(in_window=20, out_window=10, max_jitter=4)
	X, y, label = sampler[0]
	assert X.shape == (4, 20)
	assert y.shape == (1, 10)
	assert label in (0, 1)


def test_getitem_returns_controls_tuple_when_provided():
	sampler = _make_sampler(controls=True, in_window=20, out_window=10,
		max_jitter=4)
	out = sampler[0]
	assert len(out) == 4
	X, X_ctl, y, label = out
	assert X.shape == (4, 20)
	assert X_ctl.shape == (1, 20)
	assert y.shape == (1, 10)


def test_peak_ordering_stable_within_an_epoch():
	"""peak_ordering must be set up in __init__ (so forked workers that
	never see idx==0 still have a valid ordering) and must stay constant
	for every monotonically-increasing index sequence within one epoch,
	including the very first call at idx==0."""

	sampler = _make_sampler(n_peaks=16, n_negs=4, negative_ratio=0,
		max_jitter=1)
	assert sampler.peak_ordering is not None
	assert sorted(sampler.peak_ordering.tolist()) == list(range(16))

	ordering_initial = sampler.peak_ordering.copy()
	for idx in range(6):
		sampler[idx]
		assert numpy.array_equal(sampler.peak_ordering, ordering_initial)


def test_getitem_works_without_idx_zero():
	"""With multiple DataLoader workers, worker N>=1 may never receive
	idx==0. __getitem__ must still produce a valid sample."""

	sampler = _make_sampler(n_peaks=8, n_negs=4, negative_ratio=0,
		max_jitter=2)
	X, y, label = sampler[5]
	assert label == 1
	assert X.shape[0] == 4


# --------- Per-epoch reshuffle (wrap-around detection) -------------------

def test_wrap_around_triggers_reshuffle():
	"""When idx jumps backward (an epoch boundary in any worker's index
	stream) the peak_ordering must be reshuffled."""

	sampler = _make_sampler(n_peaks=16, n_negs=4, negative_ratio=0,
		max_jitter=1)
	for idx in [3, 4, 5, 9]:
		sampler[idx]
	ordering_before_wrap = sampler.peak_ordering.copy()

	sampler[2]
	assert not numpy.array_equal(sampler.peak_ordering, ordering_before_wrap)


def test_no_reshuffle_when_shuffle_false():
	"""shuffle=False disables peak-ordering shuffling at every epoch."""

	sampler = _make_sampler(n_peaks=16, n_negs=4, negative_ratio=0,
		max_jitter=1, shuffle=False)
	expected = numpy.arange(16)
	for idx in [3, 4, 5, 0, 1, 2]:
		sampler[idx]
		assert numpy.array_equal(sampler.peak_ordering, expected)


# --------- Determinism guarantee -----------------------------------------

def _draw_epoch(sampler, n=None):
	"""Return a list of (label, X[0,0], y_first) tuples for one epoch."""
	n = n if n is not None else len(sampler)
	out = []
	for i in range(n):
		X, y, label = sampler[i]
		out.append((int(label), float(X[0, 0]), float(y[0, 0])))
	return out


def test_same_seed_produces_same_sequence():
	"""Two samplers built with the same random_state must produce
	identical __getitem__ outputs for every idx."""

	a = _make_sampler(n_peaks=20, n_negs=10, negative_ratio=0.5,
		max_jitter=2, random_state=42)
	b = _make_sampler(n_peaks=20, n_negs=10, negative_ratio=0.5,
		max_jitter=2, random_state=42)
	assert _draw_epoch(a) == _draw_epoch(b)


def test_different_seeds_produce_different_sequences():
	a = _make_sampler(n_peaks=20, n_negs=10, negative_ratio=0.5,
		max_jitter=2, random_state=1)
	b = _make_sampler(n_peaks=20, n_negs=10, negative_ratio=0.5,
		max_jitter=2, random_state=2)
	assert _draw_epoch(a) != _draw_epoch(b)


def test_getitem_is_pure_within_an_epoch():
	"""__getitem__(idx) within a single epoch is independent of call
	history — multiple calls with the same idx return the same data."""

	sampler = _make_sampler(n_peaks=16, n_negs=8, negative_ratio=0.5,
		max_jitter=2, random_state=5)
	first = sampler[3]
	sampler[5]; sampler[7]
	sampler[8]
	again_at_3 = sampler[3]
	fresh = _make_sampler(n_peaks=16, n_negs=8, negative_ratio=0.5,
		max_jitter=2, random_state=5)
	again_in_fresh_epoch_0 = fresh[3]
	assert torch.equal(first[0], again_in_fresh_epoch_0[0])
	assert torch.equal(first[1], again_in_fresh_epoch_0[1])
	assert first[2] == again_in_fresh_epoch_0[2]
	assert (
		not torch.equal(again_at_3[0], first[0])
		or not torch.equal(again_at_3[1], first[1])
	)


def test_each_peak_drawn_exactly_once_per_epoch():
	"""With deterministic positions, every peak appears exactly once
	per epoch and every negative draw comes from the negative tensor —
	this catches any mismatch between _labels and _source_idx."""

	sampler = _make_sampler(n_peaks=32, n_negs=16, negative_ratio=0.5,
		max_jitter=0, random_state=0)
	peaks_drawn, negatives_drawn = [], []
	for i in range(len(sampler)):
		X, _, label = sampler[i]
		marker = int(X[0, 0].item())
		if label == 1:
			peaks_drawn.append(marker)
		else:
			negatives_drawn.append(marker)
	assert sorted(peaks_drawn) == list(range(1, 33))
	assert len(negatives_drawn) == 16
	assert all(-16 <= m <= -1 for m in negatives_drawn)


def test_label_proportions_are_exact():
	"""Exactly n_peaks slots are peak draws; the rest are negative."""

	sampler = _make_sampler(n_peaks=64, n_negs=64, negative_ratio=1.0,
		max_jitter=2)
	labels = [sampler[i][-1] for i in range(len(sampler))]
	assert labels.count(1) == 64
	assert labels.count(0) == 64


# --------- Equivalence between num_workers=1 and num_workers>1 -----------

def _build_minimal_dataloader(num_workers, n_peaks=16, batch_size=2,
		seed=0):
	sampler = _make_sampler(n_peaks=n_peaks, n_negs=8, max_jitter=1,
		negative_ratio=0.5, random_state=seed)
	loader = torch.utils.data.DataLoader(
		sampler, batch_size=batch_size, num_workers=num_workers,
		persistent_workers=num_workers > 0,
	)
	return loader


def test_dataloader_two_epochs_two_workers():
	"""Multi-worker loader yields the full dataset, every epoch."""
	loader = _build_minimal_dataloader(num_workers=2)
	for _ in range(2):
		count = sum(batch[0].shape[0] for batch in loader)
		assert count == len(loader.dataset)


def _flatten_batches(loader, n_epochs=1):
	"""Concatenate every batch from `loader` across `n_epochs` into one
	tensor stack so two loaders' outputs can be compared elementwise."""
	rows = []
	for _ in range(n_epochs):
		for batch in loader:
			X, y, label = batch
			for i in range(X.shape[0]):
				rows.append((float(X[i, 0, 0]), float(y[i, 0, 0]),
					int(label[i])))
	return rows


def test_num_workers_does_not_change_data_sequence():
	"""The headline guarantee: num_workers=1 and num_workers=4 must
	produce identical batch sequences for the same seed."""

	loader_a = _build_minimal_dataloader(num_workers=1, seed=99,
		n_peaks=24, batch_size=4)
	loader_b = _build_minimal_dataloader(num_workers=4, seed=99,
		n_peaks=24, batch_size=4)
	a_rows = _flatten_batches(loader_a, n_epochs=2)
	b_rows = _flatten_batches(loader_b, n_epochs=2)
	assert a_rows == b_rows


def test_num_workers_zero_matches_one_worker():
	"""num_workers=0 (in-process) must also match num_workers>=1."""

	loader_a = _build_minimal_dataloader(num_workers=0, seed=7,
		n_peaks=20, batch_size=4)
	loader_b = _build_minimal_dataloader(num_workers=2, seed=7,
		n_peaks=20, batch_size=4)
	assert _flatten_batches(loader_a) == _flatten_batches(loader_b)


# --------- ShardedEpochSampler -------------------------------------------

def _sharded_loader(sampler, batch_size, rank, world_size, num_workers=0):
	"""A loader over one rank's share, the way the Lightning module builds it."""
	shard = ShardedEpochSampler(len(sampler), batch_size, rank=rank,
		world_size=world_size)
	loader = torch.utils.data.DataLoader(sampler, sampler=shard,
		batch_size=shard.local_batch_size, num_workers=num_workers,
		persistent_workers=num_workers > 0)
	return shard, loader


def _epoch_rows(loader):
	"""One epoch of `loader` as a list of per-batch row lists."""
	batches = []
	for X, y, label in loader:
		batches.append([(float(X[i, 0, 0]), float(y[i, 0, 0]), int(label[i]))
			for i in range(X.shape[0])])
	return batches


@pytest.mark.parametrize("num_workers", [0, 2])
def test_sharded_sampler_one_rank_matches_the_sequential_loader(num_workers):
	"""On one rank the sampler visits what a plain sequential loader does,
	epoch after epoch, minus the trailing partial batch. 24 peaks at ratio
	0.5 give 36 examples: four full batches of 8 and a partial one of 4."""

	batch_size = 8
	plain = torch.utils.data.DataLoader(_make_sampler(n_peaks=24,
		negative_ratio=0.5, random_state=3), batch_size=batch_size)
	shard, sharded = _sharded_loader(_make_sampler(n_peaks=24,
		negative_ratio=0.5, random_state=3), batch_size, rank=0,
		world_size=1, num_workers=num_workers)

	for epoch in range(3):
		shard.set_epoch(epoch)
		expected = [b for b in _epoch_rows(plain) if len(b) == batch_size]
		assert len(expected) == 4
		assert _epoch_rows(sharded) == expected


@pytest.mark.parametrize("world_size", [2, 4])
def test_sharded_sampler_ranks_together_match_one_rank(world_size):
	"""Concatenating every rank's batch at step s gives exactly the global
	batch one rank sees at step s, in the same order."""

	batch_size = 8
	shard, single = _sharded_loader(_make_sampler(n_peaks=24,
		negative_ratio=0.5), batch_size, rank=0, world_size=1)

	ranks = [_sharded_loader(_make_sampler(n_peaks=24, negative_ratio=0.5),
		batch_size, rank=r, world_size=world_size) for r in range(world_size)]

	for epoch in range(2):
		shard.set_epoch(epoch)
		expected = _epoch_rows(single)

		per_rank = []
		for rank_shard, loader in ranks:
			rank_shard.set_epoch(epoch)
			per_rank.append(_epoch_rows(loader))

		for rows in per_rank:
			assert len(rows) == len(expected)
			assert all(len(b) == batch_size // world_size for b in rows)

		combined = [sum((rows[s] for rows in per_rank), [])
			for s in range(len(expected))]
		assert combined == expected


def test_sharded_sampler_starts_at_the_epoch_it_is_given():
	"""The epoch comes from `set_epoch`, not from the order of indices, so
	a sampler set straight to epoch 2 matches the third epoch of a run
	that started at 0."""

	batch_size = 4
	shard, loader = _sharded_loader(_make_sampler(n_peaks=12), batch_size,
		rank=0, world_size=1)
	for epoch in range(3):
		shard.set_epoch(epoch)
		third = _epoch_rows(loader)

	fresh_shard, fresh = _sharded_loader(_make_sampler(n_peaks=12),
		batch_size, rank=0, world_size=1)
	fresh_shard.set_epoch(2)
	assert _epoch_rows(fresh) == third


@pytest.mark.parametrize("n,batch_size,world_size,expected", [
	(36, 8, 1, 32),
	(36, 8, 2, 16),
	(36, 8, 4, 8),
	(7, 8, 1, 0),
])
def test_sharded_sampler_length_counts_only_full_global_batches(n,
	batch_size, world_size, expected):
	shard = ShardedEpochSampler(n, batch_size, world_size=world_size)
	assert len(shard) == expected
	assert len(list(shard)) == expected


def test_sharded_sampler_rejects_a_batch_size_the_ranks_cannot_split():
	with pytest.raises(ValueError, match="divisible"):
		ShardedEpochSampler(36, 6, world_size=4)


# --------- Edge cases: negative_ratio=0 and max_jitter=0 -----------------

def test_negative_ratio_zero_excludes_negatives():
	"""With negative_ratio=0, length excludes negatives and every draw is
	a peak."""
	sampler = _make_sampler(n_peaks=10, n_negs=20, negative_ratio=0)
	assert len(sampler) == 10
	for i in range(len(sampler)):
		_, _, label = sampler[i]
		assert label == 1


def test_negative_ratio_negative_raises():
	with pytest.raises(ValueError, match="negative_ratio"):
		_make_sampler(negative_ratio=-0.1)


def test_max_jitter_zero_returns_full_slice():
	"""max_jitter=0 must not crash the RNG and must return the unjittered
	(offset 0) window."""
	sampler = _make_sampler(n_peaks=2, n_negs=2, max_jitter=0,
		in_window=12, out_window=6, negative_ratio=0)
	for i in range(len(sampler)):
		X, y, label = sampler[i]
		assert label == 1
		assert X.shape == (4, 12)
		assert y.shape == (1, 6)
		marker = X[0, 0].item()
		assert (X[0] == marker).all()


def test_jitter_reaches_both_ends_of_the_window():
	"""A peak window starts anywhere from 0 to 2 * max_jitter into the
	wider extracted row, both ends included, so the shift runs from
	-max_jitter to +max_jitter and the far end still yields a full
	window."""
	sampler = _make_sampler(n_peaks=64, n_negs=2, max_jitter=2,
		in_window=12, out_window=6, negative_ratio=0,
		reverse_complement=False)

	offsets = set()
	for epoch in range(5):
		for i in range(len(sampler)):
			X, y, label = sampler[(epoch, i)]
			assert X.shape == (4, 12) and y.shape == (1, 6)
		offsets |= set(sampler._jitters.tolist())

	assert offsets == {0, 1, 2, 3, 4}


def test_max_jitter_negative_raises():
	with pytest.raises(ValueError, match="max_jitter"):
		_make_sampler(max_jitter=-1)


def test_reverse_complement_flips_when_enabled():
	"""With reverse_complement=True roughly half the peak draws should
	have been flipped along the channel/length axes."""

	sampler = _make_sampler(n_peaks=200, n_negs=20, in_window=8,
		out_window=4, max_jitter=1, reverse_complement=True,
		negative_ratio=0)
	flipped = 0
	peak_draws = 0
	for i in range(len(sampler)):
		X, _, label = sampler[i]
		if label != 1:
			continue
		peak_draws += 1
		if X[0, 0].item() == 0.0:
			flipped += 1
	assert peak_draws == 200
	assert 0.4 * peak_draws < flipped < 0.6 * peak_draws


# --------- normalize_signal_groups / channel_permutation_from_groups -------

def test_normalize_signal_groups_none():
	flat, groups = normalize_signal_groups(None)
	assert flat is None
	assert groups == []


def test_normalize_signal_groups_flat_list_is_all_unstranded():
	"""Breaking-change semantics: a flat list of N files is N independent
	unstranded groups (NOT a single stranded pair)."""

	flat, groups = normalize_signal_groups(["a.bw", "b.bw", "c.bw"])
	assert flat == ["a.bw", "b.bw", "c.bw"]
	assert groups == [1, 1, 1]


def test_normalize_signal_groups_nested_pair():
	flat, groups = normalize_signal_groups([["plus.bw", "minus.bw"]])
	assert flat == ["plus.bw", "minus.bw"]
	assert groups == [2]


def test_normalize_signal_groups_mixed():
	flat, groups = normalize_signal_groups(
		["atac.bw", ["ctcf.+.bw", "ctcf.-.bw"], "h3k27ac.bw"])
	assert flat == ["atac.bw", "ctcf.+.bw", "ctcf.-.bw", "h3k27ac.bw"]
	assert groups == [1, 2, 1]


def test_normalize_signal_groups_rejects_empty_group():
	with pytest.raises(ValueError, match="empty"):
		normalize_signal_groups([["a.bw"], []])


def test_normalize_signal_groups_rejects_bad_types():
	with pytest.raises(TypeError):
		normalize_signal_groups("not-a-list")
	with pytest.raises(TypeError):
		normalize_signal_groups([1, 2, 3])
	with pytest.raises(TypeError):
		normalize_signal_groups([["a.bw", 5]])


# --- Contract with the `cherimoya pipeline` command's bam2bw rewrite ----

def test_pipeline_bam2bw_unstranded_form_is_one_unstranded_group():
	flat, groups = normalize_signal_groups(["my_experiment.bw"])
	assert flat == ["my_experiment.bw"]
	assert groups == [1]


def test_pipeline_bam2bw_stranded_form_is_one_stranded_pair():
	flat, groups = normalize_signal_groups(
		[["my_experiment.+.bw", "my_experiment.-.bw"]])
	assert flat == ["my_experiment.+.bw", "my_experiment.-.bw"]
	assert groups == [2]


def test_pipeline_bam2bw_control_unstranded_form_is_one_unstranded_group():
	flat, groups = normalize_signal_groups(["my_experiment.control.bw"])
	assert flat == ["my_experiment.control.bw"]
	assert groups == [1]


def test_pipeline_bam2bw_control_stranded_form_is_one_stranded_pair():
	flat, groups = normalize_signal_groups(
		[["my_experiment.control.+.bw", "my_experiment.control.-.bw"]])
	assert flat == [
		"my_experiment.control.+.bw", "my_experiment.control.-.bw"]
	assert groups == [2]


# --------- _validate_signal_groups ----------------------------------------

@pytest.mark.parametrize("groups", [
	[1],
	[1, 1, 1],
	[2],
	[1, 2],
	[2, 1, 3],
])
def test_validate_signal_groups_accepts_valid(groups):
	_validate_signal_groups(groups)


def test_validate_signal_groups_rejects_empty():
	with pytest.raises(ValueError, match="non-empty"):
		_validate_signal_groups([])


def test_validate_signal_groups_rejects_non_list():
	with pytest.raises(ValueError, match="list of positive ints"):
		_validate_signal_groups(2)
	with pytest.raises(ValueError, match="list of positive ints"):
		_validate_signal_groups(None)


@pytest.mark.parametrize("bad", [
	[0],
	[1, 0],
	[-1, 2],
	[1, 1.5],
	[1, "2"],
	[1, True],
])
def test_validate_signal_groups_rejects_bad_values(bad):
	with pytest.raises(ValueError, match="positive ints"):
		_validate_signal_groups(bad)


def test_validate_signal_groups_label_appears_in_message():
	"""The `label` kwarg should surface in the error so a caller can
	distinguish between a bad signal_groups vs a bad control_groups."""

	with pytest.raises(ValueError, match="control_groups"):
		_validate_signal_groups([], label='control_groups')


# --------- PeakGenerator (with mocked extract_loci) -----------------------

def _fake_extract_loci_factory(n=16, outlier_idx=None,
		signal_count_template=None):
	"""Build a stand-in for tangermeme's `extract_loci` that produces
	deterministic tensors shaped to whatever signals/controls the
	caller asked for. Stays decoupled from on-disk bigWigs.

	Parameters
	----------
	n : int
		Number of loci returned. Identical for peaks and negatives.
	outlier_idx : int or None
		If not None, the index whose signal counts are 10000x the rest.
		Used to drive the outlier-filter tests.
	signal_count_template : callable(channel_index) -> float or None
		If given, channel `c` is filled with this constant; lets the
		caller stage per-channel magnitudes.
	"""

	def fake(loci, sequences, signals, in_signals, chroms, in_window,
			out_window, max_jitter, min_counts, max_counts, summits,
			exclusion_lists, ignore, return_mask, verbose,
			signal_dtype='float32', in_signal_dtype='float32'):
		assert return_mask is True, "PeakGenerator always asks for masks"

		n_signal_ch = len(signals) if signals is not None else 0
		n_ctl_ch = len(in_signals) if in_signals is not None else 0
		in_len = in_window + 2 * max_jitter
		out_len = out_window + 2 * max_jitter

		X = torch.zeros(n, 4, in_len)
		y = torch.ones(n, n_signal_ch, out_len)
		if signal_count_template is not None:
			for c in range(n_signal_ch):
				y[:, c, :] = signal_count_template(c)
		if outlier_idx is not None and outlier_idx < n:
			y[outlier_idx] *= 10_000
		mask = torch.ones(n, dtype=torch.bool)

		if in_signals is not None:
			X_ctl = torch.zeros(n, n_ctl_ch, in_len)
			return X, y, X_ctl, mask
		return X, y, mask

	return fake


def _patch_extract_loci(fake):
	return mock.patch('cherimoya.io.extract_loci', side_effect=fake)


def _minimal_peakgen_kwargs(**overrides):
	"""Smallest set of kwargs PeakGenerator needs once extract_loci is
	mocked. Anything not relevant to the assertion is filled with a
	zero/None placeholder."""
	base = dict(
		peaks="ignored.bed", negatives="ignored.bed",
		sequences="ignored.fa", signals=None, controls=None,
		chroms=None, in_window=16, out_window=8, max_jitter=0,
		negative_ratio=0, reverse_complement=False, shuffle=False,
		num_workers=0, batch_size=2, verbose=False,
	)
	base.update(overrides)
	return base


def test_peak_generator_threads_structured_signals_into_sampler():
	"""A grouped signals spec should produce a sampler whose
	signal_perm matches `channel_permutation_from_groups` for those
	groups."""

	with _patch_extract_loci(_fake_extract_loci_factory()):
		loader = PeakGenerator(**_minimal_peakgen_kwargs(
			signals=["atac.bw", ["ctcf.+.bw", "ctcf.-.bw"]]))

	expected = channel_permutation_from_groups([1, 2])
	assert torch.equal(loader.dataset.signal_perm, expected)


@pytest.mark.parametrize("controls", [None, ["ctl.bw"]])
def test_peak_generator_without_negatives_trains_on_peaks(controls):
	"""negatives=None builds a peaks-only sampler rather than handing None
	to extract_loci, which it only calls for the peaks."""

	calls = []
	fake = _fake_extract_loci_factory(n=6)

	def recording(**kwargs):
		calls.append(kwargs["loci"])
		return fake(**kwargs)

	with _patch_extract_loci(recording):
		loader = PeakGenerator(**_minimal_peakgen_kwargs(negatives=None,
			signals=["s.bw"], controls=controls))

	sampler = loader.dataset
	assert calls == ["ignored.bed"]
	assert sampler.n_negatives == 0 and len(sampler) == 6
	for i in range(len(sampler)):
		item = sampler[i]
		assert item[-1] == 1
		assert item[0].shape == (4, 16)


def test_peak_generator_without_negatives_refuses_a_negative_ratio():
	with _patch_extract_loci(_fake_extract_loci_factory(n=6)):
		with pytest.raises(ValueError, match="set negative_ratio to 0"):
			PeakGenerator(**_minimal_peakgen_kwargs(negatives=None,
				signals=["s.bw"], negative_ratio=0.25))


def test_peak_generator_signal_groups_disagrees_raises():
	"""Explicit signal_groups must match what the signals shape
	implies. Otherwise the user is silently saying contradictory
	things and downstream RC would be wrong."""

	with _patch_extract_loci(_fake_extract_loci_factory()):
		with pytest.raises(ValueError, match="disagrees"):
			PeakGenerator(**_minimal_peakgen_kwargs(
				signals=[["plus.bw", "minus.bw"]],
				signal_groups=[1, 1]))


def test_peak_generator_control_groups_disagrees_raises():
	with _patch_extract_loci(_fake_extract_loci_factory()):
		with pytest.raises(ValueError, match="disagrees"):
			PeakGenerator(**_minimal_peakgen_kwargs(
				signals=["atac.bw"],
				controls=[["plus.bw", "minus.bw"]],
				control_groups=[1, 1]))


def test_peak_generator_dict_signals_default_to_all_unstranded():
	"""When signals is a list of dicts (the in-memory shortcut),
	PeakGenerator can't infer grouping. With no explicit signal_groups
	it defaults to one unstranded group per dict — matching the
	flat-list semantics."""

	dict_signals = [{}, {}, {}]
	with _patch_extract_loci(_fake_extract_loci_factory()):
		loader = PeakGenerator(**_minimal_peakgen_kwargs(
			signals=dict_signals))

	assert torch.equal(loader.dataset.signal_perm,
		torch.tensor([0, 1, 2], dtype=torch.long))


def test_peak_generator_dict_signals_with_explicit_groups():
	"""With explicit signal_groups the dict-input path uses them
	verbatim, as long as the sum matches the channel count."""

	dict_signals = [{}, {}, {}]
	with _patch_extract_loci(_fake_extract_loci_factory()):
		loader = PeakGenerator(**_minimal_peakgen_kwargs(
			signals=dict_signals, signal_groups=[1, 2]))

	expected = channel_permutation_from_groups([1, 2])
	assert torch.equal(loader.dataset.signal_perm, expected)


def test_peak_generator_dict_signals_groups_sum_mismatch_raises():
	dict_signals = [{}, {}, {}]
	with _patch_extract_loci(_fake_extract_loci_factory()):
		with pytest.raises(ValueError, match="signal_groups sum"):
			PeakGenerator(**_minimal_peakgen_kwargs(
				signals=dict_signals, signal_groups=[1, 1]))


def test_peak_generator_rejects_non_str_non_list_entries():
	"""A user-mistake input like [42, 'a.bw'] should fail at the
	PeakGenerator boundary, not silently fall through to the
	dict-handling path."""

	with _patch_extract_loci(_fake_extract_loci_factory()):
		with pytest.raises(TypeError):
			PeakGenerator(**_minimal_peakgen_kwargs(
				signals=[42, "a.bw"]))


# --------- M8: per-modality outlier filtering ------------------------------

def test_peak_generator_single_group_outlier_matches_legacy():
	"""For a single signal group the per-group filter is identical to
	the legacy "sum-across-everything" filter. We construct an N-locus
	tensor with one extreme outlier and confirm exactly one locus is
	dropped, matching the old contract."""

	N = 32
	fake = _fake_extract_loci_factory(n=N, outlier_idx=3)

	with _patch_extract_loci(fake):
		loader = PeakGenerator(**_minimal_peakgen_kwargs(
			signals=["atac.bw"]))

	assert loader.dataset.peak_signals.shape[0] == N - 1


def test_peak_generator_per_group_outlier_or_logic():
	"""With two signal groups of wildly different baseline magnitudes,
	an outlier in *either* group should be dropped — and an outlier
	in one group must not survive just because the other group's
	scale doesn't see it as one. Two outliers in different groups
	therefore filter exactly two loci."""

	N = 32

	def fake(loci, sequences, signals, in_signals, chroms, in_window,
			out_window, max_jitter, min_counts, max_counts, summits,
			exclusion_lists, ignore, return_mask, verbose,
			signal_dtype='float32', in_signal_dtype='float32'):
		y = torch.ones(N, 2, out_window)
		y[:, 1, :] = 100.0
		y[5, 0, :] = 1_000_000.0
		y[19, 1, :] = 100_000_000.0
		X = torch.zeros(N, 4, in_window)
		mask = torch.ones(N, dtype=torch.bool)
		return X, y, mask

	with _patch_extract_loci(fake):
		loader = PeakGenerator(**_minimal_peakgen_kwargs(
			signals=["a.bw", "b.bw"]))

	assert loader.dataset.peak_signals.shape[0] == N - 2


@pytest.mark.parametrize("chunk_bytes", [1, 40, 41, 200, 2**26])
def test_take_rows_inplace_matches_boolean_indexing(chunk_bytes):
	"""Moving the kept rows forward a chunk at a time gives the same rows
	as boolean indexing, for chunks of one row, of several rows that do
	and do not divide the row size, and of every row at once, and leaves
	them in the input's own storage."""

	generator = torch.Generator().manual_seed(0)
	for _ in range(50):
		n = int(torch.randint(1, 40, (1,), generator=generator))
		x = torch.randn(n, 2, 5, generator=generator)
		drop = torch.rand(n, generator=generator) < 0.3
		expected = x[~drop].clone()

		keep = torch.nonzero(~drop).flatten()
		out = _take_rows_inplace(x, keep, chunk_bytes=chunk_bytes)

		assert torch.equal(out, expected)
		assert out.untyped_storage().data_ptr() == \
			x.untyped_storage().data_ptr()


@pytest.mark.parametrize("controls", [None, ["ctl.bw"]])
def test_peak_generator_drops_outliers_without_copying_peaks(controls):
	"""The sampler keeps the extracted peak tensors themselves, with the
	outlier rows removed, rather than a filtered copy, which with many
	tracks would hold the peak signals twice at once."""

	N, extracted = 32, []
	fake = _fake_extract_loci_factory(n=N, outlier_idx=3)

	def recording(**kwargs):
		values = fake(**kwargs)
		for tensor in values[:-1]:
			tensor += torch.arange(N).reshape(-1, 1, 1)
		extracted.append([tensor.clone() for tensor in values[:-1]] +
			[values])
		return values

	with _patch_extract_loci(recording):
		loader = PeakGenerator(**_minimal_peakgen_kwargs(
			signals=["atac.bw"], controls=controls))

	dataset = loader.dataset
	*originals, returned = extracted[0]
	kept = torch.arange(N) != 3
	arrays = [dataset.peak_sequences, dataset.peak_signals]
	if controls is not None:
		arrays.append(dataset.peak_controls)

	for array, original, tensor in zip(arrays, originals, returned):
		numpy.testing.assert_array_equal(array, original[kept].numpy())
		assert numpy.shares_memory(array, tensor.numpy())


@pytest.mark.parametrize("groups,expected_perm", [
	([1], [0]),
	([1, 1, 1], [0, 1, 2]),
	([2], [1, 0]),
	([1, 2], [0, 2, 1]),
	([2, 1], [1, 0, 2]),
	([1, 2, 1, 2], [0, 2, 1, 3, 5, 4]),
])
def test_channel_permutation_from_groups(groups, expected_perm):
	perm = channel_permutation_from_groups(groups)
	assert perm.tolist() == expected_perm


# --------- PeakNegativeSampler with signal_perm ----------------------------

def _make_multichannel_sampler(group_sizes, control_group_sizes=None,
		n_peaks=4, in_window=8, out_window=4, max_jitter=0,
		random_state=0):
	"""Build a sampler whose signals have unique per-channel markers so
	we can verify that the post-RC tensor matches the expected permuted
	form exactly. Channel c of every peak is filled with the constant
	value ``c + 1``; the length dim is filled with the same constant so
	the length flip is also observable.
	"""
	n_signal_ch = sum(group_sizes)

	in_len = in_window + 2 * max_jitter
	out_len = out_window + 2 * max_jitter

	peak_seqs = torch.zeros(n_peaks, 4, in_len)
	for i in range(n_peaks):
		peak_seqs[i, 0, :] = float(i + 1)
	neg_seqs = torch.zeros(1, 4, in_len)

	peak_signals = torch.zeros(n_peaks, n_signal_ch, out_len)
	for c in range(n_signal_ch):
		for p in range(out_len):
			peak_signals[:, c, p] = (c + 1) * 100 + p
	neg_signals = torch.zeros(1, n_signal_ch, out_len)

	peak_controls = None
	neg_controls = None
	control_perm = None
	if control_group_sizes is not None:
		n_ctl_ch = sum(control_group_sizes)
		peak_controls = torch.zeros(n_peaks, n_ctl_ch, in_len)
		for c in range(n_ctl_ch):
			for p in range(in_len):
				peak_controls[:, c, p] = (c + 1) * 1000 + p
		neg_controls = torch.zeros(1, n_ctl_ch, in_len)
		control_perm = channel_permutation_from_groups(control_group_sizes)

	signal_perm = channel_permutation_from_groups(group_sizes)

	sampler = PeakNegativeSampler(
		peak_sequences=peak_seqs,
		peak_signals=peak_signals,
		negative_sequences=neg_seqs,
		negative_signals=neg_signals,
		peak_controls=peak_controls,
		negative_controls=neg_controls,
		in_window=in_window,
		out_window=out_window,
		max_jitter=max_jitter,
		reverse_complement=True,
		negative_ratio=0,
		random_state=random_state,
		signal_perm=signal_perm,
		control_perm=control_perm,
	)
	return sampler, peak_signals, peak_controls


def _rc_idx(sampler, n_peaks):
	"""Return one peak idx that was RC'd and one that was not, for the
	first epoch's rc-flag pattern."""

	rc, non_rc = None, None
	for i in range(n_peaks):
		if sampler._rc_flags[i] and rc is None:
			rc = i
		elif not sampler._rc_flags[i] and non_rc is None:
			non_rc = i
		if rc is not None and non_rc is not None:
			break
	return rc, non_rc


def test_signal_perm_validates_channel_count():
	"""signal_perm must agree with peak_signals.shape[1]."""

	sampler_kwargs = dict(
		peak_sequences=torch.zeros(2, 4, 8),
		peak_signals=torch.zeros(2, 3, 4),
		negative_sequences=torch.zeros(1, 4, 8),
		negative_signals=torch.zeros(1, 3, 4),
		in_window=8, out_window=4, max_jitter=0,
		negative_ratio=0, random_state=0,
	)
	with pytest.raises(ValueError, match="signal_perm length"):
		PeakNegativeSampler(signal_perm=torch.arange(2), **sampler_kwargs)
	PeakNegativeSampler(signal_perm=torch.arange(3), **sampler_kwargs)


def test_unstranded_group_does_not_swap_under_rc():
	"""A 1-channel (unstranded) group must keep its channel in place
	under RC — only the length dim flips."""

	sampler, peak_signals, _ = _make_multichannel_sampler(
		group_sizes=[1], n_peaks=16)

	rc_idx, non_rc_idx = _rc_idx(sampler, 16)
	assert rc_idx is not None and non_rc_idx is not None

	X, y, _ = sampler[non_rc_idx]
	assert torch.equal(y, peak_signals[sampler._source_idx[non_rc_idx]])

	X, y, _ = sampler[rc_idx]
	src = sampler._source_idx[rc_idx]
	expected = peak_signals[src].flip(-1)
	assert torch.equal(y, expected)


def test_stranded_pair_swaps_under_rc():
	"""A 2-channel (+, -) group must swap channels AND flip length under
	RC. This is the legacy single-pair BPNet behavior — keep it."""

	sampler, peak_signals, _ = _make_multichannel_sampler(
		group_sizes=[2], n_peaks=16)

	rc_idx, _ = _rc_idx(sampler, 16)
	assert rc_idx is not None

	X, y, _ = sampler[rc_idx]
	src = sampler._source_idx[rc_idx]
	expected = peak_signals[src][[1, 0]].flip(-1)
	assert torch.equal(y, expected)


def test_mixed_unstranded_and_stranded_under_rc():
	"""The headline bug fix: with signals = [unstranded, +, -], RC must
	leave the unstranded channel at index 0 and only swap the +/- pair
	at indices 1, 2 — NOT scramble all three."""

	sampler, peak_signals, _ = _make_multichannel_sampler(
		group_sizes=[1, 2], n_peaks=16)

	rc_idx, non_rc_idx = _rc_idx(sampler, 16)

	X, y, _ = sampler[non_rc_idx]
	src = sampler._source_idx[non_rc_idx]
	assert torch.equal(y, peak_signals[src])

	X, y, _ = sampler[rc_idx]
	src = sampler._source_idx[rc_idx]
	expected = peak_signals[src][[0, 2, 1]].flip(-1)
	assert torch.equal(y, expected)

	assert y[0, 0].item() >= 100 and y[0, 0].item() < 200


def test_three_groups_independent_under_rc():
	"""Three independent groups [1, 2, 1] under RC: groups don't bleed
	into one another, and each group's internal channels swap correctly."""

	sampler, peak_signals, _ = _make_multichannel_sampler(
		group_sizes=[1, 2, 1], n_peaks=24)

	rc_idx, _ = _rc_idx(sampler, 24)
	X, y, _ = sampler[rc_idx]
	src = sampler._source_idx[rc_idx]
	expected = peak_signals[src][[0, 2, 1, 3]].flip(-1)
	assert torch.equal(y, expected)


def test_control_perm_follows_same_rule_under_rc():
	"""Controls use control_perm symmetrically: a stranded control pair
	swaps its two channels under RC, just like signals."""

	sampler, _, peak_controls = _make_multichannel_sampler(
		group_sizes=[1], control_group_sizes=[2], n_peaks=16)

	rc_idx, _ = _rc_idx(sampler, 16)
	X, X_ctl, y, _ = sampler[rc_idx]
	src = sampler._source_idx[rc_idx]
	expected_ctl = peak_controls[src][[1, 0]].flip(-1)
	assert torch.equal(X_ctl, expected_ctl)


@pytest.mark.parametrize("signal_group_sizes,control_group_sizes", [
	([2],       [1]),
	([2],       [2]),
	([1, 2],    [2]),
	([1, 2],    [1]),
	([1, 2],    [1, 1, 2]),
	([2, 2],    [2]),
])
def test_signal_and_control_grouping_are_independent_under_rc(
		signal_group_sizes, control_group_sizes):
	"""Signal-group structure and control-group structure are
	orthogonal: each gets its own precomputed channel permutation, and
	the per-group swaps inside each happen independently. This is the
	contract that lets users mix a stranded ChIP control with an
	unstranded ATAC signal (or any other combination) without manual
	intervention."""

	sampler, peak_signals, peak_controls = _make_multichannel_sampler(
		group_sizes=signal_group_sizes,
		control_group_sizes=control_group_sizes,
		n_peaks=24)

	rc_idx, non_rc_idx = _rc_idx(sampler, 24)
	assert rc_idx is not None and non_rc_idx is not None

	X, X_ctl, y, _ = sampler[non_rc_idx]
	src = sampler._source_idx[non_rc_idx]
	assert torch.equal(y, peak_signals[src])
	assert torch.equal(X_ctl, peak_controls[src])

	X, X_ctl, y, _ = sampler[rc_idx]
	src = sampler._source_idx[rc_idx]

	expected_signal_perm = channel_permutation_from_groups(signal_group_sizes)
	expected_control_perm = channel_permutation_from_groups(control_group_sizes)
	expected_y = peak_signals[src][expected_signal_perm].flip(-1)
	expected_ctl = peak_controls[src][expected_control_perm].flip(-1)
	assert torch.equal(y, expected_y)
	assert torch.equal(X_ctl, expected_ctl)


def test_signal_and_control_can_have_different_group_counts():
	"""len(signal_groups) need not equal len(control_groups). Confirm
	the sampler doesn't impose any cross-shape constraint — controls
	are an independent input modality, not a per-signal-group thing."""

	sampler, _, _ = _make_multichannel_sampler(
		group_sizes=[1, 2, 1],
		control_group_sizes=[2],
		n_peaks=8)
	for i in range(len(sampler)):
		out = sampler[i]
		assert len(out) == 4


def test_no_perm_falls_back_to_length_only_flip():
	"""When signal_perm=None and reverse_complement=True the channel dim
	stays in place — only length is flipped. (This is what a caller
	that opts out of grouping gets, and is what a single-channel
	sampler effectively does.)"""

	sampler, peak_signals, _ = _make_multichannel_sampler(
		group_sizes=[3], n_peaks=16)
	sampler.signal_perm = None

	rc_idx, _ = _rc_idx(sampler, 16)
	X, y, _ = sampler[rc_idx]
	src = sampler._source_idx[rc_idx]
	expected = peak_signals[src].flip(-1)
	assert torch.equal(y, expected)


def test_sampler_rejects_a_negative_draw_with_no_negatives():
	"""`negative_ratio > 0` with an empty negative set reserves slots it
	cannot fill: `__getitem__` indexes an empty array and dies with an
	IndexError naming neither the ratio nor the set. Say which it is."""

	peaks = torch.zeros(4, 4, 20)
	peaks[:, 0, :] = 1.0
	peak_signals = torch.zeros(4, 1, 10)

	with pytest.raises(ValueError, match="negative"):
		PeakNegativeSampler(
			peak_sequences=peaks, peak_signals=peak_signals,
			negative_sequences=torch.zeros(0, 4, 20),
			negative_signals=torch.zeros(0, 1, 10),
			negative_ratio=0.5, in_window=20, out_window=10,
			random_state=0)


def test_sampler_allows_no_negatives_when_the_ratio_is_zero():
	"""The control: an empty negative set is fine when none are drawn,
	which is how the grouped fit smoke test is set up."""

	peaks = torch.zeros(4, 4, 20)
	peaks[:, 0, :] = 1.0
	peak_signals = torch.zeros(4, 1, 10)

	sampler = PeakNegativeSampler(
		peak_sequences=peaks, peak_signals=peak_signals,
		negative_sequences=torch.zeros(0, 4, 20),
		negative_signals=torch.zeros(0, 1, 10),
		negative_ratio=0, in_window=20, out_window=10, random_state=0)

	assert len(sampler) == 4


# --------- Signals held in a dtype other than float32 ----------------------

DTYPES = ['uint8', 'uint16', 'int16', 'int32', 'float16']


@pytest.mark.parametrize("dtype", DTYPES + ['float32', 'float64'])
@pytest.mark.parametrize("dim", [-1, (1, 2)])
@pytest.mark.parametrize("chunk_bytes", [1, 200, 2**26])
def test_sum_counts_is_the_float32_sum(dtype, dim, chunk_bytes):
	y = numpy.random.RandomState(0).randint(0, 200, size=(7, 3, 11))
	y = torch.from_numpy(y.astype(dtype))

	counts = _sum_counts(y, dim, chunk_bytes=chunk_bytes)
	expected = y.double().sum(dim=dim)

	assert counts.dtype == (torch.float64 if dtype == 'float64'
		else torch.float32)
	assert torch.equal(counts.double(), expected)
	assert _sum_counts(y[:0], dim).shape == expected[:0].shape


@pytest.mark.parametrize("dtype,value", [('float16', 2048), ('uint16', 65535),
	('int16', 32767)])
def test_sum_counts_does_not_overflow(dtype, value):
	y = torch.from_numpy(numpy.full((2, 1, 200), value, dtype=dtype))
	assert _sum_counts(y, -1).tolist() == [[value * 200.]] * 2


@pytest.mark.parametrize("dtype", DTYPES)
def test_take_rows_inplace_keeps_the_dtype(dtype):
	x = numpy.arange(120).reshape(12, 2, 5).astype(dtype)
	keep = numpy.array([0, 3, 4, 8, 11])
	expected = x[keep]

	out = _take_rows_inplace(torch.from_numpy(x), torch.from_numpy(keep),
		chunk_bytes=40)

	assert out.numpy().dtype == numpy.dtype(dtype)
	numpy.testing.assert_array_equal(out.numpy(), expected)


@pytest.fixture(scope="module")
def tracks(tmp_path_factory):
	"""Three count bigWigs, one control bigWig, a genome, and loci on it.

	Peak 5 is a count outlier. The largest count, 60,000, fits in uint16 and
	float16 but not in int16.
	"""

	from figwig import write_bigwig

	folder = tmp_path_factory.mktemp("tracks")
	rng = numpy.random.RandomState(0)
	length = 6000

	values = rng.poisson(0.7, size=(1, 4, length)).astype(numpy.float32)
	values[0, :, 820:830] = 500
	values[0, 1, 825] = 60000

	names = [str(folder / name) for name in ("a.bw", "b+.bw", "b-.bw",
		"ctl.bw")]
	write_bigwig(names, {"chr1": length}, "chr1", [0], values)

	sequences = {"chr1": numpy.eye(4, dtype=numpy.int8)[rng.randint(0, 4,
		size=length)].T}
	starts = numpy.arange(100, 5700, 145)
	peaks = pandas.DataFrame({"chrom": "chr1", "start": starts,
		"end": starts + 20})
	negatives = pandas.DataFrame({"chrom": "chr1", "start": starts[::4] + 60,
		"end": starts[::4] + 80})

	return dict(peaks=peaks, negatives=negatives, sequences=sequences,
		signals=[names[0], names[1:3]], controls=[names[3]], in_window=40,
		out_window=20, max_jitter=6, negative_ratio=0.5, random_state=0,
		batch_size=4, pin_memory=False)


@pytest.mark.parametrize("dtype", ['uint16', 'int32', 'float16'])
@pytest.mark.parametrize("num_workers", [0, 2])
def test_peak_generator_dtype_gives_the_float32_examples(tracks, dtype,
	num_workers):
	"""Read from bigWigs into `dtype`, the signals and controls are held and
	batched in it, and have the values and the outlier filter of float32."""

	expected = PeakGenerator(**tracks, num_workers=0)
	loader = PeakGenerator(**tracks, num_workers=num_workers,
		signal_dtype=dtype, control_dtype=dtype)

	assert expected.dataset.peak_signals.dtype == numpy.float32
	assert len(expected.dataset.peak_signals) < len(tracks["peaks"])
	for name in ("peak_signals", "negative_signals", "peak_controls",
		"negative_controls"):
		x = getattr(loader.dataset, name)
		assert x.dtype == numpy.dtype(dtype)
		numpy.testing.assert_array_equal(x, getattr(expected.dataset, name))

	n = 0
	for epoch in range(2):
		for batch, batch0 in zip(loader, expected, strict=True):
			for x, x0 in zip(batch, batch0, strict=True):
				assert torch.equal(x.double(), x0.double())
			assert batch[1].dtype == batch[2].dtype == getattr(torch, dtype)
			n += len(batch[0])
	assert n == 2 * len(expected.dataset)


def test_peak_generator_dtypes_are_set_separately(tracks):
	dataset = PeakGenerator(**tracks, signal_dtype=numpy.uint16).dataset
	assert dataset.peak_signals.dtype == numpy.uint16
	assert dataset.peak_controls.dtype == numpy.float32

	dataset = PeakGenerator(**tracks, control_dtype='uint8').dataset
	assert dataset.negative_signals.dtype == numpy.float32
	assert dataset.negative_controls.dtype == numpy.uint8


def test_peak_generator_without_negatives_keeps_the_dtype(tracks):
	kwargs = dict(tracks, negatives=None, negative_ratio=0)
	dataset = PeakGenerator(**kwargs, signal_dtype='uint16').dataset
	assert dataset.negative_signals.dtype == numpy.uint16


def test_peak_generator_warns_when_the_dtype_changes_a_value(tracks):
	from tangermeme.utils import TangermemeWarning

	with pytest.warns(TangermemeWarning, match="capped"):
		PeakGenerator(**tracks, signal_dtype='int16')


# --------- Signals from figwig files ---------------------------------------

@pytest.fixture(scope="module")
def figwigs(tracks, tmp_path_factory):
	"""The four tracks of `tracks` in figwig files: all of them in one, with
	the strands of the pair recorded, and the pair alone in a folder and under
	track names that hold a '#'."""

	from figwig import read_bigwig
	from figwig import write_figwig

	folder = tmp_path_factory.mktemp("figwigs")
	(folder / "run#1").mkdir()
	names = [tracks["signals"][0], *tracks["signals"][1], tracks["controls"][0]]
	values = read_bigwig(names, "chr1", [0], 6000)
	pair = [{"name": "b.+", "strand": "+"}, {"name": "b.-", "strand": "-"}]

	paths = {"all": str(folder / "all.fw"), "pair": str(folder / "pair.fw"),
		"hash": str(folder / "run#1" / "pair.fw"), "split": str(folder /
		"split.fw")}
	for key, records, columns in (("all", ["a", *pair, "ctl"], [0, 1, 2, 3]),
		("pair", pair, [1, 2]), ("hash", ["b#+", "b#-"], [1, 2]),
		("split", [pair[0], "a", pair[1]], [1, 0, 2])):
		write_figwig(paths[key], {"chr1": 6000}, records, "chr1", [0],
			values[:, columns])
	return paths


def test_normalize_signal_groups_expands_figwig_files(figwigs):
	f, pair = figwigs["all"], figwigs["pair"]
	expanded = [f + "#a", f + "#b.+", f + "#b.-", f + "#ctl"]

	assert normalize_signal_groups([f]) == (expanded, [1, 2, 1])
	assert normalize_signal_groups([[f]]) == (expanded, [4])
	assert normalize_signal_groups(["x.bw", [pair], f + "#a"]) == (["x.bw",
		pair + "#b.+", pair + "#b.-", f + "#a"], [1, 2, 1])

	# Without recorded strands every track is a group, and a flat list that
	# has been expanded once is not expanded again.
	flat, groups = normalize_signal_groups([figwigs["hash"]])
	assert groups == [1, 1]
	assert normalize_signal_groups(flat) == (flat, groups)


def test_normalize_signal_groups_refuses_an_unpaired_strand(figwigs):
	with pytest.raises(ValueError, match=r"'b\.\+'.*not part of"):
		normalize_signal_groups([figwigs["split"]])

	flat, groups = normalize_signal_groups([[figwigs["split"] + "#b.+",
		figwigs["split"] + "#b.-"], figwigs["split"] + "#a"])
	assert groups == [2, 1]


def test_figwig_track_finds_the_file_in_the_name(figwigs, tmp_path):
	f, hashed = figwigs["all"], figwigs["hash"]
	assert _figwig_track(f + "#b.+") == (f, "b.+")
	assert _figwig_track(hashed + "#b#+") == (hashed, "b#+")

	(tmp_path / "x#1.bw").write_text("")
	for other in (f, hashed, str(tmp_path / "x#1.bw"), "absent.fw#a", "a.bw",
		{"chr1": 0}):
		assert _figwig_track(other) is None


def test_open_signals_reads_a_file_once_for_consecutive_tracks(figwigs):
	f, pair = figwigs["all"], figwigs["pair"]
	opened = _open_signals([f + "#ctl", f + "#a", "x.bw", f + "#a", f + "#a",
		pair + "#b.-"])

	assert opened[1] == "x.bw"
	assert [(r.path, [t["name"] for t in r.tracks]) for r in opened
		if r != "x.bw"] == [(f, ["ctl", "a"]), (f, ["a"]), (f, ["a"]),
			(pair, ["b.-"])]
	assert _open_signals(None) is None


@pytest.mark.parametrize("dtype", ["float32", "uint16"])
@pytest.mark.parametrize("form", ["named", "whole", "reordered", "mixed"])
def test_peak_generator_from_figwig_files_gives_the_bigwig_examples(tracks,
	figwigs, form, dtype):
	"""However the tracks are given, the examples are the bigWigs' own, with
	the strands swapped under reverse complement."""

	f, pair = figwigs["all"], figwigs["pair"]
	a, b = tracks["signals"]
	signals, bigwigs = {
		"named": ([f + "#a", [f + "#b.+", f + "#b.-"]], [a, b]),
		"whole": ([pair], [b]),
		"reordered": ([[f + "#b.+", f + "#b.-"], f + "#a"], [b, a]),
		"mixed": ([a, [pair]], [a, b]),
	}[form]

	expected = PeakGenerator(**dict(tracks, signals=bigwigs), num_workers=0,
		signal_dtype=dtype, control_dtype=dtype)
	loader = PeakGenerator(**dict(tracks, signals=signals, controls=[f +
		"#ctl"]), num_workers=0, signal_dtype=dtype, control_dtype=dtype)

	assert loader.dataset._rc_flags.any()
	for batch, batch0 in zip(loader, expected, strict=True):
		for x, x0 in zip(batch, batch0, strict=True):
			assert x.dtype == x0.dtype
			assert torch.equal(x, x0)


def test_peak_generator_names_a_missing_track(tracks, figwigs):
	with pytest.raises(ValueError, match="absent"):
		PeakGenerator(**dict(tracks, signals=[figwigs["all"] + "#absent"]))


@pytest.mark.parametrize("dtypes,expected", [
	(["uint8"], "uint8"),
	(["uint8", "uint16"], "uint16"),
	(["int8", "uint8"], "int16"),
	(["int16", "uint16"], "float32"),
	(["uint8", "uint32"], "float32"),
	(["int32"], "float32"),
	(["uint8", "float32"], "float32"),
	(["float64"], "float32"),
])
def test_auto_dtype_is_the_narrowest_that_holds_every_track(tmp_path, dtypes,
	expected):
	from figwig import write_figwig

	path = str(tmp_path / "x.fw")
	write_figwig(path, {"chr1": 100}, [dict(name=str(i), dtype=dtype)
		for i, dtype in enumerate(dtypes)], "chr1", [0],
		numpy.ones((1, len(dtypes), 100)))
	names = ["{}#{}".format(path, i) for i in range(len(dtypes))]

	for dtype in ("auto", None):
		assert _resolve_dtype(dtype, _open_signals(names)) == expected

	# Only the tracks used count, whether or not one reader holds them.
	assert _resolve_dtype("auto", _open_signals([names[0]] * 2)) == (
		dtypes[0] if dtypes[0] in ("uint8", "int8", "int16") else "float32")


def test_auto_dtype_is_float32_without_figwig_files(figwigs):
	opened = _open_signals([figwigs["all"] + "#a"])
	for signals in (None, ["a.bw"], [{"chr1": numpy.zeros(3)}],
		opened + ["a.bw"]):
		assert _resolve_dtype("auto", signals) == "float32"

	assert _resolve_dtype("float16", opened) == "float16"
	assert _resolve_dtype(numpy.uint16, ["a.bw"]) is numpy.uint16
	assert _resolve_dtype(numpy.dtype("int16"), opened) == numpy.int16


def test_peak_generator_picks_each_dtype_from_its_own_tracks(tracks, figwigs):
	"""The signals and the controls can come from different kinds of file, and
	a dtype that is given overrides the files'."""

	f = figwigs["all"]
	dataset = PeakGenerator(**dict(tracks, signals=[f + "#a", figwigs["pair"]])
		).dataset
	assert dataset.peak_signals.dtype == numpy.uint16
	assert dataset.peak_controls.dtype == numpy.float32

	expected = PeakGenerator(**tracks).dataset
	assert expected.peak_signals.dtype == numpy.float32
	numpy.testing.assert_array_equal(dataset.peak_signals,
		expected.peak_signals)

	dataset = PeakGenerator(**dict(tracks, signals=[figwigs["pair"]],
		controls=[f + "#ctl"]), signal_dtype="float32").dataset
	assert dataset.peak_signals.dtype == numpy.float32
	assert dataset.negative_controls.dtype == numpy.uint16


@pytest.mark.parametrize("dtype", ["float32", "uint16"])
def test_count_limits_are_on_every_track_of_the_first_group(tracks, dtype):
	"""The limits on a stranded pair are on the sum of its strands, for peaks and
	negatives, and the later groups have no part in them."""

	tracks = {**tracks, "signals": tracks["signals"][::-1],
		"signal_dtype": dtype, "max_jitter": 0}
	everything = PeakGenerator(**tracks).dataset
	peaks = everything.peak_signals[:, :2].astype("f8").sum(axis=(1, 2))
	negatives = everything.negative_signals[:, :2].astype("f8").sum(axis=(1, 2))
	low, high = numpy.quantile(peaks, [0.3, 0.8])

	limited = PeakGenerator(**tracks, min_counts=low, max_counts=high).dataset
	for name, counts in ("peak", peaks), ("negative", negatives):
		keep = (counts >= low) & (counts <= high)
		assert 0 < keep.sum() < len(keep)
		for array in "sequences", "signals", "controls":
			array = "{}_{}".format(name, array)
			numpy.testing.assert_array_equal(getattr(limited, array),
				getattr(everything, array)[keep])


def test_count_limits_on_one_track_are_those_of_extract_loci(tracks):
	"""The first group here is a single track, next to a stranded pair."""

	tracks = {**tracks, "max_jitter": 0}
	everything = PeakGenerator(**tracks).dataset
	counts = everything.peak_signals[:, 0].sum(axis=1)
	low = numpy.quantile(counts, 0.5)
	limited = PeakGenerator(**tracks, min_counts=low).dataset
	numpy.testing.assert_array_equal(limited.peak_signals,
		everything.peak_signals[counts >= low])


def test_loci_outside_the_count_limits_do_not_hold_memory():
	"""When a limit keeps few of the loci, the tensors are not views of all."""

	sequences, signals = torch.ones(8, 4, 50), torch.zeros(8, 3, 50)
	signals[5] = 1
	*kept, mask = _filter_counts([sequences, signals,
		torch.ones(8, dtype=torch.bool)], 2, 1, None)
	assert mask.nonzero().tolist() == [[5]]
	for x in kept:
		assert (x == 1).all() and len(x) == 1
		assert x.untyped_storage().nbytes() == x.numel() * x.element_size()


def test_count_limits_that_no_locus_meets_raise_an_error(tracks):
	tracks = {**tracks, "signals": tracks["signals"][::-1]}
	with pytest.raises(ValueError, match="min_counts"):
		PeakGenerator(**tracks, min_counts=1e9)


def test_loci_outside_the_count_limits_are_reported(tracks, capsys):
	tracks = {**tracks, "signals": tracks["signals"][::-1], "max_jitter": 0}
	dataset = PeakGenerator(**tracks, min_counts=28, verbose=True).dataset
	n = len(tracks["peaks"]) - len(dataset.peak_signals)
	assert n > 1
	assert "Filtered Peaks: {}\n".format(n) in capsys.readouterr().out
