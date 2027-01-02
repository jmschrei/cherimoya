# io.py
# Author: Jacob Schreiber <jmschreiber91@gmail.com>
# Code adapted from Alex Tseng, Avanti Shrikumar, and Ziga Avsec

import os

import numpy
import torch

from figwig import FigWigReader
from figwig import is_figwig
from tangermeme.io import extract_loci

from ._utils import _signed_view
from ._utils import _sum_counts
from ._utils import _to_float  # noqa: F401
from ._utils import _validate_signal_groups


# The characters of a sequence that are read as unknown instead of raising an
# error: every letter but A, C, G and T.
_IGNORED_CHARACTERS = list("QWERYUIOPSDFHJKLZXVBNM")


def _figwig_track(signal):
	"""The `(path, track name)` of a signal named as one track of a figwig
	file, ``"<file>#<track>"``, or None for any other signal.

	Both a path and a track name can hold a ``#``, so the path is the part
	before the first ``#`` that ends at a figwig file.
	"""

	if not isinstance(signal, str) or '#' not in signal or \
			os.path.exists(signal):
		return None

	for i, character in enumerate(signal):
		if character == '#' and is_figwig(signal[:i]):
			return signal[:i], signal[i+1:]

	return None


def _strand_groups(path, tracks):
	"""The group sizes of a figwig file's tracks, from the strands it records.

	`figwig bam2fw` writes a stranded experiment as a track ``<name>.+``
	followed by a track ``<name>.-``. Such a pair is a group of two, and a track
	without a strand is a group of its own.
	"""

	groups, i = [], 0
	while i < len(tracks):
		strands = [track.get('strand') for track in tracks[i:i+2]]
		if strands[0] not in ('+', '-'):
			groups.append(1)
		elif strands == ['+', '-'] and (tracks[i]['name'][:-1] ==
				tracks[i+1]['name'][:-1]):
			groups.append(2)
		else:
			raise ValueError("Track {!r} of {} is on the {} strand but is not "
				"part of a '+' track followed by its '-' track. Give the "
				"tracks by name to group them, such as [[\"{}#<+ track>\", "
				"\"{}#<- track>\"]].".format(tracks[i]['name'], path,
					strands[0], path, path))
		i += groups[-1]

	return groups


def _open_signals(signals):
	"""The signals of `normalize_signal_groups` as `extract_loci` takes them.

	Consecutive tracks of one figwig file become one reader, so that the file is
	read once for all of them. Any other signal is left as it is.
	"""

	if signals is None:
		return None

	opened = []
	path, names = None, []

	def close_run():
		if names:
			opened.append(FigWigReader(path, tracks=list(names)))
			names.clear()

	for signal in signals:
		track = _figwig_track(signal)
		# A reader holds each track once, so a repeat starts another.
		if track is None or track[0] != path or track[1] in names:
			close_run()
		if track is None:
			opened.append(signal)
		else:
			path = track[0]
			names.append(track[1])

	close_run()
	return opened


def _resolve_dtype(dtype, signals):
	"""The dtype to hold `signals`, from `_open_signals`, in.

	``'auto'``, or None, is the narrowest dtype that holds every value of every
	track, if all of them are figwig tracks, whose files record it, and it is
	narrower than float32. Otherwise it is float32, since a bigWig does not
	record whether its values are whole numbers.
	"""

	if not (dtype is None or isinstance(dtype, str) and dtype == 'auto'):
		return dtype

	if signals is None or not all(isinstance(signal, FigWigReader)
			for signal in signals):
		return 'float32'

	dtype = numpy.result_type(*[track['dtype'] for signal in signals
		for track in signal.tracks])
	return dtype.name if dtype.itemsize < 4 else 'float32'


def normalize_signal_groups(signals):
	"""Split a ``signals`` or ``controls`` specification into files and groups.

	A signal group is a set of channels of one modality that share an
	orientation, which reverse-complement augmentation swaps together. The
	specification is None or a list whose entries are each one of:

	- A string, which is a group of one unstranded channel.
	- A list of strings, which is one group with a channel per string.

	For example, ``["atac.bw", ["ctcf.+.bw", "ctcf.-.bw"]]`` is an unstranded
	track and a stranded pair. ``["plus.bw", "minus.bw"]`` is two unstranded
	tracks; for a stranded pair, give ``[["plus.bw", "minus.bw"]]``.

	A string is a file, or one track of a figwig file as ``"<file>#<track>"``.
	The path of a figwig file alone means all of its tracks, in the file's order.
	Within a list of strings they all join that group. As an entry of its own,
	each track is an unstranded group, except that a ``+`` track followed by its
	``-`` track, with the strands recorded as ``figwig bam2fw`` does, is a
	stranded pair.

	Parameters
	----------
	signals : None, list of str, or list of (str or list of str)
		The specification described above.


	Returns
	-------
	flat_files : list of str or None
		The files in order across groups, one per channel, with each track of a
		figwig file as ``"<file>#<track>"``. None if ``signals`` is None.

	group_sizes : list of int
		The number of channels in each group, in the same order. Empty if
		``signals`` is None.
	"""

	if signals is None:
		return None, []

	if not isinstance(signals, (list, tuple)):
		raise TypeError("signals must be a list/tuple or None; got {!r}"
			.format(type(signals).__name__))

	flat = []
	groups = []
	for entry in signals:
		if isinstance(entry, str):
			if is_figwig(entry):
				tracks = FigWigReader(entry).tracks
				flat.extend("{}#{}".format(entry, t['name']) for t in tracks)
				groups.extend(_strand_groups(entry, tracks))
			else:
				flat.append(entry)
				groups.append(1)
		elif isinstance(entry, (list, tuple)):
			if len(entry) == 0:
				raise ValueError("signal group is empty")
			n = len(flat)
			for f in entry:
				if not isinstance(f, str):
					raise TypeError(
						"signal group entries must be strings; got {!r}"
						.format(type(f).__name__))
				if is_figwig(f):
					flat.extend("{}#{}".format(f, t['name'])
						for t in FigWigReader(f).tracks)
				else:
					flat.append(f)
			groups.append(len(flat) - n)
		else:
			raise TypeError(
				"signal entries must be str or list[str]; got {!r}"
				.format(type(entry).__name__))

	return flat, groups


def channel_permutation_from_groups(group_sizes):
	"""The order of the channels on the reverse strand.

	The channels are reversed within each group, so a ``(+, -)`` pair becomes
	``(-, +)``, and the groups keep their order.


	Parameters
	----------
	group_sizes : sequence of int
		The number of channels in each group.


	Returns
	-------
	perm : torch.LongTensor, shape=(sum(group_sizes),)
		The permutation. ``y[:, perm].flip(-1)`` is the reverse complement of an
		``(n, sum(group_sizes), length)`` signal tensor.
	"""

	_validate_signal_groups(group_sizes, label='group_sizes')

	perm = []
	offset = 0
	for g in group_sizes:
		perm.extend(range(offset + g - 1, offset - 1, -1))
		offset += g
	return torch.tensor(perm, dtype=torch.long)


class PeakNegativeSampler(torch.utils.data.Dataset):
	"""A dataset of peaks and negatives, mixed at a given ratio.

	An epoch has every peak once and draws negatives at random. Sampling is a
	pure function of ``random_state``, the epoch and the index, so any
	``num_workers`` gives the same batches. A loader that drops a trailing
	partial batch, as training's does, leaves the last few examples out of an
	epoch.

	In the shapes below, ``mj`` is `max_jitter`.

	Parameters
	----------
	peak_sequences: torch.tensor, shape=(n_peaks, 4, in_window+2*mj)
		The one-hot encoded peak sequences.

	peak_signals: torch.tensor, shape=(n_peaks, t, out_window+2*mj)
		The signals to predict at the peaks, usually counts at basepair
		resolution. Signals and controls can be of any dtype numpy has, and
		examples are returned in it.

	peak_controls: torch.tensor or None, shape=(n_peaks, t, in_window+2*mj)
		The control signals at the peaks. Default is None.

	negative_sequences: torch.tensor, shape=(n, 4, in_window)
		The one-hot encoded negative sequences. Negatives are not jittered and
		are read from offset 0, so a wider array would be off-center.

	negative_signals: torch.tensor, shape=(n, t, out_window)
		The signals at the negatives.

	negative_controls: torch.tensor or None, shape=(n, t, in_window)
		The control signals at the negatives. Default is None.

	negative_ratio: float, optional
		The number of negatives per peak in an epoch. Default is 0.1.

	in_window: int, optional
		The input window size. Default is 2114.

	out_window: int, optional
		The output window size. Default is 1000.

	max_jitter: int, optional
		The most positions a peak is shifted in either direction. Default is 0.

	reverse_complement: bool, optional
		Whether to reverse complement each example with a probability of a half.
		Default is False.

	shuffle: bool, optional
		Whether to shuffle the peaks each epoch. Default is True.

	random_state: int or None, optional
		The seed of every epoch's sampling. If None, one is drawn when the
		dataset is made, so that all worker processes share it. Under DDP each
		rank makes its own dataset, and :class:`cherimoya.training.CherimoyaModule`
		gives every rank rank 0's seed. Default is None.

	signal_perm: torch.LongTensor or None, optional
		The order of the signal channels on the reverse strand, from
		:func:`channel_permutation_from_groups`. If None, the channels are not
		reordered. Default is None.

	control_perm: torch.LongTensor or None, optional
		The same for the control channels. Default is None.
	"""

	def __init__(self, peak_sequences, peak_signals, negative_sequences,
		negative_signals, peak_controls=None, negative_controls=None,
		negative_ratio=0.1, in_window=2114, out_window=1000, max_jitter=0,
		reverse_complement=False, shuffle=True, random_state=None,
		signal_perm=None, control_perm=None):
		if max_jitter < 0:
			raise ValueError("max_jitter must be non-negative, got {}"
				.format(max_jitter))
		if negative_ratio < 0:
			raise ValueError("negative_ratio must be non-negative, got {}"
				.format(negative_ratio))

		self.peak_sequences = peak_sequences.numpy(force=True)
		self.peak_signals = peak_signals.numpy(force=True)
		self.n_peaks = len(self.peak_sequences)

		self.negative_sequences = negative_sequences.numpy(force=True)
		self.negative_signals = negative_signals.numpy(force=True)
		self.n_negatives = len(self.negative_sequences)

		if negative_ratio > 0 and self.n_negatives == 0:
			raise ValueError(
				"negative_ratio is {} but no negative sequences were "
				"given; pass negatives or set negative_ratio to 0"
				.format(negative_ratio))

		if peak_controls is not None:
			self.peak_controls = peak_controls.numpy(force=True)
			self.negative_controls = negative_controls.numpy(force=True)
		else:
			self.peak_controls = None
			self.negative_controls = None

		self.negative_ratio = negative_ratio
		self.in_window = in_window
		self.out_window = out_window
		self.max_jitter = max_jitter
		self.reverse_complement = reverse_complement
		self.shuffle = shuffle

		self.signal_perm = (None if signal_perm is None
			else torch.as_tensor(signal_perm, dtype=torch.long))
		self.control_perm = (None if control_perm is None
			else torch.as_tensor(control_perm, dtype=torch.long))

		if self.signal_perm is not None:
			if self.signal_perm.shape[0] != self.peak_signals.shape[1]:
				raise ValueError(
					"signal_perm length ({}) does not match peak_signals "
					"channel count ({})".format(
						self.signal_perm.shape[0],
						self.peak_signals.shape[1]))
		if self.control_perm is not None:
			if self.peak_controls is None:
				raise ValueError(
					"control_perm was supplied but peak_controls is None")
			if self.control_perm.shape[0] != self.peak_controls.shape[1]:
				raise ValueError(
					"control_perm length ({}) does not match peak_controls "
					"channel count ({})".format(
						self.control_perm.shape[0],
						self.peak_controls.shape[1]))

		# One seed is captured here so that every worker inherits the same value.
		# `_prepare_epoch` multiplies the epoch by 2654435761, Knuth's hash
		# constant, to spread small values across the seeds.
		if random_state is None:
			random_state = int(numpy.random.randint(0, 2**31 - 1))
		self._base_seed = int(random_state) % (2**31 - 1)

		# An epoch ends where the index jumps backward. Each loader worker has
		# its own copy of these.
		self._last_idx = -1
		self._epoch = -1
		self._prepare_epoch(0)

	def __len__(self):
		return self.n_peaks + int(self.n_peaks * self.negative_ratio)

	def _prepare_epoch(self, epoch):
		"""Recompute per-epoch arrays from the (base_seed, epoch) RNG."""

		self._epoch = epoch
		seed = (self._base_seed + epoch * 2654435761) % (2**31 - 1)
		rng = numpy.random.RandomState(seed)
		n = len(self)

		self.peak_ordering = (rng.permutation(self.n_peaks) if self.shuffle
			else numpy.arange(self.n_peaks))

		labels = rng.permutation(numpy.arange(n) < self.n_peaks)
		self._labels = labels

		# The row of the peaks or negatives that each position reads. randint
		# needs an upper bound above 0 even when it draws nothing.
		source = numpy.empty(n, dtype=numpy.int64)
		source[labels] = self.peak_ordering
		source[~labels] = rng.randint(0, max(1, self.n_negatives),
			size=int((~labels).sum()))
		self._source_idx = source

		# A window starts anywhere from 0 to 2 * max_jitter into the wider
		# extracted peak, both ends included.
		if self.max_jitter > 0:
			jitters = rng.randint(0, self.max_jitter * 2 + 1, size=n)
			jitters[~labels] = 0
			self._jitters = jitters
		else:
			self._jitters = numpy.zeros(n, dtype=numpy.int64)

		if self.reverse_complement:
			self._rc_flags = rng.randint(0, 2, size=n).astype(bool)
		else:
			self._rc_flags = numpy.zeros(n, dtype=bool)

	@staticmethod
	def _reverse(x, perm):
		"""The tracks `x` of the reverse strand, in the dtype of `x`."""

		x_ = _signed_view(x)
		if perm is not None:
			x_ = x_[perm]
		return torch.flip(x_, [-1]).view(x.dtype)

	def __getitem__(self, idx):
		# `ShardedEpochSampler` gives an `(epoch, idx)` pair. With a bare index a
		# new epoch is inferred from the index jumping backward, which holds for a
		# sequential sampler but not for one that pads or reorders.
		if isinstance(idx, tuple):
			epoch, idx = idx
			if epoch != self._epoch:
				self._prepare_epoch(epoch)
		else:
			if idx < self._last_idx:
				self._prepare_epoch(self._epoch + 1)
			self._last_idx = idx

		is_peak = bool(self._labels[idx])
		src = int(self._source_idx[idx])
		j = int(self._jitters[idx])

		if is_peak:
			X, y, X_ctl = (self.peak_sequences, self.peak_signals,
				self.peak_controls)
		else:
			X, y, X_ctl = (self.negative_sequences, self.negative_signals,
				self.negative_controls)

		Xi = torch.from_numpy(X[src][:, j:j+self.in_window])
		yi = torch.from_numpy(y[src][:, j:j+self.out_window])
		Xi_ctl = (torch.from_numpy(X_ctl[src][:, j:j+self.in_window])
			if self.peak_controls is not None else None)

		if self._rc_flags[idx]:
			Xi = torch.flip(Xi, [0, 1])
			yi = self._reverse(yi, self.signal_perm)
			if Xi_ctl is not None:
				Xi_ctl = self._reverse(Xi_ctl, self.control_perm)

		if Xi_ctl is not None:
			return Xi, Xi_ctl, yi, int(is_peak)
		return Xi, yi, int(is_peak)



class ShardedEpochSampler(torch.utils.data.Sampler):
	"""One rank's share of each global batch, as ``(epoch, index)`` pairs.

	Each global batch covers ``batch_size`` consecutive indexes, of which a rank
	takes one contiguous slice of ``batch_size // world_size``, so for any number
	of ranks each step sees the examples that one rank would. A trailing partial
	batch is dropped.

	The epoch is the one given to :meth:`set_epoch`, which PyTorch Lightning
	calls before every epoch, so that :class:`PeakNegativeSampler` does not have
	to infer it from the order of the indexes.

	Parameters
	----------
	n: int
		The number of examples in one epoch.

	batch_size: int
		The global batch size, summed across ranks.

	rank: int, optional
		This process's rank. Default is 0.

	world_size: int, optional
		The number of ranks. Must divide ``batch_size``. Default is 1.
	"""

	def __init__(self, n, batch_size, rank=0, world_size=1):
		if batch_size % world_size != 0:
			raise ValueError("batch_size ({}) must be divisible by the "
				"number of devices ({})".format(batch_size, world_size))

		self.n = n
		self.batch_size = batch_size
		self.rank = rank
		self.world_size = world_size
		self.local_batch_size = batch_size // world_size
		self.epoch = 0

	def set_epoch(self, epoch):
		self.epoch = epoch

	def __len__(self):
		return (self.n // self.batch_size) * self.local_batch_size

	def __iter__(self):
		epoch = self.epoch
		for step in range(self.n // self.batch_size):
			start = step * self.batch_size + self.rank * self.local_batch_size
			for idx in range(start, start + self.local_batch_size):
				yield epoch, idx


def _take_rows_inplace(x, keep, chunk_bytes=2**26):
	"""The rows `keep` of `x`, moved to the front of `x` in place, as a view.

	Indexing with `keep` would hold two copies of the peak signals, which can be
	most of a run's memory, so at most `chunk_bytes`, or one row, are copied at a
	time. `keep` must be ascending: then no chunk overwrites a row that a later
	one reads."""

	if len(keep) == len(x):
		return x

	row_bytes = x[0].numel() * x.element_size() if len(x) > 0 else 1
	chunk = max(1, chunk_bytes // max(1, row_bytes))
	x_ = _signed_view(x)
	for start in range(0, len(keep), chunk):
		rows = keep[start:start+chunk]
		x_[start:start+len(rows)] = x_[rows]

	return x[:len(keep)]


def _filter_counts(data, n_channels, min_counts, max_counts):
	"""The output of `extract_loci`, with its mask, without the loci whose counts
	over the first `n_channels` signals are outside of the limits."""

	counts = _sum_counts(data[1][:, :n_channels], (1, 2))
	kept = torch.ones(len(counts), dtype=torch.bool)
	if min_counts is not None:
		kept &= counts >= min_counts
	if max_counts is not None:
		kept &= counts <= max_counts
	if not kept.any():
		raise ValueError("No loci have counts within min_counts and max_counts.")

	*tensors, mask = data
	mask[mask.clone()] = kept
	keep = torch.nonzero(kept).flatten()
	rows = [_take_rows_inplace(x, keep) for x in tensors]
	# A view holds the memory of every locus, so a small one is copied.
	if len(keep) <= len(kept) // 4:
		rows = [x.clone() for x in rows]
	return [*rows, mask]


def PeakGenerator(peaks, negatives, sequences, signals, controls=None,
	chroms=None, in_window=2114, out_window=1000, max_jitter=500,
	negative_ratio=0.25, reverse_complement=True, shuffle=True, min_counts=None,
	max_counts=None, summits=False, exclusion_lists=None, random_state=None,
	pin_memory=True, num_workers=1, batch_size=64, verbose=False,
	signal_groups=None, control_groups=None, signal_dtype='auto',
	control_dtype='auto'):
	"""Load the training set and return a DataLoader of it.

	The sequences, signals and controls at the peaks and negatives are read into
	a :class:`PeakNegativeSampler`. A peak is dropped if the counts of any signal
	group are more than 1.2 times that group's 99th percentile.
	:func:`cherimoya.training.fit` makes its own loader, so pass it
	``PeakGenerator(...).dataset``. The DataLoader, with ``batch_size``,
	``pin_memory`` and ``num_workers``, is for training loops written by hand.


	Parameters
	----------
	peaks: str or pandas.DataFrame or list/tuple of such
		The peaks, as a BED file or a DataFrame with the columns chrom, start and
		end. The loci of a list are interleaved.

	negatives: str or pandas.DataFrame or list/tuple of such, or None
		The negatives, in the same form. If None, the training set is peaks
		only, which requires `negative_ratio` to be 0.

	sequences: str or dictionary
		A FASTA file, or a dictionary from chromosome names to one-hot encoded
		sequences as numpy arrays or memory maps.

	signals: list of strs, list of (str or list of str), or list of dictionaries
		The signal tracks, as :func:`normalize_signal_groups` takes them: a
		string is an unstranded track and a list of strings is one group, such
		as a stranded ``(+, -)`` pair::

		    signals = ["atac.bw", ["ctcf.+.bw", "ctcf.-.bw"]]

		A list of dictionaries, one per channel, from chromosome names to
		values is also accepted, with their grouping in ``signal_groups``.

	controls: same shape as ``signals``, or None, optional
		The control tracks. Default is None.

	chroms: list or None, optional
		The chromosomes to use loci from. If None, all loci are used. Default is
		None.

	in_window: int, optional
		The input window size. Default is 2114.

	out_window: int, optional
		The output window size. Default is 1000.

	max_jitter: int, optional
		The most positions a peak is shifted in either direction. Default is
		500.

	negative_ratio: float, optional
		The number of negatives per peak in an epoch, however many of each are
		given. At 1, batches are balanced on average. Default is 0.25.

	reverse_complement: bool, optional
		Whether to reverse complement each example with a probability of a half.
		Default is True.

	shuffle: bool, optional
		Whether to shuffle the peaks each epoch. Negatives are always sampled at
		random. Default is True.

	min_counts: float or None, optional
		The fewest counts that a locus is kept with, summed over the positions
		and the tracks of the first signal group, such as both strands of a
		pair. The positions are ``out_window``, and for peaks also
		``max_jitter`` on each side. The counts of a group of several tracks are
		taken in ``signal_dtype``. If None, there is no minimum. Default is None.

	max_counts: float or None, optional
		The most counts, summed in the same way, that a locus is kept with. If
		None, there is no maximum. Default is None.

	summits: bool, optional
		Whether to center peaks on their summits, from the 10th column of a
		narrowPeak file, rather than on the middle of the interval. Default is
		False.

	exclusion_lists: list or None, optional
		BED files of regions; loci that overlap one are dropped. Default is
		None.

	random_state: int or None, optional
		The seed of every epoch's sampling. If None, one is drawn. Default is
		None.

	pin_memory: bool, optional
		Whether the DataLoader pins memory, which speeds up copies to a GPU.
		Default is True.

	num_workers: int, optional
		The number of processes that make batches. If 0, the main process makes
		each batch when it is asked for. Any number gives the same batches.
		Default is 1.

	batch_size: int, optional
		The number of data elements per batch. Default is 64.

	verbose: bool, optional
		Whether to display progress bars and the number of loci filtered out.
		Default is False.

	signal_groups: list of int or None, optional
		The number of channels in each group, for ``signals`` given as
		dictionaries. If None, each dictionary is a group of its own. For any
		other ``signals`` the groups are derived from them. Default is None.

	control_groups: list of int or None, optional
		The same for ``controls``. Default is None.

	signal_dtype: numpy dtype or str, optional
		The dtype to hold the signals in, which with many tracks are most of the
		host memory used. ``'auto'`` is the narrowest dtype that holds every
		value, up to float32, if all of the signals come from figwig files, and
		float32 otherwise. ``'uint16'`` halves the memory of float32 and holds
		counts up to 65,535 exactly. A value the dtype cannot hold is capped or
		rounded, with a warning, so an integer dtype does not suit normalized
		signal. Training converts each batch to float32. Default is ``'auto'``.

	control_dtype: numpy dtype or str, optional
		The same for ``controls``. Default is ``'auto'``.


	Returns
	-------
	loader: torch.utils.data.DataLoader
		A DataLoader whose ``dataset`` is the :class:`PeakNegativeSampler`.
	"""

	def _resolve(spec, explicit_groups, label):
		if spec is None:
			return None, []
		if isinstance(spec, (list, tuple)) and len(spec) > 0 \
				and isinstance(spec[0], dict):
			if explicit_groups is None:
				explicit_groups = [1] * len(spec)
			else:
				_validate_signal_groups(explicit_groups,
					label='{}_groups'.format(label))
			if sum(explicit_groups) != len(spec):
				raise ValueError(
					"{}_groups sum ({}) does not match number of {} "
					"channels ({})".format(label, sum(explicit_groups),
						label, len(spec)))
			return list(spec), list(explicit_groups)
		flat, groups = normalize_signal_groups(spec)
		if explicit_groups is not None:
			_validate_signal_groups(explicit_groups,
				label='{}_groups'.format(label))
			if list(explicit_groups) != groups:
				raise ValueError(
					"{}_groups={} disagrees with the grouping inferred "
					"from {}={}".format(label, list(explicit_groups),
						label, groups))
		return flat, groups

	signals, signal_groups = _resolve(signals, signal_groups, 'signal')
	controls, control_groups = _resolve(controls, control_groups, 'control')

	signal_perm = (channel_permutation_from_groups(signal_groups)
		if signal_groups else None)
	control_perm = (channel_permutation_from_groups(control_groups)
		if control_groups else None)

	signals = _open_signals(signals)
	controls = _open_signals(controls)
	signal_dtype = _resolve_dtype(signal_dtype, signals)
	control_dtype = _resolve_dtype(control_dtype, controls)

	# `extract_loci` measures the counts of one track, so the limits on a group
	# of several are applied to what it returns.
	n_counted = signal_groups[0] if signal_groups else 1
	has_group_limits = n_counted > 1 and (min_counts is not None
		or max_counts is not None)
	track_limits = {"min_counts": None if has_group_limits else min_counts,
		"max_counts": None if has_group_limits else max_counts}

	X_peaks = extract_loci(loci=peaks, sequences=sequences,
		signals=signals, in_signals=controls, chroms=chroms, in_window=in_window,
		out_window=out_window, max_jitter=max_jitter, **track_limits,
		summits=summits, exclusion_lists=exclusion_lists,
		ignore=_IGNORED_CHARACTERS, return_mask=True, verbose=verbose,
		signal_dtype=signal_dtype, in_signal_dtype=control_dtype)
	if has_group_limits:
		X_peaks = _filter_counts(X_peaks, n_counted, min_counts, max_counts)

	peak_signals = X_peaks[1]
	outlier_idxs = torch.zeros(peak_signals.shape[0], dtype=torch.bool)
	offset = 0
	for g in (signal_groups if signal_groups else [peak_signals.shape[1]]):
		group_counts = _sum_counts(peak_signals[:, offset:offset+g], (1, 2))
		group_threshold = torch.quantile(group_counts, 0.99) * 1.2
		outlier_idxs |= group_counts > group_threshold
		offset += g

	# Without negatives, empty tensors of the negatives' shapes stand in, and
	# the sampler refuses a nonzero `negative_ratio`.
	if negatives is None:
		X_bg = [torch.zeros(0, *X_peaks[0].shape[1:-1], in_window,
			dtype=X_peaks[0].dtype), torch.zeros(0, *X_peaks[1].shape[1:-1],
			out_window, dtype=X_peaks[1].dtype)]
		if controls is not None:
			X_bg.append(torch.zeros(0, *X_peaks[2].shape[1:-1], in_window,
				dtype=X_peaks[2].dtype))
		X_bg.append(torch.zeros(0, dtype=torch.bool))
	else:
		X_bg = extract_loci(loci=negatives, sequences=sequences,
			signals=signals, in_signals=controls, chroms=chroms,
			in_window=in_window, out_window=out_window, max_jitter=0,
			**track_limits, summits=False,
			exclusion_lists=exclusion_lists,
			ignore=_IGNORED_CHARACTERS, return_mask=True,
			verbose=verbose, signal_dtype=signal_dtype,
			in_signal_dtype=control_dtype)
		if has_group_limits:
			X_bg = _filter_counts(X_bg, n_counted, min_counts, max_counts)

	if verbose:
		n_filtered_peaks = len(X_peaks[-1]) - X_peaks[-1].sum() + outlier_idxs.sum()
		n_filtered_negatives = len(X_bg[-1]) - X_bg[-1].sum()

		print("\nFiltered Peaks: {}".format(n_filtered_peaks))
		print("Filtered Negatives: {}".format(n_filtered_negatives))

	###

	keep = torch.nonzero(~outlier_idxs).flatten()

	X_gen = PeakNegativeSampler(
		peak_sequences=_take_rows_inplace(X_peaks[0], keep),
		peak_signals=_take_rows_inplace(X_peaks[1], keep),
		peak_controls=None if controls is None else _take_rows_inplace(
			X_peaks[2], keep),
		negative_sequences=X_bg[0],
		negative_signals=X_bg[1],
		negative_controls=None if controls is None else X_bg[2],
		negative_ratio=negative_ratio,
		in_window=in_window,
		out_window=out_window,
		max_jitter=max_jitter,
		reverse_complement=reverse_complement,
		shuffle=shuffle,
		random_state=random_state,
		signal_perm=signal_perm,
		control_perm=control_perm,
	)

	X_gen = torch.utils.data.DataLoader(X_gen, pin_memory=pin_memory,
		num_workers=num_workers, batch_size=batch_size,
		persistent_workers=num_workers > 0)

	return X_gen
