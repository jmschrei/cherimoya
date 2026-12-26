# io.py
# Author: Jacob Schreiber <jmschreiber91@gmail.com>
# Code adapted from Alex Tseng, Avanti Shrikumar, and Ziga Avsec

import os

import numpy
import torch

from figwig import FigWigReader
from figwig import is_figwig
from tangermeme.io import extract_loci


def _validate_signal_groups(groups, label='signal_groups'):
	"""Validate a signal-group spec used by the model, loss, and data path.

	Every entry must be a positive integer (size 0 is meaningless — a
	group with no channels can't be permuted, summed, or matched
	against a count head) and the list itself must be non-empty (an
	empty list means "zero output channels", which would produce a
	degenerate model). Raises a ``ValueError`` with a clear message
	naming the bad value so the user can fix the JSON or kwarg.


	Parameters
	----------
	groups : sequence
		The candidate ``signal_groups`` / ``control_groups`` value to
		validate.

	label : str, optional
		The kwarg or field name to mention in the error message — lets
		the same helper produce useful errors from different call sites
		(``signal_groups``, ``control_groups``, etc.). Default is
		``'signal_groups'``.
	"""

	if not isinstance(groups, (list, tuple)):
		raise ValueError(
			"{} must be a list of positive ints; got {!r}"
			.format(label, groups))
	if len(groups) == 0:
		raise ValueError(
			"{} must be non-empty; got an empty list".format(label))
	for g in groups:
		if (not isinstance(g, int)) or isinstance(g, bool) or g < 1:
			raise ValueError(
				"{} entries must be positive ints; got {!r} in {!r}"
				.format(label, g, list(groups)))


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
	followed by a track ``<name>.-`` and records the strand of each. Such a
	pair is a two-channel group, and a track without a strand is a group of
	its own.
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
	"""The flat signals of `normalize_signal_groups` as `extract_loci` takes
	them.

	Consecutive tracks of one figwig file become one reader of those tracks,
	so that the file is read once for all of them. Any other signal is left as
	it is.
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

	``'auto'``, or None, is the narrowest dtype that holds every value of
	every track, when all of them are tracks of figwig files, which record
	their dtypes, and that dtype is an integer one narrower than float32.
	Otherwise it is float32: a bigWig stores float32 and does not record
	whether its values are whole numbers. Any other `dtype` is returned as it
	is.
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
	"""Normalize a structured ``signals``/``controls`` spec into flat files.

	Cherimoya organizes signals into *groups* so reverse-complement
	augmentation can swap channels correctly. Each group is one biological
	modality whose channels share an orientation: an unstranded track is a
	single-channel group; a stranded ``(+, -)`` pair is a two-channel group.

	Accepted inputs::

		None
			Returns ``(None, [])``.

		[str, str, ...]
			A flat list of N files. Each file is treated as its **own**
			single-channel (unstranded) group. (Note: this is a breaking
			change relative to pre-grouping cherimoya, where a flat
			two-element list was implicitly a stranded pair. Old BPNet
			callers should now wrap the pair: ``[["plus.bw", "minus.bw"]]``.)

		[entry, entry, ...]
			A list whose entries are each either a single ``str`` (a
			one-channel group, shorthand for ``[str]``) or a ``list[str]``
			(a multi-channel group). Mix freely, e.g.::

				signals = ["atac.bw", ["ctcf.+.bw", "ctcf.-.bw"]]

			declares two groups: one unstranded ATAC channel and one
			stranded CTCF pair.

	A figwig file holds many tracks, each of which is a channel. Anywhere a
	file goes, one track of a figwig file can go, as ``"<file>#<track>"``. The
	path alone means every track, in the file's order: as an entry of its own,
	each track is an unstranded group, except that a ``+`` track followed by
	its ``-`` track, with the strands recorded as ``figwig bam2fw`` does, is a
	stranded pair; within a ``list[str]``, all of them join that group::

		["atlas.fw"]              one group per experiment in the file
		[["ctcf.fw"]]             one group of every track in the file
		[["a.fw#ctcf.+", "a.fw#ctcf.-"], "atac.bw"]

	Parameters
	----------
	signals : None, list of str, or list of (str or list of str)
		The structured signals spec as described above.


	Returns
	-------
	flat_files : list of str or None
		The files in concatenation order across groups. ``None`` if
		``signals`` was ``None``. There is one entry per channel, so each
		track of a figwig file is given as ``"<file>#<track>"``.

	group_sizes : list of int
		The number of channels in each group, in the same order. Empty
		list if ``signals`` was ``None``.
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
	"""Build the channel permutation applied to per-locus signals under RC.

	Within each group the channels are reversed in place — a 1-channel
	group stays put (identity), a 2-channel ``(+, -)`` group becomes
	``(-, +)``. Groups keep their relative order: they're independent
	modalities and must not bleed into each other under augmentation.


	Parameters
	----------
	group_sizes : sequence of int
		The size of each group, e.g. ``[1, 2]`` for an unstranded ATAC
		track followed by a stranded CTCF pair.


	Returns
	-------
	perm : torch.LongTensor, shape=(sum(group_sizes),)
		Index tensor such that ``y[perm].flip(-1)`` is the correct RC of a
		``(n, sum(group_sizes), L)`` signal tensor.
	"""

	_validate_signal_groups(group_sizes, label='group_sizes')

	perm = []
	offset = 0
	for g in group_sizes:
		perm.extend(range(offset + g - 1, offset - 1, -1))
		offset += g
	return torch.tensor(perm, dtype=torch.long)


# The signed dtype as wide as each unsigned one that PyTorch supports only in
# part. PyTorch 2.9 cannot index or flip a tensor of these on the CPU.
_SIGNED = {
	torch.uint16: torch.int16,
	torch.uint32: torch.int32,
	torch.uint64: torch.int64,
}


def _signed_view(x):
	"""`x` with the bits of an unsigned dtype read as the signed dtype as wide.

	Moving values around does not depend on what their bits mean, so index or
	flip this and call `.view` with the original dtype on the result. A tensor
	of any other dtype is returned as it is.
	"""

	return x.view(_SIGNED[x.dtype]) if x.dtype in _SIGNED else x


def _to_float(x):
	"""`x` as float32, or as it is when already float32 or float64.

	Signals and controls can be held in a narrower dtype, in which arithmetic
	overflows, so each batch or slice of them is converted where it is used.
	"""

	return x if x.dtype in (torch.float32, torch.float64) else x.float()


def _sum_counts(y, dim, chunk_bytes=2**26):
	"""`y.sum(dim=dim)`, taken in float32 for a `y` in a narrower dtype.

	A float16 sum overflows past 65,504, and PyTorch sums an integer tensor by
	first copying all of it to int64, four times the memory of uint16. A `y`
	that is not float32 or float64 is instead converted and summed a slice of
	rows at a time.


	Parameters
	----------
	y: torch.Tensor, shape=(n, ...)
		The counts to sum.

	dim: int or tuple of int
		The dimensions to sum over, which must not include the first.

	chunk_bytes: int, optional
		The most bytes of float32 values held at a time, rounded up to one
		row. Default is 2**26 (64 MiB).


	Returns
	-------
	counts: torch.Tensor
		The sums, in float32, or in float64 when `y` is.
	"""

	if y.dtype in (torch.float32, torch.float64) or len(y) == 0:
		return _to_float(y).sum(dim=dim)

	step = max(1, chunk_bytes // max(1, y[0].numel() * 4))
	return torch.cat([y[start:start+step].float().sum(dim=dim)
		for start in range(0, len(y), step)])


class PeakNegativeSampler(torch.utils.data.Dataset):
	"""A data generator mimicking the BPNet data loading procedure.

	Here, a set of peaks and negatives are separately loaded. These sets can be
	any size. From these sets, batches of given size are sampled that are a
	mixture of peaks and negatives.

	Sampling is fully deterministic given ``random_state`` and the epoch
	number. ``__getitem__(idx)`` is a pure function of ``idx`` and the
	current epoch, so ``num_workers > 1`` produces the same per-index
	data tuples as ``num_workers = 1`` — the DataLoader yields identical
	batch sequences, just faster.

	Each peak appears exactly once in an epoch's order, although a loader
	that drops a trailing partial batch, as training's does, leaves the
	last few out of that epoch; the peak/negative interleaving and all
	augmentations are reproducible from ``(random_state, epoch)``.

	In the documentation below, ``mj`` = max_jitter.

	Parameters
	----------
	peak_sequences: torch.tensor, shape=(n_peaks, 4, in_window+2*mj)
		A tensor of peak sequences that are one-hot encoded.

	peak_signals: torch.tensor, shape=(n_peaks, t, out_window+2*mj)
		A tensor of signals to predict, usually base-pair resolution
		integer counts. Signals and controls can be of any dtype numpy
		has, and examples are returned in it.

	peak_controls: torch.tensor, shape=(n, t, in_window+2*mj) or None,
			optional
		Optional control input track for peak examples.

	negative_sequences: torch.tensor, shape=(n, 4, in_window)
		One-hot encoded negative sequences. Negatives are not jittered and
		are read from offset 0, so a wider array would be off-center.

	negative_signals: torch.tensor, shape=(n, t, out_window)
		Negative sequence signals.

	negative_controls: torch.tensor, shape=(n, t, in_window) or None, optional
		Optional control input track for negative examples.

	negative_ratio: float, optional
		Ratio of negatives to peaks per epoch. ``0`` means no negative
		draws. Default 0.1.

	in_window: int, optional
		The input window size. Default 2114.

	out_window: int, optional
		The output window size. Default 1000.

	max_jitter: int, optional
		Maximum jitter (in either direction) applied to peaks. Default 0.

	reverse_complement: bool, optional
		Whether to reverse complement-augment half of the data. Default
		False.

	shuffle: bool, optional
		Whether to shuffle the peak ordering each epoch. Default True.

	random_state: int or None, optional
		Base seed for the deterministic per-epoch RNG. If None, a random
		seed is captured once at construction time so that all forked
		worker processes share it. Under DDP each rank constructs its own
		sampler, and :meth:`cherimoya.training.CherimoyaModule.setup` gives
		every rank rank 0's seed.

	signal_perm: torch.LongTensor or None, optional
		The channel permutation to apply to ``peak_signals`` /
		``negative_signals`` under reverse-complement augmentation. If
		``None``, no channel permutation is applied (only the length
		dimension is flipped). This must be precomputed by the caller
		from the signal-group structure — see
		:func:`channel_permutation_from_groups`. Default is None.

	control_perm: torch.LongTensor or None, optional
		Same as ``signal_perm`` but applied to the control tracks. Default
		is None.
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

		# Capture one base seed at construction so every forked worker
		# inherits the same value (2654435761 is Knuth's hash constant,
		# spreading small epoch values across the 32-bit seed space).
		if random_state is None:
			random_state = int(numpy.random.randint(0, 2**31 - 1))
		self._base_seed = int(random_state) % (2**31 - 1)

		# _last_idx detects epoch boundaries by wrap-around (idx jumping
		# backward). Each forked worker maintains its own copy.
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

		# Per-position source index into the peak or negative tensor.
		# max(1, n_negatives) keeps randint's bounds valid even when
		# n_negatives == 0; the size is also 0 in that case so no values
		# are actually written.
		source = numpy.empty(n, dtype=numpy.int64)
		source[labels] = self.peak_ordering
		source[~labels] = rng.randint(0, max(1, self.n_negatives),
			size=int((~labels).sum()))
		self._source_idx = source

		# Per-position jitter (0 at negative positions) and rc flag.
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
		# An `(epoch, idx)` pair, as `ShardedEpochSampler` yields, names
		# its epoch outright. A bare index falls back to spotting the
		# epoch boundary by the index jumping backward, which holds for a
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

	Global batch ``s`` of an epoch covers indices
	``[s * batch_size, (s + 1) * batch_size)``, and rank ``r`` of
	``world_size`` takes the ``r``-th contiguous slice of it, of size
	``batch_size // world_size``. A trailing partial global batch is
	dropped. With ``world_size=1`` this is the sequential order a plain
	``DataLoader`` visits, minus the partial batch, and for any world
	size the ranks together see exactly the examples one rank would, step
	for step.

	Each index is paired with the epoch set by :meth:`set_epoch`, which
	PyTorch Lightning calls before every epoch, so that
	:class:`PeakNegativeSampler` draws that epoch's arrays without
	inferring the boundary from the index order.

	Parameters
	----------
	n: int
		The number of examples in one epoch, i.e. ``len(dataset)``.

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
	"""The rows `keep` of `x`, moved to the front of `x` in place.

	Indexing with `keep` would copy every kept row into a new tensor, so
	both tensors would be held at once; with a thousand tracks the peak
	signals alone can be most of the memory a run uses. The rows are
	instead moved forward a chunk of at most `chunk_bytes` at a time, so
	the copy held at once stays small however wide a row is. Because `keep`
	is ascending, row `keep[i]` is at or after position `i`, so a chunk
	never overwrites a row that a later chunk still has to read.


	Parameters
	----------
	x: torch.Tensor, shape=(n, ...)
		The tensor whose rows are kept. It is changed in place.

	keep: torch.LongTensor, shape=(k,)
		The ascending indexes of the rows to keep.

	chunk_bytes: int, optional
		The most bytes moved at a time, rounded up to one row. Default is
		2**26 (64 MiB).


	Returns
	-------
	x: torch.Tensor, shape=(k, ...)
		A view of the first `k` rows of `x`, which are now the kept rows.
	"""

	if len(keep) == len(x):
		return x

	row_bytes = x[0].numel() * x.element_size() if len(x) > 0 else 1
	chunk = max(1, chunk_bytes // max(1, row_bytes))
	x_ = _signed_view(x)
	for start in range(0, len(keep), chunk):
		rows = keep[start:start+chunk]
		x_[start:start+len(rows)] = x_[rows]

	return x[:len(keep)]


def PeakGenerator(peaks, negatives, sequences, signals, controls=None,
	chroms=None, in_window=2114, out_window=1000, max_jitter=500,
	negative_ratio=0.25, reverse_complement=True, shuffle=True, min_counts=None,
	max_counts=None, summits=False, exclusion_lists=None, random_state=None,
	pin_memory=True, num_workers=1, batch_size=64, verbose=False,
	signal_groups=None, control_groups=None, signal_dtype='auto',
	control_dtype='auto'):
	"""This is a constructor function that handles all IO.

	This function will extract signal from all signal and control files,
	build a :class:`PeakNegativeSampler` from them, and wrap it in a PyTorch
	DataLoader. :func:`cherimoya.training.fit` builds its own loader, so
	pass it the sampler, ``PeakGenerator(...).dataset``; the DataLoader,
	with ``batch_size``, ``pin_memory`` and ``num_workers``, is for loops
	written by hand.


	Parameters
	----------
	peaks: str or pandas.DataFrame or list/tuple of such
		A BED-formatted file containing peak coordinates. This can be either
		the string path to the BED file or a pandas DataFrame object containing
		three columns: chrom, start, and end. Alternatively, this can be a list
		of such objects whose coordinates will be interleaved.

	negatives: str or pandas.DataFrame or list/tuple of such, or None
		A BED-formatted file containing negative coordinates. This can be either
		the string path to the BED file or a pandas DataFrame object containing
		three columns: chrom, start, and end. Alternatively, this can be a list
		of such objects whose coordinates will be interleaved. If None, the
		training set is peaks only, which requires `negative_ratio` to be 0.

	sequences: str or dictionary
		Either the path to a fasta file to read from or a dictionary where the
		keys are the unique set of chromosoms and the values are one-hot
		encoded sequences as numpy arrays or memory maps.

	signals: list of strs, list of (str or list of str), or list of dictionaries
		The signal-track specification. There are two accepted shapes:

		1. A flat list of strings — each element is a one-channel
		   (unstranded) group. This is the common ATAC/DNase case.

		2. A list whose entries are each either a ``str`` (a one-channel
		   group, shorthand for ``[str]``) or a ``list[str]`` (a multi-
		   channel group, e.g. a stranded ``(+, -)`` pair). Mix freely::

		       signals = ["atac.bw", ["ctcf.+.bw", "ctcf.-.bw"]]

		Each group's channels share an orientation and get swapped under
		reverse-complement augmentation; groups never bleed into one
		another. A figwig file can be given for all of its tracks, or as
		``"<file>#<track>"`` for one. See :func:`normalize_signal_groups`.

		A list of per-chromosome dictionaries is also accepted (one
		dictionary per channel, in the same concatenation order produced
		by :func:`normalize_signal_groups`). In that case the caller
		must pass ``signal_groups`` explicitly so this function knows
		how to group the channels.

	controls: same shape as ``signals``, or None, optional
		The control-track specification, sharing the same grouping rule
		as ``signals``. If None, no control tensor is returned. Default
		is None.

	chroms: list or None, optional
		A set of chromosomes to extact loci from. Loci in other chromosomes
		in the locus file are ignored. If None, all loci are used. Default is
		None.

	in_window: int, optional
		The input window size. Default is 2114.

	out_window: int, optional
		The output window size. Default is 1000.

	max_jitter: int, optional
		The maximum amount of jitter to add, in either direction, to the
		midpoints that are passed in. Default is 500.

	negative_ratio: float, optional
		The ratio of negatives compared to peaks in each batch. A value of 1 means
		that each batch is balanced, and a value of 10 means that there would be 10
		negatives for each positive. Note that this is independent of the number of
		peaks and negatives provided. Even if the `peaks` input has 10x the number
		of coordinates as the `negatives` one, if the ratio is 1 each batch during
		training will be balanced (on average).

	reverse_complement: bool, optional
		Whether to reverse complement-augment half of the data. Default is True.

	shuffle: bool, optional
		Whether to randomly sample peaks, if True, or to proceed sequentially
		through them, if False. Negatives are always randomly sampled. Default
		is True.

	min_counts: float or None, optional
		The minimum number of counts, summed across the length of each example
		and across all tasks, needed to be kept. If None, no minimum. Default
		is None.

	max_counts: float or None, optional
		The maximum number of counts, summed across the length of each example
		and across all tasks, needed to be kept. If None, no maximum. Default
		is None.

	summits: bool, optional
		Whether to return a region centered around the summit instead of the center
		between the start and end. If True, it will add the 10th column (index 9)
		to the start to get the center of the window, and so the data must be in
		narrowPeak format.

	exclusion_lists: list or None, optional
		A list of strings of filenames to BED-formatted files containing exclusion
		lists, i.e., regions where overlapping loci should be filtered out. If None,
		no filtering is performed based on exclusion zones. Default is None.

	random_state: int or None, optional
		Base seed for the sampler's deterministic per-epoch RNG. If None,
		a seed is captured once from system entropy.

	pin_memory: bool, optional
		Whether to pin page memory to make data loading onto a GPU easier.
		Default is True.

	num_workers: int, optional
		The number of processes fetching data at a time to feed into a
		model. If 0, data is fetched from the main process (synchronous,
		can become a bottleneck because each batch blocks the GPU).
		Default is 1, which runs one async prefetch worker. Higher values
		are safe and produce the **same** sequence of batches as
		``num_workers = 1``, just faster: ``__getitem__(idx)`` is a pure
		function of ``idx`` and the current epoch, so all workers compute
		the same data for any given index.

	batch_size: int, optional
		The number of data elements per batch. Default is 64.

	verbose: bool, optional
		Whether to display a progress bar while loading. Default is False.

	signal_groups: list of int or None, optional
		The size of each group in ``signals``. When ``signals`` is given
		as a list of strings or as a structured (mixed) list this is
		derived automatically. Must be supplied explicitly only when
		``signals`` is a flat list of per-chromosome dictionaries (no
		group information can be inferred from that form). Default is
		None.

	control_groups: list of int or None, optional
		Same as ``signal_groups`` but for ``controls``. Default is None.

	signal_dtype: numpy dtype or str, optional
		The dtype the signals are read into and held in: ``'auto'``, or a
		dtype as tangermeme's ``extract_loci`` takes it. ``'auto'`` holds
		signals that all come from figwig files in the narrowest dtype that
		holds every value of their tracks, up to float32, and any others,
		bigWigs among them, in float32. The host memory a run uses is mostly
		the signals when there are many tracks, and ``'uint16'``, which holds
		read counts up to 65,535 exactly, halves them. A value the dtype
		cannot hold is capped to its range or rounded to the nearest value it
		holds, with a warning that counts both, so an integer dtype does not
		suit normalized or otherwise fractional signal. Training converts
		each batch to float32 on the device. Default is ``'auto'``.

	control_dtype: numpy dtype or str, optional
		Same as ``signal_dtype`` but for ``controls``, which ``'auto'``
		looks at on their own. Default is ``'auto'``.


	Returns
	-------
	X: torch.utils.data.DataLoader
		A PyTorch DataLoader around the :class:`PeakNegativeSampler`, which
		is its ``dataset``.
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

	X_peaks = extract_loci(loci=peaks, sequences=sequences,
		signals=signals, in_signals=controls, chroms=chroms, in_window=in_window,
		out_window=out_window, max_jitter=max_jitter, min_counts=min_counts,
		max_counts=max_counts, summits=summits, exclusion_lists=exclusion_lists,
		ignore=list('QWERYUIOPSDFHJKLZXVBNM'), return_mask=True, verbose=verbose,
		signal_dtype=signal_dtype, in_signal_dtype=control_dtype)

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
			min_counts=min_counts, max_counts=max_counts, summits=False,
			exclusion_lists=exclusion_lists,
			ignore=list('QWERYUIOPSDFHJKLZXVBNM'), return_mask=True,
			verbose=verbose, signal_dtype=signal_dtype,
			in_signal_dtype=control_dtype)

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
