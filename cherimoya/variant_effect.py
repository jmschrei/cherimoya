# variant_effect.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""
The effects of variants on the log-counts that a Cherimoya model predicts.

`variant_effect` scores substitutions, insertions and deletions, from a VCF or
a DataFrame and a genome::

    from cherimoya import Cherimoya
    from cherimoya.variant_effect import variant_effect

    model = Cherimoya.load("model.torch")
    effects, variants = variant_effect(model, "variants.vcf", "hg38.fa")
"""

from __future__ import annotations

import contextlib
import os
import time
import warnings

from collections.abc import Mapping
from typing import NamedTuple

import numpy
import pandas
import pyfaidx
import torch

from tangermeme._compat import _preserve_model_state
from tangermeme.io import extract_variants
from tangermeme.io import read_vcf
from tqdm import tqdm

from ._saturation_mutagenesis_engine import _without_tf32
from ._variant_effect_engine import LENGTHS
from ._variant_effect_engine import MAX_ALLELE
from ._variant_effect_engine import MAX_ROWS
from ._variant_effect_engine import Engine
from ._variant_effect_engine import logcounts
from ._variant_effect_engine import not_standard
from ._variant_effect_engine import supports
from ._variant_effect_exact import LogCounts
from ._variant_effect_exact import supports as exact_supports
from .cheri import HAS_TRITON
from .wrappers import _check_group
from .wrappers import _check_model
from .wrappers import _running_on

if HAS_TRITON:
	from triton.runtime.errors import OutOfResources


_N_FIT = 2048
_N_CHECK = 1024
"""How many variants are scored exactly to fit the fast path's correction, and
how many others to measure its error."""

_FAST_MIN_VARIANTS = 4 * (_N_FIT + _N_CHECK)
"""The fast path is not tried for fewer variants than this."""

_MAX_ERROR = 0.25
"""The largest relative L2 distance that is accepted between the two paths'
effects on the variants that measure the error."""

_RIDGE = 0.1
"""The penalty of the correction's fit, on features of unit variance."""

_TRIAL_BATCHES = 4
"""How many batches the exact path is timed on."""

_EXACT_BATCH = 256
"""The batch size of the variants scored exactly for the fast path."""

_MAX_HALVINGS = 4
"""How often the fast path halves a batch that does not fit on the GPU. Smaller
batches save little memory and are soon slower than the exact path."""

_FILTER_CHUNK = 2**18
"""How many variants are checked against the sequences at a time."""


class VariantEffectResult(NamedTuple):
	"""Return type of `variant_effect`. Row i of each field is the same
	allele."""

	effects: torch.Tensor
	variants: pandas.DataFrame


class _Genome:
	"""The characters of each chromosome as uint8 codes, with 4 for an unknown
	one. The last chromosome read is kept."""

	def __init__(self, sequences):
		self.sequences, self.name, self.codes = sequences, None, None
		self.lookup = numpy.full(256, 4, dtype=numpy.uint8)
		for i, character in enumerate("ACGT"):
			self.lookup[[ord(character), ord(character.lower())]] = i

	def __getitem__(self, name):
		if name != self.name:
			sequence = self.sequences[name]
			if isinstance(self.sequences, pyfaidx.Fasta):
				text = str(sequence[:]).encode()
				codes = self.lookup[numpy.frombuffer(text, dtype=numpy.uint8)]
			else:
				X = torch.as_tensor(sequence)
				codes = X.to(torch.uint8).argmax(dim=0)
				codes = torch.where(X.sum(dim=0) == 0, 4, codes).to(torch.uint8)
				codes = codes.cpu().numpy()
			self.name, self.codes = name, codes
		return self.codes

	def encode(self, alleles, width):
		"""The codes of alleles of at most `width` characters, padded with 0."""

		text = "".join(allele.ljust(width, "A") for allele in alleles).encode()
		return self.lookup[numpy.frombuffer(text, dtype=numpy.uint8)].reshape(
			len(alleles), width)


class _Table:
	"""The variants of one chromosome, sorted by position."""

	def __init__(self, genome, name, rows, starts, refs, alts):
		order = numpy.argsort(starts, kind="stable")
		self.codes, self.genome, self.name = genome[name], genome, name
		self.rows, self.starts = rows[order], starts[order]
		self.refs, self.alts = refs[order], alts[order]
		self.n_ref = numpy.array([len(a) for a in self.refs], numpy.int64)
		self.n_alt = numpy.array([len(a) for a in self.alts], numpy.int64)

	def __len__(self):
		return len(self.rows)


def _kept_variants(variants, sequences, lengths, in_window, n_out, n_jobs):
	"""The variants that `extract_variants` keeps, one row per alternate
	allele, less those whose window runs off the chromosome and the deletions
	of all `n_out` positions that the model's output has.

	`sequences` is as the user gave it, since `extract_variants` reads a path
	faster than an open file. `lengths` has the length of each chromosome."""

	if not isinstance(variants, pandas.DataFrame):
		variants = read_vcf(variants)

	# Which variants are kept depends on the window only through its ends and
	# the alleles that fit in half of it, so a window that holds the alleles
	# is enough to compare REF with the sequences.
	# pandas is slow to iterate over its own string columns.
	dtypes = {name: dtype for name, dtype in variants.dtypes.items()
		if name in ("CHROM", "REF", "ALT")}
	variants = variants.astype({name: object for name in dtypes})
	longest = max((len(str(allele)) for name in ("REF", "ALT")
		for allele in variants.get(name, ())), default=1)
	window = min(in_window, 2 * longest)

	kept = [extract_variants(variants.iloc[i:i + _FILTER_CHUNK], sequences,
		in_window=window, n_jobs=n_jobs).variants
		for i in range(0, max(len(variants), 1), _FILTER_CHUNK)]
	kept = pandas.concat(kept) if len(kept) > 1 else kept[0]

	chroms = kept["CHROM"].astype(str)
	starts = kept["POS"].to_numpy(numpy.int64) - in_window // 2 - 1
	inside = (starts >= 0) & (starts + in_window
		<= chroms.map(lengths).to_numpy(numpy.int64))
	if not inside.all():
		warnings.warn("Dropped {} of {} alternate alleles whose window runs "
			"off the chromosome.".format(int((~inside).sum()), len(kept)),
			RuntimeWarning, stacklevel=3)
	kept = kept[inside]

	shorter = kept["REF"].str.len() - kept["ALT"].str.len()
	scored = shorter.to_numpy(numpy.int64) < n_out
	if not scored.all():
		warnings.warn("Dropped {} of {} alternate alleles that delete as many "
			"positions as the model's output has, {}, or more.".format(
			int((~scored).sum()), len(kept), n_out), RuntimeWarning,
			stacklevel=3)
	return kept[scored].astype(dtypes)


def _logcounts(model, codes, group, in_torch=False):
	"""The model's log-count predictions for (N, length) codes, with all-zero
	control tracks.

	`in_torch` runs a model that `not_standard` returns None for in PyTorch
	operations, which do not have to be compiled for a new length."""

	device = codes.device
	X = (codes[:, None] == torch.arange(4, device=device, dtype=torch.uint8
		)[None, :, None]).to(model.iconv.weight.dtype)
	with torch.no_grad():
		if in_torch:
			y = logcounts(model, X)
		else:
			X_ctl = None
			if model.n_control_tracks > 0:
				X_ctl = X.new_zeros(len(X), model.n_control_tracks, X.shape[-1])
			y = model(X, X_ctl)[1]

	# A compiled model can write its next output over this one.
	return y.mean(dim=1) if group is None else y[:, group].clone()


def _exact(model, table, which, group, in_window, batch_size, device,
	progress=None):
	"""The effects of some variants of a chromosome, each from predictions for
	its two alleles.

	The two are predicted by the same operations, so that rounding they share
	cancels. Kernels that take sequences of any length are used for the models
	they support, unless a value overflows float16 or a kernel does not fit the
	GPU."""

	args = model, table, which, group, in_window, batch_size, device
	if exact_supports(model, device) is None:
		try:
			effects = _exact_in_kernels(*args, progress=progress)
			if bool(torch.isfinite(effects).all()):
				return effects
			if progress is not None:
				progress.update(-len(which))
		except OutOfResources:
			# Raised by the first batch, before `progress` has moved.
			pass
	return _exact_by_length(*args, progress=progress)


def _on_device(table, which, device):
	"""The positions, changes in length, alternate alleles and their lengths
	of some variants, and the codes of their chromosome."""

	starts, n_ref, n_alt, codes = (torch.from_numpy(a).to(device) for a in
		(table.starts[which], table.n_ref[which], table.n_alt[which],
		table.codes))
	alts = torch.from_numpy(table.genome.encode(table.alts[which],
		int(n_alt.max()))).to(device)
	return starts, n_alt - n_ref, alts, n_alt, codes


def _alternates(starts, shifts, alts, n_alt, codes, position):
	"""The characters at positions relative to each variant, with its alternate
	allele in place."""

	end = n_alt[:, None]
	allele = alts.gather(1, position.clamp(0, alts.shape[1] - 1).expand(
		len(starts), -1))
	X = codes[(starts[:, None] + torch.where(position < end, position,
		position - shifts[:, None])).clamp(0, len(codes) - 1)]
	return torch.where((position >= 0) & (position < end), allele, X)


def _exact_in_kernels(model, table, which, group, in_window, batch_size,
	device, progress=None):
	"""`_exact` with alternates of all lengths in the same batches."""

	predict = LogCounts(model, group, device)
	*variants, codes = _on_device(table, which, device)
	starts, shifts = variants[:2]
	position = torch.arange(in_window, device=device) - in_window // 2

	# Alleles at the same position share a reference.
	unique, rows = starts.unique(return_inverse=True)
	y_ref = torch.cat([predict(codes[some[:, None] + position],
		torch.full_like(some, in_window)) for some in unique.split(batch_size)
		])[rows]

	# In order of length, so that there is little to pad.
	y_alt = torch.empty_like(y_ref)
	for idxs in shifts.argsort(stable=True).split(batch_size):
		lengths = in_window + shifts[idxs]
		row = torch.arange(int(lengths[-1]), device=device)
		X = _alternates(*(v[idxs] for v in variants), codes,
			row - in_window // 2)
		X = torch.where(row < lengths[:, None], X, 4).to(torch.uint8)
		y_alt[idxs] = predict(X, lengths)
		if progress is not None:
			progress.update(len(idxs))
	return (y_alt - y_ref).cpu()


def _exact_by_length(model, table, which, group, in_window, batch_size, device,
	progress=None):
	"""`_exact` with alternates of one length in a batch.

	On a GPU, the model's kernels would be compiled for each length, so a model
	that `not_standard` returns None for predicts both alleles of an insertion
	or deletion in PyTorch operations."""

	*variants, codes = _on_device(table, which, device)
	starts, shifts = variants[:2]
	in_torch = device.type == "cuda" and not_standard(model) is None

	effects = torch.zeros(len(which), dtype=torch.float32, device=device)
	reference = torch.arange(in_window, device=device) - in_window // 2
	for shift in shifts.unique().tolist():
		position = torch.arange(in_window + shift, device=device
			) - in_window // 2
		for idxs in torch.where(shifts == shift)[0].split(batch_size):
			X = _alternates(*(v[idxs] for v in variants), codes, position)
			y_alt, y_ref = (_logcounts(model, x, group, in_torch and shift != 0)
				for x in (X, codes[starts[idxs, None] + reference]))
			effects[idxs] = (y_alt - y_ref).float()
			if progress is not None:
				progress.update(len(idxs))
	return effects.cpu()


def _batches(engine, table, which):
	"""Split some variants of a chromosome into batches of references."""

	if len(which) == 0:
		return

	positions = table.starts[which]
	lengths = [n for n in LENGTHS if n <= len(table.codes)
		and n > 2 * engine.edge]
	if len(lengths) == 0:
		raise ValueError("the model reaches too far for the references")

	packs = [(n, *engine.pack(positions, n, len(table.codes)))
		for n in lengths]
	length, starts, firsts = min(packs, key=lambda p: p[0] * len(p[1]))
	n_references = max(1, MAX_ROWS * 128 // (engine.C * length))

	i = 0
	while i < len(starts):
		j = i + 1
		while (j < len(starts) and j - i < n_references
				and firsts[j + 1] - firsts[i] <= engine.max_variants):
			j += 1
		yield length, starts[i:j], firsts[i:j + 1]
		i = j


def _run(engine, table, which, batch):
	"""The uncorrected effects and the features of a batch's variants."""

	length, starts, firsts = batch
	device = engine.device
	rows = which[firsts[0]:firsts[-1]]
	refs = numpy.repeat(numpy.arange(len(starts)), numpy.diff(firsts))
	n_ref, n_alt = table.n_ref[rows], table.n_alt[rows]
	data = numpy.stack([refs, table.starts[rows] - starts[refs], n_ref, n_alt],
		axis=1).astype(numpy.int32)
	if (data[:, 1].min() < engine.edge
			or data[:, 1].max() > length - engine.edge):
		raise ValueError("a variant is too close to the end of a chromosome")

	codes = numpy.stack([table.codes[s:s + length] for s in starts])
	single = (n_ref == 1) & (n_alt == 1)
	groups = [idxs for idxs in (numpy.flatnonzero(single),
		numpy.flatnonzero(~single)) if len(idxs) > 0]
	pairs = []
	for idxs in groups:
		width = 1 if single[idxs[0]] else max(2, int(n_alt[idxs].max()))
		alts = table.genome.encode(table.alts[rows[idxs]], width)
		pairs.append((torch.from_numpy(data[idxs]).to(device),
			torch.from_numpy(alts).to(device)))

	effects = torch.empty(len(rows), device=device)
	features = torch.empty(len(rows), 2 * len(engine.blocks), device=device)
	results = engine.run(torch.from_numpy(codes).to(device), pairs)
	for idxs, (y, f) in zip(groups, results):
		idxs = torch.from_numpy(idxs).to(device)
		effects[idxs], features[idxs] = y, f
	return effects.cpu(), features.cpu()


def _run_in_parts(engine, table, which, batch, halvings=0):
	"""`_run`, on halves of the batch when the GPU runs out of memory.

	`engine.halvings` remembers how often a batch had to be halved, so that the
	next one starts there. After `_MAX_HALVINGS` the error is raised."""

	length, starts, firsts = batch
	n = firsts[-1] - firsts[0]
	if halvings >= engine.halvings or n == 1:
		# The cache is emptied outside of the except clause, whose traceback
		# holds the tensors of the failed call.
		try:
			return _run(engine, table, which, batch)
		except torch.cuda.OutOfMemoryError:
			if n == 1 or halvings >= _MAX_HALVINGS:
				raise

		torch.cuda.empty_cache()
		engine.halvings = halvings + 1

	middle = len(starts) // 2
	halves = ((starts[:middle], firsts[:middle + 1]), (starts[middle:],
		firsts[middle:]))
	if middle == 0:
		cut = firsts[0] + n // 2
		halves = (starts, numpy.array([firsts[0], cut])), (starts,
			numpy.array([cut, firsts[1]]))

	parts = [_run_in_parts(engine, table, which, (length, *half), halvings + 1)
		for half in halves]
	return tuple(torch.cat(part) for part in zip(*parts))


def _fast_is_faster(exact, n_exact, fast, n_fast, device):
	"""Whether `n_fast` runs of one function take less time than `n_exact` of
	another. Each is timed after a run that can compile kernels."""

	seconds = []
	for function in exact, fast:
		function()
		torch.cuda.synchronize(device)
		began = time.perf_counter()
		function()
		torch.cuda.synchronize(device)
		seconds.append(time.perf_counter() - began)
	return seconds[1] * n_fast < seconds[0] * n_exact


def _fast(model, tables, group, in_window, batch_size, device, progress):
	"""The effects of every variant on the fast path, when it is the faster.

	A sample of the variants is scored exactly. Most of it fits the correction,
	and the rest measures the error. Raises when the error is too large.


	Returns
	-------
	effects: list of torch.Tensor or None
		The effects of the variants of each table, or None when the exact path
		is faster or there are too few variants that the engine scores.
	"""

	# Alleles that are long, or a reference with an unknown character, are left
	# to the exact path, as are variants near the end of a chromosome.
	engine = Engine(model, group, in_window, device)
	scored = []
	for table in tables:
		known = table.codes[table.starts] < 4
		scored.append(numpy.flatnonzero((table.n_ref <= MAX_ALLELE)
			& (table.n_alt <= MAX_ALLELE) & known
			& (table.starts >= engine.edge)
			& (table.starts < len(table.codes) - engine.edge)
			& (len(table.codes) >= LENGTHS[-1])))
	n = sum(len(which) for which in scored)
	if n < _FAST_MIN_VARIANTS:
		return None

	order = numpy.random.RandomState(0).permutation(n)[:_N_FIT + _N_CHECK]
	is_sampled = numpy.zeros(n, dtype=bool)
	is_sampled[order] = True
	is_check = numpy.zeros(n, dtype=bool)
	is_check[order[_N_FIT:]] = True
	offsets = numpy.cumsum([0] + [len(which) for which in scored])

	batches = [list(_batches(engine, table, which)) for table, which in
		zip(tables, scored)]
	largest = int(numpy.argmax([len(which) for which in scored]))
	table, which = tables[largest], scored[largest]
	some = which[numpy.linspace(0, len(which) - 1, min(len(which),
		_TRIAL_BATCHES * batch_size)).astype(int)]
	if not _fast_is_faster(lambda: _exact(model, table, some, group, in_window,
			batch_size, device), (n - len(order)) / len(some),
			lambda: _run_in_parts(engine, table, which, batches[largest][0]),
			sum(len(b) for b in batches), device):
		return None

	truth = torch.cat([_exact(model, table, which[is_sampled[a:b]], group,
		in_window, _EXACT_BATCH, device)
		for table, which, a, b in zip(tables, scored, offsets, offsets[1:])
		if is_sampled[a:b].any()]).double()

	effects, features = [], []
	for table, which, some in zip(tables, scored, batches):
		for batch in some:
			y, f = _run_in_parts(engine, table, which, batch)
			effects.append(y)
			features.append(f)
			progress.update(len(y))
	effects, features = torch.cat(effects), torch.cat(features)
	if not bool(torch.isfinite(effects).all() & torch.isfinite(features).all()):
		raise FloatingPointError("an effect is not finite")

	fits = torch.from_numpy(~is_check[is_sampled])
	A = features[torch.from_numpy(is_sampled)].double()
	residual = truth - effects[torch.from_numpy(is_sampled)].double()
	spread = A[fits].std(dim=0) + 1e-12
	Z = A[fits] / spread
	weights = torch.linalg.solve(Z.T @ Z + _RIDGE * torch.eye(Z.shape[1],
		dtype=Z.dtype), Z.T @ residual[fits]) / spread

	error = float((A[~fits] @ weights - residual[~fits]).norm()
		/ truth[~fits].norm())
	if not error <= _MAX_ERROR:
		raise ValueError("the effects of {} variants had a relative L2 "
			"distance of {:.3g} from the exact path's, more than the {:.3g} "
			"allowed".format(int((~fits).sum()), error, _MAX_ERROR))
	effects += features @ weights.float()

	results = []
	for table, which, a, b in zip(tables, scored, offsets, offsets[1:]):
		y = torch.zeros(len(table))
		y[torch.from_numpy(which)] = effects[a:b]
		rest = numpy.setdiff1d(numpy.arange(len(table)), which)
		if len(rest) > 0:
			y[torch.from_numpy(rest)] = _exact(model, table, rest, group,
				in_window, batch_size, device, progress=progress)
		results.append(y)
	return results


def variant_effect(model, variants, sequences, group=0, in_window=2114,
	batch_size=64, device=None, n_jobs=4, verbose=False, fast=True):
	"""The effects of variants on the log-counts that a model predicts.

	The effect of a variant is the predicted log-count of the sequence with the
	alternate allele less that of the sequence with the reference allele. The
	first base of REF is at position ``in_window // 2`` of the reference
	sequence, which is `in_window` long. The alternate sequence is the same
	stretch of the genome with ALT in place of REF, so an insertion makes it
	longer and a deletion makes it shorter, and both have the same flanks.
	`tangermeme.io.extract_variants` instead keeps the length, by moving the
	right end of the alternate sequence, so the two give different effects for
	insertions and deletions. Control tracks are all zeros. Autocasting is
	turned off, because half precision rounds the log-counts by more than the
	effects of many variants.

	There are two paths. The exact path makes both predictions for every
	variant. The fast path is an approximation for many variants that lie close
	together. It runs the model on long stretches of the reference that the
	variants share, and for each variant computes only the positions that it
	reaches. A variant changes every other position too, through the mean and
	variance that each block normalizes by. That part is estimated from the
	changes in those numbers, with a linear regression fitted for the model on
	2,048 of the variants, which are scored exactly.

	The fast path can be used on a GPU with Triton, when `fast` is True, `model`
	is a `Cherimoya` with float32 parameters, no hooks and no replaced modules,
	and there are at least 12,288 variants that it can score. It is used when it
	is the faster on a sample of the variants, so the path can differ between
	calls when the two take similar times. Another 1,024 variants are then
	scored exactly to measure its error, and when the relative L2 distance
	between the two paths' effects is above 0.25, or the fast path raises, a
	`RuntimeWarning` gives the reason and the exact path is used. The exact path
	also scores the variants that the fast path cannot: those with an allele
	above 50 bp or an unknown first base, and those near the end of a
	chromosome.

	On a GPU with Triton, the exact path has kernels of its own, which predict
	alternate sequences of different lengths in one batch and multiply in
	float16. They are used for a `Cherimoya` with float32 parameters, no hooks
	and no replaced modules, when its number of filters is a power of two from
	16 up and its number of hidden units a multiple of 32, and when they fit the
	GPU. Other models make the predictions themselves.


	Parameters
	----------
	model: cherimoya.Cherimoya
		The model. Its weights are not changed.

	variants: str, os.PathLike, or pandas.DataFrame
		The path to a VCF, or a DataFrame with the columns CHROM, POS, REF and
		ALT, where POS is the 1-based position of the first base of REF. A
		variant with several comma-separated alternate alleles gives a row for
		each. Alleles that `tangermeme.io.extract_variants` would drop are
		dropped, with a warning, as are deletions of as many positions as the
		model's output has.

	sequences: str, os.PathLike, pyfaidx.Fasta, or dict
		The path to a FASTA file, an open one, or a dictionary with the one-hot
		sequence of each chromosome, of shape (4, length).

	group: int or None, optional
		The index into ``model.signal_groups`` of the group to score, or None
		for the average over the groups' log-counts. Default is 0.

	in_window: int, optional
		The length of the reference sequence, longer than ``2 *
		model.trimming``. Default is 2114.

	batch_size: int, optional
		The number of variants per batch on the exact path. The fast path sizes
		its own batches, and halves them up to four times when the GPU runs
		out of memory. Default is 64.

	device: str or torch.device or None, optional
		The device to compute on. None means "cuda" when CUDA is available and
		"cpu" otherwise. Default is None.

	n_jobs: int, optional
		The number of threads that read a FASTA file to check REF. Default is
		4.

	verbose: bool, optional
		Whether to show a progress bar. Default is False.

	fast: bool, optional
		Whether to use the fast path where it applies and is faster. Default is
		True.


	Returns
	-------
	effects: torch.Tensor, shape=(n,)
		The effect of each alternate allele, on the CPU.

	variants: pandas.DataFrame, n rows
		The allele that each effect is for: the rows of the input that were
		kept, with a single allele in ALT and the index of the input.
	"""

	_check_model(model)
	if group is not None:
		_check_group(model, group)
	if in_window <= 2 * model.trimming:
		raise ValueError("in_window must be longer than {}, twice the model's "
			"trimming, got {}".format(2 * model.trimming, in_window))
	if isinstance(sequences, Mapping):
		sequences = {str(name): x for name, x in sequences.items()}
	if device is None:
		device = "cuda" if torch.cuda.is_available() else "cpu"
	device = torch.device(device)

	opened = contextlib.nullcontext(sequences)
	if isinstance(sequences, (str, os.PathLike)):
		opened = pyfaidx.Fasta(os.fspath(sequences))

	if device.type == "cuda" and device.index is None:
		device = torch.device("cuda", torch.cuda.current_device())

	with (opened as opened, _running_on(device),
			_preserve_model_state(model, device), torch.autocast(device.type,
			enabled=False), _without_tf32()):
		if isinstance(opened, pyfaidx.Fasta):
			lengths = {name: len(opened[name]) for name in opened.keys()}
		else:
			lengths = {name: x.shape[-1] for name, x in opened.items()}

		kept = _kept_variants(variants, sequences, lengths, in_window,
			in_window - 2 * model.trimming, n_jobs)
		effects = torch.zeros(len(kept))
		if len(kept) == 0:
			return VariantEffectResult(effects, kept)

		genome = _Genome(opened)
		chroms = kept["CHROM"].astype(str).to_numpy()
		starts = kept["POS"].to_numpy(numpy.int64) - 1
		refs, alts = (kept[name].astype(str).to_numpy(dtype=object)
			for name in ("REF", "ALT"))
		tables = [_Table(genome, name, rows, starts[rows], refs[rows],
			alts[rows]) for name, rows in pandas.Series(range(len(kept))
			).groupby(chroms, sort=False).indices.items()]

		result = None
		with tqdm(total=len(kept), disable=not verbose) as progress:
			if fast and supports(model, in_window, device) is None:
				try:
					result = _fast(model, tables, group, in_window, batch_size,
						device, progress)
				except Exception as exc:
					warnings.warn("variant_effect is using the exact path "
						"because the fast path raised {}: {}. Pass fast=False "
						"to skip the fast path.".format(type(exc).__name__,
						str(exc).strip().split("\n")[0]), RuntimeWarning,
						stacklevel=2)
					progress.reset()

			if result is None:
				result = [_exact(model, table, numpy.arange(len(table)), group,
					in_window, batch_size, device, progress=progress)
					for table in tables]

		for table, y in zip(tables, result):
			effects[torch.from_numpy(table.rows)] = y
	return VariantEffectResult(effects, kept)
