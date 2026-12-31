# cherimoya_cli checks
# Author: Jacob Schreiber <jmschreiber91@gmail.com>

"""
Checks of a command's settings and inputs that run before its slow parts.

Those that read a file leave files that are missing or remote to the code
that uses them.
"""

import itertools
import os
import shutil
import sys
import warnings


def _is_remote(path):
	return path.startswith(("http://", "https://", "gs://", "s3://"))


def _local_files(paths):
	if paths is None:
		return []
	if isinstance(paths, str):
		paths = [paths]
	return [path for path in paths if os.path.isfile(path)]


def _has_gpu():
	import torch

	return torch.cuda.is_available()


def check_device(device):
	"""Raise an error if `device` is a GPU and there is none."""

	if str(device).startswith("cuda") and not _has_gpu():
		raise RuntimeError("`device` is {!r}, but PyTorch finds no GPU. Run on "
			"a machine with a GPU, or set `device` to \"cpu\".".format(device))


def check_tools(names):
	"""Raise an error that names each command-line tool that is not found.

	The tools are installed next to Python, a folder that is not on the PATH
	when an environment's `cherimoya` is run without activating it."""

	folder = os.path.dirname(sys.executable)
	paths = os.environ.get("PATH", "").split(os.pathsep)
	if folder not in paths:
		os.environ["PATH"] = os.pathsep.join(paths + [folder])

	missing = [name for name in names if shutil.which(name) is None]
	if missing:
		raise FileNotFoundError("The pipeline runs {}, which {} not installed."
			.format(" and ".join("`{}`".format(name) for name in missing),
				"is" if len(missing) == 1 else "are"))


def check_given(parameters, *keys):
	"""Raise an error if a key that the command cannot do without is null or an
	empty list."""

	for key in keys:
		if parameters[key] in (None, []):
			raise ValueError("`{}` must be given.".format(key))


def check_splits(parameters):
	"""Raise an error if a chromosome is in two splits, which would score the
	model on data it was trained on or selected with."""

	splits = {name: parameters[name] or [] for name in ("training_chroms",
		"validation_chroms", "test_chroms")}
	for (a, chroms_a), (b, chroms_b) in itertools.combinations(splits.items(), 2):
		shared = sorted(set(chroms_a) & set(chroms_b))
		if shared:
			raise ValueError("{} and {} share {}. Give each chromosome to at "
				"most one split, or set test_chroms to null to skip the test "
				"evaluation.".format(a, b, shared))


def check_windows(in_window, out_window):
	"""Raise an error unless a model can be trimmed from one window to the
	other."""

	if out_window > in_window or (in_window - out_window) % 2 != 0:
		raise ValueError("`in_window` ({}) must be `out_window` ({}) plus an "
			"even number, since a model trims both ends alike.".format(
				in_window, out_window))


def _bed_chroms(path, summits):
	"""The chromosome of each interval of a BED file, as strings. A file with
	no intervals gives none."""

	import pandas

	from tangermeme.io import _read_bed

	columns = [0, 1, 2] + ([9] if summits else [])
	names = ["chrom", "start", "end"] + (["summit"] if summits else [])
	try:
		loci = _read_bed(path, columns, names)
	except pandas.errors.EmptyDataError:
		return pandas.Series(dtype=str)
	except (ValueError, pandas.errors.ParserError):
		raise ValueError("{} is not a BED file with at least {} tab-separated "
			"columns{}.".format(path, columns[-1] + 1, ", the last of them the "
				"summits that `summits` asks for" if summits else "")) from None

	for name in names[1:]:
		if len(loci) > 0 and not pandas.api.types.is_integer_dtype(loci[name]):
			raise ValueError("{} has a line whose {} is not a whole number, "
				"such as a line of column names.".format(path, name))

	return loci["chrom"].astype(str)


def check_loci(loci, sequences, splits=None, summits=False, all_chroms=False,
	allow_empty=False):
	"""Check that BED files can be read and have loci where they are needed.

	Loci in files that are missing or remote are not seen, so with one of those
	the loci of the others need not be on any chromosome in particular.


	Parameters
	----------
	loci: str, list of str or None
		The BED files.

	sequences: str
		The FASTA file.

	splits: dict or None, optional
		For the name of each setting that chooses chromosomes, its value.

	summits: bool, optional
		Whether the tenth column is read.

	all_chroms: bool, optional
		Whether every chromosome of the loci must be in the FASTA file, rather
		than any.

	allow_empty: bool, optional
		Whether the files may have no loci at all.
	"""

	import numpy
	import pandas
	import pyfaidx

	loci = [loci] if isinstance(loci, str) else loci or []
	files = _local_files(loci)
	has_all = len(files) == len(loci)
	has_fasta = len(_local_files(sequences)) > 0
	if len(files) == 0 or not (has_fasta or _is_remote(sequences)):
		return

	chroms = pandas.concat([_bed_chroms(path, summits) for path in files])
	found = list(pandas.unique(chroms))
	label = ", ".join(files)
	if len(found) == 0:
		if has_all and not allow_empty:
			raise ValueError("{} has no loci.".format(label))
		return

	if has_fasta:
		with pyfaidx.Fasta(sequences) as fasta:
			names = list(fasta.keys())

		absent = [chrom for chrom in found if chrom not in names]
		if (has_all and len(absent) == len(found)) or (all_chroms and absent):
			raise ValueError("{} has loci on {}, which {} does not have. Its "
				"sequences are named {}.".format(label, _first(absent),
					sequences, _first(names)))

	for name, wanted in (splits or {}).items():
		if has_all and wanted is not None and not numpy.isin(chroms,
			[str(chrom) for chrom in wanted]).any():
			raise ValueError("No locus of {} is on the chromosomes of `{}`, {}. "
				"The loci are on {}.".format(label, name, _first(wanted),
					_first(found)))


def _first(names, n=5):
	names = [str(name) for name in names]
	return ", ".join(names[:n]) + (", ..." if len(names) > n else "")


def check_genome(signals, sequences, chroms):
	"""Warn if a bigWig gives a chromosome another length than the FASTA file
	does, as one for another genome build would.


	Parameters
	----------
	signals: list of str or None
		The signals and controls. Those that are not bigWigs are not checked.

	sequences: str
		The FASTA file.

	chroms: list or None
		The chromosomes to compare. None is all of them.
	"""

	import pyfaidx

	from figwig import BigWigReader

	paths = [path for path in _local_files(signals)
		if path.lower().endswith((".bw", ".bigwig"))]
	if len(paths) == 0 or not _local_files(sequences):
		return

	with pyfaidx.Fasta(sequences) as fasta:
		names = fasta.keys() if chroms is None else [str(c) for c in chroms]
		lengths = {name: len(fasta[name]) for name in names if name in fasta}

	for path in paths:
		sizes = BigWigReader(path).chrom_sizes
		for name, length in lengths.items():
			if name in sizes and sizes[name] != length:
				warnings.warn("{} is {:,} bp long in {} and {:,} bp in {}. Are "
					"they for the same genome build?".format(name, sizes[name],
						path, length, sequences))
				break
