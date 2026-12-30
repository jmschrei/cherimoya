# cherimoya_cli detect-shift command
# Author: Jacob Schreiber <jmschreiber91@gmail.com>

"""Measure the read shift a BAM or fragment file already carries.

Two measurements are made from the base composition around plus-strand
read starts and minus-strand read ends (a fragment file's starts and
ends), and both are reported.

The symmetry axes need a bias that is symmetric about its centre, as
Tn5's is. Each end's profile is scored for reverse-complement symmetry
about every candidate base, and the best axis is the offset from the
start (plus strand) or from the last covered base (minus strand).
Unshifted ATAC-seq reads give axes (+4, -4), reads shifted +4/-5 give (0,
+1) and reads shifted +4/-4 give (0, 0).

The strand offset needs no symmetry. It finds the offset ``d`` at which
the profile around plus-strand starts matches the reverse complement of the
profile around minus-strand ends. A file shifted ``pos_shift`` on the plus
strand and ``neg_shift`` on the minus strand (the ``-ps`` and ``-ns`` of
``figwig bam2bw``) has ``d = -(pos_shift + neg_shift)`` when raw reads have
``d = 0``, so ``net_shift = -d`` is ``pos_shift + neg_shift``. The sum does
not say which strand moved.

``assay='atac'`` takes the verdict from the axes and ``assay='dnase'`` from
the strand offset. The measurements are always in the output.
"""

import sys
import json
import gzip
import zlib

import numpy
import pysam

CODE = {"A": 0, "C": 1, "G": 2, "T": 3}
COMP = numpy.array([3, 2, 1, 0])

# Reads needed on a contig before it is used, and the minimum margin (the
# next best score over the best) for an axis and for the strand offset. The
# strand offset's is set between ChIP-seq BAMs (about 3) and raw or shifted
# ATAC-seq and DNase-seq files (6.8 and above); neither is calibrated beyond
# the files they were set on.
MIN_READS = 1000
AXIS_MARGIN = 1.5
STRAND_MARGIN = 5.0

ATAC_STATES = {"+4/-5": (0, 1), "+4/-4": (0, 0), "none": (4, -4)}
DNASE_STATES = {0: "none", -1: "0/+1"}


def _open_text(path):
	with open(path, "rb") as handle:
		magic = handle.read(2)
	if magic == b"\x1f\x8b":
		return gzip.open(path, "rt")
	return open(path, "rt")


def _fragment_records(path):
	with _open_text(path) as handle:
		for line in handle:
			if line.startswith("#") or not line.strip():
				continue
			parts = line.split("\t")
			start, end = int(parts[1]), int(parts[2])
			yield parts[0], start, end, end - start


def _bam_records(path):
	with pysam.AlignmentFile(path, "rb") as bam:
		for read in bam.fetch(until_eof=True):
			if read.is_unmapped or read.is_secondary or read.is_supplementary:
				continue
			if read.is_reverse:
				yield read.reference_name, None, read.reference_end, None
			else:
				length = None
				if read.is_proper_pair and read.template_length > 0:
					length = read.template_length
				yield read.reference_name, read.reference_start, None, length


def _collect(records, chrom, limit):
	"""Starts, ends and lengths on one contig: `chrom` if given, else the
	first with MIN_READS starts. The records are in contig order."""

	starts, ends, lengths = [], [], []
	current = None
	for name, start, end, length in records:
		if name != current:
			if len(starts) >= (MIN_READS if chrom is None else 1):
				break
			current, starts, ends, lengths = name, [], [], []
		if chrom is not None and name != chrom:
			continue
		if start is not None:
			starts.append(start)
		if end is not None:
			ends.append(end)
		if length is not None:
			lengths.append(length)
		if len(starts) >= limit:
			break
	return (chrom or current, numpy.array(starts), numpy.array(ends),
		numpy.array(lengths))


def _encode(sequence):
	arr = numpy.frombuffer(sequence.upper().encode(), dtype="S1")
	out = numpy.full(len(arr), 4, dtype=numpy.int8)
	for base, code in CODE.items():
		out[arr == base.encode()] = code
	return out


def _profile(seq, anchors, window):
	"""Base frequencies at every offset in +-window around each anchor."""

	anchors = anchors[(anchors > window + 10) & (anchors < len(seq) - window - 10)]
	idx = anchors[:, None] + numpy.arange(-window, window + 1)[None, :]
	sub = seq[idx]
	sub = sub[(sub != 4).all(axis=1)]
	probs = numpy.zeros((2 * window + 1, 4))
	for base in range(4):
		probs[:, base] = (sub == base).sum(axis=0)
	probs /= numpy.maximum(probs.sum(axis=1, keepdims=True), 1)
	return probs, len(sub)


def _symmetry_error(probs, centre, depth=8):
	window = (probs.shape[0] - 1) // 2
	err = 0.0
	for d in range(1, depth + 1):
		i, j = window + centre + d, window + centre - d
		if i < 0 or j < 0 or i >= probs.shape[0] or j >= probs.shape[0]:
			return float("nan")
		err += numpy.abs(probs[i] - probs[j][COMP]).sum()
	return err / depth


def _strand_offsets(p_start, p_end, depth=8, span=6):
	"""Mean absolute difference between the start profile and the reverse
	complement of the end profile, for each offset d of the end profile."""

	window = (p_start.shape[0] - 1) // 2
	scores = {}
	for d in range(-span, span + 1):
		err = 0.0
		for o in range(-depth, depth + 1):
			err += numpy.abs(p_start[window + o] - p_end[window - o + d][COMP]).sum()
		scores[d] = err / (2 * depth + 1)
	return scores


def _margin(scores, best):
	others = [v for k, v in scores.items() if k != best and v == v]
	return (min(others) / scores[best]) if scores[best] > 0 and others else 0


def detect(path, fasta, assay, chrom, max_reads, window):
	"""(result, message): the measurements as a dict and None, or None and
	why they could not be made."""

	if path.endswith((".sam", ".cram")):
		return None, "{} is not a BAM or fragment file; convert it to BAM.".format(path)
	records = _bam_records(path) if path.endswith(".bam") else _fragment_records(path)
	chrom, starts, ends, lengths = _collect(records, chrom, max_reads)
	if chrom is None or len(starts) < MIN_READS or len(ends) < MIN_READS:
		return None, "fewer than {:,} starts or ends on {}.".format(MIN_READS, chrom)

	reference = pysam.FastaFile(fasta)
	if chrom in reference.references:
		name = chrom
	else:
		name = {"chrMT": "chrM", "chrM": "chrMT", "MT": "chrM"}.get(chrom)
		if name not in reference.references:
			return None, "{} is not in {}.".format(chrom, fasta)
	seq = _encode(reference.fetch(name))

	# Ends are half-open, so the last covered base is end - 1.
	p_start, n_start = _profile(seq, starts, window)
	p_end, n_end = _profile(seq, ends - 1, window)
	start_scores = {c: _symmetry_error(p_start, c) for c in range(-9, 10)}
	end_scores = {c: _symmetry_error(p_end, c) for c in range(-9, 10)}
	best_start = min(start_scores, key=start_scores.get)
	best_end = min(end_scores, key=end_scores.get)
	start_margin = _margin(start_scores, best_start)
	end_margin = _margin(end_scores, best_end)

	offset_scores = _strand_offsets(p_start, p_end)
	offset = min(offset_scores, key=offset_scores.get)
	offset_margin = _margin(offset_scores, offset)

	verdict = "inconclusive"
	if assay == "dnase":
		if offset_margin >= STRAND_MARGIN:
			verdict = DNASE_STATES.get(offset, "inconclusive")
	elif min(start_margin, end_margin) >= AXIS_MARGIN:
		for state, axes in ATAC_STATES.items():
			if (best_start, best_end) == axes:
				verdict = state

	in_range = (lengths > 100) & (lengths < 300)
	mode_length = int(numpy.bincount(lengths[in_range]).argmax()) if in_range.any() else None
	min_start = int(starts.min())

	return {"verdict": verdict, "assay": assay, "chrom": chrom,
		"n_fragments": int(len(starts)),
		"n_start_windows": n_start, "n_end_windows": n_end,
		"start_axis": best_start, "end_axis": best_end,
		"start_axis_margin": round(start_margin, 2),
		"end_axis_margin": round(end_margin, 2),
		"start_scores": {str(k): round(v, 4) for k, v in start_scores.items()},
		"end_scores": {str(k): round(v, 4) for k, v in end_scores.items()},
		"strand_offset": offset, "net_shift": -offset,
		"strand_offset_margin": round(offset_margin, 2),
		"strand_scores": {str(k): round(v, 4) for k, v in offset_scores.items()},
		"min_start": min_start, "mononucleosome_mode_bp": mode_length,
		"evidence": ("measured: symmetry axis at %+d from the start and %+d "
			"from the last covered base on %s (n=%d starts; unshifted ATAC-seq "
			"gives +4 and -4, +4/-5 gives 0 and +1); strand offset %+d (net "
			"shift %+d, margin %.2f); min start %d; mononucleosome mode %s bp"
			% (best_start, best_end, chrom, len(starts), offset, -offset,
				offset_margin, min_start, mode_length))}, None


def run(args):
	try:
		result, message = detect(args.input, args.sequences, args.assay,
			args.chrom, args.max_reads, args.window)
	except (OSError, EOFError, zlib.error, ValueError, IndexError) as error:
		# An exit code of 1 means that the measurement was inconclusive.
		result, message = None, "{}: {}".format(type(error).__name__, error)
	if result is None:
		sys.stderr.write(message + "\n")
		sys.exit(2)

	print(json.dumps(result, indent=2))
	if result["verdict"] == "inconclusive":
		sys.exit(1)
