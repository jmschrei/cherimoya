"""Tests for `cherimoya detect-shift` on small synthetic files.

A random chr1 gets a sequence bias, reads are placed on it, and the file is
rewritten with a known shift, so every expected value is known. Two biases:

* ATAC-like: a reverse-complement-symmetric motif whose centre base is at
  start + 4 of a plus-strand read and at (last base) - 4 of a minus-strand
  read, the geometry of unshifted Tn5 reads, so the symmetry axes are
  (+4, -4) before any shift.
* DNase-like: a motif that is not symmetric, at the 5' end of every read in
  read orientation, so the axes are inconclusive but the two strands line
  up (strand offset 0) before any shift.

A shift is the `-ps`/`-ns` of `figwig bam2bw`: a plus-strand read's start
moves by `pos_shift` and a minus-strand read's end by `neg_shift`.
"""

import argparse
import gzip
import json
import random

import pysam
import pytest

from cherimoya_cli.__main__ import _setup_parsers
from cherimoya_cli.commands import detect_shift
from cherimoya_cli.defaults import default_detect_shift_parameters

LENGTH = 400000
READ = 36
COMPLEMENT = str.maketrans("ACGT", "TGCA")

# Left half, centre base, reverse complement of the left half.
PALINDROME = "ACGTAC" + "A" + "ACGTAC".translate(COMPLEMENT)[::-1]
ASYMMETRIC = "AAAGCTTCCG"


def _reverse_complement(sequence):
	return sequence.translate(COMPLEMENT)[::-1]


def _genome(motifs):
	"""Random chr1 with each (position, sequence) of `motifs` written in."""

	rng = random.Random(0)
	genome = [rng.choice("ACGT") for _ in range(LENGTH)]
	for position, sequence in motifs:
		genome[position:position + len(sequence)] = sequence
	return "".join(genome)


def _atac_fragments():
	"""(start, end) of 5000 unshifted fragments between palindrome sites."""

	rng = random.Random(1)
	sites = [1000 + 60 * i for i in range(6000)]
	genome = _genome([(p, PALINDROME) for p in sites])
	fragments = []
	for _ in range(5000):
		i = rng.randrange(len(sites) - 5)
		j = i + rng.randint(1, 4)
		# The motif's centre base is at +6; Tn5 centres sit 4 from the ends.
		fragments.append((sites[i] + 6 - 4, sites[j] + 6 + 5))
	return genome, fragments


def _dnase_fragments():
	"""(start, end) of 5000 unshifted fragments: the motif starts every plus
	read and, reverse complemented, ends every minus read."""

	rng = random.Random(2)
	n = len(ASYMMETRIC)
	left = [1000 + 80 * i for i in range(4000)]
	right = [1040 + 80 * i for i in range(4000)]
	genome = _genome([(p, ASYMMETRIC) for p in left] +
		[(p, _reverse_complement(ASYMMETRIC)) for p in right])
	fragments = []
	for _ in range(5000):
		i = rng.randrange(len(left) - 5)
		j = i + rng.randint(0, 4)
		fragments.append((left[i], right[j] + n))
	return genome, fragments


@pytest.fixture(scope="module")
def atac(tmp_path_factory):
	return _write_fasta(tmp_path_factory.mktemp("atac"), *_atac_fragments())


@pytest.fixture(scope="module")
def dnase(tmp_path_factory):
	return _write_fasta(tmp_path_factory.mktemp("dnase"), *_dnase_fragments())


def _write_fasta(directory, genome, fragments):
	path = str(directory / "genome.fa")
	with open(path, "w") as handle:
		handle.write(">chr1\n" + genome + "\n")
	pysam.faidx(path)
	return directory, path, genome, fragments


def _write_bam(path, genome, fragments, pos_shift=0, neg_shift=0):
	header = {"HD": {"VN": "1.6", "SO": "coordinate"},
		"SQ": [{"SN": "chr1", "LN": LENGTH}]}
	records = []
	for index, (start, end) in enumerate(fragments):
		plus, minus = start + pos_shift, end + neg_shift - READ
		for position, mate, flag, sign in ((plus, minus, 99, 1),
				(minus, plus, 147, -1)):
			read = pysam.AlignedSegment()
			read.query_name = "r{}".format(index)
			read.query_sequence = genome[position:position + READ]
			read.flag = flag
			read.reference_id = 0
			read.reference_start = position
			read.mapping_quality = 60
			read.cigartuples = [(0, READ)]
			read.next_reference_id = 0
			read.next_reference_start = mate
			read.template_length = sign * (end + neg_shift - plus)
			records.append(read)
	records.sort(key=lambda r: r.reference_start)
	with pysam.AlignmentFile(path, "wb", header=header) as handle:
		for read in records:
			handle.write(read)
	return path


def _write_fragments(path, fragments, a=0, b=0, gzipped=False):
	"""A fragment file shifted `a` at the start and `b` at the end from the
	raw ends (start + a, end - b)."""

	opener = gzip.open if gzipped else open
	with opener(path, "wt") as handle:
		for start, end in sorted(fragments):
			handle.write("chr1\t{}\t{}\tcell\t1\n".format(start + a, end - b))
	return path


def _measure(path, fasta, assay="atac", **kwargs):
	params = dict(chrom=None, max_reads=2000000, window=20)
	params.update(kwargs)
	result, message = detect_shift.detect(path, fasta, assay, params["chrom"],
		params["max_reads"], params["window"])
	assert result is not None, message
	return result


@pytest.mark.parametrize("pos,neg,verdict", [
	(0, 0, "none"), (4, -4, "+4/-4"), (4, -5, "+4/-5"), (2, -6, "inconclusive")])
def test_atac_bam(atac, pos, neg, verdict):
	directory, fasta, genome, fragments = atac
	path = _write_bam(str(directory / "a_{}_{}.bam".format(pos, neg)),
		genome, fragments, pos, neg)
	result = _measure(path, fasta)
	assert result["verdict"] == verdict
	assert result["net_shift"] == pos + neg
	assert (result["start_axis"], result["end_axis"]) == (4 - pos, -4 - neg)


@pytest.mark.parametrize("a,b,verdict", [
	(0, 0, "none"), (4, 4, "+4/-4"), (4, 5, "+4/-5")])
@pytest.mark.parametrize("gzipped", [False, True])
def test_atac_fragments(atac, a, b, verdict, gzipped):
	directory, fasta, genome, fragments = atac
	path = _write_fragments(str(directory / "f_{}_{}_{}.tsv{}".format(
		a, b, gzipped, ".gz" if gzipped else "")), fragments, a, b, gzipped)
	result = _measure(path, fasta)
	assert result["verdict"] == verdict
	assert result["net_shift"] == a - b


@pytest.mark.parametrize("pos,neg,verdict", [
	(0, 0, "none"), (0, 1, "0/+1"), (0, -1, "inconclusive"),
	(0, 2, "inconclusive"), (2, -2, "none"),
	# The sum does not say which strand moved, so these read as the state
	# with the same sum.
	(1, 0, "0/+1"), (4, -4, "none")])
def test_dnase_bam(dnase, pos, neg, verdict):
	directory, fasta, genome, fragments = dnase
	path = _write_bam(str(directory / "d_{}_{}.bam".format(pos, neg)),
		genome, fragments, pos, neg)
	result = _measure(path, fasta, assay="dnase")
	assert result["verdict"] == verdict
	assert result["net_shift"] == pos + neg


def test_dnase_bias_has_no_axes(dnase):
	directory, fasta, genome, fragments = dnase
	path = _write_bam(str(directory / "d_axes.bam"), genome, fragments)
	assert _measure(path, fasta)["verdict"] == "inconclusive"


def test_chrom_and_max_reads(atac):
	directory, fasta, genome, fragments = atac
	path = _write_bam(str(directory / "a_cap.bam"), genome, fragments)
	assert _measure(path, fasta, chrom="chr1")["chrom"] == "chr1"
	capped = _measure(path, fasta, max_reads=2000)
	assert capped["n_fragments"] == 2000


def test_too_few_reads(atac):
	directory, fasta, genome, fragments = atac
	path = _write_bam(str(directory / "few.bam"), genome, fragments[:200])
	result, message = detect_shift.detect(path, fasta, "atac", None, 2000000, 20)
	assert result is None
	assert "fewer than 1,000" in message


def test_unreadable_formats(atac, tmp_path):
	directory, fasta, genome, fragments = atac
	result, message = detect_shift.detect(str(tmp_path / "x.sam"), fasta,
		"atac", None, 2000000, 20)
	assert result is None and "BAM" in message


def test_missing_contig(atac):
	directory, fasta, genome, fragments = atac
	path = _write_bam(str(directory / "contig.bam"), genome, fragments)
	result, message = detect_shift.detect(path, fasta, "atac", "chrZ", 2000000, 20)
	assert result is None


def test_run_prints_json_and_exits(atac, capsys):
	directory, fasta, genome, fragments = atac
	good = _write_bam(str(directory / "run_good.bam"), genome, fragments)
	args = _setup_parsers().parse_args(["detect-shift", "-i", good, "-s", fasta])
	detect_shift.run(args)
	result = json.loads(capsys.readouterr().out)
	assert result["verdict"] == "none"
	for key in ("start_axis", "end_axis", "start_axis_margin",
			"end_axis_margin", "strand_offset", "net_shift", "evidence"):
		assert key in result

	odd = _write_bam(str(directory / "run_odd.bam"), genome, fragments, 2, -6)
	args = _setup_parsers().parse_args(["detect-shift", "-i", odd, "-s", fasta])
	with pytest.raises(SystemExit) as info:
		detect_shift.run(args)
	assert info.value.code == 1

	args = _setup_parsers().parse_args(["detect-shift", "-i",
		str(directory / "none.sam"), "-s", fasta])
	with pytest.raises(SystemExit) as info:
		detect_shift.run(args)
	assert info.value.code == 2


def test_parser_surface():
	parser = _setup_parsers()
	args = parser.parse_args(["detect-shift", "-i", "x.bam", "-s", "g.fa"])
	assert (args.assay, args.chrom, args.max_reads, args.window) == (
		default_detect_shift_parameters["assay"],
		default_detect_shift_parameters["chrom"],
		default_detect_shift_parameters["max_reads"],
		default_detect_shift_parameters["window"])
	with pytest.raises(SystemExit):
		parser.parse_args(["detect-shift", "-s", "g.fa"])
	with pytest.raises(SystemExit):
		parser.parse_args(["detect-shift", "-i", "x.bam"])
	with pytest.raises(SystemExit):
		parser.parse_args(["detect-shift", "-i", "x.bam", "-s", "g.fa",
			"-a", "chip"])
