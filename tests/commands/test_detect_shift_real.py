"""`cherimoya detect-shift` on real files from the genomics test suite.

Skipped unless the test suite (`CHERIMOYA_TESTDATA`, default
~/datasets/testdata) and an hg38 FASTA (`CHERIMOYA_HG38`) are present.

Raw BAMs straight from the aligner carry no shift. The ATAC-seq fragment
files come from Chromap/ENCODE-style, 10x scATAC and 10x multiome pipelines,
which the test suite documents as +4/-5. No real DNase-seq file shifted 0/+1
is in the test suite, so that state is made by shifting real raw reads.
"""

import os

import pysam
import pytest

from cherimoya_cli.commands import detect_shift

DATA = os.path.expanduser(os.environ.get("CHERIMOYA_TESTDATA",
	"~/datasets/testdata"))
FASTA = os.path.expanduser(os.environ.get("CHERIMOYA_HG38",
	"~/common/GRCh38_no_alt_analysis_set_GCA_000001405.15.fa"))

pytestmark = pytest.mark.skipif(
	not (os.path.isdir(DATA) and os.path.exists(FASTA)),
	reason="needs the genomics test suite and an hg38 FASTA")

ATAC_BAM = "atac/large/atac_large_K562_hg38_PE.bam"
ATAC_SE_BAM = "atac/large/atac_large_A549_hg38_SE51.bam"
DNASE_BAMS = ["GM12878_hg38_SE36", "HepG2_hg38_SE20", "K562_hg38_SE36",
	"heart_hg38_SE36", "K562_hg38_PE36", "SJSA1_hg38_PE36", "T-cell_hg38_PE76"]
FRAGMENTS = [
	"atac/large/atac_large_K562_hg38_PE.fragments.tsv.gz",
	"atac/large/atac_large_HCT116_hg38_PE101.fragments.tsv.gz",
	"atac/large/atac_large_dendritic-cell_hg38_PE50.fragments.tsv.gz",
	"atac/large/atac_large_foreskin-keratinocyte_hg38_PE76.fragments.tsv.gz",
	"atac/large/atac_large_heart-left-ventricle_hg38_PE101.fragments.tsv.gz",
	"scatac-seq/large/scatac-seq_large_PBMC_hg38_PE_fragments.tsv.gz",
	"multiome/large/multiome_large_PBMC-granulocyte-sorted_hg38_ARC_atac_fragments.tsv.gz"]


def _measure(path, assay="atac"):
	result, message = detect_shift.detect(path, FASTA, assay, "chr1",
		2000000, 20)
	assert result is not None, message
	return result


def _shifted(src, dst, pos, neg):
	with pysam.AlignmentFile(src) as inp:
		with pysam.AlignmentFile(dst, "wb", template=inp) as out:
			for read in inp.fetch("chr1"):
				if not read.is_unmapped:
					read.reference_start += neg if read.is_reverse else pos
					out.write(read)
	return dst


@pytest.mark.parametrize("name", [ATAC_BAM, ATAC_SE_BAM])
def test_raw_atac_bam(name):
	result = _measure(os.path.join(DATA, name))
	assert (result["verdict"], result["net_shift"]) == ("none", 0)


@pytest.mark.parametrize("name", DNASE_BAMS)
def test_raw_dnase_bam(name):
	path = os.path.join(DATA, "dnase/large/dnase_large_{}.bam".format(name))
	result = _measure(path, "dnase")
	assert (result["verdict"], result["net_shift"]) == ("none", 0)


@pytest.mark.parametrize("name", FRAGMENTS)
def test_real_shifted_atac_fragments(name):
	result = _measure(os.path.join(DATA, name))
	assert (result["verdict"], result["net_shift"]) == ("+4/-5", -1)
	assert (result["start_axis"], result["end_axis"]) == (0, 1)


@pytest.mark.parametrize("pos,neg,verdict", [(4, -4, "+4/-4"), (4, -5, "+4/-5")])
def test_shifted_real_atac_reads(tmp_path, pos, neg, verdict):
	path = _shifted(os.path.join(DATA, ATAC_BAM), str(tmp_path / "a.bam"),
		pos, neg)
	result = _measure(path)
	assert (result["verdict"], result["net_shift"]) == (verdict, pos + neg)


@pytest.mark.parametrize("name", ["GM12878_hg38_SE36", "K562_hg38_PE36"])
def test_shifted_real_dnase_reads(tmp_path, name):
	src = os.path.join(DATA, "dnase/large/dnase_large_{}.bam".format(name))
	result = _measure(_shifted(src, str(tmp_path / "d.bam"), 0, 1), "dnase")
	assert (result["verdict"], result["net_shift"]) == ("0/+1", 1)
