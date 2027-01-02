"""Tests that every part of a pipeline JSON reaches the step it is for: a
section with some of its keys, null, the seed and lists of files."""

import json

from unittest import mock

import numpy
import pytest

from cherimoya_cli.__main__ import _setup_parsers
from cherimoya_cli.commands import negatives
from cherimoya_cli.defaults import default_attribute_parameters
from cherimoya_cli.defaults import default_fit_parameters
from cherimoya_cli.utils import merge_parameters


STEPS = ("negatives", "fit", "attribute", "seqlets", "marginalize")


def _step(tmp_path, step, defaults=None):
	path = str(tmp_path / "demo.{}.json".format(step))
	if defaults is not None:
		return merge_parameters(path, defaults)
	with open(path) as infile:
		return json.load(infile)


def _run_mocked(run_pipeline, **kwargs):
	"""Run every step as a mock; return the `negatives` mock and the
	commands."""

	def write_an_annotation(command, stdout=None, **kwargs):
		if stdout is not None:
			stdout.write("chr1\t0\t5\tmotif\n")

	with mock.patch("subprocess.run", side_effect=write_an_annotation
			) as commands:
		patches = {step: mock.patch("cherimoya_cli.commands.{}.run".format(
			step)) for step in STEPS}
		mocks = {step: patch.start() for step, patch in patches.items()}
		try:
			run_pipeline(dry_run=False, **kwargs)
		finally:
			for patch in patches.values():
				patch.stop()

	return mocks["negatives"], [call.args[0] for call in
		commands.call_args_list]


def test_a_section_with_some_keys_keeps_the_other_defaults(tmp_path,
	run_pipeline):
	run_pipeline(motifs=str(tmp_path / "m.meme"),
		preprocessing_parameters={"unstranded": True},
		fit_parameters={"n_filters": 32},
		attribute_parameters={"n_shuffles": 3},
		seqlet_parameters={"threshold": 0.05},
		annotation_parameters={"n_jobs": 2},
		modisco_motifs_parameters={"n_seqlets": 10},
		modisco_report_parameters={},
		marginalize_parameters={"n_loci": 3})

	fit = _step(tmp_path, "fit")
	assert fit["n_filters"] == 32
	assert fit["batch_size"] == default_fit_parameters["batch_size"]

	attribute = _step(tmp_path, "attribute")
	assert attribute["n_shuffles"] == 3
	for key in ("batch_size", "compile", "chroms"):
		assert attribute[key] == default_attribute_parameters[key], key
	assert _step(tmp_path, "seqlets")["chroms"] == attribute["chroms"]

	marginalize = _step(tmp_path, "marginalize")
	assert marginalize["n_loci"] == 3
	assert marginalize["loci"] == [str(tmp_path / "n.bed")]


@pytest.mark.parametrize("step,key", [("fit", "test_chroms"),
	("fit", "min_total_steps"), ("fit", "num_threads"),
	("attribute", "group"), ("attribute", "chroms"),
	("attribute", "warning_threshold"), ("marginalize", "n_loci"),
	("marginalize", "chroms")])
def test_null_reaches_a_step_that_gives_it_a_meaning(tmp_path, run_pipeline,
	step, key):
	run_pipeline(motifs=str(tmp_path / "m.meme"),
		**{step + "_parameters": {key: None}})
	assert _step(tmp_path, step)[key] is None


def test_null_elsewhere_inherits_the_value_of_the_pipeline(tmp_path,
	run_pipeline):
	"""JSONs made by earlier versions hold null for the batch size of the
	attribute step."""

	run_pipeline(random_state=7, device="cpu", batch_size=16,
		attribute_parameters={"random_state": None, "device": None,
			"batch_size": None, "attr_window": None})

	attribute = _step(tmp_path, "attribute", default_attribute_parameters)
	assert attribute["random_state"] == 7
	assert attribute["device"] == "cpu"
	assert attribute["batch_size"] == 16
	assert attribute["attr_window"] == 400


@pytest.mark.parametrize("override", [{"controls": []},
	{"controls": ["s.bw"], "fit_parameters": {"controls": []}}])
def test_an_empty_list_of_controls_means_none(tmp_path, run_pipeline, override):
	run_pipeline(**override)
	assert _step(tmp_path, "fit", default_fit_parameters)["controls"] is None


def test_files_named_in_a_section_reach_the_steps_that_read_them(tmp_path,
	run_pipeline):
	(tmp_path / "x2.bed").write_text("")
	attributed = {"ohe_filename": "o.npz", "attr_filename": "a.npz",
		"idx_filename": "i.npy", "loci": [str(tmp_path / "x2.bed")]}

	_, commands = _run_mocked(run_pipeline, motifs=str(tmp_path / "m.meme"),
		attribute_parameters=attributed,
		seqlet_parameters={"output_filename": "s.bed"})

	seqlets = _step(tmp_path, "seqlets")
	assert {key: seqlets[key] for key in attributed} == attributed

	ttl = next(c for c in commands if c[0] == "ttl")
	assert ttl[ttl.index("-b") + 1] == "s.bed"
	modisco = next(c for c in commands if c[:2] == ["modisco", "motifs"])
	assert modisco[modisco.index("-s") + 1] == "o.npz"
	assert modisco[modisco.index("-a") + 1] == "a.npz"


@pytest.mark.parametrize("name", [None, "mine"])
def test_the_steps_after_the_fit_use_its_model(tmp_path, run_pipeline, name):
	run_pipeline(motifs=str(tmp_path / "m.meme"), fit_parameters={"name": name})
	model = (name or "demo") + ".torch"
	assert _step(tmp_path, "attribute")["model"] == model
	assert _step(tmp_path, "marginalize")["model"] == model


def test_the_seqlet_and_annotation_steps_can_name_their_own_files(tmp_path,
	run_pipeline):
	(tmp_path / "x2.bed").write_text("")
	named = {"ohe_filename": "o.npz", "attr_filename": "a.npz",
		"idx_filename": "i.npy", "loci": [str(tmp_path / "x2.bed")],
		"chroms": ["chr1"]}

	_, commands = _run_mocked(run_pipeline, motifs=str(tmp_path / "m.meme"),
		seqlet_parameters=named,
		annotation_parameters={"seqlet_filename": "mine.bed"})

	seqlets = _step(tmp_path, "seqlets")
	assert {key: seqlets[key] for key in named} == named
	ttl = next(c for c in commands if c[0] == "ttl")
	assert ttl[ttl.index("-b") + 1] == "mine.bed"


def test_files_missing_from_a_section_are_all_named_at_the_start(tmp_path,
	run_pipeline):
	missing = {"fit_parameters": "signals", "attribute_parameters": "loci",
		"seqlet_parameters": "loci", "annotation_parameters": "motifs",
		"modisco_report_parameters": "motifs", "marginalize_parameters": "loci"}
	sections = {name: {key: "gone_{}".format(name)} for name, key in
		missing.items()}

	with pytest.raises(FileNotFoundError) as error:
		run_pipeline(motifs=str(tmp_path / "m.meme"), **sections)
	for name, key in missing.items():
		assert "{0}.{1}: gone_{0}".format(name, key) in str(error.value)
	assert not (tmp_path / "demo.fit.json").exists()


@pytest.mark.parametrize("sections", [
	{"marginalize_parameters": {"loci": "gone.bed"}},
	{"annotation_parameters": {"motifs": "gone.meme", "skip": True}},
	{"model": "p.json", "fit_parameters": {"signals": ["gone.bw"]}},
	{"attribute_parameters": {"model": "demo.torch"}},
	{"fit_parameters": {"name": "own"},
		"attribute_parameters": {"model": "own.final.torch"}},
	{"attribute_parameters": {"loci": "https://example.org/gone.bed"}},
	{"attribute_parameters": {"loci": "ftp://example.org/gone.bed"}},
	{"attribute_parameters": {"model": "./demo.torch"}},
	{"name": "./demo", "attribute_parameters": {"model": "demo.torch"}},
	{"seqlet_parameters": {"loci": ""}},
	{"seqlet_parameters": {"loci": False}},
	{"motifs": "m.meme", "seqlet_parameters": {"output_filename": "mine.bed"},
		"marginalize_parameters": {"loci": "mine.bed"}},
	{"motifs": "m.meme", "annotation_parameters": {"output_filename": "own.bed"},
		"marginalize_parameters": {"loci": ["own.bed"]}},
	{"annotation_parameters": {"sequences": "gone.fa"}},
])
def test_files_that_no_step_reads_or_an_earlier_one_makes_may_be_missing(
	run_pipeline, sections):
	run_pipeline(**sections)


def test_a_section_can_name_the_model_by_its_absolute_path(tmp_path,
	run_pipeline):
	run_pipeline(attribute_parameters={"model": str(tmp_path / "demo.torch")})


def test_a_file_in_a_section_can_be_named_from_the_home_folder(tmp_path,
	run_pipeline, monkeypatch):
	(tmp_path / "home").mkdir()
	(tmp_path / "home" / "x.bed").write_text("chr1\t100\t200\n")
	monkeypatch.setenv("HOME", str(tmp_path / "home"))

	run_pipeline(attribute_parameters={"loci": "~/x.bed"})
	with pytest.raises(FileNotFoundError, match="attribute_parameters.loci"):
		run_pipeline(attribute_parameters={"loci": "~/gone.bed"})


def test_negatives_are_sampled_from_every_peak_file_with_the_seed(tmp_path,
	run_pipeline):
	(tmp_path / "x2.bed").write_text("")
	loci = [str(tmp_path / "x.bed"), str(tmp_path / "x2.bed")]
	run, _ = _run_mocked(run_pipeline, loci=loci, negatives=None,
		random_state=3)

	assert run.call_args.args[0].peaks == loci
	assert run.call_args.args[0].random_state == 3


def test_a_space_in_the_name_stays_in_one_argument(run_pipeline):
	_, commands = _run_mocked(run_pipeline, name="my run")
	motifs = next(c for c in commands if c[:2] == ["modisco", "motifs"])
	assert motifs[motifs.index("-o") + 1] == "my run_modisco_results.h5"
	assert motifs[motifs.index("-s") + 1] == "my run.attributions.ohe.npz"


@pytest.mark.parametrize("quiet", [True, False])
def test_the_verbose_of_modisco_is_its_own(run_pipeline, quiet):
	_, commands = _run_mocked(run_pipeline, verbose=True,
		modisco_motifs_parameters={"verbose": not quiet})
	motifs = next(c for c in commands if c[:2] == ["modisco", "motifs"])
	assert ("-v" in motifs) == (not quiet)


@pytest.mark.parametrize("key", ["signals", "controls"])
def test_groups_of_read_files_are_refused(tmp_path, run_pipeline, key):
	"""`figwig bam2bw` merges the files it is given."""

	names = [str(tmp_path / name) for name in ("a.bam", "b.bam")]
	for name in names:
		open(name, "w").close()

	with pytest.raises(ValueError, match="`{}` has 2 groups".format(key)):
		run_pipeline(**{key: [[name] for name in names]})
	run_pipeline(**{key: names})
	run_pipeline(**{key: [names]})


@pytest.fixture
def genome(tmp_path):
	"""A FASTA of random sequence and two files of peaks on it."""

	letters = numpy.random.RandomState(0).choice(list("ACGT"), 100_000)
	(tmp_path / "genome.fa").write_text(">chr1\n{}\n".format("".join(letters)))
	peaks = []
	for i in range(2):
		peaks.append(str(tmp_path / "peaks{}.bed".format(i)))
		with open(peaks[-1], "w") as outfile:
			for start in range(2000 + 1000 * i, 90_000, 8000):
				outfile.write("chr1\t{}\t{}\n".format(start, start + 100))
	return str(tmp_path / "genome.fa"), peaks


def _negatives(tmp_path, genome, peaks, *flags):
	output = str(tmp_path / "negatives.bed")
	args = _setup_parsers().parse_args(["negatives", "-i", "", "-f", genome,
		"-o", output, "-w", "100", "-x", "100", *flags])
	args.peaks = peaks
	negatives.run(args)
	with open(output) as infile:
		return infile.read()


def test_the_same_seed_draws_the_same_negatives(tmp_path, genome):
	fasta, peaks = genome
	first = _negatives(tmp_path, fasta, peaks[0])
	assert first == _negatives(tmp_path, fasta, peaks[0])
	assert first == _negatives(tmp_path, fasta, peaks[0], "--random_state",
		"0")
	assert first != _negatives(tmp_path, fasta, peaks[0], "--random_state",
		"1")


def test_negatives_avoid_and_match_the_peaks_of_every_file(tmp_path, genome):
	fasta, peaks = genome
	one = _negatives(tmp_path, fasta, peaks[0]).splitlines()
	both = _negatives(tmp_path, fasta, peaks).splitlines()
	assert len(both) == 2 * len(one)

	starts = {int(line.split("\t")[1]) for line in both}
	for i in range(2):
		assert starts.isdisjoint(range(2000 + 1000 * i, 90_000, 8000))


URL = "https://example.org/"


@pytest.mark.parametrize("key,value", [("sequences", "g.fa"),
	("motifs", "m.meme"), ("model", "m.torch"), ("signals", ["s.bw"]),
	("signals", [["s.+.bw", "s.-.bw"]]), ("signals", ["s.fw#a"]),
	("signals", ["s.tsv.gz"]), ("controls", ["c.bw"]),
	("controls", ["c.bed"])])
@pytest.mark.parametrize("scheme", [URL, "s3://bucket/"])
def test_a_url_that_no_step_can_read_is_refused_at_the_start(tmp_path,
	run_pipeline, key, value, scheme):
	def remote(value):
		if isinstance(value, list):
			return [remote(v) for v in value]
		return scheme + value

	with pytest.raises(FileNotFoundError) as error:
		run_pipeline(**{key: remote(value)})
	assert "{}: {}".format(key, scheme) in str(error.value)
	assert "has to be a local file" in str(error.value)
	assert not (tmp_path / "demo.fit.json").exists()


@pytest.mark.parametrize("section,key,name", [
	("fit_parameters", "signals", "s.bw"),
	("fit_parameters", "signals", "s.bam"),
	("attribute_parameters", "model", "m.torch"),
	("annotation_parameters", "motifs", "m.meme"),
	("modisco_report_parameters", "motifs", "m.meme")])
def test_a_url_in_a_section_that_its_step_cannot_read_is_refused(run_pipeline,
	section, key, name):
	value = [URL + name] if key == "signals" else URL + name
	with pytest.raises(FileNotFoundError, match="{}.{}: {}".format(section, key,
		URL)):
		run_pipeline(**{section: {key: value}})


@pytest.mark.parametrize("override", [
	{"signals": ["s3://bucket/s.bam"], "controls": [URL + "c.bam"]},
	{"loci": [URL + "x.bed"], "negatives": [URL + "n.bed.gz"],
		"exclusion_lists": [URL + "e.bed"]},
	{"fit_parameters": {"loci": URL + "x.bed"}},
	{"model": "p.json", "signals": [URL + "s.bw"]},
	{"signals": [URL + "s.bw"], "fit_parameters": {"signals": ["s.bw"]}},
	{"controls": [URL + "c.bw"], "fit_parameters": {"controls": []}},
	{"annotation_parameters": {"motifs": URL + "m.meme", "skip": True}}])
def test_a_url_that_a_step_can_read_or_that_none_reads_is_accepted(
	run_pipeline, override):
	run_pipeline(**override)
