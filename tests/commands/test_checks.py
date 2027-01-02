"""Tests that mistakes in the settings and inputs are reported before the
slow parts of a command, by an error that names what to change."""

import argparse
import gzip
import json
import os
import sys
import warnings

from unittest import mock

import numpy
import pytest
import torch

from figwig import write_bigwig

from cherimoya import Cherimoya
from cherimoya_cli import __main__ as cli
from cherimoya_cli import _checks
from cherimoya_cli.__main__ import _setup_parsers
from cherimoya_cli.commands import detect_shift
from cherimoya_cli.commands import evaluate
from cherimoya_cli.commands import fit
from cherimoya_cli.commands import pipeline_json
from cherimoya_cli.commands import seqlets
from cherimoya_cli.defaults import default_evaluate_parameters
from cherimoya_cli.defaults import default_fit_parameters
from cherimoya_cli.defaults import default_marginalize_parameters
from cherimoya_cli.defaults import default_pipeline_parameters
from cherimoya_cli.defaults import default_seqlet_parameters
from cherimoya_cli.utils import merge_parameters


@pytest.fixture
def fasta(tmp_path):
	path = tmp_path / "genome.fa"
	path.write_text("".join(">{}\n{}\n".format(name, "ACGT" * 50) for name in
		("chr1", "chr2")))
	return str(path)


def _bed(tmp_path, text="chr1\t10\t20\nchr2\t10\t20\n", name="peaks.bed"):
	(tmp_path / name).write_text(text)
	return str(tmp_path / name)


#	The JSON

def _merge(tmp_path, defaults, text=None, **parameters):
	path = tmp_path / "settings.json"
	path.write_text(json.dumps(parameters) if text is None else text)
	with warnings.catch_warnings(record=True) as caught:
		warnings.simplefilter("always")
		merged = merge_parameters(str(path), defaults)
	return merged, [str(w.message) for w in caught]


def _fit_inputs():
	return dict(sequences="g.fa", loci="p.bed", negatives=None, signals=[],
		name="run")


def test_an_unknown_key_is_named_with_the_nearest_known_one(tmp_path):
	_, messages = _merge(tmp_path, default_fit_parameters, max_epoch=5,
		**_fit_inputs())
	assert len(messages) == 1
	assert "`max_epoch`" in messages[0]
	assert "Did you mean `max_epochs`?" in messages[0]


def test_unknown_keys_of_a_pipeline_json(tmp_path):
	parameters = dict(default_pipeline_parameters, n_filters=64,
		fit_params={}, fit_parameters={"max_epoch": 5})
	_, messages = _merge(tmp_path, default_pipeline_parameters, **parameters)
	assert len(messages) == 3
	assert "It belongs in `fit_parameters`." in messages[0]
	assert "Did you mean `fit_parameters`?" in messages[1]
	assert "Did you mean `fit_parameters.max_epochs`?" in messages[2]


def test_a_top_level_setting_that_reaches_a_step_gives_no_warning(tmp_path,
	run_pipeline):
	settings = dict(early_stopping=3, attr_window=77, chroms=["chr8"])
	_, messages = _merge(tmp_path, default_pipeline_parameters,
		**dict(default_pipeline_parameters, **settings))
	assert messages == []

	run_pipeline(name="run", motifs=_bed(tmp_path, name="m.meme"), **settings)
	for step, key in (("fit", "early_stopping"), ("attribute", "attr_window"),
			("marginalize", "chroms")):
		written = json.loads((tmp_path / "run.{}.json".format(step)).read_text())
		assert written[key] == settings[key]

	_, messages = _merge(tmp_path, default_pipeline_parameters,
		**dict(default_pipeline_parameters, early_stopping=3,
		fit_parameters={"early_stopping": 5}))
	assert len(messages) == 1


def test_the_jsons_the_package_writes_have_no_unknown_keys(tmp_path,
	run_pipeline):
	"""`fit` writes all of its settings into the JSONs of `evaluate`."""

	_, messages = _merge(tmp_path, default_pipeline_parameters,
		**default_pipeline_parameters)
	assert messages == []
	_, messages = _merge(tmp_path, default_evaluate_parameters,
		**dict(default_fit_parameters, chroms=None, model="m.torch",
		performance_filename="p.tsv"))
	assert messages == []


def test_invalid_json_names_the_file_and_the_line(tmp_path):
	with pytest.raises(ValueError, match="settings.json is not valid JSON.*"
		"line 3"):
		_merge(tmp_path, {}, text='{\n"a": 1\n"b": 2\n}')


@pytest.mark.parametrize("key,value,message", [
	("batch_size", "64", "`batch_size` must be a number without quotes"),
	("early_stopping", "3", "`early_stopping` must be a number"),
	("progress_bar", "false", "`progress_bar` must be true or false"),
	("summits", "false", "`summits` must be true or false without quotes")])
def test_values_in_quotes_are_refused(tmp_path, key, value, message):
	with pytest.raises(ValueError, match=message):
		_merge(tmp_path, default_fit_parameters, **{key: value},
			**_fit_inputs())


@pytest.mark.parametrize("section,key", [
	("attribute_parameters", "attr_window"),
	("marginalize_parameters", "batch_size"),
	("fit_parameters", "early_stopping")])
def test_values_in_quotes_are_refused_in_a_section(tmp_path, section, key):
	with pytest.raises(ValueError, match="`{}.{}` must be".format(section,
		key)):
		_merge(tmp_path, default_pipeline_parameters,
			**{**default_pipeline_parameters, section: {key: "8"}})


def test_whole_numbers_become_integers(tmp_path):
	merged, _ = _merge(tmp_path, default_fit_parameters, n_filters=16.0,
		min_total_steps=1e4, muon_lr=1.0, devices="auto", **_fit_inputs())
	assert type(merged["n_filters"]) is type(merged["min_total_steps"]) is int
	assert type(merged["muon_lr"]) is float
	assert merged["devices"] == "auto"


#	The loci

@pytest.mark.parametrize("text,message", [
	("", "has no loci"),
	("chrom\tstart\tend\nchr1\t10\t20\n", "start is not a whole number"),
	("chr1 10 20\nchr1 30 40\n", "at least 3 tab-separated columns"),
	("1\t10\t20\n", "named chr1, chr2"),
	("chr2\t10\t20\n", "No locus of .* `training_chroms`, chr1. .* on chr2")])
def test_loci_that_cannot_be_used(tmp_path, fasta, text, message):
	with pytest.raises(ValueError, match=message):
		_checks.check_loci(_bed(tmp_path, text), fasta,
			{"training_chroms": ["chr1"]})


def test_summits_need_a_tenth_column(tmp_path, fasta):
	with pytest.raises(ValueError, match="at least 10 .* `summits`"):
		_checks.check_loci(_bed(tmp_path), fasta, summits=True)


def test_loci_that_can_be_used(tmp_path, fasta):
	files = [_bed(tmp_path), _bed(tmp_path, "chrUn\t1\t2\n", "more.bed")]
	_checks.check_loci(files, fasta, {"a": ["chr1", "chr9"], "b": None})
	_checks.check_loci(files[0], fasta, all_chroms=True)
	_checks.check_loci("absent.bed", fasta)
	_checks.check_loci(None, fasta)
	with pytest.raises(ValueError, match="chrUn"):
		_checks.check_loci(files, fasta, all_chroms=True)


def test_files_without_loci_are_allowed_next_to_others(tmp_path, fasta):
	files = [_bed(tmp_path), _bed(tmp_path, "", "empty.bed"),
		_bed(tmp_path, "#chrom\tstart\tend\n", "header.bed")]
	_checks.check_loci(files, fasta, {"chroms": ["chr1"]}, all_chroms=True)
	_checks.check_loci(files[1:], fasta, {"chroms": ["chr1"]},
		allow_empty=True)
	with pytest.raises(ValueError, match="empty.bed, .*header.bed has no loci"):
		_checks.check_loci(files[1:], fasta)


def test_loci_are_not_judged_without_the_remote_ones(tmp_path, fasta):
	files = [_bed(tmp_path, "chrUn\t1\t2\n"), "http://a/b.bed"]
	_checks.check_loci(files, fasta, {"chroms": ["chr1"]})
	with pytest.raises(ValueError, match="chrUn"):
		_checks.check_loci(files, fasta, all_chroms=True)


def test_chromosomes_can_be_numbers(tmp_path):
	(tmp_path / "e.fa").write_text(">1\nACGT\n>2\nACGT\n")
	loci = _bed(tmp_path, "1\t0\t2\n")
	_checks.check_loci(loci, str(tmp_path / "e.fa"), {"chroms": [1]})
	with pytest.raises(ValueError, match="`chroms`, 2"):
		_checks.check_loci(loci, str(tmp_path / "e.fa"), {"chroms": [2]})


@pytest.mark.parametrize("chroms", [["chr1", "chr2"], None])
@pytest.mark.parametrize("length", [200, 180])
def test_a_bigwig_for_another_genome_gives_a_warning(tmp_path, fasta, length,
	chroms):
	path = str(tmp_path / "signal.bw")
	write_bigwig(path, {"chr1": length}, "chr1", [0],
		numpy.ones((1, length), dtype=numpy.float32))
	with warnings.catch_warnings(record=True) as caught:
		warnings.simplefilter("always")
		_checks.check_genome([path, "http://a/b.bw"], fasta, chroms)
	assert [("180 bp" in str(w.message), "200 bp" in str(w.message))
		for w in caught] == [(True, True)] * (length == 180)


#	The windows, the device and the tools

def test_windows():
	_checks.check_windows(2114, 1000)
	_checks.check_windows(1000, 1000)
	for windows in (2115, 1000), (1000, 2114):
		with pytest.raises(ValueError, match="even number"):
			_checks.check_windows(*windows)


def test_a_missing_gpu(monkeypatch):
	monkeypatch.setattr(_checks, "_has_gpu", lambda: False)
	_checks.check_device("cpu")
	for device in "cuda", "cuda:1":
		with pytest.raises(RuntimeError, match="set `device` to \"cpu\""):
			_checks.check_device(device)


def test_tools_next_to_python_are_found(tmp_path, monkeypatch):
	(tmp_path / "bin").mkdir()
	tool = tmp_path / "bin" / "a-tool"
	tool.write_text("#!/bin/sh\n")
	tool.chmod(0o755)
	monkeypatch.setenv("PATH", "/nowhere")
	with pytest.raises(FileNotFoundError, match="`a-tool`"):
		_checks.check_tools(["a-tool"])

	monkeypatch.setattr(sys, "executable", str(tmp_path / "bin" / "python"))
	_checks.check_tools(["a-tool"])
	assert os.environ["PATH"].startswith("/nowhere")


#	The commands

@pytest.mark.parametrize("override,message", [
	({"name": None}, "`name` must be given"),
	({"signals": []}, "`signals` must be given"),
	({"loci": None}, "MACS3"),
	({"signals": ["s.bw", "s.bam"]}, "mixes"),
	({"in_window": 2115}, "even number"),
	({"fit_parameters": {"test_chroms": ["chr2"]}}, "share"),
	({"fit_parameters": {"training_chroms": ["chrZ"]}},
		"`fit_parameters.training_chroms`, chrZ"),
	({"attribute_parameters": {"chroms": ["chrZ"]}},
		"`attribute_parameters.chroms`, chrZ")])
def test_the_pipeline_checks_before_it_runs(tmp_path, fasta, run_pipeline,
	override, message):
	(tmp_path / "s.bam").write_text("")
	settings = dict(sequences=fasta, dry_run=False, loci=[_bed(tmp_path,
		"chr2\t10\t20\nchr8\t10\t20\n")])
	settings.update(override)
	if "signals" in override:
		settings["signals"] = [str(tmp_path / name) for name in
			override["signals"]]

	with mock.patch("subprocess.run") as run, \
			mock.patch("cherimoya_cli.commands.fit.run") as fit:
		with pytest.raises(ValueError, match=message):
			run_pipeline(**settings)
	assert not run.called and not fit.called


@pytest.mark.parametrize("override", [
	{"fit_parameters": {"skip": True, "device": "cuda",
		"training_chroms": ["chrZ"], "validation_chroms": ["chrZ"]}},
	{"attribute_parameters": {"skip": True, "device": "cuda",
		"chroms": ["chrZ"]}},
	{"fit_parameters": {"loci": "2.bed", "training_chroms": ["chr9"]}},
	{"attribute_parameters": {"loci": "2.bed", "chroms": ["chr9"]}},
	{"model": "2.bed", "fit_parameters": {"summits": True}},
	{"signals": ["s.bam", "s.cram"]}])
def test_the_pipeline_only_checks_what_its_steps_use(tmp_path, fasta,
	run_pipeline, monkeypatch, override):
	monkeypatch.setattr(_checks, "_has_gpu", lambda: False)
	monkeypatch.setattr(_checks, "check_tools", lambda names: None)
	monkeypatch.chdir(tmp_path)
	(tmp_path / "genome.fa").write_text("".join(">chr{}\nACGT\n".format(i)
		for i in (2, 8, 9)))
	loci = _bed(tmp_path, "chr2\t1\t2\nchr8\t1\t2\n")
	_bed(tmp_path, "chr8\t1\t2\nchr9\t1\t2\n", "2.bed")
	for name in override.get("signals", []):
		(tmp_path / name).write_text("")

	class Started(Exception):
		pass

	# What follows the checks: a conversion, the negatives or a step.
	with mock.patch("subprocess.run", side_effect=Started), \
			mock.patch("cherimoya_cli.commands.negatives.run",
				side_effect=Started), \
			mock.patch("cherimoya_cli.commands.fit.run", side_effect=Started), \
			mock.patch("cherimoya_cli.commands.attribute.run",
				side_effect=Started):
		with pytest.raises(Started):
			run_pipeline(**{**dict(sequences=fasta, dry_run=False,
				device="cpu", loci=[loci]), **override})


def test_the_pipeline_names_a_missing_model_and_makes_its_folder(tmp_path,
	run_pipeline):
	with pytest.raises(FileNotFoundError, match="model: absent.torch"):
		run_pipeline(model="absent.torch")
	run_pipeline(name="new/folder/demo")
	assert (tmp_path / "new" / "folder" / "demo.fit.json").exists()


def test_a_dry_run_says_that_nothing_is_run(run_pipeline, capsys):
	run_pipeline()
	assert "nothing is run" in capsys.readouterr().out


def test_an_input_that_is_trimmed_away_is_refused():
	model = Cherimoya(n_filters=8, n_layers=2, compile=False, verbose=False)
	length = 2 * model.trimming
	with pytest.raises(ValueError, match="nothing of an input of {}".format(
		length)):
		model(torch.zeros(1, 4, length))
	assert model(torch.zeros(1, 4, length + 1))[0].shape[-1] == 1


@pytest.mark.parametrize("model,message", [(None, "`model` must be given"),
	("m.torch", "predicts 908 positions .* `out_window` is 1000")])
def test_evaluate_checks_the_model(tmp_path, monkeypatch, model, message):
	monkeypatch.chdir(tmp_path)
	Cherimoya(n_filters=8, n_layers=2, trimming=46, compile=False,
		verbose=False).save("m.torch")
	parameters = dict(default_evaluate_parameters, sequences="g.fa",
		loci="p.bed", signals=["s.bw"], device="cpu", in_window=1000,
		model=model)
	with pytest.raises(ValueError, match=message):
		evaluate.run(argparse.Namespace(parameters=parameters))


@pytest.mark.parametrize("signals", [None, []])
@pytest.mark.parametrize("command,defaults", [
	(fit, default_fit_parameters), (evaluate, default_evaluate_parameters)])
def test_training_and_evaluation_need_signals(tmp_path, monkeypatch, command,
	defaults, signals):
	monkeypatch.chdir(tmp_path)
	Cherimoya(n_filters=8, n_layers=2, trimming=557, compile=False,
		verbose=False).save("m.torch")
	(tmp_path / "p.bed").write_text("chr8\t4000\t4500\n")
	parameters = dict(defaults, sequences="g.fa", loci="p.bed", model="m.torch",
		signals=signals, device="cpu", num_threads=None)
	with pytest.raises(ValueError, match="`signals` must be given"):
		command.run(argparse.Namespace(parameters=parameters))


def test_evaluate_without_signals_or_loci_writes_nothing(tmp_path, monkeypatch,
	capsys):
	monkeypatch.chdir(tmp_path)
	Cherimoya(n_filters=8, n_layers=2, trimming=557, compile=False,
		verbose=False).save("m.torch")
	(tmp_path / "p.bed").write_text("chr2\t4000\t4500\n")
	evaluate.run(argparse.Namespace(parameters=dict(default_evaluate_parameters,
		sequences="g.fa", loci="p.bed", model="m.torch", signals=None,
		device="cpu")))
	assert "No loci on chromosomes" in capsys.readouterr().out


def test_evaluate_checks_the_signals_before_loading_the_model(tmp_path,
	monkeypatch):
	monkeypatch.chdir(tmp_path)
	parameters = dict(default_evaluate_parameters, sequences="g.fa",
		loci="p.bed", model="m.torch", signals=[], device="cpu")
	with pytest.raises(ValueError, match="`signals` must be given"):
		evaluate.run(argparse.Namespace(parameters=parameters))


def test_seqlets_need_the_loci_of_the_attributions(tmp_path):
	idxs = str(tmp_path / "idxs.npy")
	numpy.save(idxs, numpy.ones(3, dtype=bool))
	parameters = dict(default_seqlet_parameters, chroms=["chr1"],
		loci=_bed(tmp_path), idx_filename=idxs)
	with pytest.raises(ValueError, match="for 3 loci, .* give 1"):
		seqlets.run(argparse.Namespace(parameters=parameters))


@pytest.mark.parametrize("name", ["absent.bam", "cut.tsv.gz"])
def test_detect_shift_exits_2_when_it_cannot_measure(tmp_path, fasta, capsys,
	name):
	(tmp_path / "cut.tsv.gz").write_bytes(gzip.compress(
		b"chr1\t10\t20\tA\t1\n" * 5000)[:-20])
	args = argparse.Namespace(input=str(tmp_path / name),
		sequences=fasta, assay="atac", chrom=None, max_reads=10, window=20)
	with pytest.raises(SystemExit) as error:
		detect_shift.run(args)
	assert error.value.code == 2
	assert capsys.readouterr().err


def test_output_to_a_file_is_written_line_by_line(tmp_path, monkeypatch):
	with open(tmp_path / "log", "w") as log:
		monkeypatch.setattr(sys, "stdout", log)
		monkeypatch.setattr(sys, "argv", ["cherimoya", "fit", "-p", "x"])
		with mock.patch("cherimoya_cli.commands.fit.run",
			side_effect=lambda args: print("a line")):
			cli.main()
		assert (tmp_path / "log").read_text() == "a line\n"


@pytest.mark.parametrize("override,message", [
	({}, None),
	({"marginalize_parameters": {"chroms": ["chrZ"]}}, "chrZ"),
	({"marginalize_parameters": {"chroms": None}}, None),
	({"chroms": ["chrZ"]}, "chrZ"),
	({"chroms": ["chrZ"], "marginalize_parameters": {"chroms": ["chr8"]}}, None),
	({"negatives": None}, None),
	({"negatives": None, "marginalize_parameters": {"chroms": ["chrZ"]}}, "chrZ"),
	({"negatives": ["8.bed"]}, "chr2"),
	({"negatives": ["8.bed"], "marginalize_parameters": {"loci": "2.bed"}}, None),
	({"marginalize_parameters": {"chroms": ["chrZ"], "skip": True}}, None),
	({"motifs": None, "marginalize_parameters": {"chroms": ["chrZ"]}}, None)])
def test_the_pipeline_checks_the_chromosomes_of_the_background(tmp_path,
	run_pipeline, monkeypatch, override, message):
	"""Before the fit, whether the background is the negatives, loci of its own
	or negatives that are yet to be sampled."""

	monkeypatch.chdir(tmp_path)
	(tmp_path / "genome.fa").write_text(">chr2\n{0}\n>chr8\n{0}\n".format(
		"ACGT" * 50))
	both = _bed(tmp_path, "chr2\t10\t20\nchr8\t10\t20\n")
	_bed(tmp_path, "chr2\t10\t20\n", "2.bed")
	_bed(tmp_path, "chr8\t10\t20\n", "8.bed")
	settings = {**dict(sequences="genome.fa", loci=[both], negatives=[both],
		motifs=_bed(tmp_path, name="m.meme")), **override}

	if message is None:
		run_pipeline(**settings)
	else:
		with pytest.raises(ValueError,
			match="`marginalize_parameters.chroms`, .*({})".format(message)):
			run_pipeline(**settings)
		assert not (tmp_path / "demo.fit.json").exists()


def test_a_generated_json_has_the_chromosomes_of_the_background(tmp_path):
	path = str(tmp_path / "pipeline.json")
	args = _setup_parsers().parse_args(["pipeline-json", "-s", "g.fa", "-i",
		"s.bw", "-n", "demo", "-o", path])
	pipeline_json.run(args)
	with open(path) as infile:
		written = json.load(infile)
	assert (written["marginalize_parameters"]["chroms"]
		== default_marginalize_parameters["chroms"])
	_, messages = _merge(tmp_path, default_pipeline_parameters, **written)
	assert messages == []
