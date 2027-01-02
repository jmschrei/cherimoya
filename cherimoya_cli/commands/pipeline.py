# cherimoya_cli pipeline command
# Author: Jacob Schreiber <jmschreiber91@gmail.com>

import argparse
import copy
import json
import os
import subprocess
import sys

from . import attribute as attribute_cmd
from . import fit as fit_cmd
from . import marginalize as marginalize_cmd
from . import negatives as negatives_cmd
from . import seqlets as seqlets_cmd
from .. import _checks
from ..defaults import default_annotation_parameters
from ..defaults import default_attribute_parameters
from ..defaults import default_fit_parameters
from ..defaults import default_marginalize_parameters
from ..defaults import default_pipeline_parameters
from ..defaults import default_seqlet_parameters
from ..utils import _check_set
from ..utils import _extract_set
from ..utils import merge_parameters


# The inputs that are read with pandas, which opens URLs.
_REMOTE_BEDS = ("loci", "negatives", "exclusion_lists")


def _validate_inputs(parameters):
	"""Raise an error that lists every input that does not exist or is a URL that
	its step cannot read.

	Checked are the files in the JSON and in the sections of the steps that will
	run, and that a track named as ``"<file>#<track>"`` is in its figwig file.
	Whether a URL that a step can read exists is not checked, since that needs the
	network.

	The steps accept more in a section than the pipeline does at the top level:
	an empty value for none, ``~``, any URL that pandas opens, and a file that an
	earlier step makes. None of these is reported.
	"""

	from figwig import FigWigReader

	from cherimoya.io import _figwig_track

	missing = []
	track_names = {}

	def _found_by_step(path, made):
		return ("://" in path or os.path.exists(os.path.expanduser(path))
			or os.path.abspath(path).startswith(made))

	def _check(path, label, streams, made=None):
		if path is None:
			return
		if isinstance(path, (list, tuple)):
			for p in path:
				_check(p, label, streams, made)
			return
		if _checks._is_remote(path):
			if not streams(path):
				missing.append("{}: {} (a URL, but this has to be a local file)"
					.format(label, path))
			return
		if os.path.exists(path):
			return
		if made is not None and _found_by_step(path, made):
			return

		track = _figwig_track(path)
		if track is None:
			missing.append("{}: {}".format(label, path))
			return

		fname, name = track
		if fname not in track_names:
			track_names[fname] = {t['name'] for t in FigWigReader(fname).tracks}
		if name not in track_names[fname]:
			missing.append("{}: {} (the file has no track {!r})".format(label,
				path, name))

	keys = ("sequences", "loci", "negatives", "signals", "controls", "motifs",
		"model", "exclusion_lists")
	fits = parameters["model"] is None
	fit_section = parameters["fit_parameters"]

	def _can_stream(key):
		"""A function of a URL, for whether the step that reads the top-level `key`
		takes it."""

		if key not in ("signals", "controls"):
			return lambda path: key in _REMOTE_BEDS

		# Only the fit reads tracks, and only if its section names no others.
		unread = not fits or fit_section.get("skip") or (
			fit_section.get(key) is not None)
		return lambda path: (path.endswith((".bam", ".sam")) or
			(unread and not _is_reads(path)))

	for key in keys:
		_check(parameters.get(key), key, _can_stream(key))

	made = tuple(os.path.abspath(path) for path in (parameters["name"],
		parameters["fit_parameters"].get("name"),
		parameters["seqlet_parameters"].get("output_filename"),
		parameters["annotation_parameters"].get("output_filename")) if path)
	has_motifs = parameters["motifs"] is not None
	annotates = (has_motifs
		or parameters["annotation_parameters"].get("motifs") is not None)
	for name, runs, read in (
		("fit_parameters", fits, default_fit_parameters),
		("attribute_parameters", True, default_attribute_parameters),
		("seqlet_parameters", True, default_seqlet_parameters),
		("annotation_parameters", annotates, default_annotation_parameters),
		("modisco_report_parameters", True, ("motifs",)),
		("marginalize_parameters", has_motifs, default_marginalize_parameters)):
		section = parameters[name]
		if not runs or section.get("skip"):
			continue
		for key in keys:
			if key in read:
				_check(section.get(key) or None, "{}.{}".format(name, key),
					lambda path: key in _REMOTE_BEDS, made)

	if missing:
		raise FileNotFoundError(
			"Pipeline cannot start; the following inputs are missing:\n  - "
			+ "\n  - ".join(missing)
		)


def _is_reads(signal):
	"""Whether a signal is a file of reads, which is converted to bigWigs. A
	figwig track is read as it is, whatever its name ends in."""

	from cherimoya.io import _figwig_track

	return (signal.endswith((".sam", ".bam", ".bed", ".bed.gz", ".tsv", ".tsv.gz"))
		and _figwig_track(signal) is None)


def _is_track(signal):
	"""Whether a signal is a bigWig, a figwig file or a figwig track."""

	from cherimoya.io import _figwig_track

	return (signal.lower().endswith((".bw", ".bigwig", ".fw"))
		or _figwig_track(signal) is not None)


def _setting(parameters, name, key):
	"""The value of a setting in the section `name`, where null is the
	pipeline's own."""

	value = parameters[name].get(key)
	return parameters[key] if value is None else value


def _model_steps(parameters):
	"""The sections of the steps that will run a model, each with its settings
	that choose chromosomes."""

	steps = {"attribute_parameters": ("chroms",)}
	if parameters["model"] is None:
		steps["fit_parameters"] = "training_chroms", "validation_chroms"
	if parameters["motifs"] is not None:
		steps["marginalize_parameters"] = ()
	return {name: keys for name, keys in steps.items()
		if not parameters[name].get("skip")}


def _check_signals(parameters, signal_files, control_files):
	"""Raise an error for signals that cannot be converted or used together."""

	for key, files in ("signals", signal_files), ("controls", control_files):
		if (files is not None and any(_is_reads(f) for f in files)
				and any(_is_track(f) for f in files)):
			raise ValueError("`{}` mixes files of reads, which are converted to "
				"bigWigs, with bigWig or figwig files. Give one kind.".format(key))

		if (files is not None and _is_reads(files[0]) and len(parameters[key]) > 1
				and any(isinstance(f, (list, tuple)) for f in parameters[key])):
			raise ValueError("The read files in `{0}` are merged into one "
				"experiment, but `{0}` has {1} groups. For replicates, give a "
				"flat list of files. For several experiments, convert each to "
				"bigWigs with `figwig bam2bw` and give those.".format(key,
				len(parameters[key])))

	if parameters["loci"] is None and not (_is_reads(signal_files[0])
		and not any(_checks._is_remote(f) for f in signal_files
			+ (control_files or []))):
		raise ValueError("`loci` is null, so MACS3 would call the peaks, which it "
			"can only do from local files of reads. Give the peaks as `loci`.")


def _check_steps(parameters, signal_files, control_files):
	"""Raise an error for settings, devices and tools that would stop a step
	after earlier ones have run."""

	steps = _model_steps(parameters)
	if "fit_parameters" in steps:
		_checks.check_splits(parameters["fit_parameters"])
		_checks.check_windows(_setting(parameters, "fit_parameters", "in_window"),
			_setting(parameters, "fit_parameters", "out_window"))

	if parameters["dry_run"]:
		print("Dry run: the JSON of each step is written, and nothing is run.")
		return

	for name in steps:
		_checks.check_device(_setting(parameters, name, "device"))

	tools = ["modisco"]
	if parameters["loci"] is None:
		tools.append("macs3")
	if any(files is not None and _is_reads(files[0]) for files in
		(signal_files, control_files)):
		tools.append("figwig")
	if ((parameters["motifs"] or parameters["annotation_parameters"]["motifs"])
		and not parameters["annotation_parameters"].get("skip")):
		tools.append("ttl")
	_checks.check_tools(tools)


def _check_peaks(parameters):
	"""Raise an error for peaks or background loci that a later step cannot use.

	The steps after the fit would only raise after training. Files that are empty
	pass, and `fit` reports those that it reads."""

	for name, keys in _model_steps(parameters).items():
		section = parameters[name]
		if keys:
			_checks.check_loci(_setting(parameters, name, "loci"),
				_setting(parameters, name, "sequences"),
				{"{}.{}".format(name, key): section[key] for key in keys},
				summits=name == "fit_parameters" and section["summits"],
				allow_empty=True)
	if "marginalize_parameters" in _model_steps(parameters):
		# Negatives that are yet to be sampled will be on the peaks' chromosomes.
		settings = {**default_marginalize_parameters, **_extract_set(parameters,
			default_marginalize_parameters, "marginalize_parameters")}
		_checks.check_loci(parameters["marginalize_parameters"]["loci"]
			or parameters["negatives"] or parameters["loci"],
			settings["sequences"],
			{"marginalize_parameters.chroms": settings["chroms"]},
			allow_empty=True)
	if parameters["negatives"] is None:
		_checks.check_loci(parameters["loci"], parameters["sequences"],
			all_chroms=True, allow_empty=True)


def _run_tool(parameters, command):
	"""Run a command of another package, unless this is a dry run."""

	if not parameters["dry_run"]:
		subprocess.run(command, check=True)


def _run_step(parameters, run, step, step_parameters):
	"""Write the JSON of a step and, unless this is a dry run, give it to the
	`run` of the step's command."""

	filename = "{}.{}.json".format(parameters["name"], step)
	with open(filename, "w") as outfile:
		outfile.write(json.dumps(step_parameters, sort_keys=True, indent=4))

	if not parameters["dry_run"]:
		run(argparse.Namespace(parameters=filename))


def _call_peaks(parameters, signal_files, control_files):
	"""Step 0.1: call peaks with MACS3, which become the pipeline's loci."""

	preprocessing = parameters["preprocessing_parameters"]
	if preprocessing["verbose"]:
		print("\nStep 0.1: Call peaks using MACS3.")

	file_format = preprocessing["callpeaks_format"]
	if file_format is None:
		if preprocessing["fragments"]:
			file_format = "FRAG"
		else:
			parts = signal_files[0].split(".")
			file_format = parts[-2 if parts[-1] == "gz" else -1].upper()
			if preprocessing["paired_end"]:
				file_format += "PE"

	command = [
		"macs3", "callpeak",
		"-f", file_format,
		"-g", str(preprocessing["callpeaks_gsize"]),
		"-n", parameters["name"],
		"-q", str(preprocessing["callpeaks_q"]),
		"-t", *signal_files,
	]
	if control_files is not None:
		command += ["-c", *control_files]
	if preprocessing["fragments"]:
		command += ["--max-count", "1"]

	parameters["loci"] = [parameters["name"] + "_peaks.narrowPeak"]
	_run_tool(parameters, command)


def _bam2bw(parameters, files, name, options=()):
	"""Merge files of reads into the bigWigs of one experiment, and return those
	as `signals` or `controls` lists them."""

	preprocessing = parameters["preprocessing_parameters"]
	command = [
		"figwig", "bam2bw",
		"-s", parameters["sequences"],
		"-n", name,
		"-ps", str(preprocessing["pos_shift"]),
		"-ns", str(preprocessing["neg_shift"]),
		*options,
		"-p", str(preprocessing["n_jobs"]),
	]
	for key, flag in (("read_depth", "-r"), ("unstranded", "-u"),
		("fragments", "-f"), ("verbose", "-v")):
		if preprocessing[key]:
			command.append(flag)

	_run_tool(parameters, command + files)

	if preprocessing["unstranded"]:
		return [name + ".bw"]
	return [[name + ".+.bw", name + ".-.bw"]]


def _convert_reads(parameters, signal_files, control_files):
	"""Step 0.2: convert signals and controls that are files of reads to
	bigWigs, which take their place."""

	preprocessing = parameters["preprocessing_parameters"]
	if _is_reads(signal_files[0]):
		if preprocessing["verbose"]:
			print("Step 0.2: Convert data to bigWigs")
			if len(signal_files) > 1:
				print("Merging {} files into one experiment.".format(
					len(signal_files)))

		parameters["signals"] = _bam2bw(parameters, signal_files,
			parameters["name"], ["-sf", str(preprocessing["scale_factor"])])

	if control_files is not None and _is_reads(control_files[0]):
		parameters["controls"] = _bam2bw(parameters, control_files,
			parameters["name"] + ".control")


def _sample_negatives(parameters):
	"""Step 0.3: sample GC-matched negatives, which become the pipeline's."""

	verbose = parameters["preprocessing_parameters"]["verbose"]
	if verbose:
		print("\nStep 0.3: Find GC-matched negative regions.")

	loci = parameters["loci"]
	output = parameters["name"] + ".negatives.bed"
	parameters["negatives"] = [output]

	if not parameters["dry_run"]:
		negatives_cmd.run(argparse.Namespace(
			peaks=loci[0] if len(loci) == 1 else loci,
			fasta=parameters["sequences"],
			bigwig=None,
			output=output,
			bin_width=0.02,
			max_n_perc=0.1,
			beta=0.5,
			in_window=parameters["in_window"],
			out_window=parameters["out_window"],
			random_state=parameters["random_state"],
			verbose=verbose,
		))


def _fit_in_own_process(args):
	"""Run `cherimoya fit` as a command.

	With more than one device, Lightning starts the other ranks by re-running
	the current command, which here would re-run the whole pipeline."""

	subprocess.run([sys.executable, "-m", "cherimoya_cli", "fit", "-p",
		args.parameters], check=True)


def _fit(parameters):
	"""Step 1: train a model, which becomes the pipeline's, unless one is given."""

	if parameters["verbose"]:
		print("\nStep 1: Fitting a Cherimoya model")

	if parameters["model"] is not None:
		return

	fit_parameters = _extract_set(parameters, default_fit_parameters,
		"fit_parameters")
	parameters["model"] = fit_parameters["name"] + ".torch"

	devices = fit_parameters.get("devices", default_fit_parameters["devices"])
	_run_step(parameters, fit_cmd.run if devices == 1 else _fit_in_own_process,
		"fit", fit_parameters)


def _attribute(parameters):
	"""Step 2: calculate attributions, and return the settings used."""

	if parameters["verbose"]:
		print("\nStep 2: Calculating attributions")

	name = parameters["name"]
	attribute_parameters = _extract_set(parameters, default_attribute_parameters,
		"attribute_parameters")
	_check_set(attribute_parameters, "ohe_filename", name + ".attributions.ohe.npz")
	_check_set(attribute_parameters, "attr_filename", name + ".attributions.attr.npz")
	_check_set(attribute_parameters, "idx_filename", name + ".attributions.idxs.npy")

	_run_step(parameters, attribute_cmd.run, "attribute", attribute_parameters)
	return attribute_parameters


def _call_seqlets(parameters, attribute_parameters):
	"""Step 3.1: call seqlets in the attributions, and return the settings
	used."""

	if parameters["verbose"]:
		print("\nStep 3.1: Seqlet identification")

	seqlet_parameters = _extract_set(parameters, default_seqlet_parameters,
		"seqlet_parameters")
	for key in "ohe_filename", "attr_filename", "idx_filename", "chroms":
		_check_set(seqlet_parameters, key, attribute_parameters[key])
	_check_set(seqlet_parameters, "output_filename",
		parameters["name"] + ".seqlets.bed")

	# The attributions are of the attribute step's loci. `_extract_set` has
	# already copied the top-level `loci`.
	seqlet_parameters["loci"] = (parameters["seqlet_parameters"]["loci"]
		or attribute_parameters["loci"])

	_run_step(parameters, seqlets_cmd.run, "seqlets", seqlet_parameters)
	return seqlet_parameters


def _annotate_seqlets(parameters, seqlet_parameters):
	"""Step 3.2: annotate the seqlets with a motif database, if one is given,
	and count the seqlets of each motif."""

	import pandas

	name = parameters["name"]
	annotation_parameters = _extract_set(parameters,
		default_annotation_parameters, "annotation_parameters")
	_check_set(annotation_parameters, "seqlet_filename",
		seqlet_parameters["output_filename"])
	_check_set(annotation_parameters, "output_filename",
		name + ".seqlets_annotated.bed")
	_check_set(annotation_parameters, "motifs", parameters["motifs"])
	annotation_parameters = merge_parameters(annotation_parameters,
		default_annotation_parameters)

	if annotation_parameters["motifs"] is None or annotation_parameters["skip"]:
		return

	if parameters["verbose"]:
		print("\nStep 3.2: Seqlet annotation")

	command = [
		"ttl",
		"-f", annotation_parameters["sequences"],
		"-b", annotation_parameters["seqlet_filename"],
		"-s", str(annotation_parameters["n_score_bins"]),
		"-m", str(annotation_parameters["n_median_bins"]),
		"-a", str(annotation_parameters["n_target_bins"]),
		"-c", str(annotation_parameters["n_cache"]),
		"-j", str(annotation_parameters["n_jobs"]),
	]
	if not annotation_parameters["reverse_complement"]:
		command += ["-r"]
	command += ["-t", annotation_parameters["motifs"]]

	if parameters["dry_run"]:
		return

	with open(annotation_parameters["output_filename"], "w") as outfile:
		subprocess.run(command, check=True, stdout=outfile)

	motifs = pandas.read_csv(annotation_parameters["output_filename"], sep="\t",
		header=None, usecols=(3,), names=["motifs"])
	motifs.value_counts().to_csv(name + ".motif_seqlet_count.tsv", sep="\t")


def _discover_motifs(parameters, attribute_parameters):
	"""Step 4.1: run TF-MoDISco on the attributions, and return the name of its
	results."""

	if parameters["verbose"]:
		print("\nStep 4.1: TF-MoDISco motifs")

	modisco_parameters = parameters["modisco_motifs_parameters"]
	_check_set(modisco_parameters, "output_filename",
		parameters["name"] + "_modisco_results.h5")
	_check_set(modisco_parameters, "verbose", parameters["verbose"])

	command = [
		"modisco", "motifs",
		"-s", attribute_parameters["ohe_filename"],
		"-a", attribute_parameters["attr_filename"],
		"-n", str(modisco_parameters["n_seqlets"]),
		"-o", modisco_parameters["output_filename"],
	]
	if modisco_parameters["verbose"]:
		command += ["-v"]

	_run_tool(parameters, command)
	return modisco_parameters["output_filename"]


def _report_motifs(parameters, modisco_filename):
	"""Step 4.2: make the TF-MoDISco report, which compares the motifs with a
	database if one is given."""

	report_parameters = parameters["modisco_report_parameters"]
	_check_set(report_parameters, "verbose", parameters["verbose"])
	_check_set(report_parameters, "output_folder", parameters["name"] + "_modisco/")
	_check_set(report_parameters, "motifs", parameters["motifs"])

	if report_parameters["verbose"]:
		print("\nStep 4.2: TF-MoDISco reports")

	command = [
		"modisco", "report",
		"-i", modisco_filename,
		"-o", report_parameters["output_folder"],
		"-s", "./",
	]
	if report_parameters["motifs"] is not None:
		command += ["-m", report_parameters["motifs"]]

	_run_tool(parameters, command)


def _marginalize(parameters):
	"""Step 5: marginalize the motifs of the database over background loci."""

	if parameters["verbose"]:
		print("\nStep 5: Run marginalizations")

	marginalize_parameters = _extract_set(parameters,
		default_marginalize_parameters, "marginalize_parameters")

	# The motifs are inserted into background loci. `_extract_set` has
	# already copied the top-level `loci`, the peaks, so the negatives are
	# set here unless the step names its own loci.
	marginalize_parameters["loci"] = (
		parameters["marginalize_parameters"]["loci"] or parameters["negatives"])
	_check_set(marginalize_parameters, "output_filename",
		parameters["name"] + "_marginalize/")
	_check_set(marginalize_parameters, "motifs", parameters["motifs"])

	_run_step(parameters, marginalize_cmd.run, "marginalize",
		marginalize_parameters)


def run(args):
	from cherimoya.io import normalize_signal_groups

	parameters = merge_parameters(args.parameters, default_pipeline_parameters)
	if parameters["skip"]:
		return

	for name, defaults in default_pipeline_parameters.items():
		if isinstance(defaults, dict):
			parameters[name] = {**copy.deepcopy(defaults),
				**(parameters[name] or {})}

	_checks.check_given(parameters, "name", "sequences", "signals")
	_validate_inputs(parameters)
	os.makedirs(os.path.dirname(parameters["name"]) or ".", exist_ok=True)

	for key in ("loci", "negatives"):
		if isinstance(parameters[key], str):
			parameters[key] = [parameters[key]]

	signal_files, _ = normalize_signal_groups(parameters["signals"])
	control_files, _ = normalize_signal_groups(parameters["controls"])
	_check_signals(parameters, signal_files, control_files)
	_check_steps(parameters, signal_files, control_files)

	# The steps up to the fit put what they make, such as the peaks and the
	# model, into `parameters`, where the later steps find it.
	if parameters["loci"] is None:
		_call_peaks(parameters, signal_files, control_files)
	_check_peaks(parameters)
	_convert_reads(parameters, signal_files, control_files)
	if parameters["negatives"] is None:
		_sample_negatives(parameters)

	_fit(parameters)
	attribute_parameters = _attribute(parameters)
	seqlet_parameters = _call_seqlets(parameters, attribute_parameters)
	_annotate_seqlets(parameters, seqlet_parameters)
	modisco_filename = _discover_motifs(parameters, attribute_parameters)
	_report_motifs(parameters, modisco_filename)
	if parameters["motifs"] is not None:
		_marginalize(parameters)
