# cherimoya_cli pipeline command
# Author: Jacob Schreiber <jmschreiber91@gmail.com>


def _validate_inputs(parameters):
	"""Validate the inputs to the pipeline before any expensive work.

	Checks that local files referenced by the JSON and by the sections of the
	steps that will run exist, and that a track named as
	``"<file>#<track>"`` is in its figwig file. Remote files
	(http://, https://, gs://, s3://) are skipped because resolving them
	requires network access. Raises FileNotFoundError listing every
	missing path and track so users see all problems at once.

	The steps accept more in a section than the pipeline does at the top
	level: an empty value for none, ``~``, any URL that pandas opens, and a
	file that an earlier step makes. None of these is reported.

	The recursive ``_check`` walks lists, so it correctly handles the
	grouped ``signals``/``controls`` form (``list`` of ``str`` or
	``list`` of ``list[str]``).
	"""

	import os

	from figwig import FigWigReader

	from cherimoya.io import _figwig_track

	from .. import defaults as _defaults

	def _is_local(path):
		return not path.startswith(("http://", "https://", "gs://", "s3://"))

	missing = []
	track_names = {}

	def _found_by_step(path, made):
		return ("://" in path or os.path.exists(os.path.expanduser(path))
			or os.path.abspath(path).startswith(made))

	def _check(path, label, made=None):
		if path is None:
			return
		if isinstance(path, (list, tuple)):
			for p in path:
				_check(p, label, made)
			return
		if not _is_local(path) or os.path.exists(path):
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
	for key in keys:
		_check(parameters.get(key), key)

	fits = parameters["model"] is None
	made = tuple(os.path.abspath(path) for path in (parameters["name"],
		parameters["fit_parameters"].get("name"),
		parameters["seqlet_parameters"].get("output_filename"),
		parameters["annotation_parameters"].get("output_filename")) if path)
	has_motifs = parameters["motifs"] is not None
	annotates = (has_motifs
		or parameters["annotation_parameters"].get("motifs") is not None)
	for name, runs, read in (
		("fit_parameters", fits, _defaults.default_fit_parameters),
		("attribute_parameters", True, _defaults.default_attribute_parameters),
		("seqlet_parameters", True, _defaults.default_seqlet_parameters),
		("annotation_parameters", annotates,
			_defaults.default_annotation_parameters),
		("modisco_report_parameters", True, ("motifs",)),
		("marginalize_parameters", has_motifs,
			_defaults.default_marginalize_parameters)):
		section = parameters[name]
		if not runs or section.get("skip"):
			continue
		for key in keys:
			if key in read:
				_check(section.get(key) or None, "{}.{}".format(name, key),
					made)

	if missing:
		raise FileNotFoundError(
			"Pipeline cannot start; the following inputs are missing:\n  - "
			+ "\n  - ".join(missing)
		)


def run(args):
	import argparse
	import copy
	import json
	import os
	import subprocess
	import sys

	import pandas

	from cherimoya.io import _figwig_track
	from cherimoya.io import normalize_signal_groups

	from . import attribute as attribute_cmd
	from . import fit as fit_cmd
	from . import marginalize as marginalize_cmd
	from . import negatives as negatives_cmd
	from . import seqlets as seqlets_cmd
	from .. import _checks
	from ..defaults import (
		default_fit_parameters,
		default_attribute_parameters,
		default_seqlet_parameters,
		default_annotation_parameters,
		default_marginalize_parameters,
		default_pipeline_parameters,
	)
	from ..utils import _extract_set, _check_set, merge_parameters

	parameters = merge_parameters(args.parameters, default_pipeline_parameters)
	if parameters["skip"]:
		return

	for name, defaults in default_pipeline_parameters.items():
		if isinstance(defaults, dict):
			parameters[name] = {**copy.deepcopy(defaults),
				**(parameters[name] or {})}

	preprocess_parameters = parameters["preprocessing_parameters"]

	_checks.check_given(parameters, "name", "sequences", "signals")
	_validate_inputs(parameters)
	os.makedirs(os.path.dirname(parameters["name"]) or ".", exist_ok=True)

	for key in ("loci", "negatives"):
		if isinstance(parameters[key], str):
			parameters[key] = [parameters[key]]

	pname = parameters["name"]

	signal_files, _ = normalize_signal_groups(parameters["signals"])
	control_files, _ = normalize_signal_groups(parameters["controls"])

	ftypes = ".sam", ".bam", ".bed", ".bed.gz", ".tsv", ".tsv.gz"

	# A figwig track is read as it is, whatever its name ends in.
	def _is_reads(signal):
		return signal.endswith(ftypes) and _figwig_track(signal) is None

	def _is_track(signal):
		return (signal.lower().endswith((".bw", ".bigwig", ".fw"))
			or _figwig_track(signal) is not None)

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

	def _setting(section, key):
		value = section.get(key)
		return parameters[key] if value is None else value

	steps = {"attribute_parameters": ("chroms",)}
	if parameters["model"] is None:
		steps["fit_parameters"] = "training_chroms", "validation_chroms"
	if parameters["motifs"] is not None:
		steps["marginalize_parameters"] = ()
	steps = {name: keys for name, keys in steps.items()
		if not parameters[name].get("skip")}

	if "fit_parameters" in steps:
		section = parameters["fit_parameters"]
		_checks.check_splits(section)
		_checks.check_windows(_setting(section, "in_window"),
			_setting(section, "out_window"))

	if parameters["dry_run"]:
		print("Dry run: the JSON of each step is written, and nothing is run.")
	else:
		for name in steps:
			_checks.check_device(_setting(parameters[name], "device"))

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

	def _run_step(cmd_fn, json_path):
		"""Invoke a CLI step in-process by calling its run(args) directly."""
		if not parameters["dry_run"]:
			cmd_fn(argparse.Namespace(parameters=json_path))

	###
	# Step 0.1: Run MACS3 to call peaks if not provided
	###

	if parameters["loci"] is None:
		if preprocess_parameters["verbose"]:
			print("\nStep 0.1: Call peaks using MACS3.")

		if preprocess_parameters["callpeaks_format"] is None:
			if preprocess_parameters["fragments"]:
				file_format = "FRAG"
			else:
				fname = signal_files[0]

				if fname.endswith(".gz"):
					file_format = fname.split(".")[-2].upper()
				else:
					file_format = fname.split(".")[-1].upper()

				if preprocess_parameters["paired_end"]:
					file_format += "PE"

			preprocess_parameters["callpeaks_format"] = file_format

		cmd_args = [
			"macs3",
			"callpeak",
			"-f",
			preprocess_parameters["callpeaks_format"],
			"-g",
			str(preprocess_parameters["callpeaks_gsize"]),
			"-n",
			pname,
			"-q",
			str(preprocess_parameters["callpeaks_q"]),
			"-t",
		]

		cmd_args.extend(signal_files)

		if control_files is not None:
			cmd_args += ["-c"]
			cmd_args.extend(control_files)

		if preprocess_parameters["fragments"]:
			cmd_args += ["--max-count", "1"]

		parameters["loci"] = [pname + "_peaks.narrowPeak"]

		if not parameters["dry_run"]:
			subprocess.run(cmd_args, check=True)

	# The chromosomes of these steps are looked for in their peaks here, since
	# attribution would only raise after training. `fit` reports files that are
	# empty.
	for name, keys in steps.items():
		section = parameters[name]
		if keys:
			_checks.check_loci(_setting(section, "loci"),
				_setting(section, "sequences"),
				{"{}.{}".format(name, key): section[key] for key in keys},
				summits=name == "fit_parameters" and section["summits"],
				allow_empty=True)
	if parameters["negatives"] is None:
		_checks.check_loci(parameters["loci"], parameters["sequences"],
			all_chroms=True, allow_empty=True)

	###
	# Step 0.2: Convert from SAM/BAMs to bigwigs if provided
	###

	if _is_reads(signal_files[0]):
		if preprocess_parameters["verbose"]:
			print("Step 0.2: Convert data to bigWigs")
			if len(signal_files) > 1:
				print("Merging {} files into one experiment.".format(
					len(signal_files)))

		cmd_args = [
			"figwig",
			"bam2bw",
			"-s",
			parameters["sequences"],
			"-n",
			pname,
			"-ps",
			str(preprocess_parameters["pos_shift"]),
			"-ns",
			str(preprocess_parameters["neg_shift"]),
			"-sf",
			str(preprocess_parameters["scale_factor"]),
			"-p",
			str(preprocess_parameters["n_jobs"]),
		]

		if preprocess_parameters["read_depth"]:
			cmd_args += ["-r"]

		if preprocess_parameters["unstranded"]:
			cmd_args += ["-u"]

		if preprocess_parameters["fragments"]:
			cmd_args += ["-f"]

		if preprocess_parameters["verbose"]:
			cmd_args += ["-v"]

		cmd_args += signal_files
		if not parameters["dry_run"]:
			subprocess.run(cmd_args, check=True)

		if preprocess_parameters["unstranded"]:
			parameters["signals"] = [pname + ".bw"]
		else:
			parameters["signals"] = [[pname + ".+.bw", pname + ".-.bw"]]

	if control_files is not None:
		if _is_reads(control_files[0]):
			cmd_args = [
				"figwig",
				"bam2bw",
				"-s",
				parameters["sequences"],
				"-n",
				pname + ".control",
				"-ps",
				str(preprocess_parameters["pos_shift"]),
				"-ns",
				str(preprocess_parameters["neg_shift"]),
				"-p",
				str(preprocess_parameters["n_jobs"]),
			]

			if preprocess_parameters["read_depth"]:
				cmd_args += ["-r"]

			if preprocess_parameters["unstranded"]:
				cmd_args += ["-u"]

			if preprocess_parameters["fragments"]:
				cmd_args += ["-f"]

			if preprocess_parameters["verbose"]:
				cmd_args += ["-v"]

			cmd_args += control_files
			if not parameters["dry_run"]:
				subprocess.run(cmd_args, check=True)

			if preprocess_parameters["unstranded"]:
				parameters["controls"] = [pname + ".control.bw"]
			else:
				parameters["controls"] = [
					[pname + ".control.+.bw", pname + ".control.-.bw"]
				]

	###
	# Step 0.3: Identify GC-matched negative regions
	###

	if parameters["negatives"] is None:
		if preprocess_parameters["verbose"]:
			print("\nStep 0.3: Find GC-matched negative regions.")

		negatives_args = argparse.Namespace(
			peaks=(parameters["loci"][0] if len(parameters["loci"]) == 1
				else parameters["loci"]),
			fasta=parameters["sequences"],
			bigwig=None,
			output=pname + ".negatives.bed",
			bin_width=0.02,
			max_n_perc=0.1,
			beta=0.5,
			in_window=parameters["in_window"],
			out_window=parameters["out_window"],
			random_state=parameters["random_state"],
			verbose=preprocess_parameters["verbose"],
		)

		parameters["negatives"] = [pname + ".negatives.bed"]

		if not parameters["dry_run"]:
			negatives_cmd.run(negatives_args)

	###
	# Step 1: Fit a Cherimoya model to the provided data
	###

	if parameters["verbose"]:
		print("\nStep 1: Fitting a Cherimoya model")

	fit_parameters = _extract_set(parameters, default_fit_parameters, "fit_parameters")

	if parameters.get("model", None) == None:
		name = pname + ".fit.json"
		parameters["model"] = fit_parameters["name"] + ".torch"

		with open(name, "w") as outfile:
			outfile.write(json.dumps(fit_parameters, sort_keys=True, indent=4))

		# With more than one device, Lightning starts the other ranks by
		# re-running the current command, which here would re-run the whole
		# pipeline, so the fit gets a command line of its own.
		if fit_parameters.get("devices", default_fit_parameters["devices"]) != 1:
			if not parameters["dry_run"]:
				subprocess.run([sys.executable, "-m", "cherimoya_cli", "fit",
					"-p", name], check=True)
		else:
			_run_step(fit_cmd.run, name)

	###
	# Step 2: Calculate attributions
	###

	if parameters["verbose"]:
		print("\nStep 2: Calculating attributions")

	attribute_parameters = _extract_set(
		parameters, default_attribute_parameters, "attribute_parameters"
	)
	_check_set(attribute_parameters, "ohe_filename", pname + ".attributions.ohe.npz")
	_check_set(attribute_parameters, "attr_filename", pname + ".attributions.attr.npz")
	_check_set(attribute_parameters, "idx_filename", pname + ".attributions.idxs.npy")

	name = "{}.attribute.json".format(parameters["name"])
	with open(name, "w") as outfile:
		outfile.write(json.dumps(attribute_parameters, sort_keys=True, indent=4))

	_run_step(attribute_cmd.run, name)

	###
	# Step 3.1: Identify seqlets from attributions
	###

	if parameters["verbose"]:
		print("\nStep 3.1: Seqlet identification")

	seqlet_parameters = _extract_set(
		parameters, default_seqlet_parameters, "seqlet_parameters"
	)
	for key in "ohe_filename", "attr_filename", "idx_filename", "chroms":
		_check_set(seqlet_parameters, key, attribute_parameters[key])
	_check_set(seqlet_parameters, "output_filename", pname + ".seqlets.bed")

	# The attributions are of the attribute step's loci. `_extract_set` has
	# already copied the top-level `loci`.
	seqlet_parameters["loci"] = (parameters["seqlet_parameters"]["loci"]
		or attribute_parameters["loci"])

	name = "{}.seqlets.json".format(parameters["name"])
	with open(name, "w") as outfile:
		outfile.write(json.dumps(seqlet_parameters, sort_keys=True, indent=4))

	_run_step(seqlets_cmd.run, name)

	###
	# Step 3.2: Annotate seqlets using motif database
	###

	annotation_parameters = _extract_set(
		parameters, default_annotation_parameters, "annotation_parameters"
	)
	_check_set(annotation_parameters, "seqlet_filename",
		seqlet_parameters["output_filename"])
	_check_set(
		annotation_parameters, "output_filename", pname + ".seqlets_annotated.bed"
	)
	_check_set(annotation_parameters, "motifs", parameters["motifs"])

	annotation_parameters = merge_parameters(
		annotation_parameters, default_annotation_parameters
	)

	if annotation_parameters["motifs"] is not None and not annotation_parameters["skip"]:
		if parameters["verbose"]:
			print("\nStep 3.2: Seqlet annotation")

		cmd = ["ttl"]
		cmd += ["-f", annotation_parameters["sequences"]]
		cmd += ["-b", annotation_parameters["seqlet_filename"]]
		cmd += ["-s", str(annotation_parameters["n_score_bins"])]
		cmd += ["-m", str(annotation_parameters["n_median_bins"])]
		cmd += ["-a", str(annotation_parameters["n_target_bins"])]
		cmd += ["-c", str(annotation_parameters["n_cache"])]
		cmd += ["-j", str(annotation_parameters["n_jobs"])]

		if not annotation_parameters["reverse_complement"]:
			cmd += ["-r"]

		if annotation_parameters["motifs"] is not None:
			cmd += ["-t", annotation_parameters["motifs"]]

		if not parameters["dry_run"]:
			with open(annotation_parameters["output_filename"], "w") as f:
				subprocess.run(cmd, check=True, stdout=f)

			annotated_seqlets = pandas.read_csv(
				annotation_parameters["output_filename"],
				sep="\t",
				header=None,
				usecols=(3,),
				names=["motifs"],
			)

			seqlet_count = annotated_seqlets.value_counts()
			seqlet_count.to_csv(pname + ".motif_seqlet_count.tsv", sep="\t")

	###
	# Step 4.1: Run TF-MoDISco
	###

	if parameters["verbose"]:
		print("\nStep 4.1: TF-MoDISco motifs")

	modisco_parameters = parameters["modisco_motifs_parameters"]

	_check_set(modisco_parameters, "output_filename", pname + "_modisco_results.h5")
	_check_set(modisco_parameters, "verbose", parameters["verbose"])

	cmd = [
		"modisco",
		"motifs",
		"-s",
		attribute_parameters["ohe_filename"],
		"-a",
		attribute_parameters["attr_filename"],
		"-n",
		str(modisco_parameters["n_seqlets"]),
		"-o",
		modisco_parameters["output_filename"],
	]

	if modisco_parameters["verbose"]:
		cmd += ["-v"]

	if not parameters["dry_run"]:
		subprocess.run(cmd, check=True)

	###
	# Step 4.2: Generate the tf-modisco report
	###

	report_parameters = parameters["modisco_report_parameters"]
	_check_set(report_parameters, "verbose", parameters["verbose"])
	_check_set(report_parameters, "output_folder", pname + "_modisco/")
	_check_set(report_parameters, "motifs", parameters["motifs"])

	if report_parameters["verbose"]:
		print("\nStep 4.2: TF-MoDISco reports")

	if not parameters["dry_run"]:
		if report_parameters["motifs"] is not None:
			subprocess.run(
				[
					"modisco",
					"report",
					"-i",
					modisco_parameters["output_filename"],
					"-o",
					report_parameters["output_folder"],
					"-s",
					"./",
					"-m",
					report_parameters["motifs"],
				],
				check=True,
			)
		else:
			subprocess.run(
				[
					"modisco",
					"report",
					"-i",
					modisco_parameters["output_filename"],
					"-o",
					report_parameters["output_folder"],
					"-s",
					"./",
				],
				check=True,
			)

	###
	# Step 5: Marginalization experiments
	###

	if parameters["motifs"] is None:
		return

	if parameters["verbose"]:
		print("\nStep 5: Run marginalizations")

	marginalize_parameters = _extract_set(
		parameters, default_marginalize_parameters, "marginalize_parameters"
	)

	# The motifs are inserted into background loci. `_extract_set` has
	# already copied the top-level `loci`, the peaks, so the negatives are
	# set here unless the step names its own loci.
	marginalize_parameters["loci"] = (
		parameters["marginalize_parameters"]["loci"] or parameters["negatives"])
	_check_set(marginalize_parameters, "output_filename", pname + "_marginalize/")
	_check_set(marginalize_parameters, "motifs", parameters["motifs"])

	name = "{}.marginalize.json".format(parameters["name"])

	with open(name, "w") as outfile:
		outfile.write(json.dumps(marginalize_parameters, sort_keys=True, indent=4))

	_run_step(marginalize_cmd.run, name)
