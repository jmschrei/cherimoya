# cherimoya_cli marginalize command
# Author: Jacob Schreiber <jmschreiber91@gmail.com>


def run(args):

	import numpy

	from bpnetlite.marginalize import marginalization_report
	from tangermeme.io import extract_loci

	from cherimoya import Cherimoya
	from cherimoya import ControlWrapper
	from .._checks import check_device
	from .._checks import check_given
	from .._checks import check_loci
	from ..defaults import default_marginalize_parameters
	from ..utils import merge_parameters

	parameters = merge_parameters(args.parameters, default_marginalize_parameters)
	if parameters["skip"]:
		return

	check_given(parameters, "model")
	check_device(parameters["device"])
	check_loci(parameters["loci"], parameters["sequences"],
		{"chroms": parameters["chroms"]})

	###

	model = Cherimoya.load(parameters["model"], device=parameters["device"],
		compile=parameters["compile"],
		compile_mode=parameters["compile_mode"])
	check_given(parameters, "motifs")

	if model.n_control_tracks > 0:
		model = ControlWrapper(model)

	# `extract_loci` stops at `n_loci`, i.e. returns the first `n_loci`
	# rows, so capping it here would leave the shuffle below permuting a
	# set already chosen by file order. Costs the whole file in memory,
	# which is why the unshuffled path still caps.
	extract_n_loci = None if parameters["shuffle"] else parameters["n_loci"]

	X = extract_loci(
		sequences=parameters["sequences"],
		loci=parameters["loci"],
		chroms=parameters["chroms"],
		in_window=parameters["in_window"],
		max_jitter=0,
		exclusion_lists=parameters["exclusion_lists"],
		ignore=list("QWERYUIOPSDFHJKLZXVBNM"),
		n_loci=extract_n_loci,
		verbose=parameters["verbose"],
	).float()

	if parameters["shuffle"] == True:
		idxs = numpy.arange(X.shape[0])
		numpy.random.RandomState(parameters["random_state"]).shuffle(idxs)
		X = X[idxs]

	if parameters["n_loci"] is not None:
		X = X[: parameters["n_loci"]]

	marginalization_report(
		model,
		parameters["motifs"],
		X,
		parameters["output_filename"],
		attributions=parameters["attributions"],
		batch_size=parameters["batch_size"],
		minimal=parameters["minimal"],
		device=parameters["device"],
		verbose=parameters["verbose"],
	)
