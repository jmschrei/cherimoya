# cherimoya_cli data
# Author: Jacob Schreiber <jmschreiber91@gmail.com>

"""
Loading of the loci and signals that the settings of a command name.
"""


def has_loci(loci, chroms):
	"""Whether any locus is on `chroms`. `extract_loci` raises an error when
	none is."""

	from tangermeme.io import _interleave_loci

	return len(_interleave_loci(loci, chroms)) > 0


def open_tracks(parameters, signal_files, control_files):
	"""Open the files from `normalize_signal_groups` and find the dtypes to hold
	them in, as arguments of `extract_loci`."""

	from cherimoya.io import _open_signals
	from cherimoya.io import _resolve_dtype

	signals = _open_signals(signal_files)
	controls = _open_signals(control_files)
	return {
		"signals": signals,
		"in_signals": controls,
		"signal_dtype": _resolve_dtype(parameters["signal_dtype"], signals),
		"in_signal_dtype": _resolve_dtype(parameters["control_dtype"], controls),
	}


def locus_arguments(parameters, loci, chroms):
	"""The arguments of `extract_loci` that every command gives it.

	The commands call `extract_loci` themselves, since its warnings name the line
	that called it and Python shows a repeated one once per line."""

	return {
		"sequences": parameters["sequences"],
		"loci": loci,
		"chroms": chroms,
		"in_window": parameters["in_window"],
		"max_jitter": 0,
		"exclusion_lists": parameters["exclusion_lists"],
		"ignore": list("QWERYUIOPSDFHJKLZXVBNM"),
		"verbose": parameters["verbose"],
	}
