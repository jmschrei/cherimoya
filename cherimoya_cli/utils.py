# cherimoya_cli utilities
# Author: Jacob Schreiber <jmschreiber91@gmail.com>

import copy
import difflib
import json
import os
import warnings

from . import defaults as _defaults


# The keys of a pipeline section where null is a setting of the step, such as
# no test evaluation, rather than a request for the pipeline's own value.
_NULL_IS_A_VALUE = ("chroms", "group", "min_total_steps", "n_loci",
	"num_threads", "test_chroms", "warning_threshold")


def _extract_set(parameters, defaults, name):
	subparameters = {
		key: parameters.get(key, None) for key in defaults if key in parameters
	}

	for parameter, value in parameters[name].items():
		if value is not None or parameter in _NULL_IS_A_VALUE:
			subparameters[parameter] = value

	return subparameters


def _check_set(parameters, parameter, value):
	if parameters.get(parameter, None) == None:
		parameters[parameter] = value


# The sections of a pipeline JSON that hold the settings of another command.
_SECTION_COMMANDS = {
	"fit_parameters": _defaults.default_fit_parameters,
	"attribute_parameters": _defaults.default_attribute_parameters,
	"seqlet_parameters": _defaults.default_seqlet_parameters,
	"annotation_parameters": _defaults.default_annotation_parameters,
	"marginalize_parameters": _defaults.default_marginalize_parameters,
}


def _warn_unknown_keys(parameters, defaults, filename):
	"""Warn about the keys of a JSON that no command reads.

	A step's JSON can hold the keys of other steps, as those that `fit` writes
	for `evaluate` do, but a pipeline's cannot."""

	is_pipeline = "fit_parameters" in defaults
	known = set(defaults)
	if is_pipeline:
		# `_extract_set` gives a step the top-level value of a setting that its
		# section leaves out.
		for name, step in _SECTION_COMMANDS.items():
			section = {**defaults[name], **(parameters.get(name) or {})}
			known.update(key for key in step if section.get(key) is None
				and not (key in section and key in _NULL_IS_A_VALUE))
	else:
		known = known.union(_defaults.default_evaluate_parameters,
			*_SECTION_COMMANDS.values())

	groups = [("", parameters, known)]
	if is_pipeline:
		groups += [(name + ".", parameters[name], set(section).union(
			_SECTION_COMMANDS.get(name, ()))) for name, section in
			defaults.items() if isinstance(section, dict)
			and isinstance(parameters.get(name), dict)]

	for prefix, given, known in groups:
		for key in given:
			if key in known:
				continue

			sections = [name for name, step in _SECTION_COMMANDS.items()
				if key in step]
			close = difflib.get_close_matches(key, known, n=1)
			hint = ""
			if is_pipeline and prefix == "" and sections:
				hint = " It belongs in `{}`.".format("` or `".join(sections))
			elif close:
				hint = " Did you mean `{}{}`?".format(prefix, close[0])
			warnings.warn("`{}{}` in {} is not a setting and has no effect.{}"
				.format(prefix, key, filename, hint), stacklevel=3)


# Settings that are null by default, with a value of their type.
_NULL_TYPES = {"early_stopping": 1, "progress_bar": True}


def _check_types(parameters, defaults, prefix=""):
	"""Raise an error for a number or a boolean in quotes, and make whole
	numbers written as 1e5 or 16.0 integers."""

	for key, default in defaults.items():
		value = parameters.get(key)
		default = _NULL_TYPES.get(key, default)
		if isinstance(default, dict) and isinstance(value, dict):
			# The pipeline leaves some defaults of a step null.
			_check_types(value, {**default, **_SECTION_COMMANDS.get(key, {})},
				prefix + key + ".")
		elif isinstance(value, str) and key != "devices" and isinstance(default,
			(bool, int, float)):
			raise ValueError("`{}{}` must be {} without quotes, got {!r}.".format(
				prefix, key, "true or false" if isinstance(default, bool)
				else "a number", value))
		elif (type(default) is int and isinstance(value, float)
			and value.is_integer()):
			parameters[key] = int(value)


def merge_parameters(parameters, default_parameters):
	"""Fill in the settings that are not given with their defaults.

	`parameters` is the path of a JSON file, or a dictionary, which is changed in
	place. An error is raised for a missing setting that must be given."""

	if isinstance(parameters, str):
		filename = parameters
		if not os.path.exists(filename):
			raise FileNotFoundError("Parameter file not found: '{}'"
				.format(filename))

		with open(filename, "r") as infile:
			try:
				parameters = json.load(infile)
			except json.JSONDecodeError as error:
				raise ValueError("{} is not valid JSON. {}. Look for a missing "
					"or extra comma or quote there or just before.".format(
						filename, error)) from None

		_warn_unknown_keys(parameters, default_parameters, filename)

	unset_parameters = ("controls", "warning_threshold", "early_stopping",
		"exclusion_lists", "loss_weights", "model", "motifs", "progress_bar")
	for parameter, value in default_parameters.items():
		if parameter not in parameters:
			if value is None and parameter not in unset_parameters:
				raise ValueError("Must provide value for '{}'. Set it to "
					"null if this step is supposed to produce it."
					.format(parameter))

			# A copy, so that a caller writing into a nested dict does not
			# change the defaults for the next run in the same process.
			parameters[parameter] = copy.deepcopy(value)

	_check_types(parameters, default_parameters)

	# An empty list of controls means none, which the commands take as null.
	if parameters.get("controls") == []:
		parameters["controls"] = None

	return parameters
