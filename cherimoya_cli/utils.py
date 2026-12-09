# cherimoya_cli utilities
# Author: Jacob Schreiber <jmschreiber91@gmail.com>

import copy
import functools
import importlib
import os
import json


def _extract_set(parameters, defaults, name):
	subparameters = {
		key: parameters.get(key, None) for key in defaults if key in parameters
	}

	for parameter, value in parameters[name].items():
		if value is not None:
			subparameters[parameter] = value

	return subparameters


def _check_set(parameters, parameter, value):
	if parameters.get(parameter, None) == None:
		parameters[parameter] = value


def merge_parameters(parameters, default_parameters):
	"""Merge the provided parameters with the default parameters.


	Parameters
	----------
	parameters: str
		Name of the JSON folder with the provided parameters

	default_parameters: dict
		The default parameters for the operation.


	Returns
	-------
	params: dict
		The merged set of parameters.
	"""

	if isinstance(parameters, str):
		if not os.path.exists(parameters):
			raise FileNotFoundError("Parameter file not found: '{}'"
				.format(parameters))

		with open(parameters, "r") as infile:
			parameters = json.load(infile)

	# Keys whose default is None and which may simply be left out.
	unset_parameters = ("controls", "warning_threshold", "early_stopping",
		"exclusion_lists", "loss_weights", "model", "motifs", "progress_bar",
		"training_loader", "validation_data", "steps_per_epoch")
	for parameter, value in default_parameters.items():
		if parameter not in parameters:
			if value is None and parameter not in unset_parameters:
				raise ValueError("Must provide value for '{}'. Set it to "
					"null if this step is supposed to produce it."
					.format(parameter))

			# A copy, so that a caller writing into a nested dict does not
			# change the defaults for the next run in the same process.
			parameters[parameter] = copy.deepcopy(value)

	return parameters


def load_callable(spec):
	"""Import the function a JSON key names, with any arguments bound.

	The name is ``"package.module:attribute"``, the form console-script
	entry points use, and the attribute may be dotted to reach into a
	class. A dict ``{"target": name, "kwargs": {...}}`` binds the keyword
	arguments with :func:`functools.partial`, which is how a JSON file
	supplies everything the function needs other than what cherimoya
	passes it at run time.


	Parameters
	----------
	spec: str or dict
		The name, or a dict holding the name under ``"target"`` and,
		optionally, the arguments to bind under ``"kwargs"``.


	Returns
	-------
	function: callable
		The imported object, or a partial of it.
	"""

	kwargs = {}
	if isinstance(spec, dict):
		unknown = set(spec) - {"target", "kwargs"}
		if "target" not in spec or unknown:
			raise ValueError("A callable is given as {{\"target\": "
				"\"package.module:attribute\", \"kwargs\": {{...}}}}; got "
				"keys {}.".format(sorted(spec)))

		spec, kwargs = spec["target"], spec.get("kwargs") or {}
		if not isinstance(kwargs, dict):
			raise ValueError("The kwargs of {!r} must be a dict; got {!r}."
				.format(spec, type(kwargs).__name__))

	if (not isinstance(spec, str) or spec.count(":") != 1
		or "" in spec.split(":")):
		raise ValueError("A callable is named \"package.module:attribute\"; "
			"got {!r}.".format(spec))

	module_name, attribute = spec.split(":")
	try:
		target = importlib.import_module(module_name)
	except ImportError as error:
		raise ImportError("Cannot import {!r} for {}: {}".format(module_name,
			spec, error)) from error

	for name in attribute.split("."):
		try:
			target = getattr(target, name)
		except AttributeError as error:
			raise AttributeError("Cannot find {}: {}".format(spec, error)
				) from error

	if not callable(target):
		raise TypeError("{} is not callable.".format(spec))

	return functools.partial(target, **kwargs) if kwargs else target
