"""Tests for the cherimoya_cli utility helpers."""

import json

import pytest

from cherimoya_cli.utils import _check_set, _extract_set, merge_parameters


# --------- merge_parameters -----------------------------------------------

def test_merge_fills_in_missing_defaults(tmp_path):
	defaults = {'a': 1, 'b': 2, 'c': 3}
	user = {'a': 10}
	path = tmp_path / "p.json"
	path.write_text(json.dumps(user))
	out = merge_parameters(str(path), defaults)
	assert out == {'a': 10, 'b': 2, 'c': 3}


def test_merge_accepts_dict_directly():
	defaults = {'a': 1, 'b': 2}
	out = merge_parameters({'a': 5}, defaults)
	assert out['a'] == 5 and out['b'] == 2


def test_merge_raises_on_missing_required(tmp_path):
	"""Defaults of None are treated as required (with a small whitelist of
	exceptions like 'controls' and 'exclusion_lists')."""

	defaults = {'sequences': None, 'a': 1}
	path = tmp_path / "p.json"
	path.write_text(json.dumps({}))
	with pytest.raises(ValueError, match="sequences"):
		merge_parameters(str(path), defaults)


def test_merge_allows_none_for_unset_parameters(tmp_path):
	"""`controls`, `exclusion_lists`, `early_stopping`, etc. may be None."""

	defaults = {'controls': None, 'exclusion_lists': None}
	path = tmp_path / "p.json"
	path.write_text(json.dumps({}))
	out = merge_parameters(str(path), defaults)
	assert out['controls'] is None
	assert out['exclusion_lists'] is None


def test_merge_raises_on_missing_file():
	with pytest.raises(FileNotFoundError):
		merge_parameters("/no/such/file.json", {'a': 1})


# --------- _check_set ------------------------------------------------------

def test_check_set_only_writes_when_missing():
	d = {'a': 5}
	_check_set(d, 'a', 99)
	_check_set(d, 'b', 99)
	assert d == {'a': 5, 'b': 99}


def test_check_set_treats_none_as_missing():
	d = {'a': None}
	_check_set(d, 'a', 7)
	assert d == {'a': 7}


# --------- _extract_set ----------------------------------------------------

def test_extract_set_combines_top_level_with_subdict_overrides():
	defaults = {'in_window': 100, 'out_window': 50}
	parameters = {
		'in_window': 200,
		'out_window': 80,
		'fit_parameters': {
			'in_window': None,        # falls through to top-level (200)
			'out_window': 40,         # explicit override (40)
		},
	}
	out = _extract_set(parameters, defaults, 'fit_parameters')
	assert out['in_window'] == 200
	assert out['out_window'] == 40


def test_merge_parameters_does_not_share_the_default_dicts():
	"""A caller that writes into a filled-in nested dict, as the pipeline
	does, must not change the defaults the next run starts from."""

	from cherimoya_cli.utils import merge_parameters

	defaults = {"nested": {"output_filename": None}, "flag": 1}
	merged = merge_parameters({}, defaults)
	merged["nested"]["output_filename"] = "first_run.h5"

	assert defaults["nested"]["output_filename"] is None


# --------- load_callable --------------------------------------------------

def test_load_callable_imports_the_named_attribute():
	import os.path

	from cherimoya_cli.utils import load_callable

	assert load_callable("os.path:join") is os.path.join


def test_load_callable_follows_a_dotted_attribute():
	from collections import OrderedDict

	from cherimoya_cli.utils import load_callable

	assert load_callable("collections:OrderedDict.fromkeys") == \
		OrderedDict.fromkeys


def test_load_callable_binds_the_kwargs():
	from cherimoya_cli.utils import load_callable

	function = load_callable({"target": "builtins:int",
		"kwargs": {"base": 2}})

	assert function("101") == 5


@pytest.mark.parametrize("spec", ["builtins:int", {"target": "builtins:int"},
	{"target": "builtins:int", "kwargs": None}])
def test_load_callable_without_kwargs_returns_the_attribute(spec):
	from cherimoya_cli.utils import load_callable

	assert load_callable(spec) is int


@pytest.mark.parametrize("spec", ["os.path.join", "os:path:join", 3,
	{"kwargs": {}}, {"target": "os.path:join", "args": []}, "os.path:",
	":join", {"target": "builtins:int", "kwargs": [1]}])
def test_load_callable_rejects_a_malformed_name(spec):
	from cherimoya_cli.utils import load_callable

	with pytest.raises(ValueError):
		load_callable(spec)


def test_load_callable_rejects_what_cannot_be_called():
	from cherimoya_cli.utils import load_callable

	with pytest.raises(TypeError, match="math:pi"):
		load_callable("math:pi")


def test_merge_allows_the_data_functions_to_be_left_out():
	from cherimoya_cli.utils import merge_parameters

	out = merge_parameters({}, {"training_loader": None,
		"validation_data": None})

	assert out == {"training_loader": None, "validation_data": None}


@pytest.mark.parametrize("spec,error", [("no_such_module_xyz:f", ImportError),
	("os.path:no_such_attribute", AttributeError)])
def test_load_callable_names_the_spec_it_could_not_find(spec, error):
	from cherimoya_cli.utils import load_callable

	with pytest.raises(error, match=spec):
		load_callable(spec)
