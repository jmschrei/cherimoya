"""Tests that the pipeline's sections agree with the commands that read them
and hold no object that a change elsewhere would reach."""

import pytest

from cherimoya_cli import defaults
from cherimoya_cli.utils import _SECTION_COMMANDS


@pytest.mark.parametrize("name", sorted(_SECTION_COMMANDS))
def test_a_section_gives_the_default_of_its_command_or_null(name):
	"""Null is the pipeline's own value. Any other value that differs would give
	a step other defaults in a pipeline than on its own."""

	command = _SECTION_COMMANDS[name]
	section = defaults.default_pipeline_parameters[name]

	assert {key: value for key, value in section.items()
		if value is not None and value != command[key]} == {}


def _mutable_objects(value):
	"""The ids of the lists and dicts in `value`, itself included."""

	if isinstance(value, dict):
		return [id(value)] + [i for v in value.values()
			for i in _mutable_objects(v)]
	if isinstance(value, list):
		return [id(value)] + [i for v in value for i in _mutable_objects(v)]
	return []


def test_the_pipeline_shares_no_list_or_dict_with_a_command():
	"""Changing the chromosomes of one section must not change another section
	or the defaults of a command."""

	pipeline = _mutable_objects(defaults.default_pipeline_parameters)
	commands = [i for command in _SECTION_COMMANDS.values()
		for i in _mutable_objects(command)]

	assert len(set(pipeline)) == len(pipeline)
	assert set(pipeline).isdisjoint(commands)
