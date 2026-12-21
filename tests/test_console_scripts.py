"""Every command listed under [project.scripts] in pyproject.toml must point at a real function.

A typo in that list would install a command that crashes on first use, and nothing else in the test
suite would notice. This reads the list straight from pyproject.toml, so it also covers any command
added later.

Run from the repo root:  pytest -q
"""

import importlib
import re
import sys
from pathlib import Path

# Lets `pytest` find src/ without installing the package.
# Remove once the repo has a pyproject.toml and you run `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def listed_commands():
    """(command, module, function) for every line in [project.scripts]."""
    text = PYPROJECT.read_text()
    section = re.search(r"^\[project\.scripts\]\s*\n(.*?)(?=^\[|\Z)", text, re.S | re.M)
    if section is None:
        return []
    return re.findall(r'^\s*([\w.-]+)\s*=\s*"([\w.]+):(\w+)"\s*$', section.group(1), re.M)


COMMANDS = listed_commands()


def test_pyproject_lists_at_least_one_command():
    assert COMMANDS, "no commands found under [project.scripts] in pyproject.toml"


@pytest.mark.parametrize("command, module, function", COMMANDS)
def test_each_command_points_at_a_real_function(command, module, function):
    target = getattr(importlib.import_module(module), function, None)
    assert callable(target), f"{command} -> {module}:{function} does not exist"


@pytest.mark.parametrize("command, module, function", COMMANDS)
def test_each_command_answers_help_and_exits_cleanly(command, module, function, capsys):
    main = getattr(importlib.import_module(module), function)
    with pytest.raises(SystemExit) as stopped:
        main(["--help"])
    assert stopped.value.code == 0
    assert "usage" in capsys.readouterr().out.lower()
