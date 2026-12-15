"""Every run records which version of the code produced it.

Run from the repo root:  pytest -q
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

# Lets `pytest` find src/ without installing the package.
# Remove once the repo has a pyproject.toml and you run `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

pytest.importorskip("sklearn")

import sepsis_icu.pipeline as pipeline
from sepsis_icu.pipeline import git_state
from test_pipeline import make_world, quiet

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def git(folder, *args):
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *args],
                   cwd=folder, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / "code.py").write_text("x = 1\n")
    git(tmp_path, "add", "code.py")
    git(tmp_path, "commit", "-q", "-m", "first")
    return tmp_path


@needs_git
def test_a_clean_checkout_gives_the_commit_and_not_dirty(repo):
    state = git_state(str(repo))
    assert len(state["git_commit"]) == 40 and set(state["git_commit"]) <= set("0123456789abcdef")
    assert state["git_dirty"] is False


@needs_git
def test_a_changed_tracked_file_makes_it_dirty(repo):
    (repo / "code.py").write_text("x = 2\n")
    assert git_state(str(repo))["git_dirty"] is True


@needs_git
def test_untracked_files_do_not_count(repo):
    (repo / "results.csv").write_text("a\n")
    assert git_state(str(repo))["git_dirty"] is False


@needs_git
def test_a_folder_that_is_not_a_repository_gives_none(tmp_path):
    assert git_state(str(tmp_path)) == {"git_commit": None, "git_dirty": None}


def test_a_missing_git_program_gives_none_instead_of_an_error(tmp_path, monkeypatch):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")
    monkeypatch.setattr(pipeline.subprocess, "run", no_git)
    assert git_state(str(tmp_path)) == {"git_commit": None, "git_dirty": None}


def test_run_info_records_the_code_version(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "git_state", lambda path=None: {"git_commit": "a" * 40, "git_dirty": False})
    world = make_world(tmp_path / "world", n_a=60, n_b=40)
    pipeline.run(world, results_dir=str(tmp_path / "out"), n_resamples=0, log=quiet)
    info = json.loads((tmp_path / "out" / "run_info.json").read_text())
    assert info["code_version"] == {"git_commit": "a" * 40, "git_dirty": False}
