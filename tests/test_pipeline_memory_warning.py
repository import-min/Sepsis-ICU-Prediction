"""The pipeline warns up front when the feature tables may not fit in this machine's memory.

Uses the fake-data helpers from test_pipeline.py.

Run from the repo root:  pytest -q
"""

import sys
from pathlib import Path

# Lets `pytest` find src/ without installing the package.
# Remove once the repo has a pyproject.toml and you run `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

pytest.importorskip("sklearn")

import json

import sepsis_icu.pipeline as pipeline
from test_pipeline import make_world, quiet


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(tmp_path_factory.mktemp("memory_world"), n_a=60, n_b=40)


def memory_warnings(result):
    return [w for w in result["warnings"] if "memory may be tight" in w]


def test_a_small_machine_gets_a_warning_but_the_run_still_completes(world, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "total_memory_bytes", lambda: int(0.25 * pipeline.GB))
    messages = []
    result = pipeline.run(world, results_dir=str(tmp_path / "out"), n_resamples=0, log=messages.append)

    found = memory_warnings(result)
    assert len(found) == 1 and "GB" in found[0] and "this machine has 0.2 GB" in found[0]
    assert "preflight" in found[0] and "--limit" in found[0]
    assert any(m.startswith("WARNING: memory may be tight") for m in messages)
    assert (tmp_path / "out" / "dev" / "metrics.csv").exists()                      # not blocked
    info = json.loads((tmp_path / "out" / "run_info.json").read_text())
    assert any("memory may be tight" in w for w in info["warnings"])               # recorded with the results


def test_a_big_machine_gets_no_memory_warning(world, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "total_memory_bytes", lambda: 512 * pipeline.GB)
    result = pipeline.run(world, results_dir=str(tmp_path / "out"), n_resamples=0, log=quiet)
    assert memory_warnings(result) == []


def test_unreadable_machine_memory_gives_no_warning(world, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "total_memory_bytes", lambda: None)
    result = pipeline.run(world, results_dir=str(tmp_path / "out"), n_resamples=0, log=quiet)
    assert memory_warnings(result) == []


def test_final_mode_warns_too(world, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "total_memory_bytes", lambda: int(0.25 * pipeline.GB))
    result = pipeline.run(world, final=True, results_dir=str(tmp_path / "out"), n_resamples=0, log=quiet)
    assert len(memory_warnings(result)) == 1
    assert (tmp_path / "out" / "final_run.json").exists()                           # and still completes
