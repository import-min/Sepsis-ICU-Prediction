"""Unit tests for the figures module.

Skipped automatically if matplotlib is not installed. The last test runs the real pipeline on fake
data (it needs scikit-learn) so the figures cannot drift out of step with the tables it writes.

Run from the repo root:  pytest -q
"""

import sys
from pathlib import Path

# Lets `pytest` find src/ without installing the package.
# Remove once the repo has a pyproject.toml and you run `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")

import matplotlib.image as mpimg

from sepsis_icu.figures import (
    BIN_ORDER,
    DEFAULT_MODEL,
    _choose_model,
    _error_sizes,
    _ordered,
    main,
    make_figures,
)

MODELS = ["sirs", "logistic_regression_latest", DEFAULT_MODEL]
NAN = np.nan


# ---------- hand-made result tables with the same columns the pipeline writes ----------

def metrics_table(models=MODELS, with_intervals=True):
    rows = []
    for i, model in enumerate(models):
        for metric, value in (("auroc", 0.7 + 0.05 * i), ("auprc", 0.2 + 0.1 * i), ("sensitivity", 0.3 + 0.1 * i),
                              ("ppv", 0.4 + 0.1 * i), ("prevalence", 0.05)):
            rows.append(
                {"model": model, "metric": metric, "estimate": value,
                 "ci_lower": value - 0.05 if with_intervals else NAN,
                 "ci_upper": value + 0.05 if with_intervals else NAN, "n_valid": 100 if with_intervals else 0}
            )
    return pd.DataFrame(rows)


def reliability_table(models=MODELS):
    rows = []
    for model in models:
        for b in range(10):
            n = 0 if b == 7 else 50 * (10 - b)
            rows.append(
                {"model": model, "bin_low": b / 10, "bin_high": (b + 1) / 10, "n": n,
                 "mean_predicted": NAN if n == 0 else b / 10 + 0.05,
                 "observed_rate": NAN if n == 0 else min(1.0, b / 10 + 0.08)}
            )
    return pd.DataFrame(rows)


def lead_bins_table(models=MODELS):
    rows = []
    for model in models:
        for i, name in enumerate(BIN_ORDER):
            rows.append({"model": model, "bin": name, "n_patients": 10 + i, "fraction": 0.25,
                         "ci_lower": 0.15, "ci_upper": 0.35})
    return pd.DataFrame(rows)


def trajectories_table(models=MODELS):
    rows = []
    for model in models:
        for group, slope in (("sepsis", 0.02), ("control", 0.0)):
            for offset in range(-24, 1):
                level = 0.1 + slope * (offset + 24)
                rows.append({"model": model, "group": group, "offset": offset, "n": 30, "mean": level,
                             "median": level, "q25": level - 0.05, "q75": level + 0.05})
    return pd.DataFrame(rows)


def subgroups_table(low_n=None):
    rows = []
    for variable, groups in (("age_group", ["<40", "40-64", "65-79", "80+"]), ("sex", ["female", "male"]),
                             ("unit", ["MICU", "SICU"])):
        for j, group in enumerate(groups):
            rows.append({"variable": variable, "group": group, "n_patients": 100, "n_septic_patients": 20 - j,
                         "n_hours": 3000, "sensitivity": 0.5 + 0.03 * j, "ppv": 0.4 + 0.02 * j,
                         "low_n": (j == 0) if low_n is None else low_n})
    return pd.DataFrame(rows)


def calibration_table(models=MODELS[1:], variants=("uncalibrated", "platt_dev", "isotonic_dev", "intercept_update_labeled_b")):
    rows = []
    for i, model in enumerate(models):
        for j, variant in enumerate(variants):
            rows.append({"model": model, "variant": variant, "auroc": 0.8, "brier": 0.05,
                         "calibration_intercept": -0.5 + 0.2 * j + 0.05 * i,
                         "calibration_slope": 0.6 + 0.1 * j, "ece": 0.02, "mean_predicted": 0.05, "observed_rate": 0.06})
    return pd.DataFrame(rows)


def shift_table(models=MODELS):
    rows = []
    values = {"auroc": 0.8, "auprc": 0.3, "prevalence": 0.05, "sensitivity": 0.5, "ppv": 0.4,
              "alerts_per_patient_day": 1.0, "calibration_intercept": -0.1, "calibration_slope": 0.9}
    for model in models:
        for metric, a in values.items():
            rows.append({"model": model, "metric": metric, "hospital_a": a, "hospital_b": a * 0.9, "difference": -0.1 * a})
    return pd.DataFrame(rows)


def write_folder(folder, final=False):
    folder.mkdir(parents=True, exist_ok=True)
    metrics_table().to_csv(folder / "metrics.csv", index=False)
    reliability_table().to_csv(folder / "reliability.csv", index=False)
    lead_bins_table().to_csv(folder / "lead_time_bins.csv", index=False)
    trajectories_table().to_csv(folder / "trajectories.csv", index=False)
    subgroups_table().to_csv(folder / "subgroups.csv", index=False)
    if final:
        calibration_table().to_csv(folder / "calibration_hour.csv", index=False)


def results_folder(tmp_path, dev=True, final=True):
    results = tmp_path / "results"
    if dev:
        write_folder(results / "dev")
    if final:
        write_folder(results / "final" / "holdout", final=True)
        write_folder(results / "final" / "hospital_b", final=True)
        shift_table().to_csv(results / "final" / "shift_holdout_vs_hospital_b.csv", index=False)
    return results


def assert_real_png(path):
    path = Path(path)
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", path.name
    pixels = mpimg.imread(path)
    assert pixels.shape[0] > 100 and pixels.shape[1] > 100, path.name
    assert pixels.std() > 0.01, f"{path.name} looks blank"


# ---------- drawing everything ----------

def test_a_complete_results_folder_gives_every_figure(tmp_path):
    results = results_folder(tmp_path)
    written = make_figures(str(results))
    names = sorted(p.name for p in written)
    expected = sorted(
        [f"{kind}_{d}.png" for d in ("dev", "holdout", "hospital_b")
         for kind in ("reliability", "metrics", "lead_time_bins", "trajectories", "subgroups")]
        + [f"calibration_{d}.png" for d in ("holdout", "hospital_b")]
        + ["shift_holdout_vs_hospital_b.png"]
    )
    assert names == expected and len(names) == 18
    assert all(p.parent == results / "figures" for p in written)
    for path in written:
        assert_real_png(path)


def test_a_development_only_run_gives_fewer_figures(tmp_path):
    results = results_folder(tmp_path, final=False)
    names = sorted(p.name for p in make_figures(str(results)))
    assert names == sorted(f"{kind}_dev.png" for kind in ("reliability", "metrics", "lead_time_bins", "trajectories", "subgroups"))


def test_a_missing_table_just_skips_that_figure(tmp_path):
    results = results_folder(tmp_path, final=False)
    (results / "dev" / "reliability.csv").unlink()
    names = {p.name for p in make_figures(str(results))}
    assert "reliability_dev.png" not in names and "metrics_dev.png" in names


def test_an_empty_table_is_skipped_too(tmp_path):
    results = results_folder(tmp_path, final=False)
    (results / "dev" / "subgroups.csv").write_text("")
    pd.DataFrame(columns=["model", "group", "offset", "n", "mean", "median", "q25", "q75"]).to_csv(
        results / "dev" / "trajectories.csv", index=False
    )
    names = {p.name for p in make_figures(str(results))}
    assert "subgroups_dev.png" not in names and "trajectories_dev.png" not in names and "metrics_dev.png" in names


def test_no_results_raises_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="run the pipeline"):
        make_figures(str(tmp_path / "nothing"))
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        make_figures(str(tmp_path / "empty"))


def test_figures_can_go_to_another_folder(tmp_path):
    results = results_folder(tmp_path, final=False)
    written = make_figures(str(results), out_dir=str(tmp_path / "paper" / "figs"))
    assert written and all(p.parent == tmp_path / "paper" / "figs" for p in written)
    assert not (results / "figures").exists()


# ---------- awkward data ----------

def test_missing_confidence_intervals_still_draw(tmp_path):
    results = results_folder(tmp_path, final=False)
    metrics_table(with_intervals=False).to_csv(results / "dev" / "metrics.csv", index=False)
    lead = lead_bins_table()
    lead[["ci_lower", "ci_upper"]] = NAN
    lead.to_csv(results / "dev" / "lead_time_bins.csv", index=False)
    for path in make_figures(str(results)):
        assert_real_png(path)


def test_an_interval_that_does_not_contain_the_estimate_does_not_crash(tmp_path):
    results = results_folder(tmp_path, final=False)
    metrics = metrics_table()
    metrics["ci_lower"] = metrics["estimate"] + 0.1   # a bootstrap interval can miss the point estimate
    metrics["ci_upper"] = metrics["estimate"] - 0.1
    metrics.to_csv(results / "dev" / "metrics.csv", index=False)
    assert_real_png(next(p for p in make_figures(str(results)) if p.name == "metrics_dev.png"))


@pytest.mark.parametrize("low_n", [True, False])
def test_subgroups_when_all_or_none_are_flagged_as_small(tmp_path, low_n):
    results = results_folder(tmp_path, final=False)
    subgroups_table(low_n=low_n).to_csv(results / "dev" / "subgroups.csv", index=False)
    assert_real_png(next(p for p in make_figures(str(results)) if p.name == "subgroups_dev.png"))


def test_calibration_with_only_the_original_variant(tmp_path):
    results = results_folder(tmp_path, dev=False)
    calibration_table(variants=("uncalibrated",)).to_csv(results / "final" / "holdout" / "calibration_hour.csv", index=False)
    assert_real_png(next(p for p in make_figures(str(results)) if p.name == "calibration_holdout.png"))


def test_a_model_the_figures_do_not_know_about_is_still_drawn(tmp_path):
    results = results_folder(tmp_path, final=False)
    models = MODELS + ["my_new_model"]
    metrics_table(models).to_csv(results / "dev" / "metrics.csv", index=False)
    reliability_table(models).to_csv(results / "dev" / "reliability.csv", index=False)
    assert len(make_figures(str(results))) == 5


# ---------- the model option ----------

def test_choose_model_defaults_to_the_main_model_then_the_first_available():
    assert _choose_model(MODELS, None) == DEFAULT_MODEL
    assert _choose_model(["qsofa", "sirs"], None) == "sirs"                 # first in the standard order
    assert _choose_model(["zzz", "aaa"], None) == "aaa"                     # unknown names: alphabetical
    assert _choose_model(MODELS, "sirs") == "sirs"


def test_choose_model_rejects_a_model_that_is_not_in_the_results():
    with pytest.raises(ValueError, match="not in the results"):
        _choose_model(MODELS, "nope")


def test_make_figures_passes_the_model_choice_on(tmp_path):
    results = results_folder(tmp_path)
    assert len(make_figures(str(results), model="sirs")) == 18
    with pytest.raises(ValueError, match="not in the results"):
        make_figures(str(results), model="nope")


# ---------- small helpers ----------

def test_error_sizes_are_never_negative_and_zero_when_missing():
    sizes = _error_sizes([0.5, 0.5, 0.5, 0.5], [0.4, 0.6, NAN, 0.5], [0.7, 0.4, 0.9, NAN])
    assert sizes.shape == (2, 4) and (sizes >= 0).all()
    assert sizes[0].tolist() == pytest.approx([0.1, 0.0, 0.0, 0.0])    # below the estimate
    assert sizes[1].tolist() == pytest.approx([0.2, 0.0, 0.4, 0.0])    # above the estimate


def test_models_are_ordered_baselines_first_then_models_then_unknown_ones():
    shuffled = ["zzz", DEFAULT_MODEL, "sirs", "aaa", "logistic_regression_latest", "icu_los"]
    assert _ordered(shuffled) == ["icu_los", "sirs", "logistic_regression_latest", DEFAULT_MODEL, "aaa", "zzz"]


# ---------- command line ----------

def test_command_line(tmp_path, capsys):
    results = results_folder(tmp_path, final=False)
    main(["--results", str(results), "--dpi", "60"])
    out = capsys.readouterr().out
    assert "5 figures written" in out and "metrics_dev.png" in out
    assert (results / "figures" / "metrics_dev.png").exists()


def test_command_line_with_no_results(tmp_path):
    with pytest.raises(FileNotFoundError):
        main(["--results", str(tmp_path / "nothing")])


# ---------- against the real pipeline ----------

def test_figures_from_a_real_pipeline_run(tmp_path):
    pytest.importorskip("sklearn")
    test_pipeline = pytest.importorskip("test_pipeline")
    from sepsis_icu.pipeline import run

    config = test_pipeline.make_world(tmp_path / "world")
    out = tmp_path / "results"
    run(config, final=True, results_dir=str(out), n_resamples=10, log=lambda message: None)

    written = make_figures(str(out), dpi=60)
    assert len(written) == 18
    for path in written:
        assert_real_png(path)
