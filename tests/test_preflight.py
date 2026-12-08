"""Unit tests for the preflight checks, the memory estimate, and the float32 feature table.

The memory tests tie the estimate to what build_features really allocates, so the numbers
preflight prints cannot drift away from the code.

Run from the repo root:  pytest -q
"""

import sys
import tracemalloc
from pathlib import Path

# Lets `pytest` find src/ without installing the package.
# Remove once the repo has a pyproject.toml and you run `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest
import yaml

import sepsis_icu.preflight as preflight
from sepsis_icu.features import build_features
from sepsis_icu.preflight import FAIL, OK, WARN, estimate_feature_memory, format_report, main, run_checks

NAN = np.nan


# ---------- fake Challenge-style folders ----------

def patient(n=15, septic=False, seed=0):
    rng = np.random.default_rng(seed)
    label = np.zeros(n, dtype=int)
    if septic:
        label[n // 2:] = 1
    data = {name: np.where(rng.random(n) < 0.4, NAN, rng.normal(50, 5, n))
            for name in ("HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "WBC", "PaCO2", "Lactate")}
    return pd.DataFrame({**data, "Age": 60.0, "Gender": 1, "Unit1": 1, "Unit2": 0, "HospAdmTime": -1.5,
                         "ICULOS": np.arange(1, n + 1), "SepsisLabel": label})


def write_hospital(folder, n_patients=12, seed=0, edit=None):
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n_patients):
        df = patient(n=10 + i, septic=(i % 3 == 0), seed=seed + i)
        if edit:
            df = edit(i, df)
        df.to_csv(folder / f"p{i + 1:06d}.psv", sep="|", index=False, na_rep="NaN")


def make_config(tmp_path, a_edit=None, b_edit=None, onset_verified=False, make_a=True, make_b=True):
    if make_a:
        write_hospital(tmp_path / "A", 12, seed=1, edit=a_edit)
    if make_b:
        write_hospital(tmp_path / "B", 8, seed=50, edit=b_edit)
    cfg = {
        "labels": {"onset_verified": onset_verified},
        "data": {"development_dir": str(tmp_path / "A"), "external_test_dir": str(tmp_path / "B"),
                 "time_column": "ICULOS", "label_column": "SepsisLabel"},
        "features": {"rolling_windows_hours": [3, 6, 12]},
        "paths": {"results_dir": str(tmp_path / "results")},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return str(path)


def by_name(checks):
    return {c.name: c for c in checks}


# ---------- a healthy setup ----------

def test_healthy_data_has_no_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(preflight, "total_memory_bytes", lambda: 64 * preflight.GB)
    checks = run_checks(make_config(tmp_path, onset_verified=True))
    assert not [c for c in checks if c.status == FAIL]
    assert not [c for c in checks if c.status == WARN]
    c = by_name(checks)
    assert "12 patient files" in c["hospital A: files"].message
    assert c["A and B: columns"].status == OK
    assert c["label shift"].status == OK and c["holdout"].status == OK


def test_the_unverified_label_shift_is_a_warning(tmp_path):
    c = by_name(run_checks(make_config(tmp_path, onset_verified=False)))
    assert c["label shift"].status == WARN and "onset_verified" in c["label shift"].message


def test_an_existing_final_marker_is_a_warning(tmp_path):
    config = make_config(tmp_path)
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "final_run.json").write_text("{}")
    assert by_name(run_checks(config))["holdout"].status == WARN


# ---------- things that would crash the run ----------

def test_missing_folders_fail_clearly(tmp_path):
    c = by_name(run_checks(make_config(tmp_path, make_a=False)))
    assert c["hospital A: folder"].status == FAIL and "not found" in c["hospital A: folder"].message
    assert c["hospital B: files"].status == OK


def test_a_folder_without_psv_files_fails(tmp_path):
    config = make_config(tmp_path)
    for f in (tmp_path / "B").glob("*.psv"):
        f.unlink()
    assert "no .psv files" in by_name(run_checks(config))["hospital B: folder"].message


def test_a_missing_required_column_fails_and_names_it(tmp_path):
    config = make_config(tmp_path, a_edit=lambda i, df: df.drop(columns=["WBC"]), b_edit=lambda i, df: df.drop(columns=["WBC"]))
    c = by_name(run_checks(config))
    assert c["hospital A: required columns"].status == FAIL and "WBC" in c["hospital A: required columns"].message


def test_a_missing_patient_column_only_warns(tmp_path):
    config = make_config(tmp_path, a_edit=lambda i, df: df.drop(columns=["Gender"]), b_edit=lambda i, df: df.drop(columns=["Gender"]))
    assert by_name(run_checks(config))["hospital A: patient columns"].status == WARN


def test_files_with_different_columns_fail(tmp_path):
    config = make_config(tmp_path, a_edit=lambda i, df: df.drop(columns=["Lactate"]) if i == 4 else df)
    c = by_name(run_checks(config))["hospital A: columns"]
    assert c.status == FAIL and "p000005.psv" in c.message


def test_hospital_a_and_b_with_different_columns_fail(tmp_path):
    config = make_config(tmp_path, b_edit=lambda i, df: df.drop(columns=["Lactate"]))
    assert by_name(run_checks(config))["A and B: columns"].status == FAIL


def test_rows_that_skip_an_hour_fail(tmp_path):
    def skip_an_hour(i, df):
        if i == 2:
            df = df.drop(index=3).reset_index(drop=True)   # remove one hour from the middle
        return df
    c = by_name(run_checks(make_config(tmp_path, a_edit=skip_an_hour)))["hospital A: hourly rows"]
    assert c.status == FAIL and "p000003.psv" in c.message


def test_labels_other_than_zero_or_one_fail(tmp_path):
    def bad_label(i, df):
        if i == 1:
            df.loc[0, "SepsisLabel"] = 2
        return df
    c = by_name(run_checks(make_config(tmp_path, a_edit=bad_label)))["hospital A: labels"]
    assert c.status == FAIL and "p000002.psv" in c.message


def test_labels_that_turn_off_or_start_on_are_warnings_with_counts(tmp_path):
    def odd_labels(i, df):
        if i == 0:
            df["SepsisLabel"] = 1                     # on from the first row
        if i == 3:
            df["SepsisLabel"] = 0
            df.loc[4:6, "SepsisLabel"] = 1            # on, then off again
        return df
    c = by_name(run_checks(make_config(tmp_path, a_edit=odd_labels)))["hospital A: labels"]
    assert c.status == WARN and "1 have a label that turns back off" in c.message and "1 start with the label already on" in c.message


def test_the_limit_option_counts_only_the_first_files(tmp_path):
    c = by_name(run_checks(make_config(tmp_path), limit=5))
    assert "5 patient files" in c["hospital A: files"].message


# ---------- memory ----------

def test_the_memory_check_compares_with_this_machine(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    for ram, expected in ((10_000, FAIL), (None, WARN), (64 * preflight.GB, OK)):
        monkeypatch.setattr(preflight, "total_memory_bytes", lambda ram=ram: ram)
        assert by_name(run_checks(config))["memory"].status == expected


def test_the_memory_check_warns_when_it_will_be_tight(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    real = by_name(run_checks(config))["memory"].message
    assert "feature columns" in real and "GB" in real
    # The small fake data needs only its fixed 0.2 GB cushion, so a 0.25 GB machine is "tight" but not failing.
    monkeypatch.setattr(preflight, "total_memory_bytes", lambda: int(0.25 * preflight.GB))
    assert by_name(run_checks(config))["memory"].status == WARN


def test_estimate_numbers_for_the_real_sized_case():
    est = estimate_feature_memory(97_500, 34, 3)
    assert est["columns"] == 510
    assert est["table_bytes"] == 97_500 * 510 * 4
    assert est["fitting_bytes"] == 2 * est["table_bytes"]
    assert est["build_peak_bytes"] >= 1.24e9 * 97_500 / 390_000          # at least the measured 97,500-row peak
    assert estimate_feature_memory(390_000, 34, 3)["build_peak_bytes"] >= 1.24e9    # and the measured 390,000-row peak
    assert estimate_feature_memory(97_500, 34, 3, dtype="float64")["table_bytes"] == 2 * est["table_bytes"]
    assert estimate_feature_memory(97_500, 34, 3, missingness_indicators=False)["columns"] == 34 * 13


# ---------- the estimate against the real feature table ----------

def feature_data(n_patients=200, length=30, seed=0):
    rng = np.random.default_rng(seed)
    n = n_patients * length
    df = pd.DataFrame({"patient_id": np.repeat([f"p{i:04d}" for i in range(n_patients)], length),
                       "ICULOS": np.tile(np.arange(1, length + 1), n_patients)})
    names = [f"v{j}" for j in range(8)]
    for name in names:
        df[name] = np.where(rng.random(n) < 0.5, NAN, rng.normal(0, 1, n))
    return df, names


def test_the_real_feature_table_is_exactly_the_estimated_size():
    df, names = feature_data()
    windows = [3, 6]
    est = estimate_feature_memory(len(df), len(names), len(windows))
    out = build_features(df, names, windows=windows, dtype="float32")
    features = out.drop(columns=["patient_id", "ICULOS"])
    assert features.shape == (len(df), est["columns"])
    assert (features.dtypes == np.float32).all()
    assert features.memory_usage(index=False, deep=True).sum() == est["table_bytes"]


def test_float32_features_match_float64_and_keep_the_column_order():
    df, names = feature_data()
    wide = build_features(df, names, windows=[3, 6])
    narrow = build_features(df, names, windows=[3, 6], dtype="float32")
    assert list(wide.columns) == list(narrow.columns)
    assert wide["patient_id"].equals(narrow["patient_id"]) and wide["ICULOS"].equals(narrow["ICULOS"])
    features = [c for c in wide.columns if c not in ("patient_id", "ICULOS")]
    assert (wide[features].dtypes == np.float64).all()                     # the default is unchanged
    np.testing.assert_allclose(narrow[features].to_numpy(dtype=float), wide[features].to_numpy(), rtol=1e-5, atol=1e-5)
    assert (narrow[features].isna().to_numpy() == wide[features].isna().to_numpy()).all()


def test_the_missingness_flags_are_still_zero_or_one():
    df, names = feature_data()
    out = build_features(df, names, windows=[3], dtype="float32")
    flags = out[[f"{n}_observed" for n in names]].to_numpy()
    assert set(np.unique(flags)) <= {0.0, 1.0}


def test_an_unsupported_dtype_is_rejected():
    df, names = feature_data(n_patients=5)
    for bad in ("int32", "float16", "object"):
        with pytest.raises(ValueError, match="float32"):
            build_features(df, names, windows=[3], dtype=bad)


def test_building_features_never_needs_much_more_than_the_finished_table():
    df, names = feature_data(n_patients=600, length=30)        # 18,000 rows
    windows = [3, 6, 12]
    table = estimate_feature_memory(len(df), len(names), len(windows))["table_bytes"]
    tracemalloc.start()
    out = build_features(df, names, windows=windows, dtype="float32")
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert out.shape[0] == len(df)
    # Before the fix this was about 8 times the table; it should stay within a few times at most.
    assert peak < 3.5 * table, f"peak {peak / table:.1f}x the table"


# ---------- the report and the command line ----------

def test_the_report_lists_every_check_and_the_totals(tmp_path):
    checks = run_checks(make_config(tmp_path))
    report = format_report(checks)
    assert "[warn] label shift" in report and "[ ok ] hospital A: files" in report
    assert report.strip().endswith("failures")
    assert f"{sum(c.status == WARN for c in checks)} warnings" in report


def test_the_command_line_exit_code_reflects_failures(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(preflight, "total_memory_bytes", lambda: 64 * preflight.GB)
    assert main(["--config", make_config(tmp_path)]) == 0
    assert "0 failures" in capsys.readouterr().out
    broken = tmp_path / "broken"
    broken.mkdir()
    assert main(["--config", make_config(broken, make_a=False)]) == 1
    assert "[FAIL] hospital A: folder" in capsys.readouterr().out
