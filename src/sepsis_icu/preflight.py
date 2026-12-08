"""Check the data and the machine before a real run.

    python -m sepsis_icu.preflight --config configs/default.yaml

Reads a small sample of the .psv files (the first 50 per hospital by default) and tells you, in plain
words, what will break before you spend hours finding out:

  * the folders exist and hold .psv files
  * every file has the same columns, and the columns the code needs
  * rows are consecutive hours (the window features stop otherwise)
  * labels are 0 or 1; how many labels turn back off; how many start at the first row
  * hospital A and hospital B have the same columns
  * whether the feature tables will fit in this machine's memory
  * the label shift has been verified, and the holdout has not been evaluated yet

Each line is ok, warn or fail. The exit code is 1 if anything fails, so it can gate a script.

The memory numbers are estimates. Building features peaked near 0.45 GB at 97,500 rows and 1.24 GB at
390,000 rows with 510 float32 feature columns; the formula below is a slightly cautious fit to those
two measurements. "Fitting" counts the copies the pipeline holds while models train: the feature
table plus the array handed to the model. Nothing here has been measured on the full data.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import yaml

from sepsis_icu.baselines import REQUIRED_COLUMNS
from sepsis_icu.data import STATIC_COLUMNS, value_columns

OK, WARN, FAIL = "ok", "warn", "fail"
GB = 1e9
FINAL_MARKER = "final_run.json"


@dataclass(frozen=True)
class Check:
    name: str
    status: str   # ok, warn or fail
    message: str


# ---------- memory ----------

def estimate_feature_memory(
    n_rows: int,
    n_variables: int,
    n_windows: int,
    dtype: str = "float32",
    missingness_indicators: bool = True,
) -> Dict[str, float]:
    """Rough memory needs for one hospital's feature table, in bytes.

    columns: feature columns per row. Each variable gives its latest value, four statistics per
    window (mean, min, max, change), and two missingness columns.
    table_bytes: the finished table.
    build_peak_bytes: the peak while building it (a cautious fit to measurements).
    fitting_bytes: the table plus the copy handed to the model.
    """
    n_columns = n_variables * (1 + 4 * n_windows + (2 if missingness_indicators else 0))
    table = n_rows * n_columns * np.dtype(dtype).itemsize
    return {
        "columns": n_columns,
        "table_bytes": float(table),
        "build_peak_bytes": 1.5 * table + 0.2 * GB,
        "fitting_bytes": 2.0 * table,
    }


def total_memory_bytes() -> Optional[int]:
    """Physical memory of this machine, or None where it cannot be found (for example Windows)."""
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, ValueError, OSError):
        return None


# ---------- checks ----------

def _names(files: Sequence[Path], limit: int = 3) -> str:
    shown = ", ".join(f.name for f in files[:limit])
    return shown + (f" and {len(files) - limit} more" if len(files) > limit else "")


def _check_hospital(label: str, folder: Optional[str], sample_files: int, limit: Optional[int], time_col: str, label_col: str):
    """Checks for one hospital. Returns (checks, info) where info is None if the folder is unusable."""
    checks: List[Check] = []
    if not folder or not Path(folder).is_dir():
        return [Check(f"{label}: folder", FAIL, f"folder not found: {folder}")], None
    files = sorted(Path(folder).glob("*.psv"))
    if limit is not None:
        files = files[:limit]
    if not files:
        return [Check(f"{label}: folder", FAIL, f"no .psv files in {folder}")], None
    checks.append(Check(f"{label}: files", OK, f"{len(files):,} patient files in {folder}"))

    sample = files[:sample_files]
    frames = [pd.read_csv(f, sep="|") for f in sample]
    header = list(frames[0].columns)

    mismatched = [f for f, fr in zip(sample, frames) if list(fr.columns) != header]
    if mismatched:
        checks.append(Check(f"{label}: columns", FAIL, f"{_names(mismatched)} have different columns from {sample[0].name}"))
    else:
        checks.append(Check(f"{label}: columns", OK, f"all {len(sample)} sampled files have the same {len(header)} columns"))

    needed = [time_col, label_col, *REQUIRED_COLUMNS]
    missing = [c for c in needed if c not in header]
    if missing:
        checks.append(Check(f"{label}: required columns", FAIL, f"missing {missing}; the code needs them"))
    else:
        checks.append(Check(f"{label}: required columns", OK, "time, label and the baseline score inputs are present"))
    missing_static = [c for c in STATIC_COLUMNS if c not in header]
    if missing_static:
        checks.append(Check(f"{label}: patient columns", WARN, f"missing {missing_static}; subgroup tables will show 'unknown'"))
    else:
        checks.append(Check(f"{label}: patient columns", OK, "age, sex, unit and admission-time columns are present"))

    if missing:
        return checks, None   # the remaining checks need those columns

    gaps = [f for f, fr in zip(sample, frames) if not (np.diff(fr[time_col].to_numpy(dtype=float)) == 1).all()]
    if gaps:
        checks.append(Check(f"{label}: hourly rows", FAIL, f"{_names(gaps)} are not consecutive hours; window features stop on this"))
    else:
        checks.append(Check(f"{label}: hourly rows", OK, "sampled patients have consecutive hourly rows"))

    bad_labels = [f for f, fr in zip(sample, frames) if not fr[label_col].isin([0, 1]).all()]
    if bad_labels:
        checks.append(Check(f"{label}: labels", FAIL, f"{_names(bad_labels)} have labels other than 0 or 1"))
    else:
        septic = [fr[label_col].to_numpy() for fr in frames if (fr[label_col] == 1).any()]
        turns_off = sum(1 for y in septic if (np.diff(y) < 0).any())
        left_censored = sum(1 for y in septic if y[0] == 1)
        note = f"{len(septic)} of {len(sample)} sampled patients become septic"
        if turns_off or left_censored:
            checks.append(Check(
                f"{label}: labels", WARN,
                f"{note}; {turns_off} have a label that turns back off, {left_censored} start with the label already on",
            ))
        else:
            checks.append(Check(f"{label}: labels", OK, f"{note}; none turn back off or start already on"))

    info = {
        "n_files": len(files),
        "mean_rows": float(np.mean([len(fr) for fr in frames])),
        "n_variables": len(value_columns(frames[0], time_col=time_col, label_col=label_col)),
        "header": header,
    }
    return checks, info


def run_checks(config_path: str, sample_files: int = 50, limit: Optional[int] = None) -> List[Check]:
    """Run every preflight check for the config. Returns the checks in the order they ran."""
    cfg = yaml.safe_load(Path(config_path).read_text())
    data = cfg.get("data", {})
    time_col = data.get("time_column", "ICULOS")
    label_col = data.get("label_column", "SepsisLabel")
    windows = cfg.get("features", {}).get("rolling_windows_hours", [3, 6, 12])
    out_dir = Path(cfg.get("paths", {}).get("results_dir", "results"))

    checks: List[Check] = []
    infos = {}
    for label, key in (("hospital A", "development_dir"), ("hospital B", "external_test_dir")):
        found, info = _check_hospital(label, data.get(key), sample_files, limit, time_col, label_col)
        checks.extend(found)
        infos[label] = info

    a, b = infos["hospital A"], infos["hospital B"]
    if a and b:
        if a["header"] == b["header"]:
            checks.append(Check("A and B: columns", OK, "hospital A and hospital B have identical columns"))
        else:
            checks.append(Check("A and B: columns", FAIL, "hospital A and hospital B have different columns"))

    if a:
        est_a = estimate_feature_memory(int(a["n_files"] * a["mean_rows"]), a["n_variables"], len(windows))
        est_b = estimate_feature_memory(int(b["n_files"] * b["mean_rows"]), b["n_variables"], len(windows)) if b else None
        development = est_a["fitting_bytes"]
        final = development + (est_b["fitting_bytes"] if est_b else 0.0)
        peak = est_a["build_peak_bytes"]
        summary = (
            f"hospital A: about {int(a['n_files'] * a['mean_rows']):,} rows and {est_a['columns']} feature columns, "
            f"a {est_a['table_bytes'] / GB:.1f} GB table (building peaks near {peak / GB:.1f} GB); "
            f"development mode needs about {development / GB:.1f} GB, final mode about {final / GB:.1f} GB"
        )
        ram = total_memory_bytes()
        if ram is None:
            checks.append(Check("memory", WARN, summary + "; this machine's memory could not be read"))
        elif max(final, peak) > ram:
            checks.append(Check("memory", FAIL, f"{summary}, but this machine has {ram / GB:.1f} GB"))
        elif max(final, peak) > 0.7 * ram:
            checks.append(Check("memory", WARN, f"{summary}; this machine has {ram / GB:.1f} GB, so it will be tight"))
        else:
            checks.append(Check("memory", OK, f"{summary}; this machine has {ram / GB:.1f} GB"))

    if not bool(cfg.get("labels", {}).get("onset_verified", False)):
        checks.append(Check(
            "label shift", WARN,
            "labels.onset_verified is false: check the 6-hour label shift against the Challenge documentation "
            "before trusting any lead-time result",
        ))
    else:
        checks.append(Check("label shift", OK, "labels.onset_verified is true"))

    if (out_dir / FINAL_MARKER).exists():
        checks.append(Check("holdout", WARN, f"{out_dir / FINAL_MARKER} exists: the holdout and hospital B were already evaluated"))
    else:
        checks.append(Check("holdout", OK, "the holdout and hospital B have not been evaluated yet"))
    return checks


def format_report(checks: Sequence[Check]) -> str:
    tags = {OK: "[ ok ]", WARN: "[warn]", FAIL: "[FAIL]"}
    lines = [f"{tags[c.status]} {c.name}: {c.message}" for c in checks]
    counts = {s: sum(c.status == s for c in checks) for s in (OK, WARN, FAIL)}
    lines.append(f"\n{counts[OK]} ok, {counts[WARN]} warnings, {counts[FAIL]} failures")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check the data and the machine before a real run.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--sample", type=int, default=50, help="files to read per hospital (default 50)")
    parser.add_argument("--limit", type=int, default=None, help="pretend each hospital has only its first N files")
    args = parser.parse_args(argv)
    checks = run_checks(args.config, args.sample, args.limit)
    print(format_report(checks))
    return 1 if any(c.status == FAIL for c in checks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
