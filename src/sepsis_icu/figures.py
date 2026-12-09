"""Draw figures from the tables the pipeline writes to results/.

    python -m sepsis_icu.figures --results results                  # writes results/figures/*.png
    python -m sepsis_icu.figures --results results --model qsofa    # trajectories and shift for another model

It only reads CSV files, so it never touches the data and can be re-run any time. Needs matplotlib
(pip install matplotlib). A figure is skipped if its table is missing, so a development-only run
simply gives fewer figures.

Figures, per dataset (dev = out-of-fold development patients, holdout, hospital_b):
  reliability_<dataset>.png        predicted vs observed risk by probability bin, probabilistic models
  metrics_<dataset>.png            AUROC, AUPRC, sensitivity, PPV with 95% bootstrap intervals
  lead_time_bins_<dataset>.png     share of septic patients first alerted early / intermediate / late / missed
  trajectories_<dataset>.png       score in the 24 hours before onset, septic patients vs matched controls
  subgroups_<dataset>.png          sensitivity and PPV by subgroup (hollow = few septic patients)
  calibration_<dataset>.png        calibration slope and intercept before and after recalibration (final only)
and one more:
  shift_holdout_vs_hospital_b.png  the main metrics on the holdout and on hospital B (final only)

Read the figures with the same caution as the tables: intervals come from resampling patients, and
the lead-time and trajectory figures depend on the 6-hour label shift being right.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

DEFAULT_MODEL = "gradient_boosting_with_missingness"

MODEL_ORDER = (
    "icu_los",
    "sirs",
    "qsofa",
    "news2_style",
    "logistic_regression_latest",
    "gradient_boosting_without_missingness",
    "gradient_boosting_with_missingness",
)
MODEL_LABELS = {
    "icu_los": "ICU length of stay",
    "sirs": "SIRS",
    "qsofa": "qSOFA",
    "news2_style": "NEWS2-style",
    "logistic_regression_latest": "Logistic regression",
    "gradient_boosting_without_missingness": "Gradient boosting (no missingness)",
    "gradient_boosting_with_missingness": "Gradient boosting",
}
MODEL_COLORS = {
    "icu_los": "#bdbdbd",
    "sirs": "#969696",
    "qsofa": "#737373",
    "news2_style": "#525252",
    "logistic_regression_latest": "#1f78b4",
    "gradient_boosting_without_missingness": "#33a02c",
    "gradient_boosting_with_missingness": "#e66101",
}
OTHER_COLOR = "#6a3d9a"

DATASET_FOLDERS = {"dev": ("dev",), "holdout": ("final", "holdout"), "hospital_b": ("final", "hospital_b")}
DATASET_TITLES = {"dev": "Development (out-of-fold)", "holdout": "Holdout", "hospital_b": "Hospital B"}

BIN_ORDER = ("early", "intermediate", "late", "missed_or_post_onset")
BIN_LABELS = ("Early", "Intermediate", "Late", "Missed or\nafter onset")
CALIBRATION_VARIANTS = ("uncalibrated", "platt_dev", "isotonic_dev", "intercept_update_labeled_b")
VARIANT_LABELS = {
    "uncalibrated": "Original",
    "platt_dev": "Platt\n(development)",
    "isotonic_dev": "Isotonic\n(development)",
    "intercept_update_labeled_b": "Intercept update\n(labeled part of B)",
}
KEY_METRICS = (("auroc", "AUROC"), ("auprc", "AUPRC"), ("sensitivity", "Sensitivity"), ("ppv", "PPV"))
SHIFT_METRICS = (
    ("auroc", "AUROC"), ("auprc", "AUPRC"), ("prevalence", "Prevalence"), ("sensitivity", "Sensitivity"),
    ("ppv", "PPV"), ("alerts_per_patient_day", "Alerts per\npatient-day"),
    ("calibration_intercept", "Calibration\nintercept"), ("calibration_slope", "Calibration\nslope"),
)


# ---------- helpers ----------

def _require_mpl():
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError as err:  # pragma: no cover
        raise ImportError("drawing figures needs matplotlib: pip install matplotlib") from err
    return Figure, FigureCanvasAgg


def _make_fig(*args, **kwargs):
    Figure, _ = _require_mpl()
    return Figure(*args, **kwargs)


def _read(path: Path) -> Optional[pd.DataFrame]:
    """The table at path, or None if it is missing or empty."""
    if not path.exists() or path.stat().st_size == 0:
        return None
    table = pd.read_csv(path)
    return table if len(table) else None


def _ordered(models) -> List[str]:
    known = [m for m in MODEL_ORDER if m in set(models)]
    return known + sorted(set(models) - set(known))


def _color(model: str) -> str:
    return MODEL_COLORS.get(model, OTHER_COLOR)


def _label(model: str) -> str:
    return MODEL_LABELS.get(model, model.replace("_", " "))


def _choose_model(models, requested: Optional[str]) -> str:
    models = list(models)
    if requested is not None:
        if requested not in models:
            raise ValueError(f"model '{requested}' is not in the results; available: {_ordered(models)}")
        return requested
    return DEFAULT_MODEL if DEFAULT_MODEL in models else _ordered(models)[0]


def _error_sizes(estimate, lower, upper) -> np.ndarray:
    """2 x n error-bar sizes. Never negative, and zero where an interval is missing."""
    estimate, lower, upper = (np.asarray(v, dtype=float) for v in (estimate, lower, upper))
    below = np.nan_to_num(estimate - lower, nan=0.0)
    above = np.nan_to_num(upper - estimate, nan=0.0)
    return np.vstack([np.clip(below, 0, None), np.clip(above, 0, None)])


def _save(fig, path: Path, dpi: int) -> Path:
    _, FigureCanvasAgg = _require_mpl()
    FigureCanvasAgg(fig)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


# ---------- one figure per table ----------

def plot_reliability(folder: Path, out: Path, dataset: str, dpi: int = 150) -> Optional[Path]:
    table = _read(folder / "reliability.csv")
    if table is None:
        return None
    fig = _make_fig(figsize=...)
    axes = fig.subplots(...) # or ax = fig.add_subplot(111)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    top = 0.0
    for model in _ordered(table["model"].unique()):
        d = table[(table["model"] == model) & (table["n"] > 0)].dropna(subset=["mean_predicted", "observed_rate"])
        if d.empty:
            continue
        ax.plot(d["mean_predicted"], d["observed_rate"], lw=1.0, alpha=0.5, color=_color(model))
        ax.scatter(d["mean_predicted"], d["observed_rate"], s=12 + 90 * np.sqrt(d["n"] / d["n"].max()),
                   color=_color(model), label=_label(model), zorder=3)
        top = max(top, d["mean_predicted"].max(), d["observed_rate"].max())
    top = min(1.0, top * 1.1) if top > 0 else 1.0
    ax.plot([0, top], [0, top], ls="--", lw=1, color="black", label="Perfect calibration")
    ax.set(xlim=(0, top), ylim=(0, top), xlabel="Predicted risk (bin average)", ylabel="Observed rate",
           title=f"Reliability: {DATASET_TITLES.get(dataset, dataset)}")
    ax.text(0.99, 0.01, "dot size = hours in the bin", transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
    ax.legend(fontsize=8, loc="upper left")
    return _save(fig, out / f"reliability_{dataset}.png", dpi)


def plot_metrics(folder: Path, out: Path, dataset: str, dpi: int = 150) -> Optional[Path]:
    table = _read(folder / "metrics.csv")
    if table is None:
        return None
    fig = _make_fig(figsize=...)
    axes = fig.subplots(...) # or ax = fig.add_subplot(111)
    models = _ordered(table["model"].unique())
    prevalence = table.loc[table["metric"] == "prevalence", "estimate"]
    fig, axes = plt.subplots(1, len(KEY_METRICS), figsize=(3.4 * len(KEY_METRICS), 0.45 * len(models) + 1.8), sharey=True)
    for ax, (metric, title) in zip(axes, KEY_METRICS):
        rows = table[table["metric"] == metric].set_index("model").reindex(models)
        for i, model in enumerate(models):
            r = rows.loc[model]
            if pd.isna(r["estimate"]):
                continue
            err = _error_sizes([r["estimate"]], [r["ci_lower"]], [r["ci_upper"]])
            ax.errorbar(r["estimate"], i, xerr=err, fmt="o", color=_color(model), capsize=3, lw=1.3)
        if metric == "auprc" and len(prevalence):
            ax.axvline(float(prevalence.iloc[0]), ls=":", color="black", lw=1)
            ax.text(float(prevalence.iloc[0]), 0.02, " prevalence", transform=ax.get_xaxis_transform(),
                    rotation=90, fontsize=7, va="bottom", ha="left")
        ax.set_title(title)
        ax.set_xlim(0, 1.05)
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(range(len(models)))
    axes[0].set_yticklabels([_label(m) for m in models])
    axes[0].invert_yaxis()
    fig.suptitle(f"{DATASET_TITLES.get(dataset, dataset)}: performance with 95% patient-level intervals", y=1.02)
    return _save(fig, out / f"metrics_{dataset}.png", dpi)


def plot_lead_time_bins(folder: Path, out: Path, dataset: str, dpi: int = 150) -> Optional[Path]:
    table = _read(folder / "lead_time_bins.csv")
    if table is None:
        return None
    fig = _make_fig(figsize=...)
    axes = fig.subplots(...) # or ax = fig.add_subplot(111)
    models = _ordered(table["model"].unique())
    width = 0.8 / len(models)
    x = np.arange(len(BIN_ORDER))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, model in enumerate(models):
        d = table[table["model"] == model].set_index("bin").reindex(BIN_ORDER)
        ax.bar(x + (i - (len(models) - 1) / 2) * width, d["fraction"].fillna(0), width, color=_color(model), label=_label(model),
               yerr=_error_sizes(d["fraction"], d["ci_lower"], d["ci_upper"]), error_kw={"lw": 0.8, "capsize": 1.5})
    ax.set_xticks(x)
    ax.set_xticklabels(BIN_LABELS)
    ax.set(ylabel="Share of septic patients", ylim=(0, 1),
           title=f"When was the first alert? {DATASET_TITLES.get(dataset, dataset)}")
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
    return _save(fig, out / f"lead_time_bins_{dataset}.png", dpi)


def plot_trajectories(folder: Path, out: Path, dataset: str, dpi: int = 150, model: Optional[str] = None) -> Optional[Path]:
    table = _read(folder / "trajectories.csv")
    if table is None:
        return None
    chosen = _choose_model(table["model"].unique(), model)
    fig = _make_fig(figsize=...)
    axes = fig.subplots(...) # or ax = fig.add_subplot(111)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for group, color, label in (("sepsis", "#c0392b", "Septic patients"), ("control", "#2c7fb8", "Matched controls")):
        g = table[(table["model"] == chosen) & (table["group"] == group)].sort_values("offset")
        if g.empty:
            continue
        ax.plot(g["offset"], g["median"], color=color, lw=2, label=f"{label} (median)")
        ax.fill_between(g["offset"], g["q25"], g["q75"], color=color, alpha=0.2, label=f"{label} (middle half)")
    ax.axvline(0, ls="--", color="black", lw=1)
    ax.set(xlabel="Hours relative to onset (0 = onset)", ylabel="Model score",
           title=f"{_label(chosen)}: score before onset, {DATASET_TITLES.get(dataset, dataset)}")
    ax.legend(fontsize=8)
    return _save(fig, out / f"trajectories_{dataset}.png", dpi)


def plot_subgroups(folder: Path, out: Path, dataset: str, dpi: int = 150) -> Optional[Path]:
    table = _read(folder / "subgroups.csv")
    if table is None:
        return None
    fig = _make_fig(figsize=...)
    axes = fig.subplots(...) # or ax = fig.add_subplot(111)
    labels, positions, flags = [], [], []
    y, previous = 0.0, None
    for row in table.itertuples(index=False):
        if previous is not None and row.variable != previous:
            y += 0.6
        labels.append(f"{row.variable}: {row.group}")
        positions.append(y)
        flags.append(bool(row.low_n))
        y += 1.0
        previous = row.variable
    positions = np.array(positions)
    flags = np.array(flags)

    fig, axes = plt.subplots(1, 2, figsize=(10, 0.28 * len(table) + 2), sharey=True)
    for ax, (metric, title) in zip(axes, (("sensitivity", "Sensitivity (per hour)"), ("ppv", "PPV"))):
        values = table[metric].to_numpy(dtype=float)
        ax.scatter(values[~flags], positions[~flags], color=_color(DEFAULT_MODEL), zorder=3)
        ax.scatter(values[flags], positions[flags], facecolors="none", edgecolors=_color(DEFAULT_MODEL), zorder=3)
        ax.set_title(title)
        ax.set_xlim(0, 1.05)
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels(labels, fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle(f"{DATASET_TITLES.get(dataset, dataset)}: by subgroup (hollow = few septic patients)", y=1.0)
    return _save(fig, out / f"subgroups_{dataset}.png", dpi)


def plot_calibration(folder: Path, out: Path, dataset: str, dpi: int = 150) -> Optional[Path]:
    table = _read(folder / "calibration_hour.csv")
    if table is None:
        return None
    fig = _make_fig(figsize=...)
    axes = fig.subplots(...) # or ax = fig.add_subplot(111)
    variants = [v for v in CALIBRATION_VARIANTS if v in set(table["variant"])]
    models = _ordered(table["model"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (column, title, reference) in zip(
        axes, (("calibration_intercept", "Calibration intercept (0 is ideal)", 0.0), ("calibration_slope", "Calibration slope (1 is ideal)", 1.0))
    ):
        ax.axhline(reference, ls="--", color="black", lw=1)
        for j, model in enumerate(models):
            d = table[table["model"] == model].set_index("variant").reindex(variants)
            offset = (j - (len(models) - 1) / 2) * 0.12
            ax.plot(np.arange(len(variants)) + offset, d[column], "o", color=_color(model), label=_label(model))
        ax.set_xticks(range(len(variants)))
        ax.set_xticklabels([VARIANT_LABELS[v] for v in variants], fontsize=8)
        ax.set_title(title)
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Calibration before and after recalibration: {DATASET_TITLES.get(dataset, dataset)}", y=1.02)
    return _save(fig, out / f"calibration_{dataset}.png", dpi)


def plot_shift(results: Path, out: Path, dpi: int = 150, model: Optional[str] = None) -> Optional[Path]:
    table = _read(results / "final" / "shift_holdout_vs_hospital_b.csv")
    if table is None:
        return None
    chosen = _choose_model(table["model"].unique(), model)
    d = table[table["model"] == chosen].set_index("metric")
    fig = _make_fig(figsize=...)
    axes = fig.subplots(...) # or ax = fig.add_subplot(111)
    fig, axes = plt.subplots(2, 4, figsize=(9.5, 6.2), constrained_layout=True)
    for ax, (metric, title) in zip(axes.ravel(), SHIFT_METRICS):
        values = [d.loc[metric, "hospital_a"], d.loc[metric, "hospital_b"]] if metric in d.index else [np.nan, np.nan]
        ax.bar([0, 1], np.nan_to_num(values), color=["#1f78b4", "#e66101"])
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Holdout", "Hospital B"], fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.axhline(0, color="black", lw=0.6)
    fig.suptitle(f"{_label(chosen)}: holdout vs hospital B at the same threshold")
    return _save(fig, out / "shift_holdout_vs_hospital_b.png", dpi)


# ---------- everything ----------

def make_figures(
    results_dir: str = "results",
    out_dir: Optional[str] = None,
    model: Optional[str] = None,
    dpi: int = 150,
) -> List[Path]:
    """Draw every figure the results folder has tables for. Returns the files written.

    model: which model to show in the trajectory and shift figures (default: the main gradient
    boosting model if present, otherwise the first model in the table).
    """
    results = Path(results_dir)
    out = Path(out_dir) if out_dir else results / "figures"
    present = {name: results.joinpath(*parts) for name, parts in DATASET_FOLDERS.items() if results.joinpath(*parts).is_dir()}
    if not present:
        raise FileNotFoundError(f"no results found in {results}; run the pipeline first")

    written: List[Path] = []
    for dataset, folder in present.items():
        for path in (
            plot_reliability(folder, out, dataset, dpi),
            plot_metrics(folder, out, dataset, dpi),
            plot_lead_time_bins(folder, out, dataset, dpi),
            plot_trajectories(folder, out, dataset, dpi, model),
            plot_subgroups(folder, out, dataset, dpi),
            plot_calibration(folder, out, dataset, dpi),
        ):
            if path is not None:
                written.append(path)
    shift = plot_shift(results, out, dpi, model)
    if shift is not None:
        written.append(shift)
    return written


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Draw figures from the pipeline's result tables.")
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default=None, help="folder for the figures (default: <results>/figures)")
    parser.add_argument("--model", default=None, help="model for the trajectory and shift figures")
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args(argv)
    written = make_figures(args.results, args.out, args.model, args.dpi)
    for path in written:
        print(path)
    print(f"{len(written)} figures written")


if __name__ == "__main__":
    main()
