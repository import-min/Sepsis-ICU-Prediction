"""Choose model settings with the patient-level folds (study_design.md, section 4).

    table = tune(X, y, patient_ids, split, make_model, {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31]})
    best = best_params(table)

For every combination in the grid, a fresh model is cross-validated on the DEVELOPMENT patients with
sepsis_icu.models.cross_validated_predictions, so:
- the holdout and hospital B are never used (holdout rows are never predicted, and never trained on)
- every score comes from out-of-fold predictions, made by models that never saw that patient

Read the result with care. The winning combination was picked because it scored best on these same
folds, so its out-of-fold score is a little optimistic. The honest estimate of how well the tuned model
works is the holdout (and hospital B), which this search never touched.

Scores: "auprc" and "auroc" (higher is better) and "brier" (lower is better). AUPRC is the default
because sepsis hours are rare. Log the score you use in the decisions log (study_design.md).
"""

from __future__ import annotations

import itertools
from typing import Callable, Dict, List, Mapping, Sequence

import numpy as np
import pandas as pd

from sepsis_icu.metrics import auprc, auroc, brier
from sepsis_icu.models import cross_validated_predictions
from sepsis_icu.splits import PatientSplit

PARAM_PREFIX = "param_"

# name -> (function, True if a higher value is better)
SCORES = {"auprc": (auprc, True), "auroc": (auroc, True), "brier": (brier, False)}

def grid_combinations(grid: Mapping[str, Sequence]) -> List[Dict]:
    """Every combination of the values in the grid, in a fixed order (parameter names sorted)."""
    if not grid:
        raise ValueError("the grid is empty")
    names = sorted(grid)
    materialized = {}
    for name in names:
        values = list(grid[name])
        if len(values) == 0:
            raise ValueError(f"no values given for '{name}'")
        materialized[name] = values
    return [dict(zip(names, values)) for values in itertools.product(*(materialized[n] for n in names))]

def tune(
    X,
    y: Sequence,
    patient_ids: Sequence,
    split: PatientSplit,
    make_model: Callable[..., object],
    grid: Mapping[str, Sequence],
    score: str = "auprc",
) -> pd.DataFrame:
    """Cross-validate every combination in the grid on the development patients.

    make_model(**params) must return a fresh, unfitted estimator. X, y and patient_ids are row-level
    and aligned, as for cross_validated_predictions.

    Returns one row per combination: rank (1 = best), param_<name> columns, score (the out-of-fold
    score on development patients). Sorted best first. Ties keep the earlier combination.
    """
    if score not in SCORES:
        raise ValueError(f"score must be one of {sorted(SCORES)}")
    metric, higher_is_better = SCORES[score]
    y = np.asarray(y)
    if len(y) != len(patient_ids):
        raise ValueError("y and patient_ids must have the same length")

    rows = []
    for params in grid_combinations(grid):
        oof = cross_validated_predictions(X, y, patient_ids, split, lambda p=params: make_model(**p))
        development = ~np.isnan(oof)
        if not np.any(development):
            value = float("nan")
        else:
            value = float(metric(y[development], oof[development]))
        rows.append({**{f"{PARAM_PREFIX}{k}": v for k, v in params.items()}, "score": value})

    table = pd.DataFrame(rows)
    sortable = table["score"].fillna(-np.inf if higher_is_better else np.inf)   # an undefined score ranks last
    table.insert(0, "rank", sortable.rank(ascending=not higher_is_better, method="first").astype(int))
    return table.sort_values("rank").reset_index(drop=True)


def best_params(table: pd.DataFrame) -> Dict:
    """The parameters of the best-ranked row, as plain Python values."""
    if table.empty:
        raise ValueError("the tuning table is empty")
    best = table.sort_values("rank").iloc[0]
    out = {}
    for column in table.columns:
        if column.startswith(PARAM_PREFIX):
            value = best[column]
            out[column[len(PARAM_PREFIX):]] = value.item() if hasattr(value, "item") else value
    return out
