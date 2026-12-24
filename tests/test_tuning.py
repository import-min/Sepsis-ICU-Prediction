"""Unit tests for the hyperparameter search.

Run from the repo root:  pytest -q
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from sepsis_icu.splits import make_patient_split, rows_in
from sepsis_icu.tuning import best_params, grid_combinations, tune


def data(n_patients=120, n_septic=40, seed=0):
    """Rows with a patient-code column and a noisy copy of the label as the only signal."""
    rng = np.random.default_rng(seed)
    codes, labels = [], []
    for i in range(n_patients):
        n = int(rng.integers(5, 10))
        y = np.zeros(n, dtype=int)
        if i < n_septic:
            y[int(rng.integers(1, n - 1)):] = 1
        codes += [i] * n
        labels += y.tolist()
    codes, y = np.array(codes), np.array(labels)
    X = np.column_stack([codes, y + rng.normal(0, 1, len(y))])
    pids = np.array([f"p{c:04d}" for c in codes])
    split = make_patient_split(pids, y, holdout_fraction=0.25, n_splits=3, holdout_seed=1, fold_seed=2)
    return X, y, pids, split


class Noisy:
    """Predicts from the noisy feature, with extra noise whose size is the parameter."""

    def __init__(self, noise):
        self.noise = noise

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        z = np.random.default_rng(1).normal(size=len(X))
        p = 1 / (1 + np.exp(-(X[:, 1] + self.noise * z)))
        return np.column_stack([1 - p, p])


# ---------- the grid ----------

def test_grid_combinations_cover_everything_in_a_fixed_order():
    combos = grid_combinations({"b": [1, 2], "a": ["x", "y", "z"]})
    assert len(combos) == 6
    assert combos[0] == {"a": "x", "b": 1} and combos[-1] == {"a": "z", "b": 2}
    assert grid_combinations({"b": [1, 2], "a": ["x", "y", "z"]}) == combos


def test_an_empty_grid_or_empty_value_list_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        grid_combinations({})
    with pytest.raises(ValueError, match="'a'"):
        grid_combinations({"a": []})


# ---------- the search ----------

def test_the_best_setting_is_ranked_first_for_a_higher_is_better_score():
    X, y, pids, split = data()
    table = tune(X, y, pids, split, Noisy, {"noise": [10.0, 0.0, 3.0]}, score="auprc")
    assert list(table.columns) == ["rank", "param_noise", "score"]
    assert table["rank"].tolist() == [1, 2, 3]
    assert table["param_noise"].tolist() == [0.0, 3.0, 10.0]
    assert table["score"].is_monotonic_decreasing
    assert best_params(table) == {"noise": 0.0}


def test_a_lower_is_better_score_is_ranked_the_other_way():
    X, y, pids, split = data()
    table = tune(X, y, pids, split, Noisy, {"noise": [0.0, 3.0, 10.0]}, score="brier")
    assert table["score"].is_monotonic_increasing
    assert table.iloc[0]["score"] == table["score"].min()


def test_several_parameters_are_all_recorded():
    X, y, pids, split = data()
    table = tune(X, y, pids, split, lambda noise, extra: Noisy(noise), {"noise": [0.0, 2.0], "extra": [1, 2]})
    assert len(table) == 4 and {"param_noise", "param_extra"} <= set(table.columns)
    assert set(best_params(table)) == {"noise", "extra"}


def test_best_params_returns_plain_python_values():
    X, y, pids, split = data()
    best = best_params(tune(X, y, pids, split, lambda noise, n: Noisy(noise), {"noise": [0.0], "n": [5]}))
    assert type(best["n"]) is int and type(best["noise"]) is float


def test_a_search_is_reproducible():
    X, y, pids, split = data()
    a = tune(X, y, pids, split, Noisy, {"noise": [0.0, 3.0]})
    b = tune(X, y, pids, split, Noisy, {"noise": [0.0, 3.0]})
    pd.testing.assert_frame_equal(a, b)


def test_an_unknown_score_is_rejected():
    X, y, pids, split = data()
    with pytest.raises(ValueError, match="score must be"):
        tune(X, y, pids, split, Noisy, {"noise": [0.0]}, score="accuracy")


def test_best_params_needs_a_table():
    with pytest.raises(ValueError):
        best_params(pd.DataFrame(columns=["rank", "param_x", "score"]))


# ---------- the holdout is never used ----------

class Spy:
    fits = []

    def __init__(self, noise):
        self.noise = noise

    def fit(self, X, y):
        Spy.fits.append(set(np.unique(X[:, 0]).astype(int).tolist()))
        return self

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-X[:, 1]))
        return np.column_stack([1 - p, p])


def test_no_model_in_the_search_is_trained_on_the_holdout_and_every_score_uses_development_rows_only(monkeypatch):
    X, y, pids, split = data()
    holdout_codes = {int(p[1:]) for p in split.holdout_ids()}
    monkeypatch.setattr(Spy, "fits", [])
    grid = {"noise": [0.0, 1.0, 2.0]}
    table = tune(X, y, pids, split, Spy, grid)
    assert len(Spy.fits) == 3 * split.n_splits
    assert all(not fit & holdout_codes for fit in Spy.fits)

    from sepsis_icu.metrics import auprc
    from sepsis_icu.models import cross_validated_predictions
    oof = cross_validated_predictions(X, y, pids, split, lambda: Spy(0.0))
    dev = ~rows_in(pids, split.holdout_ids())
    assert table["score"].iloc[0] == pytest.approx(auprc(y[dev], oof[dev]))


def test_real_gradient_boosting_can_be_tuned():
    from sepsis_icu.models import make_gradient_boosting

    X, y, pids, split = data(n_patients=90, n_septic=30)
    table = tune(X[:, 1:], y, pids, split, make_gradient_boosting, {"max_iter": [3, 30], "learning_rate": [0.1]})
    assert len(table) == 2 and table["score"].notna().all()
    assert best_params(table)["learning_rate"] == 0.1

def test_ties_keep_the_earlier_grid_combination():
    X, y, pids, split = data()
    table = tune(X, y, pids, split, lambda noise: Spy(noise), {"noise": [1.0, 2.0]})
    assert table.iloc[0]["param_noise"] == 1.0
    assert table["rank"].tolist() == [1, 2]

def test_all_nan_oof_ranks_undefined_score_last(monkeypatch):
    import sepsis_icu.tuning as tuning_mod

    X, y, pids, split = data()
    monkeypatch.setattr(
        tuning_mod,
        "cross_validated_predictions",
        lambda X, y, pids, split, make_fn: np.full(len(y), np.nan),
    )
    table = tune(X, y, pids, split, Noisy, {"noise": [1.0, 2.0]})
    assert table["score"].isna().all()
    assert table["rank"].tolist() == [1, 2]
