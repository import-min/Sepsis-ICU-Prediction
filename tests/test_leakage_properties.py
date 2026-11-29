"""Leakage guarantees, checked on many randomly generated cohorts.

The other test files check each module on a few hand-made examples. This file checks the study's
core claims on many random datasets, with random window sizes, cutoffs, split settings and score
patterns, so a rule that only holds for a lucky example is caught:

  * features and baseline scores at hour t never depend on later hours, or on other patients
  * the target is well formed for every horizon
  * splits never put a patient on two sides, however they are configured
  * cross-validation never trains on a patient it then predicts
  * a threshold set on development data does not depend on score order, and respects the alert rate
  * every septic patient lands in exactly one lead-time bin
  * metrics and recalibration behave the way their definitions say
  * the bootstrap resamples whole patients
  * a patient copied from hospital A into hospital B is always caught

Each test gets its own fixed seeds, so a failure is reproducible.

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
from pandas.testing import assert_frame_equal

from sepsis_icu.baselines import baseline_scores
from sepsis_icu.data import HOSPITAL_COLUMN, assert_no_shared_patients
from sepsis_icu.features import build_features
from sepsis_icu.leadtime import patient_lead_times
from sepsis_icu.metrics import auprc, auroc, bootstrap_ci, operating_point, threshold_for_alert_rate
from sepsis_icu.onset import BIN_EARLY, BIN_INTERMEDIATE, BIN_LATE, BIN_MISSED, assign_lead_time_bin
from sepsis_icu.recalibration import (
    InterceptShift,
    IsotonicCalibrator,
    PlattScaler,
    expit,
    logit,
    split_labeled_portion,
)
from sepsis_icu.splits import PatientLeakageError, assert_disjoint, make_patient_split, patient_outcomes, rows_in

SEEDS = range(8)
VITALS = ["HR", "Temp", "Resp", "SBP", "O2Sat", "WBC", "PaCO2"]
VITAL_PARAMS = {"HR": (85, 20), "Temp": (37, 1), "Resp": (18, 5), "SBP": (115, 20), "O2Sat": (95, 4), "WBC": (10, 4), "PaCO2": (38, 6)}


def cohort(seed, n_patients=25, n_septic=None, min_len=6, max_len=40, p_missing=0.5, prefix="p"):
    """Random patient-hours: consecutive hours, missing values, labels that turn on and stay on.

    If n_septic is None each patient is septic with probability 0.4. A septic patient's label can
    turn on at any hour, including the first.
    """
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n_patients):
        n = int(rng.integers(min_len, max_len + 1))
        label = np.zeros(n, dtype=int)
        septic = (i < n_septic) if n_septic is not None else (rng.random() < 0.4)
        if septic:
            label[int(rng.integers(1, n + 1)) - 1:] = 1
        data = {
            name: np.where(rng.random(n) < p_missing, np.nan, rng.normal(mean, sd, n))
            for name, (mean, sd) in VITAL_PARAMS.items()
        }
        frames.append(pd.DataFrame({"patient_id": f"{prefix}{i:04d}", "ICULOS": np.arange(1, n + 1), "SepsisLabel": label, **data}))
    return pd.concat(frames, ignore_index=True)


def with_junk_after(df, cutoff, rng, columns=VITALS):
    """Copy of df with every measurement after `cutoff` replaced by values that cannot be missed."""
    junk = df.copy()
    future = junk["ICULOS"] > cutoff
    for column in columns:
        junk.loc[future, column] = rng.normal(500, 100, int(future.sum()))
    return junk


# ---------- features and baselines look only backwards, and only within a patient ----------

@pytest.mark.parametrize("seed", SEEDS)
def test_features_at_hour_t_never_depend_on_later_hours(seed):
    rng = np.random.default_rng(1000 + seed)
    df = cohort(seed)
    windows = sorted(rng.choice([1, 2, 3, 4, 6, 12], size=3, replace=False).tolist())
    cutoff = int(rng.integers(4, 20))

    full = build_features(df, VITALS, windows=windows)
    before = full[full["ICULOS"] <= cutoff].reset_index(drop=True)

    truncated = build_features(df[df["ICULOS"] <= cutoff], VITALS, windows=windows).reset_index(drop=True)
    assert_frame_equal(before, truncated)

    perturbed = build_features(with_junk_after(df, cutoff, rng), VITALS, windows=windows)
    assert_frame_equal(before, perturbed[perturbed["ICULOS"] <= cutoff].reset_index(drop=True))


@pytest.mark.parametrize("seed", SEEDS)
def test_baseline_scores_at_hour_t_never_depend_on_later_hours(seed):
    rng = np.random.default_rng(2000 + seed)
    df = cohort(seed)
    cutoff = int(rng.integers(4, 20))

    full = baseline_scores(df)
    before = full[full["ICULOS"] <= cutoff].reset_index(drop=True)
    truncated = baseline_scores(df[df["ICULOS"] <= cutoff]).reset_index(drop=True)
    assert_frame_equal(before, truncated)
    perturbed = baseline_scores(with_junk_after(df, cutoff, rng))
    assert_frame_equal(before, perturbed[perturbed["ICULOS"] <= cutoff].reset_index(drop=True))


@pytest.mark.parametrize("seed", SEEDS)
def test_one_patients_features_and_scores_do_not_depend_on_other_patients(seed):
    rng = np.random.default_rng(3000 + seed)
    df = cohort(seed)
    pid = str(rng.choice(df["patient_id"].unique()))
    only = df[df["patient_id"] == pid]

    full_features = build_features(df, VITALS, windows=[3, 6])
    alone = build_features(only, VITALS, windows=[3, 6])
    assert_frame_equal(full_features[full_features["patient_id"] == pid].reset_index(drop=True), alone.reset_index(drop=True))

    full_scores = baseline_scores(df)
    alone_scores = baseline_scores(only)
    assert_frame_equal(full_scores[full_scores["patient_id"] == pid].reset_index(drop=True), alone_scores.reset_index(drop=True))


@pytest.mark.parametrize("seed", SEEDS)
def test_row_order_never_changes_features_or_scores(seed):
    df = cohort(seed)
    shuffled = df.sample(frac=1, random_state=seed)
    assert_frame_equal(build_features(df, VITALS, windows=[3, 6]), build_features(shuffled, VITALS, windows=[3, 6]))
    assert_frame_equal(baseline_scores(df), baseline_scores(shuffled))


# ---------- the target is well formed for every horizon ----------

@pytest.mark.parametrize("seed", range(6))
def test_target_is_nested_monotone_and_never_positive_for_never_septic_patients(seed):
    pytest.importorskip("sklearn")
    from sepsis_icu.models import build_target

    df = cohort(seed, n_patients=30)
    never = ~df.groupby("patient_id")["SepsisLabel"].transform("max").astype(bool)
    previous = None
    for horizon in (0, 3, 6, 12, 24):
        y = build_target(df, horizon_hours=horizon)
        assert y[never].sum() == 0
        decreasing = df.assign(y=y).groupby("patient_id")["y"].apply(lambda s: bool((s.diff().dropna() < 0).any()))
        assert not decreasing.any(), "once positive, a patient must stay positive"
        if previous is not None:
            assert (y >= previous).all(), "a longer horizon can only add positive hours"
        previous = y
        if horizon == 6:
            assert (y.to_numpy() == df["SepsisLabel"].to_numpy()).all()   # the Challenge label is a 6-hour horizon


@pytest.mark.parametrize("seed", range(6))
def test_first_positive_hour_is_onset_minus_horizon(seed):
    pytest.importorskip("sklearn")
    from sepsis_icu.models import build_target

    df = cohort(seed, n_patients=30)
    first_label = df[df["SepsisLabel"] == 1].groupby("patient_id")["ICULOS"].min()
    last_hour = df.groupby("patient_id")["ICULOS"].max()
    for horizon in (0, 6, 12, 24):
        y = build_target(df, horizon_hours=horizon)
        first_positive = df[y == 1].groupby("patient_id")["ICULOS"].min()
        for pid, label_hour in first_label.items():
            start = label_hour + 6 - horizon       # onset minus horizon
            if start > last_hour[pid]:
                assert pid not in first_positive.index
            else:
                assert first_positive[pid] == max(start, 1)


# ---------- splits never put a patient on two sides ----------

SPLIT_CASES = [(seed, 60 + 12 * seed, 30 + 2 * seed, 2 + seed % 4, (0.15, 0.2, 0.3)[seed % 3]) for seed in range(10)]


@pytest.mark.parametrize("seed, n_patients, n_septic, n_splits, holdout", SPLIT_CASES)
def test_splits_partition_patients_with_no_overlap(seed, n_patients, n_septic, n_splits, holdout):
    df = cohort(seed, n_patients=n_patients, n_septic=n_septic, min_len=3, max_len=6)
    split = make_patient_split(df["patient_id"], df["SepsisLabel"], holdout, n_splits, holdout_seed=seed, fold_seed=seed + 1)

    everyone = set(split.patient_ids)
    assert set(split.holdout_ids()) | set(split.development_ids()) == everyone
    assert_disjoint(development=split.development_ids(), holdout=split.holdout_ids())

    validated = []
    pids = df["patient_id"].to_numpy()
    holdout_rows = rows_in(pids, split.holdout_ids())
    for k in range(n_splits):
        train, val = split.train_val_ids(k)
        assert_disjoint(train=train, validation=val, holdout=split.holdout_ids())
        train_rows, val_rows = rows_in(pids, train), rows_in(pids, val)
        assert (train_rows.astype(int) + val_rows + holdout_rows == 1).all()   # every row is in exactly one place
        validated += val.tolist()
        assert len(set(val) & set(df.loc[df["SepsisLabel"] == 1, "patient_id"])) >= 1   # a septic patient in every fold
    assert sorted(validated) == sorted(split.development_ids().tolist())      # each development patient validated once


@pytest.mark.parametrize("seed, n_patients, n_septic, n_splits, holdout", SPLIT_CASES)
def test_folds_are_balanced_and_splits_are_stable(seed, n_patients, n_septic, n_splits, holdout):
    df = cohort(seed, n_patients=n_patients, n_septic=n_septic, min_len=3, max_len=6)
    args = (df["patient_id"], df["SepsisLabel"], holdout, n_splits, seed, seed + 1)
    split = make_patient_split(*args)

    dev = split.role == "development"
    sizes = [int(((split.fold == k) & dev).sum()) for k in range(n_splits)]
    septic = [int(((split.fold == k) & dev & split.ever_septic).sum()) for k in range(n_splits)]
    assert max(sizes) - min(sizes) <= 1 and max(septic) - min(septic) <= 1

    again = make_patient_split(*args)
    assert (again.role == split.role).all() and (again.fold == split.fold).all()

    shuffled = df.sample(frac=1, random_state=seed)
    reordered = make_patient_split(shuffled["patient_id"], shuffled["SepsisLabel"], holdout, n_splits, seed, seed + 1)
    assert (reordered.role == split.role).all() and (reordered.fold == split.fold).all()

    renamed = {pid: f"renamed_{(i * 7919) % 100003}" for i, pid in enumerate(split.patient_ids)}   # a different patient order
    relabeled = make_patient_split(df["patient_id"].map(renamed), df["SepsisLabel"], holdout, n_splits, seed, seed + 1)
    assert (relabeled.role == "holdout").sum() == (split.role == "holdout").sum()
    assert sorted(((relabeled.fold == k) & (relabeled.role == "development")).sum() for k in range(n_splits)) == sorted(sizes)


@pytest.mark.parametrize("seed", SEEDS)
def test_the_labeled_part_of_a_new_site_never_overlaps_the_rest(seed):
    df = cohort(seed, n_patients=80, n_septic=30, min_len=3, max_len=6, prefix="B_p")
    labeled, evaluation = split_labeled_portion(df["patient_id"], df["SepsisLabel"], 0.1 + 0.05 * (seed % 4), seed=seed)
    assert_disjoint(labeled=labeled, evaluation=evaluation)
    assert set(labeled) | set(evaluation) == set(df["patient_id"])
    ids, ever = patient_outcomes(df["patient_id"], df["SepsisLabel"])
    septic = set(ids[ever])
    assert set(labeled) & septic and set(evaluation) & septic          # septic patients on both sides


# ---------- cross-validation never trains on a patient it then predicts ----------

class Memorizer:
    """Predicts 1 for a patient it saw in training and 0 otherwise. Column 0 is the patient code."""

    def fit(self, X, y):
        self.seen = set(X[:, 0].astype(int).tolist())
        return self

    def predict_proba(self, X):
        p = np.isin(X[:, 0].astype(int), list(self.seen)).astype(float)
        return np.column_stack([1 - p, p])


@pytest.mark.parametrize("seed, n_patients, n_septic, n_splits, holdout", SPLIT_CASES)
def test_cross_validation_never_predicts_a_patient_it_was_trained_on(seed, n_patients, n_septic, n_splits, holdout):
    pytest.importorskip("sklearn")
    from sepsis_icu.models import cross_validated_predictions

    df = cohort(seed, n_patients=n_patients, n_septic=n_septic, min_len=3, max_len=6)
    pids = df["patient_id"].to_numpy()
    split = make_patient_split(pids, df["SepsisLabel"], holdout, n_splits, seed, seed + 1)
    codes = pd.factorize(df["patient_id"])[0]
    X = np.column_stack([codes, np.zeros(len(df))])

    predictions = cross_validated_predictions(X, df["SepsisLabel"].to_numpy(), pids, split, Memorizer)
    holdout_rows = rows_in(pids, split.holdout_ids())
    assert np.isnan(predictions[holdout_rows]).all()                  # the holdout is never predicted
    assert (predictions[~holdout_rows] == 0).all()                    # 0 = the model had never seen that patient


# ---------- thresholds ----------

@pytest.mark.parametrize("seed", SEEDS)
def test_threshold_respects_the_alert_rate_and_ignores_score_order(seed):
    rng = np.random.default_rng(4000 + seed)
    scores = rng.random(int(rng.integers(500, 3000)))
    if seed % 2:
        scores = np.round(scores, 1)                                   # many ties
    target = float(rng.uniform(0.5, 6.0))
    allowed = int(np.floor(target * scores.size / 24))

    threshold = threshold_for_alert_rate(scores, target)
    assert np.sum(scores >= threshold) <= allowed
    assert threshold == threshold_for_alert_rate(rng.permutation(scores), target)

    lower = np.unique(scores[scores < threshold])                       # the next lower score would break the target
    if lower.size:
        assert np.sum(scores >= lower.max()) > allowed


@pytest.mark.parametrize("seed", SEEDS)
def test_a_higher_alert_rate_never_gives_a_higher_threshold(seed):
    rng = np.random.default_rng(5000 + seed)
    scores = np.round(rng.random(2000), 2)
    thresholds = [threshold_for_alert_rate(scores, target) for target in (0.5, 1, 2, 4, 8, 16)]
    assert all(a >= b for a, b in zip(thresholds, thresholds[1:]))


# ---------- every septic patient lands in exactly one lead-time bin ----------

@pytest.mark.parametrize("seed", SEEDS)
def test_every_septic_patient_gets_one_consistent_bin(seed):
    rng = np.random.default_rng(6000 + seed)
    df = cohort(seed, n_patients=40, min_len=10, max_len=50)
    df["score"] = rng.random(len(df)) ** (1 + seed % 3)
    threshold = float(rng.uniform(0.6, 0.95))

    table = patient_lead_times(df, "score", threshold)
    septic = df[df["SepsisLabel"] == 1].groupby("patient_id")
    assert table["patient_id"].tolist() == sorted(septic.groups)            # one row per septic patient, none for the rest
    first_label = septic["ICULOS"].min()
    first_hour = df.groupby("patient_id")["ICULOS"].min()

    rank = {BIN_EARLY: 0, BIN_INTERMEDIATE: 1, BIN_LATE: 2, BIN_MISSED: 3}
    for row in table.itertuples():
        assert row.onset_hour == first_label[row.patient_id] + 6
        assert row.left_censored == (first_label[row.patient_id] == first_hour[row.patient_id])
        alert = None if np.isnan(row.first_alert_hour) else row.first_alert_hour
        assert row.bin == assign_lead_time_bin(row.onset_hour, alert)
        assert row.bin in rank

    detected = table[table["lead_time_hours"] >= 0].sort_values("lead_time_hours", ascending=False)
    ranks = [rank[b] for b in detected["bin"]]
    assert ranks == sorted(ranks), "an earlier alert can never fall in a later bin"
    assert (table.loc[table["lead_time_hours"] < 0, "bin"] == BIN_MISSED).all()
    assert (table.loc[table["lead_time_hours"].isna(), "bin"] == BIN_MISSED).all()


# ---------- metrics and recalibration follow their definitions ----------

def scored(seed, n=3000):
    rng = np.random.default_rng(7000 + seed)
    y = (rng.random(n) < 0.15).astype(int)
    return rng, y, np.clip(0.1 + 0.3 * y + rng.normal(0, 0.15, n), 0.001, 0.999)


@pytest.mark.parametrize("seed", SEEDS)
def test_ranking_metrics_ignore_any_order_preserving_change_of_the_scores(seed):
    _, y, s = scored(seed)
    for transform in (lambda x: 3 * x + 7, lambda x: np.exp(x), lambda x: x ** 3, lambda x: np.log(x)):
        t = transform(s)
        assert auroc(y, t) == pytest.approx(auroc(y, s), abs=1e-12)
        assert auprc(y, t) == pytest.approx(auprc(y, s), abs=1e-12)
    assert auroc(y, -s) == pytest.approx(1 - auroc(y, s), abs=1e-12)        # flipping the scores flips the AUROC


@pytest.mark.parametrize("seed", SEEDS)
def test_operating_point_follows_the_scores_through_a_monotone_change(seed):
    rng, y, s = scored(seed)
    threshold = float(rng.uniform(0.2, 0.5))
    expected = operating_point(y, s, threshold)
    changed = operating_point(y, 4 * s + 1, 4 * threshold + 1)
    assert changed["sensitivity"] == pytest.approx(expected["sensitivity"])
    assert changed["ppv"] == pytest.approx(expected["ppv"])
    assert changed["alerts_per_patient_day"] == pytest.approx(expected["alerts_per_patient_day"])


@pytest.mark.parametrize("seed", SEEDS)
def test_recalibration_keeps_order_and_the_intercept_update_matches_the_event_rate(seed):
    rng, y, _ = scored(seed)
    p = rng.uniform(0.01, 0.99, len(y))
    y = (rng.random(len(y)) < expit(0.7 * logit(p) + 0.5)).astype(int)    # miscalibrated on purpose

    update = InterceptShift().fit(p, y)
    assert update.transform(p).sum() == pytest.approx(y.sum(), rel=1e-6)   # the update's defining property

    order = np.argsort(p, kind="stable")
    platt = PlattScaler().fit(p, y)
    for calibrated in (update.transform(p), platt.transform(p), IsotonicCalibrator().fit(p, y).transform(p)):
        assert (np.diff(calibrated[order]) >= -1e-12).all(), "recalibration must never reverse the order of two patients' risks"
    assert auroc(y, platt.transform(p)) == pytest.approx(auroc(y, p))       # Platt scaling cannot change the AUROC
    assert auroc(y, update.transform(p)) == pytest.approx(auroc(y, p))


@pytest.mark.parametrize("seed", SEEDS)
def test_fitting_a_calibrator_twice_gives_the_same_calibrator(seed):
    rng, y, s = scored(seed)
    assert PlattScaler().fit(s, y).slope_ == PlattScaler().fit(s, y).slope_
    assert InterceptShift().fit(s, y).shift_ == InterceptShift().fit(s, y).shift_
    a, b = IsotonicCalibrator().fit(s, y), IsotonicCalibrator().fit(s, y)
    assert np.array_equal(a.x_, b.x_) and np.array_equal(a.y_, b.y_)


# ---------- the bootstrap resamples whole patients ----------

@pytest.mark.parametrize("seed", SEEDS)
def test_every_bootstrap_resample_contains_whole_patients(seed):
    rng = np.random.default_rng(8000 + seed)
    n_patients = int(rng.integers(15, 40))
    lengths = rng.integers(3, 30, n_patients)
    ids = np.repeat(np.arange(n_patients), lengths)
    scores = ids.astype(float)                        # a row's score says which patient it came from
    y = np.tile([0, 1], len(ids) // 2 + 1)[: len(ids)]

    def whole_patients(_y, s):
        counts = np.bincount(s.astype(int), minlength=n_patients)
        return {"whole": float(np.all(counts % lengths == 0)), "rows": float(len(s))}

    table = bootstrap_ci(ids, y, scores, whole_patients, n_resamples=40, seed=seed).set_index("metric")
    assert table.loc["whole", "ci_lower"] == 1.0 and table.loc["whole", "n_valid"] == 40
    assert table.loc["rows", "ci_lower"] > 0


# ---------- a patient copied from hospital A into hospital B is always caught ----------

def hospital(seed, prefix, label):
    df = cohort(seed, n_patients=20, min_len=5, max_len=15, prefix=prefix)
    df[HOSPITAL_COLUMN] = label
    return df


@pytest.mark.parametrize("seed", SEEDS)
def test_a_copied_patient_is_caught_however_it_is_renamed_or_reordered(seed):
    rng = np.random.default_rng(9000 + seed)
    a, b = hospital(seed, "A_p", "A"), hospital(seed + 500, "B_p", "B")
    assert_no_shared_patients(a, b)                                    # genuinely different patients pass

    victim = str(rng.choice(a["patient_id"].unique()))
    copy = a[a["patient_id"] == victim].copy()
    copy["patient_id"] = "B_p9999"
    copy[HOSPITAL_COLUMN] = "B"
    contaminated = pd.concat([b, copy], ignore_index=True).sample(frac=1, random_state=seed)
    with pytest.raises(PatientLeakageError, match=victim):
        assert_no_shared_patients(a, contaminated)
