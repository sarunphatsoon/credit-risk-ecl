"""Unit tests for the validation building blocks."""

import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from validation_lib import (apply_platt, apply_shift, auc_by_period, brier, calibration_table,  # noqa: E402
                            expit, fit_intercept_shift, fit_platt, logit, to_model_frame)


def test_logit_and_expit_are_inverses():
    p = np.array([0.001, 0.05, 0.5, 0.9, 0.999])
    assert np.allclose(expit(logit(p)), p)
    assert math.isclose(float(logit(0.5)), 0.0, abs_tol=1e-12)


def _simulate(delta=0.0, a=0.0, b=1.0, n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    true_p = expit(rng.normal(-1.9, 0.8, n))
    y = (rng.random(n) < expit(a + b * logit(true_p) + delta)).astype(int)
    return true_p, y


def test_intercept_shift_recovers_a_known_drift_and_matches_the_actual_rate_exactly():
    p, y = _simulate(delta=0.4)
    delta = fit_intercept_shift(p, y)
    assert abs(delta - 0.4) < 0.03
    assert abs(apply_shift(p, delta).mean() - y.mean()) < 1e-9


def test_platt_recovers_known_intercept_and_slope_and_is_neutral_when_calibrated():
    p, y = _simulate(a=0.2, b=0.8)
    a, b = fit_platt(p, y)
    assert abs(a - 0.2) < 0.04 and abs(b - 0.8) < 0.03
    p, y = _simulate()
    a, b = fit_platt(p, y)
    assert abs(a) < 0.04 and abs(b - 1.0) < 0.03
    assert np.allclose(apply_platt(p, 0.0, 1.0), p)


def test_calibration_table_totals_and_order():
    p, y = _simulate(delta=0.3, n=50_000)
    table = calibration_table(p, y, bins=10)
    assert table["loans"].sum() == len(p) and len(table) == 10
    assert math.isclose((table["predicted"] * table["loans"]).sum() / len(p), p.mean(), rel_tol=1e-9)
    assert table["predicted"].is_monotonic_increasing
    assert (table["actual_over_predicted"] > 1).all()           # actual risk exceeds predicted by construction


def test_auc_by_period_matches_the_auc_of_each_subset():
    rng = np.random.default_rng(1)
    n = 6000
    period = np.repeat(["2014Q1", "2014Q2", "2014Q3"], n // 3)
    pred = rng.random(n)
    y = (rng.random(n) < 0.1 + 0.3 * pred).astype(int)
    table = auc_by_period(y, pred, period)
    assert list(table["period"]) == ["2014Q1", "2014Q2", "2014Q3"]
    for _, row in table.iterrows():
        mask = period == row["period"]
        assert math.isclose(row["auc"], roc_auc_score(y[mask], pred[mask]))
        assert row["loans"] == mask.sum()


def test_brier_score_on_known_cases():
    assert brier([0, 1], [0.0, 1.0]) == 0.0
    assert math.isclose(brier([0, 1], [0.5, 0.5]), 0.25)

def test_model_frame_turns_unseen_categories_into_missing_without_warnings():
    frame = pd.DataFrame({"state": ["CA", "NY", "ZZ", None], "x": [1.0, 2.0, 3.0, 4.0]})
    categories = {"state": ["CA", "NY"]}
    with warnings.catch_warnings():
        warnings.simplefilter("error")                    # any pandas warning fails the test
        X = to_model_frame(frame, ["state", "x"], categories)
    assert list(X["state"].cat.categories) == ["CA", "NY"]
    assert X["state"].iloc[0] == "CA" and X["state"].iloc[1] == "NY"
    assert X["state"].iloc[2] is np.nan or pd.isna(X["state"].iloc[2])      # unseen level -> missing
    assert pd.isna(X["state"].iloc[3])
    assert list(X["x"]) == [1.0, 2.0, 3.0, 4.0]
    assert frame["state"].iloc[2] == "ZZ"                                    # the input is not modified