import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from common import (OUTCOME_COLUMNS, Binner, assign_split, build_features, information_value,  # noqa: E402
                    psi, woe_table)

def test_woe_and_iv_match_a_hand_calculation():
    bins = pd.Series(["A"] * 100 + ["B"] * 100)
    y = pd.Series([1] * 10 + [0] * 90 + [1] * 30 + [0] * 70)
    table = woe_table(bins, y, smoothing = 0)

    pct_good = {"A": 90 / 160, "B": 70 / 160}
    pct_bad = {"A": 10 / 40, "B": 30 / 40}
    for b in "AB":
        assert math.isclose(table.loc[b, "woe"], math.log(pct_good[b] / pct_bad[b]), rel_tol = 1e-12)
    iv = sum((pct_good[b] - pct_bad[b]) * math.log(pct_good[b] / pct_bad[b]) for b in "AB")
    assert math.isclose(table["iv"].sum(), iv, rel_tol=1e-12)
    assert math.isclose(table.loc["A", "bad_rate"], 0.10) and math.isclose(table.loc["B", "bad_rate"], 0.30)

def test_a_feature_that_carries_no_information_has_near_zero_iv():
    rng = np.random.default_rng(1)
    y = pd.Series(rng.random(20_000) < 0.15, dtype = int)
    x = y * 2.0 + pd.Series(rng.normal(scale = 0.5, size = 20_000))
    assert information_value(Binner("numeric").fit(x).transform(x), y) > 0.5

def test_a_strongly_related_feature_has_a_large_iv():
    rng = np.random.default_rng(1)
    y = pd.Series(rng.random(20_000) < 0.15, dtype = int)
    x = y * 2.0 + pd.Series(rng.normal(scale = 0.5, size = 20_000))
    assert information_value(Binner("numeric").fit(x).transform(x), y) > 0.5

def test_numeric_binner_puts_edge_values_in_the_lower_bin_and_missing_in_its_own_bin():
    x = pd.Series([1.0, 2, 3, 4, 5, 6, 7, 8, 9, np.nan])
    binner = Binner("numeric", n_bins = 2).fit(x)
    assert list(binner.edges) == [5.0]
    labels = binner.transform(x)
    assert labels[4] == labels[0]
    assert labels[5] != labels[4]
    assert labels[9] == "missing"

def test_categorical_binner_pools_rare_levels_and_flags_missing():
    x = pd.Series(["A"] * 900 + ["B"] * 97 + ["C"] * 3 + [np.nan] * 5)
    labels = Binner("categorical", min_share = 0.005).fit(x).transform(x)
    assert set(labels) == {"A", "B", "other", "missing"}
    assert (labels[x == "C"] == "other").all()
    assert (labels[x.isna()] == "missing").all()

def test_binner_applies_training_bins_to_new_data():
    train = pd.Series(np.arange(100.0))
    binner = Binner("numeric", n_bins = 4).fit(train)
    later = pd.Series([-50.0, 1000.0])
    labels = binner.transform(later)
    assert labels[0] == binner.transform(pd.Series([0.0]))[0]
    assert labels[1] == binner.transform(pd.Series([99.0]))[0]

def test_psi_is_zero_for_identical_samples_and_large_for_a_shifted_one():
    rng = np.random.default_rng(2)
    train = pd.Series(rng.normal(size = 20_000))
    binner = Binner("numeric").fit(train)
    same = pd.Series(rng.normal(size = 20_000))
    shifted = pd.Series(rng.normal(loc = 1.5, size = 20_000))
    assert psi(binner.transform(train), binner.transform(train)) == 0
    assert psi(binner.transform(train), binner.transform(same)) < 0.02
    assert psi(binner.transform(train), binner.transform(shifted)) > 0.25

def test_split_boundaries():
    dates = pd.Series(pd.to_datetime(["2007-06-01", "2013-12-01", "2013-12-31", "2014-01-01",
                                      "2014-12-01", "2015-01-01", "2015-06-01"]))
    assert list(assign_split(dates)) == ["train", "train", "train", "valid", "valid", "test", "test"]

def _small_loans(n = 300):
    rng = np.random.default_rng(3)
    issue = pd.to_datetime(rng.choice(pd.date_range("2008-01-01", "2015-06-01", freq="MS"), n))
    frame = pd.DataFrame({
        "id": np.arange(n).astype(str), "issue_d": issue, "default": rng.integers(0,2,n),
        "loan_amnt": rng.integers(1000, 30000, n), "installment": rng.uniform(50, 900, n),
        "annual_inc": rng.uniform(20000, 150000, n), "dti": rng.uniform(0, 35, n),
        "fico_range_low": 700, "fico_range_high": 704,
        "earliest_cr_line": pd.Timestamp("2000-01-01"), "revol_bal": rng.integers(0, 40000, n),
        "grade": rng.choice(list("ABC"), n), "emp_length": rng.choice(["5 years", None], n),
        "loan_status": "Charged Off", "last_pymnt_d": pd.Timestamp("2016-01-01"),
    })
    for name in OUTCOME_COLUMNS:
        frame[name] = rng.uniform(0, 1000, n)
    return frame

def test_the_model_table_contains_no_post_outcome_columns():
    features = build_features(_small_loans())
    forbidden = set(OUTCOME_COLUMNS) | {"loan_status", "last_payment_d"}
    assert not forbidden & set(features.columns)

def test_engineered_features_are_computed_correctly():
    loans = _small_loans(5)
    loans.loc[0, ["loan_amnt", "installment", "annual_inc"]] = [12000, 400, 60000]
    loans.loc[0, "issue_d"] = pd.Timestamp("2010-01-01")
    loans.loc[1, "annual_inc"] = 0                                   # zero income must not give infinity
    features = build_features(loans)
    assert math.isclose(features.loc[0, "loan_to_income"], 12000 / 60000)
    assert math.isclose(features.loc[0, "payment_to_income"], 400 * 12 / 60000)
    assert features.loc[0, "fico"] == 702
    assert math.isclose(features.loc[0, "credit_history_months"], 3653 / 30.4375, rel_tol=1e-6)  # 2000-01-01 to 2010-01-01
    assert np.isnan(features.loc[1, "loan_to_income"]) and not np.isinf(features["loan_to_income"]).any()