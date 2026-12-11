"""Unit tests for the scorecard building blocks."""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from scorecard_lib import (ScoreBinner, ScoreScale, evaluate, ks_statistic, pava_blocks,  # noqa: E402
                           prune_correlated, scorecard_points)


def test_pava_merges_neighbours_that_break_the_trend():
    assert pava_blocks([0.1, 0.3, 0.2, 0.4], [1, 1, 1, 1], increasing=True) == [[0], [1, 2], [3]]
    assert pava_blocks([0.4, 0.2, 0.3, 0.1], [1, 1, 1, 1], increasing=False) == [[0], [1, 2], [3]]
    assert pava_blocks([0.1, 0.2, 0.3], [1, 1, 1], increasing=True) == [[0], [1], [2]]      # already monotone


def test_pava_pools_by_weight_and_cascades():
    # The big second bin pulls the pooled rate down far enough to violate the first one as well.
    assert pava_blocks([0.5, 0.45, 0.1], [1, 1, 100], increasing=True) == [[0, 1, 2]]
    assert pava_blocks([0.5, 0.1], [1, 3], increasing=True) == [[0, 1]]


def _noisy_monotone_data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    x = pd.Series(rng.uniform(0, 100, n))
    y = pd.Series((rng.random(n) < 0.05 + 0.002 * x).astype(int))      # risk rises with x, with sampling noise
    return x, y


def test_score_binner_makes_the_default_rate_monotone():
    x, y = _noisy_monotone_data()
    binner = ScoreBinner("numeric", n_bins=20).fit(x, y)
    regular = binner.table.drop(index="missing", errors="ignore").sort_index()
    assert regular["bad_rate"].is_monotonic_increasing
    assert regular["woe"].is_monotonic_decreasing               # more default => lower WoE
    assert len(regular) < 20                                     # some bins were merged


def test_score_binner_handles_a_decreasing_relationship_and_keeps_missing_separate():
    x, y = _noisy_monotone_data(seed=1)
    x = 100 - x
    x.iloc[:50] = np.nan
    binner = ScoreBinner("numeric", n_bins=10).fit(x, y)
    regular = binner.table.drop(index="missing").sort_index()
    assert regular["bad_rate"].is_monotonic_decreasing
    assert "missing" in binner.table.index
    assert (binner.groups(x.iloc[:50]) == "missing").all()


def test_unseen_categories_get_the_other_woe():
    rng = np.random.default_rng(2)
    x = pd.Series(rng.choice(["A", "B"], 4000, p=[0.6, 0.4])).astype(object)
    x.iloc[:12] = "RARE"                                          # below 0.5% of the sample: pooled
    y = pd.Series((rng.random(4000) < np.where(x == "A", 0.1, 0.3)).astype(int))
    binner = ScoreBinner("categorical").fit(x, y)
    assert "other" in binner.table.index
    woe = binner.transform_woe(pd.Series(["A", "NEVER_SEEN"]))
    assert math.isclose(woe.iloc[1], binner.table.loc["other", "woe"])
    assert woe.iloc[0] > binner.transform_woe(pd.Series(["B"])).iloc[0]   # A is safer than B


def test_score_scaling():
    scale = ScoreScale(base_score=600, base_odds=50, pdo=20)
    assert math.isclose(float(scale.score_from_pd(1 / 51)), 600, abs_tol=1e-9)         # odds 50:1
    assert math.isclose(float(scale.score_from_pd(1 / 101)), 620, abs_tol=1e-9)        # odds 100:1: +20 points
    assert math.isclose(float(scale.score_from_pd(1 / 26)), 580, abs_tol=1e-9)         # odds 25:1: -20 points


def test_points_add_up_to_the_score():
    rng = np.random.default_rng(3)
    n = 6000
    frame = pd.DataFrame({"a": rng.normal(size=n), "b": rng.choice(["u", "v", "w"], n)})
    p = 1 / (1 + np.exp(-(-2 - 0.8 * frame["a"] + np.where(frame["b"] == "w", 0.7, 0))))
    y = pd.Series((rng.random(n) < p).astype(int))

    binners = {"a": ScoreBinner("numeric").fit(frame["a"], y), "b": ScoreBinner("categorical").fit(frame["b"], y)}
    woe = pd.DataFrame({f: binners[f].transform_woe(frame[f]) for f in binners})
    model = LogisticRegression(C=1e6, max_iter=1000).fit(woe, y)
    coefficients = dict(zip(woe.columns, model.coef_[0]))
    scale = ScoreScale()
    base, points = scorecard_points(binners, model.intercept_[0], coefficients, scale)

    lookup = {(r["feature"], r["bin"]): r["points"] for _, r in points.iterrows()}
    scores = base + sum(binners[f].groups(frame[f]).map(lambda g, f=f: lookup[(f, g)]) for f in binners)
    expected = scale.score_from_pd(model.predict_proba(woe)[:, 1])
    assert np.allclose(scores, expected, atol=1e-8)


def test_evaluation_metrics_on_known_cases():
    y = np.array([0, 0, 0, 1, 1, 1])
    perfect = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert math.isclose(evaluate(y, perfect)["auc"], 1.0) and math.isclose(ks_statistic(y, perfect), 1.0)
    assert math.isclose(evaluate(y, perfect)["gini"], 1.0)
    reversed_scores = 1 - perfect
    assert math.isclose(evaluate(y, reversed_scores)["auc"], 0.0)
    rng = np.random.default_rng(4)
    big_y = rng.integers(0, 2, 20_000)
    assert abs(evaluate(big_y, rng.random(20_000))["auc"] - 0.5) < 0.02
    assert math.isclose(evaluate(y, perfect)["predicted"], perfect.mean())


def test_prune_correlated_keeps_the_stronger_feature_of_a_correlated_pair():
    rng = np.random.default_rng(5)
    base = rng.normal(size=5000)
    woe = pd.DataFrame({"a": base, "b": base + rng.normal(scale=0.05, size=5000), "c": rng.normal(size=5000)})
    kept, dropped = prune_correlated(woe, {"a": 0.10, "b": 0.20, "c": 0.05}, threshold=0.85)
    assert kept == ["b", "c"] and [d[0] for d in dropped] == ["a"] and dropped[0][1] == "b"
    kept, _ = prune_correlated(woe, {"a": 0.30, "b": 0.20, "c": 0.05}, threshold=0.85)
    assert kept == ["a", "c"]                                        # now a is the stronger one


def test_prune_correlated_leaves_uncorrelated_features_alone_and_handles_chains():
    rng = np.random.default_rng(6)
    woe = pd.DataFrame(rng.normal(size=(3000, 3)), columns=["x", "y", "z"])
    kept, dropped = prune_correlated(woe, {"x": 0.1, "y": 0.1, "z": 0.1})
    assert kept == ["x", "y", "z"] and dropped == []
    base = rng.normal(size=3000)
    chain = pd.DataFrame({"p": base, "q": base + rng.normal(scale=0.02, size=3000),
                          "r": base + rng.normal(scale=0.03, size=3000)})
    kept, dropped = prune_correlated(chain, {"p": 0.1, "q": 0.3, "r": 0.2})
    assert kept == ["q"] and len(dropped) == 2


def test_ks_on_a_hand_worked_example():
    # Good scores .1 .2 .6 .7, bad scores .3 .5 .8 .9: the largest gap between the two
    # cumulative distributions is 0.5 (at thresholds .2 and .7).
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    score = np.array([0.1, 0.2, 0.6, 0.7, 0.3, 0.5, 0.8, 0.9])
    assert math.isclose(ks_statistic(y, score), 0.5)


def test_a_missing_value_never_seen_in_training_gets_a_neutral_woe():
    rng = np.random.default_rng(8)
    x = pd.Series(rng.uniform(0, 10, 4000))                          # no missing values in training
    y = pd.Series((rng.random(4000) < 0.1 + 0.02 * x).astype(int))
    binner = ScoreBinner("numeric").fit(x, y)
    assert "missing" not in binner.table.index
    woe = binner.transform_woe(pd.Series([np.nan, 5.0]))
    assert woe.iloc[0] == 0.0 and woe.iloc[1] != 0.0