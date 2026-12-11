"""Stage 1b: build the Weight-of-Evidence scorecard.

Usage:  python scripts/03_scorecard.py        (run scripts/02_screen_features.py first)

Two scorecards, both fitted on the TRAINING sample (loans issued up to 2013) only:
  A  independent: borrower and loan features only
  B  with Lending Club's own sub-grade added (shows how much their grade adds)
Each: monotonic WoE binning -> logistic regression on the WoE values -> points (600 at 50:1 odds,
20 points to double the odds). Evaluated on train, validation (2014) and test (Jan-Jun 2015).
Output: data/processed/scorecard_A.csv, scorecard_B.csv, pd_predictions.parquet, scorecards.pkl
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sklearn.linear_model import LogisticRegression  # noqa: E402

from common import NUMERIC, build_features, load_loans  # noqa: E402
from scorecard_lib import (ScoreBinner, ScoreScale, evaluate, prune_correlated,  # noqa: E402
                           scorecard_points)

OUT = "data/processed"
scale = ScoreScale(base_score=600, base_odds=50, pdo=20)

data = build_features(load_loans())
parts = {name: data[data["split"] == name] for name in ["train", "valid", "test"]}
y = {name: part["default"] for name, part in parts.items()}

# ---- Which features: read the screen from Stage 1a ----------------------------------------------
screen = pd.read_csv(f"{OUT}/feature_screen.csv")
usable = screen[(screen["IV"] >= 0.02) & (screen["IV"] <= 0.5) & (screen["stability"] != "MAJOR shift")]
independent = usable[~usable["lending_club_own"].astype(bool)]["feature"].tolist()
iv_of = dict(zip(screen["feature"], screen["IV"]))
FEATURE_SETS = {"A": independent, "B": independent + (["sub_grade"] if "sub_grade" in set(usable["feature"]) else [])}


def fit_scorecard(name, features):
    print(f"\n{'=' * 100}\nScorecard {name}: {len(features)} candidate features")
    kinds = {f: ("numeric" if f in NUMERIC else "categorical") for f in features}
    binners = {f: ScoreBinner(kinds[f]).fit(parts["train"][f], y["train"]) for f in features}
    woe = {s: pd.DataFrame({f: binners[f].transform_woe(parts[s][f]) for f in features}) for s in parts}

    # Features that carry almost the same information: keep the one with more predictive power.
    features, pruned = prune_correlated(woe["train"], iv_of, threshold=0.85)
    for dropped, partner, c in pruned:
        print(f"  dropping {dropped}: correlated {c:.2f} with {partner}, which is the stronger of the two")

    # Weight of Evidence is ln(good/bad), so every coefficient on a sensible feature is NEGATIVE.
    # A positive one means the feature is acting against its own evidence (collinearity): drop it.
    while True:
        model = LogisticRegression(C=1e6, max_iter=1000).fit(woe["train"][features], y["train"])
        coefficients = dict(zip(features, model.coef_[0]))
        wrong_sign = {f: c for f, c in coefficients.items() if c > 0}
        if not wrong_sign:
            break
        worst = max(wrong_sign, key=wrong_sign.get)
        print(f"  dropping {worst} (coefficient {wrong_sign[worst]:+.3f} has the wrong sign)")
        features = [f for f in features if f != worst]

    print("\n  Coefficients on WoE (all should be negative; about -1 means the binning is used 'as is'):")
    for f in sorted(features, key=lambda f: coefficients[f]):
        print(f"    {f:<24}{coefficients[f]:>9.3f}")
    print(f"    {'intercept':<24}{model.intercept_[0]:>9.3f}")

    corr = woe["train"][features].corr().abs().to_numpy(copy=True)
    np.fill_diagonal(corr, 0)
    pairs = [(features[i], features[j], corr[i, j]) for i in range(len(features))
             for j in range(i + 1, len(features)) if corr[i, j] > 0.6]
    for a, b, c in pairs:
        print(f"  NOTE: {a} and {b} are correlated (|r| = {c:.2f} on WoE): they share information")

    predictions = {s: model.predict_proba(woe[s][features])[:, 1] for s in parts}
    print("\n  Performance (higher AUC/Gini/KS = better ranking; predicted vs actual = calibration):")
    print(f"    {'sample':<8}{'AUC':>8}{'Gini':>8}{'KS':>8}{'predicted PD':>14}{'actual':>10}")
    for s in parts:
        m = evaluate(y[s], predictions[s])
        print(f"    {s:<8}{m['auc']:>8.3f}{m['gini']:>8.3f}{m['ks']:>8.3f}{m['predicted']:>14.2%}{m['actual']:>10.2%}")

    kept = {f: binners[f] for f in features}
    base, points = scorecard_points(kept, model.intercept_[0], coefficients, scale)
    return {"features": features, "binners": kept, "model": model, "predictions": predictions,
            "base_points": base, "points": points, "coefficients": coefficients}


results = {name: fit_scorecard(name, features) for name, features in FEATURE_SETS.items()}

# ---- The scorecard table of model A --------------------------------------------------------------
A = results["A"]
print(f"\n{'=' * 100}\nScorecard A: points per bin (base points {A['base_points']:.1f}; score = base + sum of points)")
print(f"  {'feature':<22}{'bin':<34}{'loans':>9}{'default':>9}{'WoE':>8}{'points':>8}")
for _, r in A["points"].iterrows():
    print(f"  {r['feature']:<22}{r['bin']:<34}{r['n']:>9,}{r['bad_rate']:>9.1%}{r['woe']:>8.2f}{r['points']:>8.1f}")

# ---- Do scores rank risk? Default rate by score band on the test sample -------------------------
print(f"\n{'=' * 100}\nScore bands on the TEST sample (Jan-Jun 2015), scorecard A: default rate should fall as score rises")
test_score = scale.score_from_pd(A["predictions"]["test"])
bands = pd.qcut(pd.Series(test_score), 10, labels=False, duplicates="drop")
table = pd.DataFrame({"score": test_score, "pd": A["predictions"]["test"], "default": y["test"].to_numpy(),
                      "band": bands}).groupby("band").agg(loans=("default", "size"), score_min=("score", "min"),
                                                          score_max=("score", "max"), predicted=("pd", "mean"),
                                                          actual=("default", "mean"))
print(f"  {'band':<6}{'loans':>9}{'score range':>16}{'predicted PD':>14}{'actual':>10}")
for band, r in table.iterrows():
    print(f"  {band + 1:<6}{int(r['loans']):>9,}{r['score_min']:>8.0f} -{r['score_max']:>5.0f}{r['predicted']:>14.1%}{r['actual']:>10.1%}")
print(f"  actual default rate falls monotonically with score: {bool(table['actual'].is_monotonic_decreasing)}")

# ---- Save ----------------------------------------------------------------------------------------
for name, res in results.items():
    res["points"].assign(base_points=res["base_points"]).to_csv(f"{OUT}/scorecard_{name}.csv", index=False)
predictions = pd.concat([
    pd.DataFrame({"id": parts[s]["id"].to_numpy(), "split": s, "default": y[s].to_numpy(),
                  "pd_A": results["A"]["predictions"][s], "pd_B": results["B"]["predictions"][s]})
    for s in parts], ignore_index=True)
predictions["score_A"] = scale.score_from_pd(predictions["pd_A"])
predictions["score_B"] = scale.score_from_pd(predictions["pd_B"])
predictions.to_parquet(f"{OUT}/pd_predictions.parquet", index=False)
with open(f"{OUT}/scorecards.pkl", "wb") as f:
    pickle.dump({"results": results, "scale": scale}, f)
print(f"\nSaved scorecard_A.csv, scorecard_B.csv, pd_predictions.parquet and scorecards.pkl in {OUT}/")