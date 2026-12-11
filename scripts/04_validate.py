"""Stage 2: validation pack.

Usage:  python scripts/04_validate.py        (run scripts/03_scorecard.py first)

1. Challenger: gradient boosting on the raw features, compared with the two scorecards
2. Discrimination over time: AUC by issue quarter on 2014 and early 2015
3. Calibration: predicted vs actual default rate, and recalibration fitted on 2014 and judged on 2015
4. Score stability: PSI of the score distribution
Output: data/processed/recalibration.json, pd_predictions_challenger.parquet
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from common import CATEGORICAL, LENDING_CLUB_OWN, NUMERIC, Binner, build_features, load_loans, psi  # noqa: E402
from scorecard_lib import ScoreScale  # noqa: E402
from validation_lib import (apply_platt, apply_shift, auc_by_period, brier, calibration_table,  # noqa: E402
                            fit_intercept_shift, fit_platt, to_model_frame)

OUT = "data/processed"
scale = ScoreScale()

data = build_features(load_loans())
saved = pd.read_parquet(f"{OUT}/pd_predictions.parquet").set_index("id")
parts = {}
for name in ["train", "valid", "test"]:
    part = data[data["split"] == name]
    parts[name] = part.assign(pd_A=saved.loc[part["id"], "pd_A"].to_numpy(), pd_B=saved.loc[part["id"], "pd_B"].to_numpy())
y = {name: part["default"].to_numpy() for name, part in parts.items()}


def line(title):
    print(f"\n{'=' * 100}\n{title}")


# ---- 1. Challenger: gradient boosting -------------------------------------------------------------
ALL_FEATURES = NUMERIC + CATEGORICAL
INDEPENDENT = [f for f in ALL_FEATURES if f not in LENDING_CLUB_OWN]
categories = {f: sorted(parts["train"][f].dropna().unique()) for f in CATEGORICAL}

def prepare(frame, features):
    return to_model_frame(frame, features, categories)      # unseen levels become missing

def fit_gbm(features):
    model = HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.05, max_iter=400, l2_regularization=1.0, early_stopping=True,
        validation_fraction=0.1, n_iter_no_change=20, categorical_features="from_dtype", random_state=0)
    model.fit(prepare(parts["train"], features), y["train"])
    return {s: model.predict_proba(prepare(parts[s], features))[:, 1] for s in parts}, model.n_iter_


gbm_ind, trees_ind = fit_gbm(INDEPENDENT)
gbm_all, trees_all = fit_gbm(ALL_FEATURES)
models = {
    "Scorecard A (independent)": {s: parts[s]["pd_A"].to_numpy() for s in parts},
    "Scorecard B (+ LC sub-grade)": {s: parts[s]["pd_B"].to_numpy() for s in parts},
    f"GBM, independent features ({trees_ind} trees)": gbm_ind,
    f"GBM, all incl. LC's ({trees_all} trees)": gbm_all,
}

line("1. Ranking power: AUC (and Gini = 2*AUC - 1) by model and sample")
print(f"  {'model':<44}{'train':>14}{'valid (2014)':>16}{'test (2015)':>16}")
for name, preds in models.items():
    cells = [f"{roc_auc_score(y[s], preds[s]):.3f} ({2 * roc_auc_score(y[s], preds[s]) - 1:.3f})" for s in parts]
    print(f"  {name:<44}{cells[0]:>14}{cells[1]:>16}{cells[2]:>16}")
print("  A big gap between train and out-of-time AUC would mean overfitting; the challenger shows how much "
      "signal the scorecard leaves on the table.")

# ---- 2. Stability of ranking power over time ------------------------------------------------------
line("2. Ranking power by issue quarter (out-of-time): does the AUC hold up?")
later = pd.concat([parts["valid"], parts["test"]])
quarter = later["issue_d"].dt.to_period("Q").astype(str).to_numpy()
y_later = later["default"].to_numpy()
keys = {"A": "Scorecard A (independent)", "B": "Scorecard B (+ LC sub-grade)",
        "GBM": f"GBM, independent features ({trees_ind} trees)"}
by_q = {k: auc_by_period(y_later, np.concatenate([models[v]["valid"], models[v]["test"]]), quarter)
        for k, v in keys.items()}
print(f"  {'quarter':<10}{'loans':>9}{'default':>9}{'AUC A':>9}{'AUC B':>9}{'AUC GBM':>9}")
for i, row in by_q["A"].iterrows():
    print(f"  {row['period']:<10}{int(row['loans']):>9,}{row['default_rate']:>9.1%}{row['auc']:>9.3f}"
          f"{by_q['B'].loc[i, 'auc']:>9.3f}{by_q['GBM'].loc[i, 'auc']:>9.3f}")

# ---- 3. Calibration and recalibration -------------------------------------------------------------
line("3. Calibration: average predicted PD vs actual default rate")
recalibration = {}
for tag, label in [("A", "Scorecard A"), ("B", "Scorecard B")]:
    col = f"pd_{tag}"
    print(f"\n  {label}")
    print(f"    {'sample':<8}{'predicted':>11}{'actual':>9}{'actual / predicted':>20}")
    for s in parts:
        print(f"    {s:<8}{parts[s][col].mean():>11.2%}{y[s].mean():>9.2%}{y[s].mean() / parts[s][col].mean():>20.2f}")
    delta = fit_intercept_shift(parts["valid"][col], y["valid"])
    a, b = fit_platt(parts["valid"][col], y["valid"])
    recalibration[tag] = {"shift_fitted_on_2014": delta, "platt_intercept_fitted_on_2014": a, "platt_slope_fitted_on_2014": b,
                          "actual_default_rate": {s: float(y[s].mean()) for s in parts}}
    print(f"    recalibration fitted on 2014:  intercept shift = {delta:+.3f} (logit scale);  "
          f"Platt intercept = {a:+.3f}, slope = {b:.3f}  (perfect calibration would be 0 and 1)")

    raw = parts["test"][col].to_numpy()
    options = {"no recalibration": raw, "intercept shift": apply_shift(raw, delta), "Platt (slope + intercept)": apply_platt(raw, a, b)}
    print(f"\n    Judged on 2015 (not used for fitting):")
    print(f"      {'method':<28}{'predicted':>11}{'actual':>9}{'Brier score':>13}{'AUC':>8}")
    for name, p in options.items():
        print(f"      {name:<28}{p.mean():>11.2%}{y['test'].mean():>9.2%}{brier(y['test'], p):>13.5f}{roc_auc_score(y['test'], p):>8.3f}")

    table_raw = calibration_table(raw, y["test"])
    print(f"\n    Score bands on 2015: actual vs predicted, before and after the intercept shift")
    print(f"      {'band':<6}{'loans':>8}{'actual':>9}{'predicted (raw)':>17}{'predicted (shifted)':>21}")
    shifted_by_loan = pd.Series(options["intercept shift"], index=parts["test"].index)
    bands = pd.qcut(pd.Series(raw, index=parts["test"].index), 10, labels=False, duplicates="drop")
    shifted_mean = shifted_by_loan.groupby(bands).mean()
    for band, r in table_raw.iterrows():
        print(f"      {band + 1:<6}{int(r['loans']):>8,}{r['actual']:>9.1%}{r['predicted']:>17.1%}{shifted_mean[band]:>21.1%}")

# ---- 4. Score stability ---------------------------------------------------------------------------
line("4. Stability of the score distribution (PSI vs training: under 0.1 stable, 0.1-0.25 moderate, over 0.25 major)")
score_train = pd.Series(scale.score_from_pd(parts["train"]["pd_A"]))
binner = Binner("numeric").fit(score_train)
for s in ["valid", "test"]:
    value = psi(binner.transform(score_train), binner.transform(pd.Series(scale.score_from_pd(parts[s]["pd_A"]))))
    print(f"  scorecard A, train -> {s}: PSI = {value:.3f}")

# ---- Save -----------------------------------------------------------------------------------------
with open(f"{OUT}/recalibration.json", "w") as f:
    json.dump(recalibration, f, indent=2)
challenger = pd.concat([pd.DataFrame({"id": parts[s]["id"].to_numpy(), "split": s, "pd_gbm_independent": gbm_ind[s],
                                      "pd_gbm_all": gbm_all[s]}) for s in parts], ignore_index=True)
challenger.to_parquet(f"{OUT}/pd_predictions_challenger.parquet", index=False)
print(f"\nSaved recalibration.json and pd_predictions_challenger.parquet in {OUT}/")