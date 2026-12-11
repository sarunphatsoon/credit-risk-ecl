"""Validation building blocks: calibration measures, recalibration, discrimination over time."""

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def expit(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def fit_intercept_shift(pd_pred, y):
    """The shift delta (on the logit scale) that makes the average predicted PD equal the actual rate."""
    z, target = logit(pd_pred), float(np.mean(y))
    return float(brentq(lambda d: expit(z + d).mean() - target, -10, 10))


def apply_shift(pd_pred, delta):
    return expit(logit(pd_pred) + delta)


def fit_platt(pd_pred, y):
    """(intercept, slope) of logit(actual) = a + b * logit(predicted). Perfect calibration is (0, 1)."""
    model = LogisticRegression(C=1e6, max_iter=1000).fit(logit(pd_pred).reshape(-1, 1), np.asarray(y))
    return float(model.intercept_[0]), float(model.coef_[0][0])


def apply_platt(pd_pred, intercept, slope):
    return expit(intercept + slope * logit(pd_pred))


def calibration_table(pd_pred, y, bins=10):
    """Predicted vs actual default rate in equal-sized bands of predicted PD."""
    frame = pd.DataFrame({"pd": np.asarray(pd_pred, dtype=float), "default": np.asarray(y)})
    frame["band"] = pd.qcut(frame["pd"], bins, labels=False, duplicates="drop")
    table = frame.groupby("band").agg(loans=("default", "size"), predicted=("pd", "mean"), actual=("default", "mean"))
    table["actual_over_predicted"] = table["actual"] / table["predicted"]
    return table


def auc_by_period(y, pred, period):
    """AUC within each period (for example each issue quarter): does ranking power hold up over time?"""
    frame = pd.DataFrame({"y": np.asarray(y), "pred": np.asarray(pred), "period": np.asarray(period)})
    rows = []
    for label, part in frame.groupby("period"):
        if part["y"].nunique() == 2:
            rows.append({"period": label, "loans": len(part), "default_rate": part["y"].mean(),
                         "auc": roc_auc_score(part["y"], part["pred"])})
    return pd.DataFrame(rows)


def brier(y, pd_pred):
    return float(brier_score_loss(np.asarray(y), np.asarray(pd_pred, dtype=float)))

def to_model_frame(frame, features, categories):
    """Feature columns ready for a tree model. Columns listed in `categories` become pandas categoricals
    with exactly those levels; any other level (unseen in training) becomes missing, explicitly."""
    X = frame[features].copy()
    for f in features:
        if f in categories:
            known = X[f].where(X[f].isin(categories[f]))
            X[f] = pd.Categorical(known, categories = categories[f])
    return X