"""Scorecard building blocks: monotonic Weight-of-Evidence binning, score scaling, evaluation metrics."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from common import Binner, woe_table


def pava_blocks(rates, weights, increasing):
    """Pool Adjacent Violators: merge neighbouring bins until the rate is monotone.

    Returns a list of blocks, each a list of the original bin positions that were merged."""
    sign = 1.0 if increasing else -1.0
    stack = []
    for position, (rate, weight) in enumerate(zip(rates, weights)):
        stack.append([float(rate), float(weight), [position]])
        while len(stack) > 1 and sign * stack[-2][0] > sign * stack[-1][0]:
            later, earlier = stack.pop(), stack.pop()
            weight_sum = earlier[1] + later[1]
            rate_mix = (earlier[0] * earlier[1] + later[0] * later[1]) / weight_sum
            stack.append([rate_mix, weight_sum, earlier[2] + later[2]])
    return [block[2] for block in stack]


class ScoreBinner:
    """Bins one feature for the scorecard and maps each bin to its Weight of Evidence.

    Numeric features: quantile bins, then neighbouring bins are merged until the default rate is
    monotone in the feature (the direction is whatever the data shows). "missing" stays its own bin.
    Categorical features: common levels, rare ones pooled into "other", missing in its own bin.
    Fitted on the training sample only.
    """

    def __init__(self, kind, n_bins=10, min_share=0.005, monotone=True, smoothing=0.5):
        self.kind, self.n_bins, self.min_share = kind, n_bins, min_share
        self.monotone, self.smoothing = monotone, smoothing

    def fit(self, x, y):
        self.binner = Binner(self.kind, self.n_bins, self.min_share).fit(x)
        raw = self.binner.transform(x)
        counts = woe_table(raw, y, smoothing=0)
        self.group_of = {label: label for label in counts.index}

        if self.kind == "numeric" and self.monotone:
            ordered = sorted(label for label in counts.index if label != "missing")
            if len(ordered) > 2:
                rates = counts.loc[ordered, "bad_rate"].to_numpy()
                sizes = counts.loc[ordered, "n"].to_numpy()
                trend = np.corrcoef(np.arange(len(ordered)), rates)[0, 1]
                for block in pava_blocks(rates, sizes, increasing=bool(trend >= 0)):
                    name = self._group_name([int(ordered[p][:2]) for p in block])
                    for p in block:
                        self.group_of[ordered[p]] = name

        groups = raw.map(self.group_of)
        self.table = woe_table(groups, y, smoothing=self.smoothing)
        return self

    def _group_name(self, indices):
        edges = self.binner.edges
        first, last = min(indices), max(indices)
        low = "-inf" if first == 0 else f"{edges[first - 1]:.4g}"
        high = "inf" if last >= len(edges) else f"{edges[last]:.4g}"
        return f"{first:02d} ({low}, {high}]"

    def groups(self, x):
        raw = self.binner.transform(x)
        return raw.map(self.group_of).fillna("other")

    def transform_woe(self, x):
        woe = self.table["woe"]
        values = self.groups(x).map(woe)
        return values.fillna(woe.get("other", 0.0)).astype(float)


class ScoreScale:
    """Points scaling: base_score at odds base_odds (good:bad); every pdo points double the odds."""

    def __init__(self, base_score=600, base_odds=50, pdo=20):
        self.factor = pdo / np.log(2)
        self.offset = base_score - self.factor * np.log(base_odds)

    def score_from_pd(self, pd_bad):
        pd_bad = np.asarray(pd_bad, dtype=float)
        return self.offset + self.factor * np.log((1 - pd_bad) / pd_bad)


def scorecard_points(binners, intercept, coefficients, scale):
    """Points for every bin of every feature, plus the base points. Score = base + sum of points."""
    rows = []
    for feature, binner in binners.items():
        beta = coefficients[feature]
        for group, row in binner.table.iterrows():
            rows.append({"feature": feature, "bin": group, "n": int(row["n"]), "bad_rate": row["bad_rate"],
                         "woe": row["woe"], "points": -scale.factor * beta * row["woe"]})
    base = scale.offset - scale.factor * intercept
    return base, pd.DataFrame(rows)


def ks_statistic(y, score):
    fpr, tpr, _ = roc_curve(y, score)
    return float(np.max(tpr - fpr))


def evaluate(y, pd_pred):
    """AUC, Gini, KS (higher predicted PD = riskier), plus predicted vs actual default rate."""
    auc = roc_auc_score(y, pd_pred)
    return {"auc": auc, "gini": 2 * auc - 1, "ks": ks_statistic(y, pd_pred),
            "predicted": float(np.mean(pd_pred)), "actual": float(np.mean(y))}


def prune_correlated(woe, iv, threshold=0.85):
    """Drop the weaker feature of every pair whose WoE columns are correlated above the threshold.

    iv: dict feature -> Information Value (the feature with the higher IV is kept).
    Returns (kept features, list of (dropped, kept partner, correlation))."""
    kept = list(woe.columns)
    corr = woe.corr().abs()
    dropped = []
    while True:
        worst = None
        for i, a in enumerate(kept):
            for b in kept[i + 1:]:
                if corr.loc[a, b] > threshold and (worst is None or corr.loc[a, b] > worst[2]):
                    worst = (a, b, corr.loc[a, b])
        if worst is None:
            return kept, dropped
        a, b, c = worst
        loser, partner = (a, b) if iv[a] < iv[b] else (b, a)
        kept.remove(loser)
        dropped.append((loser, partner, float(c)))
