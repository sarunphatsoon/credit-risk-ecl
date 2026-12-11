"""Shared definitions for the credit risk project: data loading, the time-based split, feature
engineering, and the binning / Weight-of-Evidence helpers used by the scorecard."""

import numpy as np
import pandas as pd

DATA = "data/processed/loans_36m.parquet"

# Time-based split: train on early vintages, test on later ones (never a random split).
TRAIN_END = pd.Timestamp("2013-12-31")   # development sample: loans issued up to end of 2013
VALID_END = pd.Timestamp("2014-12-31")   # out-of-time validation: 2014. Test: Jan-Jun 2015.

# Lending Club's own risk assessment. Using these makes our model partly a copy of theirs, so the
# scorecard is built with and without them.
LENDING_CLUB_OWN = ["grade", "sub_grade", "int_rate"]

NUMERIC = [
    "loan_amnt", "log_annual_inc", "loan_to_income", "payment_to_income", "dti", "fico",
    "credit_history_months", "delinq_2yrs", "inq_last_6mths", "open_acc", "pub_rec", "log_revol_bal",
    "revol_util", "total_acc", "pub_rec_bankruptcies", "collections_12_mths_ex_med",
    "mths_since_last_delinq", "mths_since_last_record", "int_rate",
]
CATEGORICAL = [
    "emp_length", "home_ownership", "verification_status", "purpose", "addr_state",
    "initial_list_status", "grade", "sub_grade",
]
OUTCOME_COLUMNS = ["total_rec_prncp", "total_pymnt", "recoveries", "last_pymnt_amnt", "out_prncp",
                   "total_rec_late_fee", "collection_recovery_fee"]


def load_loans():
    return pd.read_parquet(DATA)


def _col(df, name):
    """A column, or all-missing if the file does not have it."""
    return df[name] if name in df.columns else pd.Series(np.nan, index=df.index)


def assign_split(issue_d):
    return np.select([issue_d <= TRAIN_END, issue_d <= VALID_END], ["train", "valid"], default="test")


def build_features(loans):
    """Model table: one row per loan, application-time features only, plus id, date, target, split."""
    income = _col(loans, "annual_inc").where(lambda s: s > 0)
    out = pd.DataFrame(index=loans.index)
    out["id"] = loans["id"]
    out["issue_d"] = loans["issue_d"]
    out["default"] = loans["default"]
    out["split"] = assign_split(loans["issue_d"])

    out["loan_amnt"] = _col(loans, "loan_amnt")
    out["log_annual_inc"] = np.log(income)
    out["loan_to_income"] = _col(loans, "loan_amnt") / income
    out["payment_to_income"] = _col(loans, "installment") * 12 / income     # yearly payment / income
    out["dti"] = _col(loans, "dti")
    out["fico"] = (_col(loans, "fico_range_low") + _col(loans, "fico_range_high")) / 2
    out["credit_history_months"] = (loans["issue_d"] - _col(loans, "earliest_cr_line")).dt.days / 30.4375
    for name in ["delinq_2yrs", "inq_last_6mths", "open_acc", "pub_rec", "revol_util", "total_acc",
                 "pub_rec_bankruptcies", "collections_12_mths_ex_med", "mths_since_last_delinq",
                 "mths_since_last_record", "int_rate"]:
        out[name] = _col(loans, name)
    out["log_revol_bal"] = np.log1p(_col(loans, "revol_bal").clip(lower=0))

    for name in CATEGORICAL:
        series = _col(loans, name)
        out[name] = series.astype("object").where(series.notna(), np.nan)
    return out


# ---------------------------------------------------------------------------------------------
# Binning and Weight of Evidence
# ---------------------------------------------------------------------------------------------

class Binner:
    """Turns a column into a small number of bins, fitted on the training data only.

    numeric:      quantile bins; missing values get their own bin ("missing")
    categorical:  each common level is a bin; rare levels (< min_share of training) are pooled
                  into "other"; missing values get their own bin
    """

    def __init__(self, kind, n_bins=10, min_share=0.005):
        self.kind, self.n_bins, self.min_share = kind, n_bins, min_share

    def fit(self, x):
        if self.kind == "numeric":
            values = x.dropna().to_numpy(dtype=float)
            if len(values) == 0:
                self.edges = np.array([])
            else:
                self.edges = np.unique(np.quantile(values, np.linspace(0, 1, self.n_bins + 1)[1:-1]))
        else:
            shares = x.dropna().value_counts(normalize=True)
            self.levels = set(shares[shares >= self.min_share].index)
        return self

    def _numeric_label(self, k):
        e = self.edges
        if len(e) == 0:
            return "00 all"
        if k == 0:
            return f"00 <= {e[0]:.4g}"
        if k == len(e):
            return f"{k:02d} > {e[-1]:.4g}"
        return f"{k:02d} ({e[k - 1]:.4g}, {e[k]:.4g}]"

    def transform(self, x):
        if self.kind == "numeric":
            arr = x.to_numpy(dtype=float)
            idx = np.searchsorted(self.edges, arr, side="left")      # value <= edge goes in the lower bin
            labels = np.array([self._numeric_label(k) for k in range(len(self.edges) + 1)], dtype=object)
            out = labels[idx]
            out[np.isnan(arr)] = "missing"
            return pd.Series(out, index=x.index)
        out = x.where(x.isin(self.levels), "other")
        return out.where(x.notna(), "missing").astype(str)


def woe_table(bins, y, smoothing=0.5):
    """Per-bin counts, bad rate, Weight of Evidence = ln(%good / %bad), and Information Value."""
    counts = pd.crosstab(bins, y).reindex(columns=[0, 1], fill_value=0)
    good, bad = counts[0] + smoothing, counts[1] + smoothing
    pct_good, pct_bad = good / good.sum(), bad / bad.sum()
    woe = np.log(pct_good / pct_bad)
    table = pd.DataFrame({
        "n": counts.sum(axis=1), "bad_rate": counts[1] / counts.sum(axis=1),
        "woe": woe, "iv": (pct_good - pct_bad) * woe,
    })
    return table


def information_value(bins, y):
    return float(woe_table(bins, y)["iv"].sum())


def psi(bins_reference, bins_other, eps=1e-4):
    """Population Stability Index of the bin distribution between two samples."""
    p = bins_reference.value_counts(normalize=True)
    q = bins_other.value_counts(normalize=True)
    keys = p.index.union(q.index)
    p, q = p.reindex(keys, fill_value=0).clip(lower=eps), q.reindex(keys, fill_value=0).clip(lower=eps)
    return float(((q - p) * np.log(q / p)).sum())