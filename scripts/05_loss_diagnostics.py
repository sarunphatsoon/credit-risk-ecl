"""Stage 3a: what the finished loans say about loss given default, exposure and timing.

Usage:  python scripts/05_loss_diagnostics.py

1. How the loss columns relate to each other (so we do not assume what they mean)
2. Loss given default (LGD) and exposure at default (EAD)
3. When defaults happen during the 36 months
4. How many loans pay off early
Output: data/processed/loss_assumptions.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import load_loans  # noqa: E402
from ecl_lib import months_between, scheduled_balance  # noqa: E402

TERM = 36
loans = load_loans()
loans["mob"] = months_between(loans["issue_d"], loans["last_pymnt_d"])       # months on book at the last payment
bad = loans[loans["default"] == 1].copy()
good = loans[loans["default"] == 0].copy()
assumptions = {}


def line(title):
    print(f"\n{'=' * 100}\n{title}")


# ---- 1. How the loss columns relate ---------------------------------------------------------------
line("1. How are the loss columns related? (checked on the data, not assumed)")
parts = bad["total_rec_prncp"] + bad["total_rec_int"] + bad["total_rec_late_fee"]
without_rec = ((bad["total_pymnt"] - parts).abs() < 0.5).mean()
with_rec = ((bad["total_pymnt"] - parts - bad["recoveries"]).abs() < 0.5).mean()
paid_in_full = ((good["total_rec_prncp"] - good["funded_amnt"]).abs() < 0.5).mean()
print(f"  charged-off loans: total_pymnt = principal + interest + late fees                holds for {without_rec:6.1%}")
print(f"  charged-off loans: total_pymnt = principal + interest + late fees + recoveries   holds for {with_rec:6.1%}")
print(f"  fully paid loans:  principal received = amount funded                            holds for {paid_in_full:6.1%}")
print(f"  average charged-off loan: funded {bad['funded_amnt'].mean():,.0f}   principal received "
      f"{bad['total_rec_prncp'].mean():,.0f}   recoveries {bad['recoveries'].mean():,.0f}   "
      f"recovery fee {bad['collection_recovery_fee'].mean():,.0f}")
print(f"  share of charged-off loans with any recovery: {(bad['recoveries'] > 0).mean():.1%}")

# ---- 2. LGD and EAD -------------------------------------------------------------------------------
line("2. Exposure at default and loss given default (charged-off loans)")
# Amortisation check: which number of payments k makes the schedule match the principal actually repaid?
actual_balance = (bad["funded_amnt"] - bad["total_rec_prncp"]).clip(lower=0)
print("  does the annuity schedule reproduce the balance left at default?  (mean absolute error / funded amount)")
errors = {}
for offset in (-2, -1, 0, 1):
    k = (bad["mob"] + offset).clip(lower=0)
    scheduled = scheduled_balance(bad["funded_amnt"], bad["int_rate"], TERM, k)
    errors[offset] = float((np.abs(scheduled - actual_balance) / bad["funded_amnt"]).mean())
    print(f"    payments made = months on book {offset:+d}:  {errors[offset]:7.2%}")
best_offset = min(errors, key=errors.get)
print(f"  -> best fit: payments made = months on book {best_offset:+d}")
assumptions["payments_made_offset"] = int(best_offset)

ead = actual_balance
net_recovery = np.minimum((bad["recoveries"] - bad["collection_recovery_fee"]).clip(lower=0), ead)
lgd_weighted = 1 - net_recovery.sum() / ead.sum()
lgd_each = (1 - net_recovery / ead.where(ead > 0)).clip(0, 1)
print(f"\n  EAD = amount funded - principal received.  Average EAD {ead.mean():,.0f} = {ead.mean() / bad['funded_amnt'].mean():.1%} of funded.")
print(f"  LGD = 1 - (recoveries - recovery fee) / EAD")
print(f"    EAD-weighted LGD {lgd_weighted:.1%}   average loan LGD {lgd_each.mean():.1%}   median {lgd_each.median():.1%}   "
      f"loans with zero recovery {(net_recovery <= 0).mean():.1%}")
assumptions["lgd_ead_weighted"] = float(lgd_weighted)
assumptions["ead_share_of_funded"] = float(ead.mean() / bad["funded_amnt"].mean())

frame = pd.DataFrame({"grade": bad["grade"].astype(str), "year": bad["issue_d"].dt.year, "ead": ead,
                      "recovered": net_recovery, "any": (net_recovery > 0)})
for label, key in (("grade", "grade"), ("issue year", "year")):
    table = frame.groupby(key).agg(defaults=("ead", "size"), ead=("ead", "sum"), recovered=("recovered", "sum"), any=("any", "mean"))
    table["lgd"] = 1 - table["recovered"] / table["ead"]
    print(f"\n  LGD by {label}:")
    print(f"    {label:<12}{'defaults':>10}{'LGD (EAD-weighted)':>21}{'with any recovery':>20}")
    for idx, r in table.iterrows():
        print(f"    {idx!s:<12}{int(r['defaults']):>10,}{r['lgd']:>21.1%}{r['any']:>20.1%}")
    assumptions[f"lgd_by_{key}"] = {str(i): float(v) for i, v in table["lgd"].items()}
print("  Recoveries arrive months or years after the charge-off, so recent vintages may look better or worse "
      "than they will finally turn out: check the trend by issue year.")

# ---- 3. When do defaults happen? ------------------------------------------------------------------
line("3. Timing of defaults (months on book at the last payment, charged-off loans)")
q = bad["mob"].quantile([0.1, 0.25, 0.5, 0.75, 0.9])
print("  months on book at last payment: " + "   ".join(f"{int(p * 100)}th pct = {v:.0f}" for p, v in q.items()))
buckets = pd.cut(bad["mob"], [-1, 5, 11, 17, 23, 29, 36], labels=["0-5", "6-11", "12-17", "18-23", "24-29", "30-36"])
by_bucket = bad.groupby(buckets, observed=False).agg(defaults=("mob", "size"), ead=("funded_amnt", "sum"))
print(f"\n    {'months':<9}{'share of defaults':>19}")
for label, r in by_bucket.iterrows():
    print(f"    {label:<9}{r['defaults'] / len(bad):>19.1%}")
print("\n  default month = last payment + shift  (1 = first missed payment, 3 = 90 days past due, 4 = typical charge-off):")
timing = {}
for shift in (1, 3, 4):
    month = bad["mob"] + shift
    timing[shift] = {h: float((month <= h).mean()) for h in (12, 24, 36)}
    print(f"    shift {shift}:  within 12 months {timing[shift][12]:6.1%}   within 24 {timing[shift][24]:6.1%}   within 36 {timing[shift][36]:6.1%}")
assumptions["share_of_defaults_within_12_months"] = {str(s): v[12] for s, v in timing.items()}

# ---- 4. Prepayment --------------------------------------------------------------------------------
line("4. Prepayment (fully paid loans: months on book at the last payment)")
modal = int(good["mob"].mode().iloc[0])
early = (good["mob"] <= TERM - 3).mean()
print(f"  most common last-payment month: {modal} (a loan paid on schedule ends at 36)")
print(f"  paid off at least 3 months early: {early:.1%} of fully paid loans (average last payment at month {good['mob'].mean():.1f})")
by_pay = pd.cut(good["mob"], [-1, 11, 23, 33, 36], labels=["0-11", "12-23", "24-33", "34-36"])
print(f"    {'months':<9}{'share of fully paid loans':>27}")
for label, share in good.groupby(by_pay, observed=False).size().div(len(good)).items():
    print(f"    {label:<9}{share:>27.1%}")
assumptions["share_prepaid_3_months_early"] = float(early)

with open("data/processed/loss_assumptions.json", "w") as f:
    json.dump(assumptions, f, indent=2)
print("\nSaved data/processed/loss_assumptions.json")