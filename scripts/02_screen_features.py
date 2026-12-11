import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # find common.py next to this file

from common import (CATEGORICAL, LENDING_CLUB_OWN, NUMERIC, OUTCOME_COLUMNS, Binner, build_features,
                    information_value, load_loans, psi)

loans = load_loans()
data = build_features(loans)

print("Time-based split")
print(f"  {"sample":<8}{"loans":>10}{"issued from":>14}{'to':>12}{"default rate":>15}")
for name in ["train", "valid", "test"]:
    part = data[data["split"] == name]
    print(f"   {name:<8}{len(part):>10,}{part["issue_d"].min().date()!s:>14}{part["issue_d"].max().date()!s:>12}"
          f"{part['default'].mean():>15.2%}")

train = data[data["split"] == "train"]
valid = data[data["split"] == "valid"]
test = data[data["split"] == "test"]

def iv_label(iv):
    if iv > 0.5:
        return "suspicious (too strong)"
    if iv >= 0.3:
        return "strong"
    if iv >= 0.1:
        return "medium"
    if iv >= 0.02:
        return "weak"
    return "useless"

def psi_label(value):
    return "stable" if value < 0.1 else "moderate shift" if value < 0.25 else "MAJOR shift"

rows = []
for feature in NUMERIC + CATEGORICAL:
    kind = "numeric" if feature in NUMERIC else "categorical"
    binner = Binner(kind).fit(train[feature])
    b_train, b_valid, b_test = (binner.transform(d[feature]) for d in (train, valid, test))
    iv = information_value(b_train, train["default"])
    rows.append({
        "feature": feature, "kind": kind, "lending_club_own": feature in LENDING_CLUB_OWN,
        "missing_%": 100 * train[feature].isna().mean(), "bins": b_train.nunique(),
        "IV": iv, "strength": iv_label(iv),
        "IV_valid": information_value(b_valid, valid["default"]),
        "PSI_valid": psi(b_train, b_valid), "PSI_test": psi(b_train, b_test),
    })
screen = pd.DataFrame(rows).sort_values("IV", ascending = False).reset_index(drop = True)
screen["stability"] = screen[["PSI_valid", "PSI_test"]].max(axis = 1).map(psi_label)
screen.to_csv("data/processed/feature_screen.csv", index = False)

print("\nFeature screen (fitted on the training sample; IV_valid is the same feature scored on 2014)")
print(f"  {'feature':<28}{'miss%':>6}{'bins':>5}{'IV':>8}{'IV_valid':>9}{"PSI_val":>9}{"PSI_test":>9}"
      f"  {"strength":<24}{"stability"}")
for _, r in screen.iterrows():
    own = " *" if r["lending_club_own"] else " "
    print(f"   {r["feature"]:<26}{own}{r["missing_%"]:>6.1f}{r["bins"]:>5}{r["IV"]:>8.3f}{r["IV_valid"]:>9.3f}"
          f"{r["PSI_valid"]:>9.3f}{r["PSI_test"]:>9.3f}  {r["strength"]:<24}{r["stability"]}")
print("  (* = Lending Club's own risk assessment)")

print("\nLeakage check: columns that only exist AFTER the outcome (must never be used as features)")
for name in OUTCOME_COLUMNS:
    if name in loans.columns:
        train_values = loans.loc[train.index, name]
        binner = Binner("numeric").fit(train_values)
        iv = information_value(binner.transform(train_values), train["default"])
        print(f"   {name:<24} IV = {iv:>8.3f}   {iv_label(iv)}")

usable = screen[(screen["IV"] >= 0.02) & (screen["IV"] <= 0.5) & (screen["stability"] != "MAJOR shift")]
own = usable[usable["lending_club_own"]]["feature"].tolist()
independent = usable[~usable["lending_club_own"]]["feature"].tolist()
print("\nCandidates for the scorecard (IV between 0.02 and 0.5, no major population shift):")
print(f"   independent features  ({len(independent)}): {',  '.join(independent)}")
print(f"   Lending Club's own    ({len(own)}): {', '.join(own) if own else "none"}")
dropped = screen[~screen["feature"].isin(usable["feature"])]
print(f"  screened out ({len(dropped)}): " + ", ".join(
    f"{r["feature"]} ({r["strength"]}, {r["stability"]})" for _, r in dropped.iterrows()))