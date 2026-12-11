"""Stage 0: turn the raw Lending Club file into a clean modelling table.

Usage:  python scripts/01_prepare_data.py data/raw/accepted_2007_to_2018Q4.csv.gz

Sample: 36-month loans issued June 2007 - June 2015 whose final outcome is known (fully paid or
charged off). The raw file is a snapshot from the end of 2018, so a loan issued by mid-2015 has had
its whole 36-month term plus a buffer. That removes right-censoring and the "Current" loans.

Output:  data/processed/loans_36m.parquet, data/processed/column_roles.json,
         data/processed/prepare_summary.txt
"""

import json
import sys

import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/accepted_2007_to_2018Q4.csv.gz"
OUT_DIR = "data/processed"
CHUNK = 100_000
FIRST_ISSUE = pd.Timestamp("2007-06-01")
LAST_ISSUE = pd.Timestamp("2015-06-30")

# Known at the time the loan was granted: allowed as model features.
ORIGINATION = [
    "loan_amnt", "funded_amnt", "term", "int_rate", "installment", "grade", "sub_grade",
    "emp_length", "home_ownership", "annual_inc", "verification_status", "purpose", "addr_state",
    "dti", "delinq_2yrs", "earliest_cr_line", "fico_range_low", "fico_range_high",
    "inq_last_6mths", "mths_since_last_delinq", "mths_since_last_record", "open_acc", "pub_rec",
    "revol_bal", "revol_util", "total_acc", "initial_list_status", "application_type",
    "pub_rec_bankruptcies", "collections_12_mths_ex_med",
]
# Only known AFTER the loan started: never features for PD (leakage). Used later for LGD, EAD
# and time-to-default.
OUTCOME = [
    "loan_status", "last_pymnt_d", "total_pymnt", "total_rec_prncp", "total_rec_int",
    "total_rec_late_fee", "recoveries", "collection_recovery_fee", "out_prncp", "last_pymnt_amnt",
]
DATES = ["issue_d", "earliest_cr_line", "last_pymnt_d"]
PERCENT = ["int_rate", "revol_util"]
CATEGORICAL = ["grade", "sub_grade", "emp_length", "home_ownership", "verification_status",
               "purpose", "addr_state", "initial_list_status", "application_type", "loan_status"]

wanted = set(["id", "issue_d"] + ORIGINATION + OUTCOME)

# Check the file has what we need before reading it all. A missing optional column is dropped with a
# warning; a missing essential one stops the script.
ESSENTIAL = ["id", "term", "loan_status", "issue_d", "grade", "int_rate"]
in_file = set(pd.read_csv(path, nrows=0).columns)
missing_essential = [c for c in ESSENTIAL if c not in in_file]
if missing_essential:
    sys.exit(f"Essential columns missing from the file: {missing_essential}")
missing_optional = sorted(c for c in wanted if c not in in_file)
if missing_optional:
    print(f"WARNING: columns not in the file, skipped: {missing_optional}\n")
ORIGINATION = [c for c in ORIGINATION if c in in_file]
OUTCOME = [c for c in OUTCOME if c in in_file]
DATES = [c for c in DATES if c in in_file]
PERCENT = [c for c in PERCENT if c in in_file]
CATEGORICAL = [c for c in CATEGORICAL if c in in_file]

# ---- 1. Read in chunks, filtering as we go, and count how many rows each rule removes -----------
funnel = {"rows read": 0, "36-month term": 0, "final outcome known": 0, "issued in window": 0}
parts = []
for chunk in pd.read_csv(path, usecols=lambda c: c in wanted, dtype=str, chunksize=CHUNK):
    funnel["rows read"] += len(chunk)

    # Rule 1: 36-month loans only.
    chunk = chunk[chunk["term"].fillna("").str.strip() == "36 months"]
    funnel["36-month term"] += len(chunk)

    # Rule 2: the loan has a final outcome (fully paid, charged off or default).
    status = chunk["loan_status"].fillna("")
    is_final = status.str.contains("Fully Paid") | status.str.contains("Charged Off") | status.eq("Default")
    chunk = chunk[is_final]
    funnel["final outcome known"] += len(chunk)

    # Rule 3: issued inside the window (June 2007 to June 2015).
    issue_date = pd.to_datetime(chunk["issue_d"], format="%b-%Y", errors="coerce")
    chunk = chunk[(issue_date >= FIRST_ISSUE) & (issue_date <= LAST_ISSUE)]
    funnel["issued in window"] += len(chunk)

    parts.append(chunk)

loans = pd.concat(parts, ignore_index=True)

# ---- 2. Types ----------------------------------------------------------------------------------
loans["term"] = loans["term"].str.strip().str.split().str[0].astype(int)       # " 36 months" -> 36
for col in PERCENT:                                                            # "13.56%" or 13.56
    loans[col] = pd.to_numeric(loans[col].astype(str).str.rstrip("%"), errors="coerce")
for col in DATES:
    loans[col] = pd.to_datetime(loans[col], format="%b-%Y", errors="coerce")
numeric = [c for c in ORIGINATION + OUTCOME
           if c not in CATEGORICAL + DATES + PERCENT + ["term"] and c in loans.columns]
for col in numeric:
    loans[col] = pd.to_numeric(loans[col], errors="coerce")
for col in CATEGORICAL:
    if col in loans.columns:
        loans[col] = loans[col].astype("category")

# ---- Sanity checks: stop if any filter did not do its job ---------------------------------------
if not loans["issue_d"].notna().all():
    sys.exit("CHECK FAILED: some issue dates could not be parsed")
if loans["issue_d"].min() < FIRST_ISSUE or loans["issue_d"].max() > LAST_ISSUE:
    sys.exit(f"CHECK FAILED: loans outside the issue window are in the sample "
             f"({loans['issue_d'].min().date()} to {loans['issue_d'].max().date()})")
if not (loans["term"] == 36).all():
    sys.exit("CHECK FAILED: loans with a term other than 36 months are in the sample")
_status = loans["loan_status"].astype(str)
if not (_status.str.contains("Fully Paid") | _status.str.contains("Charged Off") | _status.eq("Default")).all():
    sys.exit("CHECK FAILED: loans without a final outcome (for example Current or Late) are in the sample")
if not (funnel["rows read"] >= funnel["36-month term"] >= funnel["final outcome known"]
        >= funnel["issued in window"] > 0):
    sys.exit(f"CHECK FAILED: the selection funnel does not shrink step by step: {funnel}")
if funnel["issued in window"] != len(loans):
    sys.exit("CHECK FAILED: the funnel count does not match the number of rows kept")

# ---- 3. Target and checks ----------------------------------------------------------------------
status = loans["loan_status"].astype(str)
loans["default"] = (status.str.contains("Charged Off") | status.eq("Default")).astype(int)
loans["issue_year"] = loans["issue_d"].dt.year

n_dup = int(loans["id"].duplicated().sum())
loans = loans.drop_duplicates("id").reset_index(drop=True)

# ---- 4. Save -----------------------------------------------------------------------------------
loans.to_parquet(f"{OUT_DIR}/loans_36m.parquet", index=False)
roles = {"id": ["id"], "target": ["default"], "dates": DATES, "features": ORIGINATION,
         "outcome_do_not_use_as_features": OUTCOME}
with open(f"{OUT_DIR}/column_roles.json", "w") as f:
    json.dump(roles, f, indent=2)

# ---- 5. Summary --------------------------------------------------------------------------------
lines = []
lines.append("Sample selection (rows remaining after each rule, applied in order):")
for name, n in funnel.items():
    lines.append(f"  {name:<24}{n:>12,}")
lines.append(f"  duplicate ids removed   {n_dup:>12,}")
lines.append(f"\nFinal table: {len(loans):,} rows, {loans.shape[1]} columns")
lines.append(f"Default rate overall: {loans['default'].mean():.2%}")
lines.append("\nDefault rate and loan count by issue year:")
by_year = loans.groupby("issue_year")["default"].agg(["mean", "size"])
for year, row in by_year.iterrows():
    lines.append(f"  {int(year)}   {row['mean']:>7.2%}   {int(row['size']):>9,}")
lines.append("\nDefault rate by grade (should rise from A to G):")
for grade, row in loans.groupby("grade", observed=True)["default"].agg(["mean", "size"]).iterrows():
    lines.append(f"  {grade}   {row['mean']:>7.2%}   {int(row['size']):>9,}")
miss = loans[ORIGINATION].isna().mean().sort_values(ascending=False)
lines.append("\nColumns with the most missing values (feature columns only):")
for col, share in miss[miss > 0].head(10).items():
    lines.append(f"  {col:<32}{share:>8.1%}")
summary = "\n".join(lines)
print(summary)
with open(f"{OUT_DIR}/prepare_summary.txt", "w") as f:
    f.write(summary + "\n")