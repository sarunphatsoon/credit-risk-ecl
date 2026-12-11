import sys
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/accepted_2007_to_2018Q4.csv.gz"

NEEDED = [
    "id", "loan_amnt", "funded_amnt", "term", "int_rate", "installment", "grade", "sub_grade",
    "emp_length", "home_ownership", "annual_inc", "verification_status", "issue_d", "loan_status",
    "purpose", "addr_state", "dti", "delinq_2yrs", "earliest_cr_line", "fico_range_low",
    "fico_range_high", "inq_last_6mths", "mths_since_last_delinq", "mths_since_last_record",
    "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc", "initial_list_status",
    "application_type", "pub_rec_bankruptcies", "collections_12_mths_ex_med",
    "last_pymnt_d", "total_pymnt", "total_rec_prncp", "total_rec_int", "total_rec_late_fee",
    "recoveries", "collection_recovery_fee", "out_prncp", "last_pymnt_amnt",
]

header = pd.read_csv(path, nrows = 0)
columns = list(header.columns)
with open("data/raw_columns.txt", "w") as f:
    f.write("\n".join(columns))

print(f"File: {path}")
print(f"Columns in file: {len(columns)} (all names saved to data/raw_columns.txt)")
missing = [c for c in NEEDED if c not in columns]
print(f"Columns we need: {len(NEEDED)} missing from the file: {missing if missing else "none"}")

n_rows = 0
terms, statuses, years = {}, {}, {}
for chunk in pd.read_csv(path, usecols = ["term", "loan_status", "issue_d"], dtype = str, chunksize = 250_000):
    n_rows += len(chunk)
    for series, store in ((chunk["term"], terms),
                          (chunk["loan_status"], statuses),
                          (chunk["issue_d"].str[-4:], years)):
        for value, count in series.fillna("(blank)").value_counts().items():
            store[value] = store.get(value, 0) + int(count)

print(f"\nRows: {n_rows:,}")
for title, store in (("term", terms), ("loan_status", statuses), ("issue year", years)):
    print(f"\n{title}:")
    items = sorted(store.items()) if title == "issue year" else sorted(store.items(), key = lambda kv: -kv[1])[:25]
    for value, count in items:
        print(f"  {value!r:<55}{count:>10,}")