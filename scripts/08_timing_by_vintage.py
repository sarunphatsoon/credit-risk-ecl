"""Does default timing change from vintage to vintage? (a check on the timing curve used in the ECL)

Usage:  python scripts/08_timing_by_vintage.py

For each issue year: the default rate, how early defaults happen (default month = month of the last payment + 3,
as in the ECL) and how early good loans pay off. If later vintages default later than the 2007-2011 loans the
ECL's timing curve was estimated on, the ECL puts too little default risk into the remaining life of seasoned loans.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import load_loans  # noqa: E402
from ecl_lib import months_between  # noqa: E402

SHIFT = 3
loans = load_loans()
loans["mob"] = months_between(loans["issue_d"], loans["last_pymnt_d"])
loans = loans[loans["mob"].notna()].copy()
loans["mob"] = loans["mob"].astype(int)
loans["year"] = loans["issue_d"].dt.year

print(f"{'issue year':<12}{'loans':>9}{'default rate':>14}{'defaults':>10}{'within 12m':>12}{'within 24m':>12}{'median month':>14}{'paid early':>12}")
for year, part in loans.groupby("year"):
    bad = part[part["default"] == 1]
    good = part[part["default"] == 0]
    d = bad["mob"] + SHIFT
    print(f"{int(year):<12}{len(part):>9,}{len(bad) / len(part):>14.2%}{len(bad):>10,}{(d <= 12).mean():>12.1%}{(d <= 24).mean():>12.1%}"
          f"{d.median():>14.0f}{(good['mob'] <= 33).mean():>12.1%}")
print("\nwithin 12m / 24m: share of that year's defaults that occurred within 12 / 24 months of origination.")
print("paid early: share of that year's fully paid loans whose last payment was in month 33 or earlier.")