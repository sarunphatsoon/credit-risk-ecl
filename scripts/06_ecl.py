"""Stage 3b: IFRS 9 expected credit loss at a reporting date, backtested against what actually happened.

Usage:  python scripts/06_ecl.py        (run 03_scorecard.py first)

Reporting date 31 Dec 2014. Everything the model uses is estimated from information available then:
  - default timing, prepayment and LGD from loans issued up to 2011 (fully matured by the reporting date)
  - PDs from the scorecards (trained on loans issued up to 2013), optionally scaled by an actual-to-expected
    ratio measured on loans issued 2012-2013 using only defaults observed by the reporting date
The ECL is then compared with the losses that really followed (the data runs to the end of 2018).
Stage 3 = stopped paying 90+ days before the reporting date. Stage 2 cannot be modelled (no delinquency
history in the data); every other performing loan is Stage 1.
Output: data/processed/ecl_results.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import load_loans  # noqa: E402
from ecl_lib import expected_loss, months_between, scheduled_balance, timing_curves  # noqa: E402

TERM = 36
REPORT_DATE = pd.Timestamp("2014-12-31")
ASSUMPTION_CUTOFF = pd.Timestamp("2011-12-31")       # timing and LGD are estimated from loans issued up to here
PORTFOLIO_START = pd.Timestamp("2012-01-01")          # the book: loans issued in the 36 months before the date
SEASONED_UNTIL = pd.Timestamp("2013-12-31")           # loans used for the actual-to-expected scaling
SHIFT = 3                                             # default month = last payment month + 3 (90 days past due)
WRITE_OFF_AFTER = 6                                   # months in default before a loan is written off the book
OUT = "data/processed"


def line(title):
    print(f"\n{'=' * 100}\n{title}")


def money(x):
    return f"{x / 1e6:,.2f}m"


loans = load_loans()
pds = pd.read_parquet(f"{OUT}/pd_predictions.parquet").set_index("id")[["pd_A", "pd_B"]]
loans = loans.join(pds, on="id")
loans["mob"] = months_between(loans["issue_d"], loans["last_pymnt_d"])           # months on book at the last payment
loans = loans[loans["mob"].notna() & loans["pd_A"].notna()].copy()
loans["mob"] = loans["mob"].astype(int)
is_default = loans["default"] == 1
loans["ead_actual"] = (loans["funded_amnt"] - loans["total_rec_prncp"]).clip(lower=0)
loans["net_recovery"] = np.minimum((loans["recoveries"] - loans["collection_recovery_fee"]).clip(lower=0), loans["ead_actual"])

# ---- Assumptions from matured loans only ----------------------------------------------------------
old = loans[loans["issue_d"] <= ASSUMPTION_CUTOFF]
old_def = old["default"] == 1
F, G = timing_curves(old.loc[old_def, "mob"] + SHIFT, old.loc[~old_def, "mob"], max_month=40)
LGD = 1 - old.loc[old_def, "net_recovery"].sum() / old.loc[old_def, "ead_actual"].sum()
line("Assumptions (estimated only from loans issued up to 2011, which had matured by the reporting date)")
print(f"  loans used: {len(old):,} ({int(old_def.sum()):,} defaults)    LGD (EAD-weighted): {LGD:.1%}")
print(f"  share of defaults within 12 / 24 / 36 months of origination: {F[12]:.1%} / {F[24]:.1%} / {F[36]:.1%}")
print(f"  share of fully paid loans ended by month 12 / 24 / 33: {G[12]:.1%} / {G[24]:.1%} / {G[33]:.1%}")

# Riskier loans tend to default sooner, so the timing is also estimated within bands of the scorecard-B PD.
N_BANDS = 5
band_edges = np.quantile(old["pd_B"], np.linspace(0, 1, N_BANDS + 1)[1:-1])


def band_of(pd_values):
    return np.searchsorted(band_edges, np.asarray(pd_values, dtype=float), side="right")


old_band = band_of(old["pd_B"])
band_curves = {}
for b in range(N_BANDS):
    in_band = old_band == b
    band_curves[b] = timing_curves(old.loc[in_band & old_def.to_numpy(), "mob"] + SHIFT,
                                   old.loc[in_band & ~old_def.to_numpy(), "mob"], max_month=40)
print("  share of defaults within 12 months, by PD band (lowest to highest risk): "
      + "  ".join(f"{band_curves[b][0][12]:.1%}" for b in range(N_BANDS)))

# ---- The book at the reporting date ---------------------------------------------------------------
book = loans[(loans["issue_d"] >= PORTFOLIO_START) & (loans["issue_d"] <= REPORT_DATE)].copy()
book["m"] = months_between(book["issue_d"], pd.Series(REPORT_DATE, index=book.index)).astype(int)
book["d"] = book["mob"] + SHIFT                                                   # default month (defaulters)
dflt = book["default"] == 1
paid_off = (~dflt) & (book["mob"] <= book["m"])
defaulted_by_now = dflt & (book["d"] <= book["m"])
stage3 = defaulted_by_now & ((book["m"] - book["d"]) < WRITE_OFF_AFTER)
written_off = defaulted_by_now & ~stage3
perf = ~paid_off & ~defaulted_by_now
book["perf_balance"] = scheduled_balance(book["funded_amnt"], book["int_rate"], TERM, book["m"])
line(f"The book at {REPORT_DATE.date()}: loans issued {PORTFOLIO_START.date()} to {REPORT_DATE.date()}")
print(f"  issued: {len(book):,}   paid off already: {int(paid_off.sum()):,}   written off (in default 6+ months): {int(written_off.sum()):,}")
print(f"  Stage 3 (90+ days past due, still on the books): {int(stage3.sum()):,} loans")
print(f"  performing (Stage 1; Stage 2 cannot be identified in this data): {int(perf.sum()):,} loans, "
      f"balance {money(book.loc[perf, 'perf_balance'].sum())}")

# ---- Scaling PDs to recent experience: actual / expected defaults on seasoned loans ---------------
seasoned = book[(book["issue_d"] <= SEASONED_UNTIL)]
actual_to_date = int(((seasoned["default"] == 1) & (seasoned["d"] <= seasoned["m"])).sum())
ratios = {}
line("Calibration to recent experience: defaults observed by the reporting date vs expected (loans issued 2012-2013)")
print(f"  {'scorecard':<12}{'expected defaults':>19}{'actual defaults':>17}{'actual / expected':>19}")
for tag in ("A", "B"):
    expected_to_date = float((seasoned[f"pd_{tag}"] * F[np.minimum(seasoned["m"], 40)]).sum())
    ratios[tag] = actual_to_date / expected_to_date
    print(f"  {tag:<12}{expected_to_date:>19,.0f}{actual_to_date:>17,}{ratios[tag]:>19.3f}")
variants = {f"{t} raw PD": book[f"pd_{t}"] for t in ("A", "B")}
variants.update({f"{t} x A/E": (book[f"pd_{t}"] * ratios[t]).clip(upper=0.99) for t in ("A", "B")})

# ---- ECL on the performing book, and the losses that actually followed ---------------------------
pb = book[perf]
t_to_default = (pb["d"] - pb["m"])                                               # months until the default (defaulters)
later_default = pb["default"] == 1
discount = (1 + pb["int_rate"] / 1200.0) ** (-t_to_default.clip(lower=0))
realised_loss = np.where(later_default, (pb["ead_actual"] - pb["net_recovery"]) * discount, 0.0)
realised_12 = float(realised_loss[(later_default & (t_to_default <= 12)).to_numpy()].sum())
realised_life = float(realised_loss.sum())

line("Expected credit loss on the performing book vs the losses that really followed (present values)")
print(f"  {'PD used':<20}{'12m ECL':>11}{'realised 12m':>14}{'ECL/realised':>14}{'lifetime ECL':>15}{'realised life':>15}{'ECL/realised':>14}")
def ecl_banded(pd_values, horizon):
    """ECL with timing curves estimated within each PD band."""
    out = np.zeros(len(pb))
    bands = band_of(pd_values)
    for b, (Fb, Gb) in band_curves.items():
        idx = bands == b
        out[idx] = expected_loss(pd_values[idx], pb["m"].to_numpy()[idx], pb["funded_amnt"].to_numpy()[idx],
                                 pb["int_rate"].to_numpy()[idx], LGD, Fb, Gb, SHIFT, horizon, TERM)
    return out


rows, ecl_cache = [], {}
for name, pd_series in variants.items():
    p = pd_series.loc[pb.index].to_numpy()
    e12 = expected_loss(p, pb["m"], pb["funded_amnt"], pb["int_rate"], LGD, F, G, SHIFT, 12, TERM)
    elife = expected_loss(p, pb["m"], pb["funded_amnt"], pb["int_rate"], LGD, F, G, SHIFT, 40, TERM)
    ecl_cache[name] = (e12, elife)
    rows.append({"pd": name, "ecl_12m": e12.sum(), "realised_12m": realised_12, "ecl_lifetime": elife.sum(), "realised_lifetime": realised_life})
    print(f"  {name:<20}{money(e12.sum()):>11}{money(realised_12):>14}{e12.sum() / realised_12:>14.2f}"
          f"{money(elife.sum()):>15}{money(realised_life):>15}{elife.sum() / realised_life:>14.2f}")
p_raw_b = variants["B raw PD"].loc[pb.index].to_numpy()
name = "B raw, band timing"
e12, elife = ecl_banded(p_raw_b, 12), ecl_banded(p_raw_b, 40)
ecl_cache[name] = (e12, elife)
rows.append({"pd": name, "ecl_12m": e12.sum(), "realised_12m": realised_12, "ecl_lifetime": elife.sum(), "realised_lifetime": realised_life})
print(f"  {name:<20}{money(e12.sum()):>11}{money(realised_12):>14}{e12.sum() / realised_12:>14.2f}"
      f"{money(elife.sum()):>15}{money(realised_life):>15}{elife.sum() / realised_life:>14.2f}")
pd.DataFrame(rows).to_csv(f"{OUT}/ecl_results.csv", index=False)
bal = book.loc[perf, "perf_balance"].sum()
e12_b = ecl_cache["B raw PD"][0].sum()
elife_b = ecl_cache["B raw PD"][1].sum()
print(f"\n  coverage of the performing balance ({money(bal)}), scorecard B raw PD: 12-month ECL {e12_b / bal:.2%}, "
      f"lifetime ECL {elife_b / bal:.2%}  (lifetime is {elife_b / e12_b:.1f}x the 12-month figure: the 'cliff' at Stage 1 -> 2)")

# ---- By risk band ---------------------------------------------------------------------------------
line("12-month ECL vs realised loss by risk band (scorecard B raw PD): one timing curve for all loans vs timing by band")
pb_pd = variants["B raw PD"].loc[pb.index]
band = pd.qcut(pb_pd, 5, labels=False)
realised_series = pd.Series(realised_loss, index=pb.index)
in_12 = (later_default & (t_to_default <= 12))
table = pd.DataFrame({"band": band, "common": ecl_cache["B raw PD"][0], "banded": ecl_cache["B raw, band timing"][0],
                      "real": realised_series.where(in_12, 0.0), "pd": pb_pd, "bal": pb["perf_balance"]}
                     ).groupby("band").agg(loans=("common", "size"), pd=("pd", "mean"), common=("common", "sum"),
                                           banded=("banded", "sum"), real=("real", "sum"), bal=("bal", "sum"))
print(f"  {'band':<6}{'loans':>9}{'avg lifetime PD':>17}{'realised':>11}{'one curve':>11}{'ratio':>8}{'by band':>10}{'ratio':>8}")
for i, r in table.iterrows():
    print(f"  {i + 1:<6}{int(r['loans']):>9,}{r['pd']:>17.1%}{money(r['real']):>11}{money(r['common']):>11}{r['common'] / r['real']:>8.2f}"
          f"{money(r['banded']):>10}{r['banded'] / r['real']:>8.2f}")

# ---- By vintage -----------------------------------------------------------------------------------
line("Lifetime ECL vs realised loss by issue year (scorecard B raw PD, timing by band): is one vintage driving the gap?")
by_year = pd.DataFrame({"year": pb["issue_d"].dt.year.to_numpy(), "ecl": ecl_cache["B raw, band timing"][1],
                        "real": realised_loss}).groupby("year").agg(loans=("ecl", "size"), ecl=("ecl", "sum"), real=("real", "sum"))
print(f"  {'issue year':<12}{'loans':>9}{'lifetime ECL':>14}{'realised':>11}{'ECL/realised':>14}")
for year, r in by_year.iterrows():
    print(f"  {int(year):<12}{int(r['loans']):>9,}{money(r['ecl']):>14}{money(r['real']):>11}{r['ecl'] / r['real']:>14.2f}")

# ---- Stage 3 and LGD ------------------------------------------------------------------------------
line("Stage 3 and the LGD assumption")
s3 = book[stage3]
print(f"  Stage 3: {len(s3):,} loans, exposure {money(s3['ead_actual'].sum())}, ECL at LGD {LGD:.1%} = {money(LGD * s3['ead_actual'].sum())}, "
      f"loss that was actually realised {money((s3['ead_actual'] - s3['net_recovery']).sum())}")
later = pb[later_default]
print(f"  LGD assumed {LGD:.1%}  |  realised on the performing loans that defaulted later: "
      f"{1 - later['net_recovery'].sum() / later['ead_actual'].sum():.1%}")
print(f"\nSaved {OUT}/ecl_results.csv")