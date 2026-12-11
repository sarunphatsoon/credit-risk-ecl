"""Stage 5: capital for the performing book at the reporting date.

Usage:  python scripts/07_capital.py [n_scenarios] [sweep_loans] [sweep_scenarios]
        defaults: 200000 scenarios for the main run; a 20000-loan sample and 400000 scenarios for the sweep

Needs the toolkit installed (pip install the credit_mc project) and the outputs of 03_scorecard.py.

1. Expected loss over 12 months, compared with the ECL and the loss that actually followed
2. Basel IRB retail capital, loan by loan (correlation falls from 16% to 3% as PD rises)
3. Monte Carlo economic capital on the C++ engine, each loan with its own correlation
4. The loss waterfall, and a sweep of how capital depends on the correlation assumption
Output: data/processed/capital_results.csv
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import creditmc_core as cc  # noqa: E402

from basel_lib import capital_requirement, conditional_default_probability, retail_correlation  # noqa: E402
from common import load_loans  # noqa: E402
from ecl_lib import (default_probability_within, expected_loss, months_between, scheduled_balance,  # noqa: E402
                     timing_curves)

N_SCENARIOS = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000
SWEEP_LOANS = int(sys.argv[2]) if len(sys.argv) > 2 else 20_000
SWEEP_SCENARIOS = int(sys.argv[3]) if len(sys.argv) > 3 else 400_000
CONFIDENCE = 0.999
TERM = 36
REPORT_DATE = pd.Timestamp("2014-12-31")
ASSUMPTION_CUTOFF = pd.Timestamp("2011-12-31")
PORTFOLIO_START = pd.Timestamp("2012-01-01")
SHIFT = 3
N_BANDS = 5
OUT = "data/processed"


def line(title):
    print(f"\n{'=' * 100}\n{title}")


def money(x):
    return f"{x / 1e6:,.2f}m"


# ---- The book and the assumptions: same definitions as the ECL stage ------------------------------
loans = load_loans()
pds = pd.read_parquet(f"{OUT}/pd_predictions.parquet").set_index("id")[["pd_B"]]
loans = loans.join(pds, on="id")
loans["mob"] = months_between(loans["issue_d"], loans["last_pymnt_d"])
loans = loans[loans["mob"].notna() & loans["pd_B"].notna()].copy()
loans["mob"] = loans["mob"].astype(int)
loans["ead_actual"] = (loans["funded_amnt"] - loans["total_rec_prncp"]).clip(lower=0)
loans["net_recovery"] = np.minimum((loans["recoveries"] - loans["collection_recovery_fee"]).clip(lower=0), loans["ead_actual"])

old = loans[loans["issue_d"] <= ASSUMPTION_CUTOFF]
old_def = (old["default"] == 1).to_numpy()
LGD = 1 - old.loc[old_def, "net_recovery"].sum() / old.loc[old_def, "ead_actual"].sum()
band_edges = np.quantile(old["pd_B"], np.linspace(0, 1, N_BANDS + 1)[1:-1])


def band_of(values):
    return np.searchsorted(band_edges, np.asarray(values, dtype=float), side="right")


old_band = band_of(old["pd_B"])
band_curves = {b: timing_curves(old.loc[(old_band == b) & old_def, "mob"] + SHIFT, old.loc[(old_band == b) & ~old_def, "mob"], max_month=40)
               for b in range(N_BANDS)}

book = loans[(loans["issue_d"] >= PORTFOLIO_START) & (loans["issue_d"] <= REPORT_DATE)].copy()
book["m"] = months_between(book["issue_d"], pd.Series(REPORT_DATE, index=book.index)).astype(int)
book["d"] = book["mob"] + SHIFT
dflt = book["default"] == 1
perf = ~((~dflt) & (book["mob"] <= book["m"])) & ~(dflt & (book["d"] <= book["m"]))
pb = book[perf].copy()
pb["ead"] = scheduled_balance(pb["funded_amnt"], pb["int_rate"], TERM, pb["m"])
balance = float(pb["ead"].sum())

# 12-month PD and 12-month ECL, each loan with the timing curve of its risk band
bands = band_of(pb["pd_B"])
pd12 = np.zeros(len(pb))
ecl12 = np.zeros(len(pb))
for b, (Fb, Gb) in band_curves.items():
    idx = bands == b
    pd12[idx] = default_probability_within(pb["pd_B"].to_numpy()[idx], pb["m"].to_numpy()[idx], Fb, Gb, 12)
    ecl12[idx] = expected_loss(pb["pd_B"].to_numpy()[idx], pb["m"].to_numpy()[idx], pb["funded_amnt"].to_numpy()[idx],
                               pb["int_rate"].to_numpy()[idx], LGD, Fb, Gb, SHIFT, 12, TERM)
PD_FLOOR = 0.0003                                          # Basel floor for retail PDs (0.03%), used for all capital figures
n_floored = int((pd12 < PD_FLOOR).sum())
pd12 = np.clip(pd12, PD_FLOOR, 0.999)
ead = pb["ead"].to_numpy()

# the loss that actually followed over the next 12 months (present value), for context
t_to_default = pb["d"] - pb["m"]
later_default = pb["default"] == 1
realised = np.where(later_default, (pb["ead_actual"] - pb["net_recovery"]) * (1 + pb["int_rate"] / 1200.0) ** (-t_to_default.clip(lower=0)), 0.0)
realised_12 = float(realised[(later_default & (t_to_default <= 12)).to_numpy()].sum())

line(f"The book at {REPORT_DATE.date()}")
print(f"  performing loans: {len(pb):,}   outstanding balance (EAD): {money(balance)}   LGD assumed: {LGD:.1%}")
print(f"  average 12-month PD {np.average(pd12, weights=ead):.2%} (exposure-weighted)   lifetime PD {np.average(pb['pd_B'], weights=ead):.2%}")
print(f"  loans whose 12-month PD was raised to the 0.03% Basel floor: {n_floored:,} ({n_floored / len(pb):.1%})")

# ---- 1. Expected loss -----------------------------------------------------------------------------
line("1. Expected loss over the next 12 months")
el = float((pd12 * LGD * ead).sum())
print(f"  PD x LGD x balance (the Basel view, no amortisation or discounting): {money(el)}  = {el / balance:.2%} of balance")
print(f"  12-month ECL (amortising balance, discounted, timing by risk band):  {money(ecl12.sum())}  = {ecl12.sum() / balance:.2%}")
print(f"  loss that actually followed (present value):                          {money(realised_12)}  = {realised_12 / balance:.2%}")

# ---- 2. Basel IRB ---------------------------------------------------------------------------------
line("2. Basel IRB retail capital (99.9%, loan by loan)")
rho = retail_correlation(pd12)
k = capital_requirement(pd12, LGD, CONFIDENCE, PD_FLOOR)
capital_irb = float((k * ead).sum())
rwa = capital_irb * 12.5
check = np.abs(np.array([cc.irb_asymptotic_loss(p, LGD, r, CONFIDENCE) - LGD * p for p, r in zip(pd12[:2000], rho[:2000])]) - k[:2000]).max()
print(f"  average correlation {np.average(rho, weights=ead):.1%}  (range {rho.min():.1%} to {rho.max():.1%})")
print(f"  capital requirement (unexpected loss only): {money(capital_irb)} = {capital_irb / balance:.2%} of balance;   RWA {money(rwa)}")
print(f"  cross-check, Python formula vs the C++ library's IRB function on 2,000 loans: largest difference {check:.1e}")

# ---- 3. Monte Carlo -------------------------------------------------------------------------------
line(f"3. Monte Carlo economic capital: {len(pb):,} loans x {N_SCENARIOS:,} scenarios, each loan with its own correlation")
start = time.perf_counter()
losses = cc.simulate(pd12, ead, np.full(len(pb), LGD), rho, N_SCENARIOS, seed=1)
elapsed = time.perf_counter() - start
mean_loss = float(losses.mean())
var99, var999 = (float(np.quantile(losses, q)) for q in (0.99, CONFIDENCE))
blocks = np.array_split(losses, 10)
se = float(np.std([np.quantile(b, CONFIDENCE) for b in blocks], ddof=1) / np.sqrt(10))       # rough standard error
capital_mc = var999 - mean_loss
print(f"  simulated in {elapsed:.0f}s   mean loss {money(mean_loss)} (expected loss above: {money(el)})")
print(f"  99% loss {money(var99)}   99.9% loss {money(var999)} (+/- about {money(se)} from simulation noise)")
print(f"  economic capital = 99.9% loss - mean = {money(capital_mc)} = {capital_mc / balance:.2%} of balance")
print(f"  Basel closed form {money(capital_irb)}  vs  Monte Carlo {money(capital_mc)}:  ratio {capital_mc / capital_irb:.3f}")
print("  With this many small loans the two should agree closely (the Monte Carlo adds only the small idiosyncratic noise).")

# ---- 4. Waterfall ---------------------------------------------------------------------------------
line("4. The loss waterfall over 12 months (millions, and as % of the performing balance)")
rows = [("Expected loss (PD x LGD x balance)", el), ("12-month ECL: the provision", float(ecl12.sum())),
        ("Capital for unexpected loss, Basel IRB 99.9%", capital_irb), ("Economic capital, Monte Carlo 99.9%", capital_mc),
        ("Total loss in a 99.9% year (Monte Carlo)", var999), ("Loss that actually followed (present value)", realised_12)]
for name, value in rows:
    print(f"  {name:<48}{money(value):>12}{value / balance:>10.2%}")
print(f"  the provision plus the capital covers {(ecl12.sum() + capital_mc) / balance:.2%} of the balance")

# ---- 5. Correlation sweep -------------------------------------------------------------------------
line(f"5. How the capital depends on the correlation assumption ({SWEEP_LOANS:,}-loan sample scaled to the book, "
     f"{SWEEP_SCENARIOS:,} scenarios)")
rng = np.random.default_rng(0)
pick = rng.choice(len(pb), size=min(SWEEP_LOANS, len(pb)), replace=False)
scale_up = len(pb) / len(pick)
s_pd, s_ead, s_rho = pd12[pick], ead[pick] * scale_up, rho[pick]
s_lgd = np.full(len(pick), LGD)
settings = [(f"Basel correlation x {f:g}", np.minimum(s_rho * f, 0.95)) for f in (0.5, 1.0, 1.5, 2.0)]
settings += [(f"same correlation {r:.0%} for every loan", np.full(len(pick), r)) for r in (0.04, 0.08, 0.12, 0.16)]
print(f"  {'correlation assumption':<36}{'avg corr':>9}{'Basel formula':>15}{'Monte Carlo':>14}{'MC / formula':>14}{'capital % of balance':>22}")
sweep_rows, base_cap = [], None
for name, r in settings:
    formula = float((s_ead * s_lgd * (conditional_default_probability(s_pd, r, CONFIDENCE) - s_pd)).sum())
    sim = cc.simulate(s_pd, s_ead, s_lgd, r, SWEEP_SCENARIOS, seed=3)
    mc_capital = float(np.quantile(sim, CONFIDENCE) - sim.mean())
    base_cap = mc_capital if name == "Basel correlation x 1" else base_cap
    sweep_rows.append((name, float(r.mean()), formula, mc_capital))
    print(f"  {name:<36}{r.mean():>9.1%}{money(formula):>15}{money(mc_capital):>14}{mc_capital / formula:>14.2f}{mc_capital / balance:>22.2%}")

pd.DataFrame(rows, columns=["item", "amount"]).assign(share_of_balance=lambda t: t["amount"] / balance).to_csv(f"{OUT}/capital_results.csv", index=False)
print(f"\nSaved {OUT}/capital_results.csv")