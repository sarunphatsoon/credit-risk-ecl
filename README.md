# Retail credit risk: scorecard, IFRS 9 ECL and capital on Lending Club data

![tests](https://github.com/sarunphatsoon/credit-risk-ecl/actions/workflows/tests.yml/badge.svg)

An end-to-end credit risk project on 458,786 Lending Club 36-month loans (2007 to 2015): a Weight-of-Evidence
scorecard, an independent validation with a gradient-boosting challenger, an IFRS 9 expected credit loss (ECL)
calculation backtested against the losses that actually followed, and Basel retail capital cross-checked with a
Monte Carlo run on a C++ engine (my [risk-toolkit](https://github.com/sarunphatsoon/risk-toolkit)).

The emphasis is on checking the models, not only building them. Every stage has a backtest, an out-of-time test or
an independent cross-check, and the findings, including the ones that went against my first approach, are written
up in [docs/validation_report.md](docs/validation_report.md).

> **Bottom line:** the scorecard ranks risk reliably out of time (AUC 0.646, stable across six quarters) and the
> ECL landed within about 1% of the following year's loss, but the PDs lag a rising default trend, the ECL's accuracy
> comes partly from errors that offset each other, and Stage 2 and macro scenarios are not covered.

## Key results

| Stage | Result |
|---|---|
| Sample | 458,786 loans of 36-month term, issued June 2007 to June 2015 with a final outcome; 13.68% defaulted. Split by time: train up to 2013 (175,426 loans), validation 2014 (162,570), test January to June 2015 (120,790). |
| Scorecard | Weight-of-Evidence logistic scorecard on 8 borrower and loan features: test AUC 0.646 (Gini 0.293, KS 0.210). Adding Lending Club's own sub-grade (scorecard B): AUC 0.674 (Gini 0.348). |
| Challenger | Gradient boosting reaches AUC 0.658 on the same features and 0.679 with the sub-grade, a gain of 0.005 to 0.012 out of time, with a train to out-of-time gap of 0.055 AUC. The scorecard is kept. |
| Stability | AUC by issue quarter stays between 0.641 and 0.653 (scorecard A). Score PSI against training is 0.009 (2014) and 0.005 (2015). |
| Calibration | The model predicts 12.91% defaults on early 2015 loans against 15.12% observed. Recalibrating on 2014 closes about a quarter of that gap. |
| ECL backtest | At 31 December 2014 (2.32bn performing balance, 249,815 loans): 12-month ECL 91.5m against 90.5m lost over the next 12 months (ratio 1.01); lifetime ECL 134.4m against 141.8m realised (ratio 0.95). |
| Capital | Basel IRB capital 250.9m (10.8% of the balance); Monte Carlo economic capital 251.3m (ratio 1.002). Capital rises from 6.7% to 18.7% of the balance when all correlations are scaled from half to double. |

## What the validation found

1. **Calibration drifts, and it is a level shift.** Defaults within the same score kept rising from 12.9% to 15.4%
   by issue quarter while the score distribution did not move (PSI 0.005 to 0.009), so something unobserved
   changed. A recalibration fitted on the previous year does not keep up with a trend.
2. **The flexible model adds little.** Gradient boosting overfits (train AUC 0.713 against 0.658 out of time) and
   gains at most 0.012 AUC, so the transparent scorecard is the better choice.
3. **Scaling PDs to recent experience made the ECL worse.** The actual-to-expected ratio mixes the level of PD with
   the timing of defaults, so it was abandoned in favour of the raw PDs.
4. **A single default-timing curve hides a tilt across risk bands** (safest band over-provisioned by 26%, riskiest
   under-provisioned by 5%) that the portfolio total conceals. Timing curves estimated per risk band cut the spread between the safest and riskiest bands by about a third (0.31 to 0.20).
5. **The LGD estimated from mature loans was too high** (92.9% assumed against 88.3% realised on later defaults).
   That overstatement partly offsets an under-prediction of PD and timing, so a 12-month ratio near 1 is partly two
   errors cancelling.
6. **The lifetime ECL shortfall is largest for the oldest vintages**, not the newest as I first expected (lifetime ECL
   over realised loss: 0.81 for 2012 loans, 0.92 for 2013, 0.96 for 2014). The timing curve has gone stale: the share of
   defaults within 12 months fell from 27.9% in the 2007 to 2011 loans it was built on to 21.8% for 2014, and loans
   prepay faster (fully paid loans ending early: 51.8% in 2011, 60.9% in 2014), so the ECL puts too little default
   risk into the remaining life of seasoned loans.
7. **Two independent capital calculations agree** (closed-form Basel against Monte Carlo, ratio 1.002), and the
   Python formula matches the C++ library's function to 2.4e-16. Capital is dominated by the correlation assumption.

## How it works

| Script | What it does |
|---|---|
| `00_inspect_raw.py`, `01_prepare_data.py` | Reads the raw file, builds the sample (36-month loans with a final outcome; the later vintages are excluded because their outcomes are not complete yet) and checks the funnel. |
| `02_screen_features.py` | Information Value, stability (PSI) and a leakage check; fields only known after origination are excluded by an explicit timing rule. |
| `03_scorecard.py` | Monotonic Weight-of-Evidence binning, logistic regression, points scaled to 600 at 50:1 odds with 20 points to double the odds. Scorecard A uses independent features; B adds Lending Club's sub-grade. |
| `04_validate.py` | Gradient-boosting challenger, AUC by quarter, calibration, recalibration fitted on 2014 and judged on 2015, score stability. |
| `05_loss_diagnostics.py` | What the finished loans say about LGD, exposure, default timing and prepayment (the loss columns are checked, not assumed). |
| `06_ecl.py` | IFRS 9 ECL at 31 December 2014 with competing-risk default timing and prepayment, estimated only from loans that had matured by then, then backtested against what happened. |
| `07_capital.py` | 12-month PDs, Basel IRB retail capital loan by loan, and Monte Carlo economic capital on 249,815 loans with each loan's own correlation. |
| `08_timing_by_vintage.py` | Compares default and prepayment timing across issue years, a check on the timing curve the ECL relies on. |

Shared logic lives in tested modules: `common.py`, `scorecard_lib.py`, `validation_lib.py`, `ecl_lib.py` and
`basel_lib.py`.

## Reproduce

The data is not in the repository. Download the Lending Club accepted-loans file
(`accepted_2007_to_2018Q4.csv.gz`) from Kaggle and place it in `data/raw/`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install git+https://github.com/sarunphatsoon/risk-toolkit.git   # compiles C++; needed for stage 5 only

python scripts/00_inspect_raw.py
python scripts/01_prepare_data.py
python scripts/02_screen_features.py
python scripts/03_scorecard.py
python scripts/04_validate.py
python scripts/05_loss_diagnostics.py
python scripts/06_ecl.py
python scripts/07_capital.py          # about 2 to 3 minutes on 10 cores; try "100000 10000 200000" for a quicker run
python scripts/08_timing_by_vintage.py
```

## Tests

```bash
python -m pytest -q        # 46 unit tests, no data needed
```

The tests cover the binning and scoring maths (including hand-worked examples), calibration and recalibration,
loan amortisation, the competing-risk ECL (checked against hand calculations) and the Basel formulas (checked
against independently computed values). They run on every push through GitHub Actions.

## Limitations

- **Stage 2 is not modelled.** The data has no monthly delinquency history, so the 30-days-past-due backstop and PD
  deterioration tests cannot be applied. Loans 90 or more days past due are Stage 3; the rest of the performing book is
  treated as Stage 1, with lifetime ECL shown as an upper bound.
- **No forward-looking macroeconomic scenarios.** IFRS 9 requires them; here the ECL uses a recent-experience view only.
- **Basel capital uses Basel's own formulas and correlations**, an average (not downturn) LGD, no maturity
  adjustment and the current balance as the exposure. With 250,000 small loans the Monte Carlo largely confirms
  the closed form; the sweep over correlations is where it adds information.
- **One portfolio, one reporting date**, and loans that were delinquent and later cured are invisible in this data.

## Data

Lending Club loan data from Kaggle. Not redistributed here; follow the dataset's own terms of use.

Author: Sarunphat Soontornwipat
