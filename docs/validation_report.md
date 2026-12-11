# Model validation report: retail PD scorecard, IFRS 9 ECL and capital

Scope: the PD scorecards, the IFRS 9 expected credit loss (ECL) calculation and the capital calculation built in this
repository on Lending Club 36-month loans. This is a self-review written to the standard of an independent
validation: each finding states the evidence and a recommendation. Severity ratings are my own assessment for the
intended use (provisioning and capital for a retail unsecured book). It is a portfolio project, not a regulatory
validation.

## 1. Summary opinion

The scorecards rank risk well enough to be useful and remain stable out of time. The ECL, set with only
information available at the reporting date, came within about 1% of the 12-month loss that followed and within 5% over
the lifetime of the loans, but part of that accuracy comes from several errors offsetting each other (an LGD that is too high against default timing and PDs that are too low for seasoned loans). The model is **fit for
its purpose only with the conditions below**: periodic recalibration with a forward-looking overlay, a refreshed LGD,
and delinquency data to model Stage 2.

## 2. Data and sample

| Item | Value |
|---|---|
| Source | Lending Club accepted loans, 2,260,701 rows |
| Sample | 36-month loans issued June 2007 to June 2015 with a final outcome: 458,786 loans, default rate 13.68% |
| Why 2015 is the cut-off | Later vintages are right-censored: an earlier trial run that included 2016 and 2017 showed about 20% defaults for those years, because loans still open (mostly performing) were excluded and the defaults were over-represented |
| Split (by time) | Train up to 2013: 175,426 loans, 12.63% default. Validation 2014: 162,570, 13.73%. Test January to June 2015: 120,790, 15.12% |
| Leakage control | Post-origination fields (for example recoveries, last payment amount) are excluded by an explicit timing rule; their Information Values (up to 14.4) show why an IV screen alone is not enough |

## 3. Models

- **Scorecard A:** Weight-of-Evidence logistic regression on 8 independent borrower and loan features (FICO,
  income, payment-to-income, inquiries, revolving utilisation, DTI, purpose, home ownership). `loan_to_income` was
  dropped automatically (0.97 correlated with `payment_to_income`).
- **Scorecard B:** A plus Lending Club's sub-grade. Their grade is itself a vendor model.
- **Challenger:** gradient boosting on the raw features.
- **ECL:** competing-risk model of default and prepayment timing; loss given default and timing estimated from loans
  issued up to 2011 (matured by the reporting date of 31 December 2014); the book is the 249,815 performing loans
  issued 2012 to 2014 (2.32bn).
- **Capital:** Basel IRB for "other retail" exposures and a Monte Carlo on a C++ engine, with each loan's own
  asset correlation.

## 4. Findings

| # | Finding | Evidence | Severity | Recommendation |
|---|---|---|---|---|
| 1 | PDs under-predict defaults on recent loans | Predicted 12.91% against 15.12% observed on early 2015 loans (ratio 1.17); the Platt slope is 0.97, so it is a level shift; recalibrating on 2014 moves the prediction only to 13.49% | High | Recalibrate on a rolling basis and add a forward-looking overlay; monitor actual-to-expected by quarter |
| 2 | Unexplained deterioration at constant observable quality | Actual default rate by issue quarter rose from 12.9% to 15.4% while the score PSI stayed at 0.005 to 0.009 | Medium | Investigate unobserved drivers (underwriting changes, macro); test macro variables |
| 3 | LGD from mature loans is too high | 92.9% assumed against 88.3% realised on later defaults; Stage 3 ECL 37.4m against 35.7m lost | Medium | Refresh LGD with recent recoveries; the overstatement currently offsets PD and timing under-prediction, so fix both together |
| 4 | A single timing curve mis-allocates ECL across risk bands | Safest band ECL 1.26 times realised, riskiest 0.95; band-specific curves reduce the spread from 0.31 to 0.20, but the safest band is still 1.16 | Low to medium | Keep band-specific timing; review the PDs of the safest loans |
| 5 | Actual-to-expected scaling confuses level with timing | Ratio 0.95 to 0.96 on 2012 to 2013 loans; scaling PDs down lowered the lifetime ratio from 0.95 to 0.91 | Low | Use raw PDs; apply scaling only when timing is well matched |
| 6 | Stage 2 cannot be modelled | No monthly delinquency history in the data | High (limitation) | Obtain delinquency data; until then report lifetime ECL as an upper bound |
| 7 | Gradient boosting overfits and adds little | AUC 0.713 in training against 0.658 out of time; gain over the scorecard 0.012 (0.005 with the sub-grade) | Informational | Retain the scorecard |
| 8 | Scorecard B depends on a vendor grade | Lifts AUC by 0.011 in training and 0.028 in early 2015; its weight on FICO falls from -0.80 to -0.26 | Medium (governance) | Keep A as the independent benchmark; document the dependency |
| 9 | Capital is dominated by the correlation assumption | Scaling Basel correlations from half to double: capital 6.7% to 18.7% of the balance; a flat 8% correlation gives 14.4% against 10.9% | Informational | Use per-loan correlations and report the sensitivity |
| 10 | The Basel expected loss overstates loss | 112.3m on a static balance against 91.5m ECL and 90.5m realised | Informational | Reconcile EL to the provision; note the shortfall deduction |
| 11 | The default timing and prepayment curves have gone stale, so the lifetime ECL is too low for seasoned loans | Lifetime ECL divided by realised loss by issue year: 2012 0.81, 2013 0.92, 2014 0.96 (2014 is 78% of the lifetime ECL and sets the overall 0.95; its 0.96 matches the 4% under-prediction of 2014 defaults). Timing by vintage (section 5.6): the share of defaults within 12 months fell from 27.9% in the 2007 to 2011 loans the curve was built on to 21.8% for 2014, and the share of fully paid loans ending 3 or more months early rose from 51.8% (2011) to 60.9% (2014). Survivors of a faster-prepaying vintage are riskier than the curve says, and the error grows with the age of the loan. The same curve overstates first-year defaults for young loans | Medium | Re-estimate timing and prepayment on a rolling basis, using recent vintages that are only partly observed (survival analysis with censoring), and report the ECL's sensitivity to the curve |

## 5. Detailed results

### 5.1 Discrimination and stability

| Model | Train AUC | 2014 AUC | 2015 AUC | 2015 Gini |
|---|---|---|---|---|
| Scorecard A (independent) | 0.657 | 0.648 | 0.646 | 0.293 |
| Scorecard B (with sub-grade) | 0.668 | 0.670 | 0.674 | 0.348 |
| Gradient boosting, independent features | 0.713 | 0.660 | 0.658 | 0.317 |
| Gradient boosting, all features | 0.708 | 0.676 | 0.679 | 0.357 |

KS on the test sample is 0.210 (A) and 0.255 (B). AUC by issue quarter for A lies between 0.641 and 0.653 over six
quarters. Score PSI against training is 0.009 (2014) and 0.005 (2015). On the test score bands the observed default
rate falls monotonically as the score rises.

### 5.2 Calibration

| Scorecard | Sample | Predicted | Actual | Actual / predicted |
|---|---|---|---|---|
| A | Train | 12.62% | 12.63% | 1.00 |
| A | 2014 | 13.14% | 13.73% | 1.04 |
| A | 2015 | 12.91% | 15.12% | 1.17 |
| B | 2015 | 12.82% | 15.12% | 1.18 |

Recalibration fitted on 2014 (intercept shift +0.052 for A) lifts the 2015 prediction to 13.49%, and the Brier score
improves only from 0.12464 to 0.12440.

### 5.3 ECL backtest (31 December 2014, performing book 2,324.66m)

| PD used | 12m ECL | Realised 12m | Ratio | Lifetime ECL | Realised lifetime | Ratio |
|---|---|---|---|---|---|---|
| A, raw | 93.48m | 90.47m | 1.03 | 137.34m | 141.76m | 0.97 |
| B, raw | 91.88m | 90.47m | 1.02 | 134.84m | 141.76m | 0.95 |
| A, scaled to recent experience | 88.59m | 90.47m | 0.98 | 130.18m | 141.76m | 0.92 |
| B, scaled to recent experience | 88.12m | 90.47m | 0.97 | 129.34m | 141.76m | 0.91 |
| B, raw, timing by risk band | 91.46m | 90.47m | 1.01 | 134.40m | 141.76m | 0.95 |

Coverage of the performing balance: 12-month ECL 3.95%, lifetime ECL 5.80% (a 1.5 times cliff at the move from
Stage 1 to Stage 2 for this seasoned book).

By risk band (12-month ECL divided by realised loss, scorecard B):

| Band (safest to riskiest) | Average lifetime PD | One timing curve | Timing by band |
|---|---|---|---|
| 1 | 4.8% | 1.26 | 1.16 |
| 2 | 8.4% | 1.13 | 1.05 |
| 3 | 11.8% | 1.06 | 1.00 |
| 4 | 15.8% | 0.95 | 0.96 |
| 5 | 23.6% | 0.95 | 1.00 |

By issue year (lifetime ECL, scorecard B raw PD with timing by band):

| Issue year | Loans | Lifetime ECL | Realised | Ratio |
|---|---|---|---|---|
| 2012 | 22,530 | 2.24m | 2.76m | 0.81 |
| 2013 | 73,902 | 27.53m | 30.08m | 0.92 |
| 2014 | 153,383 | 104.63m | 108.91m | 0.96 |

I had expected the 2014 vintage to drive the lifetime shortfall. The table shows the opposite: it is the closest to 1,
and the gap grows with the age of the loans.

Stage 3: 4,768 loans, exposure 40.2m, ECL at the assumed LGD 37.4m, loss actually realised 35.7m.

### 5.4 Loss diagnostics behind the assumptions

- The loss columns reconcile exactly: total payments equal principal, interest, late fees and recoveries for 100% of
  charged-off loans, so recoveries are separate from principal received.
- LGD is high and flat across grades (88.1% to 89.7%) in the full sample: EAD-weighted 89.2%, median loan 91.4%,
  18.2% of defaults recover nothing. Exposure at default averages 57.8% of the funded amount.
- Defaults are spread over the loan's life: with default dated 90 days after the last payment, 22.7% occur within 12
  months and 66.8% within 24. From the pre-2012 loans used in the ECL the figures are 27.9% and 68.3%.
- Prepayment is heavy: 58.9% of fully paid loans end at least 3 months early.

### 5.5 Capital (31 December 2014)

| Item | Amount | Share of balance |
|---|---|---|
| Expected loss (PD x LGD x balance) | 112.28m | 4.83% |
| 12-month ECL (the provision) | 91.46m | 3.93% |
| Capital for unexpected loss, Basel IRB 99.9% | 250.86m | 10.79% |
| Economic capital, Monte Carlo 99.9% | 251.26m | 10.81% |
| Total loss in a 99.9% year (Monte Carlo) | 363.62m | 15.64% |
| Loss that actually followed (present value) | 90.47m | 3.89% |

Risk-weighted assets are 3,135.8m. The average asset correlation is 6.3% (range 3.0% to 14.9%). The Monte Carlo ran
249,815 loans through 200,000 scenarios in 81 seconds on 10 cores; its 99.9% loss carries a simulation noise of about
1.6m. Sensitivity to the correlation assumption:

| Assumption | Average correlation | Capital, % of balance |
|---|---|---|
| Basel correlation x 0.5 | 3.0% | 6.70% |
| Basel correlation x 1 | 6.0% | 10.89% |
| Basel correlation x 1.5 | 9.0% | 14.85% |
| Basel correlation x 2 | 12.1% | 18.68% |
| Same 4% for every loan | 4.0% | 8.83% |
| Same 8% for every loan | 8.0% | 14.40% |
| Same 12% for every loan | 12.0% | 19.60% |
| Same 16% for every loan | 16.0% | 24.68% |

### 5.6 Default timing and prepayment by issue year

| Issue year | Loans | Default rate | Defaults | Within 12 months | Within 24 months | Median default month | Paid early |
|---|---|---|---|---|---|---|---|
| 2007 | 603 | 26.20% | 158 | 19.6% | 74.1% | 18 | 36.2% |
| 2008 | 2,390 | 20.63% | 493 | 31.2% | 73.4% | 17 | 40.2% |
| 2009 | 5,265 | 13.43% | 707 | 32.4% | 71.6% | 18 | 49.9% |
| 2010 | 9,134 | 10.71% | 978 | 27.4% | 65.8% | 19 | 51.0% |
| 2011 | 14,077 | 10.48% | 1,475 | 25.8% | 66.0% | 19 | 51.8% |
| 2012 | 43,419 | 13.48% | 5,852 | 24.8% | 68.0% | 19 | 53.8% |
| 2013 | 100,342 | 12.26% | 12,298 | 22.7% | 66.8% | 20 | 59.1% |
| 2014 | 162,477 | 13.68% | 22,222 | 21.8% | 66.0% | 20 | 60.9% |
| 2015 | 120,717 | 15.07% | 18,196 | 22.5% | 68.5% | 19 | 60.3% |

Default is dated 90 days after the last payment. "Paid early" is the share of fully paid loans whose last payment was
in month 33 or earlier. The 2007 and 2008 rows are small samples. The timing curve in the ECL was estimated from the
2007 to 2011 loans (27.9% within 12 months, 68.3% within 24; 51 to 52% of fully paid loans ending early in 2010 and
2011). Defaults have since arrived later and prepayment has risen, which pushes the ECL of seasoned loans down.

## 6. Limitations and assumptions

1. Stage 2 is not modelled; loans that were delinquent and later cured are invisible, so Stage 3 is slightly understated.
2. No forward-looking macroeconomic scenarios; IFRS 9 requires them.
3. Default is dated 90 days after the last payment; the exposure at default follows the annuity schedule, which
   reproduces the balance left at default to within 2.0% of the funded amount.
4. Timing curves assume the same timing within a risk band; the bands are estimated from about 760 defaults each.
5. Capital uses Basel's prescribed correlations and an average LGD, ignores maturity adjustment and holds balances
   static over the year. With this many small loans the Monte Carlo largely confirms the closed form (ratio 1.002).
6. One portfolio and one reporting date. By issue year the lifetime ECL ratio ranges from 0.81 to 0.96 (section 5.3).
7. The timing and prepayment curves are estimated once, from loans that had fully matured by the reporting date (2007 to 2011); both drifted afterwards (section 5.6).

## 7. Conclusion

The scorecard is a reasonable, transparent PD model whose ranking power holds out of time. The main weaknesses are
calibration lag under a rising default trend, a timing curve that has gone stale, an LGD that was too high, and the
absence of Stage 2 and forward-looking information, not the models' mathematics. The calculations were cross-checked wherever a second
route existed: the ECL against realised losses, the capital between a closed form and a Monte Carlo, and the
Python formulas against the C++ library.
