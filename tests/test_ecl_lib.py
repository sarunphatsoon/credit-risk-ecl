"""Unit tests for the loan amortisation and month helpers."""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from ecl_lib import (default_probability_within, expected_loss, monthly_payment, months_between,  # noqa: E402
                     scheduled_balance, timing_curves)


def test_monthly_payment_matches_a_hand_calculation():
    # 1000 at 12% a year (1% a month) over 12 months: payment = 1000 * 0.01 / (1 - 1.01**-12)
    assert math.isclose(float(monthly_payment(1000, 12, 12)), 88.84878867, rel_tol=1e-9)
    assert math.isclose(float(monthly_payment(1200, 0, 12)), 100.0)                  # zero rate


def test_scheduled_balance_follows_the_loan_roll_forward():
    principal, rate, n = 1000.0, 12.0, 12
    payment = float(monthly_payment(principal, rate, n))
    balance = principal
    for k in range(0, n + 1):
        assert math.isclose(float(scheduled_balance(principal, rate, n, k)), balance, abs_tol=1e-9)
        balance = balance * 1.01 - payment                     # one month of interest, then the payment
    assert math.isclose(float(scheduled_balance(principal, rate, n, 12)), 0.0, abs_tol=1e-9)
    assert math.isclose(float(scheduled_balance(principal, rate, n, 40)), 0.0, abs_tol=1e-9)   # beyond the end


def test_scheduled_balance_zero_rate_is_linear_and_handles_arrays():
    assert math.isclose(float(scheduled_balance(1200, 0, 12, 3)), 900.0)
    balances = scheduled_balance(np.array([1000.0, 2000.0]), np.array([12.0, 12.0]), 12, np.array([0, 12]))
    assert np.allclose(balances, [1000.0, 0.0], atol=1e-9)


def test_months_between_counts_calendar_months():
    start = pd.Series(pd.to_datetime(["2013-01-01", "2012-12-01", "2010-06-01"]))
    end = pd.Series(pd.to_datetime(["2014-03-01", "2013-01-01", "2010-06-01"]))
    assert list(months_between(start, end)) == [14, 1, 0]


def test_timing_curves_are_cumulative_shares():
    F, G = timing_curves([3, 3, 5], [2, 4, 4, 6], max_month=8)
    assert len(F) == 9 and math.isclose(F[2], 0.0) and math.isclose(F[3], 2 / 3) and math.isclose(F[5], 1.0)
    assert math.isclose(G[2], 0.25) and math.isclose(G[4], 0.75) and math.isclose(G[8], 1.0)


def _curves():
    F = np.zeros(41); F[6:] = 1.0                 # every default happens in month 6
    G = np.zeros(41); G[36:] = 1.0                # every paid loan pays to the end
    return F, G


def test_expected_loss_hand_calculation():
    # 1200 funded at 0%, 36 months. pd 10%, LGD 100%, no shift: default in month 6 leaves balance 1200*(1-6/36) = 1000.
    F, G = _curves()
    el = expected_loss([0.10], [0], [1200.0], [0.0], 1.0, F, G, shift=0, horizon=12)
    assert math.isclose(float(el[0]), 0.10 * 1000.0, rel_tol=1e-9)
    assert math.isclose(float(expected_loss([0.10], [0], [1200.0], [0.0], 0.5, F, G, shift=0, horizon=12)[0]), 50.0)
    # the default month falls beyond a 5-month horizon: nothing expected
    assert float(expected_loss([0.10], [0], [1200.0], [0.0], 1.0, F, G, shift=0, horizon=5)[0]) == 0.0


def test_expected_loss_discounts_and_conditions_on_being_alive():
    F, G = _curves()
    # discounting: 12% a year = 1% a month, default 6 months ahead
    discounted = float(expected_loss([0.10], [0], [1200.0], [12.0], 1.0, F, G, shift=0, horizon=12)[0])
    balance = float(scheduled_balance(1200.0, 12.0, 36, 6))
    assert math.isclose(discounted, 0.10 * balance * 1.01 ** -6, rel_tol=1e-9)
    # alive at month 3: nothing has happened yet, so the default is now certain to be the same 6th month
    # (3 months ahead), and the conditional probability is unchanged because F and G are still 0 at month 3.
    at3 = float(expected_loss([0.10], [3], [1200.0], [0.0], 1.0, F, G, shift=0, horizon=12)[0])
    assert math.isclose(at3, 0.10 * 1000.0, rel_tol=1e-9)
    # once the default month has passed without a default, the loan can only be a good one: no expected loss
    assert float(expected_loss([0.10], [7], [1200.0], [0.0], 1.0, F, G, shift=0, horizon=12)[0]) == 0.0


def test_expected_loss_lifetime_conserves_probability_with_a_spread_timing_curve():
    F = np.minimum(np.arange(41) / 30.0, 1.0)                       # defaults spread evenly over months 1-30
    G = np.minimum(np.maximum(np.arange(41) - 10, 0) / 26.0, 1.0)   # payoffs spread over months 11-36
    pd_i, m = 0.2, 8
    alive = 1 - pd_i * F[m] - (1 - pd_i) * G[m]
    future_default = pd_i * (1 - F[m]) / alive                      # P(default later | alive now)
    # With a very long term the scheduled balance stays at the funded amount, so with zero rate, LGD 1 and a
    # funded amount of 1000 the lifetime expected loss is exactly 1000 * P(default later | alive now).
    lifetime = float(expected_loss([pd_i], [m], [1000.0], [0.0], 1.0, F, G, shift=0, horizon=40, term=10**9)[0])
    assert math.isclose(lifetime, 1000.0 * future_default, rel_tol=1e-6)
    twelve = float(expected_loss([pd_i], [m], [1000.0], [0.0], 1.0, F, G, shift=0, horizon=12, term=10**9)[0])
    assert math.isclose(twelve, 1000.0 * pd_i * (F[m + 12] - F[m]) / alive, rel_tol=1e-6)
    assert twelve < lifetime


def test_the_default_shift_moves_the_exposure_back_to_the_last_payment():
    # Every default happens in month 6. With a 3-month shift the loan stopped paying after payment 3, so the exposure
    # is the balance after 3 payments (1200 * (1 - 3/36) = 1100), not after 6 (1000).
    F, G = _curves()
    shifted = float(expected_loss([0.10], [0], [1200.0], [0.0], 1.0, F, G, shift=3, horizon=12)[0])
    assert math.isclose(shifted, 0.10 * 1100.0, rel_tol=1e-9)


def test_prepayment_makes_the_survivors_riskier():
    # At month 20 many good loans have already paid off (G[20] > 0), so a loan still on the books is more likely
    # to be a defaulter than the loan was at origination: the conditional default probability uses both curves.
    F = np.minimum(np.arange(41) / 30.0, 1.0)
    G = np.minimum(np.maximum(np.arange(41) - 10, 0) / 26.0, 1.0)
    pd_i, m = 0.2, 20
    assert G[m] > 0.3
    alive = 1 - pd_i * F[m] - (1 - pd_i) * G[m]
    lifetime = float(expected_loss([pd_i], [m], [1000.0], [0.0], 1.0, F, G, shift=0, horizon=40, term=10**9)[0])
    assert math.isclose(lifetime, 1000.0 * pd_i * (1 - F[m]) / alive, rel_tol=1e-6)
    assert lifetime / 1000.0 > pd_i * (1 - F[m]) / (1 - pd_i * F[m])          # larger than if prepayment were ignored


def test_default_probability_within_a_window():
    F, G = _curves()                                              # every default happens in month 6
    assert math.isclose(float(default_probability_within([0.1], [0], F, G, 12)[0]), 0.1)
    assert float(default_probability_within([0.1], [0], F, G, 5)[0]) == 0.0      # the default month is outside the window
    assert float(default_probability_within([0.1], [7], F, G, 12)[0]) == 0.0     # the default month has already passed


def test_default_probability_within_adds_up_month_by_month_and_uses_the_survivors():
    F = np.minimum(np.arange(41) / 30.0, 1.0)
    G = np.minimum(np.maximum(np.arange(41) - 10, 0) / 26.0, 1.0)
    pd_i, m = 0.2, 20
    alive = 1 - pd_i * F[m] - (1 - pd_i) * G[m]
    monthly = [pd_i * (F[m + t] - F[m + t - 1]) / alive for t in range(1, 13)]
    assert math.isclose(float(default_probability_within([pd_i], [m], F, G, 12)[0]), sum(monthly), rel_tol=1e-12)
    # the same loan's 12-month probability from the full expected-loss routine, with unit balance and no discounting
    el = float(expected_loss([pd_i], [m], [1.0], [0.0], 1.0, F, G, shift=0, horizon=12, term=10**9)[0])
    assert math.isclose(el, sum(monthly), rel_tol=1e-6)