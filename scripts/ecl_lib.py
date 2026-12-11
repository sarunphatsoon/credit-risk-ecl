"""Building blocks for expected credit loss: loan amortisation and month arithmetic."""

import numpy as np


def monthly_payment(principal, annual_rate_pct, n_payments):
    """Level monthly payment of an annuity loan."""
    principal = np.asarray(principal, dtype=float)
    r = np.asarray(annual_rate_pct, dtype=float) / 1200.0
    with np.errstate(divide="ignore", invalid="ignore"):
        payment = principal * r / (1 - (1 + r) ** (-n_payments))
    return np.where(r == 0, principal / n_payments, payment)


def scheduled_balance(principal, annual_rate_pct, n_payments, k):
    """Outstanding principal after k scheduled payments of an annuity loan (0 after the last one)."""
    principal = np.asarray(principal, dtype=float)
    r = np.asarray(annual_rate_pct, dtype=float) / 1200.0
    k = np.clip(np.asarray(k, dtype=float), 0, n_payments)
    with np.errstate(divide="ignore", invalid="ignore"):
        balance = principal * ((1 + r) ** n_payments - (1 + r) ** k) / ((1 + r) ** n_payments - 1)
    return np.where(r == 0, principal * (1 - k / n_payments), balance)


def months_between(start, end):
    """Whole calendar months from `start` to `end` (two datetime Series)."""
    return (end.dt.year - start.dt.year) * 12 + (end.dt.month - start.dt.month)


def timing_curves(default_month, payoff_month, max_month=40):
    """Cumulative timing curves, indexed by month 0..max_month.

    F[t] = share of defaulting loans whose default month is <= t
    G[t] = share of fully paid loans whose last payment is in month <= t (prepaid or on schedule)"""
    def cumulative(months):
        counts = np.bincount(np.clip(np.asarray(months, dtype=int), 0, max_month), minlength=max_month + 1)
        return np.cumsum(counts) / counts.sum()
    return cumulative(default_month), cumulative(payoff_month)


def expected_loss(pd_lifetime, months_on_book, funded, rate_pct, lgd, F, G, shift, horizon, term=36):
    """Expected credit loss (present value) of performing loans over the next `horizon` months.

    pd_lifetime:    probability that the loan defaults at some point (before it pays off)
    months_on_book: months elapsed since origination at the reporting date
    Default in month d has probability  pd * (F[d] - F[d-1]) / S, where S is the probability the loan is
    still alive today (neither defaulted nor paid off).  The balance at default is the scheduled balance after
    (d - shift) payments, discounted back at the loan's own monthly rate.
    """
    pd_lifetime = np.asarray(pd_lifetime, dtype=float)
    m = np.asarray(months_on_book, dtype=int)
    funded = np.asarray(funded, dtype=float)
    rate = np.asarray(rate_pct, dtype=float)
    top = len(F) - 1
    alive = np.clip(1 - pd_lifetime * F[np.minimum(m, top)] - (1 - pd_lifetime) * G[np.minimum(m, top)], 1e-9, None)
    total = np.zeros(len(pd_lifetime))
    for t in range(1, horizon + 1):
        d = m + t
        default_now = pd_lifetime * (F[np.minimum(d, top)] - F[np.minimum(d - 1, top)]) / alive
        balance = scheduled_balance(funded, rate, term, np.clip(d - shift, 0, term))
        total += default_now * lgd * balance * (1 + rate / 1200.0) ** (-t)
    return total

def default_probability_within(pd_lifetime, months_on_book, F, G, horizon):
    """Probability that a loan still on the books defaults within the next `horizon` months.

    Uses the same competing-risk logic as expected_loss: lifetime PD times the share of defaults that fall in
    the window, divided by the probability that the loan is still alive today."""
    pd_lifetime = np.asarray(pd_lifetime, dtype=float)
    m = np.asarray(months_on_book, dtype=int)
    top = len(F) - 1
    alive = np.clip(1 - pd_lifetime * F[np.minimum(m, top)] - (1 - pd_lifetime) * G[np.minimum(m, top)], 1e-9, None)
    return pd_lifetime * (F[np.minimum(m + horizon, top)] - F[np.minimum(m, top)]) / alive