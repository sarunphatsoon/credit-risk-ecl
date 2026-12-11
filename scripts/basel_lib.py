"""Basel IRB formulas for retail exposures ("other retail"): asset correlation and capital requirement."""

import numpy as np
from scipy.stats import norm

def retail_correlation(pd_):
    """Asset correlation for other retail exposures: 16% for very safe loans, falling towards 3% as PD rises."""
    pd_ = np.asarray(pd_, dtype = float)
    weight = (1 - np.exp(-35.0 * pd_)) / (1 - np.exp(-35.0))
    return 0.03 * weight + 0.16 * (1 - weight)

def conditional_default_probability(pd_, rho, confidence=0.999):
    """Default probability in a bad year: the confidence-level scenario for the common factor."""
    return norm.cdf((norm.ppf(pd_) + np.sqrt(rho) * norm.ppf(confidence)) / np.sqrt(1 - rho))

def capital_requirement(pd_, lgd, confidence=0.999, pd_floor=0.0003):
    """Capital per unit of exposure (unexpected loss only): K = LGD * (conditional PD - PD).
    Retail has no maturity adjustment. The PD is floored at 0.03%."""
    pd_ = np.maximum(np.asarray(pd_, dtype=float), pd_floor)
    rho = retail_correlation(pd_)
    return lgd * (conditional_default_probability(pd_, rho, confidence) - pd_)