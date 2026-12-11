"""Unit tests for the Basel retail formulas."""

import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from basel_lib import capital_requirement, conditional_default_probability, retail_correlation  # noqa: E402

def test_retail_correlation_matches_reference_values():
    # Reference values computed with an independently written version of the formula.
    assert math.isclose(float(retail_correlation(0.0003)), 0.1586421412338269, rel_tol=1e-12)
    assert math.isclose(float(retail_correlation(0.01)), 0.12160945166343272, rel_tol=1e-12)
    assert math.isclose(float(retail_correlation(0.05)), 0.0525906126485578, rel_tol=1e-12)
    assert math.isclose(float(retail_correlation(0.20)), 0.030118544655521995, rel_tol=1e-12)

def test_retail_correlation_falls_from_16_to_3_percent_as_pd_rises():
    pds = np.array([1e-6, 0.001, 0.01, 0.05, 0.2, 0.9999])
    rho = retail_correlation(pds)
    assert np.all(np.diff(rho) < 0)
    assert math.isclose(float(rho[0]), 0.16, abs_tol=1e-4)
    assert math.isclose(float(rho[-1]), 0.03, abs_tol=1e-4)

def test_capital_requirement_matches_reference_values():
    assert math.isclose(float(capital_requirement(0.0003, 0.45)), 0.003560881054514129, rel_tol=1e-10)
    assert math.isclose(float(capital_requirement(0.01, 0.45)), 0.03661817967298228, rel_tol=1e-10)
    assert math.isclose(float(capital_requirement(0.05, 0.45)), 0.05313213475109776, rel_tol=1e-10)
    assert math.isclose(float(capital_requirement(0.20, 0.45)), 0.08022188911059344, rel_tol=1e-10)

def test_capital_scales_with_lgd_rises_with_pd_and_respects_the_pd_floor():
    assert math.isclose(float(capital_requirement(0.02, 0.9)), 2 * float(capital_requirement(0.02, 0.45)), rel_tol=1e-12)
    assert np.all(np.diff(capital_requirement(np.array([0.001, 0.01, 0.05, 0.2]), 0.45)) > 0)
    assert float(capital_requirement(0.0001, 0.45)) == float(capital_requirement(0.0003, 0.45))   # floored at 0.03%
    assert np.all(capital_requirement(np.linspace(0.0005, 0.9, 50), 0.45) > 0)

def test_conditional_default_probability_exceeds_pd_and_grows_with_confidence():
    base = float(conditional_default_probability(0.02, 0.1, 0.99))
    assert base > 0.02
    assert float(conditional_default_probability(0.02, 0.1, 0.999)) > base
    # In the median scenario of the common factor the default rate is below the average PD (a median year is better
    # than the average year): Phi(Phi^-1(pd) / sqrt(1 - rho)).
    median = float(conditional_default_probability(0.02, 0.1, 0.5))
    assert median < 0.02
    assert math.isclose(median, float(norm.cdf(norm.ppf(0.02) / math.sqrt(0.9))), rel_tol=1e-12)

