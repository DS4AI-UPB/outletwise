"""Effect sizes and classical tests on tables, against SciPy and textbook values."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from outletwise import effects


def test_cliffs_delta_magnitudes():
    assert [effects.magnitude(d) for d in (0.1, -0.2, 0.4, 0.6)] == ["negligible", "small", "medium", "large"]
    assert effects.cliffs_delta([1, 2, 3], [4, 5, 6]) == pytest.approx(-1.0)
    assert effects.mann_whitney([1, 2, 3], [1, 2, 3])["r"] == pytest.approx(0.0)


def test_two_proportion_test_is_the_chi_square_without_correction():
    p = effects.two_proportion_p(30, 100, 50, 100)
    assert p == pytest.approx(stats.chi2_contingency([[30, 70], [50, 50]], correction=False)[1])
    assert effects.two_proportion_p(30, 100, 30, 100) == pytest.approx(1.0)
    assert np.isnan(effects.two_proportion_p(0, 10, 0, 10))       # no spread: undefined
    assert np.isnan(effects.two_proportion_p(1, 0, 1, 10))
    assert all(np.isnan(v) for v in effects.wilson(5, 0))
    assert effects.wilson(0, 10)[0] == 0.0 and effects.wilson(10, 10)[1] == 1.0


def test_chi_square_matches_scipy_and_its_residuals_square_to_the_statistic():
    table = pd.DataFrame([[30, 70], [50, 50]], index=["A", "B"], columns=["yes", "no"])
    r = effects.chi_square(table)
    chi2, p, dof, _ = stats.chi2_contingency(table.to_numpy())         # Yates-corrected, as SciPy does for 2 x 2
    assert r["chi2"] == pytest.approx(chi2) and r["p"] == pytest.approx(p) and r["dof"] == dof == 1
    assert r["n"] == 200 and r["cramers_v"] == pytest.approx(np.sqrt(chi2 / 200))
    residuals = r["residuals"]
    assert list(residuals.index) == ["A", "B"] and list(residuals.columns) == ["yes", "no"]
    uncorrected = stats.chi2_contingency(table.to_numpy(), correction=False)[0]
    assert np.allclose(residuals.to_numpy() ** 2, uncorrected)       # in a 2 x 2 table every adjusted residual is ±z
    assert residuals.loc["B", "yes"] > 0 > residuals.loc["A", "yes"]
