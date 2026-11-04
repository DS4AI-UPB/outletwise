"""The exact studentized permutation test against brute force and against the Monte Carlo test."""

import itertools

import numpy as np
import pytest

import outletwise as ow
from outletwise.outlet_level import _studentized


def brute_force_p(c, statistic):
    m, mb = len(c), c.n_b
    P = np.zeros((ow.exact_assignments(m, mb), m), bool)
    for i, idx in enumerate(itertools.combinations(range(m), mb)):
        P[i, list(idx)] = True
    t_obs, _, t_null = _studentized(c.k, c.n, c.is_b, P, statistic)
    t_null = t_null[~np.isnan(t_null)]
    return np.mean(np.abs(t_null) >= abs(t_obs) - 1e-12)


@pytest.fixture
def small():
    rng = np.random.default_rng(3)
    n = rng.integers(20, 2_000, 10).astype(float)
    p = np.r_[rng.beta(8, 20, 6), rng.beta(2, 4, 4)]
    return ow.OutletCounts.from_arrays(rng.binomial(n.astype(int), p), n, np.r_[np.zeros(6), np.ones(4)].astype(bool))


@pytest.mark.parametrize("statistic", ["mean", "pooled"])
def test_exact_equals_brute_force(small, statistic):
    res = ow.studentized_permutation_test(small, statistic=statistic, exact=True)
    assert res["exact"] and res["permutations"] == 210
    assert res["p"] == pytest.approx(brute_force_p(small, statistic), abs=1e-12)


@pytest.mark.parametrize("statistic", ["mean", "pooled"])
def test_exact_agrees_with_monte_carlo(statistic):
    rng = np.random.default_rng(11)
    n = np.round(np.exp(rng.normal(7, 1.5, 21))).astype(int) + 20
    n = np.r_[n, np.round(np.exp(rng.normal(6, 1.0, 9))).astype(int) + 20]
    p = np.r_[rng.beta(20, 60, 21), rng.beta(3, 7, 9)]
    c = ow.OutletCounts.from_arrays(rng.binomial(n, p), n, np.r_[np.zeros(21), np.ones(9)].astype(bool))
    ex = ow.studentized_permutation_test(c, statistic=statistic, exact=True)
    mc = ow.studentized_permutation_test(c, n_perm=200_000, statistic=statistic)
    se = np.sqrt(ex["p"] * (1 - ex["p"]) / 200_000)
    assert ex["permutations"] == ow.exact_assignments(30, 9)
    assert abs(ex["p"] - mc["p"]) <= 3 * se + 1e-5
    assert ex["t"] == pytest.approx(mc["t"])


def test_exact_falls_back_to_monte_carlo_above_the_limit(small):
    res = ow.studentized_permutation_test(small, n_perm=999, statistic="mean", exact=True, max_exact=100)
    assert not res["exact"] and res["permutations"] == 999


def test_values_version_and_constant_groups():
    x = np.r_[np.ones(5), np.ones(4) * 2.0]
    is_b = np.r_[np.zeros(5), np.ones(4)].astype(bool)
    res = ow.studentized_permutation_values(x, is_b, exact=True)
    assert res["exact"] and np.isinf(res["t"])
    assert 0 < res["p"] <= 1
