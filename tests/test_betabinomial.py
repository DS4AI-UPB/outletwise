"""The beta-binomial model: parameter recovery, the likelihood-ratio test and its parametric bootstrap."""

import numpy as np
import pytest
from scipy import stats

import outletwise as ow
from outletwise import betabinomial as bb


def counts(shares_a, shares_b, n=300, seed=0):
    rng = np.random.default_rng(seed)
    p = np.r_[shares_a, shares_b]
    nn = np.full(len(p), n)
    return ow.OutletCounts.from_arrays(rng.binomial(nn, p), nn, np.r_[np.zeros(len(shares_a)), np.ones(len(shares_b))])


def test_fit_group_recovers_mean_and_concentration():
    rng = np.random.default_rng(1)
    mu, phi, n = 0.3, 20.0, np.full(200, 500.0)
    k = rng.binomial(n.astype(int), rng.beta(mu * phi, (1 - mu) * phi, 200))
    fit = bb.fit_group(k, n)
    assert fit["converged"] and fit["mu"] == pytest.approx(mu, abs=0.02) and fit["phi"] == pytest.approx(phi, rel=0.25)
    assert fit["var_mu"] > 0 and fit["loglik"] < 0
    single = bb.fit_group([30], [100])                               # one cluster: a mean, no information on phi
    assert single["mu"] == pytest.approx(0.3, abs=0.02)


def test_likelihood_ratio_test_separates_the_groups_and_matches_the_chi_square():
    rng = np.random.default_rng(1)
    same = counts(rng.beta(30, 70, 12), rng.beta(30, 70, 12), seed=4)
    apart = counts(rng.beta(30, 70, 12), rng.beta(60, 40, 12), seed=3)
    r = bb.betabinomial_test(apart)
    assert set(r) == set(bb.TEST_KEYS)
    assert r["p"] < 1e-6 and r["p_wald"] < 1e-6 and r["ci_low"] < r["diff"] < r["ci_high"]
    assert r["diff"] == pytest.approx(r["mu_b"] - r["mu_a"]) and 0.25 < r["diff"] < 0.35
    assert r["icc_a"] == pytest.approx(1 / (1 + r["phi_a"])) and r["icc_b"] == pytest.approx(1 / (1 + r["phi_b"]))
    assert bb.betabinomial_test(same)["p"] > 0.05
    boot = bb.betabinomial_bootstrap_test(apart, reps=49, seed=1)
    assert boot["reps"] == 49 and 0 < boot["p_boot"] <= 1 and boot["lr"] > 0
    assert r["p"] == pytest.approx(stats.chi2.sf(boot["lr"], 1))     # the same statistic, chi-square against bootstrap
    narrower = bb.betabinomial_test(apart, level=0.8)
    assert narrower["ci_low"] > r["ci_low"] and narrower["ci_high"] < r["ci_high"]


def test_untestable_counts_give_undefined_results():
    one = ow.OutletCounts.from_arrays([1, 2, 3], [10, 10, 10], [0, 0, 1])
    r = bb.betabinomial_test(one)
    assert all(np.isnan(v) for v in r.values())
    boot = bb.betabinomial_bootstrap_test(one, reps=9)
    assert np.isnan(boot["p_boot"]) and np.isnan(boot["lr"]) and boot["reps"] == 0
    assert bb._constant_within_groups(np.array([1.0, 1.0, 2.0, 2.0]), np.array([False, False, True, True]))
    assert not bb._constant_within_groups(np.array([1.0, 3.0, 2.0, 2.0]), np.array([False, False, True, True]))
    assert bb._wald(0.1, float("nan"), 0.95) == {} and bb._wald(0.1, 0.0, 0.95) == {}
