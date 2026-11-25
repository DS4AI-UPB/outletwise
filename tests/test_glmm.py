"""The binomial GLMM with a random intercept per cluster: recovery of a known odds ratio."""

import numpy as np
import pytest
from scipy.special import expit

from outletwise.glmm import FIT_KEYS, LOGISTIC_VARIANCE, RESULT_KEYS, binomial_glmm


def simulate(log_odds_ratio, sigma=0.4, m=30, n=300, seed=1):
    rng = np.random.default_rng(seed)
    x = np.r_[np.zeros(m), np.ones(m)]
    eta = -0.8 + log_odds_ratio * x + rng.normal(0, sigma, 2 * m)
    nn = np.full(2 * m, n)
    return rng.binomial(nn, expit(eta)), nn, x


def test_recovers_the_odds_ratio_and_the_random_intercept_spread():
    k, n, x = simulate(0.8)
    r = binomial_glmm(k, n, x)
    assert set(r) == set(RESULT_KEYS) | set(FIT_KEYS) | {"outlets", "converged"}
    assert r["converged"] and r["outlets"] == 60
    assert r["log_odds_ratio"] == pytest.approx(0.8, abs=0.3)
    assert r["odds_ratio"] == pytest.approx(np.exp(r["log_odds_ratio"]))
    assert r["ci_low"] < np.exp(0.8) < r["ci_high"] and r["p_lrt"] < 0.001 and r["p_wald"] < 0.001
    assert 0.2 < r["sigma"] < 0.7
    assert r["icc_latent"] == pytest.approx(r["sigma"] ** 2 / (r["sigma"] ** 2 + LOGISTIC_VARIANCE))
    assert r["ci_low"] == pytest.approx(np.exp(r["log_odds_ratio"] - 1.96 * r["se"]))


def test_no_effect_gives_an_odds_ratio_near_one_and_a_large_p():
    k, n, x = simulate(0.0, seed=2)
    r = binomial_glmm(k, n, x)
    assert 0.7 < r["odds_ratio"] < 1.4 and r["p_lrt"] > 0.05 and r["p_wald"] > 0.05


def test_too_few_clusters_and_empty_clusters():
    r = binomial_glmm([1, 2, 3], [5, 5, 5], [0, 0, 1])
    assert r["outlets"] == 3 and not r["converged"] and np.isnan(r["odds_ratio"]) and np.isnan(r["p_lrt"])
    k, n, x = simulate(0.5, m=6, seed=3)
    with_empty = binomial_glmm(np.r_[k, 0], np.r_[n, 0], np.r_[x, 1])      # a cluster without units is left out
    assert with_empty["outlets"] == 12
    assert with_empty["log_odds_ratio"] == pytest.approx(binomial_glmm(k, n, x)["log_odds_ratio"], abs=1e-6)


def rare_and_unequal(seed):
    rng = np.random.default_rng(seed)
    x = np.r_[np.zeros(21), np.ones(10)]
    n = np.round(np.exp(rng.uniform(np.log(30), np.log(45000), 31)))
    k = rng.binomial(n.astype(int), expit(-3.5 + 1.3 * x + rng.normal(0, 1.4, 31))).astype(float)
    return k, n, x


@pytest.mark.parametrize("seed", [1, 2, 8, 11])
def test_rare_outcomes_with_unequal_volumes_leave_the_starting_value(seed):
    k, n, x = rare_and_unequal(seed)
    logit = np.log((k + 0.5) / (n - k + 0.5))
    r = binomial_glmm(k, n, x)
    assert r["converged"]
    assert r["log_odds_ratio"] == pytest.approx(logit[x == 1].mean() - logit[x == 0].mean(), abs=0.25)

