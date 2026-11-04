"""Regression tests for the bugs fixed in 0.3.0."""

import numpy as np
import pandas as pd
import pytest

import outletwise as ow
from outletwise import multivariate
from outletwise.permutation import permutation_p


@pytest.fixture
def c():
    rng = np.random.default_rng(7)
    n = np.round(np.exp(rng.normal(6, 1.0, 20))).astype(int) + 20
    p = np.r_[rng.beta(20, 60, 12), rng.beta(4, 10, 8)]
    return ow.OutletCounts.from_arrays(rng.binomial(n, p), n, np.r_[np.zeros(12), np.ones(8)].astype(bool))


def test_undefined_observed_statistic_gives_undefined_p():
    assert np.isnan(permutation_p(np.zeros(99), float("nan")))
    D = np.ones((10, 10)) - np.eye(10)
    assert np.isnan(multivariate.mantel(D, D, 49, 1)["p_mantel"])


def test_observed_p_for_a_test_not_simulated_is_rejected(c):
    which = ow.candidate_tests(99, 99, names=("cr2_mean",))
    with pytest.raises(ValueError, match="not simulated"):
        ow.rejection_rates(c, which, sims=5, observed={"studentized_mean": 0.5})


def test_calibrated_p_ignores_undefined_simulations(c):
    flaky = {"flaky": lambda d, s: float("nan") if s % 2 else 0.5}
    assert ow.rejection_rates(c, flaky, sims=40, observed={"flaky": 0.5})["pcal_flaky"] == 1.0


def test_typos_raise_instead_of_passing_silently(c):
    df = pd.DataFrame({"outlet": list("abcd"), "group": ["x", "x", "y", "y"], "n": [10] * 4, "k": [1, 2, 3, 4]})
    with pytest.raises(ValueError, match="matches no cluster"):
        ow.OutletCounts.from_frame(df, group_b="Y")
    with pytest.raises(ValueError, match="not found"):
        ow.OutletCounts.from_frame(df, group_b="y", n="units")
    with pytest.raises(KeyError):
        c.without("nope")
    with pytest.raises(ValueError):
        c.statistic("Mean")
    with pytest.raises(ValueError):
        ow.bootstrap_interval(c, 10, statistic="mena")
    with pytest.raises(ValueError, match="lengths differ"):
        ow.OutletCounts.from_arrays([1, 2, 3], [10, 10], [0, 1, 1])
    with pytest.raises(KeyError, match="unknown tests"):
        ow.candidate_tests(9, 9, names=("studentised_mean",))


def test_glmm_by_name_and_stable_keys():
    from outletwise.glmm import binomial_glmm

    assert list(ow.candidate_tests(9, 9, names=("glmm",))) == ["glmm"]
    assert set(binomial_glmm([1, 2], [5, 5], [0, 1])) >= {"intercept", "log_odds_ratio", "se", "converged"}


def test_multivariate_accepts_list_labels():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(10, 2))
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    assert 0 < multivariate.permanova(D, [True] * 5 + [False] * 5, 49, 1)["p_permanova"] <= 1
    Y = multivariate.pcoa(D)
    assert np.all(np.diff((Y**2).sum(0)) <= 1e-9)


def test_equivalence_of_the_cluster_average(c):
    e = ow.equivalence(c, 0.5, n_boot=200, statistic="mean")
    assert e["equivalent"] and e["ci_low"] < c.mean_difference() < e["ci_high"]
