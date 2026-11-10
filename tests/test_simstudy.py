"""The simulation study: the cluster-share distributions, the scenarios and the runners, at toy sizes."""

import numpy as np
import pandas as pd
import pytest

import outletwise as ow
from outletwise import calibration, errors
from outletwise import simstudy as ss

CELL = ss.Cell(m_a=6, m_b=6, ratio=1.0, volume_sd=0.0, rho=0.0, dist="beta", median_n=200)
FAST = calibration.tests(49, 49, ("cr2_mean", "mann_whitney"))


def test_cell_properties_and_label():
    assert CELL.tau2_a == pytest.approx(0.05**2) and CELL.tau2_b == pytest.approx(0.05**2)
    assert not CELL.estimands_part
    skewed = ss.Cell(m_a=6, m_b=6, ratio=2.0, volume_sd=1.0, rho=0.5, dist="beta")
    assert skewed.estimands_part and skewed.tau2_b == pytest.approx(2 * skewed.tau2_a)
    assert list(CELL.label()) == ss.DESIGN_KEYS + ["mean", "tau", "median_n", "min_n"]


@pytest.mark.parametrize("dist", ss.DISTRIBUTIONS)
def test_every_distribution_has_the_requested_mean_and_variance(dist):
    z = np.random.default_rng(0).standard_normal(100_000)
    shares = ss.quantile(dist, 0.3, 0.05**2, z)
    assert np.all((shares >= 0) & (shares <= 1))
    assert shares.mean() == pytest.approx(0.3, abs=0.002) and shares.var() == pytest.approx(0.0025, rel=0.03)


def test_impossible_distributions_raise():
    with pytest.raises(errors.DistributionError, match="logit-normal"):
        ss.quantile("logitnormal", 0.3, 0.25, np.zeros(3))             # more variance than a share can have
    with pytest.raises(errors.DistributionError, match="mixture"):
        ss.quantile("mixture", 0.5, 0.2, np.zeros(3))                   # the far component would leave [0, 1]
    with pytest.raises(ValueError, match="dist"):
        ss.quantile("uniform", 0.3, 0.01, np.zeros(3))


def test_draw_follows_the_cell():
    c = ss.draw(CELL, 0.35, np.random.default_rng(1))
    assert isinstance(c, ow.OutletCounts) and len(c) == 12 and c.n_b == 6
    assert np.all(c.n == 200) and np.all(c.k <= c.n)
    big = ss.Cell(m_a=4, m_b=4, ratio=1.0, volume_sd=1.5, rho=0.0, dist="beta", median_n=100, min_n=50)
    assert ss.draw(big, 0.3, np.random.default_rng(1)).n.min() >= 50


def test_population_means_and_the_pooled_null():
    truth = ss.population(CELL, 0.35)
    assert truth["typical"] == pytest.approx(0.05)
    assert truth["pooled"] == pytest.approx(0.05, abs=1e-3)           # equal volumes: pooled and typical agree
    assert ss.pooled_null_mean(CELL) == pytest.approx(CELL.mean, abs=1e-6)
    assert ss.alternative_mean(CELL, 1.0) == pytest.approx(CELL.mean + 0.05)
    assert ss._scenario_mean(CELL, "typical_null", 1.0) == CELL.mean
    assert ss._scenario_mean(CELL, "pooled_null", 1.0) == pytest.approx(CELL.mean, abs=1e-6)
    with pytest.raises(ValueError, match="scenario"):
        ss._scenario_mean(CELL, "bogus", 1.0)
    skewed = ss.Cell(m_a=6, m_b=6, ratio=2.0, volume_sd=1.0, rho=0.5, dist="beta", median_n=200)
    pooled_null = ss.pooled_null_mean(skewed)
    assert pooled_null != pytest.approx(skewed.mean, abs=1e-3)
    assert ss.population(skewed, pooled_null)["pooled"] == pytest.approx(0.0, abs=1e-5)


def test_test_sets_and_intervals():
    assert tuple(ss.tests(9, 9)) == ss.SIMULATED_TESTS and "glmm" in ss.tests(9, 9, glmm=True)
    assert set(ss.ESTIMAND) == set(ss.TEST_ORDER)
    c = ss.draw(CELL, 0.35, np.random.default_rng(1))
    iv = ss.intervals(c, 1, 49, 0.95, inverted=True)
    assert set(iv) == {"welch", "bootstrap_mean", "betabinomial", "cr2_pooled", "bootstrap_pooled", "studentized_mean"}
    for estimand, (lo, hi) in iv.values():
        assert estimand in ("typical", "pooled") and lo <= hi
    assert "studentized_mean" not in ss.intervals(c, 1, 49, 0.95, inverted=False)
    assert all(np.isnan(v) for v in ss._t_interval({"se": float("nan"), "df": 3, "diff": 0.1}, 0.95))


def test_run_scenario_tallies_rejections_coverage_and_errors():
    r = ss.run_scenario(CELL, "alternative", sims=3, seed=1, which=FAST, interval_sims=2, n_perm=49)
    assert r["scenario"] == "alternative" and r["sims"] == 3 and r["interval_sims"] == 2
    assert r["mu_b"] == pytest.approx(0.35) and r["true_typical"] == pytest.approx(0.05)
    for name in FAST:
        assert 0 <= r[f"reject_{name}"] <= 1
    for name in ("welch", "bootstrap_mean", "betabinomial", "cr2_pooled", "bootstrap_pooled", "studentized_mean"):
        assert 0 <= r[f"cover_{name}"] <= 1
    for name in ("mean_diff", "pooled_diff", "betabinomial_diff"):
        assert r[f"rmse_{name}"] >= abs(r[f"bias_{name}"])
    null = ss.run_scenario(CELL, "typical_null", sims=2, seed=1, which=FAST)
    assert null["mu_b"] == CELL.mean and "cover_welch" not in null and "interval_sims" not in null
    flaky = {"flaky": lambda c, s: float("nan")}
    assert ss.run_scenario(CELL, "typical_null", sims=2, seed=1, which=flaky)["undefined_flaky"] == 1.0


def test_the_other_runners():
    r = ss.run_calibrated(CELL, outer=2, inner=5, seed=1, n_perm=49)
    assert r["scenario"] == "typical_null" and r["outer"] == 2 and r["inner"] == 5
    assert 0 <= r["reject_studentized_mean"] <= 1 and 0 <= r["reject_calibrated"] <= 1
    t = ss.run_tails(CELL, sims=2, seed=1, n_perm=49, alphas=(0.5, 0.05))
    assert t["permutations"] == 49 and {k for k in t if k.startswith("reject_")} == {
        "reject_studentized_mean_0.5", "reject_studentized_mean_0.05", "reject_cr2_mean_0.5", "reject_cr2_mean_0.05"}
    assert t["reject_cr2_mean_0.05"] <= t["reject_cr2_mean_0.5"]
    b = ss.run_bootstrap_lrt(CELL, outer=2, reps=9, seed=1)
    assert b["reps"] == 9 and 0 <= b["reject_betabinomial_chi2"] <= 1 and 0 <= b["reject_betabinomial_bootstrap"] <= 1


def test_own_null_sizes_pairs_each_test_with_its_estimand():
    design = dict(zip(ss.DESIGN_KEYS, (6, 6, 1.0, 0.0, 0.0, "beta")))
    grid = pd.DataFrame([
        {**design, "scenario": "typical_null", "reject_cr2_mean": 0.05, "reject_cr2_pooled": 0.10},
        {**design, "scenario": "pooled_null", "reject_cr2_mean": 0.20, "reject_cr2_pooled": 0.06},
    ])
    sizes = ss.own_null_sizes(grid).set_index("test")
    assert sizes.loc["cr2_mean", ["size_own", "size_other"]].tolist() == [0.05, 0.20]
    assert sizes.loc["cr2_pooled", ["size_own", "size_other"]].tolist() == [0.06, 0.10]
    assert list(sizes.index) == ["cr2_pooled", "cr2_mean"]           # TEST_ORDER
    typical_only = ss.own_null_sizes(grid.iloc[:1])
    assert np.isnan(typical_only.set_index("test").loc["cr2_mean", "size_other"])
    assert ss.own_null_sizes(grid.iloc[1:]).empty                   # no typical null: nothing to report
