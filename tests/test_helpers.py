"""Colours, small utilities, error messages and the edge cases of the statistical functions."""

import numpy as np
import pytest

import outletwise as ow
from outletwise import calibration, clustering, colors, dispersion, errors, exact, power, utils
from outletwise.audit import charts, markup

ONE = ow.OutletCounts.from_arrays([1, 2, 3], [10, 10, 10], [0, 0, 1])      # one cluster in group B: untestable


@pytest.fixture
def c():
    rng = np.random.default_rng(3)
    n = np.full(16, 400)
    p = np.r_[rng.beta(30, 70, 8), rng.beta(40, 60, 8)]
    return ow.OutletCounts.from_arrays(rng.binomial(n, p), n, np.r_[np.zeros(8), np.ones(8)].astype(bool))


def test_colors_are_read_from_hex_css_rgb_and_sequences():
    assert colors.to_hex("#abc") == "#aabbcc" and colors.to_hex("2A78D6") == "#2a78d6"
    assert colors.to_hex("rgb(42, 120, 214)") == "#2a78d6" and colors.to_hex("rgba(100%, 20%, 0%, 0.5)") == "#ff3300"
    assert colors.to_hex("rgb(50%, 50%, 50%)") == "#808080"            # 127.5 rounds up, as browsers do
    assert colors.to_hex((42, 120, 214)) == "#2a78d6" and colors.to_hex([0.5, 0.5, 0.5]) == "#808080"
    assert colors.to_hex((1, 1, 1)) == "#010101" and colors.to_hex((1.0, 1.0, 1.0)) == "#ffffff"
    assert colors.to_hex("bad") == "#bbaadd"                           # three hex digits, however it reads
    pytest.importorskip("matplotlib")
    assert colors.to_hex("tab:blue") == "#1f77b4"


def test_unreadable_colors_raise():
    for bad in ("no such colour", 42, (300, 0, 0), (-1, 0, 0), (1, 2)):
        with pytest.raises(errors.ColorError):
            colors.to_hex(bad)
    with pytest.raises(errors.ColorError, match="above 255"):
        colors.to_hex((0.5, 0.5, 300.0))
    with pytest.raises(errors.ColorError, match="empty"):
        colors.palette([])


def test_palette_and_the_default_colors():
    assert colors.palette("#fff") == ["#ffffff"] and colors.palette((0, 0, 0)) == ["#000000"]
    assert colors.palette() == colors.DEFAULT_COLORS and colors.palette() is not colors.DEFAULT_COLORS
    assert colors.group_colors(["#ff0000"]) == ("#ff0000", colors.DEFAULT_COLORS[1])
    try:
        ow.set_colors(["#ff0000", "rgb(0, 128, 0)"])
        assert colors.current_colors() == ["#ff0000", "rgb(0, 128, 0)"]
        assert colors.palette() == ["#ff0000", "#008000"] and colors.group_colors() == ("#ff0000", "#008000")
        with pytest.raises(errors.ColorError):
            ow.set_colors(["no such colour"])
        assert colors.palette() == ["#ff0000", "#008000"]            # a bad choice leaves the colours as they were
    finally:
        ow.reset_colors()
    assert colors.current_colors() is None and colors.palette() == colors.DEFAULT_COLORS


def test_plurals_counts_and_small_utilities():
    assert [utils.plural(w) for w in ("outlet", "bus", "box", "church", "wish", "city", "day")] == [
        "outlets", "buses", "boxes", "churches", "wishes", "cities", "days"]
    assert utils.plural("outlet", 1) == "outlet" and utils.counted(1, "outlet") == "1 outlet"
    assert utils.counted(1200, "city") == "1,200 cities"
    assert utils.unique([3, 1, 3, 2, 1]) == [3, 1, 2]
    assert utils.defined(1, 0.0) and not utils.defined(None) and not utils.defined(1, float("nan"))
    assert utils.is_nan(np.float64("nan")) and not utils.is_nan("nan")
    assert utils.undefined(("a", "b"), c=1) == {"a": pytest.approx(float("nan"), nan_ok=True),
                                               "b": pytest.approx(float("nan"), nan_ok=True), "c": 1}
    assert utils.quantile_interval([1, 2, 3, 4, float("nan")], 0.5) == (1.75, 3.25)
    assert all(np.isnan(utils.quantile_interval([float("nan")], 0.9)))
    assert utils.require("json", "reading", "pip install json").dumps([1]) == "[1]"
    with pytest.raises(errors.MissingDependencyError, match="pip install something"):
        utils.require("no_such_module_xyz", "the feature", "something")


def test_hessian_and_the_effect_scan():
    H = utils.hessian(lambda x: x[0] ** 2 + 3 * x[0] * x[1] + 2 * x[1] ** 2, np.array([0.3, -0.2]))
    assert np.allclose(H, [[2, 3], [3, 4]], atol=1e-4)
    powers = {0.1: 0.2, 0.2: 0.5, 0.3: 0.9}
    r = utils.scan_effects(lambda d: powers[round(d, 1)], 0.8, 0.1, 0.5)
    assert r["mde"] == 0.3 and r["power_at_mde"] == 0.9 and r["curve"] == [(0.1, 0.2), (0.2, 0.5), (0.3, 0.9)]
    stopped = utils.scan_effects(lambda d: None, 0.8, 0.1, 0.5)
    assert np.isinf(stopped["mde"]) and np.isnan(stopped["power_at_mde"]) and stopped["curve"] == []
    never = utils.scan_effects(lambda d: 0.1, 0.8, 0.1, 0.3)
    assert np.isinf(never["mde"]) and len(never["curve"]) == 3


def test_error_messages_name_the_choices_and_shorten_long_lists():
    assert str(errors.invalid_choice("statistic", "x", ["mean"])) == "statistic must be 'mean', not 'x'"
    assert "'a', 'b' or 'c'" in str(errors.invalid_choice("opt", 1, ["a", "b", "c"]))
    assert str(errors.unknown_group("Z", [str(i) for i in range(12)])).endswith("'7', ...")
    assert "k 3, n 2" in str(errors.length_mismatch({"k": 3, "n": 2}))
    assert "columns ['x'] not found" in str(errors.columns_not_found(["x"], ["a"]))
    assert "1,000,000 assignments exceed max_assignments (10)" in str(errors.too_many_assignments(1_000_000, 10))
    assert "group A has 2, group B 1" in str(errors.untestable(2, 1))
    for e in (errors.no_power_curve(), errors.observed_not_simulated(["t"]), errors.unknown_tests(["t"], ["u"])):
        assert isinstance(e, ow.OutletwiseError)


def test_dispersion_and_clustering_edge_cases():
    assert np.isnan(dispersion.between_variance(np.array([0.3]), np.array([10.0])))
    assert np.isnan(dispersion.concentration(float("nan"), 0.01))
    assert np.isnan(clustering.icc_binary([3], [10])) and np.isnan(clustering.icc_binary([1, 2], [1, 1]))
    assert np.isnan(clustering.design_effect([], 0.1)) and np.isnan(clustering.design_effect([10, 10], float("nan")))
    assert clustering.variance_partition(ONE) == {"outlets_a": 2, "outlets_b": 1}
    nothing = clustering._inverted(float("nan"), float("nan"), {})
    assert set(nothing) == set(clustering.INTERVALS)
    assert all(np.isnan(v) for lo, hi in nothing.values() for v in (lo, hi))


def test_untestable_counts_give_undefined_tests_everywhere():
    assert all(np.isnan(v) for v in ow.bootstrap_interval(ONE, 9, 1))
    assert all(np.isnan(v) for v in ow.shift_interval(ONE, 9, 1))
    assert np.isnan(ow.mann_whitney_shares(ONE)["p"]) and ow.mann_whitney_shares(ONE)["outlets_b"] == 1
    assert np.isnan(ow.wild_cluster_test(ONE, 9, 1)["p_wild"]) and ow.wild_cluster_test(ONE, 9, 1)["reps"] == 0
    assert np.isnan(ow.studentized_permutation_test(ONE, 9, 1)["p"])
    assert np.isnan(ow.cr2_test(ONE, "mean")["p"]) and np.isnan(ow.cr2_test(ONE, "pooled")["df"])
    assert calibration.rejection_rates(ONE, calibration.tests(9, 9, ("cr2_mean",)), sims=2) == {}
    assert np.isnan(calibration.group_mde(ONE, lambda c, s: 0.5)["mde"])
    with pytest.raises(errors.DataError, match="at least two clusters"):
        ONE.analyze()


def test_shift_interval_without_studentizing_and_when_no_shift_rejects(c):
    lo, hi = ow.shift_interval(c, 199, 1, studentized=False)
    assert lo < c.mean_difference() < hi
    tiny = ow.OutletCounts.from_arrays([1, 2, 2, 3], [10, 10, 10, 10], [0, 0, 1, 1])     # 2 vs 2: never rejects
    assert all(np.isnan(v) for v in ow.shift_interval(tiny, 99, 1))


def test_cr2_working_variance_and_degrees_of_freedom(c):
    group, common = ow.cr2_test(c, "mean", working="group"), ow.cr2_test(c, "mean", working="common")
    assert group["diff"] == pytest.approx(common["diff"]) and common["df"] == pytest.approx(14.0)
    assert group["df"] != pytest.approx(14.0)
    from outletwise.outlet_level import _t_p

    assert _t_p(0.0, float("inf")) == 1.0 and np.isnan(_t_p(1.0, float("inf")))
    assert _t_p(0.0, 5.0) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="working"):
        ow.cr2_test(c, "mean", working="robust")


def test_calibration_options(c):
    every = calibration.tests(9, 9)
    assert len(every) == 9 and "glmm" not in every
    assert list(calibration.tests(9, 9, glmm=True))[-1] == "glmm"
    assert 0 < calibration.tests(9, 9, ("glmm",))["glmm"](c, 1) <= 1
    disp = {"tau2_b": 0.01, "mean_b": 0.3, "conc_b": 20.0}
    assert calibration.scaled(disp, 1.0) is disp
    doubled = calibration.scaled(disp, 2.0)
    assert doubled["tau2_b"] == pytest.approx(0.02)
    assert doubled["conc_b"] == pytest.approx(dispersion.concentration(0.3, 0.02))
    which = calibration.tests(49, 49, ("cr2_mean",))
    r = calibration.rejection_rates(c, which, sims=10, tail_alphas=(0.5, 0.01), scale_b=2.0, hold="variance")
    assert r["size_cr2_mean_0.01"] <= r["size_cr2_mean"] <= r["size_cr2_mean_0.5"] and r["scale_b"] == 2.0
    assert r["hold"] == "variance" and r["sims"] == 10
    assert calibration.rejection_rates(c, which, sims=0) == {}
    with pytest.raises(ValueError, match="hold"):
        calibration.rejection_rates(c, which, sims=2, hold="mean")


def test_exact_enumeration_limits_and_small_groups():
    with pytest.raises(errors.EnumerationError, match="exceed max_assignments"):
        exact.exact_studentized_p([1, 2, 3, 4], [10] * 4, [0, 0, 1, 1], max_assignments=2)
    r = exact.exact_studentized_p([1, 2, 3, 4, 5, 6], [10] * 6, [0, 0, 0, 0, 1, 1])
    assert r["assignments"] == 15 and 0 < r["p"] <= 1
    uneven = exact.exact_studentized_p([1, 2, 3, 4, 5], [10] * 5, [0, 0, 0, 0, 1])     # halves of 2 and 3 rows
    assert uneven["assignments"] <= 5


def test_calibrated_log_odds_shift():
    p, n = np.array([0.2, 0.3, 0.4]), np.array([100.0, 100.0, 100.0])
    assert np.isinf(power.calibrated_log_odds_shift(p, n, 0.8))     # the shifted pooled share would exceed 1
    x = power.calibrated_log_odds_shift(p, n, 0.5)
    from scipy.special import expit, logit

    assert np.sum(n / n.sum() * expit(logit(p) + x)) == pytest.approx(0.3 + 0.5)
    assert 0 < power.calibrated_log_odds_shift(p, n, 0.01) < 0.1


def test_counts_filters_and_figures(c, tmp_path):
    assert len(c.at_least(401)) == 0 and len(c.at_least(400)) == 16
    assert len(c.without("o0")) == 15 and "o0" not in c.without("o0").outlet
    with pytest.raises(KeyError, match="no cluster named"):
        c.without("nobody")
    pytest.importorskip("matplotlib").use("Agg")
    paths = c.figures(tmp_path / "figs", format="png", dpi=50, n_perm=99, sims=10, sim_perm=49, power_reps=5, n_boot=50)
    assert [p.suffix for p in paths] == [".png"] * len(paths) and len(paths) == 5


def test_markup_and_chart_edge_cases():
    assert markup.pvalue(float("nan")) == "n/a" and markup.pvalue(0.0001) == "< 0.001" and markup.pvalue(0.5) == "0.500"
    assert charts.nice_ticks(1.0, 1.0) == [1.0] and charts.nice_ticks(0, 1) == [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    assert "n/a" in charts.sizes([("t", float("nan"), float("nan"))], 0.05)


def test_defensive_branches_of_the_fits(monkeypatch):
    from outletwise import betabinomial, glmm

    assert np.isnan(betabinomial._logit_variance(lambda t: 0.0, np.array([0.0, 0.0])))  # flat: singular Hessian
    zeros = ow.OutletCounts.from_arrays([0] * 6, [3] * 6, [0, 0, 0, 1, 1, 1])           # bootstrap draws all alike
    boot = betabinomial.betabinomial_bootstrap_test(zeros, 20, 1)
    assert boot["reps"] == 0 and np.isnan(boot["p_boot"])
    assert all(np.isnan(v) for v in glmm._wald(0.5, float("nan")).values())
    monkeypatch.setattr(glmm, "_marginal_loglik", lambda params, k, n, x: 0.0)
    assert np.isnan(glmm._slope_se(np.array([1.0]), np.array([2.0]), np.array([1.0]), np.zeros(3)))
    lone = exact.exact_studentized_p([1, 2, 3, 4], [10] * 4, [0, 1, 1, 1])               # a group of one cluster
    assert np.isnan(lone["p"]) and np.isnan(lone["t"]) and lone["assignments"] == 0
    uneven = exact.exact_studentized_p([1, 2, 3, 4, 5, 6], [10] * 6, [0, 0, 1, 1, 1, 1])  # halves smaller than a group
    assert uneven["assignments"] == 15
