"""The analysis, the audit page and the figures."""

import re
import warnings

import numpy as np
import pandas as pd
import pytest

import outletwise as ow
from outletwise.audit import findings

FAST = {"n_perm": 499, "sims": 60, "sim_perm": 99, "power_reps": 20, "n_boot": 200}


@pytest.fixture(scope="module")
def clinics():
    rng = np.random.default_rng(7)
    n = np.round(np.exp(rng.normal(6, 1.2, 24))).astype(int) + 20
    p = np.r_[rng.beta(20, 60, 16), rng.beta(2, 5, 8)]
    df = pd.DataFrame({"clinic": [f"c{i}" for i in range(24)], "arm": ["usual care"] * 16 + ["new protocol"] * 8,
                       "patients": n, "events": rng.binomial(n, p)})
    return ow.ClusterCounts.from_frame(df, group_b="new protocol", k="events", n="patients", group="arm",
                                       cluster="clinic")


@pytest.fixture(scope="module")
def analysis(clinics):
    return clinics.analyze(cluster="clinic", unit="patient", **FAST)


def test_labels_come_from_the_frame(clinics):
    assert (clinics.label_a, clinics.label_b) == ("usual care", "new protocol")
    assert ow.ClusterCounts is ow.OutletCounts


def test_analysis_matches_the_functions(clinics, analysis):
    direct = ow.studentized_permutation_test(clinics, 499, 13, "mean")
    assert analysis.p == direct["p"] and analysis.estimate == pytest.approx(clinics.mean_difference())
    assert analysis.settings.tests[0] == "studentized_mean"
    assert 0 < analysis.calibrated_p <= 1
    assert len(analysis.influence) == len(clinics)
    assert analysis.mde["curve"] and analysis.mde["curve"][-1][0] == analysis.mde["mde"]


def test_findings_flag_sign_reversal_and_dominant_cluster():
    toy = pd.DataFrame({"outlet": [f"a{i}" for i in range(5)] + [f"b{i}" for i in range(5)],
                        "group": ["A"] * 5 + ["B"] * 5, "n": [10_000, 500, 500, 500, 500] + [1_000] * 5,
                        "k": [2_000, 250, 250, 250, 250] + [350] * 5})
    a = ow.OutletCounts.from_frame(toy, group_b="B").analyze(power=False, **FAST)
    text = " ".join(t for _, t in findings(a))
    assert "point in opposite directions" in text
    assert "has 83% of the units" in text
    assert "With 5 clusters in A" in text


def test_audit_html(clinics, analysis, tmp_path):
    path = clinics.audit(tmp_path / "audit.html", title="Trial <pilot>", cluster="clinic", unit="patient", **FAST)
    html = path.read_text(encoding="utf-8")
    for section in ("Findings", "The two estimands", "Tests of the difference", "Do the tests hold their level here?",
                    "Influence of single clinics", "What a null result rules out", "How much the grouping accounts for",
                    "How these numbers were computed"):
        assert section in html, section
    assert "Trial &lt;pilot&gt;" in html
    text = re.sub(r"<[^>]+>", " ", html.split("<footer>")[0]).lower()     # the words, without the markup
    assert "patients" in text and "outlet" not in text
    page = ow.audit.write_audit(analysis, colors=["#ff0000", (0, 128, 0)])
    assert "--a:#ff0000;--b:#008000" in page


def test_audit_theme_and_downloads(analysis):
    light, dark = ow.audit.write_audit(analysis), ow.audit.write_audit(analysis, theme="dark")
    assert "data-theme='light'" in light and "--surface:#ffffff" in light
    assert "data-theme='dark'" in dark and "prefers-color-scheme" not in light + dark
    with pytest.raises(ValueError, match="theme"):
        ow.audit.write_audit(analysis, theme="blue")
    figures = re.findall(r"<figure class='fig' data-name='([^']+)'>", light)
    assert figures == ["shares", "volume", "sizes", "influence", "power"]
    assert light.count("Download PNG") == light.count("Download SVG") == len(figures)
    assert light.count("<svg class=\"chart\"") == len(figures) and "<script>" in light


def test_figures(analysis, tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from outletwise import plot

    paths = plot.figures(analysis, tmp_path / "figs")
    assert sorted(p.name for p in paths) == ["influence.pdf", "power.pdf", "shares.pdf", "sizes.pdf", "volume.pdf"]
    assert all(p.read_bytes().startswith(b"%PDF") for p in paths)
    assert re.search(rb"/FontFile2|/TrueType", (tmp_path / "figs" / "shares.pdf").read_bytes())
    pngs = plot.figures(analysis, tmp_path / "png", format=["png"], dpi=80)
    assert all(p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" for p in pngs)
    with pytest.raises(ValueError, match="format"):
        plot.figures(analysis, tmp_path, format="jpg")
    ax = plot.shares(analysis.counts, save=tmp_path / "s.png")
    assert ax.get_title(loc="left") and (tmp_path / "s.png").exists()


def test_audit_with_equal_cluster_sizes():
    c = ow.OutletCounts.from_arrays([30, 45, 20, 50, 25, 40], [100] * 6, [0, 0, 0, 1, 1, 1])
    page = c.audit(n_perm=199, sims=20, sim_perm=49, power_reps=10, n_boot=100)
    assert page.count("<svg class=\"chart\"") == 5


def test_analyze_needs_two_clusters_per_group():
    c = ow.OutletCounts.from_arrays([1, 2, 3], [10, 10, 10], [0, 0, 1])
    with pytest.raises(ow.errors.DataError):
        c.analyze(**FAST)
    with pytest.raises(ValueError):
        ow.analyze(c, statistc="mean")


@pytest.fixture(scope="module")
def awkward():
    """12 clusters per group with one outlier, one tiny cluster and one empty cluster."""
    rng = np.random.default_rng(5)
    n = np.r_[np.full(23, 500), [20]].astype(float)
    p = np.r_[rng.beta(30, 70, 12), rng.beta(40, 60, 12)]
    k = rng.binomial(n.astype(int), p).astype(float)
    k[3] = 490                                                       # an outlier in group A
    is_b = np.r_[np.zeros(12), np.ones(12)].astype(bool)
    return ow.OutletCounts.from_arrays(np.r_[k, 0], np.r_[n, 0], np.r_[is_b, True])


def test_findings_on_an_awkward_dataset(awkward):
    a = awkward.analyze(sesoi=0.5, **FAST)
    assert a.dropped == 1 and a.equivalence["equivalent"]
    text = {level: " ".join(t for lv, t in findings(a) if lv == level) for level in ("info", "warn")}
    assert "<b>o3</b> lie far from the rest" in text["warn"]
    assert "1 cluster has fewer than 30 units; its share is noisy" in text["info"]
    assert "1 cluster with no units was left out" in text["info"]
    assert "shows no measurable variation between clusters, while the A group does" in text["warn"]
    assert "times the variance" not in text["warn"]
    assert "Equivalent within ±0.5" in text["info"] and "evidence rests on few" not in text["info"]
    assert "holds its level" in text["info"] or "rejects" in text["warn"]
    page = ow.audit.write_audit(a)
    assert "What a null result rules out" in page and "Do the tests hold their level here?" in page


def test_without_the_simulation_check_power_and_with_an_exact_test(awkward):
    a = awkward.analyze(sims=0, power=False, sesoi=0.001, exact=True, n_perm=99, n_boot=50)
    assert a.rates == {} and np.isnan(a.calibrated_p) and a.mde is None and a.primary["exact"]
    text = " ".join(t for _, t in findings(a))
    assert "cannot be claimed" in text and "exact, over all" in text
    assert "Calibrated p" not in text and "holds its level" not in text and "80% power" not in text
    page = ow.audit.write_audit(a)
    assert "Do the tests hold their level here?" not in page and "What a null result rules out" not in page
    assert page.count("<svg class=\"chart\"") == 3                 # shares, volume and influence remain
    pytest.importorskip("matplotlib")
    from outletwise import plot

    with pytest.raises(ValueError, match="no power curve"):
        plot.power(a)


def test_findings_with_many_clusters_say_nothing_about_few_and_shorten_long_lists():
    rng = np.random.default_rng(8)
    n = np.full(24, 300)
    c = ow.OutletCounts.from_arrays(rng.binomial(n, rng.beta(30, 70, 24)), n, np.arange(24) % 2 == 0)
    a = c.analyze(power=False, **FAST)
    text = " ".join(t for _, t in findings(a))
    assert "evidence rests on few" not in text and "Only 12" not in text
    assert re.search(r"has \d\.\d times the variance", text)
    assert "and 6 more</b> alone reverses" not in text and "and 6 more alone reverses the sign" in text


def test_findings_wording_for_each_state_of_the_checks(analysis):
    from dataclasses import replace

    def text(**changes):
        return " ".join(t for _, t in findings(replace(analysis, **changes)))

    primary = analysis.settings.primary
    liberal = {**analysis.rates, f"size_{primary}": 0.065, f"mcse_{primary}": 0.005}
    assert "slightly above it" in text(rates=liberal)
    assert "report the calibrated p" in text(rates={**liberal, f"size_{primary}": 0.2})
    other_side = {**analysis.rates, f"pcal_{primary}": 0.001}
    assert "fall on different sides" in text(rates=other_side)
    assert "within Monte Carlo error" in text(primary={**analysis.primary, "p": 0.051, "permutations": 499})
    assert "rules out almost nothing" in text(mde={"mde": float("inf"), "power_at_mde": float("nan"), "curve": []})
    assert "would be detected" not in text(mde={"mde": float("nan"), "power_at_mde": float("nan"), "curve": []})
    assert "The grouping accounts for" not in text(partition={})
    assert "independent" not in text(diagnostics={**analysis.diagnostics, "design_effect": float("nan")})
    no_influence = replace(analysis, influence=analysis.influence.iloc[0:0])
    assert "Leaving out" not in " ".join(t for _, t in findings(no_influence))
    assert "Influence of single" not in ow.audit.write_audit(no_influence)
    big = text(dispersion={**analysis.dispersion, "tau2_a": 1e-5, "tau2_b": 0.2})
    assert "has 20,000.0 times the variance" in big
    assert "2 clinics with no patients were left out" in text(dropped=2)
    no_spread = text(dispersion={**analysis.dispersion, "tau2_b": float("nan")})
    assert "times the variance" not in no_spread and "vary about as much" not in no_spread
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                 # no clusters at all: no estimands
        empty = ow.OutletCounts.from_arrays([], [], [])
        assert "differences agree" not in text(counts=empty)
