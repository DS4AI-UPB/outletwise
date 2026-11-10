"""The analysis, the audit page and the figures."""

import re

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
