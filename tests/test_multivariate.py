"""Distance-based comparisons of the groups: PERMANOVA, Welch's W*d, PERMDISP, silhouettes, Mantel and clusterings."""

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import pdist, squareform

from outletwise import multivariate as mv


def euclidean(X):
    return squareform(pdist(X))


@pytest.fixture(scope="module")
def clouds():
    """Two well separated clouds of six points, group B tighter than group A."""
    rng = np.random.default_rng(0)
    A = rng.normal(0, 1.0, (6, 2))
    B = rng.normal(6, 0.3, (6, 2))
    return euclidean(np.vstack([A, B])), np.r_[np.zeros(6), np.ones(6)].astype(bool)


@pytest.fixture(scope="module")
def mixed():
    rng = np.random.default_rng(1)
    return euclidean(rng.normal(0, 1, (12, 2))), np.r_[np.zeros(6), np.ones(6)].astype(bool)


def test_permanova_and_welch_wd_separate_the_clouds_and_not_the_mixture(clouds, mixed):
    D, g = clouds
    r = mv.permanova(D, g, 199, 1)
    assert r["r2"] > 0.8 and r["pseudo_f"] > 10 and r["p_permanova"] == pytest.approx(1 / 200)
    assert mv.welch_wd(D, g, 199, 1)["p_welch_wd"] == pytest.approx(1 / 200)
    D0, g0 = mixed
    assert mv.permanova(D0, g0, 199, 1)["p_permanova"] > 0.05 and mv.welch_wd(D0, g0, 199, 1)["p_welch_wd"] > 0.05


def test_pcoa_reproduces_euclidean_distances_and_mds_pads_to_two_axes(clouds):
    D, _ = clouds
    Y = mv.pcoa(D)
    assert np.allclose(euclidean(Y), D)
    line = euclidean(np.arange(5.0)[:, None])                        # collinear points: one real axis
    assert mv.pcoa(line).shape == (5, 1)
    two = mv.mds(line)
    assert two.shape == (5, 2) and np.allclose(two[:, 1], 0)


def test_permdisp_sees_the_tighter_group(clouds):
    D, g = clouds
    r = mv.permdisp(D, g, 199, 1)
    assert r["dispersion_b"] < r["dispersion_a"] and 0 < r["p_permdisp"] <= 1


def test_silhouette_mantel_clusterings_and_agreement(clouds):
    D, g = clouds
    s = mv.silhouette_test(D, g, 99, 1)
    assert s["silhouette"] > 0.7 and s["p_silhouette"] == pytest.approx(1 / 100)
    m = mv.mantel(D, D, 99, 1)
    assert m["mantel_r"] == pytest.approx(1.0) and m["p_mantel"] == pytest.approx(1 / 100)
    rng = np.random.default_rng(2)
    unrelated = mv.mantel(D, euclidean(rng.normal(size=(12, 2))), 99, 1)
    assert abs(unrelated["mantel_r"]) < 0.5 and unrelated["p_mantel"] > 0.05
    found = mv.clusterings(D, 2, seed=1)
    assert set(found) == {"average", "complete", "spectral"}
    for labels in found.values():
        a = mv.agreement(labels, g, 99, 1)
        assert a["ari"] == pytest.approx(1.0) and a["ami"] == pytest.approx(1.0)
        assert a["p_ari"] == pytest.approx(1 / 100)
    k = mv.best_k(D, 5)
    assert isinstance(k, pd.DataFrame) and list(k["k"]) == [2, 3, 4, 5] and k["silhouette"].idxmax() == 0


def test_too_few_in_a_group_is_undefined(clouds):
    D, _ = clouds
    one = np.r_[np.zeros(11), np.ones(1)].astype(bool)
    assert np.isnan(mv.permanova(D, one, 9, 1)["p_permanova"])
    assert np.isnan(mv.welch_wd(D, one, 9, 1)["p_welch_wd"])
    assert np.isnan(mv.permdisp(D, one, 9, 1)["p_permdisp"])
    assert np.isnan(mv.silhouette_test(D, one, 9, 1)["p_silhouette"])
