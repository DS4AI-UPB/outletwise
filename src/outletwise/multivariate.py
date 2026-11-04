from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, silhouette_score

from .permutation import label_permutations, permutation_p
from .utils import undefined

__all__ = ["permanova", "welch_wd", "pcoa", "permdisp", "silhouette_test", "mantel", "clusterings", "agreement",
           "best_k", "mds"]

EIGEN_TOL = 1e-10
MIN_PER_GROUP = 2


def _labels(is_b) -> tuple[np.ndarray, int, int]:
    is_b = np.asarray(is_b, bool)
    nb = int(is_b.sum())
    return is_b, nb, len(is_b) - nb


def _testable(nb: int, na: int) -> bool:
    return nb >= MIN_PER_GROUP and na >= MIN_PER_GROUP


def _rows(P) -> np.ndarray:
    return np.atleast_2d(P).astype(float)


def _quadratic(L: np.ndarray, D2: np.ndarray, R: np.ndarray) -> np.ndarray:
    return np.einsum("ij,jk,ik->i", L, D2, R)


def _within_sums(P: np.ndarray, D2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Q = 1 - P
    return _quadratic(P, D2, P) / 2, _quadratic(Q, D2, Q) / 2


def permanova(D: np.ndarray, is_b, n_perm: int = 9999, seed: int = 13) -> dict:
    D2 = np.asarray(D, float) ** 2
    is_b, nb, na = _labels(is_b)
    m = len(D2)
    if not _testable(nb, na):
        return undefined(("pseudo_f", "r2", "p_permanova"))
    ss_t = D2[np.triu_indices(m, 1)].sum() / m

    def ss_w(P) -> np.ndarray:
        ss_b, ss_a = _within_sums(_rows(P), D2)
        return ss_b / nb + ss_a / na

    def pseudo_f(w):
        return (ss_t - w) / (w / (m - 2))

    w_obs = ss_w(is_b)[0]
    null = pseudo_f(ss_w(label_permutations(n_perm, m, nb, seed)))
    return {"pseudo_f": float(pseudo_f(w_obs)), "r2": float((ss_t - w_obs) / ss_t),
            "p_permanova": permutation_p(null, pseudo_f(w_obs), greater=True)}


def welch_wd(D: np.ndarray, is_b, n_perm: int = 9999, seed: int = 13) -> dict:
    D2 = np.asarray(D, float) ** 2
    is_b, nb, na = _labels(is_b)
    if not _testable(nb, na):
        return undefined(("welch_wd", "p_welch_wd"))

    def stat(P) -> np.ndarray:
        P = _rows(P)
        ss_b, ss_a = _within_sums(P, D2)
        cross = _quadratic(P, D2, 1 - P)
        dist2 = cross / (nb * na) - ss_b / nb**2 - ss_a / na**2
        var = ss_b / (nb * (nb - 1)) / nb + ss_a / (na * (na - 1)) / na
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(var > 0, dist2 / var, np.nan)

    obs = float(stat(is_b)[0])
    null = stat(label_permutations(n_perm, len(D2), nb, seed))
    return {"welch_wd": obs, "p_welch_wd": permutation_p(null, obs, greater=True)}


def pcoa(D: np.ndarray) -> np.ndarray:
    D2 = np.asarray(D, float) ** 2
    m = len(D2)
    J = np.eye(m) - np.ones((m, m)) / m
    vals, vecs = np.linalg.eigh(-0.5 * J @ D2 @ J)
    keep = vals > EIGEN_TOL
    return (vecs[:, keep] * np.sqrt(vals[keep]))[:, ::-1]


def permdisp(D: np.ndarray, is_b, n_perm: int = 9999, seed: int = 13) -> dict:
    Y = pcoa(D)
    is_b, nb, na = _labels(is_b)
    m = len(Y)
    if not _testable(nb, na) or Y.shape[1] == 0:
        return undefined(("dispersion_a", "dispersion_b", "p_permdisp"))

    def dispersion(P):
        Pf = _rows(P)
        dist_b = np.linalg.norm(Y[None, :, :] - ((Pf @ Y) / nb)[:, None, :], axis=2)
        dist_a = np.linalg.norm(Y[None, :, :] - (((1 - Pf) @ Y) / na)[:, None, :], axis=2)
        mean_b = (dist_b * Pf).sum(1) / nb
        mean_a = (dist_a * (1 - Pf)).sum(1) / na
        return mean_b - mean_a, mean_a, mean_b

    obs, a, b = dispersion(is_b)
    null = dispersion(label_permutations(n_perm, m, nb, seed))[0]
    return {"dispersion_a": float(a[0]), "dispersion_b": float(b[0]), "p_permdisp": permutation_p(null, obs[0])}


def silhouette_test(D: np.ndarray, is_b, n_perm: int = 999, seed: int = 13) -> dict:
    is_b, nb, na = _labels(is_b)
    if not _testable(nb, na):
        return undefined(("silhouette", "p_silhouette"))
    obs = silhouette_score(D, is_b.astype(int), metric="precomputed")
    P = label_permutations(n_perm, len(D), nb, seed)
    null = np.array([silhouette_score(D, row.astype(int), metric="precomputed") for row in P])
    return {"silhouette": float(obs), "p_silhouette": permutation_p(null, obs, greater=True)}


def mantel(D1: np.ndarray, D2: np.ndarray, n_perm: int = 9999, seed: int = 13) -> dict:
    D2 = np.asarray(D2, float)
    a, b = squareform(D1, checks=False), squareform(D2, checks=False)
    rng = np.random.default_rng(seed)
    null = np.empty(int(n_perm))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = float(np.corrcoef(a, b)[0, 1])
        for i in range(int(n_perm)):
            o = rng.permutation(len(D1))
            null[i] = np.corrcoef(a, squareform(D2[np.ix_(o, o)], checks=False))[0, 1]
    return {"mantel_r": r, "p_mantel": permutation_p(null, r)}


def clusterings(D: np.ndarray, k: int, seed: int = 13) -> dict[str, np.ndarray]:
    cond = squareform(D, checks=False)
    out = {method: fcluster(linkage(cond, method), k, criterion="maxclust") - 1 for method in ("average", "complete")}
    scale = np.median(D[np.triu_indices(len(D), 1)]) or 1.0
    affinity = np.exp(-((D / scale) ** 2))
    out["spectral"] = SpectralClustering(k, affinity="precomputed", random_state=seed).fit_predict(affinity)
    return out


def agreement(clusters: np.ndarray, is_b, n_perm: int = 9999, seed: int = 13) -> dict:
    y = np.asarray(is_b, bool).astype(int)
    ari, ami = adjusted_rand_score(y, clusters), adjusted_mutual_info_score(y, clusters)
    P = label_permutations(n_perm, len(y), int(y.sum()), seed)
    null = np.array([adjusted_rand_score(row.astype(int), clusters) for row in P])
    return {"ari": float(ari), "ami": float(ami), "p_ari": permutation_p(null, ari, greater=True)}


def best_k(D: np.ndarray, max_k: int) -> pd.DataFrame:
    Z = linkage(squareform(D, checks=False), "average")
    rows = []
    for k in range(2, min(max_k, len(D) - 1) + 1):
        lab = fcluster(Z, k, criterion="maxclust")
        rows.append({"k": k, "silhouette": silhouette_score(D, lab, metric="precomputed") if len(set(lab)) > 1
                     else np.nan})
    return pd.DataFrame(rows)


def mds(D: np.ndarray) -> np.ndarray:
    Y = pcoa(D)[:, :2]
    return np.hstack([Y, np.zeros((len(D), 2 - Y.shape[1]))])
