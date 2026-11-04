from __future__ import annotations

import numpy as np

__all__ = ["ratio_difference", "mean_differences", "welch_parts", "pooled_parts", "t_ratio", "columns",
           "t_from_sums", "observed_t", "studentized"]

N_POOLED_COLUMNS = 5


def ratio_difference(k_b, n_b, k_a, n_a):
    with np.errstate(invalid="ignore", divide="ignore"):
        return k_b / n_b - k_a / n_a


def mean_differences(P: np.ndarray, x: np.ndarray, nb: int) -> np.ndarray:
    return (P @ x) / nb - ((~P) @ x) / (len(x) - nb)


def welch_parts(s1, s2, m):
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / m
        ss = s2 - s1**2 / m
        ss = np.where(ss <= 1e-12 * np.maximum(s2, 1e-300), 0.0, ss)
        return mean, ss / (m - 1) / m


def pooled_parts(K, N, Q, KN, NN, m):
    with np.errstate(invalid="ignore", divide="ignore"):
        p = K / N
        rss = Q - 2 * p * KN + p**2 * NN
        return p, m / (m - 1) * np.maximum(rss, 0.0) / N**2


def t_ratio(diff, var):
    with np.errstate(invalid="ignore", divide="ignore"):
        se = np.sqrt(var)
        t = diff / se
        return np.where(se > 0, t, np.where(diff == 0, 0.0, np.sign(diff) * np.inf)), se


def columns(k: np.ndarray, n: np.ndarray, statistic: str) -> np.ndarray:
    if statistic == "mean":
        s = k / n
        s = s - s.mean()
        return np.column_stack([s, s**2])
    return np.column_stack([k, n, k * k, k * n, n * n])


def t_from_sums(SB: np.ndarray, SA: np.ndarray, mb: int, ma: int, statistic: str):
    if statistic == "mean":
        mean_b, vb = welch_parts(SB[:, 0], SB[:, 1], mb)
        mean_a, va = welch_parts(SA[:, 0], SA[:, 1], ma)
        return t_ratio(mean_b - mean_a, vb + va)
    pb, vb = pooled_parts(*(SB[:, j] for j in range(N_POOLED_COLUMNS)), mb)
    pa, va = pooled_parts(*(SA[:, j] for j in range(N_POOLED_COLUMNS)), ma)
    return t_ratio(pb - pa, vb + va)


def _group_sizes(is_b: np.ndarray) -> tuple[int, int]:
    return int(is_b.sum()), int((~is_b).sum())


def observed_t(k, n, is_b, statistic: str) -> tuple[float, float]:
    cols = columns(k, n, statistic)
    t, se = t_from_sums(cols[is_b].sum(axis=0)[None, :], cols[~is_b].sum(axis=0)[None, :], *_group_sizes(is_b),
                        statistic)
    return float(t[0]), float(se[0])


def studentized(k, n, is_b, P, statistic):
    """Observed t and standard error (scalars) and the t of every permutation (rows of P: True = drawn into B)."""
    t_obs, se_obs = observed_t(k, n, is_b, statistic)
    cols = columns(k, n, statistic)
    t_null, _ = t_from_sums(P @ cols, (~P) @ cols, *_group_sizes(is_b), statistic)
    return t_obs, se_obs, t_null
