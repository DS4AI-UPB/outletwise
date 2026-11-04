from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from .utils import NAN

__all__ = ["cliffs_delta", "magnitude", "mann_whitney", "wilson", "two_proportion_p", "odds_ratio",
           "effective_number", "chi_square"]

MAGNITUDES = ((0.147, "negligible"), (0.33, "small"), (0.474, "medium"))


def mann_whitney(higher_if_positive, other) -> dict:
    a, b = np.asarray(higher_if_positive, float), np.asarray(other, float)
    res = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {"u": float(res.statistic), "p": float(res.pvalue), "r": float(2 * res.statistic / (len(a) * len(b)) - 1)}


def cliffs_delta(a, b) -> float:
    return mann_whitney(a, b)["r"]


def magnitude(delta: float) -> str:
    return next((name for bound, name in MAGNITUDES if abs(delta) < bound), "large")


def wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (NAN, NAN)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def two_proportion_p(k_a: float, n_a: float, k_b: float, n_b: float) -> float:
    if n_a <= 0 or n_b <= 0:
        return NAN
    pp = (k_a + k_b) / (n_a + n_b)
    se = math.sqrt(pp * (1 - pp) * (1 / n_a + 1 / n_b))
    return float(2 * stats.norm.sf(abs((k_b / n_b - k_a / n_a) / se))) if se > 0 else NAN


def odds_ratio(p_b: float, p_a: float) -> float:
    if any(pd.isna(x) or x <= 0 or x >= 1 for x in (p_a, p_b)):
        return NAN
    return (p_b / (1 - p_b)) / (p_a / (1 - p_a))


def effective_number(counts) -> float:
    c = np.asarray(counts, float)
    s = c / c.sum()
    return float(1.0 / np.sum(s**2))


def _adjusted_residuals(obs: np.ndarray, expected: np.ndarray) -> np.ndarray:
    n = obs.sum()
    row_p, col_p = obs.sum(axis=1) / n, obs.sum(axis=0) / n
    return (obs - expected) / np.sqrt(expected * np.outer(1 - row_p, 1 - col_p))


def chi_square(table: pd.DataFrame) -> dict:
    obs = table.to_numpy(float)
    chi2, p, dof, expected = stats.chi2_contingency(obs)
    n = obs.sum()
    return {
        "chi2": float(chi2),
        "dof": int(dof),
        "p": float(p),
        "cramers_v": float(math.sqrt(chi2 / (n * (min(obs.shape) - 1)))),
        "n": int(n),
        "residuals": pd.DataFrame(_adjusted_residuals(obs, expected), index=table.index, columns=table.columns),
    }
