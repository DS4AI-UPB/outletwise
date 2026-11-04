from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.optimize import brentq
from scipy.special import expit, logit

from .counts import OutletCounts
from .outlet_level import bootstrap_interval, permutation_test
from .utils import INF, check_choice, defined, scan_effects

__all__ = ["PowerDesign", "TESTS", "SHIFTS", "calibrated_log_odds_shift", "simulated_power",
           "minimum_detectable_effect", "equivalence"]

TESTS = ("mannwhitney", "permutation")
SHIFTS = ("additive", "logit")
MAX_LOG_ODDS = 50
Rejects = Callable[[np.ndarray, np.ndarray, np.ndarray], bool]


@dataclass(frozen=True)
class PowerDesign:
    power: float = 0.8
    reps: int = 200
    permutations: int = 499
    step: float = 0.01
    max_effect: float = 0.30
    shift: str = "additive"


def _shifted(p: np.ndarray, grp: np.ndarray, d: float, shift: str, delta: float) -> np.ndarray:
    if shift == "additive":
        return np.clip(p + d * grp, 0, 1)
    return expit(logit(p) + delta * grp)


def _logit_inputs(k: np.ndarray, n: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(n > 0, k / np.maximum(n, 1), 0.5)
    p = np.where(k <= 0, 0.5 / np.maximum(n, 1), p)
    return np.where(k >= n, (n - 0.5) / np.maximum(n, 1), p)


def calibrated_log_odds_shift(p: np.ndarray, n: np.ndarray, d: float) -> float:
    w = n / n.sum()
    base = float(np.sum(w * p))
    if base + d >= 1:
        return INF

    def gap(x: float) -> float:
        return float(np.sum(w * expit(logit(p) + x))) - base - d

    hi = 1.0
    while gap(hi) < 0 and hi < MAX_LOG_ODDS:
        hi *= 2
    return float(brentq(gap, 0.0, hi)) if gap(hi) >= 0 else INF


def _shares(kr: np.ndarray, nr: np.ndarray) -> np.ndarray:
    return np.where(nr > 0, kr / np.maximum(nr, 1), 0)


def _permutation_rejects(alpha: float, design: PowerDesign, rng: np.random.Generator) -> Rejects:
    def run(kr, nr, grp):
        c = OutletCounts(np.arange(len(kr)), kr.astype(float), nr, grp)
        return permutation_test(c, design.permutations, int(rng.integers(1 << 30)))["p"] < alpha
    return run


def _mann_whitney_rejects(alpha: float, design: PowerDesign, rng: np.random.Generator) -> Rejects:
    def run(kr, nr, grp):
        sh = _shares(kr, nr)
        return stats.mannwhitneyu(sh[~grp], sh[grp], alternative="two-sided").pvalue < alpha
    return run


REJECTS = {"permutation": _permutation_rejects, "mannwhitney": _mann_whitney_rejects}


def _baseline(c: OutletCounts, d: float, shift: str) -> tuple[np.ndarray, float]:
    if shift == "logit":
        p = _logit_inputs(c.k, c.n)
        return p, calibrated_log_odds_shift(p, c.n, d)
    return np.where(c.n > 0, c.k / np.maximum(c.n, 1), 0.0), 0.0


def simulated_power(c: OutletCounts, d: float, alpha: float, test: str, design: PowerDesign,
                    rng: np.random.Generator) -> float:
    """Share of simulated datasets in which `test` rejects at `alpha` once group B is raised by d.

    Each dataset resamples the outlets with replacement, assigns the group labels at random and draws the
    counts from the outlets' observed shares, shifted by d (``"additive"``) or by the log-odds shift that
    raises the pooled share by d (``"logit"``)."""
    check_choice("test", test, TESTS)
    check_choice("shift", design.shift, SHIFTS)
    p, delta = _baseline(c, d, design.shift)
    rejects = REJECTS[test](alpha, design, rng)
    n, hits = c.n, 0
    for _ in range(int(design.reps)):
        idx = rng.integers(0, len(p), len(p))
        grp = rng.permutation(c.is_b)
        kr = rng.binomial(n[idx].astype(int), _shifted(p[idx], grp, d, design.shift, delta))
        hits += rejects(kr, n[idx], grp)
    return hits / int(design.reps)


def minimum_detectable_effect(c: OutletCounts, alpha: float, test: str, design: PowerDesign, seed: int) -> dict:
    check_choice("test", test, TESTS)
    rng = np.random.default_rng(seed)
    return scan_effects(lambda d: simulated_power(c, d, alpha, test, design, rng), design.power, design.step,
                        design.max_effect)


def equivalence(c: OutletCounts, sesoi: float, level: float = 0.90, n_boot: int = 4000, seed: int = 13,
                statistic: str = "pooled") -> dict:
    lo, hi = bootstrap_interval(c, n_boot=n_boot, seed=seed, level=level, statistic=statistic)
    inside = bool(-sesoi < lo and hi < sesoi) if defined(lo, hi) else False
    return {"ci_low": lo, "ci_high": hi, "equivalent": inside, "bound": max(abs(lo), abs(hi))}
