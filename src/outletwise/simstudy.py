from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import expit

from . import errors
from .betabinomial import betabinomial_bootstrap_test, betabinomial_test
from .calibration import rejection_rates
from .calibration import tests as calibration_tests
from .counts import OutletCounts
from .dispersion import beta_shape
from .outlet_level import bootstrap_interval, cr2_test, shift_interval
from .utils import NAN, check_choice, defined

__all__ = ["Cell", "DISTRIBUTIONS", "SCENARIOS", "ESTIMAND", "SIMULATED_TESTS", "TEST_ORDER", "DESIGN_KEYS",
           "quantile", "draw", "pooled_share", "population", "pooled_null_mean", "alternative_mean", "tests",
           "intervals", "run_scenario", "run_calibrated", "own_null_sizes", "run_tails", "run_bootstrap_lrt"]

DISTRIBUTIONS = ("beta", "logitnormal", "mixture")
SCENARIOS = ("typical_null", "pooled_null", "alternative")
MIX_WEIGHT = 0.10
POPULATION = 200_000
POPULATION_SEED = 20261028
BETA_CAP = 0.98
BISECTION_STEPS = 28
BOOTSTRAP_ROUNDS = 1000
INVERSION_STEPS = 20
MOMENT_TOL = 1e-7
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(80)
_GH_W = _GH_W / _GH_W.sum()
_GRID = np.linspace(0, 1, 4001)


@dataclass(frozen=True)
class Cell:
    m_a: int
    m_b: int
    ratio: float
    volume_sd: float
    rho: float
    dist: str
    mean: float = 0.30
    tau: float = 0.05
    median_n: float = 500.0
    min_n: int = 10

    @property
    def tau2_a(self) -> float:
        return self.tau**2

    @property
    def tau2_b(self) -> float:
        return self.tau**2 * self.ratio

    @property
    def estimands_part(self) -> bool:
        return self.rho != 0 and self.volume_sd > 0 and self.ratio != 1

    def label(self) -> dict:
        return asdict(self)


def _beta_params(mu: float, tau2: float) -> tuple[float, float]:
    return beta_shape(mu, tau2, cap=BETA_CAP, clip=0.0)


@lru_cache(maxsize=4096)
def _logitnormal_params(mu: float, tau2: float) -> tuple[float, float]:
    def moments(t):
        m, log_s = t
        p = expit(m + np.exp(log_s) * _GH_X)
        e = float(_GH_W @ p)
        return np.array([e - mu, float(_GH_W @ (p - e) ** 2) - tau2])

    sd0 = np.sqrt(tau2) / (mu * (1 - mu))
    sol = optimize.root(moments, [np.log(mu / (1 - mu)), np.log(sd0)], method="hybr")
    if not sol.success or np.max(np.abs(moments(sol.x))) > MOMENT_TOL:
        raise errors.no_logitnormal(mu, tau2)
    return float(sol.x[0]), float(np.exp(sol.x[1]))


@lru_cache(maxsize=4096)
def _mixture_cdf(mu: float, tau2: float) -> np.ndarray:
    """CDF on a grid of a two-beta mixture with mean mu and variance tau2: 10% of the outlets far above the rest."""
    w = MIX_WEIGHT
    delta = np.sqrt((1 - w) * tau2 / (2 * w))
    hi, lo = mu + delta, mu - w * delta / (1 - w)
    if not (0 < lo < hi < 1):
        raise errors.no_mixture(mu, tau2)
    within = tau2 / 2
    far, near = stats.beta.cdf(_GRID, *_beta_params(hi, within)), stats.beta.cdf(_GRID, *_beta_params(lo, within))
    return np.maximum.accumulate(w * far + (1 - w) * near)


def quantile(dist: str, mu: float, tau2: float, z: np.ndarray) -> np.ndarray:
    check_choice("dist", dist, DISTRIBUTIONS)
    mu, tau2 = round(float(mu), 10), round(float(tau2), 12)
    if dist == "beta":
        return stats.beta.ppf(stats.norm.cdf(z), *_beta_params(mu, tau2))
    if dist == "logitnormal":
        m, s = _logitnormal_params(mu, tau2)
        return expit(m + s * z)
    return np.interp(stats.norm.cdf(z), _mixture_cdf(mu, tau2), _GRID)


def _volumes(cell: Cell, z: np.ndarray) -> np.ndarray:
    return np.maximum(cell.min_n, np.round(cell.median_n * np.exp(cell.volume_sd * z)))


def _latent(cell: Cell, z: np.ndarray, e: np.ndarray) -> np.ndarray:
    if cell.volume_sd == 0:
        return e
    return cell.rho * z + np.sqrt(1 - cell.rho**2) * e


def draw(cell: Cell, mu_b: float, rng: np.random.Generator) -> OutletCounts:
    m = cell.m_a + cell.m_b
    z, e = rng.standard_normal(m), rng.standard_normal(m)
    n = _volumes(cell, z)
    x = _latent(cell, z, e)
    is_b = np.r_[np.zeros(cell.m_a, bool), np.ones(cell.m_b, bool)]
    p = np.empty(m)
    p[~is_b] = quantile(cell.dist, cell.mean, cell.tau2_a, x[~is_b])
    p[is_b] = quantile(cell.dist, mu_b, cell.tau2_b, x[is_b])
    k = rng.binomial(n.astype(np.int64), np.clip(p, 0, 1))
    return OutletCounts.from_arrays(k, n, is_b)


def _datasets(cell: Cell, mu_b: float, count: int, rng: np.random.Generator) -> Iterator[tuple[OutletCounts, int]]:
    for _ in range(int(count)):
        c = draw(cell, mu_b, rng)
        yield c, int(rng.integers(1 << 30))


@lru_cache(maxsize=1)
def _population_draws() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(POPULATION_SEED)
    return rng.standard_normal(POPULATION), rng.standard_normal(POPULATION)


def pooled_share(cell: Cell, mu: float, tau2: float) -> float:
    z, e = _population_draws()
    n = _volumes(cell, z)
    return float(np.sum(n * quantile(cell.dist, mu, tau2, _latent(cell, z, e))) / np.sum(n))


def population(cell: Cell, mu_b: float) -> dict:
    pa, pb = pooled_share(cell, cell.mean, cell.tau2_a), pooled_share(cell, mu_b, cell.tau2_b)
    return {"typical": mu_b - cell.mean, "pooled": pb - pa}


def pooled_null_mean(cell: Cell) -> float:
    target = pooled_share(cell, cell.mean, cell.tau2_a)
    lo, hi = 0.02, 0.98
    for _ in range(BISECTION_STEPS):
        mid = (lo + hi) / 2
        if pooled_share(cell, mid, cell.tau2_b) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def alternative_mean(cell: Cell, effect: float) -> float:
    return cell.mean + effect * np.sqrt((cell.tau2_a + cell.tau2_b) / 2)


ESTIMAND = {
    "permutation_mean": "typical",
    "studentized_mean": "typical",
    "cr2_mean": "typical",
    "mann_whitney": "typical",
    "betabinomial": "typical",
    "glmm": "typical",
    "permutation_pooled": "pooled",
    "studentized_pooled": "pooled",
    "cr2_pooled": "pooled",
    "wild_pooled": "pooled",
}
SIMULATED_TESTS = ("permutation_mean", "studentized_mean", "cr2_mean", "mann_whitney", "betabinomial",
                   "permutation_pooled", "studentized_pooled", "cr2_pooled", "wild_pooled")
TEST_ORDER = ("permutation_pooled", "studentized_pooled", "cr2_pooled", "wild_pooled", "permutation_mean",
              "studentized_mean", "cr2_mean", "betabinomial", "glmm", "mann_whitney")
DESIGN_KEYS = ["m_a", "m_b", "ratio", "volume_sd", "rho", "dist"]


def tests(n_perm: int, wild_reps: int, glmm: bool = False) -> dict[str, Callable[[OutletCounts, int], float]]:
    return calibration_tests(n_perm, wild_reps, SIMULATED_TESTS + (("glmm",) if glmm else ()), glmm)


def _t_interval(r: dict, level: float) -> tuple[float, float]:
    if not defined(r["se"], r["df"]):
        return (NAN, NAN)
    q = stats.t.ppf(0.5 + level / 2, r["df"])
    return (r["diff"] - q * r["se"], r["diff"] + q * r["se"])


def intervals(c: OutletCounts, seed: int, n_perm: int, level: float, inverted: bool,
              betabinomial: dict | None = None) -> dict[str, tuple]:
    bb = betabinomial or betabinomial_test(c, level)
    out = {
        "welch": ("typical", _t_interval(cr2_test(c, "mean"), level)),
        "bootstrap_mean": ("typical", bootstrap_interval(c, BOOTSTRAP_ROUNDS, seed, level, "mean")),
        "betabinomial": ("typical", (bb["ci_low"], bb["ci_high"])),
        "cr2_pooled": ("pooled", _t_interval(cr2_test(c, "pooled"), level)),
        "bootstrap_pooled": ("pooled", bootstrap_interval(c, BOOTSTRAP_ROUNDS, seed, level, "pooled")),
    }
    if inverted:
        out["studentized_mean"] = ("typical", shift_interval(c, n_perm, seed, level, iterations=INVERSION_STEPS,
                                                             studentized=True))
    return out


def _scenario_mean(cell: Cell, scenario: str, effect: float) -> float:
    check_choice("scenario", scenario, SCENARIOS)
    if scenario == "typical_null":
        return cell.mean
    if scenario == "pooled_null":
        return pooled_null_mean(cell)
    return alternative_mean(cell, effect)


def _covers(lo: float, hi: float, truth: float) -> float:
    return lo <= truth <= hi if defined(lo, hi) else np.nan


class _Tally:
    def __init__(self):
        self.hits, self.undefined = Counter(), Counter()
        self.cover: dict[str, list] = {}
        self.errors: dict[str, list] = {"mean_diff": [], "pooled_diff": [], "betabinomial_diff": []}

    def tests(self, c: OutletCounts, s: int, which: dict, alpha: float) -> None:
        for name, f in which.items():
            p = f(c, s)
            if defined(p):
                self.hits[name] += p < alpha
            else:
                self.undefined[name] += 1

    def estimates(self, c: OutletCounts, s: int, truth: dict, n_perm: int, level: float) -> None:
        bb = betabinomial_test(c, level)
        for name, (estimand, (lo, hi)) in intervals(c, s, n_perm, level, True, bb).items():
            self.cover.setdefault(name, []).append(_covers(lo, hi, truth[estimand]))
        self.errors["mean_diff"].append(c.mean_difference() - truth["typical"])
        self.errors["pooled_diff"].append(c.pooled_difference() - truth["pooled"])
        self.errors["betabinomial_diff"].append(bb["diff"] - truth["typical"])

    def summary(self, which: dict, sims: int, interval_sims: int) -> dict:
        out = {}
        for name in which:
            out[f"reject_{name}"] = self.hits[name] / sims
            if self.undefined[name]:
                out[f"undefined_{name}"] = self.undefined[name] / sims
        for name, v in self.cover.items():
            v = np.asarray(v, float)
            out[f"cover_{name}"] = float(np.nanmean(v)) if np.isfinite(v).any() else NAN
        for name, v in self.errors.items():
            if v:
                out[f"bias_{name}"] = float(np.nanmean(v))
                out[f"rmse_{name}"] = float(np.sqrt(np.nanmean(np.square(v))))
        if self.cover:
            out["interval_sims"] = int(interval_sims)
        return out


def run_scenario(cell: Cell, scenario: str, sims: int, seed: int, which: dict, alpha: float = 0.05,
                 effect: float = 1.0, interval_sims: int = 0, n_perm: int = 999) -> dict:
    mu_b = _scenario_mean(cell, scenario, effect)
    truth = population(cell, mu_b)
    tally = _Tally()
    rng = np.random.default_rng(seed)
    for i, (c, s) in enumerate(_datasets(cell, mu_b, sims, rng)):
        tally.tests(c, s, which, alpha)
        if scenario == "alternative" and i < interval_sims:
            tally.estimates(c, s, truth, n_perm, 1 - alpha)
    return {**cell.label(), "scenario": scenario, "mu_b": mu_b, "true_typical": truth["typical"],
            "true_pooled": truth["pooled"], "sims": int(sims), **tally.summary(which, sims, interval_sims)}


def _null_label(cell: Cell, **counts) -> dict:
    return {**cell.label(), "scenario": "typical_null", **counts}


def run_calibrated(cell: Cell, outer: int, inner: int, seed: int, n_perm: int = 999, alpha: float = 0.05) -> dict:
    rng = np.random.default_rng(seed)
    primary = calibration_tests(n_perm, 0, ("studentized_mean",))
    raw = cal = 0
    for c, s in _datasets(cell, cell.mean, outer, rng):
        p = primary["studentized_mean"](c, s)
        r = rejection_rates(c, primary, inner, alpha, s + 1, observed={"studentized_mean": p})
        raw += p < alpha
        cal += r.get("pcal_studentized_mean", 1.0) < alpha
    return {**_null_label(cell, outer=int(outer), inner=int(inner)), "reject_studentized_mean": raw / outer,
            "reject_calibrated": cal / outer}


def _own_and_other(test: str, col: str, typical: pd.Series, pooled: pd.Series | None) -> tuple[float, float]:
    if pooled is None:
        return typical[col], NAN
    return (pooled[col], typical[col]) if ESTIMAND[test] == "pooled" else (typical[col], pooled[col])


def _design_rows(key: tuple, g: pd.DataFrame) -> list[dict]:
    by = g.set_index("scenario")
    if "typical_null" not in by.index:
        return []
    typical = by.loc["typical_null"]
    pooled = by.loc["pooled_null"] if "pooled_null" in by.index else None
    rows = []
    for test in TEST_ORDER:
        col = f"reject_{test}"
        if col not in by.columns or pd.isna(typical.get(col)):
            continue
        own, other = _own_and_other(test, col, typical, pooled)
        rows.append({**dict(zip(DESIGN_KEYS, key)), "test": test, "estimand": ESTIMAND[test],
                     "size_own": float(own), "size_other": float(other)})
    return rows


def own_null_sizes(grid: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([row for key, g in grid.groupby(DESIGN_KEYS, sort=False) for row in _design_rows(key, g)])


def run_tails(cell: Cell, sims: int, seed: int, n_perm: int = 1999, alphas: tuple = (0.05, 0.01, 0.005)) -> dict:
    rng = np.random.default_rng(seed)
    which = calibration_tests(n_perm, 0, ("studentized_mean", "cr2_mean"))
    ps = {name: [] for name in which}
    for c, s in _datasets(cell, cell.mean, sims, rng):
        for name, f in which.items():
            ps[name].append(f(c, s))
    out = _null_label(cell, sims=int(sims), permutations=int(n_perm))
    for name, v in ps.items():
        v = np.nan_to_num(np.asarray(v, float), nan=1.0)
        out.update({f"reject_{name}_{a:g}": float(np.mean(v < a)) for a in alphas})
    return out


def run_bootstrap_lrt(cell: Cell, outer: int, reps: int, seed: int, alpha: float = 0.05) -> dict:
    rng = np.random.default_rng(seed)
    chi = boot = 0
    for c, s in _datasets(cell, cell.mean, outer, rng):
        chi += betabinomial_test(c)["p"] < alpha
        boot += betabinomial_bootstrap_test(c, reps, s)["p_boot"] < alpha
    return {**_null_label(cell, outer=int(outer), reps=int(reps)), "reject_betabinomial_chi2": chi / outer,
            "reject_betabinomial_bootstrap": boot / outer}
