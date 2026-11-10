from __future__ import annotations

from collections import Counter
from collections.abc import Callable

import numpy as np

from . import errors
from .betabinomial import betabinomial_test
from .counts import OutletCounts
from .dispersion import beta_shape, concentration, group_dispersion, variance_at
from .glmm import binomial_glmm
from .outlet_level import (
    cr2_test,
    mann_whitney_shares,
    permutation_test,
    studentized_permutation_test,
    wild_cluster_test,
)
from .utils import NAN, TOL, check_choice, defined, scan_effects

__all__ = ["group_dispersion", "simulate", "tests", "scaled", "rejection_rates", "power_at", "group_mde",
           "HOLD", "NULL_MEANS"]

HOLD = ("concentration", "variance")
NULL_MEANS = ("all", "a", "b")
Test = Callable[[OutletCounts, int], float]


def _tau2_at(mu: float, group: str, disp: dict, hold: str) -> float:
    return disp[f"tau2_{group}"] if hold == "variance" else variance_at(mu, disp[f"conc_{group}"])


def _beta_draw(mu: float, tau2: float, size: int, rng: np.random.Generator) -> np.ndarray:
    return rng.beta(*beta_shape(mu, tau2), size)


def simulate(c: OutletCounts, mean_a: float, mean_b: float, disp: dict, rng: np.random.Generator,
             hold: str = "concentration") -> OutletCounts:
    check_choice("hold", hold, HOLD)
    p = np.empty(len(c))
    p[~c.is_b] = _beta_draw(mean_a, _tau2_at(mean_a, "a", disp, hold), c.n_a, rng)
    p[c.is_b] = _beta_draw(mean_b, _tau2_at(mean_b, "b", disp, hold), c.n_b, rng)
    k = rng.binomial(c.n.astype(int), p).astype(float)
    return OutletCounts(c.outlet, k, c.n, c.is_b, c.label_a, c.label_b)


def _glmm_p(c: OutletCounts, seed: int) -> float:
    return binomial_glmm(c.k, c.n, c.is_b)["p_lrt"]


def tests(n_perm: int, wild_reps: int, names: tuple[str, ...] | None = None, glmm: bool = False) -> dict[str, Test]:
    every = {
        "permutation_pooled": lambda c, s: permutation_test(c, n_perm, s, "pooled")["p"],
        "permutation_mean": lambda c, s: permutation_test(c, n_perm, s, "mean")["p"],
        "studentized_pooled": lambda c, s: studentized_permutation_test(c, n_perm, s, "pooled")["p"],
        "studentized_mean": lambda c, s: studentized_permutation_test(c, n_perm, s, "mean")["p"],
        "cr2_pooled": lambda c, s: cr2_test(c, "pooled")["p"],
        "cr2_mean": lambda c, s: cr2_test(c, "mean")["p"],
        "wild_pooled": lambda c, s: wild_cluster_test(c, wild_reps, s)["p_wild"],
        "mann_whitney": lambda c, s: mann_whitney_shares(c)["p"],
        "betabinomial": lambda c, s: betabinomial_test(c)["p"],
    }
    if glmm or (names is not None and "glmm" in names):
        every["glmm"] = _glmm_p
    if names is None:
        return every
    unknown = [name for name in names if name not in every]
    if unknown:
        raise errors.unknown_tests(unknown, every)
    return {name: every[name] for name in names}


def scaled(disp: dict, scale_b: float) -> dict:
    if scale_b == 1:
        return disp
    tau2 = disp["tau2_b"] * scale_b
    return {**disp, "tau2_b": tau2, "conc_b": concentration(disp["mean_b"], tau2)}


def _simulated_p(c, disp, mu, which, sims, seed, hold, rng):
    for i in range(sims):
        d = simulate(c, mu, mu, disp, rng, hold)
        yield {name: f(d, seed + i) for name, f in which.items()}


def _count(c, disp, mu, which, sims, alpha, seed, hold, observed, tail_alphas, rng) -> dict[str, Counter]:
    counts = {"hits": Counter(), "undefined": Counter(), "below": Counter(), "defined": Counter(), "tails": Counter()}
    for ps in _simulated_p(c, disp, mu, which, sims, seed, hold, rng):
        for name, p in ps.items():
            if not defined(p):
                counts["undefined"][name] += 1
                continue
            counts["defined"][name] += 1
            counts["hits"][name] += p < alpha
            for a in tail_alphas:
                counts["tails"][(name, a)] += p < a
            if name in observed:
                counts["below"][name] += p <= observed[name] + TOL
    return counts


def _summary(which, counts, sims, observed, tail_alphas) -> dict:
    out = {}
    for name in which:
        r = counts["hits"][name] / sims
        out[f"size_{name}"] = r
        out[f"mcse_{name}"] = float(np.sqrt(r * (1 - r) / sims))
        if counts["undefined"][name]:
            out[f"undefined_{name}"] = counts["undefined"][name] / sims
    for name in which:
        for a in tail_alphas:
            out[f"size_{name}_{a:g}"] = counts["tails"][(name, a)] / sims
    for name, p_obs in observed.items():
        out[f"pcal_{name}"] = (1 + counts["below"][name]) / (1 + counts["defined"][name]) if defined(p_obs) else NAN
    return out


def rejection_rates(c: OutletCounts, which: dict, sims: int = 1000, alpha: float = 0.05, seed: int = 13,
                    null_mean: str = "all", hold: str = "concentration", observed: dict | None = None,
                    scale_b: float = 1.0, tail_alphas: tuple = ()) -> dict:
    """Rejection rate of every test in `which` over `sims` null datasets simulated under the observed design.

    The outlets keep their volumes; their true shares are drawn from a beta distribution per group, both with
    the mean `null_mean` and each with its group's own dispersion (times `scale_b` for group B). `observed`
    maps test names to observed p values, and gives each its calibrated p: the share of simulated p values (of
    those defined) at most the observed one."""
    check_choice("null_mean", null_mean, NULL_MEANS)
    check_choice("hold", hold, HOLD)
    observed = observed or {}
    stray = [name for name in observed if name not in which]
    if stray:
        raise errors.observed_not_simulated(stray)
    c = c.nonempty()
    sims = int(sims)
    if not c.testable() or sims <= 0:     # nothing to simulate: no rates, and no calibrated p
        return {}
    disp = scaled(group_dispersion(c), scale_b)
    mu = disp[f"mean_{null_mean}"]
    rng = np.random.default_rng(seed)
    counts = _count(c, disp, mu, which, sims, alpha, seed, hold, observed, tail_alphas, rng)
    out = {**disp, **_summary(which, counts, sims, observed, tail_alphas)}
    out.update(sims=sims, null_mean=mu, hold=hold, scale_b=scale_b)
    return out


def power_at(c: OutletCounts, d: float, test: Test, reps: int, alpha: float, rng: np.random.Generator, disp: dict,
             hold: str = "concentration") -> float:
    hits = 0
    for _ in range(int(reps)):
        sim = simulate(c, disp["mean_a"], disp["mean_a"] + d, disp, rng, hold)
        hits += test(sim, int(rng.integers(1 << 30))) < alpha
    return hits / int(reps)


def group_mde(c: OutletCounts, test: Test, alpha: float = 0.05, power: float = 0.8, reps: int = 200,
              step: float = 0.01, max_effect: float = 0.30, seed: int = 13, hold: str = "concentration") -> dict:
    c = c.nonempty()
    if not c.testable():
        return {"mde": NAN, "power_at_mde": NAN, "curve": []}
    disp = group_dispersion(c)
    rng = np.random.default_rng(seed)

    def weakest(d: float) -> float | None:
        powers = [power_at(c, s * d, test, reps, alpha, rng, disp, hold)
                  for s in (1, -1) if 0 < disp["mean_a"] + s * d < 1]
        return min(powers) if powers else None

    return scan_effects(weakest, power, step, max_effect)
