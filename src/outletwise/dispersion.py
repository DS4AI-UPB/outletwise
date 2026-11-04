from __future__ import annotations

import numpy as np

from .utils import NAN, defined

__all__ = ["MIN_TAU2", "between_variance", "concentration", "beta_shape", "variance_at", "group_dispersion"]

MIN_TAU2 = 1e-6
MU_CLIP = 1e-4
TAU2_CAP = 0.999


def _clip(mu: float, clip: float) -> float:
    return float(np.clip(mu, clip, 1 - clip))


def between_variance(s: np.ndarray, n: np.ndarray) -> float:
    if len(s) < 2:
        return NAN
    within = float(np.mean(s * (1 - s) / np.maximum(n - 1, 1)))
    return max(float(np.var(s, ddof=1)) - within, MIN_TAU2)


def concentration(mu: float, tau2: float, cap: float = TAU2_CAP, clip: float = MU_CLIP) -> float:
    if not defined(mu, tau2):
        return NAN
    mu = _clip(mu, clip)
    return mu * (1 - mu) / min(tau2, mu * (1 - mu) * cap) - 1


def beta_shape(mu: float, tau2: float, cap: float = TAU2_CAP, clip: float = MU_CLIP) -> tuple[float, float]:
    mu = _clip(mu, clip)
    conc = concentration(mu, tau2, cap, clip)
    return mu * conc, (1 - mu) * conc


def variance_at(mu: float, conc: float, clip: float = MU_CLIP) -> float:
    mu = _clip(mu, clip)
    return mu * (1 - mu) / (1 + conc)


def _one_group(c, b: bool) -> dict:
    sel = c.is_b if b else ~c.is_b
    s, n = c.shares[sel], c.n[sel]
    mu = float(np.mean(s)) if len(s) else NAN
    tau2 = between_variance(s, n)
    return {"mean": mu, "tau2": tau2, "conc": concentration(mu, tau2), "outlets": int(sel.sum())}


def group_dispersion(c) -> dict:
    """Mean outlet share and method-of-moments between-outlet variance of the true shares, per group."""
    c = c.nonempty()
    out = {}
    for name, b in (("a", False), ("b", True)):
        out.update({f"{key}_{name}": value for key, value in _one_group(c, b).items()})
    s = c.shares
    out["mean_all"] = float(np.mean(s)) if len(s) else NAN
    return out
