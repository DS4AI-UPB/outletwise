from __future__ import annotations

import numpy as np
from scipy import optimize, stats
from scipy.special import expit, gammaln

from .utils import NAN, defined, hessian

__all__ = ["binomial_glmm"]

_X, _W = np.polynomial.hermite.hermgauss(25)
NEWTON_STEPS, NEWTON_TOL = 50, 1e-10
Z95 = 1.96
LOGISTIC_VARIANCE = np.pi**2 / 3
NELDER_MEAD = {"xatol": 1e-7, "fatol": 1e-9, "maxiter": 4000}
RESULT_KEYS = ("odds_ratio", "ci_low", "ci_high", "p_wald", "p_lrt", "sigma", "icc_latent")
FIT_KEYS = ("intercept", "log_odds_ratio", "se")


def _log_binom(k, n, eta):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + k * eta - n * np.logaddexp(0, eta)


def _mode(k, n, eta0, s) -> np.ndarray:
    u = np.zeros_like(k, dtype=float)
    for _ in range(NEWTON_STEPS):
        p = expit(eta0 + u)
        step = (k - n * p - u / s**2) / (n * p * (1 - p) + 1 / s**2)
        u += step
        if np.max(np.abs(step)) < NEWTON_TOL:
            break
    return u


def _marginal_loglik(params: np.ndarray, k: np.ndarray, n: np.ndarray, x: np.ndarray) -> float:
    """Log likelihood with the outlet intercepts integrated out by adaptive Gauss-Hermite quadrature.

    The nodes of each outlet are centred on the mode of its intercept (Newton steps) and scaled by the curvature
    there, so 25 nodes are accurate even for outlets with thousands of units."""
    a, b, log_s = params
    s = np.exp(log_s)
    eta0 = a + b * x
    u = _mode(k, n, eta0, s)
    p = expit(eta0 + u)
    scale = np.sqrt(2 / (n * p * (1 - p) + 1 / s**2))
    nodes = u[:, None] + scale[:, None] * _X[None, :]
    g = _log_binom(k[:, None], n[:, None], eta0[:, None] + nodes) + stats.norm.logpdf(nodes, scale=s)
    top = g.max(1, keepdims=True)
    log_li = np.log(scale) + np.log(np.sum(_W[None, :] * np.exp(g + _X[None, :] ** 2 - top), 1))
    return float(np.sum(log_li + g.max(1)))


def _fit(k, n, x, with_b: bool):
    pooled = np.clip(k.sum() / n.sum(), 1e-6, 1 - 1e-6)
    start = np.array([np.log(pooled / (1 - pooled)), 0.0, np.log(0.5)])

    def nll(theta):
        params = theta if with_b else np.array([theta[0], 0.0, theta[2]])
        return -_marginal_loglik(params, k, n, x)

    res = optimize.minimize(nll, start, method="Nelder-Mead", options=NELDER_MEAD)
    return optimize.minimize(nll, res.x, method="BFGS")


def _slope_se(k, n, x, theta) -> float:
    H = hessian(lambda t: -_marginal_loglik(t, k, n, x), theta)
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return NAN
    return float(np.sqrt(cov[1, 1])) if cov[1, 1] > 0 else NAN


def _wald(b: float, se: float) -> dict:
    if not defined(se):
        return {"ci_low": NAN, "ci_high": NAN, "p_wald": NAN}
    return {"ci_low": float(np.exp(b - Z95 * se)), "ci_high": float(np.exp(b + Z95 * se)),
            "p_wald": float(2 * stats.norm.sf(abs(b / se))) if se > 0 else NAN}


def binomial_glmm(k, n, is_b) -> dict:
    k, n, x = np.asarray(k, float), np.asarray(n, float), np.asarray(is_b, float)
    keep = n > 0
    k, n, x = k[keep], n[keep], x[keep]
    out = {**dict.fromkeys(RESULT_KEYS, NAN), "outlets": int(keep.sum()), **dict.fromkeys(FIT_KEYS, NAN),
           "converged": False}
    if x.sum() < 2 or (1 - x).sum() < 2:
        return out
    full, null = _fit(k, n, x, True), _fit(k, n, x, False)
    a, b, log_s = full.x
    se = _slope_se(k, n, x, full.x)
    s = float(np.exp(log_s))
    out.update(intercept=float(a), log_odds_ratio=float(b), se=se, odds_ratio=float(np.exp(b)), **_wald(b, se),
               p_lrt=float(stats.chi2.sf(max(0.0, 2 * (null.fun - full.fun)), 1)), sigma=s,
               icc_latent=s**2 / (s**2 + LOGISTIC_VARIANCE), converged=bool(full.success or full.fun <= null.fun))
    return out
