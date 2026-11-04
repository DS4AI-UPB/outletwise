from __future__ import annotations

import numpy as np
from scipy import optimize, stats
from scipy.special import betaln, expit, logit

from .counts import OutletCounts
from .dispersion import between_variance, concentration
from .utils import NAN, TOL, defined, hessian, undefined

__all__ = ["fit_group", "betabinomial_test", "betabinomial_bootstrap_test"]

LOGIT_BOUND = 12.0
LOG_PHI_BOUNDS = (np.log(1e-3), np.log(1e7))
START_CLIP, START_TAU2, MIN_PHI, POOLED_CLIP = 1e-3, 1e-3, 1e-2, 1e-4
TEST_KEYS = ("diff", "ci_low", "ci_high", "p", "p_wald", "mu_a", "mu_b", "phi_a", "phi_b", "icc_a", "icc_b")


def _loglik(k, n, mu, phi) -> float:
    a, b = mu * phi, (1 - mu) * phi
    return float(np.sum(betaln(k + a, n - k + b) - betaln(a, b)))


def _start(k, n) -> tuple[float, float]:
    s = k / n
    mu = float(np.clip(np.mean(s), START_CLIP, 1 - START_CLIP))
    tau2 = between_variance(s, n) if len(s) > 1 else START_TAU2
    return float(logit(mu)), float(np.log(max(concentration(mu, tau2), MIN_PHI)))


def _logit_variance(nll, x) -> float:
    H = hessian(nll, x)
    try:
        inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return NAN
    return float(inv[0, 0]) if inv[0, 0] > 0 and np.all(np.linalg.eigvalsh(H) > 0) else NAN


def fit_group(k, n) -> dict:
    k, n = np.asarray(k, float), np.asarray(n, float)

    def nll(t):
        return -_loglik(k, n, expit(t[0]), np.exp(t[1]))

    res = optimize.minimize(nll, np.array(_start(k, n)), method="L-BFGS-B",
                            bounds=[(-LOGIT_BOUND, LOGIT_BOUND), LOG_PHI_BOUNDS])
    mu = float(expit(res.x[0]))
    return {"mu": mu, "phi": float(np.exp(res.x[1])), "loglik": -float(res.fun),
            "var_mu": _logit_variance(nll, res.x) * (mu * (1 - mu)) ** 2, "converged": bool(res.success)}


def _fit_null(k, n, is_b, start_a: dict, start_b: dict) -> dict:
    ka, na, kb, nb = k[~is_b], n[~is_b], k[is_b], n[is_b]
    bounds = [(-LOGIT_BOUND, LOGIT_BOUND), LOG_PHI_BOUNDS, LOG_PHI_BOUNDS]

    def nll(t):
        mu = expit(t[0])
        return -(_loglik(ka, na, mu, np.exp(t[1])) + _loglik(kb, nb, mu, np.exp(t[2])))

    pooled = float(np.clip(k.sum() / n.sum(), POOLED_CLIP, 1 - POOLED_CLIP))
    x0 = np.array([logit(pooled), np.log(start_a["phi"]), np.log(start_b["phi"])])
    x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])
    res = optimize.minimize(nll, x0, method="L-BFGS-B", bounds=bounds)
    return {"loglik": -float(res.fun), "mu": float(expit(res.x[0])), "phi_a": float(np.exp(res.x[1])),
            "phi_b": float(np.exp(res.x[2]))}


def _likelihood_ratio(k, n, is_b) -> tuple[float, dict, dict, dict]:
    fa, fb = fit_group(k[~is_b], n[~is_b]), fit_group(k[is_b], n[is_b])
    null = _fit_null(k, n, is_b, fa, fb)
    return max(0.0, 2 * (fa["loglik"] + fb["loglik"] - null["loglik"])), fa, fb, null


def _wald(diff: float, se: float, level: float) -> dict:
    if not (defined(se) and se > 0):
        return {}
    z = stats.norm.ppf(0.5 + level / 2)
    return {"ci_low": diff - z * se, "ci_high": diff + z * se, "p_wald": float(2 * stats.norm.sf(abs(diff) / se))}


def betabinomial_test(c: OutletCounts, level: float = 0.95) -> dict:
    """mu_b - mu_a with a Wald interval, and the likelihood-ratio test of equal means with a dispersion per group."""
    c = c.nonempty()
    out = undefined(TEST_KEYS)
    if not c.testable():
        return out
    lr, fa, fb, _ = _likelihood_ratio(c.k, c.n, c.is_b)
    diff = fb["mu"] - fa["mu"]
    out.update(diff=diff, p=float(stats.chi2.sf(lr, 1)), mu_a=fa["mu"], mu_b=fb["mu"], phi_a=fa["phi"],
               phi_b=fb["phi"], icc_a=1 / (1 + fa["phi"]), icc_b=1 / (1 + fb["phi"]))
    out.update(_wald(diff, float(np.sqrt(fa["var_mu"] + fb["var_mu"])), level))
    return out


def _constant_within_groups(ks, is_b) -> bool:
    return bool((ks[is_b] == ks[is_b][0]).all() and (ks[~is_b] == ks[~is_b][0]).all())


def betabinomial_bootstrap_test(c: OutletCounts, reps: int = 999, seed: int = 13) -> dict:
    """The likelihood-ratio test of mu_a = mu_b with a parametric bootstrap p, simulated from the null fit."""
    c = c.nonempty()
    out = undefined(("lr", "p_boot"), reps=0)
    if not c.testable():
        return out
    k, n, is_b = c.k, c.n, c.is_b
    lr, _, _, null = _likelihood_ratio(k, n, is_b)
    rng = np.random.default_rng(seed)
    phi = np.where(is_b, null["phi_b"], null["phi_a"])
    hits = done = 0
    for _ in range(int(reps)):
        p = rng.beta(null["mu"] * phi, (1 - null["mu"]) * phi)
        ks = rng.binomial(n.astype(np.int64), p).astype(float)
        if _constant_within_groups(ks, is_b):
            continue
        hits += _likelihood_ratio(ks, n, is_b)[0] >= lr - TOL
        done += 1
    out.update(lr=float(lr), p_boot=(1 + hits) / (1 + done) if done else NAN, reps=done)
    return out
