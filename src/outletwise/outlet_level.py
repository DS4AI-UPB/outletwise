from __future__ import annotations

from functools import partial

import numpy as np
from scipy import stats

from .counts import STATISTICS, OutletCounts
from .effects import mann_whitney
from .exact import MAX_EXACT, exact_assignments, exact_studentized_p
from .permutation import label_permutations, permutation_p
from .statistics import mean_differences, observed_t, ratio_difference, studentized, t_ratio
from .utils import NAN, check_choice, quantile_interval, undefined

__all__ = ["OutletCounts", "STATISTICS", "permutation_test", "bootstrap_interval", "mann_whitney_shares",
           "wild_cluster_test", "shift_interval", "studentized_permutation_test", "studentized_permutation_values",
           "cr2_test"]

WORKING = ("group", "common")
SHIFT_REACH = 2.0
WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])

_studentized = studentized


def _outlet_counts(c: OutletCounts) -> dict:
    return {"outlets_a": c.n_a, "outlets_b": c.n_b}


def _permutation_differences(c: OutletCounts, P: np.ndarray, statistic: str) -> tuple[float, np.ndarray]:
    k, n, b = c.k, c.n, c.is_b
    if statistic == "pooled":
        observed = ratio_difference(k[b].sum(), n[b].sum(), k[~b].sum(), n[~b].sum())
        return observed, ratio_difference(P @ k, P @ n, (~P) @ k, (~P) @ n)
    s = k / n
    return s[b].mean() - s[~b].mean(), mean_differences(P, s, c.n_b)


def permutation_test(c: OutletCounts, n_perm: int = 10_000, seed: int = 13, statistic: str = "pooled") -> dict:
    check_choice("statistic", statistic, STATISTICS)
    c = c.nonempty()
    out = undefined(("diff", "p"), **_outlet_counts(c), permutations=0)
    if not c.testable():
        return out
    P = label_permutations(n_perm, len(c), c.n_b, seed)
    observed, null = _permutation_differences(c, P, statistic)
    out.update(diff=float(observed), p=permutation_p(null, observed), permutations=int(np.sum(~np.isnan(null))))
    return out


def _resampled_differences(c: OutletCounts, sb: np.ndarray, sa: np.ndarray, statistic: str) -> np.ndarray:
    if statistic == "pooled":
        return ratio_difference(c.k[sb].sum(1), c.n[sb].sum(1), c.k[sa].sum(1), c.n[sa].sum(1))
    s = c.shares
    return s[sb].mean(1) - s[sa].mean(1)


def bootstrap_interval(c: OutletCounts, n_boot: int = 2000, seed: int = 13, level: float = 0.95,
                       statistic: str = "pooled") -> tuple[float, float]:
    check_choice("statistic", statistic, STATISTICS)
    c = c.nonempty()
    if not c.testable():
        return (NAN, NAN)
    ib, ia = np.flatnonzero(c.is_b), np.flatnonzero(~c.is_b)
    rng = np.random.default_rng(seed)
    sb = rng.choice(ib, size=(int(n_boot), len(ib)), replace=True)
    sa = rng.choice(ia, size=(int(n_boot), len(ia)), replace=True)
    return quantile_interval(_resampled_differences(c, sb, sa, statistic), level)


def mann_whitney_shares(c: OutletCounts) -> dict:
    c = c.nonempty()
    out = {**_outlet_counts(c), **undefined(("median_a", "median_b", "r", "p"))}
    if not c.testable():
        return out
    s = c.shares
    res = mann_whitney(s[c.is_b], s[~c.is_b])
    out.update(median_a=float(np.median(s[~c.is_b])), median_b=float(np.median(s[c.is_b])), r=res["r"], p=res["p"])
    return out


def _cr1_t(S, n, is_b):
    S = np.atleast_2d(S)
    Nb, Na = n[is_b].sum(), n[~is_b].sum()
    pb, pa = S[:, is_b].sum(1) / Nb, S[:, ~is_b].sum(1) / Na
    beta = pb - pa
    e = S - np.where(is_b, pb[:, None], pa[:, None]) * n
    G, N = len(n), n.sum()
    correction = G / (G - 1) * (N - 1) / (N - 2)
    var = correction * ((e[:, is_b] ** 2).sum(1) / Nb**2 + (e[:, ~is_b] ** 2).sum(1) / Na**2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return beta, beta / np.sqrt(var)


def _wild_t(c: OutletCounts, reps: int, seed: int) -> np.ndarray:
    p0 = c.k.sum() / c.n.sum()
    resid = c.k - c.n * p0
    rng = np.random.default_rng(seed)
    w = rng.choice(WEBB, size=(int(reps), len(c)))
    _, t_star = _cr1_t(c.n * p0 + w * resid, c.n, c.is_b)
    return t_star[np.isfinite(t_star)]


def wild_cluster_test(c: OutletCounts, reps: int = 9999, seed: int = 13) -> dict:
    c = c.nonempty()
    out = undefined(("diff", "t", "p_wild"), reps=0)
    if not c.testable():
        return out
    beta, t = _cr1_t(c.k, c.n, c.is_b)
    t_star = _wild_t(c, reps, seed)
    out.update(diff=float(beta[0]), t=float(t[0]), p_wild=permutation_p(t_star, t[0], tol=0.0), reps=int(len(t_star)))
    return out


def _shifted_p(s: np.ndarray, b: np.ndarray, P: np.ndarray, is_studentized: bool, d: float) -> float:
    x = s - d * b
    if is_studentized:
        observed, _, null = studentized(x, np.ones(len(x)), b, P, "mean")
    else:
        observed, null = x[b].mean() - x[~b].mean(), mean_differences(P, x, int(b.sum()))
    return permutation_p(null, observed)


def _bound(p_at, estimate: float, direction: int, alpha: float, iterations: int) -> float:
    inside, outside = estimate, estimate + direction * SHIFT_REACH
    if p_at(outside) > alpha:
        return NAN
    for _ in range(iterations):
        mid = (inside + outside) / 2
        if p_at(mid) > alpha:
            inside = mid
        else:
            outside = mid
    return float(inside)


def shift_interval(c: OutletCounts, n_perm: int = 2000, seed: int = 13, level: float = 0.95, iterations: int = 30,
                   studentized: bool = False) -> tuple[float, float]:
    c = c.nonempty()
    if not c.testable():
        return (NAN, NAN)
    s, b = c.shares, c.is_b
    P = label_permutations(n_perm, len(s), c.n_b, seed)
    p_at = partial(_shifted_p, s, b, P, studentized)
    estimate = float(s[b].mean() - s[~b].mean())
    alpha = 1 - level
    return (_bound(p_at, estimate, -1, alpha, iterations), _bound(p_at, estimate, +1, alpha, iterations))


def _exact_result(c: OutletCounts, statistic: str, max_exact: int) -> dict:
    _, se = observed_t(c.k, c.n, c.is_b, statistic)
    res = exact_studentized_p(c.k, c.n, c.is_b, statistic, max_exact)
    return {"diff": float(c.statistic(statistic)), "se": float(se), "t": res["t"], "p": float(res["p"]),
            "permutations": res["assignments"], "exact": True}


def _sampled_result(c: OutletCounts, statistic: str, n_perm: int, seed: int) -> dict:
    P = label_permutations(n_perm, len(c), c.n_b, seed)
    t_obs, se, t_null = studentized(c.k, c.n, c.is_b, P, statistic)
    t_null = t_null[~np.isnan(t_null)]
    return {"diff": float(c.statistic(statistic)), "se": float(se), "t": float(t_obs),
            "p": float(permutation_p(t_null, t_obs)), "permutations": int(len(t_null))}


def studentized_permutation_test(c: OutletCounts, n_perm: int = 10_000, seed: int = 13, statistic: str = "pooled",
                                 exact: bool = False, max_exact: int = MAX_EXACT) -> dict:
    """Two-sided permutation p of the studentized difference between the groups, labels permuted across outlets.

    With ``exact=True`` the p value runs over every assignment of the group labels whenever their number,
    C(m, m_b), is at most ``max_exact``, and over ``n_perm`` random permutations otherwise. The result says
    which: ``exact`` (bool) and ``permutations`` (the number of assignments or permutations)."""
    check_choice("statistic", statistic, STATISTICS)
    c = c.nonempty()
    out = undefined(("diff", "se", "t", "p"), **_outlet_counts(c), permutations=0, exact=False)
    if not c.testable():
        return out
    if exact and exact_assignments(len(c), c.n_b) <= max_exact:
        out.update(_exact_result(c, statistic, max_exact))
    else:
        out.update(_sampled_result(c, statistic, n_perm, seed))
    return out


def studentized_permutation_values(x, is_b, n_perm: int = 10_000, seed: int = 13, exact: bool = False,
                                   max_exact: int = MAX_EXACT) -> dict:
    x, is_b = np.asarray(x, float), np.asarray(is_b, bool)
    keep = ~np.isnan(x)
    c = OutletCounts.from_arrays(x[keep], np.ones(keep.sum()), is_b[keep])
    return studentized_permutation_test(c, n_perm, seed, statistic="mean", exact=exact, max_exact=max_exact)


def _working_variance(e: np.ndarray, w: np.ndarray, is_b: np.ndarray, working: str) -> np.ndarray:
    common = np.full(len(e), np.sum(w * e**2) / (len(e) - 2))
    if working == "common":
        return common
    sig = np.empty(len(e))
    for sel in (is_b, ~is_b):
        sig[sel] = np.sum(w[sel] * e[sel] ** 2) / (sel.sum() - 1)
    return sig if np.all(sig > 0) else common


def _cr2_weights(X, w, bread, phi) -> tuple[np.ndarray, np.ndarray]:
    H = X @ bread @ X.T * w[None, :]
    I_H = np.eye(len(w)) - H
    omega = I_H @ np.diag(phi) @ I_H.T
    om = np.clip(np.diag(omega), 1e-300, None)
    return (bread @ X.T)[1] * w * np.sqrt(phi / om), omega


def _satterthwaite(g: np.ndarray, omega: np.ndarray) -> float:
    DO = np.diag(g**2) @ omega
    DODO = np.trace(DO @ DO)
    return float(np.trace(DO) ** 2 / DODO) if DODO > 0 else NAN


def _t_p(t: float, df: float) -> float:
    if np.isfinite(df):
        return float(2 * stats.t.sf(abs(t), df))
    return 1.0 if t == 0 else NAN


def cr2_test(c: OutletCounts, statistic: str = "pooled", working: str = "group") -> dict:
    """Wald test of the difference with the bias-reduced (CR2) cluster-robust variance, one outlet per cluster.

    Outlets are weighted by volume (``"pooled"``) or equally (``"mean"``); the working model has a variance per
    group (``"group"``) or a common one. The degrees of freedom are Bell and McCaffrey's Satterthwaite
    approximation, so with ``"mean"`` and ``"group"`` this is Welch's test."""
    check_choice("statistic", statistic, STATISTICS)
    check_choice("working", working, WORKING)
    c = c.nonempty()
    out = undefined(("diff", "se", "df", "t", "p"))
    if not c.testable():
        return out
    y = c.shares
    w = c.n.astype(float) if statistic == "pooled" else np.ones(len(c))
    X = np.column_stack([np.ones(len(c)), c.is_b.astype(float)])
    bread = np.linalg.inv(X.T @ (w[:, None] * X))
    beta = bread @ X.T @ (w * y)
    e = y - X @ beta
    g, omega = _cr2_weights(X, w, bread, _working_variance(e, w, c.is_b, working) / w)
    t, se = t_ratio(beta[1], float(np.sum(g**2 * e**2)))
    df = _satterthwaite(g, omega)
    out.update(diff=float(beta[1]), se=float(se), df=df, t=float(t), p=_t_p(float(t), df))
    return out
