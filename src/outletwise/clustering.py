from __future__ import annotations

import numpy as np

from .counts import OutletCounts
from .dispersion import group_dispersion
from .outlet_level import shift_interval
from .utils import NAN, defined, quantile_interval

__all__ = ["icc_binary", "design_effect", "diagnostics", "variance_partition"]

INTERVALS = ("share", "balanced", "std")


def icc_binary(k, n) -> float:
    k, n = np.asarray(k, float), np.asarray(n, float)
    keep = n > 0
    k, n = k[keep], n[keep]
    J, N = len(n), n.sum()
    if J < 2 or N <= J:
        return NAN
    p = k / n
    pbar = k.sum() / N
    msb = np.sum(n * (p - pbar) ** 2) / (J - 1)
    msw = np.sum(n * p * (1 - p)) / (N - J)
    n0 = (N - np.sum(n**2) / N) / (J - 1)
    denom = msb + (n0 - 1) * msw
    return float((msb - msw) / denom) if denom > 0 else NAN


def design_effect(n, icc: float) -> float:
    n = np.asarray(n, float)
    n = n[n > 0]
    if not len(n) or not defined(icc):
        return NAN
    return float(1 + (np.sum(n**2) / n.sum() - 1) * icc)


def _within_group_icc(c: OutletCounts) -> float:
    within = [(len(g), icc_binary(g.k, g.n)) for g in (c.group(False), c.group(True)) if len(g) >= 2]
    within = [(w, v) for w, v in within if defined(v)]
    return sum(w * v for w, v in within) / sum(w for w, _ in within) if within else NAN


def diagnostics(c: OutletCounts) -> dict:
    c = c.nonempty()
    icc = _within_group_icc(c)
    deff = design_effect(c.n, icc)
    units = float(c.n.sum())
    return {"units": units, "outlets": len(c), "icc": icc, "design_effect": deff,
            "effective_units": units / deff if defined(deff) and deff > 0 else NAN}


def _share_at(x: float, p: float, w: float) -> float:
    between = p * (1 - p) * x**2
    return between / (between + w) if between + w > 0 else NAN


def _partition(c: OutletCounts) -> dict:
    d = group_dispersion(c)
    s = c.shares
    sb, sa = s[c.is_b], s[~c.is_b]
    diff = d["mean_b"] - d["mean_a"]
    d2 = max(diff**2 - np.var(sb, ddof=1) / len(sb) - np.var(sa, ddof=1) / len(sa), 0.0)
    pi = c.n_b / len(c)
    between = pi * (1 - pi) * d2
    within = pi * d["tau2_b"] + (1 - pi) * d["tau2_a"]
    bal_within = (d["tau2_a"] + d["tau2_b"]) / 2
    return {
        "between": between, "within": within, "pi": pi, "bal_within": bal_within, "tau2_a": d["tau2_a"],
        "tau2_b": d["tau2_b"], "share": between / (between + within) if between + within > 0 else NAN,
        "balanced": 0.25 * d2 / (0.25 * d2 + bal_within) if d2 + bal_within > 0 else NAN,
        "std": float(np.sign(diff) * np.sqrt(d2 / bal_within)) if bal_within > 0 else NAN,
    }


def _bootstrap(c: OutletCounts, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ib, ia = np.flatnonzero(c.is_b), np.flatnonzero(~c.is_b)
    rows = []
    for _ in range(int(n_boot)):
        part = _partition(c.take(np.r_[rng.choice(ib, len(ib)), rng.choice(ia, len(ia))]))
        rows.append([part[key] for key in INTERVALS])
    return np.asarray(rows, float).reshape(-1, len(INTERVALS))


def _inverted(d_lo: float, d_hi: float, part: dict) -> dict:
    if not defined(d_lo, d_hi):
        return dict.fromkeys(INTERVALS, (NAN, NAN))
    near = 0.0 if d_lo <= 0 <= d_hi else min(abs(d_lo), abs(d_hi))
    far = max(abs(d_lo), abs(d_hi))
    pi, within, bal = part["pi"], part["within"], part["bal_within"]
    return {
        "share": (_share_at(near, pi, within), _share_at(far, pi, within)),
        "balanced": (_share_at(near, 0.5, bal), _share_at(far, 0.5, bal)),
        "std": (d_lo / np.sqrt(bal), d_hi / np.sqrt(bal)) if bal > 0 else (NAN, NAN),
    }


def _with_intervals(name: str, estimate: float, inverted: tuple, boot: tuple) -> dict:
    return {name: estimate, f"{name}_low": float(inverted[0]), f"{name}_high": float(inverted[1]),
            f"{name}_boot_low": float(boot[0]), f"{name}_boot_high": float(boot[1])}


def variance_partition(c: OutletCounts, n_boot: int = 2000, seed: int = 13, level: float = 0.95,
                       n_perm: int = 2000) -> dict:
    """How much of the variation of the outlets' true shares the group accounts for.

    ``group_share`` splits the between-outlet variance into the part between the groups and the part within
    them, at the observed group sizes; ``group_share_balanced`` does so as if the groups were of equal size, and
    ``standardized_difference`` is the difference in units of the within-group spread. Each comes with the
    interval implied by the studentized interval of the difference (``_low``, ``_high``) and a percentile
    bootstrap interval (``_boot_low``, ``_boot_high``)."""
    c = c.nonempty()
    out = {"outlets_a": c.n_a, "outlets_b": c.n_b}
    if not c.testable():
        return out
    part = _partition(c)
    boot = _bootstrap(c, n_boot, seed)
    d_lo, d_hi = shift_interval(c, n_perm, seed, level, studentized=True)
    inverted = _inverted(d_lo, d_hi, part)
    booted = {key: quantile_interval(boot[:, j], level) for j, key in enumerate(INTERVALS)}
    out.update(between_groups=part["between"], between_outlets_within=part["within"])
    for name, key in (("group_share", "share"), ("group_share_balanced", "balanced"),
                      ("standardized_difference", "std")):
        out.update(_with_intervals(name, part[key], inverted[key], booted[key]))
    out.update(difference_low=float(d_lo), difference_high=float(d_hi), tau2_a=part["tau2_a"], tau2_b=part["tau2_b"],
               sd_between_outlets_a=float(np.sqrt(part["tau2_a"])),
               sd_between_outlets_b=float(np.sqrt(part["tau2_b"])))
    return out
