from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Iterable, Sequence

import numpy as np

from . import errors

NAN = float("nan")
INF = float("inf")
TOL = 1e-12
STEP_TOL = 1e-9


def is_nan(v) -> bool:
    return isinstance(v, (float, np.floating)) and math.isnan(v)


def defined(*values) -> bool:
    return all(v is not None and not is_nan(v) for v in values)


def check_choice(name: str, value, choices: Sequence) -> None:
    if value not in choices:
        raise errors.invalid_choice(name, value, choices)


def require(module: str, feature: str, install: str):
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise errors.missing_dependency(feature, install) from e


def undefined(keys: Iterable[str], **known) -> dict:
    return {**dict.fromkeys(keys, NAN), **known}


def plural(noun: str, n: int = 2) -> str:
    if n == 1:
        return noun
    if noun.endswith(("s", "x", "ch", "sh")):
        return noun + "es"
    if noun.endswith("y") and noun[-2:-1] not in "aeiou":
        return noun[:-1] + "ies"
    return noun + "s"


def counted(n, noun: str) -> str:
    return f"{int(n):,} {plural(noun, int(n))}"


def unique(values: Iterable) -> list:
    return list(dict.fromkeys(values))


def quantile_interval(values, level: float) -> tuple[float, float]:
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if not len(v):
        return (NAN, NAN)
    tail = (1 - level) / 2
    lo, hi = np.quantile(v, [tail, 1 - tail])
    return (float(lo), float(hi))


def hessian(f: Callable, x: np.ndarray, h: float = 1e-4) -> np.ndarray:
    k = len(x)
    H = np.zeros((k, k))
    E = np.eye(k) * h
    for i in range(k):
        for j in range(i, k):
            H[i, j] = H[j, i] = (f(x + E[i] + E[j]) - f(x + E[i] - E[j]) - f(x - E[i] + E[j])
                                 + f(x - E[i] - E[j])) / (4 * h * h)
    return H


def scan_effects(power_at: Callable[[float], float | None], target: float, step: float, max_effect: float) -> dict:
    """Smallest effect on the grid step, 2 step, ... whose power reaches `target`.

    `power_at(d)` returns the power at d, or None when d cannot be simulated (the scan stops there). The result
    keeps every power computed on the way, as ``curve``."""
    curve = []
    d = step
    while d <= max_effect + STEP_TOL:
        power = power_at(d)
        if power is None:
            break
        curve.append((round(d, 3), power))
        if power >= target:
            return {"mde": round(d, 3), "power_at_mde": round(power, 3), "curve": curve}
        d += step
    return {"mde": INF, "power_at_mde": NAN, "curve": curve}
