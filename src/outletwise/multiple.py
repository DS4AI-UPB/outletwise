from __future__ import annotations

from collections.abc import Callable

import numpy as np

__all__ = ["holm", "benjamini_hochberg"]


def _keeping_nan(p, adjust: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    out[ok] = adjust(p[ok])
    return out


def _holm(q: np.ndarray) -> np.ndarray:
    m = len(q)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(np.argsort(q, kind="stable")):
        running = max(running, (m - rank) * q[i])
        adj[i] = min(1.0, running)
    return adj


def _benjamini_hochberg(q: np.ndarray) -> np.ndarray:
    m = len(q)
    adj = np.empty(m)
    running = 1.0
    for rank, i in zip(range(m, 0, -1), np.argsort(q, kind="stable")[::-1]):
        running = min(running, q[i] * m / rank)
        adj[i] = running
    return adj


def holm(p) -> np.ndarray:
    return _keeping_nan(p, _holm)


def benjamini_hochberg(p) -> np.ndarray:
    return _keeping_nan(p, _benjamini_hochberg)
