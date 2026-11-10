from __future__ import annotations

import itertools
from collections.abc import Iterator
from math import comb

import numpy as np

from . import errors
from .counts import STATISTICS
from .statistics import columns, t_from_sums
from .utils import NAN, TOL, check_choice

__all__ = ["MAX_EXACT", "exact_assignments", "exact_studentized_p"]

MAX_EXACT = 100_000_000
CHUNK = 2_000_000


def exact_assignments(m: int, mb: int) -> int:
    return comb(int(m), int(mb))


def _subset_sums(cols: np.ndarray, size: int) -> np.ndarray:
    if size == 0:
        return np.zeros((1, cols.shape[1]))
    idx = np.array(list(itertools.combinations(range(cols.shape[0]), size)), dtype=np.int32)
    return cols[idx].sum(axis=1)


def _assignment_sums(cols: np.ndarray, mb: int, chunk: int) -> Iterator[np.ndarray]:
    """Column sums over group B for every way of drawing mb rows into B, in chunks of about `chunk` rows.

    Meet in the middle: the rows are split into two halves, the sums of every subset of each half are computed
    once, and each assignment is a subset of j rows of the first half combined with one of mb - j rows of the
    second, so C(m, mb) sums cost about 2 C(m/2, mb/2) subset sums and one addition each."""
    first, second = cols[: len(cols) // 2], cols[len(cols) // 2:]
    for j in range(mb + 1):
        r = mb - j
        if j > len(first) or r > len(second):
            continue
        S1, S2 = _subset_sums(first, j), _subset_sums(second, r)
        step = max(1, chunk // len(S2))
        for a in range(0, len(S1), step):
            yield (S1[a: a + step, None, :] + S2[None, :, :]).reshape(-1, cols.shape[1])


def _t(SB: np.ndarray, total: np.ndarray, mb: int, ma: int, statistic: str) -> np.ndarray:
    return t_from_sums(SB, total - SB, mb, ma, statistic)[0]


def exact_studentized_p(k, n, is_b, statistic: str = "mean", max_assignments: int = MAX_EXACT,
                        chunk: int = CHUNK) -> dict:
    """Exact two-sided p of the studentized difference between group B (``is_b``) and group A.

    The p value is the share of all C(m, m_b) assignments of the labels whose |t| is at least the observed one;
    assignments with an undefined t are left out, as in the Monte Carlo test. Returns t (observed), p, and the
    number of assignments used."""
    check_choice("statistic", statistic, STATISTICS)
    k, n, is_b = np.asarray(k, float), np.asarray(n, float), np.asarray(is_b, bool)
    m, mb = len(k), int(is_b.sum())
    ma = m - mb
    if min(ma, mb) < 2:                                   # no spread within a group: t is undefined throughout
        return {"t": NAN, "p": NAN, "assignments": 0}
    expected = exact_assignments(m, mb)
    if expected > max_assignments:
        raise errors.too_many_assignments(expected, max_assignments)
    cols = columns(k, n, statistic)
    total = cols.sum(axis=0)
    t_obs = float(_t(cols[is_b].sum(axis=0)[None, :], total, mb, ma, statistic)[0])
    hits = valid = seen = 0
    for SB in _assignment_sums(cols, mb, chunk):
        t = _t(SB, total, mb, ma, statistic)
        ok = ~np.isnan(t)
        valid += int(ok.sum())
        hits += int(np.sum(np.abs(t[ok]) >= abs(t_obs) - TOL))
        seen += len(t)
    assert seen == expected, (seen, expected)
    return {"t": t_obs, "p": hits / valid if valid else NAN, "assignments": valid}
