from __future__ import annotations

import numpy as np

from .utils import NAN, TOL

__all__ = ["label_permutations", "permutation_p"]


def label_permutations(n_perm: int, m: int, nb: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    order = np.argsort(rng.random((int(n_perm), m)), axis=1)
    P = np.zeros((int(n_perm), m), dtype=bool)
    np.put_along_axis(P, order[:, :nb], True, axis=1)
    return P


def permutation_p(null: np.ndarray, obs: float, greater: bool = False, tol: float = TOL) -> float:
    if np.isnan(obs):
        return NAN
    null = np.asarray(null, float)
    null = null[~np.isnan(null)]
    extreme = null >= obs - tol if greater else np.abs(null) >= abs(obs) - tol
    return float((1 + np.sum(extreme)) / (1 + len(null)))
