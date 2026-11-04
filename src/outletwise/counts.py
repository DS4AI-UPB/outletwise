from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import errors
from .utils import NAN, check_choice, unique

__all__ = ["OutletCounts", "ClusterCounts", "STATISTICS"]

STATISTICS = ("pooled", "mean")


def _other_label(groups: pd.Series, group_b) -> str:
    others = [g for g in unique(groups) if g != group_b]
    return str(others[0]) if len(others) == 1 else f"not {group_b}"


def _check_columns(df: pd.DataFrame, columns) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise errors.columns_not_found(missing, df.columns)


@dataclass(frozen=True)
class OutletCounts:
    """
    Outlet-level counts of two groups of outlets.

    One entry per cluster (a hospital, school, field site, litter, news outlet, ...): its name, its number of
    units ``n`` (patients, students, seedlings, pups, articles, ...) and how many of them have the property
    ``k``; ``is_b`` marks group B. Every difference is group B minus group A. ``label_a`` and ``label_b`` name
    the groups in reports and figures. ``ClusterCounts`` is the same class.

    Examples
    --------
    >>> c = OutletCounts.from_arrays([20, 30, 10, 40], [100, 100, 50, 100], [0, 0, 1, 1])
    >>> round(c.mean_difference(), 2)
    0.05
    """

    outlet: np.ndarray
    k: np.ndarray
    n: np.ndarray
    is_b: np.ndarray
    label_a: str = "A"
    label_b: str = "B"

    @classmethod
    def from_frame(cls, df: pd.DataFrame, group_b, k: str = "k", n: str = "n", group: str = "group",
                   outlet: str = "outlet", cluster: str | None = None) -> OutletCounts:
        outlet = cluster or outlet
        _check_columns(df, (outlet, group, n, k))
        if not (df[group] == group_b).any():
            raise errors.unknown_group(group_b, unique(df[group]))
        d = df.sort_values(outlet, kind="stable")
        return cls(d[outlet].to_numpy(), d[k].to_numpy(float), d[n].to_numpy(float),
                   (d[group] == group_b).to_numpy(), _other_label(df[group], group_b), str(group_b))

    @classmethod
    def from_arrays(cls, k, n, is_b, outlet=None, label_a: str = "A", label_b: str = "B") -> OutletCounts:
        k, n, is_b = np.asarray(k, float), np.asarray(n, float), np.asarray(is_b, bool)
        names = np.asarray(outlet if outlet is not None else [f"o{i}" for i in range(len(k))])
        lengths = {"k": len(k), "n": len(n), "is_b": len(is_b), "outlet": len(names)}
        if len(set(lengths.values())) > 1:
            raise errors.length_mismatch(lengths)
        return cls(names, k, n, is_b, label_a, label_b)

    def __len__(self) -> int:
        return len(self.k)

    def take(self, index) -> OutletCounts:
        return replace(self, outlet=self.outlet[index], k=self.k[index], n=self.n[index], is_b=self.is_b[index])

    def keep(self, mask) -> OutletCounts:
        return self.take(np.asarray(mask, bool))

    def at_least(self, min_n: float) -> OutletCounts:
        return self.keep(self.n >= min_n)

    def without(self, outlet) -> OutletCounts:
        drop = self.outlet == outlet
        if not drop.any():
            raise errors.unknown_outlet(outlet)
        return self.keep(~drop)

    def nonempty(self) -> OutletCounts:
        return self.keep(self.n > 0)

    def group(self, b: bool) -> OutletCounts:
        return self.keep(self.is_b == b)

    def label(self, b: bool) -> str:
        return self.label_b if b else self.label_a

    @property
    def shares(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.k / self.n

    @property
    def n_a(self) -> int:
        return int((~self.is_b).sum())

    @property
    def n_b(self) -> int:
        return int(self.is_b.sum())

    def testable(self, min_per_group: int = 2) -> bool:
        return self.n_a >= min_per_group and self.n_b >= min_per_group

    def pooled(self, b: bool) -> float:
        sel = self.is_b if b else ~self.is_b
        return float(self.k[sel].sum() / self.n[sel].sum()) if self.n[sel].sum() > 0 else NAN

    def pooled_difference(self) -> float:
        return self.pooled(True) - self.pooled(False)

    def mean(self, b: bool) -> float:
        sel = self.is_b if b else ~self.is_b
        return float(np.nanmean(self.shares[sel])) if np.any(self.n[sel] > 0) else NAN

    def mean_difference(self) -> float:
        s = self.shares
        return float(np.nanmean(s[self.is_b]) - np.nanmean(s[~self.is_b]))

    def statistic(self, kind: str = "pooled") -> float:
        check_choice("statistic", kind, STATISTICS)
        return self.pooled_difference() if kind == "pooled" else self.mean_difference()

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({"outlet": self.outlet, "group": np.where(self.is_b, self.label_b, self.label_a),
                             "n": self.n, "k": self.k, "share": self.shares})

    def analyze(self, **options):
        from .analysis import analyze
        return analyze(self, **options)

    def audit(self, path=None, **options) -> str | Path:
        from .audit import write_audit
        return write_audit(self, path, **options)

    def figures(self, outdir="outletwise_figures", **options) -> list[Path]:
        from .plot import figures
        return figures(self, outdir, **options)


ClusterCounts = OutletCounts
