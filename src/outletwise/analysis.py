from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np
import pandas as pd

from . import errors
from .calibration import group_mde, rejection_rates
from .calibration import tests as candidate_tests
from .clustering import diagnostics, variance_partition
from .counts import STATISTICS, OutletCounts
from .dispersion import group_dispersion
from .exact import MAX_EXACT
from .outlet_level import bootstrap_interval, cr2_test, shift_interval, studentized_permutation_test
from .power import equivalence
from .utils import NAN, check_choice, defined, unique

__all__ = ["Settings", "Analysis", "analyze", "PRIMARY", "DEFAULT_TESTS"]

PRIMARY = {"mean": "studentized_mean", "pooled": "studentized_pooled"}
DEFAULT_TESTS = ("permutation_pooled", "permutation_mean", "studentized_mean", "cr2_mean", "mann_whitney")
MAD_SCALE = 1.4826


@dataclass(frozen=True)
class Settings:
    statistic: str = "mean"
    alpha: float = 0.05
    level: float = 0.95
    n_perm: int = 9999
    exact: bool = False
    max_exact: int = MAX_EXACT
    sims: int = 1000
    sim_perm: int = 999
    tests: tuple[str, ...] = DEFAULT_TESTS
    power: bool = True
    power_reps: int = 200
    sesoi: float | None = None
    n_boot: int = 2000
    seed: int = 13
    cluster: str = "cluster"
    unit: str = "unit"

    @classmethod
    def of(cls, **options) -> Settings:
        known = {f.name for f in fields(cls)}
        unknown = [k for k in options if k not in known]
        if unknown:
            raise errors.invalid_choice("option", unknown[0], sorted(known))
        settings = cls(**options)
        check_choice("statistic", settings.statistic, STATISTICS)
        return replace(settings, tests=tuple(unique((PRIMARY[settings.statistic], *settings.tests))))

    @property
    def primary(self) -> str:
        return PRIMARY[self.statistic]


@dataclass(frozen=True)
class Analysis:
    counts: OutletCounts
    settings: Settings
    dropped: int
    primary: dict
    interval: tuple[float, float]
    welch: dict
    bootstrap: tuple[float, float]
    rates: dict
    partition: dict
    diagnostics: dict
    dispersion: dict
    clusters: pd.DataFrame
    influence: pd.DataFrame
    mde: dict | None = None
    equivalence: dict | None = None

    @property
    def pooled_difference(self) -> float:
        return self.counts.pooled_difference()

    @property
    def mean_difference(self) -> float:
        return self.counts.mean_difference()

    @property
    def estimate(self) -> float:
        return self.counts.statistic(self.settings.statistic)

    @property
    def p(self) -> float:
        return self.primary["p"]

    @property
    def calibrated_p(self) -> float:
        return self.rates.get(f"pcal_{self.settings.primary}", NAN)

    def size(self, test: str) -> tuple[float, float]:
        return self.rates.get(f"size_{test}", NAN), self.rates.get(f"mcse_{test}", NAN)

    @property
    def significant(self) -> bool:
        return defined(self.p) and self.p < self.settings.alpha


def _robust_z(s: np.ndarray, is_b: np.ndarray) -> np.ndarray:
    z = np.full(len(s), np.nan)
    for sel in (is_b, ~is_b):
        median = np.median(s[sel])
        mad = MAD_SCALE * np.median(np.abs(s[sel] - median))
        if mad > 0:
            z[sel] = (s[sel] - median) / mad
    return z


def _cluster_table(c: OutletCounts) -> pd.DataFrame:
    table = c.to_frame().rename(columns={"outlet": "cluster"})
    totals = np.where(c.is_b, c.n[c.is_b].sum(), c.n[~c.is_b].sum())
    table["is_b"] = c.is_b
    table["volume_share"] = c.n / totals
    table["robust_z"] = _robust_z(c.shares, c.is_b)
    return table


def _influence(c: OutletCounts, statistic: str) -> pd.DataFrame:
    rows = []
    full = c.statistic(statistic)
    for i in range(len(c)):
        rest = c.keep(np.arange(len(c)) != i)
        diff = rest.statistic(statistic) if rest.testable() else NAN
        rows.append({"cluster": c.outlet[i], "group": c.label(bool(c.is_b[i])), "is_b": bool(c.is_b[i]), "n": c.n[i],
                     "share": c.shares[i],
                     "difference_without": diff, "change": diff - full, "p_without": cr2_test(rest, statistic)["p"]})
    return pd.DataFrame(rows)


def _calibration(c: OutletCounts, s: Settings, primary_p: float) -> tuple[dict, dict]:
    which = candidate_tests(s.sim_perm, s.sim_perm, s.tests)
    observed = {s.primary: primary_p} if defined(primary_p) else {}
    return which, rejection_rates(c, which, s.sims, s.alpha, s.seed, observed=observed)


def analyze(c: OutletCounts, **options) -> Analysis:
    """Run the outlet-level workflow once: the primary studentized test and its interval, the check of the
    candidate tests under the observed design (with the calibrated p), what a null result rules out, how much
    of the variation between clusters the groups account for, and the influence of each cluster.

    Options are the fields of `Settings`: ``statistic`` ("mean", the cluster-average difference, or "pooled"),
    ``alpha``, ``n_perm``, ``exact``, ``sims`` and ``sim_perm`` (simulated datasets and their permutations),
    ``tests`` (the candidates), ``power`` and ``power_reps``, ``sesoi`` (equivalence margin), ``seed``, and the
    nouns ``cluster`` and ``unit`` used in reports."""
    s = Settings.of(**options)
    full = c
    c = c.nonempty()
    if not c.testable():
        raise errors.untestable(c.n_a, c.n_b)
    primary = studentized_permutation_test(c, s.n_perm, s.seed, s.statistic, s.exact, s.max_exact)
    which, rates = _calibration(c, s, primary["p"])
    mde = group_mde(c, which[s.primary], s.alpha, reps=s.power_reps, seed=s.seed) if s.power else None
    eq = equivalence(c, s.sesoi, 1 - 2 * s.alpha, s.n_boot, s.seed, s.statistic) if s.sesoi is not None else None
    interval = (shift_interval(c, min(s.n_perm, 2000), s.seed, s.level, studentized=True) if s.statistic == "mean"
                else bootstrap_interval(c, s.n_boot, s.seed, s.level, "pooled"))
    return Analysis(
        counts=c, settings=s, dropped=len(full) - len(c), primary=primary, interval=interval,
        welch=cr2_test(c, s.statistic), bootstrap=bootstrap_interval(c, s.n_boot, s.seed, s.level, s.statistic),
        rates=rates, partition=variance_partition(c, s.n_boot, s.seed, s.level, min(s.n_perm, 2000)),
        diagnostics=diagnostics(c), dispersion=group_dispersion(c), clusters=_cluster_table(c),
        influence=_influence(c, s.statistic), mde=mde, equivalence=eq,
    )
