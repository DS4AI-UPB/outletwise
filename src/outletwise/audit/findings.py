from __future__ import annotations

import math

import numpy as np

from ..analysis import Analysis
from ..dispersion import MIN_TAU2
from ..utils import defined
from .markup import counted, escape, interval, number, percent, plural, pvalue, signed

__all__ = ["findings", "INFO", "WARN"]

INFO, WARN = "info", "warn"
VERY_FEW, FEW = 5, 10
DOMINANT = 0.5
DISPERSION_RATIO, DISPERSION_SEVERE = 4.0, 16.0
OUTLIER_Z = 3.5
SMALL_CLUSTER = 30
MC_SE = 2.0
SLIGHTLY = 1.5
ESTIMAND_GAP = 0.5
SHOWN = 5


def _names(values) -> str:
    values = [f"<b>{escape(v)}</b>" for v in values]
    more = f" and {len(values) - SHOWN} more" if len(values) > SHOWN else ""
    return ", ".join(values[:SHOWN]) + more


def _statistic_name(a: Analysis) -> str:
    return f"{a.settings.cluster}-average" if a.settings.statistic == "mean" else "pooled"


def _headline(a: Analysis):
    r, s = a.primary, a.settings
    how = (f"exact, over all {r['permutations']:,} assignments of the labels" if r["exact"]
           else f"{r['permutations']:,} random permutations")
    verdict = "significant" if a.significant else "not significant"
    return [(INFO, f"The {_statistic_name(a)} difference ({escape(a.counts.label_b)} minus "
                   f"{escape(a.counts.label_a)}) is {signed(a.estimate)}, {percent(s.level)} CI "
                   f"{interval(a.interval)}; studentized permutation p = {pvalue(r['p'])} ({how}): {verdict} at "
                   f"{s.alpha:g}.")]


def _estimands(a: Analysis):
    pooled, mean = a.pooled_difference, a.mean_difference
    if not defined(pooled, mean):
        return []
    cluster = a.settings.cluster
    if pooled * mean < 0:
        return [(WARN, f"The pooled difference ({signed(pooled)}) and the {cluster}-average difference "
                       f"({signed(mean)}) <b>point in opposite directions</b>: the largest {plural(cluster)} are not "
                       f"typical of their group. Say which question the comparison answers: what the groups "
                       f"produce (pooled) or how their typical {cluster} differs ({cluster}-average).")]
    if abs(pooled - mean) > ESTIMAND_GAP * max(abs(pooled), abs(mean)):
        return [(INFO, f"The pooled ({signed(pooled)}) and {cluster}-average ({signed(mean)}) differences agree in "
                       f"sign but not in size: volume and share are related within the groups.")]
    return [(INFO, f"The pooled ({signed(pooled)}) and {cluster}-average ({signed(mean)}) differences agree.")]


def _few_clusters(a: Analysis):
    c, cluster = a.counts, a.settings.cluster
    fewest = min(c.n_a, c.n_b)
    sizes = f"{counted(c.n_a, cluster)} in {escape(c.label_a)} and {c.n_b:,} in {escape(c.label_b)}"
    if fewest < VERY_FEW:
        return [(WARN, f"Only {sizes}: the information is in the number of {plural(cluster)}, not of "
                       f"{plural(a.settings.unit)}, so only very large differences can be detected and every "
                       f"interval is wide.")]
    if fewest < FEW:
        return [(INFO, f"With {sizes}, the evidence rests on few {plural(cluster)}; the number of "
                       f"{plural(a.settings.unit)} adds little once {plural(cluster)} differ.")]
    return []


def _dominant(a: Analysis):
    t, unit = a.clusters, a.settings.unit
    out = []
    for label, g in t.groupby("group", sort=False):
        top = g.loc[g["volume_share"].idxmax()]
        if len(g) > 1 and top["volume_share"] > DOMINANT:
            out.append((WARN, f"In the {escape(label)} group, <b>{escape(top['cluster'])}</b> has "
                              f"{percent(top['volume_share'])} of the {plural(unit)}: the pooled share of the group "
                              f"is mostly this {a.settings.cluster}'s."))
    return out


def _dispersion(a: Analysis):
    d, c = a.dispersion, a.counts
    ratio = d["tau2_b"] / d["tau2_a"] if d["tau2_a"] > 0 else math.inf
    if not defined(ratio):
        return []
    wider, narrower, factor = ((c.label_b, c.label_a, ratio) if ratio >= 1 else (c.label_a, c.label_b, 1 / ratio))
    if min(d["tau2_a"], d["tau2_b"]) <= MIN_TAU2:                   # one group at the floor: the ratio is meaningless
        shown = (f"The {escape(narrower)} group shows no measurable variation between "
                 f"{plural(a.settings.cluster)}, while the {escape(wider)} group does")
    else:
        shown = (f"The {escape(wider)} group has {factor:,.1f} times the variance between "
                 f"{plural(a.settings.cluster)} of the other group")
    if factor >= DISPERSION_SEVERE:
        return [(WARN, f"{shown}. With dispersions this unequal even studentized tests can exceed their level; "
                       f"rely on the check under this design below and on the calibrated p.")]
    if factor >= DISPERSION_RATIO:
        return [(WARN, f"{shown}: tests that assume equal spread (the plain permutation test, Mann–Whitney) are "
                       f"not valid for the difference in means here.")]
    return [(INFO, f"The groups vary about as much between {plural(a.settings.cluster)} (variance ratio "
                   f"{number(factor, 1)}).")]


def _liberal(a: Analysis, test: str) -> bool:
    size, mcse = a.size(test)
    return defined(size, mcse) and size - MC_SE * mcse > a.settings.alpha


def _test_sizes(a: Analysis):
    s = a.settings
    liberal = [t for t in s.tests if _liberal(a, t)]
    size, mcse = a.size(s.primary)
    out = []
    others = [t for t in liberal if t != s.primary]
    if others:
        rates = ", ".join(f"<code>{t}</code> {percent(a.size(t)[0], 1)}" for t in others)
        out.append((WARN, f"Under this design these tests reject a true null more often than {percent(s.alpha)}: "
                          f"{rates} (in {s.sims:,} simulated datasets)."))
    if s.primary in liberal and size <= SLIGHTLY * s.alpha:
        out.append((INFO, f"The primary test <code>{s.primary}</code> is close to its level under this design but "
                          f"slightly above it ({percent(size, 1)} ± {percent(mcse, 1)} of true nulls rejected at "
                          f"{percent(s.alpha)}); the calibrated p corrects for this."))
    elif s.primary in liberal:
        out.append((WARN, f"The primary test <code>{s.primary}</code> rejects {percent(size, 1)} of true nulls "
                          f"here (±{percent(mcse, 1)}), above {percent(s.alpha)}: report the calibrated p."))
    elif defined(size):
        out.append((INFO, f"The primary test <code>{s.primary}</code> holds its level under this design: "
                          f"{percent(size, 1)} ± {percent(mcse, 1)} of true nulls rejected at {percent(s.alpha)}."))
    return out


def _calibrated(a: Analysis):
    raw, cal, alpha = a.p, a.calibrated_p, a.settings.alpha
    if not defined(raw, cal):
        return []
    if (raw < alpha) != (cal < alpha):
        return [(WARN, f"The calibrated p ({pvalue(cal)}) and the permutation p ({pvalue(raw)}) fall on "
                       f"different sides of {alpha:g}. The calibrated p is valid to the extent that a beta "
                       f"distribution describes the {plural(a.settings.cluster)}' true shares.")]
    return [(INFO, f"Calibrated p = {pvalue(cal)}: the share of simulated null datasets with a p at most the "
                   f"observed {pvalue(raw)}.")]


def _monte_carlo_error(a: Analysis):
    r, alpha = a.primary, a.settings.alpha
    if r["exact"] or not r["permutations"] or not defined(r["p"]):
        return []
    se = math.sqrt(r["p"] * (1 - r["p"]) / r["permutations"])
    if abs(r["p"] - alpha) > MC_SE * se:
        return []
    return [(WARN, f"The permutation p ({pvalue(r['p'])}) is within Monte Carlo error (±{number(se, 4)}) of "
                   f"{alpha:g}: rerun with <code>exact=True</code> or more permutations.")]


def _null_result(a: Analysis):
    if a.significant or a.mde is None:
        return []
    mde = a.mde["mde"]
    if not defined(mde):
        return []
    if math.isinf(mde):
        return [(WARN, "Even the largest difference simulated would not be detected with 80% power: a null "
                       "result here rules out almost nothing.")]
    return [(INFO, f"With 80% power, only differences of at least ±{number(mde)} would be detected; a "
                   f"non-significant result does not rule out smaller ones.")]


def _equivalence(a: Analysis):
    eq, s = a.equivalence, a.settings
    if eq is None:
        return []
    ci = interval((eq["ci_low"], eq["ci_high"]))
    if eq["equivalent"]:
        return [(INFO, f"Equivalent within ±{s.sesoi:g}: the {percent(1 - 2 * s.alpha)} interval {ci} lies inside "
                       f"the margin.")]
    return [(WARN, f"Equivalence within ±{s.sesoi:g} cannot be claimed: the {percent(1 - 2 * s.alpha)} interval "
                   f"{ci} reaches beyond the margin.")]


def _partition(a: Analysis):
    vp = a.partition
    share = vp.get("group_share")
    if not defined(share):
        return []
    ci = f"{percent(vp['group_share_low'])} to {percent(vp['group_share_high'])}"
    return [(INFO, f"The grouping accounts for {percent(share)} of the variation between "
                   f"{plural(a.settings.cluster)} (interval {ci}); the rest varies within the groups.")]


def _clustering(a: Analysis):
    d, unit = a.diagnostics, a.settings.unit
    if not defined(d["design_effect"], d["effective_units"]):
        return []
    return [(INFO, f"{counted(d['units'], unit)} carry the information of about "
                   f"{counted(round(d['effective_units']), 'independent ' + unit)} (design effect "
                   f"{number(d['design_effect'], 1)}, ICC {number(d['icc'], 3)}): tests that treat {plural(unit)} "
                   f"as independent overstate the evidence.")]


def _influence(a: Analysis):
    t, full, alpha = a.influence, a.estimate, a.settings.alpha
    if t.empty or not defined(full):
        return []
    flips = t[np.sign(t["difference_without"]) * np.sign(full) < 0]
    base_p = a.welch["p"]
    switches = t[(t["p_without"] < alpha) != (base_p < alpha)] if defined(base_p) else t.iloc[0:0]
    out = []
    if len(flips):
        out.append((WARN, f"Leaving out {_names(flips['cluster'])} alone reverses the sign of the difference."))
    if len(switches):
        out.append((WARN, f"Leaving out {_names(switches['cluster'])} alone moves the Welch test across {alpha:g}: "
                          f"the conclusion rests on single {plural(a.settings.cluster)}."))
    if not out:
        top = t.loc[t["change"].abs().idxmax()]
        out.append((INFO, f"No single {a.settings.cluster} decides the result; the most influential, "
                          f"{escape(top['cluster'])}, changes the difference by {signed(top['change'])}."))
    return out


def _outliers(a: Analysis):
    t = a.clusters
    far = t[t["robust_z"].abs() > OUTLIER_Z]
    if far.empty:
        return []
    return [(WARN, f"{_names(far['cluster'])} lie far from the rest of their group (robust z above {OUTLIER_Z:g}). "
                   f"Tests can exceed their level when one or two {plural(a.settings.cluster)} stand out, and the "
                   f"calibrated p does not fully fix it: report this comparison descriptively too.")]


def _small_clusters(a: Analysis):
    small = int((a.counts.n < SMALL_CLUSTER).sum())
    if not small:
        return []
    have, their = ("has", "its share is") if small == 1 else ("have", "their shares are")
    return [(INFO, f"{counted(small, a.settings.cluster)} {have} fewer than {SMALL_CLUSTER} {plural(a.settings.unit)}; "
                   f"{their} noisy, which the {a.settings.cluster}-average difference weights fully.")]


def _dropped(a: Analysis):
    if not a.dropped:
        return []
    were = "was" if a.dropped == 1 else "were"
    return [(INFO, f"{counted(a.dropped, a.settings.cluster)} with no {plural(a.settings.unit)} {were} left out.")]


CHECKS = (_headline, _estimands, _few_clusters, _dominant, _dispersion, _test_sizes, _calibrated, _monte_carlo_error,
          _null_result, _equivalence, _partition, _clustering, _influence, _outliers, _small_clusters, _dropped)


def findings(a: Analysis) -> list[tuple[str, str]]:
    return [finding for check in CHECKS for finding in check(a)]
