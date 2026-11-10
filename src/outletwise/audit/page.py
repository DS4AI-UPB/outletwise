"""Assembling the audit page (internal; use `write_audit` or `OutletCounts.audit`)."""
from __future__ import annotations

import datetime as dt

from ..analysis import Analysis
from ..colors import current_colors
from ..utils import check_choice, defined
from ..version import __version__
from . import charts
from .download import SCRIPT
from .findings import WARN, findings
from .logo import LOGO
from .markup import counted, details, escape, interval, number, number_cell, percent, plural, pvalue, signed, table
from .theme import CSS, color_overrides

__all__ = ["audit_html"]

MAX_INFLUENCE = 15
MAX_DIGITS = 3
THEMES = ("light", "dark")
DOWNLOAD_BUTTONS = ("<div class='dl'>"
                    "<button type='button' data-format='png' title='The chart as a PNG image'>Download PNG</button>"
                    "<button type='button' data-format='svg' title='The chart as an SVG image'>Download SVG</button>"
                    "</div>")


def _percent_interval(values: dict, name: str) -> str:
    return f"{percent(values.get(f'{name}_low'), 1)} to {percent(values.get(f'{name}_high'), 1)}"


def _figure(name: str, chart: str) -> str:
    """A chart (with its legend, if any) and its download buttons; ``name`` names the downloaded image."""
    return f"<figure class='fig' data-name='{name}'>{DOWNLOAD_BUTTONS}{chart}</figure>"


class _AuditPage:
    def __init__(self, a: Analysis, *, title, colors, theme):
        check_choice("theme", theme, THEMES)
        self.theme = theme
        self.a, self.s, self.c = a, a.settings, a.counts
        self.colors = colors if colors is not None else current_colors()
        self.title = title or f"Comparison audit: {self.c.label_b} vs {self.c.label_a}"
        self.labels = {False: self.c.label_a, True: self.c.label_b}

    @property
    def clusters(self) -> str:
        return plural(self.s.cluster)

    @property
    def units(self) -> str:
        return plural(self.s.unit)

    def render(self) -> str:
        sections = (self._head, self._tiles, self._findings, self._estimands, self._tests, self._calibration,
                    self._influence, self._power, self._partition, self._clusters, self._methods, self._footer)
        return "".join(section() for section in sections)

    def _head(self) -> str:
        c = self.c
        return (f"<!doctype html><html lang='en' data-theme='{self.theme}'><head><meta charset='utf-8'>"
                f"<meta name='viewport' "
                f"content='width=device-width,initial-scale=1'><title>{escape(self.title)}</title>"
                f"<style>{CSS}{color_overrides(self.colors)}</style></head><body><main>"
                f"<header><div><h1>{escape(self.title)}</h1><p class='sub'>{counted(len(c), self.s.cluster)} "
                f"({c.n_a:,} {escape(c.label_a)}, {c.n_b:,} {escape(c.label_b)}) · "
                f"{counted(c.n.sum(), self.s.unit)} · differences are <b>{escape(c.label_b)} minus "
                f"{escape(c.label_a)}</b></p></div><div class='brand'>{LOGO}</div></header>")

    def _tile_list(self) -> list[tuple]:
        a = self.a
        mean_note = (f"{percent(self.s.level)} CI {interval(a.interval)}" if self.s.statistic == "mean"
                     else "equal weights")
        p_note = "exact" if a.primary["exact"] else f"{a.primary['permutations']:,} permutations"
        tiles = [(f"{self.s.cluster}-average difference", signed(a.mean_difference), mean_note),
                 ("pooled difference", signed(a.pooled_difference), f"weighted by {self.units}"),
                 ("primary p", pvalue(a.p), p_note)]
        if defined(a.calibrated_p):
            tiles.append(("calibrated p", pvalue(a.calibrated_p), f"{self.s.sims:,} simulated datasets"))
        if a.mde is not None:
            tiles.append(("detectable difference", f"±{number(a.mde['mde'])}", "80% power"))
        tiles.append(("design effect", number(a.diagnostics["design_effect"], 1),
                      f"ICC {number(a.diagnostics['icc'], 3)}"))
        return tiles

    def _tiles(self) -> str:
        return "<div class='tiles'>" + "".join(
            f"<div class='tile'><div class='k'>{escape(k)}</div><div class='v'>{v}</div>"
            f"<div class='d'>{escape(d)}</div></div>" for k, v, d in self._tile_list()) + "</div>"

    def _findings(self) -> str:
        return "<h2>Findings</h2>" + "".join(
            f"<div class='finding {level}'><span class='tag'>{'check' if level == WARN else 'note'}</span>{text}</div>"
            for level, text in findings(self.a))

    def _estimands(self) -> str:
        c, t = self.c, self.a.clusters
        means = {b: c.mean(b) for b in (False, True)}
        pooled = {b: c.pooled(b) for b in (False, True)}
        groups = [("ga", c.label_a), ("gb", c.label_b)]
        key = charts.legend(groups + [("solid", f"{self.s.cluster}-average"), ("dash", "pooled")])
        return (f"<h2>The two estimands</h2><p class='note'>Each dot is one {self.s.cluster}, sized by its number of "
                f"{self.units}. The solid line is the group's {self.s.cluster}-average share (every {self.s.cluster} "
                f"counts once), the dashed line its pooled share (every {self.s.unit} counts once). When large "
                f"{self.clusters} are atypical, the two lines move apart.</p>"
                + _figure("shares", key + charts.strip(t, means, pooled, self.labels, self.s.cluster, self.s.unit))
                + "<p class='note'>Volume against share: a slope within a group is what separates the estimands.</p>"
                + _figure("volume", charts.legend(groups)
                          + charts.scatter(t, self.labels, self.s.cluster, self.s.unit)))

    def _test_rows(self) -> list[list[str]]:
        a = self.a
        r, w = a.primary, a.welch
        stat = "studentized_mean" if self.s.statistic == "mean" else "studentized_pooled"
        rows = [[f"<code>{stat}</code> (primary)", signed(r["diff"]), number_cell(r["se"], 4), number(r["t"]),
                 "—", pvalue(r["p"])],
                [f"<code>cr2_{self.s.statistic}</code> (Welch-type)", signed(w["diff"]), number_cell(w["se"], 4),
                 number(w["t"]), number(w["df"], 1), pvalue(w["p"])]]
        return rows

    def _tests(self) -> str:
        a = self.a
        boot = interval(a.bootstrap)
        return ("<h2>Tests of the difference</h2><p class='note'>Both treat the "
                f"{self.s.cluster} as the unit of analysis and allow each group its own spread. The interval of "
                f"the primary test inverts it; the bootstrap interval resamples {self.clusters} within each group "
                f"({boot}).</p>"
                + table(["test", "difference", "SE", "t", "df", "p"], self._test_rows()))

    def _size_rows(self) -> list[tuple]:
        return [(name, *self.a.size(name)) for name in self.s.tests]

    def _calibration(self) -> str:
        if not self.a.rates:
            return ""
        rows = self._size_rows()
        note = (f"<h2>Do the tests hold their level here?</h2><p class='note'>{self.s.sims:,} datasets simulated "
                f"under the null with these {self.clusters}' volumes and each group's own dispersion. A valid test "
                f"rejects about {percent(self.s.alpha)} of them (dashed line); red bars are clearly above. Whiskers: "
                f"± 2 Monte Carlo SE.</p>")
        cells = [[f"<code>{escape(n)}</code>", percent(s, 1), percent(m, 1)] for n, s, m in rows]
        return note + _figure("sizes", charts.sizes(rows, self.s.alpha)) + details(
            "Rejection rates as a table", table(["test", "rejection rate", "Monte Carlo SE"], cells))

    def _influence(self) -> str:
        t = self.a.influence
        if t.empty:
            return ""
        top = t.reindex(t["change"].abs().sort_values(ascending=False).index).head(MAX_INFLUENCE)
        note = (f"<h2>Influence of single {self.clusters}</h2><p class='note'>The difference with each "
                f"{self.s.cluster} left out (the {min(len(t), MAX_INFLUENCE)} most influential); the dashed line is "
                f"the full-sample estimate.</p>")
        rows = [[escape(r["cluster"]), escape(r["group"]), f"{int(r['n']):,}", number(r["share"], MAX_DIGITS),
                 signed(r["difference_without"]), signed(r["change"]), pvalue(r["p_without"])]
                for _, r in t.iterrows()]
        head = [self.s.cluster, "group", self.units, "share", "difference without", "change", "Welch p without"]
        return (note + _figure("influence", charts.influence(top.to_dict("records"), self.a.estimate, self.s.cluster))
                + details(f"Every {self.s.cluster} left out", table(head, rows)))

    def _power(self) -> str:
        mde = self.a.mde
        if mde is None or len(mde.get("curve", [])) < 2:
            return ""
        return ("<h2>What a null result rules out</h2><p class='note'>Power of the primary test to detect a "
                f"difference of each size under this design; the dashed line is 80%. Minimum detectable difference: "
                f"±{number(mde['mde'])}.</p>" + _figure("power", charts.power_curve(mde["curve"], 0.8)))

    def _partition(self) -> str:
        vp, d = self.a.partition, self.a.dispersion
        c = self.c
        rows = [[f"share of the variation between {self.clusters} due to the grouping",
                 percent(vp.get("group_share"), 1), _percent_interval(vp, "group_share")],
                ["the same, with groups of equal size", percent(vp.get("group_share_balanced"), 1),
                 _percent_interval(vp, "group_share_balanced")],
                ["standardized difference", signed(vp.get("standardized_difference"), 2),
                 interval((vp.get("standardized_difference_low"), vp.get("standardized_difference_high")), 2)],
                [f"SD of true shares between {self.clusters}, {escape(c.label_a)}", number(d["tau2_a"] ** 0.5, 3), ""],
                [f"SD of true shares between {self.clusters}, {escape(c.label_b)}", number(d["tau2_b"] ** 0.5, 3), ""]]
        return (f"<h2>How much the grouping accounts for</h2><p class='note'>The between-{self.s.cluster} variance "
                f"of the true shares, split into the part between the groups and the part within them.</p>"
                + table(["quantity", "estimate", "interval"], rows))

    def _clusters(self) -> str:
        t = self.a.clusters
        rows = [[escape(r["cluster"]), escape(r["group"]), f"{int(r['n']):,}", f"{r['k']:g}",
                 number(r["share"], MAX_DIGITS), percent(r["volume_share"], 1), number(r["robust_z"], 1)]
                for _, r in t.iterrows()]
        head = [self.s.cluster, "group", self.units, "with the property", "share", "of group's units", "robust z"]
        return details(f"Every {self.s.cluster}", table(head, rows))

    def _methods(self) -> str:
        s = self.s
        exact = ("all assignments of the labels" if self.a.primary["exact"]
                 else f"{self.a.primary['permutations']:,} random permutations")
        return ("<h2>How these numbers were computed</h2><ul class='note'>"
                f"<li>Primary test: studentized ({'Welch' if s.statistic == 'mean' else 'cluster-robust'}) "
                f"permutation test of the {s.statistic} difference, over {exact}.</li>"
                f"<li>Check under the design: {s.sims:,} null datasets, beta-distributed true shares with each "
                f"group's method-of-moments dispersion, the observed volumes, {s.sim_perm:,} permutations each.</li>"
                f"<li>Power: {s.power_reps} datasets per effect size, both directions.</li>"
                f"<li>Influence: Welch p values with each {s.cluster} left out.</li>"
                f"<li>Seed {s.seed}; α = {s.alpha:g}; intervals at {percent(s.level)}.</li></ul>")

    def _footer(self) -> str:
        return (f"<footer>outletwise {__version__} · generated {dt.datetime.now().strftime('%Y-%m-%d %H:%M')}"
                f"</footer></main><script>{SCRIPT}</script></body></html>")


def audit_html(a: Analysis, *, title: str | None = None, colors=None, theme: str = "light") -> str:
    """The audit page of an `Analysis` as an HTML string; ``theme`` is "light" (the default) or "dark"."""
    return _AuditPage(a, title=title, colors=colors, theme=theme).render()
