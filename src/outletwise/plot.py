from __future__ import annotations

from pathlib import Path

import numpy as np

from . import errors
from .analysis import Analysis, analyze
from .colors import group_colors, palette, reset_colors, set_colors
from .counts import OutletCounts
from .utils import defined, plural, require

__all__ = ["shares", "volume", "sizes", "influence", "power", "figures", "set_colors", "reset_colors"]

INK, INK_2, INK_3, GRID, ALERT = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#d03b3b"
FORMATS = ("pdf", "png", "svg")
EDITABLE_TEXT = {"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"}
TITLE = {"color": INK, "fontsize": 10, "loc": "left"}
AXIS_LABEL = {"color": INK_2, "fontsize": 9}
MIN_AREA, MAX_AREA = 12.0, 260.0
MAX_INFLUENCE = 15
POWER_TARGET = 0.8


def _pyplot():
    return require("matplotlib.pyplot", "plotting", '"outletwise[plot]"')


def _axes(ax, size):
    if ax is None:
        _, ax = _pyplot().subplots(figsize=size)
    return ax


def _finish(ax, save, dpi=300):
    if save is not None:
        ax.figure.savefig(save, bbox_inches="tight", dpi=dpi)
    return ax


def _style(ax, grid_axis=None):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_3)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=9, length=3, width=0.8)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def _counts(source) -> OutletCounts:
    return source.counts if isinstance(source, Analysis) else source.nonempty()


def _analysis(source, options: dict) -> Analysis:
    return source if isinstance(source, Analysis) else analyze(source, **options)


def _nouns(source, cluster: str, unit: str) -> tuple[str, str]:
    if isinstance(source, Analysis):
        return source.settings.cluster, source.settings.unit
    return cluster, unit


def _areas(n: np.ndarray) -> np.ndarray:
    span = n.max() - n.min()
    scaled = (n - n.min()) / span if span > 0 else np.full_like(n, 0.5)   # equal sizes: one area
    return MIN_AREA + (MAX_AREA - MIN_AREA) * scaled


def _group_estimates(ax, c: OutletCounts, row: int, b: bool, color) -> None:
    ax.vlines(c.mean(b), row - 0.38, row + 0.38, color=color, linewidth=2.5)
    ax.vlines(c.pooled(b), row - 0.38, row + 0.38, color=color, linewidth=1.6, linestyles=(0, (4, 3)))


def shares(source, *, ax=None, colors=None, cluster: str = "cluster", unit: str = "unit", save=None):
    c = _counts(source)
    cluster, unit = _nouns(source, cluster, unit)
    colour = dict(zip((False, True), group_colors(colors)))
    ax = _axes(ax, (6.5, 2.8))
    area = _areas(c.n)
    rng = np.random.default_rng(0)
    for row, b in enumerate((False, True)):
        sel = c.is_b == b
        jitter = rng.uniform(-0.28, 0.28, sel.sum())
        ax.scatter(c.shares[sel], row + jitter, s=area[sel], color=colour[b], alpha=0.55, edgecolors=colour[b],
                   linewidths=0.8, zorder=3)
        _group_estimates(ax, c, row, b, colour[b])
    ax.set_yticks([0, 1], [c.label_a, c.label_b])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel(f"share of {plural(unit)} in each {cluster} (solid: {cluster}-average; dashed: pooled)", **AXIS_LABEL)
    _style(ax, "x")
    ax.set_title(f"{cluster} shares by group, sized by volume", **TITLE)
    return _finish(ax, save)


def volume(source, *, ax=None, colors=None, cluster: str = "cluster", unit: str = "unit", save=None):
    c = _counts(source)
    cluster, unit = _nouns(source, cluster, unit)
    ax = _axes(ax, (6.5, 3.4))
    for b, color in zip((False, True), group_colors(colors)):
        sel = c.is_b == b
        ax.scatter(c.n[sel], c.shares[sel], s=28, color=color, alpha=0.75, label=c.label(b), zorder=3,
                   edgecolors="white", linewidths=0.6)
    ax.set_xscale("log")
    ax.set_xlabel(f"{plural(unit)} per {cluster} (log scale)", **AXIS_LABEL)
    ax.set_ylabel("share", **AXIS_LABEL)
    _style(ax, "both")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"volume and share of each {cluster}", **TITLE)
    return _finish(ax, save)


def sizes(source, *, ax=None, colors=None, save=None, **options):
    a = _analysis(source, options)
    names = list(a.settings.tests)[::-1]
    rates = np.array([a.size(n)[0] for n in names], float)
    mcse = np.array([a.size(n)[1] for n in names], float)
    alpha = a.settings.alpha
    base = palette(colors)[0]
    bar_colors = [ALERT if r - 2 * m > alpha else base for r, m in zip(rates, mcse)]
    ax = _axes(ax, (6.5, 0.42 * len(names) + 1.0))
    ax.barh(range(len(names)), np.nan_to_num(rates), height=0.55, color=bar_colors, xerr=2 * np.nan_to_num(mcse),
            error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 0})
    for i, r in enumerate(rates):
        if defined(r):
            ax.text(r + 2 * mcse[i] + 0.003, i, f"{r:.1%}", va="center", fontsize=9, color=INK)
    ax.axvline(alpha, color=INK_3, linewidth=1, linestyle=(0, (4, 3)))
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel(f"rejection rate of true nulls ({a.settings.sims:,} simulated datasets)", **AXIS_LABEL)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    _style(ax, "x")
    ax.set_title(f"type I error under the observed design (α = {alpha:g})", **TITLE)
    return _finish(ax, save)


def influence(source, *, ax=None, colors=None, top: int = MAX_INFLUENCE, save=None, **options):
    a = _analysis(source, options)
    t = a.influence
    t = t.reindex(t["change"].abs().sort_values(ascending=False).index).head(top).iloc[::-1]
    colour = dict(zip((False, True), group_colors(colors)))
    ax = _axes(ax, (6.5, 0.32 * len(t) + 1.0))
    y = np.arange(len(t))
    ax.hlines(y, a.estimate, t["difference_without"], color=[colour[b] for b in t["is_b"]], linewidth=1.6)
    ax.scatter(t["difference_without"], y, color=[colour[b] for b in t["is_b"]], s=30, zorder=3)
    ax.axvline(a.estimate, color=INK_3, linewidth=1, linestyle=(0, (4, 3)))
    ax.axvline(0, color=INK_3, linewidth=0.8)
    ax.set_yticks(y, [str(v) for v in t["cluster"]])
    ax.set_xlabel(f"difference with the {a.settings.cluster} left out (dashed: all {plural(a.settings.cluster)})",
                  **AXIS_LABEL)
    _style(ax, "x")
    ax.set_title(f"influence of single {plural(a.settings.cluster)}", **TITLE)
    return _finish(ax, save)


def power(source, *, ax=None, colors=None, save=None, **options):
    a = _analysis(source, options)
    curve = (a.mde or {}).get("curve", [])
    if len(curve) < 2:
        raise errors.no_power_curve()
    d, p = zip(*curve)
    ax = _axes(ax, (6.5, 3.0))
    ax.plot(d, p, color=palette(colors)[0], linewidth=2, marker="o", markersize=5, markeredgecolor="white")
    ax.axhline(POWER_TARGET, color=INK_3, linewidth=1, linestyle=(0, (4, 3)))
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("true difference (±)", **AXIS_LABEL)
    ax.set_ylabel("power", **AXIS_LABEL)
    _style(ax, "y")
    ax.set_title(f"power of {a.settings.primary}; detectable difference ±{a.mde['mde']:.2f}", **TITLE)
    return _finish(ax, save)


def _formats(format) -> list[str]:
    formats = [format] if isinstance(format, str) else list(format)
    formats = [f.lower().lstrip(".") for f in formats]
    if not formats or any(f not in FORMATS for f in formats):
        raise errors.invalid_choice("format", format, FORMATS)
    return formats


def _figure_jobs(a: Analysis, colors) -> list[tuple]:
    jobs = [("shares", lambda: shares(a, colors=colors)), ("volume", lambda: volume(a, colors=colors)),
            ("influence", lambda: influence(a, colors=colors))]
    if a.rates:
        jobs.append(("sizes", lambda: sizes(a, colors=colors)))
    if a.mde is not None and len(a.mde.get("curve", [])) >= 2:
        jobs.append(("power", lambda: power(a, colors=colors)))
    return jobs


def figures(source, outdir="outletwise_figures", *, format="pdf", colors=None, dpi: int = 300,
            **options) -> list[Path]:
    plt = _pyplot()
    formats = _formats(format)
    palette(colors)
    a = _analysis(source, options)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    with plt.rc_context(EDITABLE_TEXT):
        for name, draw in _figure_jobs(a, colors):
            ax = draw()
            for fmt in formats:
                path = out / f"{name}.{fmt}"
                ax.figure.savefig(path, bbox_inches="tight", dpi=dpi)
                written.append(path)
            plt.close(ax.figure)
    return written
