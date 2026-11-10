from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..utils import defined
from .markup import escape, number, percent, plural, shorten, signed

__all__ = ["nice_ticks", "strip", "scatter", "sizes", "influence", "power_curve", "legend"]

NICE_STEPS = (1, 2, 2.5, 5, 10)
MIN_R, MAX_R = 3.0, 13.0
LABEL = 30


def nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    if not hi > lo:
        return [lo]
    raw = (hi - lo) / count
    power = 10 ** math.floor(math.log10(raw))
    step = next(s * power for s in NICE_STEPS if s * power >= raw)
    first = math.ceil(lo / step - 1e-9) * step
    return [round(first + i * step, 10) for i in range(int((hi - first) / step + 1e-9) + 1)]


def _svg(width, height, body: list[str], label: str) -> str:
    return (f'<svg class="chart" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" '
            f'aria-label="{escape(label)}">' + "".join(body) + "</svg>")


def _group(b: bool) -> str:
    return "b" if b else "a"


def legend(entries: list[tuple[str, str]]) -> str:
    keys = "".join(f'<span class="key"><i class="{cls}"></i>{escape(text)}</span>' for cls, text in entries)
    return f'<div class="legend">{keys}</div>'


@dataclass
class _Frame:
    width: int
    height: int
    left: int = 56
    right: int = 20
    top: int = 12
    bottom: int = 40
    x0: float = 0.0
    x1: float = 1.0
    y0: float = 0.0
    y1: float = 1.0

    @property
    def plot_w(self) -> float:
        return self.width - self.left - self.right

    @property
    def plot_h(self) -> float:
        return self.height - self.top - self.bottom

    def x(self, v) -> float:
        span = self.x1 - self.x0 or 1.0
        return self.left + self.plot_w * (v - self.x0) / span

    def y(self, v) -> float:
        span = self.y1 - self.y0 or 1.0
        return self.top + self.plot_h * (1 - (v - self.y0) / span)

    def x_axis(self, ticks, fmt, title) -> list[str]:
        base = self.top + self.plot_h
        out = [f'<line class="grid" x1="{self.x(t):.1f}" x2="{self.x(t):.1f}" y1="{self.top}" y2="{base}"/>'
               f'<text class="tick" x="{self.x(t):.1f}" y="{base + 16}" text-anchor="middle">{fmt(t)}</text>'
               for t in ticks]
        out.append(f'<text class="tick" x="{self.left + self.plot_w / 2}" y="{self.height - 4}" '
                   f'text-anchor="middle">{escape(title)}</text>')
        return out

    def y_axis(self, ticks, fmt, title) -> list[str]:
        right = self.left + self.plot_w
        out = [f'<line class="grid" x1="{self.left}" x2="{right}" y1="{self.y(t):.1f}" y2="{self.y(t):.1f}"/>'
               f'<text class="tick" x="{self.left - 6}" y="{self.y(t):.1f}" text-anchor="end" '
               f'dominant-baseline="middle">{fmt(t)}</text>' for t in ticks]
        out.append(f'<text class="tick" transform="translate(12,{self.top + self.plot_h / 2}) rotate(-90)" '
                   f'text-anchor="middle">{escape(title)}</text>')
        return out

    def vline(self, v, cls, y0=None, y1=None, attrs: str = "") -> str:
        top = self.top if y0 is None else y0
        bottom = self.top + self.plot_h if y1 is None else y1
        return (f'<line class="{cls}" x1="{self.x(v):.1f}" x2="{self.x(v):.1f}" y1="{top:.1f}" y2="{bottom:.1f}" '
                f'{attrs}/>')

    def hline(self, v, cls) -> str:
        return (f'<line class="{cls}" x1="{self.left}" x2="{self.left + self.plot_w}" y1="{self.y(v):.1f}" '
                f'y2="{self.y(v):.1f}"/>')


def _radius(n: np.ndarray) -> np.ndarray:
    root = np.sqrt(n)
    span = root.max() - root.min()
    scaled = (root - root.min()) / span if span > 0 else np.full_like(root, 0.5)   # equal sizes: one radius
    return MIN_R + (MAX_R - MIN_R) * scaled


def _jitter(i: int) -> float:
    return ((i * 0.6180339887) % 1.0) - 0.5


def _dot(x, y, r, b, title) -> str:
    g = _group(b)
    return (f'<g class="mark"><title>{escape(title)}</title><circle class="dot g{g} s{g}" cx="{x:.1f}" cy="{y:.1f}" '
            f'r="{r:.1f}"/></g>')


def _share_range(shares: np.ndarray) -> tuple[float, float]:
    lo, hi = float(np.nanmin(shares)), float(np.nanmax(shares))
    pad = 0.06 * (hi - lo or 0.1)
    return max(0.0, lo - pad), min(1.0, hi + pad)


def strip(table, means: dict, pooled: dict, labels: dict, cluster: str, unit: str, width: int = 720) -> str:
    row_h = 92
    frame = _Frame(width, 2 * row_h + 52, left=110, top=8)
    frame.x0, frame.x1 = _share_range(table["share"].to_numpy(float))
    radius = _radius(table["n"].to_numpy(float))
    body = frame.x_axis(nice_ticks(frame.x0, frame.x1), lambda t: number(t),
                        f"share of {plural(unit)} in each {cluster}")
    for row, b in enumerate((False, True)):
        mid = frame.top + row_h * row + row_h / 2
        body.append(f'<text class="val-ink" x="{frame.left - 12}" y="{mid}" text-anchor="end" '
                    f'dominant-baseline="middle">{escape(shorten(labels[b], 14))}</text>')
        g = table[table["is_b"] == b]
        for i, (_, r) in enumerate(g.iterrows()):
            title = f"{r['cluster']}: share {number(r['share'], 3)} of {int(r['n']):,} {plural(unit, r['n'])}"
            body.append(_dot(frame.x(r["share"]), mid + _jitter(i) * (row_h - 30), radius[r.name], b, title))
        top, bottom = mid - row_h / 2 + 6, mid + row_h / 2 - 6
        body.append(frame.vline(means[b], f"s{_group(b)}", top, bottom, 'stroke-width="3"'))
        body.append(frame.vline(pooled[b], f"s{_group(b)}", top, bottom, 'stroke-width="2" stroke-dasharray="5 4"'))
    return _svg(frame.width, frame.height, body, f"{cluster} shares by group")


def scatter(table, labels: dict, cluster: str, unit: str, width: int = 720, height: int = 300) -> str:
    frame = _Frame(width, height)
    log_n = np.log10(table["n"].to_numpy(float))
    frame.x0, frame.x1 = math.floor(log_n.min() * 2) / 2, math.ceil(log_n.max() * 2) / 2 + 1e-9
    frame.y0, frame.y1 = _share_range(table["share"].to_numpy(float))
    body = frame.x_axis([t for t in nice_ticks(frame.x0, frame.x1) if float(t).is_integer()] or [frame.x0],
                        lambda t: f"{10 ** t:,.0f}", f"{plural(unit)} per {cluster} (log scale)")
    body += frame.y_axis(nice_ticks(frame.y0, frame.y1), lambda t: number(t), "share")
    for (_, r), lx in zip(table.iterrows(), log_n):
        title = (f"{r['cluster']} ({labels[bool(r['is_b'])]}): {int(r['n']):,} {plural(unit, r['n'])}, "
                 f"share {number(r['share'], 3)}")
        body.append(_dot(frame.x(lx), frame.y(r["share"]), 5.0, bool(r["is_b"]), title))
    return _svg(frame.width, frame.height, body, f"volume and share of each {cluster}")


def _size_row(frame, row_y, name, size, mcse, alpha, row_h) -> list[str]:
    if not defined(size):
        return [f'<text class="muted" x="{frame.left + 4}" y="{row_y}" dominant-baseline="middle">n/a</text>']
    over = defined(mcse) and size - 2 * mcse > alpha
    lo, hi = max(0.0, size - 2 * mcse), size + 2 * mcse
    return [f'<g class="mark"><title>{escape(name)}: {percent(size, 1)} ± {percent(2 * mcse, 1)}</title>'
            f'<rect class="bar{" over" if over else ""}" x="{frame.left}" y="{row_y - row_h * 0.3:.1f}" '
            f'width="{max(2.0, frame.x(size) - frame.left):.1f}" height="{row_h * 0.6:.1f}" rx="3"/></g>'
            f'<line class="whisker" x1="{frame.x(lo):.1f}" x2="{frame.x(hi):.1f}" y1="{row_y}" y2="{row_y}"/>'
            f'<text class="val-ink" x="{frame.x(hi) + 6:.1f}" y="{row_y}" dominant-baseline="middle">'
            f'{percent(size, 1)}</text>']


def sizes(rows: list[tuple[str, float, float]], alpha: float, width: int = 720) -> str:
    row_h = 30
    frame = _Frame(width, row_h * len(rows) + 64, left=170, right=60, top=24)
    finite = [s + 2 * m for _, s, m in rows if defined(s, m)]
    frame.x1 = max([alpha * 2] + finite) * 1.1
    body = frame.x_axis(nice_ticks(0, frame.x1), lambda t: percent(t), "rejection rate of true nulls")
    for i, (name, size, mcse) in enumerate(rows):
        row_y = frame.top + row_h * i + row_h / 2
        body.append(f'<text class="tick" x="{frame.left - 8}" y="{row_y}" text-anchor="end" '
                    f'dominant-baseline="middle">{escape(name)}</text>')
        body += _size_row(frame, row_y, name, size, mcse, alpha, row_h)
    body.append(frame.vline(alpha, "ref"))
    body.append(f'<text class="muted" x="{frame.x(alpha):.1f}" y="{frame.top - 8}" text-anchor="middle">'
                f'α = {alpha:g}</text>')
    return _svg(frame.width, frame.height, body, "rejection rates under the observed design")


def influence(rows, estimate: float, cluster: str, width: int = 720) -> str:
    row_h = 24
    frame = _Frame(width, row_h * len(rows) + 48, left=170, right=30, top=8)
    values = [r["difference_without"] for r in rows if defined(r["difference_without"])] + [estimate, 0.0]
    lo, hi = min(values), max(values)
    pad = 0.1 * (hi - lo or 0.01)
    frame.x0, frame.x1 = lo - pad, hi + pad
    body = frame.x_axis(nice_ticks(frame.x0, frame.x1), lambda t: signed(t, 2), f"difference without the {cluster}")
    body += [frame.vline(0.0, "zero"), frame.vline(estimate, "ref")]
    for i, r in enumerate(rows):
        row_y = frame.top + row_h * i + row_h / 2
        body.append(f'<text class="tick" x="{frame.left - 8}" y="{row_y}" text-anchor="end" '
                    f'dominant-baseline="middle">{escape(shorten(r["cluster"], LABEL))}</text>')
        if defined(r["difference_without"]):
            x, g = frame.x(r["difference_without"]), _group(r["is_b"])
            body.append(f'<line class="s{g}" x1="{frame.x(estimate):.1f}" x2="{x:.1f}" y1="{row_y}" y2="{row_y}" '
                        f'stroke-width="2"/>')
            body.append(_dot(x, row_y, 5.0, r["is_b"], f"without {r['cluster']}: {signed(r['difference_without'])} "
                                                       f"(change {signed(r['change'])})"))
    return _svg(frame.width, frame.height, body, f"influence of each {cluster}")


def power_curve(curve: list[tuple[float, float]], target: float, width: int = 720, height: int = 260) -> str:
    frame = _Frame(width, height)
    frame.x0, frame.x1 = 0.0, max(d for d, _ in curve) * 1.05
    body = frame.x_axis(nice_ticks(frame.x0, frame.x1), lambda t: number(t), "true difference (±)")
    body += frame.y_axis([0, 0.25, 0.5, 0.75, 1.0], lambda t: percent(t), "power")
    body.append(frame.hline(target, "ref"))
    path = " ".join(f"{'M' if i == 0 else 'L'}{frame.x(d):.1f},{frame.y(p):.1f}" for i, (d, p) in enumerate(curve))
    body.append(f'<path class="line" d="{path}"/>')
    body += [f'<g class="mark"><title>difference ±{number(d)}: power {percent(p)}</title>'
             f'<circle class="pt" cx="{frame.x(d):.1f}" cy="{frame.y(p):.1f}" r="4"/></g>' for d, p in curve]
    return _svg(frame.width, frame.height, body, "power by true difference")
