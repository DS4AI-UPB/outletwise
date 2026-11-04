from __future__ import annotations

import html

from ..utils import counted, defined, plural

__all__ = ["number", "signed", "percent", "pvalue", "escape", "shorten", "interval", "plural", "counted", "table",
           "details", "number_cell"]

SMALL_P = 0.001


def number(v, digits: int = 2) -> str:
    return f"{v:.{digits}f}" if defined(v) else "n/a"


def signed(v, digits: int = 3) -> str:
    return f"{v:+.{digits}f}".replace("-", "−") if defined(v) else "n/a"


def percent(v, digits: int = 0) -> str:
    return f"{100 * v:.{digits}f}%" if defined(v) else "n/a"


def pvalue(v) -> str:
    if not defined(v):
        return "n/a"
    return f"< {SMALL_P:g}" if v < SMALL_P else f"{v:.3f}"


def escape(s) -> str:
    return html.escape(str(s), quote=True)


def shorten(s, n: int = 40) -> str:
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def interval(ci, digits: int = 3, sign: bool = True) -> str:
    show = (lambda v: signed(v, digits)) if sign else (lambda v: number(v, digits))
    return f"[{show(ci[0])}, {show(ci[1])}]"


def number_cell(v, digits: int = 3) -> str:
    return f'<span title="{number(v, 6)}">{number(v, digits)}</span>'


def table(head, rows, cls: str = "") -> str:
    header = "".join(f"<th>{escape(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return (f'<div class="table-wrap"><table class="{cls}"><thead><tr>{header}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


def details(summary, inner) -> str:
    return f"<details><summary>{escape(summary)}</summary>{inner}</details>"
