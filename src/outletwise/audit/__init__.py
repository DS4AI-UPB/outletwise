from __future__ import annotations

from pathlib import Path

from ..analysis import Analysis, analyze
from .findings import findings
from .page import audit_html

__all__ = ["audit_html", "findings", "write_audit"]


def write_audit(source, path=None, *, title: str | None = None, colors=None, theme: str = "light",
                **options) -> str | Path:
    """
    Write the audit page of an analysis (or of counts, which are analyzed first with ``options``).

    The page is one self-contained HTML file: white by default, dark with ``theme="dark"``, and every chart
    has buttons that download it as a PNG or SVG image. Without ``path`` the HTML is returned as a string.
    """
    analysis = source if isinstance(source, Analysis) else analyze(source, **options)
    html = audit_html(analysis, title=title, colors=colors, theme=theme)
    if path is None:
        return html
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path
