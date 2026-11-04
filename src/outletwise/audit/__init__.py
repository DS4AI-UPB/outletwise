from __future__ import annotations

from pathlib import Path

from ..analysis import Analysis, analyze
from .findings import findings
from .page import audit_html

__all__ = ["audit_html", "findings", "write_audit"]


def write_audit(source, path=None, *, title: str | None = None, colors=None, **options) -> str | Path:
    analysis = source if isinstance(source, Analysis) else analyze(source, **options)
    html = audit_html(analysis, title=title, colors=colors)
    if path is None:
        return html
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path
