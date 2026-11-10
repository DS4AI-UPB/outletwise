from __future__ import annotations

import re
from collections.abc import Sequence

from . import errors

__all__ = ["DEFAULT_COLORS", "to_hex", "palette", "group_colors", "set_colors", "reset_colors", "current_colors"]

DEFAULT_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

_state = {"colors": None}
_HEX = re.compile(r"^#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_CSS = re.compile(r"^rgba?\(\s*([\d.]+%?)\s*[, ]\s*([\d.]+%?)\s*[, ]\s*([\d.]+%?)(?:\s*[,/]\s*[\d.]+%?)?\s*\)$", re.I)


def _hex(channels) -> str:
    return "#" + "".join(f"{round(v):02x}" for v in channels)


def _is_rgb_sequence(c) -> bool:
    return isinstance(c, Sequence) and not isinstance(c, str) and len(c) in (3, 4) \
        and all(isinstance(v, (int, float)) for v in c)


def _scaled(channels, scale) -> str:
    if any(v > scale for v in channels):
        raise errors.channel_too_high(scale, channels)
    return _hex(v * 255 / scale for v in channels)


def _css_channel(v: str) -> float:
    return float(v[:-1]) * 255 / 100 if v.endswith("%") else float(v)


def _hex_from_string(c: str) -> str:
    s = c.strip()
    m = _HEX.match(s)
    if m:
        digits = m.group(1)
        return "#" + (digits if len(digits) == 6 else "".join(ch * 2 for ch in digits)).lower()
    m = _CSS.match(s)
    if m:
        return _scaled([_css_channel(v) for v in m.groups()], 255)
    try:
        from matplotlib.colors import to_hex as matplotlib_hex
        return matplotlib_hex(s)
    except (ImportError, ValueError):
        raise errors.unreadable_color(c) from None


def _hex_from_sequence(c) -> str:
    channels = list(c[:3])
    if any(v < 0 for v in channels):
        raise errors.negative_channel(c)
    unit_scale = all(isinstance(v, float) for v in channels) or any(not float(v).is_integer() for v in channels)
    return _scaled(channels, 1 if unit_scale and max(channels) <= 1 else 255)


def to_hex(c) -> str:
    if isinstance(c, str):
        return _hex_from_string(c)
    if _is_rgb_sequence(c):
        return _hex_from_sequence(c)
    raise errors.unreadable_color(c)


def palette(colors=None) -> list[str]:
    spec = colors if colors is not None else _state["colors"]
    if spec is None:
        return list(DEFAULT_COLORS)
    if isinstance(spec, str) or _is_rgb_sequence(spec):
        return [to_hex(spec)]
    out = [to_hex(c) for c in spec]
    if not out:
        raise errors.empty_colors()
    return out


def group_colors(colors=None) -> tuple[str, str]:
    chosen = palette(colors)
    return chosen[0], chosen[1] if len(chosen) > 1 else DEFAULT_COLORS[1]


def current_colors():
    return _state["colors"]


def set_colors(colors=None) -> None:
    if colors is not None:
        palette(colors)
    _state["colors"] = colors


def reset_colors() -> None:
    _state["colors"] = None
