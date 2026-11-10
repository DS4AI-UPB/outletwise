"""Style sheet of the audit page, with a light and a dark theme (internal)."""
from __future__ import annotations

from ..colors import group_colors

__all__ = ["CSS", "color_overrides"]

CSS = """
:root{--surface:#ffffff;--panel:#ffffff;--ink:#0b0b0b;--ink-2:#52514e;--ink-3:#8a8984;--line:#e6e5e1;
--warn-bg:#fff6e0;--warn-line:#eda100;--info-bg:#eef5fd;--info-line:#2a78d6;--a:#2a78d6;--b:#eb6834;
--good:#0ca30c;--critical:#d03b3b;color-scheme:light}
:root[data-theme="dark"]{--surface:#1a1a19;--panel:#222220;--ink:#f0efec;--ink-2:#c3c2b7;--ink-3:#8f8e88;--line:#383835;
--warn-bg:#3a2f12;--warn-line:#c98500;--info-bg:#17283d;--info-line:#3987e5;--a:#3987e5;--b:#d95926;color-scheme:dark}
*{box-sizing:border-box}body{margin:0;background:var(--surface);color:var(--ink);
font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1040px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:26px;margin:0 0 4px;letter-spacing:-.01em}h2{font-size:18px;margin:40px 0 6px}
header{display:flex;align-items:flex-start;justify-content:space-between;gap:16px}
header>div:first-child{min-width:0}.brand{flex:none;margin:2px 0 20px}.logo{display:block}
.sub{color:var(--ink-2);margin:0 0 20px}.note{color:var(--ink-2);font-size:13.5px;margin:4px 0 12px;max-width:760px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:18px 0}
.tile{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tile .k{color:var(--ink-2);font-size:13px}.tile .v{font-size:26px;font-weight:600;font-variant-numeric:tabular-nums}
.tile .d{color:var(--ink-3);font-size:12.5px}
.finding{border-left:3px solid var(--info-line);background:var(--info-bg);padding:9px 12px;border-radius:0 8px 8px 0;margin:8px 0}
.finding.warn{border-left-color:var(--warn-line);background:var(--warn-bg)}
.finding .tag{font-size:11.5px;font-weight:600;text-transform:uppercase;letter-spacing:.04em;color:var(--ink-2);margin-right:6px}
.chart{max-width:100%;height:auto;display:block;margin:8px 0 14px}.chart text{font-size:12px}.nowrap{white-space:nowrap}
.tick{fill:var(--ink-2)}.muted{fill:var(--ink-3);font-size:11px}.val-ink{fill:var(--ink);font-size:12px;font-variant-numeric:tabular-nums}
.grid{stroke:var(--line);stroke-width:1}.axis{stroke:var(--ink-3);stroke-width:1}
.ref{stroke:var(--ink-3);stroke-width:1.2;stroke-dasharray:5 4}.zero{stroke:var(--ink-3);stroke-width:1}
.ga{fill:var(--a)}.gb{fill:var(--b)}.sa{stroke:var(--a)}.sb{stroke:var(--b)}
.dot{fill-opacity:.55;stroke-width:1.2}.mark:hover .dot,.mark:hover rect{fill-opacity:.9}
.bar{fill:var(--a)}.bar.over{fill:var(--critical)}.whisker{stroke:var(--ink);stroke-width:1.2}
.line{fill:none;stroke:var(--a);stroke-width:2;stroke-linejoin:round}.pt{fill:var(--a);stroke:var(--surface);stroke-width:2}
.legend{display:flex;flex-wrap:wrap;gap:14px;margin:0 0 6px;color:var(--ink-2);font-size:13px}
.key i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:-1px}
.key i.ga{background:var(--a)}.key i.gb{background:var(--b)}.key i.solid{border-radius:1px;width:3px;height:12px;background:var(--ink-2)}.key i.dash{border-radius:0;width:12px;height:0;border-top:2px dashed var(--ink-2);vertical-align:3px}
.table-wrap{max-width:100%;overflow-x:auto;border:1px solid var(--line);border-radius:10px;background:var(--panel)}
table{border-collapse:collapse;width:100%;font-size:13.5px;font-variant-numeric:tabular-nums}
th,td{padding:7px 10px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--ink-2);font-weight:600;font-size:12.5px;white-space:nowrap}tr:last-child td{border-bottom:0}
.pass{color:var(--good);font-weight:600}.fail{color:var(--critical);font-weight:600}.muted-t{color:var(--ink-3)}
details{margin:10px 0}summary{cursor:pointer;color:var(--ink-2);font-size:13.5px}
code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px}
footer{margin-top:48px;color:var(--ink-3);font-size:12.5px}
.fig{margin:8px 0 14px;width:fit-content;max-width:100%}.fig .chart{margin:0}
.dl{display:flex;gap:6px;justify-content:flex-end;margin:0 0 4px}
.dl button{font:12px/1 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--ink-2);background:var(--panel);
border:1px solid var(--line);border-radius:6px;padding:5px 9px;cursor:pointer}
.dl button:hover{color:var(--ink);border-color:var(--ink-3)}
@media print{.dl{display:none}}
"""


def color_overrides(colors) -> str:
    """CSS that replaces the two group colors with the given ones, in both themes."""
    if colors is None:
        return ""
    a, b = group_colors(colors)
    return f':root,:root[data-theme="dark"]{{--a:{a};--b:{b}}}'
