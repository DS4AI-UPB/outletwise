from __future__ import annotations

__all__ = ["LOGO", "logo_svg"]

BODY, WHITE, SKY, GOLD = "#191970", "#ffffff", "#00a8ff", "#ffb000"
PITCH = 5
PIXEL = 4

# The owl of the logo. X: body, W: the whites of the eyes, S: the w on its chest, G: beak and feet.
OWL = (
    "X.........X",
    "XX.......XX",
    "XXXXXXXXXXX",
    "XWWWXXXWWWX",
    "XWXWXXXWXWX",
    "XWWWXGXWWWX",
    "XXXXXXXXXXX",
    "XXXXXXXXXXX",
    "XXXSXXXSXXX",
    "XXXSXXXSXXX",
    "XXXSXSXSXXX",
    ".XXXSXSXXX.",
    "..GG...GG..",
)
COLORS = {"X": BODY, "W": WHITE, "S": SKY, "G": GOLD}


def logo_svg() -> str:
    paths: dict[str, list[str]] = {color: [] for color in COLORS.values()}
    for r, row in enumerate(OWL):
        for c, pixel in enumerate(row):
            if pixel != ".":
                paths[COLORS[pixel]].append(f"M{c * PITCH} {r * PITCH}h{PIXEL}v{PIXEL}h-{PIXEL}z")
    width = len(OWL[0]) * PITCH - (PITCH - PIXEL)
    height = len(OWL) * PITCH - (PITCH - PIXEL)
    body = "".join(f'<path fill="{color}" d="{"".join(d)}"/>' for color, d in paths.items())
    return (f'<svg class="logo" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" '
            f'aria-label="outletwise" shape-rendering="crispEdges">{body}</svg>')


LOGO = logo_svg()
