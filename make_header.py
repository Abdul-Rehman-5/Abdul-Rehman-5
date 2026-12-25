"""Draws the animated profile header (assets/header-dark.svg and header-light.svg).

The route is real gradient descent with momentum on the surface drawn behind it.
To change a milestone, edit MILESTONES and run: python make_header.py  (needs numpy and matplotlib)
"""
from pathlib import Path

import numpy as np
from contourpy import contour_generator
from matplotlib import colormaps
from matplotlib.colors import to_hex
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

NAME = "Abdul Rehman"
LINES = ["AI/ML engineer", "LLM apps, RAG and agents"]
# (how far along the route, label, x offset, y offset, text anchor)
MILESTONES = [(0, "Software engineering degree, 2024", 15, 6, "start"),
              (.27, "AI/ML intern, Arch Technology", 9, -14, "start"),
              (.56, "AI/ML intern, Limeox", 15, -7, "start"),
              (1, "Now: open to remote roles", 0, 40, "middle")]
FONT = FontProperties(fname="C:/Windows/Fonts/bahnschrift.ttf")  # shortcut: Windows-only font, swap the path to run elsewhere
W, H, LOOP, START, END = 840, 330, 14, 4, 48  # size, seconds per loop, % of the loop when the route starts and ends
THEMES = {"dark": dict(bg="#0d1117", ink="#e9edf5", dim="#9aa3b2", dot="#fde725", ramp=(.95, .65)),
          "light": dict(bg="#ffffff", ink="#171b26", dim="#5c6675", dot="#d6336c", ramp=(.78, .7))}

GOAL = (690, 212)
WELLS = [(*GOAL, 1.5, 120, 80), (500, 95, .45, 70, 48), (790, 60, -.7, 90, 60), (560, 270, -.6, 80, 50), (400, 200, -.45, 90, 80)]


def loss(x, y):
    return ((x - GOAL[0]) / 420) ** 2 + ((y - GOAL[1]) / 260) ** 2 - sum(
        a * np.exp(-((x - cx) / sx) ** 2 - ((y - cy) / sy) ** 2) for cx, cy, a, sx, sy in WELLS)


def descend():
    p, v, track = np.array([392., 38.]), np.zeros(2), []
    for _ in range(400):
        track.append(p)
        grad = np.array([loss(p[0] + 1, p[1]) - loss(p[0] - 1, p[1]), loss(p[0], p[1] + 1) - loss(p[0], p[1] - 1)]) / 2
        v = .9 * v - 120 * grad
        p = p + v
    assert np.hypot(*(track[-1] - GOAL)) < 15, "route got stuck before the main valley"
    return np.array(track)


def text(s, size, x, y, anchor, attrs):
    """Text as outlines, because images on GitHub cannot load fonts."""
    tp = TextPath((0, 0), s, size=size, prop=FONT)
    box = tp.get_extents()
    x -= {"start": 0, "middle": box.x1 / 2}[anchor]
    assert x >= 0 and x + box.x1 <= W, f"label does not fit: {s}"
    d = "".join("Z" if c == 79 else {1: "M", 2: "L", 3: "Q", 4: "C"}[c] +
                " ".join(f"{px + x:.1f} {y - py:.1f}" for px, py in v.reshape(-1, 2))
                for v, c in tp.iter_segments(simplify=False, curves=True))
    return f'<path d="{d}" {attrs}/>'


def header(t):
    X, Y = np.meshgrid(np.linspace(250, W, 148), np.linspace(0, H, 83))
    Z = loss(X, Y)
    gen, viridis, (near, span) = contour_generator(X, Y, Z), colormaps["viridis"], t["ramp"]
    levels = np.linspace(Z.min() + .05, Z.max(), 20)
    contours = "".join(
        f'<path d="{"".join("M" + "L".join(f"{a:.0f} {b:.0f}" for a, b in line[::2]) for line in gen.lines(lv))}" '
        f'stroke="{to_hex(viridis(near - span * i / len(levels)))}"/>' for i, lv in enumerate(levels))

    track = descend()
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(track, axis=0).T))]
    along /= along[-1]
    route = "M" + "L".join(f"{a:.1f} {b:.1f}" for a, b in track)
    css = (f".route{{stroke-dasharray:1;animation:route {LOOP}s linear infinite}}"
           f"@keyframes route{{0%,{START}%{{stroke-dashoffset:1}}{END}%,100%{{stroke-dashoffset:0}}}}"
           f".all{{animation:all {LOOP}s infinite}}@keyframes all{{0%,95%{{opacity:1}}99%,100%{{opacity:0}}}}")
    # the dot uses CSS like everything else: SMIL runs on its own clock and drifts away from the route
    stops = np.linspace(0, 1, 61)
    xs, ys = np.interp(stops, along, track[:, 0]), np.interp(stops, along, track[:, 1])
    at = [f"{START + (END - START) * s:.2f}%" for s in stops]
    at[0], at[-1] = f"0%,{at[0]}", f"{at[-1]},100%"
    css += (f".dot{{transform:translate({xs[-1]:.1f}px,{ys[-1]:.1f}px);animation:dot {LOOP}s linear infinite}}@keyframes dot{{"
            + "".join(f"{a}{{transform:translate({x:.1f}px,{y:.1f}px)}}" for a, x, y in zip(at, xs, ys)) + "}")
    marks = ""
    for i, (frac, label, dx, dy, anchor) in enumerate(MILESTONES):
        x, y = track[np.searchsorted(along, frac)]
        at = START + (END - START) * frac
        css += f".k{i}{{animation:k{i} {LOOP}s infinite}}@keyframes k{i}{{0%,{at:.1f}%{{opacity:0}}{at + 2:.1f}%,100%{{opacity:1}}}}"
        halo = f'fill="{t["ink"]}" stroke="{t["bg"]}" stroke-width="7" stroke-linejoin="round" paint-order="stroke"'
        marks += (f'<g class="k{i}"><circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{t["bg"]}" stroke="{t["ink"]}" stroke-width="2.5"/>'
                  + text(label, 20, x + dx, y + dy, anchor, halo) + "</g>")
    css += "@media (prefers-reduced-motion:reduce){*{animation:none!important}}"
    alt = f"{NAME}, {', '.join(LINES)}. Milestones: {'; '.join(m[1] for m in MILESTONES)}."
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H + 16}" role="img" aria-label="{alt}"><style>{css}</style>'
        '<defs><linearGradient id="g"><stop offset=".38" stop-color="#000"/><stop offset=".58" stop-color="#fff"/></linearGradient>'
        f'<mask id="m"><rect width="{W}" height="{H}" fill="url(#g)"/></mask></defs>'
        f'<g mask="url(#m)" fill="none" stroke-width="1.3">{contours}</g>'
        f'<g class="all"><path class="route" pathLength="1" d="{route}" fill="none" stroke="{t["ink"]}" stroke-width="2.5" stroke-linejoin="round"/>{marks}'
        f'<circle class="dot" r="7.5" fill="{t["dot"]}"/></g>'
        + text(NAME, 52, 4, 160, "start", f'fill="{t["ink"]}"')
        + "".join(text(s, 24, 6, 200 + 32 * i, "start", f'fill="{t["dim"]}"') for i, s in enumerate(LINES)) + "</svg>")


if __name__ == "__main__":
    out = Path(__file__).parent / "assets"
    out.mkdir(exist_ok=True)
    for name, theme in THEMES.items():
        (out / f"header-{name}.svg").write_text(header(theme), encoding="utf-8")
