"""Slide 7: what's next — the 2019-2025 record, 2026 onward, and what a yearly map gives.

Built for talking through, in three steps the presenter controls:

1. on entry, a short clip draws the 2019-2025 record (timeline and the growing slump);
2. first click: 2026 onward fades in — a map every year, later several each summer;
3. second click: what a yearly map gives.

So the picture comes as a base (with its clip) and two transparent layers; the
texts carry the name of the step that reveals them. The growing slump is an
illustration, made by scaling one real outline.
"""
from __future__ import annotations

import io
import logging

import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from PIL import Image
from shapely import affinity
from shapely.geometry.base import BaseGeometry

import style as st
from fetch_data import HERE, load_config

log = logging.getLogger("slide7")
STEP_S, HOLD_S = 0.5, 0.8
DONE = ("Mapped",)                  # statuses drawn as a filled dot
READY = ("Imagery ready", "Imagery partly ready")
Y_LINE = 5.55                       # the timeline, inches from the bottom
X_PAST0, X_STEP = 0.95, 1.12        # first year and spacing of the years
X_OFTEN = (12.25, 15.2)             # the "more often" stretch of the timeline
RING_AT, RING_W = (5.25, 0.98), 3.2  # lower-right anchor of the slump outlines, and width of the latest real one
CHAIN = [("One map per year", "the same method, summer after summer"),
         ("How fast each slump grows", "area gained from one year to the next"),
         ("Carbon newly exposed each year", "growth multiplied by the carbon in that ground"),
         ("Better climate projections", "abrupt thaw as a measured input, not a gap")]
CHAIN_Y = (3.42, 2.74, 2.06, 1.38)


def _axes(fig: plt.Figure) -> plt.Axes:
    fig.clear()
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, st.FIG_IN[0])
    ax.set_ylim(0, st.FIG_IN[1])
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


def _ring(shape: BaseGeometry, f: float) -> tuple[list[float], list[float]]:
    """The outline scaled by ``f`` about its downslope end, in figure inches."""
    minx, miny, maxx, _ = shape.bounds
    k = RING_W / (maxx - minx)
    gx, gy = affinity.scale(shape, f, f, origin=(maxx, miny)).exterior.xy
    return [RING_AT[0] + (a - maxx) * k for a in gx], [RING_AT[1] + (b - miny) * k for b in gy]


def _xs(cfg: dict) -> tuple[list[float], list[float]]:
    """X position of each past year and each future year on the timeline."""
    n = len(cfg["timeline"]["years"])
    past = [X_PAST0 + i * X_STEP for i in range(n)]
    return past, [past[-1] + (j + 1) * X_STEP + 0.2 for j in range(len(cfg["timeline"]["future"]))]


def draw_base(fig: plt.Figure, cfg: dict, shape: BaseGeometry, t: float) -> None:
    """Step 1 picture at second ``t``: the 2019-2025 timeline and the slump's yearly outlines appear in order."""
    ax = _axes(fig)
    years = cfg["timeline"]["years"]
    n = len(years)
    xs, _ = _xs(cfg)
    ramp = matplotlib.colormaps["lajolla_on_dark"]
    ax.plot([xs[0], xs[-1]], [Y_LINE, Y_LINE], color=st.RULE, linewidth=1.5, zorder=1)
    ax.plot([0.55, 15.45], [4.5, 4.5], color=st.RULE, linewidth=1)
    for i, (year, status) in reversed(list(enumerate(years.items()))):
        p = st.ease((t - i * STEP_S) / 0.4)
        if p <= 0:
            continue
        colour = ramp(0.15 + 0.85 * i / (n - 1))
        filled = status in DONE or status in READY
        ax.add_patch(Circle((xs[i], Y_LINE), 0.15, facecolor=colour if status in DONE else st.GROUND,
                            edgecolor=colour if filled else st.EDGE, linewidth=2.2, alpha=p, zorder=2))
        if status in READY:
            ax.add_patch(Circle((xs[i], Y_LINE), 0.06, facecolor=colour, edgecolor="none", alpha=p, zorder=3))
        px, py = _ring(shape, 0.42 + 0.58 * i / (n - 1))
        ax.fill(px, py, facecolor=colour, alpha=0.10 * p, edgecolor="none")
        ax.plot(px, py, color=colour, linewidth=1.8, alpha=p)
        ax.text(min(px) + 0.05, max(py) - 0.08, str(year), fontsize=8.5, family="monospace", color=colour, alpha=p, va="top")


def draw_future(fig: plt.Figure, cfg: dict, shape: BaseGeometry) -> None:
    """Step 2 layer: the timeline carried on past 2025, and the outlines still to come."""
    ax = _axes(fig)
    xs, fx = _xs(cfg)
    ax.plot([xs[-1] + 0.15, X_OFTEN[1]], [Y_LINE, Y_LINE], color=st.ACCENT, linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate("", xy=(X_OFTEN[1] + 0.3, Y_LINE), xytext=(X_OFTEN[1], Y_LINE),
                arrowprops={"arrowstyle": "-|>", "color": st.ACCENT, "linewidth": 1.5})
    for j, x in enumerate(fx):
        ax.add_patch(Circle((x, Y_LINE), 0.15, facecolor=st.GROUND, edgecolor=st.ACCENT, linewidth=2.2, zorder=2))
        px, py = _ring(shape, 1 + 0.085 * (j + 1))
        ax.plot(px, py, color=st.ACCENT, linewidth=1.4, linestyle=(0, (4, 3)))
        ax.text(min(px) + 0.05, max(py) - 0.08, str(cfg["timeline"]["future"][j]), fontsize=8.5, family="monospace",
                color=st.ACCENT, va="top")
    for x in np.arange(X_OFTEN[0], X_OFTEN[1] - 0.05, 0.21):     # several maps each summer: ticks packed closer
        ax.plot([x, x], [Y_LINE - 0.13, Y_LINE + 0.13], color=st.ACCENT, linewidth=1.6, zorder=2)


def draw_gives(fig: plt.Figure) -> None:
    """Step 3 layer: the connectors between the four results (their words are editable text)."""
    ax = _axes(fig)
    for y0, y1 in zip(CHAIN_Y[:-1], CHAIN_Y[1:]):
        ax.plot([7.07, 7.07], [y0 - 0.2, y1 + 0.2], color=st.EDGE, linewidth=1)


def slide_texts(cfg: dict) -> st.TextSet:
    """The editable texts, each tagged with the step that reveals it ("" = from the start)."""
    texts = st.TextSet()
    fh = st.FIG_IN[1]
    tl = cfg["timeline"]
    xs, fx = _xs(cfg)
    first, last = list(tl["years"])[0], list(tl["years"])[-1]
    texts.add(0.55, 0.2, f"{first} TO {last}   THE RECORD WE ARE BUILDING", 12, st.MUTED, "Medium", mono=True, track=0.1)
    for x, (year, status) in zip(xs, tl["years"].items()):
        on = status in DONE or status in READY
        texts.add(x, fh - Y_LINE - 0.78, str(year), 19, st.INK, "Medium", mono=True, align="center")
        texts.add(x, fh - Y_LINE + 0.3, status.replace(" ", "\n", 1) if len(status) > 8 else status, 10.5,
                  st.INK if on else st.MUTED, align="center", spacing=1.25)
    texts.add(0.55, 6.22, "ILLUSTRATION", 12, st.MUTED, "Medium", mono=True, track=0.1)
    texts.add(0.55, 6.5, "The same slump, year after year: each line is one summer.", 12, st.MUTED)
    texts.add(15.45, 6.52, f"Year status as of {tl['as_of']}. The same method is planned for every year.", 10.5, st.MUTED, align="right")

    g = "future"
    texts.add(fx[0] - 0.45, 0.2, f"{tl['future'][0]} ONWARD   EVERY YEAR, THEN MORE OFTEN", 12, st.ACCENT, "Medium", mono=True,
              track=0.1, group=g)
    for x, year in zip(fx, tl["future"]):
        texts.add(x, fh - Y_LINE - 0.78, str(year), 19, st.INK, "Medium", mono=True, align="center", group=g)
        texts.add(x, fh - Y_LINE + 0.3, "Yearly map", 10.5, st.INK, align="center", group=g)
    mid = sum(X_OFTEN) / 2
    texts.add(mid, fh - Y_LINE - 0.72, "later", 15, st.INK, "Medium", mono=True, align="center", group=g)
    texts.add(mid, fh - Y_LINE + 0.3, "Several maps each summer:\nslumps caught as they grow", 10.5, st.INK, align="center",
              spacing=1.25, group=g)

    g = "gives"
    texts.add(6.9, fh - 4.12, "WHAT A YEARLY MAP GIVES", 12, st.MUTED, "Medium", mono=True, track=0.1, group=g)
    for j, ((head, sub), y) in enumerate(zip(CHAIN, CHAIN_Y)):
        texts.add(6.9, fh - y - 0.11, f"0{j + 1}", 13, st.ACCENT if j == len(CHAIN) - 1 else st.MUTED, mono=True, group=g)
        texts.add(7.55, fh - y - 0.16, head, 17, st.INK, "SemiBold", group=g)
        texts.add(11.55, fh - y - 0.11, sub, 12.5, st.MUTED, group=g)
    return texts


def _layer(fig: plt.Figure) -> Image.Image:
    """Rasterise a figure at 3840x1680 with a transparent ground."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=st.STILL_PX[0] / fig.get_figwidth(), transparent=True)
    return Image.open(buf).convert("RGBA")


def main() -> int:
    """Write the base picture, its clip, the two layers, the texts, and the full still."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    out = HERE / cfg["out_dir"]
    v = gpd.read_file(HERE / cfg["data_dir"] / f"south_rts_verified_{cfg['review_cut']}.gpkg",
                      where=f"rts_id = {cfg['zoom_site']['rts_id']}")
    shape = v.geometry.iloc[0].simplify(10)
    shape = max(shape.geoms, key=lambda g: g.area) if shape.geom_type == "MultiPolygon" else shape
    fig = st.new_figure()
    end = len(cfg["timeline"]["years"]) * STEP_S + 0.4

    def frames():
        for i in range(round((end + HOLD_S) * st.FPS)):
            draw_base(fig, cfg, shape, min(i / st.FPS, end))
            yield st.frame(fig)

    st.save_video(frames(), "slide7_next")
    draw_base(fig, cfg, shape, end)
    base = Image.open(st.save_still(fig, "slide7_next_base")).convert("RGBA")
    draw_future(fig, cfg, shape)
    future = _layer(fig)
    future.save(out / "slide7_next_future.png")
    draw_gives(fig)
    gives = _layer(fig)
    gives.save(out / "slide7_next_gives.png")
    full = Image.alpha_composite(Image.alpha_composite(base, future), gives).convert("RGB")
    st.finish(full, slide_texts(cfg), "slide7_next")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
