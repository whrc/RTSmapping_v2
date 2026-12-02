"""Slide 3: the size of the effort, in three steps — imaged, searched, checked by people.

Each step is a picture made of the data itself: the surveyed land on a map,
a grid in which one square in N is flagged, and a 100-square grid of the
review verdicts.
"""
from __future__ import annotations

import io
import logging

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

import style as st
from fetch_data import HERE, load_config

log = logging.getLogger("slide3")
US_AREA_KM2 = 9_833_517            # United States total area, for the lay comparison
GRID_COLS = 28                     # columns of the "1 in N" grid
T_MAP, T_GRID, T_WAFFLE, T_HOLD = 1.0, 1.8, 1.8, 2.6
TOP, BOTTOM = 6.72, 2.55           # shared top and bottom of the three pictures, inches
X1, X2, X3 = 0.45, 5.85, 11.35     # left edge of the three blocks, inches
LEGEND = ["confirmed", "not slumps", "unsure", "to check"]
FACES = [st.RUST, st.EDGE, st.SAND, "none"]


def _times(n: float) -> str:
    """Words for a ratio: 2.1 -> 'about twice', 3.2 -> 'about 3 times'."""
    return "about twice" if round(n) == 2 else f"about {round(n)} times"


def survey_map(cfg: dict) -> np.ndarray:
    """Render the surveyed land on a round, equal-area map of the north; returns an RGBA array."""
    proj = ccrs.LambertAzimuthalEqualArea(central_latitude=90, central_longitude=-100)
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_axes([0, 0, 1, 1], projection=proj)
    r = 2 * 6371e3 * np.sin(np.radians(90 - 41) / 2)
    ax.set_xlim(-r, r)
    ax.set_ylim(-r, r)
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.set_boundary(mpath.Path(np.column_stack([np.sin(theta), np.cos(theta)]) * 0.5 + 0.5), transform=ax.transAxes)
    ax.patch.set_facecolor(st.OCEAN)
    ax.set_frame_on(False)
    land = cfeature.NaturalEarthFeature("physical", "land", "50m")
    ax.add_feature(land, facecolor=st.LAND, edgecolor="none", zorder=1)
    domain = gpd.read_file(HERE.parent.parent / cfg["survey_domain"]).to_crs(4326)
    shapes = list(land.geometries())
    imaged = gpd.GeoSeries(shapes, crs=4326).intersection(domain.union_all())
    ax.add_geometries(imaged[~imaged.is_empty], crs=ccrs.PlateCarree(), facecolor=st.SKY, edgecolor="none", alpha=0.85, zorder=2)
    gl = ax.gridlines(crs=st.PLATE, ylocs=[60, 70, 80], xlocs=range(-180, 180, 45), color=st.RULE, linewidth=0.5, zorder=3)
    gl.n_steps = 90
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=260, transparent=True)
    plt.close(fig)
    return plt.imread(io.BytesIO(buf.getvalue()))


def waffle_counts(parts: list[int]) -> list[int]:
    """Split 100 squares among ``parts`` in proportion, by largest remainder, so they sum to 100."""
    total = sum(parts)
    raw = [100 * p / total for p in parts]
    out = [int(v) for v in raw]
    for i in sorted(range(len(parts)), key=lambda i: raw[i] - out[i], reverse=True)[:100 - sum(out)]:
        out[i] += 1
    return out


def slide_texts(s: dict) -> st.TextSet:
    """The editable texts: a label, a number and a sentence under each picture, and the review legend."""
    texts = st.TextSet()
    n = round(s["n_image_squares"] / s["n_candidates"])
    parts = [s["n_confirmed"], s["n_rejected"], s["n_unsure"], s["n_candidates"] - s["n_reviewed"]]
    blocks = [
        (X1, "01   IMAGED", f"{st.fmt_big(s['imaged_km2'])} km²",
         f"of northern land, from about 50° to 76° north: {_times(s['imaged_km2'] / US_AREA_KM2)}\n"
         f"the United States, at about {s['ground_detail_m']} m per pixel."),
        (X2, "02   SEARCHED", st.fmt_big(s["n_image_squares"]),
         f"image squares examined by the model.\nIt flagged one possible slump for every {n:,} squares."),
        (X3, f"03   CHECKED BY {s['n_reviewers']} PEOPLE", f"{s['n_reviewed']:,} of {s['n_candidates']:,}", ""),
    ]
    starts = (0.3, T_MAP + 0.2, T_MAP + T_GRID + 0.2)       # each block enters as the clip reaches its picture
    for (x, kicker, number, sub), t in zip(blocks, starts):
        texts.add(x, 4.80, kicker, 12, st.MUTED, "Medium", mono=True, track=0.1, at=t)
        texts.add(x, 5.20, number, 31, st.INK, "Medium", mono=True, at=t + 0.15, effect="rise")
        if sub:
            texts.add(x, 5.92, sub, 13.5, st.MUTED, spacing=1.45, at=t + 0.45)
    done = T_MAP + T_GRID + T_WAFFLE - 0.3
    for k, (count, label) in enumerate(zip(parts, LEGEND)):
        lx, ly = X3 + (k % 2) * 2.15, 5.92 + (k // 2) * 0.36
        texts.add(lx + 0.25, ly, f"{count:,}", 12.5, st.INK, mono=True, at=done)
        texts.add(lx + 0.95, ly, label, 12.5, st.MUTED, at=done)
    return texts


def draw(fig: plt.Figure, s: dict, map_img: np.ndarray, t: float) -> None:
    """Draw the picture (no editable text) at second ``t``; any ``t`` past the end shows the final state."""
    fig.clear()
    fw, fh = st.FIG_IN
    side = TOP - BOTTOM
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, fw)
    ax.set_ylim(0, fh)
    ax.axis("off")

    # 01 imaged
    max_ = fig.add_axes([X1 / fw, BOTTOM / fh, side / fw, side / fh])
    max_.imshow(map_img, alpha=st.ease(t / T_MAP))
    max_.axis("off")

    # 02 searched: one square in n is flagged
    n = round(s["n_image_squares"] / s["n_candidates"])
    rows = -(-n // GRID_COLS)
    pitch = min(side / rows, 4.3 / GRID_COLS)
    p = st.ease((t - T_MAP) / T_GRID)
    hit = (rows // 2 - 2) * GRID_COLS + GRID_COLS // 2 + 3
    for i in range(int(n * p)):
        cx, cy = X2 + (i % GRID_COLS) * pitch, TOP - (i // GRID_COLS + 1) * pitch
        lit = i == hit and p >= 1
        ax.add_patch(Rectangle((cx, cy), pitch * 0.8, pitch * 0.8, facecolor=st.SAND if lit else st.LAND, edgecolor="none"))
    if p >= 1:
        hx, hy = X2 + (hit % GRID_COLS) * pitch, TOP - (hit // GRID_COLS + 1) * pitch
        ax.annotate("1 flagged", xy=(hx + pitch * 0.9, hy + pitch * 0.4), xytext=(hx + pitch * 3.2, hy + pitch * 0.4),
                    fontsize=12.5, color=st.SAND, va="center", weight=600,
                    arrowprops={"arrowstyle": "-", "color": st.SAND, "linewidth": 1})

    # 03 checked by people: 100 squares, each 1% of the candidates
    parts = [s["n_confirmed"], s["n_rejected"], s["n_unsure"], s["n_candidates"] - s["n_reviewed"]]
    order = [k for k, c in enumerate(waffle_counts(parts)) for _ in range(c)]
    wp = side / 10
    p = st.ease((t - T_MAP - T_GRID) / T_WAFFLE)
    for i in range(int(100 * p)):
        k = order[i]
        cx, cy = X3 + (i % 10) * wp, TOP - (i // 10 + 1) * wp
        ax.add_patch(Rectangle((cx, cy), wp * 0.86, wp * 0.86, facecolor=FACES[k],
                               edgecolor=st.EDGE if k == 3 else "none", linewidth=1))
    for k in range(4):                                          # legend swatches; their labels are editable text
        lx, ly = X3 + (k % 2) * 2.15, 0.98 - (k // 2) * 0.36
        ax.add_patch(Rectangle((lx, ly - 0.07), 0.15, 0.15, facecolor=FACES[k], edgecolor=st.EDGE if k == 3 else "none", linewidth=1))


def main() -> int:
    """Write ``out/slide3_effort.png``, ``_art.png``, ``.texts.json``, ``.mp4`` and ``.gif``."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg, s = load_config(), st.load_stats()
    map_img = survey_map(cfg)
    fig = st.new_figure()
    end = T_MAP + T_GRID + T_WAFFLE + 0.1

    def frames():
        for i in range(round((end + T_HOLD) * st.FPS)):
            draw(fig, s, map_img, min(i / st.FPS, end))
            yield st.frame(fig)

    st.save_video(frames(), "slide3_effort")
    draw(fig, s, map_img, end)
    st.finish(fig, slide_texts(s), "slide3_effort")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
