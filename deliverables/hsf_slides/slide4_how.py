"""Slide 4: how the map is made — satellite image, model, human check, open map.

Same four-panel strip as slide 2: one real example carried through the steps,
with the tool behind each step named on a line underneath.
"""
from __future__ import annotations

import logging
import math

import geopandas as gpd
import numpy as np
from PIL import Image, ImageDraw
from pyproj import Transformer

import style as st
from fetch_data import HERE, load_config
from slide2_zoom import H, LADDER_Y, OUTLINE, PX, SIDE, SRC, TOP, W, _render, _square, _x, panel_captions, planet_image

log = logging.getLogger("slide4")
CROP_KM = 2.4                       # ground width of the example crop


def _crop_panel(img: np.ndarray, b: tuple[float, float, float, float], polys: gpd.GeoDataFrame | None,
                fill: bool) -> Image.Image:
    """The example crop, bare, with the model's flags filled in, or with outlines only."""
    fig = _square()
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, extent=(b[0], b[2], b[1], b[3]), interpolation="lanczos")
    if polys is not None and fill:
        polys.plot(ax=ax, facecolor=OUTLINE, edgecolor="none", alpha=0.6)
    elif polys is not None:
        polys.boundary.plot(ax=ax, color=st.GROUND, linewidth=7)
        polys.boundary.plot(ax=ax, color=OUTLINE, linewidth=3.2)
    ax.set_xlim(b[0], b[2])
    ax.set_ylim(b[1], b[3])
    ax.axis("off")
    return _render(fig).resize((SIDE, SIDE), Image.LANCZOS)


def main() -> int:
    """Write ``out/slide4_how.png``."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg, s = load_config(), st.load_stats()
    data = HERE / cfg["data_dir"]
    v = gpd.read_file(data / f"south_rts_verified_{cfg['review_cut']}.gpkg")
    conf = v[v["qc_verdict"] == "rts"]
    site = conf[conf["rts_id"] == cfg["zoom_site"]["rts_id"]].iloc[0]
    mx, my = Transformer.from_crs(4326, 3857, always_xy=True).transform(site["centroid_lon"], site["centroid_lat"])
    half = CROP_KM * 1000 / math.cos(math.radians(site["centroid_lat"])) / 2
    b = (mx - half, my - half, mx + half, my + half)
    img = planet_image(b, data, width_px=SRC)
    near = v.cx[b[0]:b[2], b[1]:b[3]]

    fig = _square()                                         # panel 4: the confirmed slumps on a round map
    ax = st.polar_axes(fig, min_lat=50.0)
    st.density_layer(ax, conf["centroid_lon"], conf["centroid_lat"], conf["area_m2"] / 1e6, cell_km=50.0, vmin=5e-3)
    panels = [_crop_panel(img, b, None, False), _crop_panel(img, b, near, True),
              _crop_panel(img, b, near[near["rts_id"] == site["rts_id"]], False), _render(fig).resize((SIDE, SIDE), Image.LANCZOS)]

    out = Image.new("RGB", (W, H), st.GROUND)
    for i, p in enumerate(panels):
        out.paste(p, (_x(i), TOP))
    d = ImageDraw.Draw(out, "RGBA")
    # verdict buttons on panel 3, as the review screen shows them
    bw, bh, by = 262, 84, TOP + SIDE - 116
    for j, (label, on) in enumerate((("Slump", True), ("Not a slump", False), ("Unsure", False))):
        bx = _x(2) + 26 + j * (bw + 17)
        d.rectangle((bx, by, bx + bw, by + bh), fill=st.INK if on else (20, 20, 19, 215), outline=st.INK, width=3)
        f = st.font(36, "SemiBold" if on else "Medium")
        d.text((bx + bw / 2 - d.textlength(label, font=f) / 2, by + 20), label, font=f, fill=st.GROUND if on else st.INK)
    credit, f = cfg["planet_credit"], st.font(24)
    cw = d.textlength(credit, font=f)
    d.rectangle((_x(0) + SIDE - cw - 28, TOP + SIDE - 48, _x(0) + SIDE, TOP + SIDE), fill=(20, 20, 19, 190))
    d.text((_x(0) + SIDE - cw - 14, TOP + SIDE - 40), credit, font=f, fill=st.INK)
    for i in range(3):                                      # arrows between the steps
        x0, x1, y = _x(i) + SIDE + 22, _x(i + 1) - 22, TOP + SIDE // 2
        d.line((x0, y, x1, y), fill=st.ACCENT, width=5)
        d.polygon([(x1, y), (x1 - 22, y - 16), (x1 - 22, y + 16)], fill=st.ACCENT)

    steps = [
        ("01  Satellites", "Image the north", f"Every summer, at about {s['ground_detail_m']} m per pixel.", "PlanetScope imagery"),
        ("02  AI model", "Flags possible slumps", f"Trained on {s['n_training_squares']:,} labelled image squares.",
         f"Deep learning, {s['n_models']} models"),
        ("03  People", "Check every flag", "Slump, not a slump, or unsure.", f"{s['n_reviewers']} reviewers, web app"),
        ("04  Open map", "Shared with everyone", "Being archived at the Arctic Data Center.", "Open archive + web map"),
    ]
    d.line((_x(0), LADDER_Y, _x(3) + SIDE, LADDER_Y), fill=st.RULE, width=3)
    texts = st.TextSet()
    panel_captions(texts, [step[:3] for step in steps])
    texts.add(_x(0) / PX, (LADDER_Y - 150) / PX, "THE TOOL BEHIND EACH STEP", 9, st.MUTED, "Medium", mono=True, track=0.1)
    for i, step in enumerate(steps):
        cx = _x(i) + SIDE // 2
        d.line((cx, LADDER_Y - 18, cx, LADDER_Y + 18), fill=st.INK, width=4)
        texts.add(cx / PX, (LADDER_Y - 92) / PX, step[3], 13.8, st.INK, "Medium", mono=True, align="center")
    st.finish(out, texts, "slide4_how")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
