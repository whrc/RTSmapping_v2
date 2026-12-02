"""Slide 2: one continuous zoom, from the whole Arctic down to one slump.

Four square stops sit side by side, each linked to the next by the box it
zooms into. A scale ladder underneath gives the width of every view. In the
video each new stop opens by zooming out of the one before it; the last frame
is the still.
"""
from __future__ import annotations

import io
import logging
import math
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from PIL import Image, ImageDraw
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.merge import merge

import style as st
from fetch_data import HERE, load_config

log = logging.getLogger("slide2")
W, H = st.STILL_PX
SIDE, GAP, TOP = 872, 100, 48                 # panel side, gap between panels, top edge (pixels of the still)
LEFT = (W - 4 * SIDE - 3 * GAP) // 2
SRC = 2 * SIDE                                # stops are rendered at twice the panel size, for the zoom
FOOTBALL_FIELD_M2 = 5351.0                    # American football field with end zones, 120 x 53.33 yards
OUTLINE = "#ff9d6b"                           # slump outline on imagery: light rust, with a dark casing
T_IN, T_HOLD, T_LINK, T_ZOOM, T_END = 0.5, 0.7, 0.5, 1.3, 2.6


def _render(fig: plt.Figure) -> Image.Image:
    """Rasterise a square figure at ``SRC`` pixels."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=SRC / fig.get_figwidth(), facecolor=st.GROUND)
    plt.close(fig)
    return Image.open(buf).convert("RGB")


def _square() -> plt.Figure:
    return plt.figure(figsize=(7, 7))


def planet_image(bounds: tuple[float, float, float, float], data: Path, width_px: int = SRC) -> np.ndarray:
    """Read the Planet quads over Mercator ``bounds`` as an RGB array ``width_px`` wide, with a mild stretch."""
    srcs = [rasterio.open(p) for p in sorted((data / "planet").glob("*.tif"))]
    res = (bounds[2] - bounds[0]) / width_px
    arr, _ = merge(srcs, bounds=bounds, res=res, indexes=[1, 2, 3],
                   resampling=Resampling.average if res > srcs[0].res[0] else Resampling.cubic)
    rgb = np.moveaxis(arr, 0, -1).astype("float32")
    lo, hi = 8.0, 215.0                                   # one fixed stretch for every imagery view
    return (np.clip((rgb - lo) / (hi - lo), 0, 1) ** 0.85 * 255).astype("uint8")


def _imagery_stop(bounds: tuple[float, float, float, float], polys: gpd.GeoDataFrame, data: Path, lw: float) -> Image.Image:
    fig = _square()
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(planet_image(bounds, data), extent=(bounds[0], bounds[2], bounds[1], bounds[3]), interpolation="lanczos")
    polys.boundary.plot(ax=ax, color=st.GROUND, linewidth=lw * 2.2)
    polys.boundary.plot(ax=ax, color=OUTLINE, linewidth=lw)
    ax.set_xlim(bounds[0], bounds[2])
    ax.set_ylim(bounds[1], bounds[3])
    ax.axis("off")
    return _render(fig)


def build_stops(cfg: dict, stats: dict) -> tuple[list[Image.Image], list[tuple], list[float], list[tuple[str, str, str]]]:
    """Render the four stops.

    Returns:
        The stop images (``SRC`` square), each next stop's box inside the current one in ``SRC``
        pixels, the ground width of each view in km, and the caption of each stop.
    """
    data = HERE / cfg["data_dir"]
    site_cfg = cfg["zoom_site"]
    v = gpd.read_file(data / f"south_rts_verified_{cfg['review_cut']}.gpkg")
    conf = v[v["qc_verdict"] == "rts"]
    site = conf[conf["rts_id"] == site_cfg["rts_id"]].iloc[0]
    lon0, lat0 = float(site["centroid_lon"]), float(site["centroid_lat"])
    label = {"fontsize": 13, "color": st.MUTED, "ha": "center", "va": "center"}

    # stop 1: the whole Arctic as a round map, north up at the site's longitude
    fig = _square()
    ax = st.polar_axes(fig, min_lat=50.0, lon0=lon0)
    st.density_layer(ax, conf["centroid_lon"], conf["centroid_lat"], conf["area_m2"] / 1e6, lon0=lon0,
                     cell_km=50.0, vmin=5e-3)
    for name, lon, lat in site_cfg["arctic_labels"]:
        ax.text(*st.to_polar(lon, lat, lon0), name.upper(), zorder=4, **label)
    r = ax.get_ylim()[1]
    e1 = (-r, r, -r, r)
    s1 = _render(fig)

    # stop 2: the region, one dot per confirmed slump
    sx, sy = (float(a) for a in st.to_polar(lon0, lat0, lon0))
    h2 = site_cfg["region_km"] * 500.0
    e2 = (sx - h2, sx + h2, sy - h2, sy + h2)
    fig = _square()
    ax = st.polar_axes(fig, lon0=lon0, extent=e2, scale="10m")
    px, py = st.to_polar(conf["centroid_lon"], conf["centroid_lat"], lon0)
    ax.scatter(px, py, s=np.clip(conf["area_m2"] / 6000, 5, 70), color=st.RUST, alpha=0.75, linewidths=0, zorder=3)
    for name, lon, lat in site_cfg["region_labels"]:
        ax.text(*st.to_polar(lon, lat, lon0), name.upper(), zorder=4, **label)
    s2 = _render(fig)

    # stops 3 and 4: Planet imagery in Web Mercator
    mx, my = Transformer.from_crs(4326, 3857, always_xy=True).transform(lon0, lat0)
    merc = 1000 / math.cos(math.radians(lat0))               # Mercator metres per ground km at the site
    dx, dy = (k * merc for k in site_cfg["view_shift_km"])
    h3, h4 = (km * merc / 2 for km in site_cfg["view_km"])
    b3 = (mx + dx - h3, my + dy - h3, mx + dx + h3, my + dy + h3)
    b4 = (mx - h4, my - h4, mx + h4, my + h4)
    near = conf.cx[b3[0]:b3[2], b3[1]:b3[3]]
    s3 = _imagery_stop(b3, near, data, lw=1.5)
    s4 = _imagery_stop(b4, near.cx[b4[0]:b4[2], b4[1]:b4[3]], data, lw=3.2)

    def box(outer: tuple, inner: tuple) -> tuple:              # both (xmin, xmax, ymin, ymax) -> pixel box in SRC
        return ((inner[0] - outer[0]) / (outer[1] - outer[0]) * SRC, (outer[3] - inner[3]) / (outer[3] - outer[2]) * SRC,
                (inner[1] - outer[0]) / (outer[1] - outer[0]) * SRC, (outer[3] - inner[2]) / (outer[3] - outer[2]) * SRC)
    k = (1 + math.sin(math.radians(70))) / (1 + math.sin(math.radians(lat0)))   # stereographic scale at the site
    c3x, c3y = sx + site_cfg["view_shift_km"][0] * 1000 * k, sy + site_cfg["view_shift_km"][1] * 1000 * k
    g3 = site_cfg["view_km"][0] * 500 * k
    boxes = [box(e1, e2), box(e2, (c3x - g3, c3x + g3, c3y - g3, c3y + g3)),
             box((b3[0], b3[2], b3[1], b3[3]), (b4[0], b4[2], b4[1], b4[3]))]

    area = float(site["area_m2"])
    widths = [2 * r / 1000 / k, site_cfg["region_km"], *site_cfg["view_km"]]   # stop 1: width at the site's latitude
    captions = [
        ("01  The Arctic", f"{stats['n_confirmed']:,} slumps confirmed", "Brighter squares hold more collapsed ground."),
        (f"02  {site_cfg['name']}", "One dot, one slump", "A hotspot in the western Canadian Arctic."),
        ("03  Satellite view", "Every slump outlined", "Each outline was checked by a person."),
        ("04  One large slump", f"{area / 1e4:.0f} hectares", f"About {area / FOOTBALL_FIELD_M2:.0f} football fields of collapsed ground."),
    ]
    log.info("site rts_id=%s lat=%.3f lon=%.3f area=%.0f m2; view widths km %s", site_cfg["rts_id"], lat0, lon0, area,
             [round(w, 1) for w in widths])
    return [s1, s2, s3, s4], boxes, widths, captions


def _x(i: int) -> int:
    """Left edge of panel ``i`` in the still."""
    return LEFT + i * (SIDE + GAP)


LADDER_Y = 1490                                # the scale ladder's rule, pixels of the still
PX = W / st.FIG_IN[0]                          # pixels per inch of the still


def _km(v: float) -> str:
    return f"{v:,.0f} km" if v >= 100 else f"{v:g} km"


def panel_captions(texts: st.TextSet, captions: list[tuple[str, str, str]], at: list[float] | None = None) -> None:
    """Add the three caption lines under each of the four panels (shared with slide 4).

    ``at`` gives, per panel, the second at which its caption enters; None = there from the start.
    """
    y = TOP + SIDE
    for i, (kicker, head, sub) in enumerate(captions):
        t = at[i] if at else None
        texts.add(_x(i) / PX, (y + 44) / PX, kicker.upper(), 9, st.MUTED, "Medium", mono=True, track=0.1, at=t)
        texts.add(_x(i) / PX, (y + 100) / PX, head, 19.2, st.INK, "SemiBold", at=t)
        texts.add(_x(i) / PX, (y + 196) / PX, sub, 10.8, st.MUTED, at=t)


def slide_texts(widths: list[float], captions: list[tuple[str, str, str]]) -> st.TextSet:
    """The editable texts: panel captions and the scale ladder's labels."""
    texts = st.TextSet()
    step = T_HOLD + T_LINK + T_ZOOM                         # the clip opens one panel per step
    at = [0.3] + [T_IN + (i + 1) * step - 0.3 for i in range(3)]
    panel_captions(texts, captions, at)
    texts.add(_x(0) / PX, (LADDER_Y - 150) / PX, "WIDTH OF EACH VIEW", 9, st.MUTED, "Medium", mono=True, track=0.1)
    texts.add((_x(3) + SIDE) / PX, (LADDER_Y - 150) / PX,
              f"About {round(widths[0] / widths[-1], -2):,.0f} times closer, in three steps", 10.8, st.MUTED, align="right",
              at=at[3] + 0.5)
    for i, wkm in enumerate(widths):
        texts.add((_x(i) + SIDE / 2) / PX, (LADDER_Y - 100) / PX, _km(round(wkm, -2) if wkm >= 1000 else wkm), 17.4, st.INK,
                  "Medium", mono=True, align="center", at=at[i], effect="rise")
        if i:
            texts.add((_x(i) - GAP / 2) / PX, (LADDER_Y + 36) / PX, f"× {widths[i - 1] / wkm:,.0f}", 11.4, st.ACCENT,
                      mono=True, align="center", at=at[i] + 0.2)
    return texts


def zoom_frame(a: Image.Image, b: Image.Image, t_rect: tuple, t: float, size: int) -> Image.Image:
    """One frame of the move from stop ``a`` into stop ``b``, which sits at ``t_rect`` inside ``a``."""
    src = a.size[0]
    ratio = (t_rect[2] - t_rect[0]) / src
    s = ratio ** t
    f = (1 - s) / (1 - ratio)
    cx0, cy0, cw = t_rect[0] * f, t_rect[1] * f, src * s
    out = a.crop((round(cx0), round(cy0), round(cx0 + cw), round(cy0 + cw))).resize((size, size), Image.BILINEAR)
    kx = size / cw
    box = [round((t_rect[0] - cx0) * kx), round((t_rect[1] - cy0) * kx),
           min(round((t_rect[2] - cx0) * kx), size), min(round((t_rect[3] - cy0) * kx), size)]
    out = Image.blend(out, Image.new("RGB", (size, size), st.GROUND), st.ease((t - 0.45) / 0.4))
    alpha = st.ease((t - 0.35) / 0.5)
    if alpha > 0 and box[2] - box[0] >= 8 and box[3] - box[1] >= 8:
        inset = b.resize((box[2] - box[0], box[3] - box[1]), Image.BILINEAR)
        out.paste(Image.blend(out.crop(tuple(box)), inset, alpha), tuple(box))
    return out


def compose(panels: list[Image.Image | None], boxes: list[tuple], link: list[float], credit: str) -> Image.Image:
    """Put the picture together, without its editable texts.

    Args:
        panels: Image shown in each of the four panels (``SIDE`` square), or None for an empty panel.
        boxes: Each next stop's box inside the current stop, in ``SRC`` pixels.
        link: Progress 0..1 of each of the three zoom links (box, then lines to the next panel).
        credit: Imagery credit drawn on the two satellite panels.

    Returns:
        The 3840x1680 picture.
    """
    img = Image.new("RGB", (W, H), st.GROUND)
    d = ImageDraw.Draw(img, "RGBA")
    f = st.font(24)
    for i, p in enumerate(panels):
        if p is None:
            continue
        img.paste(p, (_x(i), TOP))
        if i >= 2:
            w = d.textlength(credit, font=f)
            d.rectangle((_x(i) + SIDE - w - 28, TOP + SIDE - 48, _x(i) + SIDE, TOP + SIDE), fill=(20, 20, 19, 190))
            d.text((_x(i) + SIDE - w - 14, TOP + SIDE - 40), credit, font=f, fill=st.INK)
    for i, p in enumerate(link):
        if p <= 0:
            continue
        x0, y0, x1, y1 = (v * SIDE / SRC for v in boxes[i])
        if x1 - x0 < 16:                                       # keep a tiny box visible
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            x0, y0, x1, y1 = cx - 8, cy - 8, cx + 8, cy + 8
        bx0, by0, bx1, by1 = _x(i) + x0, TOP + y0, _x(i) + x1, TOP + y1
        d.rectangle((bx0, by0, bx1, by1), outline=st.ACCENT, width=5)
        grow = st.ease((p - 0.4) / 0.6)                        # the two lines reach for the next panel
        if grow > 0:
            nx = _x(i + 1)
            for (sx, sy), (ex, ey) in (((bx1, by0), (nx, TOP)), ((bx1, by1), (nx, TOP + SIDE))):
                d.line((sx, sy, sx + (ex - sx) * grow, sy + (ey - sy) * grow), fill=st.ACCENT, width=3)
    d.line((_x(0), LADDER_Y, _x(3) + SIDE, LADDER_Y), fill=st.RULE, width=3)
    for i in range(4):
        cx = _x(i) + SIDE // 2
        d.line((cx, LADDER_Y - 18, cx, LADDER_Y + 18), fill=st.INK, width=4)
    return img


def frames(stops: list[Image.Image], boxes: list[tuple], credit: str):
    """Yield the video frames (picture only; the texts are on the slide). The last one equals the still."""
    small = [s.resize((SIDE, SIDE), Image.LANCZOS) for s in stops]
    ground = Image.new("RGB", (SIDE, SIDE), st.GROUND)
    panels: list[Image.Image | None] = [None] * 4
    link = [0.0] * 3

    def shot() -> np.ndarray:
        return np.asarray(compose(panels, boxes, link, credit).resize(st.VIDEO_PX, Image.LANCZOS))

    def steps(seconds: float):
        n = max(round(seconds * st.FPS), 1)
        return ((j + 1) / n for j in range(n))

    for t in steps(T_IN):
        panels[0] = Image.blend(ground, small[0], st.ease(t))
        yield shot()
    for i in range(3):
        for _ in steps(T_HOLD):
            yield shot()
        for t in steps(T_LINK):
            link[i] = t
            yield shot()
        for t in steps(T_ZOOM):
            panels[i + 1] = zoom_frame(stops[i], stops[i + 1], boxes[i], t * t * (3 - 2 * t), SIDE)
            yield shot()
        panels[i + 1] = small[i + 1]
    for _ in steps(T_END):
        yield shot()


def main() -> int:
    """Write ``out/slide2_zoom.png``, ``_art.png``, ``.texts.json``, ``.mp4`` and ``.gif``."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    stops, boxes, widths, captions = build_stops(cfg, st.load_stats())
    small = [s.resize((SIDE, SIDE), Image.LANCZOS) for s in stops]
    st.finish(compose(small, boxes, [1.0] * 3, cfg["planet_credit"]), slide_texts(widths, captions), "slide2_zoom")
    st.save_video(frames(stops, boxes, cfg["planet_credit"]), "slide2_zoom")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
