"""Shared look for the slide figures: fonts, colours, polar map, still and video output.

Everything comes from Yili Yang's visual system (``visual_preference.py``, dark
theme, the default for slides): the stone ground, Albert Sans for text, IBM Plex
Mono for numbers, the Earth data colours and the lichen accent. The fonts are
fetched into ``fonts/`` by ``fetch_data.py``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import imageio.v2 as imageio
import matplotlib
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, LogNorm
from PIL import Image, ImageDraw, ImageFont
from pyproj import Transformer

import visual_preference as vp
from fetch_data import HERE, load_config

matplotlib.use("Agg")
for _path in sorted((HERE / "fonts").glob("*-*.ttf")):
    if "VF" not in _path.name:
        font_manager.fontManager.addfont(str(_path))
vp.use("dark")
matplotlib.rcParams.update({"axes.grid": False})

# tokens of the dark theme (manual.md, "The ground")
GROUND, SURFACE, RAISED, RULE, EDGE, MUTED, INK = "#141413", "#1c1c1b", "#242522", "#363734", "#6e6f6c", "#a0a09d", "#e8e7e3"
ACCENT = vp.ACCENTS["dark"]["lichen"]          # marks the one focus of a view; never a data colour
LAND, OCEAN = "#30312e", SURFACE                # judgement: sea on ``surface`` so a map reads as a panel; land a step above ``raised``
SKY, RUST, SPRUCE, SAND, DUSK, OCHRE = vp.GROUPS["dark"]
# lajolla without its near-black start, so the smallest values still show on the dark ground
matplotlib.colormaps.register(ListedColormap(vp.COLORMAPS["lajolla"][70:], name="lajolla_on_dark"))
# soil carbon on the dark ground: pale sand is little carbon, deep red is much (bilbao, the system's map for soil,
# reversed; judgement: cut at both ends so the lightest is not white like the marks and the darkest still shows on the land tone)
matplotlib.colormaps.register(LinearSegmentedColormap.from_list(
    "carbon_on_dark", [vp.COLORMAPS["bilbao"][k] for k in (215, 180, 140, 100, 60, 30)]))
PLATE = ccrs.PlateCarree()
FIG_IN = (16.0, 7.0)   # figure area of a 16:9 slide below its title band
STILL_PX, VIDEO_PX = (3840, 1680), (1920, 840)
FPS = 30


def load_stats() -> dict:
    """Read ``out/stats.json`` written by ``stats.py``."""
    return json.loads((HERE / load_config()["out_dir"] / "stats.json").read_text())


def fmt_big(n: float) -> str:
    """Format a count for a lay reader: ``41567572 -> '41.6 million'``, ``12700 -> '12,700'``."""
    if n >= 1e9:
        return f"{n / 1e9:.1f} billion"
    if n >= 1e6:
        return f"{n / 1e6:.1f} million"
    return f"{n:,.0f}"


def font(size: int, weight: str = "Regular", mono: bool = False) -> ImageFont.FreeTypeFont:
    """A Pillow font from ``fonts/``: Albert Sans, or IBM Plex Mono when ``mono``. Weights: Regular, Medium, SemiBold."""
    return ImageFont.truetype(str(HERE / "fonts" / f"{'IBMPlexMono' if mono else 'AlbertSans'}-{weight}.ttf"), size)


def new_figure() -> plt.Figure:
    """A figure for the slide's picture area; ``save_still`` writes 3840x1680, ``frame`` 1920x840."""
    return plt.figure(figsize=FIG_IN)


def to_polar(lon: np.ndarray, lat: np.ndarray, lon0: float = -45.0) -> tuple[np.ndarray, np.ndarray]:
    """Project WGS84 degrees to north polar stereographic metres (EPSG:3413 when ``lon0`` is -45)."""
    t = Transformer.from_crs("EPSG:4326", f"+proj=stere +lat_0=90 +lat_ts=70 +lon_0={lon0} +datum=WGS84", always_xy=True)
    return t.transform(np.asarray(lon), np.asarray(lat))


def polar_axes(fig: plt.Figure, rect: list[float] | None = None, min_lat: float = 55.0, lon0: float = -45.0,
               extent: tuple[float, float, float, float] | None = None, scale: str = "50m") -> plt.Axes:
    """Add a north-polar map with land, a graticule and no frame.

    Args:
        fig: Figure to draw on.
        rect: Axes rectangle in figure fractions; the whole figure when None.
        min_lat: Edge latitude of the round whole-Arctic map drawn when ``extent`` is None.
        lon0: Longitude that points straight down from the pole.
        extent: ``(xmin, xmax, ymin, ymax)`` in projected metres, overriding ``min_lat``.
        scale: Natural Earth scale, "50m" or "10m".

    Returns:
        The map axes.
    """
    ax = fig.add_axes(rect or [0, 0, 1, 1], projection=ccrs.NorthPolarStereo(central_longitude=lon0, true_scale_latitude=70))
    if extent is None:                       # whole Arctic: a round map out to min_lat
        r = float(np.hypot(*to_polar(lon0, min_lat, lon0)))
        extent = (-r, r, -r, r)
        theta = np.linspace(0, 2 * np.pi, 200)
        ax.set_boundary(mpath.Path(np.column_stack([np.sin(theta), np.cos(theta)]) * 0.5 + 0.5), transform=ax.transAxes)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", scale), facecolor=LAND, edgecolor="none", zorder=1)
    ax.add_feature(cfeature.NaturalEarthFeature("physical", "lakes", scale), facecolor=OCEAN, edgecolor="none", zorder=1.1)
    gl = ax.gridlines(crs=PLATE, ylocs=[60, 70, 80], xlocs=range(-180, 180, 45), color=RULE, linewidth=0.5, zorder=1.2)
    gl.n_steps = 90
    ax.set_frame_on(False)
    ax.patch.set_facecolor(OCEAN)
    return ax


def density_layer(ax: plt.Axes, lon: np.ndarray, lat: np.ndarray, weight: np.ndarray | None = None,
                  cell_km: float = 25.0, lon0: float = -45.0, cmap: str = "lajolla_on_dark", vmin: float | None = None,
                  vmax: float | None = None, alpha: float = 1.0, zorder: float = 2.0):
    """Draw slump density on a polar map: points binned into equal cells, log colour scale.

    Args:
        ax: Axes from ``polar_axes``.
        lon: Point longitudes, degrees.
        lat: Point latitudes, degrees.
        weight: Value summed per cell (for example area in km2); count when None.
        cell_km: Cell size in kilometres.
        lon0: The ``lon0`` the axes were made with.
        cmap: Colour map name.
        vmin: Lower colour limit; smallest non-empty cell when None.
        vmax: Upper colour limit; 99.5th percentile when None.
        alpha: Layer opacity.
        zorder: Drawing order.

    Returns:
        The mesh, for a colour bar.
    """
    x, y = to_polar(lon, lat, lon0)
    lim = max(np.abs(ax.get_xlim()).max(), np.abs(ax.get_ylim()).max())
    edges = np.arange(-lim, lim + cell_km * 1000, cell_km * 1000)
    h, _, _ = np.histogram2d(x, y, bins=[edges, edges], weights=weight)
    h = np.ma.masked_less_equal(h.T, 0)
    norm = LogNorm(vmin=vmin or float(h.min()), vmax=vmax or float(np.percentile(h.compressed(), 99.5)))
    return ax.pcolormesh(edges, edges, h, cmap=cmap, norm=norm, alpha=alpha, zorder=zorder, rasterized=True)


def save_still(fig: plt.Figure, name: str, out_dir: Path | None = None) -> Path:
    """Write ``<name>.png`` at 3840x1680."""
    out = out_dir or HERE / load_config()["out_dir"]
    path = out / f"{name}.png"
    fig.savefig(path, dpi=STILL_PX[0] / fig.get_figwidth(), facecolor=GROUND)
    return path


def frame(fig: plt.Figure) -> np.ndarray:
    """Render a figure to a 1920x840 RGB array for ``save_video``."""
    fig.set_dpi(VIDEO_PX[0] / fig.get_figwidth())
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def save_video(frames: Iterable[np.ndarray], name: str, out_dir: Path | None = None) -> tuple[Path, Path]:
    """Write ``<name>.mp4`` (30 fps, H.264 yuv420p) and ``<name>.gif`` (one third size, 10 fps).

    Args:
        frames: RGB arrays, all one size with even width and height.
        name: File stem.
        out_dir: Folder; the configured ``out_dir`` when None.

    Returns:
        Paths of the MP4 and the GIF.
    """
    out = out_dir or HERE / load_config()["out_dir"]
    mp4, gif = out / f"{name}.mp4", out / f"{name}.gif"
    small = []
    with imageio.get_writer(mp4, fps=FPS, codec="libx264", pixelformat="yuv420p", quality=8,
                            macro_block_size=None) as w:
        for i, f in enumerate(frames):
            w.append_data(f)
            if i % 3 == 0:
                small.append(Image.fromarray(f).resize((f.shape[1] // 3, f.shape[0] // 3), Image.LANCZOS))
    small[0].save(gif, save_all=True, append_images=small[1:], duration=1000 * 3 // FPS, loop=0, optimize=True)
    return mp4, gif


def ease(t: float) -> float:
    """Ease-out curve on 0..1 (no bounce)."""
    return 1 - (1 - min(max(t, 0.0), 1.0)) ** 3


EFFECTS = {"fade", "rise", "wipe"}          # how a text or bar can enter in the deck


class TextSet:
    """The texts (and chart bars) of one slide, kept apart from its picture so the deck can hold them as editable shapes.

    Positions are inches from the top-left corner of the 16 x 7 in picture; ``y`` is the top of the first line.
    Sizes are points at that picture size.
    """

    def __init__(self) -> None:
        self.items: list[dict] = []

    def add(self, x: float, y: float, text: str, size: float, color: str = INK, weight: str = "Regular",
            mono: bool = False, align: str = "left", spacing: float = 1.3, track: float = 0.0, group: str = "",
            at: float | None = None, effect: str = "fade") -> None:
        """Add one text.

        Args:
            x: Left edge, centre or right edge (by ``align``), inches.
            y: Top of the first line, inches.
            text: The text; ``\n`` starts a new line.
            size: Font size in points.
            color: Hex colour.
            weight: "Regular", "Medium" or "SemiBold".
            mono: IBM Plex Mono when true (numbers and labels), else Albert Sans.
            align: "left", "center" or "right".
            spacing: Line advance as a multiple of the font size.
            track: Letter-spacing as a fraction of the font size (labels use 0.1).
            group: Name of the click step that reveals this text in the deck; empty = always shown.
            at: Seconds after the slide appears at which the text enters by itself; None = there from the start.
            effect: How it enters: "fade", or "rise" (fade while moving up) for a key number.
        """
        if effect not in EFFECTS:
            raise ValueError(f"effect must be one of {sorted(EFFECTS)}, not {effect!r}")
        self.items.append({"kind": "text", "x": x, "y": y, "text": text, "size": size, "color": color, "weight": weight,
                           "mono": mono, "align": align, "spacing": spacing, "track": track, "group": group, "at": at,
                           "effect": effect})

    def add_bar(self, x: float, y: float, width: float, height: float, color: str, at: float | None = None,
                group: str = "") -> None:
        """Add a bar of a chart as its own shape, so the deck can grow it from the left (``at`` seconds after entry)."""
        self.items.append({"kind": "bar", "x": x, "y": y, "w": width, "h": height, "color": color, "group": group, "at": at,
                           "effect": "wipe"})

    def render(self, img: Image.Image, groups: set[str] | None = None) -> Image.Image:
        """Draw the texts onto a copy of ``img`` (any width; height follows 16:7). ``groups`` limits the click steps drawn."""
        out = img.copy()
        d = ImageDraw.Draw(out)
        ppi = out.width / FIG_IN[0]
        for it in self.items:
            if groups is not None and it["group"] and it["group"] not in groups:
                continue
            if it["kind"] == "bar":
                d.rectangle((it["x"] * ppi, it["y"] * ppi, (it["x"] + it["w"]) * ppi, (it["y"] + it["h"]) * ppi), fill=it["color"])
                continue
            px = it["size"] / 72 * ppi
            f = font(round(px), it["weight"], it["mono"])
            for n, line in enumerate(it["text"].split("\n")):
                width = sum(d.textlength(ch, font=f) + it["track"] * px for ch in line) if it["track"] else d.textlength(line, font=f)
                x = it["x"] * ppi - {"left": 0, "center": width / 2, "right": width}[it["align"]]
                y = it["y"] * ppi + n * it["spacing"] * px
                if it["track"]:
                    for ch in line:
                        d.text((x, y), ch, font=f, fill=it["color"])
                        x += d.textlength(ch, font=f) + it["track"] * px
                else:
                    d.text((x, y), line, font=f, fill=it["color"])
        return out

    def save(self, name: str, out_dir: Path | None = None) -> Path:
        """Write ``<name>.texts.json`` for ``build_pptx.py``."""
        path = (out_dir or HERE / load_config()["out_dir"]) / f"{name}.texts.json"
        path.write_text(json.dumps(self.items, indent=1, ensure_ascii=False), encoding="utf-8")
        return path


def slide_box(item: dict, left: float, top: float, k: float) -> dict:
    """Where one ``TextSet`` item goes on a slide whose picture starts at (``left``, ``top``) inches, scaled by ``k``.

    Returns:
        ``left``, ``top``, ``width``, ``height`` in inches, the font ``size`` in points, and ``align``.
    """
    lines = item["text"].split("\n")
    size = item["size"] * k
    width = max(len(line) for line in lines) * size / 72 * (0.68 if item["mono"] else 0.6) * (1 + item["track"] * 1.4) + 0.4
    x = left + item["x"] * k - {"left": 0, "center": width / 2, "right": width}[item["align"]]
    return {"left": x, "top": top + item["y"] * k, "width": width, "height": len(lines) * item["spacing"] * size / 72 + 0.05,
            "size": size, "align": item["align"]}


def finish(art: plt.Figure | Image.Image, texts: TextSet, name: str) -> Image.Image:
    """Save a slide's three files: ``<name>_art.png`` (no text), ``<name>.texts.json`` and ``<name>.png`` (with text).

    Returns:
        The picture without text, 3840 x 1680.
    """
    out = HERE / load_config()["out_dir"]
    if not isinstance(art, Image.Image):
        save_still(art, f"{name}_art")
        art = Image.open(out / f"{name}_art.png").convert("RGB")
    else:
        art.save(out / f"{name}_art.png")
    texts.save(name)
    texts.render(art).save(out / f"{name}.png")
    return art
