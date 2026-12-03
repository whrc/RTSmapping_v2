"""Slide 6: carbon — where confirmed slumps sit on mapped soil carbon, one headline figure, and why it matters.

The map shows soil carbon (pale sand is little, deep red is much) with a hollow square
on every 50 km square that holds a confirmed slump, edged dark so it reads on both ends. A still: the picture needs no motion.

The three "why it matters" statements and their citations are in ``SOURCES.md``;
change them there and here together.
"""
from __future__ import annotations

import logging

import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
import rasterio
from rasterio.enums import Resampling

import style as st
from fetch_data import HERE, load_config
from stats import CELL_KM, cells_of

log = logging.getLogger("slide6")
MAP_IN = 6.5
WHY = [
    ("The permafrost region holds about twice the carbon in the atmosphere.", "1"),
    ("Abrupt thaw is expected on under 20% of that land,\nbut could affect half of its carbon.", "2"),
    ("Most climate models simulate only gradual thaw,\nand so underestimate the carbon released.", "1, 2"),
]
REFS = "1  Natali et al. 2021, PNAS      2  Turetsky et al. 2020, Nature Geoscience"


def _two_sig(tonnes: float) -> str:
    """Million tonnes to two significant figures: 10035044 -> '10', 5879396 -> '5.9'."""
    m = tonnes / 1e6
    return f"{float(f'{m:.2g}'):g}"


def draw(cfg: dict, s: dict, conf: gpd.GeoDataFrame) -> tuple[plt.Figure, st.TextSet]:
    """Draw the picture and collect the editable texts."""
    c = cfg["carbon"]
    fw, fh = st.FIG_IN
    fig = st.new_figure()
    ax = st.polar_axes(fig, [0.3 / fw, (fh - MAP_IN) / 2 / fh, MAP_IN / fw, MAP_IN / fh], min_lat=50.0)
    with rasterio.open(HERE / cfg["data_dir"] / c["dir"] / "socc_0_300_sum.tif") as src:
        h, w = src.height // 3, src.width // 3
        soc = src.read(1, out_shape=(h, w), resampling=Resampling.average, masked=True) * c["to_kg_per_m2"]
        b = src.bounds
    soc = np.ma.masked_less_equal(soc, 0)
    lon = np.linspace(b.left, b.right, w + 1)
    lat = np.linspace(b.top, b.bottom, h + 1)
    mesh = ax.pcolormesh(lon, lat, soc, transform=st.PLATE, cmap="carbon_on_dark", vmin=0, vmax=100, zorder=1.15, rasterized=True)
    x0 = 7.45
    cb = fig.colorbar(mesh, cax=fig.add_axes([x0 / fw, 0.62 / fh, 2.2 / fw, 0.11 / fh]), orientation="horizontal", extend="max")
    cb.set_label("soil carbon in the top 3 m, kg per m²", fontsize=10.5, color=st.MUTED)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=10, colors=st.MUTED)
    step = CELL_KM * 1000                                       # a hollow square on every 50 km square with a confirmed slump
    edged = [pe.Stroke(linewidth=1.6, foreground=st.GROUND), pe.Normal()]   # a dark edge keeps the light square visible on pale ground
    for i, j in sorted(set(cells_of(conf["centroid_lon"], conf["centroid_lat"]))):
        ax.add_patch(Rectangle((i * step, j * step), step, step, facecolor="none", edgecolor=st.INK, linewidth=0.55, zorder=3,
                               path_effects=edged))
    fig.add_artist(Rectangle(((x0 + 3.0) / fw, 0.6 / fh), 0.15 / fw, 0.15 / fh, facecolor="none", edgecolor=st.INK, linewidth=0.9,
                             transform=fig.transFigure))
    texts = st.TextSet()
    texts.add(x0 + 3.27, fh - 0.675 - 0.09, f"a {CELL_KM:.0f} km square with confirmed slumps", 10.5, st.MUTED)
    k, wide = s["carbon"]["confirmed"]["core"], s["carbon"]["confirmed"]["envelope"]
    lo, hi = _two_sig(k["0_1m"]["tonnes_c"]), _two_sig(k["0_3m"]["tonnes_c"])
    texts.add(x0, 0.50, "CARBON UNDER THE SLUMPS", 12, st.MUTED, "Medium", mono=True, track=0.1)
    texts.add(x0, 0.98, f"{lo} million tonnes", 44, st.INK, "Medium", mono=True, at=0.4, effect="rise")
    texts.add(x0, 1.95,
              f"of soil carbon lie in the top metre of ground inside the outlines of {k['0_1m']['n_used']:,}\n"
              f"confirmed slumps. Counting the top 3 m: about {hi} million tonnes.", 15, st.INK, spacing=1.4, at=1.0)
    texts.add(x0, 2.92,
              f"Carbon in the disturbed ground, not carbon already released. Conservative outlines ({k['0_1m']['area_km2_used']:.0f} km²);\n"
              f"wider outlines give {_two_sig(wide['0_1m']['tonnes_c'])} and {_two_sig(wide['0_3m']['tonnes_c'])} million tonnes. "
              f"Review is {s['n_reviewed'] / s['n_candidates']:.0%} complete, so the total will grow.", 11.5, st.MUTED, spacing=1.45)
    fig.add_artist(plt.Line2D([x0 / fw, 15.55 / fw], [3.3 / fh, 3.3 / fh], color=st.RULE, linewidth=1))
    texts.add(x0, 3.92, "WHY IT MATTERS", 12, st.MUTED, "Medium", mono=True, track=0.1)
    for (text, ref), y in zip(WHY, (4.33, 4.73, 5.33)):
        texts.add(x0, y, text, 13.5, st.INK, spacing=1.35)
        texts.add(15.55, y + 0.03, ref, 10, st.MUTED, mono=True, align="right")
    texts.add(15.55, 6.62, REFS, 9.5, st.MUTED, align="right")
    return fig, texts


def main() -> int:
    """Write ``out/slide6_carbon.png``, ``_art.png`` and ``.texts.json``."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg, s = load_config(), st.load_stats()
    v = gpd.read_file(HERE / cfg["data_dir"] / f"south_rts_verified_{cfg['review_cut']}.gpkg", ignore_geometry=True)
    st.finish(*draw(cfg, s, v[v["qc_verdict"] == "rts"]), "slide6_carbon")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
