"""Slide 5: before and after — where thaw slumps were known, and where this survey added them.

One comparison in one unit: 50 km squares of the survey area with a known
slump. Before = squares with a slump in the earlier compilation (ARTS v6).
Now = those plus squares where this survey confirmed one. The counts are in
``out/stats.json`` (``coverage``); this script draws them.
"""
from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

import style as st
from fetch_data import load_config
from stats import CELL_KM, coverage_sets

log = logging.getLogger("slide5")
MAP_IN = 6.5
SEARCHED, BEFORE = "#3d3e3a", st.MUTED      # survey land, and squares known before; new squares take the accent


def _layer(ax: plt.Axes, cells: set, colour: str, zorder: float) -> None:
    """Fill the given 50 km squares with one flat colour."""
    ij = np.array(sorted(cells))
    lo, hi = ij.min(axis=0), ij.max(axis=0)
    grid = np.zeros((hi[1] - lo[1] + 1, hi[0] - lo[0] + 1))
    grid[ij[:, 1] - lo[1], ij[:, 0] - lo[0]] = 1
    step = CELL_KM * 1000
    ax.pcolormesh(np.arange(lo[0], hi[0] + 2) * step, np.arange(lo[1], hi[1] + 2) * step, np.ma.masked_equal(grid, 0),
                  cmap=ListedColormap([colour]), zorder=zorder, rasterized=True)


def main() -> int:
    """Write ``out/slide5_before_after.png``."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg, s = load_config(), st.load_stats()
    c = s["coverage"]
    sets = coverage_sets(cfg)
    known = sets["before_slump"] & (sets["domain"] | sets["now_slump"])
    new = sets["now_slump"] - known

    fw, fh = st.FIG_IN
    fig = st.new_figure()
    ax = st.polar_axes(fig, [0.3 / fw, (fh - MAP_IN) / 2 / fh, MAP_IN / fw, MAP_IN / fh], min_lat=50.0)
    _layer(ax, sets["domain"], SEARCHED, 1.3)
    _layer(ax, known, BEFORE, 2.0)
    _layer(ax, new, st.ACCENT, 2.1)
    ring = np.linspace(-180, 180, 361)
    ax.plot(ring, np.full(ring.shape, float(cfg["constants"]["survey_north_limit"])), transform=st.PLATE,
            color=st.INK, linewidth=1, linestyle=(0, (4, 3)), zorder=3)

    x0, x1 = 7.55, 15.55
    texts = st.TextSet()
    texts.add(x0, 0.50, "SQUARES WHERE THAW SLUMPS ARE KNOWN", 12, st.MUTED, "Medium", mono=True, track=0.1)
    scale = (x1 - x0 - 2.6) / c["n_now_slump"]                 # inches per square: both bars share one scale
    # The bars are shapes of the deck, not part of the picture: they grow from the left, then their number rises in.
    rows = [("BEFORE", 5.35, [(c["n_before_slump"], BEFORE, 0.3)], f"{c['n_before_slump']:,}", 0.9),
            ("NOW", 4.25, [(c["n_before_slump"], BEFORE, 1.4), (c["n_new_slump"], st.ACCENT, 2.0)], f"{c['n_now_slump']:,}", 2.5)]
    for label, y, parts, total, t_total in rows:
        texts.add(x0, fh - y - 0.42, label, 12, st.ACCENT if label == "NOW" else st.MUTED, "Medium", mono=True)
        x = x0 + 1.05
        for n, face, t in parts:
            texts.add_bar(x, fh - y - 0.6, n * scale, 0.6, face, at=t)
            x += n * scale
        texts.add(x + 0.15, fh - y - 0.55, total, 26, st.INK, "Medium", mono=True, at=t_total, effect="rise")
    growth = c["n_new_slump"] / c["n_before_slump"]
    texts.add(x0 + 1.05 + c["n_before_slump"] * scale + 0.12, fh - 3.95 - 0.12,
              f"+{c['n_new_slump']:,} new squares  (+{growth:.0%})", 13.5, st.ACCENT, "SemiBold", at=2.8)

    fig.add_artist(plt.Line2D([x0 / fw, x1 / fw], [3.35 / fh, 3.35 / fh], color=st.RULE, linewidth=1))
    texts.add(x0, fh - 3.05,
              "Same unit on both sides: a square 50 km across, inside the area this survey covers.\n"
              "Before: squares with a slump in the earlier compilation of published studies (ARTS v6).\n"
              "Now: those, plus squares where this survey confirmed a slump.", 13.5, st.INK, spacing=1.45)
    share = c["new_square_slump_share"]
    texts.add(x0, fh - 1.72,
              f"The new squares hold about 1 in {round(1 / share)} of the confirmed slumps: mostly scattered slumps that no study had\n"
              f"recorded. Review is {s['n_reviewed'] / s['n_candidates']:.0%} complete, so more squares will be added.",
              11.5, st.MUTED, spacing=1.45)
    legend = [(0.0, BEFORE, "known before"), (1.5, st.ACCENT, "new in this survey"),
              (3.4, SEARCHED, f"searched in 2025: all {c['n_squares']:,} squares")]
    for dx, face, text in legend:
        fig.add_artist(Rectangle(((x0 + dx) / fw, 0.6 / fh), 0.16 / fw, 0.16 / fh, facecolor=face, edgecolor="none", transform=fig.transFigure))
        texts.add(x0 + dx + 0.26, fh - 0.78, text, 10.5, st.MUTED)
    fig.add_artist(plt.Line2D([(x0 + 6.75) / fw, (x0 + 6.97) / fw], [0.68 / fh, 0.68 / fh], color=st.INK, linewidth=1, linestyle=(0, (4, 3))))
    texts.add(x0 + 7.07, fh - 0.78, "76° N limit", 10.5, st.MUTED)
    st.finish(fig, texts, "slide5_before_after")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
