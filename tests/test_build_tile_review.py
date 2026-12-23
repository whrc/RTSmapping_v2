"""Tests for scripts/build_tile_review.py — the outline entry of a tile under per-tile review.

Spec: data/mining.md §8. The image read needs torch and the quads, so only the geometry is
tested here: where the tile sits in its image, and which polygons count as inside it.
"""

from __future__ import annotations

import geopandas as gpd
import pytest

from data import mining as mn
from scripts import build_tile_review as bt
from tests.test_mining import IX0, IY0, px_box


def census(rows: list[tuple[int, object]]) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame({"rts_id": [r[0] for r in rows]}, geometry=[r[1] for r in rows], crs=3857)


def test_the_image_is_the_tile_plus_a_margin_on_the_pixel_grid():
    win, view = mn.window_bounds(IX0, IY0), bt.view_bounds(IX0, IY0)
    m = bt.MARGIN_PX * mn.RESOLUTION_M
    assert view == pytest.approx((win[0] - m, win[1] - m, win[2] + m, win[3] + m))
    assert (view[2] - view[0]) / mn.RESOLUTION_M == pytest.approx(bt.VIEW_PX)


def test_an_entry_says_where_the_tile_is_and_which_polygons_lie_wholly_inside_it():
    entry = bt.tile_entry("abc", IX0, IY0, census([
        (1, px_box(100, 100, 40, 40)),      # inside the tile
        (2, px_box(-20, 200, 40, 40)),      # cut by the left edge
        (3, px_box(-50, 300, 20, 20)),      # in the margin only
        (4, px_box(900, 900, 20, 20)),      # outside the image
    ]), nodata=False)
    lo, hi = bt.MARGIN_PX / bt.VIEW_PX, 1 - bt.MARGIN_PX / bt.VIEW_PX
    assert entry["tile_id"] == "abc" and entry["nodata"] is False
    assert entry["win"] == pytest.approx([lo, lo, hi, hi])
    assert [(p[0], p[1]) for p in entry["polys"]] == [(1, 1), (2, 0), (3, 0)]


def test_rings_are_image_coordinates_with_y_down():
    """A polygon at the tile's lower-left corner is at the image's lower left: small x, large y."""
    entry = bt.tile_entry("abc", IX0, IY0, census([(1, px_box(0, 0, 64, 64))]), nodata=True)
    pts = entry["polys"][0][2]
    xs, ys = pts[0::2], pts[1::2]
    assert min(xs) == pytest.approx(64 / bt.VIEW_PX, abs=2e-3)
    assert max(xs) == pytest.approx(128 / bt.VIEW_PX, abs=2e-3)
    assert max(ys) == pytest.approx(1 - 64 / bt.VIEW_PX, abs=2e-3)
    assert min(ys) == pytest.approx(1 - 128 / bt.VIEW_PX, abs=2e-3)
    assert entry["nodata"] is True
