"""Unit tests for scripts/build_revisit_outlines.py — outline geometry for the re-visit app.

The page draws these rings over the plain crop, so a ring must land where
`review.crops.render_crop` would have burned it: x from the crop's left edge, y from its top.

Spec: `data/mining.md` §8.
"""

from __future__ import annotations

import geopandas as gpd
import pytest
from shapely.geometry import box

from review.crops import TIGHT_MIN_M, crop_bounds
from scripts.build_revisit_outlines import batch_outlines, rings_in


def test_a_ring_lands_at_its_place_in_the_crop():
    crop = (0.0, 0.0, 100.0, 100.0)
    [[pid, pts]] = rings_in(crop, [7], [box(10, 60, 30, 90)])
    assert pid == 7
    corners = set(zip(pts[0::2], pts[1::2]))
    # x = X / 100; y = (100 - Y) / 100, so the top edge (Y = 90) is y = 0.1.
    assert corners == {(0.1, 0.1), (0.3, 0.1), (0.3, 0.4), (0.1, 0.4)}


def test_a_batch_outlines_the_target_and_its_neighbours_in_both_views():
    target = box(0, 0, 20, 20)                     # tight crop: 250 m around (10, 10)
    near = box(60, 0, 80, 20)                      # inside the tight crop
    far = box(500, 0, 520, 20)                     # wide crop only (1.5 km)
    gone = box(5000, 0, 5020, 20)                  # in neither
    census = gpd.GeoDataFrame({"rts_id": [1, 2, 3, 4]}, geometry=[target, near, far, gone],
                              crs=3857)
    out = batch_outlines([1], census)
    assert set(out) == {"1"}
    assert sorted(r[0] for r in out["1"]["t"]) == [1, 2]
    assert sorted(r[0] for r in out["1"]["w"]) == [1, 2, 3]
    tight, _ = crop_bounds(target.bounds)
    assert tight[2] - tight[0] == pytest.approx(TIGHT_MIN_M)
    ring = dict((r[0], r[1]) for r in out["1"]["t"])[1]
    xs = ring[0::2]
    assert min(xs) == pytest.approx((0 - tight[0]) / TIGHT_MIN_M, abs=1e-4)
