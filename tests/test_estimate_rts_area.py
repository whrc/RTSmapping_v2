"""Tests for scripts/estimate_rts_area.py — the three-number RTS area estimate."""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from scripts.estimate_rts_area import (area_not_covered, arts_area_km2, band_precision,
                                       dissolve_parts, map_area_km2, outside_domain)


def _census() -> pd.DataFrame:
    # high band: 3 km² rts, 1 km² false -> precision 0.75; low band: unreviewed only
    return pd.DataFrame({
        "max_prob": [0.95, 0.95, 0.95, 0.35],
        "area_m2": [3e6, 1e6, 2e6, 4e6],
        "area_m2_t65": [1e6, 0.5e6, 1e6, 0.0],
        "qc": ["rts", "false", "unsure", "none"],
    })


def test_band_precision_area_weighted_and_filled_from_above() -> None:
    p = band_precision(_census())
    assert p.iloc[-1] == pytest.approx(0.75)
    # the empty low band borrows the precision of the nearest decided band above it
    assert p.iloc[0] == pytest.approx(0.75)


def test_map_area_three_numbers() -> None:
    m = map_area_km2(_census(), recall=0.5, recall_low=0.25)
    assert m["conservative"] == pytest.approx(1.0)            # core of confirmed only
    assert m["unsure_weighted"] == pytest.approx(2 * 0.75)
    assert m["unreviewed_weighted"] == pytest.approx(4 * 0.75)
    assert m["central"] == pytest.approx((3 + 3) / 0.5)          # unsure counts as not a slump
    assert m["inclusive"] == pytest.approx((3 + 1.5 + 3) / 0.25)  # unsure at band precision
    assert m["conservative"] < m["central"] < m["inclusive"]


def test_dissolve_overlaps_counted_once() -> None:
    parts = dissolve_parts(gpd.GeoSeries([box(0, 0, 2, 2), box(1, 1, 3, 3), box(10, 10, 11, 11)]))
    assert len(parts) == 2
    assert parts.area.sum() == pytest.approx(4 + 4 - 1 + 1)


def test_outside_domain_keeps_only_the_outer_pieces() -> None:
    parts = gpd.GeoSeries([box(0, 0, 1, 1), box(4, 0, 6, 1), box(9, 9, 10, 10)])
    out = outside_domain(parts, box(0, 0, 5, 5))
    assert len(out) == 2
    assert out.area.sum() == pytest.approx(1 + 1)


def test_area_not_covered_with_overlapping_covers() -> None:
    a = gpd.GeoSeries([box(0, 0, 2, 2), box(5, 5, 6, 6)])
    # two covers overlap each other on the part: the covered ground must count once
    cover = gpd.GeoSeries([box(0, 0, 2, 1), box(0, 0, 1, 2)])
    assert area_not_covered(a, cover) == pytest.approx((4 - 3) + 1)


def test_arts_never_counts_ground_twice() -> None:
    # domain is x < 10; ARTS: two overlapping records inside, one polygon and one box
    # outside that overlap each other and one of our polygons
    arts = gpd.GeoDataFrame({
        "TrainClass": ["Positive"] * 4 + ["Negative"],
        "LabelType": ["Polygon", "Polygon", "Polygon", "Bounding Box", "Polygon"],
    }, geometry=[box(0, 0, 2, 2), box(1, 1, 3, 3), box(20, 0, 22, 2), box(21, 0, 24, 2),
                 box(30, 0, 31, 1)])
    domain = box(-100, -100, 10, 100)
    confirmed = gpd.GeoSeries([box(0, 0, 2, 1)])                 # covers 2 of the inside ARTS
    counted = gpd.GeoSeries([box(0, 0, 2, 1), box(23, 0, 24, 2)])  # one of ours beyond the edge
    a = arts_area_km2(arts, domain, confirmed, counted)
    km2 = 1e-6
    assert a["poly_merged"] == pytest.approx((7 + 4) * km2)        # 4+4-1 inside, 4 outside
    assert a["add_conservative"] == pytest.approx((7 - 2 + 4) * km2)
    assert a["add_central"] == pytest.approx(4 * km2)
    # box 6: minus 2 under the ARTS outline (21-22), minus 2 under our polygon (23-24)
    assert a["add_inclusive"] == pytest.approx((4 + 2) * km2)
