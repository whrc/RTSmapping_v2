"""Tests for scripts/estimate_rts_area.py — the three-number RTS area estimate."""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from scripts.estimate_rts_area import (band_precision, dissolve_parts, map_area_km2,
                                       overlap_area, split_by_domain)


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
    assert m["central"] == pytest.approx((3 + 1.5 + 3) / 0.5)
    assert m["inclusive"] == pytest.approx((3 + 2 + 3) / 0.25)
    assert m["conservative"] < m["central"] < m["inclusive"]


def test_dissolve_overlaps_counted_once() -> None:
    parts = dissolve_parts(gpd.GeoSeries([box(0, 0, 2, 2), box(1, 1, 3, 3), box(10, 10, 11, 11)]))
    assert len(parts) == 2
    assert parts.area.sum() == pytest.approx(4 + 4 - 1 + 1)


def test_split_by_domain_clips_straddling_piece() -> None:
    parts = gpd.GeoSeries([box(0, 0, 1, 1), box(4, 0, 6, 1), box(9, 9, 10, 10)])
    a_in, a_out = split_by_domain(parts, box(0, 0, 5, 5))
    assert a_in == pytest.approx(1 + 1)
    assert a_out == pytest.approx(1 + 1)


def test_overlap_area_sums_pairwise_intersections() -> None:
    a = gpd.GeoSeries([box(0, 0, 2, 2)])
    b = gpd.GeoSeries([box(1, 0, 3, 1), box(1, 1, 3, 2), box(5, 5, 6, 6)])
    assert overlap_area(a, b) == pytest.approx(2.0)
