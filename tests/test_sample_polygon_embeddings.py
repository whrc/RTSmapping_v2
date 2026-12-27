"""Tests for scripts/sample_polygon_embeddings.py: the ring geometry, the request chunks, the
part files, the pixel weights and the parsing of Earth Engine's answer. No network: the three
sources themselves are checked by the dry runs recorded in docs/embedding_postfilter.md §9.2.
"""

import numpy as np
import pandas as pd
import pytest

shapely = pytest.importorskip("shapely")
from shapely.geometry import Polygon, box  # noqa: E402

from scripts.sample_polygon_embeddings import (  # noqa: E402
    QUAD_SEGS,
    make_chunks,
    mercator_per_ground_metre,
    parse_means,
    patch_request,
    pixel_shares,
    polygon_and_ring,
    run_in_parts,
    weighted_mean,
)


def _ground_square(side_m: float, lat: float):
    """A square of ``side_m`` on the ground at ``lat``, in EPSG:3857 units."""
    k = mercator_per_ground_metre(lat)
    return box(0, 0, side_m * k, side_m * k), k


def _band_area(side_m: float, d_m: float) -> float:
    """Ground area within ``d_m`` of a square of side ``side_m``, the square included.

    The four corners are quarter circles drawn with ``QUAD_SEGS`` straight segments each.
    """
    corner = QUAD_SEGS * 0.5 * d_m ** 2 * np.sin(np.pi / (2 * QUAD_SEGS))
    return side_m ** 2 + 4 * side_m * d_m + 4 * corner


def test_ring_is_the_band_from_10_to_150_m_on_the_ground():
    square, k = _ground_square(100.0, 70.0)
    poly, ring = polygon_and_ring(square, 70.0, inner_m=10.0, outer_m=150.0, simplify_m=0.0)
    assert poly.equals(square)
    expected = _band_area(100.0, 150.0) - _band_area(100.0, 10.0)
    assert ring.area / k ** 2 == pytest.approx(expected, rel=1e-6)
    round_corners = 4 * 100.0 * 140.0 + np.pi * (150.0 ** 2 - 10.0 ** 2)  # 126,372 m2
    assert expected == pytest.approx(round_corners, rel=0.015)           # segments cut 1.4% off
    # Along the sides the ring starts at 10 m. At a corner the segmented arc comes 0.2 m closer.
    assert ring.distance(square) / k == pytest.approx(10.0 * np.cos(np.pi / (4 * QUAD_SEGS)), abs=1e-6)
    assert ring.hausdorff_distance(square) / k == pytest.approx(150.0, abs=1e-6)   # nothing beyond 150 m
    assert not ring.intersects(square)


def test_ring_has_the_same_ground_size_at_every_latitude():
    areas = []
    for lat in (50.0, 62.0, 76.0):
        square, k = _ground_square(80.0, lat)
        _, ring = polygon_and_ring(square, lat, inner_m=10.0, outer_m=150.0, simplify_m=0.0)
        areas.append(ring.area / k ** 2)
    assert max(areas) / min(areas) == pytest.approx(1.0, abs=1e-6)
    # In map units the same ring is wider at high latitude: Web Mercator stretches by 1 / cos(lat).
    assert mercator_per_ground_metre(76.0) / mercator_per_ground_metre(50.0) == pytest.approx(2.657, abs=0.001)


def test_simplify_drops_the_pixel_steps_and_keeps_the_shape():
    # A right triangle whose long side is a staircase of 1.5 m steps on the ground, at 70 deg N.
    k = mercator_per_ground_metre(70.0)
    step = 1.5 * k
    stairs = [(i // 2 * step + (i % 2) * step, (i + 1) // 2 * step) for i in range(120)]
    outline = Polygon([(0, 0)] + stairs + [(stairs[-1][0], 0)])
    poly, ring = polygon_and_ring(outline, 70.0, inner_m=10.0, outer_m=150.0, simplify_m=2.0)
    assert len(outline.exterior.coords) > 120 and len(poly.exterior.coords) < 12
    assert poly.area == pytest.approx(outline.area, rel=0.03)
    assert poly.hausdorff_distance(outline) / k <= 2.0 + 1e-6            # never moved by more than 2 m
    assert shapely.count_coordinates(ring) < 80                          # a small request, not thousands of vertices


def test_make_chunks_covers_every_row_once_within_both_limits():
    coords = np.array([10, 10, 10, 50, 5, 5, 5, 5, 5, 200, 3])
    chunks = make_chunks(coords, max_coords=40, max_polygons=4)
    assert chunks[0] == (0, 3) and chunks[-1][1] == len(coords)
    assert [b for _, b in chunks[:-1]] == [a for a, _ in chunks[1:]]     # contiguous, nothing skipped
    for a, b in chunks:
        assert b - a <= 4
        assert coords[a:b].sum() <= 40 or b - a == 1                     # one oversized row stands alone
    assert make_chunks(np.array([], dtype=int), 40, 4) == []


def test_parse_means_gives_nan_for_a_region_without_data_and_for_a_missing_polygon():
    bands = ["A00", "A01"]
    info = {"features": [
        {"properties": {"rts_id": 7, "kind": "p", "A00": 0.5, "A01": -0.25}},
        {"properties": {"rts_id": 7, "kind": "r"}},                      # masked: no band properties
        {"properties": {"rts_id": 9, "kind": "r", "A00": 0.1, "A01": 0.2}},
    ]}
    out = parse_means(info, [7, 9, 11], bands).set_index("rts_id")
    assert list(out.columns) == ["p_000", "p_001", "r_000", "r_001"]
    assert out.loc[7, ["p_000", "p_001"]].tolist() == [0.5, -0.25]
    assert out.loc[7, ["r_000", "r_001"]].isna().all()
    assert out.loc[9, ["p_000", "p_001"]].isna().all() and out.loc[9, "r_001"] == pytest.approx(0.2)
    assert out.loc[11].isna().all()                                      # asked for, not answered


def test_run_in_parts_saves_finished_requests_and_asks_again_only_for_a_failed_one(tmp_path):
    calls, network_is_down = [], [True]

    def work(a: int, b: int) -> pd.DataFrame:
        calls.append((a, b))
        if (a, b) == (2, 4) and network_is_down[0]:
            raise OSError("network")
        return pd.DataFrame({"rts_id": range(a, b), "p_000": 1.0})

    chunks = [(0, 2), (2, 4), (4, 5)]
    with pytest.raises(RuntimeError, match="1 of 3 requests failed"):
        run_in_parts(chunks, tmp_path, 2025, 1, work)
    assert sorted(f.name for f in tmp_path.iterdir()) == ["2025_000000_000002.parquet", "2025_000004_000005.parquet"]

    calls.clear()
    network_is_down[0] = False
    df = run_in_parts(chunks, tmp_path, 2025, 1, work)
    assert calls == [(2, 4)]                                             # the saved requests are not asked again
    assert df["rts_id"].tolist() == [0, 1, 2, 3, 4]


def test_pixel_shares_count_the_covered_share_of_each_pixel():
    rasterio = pytest.importorskip("rasterio")
    grid = rasterio.transform.Affine(10, 0, 0, 0, -10, 30)               # 3 x 3 pixels of 10 m, top left (0, 30)
    shape = box(10, 10, 14, 20).union(box(20, 20, 30, 30))               # 40% of the middle pixel, all of the top right
    shares = pixel_shares(shape, grid, (3, 3))
    assert shares[1, 1] == pytest.approx(0.4) and shares[0, 2] == pytest.approx(1.0)
    assert shares.sum() * 100.0 == pytest.approx(shape.area)             # nothing counted anywhere else


def test_weighted_mean_leaves_out_pixels_without_data():
    values = np.zeros((2, 2, 3), dtype="float32")
    values[0, 0], values[0, 1], values[1, 0], values[1, 1] = 1.0, np.nan, 4.0, 100.0
    weights = np.array([[1.0, 1.0], [2.0, 0.0]])
    assert weighted_mean(values, weights).tolist() == [3.0, 3.0, 3.0]    # (1 * 1 + 4 * 2) / 3
    only_nan = np.array([[0.0, 1.0], [0.0, 0.0]])
    assert np.isnan(weighted_mean(values, only_nan)).all()               # no pixel with data: no mean


def test_patch_request_holds_the_ring_at_any_rotation():
    from pyproj import Transformer
    from shapely import affinity

    lat = 70.0
    k = mercator_per_ground_metre(lat)
    x0, y0 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True).transform(133.0, lat)
    square = box(x0, y0, x0 + 100.0 * k, y0 + 100.0 * k)
    _, ring = polygon_and_ring(square, lat, inner_m=10.0, outer_m=150.0, simplify_m=0.0)
    lon, lat_c, size = patch_request(ring, lat, pixel_m=10.0)
    assert size == 61                                                    # bounds 400 m, diagonal 566 m, radius 29 px
    cx, cy = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True).transform(lon, lat_c)
    assert (cx, cy) == pytest.approx((x0 + 50.0 * k, y0 + 50.0 * k), abs=0.01)
    half_m = (size // 2) * 10.0                                          # the window reaches at least this far
    for angle in (0, 20, 45, 70):
        turned = affinity.rotate(ring, angle, origin=(cx, cy))
        minx, miny, maxx, maxy = turned.bounds
        assert max(cx - minx, maxx - cx, cy - miny, maxy - cy) / k <= half_m
