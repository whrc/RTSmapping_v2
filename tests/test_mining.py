"""Tests for data/mining.py — the shared rules that turn census verdicts into tiles.

Spec: data/mining.md. Synthetic polygons in EPSG:3857 on the z15 pixel grid; no GCS, no GPU.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from data import mining as mn
from inference.quad_index import RESOLUTION_M, WORLD_MIN

RES = RESOLUTION_M
P = mn.MiningParams()
IX0, IY0 = 600_000, 6_200_000  # an arbitrary pixel-grid origin in the Arctic


def px_box(x: float, y: float, w: float, h: float):
    """A box at pixel offsets (x, y) from the test origin, w × h pixels."""
    x0 = WORLD_MIN + (IX0 + x) * RES
    y0 = WORLD_MIN + (IY0 + y) * RES
    return box(x0, y0, x0 + w * RES, y0 + h * RES)


def polys(rows: list[tuple[int, str, object]]) -> gpd.GeoDataFrame:
    """Census polygons: (rts_id, status, geometry)."""
    return gpd.GeoDataFrame({"rts_id": [r[0] for r in rows], "status": [r[1] for r in rows]},
                            geometry=[r[2] for r in rows], crs=3857)


def seeds_from(census: gpd.GeoDataFrame, ids: list[int]) -> pd.DataFrame:
    """Seeds in the given order, kind from status."""
    sub = census.set_index("rts_id").loc[ids]
    kind = np.where(sub["status"] == "rts", "positive", "negative")
    return pd.DataFrame({"rts_id": ids, "kind": kind}).join(
        sub.geometry.bounds.reset_index(drop=True))


def window_box(w) -> object:
    return box(*mn.window_bounds(w.ix, w.iy))


# --------------------------------------------------------------------------
# grid and ids
# --------------------------------------------------------------------------
def test_geohash_reproduces_d1_tile_ids():
    """Tile_ID = geohash-12 of the centroid, as in D1.0's metadata.csv (data.md §3.2)."""
    assert mn.geohash(67.986991, -161.861572) == "bkhfub8hbj8n"
    assert mn.geohash(67.428581, -177.945557) == "b5crwdzzzyx9"


def test_window_bounds_sit_on_the_z15_pixel_grid():
    """A D1.0 tile edge (read from a real tile) is a whole number of pixels from WORLD_MIN."""
    d1_left = -18019570.79355162
    ix = round((d1_left - WORLD_MIN) / RES)
    assert mn.window_bounds(ix, 0)[0] == pytest.approx(d1_left, abs=1e-3)
    b = mn.window_bounds(IX0, IY0)
    assert b[2] - b[0] == pytest.approx(512 * RES)
    assert b[3] - b[1] == pytest.approx(512 * RES)


def test_candidate_windows_contain_the_seed_with_margin():
    seed = px_box(1000, 1000, 40, 30)
    origins = mn.candidate_origins(seed.bounds, P)
    assert len(origins) > 1
    m = P.margin_px * RES - 1e-6
    for ix, iy in origins:
        x0, y0, x1, y1 = mn.window_bounds(ix, iy)
        sx0, sy0, sx1, sy1 = seed.bounds
        assert sx0 - x0 >= m and x1 - sx1 >= m and sy0 - y0 >= m and y1 - sy1 >= m


def test_a_seed_too_large_for_one_window_has_no_candidates():
    assert len(mn.candidate_origins(px_box(0, 0, 512 - 2 * P.margin_px + 2, 20).bounds, P)) == 0


# --------------------------------------------------------------------------
# placement
# --------------------------------------------------------------------------
def test_negative_window_excludes_open_and_rts_polygons():
    """Rule 2: a hard-negative window holds no rts, unsure or unreviewed polygon."""
    census = polys([(1, "false", px_box(1000, 1000, 30, 30)),
                    (2, "unreviewed", px_box(1400, 1000, 30, 30)),
                    (3, "rts", px_box(670, 1000, 30, 30))])  # pure windows: origin x in [700, 888]
    wins, out = mn.place_windows(seeds_from(census, [1]), census, P)
    assert out.set_index("rts_id").loc[1, "outcome"] == "placed"
    w = wins.iloc[0]
    for rid in (2, 3):
        assert not window_box(w).intersects(census.set_index("rts_id").geometry[rid])


def test_negative_seed_without_a_pure_window_is_not_placed():
    census = polys([(1, "false", px_box(1000, 1000, 30, 30)),
                    (2, "unsure", px_box(1000, 1040, 30, 30))])  # closer than the margin
    wins, out = mn.place_windows(seeds_from(census, [1]), census, P)
    assert wins.empty
    assert out.set_index("rts_id").loc[1, "outcome"] == "no_window"


def test_a_seed_inside_an_accepted_window_joins_it():
    census = polys([(1, "rts", px_box(1000, 1000, 30, 30)),
                    (2, "rts", px_box(1060, 1000, 30, 30))])
    wins, out = mn.place_windows(seeds_from(census, [1, 2]), census, P)
    assert len(wins) == 1
    assert out.set_index("rts_id").loc[2, "outcome"] == "joined"
    assert list(wins.iloc[0]["seed_rts_ids"]) == [1, 2]


def test_positive_windows_never_overlap():
    """A tile is reviewed once (§8): the second seed's window moves off the first."""
    census = polys([(1, "rts", px_box(1000, 1000, 30, 30)),
                    (2, "rts", px_box(1000 + 470, 1000, 30, 30))])
    wins, _ = mn.place_windows(seeds_from(census, [1, 2]), census, P)
    assert len(wins) == 2
    a, b = (window_box(w) for w in wins.itertuples())
    assert a.intersection(b).area == 0


def test_a_negative_window_may_overlap_a_positive_one_up_to_the_iou_cap():
    census = polys([(1, "rts", px_box(1000, 1000, 30, 30)),
                    (2, "false", px_box(1000 + 470, 1000, 30, 30))])
    wins, _ = mn.place_windows(seeds_from(census, [1, 2]), census, P)
    assert len(wins) == 2
    a, b = (window_box(w) for w in wins.itertuples())
    assert 0 < a.intersection(b).area / a.union(b).area <= P.max_window_iou + 1e-9


def test_uncovered_windows_and_taken_tile_ids_are_skipped():
    census = polys([(1, "false", px_box(1000, 1000, 30, 30))])
    seeds = seeds_from(census, [1])
    first, _ = mn.place_windows(seeds, census, P)
    taken = {first.iloc[0]["tile_id"]}
    second, _ = mn.place_windows(seeds, census, P, taken_ids=taken)
    assert second.iloc[0]["tile_id"] not in taken
    none, out = mn.place_windows(seeds, census, P, covered=lambda ix, iy: False)
    assert none.empty and out.iloc[0]["outcome"] == "no_window"


def test_a_staged_tile_id_carries_the_imagery_year_and_a_bare_id_is_2024():
    assert mn.staged_tile_id("vuj26qnuxzps", 2025) == "vuj26qnuxzps_2025"
    pool = ["aaaa", "bbbb_2025", "cccc_2024", "dddd_2023"]   # a bare id is D1.0's 2024 imagery
    assert mn.taken_windows(pool, 2025) == {"bbbb"}
    assert mn.taken_windows(pool, 2024) == {"aaaa", "cccc"}


def test_placement_is_deterministic():
    census = polys([(i, "false", px_box(1000 + 300 * i, 1000, 30, 30)) for i in range(6)])
    a, _ = mn.place_windows(seeds_from(census, list(range(6))), census, P)
    b, _ = mn.place_windows(seeds_from(census, list(range(6))), census, P)
    pd.testing.assert_frame_equal(a, b)


def test_a_rerun_keeps_every_earlier_window():
    """§10 append-only: earlier windows stay fixed; new seeds avoid them."""
    census = polys([(1, "rts", px_box(1000, 1000, 30, 30)),
                    (2, "rts", px_box(1400, 1000, 30, 30)),
                    (3, "false", px_box(3000, 1000, 30, 30))])
    early, _ = mn.place_windows(seeds_from(census, [1]), census, P)
    late, out = mn.place_windows(seeds_from(census, [2, 1, 3]), census, P, fixed=early)
    kept = late.set_index("tile_id").loc[early["tile_id"]]
    assert (kept["ix"].to_numpy() == early["ix"].to_numpy()).all()
    assert (kept["iy"].to_numpy() == early["iy"].to_numpy()).all()
    assert out.set_index("rts_id").loc[1, "outcome"] == "joined"
    fixed_box = window_box(early.iloc[0])
    for w in late[~late["tile_id"].isin(early["tile_id"])].itertuples():
        nb = window_box(w)
        assert nb.intersection(fixed_box).area / nb.union(fixed_box).area <= P.max_window_iou + 1e-9


# --------------------------------------------------------------------------
# regions and priority
# --------------------------------------------------------------------------
REGIONS = gpd.GeoDataFrame({"ECO_NAME": ["A", "B"]},
                           geometry=[px_box(0, 0, 2000, 2000), px_box(2000, 0, 2000, 2000)], crs=3857)


def test_region_of_points_falls_back_to_none():
    pts = [px_box(10, 10, 1, 1).centroid, px_box(2500, 10, 1, 1).centroid, px_box(9000, 0, 1, 1).centroid]
    got = mn.region_of_points(gpd.GeoSeries(pts, crs=3857), REGIONS)
    assert list(got) == ["A", "B", "none"]


def test_heldout_is_decided_by_footprint():
    """§9: a window that only grazes a val/test region still goes to the held-out root."""
    grazing = mn.window_bounds(IX0 + 2000 - 500, IY0 + 100)  # mostly in A, touches B
    inside_a = mn.window_bounds(IX0 + 100, IY0 + 100)
    got = mn.touches_regions([grazing, inside_a], REGIONS, {"B"})
    assert list(got) == [True, False]


def test_false_rate_pools_small_regions():
    status = pd.DataFrame({"region": ["A"] * 30 + ["B"] * 5,
                           "status": ["false"] * 15 + ["rts"] * 15 + ["false"] * 5})
    fr = mn.false_rates(status, P)
    pooled = 20 / 35
    assert fr["A"] == pytest.approx(0.5)
    assert fr["B"] == pytest.approx(pooled)
    assert fr["unseen"] == pytest.approx(pooled)


def test_priority_fills_unrepresented_regions_first_and_interleaves():
    """§6: v = (1 + fr) / (1 + N + k). A has 3 existing positives, B none."""
    seeds = pd.DataFrame({"rts_id": [1, 2, 3, 4, 5, 6], "region": ["A", "A", "A", "B", "B", "B"],
                          "max_prob": [0.9, 0.5, 0.7, 0.8, 0.4, 0.6]})
    v = mn.seed_priority(seeds, n_existing={"A": 3}, fr={"A": 0.0, "B": 0.0})
    order = seeds.assign(v=v).sort_values(["v", "max_prob", "rts_id"], ascending=[False, True, True])
    # B: 1/1, 1/2, 1/3; A: 1/4, 1/5, 1/6 — B before A, lowest max_prob first inside a region
    assert list(order["rts_id"]) == [5, 6, 4, 2, 3, 1]


def test_false_rate_doubles_a_regions_share():
    seeds = pd.DataFrame({"rts_id": range(8), "region": ["A"] * 4 + ["B"] * 4, "max_prob": [0.5] * 8})
    v = mn.seed_priority(seeds, n_existing={}, fr={"A": 1.0, "B": 0.0})
    top = seeds.assign(v=v).nlargest(6, "v")
    assert (top["region"] == "A").sum() == 4 and (top["region"] == "B").sum() == 2


# --------------------------------------------------------------------------
# labels
# --------------------------------------------------------------------------
WIN = mn.window_bounds(IX0, IY0)


def label_of(census: gpd.GeoDataFrame, categories: dict | None = None,
             edits: dict | None = None) -> np.ndarray:
    census = census.copy()
    census["category"] = census["rts_id"].map(categories or {})
    return mn.rasterize_label(WIN, mn.label_shapes(WIN, census, edits or {}, P))


def test_asis_polygon_is_one_in_the_core_and_ignore_on_the_ring():
    g = px_box(200, 200, 60, 60)
    lab = label_of(polys([(1, "rts", g)]), {1: "asis"})
    w = mn.ring_width_px(g.area, P)
    assert w == pytest.approx(np.clip(0.15 * np.sqrt(60 * 60 / np.pi), 2, 8))
    assert set(np.unique(lab)) == {0, 1, 255}
    row = 512 - 230  # a row through the middle of the polygon (rasters run top-down)
    ones = np.flatnonzero(lab[row] == 1)
    assert ones.min() >= 200 + w - 1 and ones.max() <= 260 - w
    assert lab[row, 200] == 255 and lab[row, 259] == 255
    assert (lab == 1).sum() >= P.min_positive_px


@pytest.mark.parametrize("status, category", [
    ("rts", None), ("rts", "drop"), ("rts", "adjust"), ("unsure", None), ("unreviewed", None),
    ("disputed", None)])
def test_anything_that_may_be_rts_without_a_usable_outline_is_ignore(status, category):
    lab = label_of(polys([(1, status, px_box(200, 200, 60, 60))]), {1: category})
    assert set(np.unique(lab)) == {0, 255}


def test_rts_cut_by_the_window_edge_is_ignore():
    lab = label_of(polys([(1, "rts", px_box(490, 200, 60, 60))]), {1: "asis"})
    assert 1 not in np.unique(lab) and 255 in np.unique(lab)


def test_false_polygon_is_background():
    lab = label_of(polys([(1, "false", px_box(200, 200, 60, 60))]))
    assert set(np.unique(lab)) == {0}


def test_a_core_under_ten_pixels_makes_the_polygon_ignore():
    lab = label_of(polys([(1, "rts", px_box(200, 200, 6, 6))]), {1: "asis"})
    assert set(np.unique(lab)) == {0, 255}


def test_ignore_wins_over_a_neighbours_core():
    """Paint order 0, 1, 255: an unsure polygon's ring (8 px) reaches into the next core."""
    unsure, asis = px_box(100, 200, 200, 200), px_box(302, 200, 60, 60)  # asis core from x≈307.1
    lab = label_of(polys([(1, "unsure", unsure), (2, "rts", asis)]), {2: "asis"})
    row = 512 - 230
    assert lab[row, 307] == 255 and lab[row, 320] == 1


def test_adjusted_polygon_is_labelled_as_drawn():
    drawn = px_box(210, 210, 30, 30)
    lab = label_of(polys([(1, "rts", px_box(200, 200, 60, 60))]), {1: "adjust"},
                   {1: [(drawn, 1)]})
    assert (lab == 1).sum() == 30 * 30
    assert 255 not in np.unique(lab)


def test_an_edit_that_leaves_the_window_falls_back_to_ignore():
    lab = label_of(polys([(1, "rts", px_box(400, 200, 60, 60))]), {1: "adjust"},
                   {1: [(px_box(400, 200, 200, 60), 1)]})
    assert 1 not in np.unique(lab) and 255 in np.unique(lab)


# --------------------------------------------------------------------------
# census
# --------------------------------------------------------------------------
def test_background_no_reviewer_saw_becomes_ignore():
    """Outside every reviewed view a 0 is unchecked ground: 255. Labels of 1 and 255 stay."""
    g = px_box(100, 100, 40, 40)
    lab = label_of(polys([(1, "rts", g)]), {1: "asis"})
    half = mn.window_bounds(IX0, IY0)
    left = (half[0], half[1], half[0] + mn.TILE_M / 2, half[3])       # the west half was on screen
    out = mn.ignore_unseen(lab, WIN, [left])
    assert (out[:, :256] == lab[:, :256]).all()                       # seen: unchanged
    assert set(np.unique(out[:, 256:])) == {255}                      # unseen background
    assert (out == 1).sum() == (lab == 1).sum()
    assert (mn.ignore_unseen(lab, WIN, []) != 0).all()                # no view at all: no background
    assert (mn.ignore_unseen(lab, WIN, [WIN]) == lab).all()


def test_census_status_marks_disputes_and_unreviewed():
    ids = pd.Series([1, 2, 3, 4])
    merged = pd.DataFrame({"rts_id": [1, 2, 3], "qc_verdict": ["rts", "false", "rts"],
                           "agreement": [np.nan, True, False]})
    got = mn.census_status(ids, merged)
    assert list(got) == ["rts", "false", "disputed", "unreviewed"]


def test_census_parity_requires_one_coverage_verdict_per_item_of_every_done_batch():
    manifest = pd.DataFrame({"rts_id": [1, 2, 3, 4, 1], "batch_id": ["b0", "b0", "b1", "b1", "b1"],
                             "injected": [False, False, False, False, True]})
    full = pd.DataFrame({"rts_id": [1, 2, 3, 4, 1], "batch_id": ["b0", "b0", "b1", "b1", "b1"],
                         "injected": [False, False, False, False, True],
                         "verdict": ["rts", "false", "unsure", "rts", "rts"]})
    report = mn.census_parity(manifest, full)
    assert report["batches"] == ["b0", "b1"] and report["items_done"] == 4
    assert report["verdicts"] == {"rts": 2, "false": 1, "unsure": 1}
    with pytest.raises(ValueError, match="b1"):
        mn.census_parity(manifest, full.drop(index=3))


def test_census_parity_accepts_an_override_and_counts_its_verdict():
    """A census override (§8) is a second coverage record by design, not a duplicate."""
    manifest = pd.DataFrame({"rts_id": [1, 2], "batch_id": ["b0", "b0"], "injected": False})
    base = pd.DataFrame({"rts_id": [1, 2], "batch_id": ["b0", "b0"], "injected": False,
                         "verdict": ["rts", "rts"], "reviewed_at": [1.0, 1.0]})
    over = pd.DataFrame({"rts_id": [1], "batch_id": ["b0"], "injected": False,
                         "verdict": ["false"], "reviewed_at": [2.0], "override": [True]})
    before = mn.census_parity(manifest, base)
    after = mn.census_parity(manifest, pd.concat([base, over], ignore_index=True))
    assert after["items_done"] == 2
    assert after["verdicts"] == {"rts": 1, "false": 1}
    assert after["snapshot"] != before["snapshot"]
