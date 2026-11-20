"""Tests for scripts/mine_stage.py — plan + categorisation + edits → staged training roots.

Spec: data/mining.md §5, §8, §9, §12. Imagery is faked (no GCS, no torch); the plan comes
from scripts/mine_select.py on a synthetic census.
"""

from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio

from data import mining as mn
from data.splits import load_metadata
from scripts import mine_stage as st
from tests.test_mine_select import POOL, REGIONS, census_of, run
from tests.test_mining import px_box

P = mn.MiningParams()
STATS = {"rgb": {"channel_names": ["R", "G", "B"], "mean": [100.0, 100.0, 100.0], "std": [10.0] * 3},
         "extra": {"channel_names": ["ndvi"], "mean": [0.5], "std": [0.1]}}


@pytest.fixture
def plan():
    census = census_of([
        (1, "rts", 0.5, px_box(1000, 1000, 60, 60)),     # asis → positive, delta
        (2, "rts", 0.6, px_box(3000, 1000, 60, 60)),     # adjust, edited → positive
        (3, "rts", 0.7, px_box(5000, 1000, 60, 60)),     # adjust, no edit → adjust list, not staged
        (4, "rts", 0.8, px_box(9000, 1000, 60, 60)),     # asis, in ValC → holdout
        (5, "false", 0.9, px_box(1500, 3000, 30, 30)),   # negative, delta
        (6, "false", 0.9, px_box(6000, 3000, 30, 30)),   # negative whose imagery has a gap
    ])
    tiles, *_ = run(census)
    categories = pd.Series({1: "asis", 2: "adjust", 3: "adjust", 4: "asis"})
    edits = {2: [(px_box(3010, 1010, 40, 40), 1)]}
    return tiles, census, categories, edits


def fake_pixels(gap_tile_bounds):
    """Constant imagery; one window has a single NoData pixel."""
    def read(bounds_list):
        for b in bounds_list:
            nodata = np.zeros((512, 512), dtype=bool)
            if tuple(b) == tuple(gap_tile_bounds):
                nodata[0, 0] = True
            yield (np.full((3, 512, 512), 100.0, np.float32), nodata,
                   np.full((512, 512), 0.5, np.float32))
    return read


def stage(plan, tmp_path, pool_ids=frozenset(POOL["Tile_ID"]), **kw):
    tiles, census, categories, edits = plan
    gap = tiles[tiles["seed_rts_ids"] == "6"].geometry.iloc[0].bounds
    return st.stage(tiles, census, categories, edits, P, fake_pixels(gap), tmp_path, "D4.0",
                    2025, pool_ids=set(pool_ids), regions=REGIONS, heldout={"ValC"},
                    stats=STATS, **kw)


def test_stage_writes_both_roots_laid_out_like_d1(plan, tmp_path):
    report = stage(plan, tmp_path)
    delta, held = tmp_path / "D4.0_delta", tmp_path / "D4.0_holdout"
    md = load_metadata(delta / "metadata.csv")
    assert set(md["track"]) == {"positive", "hard_negative"}
    assert set(load_metadata(held / "metadata.csv")["seed_rts_ids"].astype(str)) == {"4"}
    for root in (delta, held):
        for row in load_metadata(root / "metadata.csv").itertuples():
            with rasterio.open(root / "PLANET-RGB" / f"{row.Tile_ID}.tif") as src:
                assert src.count == 3 and src.dtypes[0] == "uint8" and src.crs.to_epsg() == 3857
                assert src.res == pytest.approx((mn.RESOLUTION_M, mn.RESOLUTION_M))
            with rasterio.open(root / "EXTRA" / f"{row.Tile_ID}.tif") as src:
                assert src.count == 1 and src.dtypes[0] == "float32"
            assert mn.geohash(row.centroid_lat, row.centroid_lon) == row.Tile_ID
            has_label = (root / "labels" / f"{row.Tile_ID}.tif").exists()
            assert has_label == (row.TrainClass == "positive")
    assert report["counts"] == {"D4.0_delta": {"positive": 2, "negative": 1},
                                "D4.0_holdout": {"positive": 1, "negative": 0}}


def test_positive_labels_follow_categories_and_edits(plan, tmp_path):
    stage(plan, tmp_path)
    md = load_metadata(tmp_path / "D4.0_delta" / "metadata.csv")
    md.index = md["seed_rts_ids"].astype(str)
    with rasterio.open(tmp_path / "D4.0_delta" / "labels" / f"{md.loc['2', 'Tile_ID']}.tif") as src:
        lab = src.read(1)
    assert (lab == 1).sum() == 40 * 40 and 255 not in np.unique(lab)
    assert md.loc["2", "category"] == "adjusted" and md.loc["1", "category"] == "asis"
    assert md.loc["1", "UIDs"] == "1"


def test_unedited_adjust_polygons_go_to_the_adjust_list_and_are_not_staged(plan, tmp_path):
    report = stage(plan, tmp_path)
    adjust = gpd.read_file(tmp_path / "adjust_list.gpkg", layer="polygons")
    assert list(adjust["rts_id"]) == [3]
    assert report["skipped"]["few_ones"] == 1


def test_a_window_with_missing_imagery_is_dropped(plan, tmp_path):
    report = stage(plan, tmp_path)
    assert report["skipped"]["nodata"] == 1
    md = load_metadata(tmp_path / "D4.0_delta" / "metadata.csv")
    assert "6" not in set(md["seed_rts_ids"].astype(str))


def test_staging_reports_drift_against_the_lineage_stats(plan, tmp_path):
    report = stage(plan, tmp_path)
    assert report["drift"]["R"]["mean_shift_sigma"] == pytest.approx(0.0)
    assert report["drift"]["ndvi"]["mean"] == pytest.approx(0.5)


def test_bad_edits_fail_loudly(plan, tmp_path):
    tiles, census, categories, _ = plan
    with pytest.raises(ValueError, match="value"):
        st.validate_edits(gpd.GeoDataFrame({"rts_id": [2], "value": [7]},
                                           geometry=[px_box(3010, 1010, 40, 40)], crs=3857), census)
    with pytest.raises(ValueError, match="not an rts"):
        st.validate_edits(gpd.GeoDataFrame({"rts_id": [5], "value": [1]},
                                           geometry=[px_box(1500, 3000, 10, 10)], crs=3857), census)


def test_a_tile_id_already_in_the_pool_fails_loudly(plan, tmp_path):
    tiles = plan[0]
    with pytest.raises(ValueError, match="collide"):
        stage(plan, tmp_path, pool_ids={tiles["tile_id"].iloc[0]})


def test_version_json_records_the_freeze(plan, tmp_path):
    stage(plan, tmp_path, snapshot={"census": "abc", "categorise": "def"})
    v = json.loads((tmp_path / "D4.0_delta" / "version.json").read_text())
    assert v["data_id"] == "D4.0" and v["root"] == "delta" and v["snapshot"]["census"] == "abc"
    assert v["counts"] == {"positive": 2, "negative": 1}
