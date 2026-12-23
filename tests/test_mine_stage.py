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
from review.crops import crop_bounds
from scripts import mine_stage as st
from tests.test_mine_select import POOL, REGIONS, census_of, run
from tests.test_mining import px_box

P = mn.MiningParams()
POS, NEG = "2025q3_south_pos_poly_20261222", "2025q3_south_neg_20261222"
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


def stage(plan, tmp_path, pool_ids=frozenset(POOL["Tile_ID"]), kind="positive", subset=None, **kw):
    tiles, census, categories, edits = plan
    gap = tiles[tiles["seed_rts_ids"] == "6"].geometry.iloc[0].bounds
    subset = subset or {"positive": POS, "negative": NEG}[kind]
    return st.stage(tiles, census, categories, edits, P, fake_pixels(gap), tmp_path, subset, kind,
                    2025, pool_ids=set(pool_ids), regions=REGIONS, heldout={"ValC"},
                    stats=STATS, **kw)


def test_stage_writes_one_kind_into_main_and_holdout_laid_out_like_d1(plan, tmp_path):
    report = stage(plan, tmp_path)
    main, held = tmp_path / POS / "main", tmp_path / POS / "holdout"
    md = load_metadata(main / "metadata.csv")
    assert set(md["track"]) == {"positive"} and set(md["Version"]) == {POS}
    assert set(load_metadata(held / "metadata.csv")["seed_rts_ids"].astype(str)) == {"4"}
    for root in (main, held):
        for row in load_metadata(root / "metadata.csv").itertuples():
            with rasterio.open(root / "PLANET-RGB" / f"{row.Tile_ID}.tif") as src:
                assert src.count == 3 and src.dtypes[0] == "uint8" and src.crs.to_epsg() == 3857
                assert src.res == pytest.approx((mn.RESOLUTION_M, mn.RESOLUTION_M))
            with rasterio.open(root / "EXTRA" / f"{row.Tile_ID}.tif") as src:
                assert src.count == 1 and src.dtypes[0] == "float32"
            # Tile_ID = geohash of the centre + the imagery year (versions.yaml SCHEME 4)
            assert row.Tile_ID == f"{mn.geohash(row.centroid_lat, row.centroid_lon)}_2025"
            assert (root / "labels" / f"{row.Tile_ID}.tif").exists()
    assert report["counts"] == {"main": {"positive": 2, "negative": 0},
                                "holdout": {"positive": 1, "negative": 0}}


def test_negatives_are_staged_as_their_own_subset_without_label_files(plan, tmp_path):
    report = stage(plan, tmp_path, kind="negative")
    md = load_metadata(tmp_path / NEG / "main" / "metadata.csv")
    assert set(md["track"]) == {"hard_negative"} and len(md) == 1
    assert not (tmp_path / NEG / "main" / "labels").exists()
    assert not (tmp_path / POS).exists() and not (tmp_path / "adjust_list.gpkg").exists()
    assert report["counts"]["main"] == {"positive": 0, "negative": 1}


def test_positive_labels_follow_categories_and_edits(plan, tmp_path):
    stage(plan, tmp_path)
    md = load_metadata(tmp_path / POS / "main" / "metadata.csv")
    md.index = md["seed_rts_ids"].astype(str)
    with rasterio.open(tmp_path / POS / "main" / "labels" / f"{md.loc['2', 'Tile_ID']}.tif") as src:
        lab = src.read(1)
    assert (lab == 1).sum() == 40 * 40 and 255 not in np.unique(lab)
    assert md.loc["2", "category"] == "adjusted" and md.loc["1", "category"] == "asis"
    assert md.loc["1", "UIDs"] == "1"


def test_pixels_are_read_in_bounded_batches():
    class Ex:
        sizes: list[int] = []

        def map(self, fn, items, chunksize=1):
            self.sizes.append(len(items))
            return [fn(i) for i in items]

    assert list(st.batched_map(Ex(), lambda i: i * 2, list(range(10)), batch=4)) == [i * 2 for i in range(10)]
    assert Ex.sizes == [4, 4, 2]


def test_ground_outside_the_reviewed_views_is_ignore(tmp_path):
    """A small polygon is judged on a 1.5 km view; the tile is 2.4 km. The rest was never seen."""
    census = census_of([(1, "rts", 0.5, px_box(1000, 1000, 20, 20))])
    tiles, *_ = run(census)
    st.stage(tiles, census, pd.Series({1: "asis"}), {}, P, fake_pixels(()), tmp_path, POS, "positive",
             2025, pool_ids=set(), regions=REGIONS, heldout={"ValC"}, stats=STATS)
    md = load_metadata(tmp_path / POS / "main" / "metadata.csv")
    with rasterio.open(tmp_path / POS / "main" / "labels" / f"{md['Tile_ID'].iloc[0]}.tif") as src:
        lab, win = src.read(1), src.bounds
    view = crop_bounds(census.geometry.iloc[0].bounds)[1]
    px = lambda v, lo: int(round((v - lo) / mn.RESOLUTION_M))          # noqa: E731
    c0, c1 = max(px(view[0], win.left), 0), min(px(view[2], win.left), 512)
    r0, r1 = max(px(win.top, view[3]), 0), min(px(win.top, view[1]), 512)
    inside = np.zeros((512, 512), dtype=bool)
    inside[r0:r1, c0:c1] = True
    assert 0 < inside.mean() < 0.5
    assert 0 not in np.unique(lab[~inside]) and (lab[inside] == 0).mean() > 0.9
    assert (lab == 1).sum() >= P.min_positive_px


def test_unedited_adjust_polygons_go_to_the_adjust_list_and_are_not_staged(plan, tmp_path):
    report = stage(plan, tmp_path)
    adjust = gpd.read_file(tmp_path / "adjust_list.gpkg", layer="polygons")
    assert list(adjust["rts_id"]) == [3]
    assert report["skipped"]["few_ones"] == 1


def test_a_window_with_missing_imagery_is_dropped(plan, tmp_path):
    report = stage(plan, tmp_path, kind="negative")
    assert report["skipped"]["nodata"] == 1
    md = load_metadata(tmp_path / NEG / "main" / "metadata.csv")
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


def test_an_increment_holds_only_windows_no_earlier_subset_of_that_year_staged(plan, tmp_path):
    """A later freeze of the same census skips what is already staged; other years do not count."""
    stage(plan, tmp_path)
    first = load_metadata(tmp_path / POS / "main" / "metadata.csv")
    staged_id = first["Tile_ID"].iloc[0]
    bare = staged_id.split("_")[0]
    later = "2025q3_south_pos_tile_20270105"
    report = stage(plan, tmp_path, pool_ids={staged_id}, subset=later)
    md = load_metadata(tmp_path / later / "main" / "metadata.csv")
    assert staged_id not in set(md["Tile_ID"]) and len(md) == len(first) - 1
    assert report["skipped"]["already_staged"] == 1
    report = stage(plan, tmp_path, pool_ids={bare, f"{bare}_2023"}, subset=later + "b")
    assert "already_staged" not in report["skipped"]


def test_an_existing_subset_folder_is_never_overwritten(plan, tmp_path):
    stage(plan, tmp_path)
    with pytest.raises(FileExistsError, match=POS):
        stage(plan, tmp_path)


def test_version_json_records_the_freeze(plan, tmp_path):
    stage(plan, tmp_path, snapshot={"census": "abc", "categorise": "def"})
    v = json.loads((tmp_path / POS / "main" / "version.json").read_text())
    assert v["subset"] == POS and v["folder"] == "main" and v["snapshot"]["census"] == "abc"
    assert v["counts"] == {"positive": 2, "negative": 0} and "data_id" not in v


REGISTRY = {"subsets_root": "gs://b/training", "subsets": [
    {"name": "D1.0", "gcs_root": "gs://b/training/v1.0", "splits": True},
    {"name": POS, "heldout_from": "D1.0"},
    {"name": NEG, "heldout_from": "D1.0", "sha256": "a" * 64},
    {"name": "2024q3_south_neg_20270301", "heldout_from": "D1.0"}]}
CFG = {"source": "2025q3_south", "pool": {"splits_yaml": "gs://b/training/v1.0/splits.yaml"}}


def test_staging_takes_only_a_name_the_registry_holds_open_for_this_census():
    st.check_registered(POS, CFG, REGISTRY)
    for subset, cfg, needle in [
            ("2025q3_south_pos_tile_20270105", CFG, "not registered"),
            (NEG, CFG, "frozen"),
            ("2024q3_south_neg_20270301", CFG, "source"),
            (POS, {**CFG, "pool": {"splits_yaml": "gs://b/training/other/splits.yaml"}}, "heldout_from")]:
        with pytest.raises(ValueError, match=needle):
            st.check_registered(subset, cfg, REGISTRY)
