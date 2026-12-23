"""Tests for scripts/mine_select.py — census verdicts → windows, queue, cross check, report.

Spec: data/mining.md §3–§7, §9, §10, §12. Synthetic census on the z15 grid; no GCS.
"""

from __future__ import annotations

import dataclasses
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import yaml
from shapely.geometry import box

from data import mining as mn
from scripts import mine_select as ms
from scripts.build_review_manifest import CONTEXT_COLS
from tests.test_mining import IX0, IY0, px_box

P = mn.MiningParams()
# Three regions side by side, 4000 px wide; ValC is held out.
REGIONS = gpd.GeoDataFrame({"ECO_NAME": ["TrainA", "TrainB", "ValC"]},
                           geometry=[px_box(0, 0, 4000, 4000), px_box(4000, 0, 4000, 4000),
                                     px_box(8000, 0, 4000, 4000)], crs=3857)
POOL = pd.DataFrame({"Tile_ID": [f"t{i}" for i in range(5)], "TrainClass": "positive",
                     "RegionName": "TrainA"})


def census_of(rows: list[tuple[int, str, float, object]]) -> gpd.GeoDataFrame:
    """Census polygons: (rts_id, status, max_prob, geometry) plus the manifest context."""
    g = gpd.GeoDataFrame({"rts_id": [r[0] for r in rows], "status": [r[1] for r in rows],
                          "max_prob": [r[2] for r in rows]},
                         geometry=[r[3] for r in rows], crs=3857)
    g["conf_class"] = "low"
    g["area_m2"] = g.geometry.area
    ll = g.geometry.centroid.to_crs(4326)
    g["centroid_lat"], g["centroid_lon"] = ll.y, ll.x
    return g


def run(census, **kw):
    return ms.select(census, REGIONS, {"ValC"}, POOL, P, year=2025, **kw)


def test_windows_touching_a_held_out_region_go_to_the_held_out_root():
    census = census_of([(1, "rts", 0.5, px_box(1000, 1000, 30, 30)),
                        (2, "rts", 0.5, px_box(7950, 1000, 30, 30)),   # TrainB, window reaches ValC
                        (3, "false", 0.9, px_box(9000, 1000, 30, 30))])
    tiles, *_ = run(census)
    touches = mn.touches_regions([tuple(b) for b in tiles.geometry.bounds.to_numpy()], REGIONS, {"ValC"})
    assert list(tiles["root"] == "holdout") == list(touches)
    assert set(tiles.loc[tiles["root"] == "delta", "seed_rts_ids"]) == {"1"}


def test_the_queue_holds_each_positive_tile_once_and_the_unrepresented_region_first():
    census = census_of([(1, "rts", 0.4, px_box(1000, 1000, 30, 30)),    # TrainA: 5 existing
                        (2, "rts", 0.9, px_box(5000, 1000, 30, 30)),    # TrainB: none
                        (3, "rts", 0.8, px_box(5060, 1000, 30, 30)),    # joins 2's window
                        (4, "false", 0.9, px_box(1500, 3000, 30, 30))])  # a negative is not reviewed
    tiles, queue, *_ = run(census)
    by_no = tiles.set_index("rank")
    # An item's id is the tile's number — its plan rank (data/mining.md §8).
    assert list(by_no.loc[queue["rts_id"], "seed_rts_ids"]) == ["3,2", "1"]
    assert list(queue["tile_id"]) == list(by_no.loc[queue["rts_id"], "tile_id"])
    assert set(CONTEXT_COLS) <= set(queue.columns)


def test_a_tile_a_root_already_holds_is_not_queued_again():
    census = census_of([(1, "rts", 0.5, px_box(1000, 1000, 30, 30)),
                        (2, "rts", 0.5, px_box(5000, 1000, 30, 30))])
    early, queue, *_ = run(census)
    staged = early["tile_id"].iloc[0]
    pool = POOL.assign(Tile_ID=[f"{staged}_2025"] + list(POOL["Tile_ID"][1:]))
    _, later, *_ = ms.select(census, REGIONS, {"ValC"}, pool, P, previous=early, year=2025)
    assert len(queue) == 2 and list(later["tile_id"]) == [early["tile_id"].iloc[1]]


def test_a_restart_keeps_staged_and_negative_windows_and_places_the_other_positives_anew():
    """The switch to per-tile review: unjudged positive windows are placed again, without overlap."""
    rows = [(1, "rts", 0.5, px_box(1000, 1000, 30, 30)), (2, "rts", 0.6, px_box(1470, 1000, 30, 30)),
            (3, "false", 0.9, px_box(1500, 3000, 30, 30))]
    overlapping = dataclasses.replace(P, max_positive_iou=0.25)
    old, *_ = ms.select(census_of(rows), REGIONS, {"ValC"}, POOL, overlapping, year=2025)
    a, b = old[old["kind"] == "positive"].sort_values("seed_rts_ids").geometry
    assert a.intersection(b).area > 0                      # the old plan let positives overlap
    first = old.loc[old["seed_rts_ids"] == "1", "tile_id"].item()
    pool = POOL.assign(Tile_ID=[f"{first}_2025"] + list(POOL["Tile_ID"][1:]))

    kept = ms.restart_positives(old, pool, 2025)
    assert set(kept["seed_rts_ids"]) == {"1", "3"}
    new, queue, *_ = ms.select(census_of(rows), REGIONS, {"ValC"}, pool, P, previous=kept, year=2025)
    for seed in ("1", "3"):                                # kept where they were
        assert new.loc[new["seed_rts_ids"] == seed, "tile_id"].item() == \
            old.loc[old["seed_rts_ids"] == seed, "tile_id"].item()
    a, b = new[new["kind"] == "positive"].sort_values("seed_rts_ids").geometry
    assert a.intersection(b).area == 0
    assert list(new.set_index("rank").loc[queue["rts_id"], "seed_rts_ids"]) == ["2"]


def test_known_slumps_block_negatives_and_are_reported():
    known = gpd.GeoDataFrame(geometry=[px_box(1000, 1000, 40, 40), px_box(3000, 1000, 40, 40),
                                       px_box(2000, 1250, 40, 40)], crs=3857)
    census = census_of([(1, "false", 0.9, px_box(1005, 1005, 20, 20)),  # on a known slump
                        (2, "rts", 0.5, px_box(3005, 1005, 20, 20)),    # confirmed
                        (3, "false", 0.9, px_box(2000, 1000, 30, 30))])  # 220 px from one
    tiles, _, cross, report = run(census, known=known)
    assert set(zip(cross["rts_id"], cross["finding"])) == {(1, "false_on_known_slump"),
                                                           (2, "rts_on_known_slump")}
    neg = tiles[tiles["kind"] == "negative"]
    assert list(neg["seed_rts_ids"]) == ["3"]
    assert not neg.geometry.iloc[0].intersects(known.geometry.iloc[2])
    assert report["seeds"]["negative"]["known_slump"] == 1


def test_a_rerun_on_a_larger_census_keeps_every_earlier_window():
    rows = [(1, "rts", 0.5, px_box(1000, 1000, 30, 30)), (2, "false", 0.9, px_box(2000, 2000, 30, 30)),
            (3, "unreviewed", 0.4, px_box(1300, 1000, 30, 30)), (4, "unreviewed", 0.4, px_box(5000, 3000, 30, 30))]
    early, *_ = run(census_of(rows))
    rows[2], rows[3] = (3, "rts", 0.4, rows[2][3]), (4, "false", 0.4, rows[3][3])
    late, queue, *_ = run(census_of(rows), previous=early)
    kept = late.set_index("tile_id").loc[early["tile_id"]]
    assert (kept[["ix", "iy"]].to_numpy() == early[["ix", "iy"]].to_numpy()).all()
    assert len(late) > len(early)
    assert list(kept["rank"]) == list(early["rank"])       # a tile's number never changes
    assert set(late.set_index("rank").loc[queue["rts_id"], "kind"]) == {"positive"}


def test_an_earlier_negative_window_that_is_no_longer_pure_is_retired():
    rows = [(1, "false", 0.9, px_box(1000, 1000, 30, 30))]
    early, *_ = run(census_of(rows))
    late, _, _, report = run(census_of([(1, "disputed", 0.9, rows[0][3])]), previous=early)
    row = late.set_index("tile_id").loc[early["tile_id"].iloc[0]]
    assert not row["active"] and row["reason"] == "impure"
    assert report["windows"]["retired"] == {"impure": 1}


def test_a_polygon_touching_a_negative_window_edge_does_not_retire_it():
    """Census polygons share the pixel grid: an edge contact puts no pixel inside."""
    rows = [(1, "false", 0.9, px_box(1000, 1000, 30, 30))]
    early, *_ = run(census_of(rows))
    x1 = early.geometry.iloc[0].bounds[2]
    touching = box(x1, early.geometry.iloc[0].bounds[1], x1 + 30 * mn.RESOLUTION_M,
                   early.geometry.iloc[0].bounds[1] + 30 * mn.RESOLUTION_M)
    late, *_ = run(census_of(rows + [(2, "unreviewed", 0.4, touching)]), previous=early)
    assert late.set_index("tile_id").loc[early["tile_id"].iloc[0], "active"]


def test_a_window_is_taken_only_by_a_pool_tile_of_the_same_imagery_year():
    """The same ground in another year is a different tile (versions.yaml SCHEME 4)."""
    census = census_of([(1, "rts", 0.5, px_box(1000, 1000, 30, 30))])
    first = run(census)[0]["tile_id"].iloc[0]
    other_year = POOL.assign(Tile_ID=[first] + list(POOL["Tile_ID"][1:]))            # bare = 2024
    same_year = POOL.assign(Tile_ID=[f"{first}_2025"] + list(POOL["Tile_ID"][1:]))
    assert ms.select(census, REGIONS, {"ValC"}, other_year, P, year=2025)[0]["tile_id"].iloc[0] == first
    assert ms.select(census, REGIONS, {"ValC"}, same_year, P, year=2025)[0]["tile_id"].iloc[0] != first


def test_selection_is_deterministic():
    rng = np.random.default_rng(0)
    rows = [(i, rng.choice(["rts", "false", "unsure"]), float(rng.uniform(0.3, 1)),
             px_box(*rng.integers(100, 11000, 2), 30, 30)) for i in range(60)]
    a = run(census_of(rows))
    b = run(census_of(rows))
    pd.testing.assert_frame_equal(a[0], b[0])
    pd.testing.assert_frame_equal(a[1], b[1])


# --------------------------------------------------------------------------
# end to end through files, as the CLI runs
# --------------------------------------------------------------------------
@pytest.fixture
def workspace(tmp_path):
    census = census_of([(1, "rts", 0.5, px_box(1000, 1000, 30, 30)),
                        (2, "false", 0.9, px_box(2000, 2000, 30, 30)),
                        (3, "rts", 0.6, px_box(5000, 1000, 30, 30)),
                        (4, "rts", 0.7, px_box(9000, 1000, 30, 30))])
    census.drop(columns="status").to_file(tmp_path / "candidates.gpkg", driver="GPKG")
    manifest = pd.DataFrame({"rts_id": [1, 2, 3, 4], "batch_id": ["b00000"] * 2 + ["b00001"] * 2,
                             "seq": [0, 1, 0, 1], "injected": False})
    manifest.to_parquet(tmp_path / "manifest.parquet", index=False)
    (tmp_path / "verdicts").mkdir()
    for bid, recs in (("b00000", [(1, "rts"), (2, "false")]), ("b00001", [(3, "rts"), (4, "rts")])):
        (tmp_path / "verdicts" / f"{bid}.jsonl").write_text("\n".join(json.dumps(
            {"rts_id": i, "verdict": v, "reviewer": "ann", "batch_id": bid, "injected": False,
             "reviewed_at": 1.0}) for i, v in recs))
    REGIONS.to_file(tmp_path / "regions.geojson", driver="GeoJSON")
    (tmp_path / "splits.yaml").write_text(yaml.safe_dump(
        {"train": ["TrainA", "TrainB"], "val_realistic": ["ValC"], "test_realistic": []}))
    (tmp_path / "root").mkdir()
    POOL.assign(centroid_lat=0.0, centroid_lon=0.0, UIDs="").to_csv(tmp_path / "root" / "metadata.csv",
                                                                     index=False)
    qx = range((IX0 - 4096) // 4096, (IX0 + 13000) // 4096 + 1)
    qy = range((IY0 - 4096) // 4096, (IY0 + 5000) // 4096 + 1)
    pd.DataFrame([(x, y) for x in qx for y in qy], columns=["x", "y"]).to_csv(tmp_path / "quads.csv",
                                                                              index=False)
    cfg = {"source": "2025q3_south", "year": 2025,
           "census": {"verdicts": str(tmp_path / "verdicts"), "manifest": str(tmp_path / "manifest.parquet"),
                      "candidates": str(tmp_path / "candidates.gpkg")},
           "pool": {"roots": [str(tmp_path / "root")], "regions_geojson": str(tmp_path / "regions.geojson"),
                    "splits_yaml": str(tmp_path / "splits.yaml")},
           "imagery": {"quad_index": str(tmp_path / "quads.csv")},
           "known_slumps": [], "params": {"margin_px": 16}}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    return tmp_path


def test_main_writes_the_plan_and_records_the_census(workspace):
    out = workspace / "plan"
    assert ms.main(["--config", str(workspace / "cfg.yaml"), "--out", str(out)]) == 0
    tiles = gpd.read_file(out / "tiles.gpkg")
    assert tiles.crs.to_epsg() == 3857 and len(tiles) == 4
    assert set(tiles["root"]) == {"delta", "holdout"}
    queue = pd.read_parquet(out / "queue.parquet")
    # TrainB and ValC hold no positives yet, so their tiles come first.
    assert list(tiles.set_index("rank").loc[queue["rts_id"], "seed_rts_ids"]) == ["3", "4", "1"]
    report = json.loads((out / "report.json").read_text())
    assert report["census"]["items_done"] == 4
    assert report["census"]["verdicts"] == {"rts": 3, "false": 1}
    assert report["census"]["batches"] == ["b00000", "b00001"]
    assert report["source"] == "2025q3_south" and "data_id" not in report


def test_main_stops_when_the_census_does_not_match_the_vm_record(workspace):
    (workspace / "verdicts" / "b00001.jsonl").write_text(json.dumps(
        {"rts_id": 3, "verdict": "rts", "reviewer": "ann", "batch_id": "b00001", "injected": False,
         "reviewed_at": 1.0}))
    with pytest.raises(ValueError, match="b00001"):
        ms.main(["--config", str(workspace / "cfg.yaml"), "--out", str(workspace / "plan")])
