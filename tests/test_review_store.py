"""Unit tests for review.store.ReviewStore — the campaign's queue correctness.

Network-free: reuses the FakeBucket from `tests/test_claim.py`, which emulates
GCS create-if-absent atomicity. Covers the invariants a multi-reviewer campaign
depends on: two reviewers never get one batch, a claim outlives any plausible
rating session but not a week, a submitted batch is never re-served, submission
is idempotent, and the headline progress claim only counts a contiguous prefix.

Spec: `post-inference/review_campaign.md` §6, §9.
"""

from __future__ import annotations

import json
import time

import pandas as pd
import pytest

from review.store import STALE_AFTER_S, ReviewStore
from tests.test_claim import _FakeBucket


def _manifest(n_batches: int = 3, per_batch: int = 4) -> pd.DataFrame:
    """A tiny manifest: max_prob descends across batches, one injected item."""
    rows = []
    rts_id = 1
    for b in range(n_batches):
        for s in range(per_batch):
            rows.append({
                "rts_id": rts_id, "batch_id": f"b{b:05d}", "seq": s,
                "injected": False, "max_prob": 1.0 - 0.1 * b,
                "conf_class": "high", "area_m2": 1000.0,
                "centroid_lat": 70.0, "centroid_lon": -120.0,
            })
            rts_id += 1
    # One replicate of item 1, injected into the last batch.
    rows.append({"rts_id": 1, "batch_id": f"b{n_batches - 1:05d}",
                 "seq": per_batch, "injected": True, "max_prob": 1.0,
                 "conf_class": "high", "area_m2": 1000.0,
                 "centroid_lat": 70.0, "centroid_lon": -120.0})
    return pd.DataFrame(rows)


@pytest.fixture
def store() -> ReviewStore:
    return ReviewStore(_FakeBucket(), _manifest(), "campaign/review",
                       "campaign/crops")


# --- claiming -------------------------------------------------------------
def test_two_reviewers_never_get_the_same_batch(store):
    a = store.claim_next("ann")
    b = store.claim_next("bob")
    assert a == "b00000" and b == "b00001"


def test_queue_is_served_in_probability_order(store):
    assert [store.claim_next(f"r{i}") for i in range(3)] == \
        ["b00000", "b00001", "b00002"]


def test_exhausted_queue_returns_none(store):
    for i in range(3):
        store.claim_next(f"r{i}")
    assert store.claim_next("late") is None


def test_a_claim_outlives_any_rating_session(store):
    """A batch left overnight is still its reviewer's in the morning.

    The inference queue reclaimed after 30 min; a reviewer must not have their
    part-rated batch handed to someone else, because their verdicts live in the
    browser and would then be rated twice. Two days is far beyond any plausible
    session and well inside the one-week TTL.
    """
    store.claim_next("ann")
    two_days_ago = time.time() - 2 * 24 * 3600
    store.bucket.blob("campaign/review/claims/b00000").upload_from_string(
        json.dumps({"worker_id": "ann", "heartbeat_at": two_days_ago}))
    assert store.claim_next("bob") == "b00001"


def test_a_claim_older_than_the_ttl_returns_to_the_pool(store):
    """Past one week the batch is presumed abandoned and re-served."""
    store.claim_next("ann")
    expired = time.time() - STALE_AFTER_S - 60
    store.bucket.blob("campaign/review/claims/b00000").upload_from_string(
        json.dumps({"worker_id": "ann", "heartbeat_at": expired}))
    assert store.claim_next("bob") == "b00000"


def test_the_ttl_is_one_week_in_seconds(store):
    """The unit is seconds — a wrong unit here silently steals live batches."""
    assert STALE_AFTER_S == 604800.0


def test_a_released_claim_is_re_servable(store):
    """The manual escape hatch: deleting the claim object frees the batch."""
    store.claim_next("ann")
    store.bucket.blob("campaign/review/claims/b00000").delete()
    assert store.claim_next("bob") == "b00000"


def test_fresh_claim_is_not_stolen(store):
    store.claim_next("ann")
    assert store.claim_next("bob") == "b00001"


# --- submission -----------------------------------------------------------
def test_submitted_batch_is_never_re_served(store):
    store.claim_next("ann")
    ids = [i["rts_id"] for i in store.batch_items("b00000")]
    store.submit("ann", "b00000", {i: "rts" for i in ids})
    assert store.claim_next("bob") == "b00001"


def test_submit_is_idempotent(store):
    ids = [i["rts_id"] for i in store.batch_items("b00000")]
    assert store.submit("ann", "b00000", {i: "rts" for i in ids}) is True
    assert store.submit("ann", "b00000", {i: "false" for i in ids}) is False
    verdicts = store.read_verdicts()
    assert len(verdicts) == len(ids)
    assert set(verdicts["verdict"]) == {"rts"}  # the retry did not overwrite


def test_submit_rejects_an_id_from_another_batch(store):
    with pytest.raises(ValueError, match="not in batch"):
        store.submit("ann", "b00000", {999: "rts"})


def test_submit_rejects_an_unknown_verdict(store):
    ids = [i["rts_id"] for i in store.batch_items("b00000")]
    payload = {i: "rts" for i in ids}
    payload[ids[0]] = "maybe"
    with pytest.raises(ValueError, match="invalid verdicts"):
        store.submit("ann", "b00000", payload)


def test_the_default_vocabulary_is_the_census_one(store):
    assert store.verdicts == ("rts", "false", "unsure")


def test_a_campaign_can_set_its_own_vocabulary():
    """data/mining.md §8: the categorisation campaign rates asis / adjust / drop."""
    s = ReviewStore(_FakeBucket(), _manifest(), "campaign/review", "campaign/crops",
                    verdicts=("asis", "adjust", "drop"))
    first = [i["rts_id"] for i in s.batch_items("b00000")]
    assert s.submit("ann", "b00000", {i: "asis" for i in first})
    second = [i["rts_id"] for i in s.batch_items("b00001")]
    with pytest.raises(ValueError, match="invalid verdicts"):
        s.submit("ann", "b00001", {i: "rts" for i in second})


def test_submit_rejects_an_unknown_batch(store):
    with pytest.raises(ValueError, match="unknown batch"):
        store.submit("ann", "b99999", {})


def test_injected_items_are_flagged_in_the_record(store):
    items = store.batch_items("b00002")
    store.submit("ann", "b00002", {i["rts_id"]: "rts" for i in items})
    v = store.read_verdicts()
    # rts_id 1 appears in b00002 only as the injected replicate.
    assert bool(v.loc[v["rts_id"] == 1, "injected"].iloc[0]) is True
    assert not v.loc[v["rts_id"] != 1, "injected"].any()


# --- items ----------------------------------------------------------------
def test_batch_items_are_in_presentation_order_with_crop_keys(store):
    items = store.batch_items("b00000")
    assert [i["rts_id"] for i in items] == [1, 2, 3, 4]
    assert items[0]["tight_key"] == "campaign/crops/1_t.jpg"
    assert items[0]["wide_key"] == "campaign/crops/1_w.jpg"
    # The outline toggle's second copy of the same imagery.
    assert items[0]["tight_plain_key"] == "campaign/crops/1_t_plain.jpg"
    assert items[0]["wide_plain_key"] == "campaign/crops/1_w_plain.jpg"


# --- progress -------------------------------------------------------------
def test_headline_counts_only_a_contiguous_prefix(store):
    """Finishing a later batch must not claim the probabilities in between."""
    later = [i["rts_id"] for i in store.batch_items("b00001")]
    store.submit("ann", "b00001", {i: "rts" for i in later})
    p = store.progress()
    assert p["batches_done"] == 1
    assert p["batches_contiguous"] == 0
    assert p["headline_max_prob"] is None

    first = [i["rts_id"] for i in store.batch_items("b00000")]
    store.submit("ann", "b00000", {i: "rts" for i in first})
    p = store.progress()
    assert p["batches_contiguous"] == 2
    assert p["headline_max_prob"] == pytest.approx(0.9)


def test_progress_counts_coverage_items_not_injected_ones(store):
    items = store.batch_items("b00002")
    store.submit("ann", "b00002", {i["rts_id"]: "rts" for i in items})
    p = store.progress()
    assert p["items_total"] == 12          # 3 batches × 4, injected excluded
    assert p["items_done"] == 4            # the 5th item in b00002 is injected
    assert p["area_km2_total"] == pytest.approx(12 * 1000.0 / 1e6)


def test_submit_rejects_an_incomplete_batch(store):
    """A partial submit marks the batch done, so its unrated polygons would
    never be re-served while progress counted them as reviewed."""
    ids = [i["rts_id"] for i in store.batch_items("b00000")]
    with pytest.raises(ValueError, match="incomplete"):
        store.submit("ann", "b00000", {ids[0]: "rts"})
    assert store.progress()["batches_done"] == 0


# --- census overrides (the positive re-visit app, data/mining.md §8) -------
def _census(bucket) -> "CensusStatus":
    """A census over ids 1–12 (batches c0, c1) that has rated 1–6 rts."""
    from review.store import CensusStatus

    bucket.blob("census/review/verdicts/c0.jsonl").upload_from_string("\n".join(
        json.dumps({"rts_id": i, "verdict": "rts", "reviewer": "cy", "batch_id": "c0",
                    "injected": False, "reviewed_at": 1.0}) for i in range(1, 7)))
    man = pd.DataFrame({"rts_id": range(1, 13), "batch_id": ["c0"] * 6 + ["c1"] * 6,
                        "injected": False})
    return CensusStatus(bucket, "census/review", man)


def test_census_status_reads_the_latest_coverage_verdict():
    bucket = _FakeBucket()
    census = _census(bucket)
    census.refresh()
    assert census.verdict(1) == "rts" and census.verdict(7) is None
    bucket.blob("census/review/verdicts/c1.jsonl").upload_from_string(
        json.dumps({"rts_id": 7, "verdict": "false", "reviewer": "cy", "batch_id": "c1",
                    "injected": False, "reviewed_at": 2.0}) + "\n" +
        json.dumps({"rts_id": 1, "verdict": "false", "reviewer": "dee", "batch_id": "c1",
                    "injected": True, "reviewed_at": 3.0}))
    census.refresh()
    assert census.verdict(7) == "false"
    assert census.verdict(1) == "rts"  # a replicate never changes the census verdict


def test_revisit_submit_writes_census_overrides_once():
    bucket = _FakeBucket()
    census = _census(bucket)
    s = ReviewStore(bucket, _manifest(), "campaign/review", "campaign/crops",
                    verdicts=("asis", "adjust", "drop", "unsure", "false"), census=census)
    assert s.census_overrides() == ("unsure", "false")
    assert s.submit("ann", "b00000", {1: "false", 2: "asis", 3: "asis", 4: "unsure"})
    key = "census/review/verdicts/override_revisit_b00000.jsonl"
    rows = [json.loads(ln) for ln in bucket.blob(key).download_as_text().splitlines()]
    assert [(r["rts_id"], r["verdict"], r["previous_verdict"], r["batch_id"]) for r in rows] == \
        [(1, "false", "rts", "c0"), (4, "unsure", "rts", "c0")]
    assert all(r["override"] and not r["injected"] for r in rows)
    assert census.verdict(1) == "false"
    # A retry after a failure between the two writes keeps the first file.
    census.write_overrides("ann", "b00000", {1: "unsure"})
    assert bucket.blob(key).download_as_text().count("\n") == 1


def test_a_campaign_without_a_census_writes_no_override():
    bucket = _FakeBucket()
    s = ReviewStore(bucket, _manifest(), "campaign/review", "campaign/crops",
                    verdicts=("asis", "adjust", "drop", "unsure", "false"))
    assert s.census_overrides() == ()
    s.submit("ann", "b00000", {i: "false" for i in (1, 2, 3, 4)})
    assert not [b for b in bucket.list_blobs(prefix="census/")]


def test_an_override_for_an_id_the_census_lacks_is_refused():
    census = _census(_FakeBucket())
    with pytest.raises(ValueError, match="not in the census"):
        census.write_overrides("ann", "b00000", {99: "false"})
    with pytest.raises(ValueError, match="not a census override"):
        census.write_overrides("ann", "b00000", {1: "rts"})


# --- the tile review: one item is one training tile (data/mining.md §8) -----
RING = [0.4, 0.4, 0.6, 0.4, 0.6, 0.6]


def _tile_store(census: bool = True):
    """Batch b00000 holds tiles 1–4; each tile i holds polygon 10+i inside, and 20+i cut by its edge."""
    from review.store import CensusStatus

    bucket = _FakeBucket()
    bucket.blob("campaign/tiles/outlines/b00000.json").upload_from_string(json.dumps(
        {str(i): {"tile_id": f"tile{i}", "win": [0.1, 0.1, 0.9, 0.9], "nodata": False,
                  "polys": [[10 + i, 1, RING], [20 + i, 0, RING]]} for i in range(1, 5)}))
    status = None
    if census:
        status = CensusStatus(bucket, "census/review", pd.DataFrame(
            {"rts_id": range(11, 25), "batch_id": "c0", "injected": False}))
    return ReviewStore(bucket, _manifest(), "campaign/tiles", "campaign/tile_crops",
                       ("select", "rework", "drop"), status, unit="tile"), bucket


def test_a_tile_item_points_at_its_one_image():
    store, _ = _tile_store()
    first = store.batch_items("b00000")[0]
    assert first["tile_key"] == "campaign/tile_crops/1_tile.jpg" and "tight_key" not in first


def test_a_tile_record_keeps_its_tile_id_and_the_polygons_shown_as_rts():
    store, bucket = _tile_store()
    store.claim_next("ann")
    assert store.submit("ann", "b00000", {1: "select", 2: "rework", 3: "drop", 4: "select"},
                        changes={13: "false"}, polygons={1: [11], 2: [12], 4: [14]})
    recs = {r["rts_id"]: r for r in map(json.loads, bucket.blob(
        "campaign/tiles/verdicts/b00000.jsonl").download_as_text().splitlines())}
    assert (recs[1]["verdict"], recs[1]["tile_id"], recs[1]["polygons"]) == ("select", "tile1", [11])
    assert recs[3]["polygons"] == []
    # The change is a census override, in a file of its own campaign: the re-visit app's
    # batches are numbered from b00000 too.
    over = [json.loads(ln) for ln in bucket.blob(
        "census/review/verdicts/override_tile_b00000.jsonl").download_as_text().splitlines()]
    assert [(o["rts_id"], o["verdict"], o["override"], o["source"]) for o in over] == \
        [(13, "false", True, "tile-review/b00000")]


@pytest.mark.parametrize("kw, needle", [
    (dict(polygons={1: [], 4: [14]}), "select needs"),                    # nothing would be 1
    (dict(polygons={1: [21], 4: [14]}), "not its unchanged RTS"),         # cut by the tile edge
    (dict(polygons={1: [12], 4: [14]}), "not its unchanged RTS"),         # another tile's polygon
    (dict(polygons={1: [11], 4: [14]}, changes={11: "false"}), "not its unchanged RTS"),
    (dict(polygons={1: [11], 4: [14]}, changes={99: "false"}), "not in batch"),
    (dict(polygons={1: [11], 4: [14]}, changes={12: "asis"}), "not a census change"),
])
def test_a_tile_submit_with_inconsistent_polygons_is_refused(kw, needle):
    store, bucket = _tile_store()
    store.claim_next("ann")
    with pytest.raises(ValueError, match=needle):
        store.submit("ann", "b00000", {1: "select", 2: "rework", 3: "drop", 4: "select"}, **kw)
    assert "b00000" not in store.done_ids()
    assert not any("override" in b.name for b in bucket.list_blobs(prefix="census/"))


def test_a_tile_campaign_without_a_census_refuses_a_polygon_change():
    store, _ = _tile_store(census=False)
    store.claim_next("ann")
    with pytest.raises(ValueError, match="no census"):
        store.submit("ann", "b00000", {1: "drop", 2: "drop", 3: "drop", 4: "drop"},
                     changes={11: "false"})


def test_an_unknown_unit_is_refused():
    with pytest.raises(ValueError, match="unit"):
        ReviewStore(_FakeBucket(), _manifest(), "p", "c", unit="quad")
