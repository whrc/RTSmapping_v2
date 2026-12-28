"""Endpoint tests for review.app — the campaign's HTTP contract.

Network-free: the FakeBucket from `tests/test_claim.py` stands in for GCS, with
IAP JWT verification stubbed. What matters here is the contract the browser
depends on — a claim hands back items with URLs, a reload can re-open a held
batch, a submitted batch 409s on re-open, bad input is a 400 rather than a 500 —
plus the identity rules (behind IAP the authenticated identity wins and the
client cannot override it) and the crop proxy, which must serve crops and refuse
to serve anything else in the bucket.

Spec: `post-inference/review_campaign.md` §6, §10.
"""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient
from google.api_core.exceptions import NotFound

from tests.test_claim import _FakeBlob, _FakeBucket
from tests.test_review_store import _manifest


class _BytesBlob(_FakeBlob):
    """Adds the byte read the crop proxy uses (FakeBlob only does text)."""

    def download_as_bytes(self) -> bytes:
        if self.name not in self._store:
            raise NotFound(self.name)
        return self._store[self.name][1]


class _CropBucket(_FakeBucket):
    def blob(self, name: str) -> _BytesBlob:
        return _BytesBlob(self._store, name)


VALID_ASSERTION = "valid-iap-jwt"
IAP_EMAIL = "ada@woodwellclimate.org"


@pytest.fixture
def client(tmp_path, monkeypatch, request):
    manifest = tmp_path / "manifest.parquet"
    _manifest().to_parquet(manifest, index=False)
    # A test may pass a campaign vocabulary through indirect parametrisation.
    if getattr(request, "param", None):
        monkeypatch.setenv("REVIEW_VERDICTS", request.param)
    else:
        monkeypatch.delenv("REVIEW_VERDICTS", raising=False)
    monkeypatch.setenv("REVIEW_BUCKET", "fake")
    monkeypatch.setenv("REVIEW_PREFIX", "campaign/review")
    monkeypatch.setenv("REVIEW_CROP_PREFIX", "campaign/crops")
    monkeypatch.setenv("REVIEW_MANIFEST", str(manifest))

    import review.app as app_mod
    monkeypatch.setattr(app_mod, "_connect", lambda: _CropBucket())
    # Stand in for Google's key-server check: one token verifies, others don't.
    monkeypatch.setattr(app_mod, "_verify_iap_assertion",
                        lambda a: IAP_EMAIL if a == VALID_ASSERTION else None)
    with TestClient(app_mod.app) as c:
        yield c


def _iap(assertion: str = VALID_ASSERTION) -> dict:
    return {"x-goog-iap-jwt-assertion": assertion}


def test_claim_returns_items_with_crop_urls(client):
    from review.app import CROP_VERSION

    r = client.get("/api/next", params={"reviewer": "ann"})
    body = r.json()
    assert body["batch_id"] == "b00000"
    assert len(body["items"]) == 4
    first = body["items"][0]
    assert first["tight_url"] == f"/crop/campaign/crops/1_t.jpg?v={CROP_VERSION}"
    assert first["wide_url"] == f"/crop/campaign/crops/1_w.jpg?v={CROP_VERSION}"
    assert "tight_key" not in first  # the raw key field is replaced, not added
    # The UI prints these under the crops for looking the site up elsewhere.
    assert (first["lat"], first["lon"]) == (70.0, -120.0)


def test_crop_urls_carry_the_archive_version(client):
    """Crops are cached for a day under a stable key, so a re-rendered archive
    only reaches reviewers if the URL changes with it."""
    from review.app import CROP_VERSION

    items = client.get("/api/next", params={"reviewer": "ann"}).json()["items"]
    for it in items:
        for k in ("tight_url", "wide_url", "tight_plain_url", "wide_plain_url"):
            assert it[k].endswith(f"?v={CROP_VERSION}"), k


def test_crop_is_served_with_the_version_query_string(client):
    """The token rides in the query string; the proxy keys off the path, so it
    must neither 404 nor change what is returned."""
    import review.app as app_mod
    from review.app import CROP_VERSION
    app_mod._bucket.blob("campaign/crops/1_t.jpg").upload_from_string(b"\xff\xd8jpeg")

    r = client.get(f"/crop/campaign/crops/1_t.jpg?v={CROP_VERSION}")
    assert r.status_code == 200
    assert r.content == b"\xff\xd8jpeg"


def test_crop_streams_the_jpeg(client):
    import review.app as app_mod
    app_mod._bucket.blob("campaign/crops/1_t.jpg").upload_from_string(b"\xff\xd8jpeg")

    r = client.get("/crop/campaign/crops/1_t.jpg")
    assert r.status_code == 200
    assert r.content == b"\xff\xd8jpeg"
    assert r.headers["content-type"] == "image/jpeg"
    assert "max-age" in r.headers["cache-control"]


def test_crop_refuses_objects_outside_the_crop_prefix(client):
    """The proxy must not become a reader for the rest of the bucket."""
    import review.app as app_mod
    app_mod._bucket.blob("campaign/review/verdicts/ann.jsonl").upload_from_string(
        b"secret")

    for key in ("campaign/review/verdicts/ann.jsonl",
                "campaign/crops/../review/verdicts/ann.jsonl"):
        r = client.get(f"/crop/{key}")
        assert r.status_code == 404, key
        assert b"secret" not in r.content


def test_crop_of_a_missing_object_is_404_not_500(client):
    """20 polygons have no imagery, so absent crops are expected, not a fault."""
    assert client.get("/crop/campaign/crops/99999_t.jpg").status_code == 404


def test_two_reviewers_get_different_batches(client):
    a = client.get("/api/next", params={"reviewer": "ann"}).json()
    b = client.get("/api/next", params={"reviewer": "bob"}).json()
    assert a["batch_id"] != b["batch_id"]


def test_exhausted_campaign_reports_null_batch(client):
    for who in ("ann", "bob", "cat"):
        client.get("/api/next", params={"reviewer": who})
    assert client.get("/api/next", params={"reviewer": "dan"}).json() == \
        {"batch_id": None, "items": []}


def test_reopen_serves_a_held_batch_again(client):
    """The browser-reload path: same items, freshly signed URLs."""
    claimed = client.get("/api/next", params={"reviewer": "ann"}).json()
    again = client.get(f"/api/batch/{claimed['batch_id']}").json()
    assert [i["rts_id"] for i in again["items"]] == \
        [i["rts_id"] for i in claimed["items"]]


def test_reopen_of_a_submitted_batch_is_a_conflict(client):
    claimed = client.get("/api/next", params={"reviewer": "ann"}).json()
    ids = [i["rts_id"] for i in claimed["items"]]
    client.post("/api/batch", json={"reviewer": "ann",
                                    "batch_id": claimed["batch_id"],
                                    "verdicts": {str(i): "rts" for i in ids}})
    assert client.get(f"/api/batch/{claimed['batch_id']}").status_code == 409


def test_reopen_of_an_unknown_batch_is_404(client):
    assert client.get("/api/batch/b99999").status_code == 404


def test_submit_persists_and_is_idempotent(client):
    claimed = client.get("/api/next", params={"reviewer": "ann"}).json()
    payload = {"reviewer": "ann", "batch_id": claimed["batch_id"],
               "verdicts": {str(i["rts_id"]): "rts" for i in claimed["items"]}}
    assert client.post("/api/batch", json=payload).json() == {"written": True}
    assert client.post("/api/batch", json=payload).json() == {"written": False}


def test_bad_verdict_is_a_400_not_a_500(client):
    claimed = client.get("/api/next", params={"reviewer": "ann"}).json()
    verdicts = {str(i["rts_id"]): "rts" for i in claimed["items"]}
    verdicts[str(claimed["items"][0]["rts_id"])] = "maybe"
    r = client.post("/api/batch", json={
        "reviewer": "ann", "batch_id": claimed["batch_id"],
        "verdicts": verdicts})
    assert r.status_code == 400
    assert "invalid verdicts" in r.json()["detail"]


def test_incomplete_batch_is_a_400(client):
    """The UI blocks submit until every item is rated; the API must too."""
    claimed = client.get("/api/next", params={"reviewer": "ann"}).json()
    r = client.post("/api/batch", json={
        "reviewer": "ann", "batch_id": claimed["batch_id"],
        "verdicts": {str(claimed["items"][0]["rts_id"]): "rts"}})
    assert r.status_code == 400
    assert "incomplete" in r.json()["detail"]


def test_progress_tracks_submissions(client):
    assert client.get("/api/progress").json()["items_done"] == 0
    claimed = client.get("/api/next", params={"reviewer": "ann"}).json()
    client.post("/api/batch", json={
        "reviewer": "ann", "batch_id": claimed["batch_id"],
        "verdicts": {str(i["rts_id"]): "rts" for i in claimed["items"]}})
    p = client.get("/api/progress").json()
    assert p["items_done"] == 4
    assert p["headline_max_prob"] == pytest.approx(1.0)


def test_config_reports_the_census_vocabulary_by_default(client):
    assert client.get("/api/config").json() == {
        "name": "RTS review campaign", "verdicts": ["rts", "false", "unsure"],
        "census_overrides": [],
        "verdict_row": ["rts", "false", "unsure"], "label_row": []}


@pytest.mark.parametrize("client", ["asis,adjust,drop"], indirect=True)
def test_a_campaign_vocabulary_comes_from_the_environment(client):
    """A second campaign on the same VM (data/mining.md §8) runs with its own buttons."""
    assert client.get("/api/config").json()["verdicts"] == ["asis", "adjust", "drop"]
    claimed = client.get("/api/next", params={"reviewer": "ann"}).json()
    ids = [str(i["rts_id"]) for i in claimed["items"]]
    bad = client.post("/api/batch", json={"reviewer": "ann", "batch_id": claimed["batch_id"],
                                          "verdicts": {i: "rts" for i in ids}})
    assert bad.status_code == 400
    ok = client.post("/api/batch", json={"reviewer": "ann", "batch_id": claimed["batch_id"],
                                         "verdicts": {i: "adjust" for i in ids}})
    assert ok.json() == {"written": True}


def test_index_serves_the_rater(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "RTS review campaign" in r.text
    assert 'id="coord"' in r.text  # printed centroid under the crops
    assert 'id="copy"' in r.text   # and its copy button
    assert 'id="idtxt"' in r.text  # the polygon id beside the coordinates
    assert "/api/config" in r.text  # buttons come from the campaign's vocabulary
    assert 'id="legend"' in r.text  # colour key of the re-visit outlines
    assert 'id="verdict_row"' in r.text  # keys 1 2 3
    assert 'id="label_row"' in r.text    # keys Q W E (re-visit app only)


# --- the positive re-visit app (data/mining.md §8) ------------------------
REVISIT_VOCAB = "asis,adjust,drop,unsure,false"


@pytest.fixture
def revisit(tmp_path, monkeypatch):
    """The re-visit app over the 3-batch manifest, writing back to a census.

    The census covers ids 1–12 in batches c0/c1 and has rated 1–6 `rts` so far.
    Batch b00000 (ids 1–4) has an outline file; the others do not.
    """
    import json

    import pandas as pd

    bucket = _CropBucket()
    manifest = tmp_path / "manifest.parquet"
    _manifest().to_parquet(manifest, index=False)
    census = tmp_path / "census.parquet"
    pd.DataFrame({"rts_id": range(1, 13), "batch_id": ["c0"] * 6 + ["c1"] * 6,
                  "injected": False}).to_parquet(census, index=False)
    bucket.blob("census/review/verdicts/c0.jsonl").upload_from_string("\n".join(
        json.dumps({"rts_id": i, "verdict": "rts", "reviewer": "cy", "batch_id": "c0",
                    "injected": False, "reviewed_at": 1.0}) for i in range(1, 7)))
    ring = [0.4, 0.4, 0.6, 0.4, 0.6, 0.6, 0.4, 0.4]
    bucket.blob("campaign/review/outlines/b00000.json").upload_from_string(json.dumps(
        {str(i): {"t": [[i, ring], [i + 1, ring], [9, ring]], "w": [[i, ring]]}
         for i in range(1, 5)}))

    monkeypatch.setenv("REVIEW_VERDICTS", REVISIT_VOCAB)
    monkeypatch.setenv("REVIEW_NAME", "Positive re-visit app")
    monkeypatch.setenv("CENSUS_PREFIX", "census/review")
    monkeypatch.setenv("CENSUS_MANIFEST", str(census))
    monkeypatch.setenv("REVIEW_BUCKET", "fake")
    monkeypatch.setenv("REVIEW_PREFIX", "campaign/review")
    monkeypatch.setenv("REVIEW_CROP_PREFIX", "campaign/crops")
    monkeypatch.setenv("REVIEW_MANIFEST", str(manifest))

    import review.app as app_mod
    monkeypatch.setattr(app_mod, "_connect", lambda: bucket)
    with TestClient(app_mod.app) as c:
        yield c, bucket


def test_revisit_config_names_the_app_and_its_census_overrides(revisit):
    """Keys 1 2 3 keep the verdict app's order whatever the order of REVIEW_VERDICTS."""
    client, _ = revisit
    assert client.get("/api/config").json() == {
        "name": "Positive re-visit app", "verdicts": REVISIT_VOCAB.split(","),
        "census_overrides": ["unsure", "false"],
        "verdict_row": ["rts", "false", "unsure"],
        "label_row": ["asis", "adjust", "drop"]}


def test_revisit_items_carry_outlines_coloured_by_the_census_now(revisit):
    client, _ = revisit
    items = client.get("/api/next", params={"reviewer": "ann"}).json()["items"]
    first = next(i for i in items if i["rts_id"] == 1)
    assert first["census_verdict"] == "rts"
    assert [(o["id"], o["status"]) for o in first["outlines"]["t"]] == \
        [(1, "target"), (2, "rts"), (9, "unreviewed")]
    assert first["outlines"]["t"][0]["pts"] == [0.4, 0.4, 0.6, 0.4, 0.6, 0.6, 0.4, 0.4]


def test_a_batch_without_an_outline_file_has_no_outlines(revisit):
    client, _ = revisit
    client.get("/api/next", params={"reviewer": "ann"})
    items = client.get("/api/next", params={"reviewer": "bob"}).json()["items"]
    assert items and all("outlines" not in i for i in items)
    assert {i["rts_id"]: i["census_verdict"] for i in items} == \
        {5: "rts", 6: "rts", 7: None, 8: None}


def test_revisit_unsure_and_no_overwrite_the_census_on_submit(revisit):
    """The census readers keep the latest coverage verdict, so the override wins."""
    import json

    from scripts.merge_review_verdicts import merge_verdicts

    client, bucket = revisit
    claimed = client.get("/api/next", params={"reviewer": "ann"}).json()
    verdicts = {"1": "false", "2": "unsure", "3": "asis", "4": "drop"}
    r = client.post("/api/batch", json={"reviewer": "ann", "batch_id": claimed["batch_id"],
                                        "verdicts": verdicts})
    assert r.json() == {"written": True}

    lines = [json.loads(ln) for ln in bucket.blob(
        "census/review/verdicts/override_revisit_b00000.jsonl").download_as_text().splitlines()]
    assert [(d["rts_id"], d["verdict"], d["batch_id"], d["previous_verdict"], d["override"])
            for d in lines] == [(1, "false", "c0", "rts", True), (2, "unsure", "c0", "rts", True)]

    raw = _census_records(bucket)
    merged = merge_verdicts(raw, raw[["rts_id"]]).set_index("rts_id")["qc_verdict"]
    assert merged[1] == "false" and merged[2] == "unsure" and merged[3] == "rts"

    # The re-visit batch's own record keeps all four verdicts.
    import review.app as app_mod
    own = app_mod._store.read_verdicts().set_index("rts_id")["verdict"].to_dict()
    assert own == {1: "false", 2: "unsure", 3: "asis", 4: "drop"}


def _census_records(bucket):
    """Every record of the census verdict files in the fake bucket, as `read_verdicts` returns them."""
    import json

    import pandas as pd

    rows = [json.loads(ln) for b in bucket.list_blobs(prefix="census/review/verdicts/")
            for ln in b.download_as_text().splitlines() if ln.strip()]
    return pd.DataFrame(rows)


# --- reviewer identity ----------------------------------------------------
def test_iap_identity_is_used_when_present(client):
    r = client.get("/api/me", headers=_iap())
    assert r.json() == {"reviewer": IAP_EMAIL, "authenticated": True}


def test_client_cannot_override_the_iap_identity(client):
    """Attribution feeds the kappa and the audit trail — it must not be typeable."""
    r = client.get("/api/me", params={"reviewer": "someone-else"},
                   headers=_iap())
    assert r.json()["reviewer"] == IAP_EMAIL


def test_claim_is_recorded_under_the_iap_identity(client):
    claimed = client.get("/api/next", params={"reviewer": "impostor"},
                         headers=_iap()).json()
    ids = [i["rts_id"] for i in claimed["items"]]
    client.post("/api/batch", headers=_iap(),
                json={"batch_id": claimed["batch_id"], "reviewer": "impostor",
                      "verdicts": {str(i): "rts" for i in ids}})
    import review.app as app_mod
    verdicts = app_mod._store.read_verdicts()
    assert set(verdicts["reviewer"]) == {IAP_EMAIL}


def test_an_unverifiable_assertion_is_rejected(client):
    """A forged assertion must 401, not fall through to the typed name."""
    r = client.get("/api/next", params={"reviewer": "ann"},
                   headers=_iap("forged"))
    assert r.status_code == 401


def test_supplied_name_is_used_when_there_is_no_iap(client):
    """Local runs and the offline pack have no assertion and must still work."""
    assert client.get("/api/me", params={"reviewer": "ann"}).json() == \
        {"reviewer": "ann", "authenticated": False}
    assert client.get("/api/next", params={"reviewer": "ann"}).json()["batch_id"]


def test_no_identity_at_all_is_a_403(client):
    assert client.get("/api/next").status_code == 403


def test_me_reports_no_identity_rather_than_failing(client):
    """The UI calls /api/me before it has a name; it needs an answer, not a 403."""
    assert client.get("/api/me").json() == {"reviewer": None,
                                            "authenticated": False}


def test_connect_bills_the_configured_project(monkeypatch):
    """A Requester Pays bucket 400s every call that lacks a billing project."""
    import google.auth
    from google.cloud import storage

    import review.app as app_mod

    seen = {}

    class _Client:
        def __init__(self, credentials=None, project=None):
            pass

        def bucket(self, name, user_project=None):
            seen["args"] = (name, user_project)

    monkeypatch.delenv("GCP_SA_KEY", raising=False)
    monkeypatch.setenv("REVIEW_BUCKET", "b")
    monkeypatch.setattr(google.auth, "default", lambda: (None, "p"))
    monkeypatch.setattr(storage, "Client", _Client)

    monkeypatch.setenv("REVIEW_BILLING_PROJECT", "billing-proj")
    app_mod._connect()
    assert seen["args"] == ("b", "billing-proj")

    monkeypatch.delenv("REVIEW_BILLING_PROJECT")
    app_mod._connect()
    assert seen["args"] == ("b", None)


# --- the tile review app (data/mining.md §8) --------------------------------
@pytest.fixture
def tile_app(tmp_path, monkeypatch):
    """The tile review over the 3-batch manifest. Batch b00000 = tiles 1–4; tile i holds
    polygon 10+i wholly inside and polygon 20+i cut by its edge. The census says 11–13 rts."""
    import json

    import pandas as pd

    bucket = _CropBucket()
    manifest = tmp_path / "manifest.parquet"
    _manifest().to_parquet(manifest, index=False)
    census = tmp_path / "census.parquet"
    pd.DataFrame({"rts_id": range(11, 25), "batch_id": "c0", "injected": False}
                 ).to_parquet(census, index=False)
    bucket.blob("census/review/verdicts/c0.jsonl").upload_from_string("\n".join(
        json.dumps({"rts_id": i, "verdict": "rts", "reviewer": "cy", "batch_id": "c0",
                    "injected": False, "reviewed_at": 1.0}) for i in (11, 12, 13)))
    ring = [0.4, 0.4, 0.6, 0.4, 0.6, 0.6]
    bucket.blob("campaign/tiles/outlines/b00000.json").upload_from_string(json.dumps(
        {str(i): {"tile_id": f"tile{i}", "win": [0.1, 0.1, 0.9, 0.9], "nodata": i == 4,
                  "polys": [[10 + i, 1, ring], [20 + i, 0, ring]]} for i in range(1, 5)}))
    bucket.blob("campaign/tile_crops/1_tile.jpg").upload_from_string(b"jpeg-bytes")

    for key, value in {"REVIEW_VERDICTS": "select,rework,drop", "REVIEW_UNIT": "tile",
                       "REVIEW_NAME": "Tile review app", "CENSUS_PREFIX": "census/review",
                       "CENSUS_MANIFEST": str(census), "REVIEW_BUCKET": "fake",
                       "REVIEW_PREFIX": "campaign/tiles", "REVIEW_CROP_PREFIX": "campaign/tile_crops",
                       "REVIEW_MANIFEST": str(manifest)}.items():
        monkeypatch.setenv(key, value)

    import review.app as app_mod
    monkeypatch.setattr(app_mod, "_connect", lambda: bucket)
    with TestClient(app_mod.app) as c:
        yield c, bucket


def test_the_tile_app_serves_its_own_page_and_its_verdicts(tile_app):
    client, _ = tile_app
    page = client.get("/").text
    assert 'id="tile_row"' in page and "select" in page
    assert client.get("/api/config").json()["verdicts"] == ["select", "rework", "drop"]


def test_a_tile_item_carries_its_image_and_its_polygons_with_the_census_verdict_now(tile_app):
    from review.app import CROP_VERSION

    client, _ = tile_app
    items = {i["rts_id"]: i for i in client.get("/api/next", params={"reviewer": "ann"}).json()["items"]}
    first = items[1]
    assert first["tile_url"] == f"/crop/campaign/tile_crops/1_tile.jpg?v={CROP_VERSION}"
    assert first["tile_id"] == "tile1" and first["win"] == [0.1, 0.1, 0.9, 0.9]
    assert [(p["id"], p["inside"], p["status"]) for p in first["polys"]] == \
        [(11, True, "rts"), (21, False, "unreviewed")]
    assert items[4]["nodata"] is True and items[1]["nodata"] is False
    assert client.get(first["tile_url"]).content == b"jpeg-bytes"


def test_a_tile_batch_submits_verdicts_polygon_changes_and_what_was_approved(tile_app):
    import json

    client, bucket = tile_app
    batch = client.get("/api/next", params={"reviewer": "ann"}).json()["batch_id"]
    body = {"reviewer": "ann", "batch_id": batch,
            "verdicts": {"1": "select", "2": "drop", "3": "rework", "4": "drop"},
            "changes": {"12": "false"}, "polygons": {"1": [11], "2": [], "3": [13], "4": []}}
    assert client.post("/api/batch", json=body).json() == {"written": True}
    recs = {r["rts_id"]: r for r in map(json.loads, bucket.blob(
        "campaign/tiles/verdicts/b00000.jsonl").download_as_text().splitlines())}
    assert recs[1]["polygons"] == [11] and recs[1]["tile_id"] == "tile1"
    over = json.loads(bucket.blob(
        "census/review/verdicts/override_tile_b00000.jsonl").download_as_text())
    assert (over["rts_id"], over["verdict"], over["previous_verdict"]) == (12, "false", "rts")
    # The next reviewer of a tile that holds polygon 12 sees the census as it is now.
    assert client.get("/api/batch/b00000").status_code == 409


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node to run the page's script")
@pytest.mark.parametrize("pressed, changes, verdict", [
    (None, {}, None),                                   # skipped: still open
    (None, {"11": "false"}, None),                      # one RTS is left
    (None, {"11": "false", "12": "false"}, "drop"),     # emptied: nobody has to press drop
    (None, {"11": "false", "12": "unsure"}, "drop"),
    ("select", {"11": "false", "12": "false"}, "drop"),
    ("select", {"11": "false"}, "select"),              # and back, once a polygon is yes again
    ("rework", {"11": "false", "12": "false"}, "rework"),
    ("drop", {}, "drop"),
])
def test_the_tile_page_drops_a_tile_with_no_rts_left(pressed, changes, verdict):
    """Runs the page's own script in node. Tile 2 holds no RTS polygon and is never judged."""
    import review.app as app_mod

    page = (app_mod.STATIC / "tile.html").read_text(encoding="utf-8")
    script = page.split("<script>")[1].split("</script>")[0]
    polys = [{"id": i, "inside": i != 13, "status": "rts", "pts": []} for i in (11, 12, 13)]
    state = {"items": [{"rts_id": 1, "polys": polys}, {"rts_id": 2, "polys": []}],
             "verdicts": {"1": pressed} if pressed else {}, "changes": changes}
    program = (
        "var document = {addEventListener() {}}, setInterval = () => 0,"
        " fetch = () => new Promise(() => {});\n" + script +
        f"\n({{items, verdicts, changes}} = {json.dumps(state)});"
        "console.log(JSON.stringify([items.map(f => verdictOf(f) || null), nextOpen(1)]));")
    out = subprocess.run(["node", "-"], input=program, capture_output=True, text=True,
                         encoding="utf-8", timeout=30, check=True).stdout
    assert json.loads(out) == [[verdict, None], 1 if verdict else 0]


def test_a_tile_select_that_approves_nothing_is_a_400(tile_app):
    client, _ = tile_app
    batch = client.get("/api/next", params={"reviewer": "ann"}).json()["batch_id"]
    body = {"reviewer": "ann", "batch_id": batch, "polygons": {},
            "verdicts": {"1": "select", "2": "drop", "3": "drop", "4": "drop"}}
    r = client.post("/api/batch", json=body)
    assert r.status_code == 400 and "select needs" in r.json()["detail"]
