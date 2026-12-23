"""The review campaign web app — a thin shell over `review.store.ReviewStore`.

Serves the rating UI, four JSON endpoints, and the crop images. Crops are
**streamed from GCS through this app** rather than handed out as signed URLs.
Two reasons, in order of weight:

* Signing needs either a service-account key or ``iam.serviceAccounts.signBlob``
  on the runtime identity. Granting the latter is an IAM policy write on the
  service account, which this project's operators do not hold (see
  `review_campaign.md` §10.3), and a key is a secret to store, rotate and leak.
  Proxying needs neither: plain ``storage.objectViewer`` on the one bucket,
  which is already granted.
* A signed URL is a bearer token — anyone it reaches can fetch the pixels for
  six hours. Proxied crops stay behind the front door, so this
  licence-restricted PlanetScope derivative is gated by the same auth as
  everything else.

Nothing is cached on disk; bytes go straight from the GCS response to the
browser.

Configuration is entirely environment (Cloud Run env vars / Space secrets):

    REVIEW_BUCKET       GCS bucket holding the campaign, e.g. rts-arctic-usw1
    REVIEW_PREFIX       campaign state prefix, e.g. inference/2025q3_south/review
    REVIEW_CROP_PREFIX  crop archive prefix, e.g. .../internal/review_crops
    REVIEW_MANIFEST     gs:// URI of manifest.parquet
    REVIEW_VERDICTS     optional; the campaign's verdict vocabulary, comma-separated
                        and in button order (default rts,false,unsure — the census)
    REVIEW_NAME         optional; the name the page shows (default "RTS review
                        campaign"). The census runs as "Verdict app", the mining
                        categorisation as "Positive re-visit app".
    REVIEW_UNIT         optional; `polygon` (default) or `tile`. A tile campaign
                        judges whole training tiles (data/mining.md §8): the
                        page is static/tile.html, REVIEW_CROP_PREFIX holds one
                        `<tile number>_tile.jpg` per tile, and each batch needs
                        its outline file (scripts/build_tile_review.py).
    CENSUS_PREFIX       optional; the census state prefix this campaign writes
                        back to. With CENSUS_MANIFEST, a submitted unsure / false
                        becomes a census override, and the outlines are coloured
                        by census verdict (data/mining.md §8).
    CENSUS_MANIFEST     gs:// URI of the census manifest.parquet
    IAP_AUDIENCE        optional; the IAP JWT audience to require
    REVIEW_BILLING_PROJECT  required while the bucket is Requester Pays (enabled
                        2026-10-28): the project billed for every read/write.
                        The runtime identity needs
                        roles/serviceusage.serviceUsageConsumer on it.
    GCP_SA_KEY          optional; only for a host that cannot attach a service
                        account. On Cloud Run leave it unset.

Run locally:
    uvicorn review.app:app --port 7860

Spec: `post-inference/review_campaign.md` §6, §10.
"""

from __future__ import annotations

import io
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from review.store import STALE_AFTER_S, VERDICTS, CensusStatus, ReviewStore

logger = logging.getLogger(__name__)

# Crops are cached hard — a reviewer stepping back through a batch re-displays
# with no fetch at all. They are immutable only *within* a version of the
# archive, so re-rendering it means bumping CROP_VERSION: without that, a
# reviewer keeps the old pixels for up to max-age. The token rides in the query
# string, which the proxy's prefix check below never sees.
CROP_CACHE_CONTROL = "private, max-age=86400"
CROP_VERSION = 3  # 3: 2026-09 re-chip — dark ground no longer striped as NO IMAGERY
#                 2: 2026-09 re-render — full context + neighbour outlines
STATIC = Path(__file__).parent / "static"
DEFAULT_NAME = "RTS review campaign"

_store: ReviewStore | None = None
_bucket = None


def _connect():
    """Open the campaign bucket.

    Two credential paths, because the app runs in two places:

    * **Cloud Run** — the attached service account, which needs only
      ``storage.objectViewer`` + ``objectCreator`` on the campaign bucket. No
      key exists anywhere.
    * **A key in ``GCP_SA_KEY``** — the fallback for a host that cannot attach
      an identity (an HF Space, say).
    """
    from google.cloud import storage
    from google.oauth2 import service_account

    key = os.environ.get("GCP_SA_KEY")
    if key:
        creds = service_account.Credentials.from_service_account_info(
            json.loads(key))
        client = storage.Client(credentials=creds, project=creds.project_id)
    else:
        import google.auth

        creds, project = google.auth.default()
        client = storage.Client(credentials=creds, project=project)
    return client.bucket(os.environ["REVIEW_BUCKET"],
                         user_project=os.environ.get("REVIEW_BILLING_PROJECT"))


def _read_manifest(uri: str) -> pd.DataFrame:
    """Load the manifest, reading gs:// through the bucket we already opened.

    Going through the storage client rather than pandas/gcsfs keeps the app on
    the one credential it already holds, instead of also needing gcsfs and a
    second credential path.
    """
    if not uri.startswith("gs://"):
        return pd.read_parquet(uri)
    _, _, path = uri[5:].partition("/")
    return pd.read_parquet(io.BytesIO(_bucket.blob(path).download_as_bytes()))


def _check_claim_permissions(store: ReviewStore) -> bool:
    """Log whether the runtime identity can actually maintain a claim.

    A claim is created, refreshed (overwrite) and released (delete). GCS's
    ``objectCreator`` grants only the first, and the other two then fail on a
    live campaign with nothing in the UI to show for it — heartbeats stop
    recording activity and the stale-claim TTL never fires, so an abandoned
    batch is stranded forever. That is exactly what happened between 2026-08-04
    and 2026-09-23. One probe object at start-up turns a seven-week silence into
    a log line.

    Returns:
        True if create, overwrite and delete all succeeded.
    """
    blob = store.bucket.blob(f"{store.base}/claims/.permcheck")
    try:
        blob.upload_from_string("{}", if_generation_match=0)
    except Exception:  # noqa: BLE001 - a leftover probe is not itself a failure
        pass
    try:
        blob.upload_from_string("{}")            # overwrite → heartbeat
        blob.delete()                            # delete    → stale reclaim
    except Exception as exc:  # noqa: BLE001 - diagnostic only, never fatal
        logger.error("claim maintenance is BROKEN: %s cannot overwrite/delete "
                     "under %s/claims/ (%s). Heartbeats and the %.0f-day stale "
                     "reclaim will silently do nothing until the runtime "
                     "identity is granted storage.objects.delete on that "
                     "prefix.", _sa_hint(), store.base, exc,
                     STALE_AFTER_S / 86400)
        return False
    logger.info("claim maintenance ok: create, overwrite and delete all work")
    return True


def _sa_hint() -> str:
    """Best-effort name of the identity we are running as, for the log line."""
    return os.environ.get("REVIEW_SA", "the runtime service account")


@asynccontextmanager
async def _lifespan(_: FastAPI):
    """Load the manifest and open the bucket once, at process start."""
    global _store, _bucket
    logging.basicConfig(level=logging.INFO)
    _bucket = _connect()
    manifest = _read_manifest(os.environ["REVIEW_MANIFEST"])
    vocabulary = os.environ.get("REVIEW_VERDICTS")
    verdicts = tuple(v.strip() for v in vocabulary.split(",")) if vocabulary else VERDICTS
    unit = os.environ.get("REVIEW_UNIT") or "polygon"
    census = None
    if os.environ.get("CENSUS_PREFIX"):
        census = CensusStatus(_bucket, os.environ["CENSUS_PREFIX"],
                              _read_manifest(os.environ["CENSUS_MANIFEST"]))
        census.refresh()
        if unit == "polygon":
            _check_all_census_rts(manifest, census)
    _store = ReviewStore(_bucket, manifest, os.environ["REVIEW_PREFIX"],
                         os.environ["REVIEW_CROP_PREFIX"], verdicts, census,
                         unit)
    logger.info("campaign loaded: %d %s items in %d batches, verdicts %s",
                len(manifest), unit, len(_store.batch_ids), ",".join(verdicts))
    _check_claim_permissions(_store)
    yield


app = FastAPI(title="RTS review campaign", lifespan=_lifespan)
# A batch's outlines are a few MB of coordinates; they compress well.
app.add_middleware(GZipMiddleware, minimum_size=4096)


def _check_all_census_rts(manifest: pd.DataFrame, census: CensusStatus) -> None:
    """Log any queued polygon that is not census `rts` at start-up.

    The re-visit queue is built from census `rts` only (data/mining.md §6). An
    item can stop being `rts` only by an override, and the page then shows a
    banner for it, so this is a log line, not a failure.
    """
    ids = manifest["rts_id"].astype(int).unique()
    other = [i for i in ids if census.verdict(i) != "rts"]
    if other:
        logger.warning("%d of %d queued polygons are not census rts now "
                       "(first: %s)", len(other), len(ids), other[:5])
    else:
        logger.info("all %d queued polygons are census rts", len(ids))


def _crop_url(key: str) -> str:
    """The app-relative URL the browser fetches one crop from."""
    return f"/crop/{key}?v={CROP_VERSION}"


@app.get("/crop/{key:path}")
def crop(key: str) -> Response:
    """Stream one crop JPEG out of the bucket.

    The path is a full object key, so it is checked against the crop prefix
    before use: this endpoint must never become a way to read the rest of the
    bucket (verdicts, claims, the manifest) through a crafted path.
    """
    from google.api_core.exceptions import NotFound

    prefix = f"{_store.crop_prefix}/"
    if not key.startswith(prefix) or ".." in key:
        raise HTTPException(status_code=404, detail="not a crop")
    try:
        data = _bucket.blob(key).download_as_bytes()
    except NotFound:
        raise HTTPException(status_code=404, detail=f"no crop {key}") from None
    return Response(content=data, media_type="image/jpeg",
                    headers={"Cache-Control": CROP_CACHE_CONTROL})


# --------------------------------------------------------------------------
# Reviewer identity
# --------------------------------------------------------------------------
def _reviewer(request: Request, fallback: str | None = None) -> str:
    """Who is rating: the IAP-authenticated identity, else a supplied name.

    Behind IAP the identity is taken from the signed assertion and the client
    **cannot** override it — verdict attribution feeds the inter-rater kappa and
    the product's audit trail, so it should not be a field anyone can type. The
    plain ``X-Goog-Authenticated-User-Email`` header is documented as being for
    compatibility only, so it is used solely to read the address *after* the
    ``x-goog-iap-jwt-assertion`` JWT verifies.

    Off IAP (local development, the offline pack, a host without it) there is no
    assertion, and the caller-supplied name is used as before.

    Raises:
        HTTPException: 401 if an assertion is present but does not verify, and
            403 if no identity can be established at all.
    """
    assertion = request.headers.get("x-goog-iap-jwt-assertion")
    if assertion:
        email = _verify_iap_assertion(assertion)
        if email:
            return email
        raise HTTPException(status_code=401,
                            detail="IAP assertion failed verification")
    if fallback:
        return fallback
    raise HTTPException(status_code=403, detail="no reviewer identity")


def _verify_iap_assertion(assertion: str) -> str | None:
    """Verify an IAP JWT and return its email, or None if it does not verify."""
    from google.auth.transport import requests as google_requests
    from google.oauth2 import id_token

    audience = os.environ.get("IAP_AUDIENCE")
    try:
        info = id_token.verify_token(
            assertion, google_requests.Request(), audience=audience,
            certs_url="https://www.gstatic.com/iap/verify/public_key")
    except Exception as exc:  # noqa: BLE001 - any failure means "not verified"
        logger.warning("IAP assertion rejected: %s", exc)
        return None
    return info.get("email")


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------
class Submission(BaseModel):
    batch_id: str
    verdicts: dict[int, str]
    reviewer: str | None = None   # ignored when IAP supplies an identity
    # Tile campaigns only (review.store.ReviewStore.submit).
    changes: dict[int, str] = {}
    polygons: dict[int, list[int]] = {}


class Claim(BaseModel):
    batch_id: str
    reviewer: str | None = None   # ignored when IAP supplies an identity


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / ("tile.html" if _store.unit == "tile"
                                  else "rater.html"))


@app.get("/api/config")
def config() -> dict:
    """The campaign's name and verdict vocabulary; the rater builds its buttons from it.

    ``census_overrides`` lists the verdicts that are also written back to the
    census on submit (empty unless the campaign has a census).

    The page draws two rows of buttons. ``verdict_row`` (keys 1 2 3) is the
    verdict app's verdict, always in its order (rts, false, unsure). With a
    census, ``rts`` there is not a stored value: it means "the census verdict
    stands", and the polygon is finished by a choice in ``label_row`` (keys
    Q W E: asis, adjust, drop). Without a census, ``label_row`` is empty.
    """
    overrides = _store.census_overrides()
    if overrides:
        verdict_row = ["rts"] + [v for v in VERDICTS if v in overrides]
        label_row = [v for v in _store.verdicts if v not in overrides]
    else:
        verdict_row, label_row = list(_store.verdicts), []
    return {"name": os.environ.get("REVIEW_NAME") or DEFAULT_NAME,
            "verdicts": list(_store.verdicts),
            "census_overrides": list(overrides),
            "verdict_row": verdict_row, "label_row": label_row}


@app.get("/api/me")
def me(request: Request, reviewer: str | None = None) -> dict:
    """Who the server thinks is rating, and whether that is authenticated.

    Lets the UI skip its name prompt behind IAP and show the real identity.
    """
    authenticated = bool(request.headers.get("x-goog-iap-jwt-assertion"))
    try:
        return {"reviewer": _reviewer(request, reviewer),
                "authenticated": authenticated}
    except HTTPException:
        if authenticated:
            raise
        return {"reviewer": None, "authenticated": False}


def _tile_items(batch_id: str) -> list[dict]:
    """A tile batch's items: the tile image and the polygons in it.

    Each polygon carries ``inside`` (wholly inside the tile; a polygon the tile
    edge cuts is ignore whatever its verdict) and ``status``, its census verdict
    now or ``unreviewed``. The page draws the label from these.
    """
    census = _store.census
    if census is not None:
        census.refresh()
    tiles = _store.batch_outlines(batch_id) or {}
    items = []
    for it in _store.batch_items(batch_id):
        it = dict(it)
        it["tile_url"] = _crop_url(it.pop("tile_key"))
        tile = tiles.get(str(it["rts_id"]))
        if tile:
            it["tile_id"] = tile["tile_id"]
            it["win"] = tile["win"]
            it["nodata"] = bool(tile.get("nodata"))
            it["polys"] = [{
                "id": pid, "inside": bool(inside), "pts": pts,
                "status": (census.verdict(pid) if census else None)
                or "unreviewed",
            } for pid, inside, pts in tile["polys"]]
        items.append(it)
    return items


def _items_with_urls(batch_id: str) -> list[dict]:
    if _store.unit == "tile":
        return _tile_items(batch_id)
    census = _store.census
    outlines = None
    if census is not None:
        census.refresh()
        outlines = _store.batch_outlines(batch_id)
    items = []
    for it in _store.batch_items(batch_id):
        it = dict(it)
        it["tight_url"] = _crop_url(it.pop("tight_key"))
        it["wide_url"] = _crop_url(it.pop("wide_key"))
        it["tight_plain_url"] = _crop_url(it.pop("tight_plain_key"))
        it["wide_plain_url"] = _crop_url(it.pop("wide_plain_key"))
        if census is not None:
            it["census_verdict"] = census.verdict(it["rts_id"])
            if outlines and str(it["rts_id"]) in outlines:
                it["outlines"] = _with_status(it["rts_id"],
                                              outlines[str(it["rts_id"])], census)
        items.append(it)
    return items


def _with_status(rts_id: int, views: dict, census: CensusStatus) -> dict:
    """Tag every outline of one item with what the page colours it by.

    ``target`` for the polygon under review; otherwise its census verdict now
    (``rts`` / ``false`` / ``unsure``), or ``unreviewed``.
    """
    return {view: [{"id": pid, "pts": pts,
                    "status": "target" if pid == rts_id
                    else (census.verdict(pid) or "unreviewed")}
                   for pid, pts in rings]
            for view, rings in views.items()}


@app.get("/api/next")
def next_batch(request: Request, reviewer: str | None = None) -> dict:
    """Claim the next batch in queue order and hand back its items."""
    batch_id = _store.claim_next(_reviewer(request, reviewer))
    if batch_id is None:
        return {"batch_id": None, "items": []}
    return {"batch_id": batch_id, "items": _items_with_urls(batch_id)}


@app.get("/api/batch/{batch_id}")
def reopen_batch(batch_id: str) -> dict:
    """Re-serve a held batch (browser reload / resume)."""
    if not _store.has_batch(batch_id):
        raise HTTPException(status_code=404, detail=f"unknown batch {batch_id}")
    if batch_id in _store.done_ids():
        raise HTTPException(status_code=409,
                            detail=f"batch {batch_id} is already submitted")
    return {"batch_id": batch_id, "items": _items_with_urls(batch_id)}


@app.post("/api/heartbeat")
def heartbeat(request: Request, claim: Claim) -> dict:
    _store.heartbeat(_reviewer(request, claim.reviewer), claim.batch_id)
    return {"ok": True}


@app.post("/api/batch")
def submit(request: Request, sub: Submission) -> dict:
    """Persist a completed batch. Idempotent — a retry is accepted, not doubled."""
    try:
        written = _store.submit(_reviewer(request, sub.reviewer), sub.batch_id,
                                sub.verdicts, sub.changes, sub.polygons)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"written": written}


@app.get("/api/progress")
def progress() -> dict:
    return _store.progress()
