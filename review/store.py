"""Campaign state: the queue, the claims, the verdicts.

A thin layer over `inference.claim.ClaimStore` (reused unchanged — same
`if_generation_match=0` atomicity and heartbeat that ran the pan-Arctic
inference queue, with a far longer claim TTL: see :data:`STALE_AFTER_S`) plus
the manifest and the verdict objects. Holds
**no web dependencies**, so the whole protocol is unit-testable against the
fake bucket in `tests/test_claim.py`.

Spec: `post-inference/review_campaign.md` §5–§6, §9.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Iterable, Optional

import pandas as pd

from inference.claim import ClaimStore

logger = logging.getLogger(__name__)

# The census vocabulary, and the default. A campaign may set its own (the mining
# categorisation campaign rates asis / adjust / drop: data/mining.md §8); the app
# reads it from REVIEW_VERDICTS.
VERDICTS = ("rts", "false", "unsure")

# Census verdicts another campaign may write back to the census. The positive
# re-visit app and the tile review (data/mining.md §8) can demote a census `rts`
# to one of these.
OVERRIDES = ("unsure", "false")

# What a campaign's items are. `polygon`: one candidate polygon, two crops (the
# census and the positive re-visit app). `tile`: one training tile, judged whole
# (data/mining.md §8) — the item id is then the tile's number, and the batch's
# outline file describes the tile and the polygons in it.
UNITS = ("polygon", "tile")

# How long a claimed batch stays claimed, in SECONDS, measured from the last
# heartbeat (`inference.claim.ClaimStore.reclaim_if_stale`).
#
# The inference queue used 30 min because a crashed worker's shard was pure
# loss. A reviewer is not a crashed worker: their part-rated batch sits in the
# browser's localStorage and is still good the next morning, so a short TTL
# would hand those 200 polygons to a second reviewer and have them rated twice.
# One week is long enough to cover a weekend and a holiday, while still letting
# a truly abandoned batch return to the pool on its own instead of needing the
# manual release in `review_campaign.md` §6.1.
#
# Changing this needs a redeploy, not just an edit — the app runs from a
# container image (`scripts/deploy_review_vm.sh`).
STALE_AFTER_S = 7 * 24 * 3600.0  # one week


class ReviewStore:
    """Queue + verdict store for one review campaign.

    Args:
        bucket: a ``google.cloud.storage.Bucket`` (or a test double exposing
            ``blob(name)`` and ``list_blobs(prefix=...)``).
        manifest: the campaign manifest from
            `scripts/build_review_manifest.py`.
        base_prefix: key prefix for campaign state, e.g.
            ``"inference/2025q3_south/review"``.
        crop_prefix: key prefix of the rendered crop archive.
        verdicts: the campaign's verdict vocabulary, in button order.
        census: the census this campaign writes back to, or None. When set,
            a submitted verdict in :data:`OVERRIDES` also becomes a census
            override (:meth:`CensusStatus.write_overrides`).
        unit: what an item is, one of :data:`UNITS`.
    """

    def __init__(self, bucket, manifest: pd.DataFrame, base_prefix: str,
                 crop_prefix: str, verdicts: tuple[str, ...] = VERDICTS,
                 census: Optional["CensusStatus"] = None,
                 unit: str = "polygon") -> None:
        if unit not in UNITS:
            raise ValueError(f"unit must be one of {UNITS}, not {unit!r}")
        self.bucket = bucket
        self.verdicts = tuple(verdicts)
        self.census = census
        self.unit = unit
        self.manifest = manifest
        self.base = base_prefix.strip("/")
        self.crop_prefix = crop_prefix.strip("/")
        self._by_batch = {bid: grp.sort_values("seq")
                          for bid, grp in manifest.groupby("batch_id")}
        # Ascending batch id == descending max_prob (§3).
        self.batch_ids = sorted(self._by_batch)

    # --- claiming ---------------------------------------------------------
    def _claims(self, reviewer: str) -> ClaimStore:
        return ClaimStore(self.bucket, self.base, worker_id=reviewer)

    def done_ids(self) -> set[str]:
        """Batch ids with a ``done`` marker — the source of truth on restart."""
        return self._claims("read-only").done_ids()

    def claim_next(self, reviewer: str) -> Optional[str]:
        """Claim the first unfinished batch in queue order, or None if done."""
        bid = self._claims(reviewer).claim_next(self.batch_ids, STALE_AFTER_S)
        if bid:
            logger.info("reviewer %s claimed %s", reviewer, bid)
        return bid

    def heartbeat(self, reviewer: str, batch_id: str) -> None:
        """Record that this batch is still being worked on.

        This pushes the batch's expiry out by another :data:`STALE_AFTER_S`,
        but at a one-week TTL that hardly matters — an open tab beats every
        60 s, and no rating session runs for a week. Its real value is the
        timestamp: it is the only record of *when* a held batch was last
        touched, which is what you look at before releasing one by hand.
        """
        self._claims(reviewer).heartbeat(batch_id)

    # --- items ------------------------------------------------------------
    def has_batch(self, batch_id: str) -> bool:
        return batch_id in self._by_batch

    def batch_items(self, batch_id: str) -> list[dict]:
        """The batch's items in presentation order, with crop object keys."""
        grp = self._by_batch[batch_id]
        if self.unit == "tile":
            return [{
                "rts_id": int(r.rts_id),
                "lat": float(r.centroid_lat),
                "lon": float(r.centroid_lon),
                "tile_key": f"{self.crop_prefix}/{int(r.rts_id)}_tile.jpg",
            } for r in grp.itertuples()]
        return [{
            "rts_id": int(r.rts_id),
            "max_prob": float(r.max_prob),
            "conf_class": str(r.conf_class),
            "area_m2": float(r.area_m2),
            "lat": float(r.centroid_lat),
            "lon": float(r.centroid_lon),
            "tight_key": f"{self.crop_prefix}/{int(r.rts_id)}_t.jpg",
            "wide_key": f"{self.crop_prefix}/{int(r.rts_id)}_w.jpg",
            # Same imagery without the burned-in outline, for the UI's toggle.
            "tight_plain_key": f"{self.crop_prefix}/{int(r.rts_id)}_t_plain.jpg",
            "wide_plain_key": f"{self.crop_prefix}/{int(r.rts_id)}_w_plain.jpg",
        } for r in grp.itertuples()]

    def batch_outlines(self, batch_id: str) -> Optional[dict]:
        """The batch's outline file (`scripts/build_revisit_outlines.py`), or None.

        ``{rts_id: {"t": [[id, [x0, y0, x1, y1, …]], …], "w": […]}}`` with
        rings in 0–1 crop coordinates, y down. For a tile campaign
        (`scripts/build_tile_review.py`): ``{tile number: {"tile_id", "win",
        "nodata", "polys": [[id, inside, [x0, y0, …]], …]}}``.
        """
        from google.api_core.exceptions import NotFound

        try:
            text = self.bucket.blob(f"{self.base}/outlines/{batch_id}.json"
                                    ).download_as_text()
        except NotFound:
            return None
        return json.loads(text)

    def census_overrides(self) -> tuple[str, ...]:
        """Verdicts of this campaign that are written back to the census."""
        if self.census is None:
            return ()
        return tuple(v for v in self.verdicts if v in OVERRIDES)

    # --- verdicts ---------------------------------------------------------
    def _verdict_key(self, batch_id: str) -> str:
        return f"{self.base}/verdicts/{batch_id}.jsonl"

    def submit(self, reviewer: str, batch_id: str, verdicts: dict[int, str],
               changes: Optional[dict[int, str]] = None,
               polygons: Optional[dict[int, list[int]]] = None) -> bool:
        """Write a completed batch's verdicts and release the claim.

        Idempotent: submitting a batch that is already ``done`` is accepted and
        ignored, so a duplicate click or a retried request cannot corrupt the
        record.

        Args:
            reviewer: who rated them.
            batch_id: the claimed batch.
            verdicts: ``{rts_id: verdict}``; every id must belong to the batch
                and every verdict must be in the campaign's vocabulary.
            changes: tile campaigns only — ``{polygon rts_id: unsure|false}``,
                census verdicts the reviewer changed for polygons in the
                batch's tiles.
            polygons: tile campaigns only — ``{tile number: [rts_id, …]}``, the
                polygons each tile showed as RTS when it was judged. Only these
                may become label 1 (data/mining.md §5).

        Returns:
            True if this call wrote the batch, False if it was already done.

        Raises:
            ValueError: on an unknown batch, an unknown id, or a bad verdict.
        """
        if batch_id not in self._by_batch:
            raise ValueError(f"unknown batch {batch_id}")
        claims = self._claims(reviewer)
        if batch_id in claims.done_ids():
            logger.warning("batch %s already submitted — ignoring", batch_id)
            return False

        valid = set(self._by_batch[batch_id]["rts_id"].astype(int))
        unknown = set(verdicts) - valid
        if unknown:
            raise ValueError(f"ids not in batch {batch_id}: {sorted(unknown)[:5]}")
        # A partial submit would mark the batch done, so its unrated polygons
        # would never be re-served while `progress` counted them as reviewed —
        # coverage loss that nothing downstream could detect.
        incomplete = valid - set(verdicts)
        if incomplete:
            raise ValueError(f"batch {batch_id} is incomplete: "
                             f"{len(incomplete)} of {len(valid)} items unrated")
        bad = {v for v in verdicts.values() if v not in self.verdicts}
        if bad:
            raise ValueError(f"invalid verdicts: {sorted(bad)}")

        extra: dict[int, dict] = {}
        if self.unit == "tile":
            changes = {int(i): v for i, v in (changes or {}).items()}
            extra = self._tile_fields(batch_id, verdicts, changes, polygons or {})
        else:
            changes = {i: v for i, v in verdicts.items()
                       if v in self.census_overrides()}
        # Census first: if this fails, the batch is not done and a retry
        # writes both. A retry after it succeeded finds the file and moves on.
        if changes:
            self.census.write_overrides(
                reviewer, batch_id, changes,
                tag="tile" if self.unit == "tile" else "revisit")

        injected = set(self._by_batch[batch_id]
                       .loc[lambda d: d["injected"], "rts_id"].astype(int))
        now = time.time()
        lines = [json.dumps({
            "rts_id": int(i), "verdict": v, "reviewer": reviewer,
            "batch_id": batch_id, "injected": int(i) in injected,
            "reviewed_at": now, **extra.get(int(i), {}),
        }) for i, v in sorted(verdicts.items())]
        self.bucket.blob(self._verdict_key(batch_id)).upload_from_string(
            "\n".join(lines))
        claims.mark_done(batch_id)
        logger.info("reviewer %s submitted %s (%d verdicts)", reviewer,
                    batch_id, len(verdicts))
        return True

    def _tile_fields(self, batch_id: str, verdicts: dict[int, str],
                     changes: dict[int, str],
                     polygons: dict[int, list[int]]) -> dict[int, dict]:
        """Check a tile batch's polygon data; return each record's extra fields.

        A tile's record carries its ``tile_id`` and ``polygons``: the RTS
        polygons wholly inside the tile that the reviewer saw as RTS and did
        not change. Staging labels only those 1, so a polygon the census
        confirms after the review cannot enter a label nobody looked at.

        Raises:
            ValueError: on a polygon outside the batch's tiles, a census change
                with no census or a bad verdict, or a ``select`` with no RTS.
        """
        tiles = self.batch_outlines(batch_id)
        if tiles is None:
            raise ValueError(f"batch {batch_id} has no outline file")
        if changes and self.census is None:
            raise ValueError("this campaign has no census to write changes to")
        bad = {v for v in changes.values() if v not in OVERRIDES}
        if bad:
            raise ValueError(f"not a census change: {sorted(bad)}")
        inside = {int(no): {int(p[0]) for p in t["polys"] if p[1]}
                  for no, t in tiles.items()}
        stray = set(changes) - set().union(*inside.values())
        if stray:
            raise ValueError(f"changed polygons not in batch {batch_id}: "
                             f"{sorted(stray)[:5]}")
        out = {}
        for no, verdict in verdicts.items():
            no = int(no)
            if no not in inside:
                raise ValueError(f"tile {no} is not in batch {batch_id}'s "
                                 f"outline file")
            shown = {int(p) for p in polygons.get(no, [])}
            if not shown <= inside[no] or shown & set(changes):
                raise ValueError(f"tile {no}: polygons {sorted(shown)} are not "
                                 f"its unchanged RTS polygons")
            if verdict == "select" and not shown:
                raise ValueError(f"tile {no}: select needs at least one RTS")
            out[no] = {"tile_id": tiles[str(no)]["tile_id"],
                       "polygons": sorted(shown)}
        return out

    def read_verdicts(self, batch_ids: Optional[Iterable[str]] = None
                      ) -> pd.DataFrame:
        """All submitted verdicts as a DataFrame (empty if none yet)."""
        prefix = f"{self.base}/verdicts/"
        wanted = set(batch_ids) if batch_ids is not None else None
        rows = []
        for blob in self.bucket.list_blobs(prefix=prefix):
            bid = blob.name[len(prefix):].removesuffix(".jsonl")
            if not bid or (wanted is not None and bid not in wanted):
                continue
            for line in blob.download_as_text().splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        if not rows:
            return pd.DataFrame(columns=["rts_id", "verdict", "reviewer",
                                         "batch_id", "injected", "reviewed_at"])
        return pd.DataFrame(rows)

    # --- progress ---------------------------------------------------------
    def progress(self) -> dict:
        """Campaign state for the UI and the merge report (§9).

        ``headline_max_prob`` is the honest form of the campaign's claim: the
        lowest ``max_prob`` such that *every* polygon at or above it has been
        reviewed. It walks the batch order and stops at the first gap, so
        batches finished out of order do not inflate it.
        """
        done = self.done_ids()
        prefix_batches = []
        for bid in self.batch_ids:
            if bid not in done:
                break
            prefix_batches.append(bid)

        cov = self.manifest[~self.manifest["injected"]]
        done_cov = cov[cov["batch_id"].isin(done)]
        headline = (float(cov[cov["batch_id"].isin(prefix_batches)]
                          ["max_prob"].min())
                    if prefix_batches else None)
        return {
            "batches_total": len(self.batch_ids),
            "batches_done": len(done),
            "batches_contiguous": len(prefix_batches),
            "headline_max_prob": headline,
            "items_total": int(len(cov)),
            "items_done": int(len(done_cov)),
            "area_km2_total": float(cov["area_m2"].sum() / 1e6),
            "area_km2_done": float(done_cov["area_m2"].sum() / 1e6),
        }


# Campaigns that write census overrides: file tag → the record's `source`.
OVERRIDE_SOURCES = {"revisit": "positive-revisit", "tile": "tile-review"}


class CensusStatus:
    """The census's current verdict per polygon, as another campaign sees it.

    Reads the census's ``verdicts/*.jsonl`` the way
    `scripts/merge_review_verdicts.py` pools them: replicates ignored, and the
    latest coverage verdict wins — so an override written here wins too. Every
    file under that prefix is written once and never changed (the app's
    service account can create objects but not overwrite them), so
    :meth:`refresh` downloads only files it has not seen.

    Args:
        bucket: the bucket holding the census.
        census_prefix: the census's state prefix, e.g.
            ``"inference/2025q3_south/review"``.
        census_manifest: the census manifest, to look up each polygon's batch.
    """

    def __init__(self, bucket, census_prefix: str,
                 census_manifest: pd.DataFrame) -> None:
        self.bucket = bucket
        self.prefix = f"{census_prefix.strip('/')}/verdicts/"
        cov = census_manifest[~census_manifest["injected"].astype(bool)]
        self.batch_of = dict(zip(cov["rts_id"].astype(int), cov["batch_id"]))
        self._seen: set[str] = set()
        self._latest: dict[int, tuple[float, str]] = {}

    def refresh(self) -> None:
        """Read any census verdict file that has appeared since the last call."""
        for blob in self.bucket.list_blobs(prefix=self.prefix):
            if blob.name in self._seen or not blob.name.endswith(".jsonl"):
                continue
            for line in blob.download_as_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("injected"):
                    continue
                i, t = int(rec["rts_id"]), float(rec["reviewed_at"])
                if i not in self._latest or t >= self._latest[i][0]:
                    self._latest[i] = (t, rec["verdict"])
            self._seen.add(blob.name)

    def verdict(self, rts_id: int) -> Optional[str]:
        """The polygon's census verdict, or None if it is not reviewed yet."""
        hit = self._latest.get(int(rts_id))
        return hit[1] if hit else None

    def write_overrides(self, reviewer: str, source_batch: str,
                        changes: dict[int, str], tag: str = "revisit") -> None:
        """Write census verdicts that replace the current ones.

        One create-only file, ``verdicts/override_<tag>_<batch>.jsonl``, in the
        census record shape plus ``override``, ``previous_verdict`` and
        ``source``. A later ``reviewed_at`` is what makes it win in every
        reader. If the file exists already (a retried submit), it is kept.

        Args:
            reviewer: who decided.
            source_batch: the batch of the campaign that decided.
            changes: ``{rts_id: verdict}``, verdicts in :data:`OVERRIDES`.
            tag: the campaign that decided, a key of :data:`OVERRIDE_SOURCES`.
                Every campaign numbers its batches from b00000, so the tag keeps
                two campaigns' files apart.

        Raises:
            ValueError: on an id the census does not cover, or a bad verdict.
        """
        from google.api_core.exceptions import PreconditionFailed

        unknown = sorted(set(map(int, changes)) - set(self.batch_of))
        if unknown:
            raise ValueError(f"ids not in the census: {unknown[:5]}")
        bad = {v for v in changes.values() if v not in OVERRIDES}
        if bad:
            raise ValueError(f"not a census override: {sorted(bad)}")
        self.refresh()
        now = time.time()
        lines = [json.dumps({
            "rts_id": int(i), "verdict": v, "reviewer": reviewer,
            "batch_id": self.batch_of[int(i)], "injected": False,
            "reviewed_at": now, "override": True,
            "previous_verdict": self.verdict(i),
            "source": f"{OVERRIDE_SOURCES[tag]}/{source_batch}",
        }) for i, v in sorted(changes.items())]
        key = f"{self.prefix}override_{tag}_{source_batch}.jsonl"
        try:
            self.bucket.blob(key).upload_from_string("\n".join(lines),
                                                     if_generation_match=0)
        except PreconditionFailed:
            logger.warning("%s exists already — keeping it", key)
            return
        for i, v in changes.items():
            self._latest[int(i)] = (now, v)
        self._seen.add(key)
        logger.info("reviewer %s overrode %d census verdicts from %s",
                    reviewer, len(changes), source_batch)
