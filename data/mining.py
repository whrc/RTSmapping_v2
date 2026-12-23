"""Mining review verdicts into training tiles — the shared rules.

Pure functions over census polygons and windows; no GCS and no imagery reads (those live in
`scripts/mine_select.py` and `scripts/mine_stage.py`). Every rule here is specified in
`data/mining.md`; section numbers below refer to it.

Windows are addressed by their lower-left pixel (ix, iy) on the z15 grid of
`inference.quad_index`, so window arithmetic is exact integer arithmetic and every window reads
through `inference.tiles.read_tile` without resampling.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from rasterio import features
from rasterio.transform import from_bounds
from shapely import unary_union
from shapely.geometry import box

from inference.quad_index import QUAD_SIZE_PX, RESOLUTION_M, WORLD_MIN

TILE_PX = 512
TILE_M = TILE_PX * RESOLUTION_M
EARTH_R = 6378137.0  # EPSG:3857 sphere
REGION_COL = "ECO_NAME"  # region name column of circumpolar_subregions.geojson
NO_REGION = "none"
# Census statuses that may hide an RTS: never background, never inside a negative window.
OPEN = ("unsure", "unreviewed", "disputed")


@dataclass(frozen=True)
class MiningParams:
    """Tunables of data/mining.md; a config's `params:` block overrides any of them."""

    margin_px: int = 16                # §4 seed bbox to window edge
    search_step_px: int = 32           # §4 coarse offset grid
    max_window_iou: float = 0.25       # §4 overlap allowed between two windows, one of them negative
    max_positive_iou: float = 0.0      # §4 two positive windows: none — a tile is reviewed once (§8)
    ring_frac: float = 0.15            # §5 ring width as a fraction of the equivalent radius
    ring_min_px: float = 2.0
    ring_max_px: float = 8.0
    min_core_px: float = 10.0          # §5 smaller cores make the polygon ignore
    min_positive_px: int = 10          # §5 a positive tile has at least this many 1-pixels
    min_decided_for_rate: int = 20     # §6 fewer decided polygons → pooled false rate
    seed: int = 42


# --------------------------------------------------------------------------
# grid and ids (§4)
# --------------------------------------------------------------------------
def window_bounds(ix: int, iy: int) -> tuple[float, float, float, float]:
    """EPSG:3857 bounds of the 512 px window whose lower-left pixel is (ix, iy)."""
    x0 = WORLD_MIN + ix * RESOLUTION_M
    y0 = WORLD_MIN + iy * RESOLUTION_M
    return x0, y0, x0 + TILE_M, y0 + TILE_M


def centre_lonlat(ix: int, iy: int) -> tuple[float, float]:
    """Window centre as (lon, lat) degrees, rounded to 6 places as in D1.0's metadata."""
    x = WORLD_MIN + (ix + TILE_PX / 2) * RESOLUTION_M
    y = WORLD_MIN + (iy + TILE_PX / 2) * RESOLUTION_M
    lon = math.degrees(x / EARTH_R)
    lat = math.degrees(2 * math.atan(math.exp(y / EARTH_R)) - math.pi / 2)
    return round(lon, 6), round(lat, 6)


_GEOHASH = "0123456789bcdefghjkmnpqrstuvwxyz"


def geohash(lat: float, lon: float, precision: int = 12) -> str:
    """Standard geohash; D1.0's Tile_IDs are geohash-12 of the tile centre (data.md §3.2)."""
    lat_r, lon_r = [-90.0, 90.0], [-180.0, 180.0]
    out, ch, bit, even = [], 0, 0, True
    while len(out) < precision:
        rng, v = (lon_r, lon) if even else (lat_r, lat)
        mid = (rng[0] + rng[1]) / 2
        if v >= mid:
            ch |= 1 << (4 - bit)
            rng[0] = mid
        else:
            rng[1] = mid
        even = not even
        bit += 1
        if bit == 5:
            out.append(_GEOHASH[ch])
            ch, bit = 0, 0
    return "".join(out)


def tile_id(ix: int, iy: int) -> str:
    """Tile_ID of a window: geohash-12 of its centre."""
    lon, lat = centre_lonlat(ix, iy)
    return geohash(lat, lon)


BARE_ID_YEAR = 2024  # a Tile_ID without a year suffix is D1.0's 2024 imagery


def staged_tile_id(window_id: str, year: int) -> str:
    """Tile_ID as staged: the window's geohash plus the imagery year (versions.yaml SCHEME 4)."""
    return f"{window_id}_{year}"


def taken_windows(pool_ids: Iterable[str], year: int) -> set[str]:
    """Window geohashes that `year` cannot reuse: the pool's tiles of that imagery year.

    The same ground in another year is a different tile, so other years' ids do not count.
    """
    split = (str(i).partition("_") for i in pool_ids)
    return {window for window, _, y in split if int(y or BARE_ID_YEAR) == year}


def quad_coverage(quad_index: pd.DataFrame) -> Callable[[int, int], bool]:
    """Return `covered(ix, iy)`: True when every quad the window touches is in the index."""
    cells = set(zip(quad_index["x"].astype(int), quad_index["y"].astype(int)))

    def covered(ix: int, iy: int) -> bool:
        return all((qx, qy) in cells
                   for qx in range(ix // QUAD_SIZE_PX, (ix + TILE_PX - 1) // QUAD_SIZE_PX + 1)
                   for qy in range(iy // QUAD_SIZE_PX, (iy + TILE_PX - 1) // QUAD_SIZE_PX + 1))
    return covered


def candidate_origins(bounds: tuple[float, float, float, float],
                      params: MiningParams) -> np.ndarray:
    """Window origins (K, 2) holding `bounds` with ≥ margin_px on every side (§4).

    A coarse grid of step `search_step_px` over the feasible range, plus the centred window.
    Empty when the bounding box is too large for one window.
    """
    axes = []
    for lo_m, hi_m in ((bounds[0], bounds[2]), (bounds[1], bounds[3])):
        first = math.ceil((hi_m - WORLD_MIN) / RESOLUTION_M) + params.margin_px - TILE_PX
        last = math.floor((lo_m - WORLD_MIN) / RESOLUTION_M) - params.margin_px
        if first > last:
            return np.empty((0, 2), dtype=np.int64)
        centre = round(((lo_m + hi_m) / 2 - WORLD_MIN) / RESOLUTION_M) - TILE_PX // 2
        steps = np.arange(first, last + 1, params.search_step_px)
        axes.append(np.unique(np.append(steps, min(max(centre, first), last))))
    gx, gy = np.meshgrid(axes[0], axes[1], indexing="ij")
    return np.column_stack([gx.ravel(), gy.ravel()]).astype(np.int64)


def _iou(origins: np.ndarray, others: np.ndarray) -> np.ndarray:
    """IoU (K, M) between equal-sized windows given by their origins."""
    dx = np.clip(TILE_PX - np.abs(origins[:, None, 0] - others[None, :, 0]), 0, None)
    dy = np.clip(TILE_PX - np.abs(origins[:, None, 1] - others[None, :, 1]), 0, None)
    inter = dx * dy
    return inter / (2 * TILE_PX * TILE_PX - inter)


# --------------------------------------------------------------------------
# placement (§4)
# --------------------------------------------------------------------------
def place_windows(seeds: pd.DataFrame, census: gpd.GeoDataFrame, params: MiningParams,
                  fixed: pd.DataFrame | None = None,
                  covered: Callable[[int, int], bool] | None = None,
                  taken_ids: Iterable[str] = ()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Place one window per seed, greedily, in the given order.

    Args:
        seeds: rows in placement order with `rts_id`, `kind` ('positive'|'negative') and the
            seed's bounding box `minx, miny, maxx, maxy`.
        census: every census polygon with `rts_id`, `status` and geometry (EPSG:3857).
        params: mining parameters.
        fixed: windows of an earlier plan (`tile_id, ix, iy, kind`, in rank order); kept as
            they are and placed before any seed (§10).
        covered: `covered(ix, iy)`, False where imagery is missing.
        taken_ids: Tile_IDs already used by existing roots.

    Returns:
        (windows, outcomes). `windows`: tile_id, ix, iy, kind, seed_rts_ids, rank.
        `outcomes`: one row per seed — rts_id, outcome ('placed'|'joined'|'too_large'|
        'no_window') and the tile_id it ended in.
    """
    bounds = census.geometry.bounds.to_numpy()
    status = census["status"].to_numpy()
    is_open = np.isin(status, OPEN)
    not_false = status != "false"
    sindex = census.sindex

    wins: list[dict] = []
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    taken = set(taken_ids)

    def nearby(ix: int, iy: int) -> list[int]:
        # Any window that can contain the seed or overlap one of its candidates has its origin
        # within two buckets of the seed's pixel.
        bx, by = ix // TILE_PX, iy // TILE_PX
        return sorted(i for dx in range(-2, 3) for dy in range(-2, 3)
                      for i in buckets.get((bx + dx, by + dy), ()))

    def accept(row: dict) -> None:
        row["rank"] = len(wins)
        wins.append(row)
        buckets[(row["ix"] // TILE_PX, row["iy"] // TILE_PX)].append(row["rank"])
        taken.add(row["tile_id"])

    if fixed is not None:
        for w in fixed.itertuples():
            accept({"tile_id": w.tile_id, "ix": int(w.ix), "iy": int(w.iy), "kind": w.kind,
                    "seed_rts_ids": []})

    outcomes = []
    for s in seeds.itertuples():
        sb = (s.minx, s.miny, s.maxx, s.maxy)
        six = int((s.minx - WORLD_MIN) // RESOLUTION_M)
        siy = int((s.miny - WORLD_MIN) // RESOLUTION_M)

        host = next((i for i in nearby(six, siy)
                     if _contains(window_bounds(wins[i]["ix"], wins[i]["iy"]), sb)), None)
        if host is not None:
            wins[host]["seed_rts_ids"].append(int(s.rts_id))
            outcomes.append((int(s.rts_id), "joined", wins[host]["tile_id"]))
            continue

        origins = candidate_origins(sb, params)
        if len(origins) == 0:
            outcomes.append((int(s.rts_id), "too_large", None))
            continue

        idx = sindex.query(box(sb[0] - TILE_M, sb[1] - TILE_M, sb[2] + TILE_M, sb[3] + TILE_M))
        nb = bounds[idx]
        wx0 = WORLD_MIN + origins[:, :1] * RESOLUTION_M
        wy0 = WORLD_MIN + origins[:, 1:] * RESOLUTION_M
        wx1, wy1 = wx0 + TILE_M, wy0 + TILE_M
        inter = (nb[:, 0] < wx1) & (nb[:, 2] > wx0) & (nb[:, 1] < wy1) & (nb[:, 3] > wy0)
        inside = (nb[:, 0] >= wx0) & (nb[:, 2] <= wx1) & (nb[:, 1] >= wy0) & (nb[:, 3] <= wy1)

        ok = np.ones(len(origins), dtype=bool)
        if s.kind == "negative":
            ok &= ~(inter & not_false[idx]).any(axis=1)
        near = nearby(six, siy)
        if near:
            others = np.array([(wins[i]["ix"], wins[i]["iy"]) for i in near])
            cap = np.array([params.max_positive_iou if s.kind == wins[i]["kind"] == "positive"
                            else params.max_window_iou for i in near])
            ok &= (_iou(origins, others) <= cap).all(axis=1)

        cut = (inter & ~inside).sum(axis=1)
        n_open = (inter & is_open[idx]).sum(axis=1)
        cx, cy = (sb[0] + sb[2]) / 2, (sb[1] + sb[3]) / 2
        dist = np.hypot(wx0[:, 0] + TILE_M / 2 - cx, wy0[:, 0] + TILE_M / 2 - cy)
        jitter = np.random.default_rng([params.seed, int(s.rts_id)]).random(len(origins))

        chosen = None
        for k in np.lexsort((jitter, dist, n_open, cut)):
            if not ok[k]:
                continue
            ix, iy = int(origins[k, 0]), int(origins[k, 1])
            tid = tile_id(ix, iy)
            if tid in taken or (covered is not None and not covered(ix, iy)):
                continue
            chosen = {"tile_id": tid, "ix": ix, "iy": iy, "kind": s.kind,
                      "seed_rts_ids": [int(s.rts_id)]}
            break
        if chosen is None:
            outcomes.append((int(s.rts_id), "no_window", None))
            continue
        accept(chosen)
        outcomes.append((int(s.rts_id), "placed", chosen["tile_id"]))

    windows = pd.DataFrame(wins, columns=["tile_id", "ix", "iy", "kind", "seed_rts_ids", "rank"])
    windows[["ix", "iy", "rank"]] = windows[["ix", "iy", "rank"]].astype("int64")
    return windows, pd.DataFrame(outcomes, columns=["rts_id", "outcome", "tile_id"])


def _contains(outer: tuple[float, ...], inner: tuple[float, ...]) -> bool:
    return (outer[0] <= inner[0] and inner[2] <= outer[2]
            and outer[1] <= inner[1] and inner[3] <= outer[3])


# --------------------------------------------------------------------------
# regions and priority (§3, §6, §9)
# --------------------------------------------------------------------------
def region_of_points(points: gpd.GeoSeries, regions: gpd.GeoDataFrame) -> np.ndarray:
    """Name of the region containing each point; `none` outside every region."""
    pts = gpd.GeoDataFrame(geometry=points.reset_index(drop=True).to_crs(regions.crs))
    hit = gpd.sjoin(pts, regions[[REGION_COL, "geometry"]], how="left", predicate="within")
    hit = hit[~hit.index.duplicated(keep="first")]
    return hit[REGION_COL].fillna(NO_REGION).to_numpy()


def touches_regions(window_bounds_list: list[tuple[float, float, float, float]],
                    regions: gpd.GeoDataFrame, names: set[str]) -> np.ndarray:
    """True for each window whose footprint touches any region in `names` (§9)."""
    held = regions[regions[REGION_COL].isin(names)]
    if held.empty or not window_bounds_list:
        return np.zeros(len(window_bounds_list), dtype=bool)
    # Windows go to the regions' CRS, not the reverse: polar regions do not survive EPSG:3857.
    boxes = gpd.GeoSeries([box(*b) for b in window_bounds_list], crs=3857).to_crs(regions.crs)
    shape = unary_union(held.geometry.to_numpy())
    shapely.prepare(shape)
    return shapely.intersects(shape, boxes.to_numpy())


def false_rates(decided: pd.DataFrame, params: MiningParams) -> Mapping[str, float]:
    """Census false rate per region (§6); the pooled rate for small or unseen regions.

    Args:
        decided: one row per census polygon with `region` and `status`; only `rts` and
            `false` rows count.
    """
    d = decided[decided["status"].isin(["rts", "false"])]
    is_false = d["status"] == "false"
    pooled = float(is_false.mean()) if len(d) else 0.0
    per = is_false.groupby(d["region"]).agg(["mean", "size"])
    rates = defaultdict(lambda: pooled)
    for region, row in per.iterrows():
        rates[region] = float(row["mean"]) if row["size"] >= params.min_decided_for_rate else pooled
    return rates


def seed_priority(seeds: pd.DataFrame, n_existing: Mapping[str, int],
                  fr: Mapping[str, float]) -> pd.Series:
    """v = (1 + fr(r)) / (1 + N(r) + k) for each positive seed (§6).

    Args:
        seeds: `rts_id`, `region`, `max_prob`.
        n_existing: positive tiles per region in the existing roots.
        fr: census false rate per region.

    Returns:
        v, aligned to `seeds.index`.
    """
    order = seeds.sort_values(["max_prob", "rts_id"])
    k = order.groupby("region").cumcount()
    n = order["region"].map(lambda r: n_existing.get(r, 0))
    f = order["region"].map(lambda r: fr[r])
    return ((1 + f) / (1 + n + k)).reindex(seeds.index)


# --------------------------------------------------------------------------
# labels (§5)
# --------------------------------------------------------------------------
def ring_width_px(area_m2: float, params: MiningParams) -> float:
    """w = clip(ring_frac · R, ring_min_px, ring_max_px); R the equivalent radius in pixels."""
    radius_px = math.sqrt(area_m2 / math.pi) / RESOLUTION_M
    return float(np.clip(params.ring_frac * radius_px, params.ring_min_px, params.ring_max_px))


def label_shapes(bounds: tuple[float, float, float, float], census: gpd.GeoDataFrame,
                 edits: Mapping[int, list[tuple[object, int]]],
                 params: MiningParams) -> list[tuple[object, int]]:
    """The (geometry, value) pairs that make a positive tile's label, in paint order.

    Background (0) is the raster fill, so `false` polygons and unmarked ground need no shape.
    1-shapes come before 255-shapes, so ignore always wins.

    Args:
        bounds: the window.
        census: census polygons with `rts_id`, `status`, `category` (asis|adjust|drop|NaN)
            and geometry.
        edits: ArcGIS adjustments, `{rts_id: [(geometry, value)]}` with value in {1, 255}.
        params: mining parameters.
    """
    win = box(*bounds)
    ones, ignores = [], []
    for r in census[census.intersects(win)].itertuples():
        g = r.geometry
        if r.status == "false":
            continue
        w = ring_width_px(g.area, params) * RESOLUTION_M
        if r.status != "rts" or not g.within(win):
            ignores.append(g.buffer(w))
            continue
        drawn = edits.get(int(r.rts_id))
        if drawn:
            if all(d.within(win) for d, v in drawn if v == 1):
                ones += [d for d, v in drawn if v == 1]
                ignores += [d for d, v in drawn if v != 1]
            else:
                ignores.append(unary_union([g.buffer(w)] + [d for d, _ in drawn]))
            continue
        if r.category == "asis":
            core = g.buffer(-w)
            if core.area < params.min_core_px * RESOLUTION_M ** 2:
                ignores.append(g.buffer(w))
            else:
                ones.append(core)
                ignores.append(g.buffer(w).difference(core))
            continue
        ignores.append(g.buffer(w))
    return [(g, 1) for g in ones if not g.is_empty] + [(g, 255) for g in ignores if not g.is_empty]


def rasterize_label(bounds: tuple[float, float, float, float],
                    shapes: list[tuple[object, int]]) -> np.ndarray:
    """Burn `shapes` in order onto a 512 × 512 uint8 label (fill 0)."""
    if not shapes:
        return np.zeros((TILE_PX, TILE_PX), dtype=np.uint8)
    return features.rasterize(shapes, out_shape=(TILE_PX, TILE_PX),
                              transform=from_bounds(*bounds, TILE_PX, TILE_PX),
                              fill=0, dtype="uint8")


def ignore_unseen(label: np.ndarray, bounds: tuple[float, float, float, float],
                  views: Iterable[tuple[float, float, float, float]]) -> np.ndarray:
    """Background that no reviewer saw becomes ignore (§5).

    Categorisation shows a view centred on one polygon, not the tile. A 0 outside every
    such view was never checked for a missed slump, so it is 255; 1 and 255 are kept.

    Args:
        label: a positive tile's label from `rasterize_label`.
        bounds: the window.
        views: EPSG:3857 bounds of the review views that touch the window.

    Returns:
        A new label array.
    """
    shapes = [(box(*v), 1) for v in views]
    seen = (features.rasterize(shapes, out_shape=label.shape, fill=0, dtype="uint8",
                               transform=from_bounds(*bounds, TILE_PX, TILE_PX))
            if shapes else np.zeros(label.shape, dtype=np.uint8))
    out = label.copy()
    out[(seen == 0) & (label == 0)] = 255
    return out


# --------------------------------------------------------------------------
# census (§3, §12)
# --------------------------------------------------------------------------
def census_status(rts_ids: pd.Series, merged: pd.DataFrame) -> pd.Series:
    """Status of every census polygon: rts, false, unsure, disputed or unreviewed (§3).

    Args:
        rts_ids: every polygon of the inventory.
        merged: `merge_review_verdicts.merge_verdicts` output (`rts_id`, `qc_verdict`,
            `agreement`).
    """
    m = merged.set_index("rts_id")
    status = m["qc_verdict"].where(m["agreement"].ne(False), "disputed")
    return pd.Series(rts_ids.map(status).fillna("unreviewed").to_numpy(), index=rts_ids.index)


def census_parity(manifest: pd.DataFrame, verdicts: pd.DataFrame) -> dict:
    """Check the census read matches the VM's record, and describe the snapshot (§12).

    Every coverage item of every batch with a verdict file must carry exactly one coverage
    verdict, so the decided count equals `/api/progress` `items_done` for those batches.

    Raises:
        ValueError: naming the batches whose coverage is incomplete or duplicated.
    """
    batches = sorted(verdicts["batch_id"].unique())
    cov_m = manifest[~manifest["injected"].astype(bool) & manifest["batch_id"].isin(batches)]
    cov_v = verdicts[~verdicts["injected"].astype(bool)]
    # A census override (the positive re-visit app, §8) is a second coverage record by design;
    # parity counts the originals, and the snapshot hash includes the overrides.
    override = (cov_v["override"].eq(True) if "override" in cov_v
                else pd.Series(False, index=cov_v.index))
    n = cov_v[~override].groupby("rts_id").size()
    seen = cov_m["rts_id"].map(n).fillna(0)
    bad = sorted(cov_m.loc[seen != 1, "batch_id"].unique())
    if bad:
        raise ValueError(f"census coverage incomplete or duplicated in batches {bad[:10]}")
    keys = ["batch_id", "rts_id"] + (["reviewed_at"] if "reviewed_at" in cov_v else [])
    ordered = cov_v.sort_values(keys, kind="stable")
    records = ordered[["batch_id", "rts_id", "verdict"]]
    latest = ordered.drop_duplicates("rts_id", keep="last")
    return {
        "batches": batches,
        "items_done": int(len(cov_m)),
        "verdicts": {k: int(v) for k, v in latest["verdict"].value_counts().items()},
        "snapshot": hashlib.sha256(records.to_csv(index=False).encode()).hexdigest()[:16],
    }
