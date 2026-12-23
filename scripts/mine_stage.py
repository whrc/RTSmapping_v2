"""Stage: a plan + review verdicts + redrawn labels → one subset (main/ and holdout/ roots).

The only freeze of the mining pipeline (data/mining.md §10): each staging writes one subset,
registered by name in `versions.yaml` before it is staged (SCHEME 4). One staging holds one
kind — `neg`, `pos_poly` (positives reviewed per label) or `pos_tile` (positives reviewed per
tile, §8) — and only the windows no earlier subset of that imagery year holds. For every such
window the label comes from the current census and the review verdicts (§5) and the pixels
from the year's quads and S2 composites through `inference.tiles` — the pixels the model
scored (CLAUDE.md Rule 3).

Outputs (into --out):
    <subset>/main/, <subset>/holdout/   PLANET-RGB/ EXTRA/ labels/ metadata.csv version.json
    <subset>/stage_report.json          counts, skips by reason, drift against the lineage stats (§11)
    rework_list.gpkg                    pos_tile: `rework` tiles not redrawn yet, for ArcGIS (§8)
    adjust_list.gpkg                    pos_poly: `adjust` polygons with no edit yet, and their windows

After the positives review (§12) upload `<subset>/` under `subsets_root`, record its hash
(`scripts/subset_hash.py`) and add its two roots to `pool.roots` of the mining config.

Spec: data/mining.md.

Usage:
    python scripts/mine_stage.py --config configs/mining/2025q3_south.yaml \\
        --plan /outputs/mining/D4.0/plan --out /outputs/mining/D4.0/staged \\
        --subset 2025q3_south_neg_<yyyymmdd> --kind neg [--limit 100]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.transform import from_bounds
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import mining as mn  # noqa: E402
from data.splits import load_metadata  # noqa: E402
from review.crops import crop_bounds  # noqa: E402
from scripts.check_versions import subset_root  # noqa: E402
from scripts.merge_review_verdicts import merge_verdicts, read_verdicts  # noqa: E402
from scripts.mine_select import load_census, load_pool, load_regions, localize  # noqa: E402
from utils.logging import setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

Pixels = Callable[[list[tuple[float, float, float, float]]],
                  Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]]]
# The plan's `root` column (delta = outside every val/test region) → folder inside a subset.
FOLDER = {"delta": "main", "holdout": "holdout"}
# A subset's kind (the middle of its name, versions.yaml SCHEME 4) → the plan kind it stages.
KINDS = {"neg": "negative", "pos_poly": "positive", "pos_tile": "positive"}
# Per-tile review: why a window with this verdict is not staged.
NOT_STAGED = {"rework": "awaiting_rework", "drop": "dropped"}
Reviews = dict[str, tuple[str, tuple[int, ...]]]
Drawn = dict[str, list[tuple[object, int]]]


# --------------------------------------------------------------------------
# categorisation and edits (§8)
# --------------------------------------------------------------------------
def categories_from(verdicts: pd.DataFrame, manifest: pd.DataFrame) -> pd.Series:
    """`rts_id → asis|adjust|drop`; a replicate disagreement leaves the polygon uncategorised."""
    merged = merge_verdicts(verdicts, manifest)
    merged = merged[merged["agreement"].ne(False)]
    return merged.set_index("rts_id")["qc_verdict"]


def validate_edits(adjusted: gpd.GeoDataFrame, census: gpd.GeoDataFrame) -> None:
    """Fail loudly on an ArcGIS edit that cannot be a label (§8).

    Raises:
        ValueError: listing the offending rts_ids by problem.
    """
    rts = set(census.loc[census["status"] == "rts", "rts_id"])
    problems = {
        "value must be 1 or 255": adjusted.loc[~adjusted["value"].isin([1, 255]), "rts_id"],
        "invalid or empty geometry": adjusted.loc[~adjusted.geometry.is_valid | adjusted.geometry.is_empty,
                                                  "rts_id"],
        "not an rts polygon of the census": adjusted.loc[~adjusted["rts_id"].isin(rts), "rts_id"],
    }
    found = [f"{msg}: {sorted(set(ids))[:10]}" for msg, ids in problems.items() if len(ids)]
    if found:
        raise ValueError("adjusted.gpkg: " + "; ".join(found))


def edits_from(adjusted: gpd.GeoDataFrame | None) -> dict[int, list[tuple[object, int]]]:
    """`{rts_id: [(geometry, value)]}` from a validated adjusted.gpkg."""
    edits: dict[int, list[tuple[object, int]]] = {}
    if adjusted is None:
        return edits
    for r in adjusted.to_crs(3857).itertuples():
        edits.setdefault(int(r.rts_id), []).append((r.geometry, int(r.value)))
    return edits


# --------------------------------------------------------------------------
# per-tile review and redrawn tiles (§8)
# --------------------------------------------------------------------------
def tile_reviews_from(verdicts: pd.DataFrame, manifest: pd.DataFrame,
                      tiles: gpd.GeoDataFrame) -> Reviews:
    """`tile_id → (select|rework|drop, approved rts_ids)` from the tile-review campaign.

    A replicate disagreement leaves the tile unreviewed. The approved ids are the polygons
    the tile showed as RTS when it was judged; only they can be label 1.

    Raises:
        ValueError: when a record's tile is not the plan's window of that number — the
            verdicts belong to another plan lineage.
    """
    merged = merge_verdicts(verdicts, manifest)
    merged = merged[merged["agreement"].ne(False)]
    cov = (verdicts[~verdicts["injected"].astype(bool)].sort_values("reviewed_at")
           .drop_duplicates("rts_id", keep="last").set_index("rts_id"))
    by_rank = tiles.set_index("rank")["tile_id"]
    out: Reviews = {}
    for no, verdict in zip(merged["rts_id"], merged["qc_verdict"]):
        rec = cov.loc[no]
        if by_rank.get(no) != rec["tile_id"]:
            raise ValueError(f"tile number {no} was reviewed as {rec['tile_id']} but the plan "
                             f"holds {by_rank.get(no)} there — not this plan's review")
        out[rec["tile_id"]] = (verdict, tuple(int(i) for i in rec["polygons"]))
    return out


def drawn_from(windows: gpd.GeoDataFrame, labels: gpd.GeoDataFrame,
               tiles: gpd.GeoDataFrame) -> Drawn:
    """`{tile_id: [(geometry, value)]}` for every window marked done in reworked.gpkg.

    A redrawn tile's label is exactly what was drawn: 1 and 255 as drawn, 0 elsewhere.
    Positive windows do not overlap (§4), so a shape belongs to the window it touches.

    Args:
        windows: the `windows` layer — `tile_id` and `done` (1 = finished).
        labels: the `labels` layer — `value` in {1, 255} and geometry.
        tiles: the plan's tiles.gpkg.

    Raises:
        ValueError: on a value other than 1 or 255, an invalid or empty geometry, or a done
            window the plan does not hold.
    """
    labels = labels.to_crs(3857)
    problems = {
        "value must be 1 or 255": int((~labels["value"].isin([1, 255])).sum()),
        "invalid or empty geometry": int((~labels.geometry.is_valid | labels.geometry.is_empty).sum()),
    }
    done = list(windows.loc[windows["done"].fillna(0).astype(int) == 1, "tile_id"])
    by_id = tiles.set_index("tile_id").geometry
    unknown = sorted(set(done) - set(by_id.index))
    found = [f"{msg}: {n} shapes" for msg, n in problems.items() if n]
    if unknown:
        found.append(f"done windows not in the plan: {unknown[:10]}")
    if found:
        raise ValueError("reworked.gpkg: " + "; ".join(found))
    out: Drawn = {}
    for tid in done:
        hit = labels.iloc[labels.sindex.query(by_id[tid], predicate="intersects")]
        hit = hit.sort_values("value", kind="stable")  # 1 before 255: ignore wins
        out[tid] = [(g, int(v)) for g, v in zip(hit.geometry, hit["value"])]
    return out


def rework_list(todo: list, census: gpd.GeoDataFrame,
                reviews: Reviews) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """The two layers handed to ArcGIS for `rework` tiles not redrawn yet.

    Args:
        todo: the plan rows of those tiles.
        census: candidates with `status` (EPSG:3857).
        reviews: the tile verdicts; a tile's approved ids are the polygons its reviewer
            saw as RTS.

    Returns:
        (windows, labels). `windows`: tile_id, rank, RegionName, done (0 — set it to 1 when
        the tile's label is finished). `labels`: value and geometry, a draft of what the
        rules would give the tile — a polygon the reviewer saw as RTS is 1, every other
        polygon that is not `false` is 255 — so the editor corrects it and adds what is
        missing.
    """
    windows = gpd.GeoDataFrame(
        [{"tile_id": t.tile_id, "rank": int(t.rank), "RegionName": t.RegionName, "done": 0,
          "geometry": t.geometry} for t in todo], crs=3857)
    rows = []
    for t in todo:
        approved = set(reviews[t.tile_id][1])
        sub = census.iloc[census.sindex.query(t.geometry, predicate="intersects")]
        for r in sub[sub["status"] != "false"].itertuples():
            rows.append({"value": 1 if r.status == "rts" and r.rts_id in approved else 255,
                         "rts_id": int(r.rts_id), "geometry": r.geometry})
    labels = gpd.GeoDataFrame(rows, columns=["value", "rts_id", "geometry"], geometry="geometry",
                              crs=3857).drop_duplicates("rts_id")
    return windows, labels


# --------------------------------------------------------------------------
# staging
# --------------------------------------------------------------------------
def _write(path: Path, array: np.ndarray, bounds: tuple[float, ...], dtype: str,
           nodata: float | None = None) -> None:
    """One GeoTIFF on the window's grid (LZW, data_format.md)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = array if array.ndim == 3 else array[None]
    with rasterio.open(path, "w", driver="GTiff", width=mn.TILE_PX, height=mn.TILE_PX,
                       count=arr.shape[0], dtype=dtype, crs="EPSG:3857", nodata=nodata,
                       transform=from_bounds(*bounds, mn.TILE_PX, mn.TILE_PX),
                       compress="lzw") as dst:
        dst.write(arr.astype(dtype))


def stage(tiles: gpd.GeoDataFrame, census: gpd.GeoDataFrame, categories: pd.Series,
          edits: dict[int, list[tuple[object, int]]], params: mn.MiningParams, pixels: Pixels,
          out: Path, subset: str, kind: str, year: int, pool_ids: set[str],
          regions: gpd.GeoDataFrame, heldout: set[str], stats: dict, snapshot: dict | None = None,
          provenance: dict | None = None, limit: int | None = None,
          reviews: Reviews | None = None, drawn: Drawn | None = None) -> dict:
    """Write one subset — its main and held-out roots — from a plan (data/mining.md §5, §9, §12).

    Args:
        tiles: the plan's tiles.gpkg.
        census: candidates with `status` (EPSG:3857).
        categories: `rts_id → asis|adjust|drop` from the categorisation campaign.
        edits: validated ArcGIS edits (`edits_from`).
        params: mining parameters.
        pixels: maps a list of window bounds to (rgb float32 (3,H,W), nodata (H,W), ndvi (H,W)).
        out: output directory; roots are `<subset>/main` and `<subset>/holdout`.
        subset: the subset's registered name; written to metadata (`Version`) and version.json.
        kind: `negative` or `positive` — the one kind this subset holds.
        year: imagery year; staged Tile_IDs are `<window geohash>_<year>`.
        pool_ids: Tile_IDs of every existing root; a window one of them holds for this year
            is skipped, so a later freeze holds only new tiles.
        regions, heldout: for the leakage check.
        stats: the lineage's normalization_stats.json, for the drift report.
        snapshot: hashes of the census and categorisation verdicts used.
        provenance: extra version.json fields (git sha, config hash).
        limit: stage at most this many tiles, in rank order (a pilot).
        reviews: per-tile review verdicts (`tile_reviews_from`). When given, a positive
            window is staged only as its tile verdict allows (§8): `select` with the label
            the rules give its approved polygons, `rework` once it is in `drawn`; the
            per-label `categories` and `edits` are then not used.
        drawn: redrawn labels of `rework` tiles (`drawn_from`).

    Returns:
        The stage report.

    Raises:
        FileExistsError: when the subset's folder exists (a subset is never overwritten).
        ValueError: on a delta window touching a held-out region.
    """
    if (out / subset).exists():
        raise FileExistsError(f"{out / subset} exists — a subset is never overwritten; "
                              f"register a new name (a letter suffix for a second freeze that day)")
    skipped: Counter = Counter()
    active = tiles[tiles["active"].astype(bool) & (tiles["kind"] == kind)].sort_values("rank")
    staged = active["tile_id"].isin(mn.taken_windows(pool_ids, year))
    if staged.any():
        skipped["already_staged"] = int(staged.sum())
        active = active[~staged]
    delta = active[active["root"] == "delta"]
    leak = mn.touches_regions([tuple(b) for b in delta.geometry.bounds.to_numpy()], regions, heldout)
    if leak.any():
        raise ValueError(f"{int(leak.sum())} delta windows touch a val/test region")

    census = census.assign(category=census["rts_id"].map(categories))
    # What the reviewer saw of each categorised polygon: the wide crop of the review app (§5).
    views = gpd.GeoSeries([box(*crop_bounds(g.bounds)[1]) for g in
                           census.loc[census["category"].notna(), "geometry"]], crs=3857)
    todo, labels, info = [], {}, {}
    adjust_rows, rework = [], []
    for t in active.itertuples():
        if limit is not None and len(todo) >= limit:
            break
        b = mn.window_bounds(t.ix, t.iy)
        if kind == "negative":
            todo.append(t)
            info[t.tile_id] = ("", "")
            continue
        win = t.geometry
        sub = census.iloc[census.sindex.query(win)]
        if reviews is not None:
            # The reviewer judged the whole tile, so no ground is unseen (§5).
            verdict, approved = reviews.get(t.tile_id, (None, ()))
            if verdict == "select":
                sub = sub.assign(category=np.where(sub["rts_id"].isin(approved), "asis", ""))
                lab = mn.rasterize_label(b, mn.label_shapes(b, sub, {}, params))
                ones = sub[(sub["status"] == "rts") & (sub["category"] == "asis") & sub.within(win)]
                tag = (",".join(map(str, sorted(ones["rts_id"]))), "select")
            elif verdict == "rework" and t.tile_id in (drawn or {}):
                lab, tag = mn.rasterize_label(b, drawn[t.tile_id]), ("", "reworked")
            else:
                if verdict == "rework":
                    rework.append(t)
                skipped[NOT_STAGED.get(verdict, "not_reviewed")] += 1
                continue
            if (lab == 1).sum() < params.min_positive_px:
                skipped["few_ones"] += 1
                continue
            info[t.tile_id], labels[t.tile_id] = tag, lab
            todo.append(t)
            continue
        inside = sub[(sub["status"] == "rts") & sub.within(win)]
        for r in inside[(inside["category"] == "adjust") & ~inside["rts_id"].isin(edits)].itertuples():
            adjust_rows.append({"rts_id": int(r.rts_id), "tile_id": t.tile_id, "rank": int(t.rank),
                                "RegionName": t.RegionName, "geometry": r.geometry})
        used = inside[(inside["category"] == "asis") | inside["rts_id"].isin(edits)]
        # Without a usable outline inside, no pixel can be 1: skip the rasterisation.
        lab = mn.rasterize_label(b, mn.label_shapes(b, sub, edits, params)) if len(used) else None
        if lab is not None:
            lab = mn.ignore_unseen(lab, b, [v.bounds for v in views.iloc[views.sindex.query(win)]])
        if lab is None or (lab == 1).sum() < params.min_positive_px:
            skipped["few_ones"] += 1
            continue
        kinds = sorted({"adjusted" if i in edits else "asis" for i in used["rts_id"]})
        info[t.tile_id] = (",".join(map(str, sorted(used["rts_id"]))), ",".join(kinds))
        labels[t.tile_id] = lab
        todo.append(t)

    channels = ["R", "G", "B", "ndvi"]
    ref = dict(zip(channels, zip(stats["rgb"]["mean"] + stats["extra"]["mean"],
                                 stats["rgb"]["std"] + stats["extra"]["std"])))
    acc = {c: [0.0, 0.0, 0] for c in channels}
    rows: dict[str, list[dict]] = {"main": [], "holdout": []}
    bounds = [mn.window_bounds(t.ix, t.iy) for t in todo]
    for t, b, (rgb, nodata, ndvi) in zip(todo, bounds, pixels(bounds)):
        if nodata.any():
            skipped["nodata"] += 1
            continue
        root, sid = out / subset / FOLDER[t.root], mn.staged_tile_id(t.tile_id, year)
        _write(root / "PLANET-RGB" / f"{sid}.tif", np.clip(np.round(rgb), 0, 255), b, "uint8")
        _write(root / "EXTRA" / f"{sid}.tif", ndvi, b, "float32", nodata=float("nan"))
        if kind == "positive":
            _write(root / "labels" / f"{sid}.tif", labels[t.tile_id], b, "uint8")
        for c, x in zip(channels, [rgb[0], rgb[1], rgb[2], ndvi]):
            v = x[np.isfinite(x)].astype(np.float64)
            acc[c][0] += v.sum()
            acc[c][1] += (v * v).sum()
            acc[c][2] += v.size
        uids, category = info[t.tile_id]
        rows[FOLDER[t.root]].append({
            "Tile_ID": sid, "centroid_lat": t.centroid_lat, "centroid_lon": t.centroid_lon,
            "TrainClass": t.kind, "RegionName": t.RegionName, "UIDs": uids, "Version": subset,
            "year": year, "track": "positive" if t.kind == "positive" else "hard_negative",
            "seed_rts_ids": t.seed_rts_ids, "seed_max_prob": t.seed_max_prob, "category": category,
            "region_value": t.region_value, "snapshot": (snapshot or {}).get("census", "")})

    counts = {}
    for folder, rs in rows.items():
        root = out / subset / folder
        md = pd.DataFrame(rs, columns=["Tile_ID", "centroid_lat", "centroid_lon", "TrainClass",
                                       "RegionName", "UIDs", "Version", "year", "track",
                                       "seed_rts_ids", "seed_max_prob", "category", "region_value",
                                       "snapshot"])
        root.mkdir(parents=True, exist_ok=True)
        md.to_csv(root / "metadata.csv", index=False)
        load_metadata(root / "metadata.csv")  # the loader's own schema check
        n = md["TrainClass"].value_counts()
        counts[folder] = {"positive": int(n.get("positive", 0)), "negative": int(n.get("negative", 0))}
        (root / "version.json").write_text(json.dumps({
            "subset": subset, "folder": folder, "year": year, "counts": counts[folder],
            "snapshot": snapshot or {}, "params": dataclasses.asdict(params),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **(provenance or {})}, indent=2), encoding="utf-8")

    if adjust_rows:
        adj = gpd.GeoDataFrame(adjust_rows, crs=3857).drop_duplicates("rts_id")
        adj.to_file(out / "adjust_list.gpkg", layer="polygons", driver="GPKG")
        win = active[active["tile_id"].isin(adj["tile_id"])][["tile_id", "rank", "geometry"]]
        win.to_file(out / "adjust_list.gpkg", layer="windows", driver="GPKG")
    if rework:
        for layer, gdf in zip(("windows", "labels"), rework_list(rework, census, reviews)):
            gdf.to_file(out / "rework_list.gpkg", layer=layer, driver="GPKG")

    drift = {}
    for c, (s, ss, n) in acc.items():
        if n:
            mean = s / n
            std = float(np.sqrt(max(ss / n - mean * mean, 0.0)))
            mu, sigma = ref[c]
            drift[c] = {"mean": mean, "std": std, "mean_shift_sigma": (mean - mu) / sigma,
                        "std_ratio": std / sigma}
    return {"counts": counts, "skipped": dict(skipped), "adjust_list": len({r["rts_id"] for r in adjust_rows}),
            "rework_list": len(rework), "drift": drift}


# --------------------------------------------------------------------------
# imagery, one reader per process (inference.tiles keeps per-process handle caches)
# --------------------------------------------------------------------------
_QUADS = _S2 = None


def _init_reader(quad_csv: str, s2_csv: str, rewrite: dict[str, str]) -> None:
    global _QUADS, _S2
    from inference.quad_index import load_quad_index
    from inference.s2_index import load_s2_index

    _QUADS, _S2 = load_quad_index(quad_csv), load_s2_index(s2_csv)
    for old, new in rewrite.items():  # buckets renamed since the index was built
        for idx in (_QUADS, _S2):
            idx["gcs_path"] = idx["gcs_path"].str.replace(old, new, regex=False)


def _read_pixels(bounds: tuple[float, float, float, float]):
    from inference.tiles import read_ndvi_tile, read_tile

    rgb, nodata = read_tile(bounds, _QUADS)
    return rgb, nodata, read_ndvi_tile(bounds, _S2)


def batched_map(ex, fn, items: list, batch: int = 64):
    """`ex.map` in order, with at most `batch` results waiting to be consumed.

    `Executor.map` submits everything at once and holds every finished result until it is
    consumed; when the readers outrun the writer that is tens of MB per second
    (the first 11,817-window run was killed for memory at 5,400 tiles).
    """
    for i in range(0, len(items), batch):
        yield from ex.map(fn, items[i:i + batch], chunksize=4)


REGISTRY = Path(__file__).resolve().parent.parent / "versions.yaml"


def check_registered(subset: str, kind: str, cfg: dict, registry: dict) -> None:
    """Refuse a subset name the registry does not hold open for this census (versions.yaml SCHEME 4).

    Raises:
        ValueError: the name is unregistered, already frozen, of another source or kind, or
            its `heldout_from` is not the subset whose splits the config's pool reads.
    """
    by_name = {s["name"]: s for s in registry.get("subsets", [])}
    entry = by_name.get(subset)
    if entry is None:
        raise ValueError(f"{subset} is not registered in versions.yaml — add its name there first")
    if "sha256" in entry:
        raise ValueError(f"{subset} is frozen (it has a sha256) — a fix is a new subset")
    if not subset.startswith(f"{cfg['source']}_{kind}_"):
        raise ValueError(f"{subset} is not a {kind!r} subset of this config's source "
                         f"{cfg['source']!r} — its name must start with {cfg['source']}_{kind}_")
    base = subset_root(registry, by_name[entry["heldout_from"]])
    if not cfg["pool"]["splits_yaml"].startswith(base):
        raise ValueError(f"{subset} heldout_from {entry['heldout_from']} ({base}) is not where "
                         f"pool.splits_yaml comes from ({cfg['pool']['splits_yaml']})")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--plan", required=True, type=Path, help="a mine_select.py output directory")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--subset", required=True, help="the subset's name, registered in versions.yaml")
    p.add_argument("--kind", required=True, choices=list(KINDS),
                   help="the subset's kind, as in its name: neg, pos_poly (reviewed per label) "
                        "or pos_tile (reviewed per tile)")
    p.add_argument("--limit", type=int, help="at most this many tiles (a pilot)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cache", type=Path, help="where gs:// inputs are copied (default <out>/../cache)")
    args = p.parse_args(argv)
    setup_logging()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    check_registered(args.subset, args.kind, cfg, yaml.safe_load(REGISTRY.read_text(encoding="utf-8")))
    params = mn.MiningParams(**(cfg.get("params") or {}))
    cache = args.cache or args.out.parent / "cache"
    billing = cfg.get("billing_project")
    if billing:
        os.environ.setdefault("GS_USER_PROJECT", billing)  # GDAL /vsigs/ on Requester Pays

    def loc(uri: str) -> Path:
        return localize(uri, cache, billing)

    def optional(uri: str | None) -> Path | None:
        try:
            return loc(uri) if uri else None
        except subprocess.CalledProcessError:
            logger.warning("not found (yet): %s", uri)
            return None

    census, census_record = load_census(cfg, loc)
    regions, heldout = load_regions(cfg, loc)
    pool = load_pool(cfg, loc)
    tiles = gpd.read_file(args.plan / "tiles.gpkg")

    # The per-label campaign feeds pos_poly only; the per-tile campaign feeds pos_tile.
    cat_cfg = (cfg.get("categorise") or {}) if args.kind == "pos_poly" else {}
    cat_manifest, cat_dir = optional(cat_cfg.get("manifest")), optional(cat_cfg.get("verdicts"))
    categories, cat_record = pd.Series(dtype=object), {}
    if cat_manifest is not None and cat_dir is not None:
        manifest, verdicts = pd.read_parquet(cat_manifest), read_verdicts(str(cat_dir))
        if len(verdicts):
            cat_record = mn.census_parity(manifest, verdicts)
            categories = categories_from(verdicts, manifest)
    logger.info("categorised: %s", cat_record.get("verdicts", "none yet"))
    adjusted_path = optional(cat_cfg.get("adjusted"))
    adjusted = gpd.read_file(adjusted_path).to_crs(3857) if adjusted_path else None
    if adjusted is not None:
        validate_edits(adjusted, census)
    reviews, drawn, review_record = None, None, {}
    if args.kind == "pos_tile":
        tr = cfg["tile_review"]
        manifest, verdicts = pd.read_parquet(loc(tr["manifest"])), read_verdicts(str(loc(tr["verdicts"])))
        reviews, drawn = {}, {}
        if len(verdicts):
            review_record = mn.census_parity(manifest, verdicts)
            reviews = tile_reviews_from(verdicts, manifest, tiles)
        reworked = optional(tr.get("reworked"))
        if reworked is not None:
            drawn = drawn_from(gpd.read_file(reworked, layer="windows"),
                               gpd.read_file(reworked, layer="labels"), tiles)
        logger.info("tile review: %s, %d tiles redrawn", review_record.get("verdicts", "none yet"),
                    len(drawn))

    stats = json.loads(loc(cfg["imagery"]["normalization_stats"]).read_text(encoding="utf-8"))
    rewrite = cfg["imagery"].get("path_rewrite") or {}
    quad_csv, s2_csv = str(loc(cfg["imagery"]["quad_index"])), str(loc(cfg["imagery"]["s2_index"]))
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        sha = "unknown"
    snapshot = {"census": census_record["snapshot"], "census_batches": len(census_record["batches"]),
                "categorise": cat_record.get("snapshot", ""),
                "tile_review": review_record.get("snapshot", ""), "plan": str(args.plan)}

    with ProcessPoolExecutor(args.workers, initializer=_init_reader,
                             initargs=(quad_csv, s2_csv, rewrite)) as ex:
        report = stage(tiles, census, categories, edits_from(adjusted), params,
                       lambda bl: batched_map(ex, _read_pixels, bl), args.out, args.subset,
                       KINDS[args.kind], cfg["year"], set(pool["Tile_ID"]), regions, heldout, stats,
                       snapshot=snapshot, provenance={"git_sha": sha, "config": str(args.config)},
                       limit=args.limit, reviews=reviews, drawn=drawn)
    report["snapshot"] = snapshot
    (args.out / args.subset / "stage_report.json").write_text(json.dumps(report, indent=2),
                                                              encoding="utf-8")
    logger.info("staged %s — skipped %s, adjust list %d, rework list %d, drift %s", report["counts"],
                report["skipped"], report["adjust_list"], report["rework_list"],
                {c: round(d["mean_shift_sigma"], 3) for c, d in report["drift"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
