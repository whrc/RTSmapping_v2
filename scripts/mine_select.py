"""Select: census verdicts → windows, categorisation queue, cross check, report.

Reads one year's review census and decides, by the rules of `data/mining.md`, which
windows become training tiles: hard negatives automatically, positive windows into the
per-tile review queue. Re-run whenever census batches land, passing the previous plan
with --previous so its windows stay fixed (§10).

Outputs (into --out):
    tiles.gpkg        every window (EPSG:3857): kind, root, seeds, rank, region, active
    queue.parquet     the per-tile review queue — input of build_review_manifest.py
    cross_check.csv   census verdicts on known slumps (§7)
    report.json       the census snapshot (§12), seeds and windows by outcome, per region

gs:// inputs are copied into --cache with `gcloud storage` (the buckets are Requester
Pays; `billing_project` in the config names the payer).

Spec: data/mining.md.

Usage:
    python scripts/mine_select.py --config configs/mining/2025q3_south.yaml \\
        --out /outputs/mining/D4.0/plan [--previous /outputs/mining/D4.0/plan_prev]

--restart-positives starts a new plan lineage from --previous: it keeps the negative windows
and the positive windows a pool root already holds, and places every other positive seed anew
(the 2026-12 switch from per-label to per-tile review, §10).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import mining as mn  # noqa: E402
from data.splits import load_metadata, load_splits_yaml  # noqa: E402
from scripts.build_review_manifest import CONTEXT_COLS  # noqa: E402
from scripts.merge_review_verdicts import merge_verdicts, read_verdicts  # noqa: E402
from utils.logging import setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

HELD_OUT_SPLITS = ("val_realistic", "val_balanced", "test_realistic")


def localize(uri: str, cache: Path, billing: str | None) -> Path:
    """A local path for `uri`; a gs:// object, or a prefix ending in '/', is copied into `cache`."""
    if not uri.startswith("gs://"):
        return Path(uri)
    dest = cache / uri[5:].rstrip("/")
    cmd = [shutil.which("gcloud") or "gcloud", "storage"]
    extra = ["--billing-project", billing] if billing else []
    if uri.endswith("/"):
        dest.mkdir(parents=True, exist_ok=True)
        subprocess.run(cmd + ["rsync", *extra, uri, str(dest)], check=True)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(cmd + ["cp", *extra, uri, str(dest)], check=True)
    return dest


def select(census: gpd.GeoDataFrame, regions: gpd.GeoDataFrame, heldout: set[str],
           pool: pd.DataFrame, params: mn.MiningParams, covered=None,
           known: gpd.GeoDataFrame | None = None, previous: gpd.GeoDataFrame | None = None,
           *, year: int) -> tuple[gpd.GeoDataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Decide the windows of one census snapshot (data/mining.md §3–§7, §9, §10).

    Args:
        census: every candidate polygon (EPSG:3857) with `rts_id`, `status`
            (`data.mining.census_status`), `max_prob` and the manifest context columns.
        regions: circumpolar_subregions.
        heldout: names of val and test regions.
        pool: metadata of every existing root (`Tile_ID`, `TrainClass`, `RegionName`).
        params: mining parameters.
        covered: `covered(ix, iy)` from `data.mining.quad_coverage`.
        known: known-slump polygons for the cross check, or None.
        previous: tiles.gpkg of an earlier plan, kept fixed.
        year: the census's imagery year; only pool tiles of that year take a window (§4).

    Returns:
        (tiles, queue, cross_check, report).
    """
    census = census.reset_index(drop=True).copy()
    census["region"] = mn.region_of_points(census.geometry.centroid, regions)
    fr = mn.false_rates(census[["region", "status"]], params)
    n_existing = pool.loc[pool["TrainClass"] == "positive", "RegionName"].value_counts().to_dict()

    blockers = census[["rts_id", "status", "geometry"]]
    cross = pd.DataFrame(columns=["rts_id", "status", "finding"])
    false_on_known = np.zeros(len(census), dtype=bool)
    if known is not None and len(known):
        known = known.to_crs(3857)
        decided = census[census["status"].isin(["rts", "false"])][["rts_id", "status", "geometry"]]
        hit = gpd.sjoin(decided, known[["geometry"]], predicate="intersects")
        hit = hit[~hit.index.duplicated()].sort_values("rts_id")
        cross = pd.DataFrame({"rts_id": hit["rts_id"].to_numpy(), "status": hit["status"].to_numpy(),
                              "finding": np.where(hit["status"] == "rts", "rts_on_known_slump",
                                                  "false_on_known_slump")})
        false_on_known[hit.index[hit["status"] == "false"]] = True
        # A known slump blocks negative windows exactly as an unreviewed polygon does.
        blockers = pd.concat([blockers, gpd.GeoDataFrame(
            {"rts_id": -1 - np.arange(len(known)), "status": "known_slump"},
            geometry=known.geometry.to_numpy(), crs=3857)], ignore_index=True)
    blockers = gpd.GeoDataFrame(blockers, geometry="geometry", crs=3857)

    pos = census[census["status"] == "rts"].copy()
    pos["v"] = mn.seed_priority(pos[["rts_id", "region", "max_prob"]], n_existing, fr)
    pos = pos.sort_values(["v", "max_prob", "rts_id"], ascending=[False, True, True])
    neg = census[(census["status"] == "false") & ~false_on_known]
    neg = neg.sort_values(["max_prob", "rts_id"], ascending=[False, True])
    ordered = pd.concat([pos.assign(kind="positive"), neg.assign(kind="negative")])
    seeds = ordered[["rts_id", "kind"]].join(ordered.geometry.bounds).reset_index(drop=True)

    fixed = None if previous is None else previous.sort_values("rank")[["tile_id", "ix", "iy", "kind"]]
    windows, outcomes = mn.place_windows(seeds, blockers, params, fixed=fixed, covered=covered,
                                         taken_ids=mn.taken_windows(pool["Tile_ID"], year))

    bounds = [mn.window_bounds(ix, iy) for ix, iy in zip(windows["ix"], windows["iy"])]
    tiles = gpd.GeoDataFrame(windows, geometry=[box(*b) for b in bounds], crs=3857)
    tiles["active"], tiles["reason"] = True, ""
    # §10: an earlier negative window must still hold nothing but false polygons. Census
    # polygons are traced on the same pixel grid, so many touch a window edge without a pixel
    # inside: only a positive-area overlap counts.
    for i in range(0 if fixed is None else len(fixed)):  # fixed windows hold ranks 0..F-1
        if tiles.at[i, "kind"] != "negative":
            continue
        win = tiles.geometry.iloc[i]
        inside = census.iloc[census.sindex.query(win, predicate="intersects")]
        inside = inside[inside["status"] != "false"]
        if (inside.geometry.intersection(win).area > 0).any():
            tiles.loc[i, ["active", "reason"]] = [False, "impure"]

    tiles["root"] = np.where(mn.touches_regions(bounds, regions, heldout), "holdout", "delta")
    lonlat = [mn.centre_lonlat(ix, iy) for ix, iy in zip(tiles["ix"], tiles["iy"])]
    tiles["centroid_lon"] = [c[0] for c in lonlat]
    tiles["centroid_lat"] = [c[1] for c in lonlat]
    tiles["RegionName"] = mn.region_of_points(tiles.geometry.centroid, regions)
    max_prob = census.set_index("rts_id")["max_prob"]
    v = pos.set_index("rts_id")["v"]
    tiles["seed_max_prob"] = [float(max_prob.reindex(s).max()) if s else np.nan
                              for s in tiles["seed_rts_ids"]]
    tiles["region_value"] = [float(v.get(s[0], np.nan)) if s else np.nan for s in tiles["seed_rts_ids"]]
    tiles["seed_rts_ids"] = [",".join(map(str, s)) for s in tiles["seed_rts_ids"]]

    # The per-tile review queue (§6, §8): every active positive window that holds an rts
    # polygon and that no root holds yet, in rank order. The review machinery keys its items
    # by an integer `rts_id`; for a tile that is its plan rank, fixed within a plan lineage (§10).
    open_pos = tiles[(tiles["kind"] == "positive") & tiles["active"] & (tiles["seed_rts_ids"] != "")
                     & ~tiles["tile_id"].isin(mn.taken_windows(pool["Tile_ID"], year))]
    open_pos = open_pos.sort_values("rank")
    queue = pd.DataFrame({
        "rts_id": open_pos["rank"].to_numpy(), "tile_id": open_pos["tile_id"].to_numpy(),
        "rank": open_pos["rank"].to_numpy(), "max_prob": open_pos["seed_max_prob"].to_numpy(),
        "conf_class": "tile", "area_m2": mn.TILE_M ** 2,
        "centroid_lat": open_pos["centroid_lat"].to_numpy(),
        "centroid_lon": open_pos["centroid_lon"].to_numpy()})[["rts_id", "tile_id", "rank"] + CONTEXT_COLS]

    report = _report(census, tiles, outcomes, seeds, int(false_on_known.sum()), queue, n_existing,
                     fr, params)
    return tiles, queue, cross, report


def restart_positives(previous: gpd.GeoDataFrame, pool: pd.DataFrame, year: int) -> gpd.GeoDataFrame:
    """The windows of an earlier plan that a new plan lineage keeps (§10).

    Negative windows, and positive windows a pool root already holds for this imagery year.
    Every other positive window was never judged as a tile, so its seeds are placed anew.
    """
    staged = previous["tile_id"].isin(mn.taken_windows(pool["Tile_ID"], year))
    keep = (previous["kind"] == "negative") | staged
    logger.info("restart: %d of %d previous positive windows are staged and stay; %d are placed anew",
                int((staged & (previous["kind"] == "positive")).sum()),
                int((previous["kind"] == "positive").sum()), int((~keep).sum()))
    return previous[keep]


def _report(census, tiles, outcomes, seeds, n_known, queue, n_existing, fr, params) -> dict:
    """Facts about one selection: seeds and windows by outcome, and per region."""
    out = outcomes.merge(seeds[["rts_id", "kind"]], on="rts_id")
    by_seed = {k: {o: int(n) for o, n in g["outcome"].value_counts().items()}
               for k, g in out.groupby("kind")}
    by_seed.setdefault("negative", {})["known_slump"] = n_known
    act = tiles[tiles["active"]]
    windows = {"active": {k: {r: int(n) for r, n in g["root"].value_counts().items()}
                          for k, g in act.groupby("kind")},
               "retired": {r: int(n) for r, n in tiles.loc[~tiles["active"], "reason"].value_counts().items()}}
    per = []
    for region in sorted(set(census["region"]) | set(tiles["RegionName"])):
        c = census[census["region"] == region]["status"]
        t = act[act["RegionName"] == region]["kind"]
        per.append({"region": region, "existing_positive_tiles": int(n_existing.get(region, 0)),
                    "census_rts": int((c == "rts").sum()), "census_false": int((c == "false").sum()),
                    "false_rate": round(float(fr[region]), 4),
                    "positive_windows": int((t == "positive").sum()),
                    "negative_windows": int((t == "negative").sum())})
    return {"seeds": by_seed, "windows": windows, "queue_items": int(len(queue)),
            "regions": per, "params": dataclasses.asdict(params)}


def load_census(cfg: dict, loc) -> tuple[gpd.GeoDataFrame, dict]:
    """Candidates with their census status, after the parity check against the VM's record."""
    manifest = pd.read_parquet(loc(cfg["census"]["manifest"]))
    verdicts = read_verdicts(str(loc(cfg["census"]["verdicts"])))
    record = mn.census_parity(manifest, verdicts)
    logger.info("census: %d batches, %d polygons decided %s", len(record["batches"]),
                record["items_done"], record["verdicts"])
    census = gpd.read_file(loc(cfg["census"]["candidates"])).to_crs(3857)
    census["status"] = mn.census_status(census["rts_id"], merge_verdicts(verdicts, manifest)).to_numpy()
    return census, record


def load_regions(cfg: dict, loc) -> tuple[gpd.GeoDataFrame, set[str]]:
    """Regions and the names of the held-out (val and test) ones."""
    regions = gpd.read_file(loc(cfg["pool"]["regions_geojson"]))
    splits = load_splits_yaml(loc(cfg["pool"]["splits_yaml"]))
    return regions, {r for k in HELD_OUT_SPLITS for r in splits.get(k, [])}


def load_pool(cfg: dict, loc) -> pd.DataFrame:
    """metadata.csv of every existing root."""
    return pd.concat([load_metadata(loc(f"{r.rstrip('/')}/metadata.csv")) for r in cfg["pool"]["roots"]],
                     ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--previous", type=Path, help="an earlier plan directory; its windows stay fixed")
    p.add_argument("--restart-positives", action="store_true",
                   help="keep from --previous only negative windows and staged positive windows")
    p.add_argument("--cache", type=Path, help="where gs:// inputs are copied (default <out>/../cache)")
    args = p.parse_args(argv)
    setup_logging()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    params = mn.MiningParams(**(cfg.get("params") or {}))
    cache = args.cache or args.out.parent / "cache"

    def loc(uri: str) -> Path:
        return localize(uri, cache, cfg.get("billing_project"))

    census, census_record = load_census(cfg, loc)
    regions, heldout = load_regions(cfg, loc)
    pool = load_pool(cfg, loc)
    covered = mn.quad_coverage(pd.read_csv(loc(cfg["imagery"]["quad_index"]), usecols=["x", "y"]))
    known_paths = cfg.get("known_slumps") or []
    known = (pd.concat([gpd.read_file(loc(k)).to_crs(3857)[["geometry"]] for k in known_paths],
                       ignore_index=True) if known_paths else None)
    if known is None:
        logger.warning("no known_slumps given — the cross check (§7) is skipped")
    previous = gpd.read_file(args.previous / "tiles.gpkg") if args.previous else None
    if previous is not None and args.restart_positives:
        previous = restart_positives(previous, pool, cfg["year"])

    tiles, queue, cross, report = select(census, regions, heldout, pool, params, covered=covered,
                                         known=known, previous=previous, year=cfg["year"])
    report = {"source": cfg["source"], "year": cfg["year"], "census": census_record,
              "previous": str(args.previous) if args.previous else None,
              "restart_positives": bool(args.restart_positives), **report}

    args.out.mkdir(parents=True, exist_ok=True)
    tiles.to_file(args.out / "tiles.gpkg", driver="GPKG")
    queue.to_parquet(args.out / "queue.parquet", index=False)
    cross.to_csv(args.out / "cross_check.csv", index=False)
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("plan %s: windows %s, retired %s, queue %d items", args.out,
                report["windows"]["active"], report["windows"]["retired"], len(queue))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
