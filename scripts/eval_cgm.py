"""Score the `cgm` test: E1 and E2 of docs/cgm.md §6, in the order that §7 fixes.

E1 is Val-Realistic: false-positive objects per 1,000 tiles, read where a run reaches the
control's object recall. E2 is the reviewed polygons of the 2025 map in the val regions: the
highest probability a run gives inside each polygon, and the AUROC of that score, `rts`
against `false`. Every run is read the same way: temperature 1, no test-time augmentation.

    # 1. The E2 polygons. Any machine with geopandas.
    python scripts/eval_cgm.py polygons --verdicts review_verdicts.csv \
        --attrs south_rts_attributes.parquet --outlines south_rts_candidates.gpkg \
        --regions domain/circumpolar_subregions.geojson --splits splits.yaml --out e2_polygons.gpkg
    # 2. The raw scores of one or more runs. Training image, one GPU.
    python scripts/eval_cgm.py score --run ctrl42=/outputs/D1.0/runs/<name> [--run ...] \
        --polygons e2_polygons.gpkg --dir /outputs/D1.0/cgm_eval
    # 3. The control: its operating point, the spread over its seeds, the thresholds of the screen.
    python scripts/eval_cgm.py control --runs ctrl42 ctrl43 ctrl44 --polygons e2_polygons.gpkg \
        --dir /outputs/D1.0/cgm_eval
    # 4. The `cgm` runs, only after the result of step 3 stands in docs/cgm.md.
    python scripts/eval_cgm.py arm --runs cgm_max_seed42 cgm_avg_seed42 --polygons e2_polygons.gpkg \
        --dir /outputs/D1.0/cgm_eval
    #    For a `tile_filter` run (docs/tile_filter.md) step 2 also writes tile_<name>.csv, the tile score of each
    #    polygon's tile, and step 5 gives the tile score of each val tile.
    # 5. The gate check of docs/cgm.md §8.2, also only after step 3. Training image, one GPU.
    python scripts/eval_cgm.py gate --run cgm_max=/outputs/D1.0/runs/<name> --dir /outputs/D1.0/cgm_eval
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from rasterio import features
from rasterio.transform import from_bounds
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.label_cleaning import apply_min_mapping_unit  # noqa: E402
from data.mining import TILE_PX, window_bounds  # noqa: E402
from inference.quad_index import RESOLUTION_M, WORLD_MIN  # noqa: E402
from scripts.diag_fp_census import assign_split  # noqa: E402
from utils.logging import setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

FIRM = ("rts", "false")
Bounds = tuple[float, float, float, float]


# --------------------------------------------------------------------------
# E2: the polygons
# --------------------------------------------------------------------------
def centred_window(bounds: Bounds) -> Bounds:
    """The 512 px window of the tile grid whose centre is nearest the centre of ``bounds``."""
    cx, cy = (bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2
    ix = round((cx - WORLD_MIN) / RESOLUTION_M) - TILE_PX // 2
    iy = round((cy - WORLD_MIN) / RESOLUTION_M) - TILE_PX // 2
    return window_bounds(ix, iy)


def e2_polygons(verdicts: pd.DataFrame, attrs: pd.DataFrame, outlines: gpd.GeoDataFrame,
                regions: str | Path, splits: str | Path) -> gpd.GeoDataFrame:
    """The reviewed polygons of the val regions with a firm verdict, each with its window.

    Args:
        verdicts: ``rts_id`` and ``qc_verdict`` (rts, false or unsure).
        attrs: ``rts_id``, ``centroid_lon``, ``centroid_lat`` and ``max_prob``.
        outlines: ``rts_id`` and the outline, in EPSG:3857.
        regions: the ecoregion polygons (``ECO_NAME``).
        splits: ``splits.yaml`` of the data version under test.

    Returns:
        One row per polygon: ``rts_id``, ``qc_verdict``, ``region``, ``max_prob`` (the map's
        own), the window ``minx, miny, maxx, maxy`` and ``clipped`` (the outline leaves it).
    """
    df = verdicts.merge(attrs, on="rts_id", how="left", validate="one_to_one").reset_index(drop=True)
    df = assign_split(df, regions, splits)
    df = df[(df["split"] == "val_realistic") & df["qc_verdict"].isin(FIRM)]
    out = outlines[["rts_id", "geometry"]].merge(
        df[["rts_id", "qc_verdict", "region", "max_prob"]], on="rts_id", how="inner", validate="one_to_one")
    b = out.geometry.bounds.to_numpy()
    win = np.array([centred_window(tuple(row)) for row in b]).reshape(-1, 4)
    for i, col in enumerate(("minx", "miny", "maxx", "maxy")):
        out[col] = win[:, i]
    out["clipped"] = ((b[:, 0] < win[:, 0]) | (b[:, 1] < win[:, 1])
                      | (b[:, 2] > win[:, 2]) | (b[:, 3] > win[:, 3]))
    return out.sort_values("rts_id").reset_index(drop=True)


def inside_mask(geom, bounds: Bounds, size: int = TILE_PX) -> np.ndarray:
    """Pixels of the window that the outline touches (bool, ``size`` x ``size``).

    Every touched pixel counts, so that a sliver narrower than a pixel still has one.
    """
    return features.rasterize([(geom, 1)], out_shape=(size, size), fill=0, dtype="uint8",
                              transform=from_bounds(*bounds, size, size), all_touched=True).astype(bool)


# --------------------------------------------------------------------------
# E2: the figures
# --------------------------------------------------------------------------
def auroc(score: np.ndarray, real: np.ndarray) -> float:
    """The chance that a real polygon scores above a false one (ties count half); NaN if a class is empty."""
    score, real = np.asarray(score, dtype=float), np.asarray(real, dtype=bool)
    n_pos, n_neg = int(real.sum()), int((~real).sum())
    if not n_pos or not n_neg:
        return float("nan")
    return float((rankdata(score)[real].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def e2_figures(table: pd.DataFrame, col: str, primary: str) -> dict:
    """AUROC of ``col``, `rts` against `false`: in the primary region, in each region, and pooled.

    ``within_region`` counts only pairs of one real and one false polygon from the same region
    (docs/cgm.md §3.2): a score that only knows the region gains nothing there.
    """
    t = table[table[col].notna()]
    by, num, den = {}, 0.0, 0.0
    for region, g in t.groupby("region"):
        real = (g["qc_verdict"] == "rts").to_numpy()
        a, pairs = auroc(g[col].to_numpy(), real), float(real.sum() * (~real).sum())
        by[region] = {"auroc": a, "rts": int(real.sum()), "false": int((~real).sum())}
        if pairs:
            num, den = num + pairs * a, den + pairs
    return {"primary": by[primary]["auroc"] if primary in by else float("nan"),
            "within_region": num / den if den else float("nan"),
            "pooled": auroc(t[col].to_numpy(), (t["qc_verdict"] == "rts").to_numpy()),
            "by_region": by, "not_scored": int(table[col].isna().sum())}


def hard_val_regions(table: pd.DataFrame, min_false_rate: float, min_polygons: int) -> list[str]:
    """Val regions in which most reviewed polygons are false. Used to report, never as an input."""
    g = (table["qc_verdict"] == "false").groupby(table["region"]).agg(["size", "mean"])
    return sorted(g.index[(g["size"] >= min_polygons) & (g["mean"] >= min_false_rate)])


def equal_treatment(table: pd.DataFrame, control: str, arm: str, control_thr: float,
                    hard: list[str]) -> dict:
    """The real RTS of hard val regions that each model keeps (docs/cgm.md §6).

    The control keeps a polygon whose score reaches its own val-tuned threshold. The arm is read
    at the threshold that keeps as many of the real E2 polygons as the control keeps.
    """
    t = table[table[control].notna() & table[arm].notna()]
    real = (t["qc_verdict"] == "rts").to_numpy()
    kept_c = t[control].to_numpy() >= control_thr
    n_keep = int(kept_c[real].sum())
    ranked = np.sort(t[arm].to_numpy()[real])[::-1]
    arm_thr = float(ranked[n_keep - 1]) if n_keep else float("inf")
    kept_a = t[arm].to_numpy() >= arm_thr
    in_hard = real & t["region"].isin(hard).to_numpy()
    return {"hard_regions": hard, "control_threshold": control_thr, "arm_threshold": arm_thr,
            "real_kept": n_keep, "real": int(real.sum()), "hard_real": int(in_hard.sum()),
            "control_keeps": int((kept_c & in_hard).sum()), "arm_keeps": int((kept_a & in_hard).sum()),
            "lost_by_arm_kept_by_control": sorted(int(i) for i in t["rts_id"].to_numpy()[in_hard & kept_c & ~kept_a])}


# --------------------------------------------------------------------------
# E1: objects on Val-Realistic
# --------------------------------------------------------------------------
def recall(row: dict) -> float:
    """Object recall of one grid row, from its counts."""
    found = row["obj_tp"] + row["obj_fn"]
    return row["obj_tp"] / found if found else 0.0


def tuned_point(rows: list[dict], precision_floor: float) -> dict:
    """The control's point: the best object F1 among cells with at least ``precision_floor`` pixel precision.

    The rule of scripts/tune_object_operating_point.py; of equal cells the first in grid order wins.
    """
    feasible = [r for r in rows if r["pixel_precision"] >= precision_floor]
    if not feasible:
        raise ValueError(f"no grid cell reaches pixel precision {precision_floor}")
    return max(feasible, key=lambda r: r["obj_f1"])


def at_recall(rows: list[dict], target: float) -> dict | None:
    """The row with the highest threshold whose object recall reaches ``target``; None if no row does.

    Recall moves in steps of one object and need not fall evenly with the threshold, so "equal"
    recall is read as "at least the control's": the run is never read below the control's recall.
    """
    reached = [r for r in rows if recall(r) >= target - 1e-12]
    return max(reached, key=lambda r: r["threshold"]) if reached else None


def e1_rows(npz: Path, thresholds: list[float], min_blobs: list[int], morphs: list[int],
            mmu_px: int, ignore_index: int, iou_thr: float) -> tuple[list[dict], int]:
    """Object counts of one run's cached Val-Realistic probabilities over a grid.

    Returns:
        The rows of ``evaluate_grid`` and the number of tiles.
    """
    from scripts.tune_object_operating_point import evaluate_grid  # imports torch

    z = np.load(npz)
    labels = np.stack([apply_min_mapping_unit(lab, mmu_px, ignore_index=ignore_index) for lab in z["labels"]])
    rows = evaluate_grid(z["probs"], labels, ignore_index, iou_thr, thresholds, min_blobs, morphs)
    return rows, len(labels)


def e1_at_control_recall(npz: Path, point: dict, cfg: dict, meta: dict) -> dict | None:
    """One run read where it reaches the control's recall, at the control's blob and closing settings."""
    step = cfg["match_step"]
    fine = [round(k * step, 4) for k in range(1, int(round(1 / step)))]
    rows, n_tiles = e1_rows(npz, fine, [point["min_blob_size"]], [point["morph_close_radius"]],
                            cfg["mmu_px"], meta["ignore_index"], meta["iou_thr"])
    row = at_recall(rows, point["recall"])
    if row is None:
        return None
    return {"threshold": row["threshold"], "recall": recall(row), "obj_fp": row["obj_fp"],
            "obj_tp": row["obj_tp"], "obj_fn": row["obj_fn"], "fp_per_1000": 1000.0 * row["obj_fp"] / n_tiles}


# --------------------------------------------------------------------------
# the screen (docs/cgm.md §6)
# --------------------------------------------------------------------------
def screen_targets(e2_primary: list[float], fp_per_1000: list[float], e2_lock_floor: float) -> dict:
    """Half the lock targets, from the spread over the control's seeds (docs/cgm.md §6).

    The lock asks for an E2 gain of max(floor, 2 x paired SE) and an E1 drop of 2 sigma. The
    paired SE of the lock's three pairs does not exist at the screen, so the control's spread
    stands in: two runs that differ only by seed differ by sqrt(2) x sigma, and the mean of three
    such differences has SE sqrt(2/3) x sigma.
    """
    sigma_e2 = float(np.std(e2_primary, ddof=1))
    sigma_fp = float(np.std(fp_per_1000, ddof=1))
    return {"sigma_e2": sigma_e2, "sigma_fp": sigma_fp,
            "e2_gain_needed": 0.5 * max(e2_lock_floor, 2 * math.sqrt(2 / 3) * sigma_e2),
            "fp_drop_needed": sigma_fp}


def screen(d_e2: float, d_fp: float | None, targets: dict) -> dict:
    """Does one arm pass the screen? ``d_fp`` is None if the arm never reaches the control's recall."""
    e2_ok = bool(d_e2 > 0 and d_e2 >= targets["e2_gain_needed"])
    fp_ok = bool(d_fp is not None and d_fp < 0 and -d_fp >= targets["fp_drop_needed"])
    return {"e2_passes": e2_ok, "e1_passes": fp_ok, "passes": e2_ok and fp_ok}


# --------------------------------------------------------------------------
# the gate check (docs/cgm.md §8.2)
# --------------------------------------------------------------------------
def gate_summary(gate: np.ndarray, n_pos: np.ndarray, min_pos_px: int) -> dict:
    """The gate values of the positive tiles (any RTS pixel) and of the negative tiles (none).

    Args:
        gate: σ(z) of each tile.
        n_pos: RTS pixels in each tile's label.
        min_pos_px: the tile loss skips a positive tile with fewer RTS pixels than this.

    Returns:
        For each kind of tile: its count, how many have a gate value below 0.5 and below 0.1,
        and five quantiles; for the positive tiles also how many the tile loss skips.
    """
    out = {}
    for kind, sel in (("positive", n_pos >= 1), ("negative", n_pos == 0)):
        g = gate[sel]
        out[kind] = {"n": int(sel.sum()), "below_0.5": int((g < 0.5).sum()), "below_0.1": int((g < 0.1).sum()),
                     "quantiles": {str(q): float(np.quantile(g, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
                     if len(g) else {}}
    out["positive"]["skipped_by_tile_loss"] = int(((n_pos >= 1) & (n_pos < min_pos_px)).sum())
    return out


def gate_pass(model, loader, cfg: dict, device) -> tuple[dict, pd.DataFrame]:
    """One pass over ``loader``: the validation metrics of the model's output and, for a `cgm`
    model, of its output with the gate taken away from all tiles or from the positive tiles.

    Args:
        model: A model from ``build_model``, in eval mode.
        loader: Batches with ``image``, ``label`` and ``tile_id``, as the validation loader gives.
        cfg: The run's config (label ignore index, the metrics block, the precision).
        device: Where the model is.

    Returns:
        ``(metrics, tiles)``. ``metrics["output"]`` is what training validation reports. For a
        `cgm` model there are two more readings of the same pass. ``metrics["before_gate"]``
        is the dense output, so no tile has a gate. ``metrics["gate_open_on_positive_tiles"]``
        is the dense output on the tiles with an RTS pixel in the label and the gated output
        on the others, so the gate acts only where it should close. ``tiles`` has one row
        per tile: ``tile_id``, ``n_pos_px``, ``gate``. For a plain model ``tiles`` is empty.
        A `tile_filter` model has the output only, and ``gate`` is its tile score, which gates nothing.
    """
    import torch

    from inference.predictor import _autocast
    from models.segmentation import ExistenceGate, TileWiseFilter, gate_logits
    from training.metrics import ValidationAccumulator

    gated, scored = isinstance(model, ExistenceGate), isinstance(model, TileWiseFilter)
    acc = {"output": ValidationAccumulator(cfg)}
    if gated:
        acc["before_gate"] = ValidationAccumulator(cfg)
        acc["gate_open_on_positive_tiles"] = ValidationAccumulator(cfg)
    rows: list[tuple] = []
    with torch.no_grad():
        for batch in loader:
            images, labels = batch["image"].to(device), batch["label"].to(device)
            with _autocast(cfg["training"]["precision"], device):
                if gated:  # the two steps of ExistenceGate.forward, with the dense logits kept
                    dense, z = model.base(images)
                    logits = gate_logits(dense, z)
                else:
                    logits = model(images)
                    z = model.last_tile_logit if scored else None
            acc["output"].update(logits.float(), labels, batch["tile_id"])
            n_pos = (labels == 1).flatten(1).sum(dim=1)
            if gated:
                opened = torch.where((n_pos > 0)[:, None, None, None], dense.float(), logits.float())
                acc["before_gate"].update(dense.float(), labels, batch["tile_id"])
                acc["gate_open_on_positive_tiles"].update(opened, labels, batch["tile_id"])
            if gated or scored:
                rows += zip(batch["tile_id"], n_pos.tolist(), torch.sigmoid(z.float()).reshape(-1).tolist())
    metrics = {k: a.compute() for k, a in acc.items()}
    return metrics, pd.DataFrame(rows, columns=["tile_id", "n_pos_px", "gate"])


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------
def _load_cfg(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _table(polygons: str, directory: Path, runs: list[str]) -> pd.DataFrame:
    """The polygon table with one score column per run."""
    table = pd.DataFrame(gpd.read_file(polygons, ignore_geometry=True))
    for name in runs:
        s = pd.read_csv(directory / f"e2_{name}.csv").rename(columns={"score": name})
        table = table.merge(s, on="rts_id", how="left", validate="one_to_one")
    return table


def _polygons(args: argparse.Namespace) -> None:
    outlines = gpd.read_file(args.outlines, columns=["rts_id"])
    if outlines.crs is None or outlines.crs.to_epsg() != 3857:
        raise ValueError(f"{args.outlines}: outlines must be in EPSG:3857, got {outlines.crs}")
    attrs = pd.read_parquet(args.attrs, columns=["rts_id", "centroid_lon", "centroid_lat", "max_prob"])
    out = e2_polygons(pd.read_csv(args.verdicts), attrs, outlines, args.regions, args.splits)
    out.to_file(args.out, driver="GPKG")
    cfg = _load_cfg(args.config)
    counts = out.groupby(["region", "qc_verdict"]).size().unstack(fill_value=0)
    logger.info("E2: %d polygons (%d clipped by their window)\n%s", len(out), int(out["clipped"].sum()), counts)
    fig = e2_figures(pd.DataFrame(out.drop(columns="geometry")), "max_prob", cfg["primary_region"])
    logger.info("the map's own max_prob on them: AUROC %.4f in %s, %.4f within region, %.4f pooled",
                fig["primary"], cfg["primary_region"], fig["within_region"], fig["pooled"])
    logger.info("hard val regions: %s", hard_val_regions(out, **cfg["hard_region"]))


def _local_copy(uri: str, cache: Path, billing: str | None) -> Path:
    """``uri`` as a local file: the copy already in ``cache``, or a fresh one (needs gcloud)."""
    from scripts.mine_select import localize

    dest = cache / uri[5:] if uri.startswith("gs://") else Path(uri)
    return dest if dest.exists() else localize(uri, cache, billing)


def _score(args: argparse.Namespace) -> None:
    import torch

    from data.normalization import load_stats
    from inference.predictor import predict_probs
    from inference.quad_index import load_quad_index
    from inference.runner import _collate, _make_loader
    from inference.s2_index import load_s2_index
    from inference.tiles import InferenceTileDataset
    from models.segmentation import TileWiseFilter
    from scripts.calibrate import load_checkpoint
    from scripts.tune_object_operating_point import collect_ensemble_probs
    from utils.config import load_config

    cfg, out = _load_cfg(args.config), Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)
    mining = _load_cfg(args.mining_config)
    billing = mining.get("billing_project")
    if billing:  # before any loader starts a worker: the workers read the Requester Pays bucket
        os.environ.setdefault("GS_USER_PROJECT", billing)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = dict(r.split("=", 1) for r in args.run)
    cfgs = {n: load_config(Path(d) / "config.yaml") for n, d in runs.items()}
    first = next(iter(cfgs.values()))
    for name, c in cfgs.items():
        same = (c["channels"] == first["channels"]
                and c["data"]["normalization_stats_path"] == first["data"]["normalization_stats_path"])
        if not same:
            raise ValueError(f"{name}: its input channels or normalisation differ from the first run's")
    # weights come from the checkpoint, so the ImageNet download of `pretrained` is not needed
    build = {n: {**c, "model": {**c["model"], "pretrained": False}} for n, c in cfgs.items()}
    ckpt = {n: str(Path(d) / "checkpoints" / "best_deployment.pth") for n, d in runs.items()}
    precision = first["training"]["precision"]

    # E1: the Val-Realistic probability maps of each run, kept for the object counts.
    for name in runs:
        tids, probs, labels = collect_ensemble_probs({name: ckpt[name]}, build[name], device,
                                                     tta="none", temperature=1.0, precision=precision)
        np.savez(out / f"e1_{name}.npz", tids=np.array(tids), probs=probs, labels=labels.astype(np.uint8))
        summary = json.loads((Path(runs[name]) / "run_summary.json").read_text(encoding="utf-8"))
        meta = {"run_dir": runs[name], "status": summary.get("status"),
                "best_smoothed": summary.get("best_smoothed"), "n_val_tiles": len(tids),
                "ignore_index": int(cfgs[name]["data"]["label_ignore_index"]),
                "iou_thr": float(cfgs[name]["metrics"]["object_iou_threshold"])}
        (out / f"run_{name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        logger.info("E1 %s: %d val tiles cached", name, len(tids))

    # E2: one tile per polygon, read as the inference pipeline reads it; every run sees the same batch.
    cache = Path(args.cache) if args.cache else out / "cache"
    quads = load_quad_index(_local_copy(mining["imagery"]["quad_index"], cache, billing))
    s2 = load_s2_index(_local_copy(mining["imagery"]["s2_index"], cache, billing))
    for old, new in (mining["imagery"].get("path_rewrite") or {}).items():
        for idx in (quads, s2):
            idx["gcs_path"] = idx["gcs_path"].str.replace(old, new, regex=False)
    polygons = gpd.read_file(args.polygons)
    if args.limit:
        polygons = polygons.head(args.limit)
    geoms = dict(zip(polygons["rts_id"].astype(int), polygons.geometry))
    tiles = polygons[["rts_id", "minx", "miny", "maxx", "maxy"]].rename(columns={"rts_id": "tile_id"})
    dataset = InferenceTileDataset(pd.DataFrame(tiles), quads, load_stats(first["data"]["normalization_stats_path"]),
                                   s2_index=s2, extra_bands=first["channels"].get("extra") or None)
    loader = _make_loader(dataset, cfg["batch_size"], cfg["num_workers"], _collate)
    models = {n: load_checkpoint(build[n], ckpt[n], device) for n in runs}
    scores: dict[str, dict[int, float]] = {n: {} for n in runs}
    tile_logits: dict[str, dict[int, float]] = {n: {} for n, m in models.items() if isinstance(m, TileWiseFilter)}
    with torch.no_grad():
        for batch in loader:
            ids = [int(t) for t in batch["tile_id"]]
            masks = [inside_mask(geoms[t], batch["bounds"][i]) & ~batch["nodata_mask"][i]
                     for i, t in enumerate(ids)]
            images = batch["image"].to(device)
            for name, model in models.items():
                probs = predict_probs(model, images, temperature=1.0, tta="none",
                                      precision=precision).cpu().numpy()
                if name in tile_logits:  # of the forward pass that predict_probs just made (no TTA)
                    tile_logits[name].update(zip(ids, model.last_tile_logit.float().reshape(-1).tolist()))
                for i, t in enumerate(ids):
                    scores[name][t] = float(probs[i][masks[i]].max()) if masks[i].any() else float("nan")
    for name in runs:
        s = pd.Series(scores[name], name="score").rename_axis("rts_id").sort_index()
        s.to_csv(out / f"e2_{name}.csv")
        logger.info("E2 %s: %d polygons scored, %d with no imagery inside", name, len(s), int(s.isna().sum()))
    for name, by_id in tile_logits.items():
        pd.Series(by_id, name="tile_logit").rename_axis("rts_id").sort_index().to_csv(out / f"tile_{name}.csv")


def _control(args: argparse.Namespace) -> None:
    cfg, d = _load_cfg(args.config), Path(args.dir)
    names, first = args.runs, args.runs[0]
    meta = {n: json.loads((d / f"run_{n}.json").read_text(encoding="utf-8")) for n in names}
    grid = cfg["grid"]
    rows, n_tiles = e1_rows(d / f"e1_{first}.npz", grid["thresholds"], grid["min_blobs"], grid["morph_radii"],
                            cfg["mmu_px"], meta[first]["ignore_index"], meta[first]["iou_thr"])
    point = dict(tuned_point(rows, cfg["precision_floor"]))
    point["recall"] = recall(point)
    e1 = {n: e1_at_control_recall(d / f"e1_{n}.npz", point, cfg, meta[n]) for n in names}
    short = [n for n in names if e1[n] is None]
    if short:
        raise RuntimeError(f"{short} never reach the recall of {first} ({point['recall']:.4f}): "
                           "the spread over seeds cannot be read this way")
    table = _table(args.polygons, d, names)
    e2 = {n: e2_figures(table, n, cfg["primary_region"]) for n in names}
    targets = screen_targets([e2[n]["primary"] for n in names], [e1[n]["fp_per_1000"] for n in names],
                             cfg["e2_lock_floor"])
    result = {"runs": names, "n_val_tiles": n_tiles, "point": point, "e1": e1, "e2": e2,
              "map_max_prob": e2_figures(table, "max_prob", cfg["primary_region"]),
              "pr_auc_best_smoothed": {n: meta[n]["best_smoothed"] for n in names},
              "targets": targets, "config": cfg}
    (d / "control.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = [f"control point ({first}): threshold {point['threshold']}, min blob {point['min_blob_size']}, "
             f"closing {point['morph_close_radius']}; object recall {point['recall']:.4f}, "
             f"pixel precision {point['pixel_precision']:.4f}, object F1 {point['obj_f1']:.4f}",
             "| run | E1 FP objects per 1,000 tiles | at threshold | E2 AUROC, primary | E2 within region | PR-AUC |",
             "|---|---:|---:|---:|---:|---:|"]
    lines += [f"| {n} | {e1[n]['fp_per_1000']:.2f} | {e1[n]['threshold']:.2f} | {e2[n]['primary']:.4f} | "
              f"{e2[n]['within_region']:.4f} | {meta[n]['best_smoothed']:.4f} |" for n in names]
    lines.append(f"sigma: E1 {targets['sigma_fp']:.2f} FP objects per 1,000 tiles, E2 {targets['sigma_e2']:.4f}. "
                 f"Screen: E2 gain of at least {targets['e2_gain_needed']:.4f} and an E1 drop of at least "
                 f"{targets['fp_drop_needed']:.2f}.")
    logger.info("\n%s", "\n".join(lines))


def _arm(args: argparse.Namespace) -> None:
    cfg, d = _load_cfg(args.config), Path(args.dir)
    control = json.loads((d / "control.json").read_text(encoding="utf-8"))
    first, point, targets = control["runs"][0], control["point"], control["targets"]
    table = _table(args.polygons, d, [first] + args.runs)
    hard = hard_val_regions(table, **cfg["hard_region"])
    lines = ["| run | E1 FP objects per 1,000 tiles | change | E2 AUROC, primary | change | E2 within region | "
             "PR-AUC | screen |", "|---|---:|---:|---:|---:|---:|---:|---|"]
    for name in args.runs:
        meta = json.loads((d / f"run_{name}.json").read_text(encoding="utf-8"))
        e1 = e1_at_control_recall(d / f"e1_{name}.npz", point, cfg, meta)
        e2 = e2_figures(table, name, cfg["primary_region"])
        d_e2 = e2["primary"] - control["e2"][first]["primary"]
        d_fp = None if e1 is None else e1["fp_per_1000"] - control["e1"][first]["fp_per_1000"]
        verdict = screen(d_e2, d_fp, targets)
        report = equal_treatment(table, first, name, point["threshold"], hard)
        result = {"run": name, "control": first, "e1": e1, "e2": e2, "d_e2": d_e2, "d_fp": d_fp,
                  "pr_auc_best_smoothed": meta["best_smoothed"], "screen": verdict, "equal_treatment": report}
        (d / f"arm_{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        fp = "does not reach the control's recall" if e1 is None else f"{e1['fp_per_1000']:.2f} | {d_fp:+.2f}"
        lines.append(f"| {name} | {fp} | {e2['primary']:.4f} | {d_e2:+.4f} | {e2['within_region']:.4f} | "
                     f"{meta['best_smoothed']:.4f} | {'passes' if verdict['passes'] else 'does not pass'} |")
        lines.append(f"  equal treatment, {name}: of {report['hard_real']} real RTS in {hard} the control keeps "
                     f"{report['control_keeps']} and the arm {report['arm_keeps']}; lost by the arm and kept by "
                     f"the control: {report['lost_by_arm_kept_by_control']}")
    logger.info("\n%s", "\n".join(lines))


def _gate(args: argparse.Namespace) -> None:
    import torch

    from models.segmentation import tile_head_cfg
    from scripts.calibrate import build_val_loader, load_checkpoint
    from utils.config import load_config

    out = Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for name, run_dir in (r.split("=", 1) for r in args.run):
        cfg = load_config(Path(run_dir) / "config.yaml")
        # weights come from the checkpoint, so the ImageNet download of `pretrained` is not needed
        build = {**cfg, "model": {**cfg["model"], "pretrained": False}}
        ckpt = Path(run_dir) / "checkpoints" / "best_deployment.pth"
        model = load_checkpoint(build, str(ckpt), device)
        # the epoch whose validation in the run's log this pass must repeat
        epoch = torch.load(ckpt, map_location="cpu", weights_only=False).get("epoch")
        metrics, tiles = gate_pass(model, build_val_loader(cfg)[0], cfg, device)
        result = {"run_dir": run_dir, "checkpoint_epoch": epoch, "metrics": metrics}
        line = (f"{name} (checkpoint of epoch {epoch}): PR-AUC of the output "
                f"{metrics['output']['val_realistic_pr_auc_geomean']:.4f}")
        if len(tiles):
            result["gate"] = gate_summary(tiles["gate"].to_numpy(), tiles["n_pos_px"].to_numpy(),
                                          int(tile_head_cfg(cfg["model"]).get("min_pos_px", 50)))
            tiles.to_csv(out / f"gate_{name}.csv", index=False)
            pos, neg = result["gate"]["positive"], result["gate"]["negative"]
            auc = {k: m["val_realistic_pr_auc_geomean"] for k, m in metrics.items()}
            if "before_gate" in auc:
                line += (f", with the gate open on the positive tiles {auc['gate_open_on_positive_tiles']:.4f}, "
                         f"before the gate {auc['before_gate']:.4f}")
            line += (f"; tile score below 0.5 on {pos['below_0.5']} of "
                     f"{pos['n']} positive tiles and on {neg['below_0.5']} of {neg['n']} negative tiles")
        (out / f"gate_{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        logger.info(line)


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("polygons", "score", "control", "arm", "gate"):
        p = sub.add_parser(name)
        p.add_argument("--config", default="configs/eval_cgm.yaml")
        if name == "polygons":
            for arg in ("verdicts", "attrs", "outlines", "regions", "splits", "out"):
                p.add_argument(f"--{arg}", required=True)
            continue
        if name == "gate":
            p.add_argument("--run", action="append", required=True, metavar="NAME=RUN_DIR")
            p.add_argument("--dir", required=True, help="where the result is kept")
            continue
        p.add_argument("--polygons", required=True, help="the file written by the polygons command")
        p.add_argument("--dir", required=True, help="where the scores are kept")
        if name == "score":
            p.add_argument("--run", action="append", required=True, metavar="NAME=RUN_DIR")
            p.add_argument("--mining-config", default="configs/mining/2025q3_south.yaml",
                           help="names the 2025 imagery indexes and the billing project")
            p.add_argument("--cache", help="local copies of the two imagery indexes (default <dir>/cache)")
            p.add_argument("--limit", type=int, help="score only the first N polygons (a trial)")
        else:
            p.add_argument("--runs", nargs="+", required=True,
                           help="names given to score; for control, the first is the pair's control")
    args = ap.parse_args()
    setup_logging()
    {"polygons": _polygons, "score": _score, "control": _control, "arm": _arm,
     "gate": _gate}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
