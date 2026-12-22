"""Outlines for the positive re-visit app: every candidate polygon in each crop, as 0–1 rings.

The crops of the census have their outlines burned in, and those neighbour outlines do not say
what the census decided. The positive re-visit app instead shows the plain crop and draws the
outlines itself, coloured by the census verdict at the time it serves the batch
(data/mining.md §8). This script supplies the geometry; the app adds the colours.

One JSON per batch of the re-visit manifest:

    {"<rts_id>": {"t": [[<polygon rts_id>, [x0, y0, x1, y1, ...]], ...], "w": [...]}}

`t` and `w` are the tight and wide crops of `review.crops.crop_bounds`; x = (X - minx) / side
and y = (maxy - Y) / side, so (0, 0) is the top-left of the image. Rings are simplified to
half a screen pixel of the 560 px crop. A batch whose file exists in --out is skipped, so re-run
after each `build_review_manifest.py --append` and upload with rsync.

Usage:
    python scripts/build_revisit_outlines.py --config configs/mining/2025q3_south.yaml \
        --out /outputs/mining/D4.0/outlines
    gcloud storage rsync --billing-project abruptthawmapping /outputs/mining/D4.0/outlines \
        gs://<bucket>/<categorise prefix>/outlines
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from review.crops import crop_bounds  # noqa: E402
from scripts.mine_select import localize  # noqa: E402
from utils.logging import setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

CROP_PX = 560        # the rendered crop's edge (`review.crops.render_crop`)
DECIMALS = 3         # 0.6 px at 560 px


def rings_in(crop: tuple[float, float, float, float], ids: np.ndarray,
             geoms: list) -> list:
    """`[[rts_id, [x0, y0, ...]], ...]` for each exterior ring, in 0–1 crop coordinates."""
    minx, _, maxx, maxy = crop
    side = maxx - minx
    out = []
    for pid, g in zip(ids, geoms):
        g = g.simplify(0.5 * side / CROP_PX)
        for part in getattr(g, "geoms", [g]):
            if part.is_empty:
                continue
            xy = np.asarray(part.exterior.coords)
            pts = np.column_stack(((xy[:, 0] - minx) / side, (maxy - xy[:, 1]) / side))
            out.append([int(pid), np.round(pts, DECIMALS).ravel().tolist()])
    return out


def batch_outlines(rts_ids: list[int], census: gpd.GeoDataFrame) -> dict:
    """Outlines of the tight and wide crop of every polygon in one batch.

    Args:
        rts_ids: the batch's polygons.
        census: every candidate polygon, EPSG:3857, with `rts_id`.

    Returns:
        `{str(rts_id): {"t": rings, "w": rings}}`; the target is among its own rings.
    """
    by_id = census.set_index("rts_id").geometry
    out = {}
    for rid in rts_ids:
        views = {}
        for view, crop in zip(("t", "w"), crop_bounds(by_id[rid].bounds)):
            # Bounding-box hits, as `build_review_crops._neighbours_for` picks the burned-in ones.
            hit = census.iloc[census.sindex.query(box(*crop))]
            views[view] = rings_in(crop, hit["rts_id"].to_numpy(), list(hit.geometry))
        out[str(int(rid))] = views
    return out


def main(argv: list[str] | None = None) -> int:
    """Write the outline file of every re-visit batch that does not have one yet."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--cache", type=Path, help="where gs:// inputs are copied (default <out>/../cache)")
    args = p.parse_args(argv)
    setup_logging()

    cfg = yaml.safe_load(args.config.read_text())
    cache = args.cache or args.out.parent / "cache"
    manifest = pd.read_parquet(localize(cfg["categorise"]["manifest"], cache, cfg.get("billing_project")))
    census = gpd.read_file(localize(cfg["census"]["candidates"], cache, cfg.get("billing_project")))
    census = census.to_crs(3857)[["rts_id", "geometry"]]
    census["rts_id"] = census["rts_id"].astype(int)

    args.out.mkdir(parents=True, exist_ok=True)
    written = 0
    for bid, grp in manifest.groupby("batch_id"):
        path = args.out / f"{bid}.json"
        if path.exists():
            continue
        ids = sorted(set(grp["rts_id"].astype(int)))
        path.write_text(json.dumps(batch_outlines(ids, census), separators=(",", ":")))
        written += 1
        logger.info("%s: %d polygons, %.1f MB", bid, len(ids), path.stat().st_size / 1e6)
    logger.info("wrote %d batch files into %s", written, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
