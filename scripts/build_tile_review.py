"""Inputs of the per-tile review app: one image and one outline entry per queued tile.

The reviewer judges the training tile itself (data/mining.md §8), so the image is read the
way staging reads it — `inference.tiles.read_tile` over the year's quads, native pixels —
with a margin of context around the 512 px window. The label is not burned in: the app draws
it from the outline file and the census verdicts at the time it serves the batch.

For every batch of the tile-review manifest (config `tile_review.manifest`) without an
outline file in --out:

    <out>/crops/<tile number>_tile.jpg      (512 + 2 × MARGIN_PX) px square, RGB
    <out>/outlines/<batch>.json             {"<tile number>": {"tile_id", "win", "nodata",
                                              "polys": [[rts_id, inside, [x0, y0, ...]], ...]}}

`win` is the tile inside the image and every ring is in 0–1 image coordinates, y down.
`inside` is 1 for a polygon wholly inside the tile; the tile edge cuts the others, which are
ignore whatever their verdict (§5). `nodata` marks a gap in the imagery inside the tile: such
a tile cannot be staged. A tile's number is its rank in the plan (§10).

The outline file is written after the batch's images, so an interrupted batch is redone.
Needs torch (inference.tiles): run in rts-train. Upload:

    gcloud storage rsync --billing-project <project> <out>/crops gs://<bucket>/<tile_review.crops>
    gcloud storage rsync --billing-project <project> <out>/outlines gs://<bucket>/<tile_review.prefix>/outlines

Usage:
    python scripts/build_tile_review.py --config configs/mining/2025q3_south.yaml \\
        --plan /outputs/mining/D4.0/plan_<date> --out /outputs/mining/D4.0/tile_review [--workers 4]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import mining as mn  # noqa: E402
from inference.quad_index import RESOLUTION_M  # noqa: E402
from scripts import mine_stage as st  # noqa: E402
from scripts.build_revisit_outlines import rings_in  # noqa: E402
from scripts.mine_select import localize  # noqa: E402
from utils.logging import setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

MARGIN_PX = 64                       # context shown around the tile, on every side
VIEW_PX = mn.TILE_PX + 2 * MARGIN_PX
JPEG_QUALITY = 90


def view_bounds(ix: int, iy: int) -> tuple[float, float, float, float]:
    """EPSG:3857 bounds of the image shown for the window at (ix, iy): the tile plus its margin."""
    x0, y0, x1, y1 = mn.window_bounds(ix, iy)
    m = MARGIN_PX * RESOLUTION_M
    return x0 - m, y0 - m, x1 + m, y1 + m


def tile_entry(tile_id: str, ix: int, iy: int, census: gpd.GeoDataFrame, nodata: bool) -> dict:
    """The outline-file entry of one tile.

    Args:
        tile_id: the window's id.
        ix, iy: the window's lower-left pixel.
        census: every candidate polygon, EPSG:3857, with `rts_id`.
        nodata: True when the imagery has a gap inside the tile.

    Returns:
        `{"tile_id", "win", "nodata", "polys"}` — see the module docstring.
    """
    view, win = view_bounds(ix, iy), box(*mn.window_bounds(ix, iy))
    hit = census.iloc[census.sindex.query(box(*view), predicate="intersects")]
    inside = dict(zip(hit["rts_id"].astype(int), hit.within(win)))
    lo, hi = MARGIN_PX / VIEW_PX, 1 - MARGIN_PX / VIEW_PX
    return {"tile_id": tile_id, "win": [lo, lo, hi, hi], "nodata": bool(nodata),
            "polys": [[pid, int(inside[pid]), pts]
                      for pid, pts in rings_in(view, hit["rts_id"].to_numpy(), list(hit.geometry))]}


def _read_view(bounds: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """The image's RGB and NoData mask, through the reader `mine_stage` set up in this process."""
    from inference.tiles import read_tile

    return read_tile(bounds, st._QUADS, tile_size_px=VIEW_PX)


def main(argv: list[str] | None = None) -> int:
    """Write the image and the outline entry of every tile in a batch that has no outline file."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--plan", required=True, type=Path, help="the plan the manifest was built from")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cache", type=Path, help="where gs:// inputs are copied (default <out>/../cache)")
    args = p.parse_args(argv)
    setup_logging()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cache = args.cache or args.out.parent / "cache"
    billing = cfg.get("billing_project")
    if billing:
        os.environ.setdefault("GS_USER_PROJECT", billing)  # GDAL /vsigs/ on Requester Pays

    def loc(uri: str) -> Path:
        return localize(uri, cache, billing)

    manifest = pd.read_parquet(loc(cfg["tile_review"]["manifest"]))
    tiles = gpd.read_file(args.plan / "tiles.gpkg").set_index("rank")
    census = gpd.read_file(loc(cfg["census"]["candidates"])).to_crs(3857)[["rts_id", "geometry"]]
    quad_csv, s2_csv = str(loc(cfg["imagery"]["quad_index"])), str(loc(cfg["imagery"]["s2_index"]))
    rewrite = cfg["imagery"].get("path_rewrite") or {}

    crops, outlines = args.out / "crops", args.out / "outlines"
    crops.mkdir(parents=True, exist_ok=True)
    outlines.mkdir(parents=True, exist_ok=True)
    written = 0
    with ProcessPoolExecutor(args.workers, initializer=st._init_reader,
                             initargs=(quad_csv, s2_csv, rewrite)) as ex:
        for bid, grp in manifest.groupby("batch_id"):
            path = outlines / f"{bid}.json"
            if path.exists():
                continue
            numbers = sorted(set(grp["rts_id"].astype(int)))
            wins = tiles.loc[numbers]
            views = [view_bounds(ix, iy) for ix, iy in zip(wins["ix"], wins["iy"])]
            entries, gaps = {}, 0
            for no, w, (rgb, nodata) in zip(numbers, wins.itertuples(), st.batched_map(ex, _read_view, views)):
                Image.fromarray(np.moveaxis(np.clip(np.round(rgb), 0, 255).astype(np.uint8), 0, -1)
                                ).save(crops / f"{no}_tile.jpg", quality=JPEG_QUALITY)
                gap = bool(nodata[MARGIN_PX:-MARGIN_PX, MARGIN_PX:-MARGIN_PX].any())
                gaps += gap
                entries[str(no)] = tile_entry(w.tile_id, int(w.ix), int(w.iy), census, gap)
            path.write_text(json.dumps(entries, separators=(",", ":")), encoding="utf-8")
            written += 1
            logger.info("%s: %d tiles, %d with an imagery gap", bid, len(numbers), gaps)
    logger.info("wrote %d batches into %s", written, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
