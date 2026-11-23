"""Build the small ROI files of the Banks test share (see share/README.md).

Writes, into --out-dir:
  s2/W1230_N0710_roi.tif        the 2025 S2 composite clipped to the ROI + one tile of margin
  index/quad_index_roi.csv      the 4 ROI quads, production column format, share-bucket paths
  index/s2_index_roi.csv        the S2 clip, production column format, share-bucket path
  index/roi.geojson             the ROI outline (EPSG:4326)
  reference/south_rts_roi.gpkg  the delivered 2025 polygons that intersect the ROI

The tile list is made by scripts/generate_tile_grid.py (see stage_share.sh).
Run from the repo root:
    python share/make_roi_files.py --s2-cell <local S2 cell .tif> \
        --south-gpkg <local south_rts.gpkg> --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import rasterio
from rasterio.warp import transform_geom
from rasterio.windows import from_bounds
from shapely.geometry import box, mapping

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inference.quad_index import RESOLUTION_M, quad_bounds  # noqa: E402

logger = logging.getLogger(__name__)

SHARE = "gs://rts-arctic-share/m1.0_2025q3_banks_test"
QUADS = [(337, 1621), (337, 1622), (338, 1621), (338, 1622)]
S2_CELL_ID = "W1230_N0710_roi"
# One 512-px tile of margin: tiles on the ROI edge reach this far past it.
MARGIN_M = 512 * RESOLUTION_M + 200.0


def roi_bounds() -> tuple[float, float, float, float]:
    """EPSG:3857 bounds of the 2x2 quad block."""
    b = [quad_bounds(x, y) for x, y in QUADS]
    return (min(v[0] for v in b), min(v[1] for v in b),
            max(v[2] for v in b), max(v[3] for v in b))


def write_quad_index(out: Path) -> None:
    """Quad index in the column format of quad_index_2025q3.csv."""
    rows = []
    for x, y in QUADS:
        stem = f"{SHARE}/quads/global_quarterly/2025/q3/{x}/{y}/global_quarterly_2025q3_mosaic_{x}-{y}"
        minx, miny, maxx, maxy = quad_bounds(x, y)
        rows.append({"quad_id": f"{x}-{y}", "x": x, "y": y,
                     "gcs_path": f"{stem}_quad_file_format.tif",
                     "udm2_path": f"{stem}_ortho_udm2_file_format.tif",
                     "minx": minx, "miny": miny, "maxx": maxx, "maxy": maxy})
    pd.DataFrame(rows).to_csv(out, index=False)


def clip_s2(src_path: Path, out: Path, bounds: tuple[float, float, float, float]) -> tuple:
    """Clip the S2 cell to `bounds` (EPSG:3857), keeping bands, dtype and nodata. Returns bounds."""
    with rasterio.open(src_path) as src:
        if src.crs.to_epsg() != 3857:
            raise ValueError(f"{src_path}: CRS {src.crs} is not EPSG:3857")
        win = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
        data = src.read(window=win)
        profile = src.profile.copy()
        profile.update(driver="COG", width=win.width, height=win.height,
                       transform=src.window_transform(win), compress="deflate")
        for k in ("blockxsize", "blockysize", "tiled", "interleave"):
            profile.pop(k, None)
        descriptions = src.descriptions
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(data)
        for i, d in enumerate(descriptions, start=1):
            if d:
                dst.set_band_description(i, d)
    with rasterio.open(out) as chk:
        return tuple(chk.bounds)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--s2-cell", required=True, type=Path)
    p.add_argument("--south-gpkg", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    roi = roi_bounds()
    for sub in ("s2", "index", "reference"):
        (args.out_dir / sub).mkdir(parents=True, exist_ok=True)

    write_quad_index(args.out_dir / "index" / "quad_index_roi.csv")

    s2_out = args.out_dir / "s2" / f"{S2_CELL_ID}.tif"
    clip = (roi[0] - MARGIN_M, roi[1] - MARGIN_M, roi[2] + MARGIN_M, roi[3] + MARGIN_M)
    sb = clip_s2(args.s2_cell, s2_out, clip)
    pd.DataFrame([{"cell_id": S2_CELL_ID, "gcs_path": f"{SHARE}/s2/{S2_CELL_ID}.tif",
                   "minx": sb[0], "miny": sb[1], "maxx": sb[2], "maxy": sb[3]}]
                 ).to_csv(args.out_dir / "index" / "s2_index_roi.csv", index=False)

    geom = transform_geom("EPSG:3857", "EPSG:4326", mapping(box(*roi)))
    fc = {"type": "FeatureCollection", "features": [{
        "type": "Feature", "geometry": geom,
        "properties": {"name": "banks_2x2_quads", "quads": [f"{x}-{y}" for x, y in QUADS],
                       "bounds_epsg3857": list(roi)}}]}
    (args.out_dir / "index" / "roi.geojson").write_text(json.dumps(fc, indent=1))

    polys = gpd.read_file(args.south_gpkg, bbox=roi)
    polys = polys[polys.intersects(box(*roi))]
    polys.to_file(args.out_dir / "reference" / "south_rts_roi.gpkg", driver="GPKG")

    logger.info("ROI %s; S2 clip %s; %d reference polygons", roi, sb, len(polys))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
