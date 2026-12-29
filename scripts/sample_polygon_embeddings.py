"""Read a public embedding at every census polygon (docs/embedding_postfilter.md §6).

For a 10 m source the script writes one row per polygon: the mean of the embedding over the
polygon (columns ``p_000..``) and over its ring (``r_000..``), the band from ``ring_inner_m``
to ``ring_outer_m`` outside the outline in ground metres. Each 10 m pixel counts by the share
of it that lies inside the shape. For a location encoder it writes the vector at the centroid
(``c_0000..``). A polygon or ring with no data gets NaN, and scripts/eval_postfilter.py then
keeps that polygon.

Sources:
    alphaearth  Google Satellite Embedding V1 (SE_COLLECTION), one year, by interactive Earth
                Engine requests. No batch task is used.
    tessera     TESSERA, the complete global run (v1.1-dclimate), one year, read as small windows from
                its Zarr store with the geotessera package.
    terrifi     TerriFi location encoder at the polygon centroid. It has no year.

geotessera needs Python 3.12, so tessera and terrifi run in the environment of
requirements-postfilter.txt; alphaearth runs wherever the Earth Engine client is installed.

A run of a 10 m source can be stopped and started again: every finished request is a file in
``<out>.parts/`` and is not asked for twice. A request that fails writes no file, and the run
ends with an error after the others are done; the same command then asks for it again.

Usage:
    python scripts/sample_polygon_embeddings.py --source alphaearth \
        --ids review_verdicts.csv --polygons south_rts_candidates.gpkg \
        --out emb_alphaearth.parquet [--year 2025] [--limit 500]
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.extra_channels import SE_COLLECTION, SE_N_BANDS, init_ee  # noqa: E402
from utils.logging import setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

POLYGON_CRS = "EPSG:3857"
QUAD_SEGS = 4            # segments per quarter circle of a buffer; the ring is read at 10 m
TESSERA_PIXEL_M = 10.0   # pixel of the TESSERA store, on its UTM grids
SUBPIXELS = 5            # a pixel's share inside a shape is counted on 5 x 5 points


# --------------------------------------------------------------------------
# geometry: the polygon and its ring, in ground metres
# --------------------------------------------------------------------------
def mercator_per_ground_metre(lat_deg: float) -> float:
    """Length in EPSG:3857 units of one metre on the ground at this latitude."""
    return 1.0 / np.cos(np.radians(lat_deg))


def polygon_and_ring(geom, lat_deg: float, inner_m: float, outer_m: float, simplify_m: float):
    """The outline as it is read, and the ring around it.

    Args:
        geom: the polygon in EPSG:3857.
        lat_deg: latitude of its centroid; Web Mercator stretches lengths by 1 / cos(lat).
        inner_m, outer_m: the ring is the band between these two distances outside the
            outline, in ground metres.
        simplify_m: outlines follow image pixels of 1-2 m on the ground, which a 10 m
            embedding cannot see; vertices closer than this to the simplified line are dropped.

    Returns:
        ``(polygon, ring)`` as shapely geometries in EPSG:3857.
    """
    k = mercator_per_ground_metre(lat_deg)
    poly = geom.simplify(simplify_m * k) if simplify_m else geom
    ring = poly.buffer(outer_m * k, quad_segs=QUAD_SEGS).difference(poly.buffer(inner_m * k, quad_segs=QUAD_SEGS))
    return poly, ring


def n_coords(geom) -> int:
    """Number of vertices of a polygon or multipolygon."""
    import shapely

    return int(shapely.count_coordinates(geom))


def load_shapes(polygons: str | Path, ids: np.ndarray, cfg: dict) -> pd.DataFrame:
    """Polygons of ``ids`` with the outline and ring that are read, sorted by latitude.

    Returns:
        Columns ``rts_id``, ``lat``, ``lon`` (centroid), ``poly``, ``ring`` and ``coords``
        (vertices of both shapes).
    """
    import pyogrio

    gdf = pyogrio.read_dataframe(polygons, columns=["rts_id", "centroid_lat", "centroid_lon"])
    if str(gdf.crs.to_string()) != POLYGON_CRS:
        raise ValueError(f"{polygons} is in {gdf.crs}, expected {POLYGON_CRS}")
    gdf = gdf[gdf["rts_id"].isin(ids)]
    missing = len(set(ids)) - len(gdf)
    if missing:
        raise ValueError(f"{missing} of the requested polygons are not in {polygons}")
    shapes = [polygon_and_ring(g, lat, cfg["ring_inner_m"], cfg["ring_outer_m"], cfg["upload_simplify_m"])
              for g, lat in zip(gdf.geometry, gdf["centroid_lat"])]
    out = pd.DataFrame({"rts_id": gdf["rts_id"].to_numpy(), "lat": gdf["centroid_lat"].to_numpy(),
                        "lon": gdf["centroid_lon"].to_numpy(),
                        "poly": [s[0] for s in shapes], "ring": [s[1] for s in shapes]})
    out["coords"] = [n_coords(p) + n_coords(r) for p, r in zip(out["poly"], out["ring"])]
    return out.sort_values(["lat", "rts_id"], ignore_index=True)


def make_chunks(coords: np.ndarray, max_coords: int, max_polygons: int) -> list[tuple[int, int]]:
    """Cut the rows, in order, into requests that stay under both limits.

    Returns:
        ``[(start, stop), ...]`` covering every row once. A single row over ``max_coords``
        is a request of its own.
    """
    chunks, start, total = [], 0, 0
    for i, c in enumerate(coords):
        if i > start and (total + c > max_coords or i - start >= max_polygons):
            chunks.append((start, i))
            start, total = i, 0
        total += int(c)
    if len(coords):
        chunks.append((start, len(coords)))
    return chunks


def run_in_parts(chunks: list[tuple[int, int]], parts: Path, year: int, workers: int,
                 work: Callable[[int, int], pd.DataFrame]) -> pd.DataFrame:
    """Run ``work(start, stop)`` for every chunk that has no part file yet, then read all parts.

    Raises:
        RuntimeError: a chunk failed. The other chunks are finished and saved first, so the
            same command asks only for the failed ones.
    """
    def path(chunk: tuple[int, int]) -> Path:
        return parts / f"{year}_{chunk[0]:06d}_{chunk[1]:06d}.parquet"

    def one(chunk: tuple[int, int]) -> int:
        try:
            df = work(*chunk)
        except Exception:   # noqa: BLE001 - any failure of one request must not stop the others
            logger.exception("rows %d to %d failed", *chunk)
            return 0
        tmp = path(chunk).with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(path(chunk))
        return chunk[1] - chunk[0]

    todo = [c for c in chunks if not path(c).exists()]
    logger.info("%d requests, %d still to ask", len(chunks), len(todo))
    done, t0 = 0, time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, n in enumerate(pool.map(one, todo), 1):
            done += n
            if i % 20 == 0 or i == len(todo):
                logger.info("  %d of %d requests, %d polygons, %.0f s", i, len(todo), done, time.time() - t0)
    failed = [c for c in chunks if not path(c).exists()]
    if failed:
        raise RuntimeError(f"{len(failed)} of {len(chunks)} requests failed; run the same command again")
    return pd.concat([pd.read_parquet(path(c)) for c in chunks], ignore_index=True)


def mean_columns(n_bands: int) -> list[str]:
    """Column names of a polygon mean followed by a ring mean."""
    return [f"{kind}_{i:03d}" for kind in ("p", "r") for i in range(n_bands)]


# --------------------------------------------------------------------------
# AlphaEarth
# --------------------------------------------------------------------------
def alphaearth_image(year: int):
    """ee.Image: the 64-band annual embedding of one year, mosaicked over the globe."""
    import ee

    return ee.ImageCollection(SE_COLLECTION).filterDate(f"{year}-01-01", f"{year}-12-31").mosaic()


def parse_means(info: dict, ids: list[int], bands: list[str]) -> pd.DataFrame:
    """Earth Engine's answer to one request -> one row per requested polygon.

    A region with no valid pixel comes back without band properties and becomes NaN, and so
    does a polygon that the answer does not name.
    """
    out = pd.DataFrame(np.nan, index=pd.Index(ids, name="rts_id"), columns=mean_columns(len(bands)), dtype="float32")
    for f in info["features"]:
        props = f["properties"]
        values = [props.get(b) for b in bands]
        if None not in values:
            out.loc[int(props["rts_id"]), [f"{props['kind']}_{i:03d}" for i in range(len(bands))]] = values
    return out.reset_index()


def reduce_request(img, rows: pd.DataFrame, bands: list[str], scale_m: float, tries: int = 4) -> pd.DataFrame:
    """Mean of ``img`` over the polygon and the ring of every row, in one request.

    The pixel grid is EPSG:3857 at ``scale_m / cos(latitude)``, which is ``scale_m`` on the
    ground. Earth Engine's mean reducer weights each pixel by the share of it inside the
    region. A request that keeps failing is cut in half, down to a single polygon.

    Raises:
        RuntimeError: Earth Engine gave no answer for a single polygon.
    """
    import ee
    import shapely

    feats = [ee.Feature(ee.Geometry(json.loads(shapely.to_geojson(geom)), proj=POLYGON_CRS, geodesic=False),
                        {"rts_id": int(rid), "kind": kind})
             for rid, poly, ring in zip(rows["rts_id"], rows["poly"], rows["ring"])
             for kind, geom in (("p", poly), ("r", ring))]
    scale = scale_m * mercator_per_ground_metre(float(rows["lat"].mean()))
    request = (img.reduceRegions(collection=ee.FeatureCollection(feats), reducer=ee.Reducer.mean(),
                                 scale=scale, crs=POLYGON_CRS)
               .select(["rts_id", "kind"] + bands, None, False))
    ids = [int(i) for i in rows["rts_id"]]
    error: Exception | None = None
    for attempt in range(tries):
        try:
            return parse_means(request.getInfo(), ids, bands)
        except ee.EEException as e:     # quota, timeout, memory: wait and ask again
            error = e
            time.sleep(5 * 2 ** attempt)
    if len(rows) > 1:
        half = len(rows) // 2
        return pd.concat([reduce_request(img, rows.iloc[:half], bands, scale_m, tries),
                          reduce_request(img, rows.iloc[half:], bands, scale_m, tries)], ignore_index=True)
    raise RuntimeError(f"rts_id {ids[0]}: no answer from Earth Engine") from error


def sample_alphaearth(shapes: pd.DataFrame, year: int, cfg: dict, parts: Path) -> pd.DataFrame:
    """AlphaEarth means of one year for every row of ``shapes``."""
    init_ee()
    img = alphaearth_image(year)
    bands = [f"A{i:02d}" for i in range(SE_N_BANDS)]
    chunks = make_chunks(shapes["coords"].to_numpy(), cfg["alphaearth_chunk_coords"], cfg["alphaearth_chunk_polygons"])
    return run_in_parts(chunks, parts, year, cfg["alphaearth_workers"],
                        lambda a, b: reduce_request(img, shapes.iloc[a:b], bands, cfg["alphaearth_scale_m"]))


# --------------------------------------------------------------------------
# TESSERA
# --------------------------------------------------------------------------
def pixel_shares(geom, transform, shape: tuple[int, int]) -> np.ndarray:
    """Share of each pixel of a grid that lies inside ``geom``.

    Args:
        geom: a shapely geometry in the grid's coordinates.
        transform: the grid's affine transform (rasterio).
        shape: ``(rows, columns)`` of the grid.

    Returns:
        ``(rows, columns)`` floats in [0, 1], counted on ``SUBPIXELS`` x ``SUBPIXELS`` points
        per pixel.
    """
    from rasterio import features
    from rasterio.transform import Affine

    fine = transform * Affine.scale(1.0 / SUBPIXELS)
    inside = features.geometry_mask([geom], (shape[0] * SUBPIXELS, shape[1] * SUBPIXELS), fine, invert=True)
    return inside.reshape(shape[0], SUBPIXELS, shape[1], SUBPIXELS).mean(axis=(1, 3))


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Mean of ``values`` (rows, columns, bands) with ``weights`` (rows, columns).

    A pixel with no data has no weight. If no weight is left the result is NaN.
    """
    keep = (weights > 0) & np.isfinite(values).all(axis=2)
    if not keep.any():
        return np.full(values.shape[2], np.nan, dtype="float32")
    return np.average(values[keep], axis=0, weights=weights[keep]).astype("float32")


def patch_request(ring, lat_deg: float, pixel_m: float) -> tuple[float, float, int]:
    """Centre and size of the square window that holds a ring.

    The side is the diagonal of the ring's bounds plus a margin, so the window holds the ring
    in any map projection of scale near 1, whatever its rotation against Web Mercator.

    Returns:
        ``(lon, lat, size_px)``; the centre is in degrees.
    """
    from pyproj import Transformer

    minx, miny, maxx, maxy = ring.bounds
    lon, lat = Transformer.from_crs(POLYGON_CRS, "EPSG:4326", always_xy=True).transform(
        (minx + maxx) / 2, (miny + maxy) / 2)
    radius_m = 0.5 * np.hypot(maxx - minx, maxy - miny) / mercator_per_ground_metre(lat_deg)
    return float(lon), float(lat), 2 * int(np.ceil(radius_m / pixel_m)) + 3


def tessera_means(store, poly, ring, lat_deg: float, year: int, tries: int = 4) -> np.ndarray:
    """Polygon mean followed by ring mean of one polygon, from one window of the store."""
    import shapely
    from pyproj import Transformer

    lon, lat, size = patch_request(ring, lat_deg, TESSERA_PIXEL_M)
    for attempt in range(tries):
        try:
            patch, transform, crs = store.read_patch(lon, lat, year, size)
            break
        except Exception:   # noqa: BLE001 - the store is read over the network: wait and ask again
            if attempt == tries - 1:
                raise
            time.sleep(2 * 2 ** attempt)
    to_crs = Transformer.from_crs(POLYGON_CRS, crs, always_xy=True)

    def to_patch(xy: np.ndarray) -> np.ndarray:
        return np.column_stack(to_crs.transform(xy[:, 0], xy[:, 1]))

    return np.concatenate([weighted_mean(patch, pixel_shares(shapely.transform(g, to_patch), transform, patch.shape[:2]))
                           for g in (poly, ring)])


def sample_tessera(shapes: pd.DataFrame, year: int, cfg: dict, parts: Path) -> pd.DataFrame:
    """TESSERA means of one year for every row of ``shapes``."""
    from geotessera.store import GeoTesseraZarr

    store = GeoTesseraZarr()    # the default store is the complete global run, v1.1-dclimate
    if year not in store.years:
        raise ValueError(f"the TESSERA store holds {store.years}, not {year}")
    logger.info("TESSERA store: %s", store.dataset)

    def work(a: int, b: int) -> pd.DataFrame:
        rows = shapes.iloc[a:b]
        means = np.stack([tessera_means(store, p, r, lat, year)
                          for p, r, lat in zip(rows["poly"], rows["ring"], rows["lat"])])
        out = pd.DataFrame(means, columns=mean_columns(means.shape[1] // 2))
        out.insert(0, "rts_id", rows["rts_id"].to_numpy())
        return out

    chunks = make_chunks(np.ones(len(shapes), dtype=int), len(shapes), cfg["tessera_chunk_polygons"])
    return run_in_parts(chunks, parts, year, cfg["tessera_workers"], work)


# --------------------------------------------------------------------------
# TerriFi
# --------------------------------------------------------------------------
def sample_terrifi(shapes: pd.DataFrame, year: int, cfg: dict, parts: Path) -> pd.DataFrame:
    """TerriFi vector at the centroid of every row. TerriFi has no year and needs no parts."""
    import terrifi

    model = terrifi.load()
    values = np.asarray(model.points(shapes["lat"].to_numpy(), shapes["lon"].to_numpy()), dtype="float32")
    logger.info("TerriFi layers: %s", dict(zip(model.layout.names, model.layout.widths)))
    out = pd.DataFrame(values, columns=[f"c_{i:04d}" for i in range(values.shape[1])])
    out.insert(0, "rts_id", shapes["rts_id"].to_numpy())
    return out


SOURCES = {"alphaearth": sample_alphaearth, "tessera": sample_tessera, "terrifi": sample_terrifi}


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", required=True, choices=sorted(SOURCES))
    ap.add_argument("--ids", required=True, help="CSV with an rts_id column (review_verdicts.csv)")
    ap.add_argument("--polygons", required=True, help="south_rts_candidates.gpkg")
    ap.add_argument("--out", required=True, help="output parquet")
    ap.add_argument("--year", type=int, default=None, help="default: `year` of the config")
    ap.add_argument("--limit", type=int, default=None, help="a random sample of this many polygons (dry run)")
    ap.add_argument("--config", default="configs/postfilter.yaml")
    args = ap.parse_args()
    setup_logging()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    year = args.year or cfg["year"]

    ids = pd.read_csv(args.ids)["rts_id"].to_numpy()
    if args.limit:
        ids = np.random.default_rng(cfg["seed"]).choice(ids, size=args.limit, replace=False)
    shapes = load_shapes(args.polygons, ids, cfg)
    logger.info("%s: %d polygons, %d vertices (outline and ring)", args.source, len(shapes), int(shapes["coords"].sum()))

    out = Path(args.out)
    parts = out.with_name(out.name + ".parts")
    parts.mkdir(parents=True, exist_ok=True)
    df = SOURCES[args.source](shapes, year, cfg, parts)
    if sorted(df["rts_id"]) != sorted(shapes["rts_id"]):
        raise RuntimeError("the answers do not cover the requested polygons exactly once")
    df.to_parquet(out, index=False)

    # Share of polygons with data, by kind of column (p polygon, r ring, c centroid).
    firsts = {c.split("_")[0]: c for c in reversed(df.columns[1:])}
    coverage = {kind: float(df[col].notna().mean()) for kind, col in sorted(firsts.items())}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            cwd=Path(__file__).resolve().parent.parent).stdout.strip()
    meta = {"source": args.source, "year": None if args.source == "terrifi" else year, "polygons": len(df),
            "columns": len(df.columns) - 1, "share_with_data": coverage, "commit": commit, "config": cfg}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("%s -> %s: %d polygons, share with data %s", args.source, out, len(df),
                {k: f"{100 * v:.2f}%" for k, v in coverage.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
