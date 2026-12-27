"""
Negative Training Tile Creation Script

Outputs: - RGB tiles in gs://{BUCKET}/{RGB_PREFIX} as 3-band GeoTIFFs
         - metadata.csv in gs://{BUCKET}/{METADATA_PREFIX} with columns: Tile_ID, centroid_lat, centroid_lon, TrainClass, RegionName, UIDs, Version

Output CRS is 3857 from the original tiles

Geohashing is used to create compact, reversible UIDs for each tile based on the centroid lat/lon. This allows for
a more flexible addition of more data without UID mapping file. The imagery year, read from the quad filename, is
appended: <geohash>_<year>.
"""

import os
import re
import sys
import rasterio
from rasterio.windows import Window
from rasterio.transform import rowcol
import geopandas as gpd
from shapely.geometry import Point, box
from shapely.ops import transform as shapely_transform
from shapely.strtree import STRtree
from google.colab import auth
from google.cloud import storage
import concurrent.futures
from tqdm.notebook import tqdm
import pandas as pd
import pyproj
from itertools import groupby


def require_env(name):
    val = os.environ.get(name)
    if val is None:
        print(f"ERROR: Required environment variable '{name}' is not set.")
        sys.exit(1)
    return val

BUCKET               = require_env("BUCKET")
POLYGON_GEOJSON_BLOB = require_env("POLYGON_GEOJSON_BLOB")
GRID_GEOJSON_BLOB    = require_env("GRID_GEOJSON_BLOB")
DATA_ROOT            = require_env("DATA_ROOT")
METADATA_SUBREGIONS  = require_env("METADATA_SUBREGIONS")
WORK_DIR             = require_env("WORK_DIR")
MAX_WORKERS          = int(require_env("MAX_WORKERS"))
METADATA_VERSION     = require_env("METADATA_VERSION")

_target      = os.environ.get("TARGET_TILES")
TARGET_TILES = int(_target) if _target else None

TILE_SIZE        = 512
WORKING_CRS      = "EPSG:6933" # This is for more accurate centroid placement for ecoregions
RGB_PREFIX       = f"{DATA_ROOT}/PLANET-RGB/"
METADATA_PREFIX  = f"{DATA_ROOT}/"
METADATA_COLUMNS = ["Tile_ID", "centroid_lat", "centroid_lon", "TrainClass", "RegionName", "UIDs", "Version"]

print(f"BUCKET: {BUCKET} | workers: {MAX_WORKERS} | target: {TARGET_TILES or 'all'}")

auth.authenticate_user()

os.makedirs(f"{WORK_DIR}/input",  exist_ok=True)
os.makedirs(f"{WORK_DIR}/output", exist_ok=True)

client = storage.Client()
bucket = client.bucket(BUCKET)


# Load datasets --------------------------------------

polygon_local = f"{WORK_DIR}/input/polygons.geojson"
regions_local = f"{WORK_DIR}/input/regions.geojson"
grid_local    = f"{WORK_DIR}/input/grid.geojson"

bucket.blob(POLYGON_GEOJSON_BLOB).download_to_filename(polygon_local)
bucket.blob(METADATA_SUBREGIONS).download_to_filename(regions_local)
bucket.blob(GRID_GEOJSON_BLOB).download_to_filename(grid_local)

gdf_polygons = gpd.read_file(polygon_local)
gdf_polygons = gdf_polygons[gdf_polygons["TrainClass"] == "Negative"].copy()
gdf_polygons = gdf_polygons.to_crs(WORKING_CRS)
gdf_polygons["geometry"] = gdf_polygons["geometry"].buffer(0)

gdf_regions      = gpd.read_file(regions_local)
gdf_regions_work = gdf_regions.to_crs(WORKING_CRS)

if "ECO_NAME" not in gdf_regions.columns:
    print(f"ERROR: 'ECO_NAME' not found. Available: {list(gdf_regions.columns)}")
    sys.exit(1)

gdf_grid = gpd.read_file(grid_local).to_crs(WORKING_CRS)

print(f"Loaded — polygons: {len(gdf_polygons)}, regions: {len(gdf_regions)}, grid: {len(gdf_grid)}")


# Assign ecoregions --------------------------------------------

poly_centroids = gdf_polygons.copy()
poly_centroids["geometry"] = gdf_polygons.geometry.centroid

joined = gpd.sjoin(
    poly_centroids[["geometry"]],
    gdf_regions_work[["geometry", "ECO_NAME"]],
    how="left", predicate="within",
)
gdf_polygons["ECO_NAME"] = joined["ECO_NAME"].values

missing = gdf_polygons["ECO_NAME"].isna()
if missing.any():
    region_tree = STRtree(gdf_regions_work.geometry.values)
    for idx in gdf_polygons[missing].index:
        nearest_i = region_tree.nearest(gdf_polygons.loc[idx, "geometry"].centroid)
        gdf_polygons.at[idx, "ECO_NAME"] = gdf_regions_work.iloc[nearest_i]["ECO_NAME"]
    print(f"  {missing.sum()} polygons assigned via nearest centroid")


# Tile_ID = geohash of the centroid + "_" + imagery year; a bare id is 2024 imagery (versions.yaml
# SCHEME). Same rule as data/mining.py; copied because this script runs standalone in Colab.

def imagery_year(blob_path: str) -> int:
    """Imagery year from the quad filename, e.g. global_quarterly_2024q3_mosaic_91-1573_quad.tif."""
    m = re.search(r"_(\d{4})q\d_", blob_path.split("/")[-1])
    if not m:
        raise ValueError(f"no imagery year (_<year>q<quarter>_) in quad filename: {blob_path}")
    return int(m.group(1))

def tile_id_year(tile_id: str) -> int:
    """Imagery year of an existing Tile_ID."""
    return int(tile_id.partition("_")[2] or 2024)


# Resume support ---------------------------

metadata_blob_path = f"{METADATA_PREFIX}metadata.csv"
metadata_blob      = bucket.blob(metadata_blob_path)
existing_df        = None
done_centroids     = set()

if metadata_blob.exists():
    existing_local = f"{WORK_DIR}/input/metadata_existing.csv"
    metadata_blob.download_to_filename(existing_local)
    existing_df = pd.read_csv(existing_local, dtype={"Tile_ID": str})

    # Duplicate key: centroid (6 dp) + imagery year. The same ground in another
    # year is a different tile.
    done_centroids = set(
        zip(
            existing_df["centroid_lat"].round(6),
            existing_df["centroid_lon"].round(6),
            existing_df["Tile_ID"].map(tile_id_year),
        )
    )
    print(f"Found existing metadata: {len(existing_df)} rows, {len(done_centroids)} centroids done")
else:
    print("No existing metadata found - starting fresh")

# Build sample set ---------------------------------------------
# No stratified sampling — use all available negative polygons. If a
# TARGET_TILES is set, we still queue everything (cheap to build tasks)
# and simply stop writing once the target is reached during the run.

remaining_target = (TARGET_TILES - len(done_centroids)) if TARGET_TILES else None
if TARGET_TILES:
    print(f"TARGET_TILES={TARGET_TILES}, already done={len(done_centroids)}, remaining={remaining_target}")

if remaining_target is not None and remaining_target <= 0:
    print("Target already reached — nothing to do.")
    sys.exit(0)

gdf_sampled = gdf_polygons.reset_index(drop=True)

# Build tasks -------------------------------------

def grid_row_to_blob(row) -> str:
    delivery = row["delivery_location"].rstrip("/")
    filename = f"{row['basemap_name']}_{row['grid_column']}-{row['grid_row']}_quad.tif"
    return f"{delivery}/{filename}"

grid_sindex   = gdf_grid.sindex
tasks         = []
no_grid_count = 0

for i, poly_row in gdf_sampled.iterrows():
    centroid = poly_row.geometry.centroid

    candidate_idxs = list(grid_sindex.intersection(centroid.bounds))
    covering = [j for j in candidate_idxs if gdf_grid.iloc[j].geometry.contains(centroid)]

    if not covering and candidate_idxs:
        covering = [min(candidate_idxs, key=lambda j: gdf_grid.iloc[j].geometry.distance(centroid))]

    if not covering:
        no_grid_count += 1
        continue

    grid_row  = gdf_grid.iloc[covering[0]]
    tasks.append({
        "polygon_geom": poly_row.geometry,
        "blob_path":    grid_row_to_blob(grid_row),
        "eco_name":     poly_row.get("ECO_NAME", ""),
    })

print(f"Tasks: {len(tasks)} built, {no_grid_count} polygons had no covering grid cell")

# ── Optimization 1: group tasks by blob_path ──────────────────────────────────
# Multiple negative polygons often fall within the same quad. Grouping them
# lets each worker download the source GeoTIFF exactly once and loop over all
# polygons for that quad in a single rasterio.open() call, eliminating
# redundant GCS downloads.

tasks_sorted  = sorted(tasks, key=lambda t: t["blob_path"])
grouped_tasks = [
    {"blob_path": bp, "year": imagery_year(bp), "polygons": [t for t in group]}
    for bp, group in groupby(tasks_sorted, key=lambda t: t["blob_path"])
]

unique_blobs   = len(grouped_tasks)
total_polygons = len(tasks)
print(
    f"Grouped {total_polygons} polygon tasks into {unique_blobs} unique quads "
    f"({total_polygons / unique_blobs:.1f} polygons/quad on average)"
)

# Resume: filter out entire quad groups where every polygon centroid is already
# done. Groups that are only partially done are kept — the per-centroid check
# inside the worker handles skipping individual duplicates.
tasks_to_run = [
    g for g in grouped_tasks
    # keep if at least one polygon in the group might be new
    if True  # centroid coords are unknown until the raster is opened; defer to worker
]

print(f"{len(done_centroids)} tiles already in metadata, {len(tasks_to_run)} quad groups queued")

if not tasks_to_run:
    print("Nothing to do.")
    sys.exit(0)


# UID derivation -----------------------
# geohashing the centroid
# Example: lat=39.47, lon=-105.21  ->  9xj0tck3mm3c

_GEOHASH_BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"

def make_tile_uid(lat: float, lon: float, precision: int = 12) -> str:
    lat_range, lon_range = [-90.0, 90.0], [-180.0, 180.0]
    bits    = [16, 8, 4, 2, 1]
    bit_idx = 0
    even    = True
    ch      = 0
    result  = []
    while len(result) < precision:
        if even:
            mid = (lon_range[0] + lon_range[1]) / 2
            if lon >= mid:
                ch |= bits[bit_idx]
                lon_range[0] = mid
            else:
                lon_range[1] = mid
        else:
            mid = (lat_range[0] + lat_range[1]) / 2
            if lat >= mid:
                ch |= bits[bit_idx]
                lat_range[0] = mid
            else:
                lat_range[1] = mid
        even = not even
        if bit_idx < 4:
            bit_idx += 1
        else:
            result.append(_GEOHASH_BASE32[ch])
            ch      = 0
            bit_idx = 0
    return "".join(result)

# Windowing -------------------------------------------------
# Center the tile window on the polygon centroid. We no longer require the
# polygon's bounding box to fit within the tile — we just want a tile that
# is centered on (and contains, where possible) the polygon's centroid.

def get_containing_window(src, poly_bounds_native, tile_size=512):
    minx, miny, maxx, maxy = poly_bounds_native

    if src.width < tile_size or src.height < tile_size:
        return None

    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    center_row, center_col = rowcol(src.transform, cx, cy)

    half    = tile_size // 2
    col_off = max(0, min(int(center_col) - half, src.width  - tile_size))
    row_off = max(0, min(int(center_row) - half, src.height - tile_size))

    return Window(col_off, row_off, tile_size, tile_size)


# Worker ----------------------------------------
# No worker_init needed — threads share the main process and its GCS client.
# Each worker opens the quad directly via /vsigs (GDAL GCS virtual filesystem),
# fetching only the byte ranges needed for each 512x512 window rather than
# downloading the entire file.

def process_quad_group(task_group: dict, work_dir: str, current_count_fn):
    """
    Open one quad GeoTIFF via /vsigs range reads and extract a chip for every
    polygon that falls within it. Returns a list of tuples.
    """
    blob_path = task_group["blob_path"]
    polygons  = task_group["polygons"]

    base_name = blob_path.split("/")[-1].replace(".tif", "")
    vsi_path  = f"/vsigs/{BUCKET}/{blob_path}"

    results = []

    with rasterio.open(vsi_path) as src:
        project_to_native = pyproj.Transformer.from_crs(
            WORKING_CRS, src.crs.to_epsg(), always_xy=True
        ).transform
        project_to_wgs84 = pyproj.Transformer.from_crs(
            src.crs.to_epsg(), 4326, always_xy=True
        ).transform

        for poly_task in polygons:
            # CRITICAL OPTIMIZATION: Stop generating files immediately if the 
            # main thread has already reached the target tile cap.
            if current_count_fn():
                break

            poly_geom = poly_task["polygon_geom"]

            poly_native = shapely_transform(project_to_native, poly_geom)
            win = get_containing_window(src, poly_native.bounds, TILE_SIZE)
            if win is None:
                continue

            try:
                rgb_data = src.read(indexes=[1, 2, 3], window=win)
            except Exception:
                continue

            if src.nodata is not None and (rgb_data == src.nodata).all():
                continue

            chip_tf   = rasterio.windows.transform(win, src.transform)
            tile_bbox = box(*rasterio.transform.array_bounds(win.height, win.width, chip_tf))
            centroid  = shapely_transform(project_to_wgs84, tile_bbox.centroid)

            # Write chip to a unique local path
            local_rgb_out = f"{work_dir}/output/rgb_{base_name}_{len(results)}.tif"
            profile = dict(
                driver="GTiff",
                count=3,
                dtype=rgb_data.dtype,
                width=TILE_SIZE, height=TILE_SIZE,
                crs=src.crs,
                transform=chip_tf,
                compress="LZW",
                photometric="RGB",
            )
            with rasterio.open(local_rgb_out, "w", **profile) as dst:
                dst.write(rgb_data)
                dst.set_band_description(1, "Red")
                dst.set_band_description(2, "Green")
                dst.set_band_description(3, "Blue")

            results.append((local_rgb_out, centroid.y, centroid.x))

    return results


# ── Optimization 2: build the region-lookup transformer once ─────────────────
# Previously, find_nearest_region() called pyproj.Transformer.from_crs(...)
# on every invocation (once per completed tile in the main thread). Constructing
# a Transformer is non-trivial — it involves CRS parsing and proj network
# lookups. Building it once at module level and reusing it costs nothing.

_region_tree = STRtree(gdf_regions_work.geometry.values)
_wgs84_to_working_tf    = pyproj.Transformer.from_crs(4326, WORKING_CRS, always_xy=True)

def find_nearest_region(centroid_lon: float, centroid_lat: float) -> str:
    pt_work = shapely_transform(
        _wgs84_to_working_tf.transform,
        Point(centroid_lon, centroid_lat),
    )
    return gdf_regions_work.iloc[_region_tree.nearest(pt_work)]["ECO_NAME"]

# Run ---------------------------------------------------

print(f"\nProcessing {len(tasks_to_run)} quad groups ({total_polygons} polygons) with {MAX_WORKERS} workers...\n")

success_count   = 0
skip_count      = 0
error_count     = 0
duplicate_count = 0
metadata_rows   = []
stop_processing = False

def target_reached():
    return TARGET_TILES is not None and len(done_centroids) >= TARGET_TILES

try:
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_task = {
            executor.submit(process_quad_group, task_group, WORK_DIR, target_reached): task_group
            for task_group in tasks_to_run
        }

        for future in concurrent.futures.as_completed(future_to_task):
            task_group = future_to_task[future]
            
            if stop_processing:
                future.cancel()
                continue

            try:
                chip_results = future.result()  # list of (path, lat, lon)

                if not chip_results:
                    skip_count += len(task_group["polygons"])
                else:
                    for local_rgb, centroid_lat, centroid_lon in chip_results:
                        centroid_key = (round(centroid_lat, 6), round(centroid_lon, 6), task_group["year"])

                        if target_reached():
                            stop_processing = True
                            if os.path.exists(local_rgb):
                                os.remove(local_rgb)
                            continue

                        if centroid_key in done_centroids:
                            duplicate_count += 1
                            if os.path.exists(local_rgb):
                                os.remove(local_rgb)
                            continue

                        uid_str = f"{make_tile_uid(centroid_key[0], centroid_key[1])}_{centroid_key[2]}"

                        # Upload to GCS
                        bucket.blob(f"{RGB_PREFIX}{uid_str}.tif").upload_from_filename(local_rgb)
                        if os.path.exists(local_rgb):
                            os.remove(local_rgb)

                        metadata_rows.append({
                            "Tile_ID":      uid_str,
                            "centroid_lat": centroid_key[0],
                            "centroid_lon": centroid_key[1],
                            "TrainClass":   "negative",
                            "RegionName":   find_nearest_region(centroid_lon, centroid_lat),
                            "UIDs":         9999,
                            "Version":      METADATA_VERSION,
                        })

                        done_centroids.add(centroid_key)
                        success_count += 1
                        
                        # Quick print to console so you know it's working without tqdm
                        print(f" -> Processed tile {success_count}/{TARGET_TILES or 'all'}: {uid_str}")

                        if target_reached():
                            stop_processing = True

            except Exception as exc:
                error_count += 1
                if error_count <= 5:
                    print(f"ERROR on {task_group.get('blob_path', '?')}: {type(exc).__name__}: {exc}")
            
            # If target hit, kill the executor immediately without waiting for other threads
            if stop_processing:
                print("Target reached. Terminating thread pool...")
                executor.shutdown(wait=False, cancel_futures=True)
                break

finally:
    # Force GDAL network cache cleanup
    print("Forcing GDAL network cache cleanup...")
    try:
        import rasterio._env
        rasterio._env.GDALConfigEnv().clear()
    except Exception:
        pass
    
    # Clean up stranded files
    import glob
    for stranded_file in glob.glob(f"{WORK_DIR}/output/rgb_*.tif"):
        try:
            os.remove(stranded_file)
        except Exception:
            pass

# Write metadata -------------------------------------------------

if metadata_rows:
    new_df    = pd.DataFrame(metadata_rows, columns=METADATA_COLUMNS)
    local_csv = f"{WORK_DIR}/output/metadata.csv"

    if existing_df is not None:
        if "Version" not in existing_df.columns:
            existing_df["Version"] = pd.NA
        combined = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined = new_df

    combined = combined.reindex(columns=METADATA_COLUMNS)
    combined.to_csv(local_csv, index=False)

    bucket.blob(metadata_blob_path).upload_from_filename(local_csv)
    os.remove(local_csv)
else:
    print("No successful tiles — metadata not written.")

total_written = len(combined) if metadata_rows else (len(existing_df) if existing_df is not None else 0)
remaining     = (TARGET_TILES - total_written) if TARGET_TILES else None

print(f"  Written this run   : {success_count}")
print(f"  Skipped (no window): {skip_count}")
print(f"  Skipped (duplicate): {duplicate_count}")
print(f"  Errors             : {error_count}")
print(f"  Total in metadata  : {total_written}")
if TARGET_TILES:
    print(f"  Target             : {TARGET_TILES}")
    print(f"  Remaining          : {max(0, remaining)}")