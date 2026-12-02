"""Compute every number the slides state and write ``out/stats.json``.

Slide scripts read that file and hold no numbers of their own, so moving to a
newer review cut means changing ``review_cut`` in ``config.yaml`` and re-running
``fetch_data.py`` then this script.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer

from fetch_data import HERE, load_config

REPO = HERE.parent.parent
log = logging.getLogger("stats")


CELL_KM = 50.0                      # side of the squares used to compare search coverage before and now


def cells_of(lon: np.ndarray, lat: np.ndarray) -> list[tuple[int, int]]:
    """The 50 km square (EPSG:3413 grid index) that holds each point."""
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:3413", always_xy=True).transform(np.asarray(lon, float), np.asarray(lat, float))
    return list(zip((np.asarray(x) // (CELL_KM * 1000)).astype(int), (np.asarray(y) // (CELL_KM * 1000)).astype(int)))


def coverage_counts(domain: set, before_slump: set, now_slump: set) -> dict:
    """Count the squares where slumps are known, before and now, over one shared set of squares.

    Args:
        domain: Land squares of the survey area.
        before_slump: Squares with a slump in the earlier compilation.
        now_slump: Squares with a slump confirmed in this survey.

    Returns:
        ``n_squares`` (the shared set: ``domain`` plus any slump square of this survey outside it),
        ``n_before_slump``, ``n_now_slump`` (known before or confirmed now) and ``n_new_slump``.
    """
    squares = domain | now_slump
    known_before = before_slump & squares
    return {"n_squares": len(squares), "n_before_slump": len(known_before),
            "n_now_slump": len(known_before | now_slump), "n_new_slump": len(now_slump - known_before)}


def coverage_sets(cfg: dict) -> dict[str, set]:
    """The square sets behind ``coverage_counts``: survey land, earlier slump records, and confirmed slumps.

    Only slump records of the earlier compilation are used. Its "negative" entries were sampled as model
    training data and do not show where earlier studies had looked.
    """
    import cartopy.feature as cfeature
    import shapely

    data = HERE / cfg["data_dir"]
    domain_geom = gpd.read_file(REPO / cfg["survey_domain"]).to_crs(4326).union_all()
    land = shapely.union_all(list(cfeature.NaturalEarthFeature("physical", "land", "50m").geometries()))
    shapely.prepare(domain_geom)
    shapely.prepare(land)
    half = int(6000 / CELL_KM)                               # grid out to 6,000 km from the pole
    ix, iy = np.meshgrid(np.arange(-half, half), np.arange(-half, half))
    cx, cy = (ix.ravel() + 0.5) * CELL_KM * 1000, (iy.ravel() + 0.5) * CELL_KM * 1000
    lon, lat = Transformer.from_crs("EPSG:3413", "EPSG:4326", always_xy=True).transform(cx, cy)
    on = shapely.contains_xy(domain_geom, lon, lat) & shapely.contains_xy(land, lon, lat)
    domain = set(zip(ix.ravel()[on].tolist(), iy.ravel()[on].tolist()))

    arts = gpd.read_file(data / cfg["arts_file"], ignore_geometry=True)
    alon, alat = arts["CentroidLon"].astype(float).to_numpy(), arts["CentroidLat"].astype(float).to_numpy()
    inside = shapely.contains_xy(domain_geom, alon, alat)
    pos = (arts["TrainClass"] == "Positive").to_numpy()
    v = gpd.read_file(data / f"south_rts_verified_{cfg['review_cut']}.gpkg", ignore_geometry=True)
    conf = v[v["qc_verdict"] == "rts"]
    return {"domain": domain,
            "before_slump": set(cells_of(alon[inside & pos], alat[inside & pos])),
            "now_slump": set(cells_of(conf["centroid_lon"], conf["centroid_lat"]))}


def carbon_in_footprint(lon: np.ndarray, lat: np.ndarray, area_m2: np.ndarray,
                        soc_tif: Path, to_kg_per_m2: float) -> dict:
    """Sum soil carbon under a set of slumps: mapped carbon density x slump area.

    Each slump takes the density of the raster cell under its centre point. A
    slump outside the raster or on a NoData cell is left out and counted.

    Args:
        lon: Slump centre longitudes, WGS84 degrees.
        lat: Slump centre latitudes, WGS84 degrees.
        area_m2: Geodesic slump areas in square metres.
        soc_tif: Soil organic carbon content raster.
        to_kg_per_m2: Factor from raster units to kg C per square metre.

    Returns:
        ``tonnes_c``, ``n_used``, ``n_no_data`` and ``area_km2_used``.
    """
    with rasterio.open(soc_tif) as src:
        xs, ys = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True).transform(lon, lat)
        vals = np.array([v[0] for v in src.sample(zip(xs, ys))], dtype="float64")
        nodata = src.nodata
        b = src.bounds
    inside = (xs >= b.left) & (xs <= b.right) & (ys >= b.bottom) & (ys <= b.top)
    ok = inside & np.isfinite(vals) & (vals > 0)
    if nodata is not None:
        ok &= vals != nodata
    kg = (vals[ok] * to_kg_per_m2 * area_m2[ok]).sum()
    return {"tonnes_c": float(kg / 1000.0), "n_used": int(ok.sum()),
            "n_no_data": int((~ok).sum()), "area_km2_used": float(area_m2[ok].sum() / 1e6)}


def sum_layers(tifs: list[Path], out: Path) -> Path:
    """Add carbon layers cell by cell (NoData where any layer is NoData) and write ``out``."""
    if out.exists():
        return out
    with rasterio.open(tifs[0]) as src:
        profile, nodata = src.profile, src.nodata
        total = src.read(1).astype("float32")
        bad = total == nodata if nodata is not None else np.zeros(total.shape, bool)
    for t in tifs[1:]:
        with rasterio.open(t) as src:
            a = src.read(1).astype("float32")
            bad |= a == src.nodata if src.nodata is not None else False
            total += a
    total[bad] = -9999.0
    profile.update(dtype="float32", nodata=-9999.0, compress="deflate")
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(total, 1)
    return out


def build_stats(cfg: dict) -> dict:
    """Read the fetched products and return the dictionary of slide numbers."""
    data = HERE / cfg["data_dir"]
    cut = cfg["review_cut"]
    region = json.loads((data / "region_log.json").read_text())
    agree = json.loads((data / f"review_agreement_{cut}.json").read_text())
    summary = (data / "south_rts_summary.md").read_text(encoding="utf-8")
    imaged = int(re.search(r"Valid imaged area \| ([\d,]+) km", summary).group(1).replace(",", ""))
    version = json.loads((REPO / "data" / "version.json").read_text(encoding="utf-8"))

    v = gpd.read_file(data / f"south_rts_verified_{cut}.gpkg", ignore_geometry=True)
    confirmed = v[v["qc_verdict"] == "rts"]
    high = v[v["rts_class"] == "high_confidence"]

    sets = coverage_sets(cfg)
    coverage = coverage_counts(**sets)
    conf_cells = cells_of(confirmed["centroid_lon"], confirmed["centroid_lat"])
    coverage["new_square_slump_share"] = round(sum(c not in sets["before_slump"] for c in conf_cells) / len(conf_cells), 3)
    c = cfg["carbon"]
    cdir = data / c["dir"]
    top = cdir / c["tif_0_100"]
    deep = sum_layers([top, cdir / c["tif_100_200"], cdir / c["tif_200_300"]], cdir / "socc_0_300_sum.tif")
    carbon = {}
    # Two outlines per slump: "core" is the deployed 0.65 contour (conservative, used on the slide);
    # "envelope" is the 0.30 contour the inventory ships, which is the permissive upper case.
    for label, df in (("confirmed", confirmed), ("high_confidence", high)):
        carbon[label] = {}
        for outline, col in (("core", "area_m2_t65"), ("envelope", "area_m2")):
            args = (df["centroid_lon"].to_numpy(), df["centroid_lat"].to_numpy(), df[col].to_numpy())
            carbon[label][outline] = {"0_1m": carbon_in_footprint(*args, top, c["to_kg_per_m2"]),
                                      "0_3m": carbon_in_footprint(*args, deep, c["to_kg_per_m2"])}

    arts = gpd.read_file(data / cfg["arts_file"], ignore_geometry=True)
    arts_pos = arts[arts["TrainClass"] == "Positive"]
    arts_sites = arts_pos.drop_duplicates("UID")
    north = int((arts_sites["CentroidLat"].astype(float) > cfg["constants"]["survey_north_limit"]).sum())

    vc = agree["verdict_counts"]
    return {
        "n_image_squares": region["n_tiles"],
        "n_source_images": cfg["constants"]["n_source_images"],
        "imaged_km2": imaged,
        "resolution_m": round(region["resolution_m"], 2),
        "n_candidates": agree["polygons_total"],
        "candidate_km2": round(float(v["area_m2"].sum() / 1e6), 1),
        "n_high_confidence": int(len(high)),
        "n_reviewed": agree["polygons_reviewed"],
        "n_confirmed": vc["rts"], "n_rejected": vc["false"], "n_unsure": vc["unsure"],
        "confirmed_km2": round(float(confirmed["area_m2"].sum() / 1e6), 1),
        "n_reviewers": cfg["constants"]["n_reviewers"],
        "coverage": coverage,
        "n_training_squares": version["tile_counts"]["total"],
        "n_models": cfg["constants"]["n_models"],
        "carbon": carbon,
        "arts_n_positive": int(len(arts_pos)),
        "arts_n_sites": int(len(arts_sites)),
        "arts_n_sites_north": north,
        "arts_n_sites_south": int(len(arts_sites)) - north,
        "ground_detail_m": cfg["constants"]["ground_detail_m"],
        "review_cut": cut,
        "built_at": dt.date.today().isoformat(),
    }


def main() -> int:
    """Write ``out/stats.json``; return 0 on success."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    s = build_stats(cfg)
    assert s["n_reviewed"] == s["n_confirmed"] + s["n_rejected"] + s["n_unsure"]
    out = HERE / cfg["out_dir"]
    out.mkdir(exist_ok=True)
    (out / "stats.json").write_text(json.dumps(s, indent=2))
    log.info(json.dumps(s, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
