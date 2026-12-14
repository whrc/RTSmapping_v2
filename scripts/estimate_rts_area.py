"""Estimate the total area of mapped RTS as three numbers, from most conservative to most inclusive.

Combines the reviewed South 2025Q3 inventory with ARTS v6 for a downstream carbon / CH4
upscaling. Read-only: reads the merged census and ARTS, writes one JSON of numbers.
Method, inputs and limitations: `post-inference/rts_area_estimate.md`.

The three numbers:

    conservative  confirmed slumps only, at their 0.65 core outline, no correction for
                  missed slumps; plus ARTS polygons (true outlines, not boxes or points)
                  on ground our confirmed outlines do not cover, anywhere ARTS mapped.
    central       confirmed slumps at the 0.30 outline, plus unreviewed polygons weighted by
                  the census precision of their probability band, divided by the test-region
                  recall; plus ARTS polygons outside our domain. `unsure` counts as not a
                  slump: the reviewers report that the doubtful calls are almost all negatives.
    inclusive     as central, but `unsure` polygons count at the census precision of their
                  band (an upper bound, given the reviewers' report), the recall is the lower
                  end of its 95% interval, and ARTS bounding boxes outside our domain count.

No ground is counted twice. ARTS records merge where they overlap, and ARTS adds only
ground that none of the shapes an estimate already counts covers (`arts_area_km2`).
Inside our domain the central and inclusive numbers rely on the recall correction to stand
for missed slumps, so ARTS is not added there (it would count the same misses twice).

Usage:
    python scripts/estimate_rts_area.py \
        --verified <out-dir of merge_review_verdicts.py>/south_rts_verified.gpkg \
        --arts ARTS_main_dataset_v.6.0.0.geojson \
        --domain domain/circumpolar_south_domain.geojson \
        --out rts_area_estimate.json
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
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.logging import setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

EQUAL_AREA = "+proj=laea +lat_0=90 +lon_0=0 +datum=WGS84"  # north-polar equal-area
# max_prob bands for the census precision; the queue runs by max_prob, so precision is
# a function of it (post-inference/review_campaign.md §3)
PROB_EDGES = [0.30, 0.39, 0.42, 0.45, 0.50, 0.55, 0.65, 0.80, 0.90, 1.0001]
# Test-Realistic object recall of the 0.30 candidate inventory, IoU>=0.3, 215 GT objects,
# with its 95% tile-cluster CI (docs/experiment_ledger.md, "Shipped product rule on
# Test-Realistic")
RECALL = 0.581
RECALL_LOW = 0.512


def band_precision(df: pd.DataFrame) -> pd.Series:
    """Area-weighted census precision per max_prob band: rts area / (rts + false) area.

    `unsure` and unreviewed polygons do not enter the ratio. A band with no decided
    verdict takes the precision of the nearest band above it that has one (the
    unreviewed tail sits at the bottom of the queue).

    Args:
        df: polygons with `max_prob`, `area_m2` and `qc` in {rts, false, unsure, none}.

    Returns:
        Precision indexed by band (pd.Interval), lowest band first.
    """
    band = pd.cut(df["max_prob"], PROB_EDGES, right=False)
    area = df.groupby([band, df["qc"]], observed=False)["area_m2"].sum().unstack(fill_value=0.0)
    rts = area["rts"] if "rts" in area else 0.0
    false = area["false"] if "false" in area else 0.0
    p = (rts / (rts + false)).replace([np.inf], np.nan)
    return p.bfill()


def map_area_km2(df: pd.DataFrame, recall: float, recall_low: float) -> dict[str, float]:
    """The map's share of the three numbers, in km², plus the parts they are built from.

    Args:
        df: polygons with `max_prob`, `area_m2`, `area_m2_t65` and `qc`.
        recall: recall for the central number.
        recall_low: recall for the inclusive number.

    Returns:
        A dict of the parts (confirmed areas, weighted unsure and unreviewed areas) and the
        three map numbers, all in km².
    """
    p = band_precision(df)
    w = pd.cut(df["max_prob"], PROB_EDGES, right=False).map(p).astype(float)
    km2 = 1e-6
    conf = df["qc"] == "rts"
    unsure = df["qc"] == "unsure"
    none = df["qc"] == "none"
    parts = {
        "confirmed_core": df.loc[conf, "area_m2_t65"].sum() * km2,
        "confirmed_wide": df.loc[conf, "area_m2"].sum() * km2,
        "unsure_wide": df.loc[unsure, "area_m2"].sum() * km2,
        "unsure_weighted": (df.loc[unsure, "area_m2"] * w[unsure]).sum() * km2,
        "unreviewed_wide": df.loc[none, "area_m2"].sum() * km2,
        "unreviewed_weighted": (df.loc[none, "area_m2"] * w[none]).sum() * km2,
    }
    parts["conservative"] = parts["confirmed_core"]
    parts["central"] = (parts["confirmed_wide"] + parts["unreviewed_weighted"]) / recall
    parts["inclusive"] = (parts["confirmed_wide"] + parts["unsure_weighted"]
                          + parts["unreviewed_weighted"]) / recall_low
    return {k: float(v) for k, v in parts.items()}


def dissolve_parts(geoms: gpd.GeoSeries) -> gpd.GeoSeries:
    """Merge overlapping shapes and return the disjoint pieces (one per merged footprint)."""
    merged = shapely.union_all(shapely.make_valid(geoms.values))
    return gpd.GeoSeries([merged], crs=geoms.crs).explode(index_parts=False).reset_index(drop=True)


def outside_domain(parts: gpd.GeoSeries, domain: shapely.Geometry) -> gpd.GeoSeries:
    """The pieces of each shape that lie outside the domain (shapes fully inside drop out)."""
    shapely.prepare(domain)
    inside = shapely.contains(domain, parts.values)
    touch = shapely.intersects(domain, parts.values) & ~inside
    geoms = parts.values.copy()
    geoms[touch] = shapely.difference(geoms[touch], domain)
    out = gpd.GeoSeries(geoms[~inside], crs=parts.crs)
    return out[~out.is_empty].reset_index(drop=True)


def area_not_covered(parts: gpd.GeoSeries, cover: gpd.GeoSeries) -> float:
    """Area (m²) of the parts that no cover shape covers; cover shapes may overlap each other.

    This is how ARTS is de-duplicated against what is already counted: ARTS adds only
    the ground that lies outside every shape counted before it.
    """
    left = gpd.GeoDataFrame(geometry=parts.reset_index(drop=True))
    right = gpd.GeoDataFrame(geometry=cover.reset_index(drop=True))
    pairs = gpd.sjoin(left, right, predicate="intersects")
    total = float(left.area.sum())
    for i, idx in pairs.groupby(level=0)["index_right"]:
        part = left.geometry.values[i]
        covered = shapely.intersection(part, shapely.union_all(right.geometry.values[idx.values]))
        total -= float(shapely.area(covered))
    return total


def arts_area_km2(arts: gpd.GeoDataFrame, domain: shapely.Geometry, confirmed: gpd.GeoSeries,
                  counted: gpd.GeoSeries) -> dict[str, float]:
    """ARTS slump records, de-duplicated within ARTS and against our map, in km².

    Within ARTS, overlapping records merge into one footprint. Against our map, each
    estimate takes only ARTS ground that nothing it already counts covers:

    - conservative: ARTS true outlines, anywhere, off our confirmed outlines;
    - central: ARTS true outlines outside our domain, off every polygon of ours the
      estimate counts (`counted`);
    - inclusive: the central part, plus ARTS bounding boxes outside our domain, off
      both the ARTS true outlines and `counted`.

    Args:
        arts: ARTS records in the equal-area CRS.
        domain: our South inference domain, same CRS.
        confirmed: our confirmed slump outlines (0.30), same CRS.
        counted: every polygon of ours with a non-zero weight in central or inclusive.

    Returns:
        Record counts, raw / merged / outside-domain areas, and the three ARTS additions.
    """
    pos = arts[(arts["TrainClass"] == "Positive") & arts.geometry.notna()]
    out: dict[str, float] = {"n_points": int((pos["LabelType"] == "Point").sum())}
    parts: dict[str, gpd.GeoSeries] = {}
    for key, label in (("poly", "Polygon"), ("box", "Bounding Box")):
        recs = pos[pos["LabelType"] == label].geometry
        parts[key] = dissolve_parts(recs)
        parts[f"{key}_out"] = outside_domain(parts[key], domain)
        out[f"n_{key}"] = int(len(recs))
        out[f"{key}_raw"] = float(shapely.area(shapely.make_valid(recs.values)).sum()) * 1e-6
        out[f"{key}_merged"] = float(parts[key].area.sum()) * 1e-6
        out[f"{key}_out_domain"] = float(parts[f"{key}_out"].area.sum()) * 1e-6
        out[f"{key}_in_domain"] = out[f"{key}_merged"] - out[f"{key}_out_domain"]
    out["add_conservative"] = area_not_covered(parts["poly"], confirmed) * 1e-6
    out["add_central"] = area_not_covered(parts["poly_out"], counted) * 1e-6
    boxes = area_not_covered(parts["box_out"], pd.concat([parts["poly"], counted], ignore_index=True))
    out["add_inclusive"] = out["add_central"] + boxes * 1e-6
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--verified", required=True, help="south_rts_verified.gpkg (merged census)")
    ap.add_argument("--arts", required=True, help="ARTS v6 main dataset GeoJSON")
    ap.add_argument("--domain", required=True, help="South inference domain GeoJSON")
    ap.add_argument("--out", required=True, help="output JSON")
    ap.add_argument("--recall", type=float, default=RECALL)
    ap.add_argument("--recall-low", type=float, default=RECALL_LOW)
    args = ap.parse_args()
    setup_logging()

    v = gpd.read_file(args.verified).to_crs(EQUAL_AREA)
    v["qc"] = v["qc_verdict"].fillna("none")
    n = v["qc"].value_counts().to_dict()
    logger.info("census: %d polygons, %s", len(v), n)
    m = map_area_km2(v, args.recall, args.recall_low)

    domain = shapely.union_all(gpd.read_file(args.domain).to_crs(EQUAL_AREA).geometry.values)
    arts = gpd.read_file(args.arts).to_crs(EQUAL_AREA)
    geoms = gpd.GeoSeries(shapely.make_valid(v.geometry.values), crs=EQUAL_AREA)
    a = arts_area_km2(arts, domain, confirmed=geoms[(v["qc"] == "rts").values],
                      counted=geoms[(v["qc"] != "false").values])

    totals = {
        "conservative": m["conservative"] + a["add_conservative"],
        "central": m["central"] + a["add_central"],
        "inclusive": m["inclusive"] + a["add_inclusive"],
    }
    result = {"census_counts": n, "recall": args.recall, "recall_low": args.recall_low,
              "band_precision": {str(k): (None if np.isnan(x) else round(float(x), 4))
                                 for k, x in band_precision(v).items()},
              "map_km2": m, "arts_km2": a,
              "total_km2": totals}
    Path(args.out).write_text(json.dumps(result, indent=2))
    for k, x in totals.items():
        logger.info("%-12s %8.1f km²", k, x)
    logger.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
