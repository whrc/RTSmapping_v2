"""Embedding post-filter ablation: fit and score every filter on the census verdicts.

Experiment: can a logistic regression on public embeddings tell real RTS polygons from false
ones better than what is free (model confidence, polygon shape, coordinates)?
Success criterion, fixed before any result (docs/embedding_postfilter.md §5): at 99% retention a
candidate's precision is at least 3 points above the free baseline's, and it passes the
equal-treatment check.

Inputs (no network):
    --verdicts    review_verdicts.csv from scripts/merge_review_verdicts.py (rts_id, qc_verdict)
    --attrs       south_rts_attributes.parquet
    --regions     domain/circumpolar_subregions.geojson
    --splits      splits.yaml of D1.0
    --embeddings  name=file.parquet ... from scripts/sample_polygon_embeddings.py (optional)

The free filters and the control are scored first. The candidates are scored only if the
equal-treatment check flags the control (spec §5, "The control comes first").

Usage:
    python scripts/eval_postfilter.py --verdicts review_verdicts.csv \
        --attrs south_rts_attributes.parquet --regions domain/circumpolar_subregions.geojson \
        --splits splits.yaml --embeddings alphaearth=emb_alphaearth.parquet --out-dir out/
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from pyproj import Transformer
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.diag_fp_census import assign_split  # noqa: E402
from scripts.estimate_rts_area import EQUAL_AREA  # noqa: E402
from utils.logging import setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

NO_REGION = "(none)"

# Feature sets of the free filters (spec §3). The embedding columns are added in embedding_sets().
F0 = ["max_prob", "mean_prob"]
F1 = F0 + ["log_area", "compactness", "t65_share", "nodata_frac"]
F2 = F1 + ["ux", "uy", "uz"]
BASES = {"F1": F1, "F2": F2}

# Cheapest first; decides between two passing candidates that cannot be told apart (spec §5).
COST_ORDER = ["terrifi", "alphaearth", "tessera"]


# --------------------------------------------------------------------------
# the census table
# --------------------------------------------------------------------------
def cell_ids(x: np.ndarray, y: np.ndarray, size_m: float) -> np.ndarray:
    """Label of the square cell of side ``size_m`` that holds each point.

    Args:
        x, y: coordinates in metres (the north-polar equal-area grid).
        size_m: cell side in metres.

    Returns:
        One string label per point, ``"<column>_<row>"``.
    """
    cx = np.floor(np.asarray(x) / size_m).astype(np.int64)
    cy = np.floor(np.asarray(y) / size_m).astype(np.int64)
    return np.char.add(np.char.add(cx.astype(str), "_"), cy.astype(str))


def add_features(df: pd.DataFrame, cell_m: float) -> pd.DataFrame:
    """Add the label, the free features, the equal-area coordinates and the cell.

    Args:
        df: needs ``qc_verdict`` and the attribute columns of ``south_rts_attributes.parquet``.
        cell_m: block size in metres.

    Returns:
        A copy with ``y`` (1 rts, 0 false, NaN unsure), ``log_area``, ``compactness``,
        ``t65_share``, ``ux/uy/uz``, ``ea_x/ea_y``, ``cell`` and ``abs_lat``.
    """
    out = df.copy()
    out["y"] = out["qc_verdict"].map({"rts": 1.0, "false": 0.0})
    out["log_area"] = np.log10(out["area_m2"])
    out["compactness"] = 4 * np.pi * out["area_m2"] / out["perimeter_m"] ** 2
    out["t65_share"] = out["area_m2_t65"] / out["area_m2"]
    lon, lat = np.radians(out["centroid_lon"].to_numpy()), np.radians(out["centroid_lat"].to_numpy())
    # Unit vector on the sphere: a linear model sees no break at 180 degrees longitude.
    out["ux"], out["uy"], out["uz"] = np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)
    t = Transformer.from_crs("EPSG:4326", EQUAL_AREA, always_xy=True)
    out["ea_x"], out["ea_y"] = t.transform(out["centroid_lon"].to_numpy(), out["centroid_lat"].to_numpy())
    out["cell"] = cell_ids(out["ea_x"].to_numpy(), out["ea_y"].to_numpy(), cell_m)
    out["abs_lat"] = out["centroid_lat"].abs()
    return out


def load_census(verdicts: str | Path, attrs: str | Path, regions: str | Path,
                splits: str | Path, cell_m: float) -> pd.DataFrame:
    """One row per reviewed polygon: verdict, attributes, ecoregion, split and features."""
    v = pd.read_csv(verdicts)
    a = pd.read_parquet(attrs)
    df = v.merge(a, on="rts_id", how="left", validate="one_to_one").reset_index(drop=True)
    if df["max_prob"].isna().any():
        raise ValueError("verdicts name polygons that the attribute table does not carry")
    df = assign_split(df, regions, splits)
    df["region"] = df["region"].fillna(NO_REGION)
    return add_features(df, cell_m)


def attach_embeddings(df: pd.DataFrame, specs: list[str]) -> tuple[pd.DataFrame, dict[str, dict[str, list[str]]]]:
    """Join the sampled embeddings by ``rts_id``.

    A file from ``sample_polygon_embeddings.py`` holds ``rts_id`` and the columns ``p_*``
    (polygon mean) and ``r_*`` (ring mean), or ``c_*`` (value at the centroid). Where a
    source has both ``p`` and ``r``, the difference ``d = p - r`` is added.

    Args:
        df: the census table.
        specs: ``["name=path.parquet", ...]``.

    Returns:
        The table with the new columns, and ``{source: {kind: [columns]}}``.
    """
    groups: dict[str, dict[str, list[str]]] = {}
    for spec in specs:
        name, path = spec.split("=", 1)
        e = pd.read_parquet(path)
        cols: dict[str, list[str]] = {}
        parts = [e[["rts_id"]]]
        for kind in ("p", "r", "c"):
            src = sorted(c for c in e.columns if c.startswith(f"{kind}_"))
            if src:
                cols[kind] = [f"{name}_{c}" for c in src]
                parts.append(e[src].set_axis(cols[kind], axis=1))
        if "p" in cols and "r" in cols:
            cols["d"] = [c.replace(f"{name}_p_", f"{name}_d_") for c in cols["p"]]
            diff = parts[1].to_numpy() - parts[2].to_numpy()
            parts.append(pd.DataFrame(diff, columns=cols["d"], index=e.index))
        df = df.merge(pd.concat(parts, axis=1), on="rts_id", how="left", validate="one_to_one")
        groups[name] = cols
    return df, groups


def hard_regions(df: pd.DataFrame, min_false_rate: float, min_polygons: int) -> list[str]:
    """Ecoregions in which most polygons with a firm verdict are false.

    Used only to check and to report (spec §5); no filter takes it as an input.
    """
    firm = df[df["y"].notna() & (df["region"] != NO_REGION)]
    g = firm.groupby("region")["y"].agg(["size", "mean"])
    return sorted(g.index[(g["size"] >= min_polygons) & (1 - g["mean"] >= min_false_rate)])


# --------------------------------------------------------------------------
# validation: spatial blocks with a buffer
# --------------------------------------------------------------------------
def make_folds(df: pd.DataFrame, n_splits: int, seed: int) -> np.ndarray:
    """Fold index of every polygon; a cell is never in two folds."""
    from sklearn.model_selection import StratifiedGroupKFold

    fold = np.full(len(df), -1)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, test) in enumerate(sgkf.split(np.zeros(len(df)), df["qc_verdict"], groups=df["cell"])):
        fold[test] = k
    return fold


def far_from(points: np.ndarray, others: np.ndarray, buffer_m: float) -> np.ndarray:
    """True for each of ``points`` that lies at least ``buffer_m`` from every one of ``others``."""
    if len(others) == 0:
        return np.ones(len(points), dtype=bool)
    d, _ = cKDTree(others).query(points, k=1)
    return d >= buffer_m


def build_model(numeric: list[str], categorical: list[str], cfg: dict, kind: str = "logreg"):
    """The one model every filter uses: standardise, then L2 logistic regression."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    if kind == "gbm":
        return HistGradientBoostingClassifier(random_state=cfg["seed"])
    steps = [("num", StandardScaler(), numeric)]
    if categorical:
        steps.append(("cat", OneHotEncoder(handle_unknown="ignore"), categorical))
    clf = LogisticRegression(C=cfg["logreg_C"], max_iter=cfg["logreg_max_iter"])
    return Pipeline([("prep", ColumnTransformer(steps)), ("clf", clf)])


def oof_scores(df: pd.DataFrame, features: list[str], fold: np.ndarray, cfg: dict,
               categorical: list[str] | None = None, kind: str = "logreg") -> tuple[np.ndarray, list[dict]]:
    """Score every polygon with a model that did not see its cell.

    Leakage audit (does the training set hold indirect information about a test polygon?):
      * neighbours share terrain, imagery and embedding pixels -> whole cells are held out,
        and training polygons within the buffer of any test polygon are dropped;
      * scaling is inside the Pipeline, so it is fitted on the training side only;
      * no feature is derived from the verdicts; the ecoregion name enters the control only;
      * `unsure` polygons are never fitted on.

    Args:
        df: the census table with ``y``, ``ea_x``, ``ea_y`` and the feature columns.
        features: numeric feature columns.
        fold: fold index per row, from ``make_folds``.
        cfg: ``buffer_km``, ``logreg_C``, ``logreg_max_iter``, ``seed``.
        categorical: one-hot columns (the control filter only).
        kind: ``"logreg"`` or ``"gbm"``.

    Returns:
        The out-of-fold score of every row (``+inf`` where a feature is missing: a polygon
        that cannot be judged is kept), and one report row per fold.
    """
    categorical = categorical or []
    cols = features + categorical
    y = df["y"].to_numpy()
    ok = df[features].notna().all(axis=1).to_numpy()
    xy = df[["ea_x", "ea_y"]].to_numpy()
    scores = np.full(len(df), np.inf)
    report: list[dict] = []
    for k in np.unique(fold):
        test = fold == k
        cand = np.flatnonzero(~test & ~np.isnan(y) & ok)
        train = cand[far_from(xy[cand], xy[test], cfg["buffer_km"] * 1000.0)]
        model = build_model(features, categorical, cfg, kind)
        model.fit(df.iloc[train][cols], y[train])
        te = np.flatnonzero(test & ok)
        scores[te] = model.decision_function(df.iloc[te][cols])
        gap, _ = cKDTree(xy[train]).query(xy[test], k=1)
        report.append({"fold": int(k), "n_train": int(len(train)),
                       "n_dropped_by_buffer": int(len(cand) - len(train)),
                       "n_test": int(test.sum()), "n_test_scored": int(len(te)),
                       "min_train_test_m": float(gap.min())})
    return scores, report


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def threshold_at_retention(scores: np.ndarray, real: np.ndarray, retention: float,
                           weight: np.ndarray | None = None) -> float:
    """The score ``t`` such that keeping ``score >= t`` keeps at least ``retention`` of the real RTS.

    Polygons are removed from the lowest score upwards for as long as the removed real RTS
    stay within ``1 - retention`` of all real RTS (counted by ``weight`` if given).
    """
    order = np.argsort(scores, kind="stable")
    w = real.astype(float) if weight is None else weight * real
    cum = np.cumsum(w[order])
    j = int(np.searchsorted(cum, (1.0 - retention) * cum[-1], side="right"))
    return float(scores[order[min(j, len(order) - 1)]])


def _finite(scores: np.ndarray) -> np.ndarray:
    """Replace ``+inf`` (kept, not judged) by a value above every finite score."""
    fin = scores[np.isfinite(scores)]
    top = (fin.max() if len(fin) else 0.0) + 1.0
    return np.where(np.isfinite(scores), scores, top)


def auroc(scores: np.ndarray, y: np.ndarray) -> float:
    """AUROC of real against false; NaN if one class is missing."""
    from sklearn.metrics import roc_auc_score

    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, _finite(scores)))


def within_region_auroc(scores: np.ndarray, y: np.ndarray, region: np.ndarray) -> float:
    """AUROC over pairs of one real and one false polygon from the same ecoregion.

    A filter that only knows the region ranks every such pair by chance, so it scores 0.5 here.
    """
    num = den = 0.0
    for r in np.unique(region):
        m = region == r
        pos = float(y[m].sum())
        neg = float(m.sum() - pos)
        if pos and neg:
            num += pos * neg * auroc(scores[m], y[m])
            den += pos * neg
    return num / den if den else float("nan")


def evaluate(scores: np.ndarray, df: pd.DataFrame, hard: dict[str, np.ndarray], retention: float) -> dict:
    """Figures of one filter at the threshold that keeps ``retention`` of the real RTS.

    Args:
        scores: out-of-fold score per row of ``df``.
        df: the census table (firm and unsure rows).
        hard: ``{label: bool mask over df}`` marking polygons in hard regions.
        retention: the operating point.

    Returns:
        Threshold, counts, precision, retention by count and by area, the precision that counts
        kept `unsure` polygons as not RTS, AUROC, and for each group of hard regions: the real
        RTS kept, the false polygons removed, and the AUROC over pairs from the same region.
    """
    y = df["y"].to_numpy()
    firm = ~np.isnan(y)
    real, false = y == 1, y == 0
    thr = threshold_at_retention(scores[firm], real[firm], retention)
    kept = scores >= thr
    tp, fp = int((kept & real).sum()), int((kept & false).sum())
    area, region = df["area_m2"].to_numpy(), df["region"].to_numpy()
    out = {
        "threshold": thr,
        "kept": tp + fp, "real_kept": tp, "false_kept": fp,
        "real_lost": int((~kept & real).sum()), "false_removed": int((~kept & false).sum()),
        "precision": tp / (tp + fp),
        "retention": tp / int(real.sum()),
        "retention_by_area": float(area[kept & real].sum() / area[real].sum()),
        "share_false_removed": float((~kept & false).sum() / false.sum()),
        "unsure_kept": int((kept & ~firm).sum()),
        "precision_unsure_as_false": tp / (tp + fp + int((kept & ~firm).sum())),
        "not_judged": int(np.isinf(scores[firm]).sum()),
        "auroc": auroc(scores[firm], y[firm]),
        "auroc_within_region": within_region_auroc(scores[firm], y[firm], region[firm]),
    }
    for label, mask in hard.items():
        h, m = real & mask, firm & mask
        out[f"{label}_real"] = int(h.sum())
        out[f"{label}_real_kept"] = int((kept & h).sum())
        out[f"{label}_keep"] = float((kept & h).sum() / h.sum()) if h.sum() else float("nan")
        out[f"{label}_false"] = int((false & mask).sum())
        out[f"{label}_false_removed"] = int((~kept & false & mask).sum())
        out[f"{label}_auroc_within_region"] = within_region_auroc(scores[m], y[m], region[m])
    return out


def group_table(kept: np.ndarray, df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Per group of ``by``: polygons removed, real RTS lost, precision before and after."""
    y = df["y"].to_numpy()
    real, gone = y == 1, ~np.asarray(kept)
    d = pd.DataFrame({by: df[by].astype(str).to_numpy(), "n_firm": 1, "real": real, "false": y == 0,
                      "removed": gone, "real_lost": gone & real, "false_removed": gone & (y == 0)})
    out = d[~np.isnan(y)].groupby(by).sum().astype(int)
    out["precision_before"] = out["real"] / out["n_firm"]
    left = out["n_firm"] - out["removed"]
    out["precision_after"] = (out["real"] - out["real_lost"]) / left.where(left > 0)
    return out.reset_index()


def cell_bootstrap(df: pd.DataFrame, scores: dict[str, np.ndarray], hard: dict[str, np.ndarray],
                   retention: float, n_boot: int, seed: int) -> dict[str, dict[str, np.ndarray]]:
    """Resample cells with replacement; set every filter's threshold again in each replicate.

    The models are not refitted, so the spread describes the evaluation sample only.

    Returns:
        ``{filter: {"precision": [n_boot], "<hard label>_keep": [n_boot]}}`` and
        ``{"none": {"precision": [n_boot]}}`` for no filter.
    """
    y_all = df["y"].to_numpy()
    firm = ~np.isnan(y_all)
    real = (y_all[firm] == 1).astype(float)
    code, _ = pd.factorize(df["cell"].to_numpy()[firm])
    n_cells = int(code.max()) + 1
    s = {name: v[firm] for name, v in scores.items()}
    order = {name: np.argsort(v, kind="stable") for name, v in s.items()}
    hmask = {label: m[firm].astype(float) for label, m in hard.items()}
    out = {name: {"precision": np.full(n_boot, np.nan),
                  **{f"{label}_keep": np.full(n_boot, np.nan) for label in hard}} for name in s}
    out["none"] = {"precision": np.full(n_boot, np.nan)}
    rng = np.random.default_rng(seed)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n_cells, n_cells), minlength=n_cells)[code].astype(float)
        wr = w * real
        tot_real = wr.sum()
        if tot_real == 0:
            continue
        out["none"]["precision"][b] = tot_real / w.sum()
        hard_tot = {label: (wr * m).sum() for label, m in hmask.items()}
        for name, o in order.items():
            cum = np.cumsum(wr[o])
            j = min(int(np.searchsorted(cum, (1.0 - retention) * tot_real, side="right")), len(o) - 1)
            kept = s[name] >= s[name][o[j]]
            out[name]["precision"][b] = (wr * kept).sum() / (w * kept).sum()
            for label, m in hmask.items():
                if hard_tot[label] > 0:
                    out[name][f"{label}_keep"][b] = (wr * m * kept).sum() / hard_tot[label]
    return out


def interval(values: np.ndarray, level: float) -> tuple[float, float]:
    """Percentile interval of the bootstrap values, NaN replicates ignored."""
    lo, hi = np.nanpercentile(values, [50 * (1 - level), 50 * (1 + level)])
    return float(lo), float(hi)


# --------------------------------------------------------------------------
# the filters and the decision rule
# --------------------------------------------------------------------------
def free_sets() -> dict[str, dict]:
    """The filters that need no embedding (spec §3): F0, F1, F2 and the control."""
    return {
        "F0": {"features": F0, "role": "free"},
        "F1": {"features": F1, "role": "free"},
        "F2": {"features": F2, "role": "free"},
        "control": {"features": F1, "categorical": ["region"], "role": "control"},
    }


def embedding_sets(emb: dict[str, dict[str, list[str]]], base: str) -> dict[str, dict]:
    """The filters that read an embedding, built on the free baseline in force (spec §3).

    Roles: ``candidate`` (the baseline plus the whole embedding), ``variant`` (polygon mean,
    ring mean or their difference; reported, not a candidate) and ``embedding-only``.
    """
    sets: dict[str, dict] = {}
    for src, cols in emb.items():
        main = cols.get("p", []) + cols.get("r", []) + cols.get("c", [])
        sets[f"{base}+{src}"] = {"features": BASES[base] + main, "role": "candidate", "source": src}
        if "p" in cols and "r" in cols:
            for tag, kind in (("p", "p"), ("r", "r"), ("p-r", "d")):
                sets[f"{base}+{src}[{tag}]"] = {"features": BASES[base] + cols[kind], "role": "variant",
                                                "source": src}
        sets[f"{src} only"] = {"features": main, "role": "embedding-only", "source": src}
    return sets


def equal_treatment(point: dict, boot: dict, name: str, label: str, level: float) -> dict:
    """Does ``name`` keep as large a share of the hard regions' real RTS as F1 does?

    Fails if the whole interval of the difference lies below 0 (spec §5, rule 2).
    """
    key = f"{label}_keep"
    lo, hi = interval(boot[name][key] - boot["F1"][key], level)
    return {"keep": point[name][key], "keep_F1": point["F1"][key],
            "diff": point[name][key] - point["F1"][key], "lo": lo, "hi": hi, "fails": bool(hi < 0)}


def gain(point: dict, boot: dict, name: str, base: str, level: float, min_gain: float) -> dict:
    """Precision of ``name`` above ``base`` at the operating point (spec §5, rule 1)."""
    g = point[name]["precision"] - point[base]["precision"]
    lo, hi = interval(boot[name]["precision"] - boot[base]["precision"], level)
    return {"gain": g, "lo": lo, "hi": hi, "passes": bool(g >= min_gain and lo > 0)}


def decide(point: dict, boot: dict, sets: dict[str, dict], cfg: dict, label: str = "hard") -> dict:
    """Apply the decision rule of spec §5 to the point figures and the bootstrap.

    Returns:
        The control's check, the free baseline in force, whether a filter is worth having,
        each candidate's two rules (with the polygon-minus-ring fallback), and the best one.
    """
    level, min_gain = cfg["interval"], cfg["min_gain"]
    out: dict = {"control": equal_treatment(point, boot, "control", label, level),
                 "F2": equal_treatment(point, boot, "F2", label, level)}
    out["control_flagged"] = out["control"]["fails"]
    base = "F1" if out["F2"]["fails"] else "F2"
    out["baseline"] = base
    out["baseline_vs_no_filter"] = gain(point, boot, base, "none", level, min_gain)
    out["candidates"] = {}
    for name, spec in sets.items():
        if spec["role"] != "candidate":
            continue
        read = name
        check = equal_treatment(point, boot, name, label, level)
        fallback = f"{name}[p-r]"
        if check["fails"] and fallback in sets:      # the one fallback of spec §5
            read, check = fallback, equal_treatment(point, boot, fallback, label, level)
        g = gain(point, boot, read, base, level, min_gain)
        out["candidates"][name] = {"read": read, "source": spec["source"], "gain": g, "check": check,
                                   "passes": bool(g["passes"] and not check["fails"])}
    passing = {n: c for n, c in out["candidates"].items() if c["passes"]}
    out["best"] = None
    if passing:
        top = max(passing, key=lambda n: passing[n]["gain"]["gain"])
        tied = [top]
        for n, c in passing.items():
            if n != top:
                lo, hi = interval(boot[passing[top]["read"]]["precision"] - boot[c["read"]]["precision"], level)
                if lo <= 0 <= hi:
                    tied.append(n)
        rank = {s: i for i, s in enumerate(COST_ORDER)}
        out["best"] = min(tied, key=lambda n: rank.get(passing[n]["source"], len(rank)))
        out["tied_with_best"] = tied
    return out


# --------------------------------------------------------------------------
# what the data looks like (spec §8)
# --------------------------------------------------------------------------
def add_bands(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add ``max_prob_band`` and ``abs_lat_band`` with the edges of the config."""
    out = df.copy()
    out["max_prob_band"] = pd.cut(out["max_prob"], bins=cfg["max_prob_edges"], right=False).astype(str)
    out["abs_lat_band"] = pd.cut(out["abs_lat"], bins=cfg["abs_lat_edges"], right=False).astype(str)
    return out


def describe_data(df: pd.DataFrame, fold: np.ndarray, hard: dict[str, list[str]],
                  emb: dict[str, dict[str, list[str]]], out_dir: Path) -> dict:
    """Write the tables and the fold map that are read before any model; return the scalar facts."""
    firm = df[df["y"].notna()]
    facts: dict = {
        "polygons": int(len(df)), "verdicts": df["qc_verdict"].value_counts().to_dict(),
        "firm": int(len(firm)), "real": int(firm["y"].sum()), "false": int((firm["y"] == 0).sum()),
        "precision_no_filter": float(firm["y"].mean()),
        "max_prob_min": float(df["max_prob"].min()),
        "area_m2_quantiles": firm["area_m2"].quantile([0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]).round(0).to_dict(),
        "share_below_100_m2": float((firm["area_m2"] < 100).mean()),
        "share_below_400_m2": float((firm["area_m2"] < 400).mean()),
        "cells": int(df["cell"].nunique()),
        "largest_cell_share": float(df["cell"].value_counts(normalize=True).iloc[0]),
    }
    for label, regions in hard.items():
        h = firm[firm["region"].isin(regions)]
        facts[label] = {"regions": regions, "n_regions": len(regions), "real": int(h["y"].sum()),
                        "false": int((h["y"] == 0).sum()),
                        "share_of_all_false": float((h["y"] == 0).sum() / (firm["y"] == 0).sum())}

    reg = df.groupby("region").agg(
        split=("split", "first"), rts=("qc_verdict", lambda s: int((s == "rts").sum())),
        false=("qc_verdict", lambda s: int((s == "false").sum())),
        unsure=("qc_verdict", lambda s: int((s == "unsure").sum())))
    reg["false_rate"] = reg["false"] / (reg["rts"] + reg["false"]).where(reg["rts"] + reg["false"] > 0)
    reg["hard"] = reg.index.isin(hard["hard"])
    reg.sort_values("false", ascending=False).to_csv(out_dir / "data_regions.csv")
    for by in ("max_prob_band", "abs_lat_band", "split"):
        t = df.groupby(by)["qc_verdict"].value_counts().unstack(fill_value=0)
        t["false_rate"] = t["false"] / (t["rts"] + t["false"])
        t.to_csv(out_dir / f"data_{by}.csv")

    folds = pd.DataFrame({"fold": fold, "verdict": df["qc_verdict"].to_numpy(), "cell": df["cell"].to_numpy()})
    ft = folds.groupby("fold")["verdict"].value_counts().unstack(fill_value=0)
    ft["cells"] = folds.groupby("fold")["cell"].nunique()
    ft["real_share"] = ft["rts"] / (ft["rts"] + ft["false"])
    ft.to_csv(out_dir / "data_folds.csv")

    cover = {}
    for src, cols in emb.items():
        first = (cols.get("p") or cols.get("c"))[0]
        has = df[first].notna()
        cover[src] = {"coverage": float(has.mean()),
                      "by_abs_lat_band": has.groupby(df["abs_lat_band"]).mean().round(4).to_dict()}
        if "r" in cols:
            cover[src]["ring_coverage"] = float(df[cols["r"][0]].notna().mean())
    facts["embedding_coverage"] = cover
    _fold_map(df, fold, out_dir / "folds.png")
    return facts


def _fold_map(df: pd.DataFrame, fold: np.ndarray, path: Path) -> None:
    """Draw the cells on the north-polar equal-area grid, coloured by fold."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = pd.DataFrame({"x": df["ea_x"].to_numpy(), "y": df["ea_y"].to_numpy(), "fold": fold,
                      "cell": df["cell"].to_numpy()}).groupby("cell").agg(
                          x=("x", "mean"), y=("y", "mean"), fold=("fold", "first"), n=("x", "size"))
    fig, ax = plt.subplots(figsize=(8, 8))
    for k, g in c.groupby("fold"):
        ax.scatter(g["x"] / 1e3, g["y"] / 1e3, s=4 + 2 * np.sqrt(g["n"]), alpha=0.7, label=f"fold {k}",
                   edgecolors="none")
    ax.set_aspect("equal")
    ax.set_xlabel("north-polar equal-area x (km)")
    ax.set_ylabel("y (km)")
    ax.set_title(f"{len(c):,} cells of 50 km, by fold (marker size: polygons in the cell)")
    ax.legend(frameon=False, markerscale=1.5)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def _pct(v: float, digits: int = 1) -> str:
    return "n/a" if v is None or np.isnan(v) else f"{100 * v:.{digits}f}"


def summary_markdown(point: dict, boot: dict, sets: dict[str, dict], decision: dict, facts: dict,
                     others: dict[float, dict], side: dict, cfg: dict) -> str:
    """The tables of the result, ready for docs/embedding_postfilter.md."""
    level, base = cfg["interval"], decision["baseline"]
    ret = cfg["retention"]
    lines = [
        f"Evaluation population: {facts['firm']:,} polygons with a firm verdict "
        f"({facts['real']:,} real, {facts['false']:,} false); precision with no filter "
        f"{_pct(facts['precision_no_filter'])}%. Hard regions: {facts['hard']['n_regions']} with "
        f"{facts['hard']['real']} real RTS and {_pct(facts['hard']['share_of_all_false'])}% of all false polygons.",
        "",
        f"All figures at the threshold that keeps {_pct(ret, 0)}% of the real RTS; intervals are "
        f"{_pct(level, 0)}% over {cfg['n_boot']:,} cell-bootstrap replicates.",
        "",
        f"| filter | role | precision % | gain over {base}, points | false removed | real lost | "
        "retention by area % | precision %, unsure as not RTS | hard-region real kept | "
        "difference to F1, points | AUROC | AUROC within region | not judged |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, spec in sets.items():
        p = point[name]
        g = gain(point, boot, name, base, level, cfg["min_gain"])
        c = equal_treatment(point, boot, name, "hard", level)
        lines.append(
            f"| {name} | {spec['role']} | {_pct(p['precision'])} | "
            f"{100 * g['gain']:+.1f} [{100 * g['lo']:+.1f}, {100 * g['hi']:+.1f}] | "
            f"{p['false_removed']:,} ({_pct(p['share_false_removed'])}%) | {p['real_lost']} | "
            f"{_pct(p['retention_by_area'], 2)} | {_pct(p['precision_unsure_as_false'])} | "
            f"{p['hard_real_kept']}/{p['hard_real']} ({_pct(p['hard_keep'])}%) | "
            f"{100 * c['diff']:+.1f} [{100 * c['lo']:+.1f}, {100 * c['hi']:+.1f}]"
            f"{' FAILS' if c['fails'] else ''} | {p['auroc']:.3f} | {p['auroc_within_region']:.3f} | "
            f"{p['not_judged']} |")
    first = point[next(iter(sets))]
    lines += ["", f"Where each filter acts. Hard regions hold {first['hard_false']:,} false polygons and "
              f"{first['hard_real']:,} real RTS; the other regions hold {facts['false'] - first['hard_false']:,} "
              f"and {facts['real'] - first['hard_real']:,}.", "",
              "| filter | hard regions: false removed | hard regions: real lost | other regions: false removed | "
              "other regions: real lost | AUROC within region, hard regions only |",
              "|---|---:|---:|---:|---:|---:|"]
    for name in sets:
        p = point[name]
        hard_lost = p["hard_real"] - p["hard_real_kept"]
        lines.append(f"| {name} | {p['hard_false_removed']:,} | {hard_lost} | "
                     f"{p['false_removed'] - p['hard_false_removed']:,} | {p['real_lost'] - hard_lost} | "
                     f"{p['hard_auroc_within_region']:.3f} |")
    header = ["| filter | " + " | ".join(f"{_pct(r, 1)}%" for r in others) + " |", "|---|" + "---:|" * len(others)]
    lines += ["", "Precision % at other retentions (reported, decide nothing):", ""] + header
    for name in sets:
        lines.append(f"| {name} | " + " | ".join(_pct(others[r][name]["precision"]) for r in others) + " |")
    lines += ["", f"Real RTS of hard regions kept, of {first['hard_real']}, at the same retentions:", ""] + header
    for name in sets:
        lines.append(f"| {name} | " + " | ".join(str(others[r][name]["hard_real_kept"]) for r in others) + " |")
    lines += ["", "Gradient boosting on the same features (side number, decides nothing):", "",
              "| features of | precision % | AUROC | hard-region real kept % |", "|---|---:|---:|---:|"]
    lines += [f"| {n} | {_pct(v['precision'])} | {v['auroc']:.3f} | {_pct(v['hard_keep'])} |"
              for n, v in side.items()]
    wide = facts["hard_wide"]
    lines += ["", f"The equal-treatment check read with the wider line ({wide['n_regions']} regions at least "
              f"{_pct(cfg['hard_region_also_at'], 0)}% false, {wide['real']} real RTS); difference to F1 in points:", ""]
    for name in sets:
        c = equal_treatment(point, boot, name, "hard_wide", level)
        lines.append(f"- {name}: {100 * c['diff']:+.1f} [{100 * c['lo']:+.1f}, {100 * c['hi']:+.1f}]"
                     f"{' FAILS' if c['fails'] else ''}")
    d = decision
    lines += ["", "Decision rule (spec §5):", "",
              f"- Control flagged by the equal-treatment check: **{d['control_flagged']}** "
              f"(difference {100 * d['control']['diff']:+.1f} points, interval "
              f"[{100 * d['control']['lo']:+.1f}, {100 * d['control']['hi']:+.1f}]).",
              f"- Free baseline in force: **{base}** (F2 "
              f"{'fails' if d['F2']['fails'] else 'does not fail'} the check).",
              f"- Free baseline against no filter: {100 * d['baseline_vs_no_filter']['gain']:+.1f} points "
              f"[{100 * d['baseline_vs_no_filter']['lo']:+.1f}, {100 * d['baseline_vs_no_filter']['hi']:+.1f}]; "
              f"worth having: **{d['baseline_vs_no_filter']['passes']}**."]
    for name, c in d["candidates"].items():
        lines.append(
            f"- {name} (read as {c['read']}): gain {100 * c['gain']['gain']:+.1f} points "
            f"[{100 * c['gain']['lo']:+.1f}, {100 * c['gain']['hi']:+.1f}], gain rule "
            f"{'passes' if c['gain']['passes'] else 'fails'}; equal-treatment check "
            f"{'fails' if c['check']['fails'] else 'does not fail'}; **{'PASSES' if c['passes'] else 'does not pass'}**.")
    if d["candidates"]:
        lines.append(f"- Best embedding: **{d['best']}**.")
    return "\n".join(lines) + "\n"


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       cwd=Path(__file__).resolve().parent.parent).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--verdicts", required=True)
    ap.add_argument("--attrs", required=True)
    ap.add_argument("--regions", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--embeddings", nargs="*", default=[], help="name=file.parquet ...")
    ap.add_argument("--config", default="configs/postfilter.yaml")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    setup_logging()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    census = load_census(args.verdicts, args.attrs, args.regions, args.splits, cfg["cell_km"] * 1000.0)
    logger.info("census: %d reviewed polygons, %s", len(census), census["qc_verdict"].value_counts().to_dict())
    df = census[~census["split"].isin(cfg["exclude_splits"])].reset_index(drop=True)
    df, emb = attach_embeddings(add_bands(df, cfg), args.embeddings)
    hr = cfg["hard_region"]
    hard_lists = {"hard": hard_regions(df, hr["min_false_rate"], hr["min_polygons"]),
                  "hard_wide": hard_regions(df, cfg["hard_region_also_at"], hr["min_polygons"])}
    hard = {label: df["region"].isin(regions).to_numpy() for label, regions in hard_lists.items()}
    fold = make_folds(df, cfg["n_splits"], cfg["seed"])
    facts = describe_data(df, fold, hard_lists, emb, out_dir)
    logger.info("evaluation population: %d firm (%d real, %d false), %d cells; hard regions: %d with %d real RTS",
                facts["firm"], facts["real"], facts["false"], facts["cells"],
                facts["hard"]["n_regions"], facts["hard"]["real"])

    sets = free_sets()
    scores: dict[str, np.ndarray] = {}
    fold_reports: dict[str, list[dict]] = {}

    def score(names: list[str]) -> None:
        for name in names:
            spec = sets[name]
            scores[name], fold_reports[name] = oof_scores(df, spec["features"], fold, cfg, spec.get("categorical"))
            gap = min(r["min_train_test_m"] for r in fold_reports[name])
            if gap < cfg["buffer_km"] * 1000.0:
                raise RuntimeError(f"{name}: a training polygon lies {gap:.0f} m from a test polygon")
            logger.info("scored %-28s (%d features, smallest train-test distance %.1f km)",
                        name, len(spec["features"]), gap / 1000.0)

    def figures(names: list[str]) -> tuple[dict, dict]:
        point = {n: evaluate(scores[n], df, hard, cfg["retention"]) for n in names}
        point["none"] = {"precision": facts["precision_no_filter"]}
        boot = cell_bootstrap(df, {n: scores[n] for n in names}, hard, cfg["retention"], cfg["n_boot"], cfg["seed"])
        return point, boot

    # The control comes first (spec §5): no candidate is scored unless the check flags it.
    names = list(sets)
    score(names)
    point, boot = figures(names)
    decision = decide(point, boot, sets, cfg)
    if not decision["control_flagged"]:
        logger.error("the equal-treatment check does NOT flag the control: candidates are not scored")
    elif emb:
        sets.update(embedding_sets(emb, decision["baseline"]))
        score([n for n in sets if n not in names])
        names = list(sets)
        point, boot = figures(names)
        decision = decide(point, boot, sets, cfg)

    others = {r: {n: evaluate(scores[n], df, hard, r) for n in names} for r in cfg["other_retentions"]}
    side: dict = {}
    for name in [decision["baseline"]] + [c["read"] for c in decision["candidates"].values()]:
        s, _ = oof_scores(df, sets[name]["features"], fold, cfg, kind="gbm")
        e = evaluate(s, df, hard, cfg["retention"])
        side[name] = {"precision": e["precision"], "auroc": e["auroc"], "hard_keep": e["hard_keep"]}

    # Per-filter tables in long format: every ecoregion with the same columns, the bands, the lost RTS.
    tables, lost = [], []
    y = df["y"].to_numpy()
    for name in names:
        kept = scores[name] >= point[name]["threshold"]
        for by in ("region", "max_prob_band", "abs_lat_band", "split"):
            t = group_table(kept, df, by).rename(columns={by: "group"})
            t.insert(0, "by", by)
            t.insert(0, "filter", name)
            tables.append(t)
        gone = df[(~kept) & (y == 1) & hard["hard"]]
        lost.append(gone[["rts_id", "region", "max_prob", "area_m2", "centroid_lat", "centroid_lon"]]
                    .assign(filter=name))
    long = pd.concat(tables, ignore_index=True)
    long["hard"] = (long["by"] == "region") & long["group"].isin(hard_lists["hard"])
    long.to_csv(out_dir / "filter_groups.csv", index=False)
    pd.concat(lost, ignore_index=True).to_csv(out_dir / "lost_in_hard_regions.csv", index=False)
    pd.DataFrame({"rts_id": df["rts_id"], "qc_verdict": df["qc_verdict"], "fold": fold,
                  **{n: scores[n] for n in names}}).to_parquet(out_dir / "oof_scores.parquet", index=False)

    md = summary_markdown(point, boot, sets, decision, facts, others, side, cfg)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    meta = {"config": cfg, "commit": _git_commit(), "inputs": vars(args), "facts": facts,
            "folds": fold_reports, "point": point, "other_retentions": others, "decision": decision,
            "gradient_boosting": side,
            "filters": {n: {k: v for k, v in s.items() if k != "features"} | {"n_features": len(s["features"])}
                        for n, s in sets.items()}}
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    logger.info("\n%s", md)
    return 0 if decision["control_flagged"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
