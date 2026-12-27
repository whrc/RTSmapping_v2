"""Tests for the embedding post-filter ablation (docs/embedding_postfilter.md).

No network and no real census: every test builds a small synthetic census. The checks of the
method itself (spec §4) are here: a planted feature gives AUROC 1, shuffled labels give AUROC
near 0.5, no training polygon lies within the buffer of a test polygon, and the
equal-treatment check flags a filter that knows the region's name.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts.eval_postfilter import (
    F1,
    add_features,
    attach_embeddings,
    auroc,
    cell_bootstrap,
    cell_ids,
    decide,
    embedding_sets,
    equal_treatment,
    evaluate,
    far_from,
    free_sets,
    group_table,
    hard_regions,
    make_folds,
    oof_scores,
    threshold_at_retention,
    within_region_auroc,
)

CFG = yaml.safe_load((Path(__file__).resolve().parent.parent / "configs" / "postfilter.yaml").read_text())
CELL_M = CFG["cell_km"] * 1000.0


def _toy_census(seed: int = 0, n_per_region: int = 600) -> pd.DataFrame:
    """Ten regions of about 130 km, far apart. Three are hard (6% real), seven easy (60% real).

    The model's confidence separates real from false equally well in every region, and so
    does the planted object feature ``obj``. Nothing else carries a signal.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(10):
        hard = i < 3
        n_real = int(n_per_region * (0.06 if hard else 0.60))
        real = np.arange(n_per_region) < n_real
        area = np.exp(rng.normal(9.2, 0.8, n_per_region))
        rows.append(pd.DataFrame({
            "region": f"{'hard' if hard else 'easy'}_{i}",
            "qc_verdict": np.where(real, "rts", "false"),
            "centroid_lon": -150 + 25 * i + rng.uniform(-1.4, 1.4, n_per_region),
            "centroid_lat": 62 + 4 * (i % 3) + rng.uniform(-0.6, 0.6, n_per_region),
            "max_prob": np.clip(rng.normal(np.where(real, 0.75, 0.60), 0.12), 0.41, 1.0),
            "obj": rng.normal(np.where(real, 1.0, -1.0), 1.0),
            "area_m2": area,
            "perimeter_m": np.sqrt(4 * np.pi * area / rng.uniform(0.2, 0.9, n_per_region)),
            "area_m2_t65": area * rng.uniform(0, 1, n_per_region),
            "nodata_frac": 0.0,
        }))
    df = pd.concat(rows, ignore_index=True)
    df["mean_prob"] = df["max_prob"] - rng.uniform(0.05, 0.2, len(df))
    df["rts_id"] = np.arange(len(df))
    df["split"] = "train"
    return add_features(df, CELL_M)


@pytest.fixture(scope="module")
def toy() -> pd.DataFrame:
    return _toy_census()


@pytest.fixture(scope="module")
def toy_folds(toy: pd.DataFrame) -> np.ndarray:
    return make_folds(toy, CFG["n_splits"], CFG["seed"])


# ---------------------------------------------------------------- blocks and buffer
def test_cell_ids_group_points_by_square():
    ids = cell_ids(np.array([10.0, 49_999.0, 50_000.0, -1.0]), np.array([10.0, 49_999.0, 0.0, -1.0]), 50_000.0)
    assert list(ids) == ["0_0", "0_0", "1_0", "-1_-1"]


def test_far_from_keeps_only_points_outside_the_buffer():
    points = np.array([[0.0, 0.0], [9_999.0, 0.0], [10_000.0, 0.0], [0.0, 50_000.0]])
    assert list(far_from(points, np.array([[0.0, 0.0]]), 10_000.0)) == [False, False, True, True]
    assert far_from(points, np.empty((0, 2)), 10_000.0).all()


def test_folds_keep_cells_whole_and_buffer_leaves_no_near_neighbour(toy, toy_folds):
    assert toy.groupby("cell").apply(lambda g: len(set(toy_folds[g.index])), include_groups=False).eq(1).all()
    _, report = oof_scores(toy, F1, toy_folds, CFG)
    assert len(report) == CFG["n_splits"]
    assert min(r["min_train_test_m"] for r in report) >= CFG["buffer_km"] * 1000.0
    assert sum(r["n_dropped_by_buffer"] for r in report) > 0     # the buffer did something


# ---------------------------------------------------------------- hard regions
def test_hard_regions_need_the_false_rate_and_the_count():
    def region(name: str, n_false: int, n_real: int, n_unsure: int = 0) -> pd.DataFrame:
        y = [0.0] * n_false + [1.0] * n_real + [np.nan] * n_unsure
        return pd.DataFrame({"region": name, "y": y})

    df = pd.concat([
        region("A", 19, 1),            # 95% false, 20 firm           -> hard
        region("B", 18, 2, 30),        # exactly 90% false; unsure do not count -> hard
        region("C", 17, 3),            # 85% false                   -> not hard
        region("D", 19, 0),            # 100% false but only 19 firm -> not hard
        region("(none)", 40, 0),       # polygons with no ecoregion  -> never a region
    ], ignore_index=True)
    assert hard_regions(df, 0.90, 20) == ["A", "B"]
    assert hard_regions(df, 0.80, 20) == ["A", "B", "C"]


# ---------------------------------------------------------------- the operating point
def test_threshold_removes_real_rts_only_within_the_budget():
    scores = np.arange(200, dtype=float)
    real = np.ones(200, dtype=bool)
    thr = threshold_at_retention(scores, real, 0.99)     # budget: 2 of 200
    assert thr == 2.0 and (scores >= thr).sum() == 198
    # False polygons below the lowest real one cost nothing and are all removed.
    scores = np.concatenate([np.arange(50.0), 100 + np.arange(200.0)])
    real = np.concatenate([np.zeros(50, bool), np.ones(200, bool)])
    thr = threshold_at_retention(scores, real, 0.99)
    assert thr == 102.0 and (scores >= thr)[real].mean() == 0.99


def test_threshold_keeps_ties_and_polygons_without_a_score():
    scores = np.zeros(100)
    assert (scores >= threshold_at_retention(scores, np.ones(100, bool), 0.99)).all()
    scores = np.concatenate([np.arange(100.0), [np.inf] * 100])        # half cannot be judged
    kept = scores >= threshold_at_retention(scores, np.ones(200, bool), 0.99)
    assert kept[100:].all() and kept.sum() == 198


def test_evaluate_counts_precision_retention_and_unsure():
    df = pd.DataFrame({
        "y": [0.0] * 100 + [1.0] * 100 + [np.nan] * 10,
        "area_m2": [1_000.0] * 100 + [1_000.0] * 99 + [101_000.0] + [1_000.0] * 10,
        "region": ["easy"] * 150 + ["hard"] * 50 + ["easy"] * 10,
    })
    # False polygons score 0..99, real ones 50..149 (the lowest real is in region "easy"),
    # unsure ones all score high.
    scores = np.concatenate([np.arange(100.0), 50 + np.arange(100.0), np.full(10, 500.0)])
    hard = {"hard": (df["region"] == "hard").to_numpy()}
    out = evaluate(scores, df, hard, 0.99)
    assert out["threshold"] == 51.0 and out["real_lost"] == 1 and out["false_removed"] == 51
    assert out["precision"] == pytest.approx(99 / (99 + 49))
    assert out["retention"] == pytest.approx(0.99)
    assert out["retention_by_area"] == pytest.approx(1 - 1_000 / 200_000)   # the lost one is small
    assert out["unsure_kept"] == 10
    assert out["precision_unsure_as_false"] == pytest.approx(99 / (99 + 49 + 10))
    assert out["hard_real"] == 50 and out["hard_keep"] == 1.0


def test_evaluate_reports_where_a_filter_acts():
    # Hard region: false polygons score 1, 2, 3 and 6, real ones 4 and 5.
    # Easy region: false polygons score 0 and 7, the 98 real ones 10..107.
    df = pd.DataFrame({
        "y": [0.0] * 4 + [1.0] * 2 + [0.0] * 2 + [1.0] * 98,
        "area_m2": 1_000.0,
        "region": ["hard"] * 6 + ["easy"] * 100,
    })
    scores = np.concatenate([[1.0, 2.0, 3.0, 6.0], [4.0, 5.0], [0.0, 7.0], 10 + np.arange(98.0)])
    out = evaluate(scores, df, {"hard": (df["region"] == "hard").to_numpy()}, 0.99)
    # One real RTS may go: the threshold is 5, and the polygons scoring 0..4 are removed.
    assert out["threshold"] == 5.0 and out["real_lost"] == 1 and out["false_removed"] == 4
    assert (out["hard_real"], out["hard_real_kept"]) == (2, 1)
    assert (out["hard_false"], out["hard_false_removed"]) == (4, 3)
    # Inside the hard region each real one outranks the false ones at 1, 2 and 3, not the one at 6.
    assert out["hard_auroc_within_region"] == pytest.approx(6 / 8)


def test_group_table_counts_each_group():
    df = pd.DataFrame({"y": [1.0, 1.0, 0.0, 0.0, np.nan, 1.0, 0.0], "g": list("aaaaabb")})
    kept = np.array([True, False, False, True, False, True, False])
    t = group_table(kept, df, "g").set_index("g")
    assert t.loc["a", ["n_firm", "real", "false", "removed", "real_lost", "false_removed"]].tolist() == [4, 2, 2, 2, 1, 1]
    assert t.loc["a", "precision_before"] == 0.5 and t.loc["a", "precision_after"] == 0.5
    assert t.loc["b", "precision_after"] == 1.0


# ---------------------------------------------------------------- the method itself
def test_planted_feature_gives_auroc_one_and_shuffled_labels_give_chance(toy, toy_folds):
    df = toy.copy()
    df["planted"] = df["y"] + np.random.default_rng(1).normal(0, 0.01, len(df))
    scores, _ = oof_scores(df, ["planted"], toy_folds, CFG)
    assert auroc(scores, df["y"].to_numpy()) > 0.999

    shuffled = df.copy()
    shuffled["y"] = np.random.default_rng(2).permutation(shuffled["y"].to_numpy())
    scores, _ = oof_scores(shuffled, F1 + ["obj"], toy_folds, CFG)
    assert abs(auroc(scores, shuffled["y"].to_numpy()) - 0.5) < 0.04


def test_within_region_auroc_gives_nothing_to_a_filter_that_only_knows_the_region(toy):
    y = toy["y"].to_numpy()
    region = toy["region"].to_numpy()
    by_region = toy.groupby("region")["y"].transform("mean").to_numpy()   # the region's prior, nothing else
    assert auroc(by_region, y) > 0.7
    assert within_region_auroc(by_region, y, region) == pytest.approx(0.5)
    assert within_region_auroc(toy["obj"].to_numpy(), y, region) > 0.9


def test_equal_treatment_check_flags_the_region_name_and_not_an_object_filter(toy, toy_folds):
    hard = {"hard": toy["region"].str.startswith("hard").to_numpy()}
    assert sorted(toy.loc[hard["hard"], "region"].unique()) == hard_regions(toy, 0.90, 20)
    scores = {
        "F1": oof_scores(toy, F1, toy_folds, CFG)[0],
        "object": oof_scores(toy, F1 + ["obj"], toy_folds, CFG)[0],
        "control": oof_scores(toy, F1, toy_folds, CFG, categorical=["region"])[0],
    }
    point = {n: evaluate(s, toy, hard, CFG["retention"]) for n, s in scores.items()}
    boot = cell_bootstrap(toy, scores, hard, CFG["retention"], 400, CFG["seed"])

    control = equal_treatment(point, boot, "control", "hard", CFG["interval"])
    assert control["fails"] and control["diff"] < -0.05          # it gives up the hard regions' real RTS
    assert point["control"]["precision"] > point["F1"]["precision"] + 0.03   # ...and the gain rule would pass it

    obj = equal_treatment(point, boot, "object", "hard", CFG["interval"])
    assert not obj["fails"]
    assert point["object"]["precision"] > point["F1"]["precision"] + 0.03
    assert not equal_treatment(point, boot, "F1", "hard", CFG["interval"])["fails"]


# ---------------------------------------------------------------- the decision rule
def _figures(precision: dict[str, float], hard_keep: dict[str, float], n: int = 200, noise: float = 0.002):
    """Point figures and a bootstrap that scatters a little around them."""
    rng = np.random.default_rng(0)
    shared = rng.normal(0, noise, n)        # paired: every filter moves together
    point = {k: {"precision": v, "hard_keep": hard_keep.get(k, 0.98)} for k, v in precision.items()}
    boot = {k: {"precision": v + shared + rng.normal(0, noise / 4, n),
                "hard_keep": hard_keep.get(k, 0.98) + shared + rng.normal(0, noise / 4, n)}
            for k, v in precision.items()}
    return point, boot


FREE = {"none": 0.46, "F0": 0.50, "F1": 0.52, "F2": 0.55, "control": 0.60}


def test_decide_flags_a_control_that_gives_up_the_hard_regions():
    d = decide(*_figures(FREE, {"control": 0.80}), free_sets(), CFG)
    assert d["control_flagged"] and d["baseline"] == "F2"
    assert d["baseline_vs_no_filter"]["passes"] and d["candidates"] == {} and d["best"] is None


def test_decide_does_not_flag_a_control_that_keeps_them():
    assert not decide(*_figures(FREE, {}), free_sets(), CFG)["control_flagged"]


def test_decide_drops_coordinates_from_the_baseline_when_f2_fails_the_check():
    d = decide(*_figures(FREE, {"control": 0.80, "F2": 0.85}), free_sets(), CFG)
    assert d["baseline"] == "F1"
    assert d["baseline_vs_no_filter"]["gain"] == pytest.approx(0.06)


@pytest.fixture()
def candidates() -> tuple[dict, dict, dict]:
    """Filter sets on F2 with three sources, and figures in which every embedding filter equals F2."""
    emb = {"terrifi": {"c": ["terrifi_c_0"]},
           "alphaearth": {"p": ["alphaearth_p_0"], "r": ["alphaearth_r_0"], "d": ["alphaearth_d_0"]},
           "tessera": {"p": ["tessera_p_0"], "r": ["tessera_r_0"], "d": ["tessera_d_0"]}}
    sets = free_sets() | embedding_sets(emb, "F2")
    return sets, {name: 0.55 for name in sets} | FREE, {"control": 0.80}


def test_embedding_sets_build_candidates_variants_and_embedding_only(candidates):
    sets = candidates[0]
    assert [n for n, s in sets.items() if s["role"] == "candidate"] == ["F2+terrifi", "F2+alphaearth", "F2+tessera"]
    assert sets["F2+alphaearth[p-r]"] == {"features": sets["F2"]["features"] + ["alphaearth_d_0"],
                                          "role": "variant", "source": "alphaearth"}
    assert "F2+terrifi[p-r]" not in sets                      # a centroid value has no ring
    assert sets["terrifi only"]["features"] == ["terrifi_c_0"]


def test_decide_needs_three_points_and_an_interval_above_zero(candidates):
    sets, precision, keep = candidates
    point, boot = _figures(precision | {"F2+terrifi": 0.570, "F2+alphaearth": 0.585, "F2+tessera": 0.60}, keep)
    boot["F2+tessera"]["precision"] = boot["F2"]["precision"] + np.linspace(-0.02, 0.12, 200)
    c = decide(point, boot, sets, CFG)["candidates"]
    assert not c["F2+terrifi"]["passes"]                      # +2.0 points: too little
    assert c["F2+alphaearth"]["passes"]                       # +3.5 points, interval well above 0
    assert c["F2+alphaearth"]["gain"]["gain"] == pytest.approx(0.035)
    assert not c["F2+tessera"]["passes"]                      # +5 points, but the interval reaches 0


def test_decide_fails_a_candidate_that_gives_up_the_hard_regions(candidates):
    sets, precision, keep = candidates
    point, boot = _figures(precision | {"F2+terrifi": 0.62}, keep | {"F2+terrifi": 0.85})
    c = decide(point, boot, sets, CFG)["candidates"]["F2+terrifi"]
    assert c["gain"]["passes"] and c["check"]["fails"] and not c["passes"]


def test_decide_reads_polygon_minus_ring_when_polygon_and_ring_fail_the_check(candidates):
    sets, precision, keep = candidates
    point, boot = _figures(precision | {"F2+alphaearth": 0.62, "F2+alphaearth[p-r]": 0.59},
                           keep | {"F2+alphaearth": 0.85})
    c = decide(point, boot, sets, CFG)["candidates"]["F2+alphaearth"]
    assert c["read"] == "F2+alphaearth[p-r]" and c["passes"]
    assert c["gain"]["gain"] == pytest.approx(0.04)           # the variant's gain, not the candidate's


def test_decide_gives_a_tie_to_the_cheaper_source_and_a_clear_lead_to_the_leader(candidates):
    sets, precision, keep = candidates
    tie = precision | {"F2+alphaearth": 0.590, "F2+tessera": 0.591}
    assert decide(*_figures(tie, keep), sets, CFG)["best"] == "F2+alphaearth"
    assert decide(*_figures(tie | {"F2+tessera": 0.66}, keep), sets, CFG)["best"] == "F2+tessera"


# ---------------------------------------------------------------- embeddings
def test_attach_embeddings_adds_the_difference_and_keeps_unjudged_polygons(toy, toy_folds, tmp_path):
    ids = toy["rts_id"].to_numpy()[:-50]                   # the last 50 polygons have no file row
    rng = np.random.default_rng(3)
    emb = pd.DataFrame({"rts_id": ids, "p_000": rng.normal(size=len(ids)), "p_001": rng.normal(size=len(ids)),
                        "r_000": rng.normal(size=len(ids)), "r_001": rng.normal(size=len(ids))})
    emb.loc[:9, ["r_000", "r_001"]] = np.nan               # ten polygons have no ring
    emb.to_parquet(tmp_path / "e.parquet", index=False)

    df, groups = attach_embeddings(toy, [f"src={tmp_path / 'e.parquet'}"])
    assert groups == {"src": {"p": ["src_p_000", "src_p_001"], "r": ["src_r_000", "src_r_001"],
                              "d": ["src_d_000", "src_d_001"]}}
    assert len(df) == len(toy)
    row = df.iloc[20]
    assert row["src_d_001"] == pytest.approx(row["src_p_001"] - row["src_r_001"])

    scores, _ = oof_scores(df, groups["src"]["p"] + groups["src"]["r"], toy_folds, CFG)
    assert np.isinf(scores[:10]).all() and np.isinf(scores[-50:]).all()    # kept, never removed
    assert np.isfinite(scores[10:-50]).all()
    hard = {"hard": df["region"].str.startswith("hard").to_numpy()}
    assert evaluate(scores, df, hard, CFG["retention"])["not_judged"] == 60
