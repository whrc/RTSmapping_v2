"""Tests for the scoring of the `cgm` test (scripts/eval_cgm.py, docs/cgm.md §6).

No GPU and no network: the tests cover the parts that turn scores into the figures of the
criteria, and the gate check of §8.2 on a small resnet18 on the CPU. The two steps that run the
real model (`score`) and count objects on real tiles (`e1_rows`) are checked by the real run.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import yaml
from shapely.geometry import box

from data.mining import window_bounds
from inference.quad_index import RESOLUTION_M, WORLD_MIN
from scripts.eval_cgm import (
    at_recall,
    auroc,
    centred_window,
    e2_figures,
    e2_polygons,
    equal_treatment,
    gate_pass,
    gate_summary,
    hard_val_regions,
    inside_mask,
    recall,
    screen,
    screen_targets,
    tuned_point,
)


def test_centred_window_is_on_the_tile_grid_and_centred_on_the_outline():
    bounds = (-14_000_123.4, 11_000_456.7, -13_999_900.0, 11_000_700.0)
    minx, miny, maxx, maxy = centred_window(bounds)
    assert maxx - minx == pytest.approx(512 * RESOLUTION_M) and maxy - miny == pytest.approx(512 * RESOLUTION_M)
    for edge in (minx, miny):                      # the window starts on a pixel of the tile grid
        assert (edge - WORLD_MIN) / RESOLUTION_M == pytest.approx(round((edge - WORLD_MIN) / RESOLUTION_M), abs=1e-6)
    assert abs((minx + maxx) / 2 - (bounds[0] + bounds[2]) / 2) <= RESOLUTION_M / 2
    assert abs((miny + maxy) / 2 - (bounds[1] + bounds[3]) / 2) <= RESOLUTION_M / 2


def test_e2_polygons_keep_the_firm_verdicts_of_the_val_regions(tmp_path):
    # Two regions side by side: A trains, B is a val region.
    regions = gpd.GeoDataFrame({"ECO_NAME": ["A", "B"]},
                               geometry=[box(-120, 60, -110, 70), box(-110, 60, -100, 70)], crs="EPSG:4326")
    regions.to_file(tmp_path / "regions.geojson", driver="GeoJSON")
    (tmp_path / "splits.yaml").write_text(yaml.safe_dump({"train": ["A"], "val_realistic": ["B"],
                                                          "test_realistic": []}))
    attrs = pd.DataFrame({"rts_id": [1, 2, 3, 4, 5], "centroid_lon": [-115.0, -105.0, -104.0, -103.0, -102.0],
                          "centroid_lat": [65.0] * 5, "max_prob": [0.9, 0.8, 0.7, 0.6, 0.5]})
    verdicts = pd.DataFrame({"rts_id": [1, 2, 3, 4, 5], "qc_verdict": ["rts", "rts", "false", "unsure", "false"]})
    centres = gpd.GeoSeries(gpd.points_from_xy(attrs["centroid_lon"], attrs["centroid_lat"]),
                            crs="EPSG:4326").to_crs(3857)
    half = [50.0, 50.0, 50.0, 50.0, 3_000.0]       # polygon 5 is wider than a 2.4 km window
    outlines = gpd.GeoDataFrame({"rts_id": attrs["rts_id"]},
                                geometry=[p.buffer(h, cap_style="square") for p, h in zip(centres, half)],
                                crs="EPSG:3857")
    out = e2_polygons(verdicts, attrs, outlines, tmp_path / "regions.geojson", tmp_path / "splits.yaml")
    assert out["rts_id"].tolist() == [2, 3, 5]     # 1 is in a train region, 4 is unsure
    assert out["qc_verdict"].tolist() == ["rts", "false", "false"] and set(out["region"]) == {"B"}
    assert out["clipped"].tolist() == [False, False, True]
    row = out.iloc[0]
    assert (row["minx"], row["miny"], row["maxx"], row["maxy"]) == centred_window(row.geometry.bounds)


def test_inside_mask_counts_touched_pixels_and_keeps_a_sliver():
    bounds = window_bounds(1_000_000, 3_000_000)
    minx, _, _, maxy = bounds
    res = RESOLUTION_M
    # A box over columns 30..49 and rows 10..19, drawn a little inside their edges.
    rect = box(minx + 30.1 * res, maxy - 19.9 * res, minx + 49.9 * res, maxy - 10.1 * res)
    mask = inside_mask(rect, bounds)
    assert mask.shape == (512, 512) and mask.sum() == 20 * 10
    assert mask[10:20, 30:50].all()
    # A sliver a fifth of a pixel wide, away from every pixel centre, still has a pixel.
    sliver = box(minx + 100.1 * res, maxy - 200.3 * res, minx + 100.3 * res, maxy - 200.1 * res)
    assert inside_mask(sliver, bounds).sum() == 1


def test_auroc_counts_pairs_and_gives_a_tie_half():
    # real 3 and 2 against false 2 and 1: three pairs won and one tie.
    assert auroc(np.array([3.0, 2.0, 2.0, 1.0]), np.array([True, True, False, False])) == pytest.approx(3.5 / 4)
    assert np.isnan(auroc(np.array([1.0, 2.0]), np.array([True, True])))


def _e2_table() -> pd.DataFrame:
    return pd.DataFrame({
        "rts_id": [1, 2, 3, 4, 5, 6, 7],
        "region": ["P", "P", "P", "Q", "Q", "Q", "Q"],
        "qc_verdict": ["rts", "rts", "false", "rts", "false", "false", "false"],
        "run": [0.9, 0.8, 0.1, 0.2, 0.95, 0.9, np.nan],
    })


def test_e2_figures_read_the_primary_region_and_same_region_pairs():
    fig = e2_figures(_e2_table(), "run", "P")
    assert fig["primary"] == 1.0                       # in P both real ones outrank the false one
    assert fig["by_region"]["Q"] == {"auroc": 0.0, "rts": 1, "false": 2}
    assert fig["within_region"] == pytest.approx((2 * 1.0 + 2 * 0.0) / 4)
    assert fig["pooled"] == pytest.approx(3.5 / 9)     # over all pairs, region ignored
    assert fig["not_scored"] == 1


def test_hard_val_regions_need_the_false_rate_and_the_count():
    def region(name: str, n_false: int, n_real: int) -> pd.DataFrame:
        return pd.DataFrame({"region": name, "qc_verdict": ["false"] * n_false + ["rts"] * n_real})

    table = pd.concat([region("hard", 18, 2), region("easier", 17, 3), region("few", 19, 0)])
    assert hard_val_regions(table, min_false_rate=0.90, min_polygons=20) == ["hard"]


def _row(threshold: float, tp: int, fp: int, fn: int, f1: float, pixel_precision: float) -> dict:
    return {"threshold": threshold, "min_blob_size": 10, "morph_close_radius": 0, "obj_tp": tp, "obj_fp": fp,
            "obj_fn": fn, "obj_f1": f1, "pixel_precision": pixel_precision}


def test_tuned_point_is_the_best_f1_above_the_pixel_precision_floor():
    rows = [_row(0.3, 8, 9, 2, 0.70, 0.70), _row(0.5, 7, 4, 3, 0.667, 0.85), _row(0.7, 5, 1, 5, 0.625, 0.95)]
    assert tuned_point(rows, 0.80)["threshold"] == 0.5     # 0.3 has the best F1 but too low a precision
    with pytest.raises(ValueError):
        tuned_point(rows, 0.99)


def test_at_recall_reads_the_highest_threshold_that_reaches_the_control_recall():
    # Recall 0.8, 0.7, 0.72, 0.5: it does not fall evenly with the threshold.
    rows = [_row(0.3, 80, 9, 20, 0, 0), _row(0.5, 70, 4, 30, 0, 0), _row(0.6, 72, 3, 28, 0, 0),
            _row(0.7, 50, 1, 50, 0, 0)]
    assert recall(rows[2]) == pytest.approx(0.72)
    assert at_recall(rows, 0.70)["threshold"] == 0.6
    assert at_recall(rows, 0.72)["threshold"] == 0.6       # exactly the control's recall counts
    assert at_recall(rows, 0.90) is None


def test_screen_needs_both_gains_and_the_right_signs():
    targets = screen_targets([0.76, 0.80, 0.78], [10.0, 12.0, 14.0], e2_lock_floor=0.02)
    assert targets["sigma_e2"] == pytest.approx(0.02) and targets["sigma_fp"] == pytest.approx(2.0)
    assert targets["e2_gain_needed"] == pytest.approx(np.sqrt(2 / 3) * 0.02)   # 0.0163, above the 0.01 floor
    assert targets["fp_drop_needed"] == pytest.approx(2.0)
    assert screen(0.02, -3.0, targets)["passes"]
    assert not screen(0.02, -1.0, targets)["passes"]       # the drop in false positives is too small
    assert not screen(0.01, -3.0, targets)["passes"]       # the AUROC gain is too small
    assert not screen(0.02, 3.0, targets)["passes"]        # more false positives, not fewer
    assert not screen(0.02, None, targets)["passes"]       # never reaches the control's recall
    quiet = screen_targets([0.790, 0.791, 0.792], [10.0, 12.0, 14.0], e2_lock_floor=0.02)
    assert quiet["e2_gain_needed"] == pytest.approx(0.01)  # half the fixed floor when the seeds agree


def test_equal_treatment_reads_the_arm_where_it_keeps_as_many_real_polygons():
    table = pd.DataFrame({
        "rts_id": [1, 2, 3, 4, 5, 6, 7],
        "region": ["hard", "hard", "easy", "easy", "easy", "easy", "hard"],
        "qc_verdict": ["rts", "rts", "rts", "rts", "rts", "rts", "false"],
        "ctrl": [0.9, 0.6, 0.8, 0.7, 0.3, 0.2, 0.9],     # at 0.5 the control keeps real 1, 2, 3 and 4
        "arm": [0.9, 0.1, 0.8, 0.7, 0.6, 0.2, 0.1],      # the arm's four best real ones are 1, 3, 4 and 5
    })
    out = equal_treatment(table, "ctrl", "arm", 0.5, ["hard"])
    assert (out["real_kept"], out["real"]) == (4, 6) and out["arm_threshold"] == 0.6
    assert (out["hard_real"], out["control_keeps"], out["arm_keeps"]) == (2, 2, 1)
    assert out["lost_by_arm_kept_by_control"] == [2]


def test_gate_summary_counts_low_gates_by_tile_kind():
    gate = np.array([0.9, 0.4, 0.05, 0.02, 0.6, 0.01])
    n_pos = np.array([400, 9, 60, 0, 0, 0])               # three positive tiles, one below 50 px
    out = gate_summary(gate, n_pos, min_pos_px=50)
    assert (out["positive"]["n"], out["positive"]["below_0.5"], out["positive"]["below_0.1"]) == (3, 2, 1)
    assert out["positive"]["skipped_by_tile_loss"] == 1
    assert (out["negative"]["n"], out["negative"]["below_0.5"], out["negative"]["below_0.1"]) == (3, 2, 2)
    assert out["negative"]["quantiles"]["0.5"] == pytest.approx(0.02)
    assert gate_summary(gate[:3], n_pos[:3], 50)["negative"] == {"n": 0, "below_0.5": 0, "below_0.1": 0,
                                                                 "quantiles": {}}


@pytest.mark.parametrize("head", ["cgm", "tile_filter", None])
def test_gate_pass_reads_the_output_with_and_without_the_gate(head):
    with_cgm = head == "cgm"
    torch = pytest.importorskip("torch")
    from models import build_model
    from training.metrics import ValidationAccumulator

    cfg = {"channels": {"rgb": True, "extra": [{"name": "ndvi", "band": 0}]},
           "model": {"architecture": "unetplusplus", "backbone": "resnet18", "pretrained": False,
                     "output_bias_prior": 0.005},
           "data": {"label_ignore_index": 255}, "metrics": {"pr_auc_ratios": [5, 10, 20]},
           "training": {"precision": "fp32"}}
    if head:
        cfg["model"][head] = {"pooling": "max", "dropout": 0.2, "init_bias": 3.0, "loss_weight": 0.1,
                               "min_pos_px": 50}
    torch.manual_seed(0)
    model = build_model(cfg).eval()
    if head:  # the `cgm` head starts at weight 0, which gives every tile the same gate value
        linear = [m for m in model.base.classification_head.modules() if isinstance(m, torch.nn.Linear)][-1]
        torch.nn.init.normal_(linear.weight, std=1.0)
    g = torch.Generator().manual_seed(0)
    loader = []
    for b in range(2):
        labels = torch.zeros(4, 64, 64, dtype=torch.long)
        labels[0, 10:30, 10:30] = 1                        # 400 px
        labels[1, 0:3, 0:3] = 1                            # 9 px
        loader.append({"image": torch.randn(4, 4, 64, 64, generator=g), "label": labels,
                       "tile_id": [f"t{b}_{i}" for i in range(4)]})

    metrics, tiles = gate_pass(model, loader, cfg, torch.device("cpu"))

    def reference(logits_of) -> dict:                      # what training validation reports
        acc = ValidationAccumulator(cfg)
        with torch.no_grad():
            for batch in loader:
                acc.update(logits_of(batch).float(), batch["label"], batch["tile_id"])
        return acc.compute()

    def opened(batch):                                     # no gate on the two tiles with RTS pixels
        positive = torch.tensor([True, True, False, False])[:, None, None, None]
        return torch.where(positive, model.base(batch["image"])[0], model(batch["image"]))

    assert metrics["output"] == pytest.approx(reference(lambda b: model(b["image"])), nan_ok=True)
    if not with_cgm:
        assert set(metrics) == {"output"} and len(tiles) == (8 if head else 0)
        if head:                                           # `tile_filter`: the tile score next to the output
            with torch.no_grad():
                z = torch.cat([model.base(batch["image"])[1] for batch in loader]).reshape(-1)
            assert tiles["n_pos_px"].tolist() == [400, 9, 0, 0] * 2
            assert tiles["gate"].to_numpy() == pytest.approx(torch.sigmoid(z).numpy())
        return
    assert set(metrics) == {"output", "before_gate", "gate_open_on_positive_tiles"}
    assert metrics["before_gate"] == pytest.approx(reference(lambda b: model.base(b["image"])[0]), nan_ok=True)
    assert metrics["gate_open_on_positive_tiles"] == pytest.approx(reference(opened), nan_ok=True)
    auc = {k: m["val_realistic_pr_auc_geomean"] for k, m in metrics.items()}
    assert len(set(auc.values())) == 3                     # the three readings differ on these tiles
    with torch.no_grad():
        z = torch.cat([model.base(batch["image"])[1] for batch in loader]).reshape(-1)
    assert tiles["tile_id"].tolist() == [t for batch in loader for t in batch["tile_id"]]
    assert tiles["n_pos_px"].tolist() == [400, 9, 0, 0] * 2
    assert tiles["gate"].to_numpy() == pytest.approx(torch.sigmoid(z).numpy())
    assert tiles["gate"].nunique() > 1                     # the gate differs from tile to tile
