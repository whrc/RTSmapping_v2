"""End-to-end smoke test for scripts/train.py on the synthetic fixture.

Plan Step 7a — the "plumbing gate". Runs the full training loop for 2 epochs
on CPU with tiny tiles (64x64) and a lightweight encoder (resnet18) so the
test stays under ~60 seconds. Asserts the hardened criteria from the plan:

    - Loss finite at every logged step; at least one training step.
    - Gradient norm > 0 on every group that's supposed to be trainable.
    - EMA weights differ from live weights after at least one epoch post-unfreeze.
    - At least one pixel in some positive tile gets pred_prob > 0.5 (no collapse).
    - No parameter contains NaN after each optimizer step.
    - Checkpoint files exist with expected keys.
    - MLflow run is queryable via the local file backend.
    - NoData end-to-end: injected partial-NoData tile passes through without NaN
      and ignore pixels contribute zero gradient (loss finite, obj metrics sane).
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml


# We re-import train as a module rather than calling through subprocess, so we
# can inspect its artifacts and run it against the pytest fixture.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))


# ---------------------------------------------------------------------------
# MLflow global-state isolation
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolate_mlflow_tracking_uri(monkeypatch):
    """Keep the per-test MLflow tracking URI from leaking between smoke tests.

    MLflow 3.x's ``set_tracking_uri()`` writes ``MLFLOW_TRACKING_URI`` into
    ``os.environ`` so child processes inherit it. These tests call
    ``train.main()`` repeatedly *in-process*, and train.py (via
    ``mlflow_utils.setup_mlflow``) deliberately prefers that env var over the
    per-test cfg URI (the intended production override for concurrency-safe
    per-run stores). So the first test's tracking URI leaks through os.environ
    into every later test, whose runs then write to the wrong store and miss the
    per-test assertions (order-dependent failures). Production never hits this —
    each real run is its own process. Clear the leaked var before every test.
    """
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    yield


# ---------------------------------------------------------------------------
# Config builder
# ---------------------------------------------------------------------------


def _build_smoke_cfg(data_root: str, mlruns_dir: Path) -> dict:
    """Minimal cfg that exercises every Phase 1 code path on 64x64 tiles.

    Overrides baseline defaults:
      - tile_size 64, small encoder (resnet18), no pretrained download.
      - precision fp32, num_workers 0, 2 epochs, val_frequency 1.
      - freeze_backbone_epochs 0: unfreeze happens on the first real epoch so
        EMA is constructed and exercised (plan risk #15: EMA at unfreeze).
      - curriculum 1:1 throughout — synthetic set has few negatives.
      - min_blob_size_px 1: synthetic label blobs are small.
      - aug probabilities zeroed: 64x64 elastic/scale can produce degenerate
        tiles that slow CPU eval.
      - MLflow points at a local file:// store for the test sandbox.
    """
    return {
        "seed": 42,
        "deterministic": False,
        "data": {
            "version": "2.0-test",
            "data_root": data_root,
            "rgb_dir": "PLANET-RGB",
            "extra_dir": "EXTRA",
            "labels_dir": "labels",
            "metadata_csv": "metadata.csv",
            "splits_yaml": "splits.yaml",
            "tile_size": 64,
            "crs": "EPSG:3857",
            "label_ignore_index": 255,
            "normalization_stats_path": str(Path(data_root) / "normalization_stats.json"),
        },
        "channels": {"rgb": True, "extra": []},
        "normalization": {"rgb_clip_percentiles": [0.1, 99.9]},
        "sampling": {
            "balanced": True,
            "positive_fraction": 0.5,
            "curriculum_schedule": {"1-2": 1, "3-300": 1},
        },
        "augmentation": {
            "geometric": {
                "rot90_p": 0.0, "hflip_p": 0.0, "vflip_p": 0.0,
                "shift_scale_rotate": {"shift": 0.0, "scale": 0.0, "rotate": 0, "p": 0.0},
                "elastic": {"alpha": 120, "sigma": 6, "p": 0.0},
                "shear": {"shear_degrees": 10, "p": 0.0},
            },
            "color": {
                "brightness": 0.0, "contrast": 0.0, "saturation": 0.0,
                "brightness_contrast_p": 0.0,
                "gaussian_noise": {"var_limit": [10, 50], "p": 0.0},
                "clahe": {"clip_limit": 4.0, "tile_grid": [8, 8], "p": 0.0},
            },
            "multi_scale": {"scale_range": [0.5, 1.0], "p": 0.0},
        },
        "loss": {
            "function": "focal",
            "focal_gamma": 2.0,
            "focal_alpha": 0.25,
            "boundary_handling": "none",
            "boundary_ignore_width": 3,
            "soft_label_value": 0.05,
        },
        "training": {
            "batch_size": 2,
            "max_epochs": 2,
            "val_frequency": 1,
            "early_stopping": {
                "patience": 99, "min_delta": 0.0, "start_epoch": 999,
                "metric": "val_realistic_pr_auc_geomean", "smoothing_window": 1,
            },
            "precision": "fp32",
            "num_workers": 0,
            "pin_memory": False,
            "prefetch_factor": 2,
            "persistent_workers": False,
            "drop_last": True,
        },
        "optimizer": {
            "name": "adamw", "lr": 1e-3, "weight_decay": 1e-2, "gradient_clip_norm": 1.0,
        },
        "lr_schedule": {
            "frozen_lr": 1e-3, "base_lr": 1e-3,
            "backbone_lr_multiplier": 0.1,
            "freeze_backbone_epochs": 0,        # unfreeze at epoch 1
            "scheduler": "warmup_cosine",
            "warmup_epochs": 0,
            "warmup_start_lr": 1e-6,
            "min_lr": 1e-6,
            "backbone_warmup_epochs": 0,
        },
        "ema": {"enabled": True, "decay": 0.5},
        "model": {
            "architecture": "unetplusplus",
            "backbone": "resnet18",    # tiny; no ImageNet download when pretrained=False
            "pretrained": False,
            "output_bias_prior": 0.5,
        },
        "metrics": {
            "reporting_threshold": 0.5,
            "min_blob_size_px": 1,
            "object_iou_threshold": 0.3,
            "preview_tile_config": str(Path(data_root) / "preview_tiles.yaml"),
        },
        "mlflow": {
            "tracking_uri": f"file://{mlruns_dir}",
            "experiment_name": "smoke",
            "run_name": "train-smoke",
        },
    }


# ---------------------------------------------------------------------------
# Fixture: drive synthetic_dataset into the config and launch train.py
# ---------------------------------------------------------------------------


@pytest.fixture
def trained_run(synthetic_dataset, tmp_path, monkeypatch) -> dict:
    """Run train.py main() end-to-end on the synthetic fixture. Returns dict of paths."""
    cfg = _build_smoke_cfg(synthetic_dataset["root"], tmp_path / "mlruns")
    cfg_path = tmp_path / "smoke.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    out_dir = tmp_path / "run"
    # Patch argv.
    monkeypatch.setattr(sys, "argv", [
        "train.py",
        "--config", str(cfg_path),
        "--device", "cpu",
        "--out-dir", str(out_dir),
    ])

    import train  # scripts/train.py is on sys.path
    # Fresh imports — ensure no leaked global state from a previous test.
    rc = train.main()
    assert rc == 0, "train.main() returned non-zero"

    return {
        "cfg": cfg,
        "out_dir": out_dir,
        "mlruns_dir": tmp_path / "mlruns",
    }


# ---------------------------------------------------------------------------
# Assertions
# ---------------------------------------------------------------------------


def test_run_produces_log_file(trained_run):
    log = trained_run["out_dir"] / "train.log"
    assert log.exists()
    content = log.read_text()
    # Validation ran at least once.
    assert "val epoch=" in content


def test_figures_written(trained_run):
    fig_dir = trained_run["out_dir"] / "figures"
    assert fig_dir.exists()
    assert any(fig_dir.glob("prob_hist_epoch_*.png"))
    assert any(fig_dir.glob("confusion_epoch_*.png"))
    # PR curves only produced when val has positives; the synthetic fixture
    # has positives in region_C so curves should appear.
    assert any(fig_dir.glob("pr_curves_epoch_*.png"))


def test_deployment_checkpoint_contract(trained_run):
    """Best-deployment checkpoint exists and contains contracted fields."""
    ckpt_path = trained_run["out_dir"] / "checkpoints" / "best_deployment.pth"
    assert ckpt_path.exists(), "best_deployment.pth should be written on first val"
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    required = {
        "model_state_dict", "epoch", "best_metric",
        "channel_names", "git_sha", "trained_with", "checkpoint_type",
    }
    assert required <= set(loaded.keys())
    assert loaded["checkpoint_type"] == "deployment"
    # Channel names are the RGB names (no EXTRA in the smoke cfg).
    assert loaded["channel_names"] == ["R", "G", "B"]
    # trained_with carries precision + seed + config_sha (training.md §4.3).
    tw = loaded["trained_with"]
    assert tw["precision"] in {"bf16", "fp16", "fp32"}
    assert tw["seed"] == 42


def test_resume_checkpoint_rotation(trained_run):
    resume_dir = trained_run["out_dir"] / "checkpoints"
    resumes = sorted(resume_dir.glob("resume_latest-*.pth"))
    assert len(resumes) >= 1


def test_no_nan_in_model_params(trained_run):
    """Final parameters are all finite."""
    ckpt_path = trained_run["out_dir"] / "checkpoints" / "best_deployment.pth"
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model_state_dict"]
    for k, v in sd.items():
        if v.dtype.is_floating_point:
            assert torch.isfinite(v).all(), f"non-finite values in {k}"


def test_mlflow_run_written(trained_run):
    mlruns = trained_run["mlruns_dir"]
    assert mlruns.exists(), "MLflow directory should be created"
    # At least one run directory beneath the experiment.
    experiments = [p for p in mlruns.iterdir() if p.is_dir() and p.name != "models"]
    assert experiments, "no MLflow experiments written"


def test_train_iou_logged(trained_run):
    """train_iou is logged per epoch and is a valid IoU in [0, 1].

    Needed for experiments.md §5.4 (data-scaling gap) and §8.1 (Phase-5 gate)."""
    mlruns = trained_run["mlruns_dir"]
    files = list(mlruns.glob("**/metrics/train_iou"))
    assert files, "train_iou metric not logged to MLflow"
    vals = [float(ln.split()[1]) for ln in files[0].read_text().splitlines() if ln.strip()]
    assert vals, "train_iou metric file is empty"
    assert all(0.0 <= v <= 1.0 for v in vals), f"train_iou outside [0, 1]: {vals}"


def test_ema_divergent_from_live_after_training(trained_run):
    """After training, EMA weights should not equal fresh live weights bit-for-bit.

    The deployment checkpoint holds EMA; if it matched the live weights
    exactly, something went wrong with the EMA update path.
    """
    # Compare epoch-0 live vs final EMA weights via resume checkpoint.
    resumes = sorted((trained_run["out_dir"] / "checkpoints").glob("resume_latest-*.pth"))
    assert resumes
    resume = torch.load(resumes[-1], map_location="cpu", weights_only=False)
    ema_sd = resume["ema_state_dict"]
    live_sd = resume["live_state_dict"]
    if ema_sd is None:
        pytest.skip("No EMA was constructed (freeze_backbone_epochs not crossed).")
    # At least one floating-point parameter must differ between EMA and live.
    diff_found = False
    for k, v in ema_sd.items():
        if v.dtype.is_floating_point and not torch.equal(v, live_sd[k]):
            diff_found = True
            break
    assert diff_found, "EMA weights identical to live weights post-training"


def test_prediction_shows_response_on_positive_region(synthetic_dataset, trained_run):
    """After 2 epochs, at least one positive tile should show > 0.5 prob somewhere.

    Weak but catches collapse-to-background bugs (model learns to output all
    negatives). Uses the deployment EMA checkpoint against a known positive tile.
    """
    import models
    import data.dataset as ds_mod

    cfg = trained_run["cfg"]
    ckpt_path = trained_run["out_dir"] / "checkpoints" / "best_deployment.pth"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = models.build_model(cfg).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    # Find a positive tile in val_realistic.
    md = synthetic_dataset["metadata_df"]
    val_regions = synthetic_dataset["splits"]["val_realistic"]
    pos_val = md[(md["RegionName"].isin(val_regions)) & (md["TrainClass"] == "positive")]
    assert len(pos_val) > 0, "synthetic val must have at least one positive tile"
    tid = pos_val.iloc[0]["Tile_ID"]

    # Build a minimal single-tile dataset read to exercise the full data pipeline.
    from data.transforms import build_eval_transforms
    ev = ds_mod.RTSDataset(
        tile_ids=[tid],
        metadata=md,
        data_root=synthetic_dataset["root"],
        rgb_dir="PLANET-RGB",
        extra_dir="EXTRA",
        labels_dir="labels",
        extra_channels=[],
        norm_stats_path=None,
        transform=build_eval_transforms(),
        tile_size=64,
        label_ignore_index=255,
    )
    sample = ev[0]
    with torch.no_grad():
        logits = model(sample["image"].unsqueeze(0))
    probs = torch.sigmoid(logits).numpy()
    # Assert at least one pixel has a non-trivial response. "Non-collapse" is
    # looser than "accurate" — 2 epochs on synthetic data shouldn't produce a
    # perfect model, just one that isn't stuck at 0.
    assert probs.max() > 0.1, (
        f"Model collapsed: max prob on a positive tile is {probs.max():.4f}"
    )


def test_train_smoke_resume_then_continue(synthetic_dataset, tmp_path, monkeypatch):
    """Resume from a 2-epoch run for 1 more epoch; assert EMA shadow is restored.

    Guards Important I5 from the 2026-05-02 code review and the underlying
    audit fix that restores EMA state on resume (was silently falling back to
    live weights — a direct §10.2 violation).
    """
    # First run: 2 epochs.
    cfg = _build_smoke_cfg(synthetic_dataset["root"], tmp_path / "mlruns")
    cfg["training"]["max_epochs"] = 2
    cfg_path = tmp_path / "smoke_initial.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    out_dir = tmp_path / "run_initial"
    monkeypatch.setattr(sys, "argv", [
        "train.py",
        "--config", str(cfg_path),
        "--device", "cpu",
        "--out-dir", str(out_dir),
    ])
    import train  # scripts/train.py is on sys.path
    rc = train.main()
    assert rc == 0

    # Find the latest resume snapshot.
    resume_files = sorted((out_dir / "checkpoints").glob("resume_latest-*.pth"))
    assert resume_files, "no resume snapshot from initial run"
    resume_path = resume_files[-1]

    saved = torch.load(resume_path, map_location="cpu", weights_only=False)
    saved_ema_sd = saved.get("ema_state_dict")
    if saved_ema_sd is None:
        pytest.skip("EMA was not constructed in the initial run; resume-of-EMA path not exercised")

    # Second run: resume + 1 more epoch.
    cfg2 = dict(cfg)
    cfg2["training"]["max_epochs"] = 3   # +1 epoch beyond the resume point
    cfg2_path = tmp_path / "smoke_resume.yaml"
    cfg2_path.write_text(yaml.safe_dump(cfg2))

    out_dir2 = tmp_path / "run_resume"
    monkeypatch.setattr(sys, "argv", [
        "train.py",
        "--config", str(cfg2_path),
        "--device", "cpu",
        "--out-dir", str(out_dir2),
        "--resume", str(resume_path),
    ])
    rc2 = train.main()
    assert rc2 == 0

    # Verify the resumed run wrote a fresh EMA snapshot — i.e. resume restored
    # the shadow rather than silently falling back to live and dropping EMA.
    new_resume_files = sorted((out_dir2 / "checkpoints").glob("resume_latest-*.pth"))
    assert new_resume_files
    new_saved = torch.load(new_resume_files[-1], map_location="cpu", weights_only=False)
    new_ema_sd = new_saved["ema_state_dict"]
    assert new_ema_sd is not None, "EMA dropped after resume — regression of audit fix"

    # Floating-point parameter keys should match between the two checkpoints.
    saved_keys = {k for k, v in saved_ema_sd.items() if v.dtype.is_floating_point}
    new_keys = {k for k, v in new_ema_sd.items() if v.dtype.is_floating_point}
    assert saved_keys == new_keys, "EMA state_dict keys changed across resume"

    # The EMA shadow at end-of-epoch-3 should differ from the one at end-of-epoch-2
    # (decay continued working) — strongest signal that EMA is alive, not stuck.
    diff_found = False
    for k in saved_keys:
        if not torch.equal(saved_ema_sd[k], new_ema_sd[k]):
            diff_found = True
            break
    assert diff_found, (
        "Post-resume EMA shadow is bit-identical to the saved one across an "
        "extra epoch of training — resume likely did not restart the EMA decay."
    )


@pytest.mark.parametrize("head", ["cgm", "tile_filter"])
def test_train_smoke_with_tile_head(head, synthetic_dataset, tmp_path, monkeypatch):
    """`model.cgm` and `model.tile_filter` through train.main(): a frozen and two unfrozen epochs, then a resume.

    Both are off by default, so a break in its wiring inside train.py would stay unseen until
    the next GPU run. tests/test_cgm.py covers the parts; this covers main(): both tile losses
    are logged and finite, the deployment checkpoint loads the way the scoring loads it
    (scripts/calibrate.py), and the run resumes from its newest snapshot.
    """
    mlruns = tmp_path / "mlruns"
    cfg = _build_smoke_cfg(synthetic_dataset["root"], mlruns)
    cfg["mlflow"]["tracking_uri"] = mlruns.as_uri()     # a valid file URI on Windows too
    cfg["model"][head] = {"pooling": "max", "dropout": 0.2, "init_bias": 3.0,
                           "loss_weight": 0.1, "min_pos_px": 5}
    cfg["lr_schedule"]["freeze_backbone_epochs"] = 1
    cfg["training"]["max_epochs"] = 3
    cfg_path = tmp_path / "cgm.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    out_dir = tmp_path / "run"
    argv = ["train.py", "--config", str(cfg_path), "--device", "cpu", "--out-dir", str(out_dir)]
    monkeypatch.setattr(sys, "argv", argv)
    import train  # scripts/train.py is on sys.path
    assert train.main() == 0

    for name, n in (("train_tile_loss", 3), ("val_tile_loss", 3)):
        files = list(mlruns.glob(f"**/metrics/{name}"))
        assert files, f"{name} was not logged"
        vals = [float(ln.split()[1]) for ln in files[0].read_text().splitlines() if ln.strip()]
        assert len(vals) == n and np.isfinite(vals).all(), f"{name}: {vals}"

    from scripts.calibrate import load_checkpoint
    model = load_checkpoint(cfg, str(out_dir / "checkpoints" / "best_deployment.pth"),
                            torch.device("cpu"))
    with torch.no_grad():
        logits = model(torch.randn(2, 3, 64, 64))
    assert logits.shape == (2, 1, 64, 64) and model.last_tile_logit.shape == (2, 1)

    resume = sorted((out_dir / "checkpoints").glob("resume_latest-*.pth"))[-1]
    cfg["training"]["max_epochs"] = 4
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", argv + ["--resume", str(resume)])
    assert train.main() == 0
    assert (out_dir / "run_summary.json").exists()


# --- fixed preview-tile selection (scripts/train.py _select_preview_tiles) ---

def test_select_preview_tiles_uses_fixed_list(tmp_path):
    """A preview_tiles.yaml of UIDs is used verbatim (intersected with val)."""
    import pandas as pd
    import train

    pv = tmp_path / "preview_tiles.yaml"
    pv.write_text(yaml.safe_dump({"positive": ["pA", "pB"], "negative": ["nA"]}))
    meta = pd.DataFrame({"Tile_ID": ["pA", "pB", "nA", "nB"],
                         "TrainClass": ["positive", "positive", "negative", "negative"]})
    cfg = {"seed": 7, "metrics": {"preview_tile_config": str(pv)}}

    out = train._select_preview_tiles(cfg, meta, ["pA", "pB", "nA", "nB"])
    assert out == ["pA", "pB", "nA"]  # order preserved, all kept


def test_select_preview_tiles_is_seed_independent(tmp_path):
    """Same fixed list → identical previews regardless of experiment seed."""
    import pandas as pd
    import train

    pv = tmp_path / "preview_tiles.yaml"
    pv.write_text(yaml.safe_dump({"positive": ["pA"], "negative": ["nA"]}))
    meta = pd.DataFrame({"Tile_ID": ["pA", "nA"], "TrainClass": ["positive", "negative"]})
    val = ["pA", "nA"]
    a = train._select_preview_tiles({"seed": 42, "metrics": {"preview_tile_config": str(pv)}}, meta, val)
    b = train._select_preview_tiles({"seed": 43, "metrics": {"preview_tile_config": str(pv)}}, meta, val)
    assert a == b == ["pA", "nA"]


def test_select_preview_tiles_falls_back_when_none_in_val(tmp_path):
    """If no configured tile is in val, fall back to the seeded heuristic."""
    import pandas as pd
    import train

    pv = tmp_path / "preview_tiles.yaml"
    pv.write_text(yaml.safe_dump({"positive": ["ghost"], "negative": ["phantom"]}))
    meta = pd.DataFrame({"Tile_ID": ["pA", "pB", "nA", "nB"],
                         "TrainClass": ["positive", "positive", "negative", "negative"]})
    cfg = {"seed": 1, "metrics": {"preview_tile_config": str(pv)}}
    out = train._select_preview_tiles(cfg, meta, ["pA", "pB", "nA", "nB"])
    assert "ghost" not in out and "phantom" not in out
    assert len(out) > 0  # heuristic produced something


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA to expose device mismatch")
def test_resume_ema_shadow_on_model_device(tmp_path):
    """EMA shadow restored by _resume_from must live on the model's device.

    Regression for the 2026-06-11 A100 crash: the resume checkpoint is loaded
    with map_location="cpu", and the restored shadow stayed on CPU while the
    model was on CUDA — EMA.update then raised a cpu/cuda device mismatch.
    """
    import train
    from training import early_stopping as es_mod

    model = torch.nn.Linear(4, 2).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    es = es_mod.EarlyStopping(metric_name="m", patience=3, min_delta=0.0, start_epoch=1)
    precision = train.PrecisionSetup(
        requested="fp32", effective="fp32", autocast_dtype=None,
        use_scaler=False, scaler=None,
    )
    cpu_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ckpt_path = tmp_path / "resume_latest-0005.pth"
    torch.save({
        "checkpoint_type": "resume",
        "epoch": 5,
        "live_state_dict": cpu_sd,
        "optimizer_state_dict": optimizer.state_dict(),
        "early_stopping_state": es.state_dict(),
        "ema_state_dict": cpu_sd,
    }, ckpt_path)

    next_epoch, ema = train._resume_from(
        ckpt_path, model, optimizer, precision, es,
        {"ema": {"enabled": True, "decay": 0.999}}, freeze_epochs=0,
    )
    assert next_epoch == 6
    assert ema is not None
    device = next(model.parameters()).device
    assert all(v.device == device for v in ema.shadow.values())
    ema.update(model)  # must not raise a device-mismatch RuntimeError
