"""Tests for `tile_filter`, the tile existence filter (docs/tile_filter.md).

The tile labels, the tile loss and the head itself are those of `cgm` and are covered by
tests/test_cgm.py. These tests cover what is different: the tile score is a second output that
the dense output and the dense loss never see. CPU only, resnet18 at 64 px.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from losses import build_loss  # noqa: E402
from models import build_model  # noqa: E402
from models.segmentation import ExistenceGate, TileWiseFilter, tile_head_cfg  # noqa: E402
from train import PrecisionSetup, _train_one_epoch, _validate  # noqa: E402
from utils.config import load_config, validate_training_config  # noqa: E402

TILE_FILTER = {"pooling": "max", "dropout": 0.2, "loss_weight": 0.1, "min_pos_px": 50}


def _cfg(**model_overrides) -> dict:
    return {"channels": {"rgb": True, "extra": [{"name": "ndvi", "band": 0}]},
            "model": {"architecture": "unetplusplus", "backbone": "resnet18", "pretrained": False,
                      "output_bias_prior": 0.005, **model_overrides},
            "loss": {"function": "focal", "focal_gamma": 2.0, "focal_alpha": 0.25},
            "data": {"label_ignore_index": 255}, "metrics": {"pr_auc_ratios": [5, 10, 20]}}


def _loader() -> list[dict]:
    g = torch.Generator().manual_seed(0)
    labels = torch.zeros(4, 64, 64, dtype=torch.long)
    labels[0, 10:30, 10:30] = 1                            # 400 px: a positive tile
    return [{"image": torch.randn(4, 4, 64, 64, generator=g), "label": labels,
             "tile_id": [f"t{i}" for i in range(4)]}]


def test_the_output_is_the_dense_map_and_the_tile_logit_is_kept():
    model = build_model(_cfg(tile_filter=TILE_FILTER)).eval()
    assert isinstance(model, TileWiseFilter) and not isinstance(model, ExistenceGate)
    x = torch.randn(2, 4, 64, 64)
    with torch.no_grad():
        y = model(x)
        dense, z = model.base(x)
    assert y.shape == (2, 1, 64, 64) and torch.equal(y, dense)
    assert model.last_tile_logit.shape == (2, 1) and torch.equal(model.last_tile_logit, z)
    assert model.encoder is model.base.encoder and model.segmentation_head is model.base.segmentation_head
    assert not any("last_tile" in k for k in model.state_dict())


def test_the_dense_loss_does_not_reach_the_head_and_the_tile_loss_does_not_reach_the_decoder():
    model = build_model(_cfg(tile_filter=TILE_FILTER))
    head = list(model.base.classification_head.parameters())
    decoder = list(model.base.decoder.parameters())
    x = torch.randn(2, 4, 64, 64)
    model(x).sum().backward()
    assert all(p.grad is None for p in head) and any(p.grad is not None for p in decoder)
    model.zero_grad(set_to_none=True)
    model(x)
    model.last_tile_logit.sum().backward()
    assert any(p.grad is not None for p in head) and all(p.grad is None for p in decoder)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.parameters())


def test_train_and_validate_use_the_tile_loss():
    torch.manual_seed(0)
    cfg = _cfg(tile_filter=TILE_FILTER)
    model, fp32 = build_model(cfg), PrecisionSetup(requested="fp32", effective="fp32", autocast_dtype=None,
                                                   use_scaler=False, scaler=None)
    before = {k: v.clone() for k, v in model.base.classification_head.state_dict().items()}
    out = _train_one_epoch(model, _loader(), build_loss(cfg), torch.optim.AdamW(model.parameters(), lr=1e-3), fp32,
                           torch.device("cpu"), grad_clip_norm=1.0, ema=None, exposure_counter={},
                           tile_cfg=tile_head_cfg(cfg["model"]))
    assert out["train_tile_loss"] > 0 and out["train_nan_steps"] == 0
    assert any(not torch.equal(before[k], v) for k, v in model.base.classification_head.state_dict().items())
    metrics, _, _ = _validate(model, _loader(), build_loss(cfg), fp32, torch.device("cpu"), cfg)
    assert metrics["val_tile_loss"] > 0


def test_cgm_and_tile_filter_exclude_each_other():
    assert tile_head_cfg({}) is None and tile_head_cfg({"tile_filter": TILE_FILTER}) == TILE_FILTER
    with pytest.raises(ValueError, match="not both"):
        build_model(_cfg(tile_filter=TILE_FILTER, cgm=TILE_FILTER))
    with pytest.raises(ValueError, match="model.tile_filter"):
        build_model(_cfg(tile_filter=TILE_FILTER, architecture="fpn"))


@pytest.mark.parametrize("pooling", ["max", "avg"])
def test_tile_filter_configs_differ_from_their_control_only_in_tile_filter(pooling):
    arm = load_config(REPO_ROOT / "configs" / f"tile_filter_{pooling}_seed42.yaml")
    ctrl = load_config(REPO_ROOT / "configs" / "aug_trivialaugment_deploy_g4_seed42.yaml")
    validate_training_config(arm)
    assert arm["model"].pop("tile_filter") == {**TILE_FILTER, "pooling": pooling}
    assert arm["mlflow"].pop("run_name") == f"tile_filter_{pooling}_seed42"
    ctrl["mlflow"].pop("run_name")
    assert arm == ctrl
