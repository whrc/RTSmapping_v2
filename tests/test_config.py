"""Tests for utils/config.py — base-config inheritance and merge semantics."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.config import (
    TRAINING_TOP_LEVEL_KEYS,
    _deep_merge,
    load_config,
    resolve_subset_roots,
    validate_training_config,
    vectorize_min_blob_px,
)


def _write(path: Path, cfg: dict) -> Path:
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_load_config_without_base_unchanged(tmp_path):
    p = _write(tmp_path / "a.yaml", {"seed": 42, "training": {"lr": 0.001}})
    assert load_config(p) == {"seed": 42, "training": {"lr": 0.001}}


def test_base_merge_nested_override(tmp_path):
    _write(tmp_path / "baseline.yaml",
           {"seed": 42, "training": {"lr": 0.001, "epochs": 300},
            "mlflow": {"run_name": "baseline", "experiment_name": "rts"}})
    p = _write(tmp_path / "exp.yaml",
               {"base": "baseline.yaml", "seed": 44,
                "mlflow": {"run_name": "exp_seed44"}})
    cfg = load_config(p)
    assert cfg["seed"] == 44                              # overridden
    assert cfg["training"] == {"lr": 0.001, "epochs": 300}  # inherited
    assert cfg["mlflow"]["run_name"] == "exp_seed44"      # nested override
    assert cfg["mlflow"]["experiment_name"] == "rts"      # nested sibling kept
    assert "base" not in cfg                              # key consumed


def test_base_merge_lists_replace_not_concat(tmp_path):
    _write(tmp_path / "baseline.yaml", {"metrics": {"ratios": [5, 10, 20]}})
    p = _write(tmp_path / "exp.yaml",
               {"base": "baseline.yaml", "metrics": {"ratios": [5]}})
    assert load_config(p)["metrics"]["ratios"] == [5]


def test_missing_base_raises(tmp_path):
    p = _write(tmp_path / "exp.yaml", {"base": "nope.yaml", "seed": 1})
    with pytest.raises(FileNotFoundError, match="Base config not found"):
        load_config(p)


def test_chained_base_rejected(tmp_path):
    _write(tmp_path / "root.yaml", {"seed": 1})
    _write(tmp_path / "mid.yaml", {"base": "root.yaml", "seed": 2})
    p = _write(tmp_path / "leaf.yaml", {"base": "mid.yaml", "seed": 3})
    with pytest.raises(ValueError, match="Chained bases"):
        load_config(p)


def test_deep_merge_does_not_mutate_inputs():
    base = {"a": {"b": 1}}
    override = {"a": {"c": 2}}
    merged = _deep_merge(base, override)
    assert merged == {"a": {"b": 1, "c": 2}}
    assert base == {"a": {"b": 1}} and override == {"a": {"c": 2}}


# --- validate_training_config: guards against silently-ignored mis-nested top-level keys ---

def test_validate_accepts_only_known_top_level_keys():
    cfg = {"seed": 42, "training": {"early_stopping": {"start_epoch": 45}},
           "model": {"backbone": "efficientnet-b5"}, "mlflow": {"run_name": "x"}}
    assert validate_training_config(cfg) is None  # no raise


def test_validate_rejects_top_level_early_stopping():
    # The recurring bug: early_stopping at the top level is silently ignored by train.py.
    cfg = {"training": {}, "mlflow": {}, "early_stopping": {"start_epoch": 70}}
    with pytest.raises(ValueError, match=r"training\.early_stopping"):
        validate_training_config(cfg, "exp.yaml")


def test_validate_rejects_unknown_key_and_lists_all_stray():
    cfg = {"mlflow": {}, "early_stopping": {}, "max_epochs": 120, "bogus": 1}
    with pytest.raises(ValueError) as exc:
        validate_training_config(cfg)
    msg = str(exc.value)
    assert "early_stopping" in msg and "max_epochs" in msg and "bogus" in msg


def test_validate_schema_matches_base_recipe_keys():
    # The canonical training recipe must validate cleanly against the allow-list.
    cfg = load_config(Path(__file__).resolve().parent.parent / "configs" / "base_v2_fast.yaml")
    assert validate_training_config(cfg) is None
    assert set(cfg) - {"_config_path"} <= TRAINING_TOP_LEVEL_KEYS


def test_no_new_configs_inherit_the_frozen_phase0c_schedule():
    """phase0c_seed42.yaml is FROZEN at start_epoch 101; new configs use base_v2_fast.yaml.

    New configs get written by copying a sibling; landing on a phase0c-rooted one silently
    reinstates the 101-epoch early-stop floor and burns the whole overfit tail. Counting the
    children needs no exemption list: any *new* one turns this red.
    """
    configs = Path(__file__).resolve().parent.parent / "configs"
    users = [p.name for p in configs.rglob("*.yaml")
             if (yaml.safe_load(p.read_text()) or {}).get("base") == "phase0c_seed42.yaml"]
    assert len(users) == 68, (
        f"{len(users)} configs inherit the FROZEN phase0c schedule (start_epoch 101); expected the "
        "68 historical ones. New training configs must use `base: base_v2_fast.yaml` (45/5/120).")


def test_vectorize_min_blob_px_prefers_new_key():
    assert vectorize_min_blob_px({"vectorize_min_blob_px": 2000}) == 2000


def test_vectorize_min_blob_px_reads_legacy_key_with_warning(caplog):
    """Deployment packages already on GCS carry the pre-2026-08-12 name."""
    with caplog.at_level("WARNING"):
        assert vectorize_min_blob_px({"min_blob_size_px": 2000}) == 2000
    assert "legacy key" in caplog.text


def test_vectorize_min_blob_px_new_key_wins_over_legacy():
    assert vectorize_min_blob_px(
        {"vectorize_min_blob_px": 10, "min_blob_size_px": 2000}) == 10


def test_vectorize_min_blob_px_default_when_absent():
    assert vectorize_min_blob_px({}, 10) == 10


def test_deployment_yaml_uses_the_renamed_key():
    """The eval-stage `metrics.min_blob_size_px` and this vectorization-stage floor
    are different parameters; the shared name is what confused the manuscript drafts.
    """
    cfg = load_config(Path(__file__).resolve().parent.parent / "configs" / "deployment.yaml")
    assert cfg["vectorize_min_blob_px"] == 2000
    assert "min_blob_size_px" not in cfg


# ---- data.subsets_dir: a config's mined roots come from versions.yaml (SCHEME 4) ----
REGISTRY = {
    "subsets": [{"name": "D1.0", "splits": True, "gcs_root": "gs://b/training/v1.0"},
                {"name": "s_neg_20261222", "heldout_from": "D1.0"},
                {"name": "s_pos_poly_20261222", "heldout_from": "D1.0"}],
    "data": [{"id": "D1.0", "subsets": ["D1.0"]},
             {"id": "D1.1", "gcs_root": "gs://b/training/v1.1_delta"},
             {"id": "D4.0", "subsets": ["D1.0", "s_neg_20261222", "s_pos_poly_20261222"]}],
}


def _data_cfg(**data):
    return {"data": {"version": "D4.0", "subsets_dir": "/outputs/subsets", **data}}


def test_subset_roots_are_resolved_from_the_registry():
    """The gated run trains on every main/; `data.holdout` adds every holdout/. All train-only."""
    gated = resolve_subset_roots(_data_cfg(), REGISTRY)["data"]
    assert gated["additional_roots"] == ["/outputs/subsets/s_neg_20261222/main",
                                         "/outputs/subsets/s_pos_poly_20261222/main"]
    assert gated["train_only_roots"] == gated["additional_roots"]
    serving = resolve_subset_roots(_data_cfg(holdout=True), REGISTRY)["data"]["additional_roots"]
    assert serving == ["/outputs/subsets/s_neg_20261222/main", "/outputs/subsets/s_neg_20261222/holdout",
                       "/outputs/subsets/s_pos_poly_20261222/main", "/outputs/subsets/s_pos_poly_20261222/holdout"]


def test_a_config_without_subsets_dir_is_left_alone():
    """Every existing config, and an experiment that lists its roots by hand."""
    cfg = {"data": {"version": "D1.0", "additional_roots": ["/x"]}}
    assert resolve_subset_roots(cfg, REGISTRY) == {"data": {"version": "D1.0", "additional_roots": ["/x"]}}
    base_only = resolve_subset_roots({"data": {"version": "D1.0", "subsets_dir": "/s"}}, REGISTRY)["data"]
    assert base_only["additional_roots"] == [] and base_only["train_only_roots"] == []


@pytest.mark.parametrize("data, needle", [
    ({"additional_roots": ["/x"]}, "both"),
    ({"version": "none"}, "not a data id"),
    ({"version": "D1.1"}, "no subsets"),
], ids=["hand-listed-too", "unknown-id", "legacy-id"])
def test_subset_roots_fail_loudly(data, needle):
    with pytest.raises(ValueError, match=needle):
        resolve_subset_roots(_data_cfg(**data), REGISTRY)


@pytest.mark.parametrize("seed", [42, 43, 44])
def test_g4_rebaseline_configs_are_the_locked_recipe(seed):
    """The G4 re-baseline differs from M1.0's recipe only in the seed and the run name.

    The three runs are also the control of the cgm screen (docs/cgm.md §6), so a stray key
    here would move the re-baseline and the pair together.
    """
    configs = Path(__file__).resolve().parent.parent / "configs"
    cfg = load_config(configs / f"aug_trivialaugment_deploy_g4_seed{seed}.yaml")
    recipe = load_config(configs / "aug_trivialaugment_deploy.yaml")
    validate_training_config(cfg)
    assert cfg.pop("seed") == seed
    assert cfg["mlflow"].pop("run_name") == f"aug_trivialaugment_deploy_g4_seed{seed}"
    recipe.pop("seed")
    recipe["mlflow"].pop("run_name")
    assert cfg == recipe
