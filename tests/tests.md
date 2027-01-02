# Tests

Living doc for the test suite. **Update this file whenever you add, remove, or meaningfully change a test.** Keep the per-file tables and the coverage-gap section in sync with the code.

---

## Purpose

Two-tier verification:

- **Tier 1 — `pytest tests/`**: runs on synthetic fixtures, no GCS, no GPU. Fast suite ~12 s, plus the end-to-end train-smoke at ~130 s. Guards code correctness and contracts. **Must be green before any real-data work.**
- **Tier 2 — real-data scripts**: runs on the real D0.1 bucket on the L4 VM.
    - Phase 0 data checks: `scripts/check_data_content.py` (bucket structure) + `scripts/check_data.py` (DataLoader preview).
    - Phase 1 training smoke: `python scripts/train.py --config configs/smoke.yaml` (2 epochs on a subset of real regions; inference.md §6.4 gate).
    - Inference validation: `scripts/validate_inference_tiny.py` (real 2025 quads + GPU; 11 PASS/FAIL checks on overlap/stitching/fusion/NoData/resume — results in `docs/inference_validation.md`).

**Green pytest ≠ "this works on real imagery"** — it means the plumbing doesn't crash and the invariants hold on canned input. Real-data surprises (CRS mismatches, radiometric drift, missing EXTRA bands, OOM on real tile sizes) are caught by Tier 2, not here.

---

## Running

```bash
# Activate the venv on the L4 VM
source ~/ml-env/bin/activate

# Full suite
pytest tests/ -v

# One file
pytest tests/test_sampler.py -v

# One test
pytest tests/test_sampler.py::test_sampler_determinism_across_epochs -v
```

Deps: `pytest`, `rasterio`, `pandas`, `pyyaml`, `numpy`, `scipy`, `albumentations`, `torch` (CPU is fine). Install via `pip install -r requirements.txt` (torch separately via the CUDA index per `computing/vm_instruction.md`).

---

## Fixtures

Defined in [conftest.py](conftest.py).

| Fixture | What you get | Notes |
|---|---|---|
| `synthetic_dataset` | Temp dir laid out like `gs://.../training/v2-alpha/`: 4 regions × 3 tiles = 12 tiles (8 positive, 4 negative), 64×64 GeoTIFFs in `PLANET-RGB/`, `EXTRA/` (4-band), `labels/`, plus `metadata.csv` and `splits.yaml`. | Returns `{root, metadata_df, splits}`. 64×64 instead of 512×512 for speed. |

Fresh temp dir per test — no cross-test state leakage.

---

## Strictness legend

- **real** — exercises an actual invariant or contract; a genuine bug would fail it.
- **shallow** — smoke test; only catches egregious mistakes (typos, imports, empty returns).
- **placeholder** — present but known to be weak; flagged in "Coverage gaps" for future work.

---

## Test inventory

### [test_splits.py](test_splits.py)

| Test | Checks | Strictness |
|---|---|---|
| `test_load_metadata_and_splits` | CSV + YAML parse, required columns exist, `TrainClass` ∈ {positive, negative} | shallow |
| `test_get_tile_ids_returns_correct_counts` | `train` → 6 tile IDs; `class_filter="positive"` → 4 | real |
| `test_no_region_leakage_passes_on_clean` | Disjoint splits don't raise (strips `val_balanced` which intentionally duplicates `val_realistic` regions) | real |
| `test_no_region_leakage_fails_on_overlap` | Region in two splits → `ValueError` mentioning the region | real |
| `test_split_summary_counts` | Per-split positive/negative counts match the fixture | real |
| `test_load_tile_allowlist_parses_and_rejects_empty` | One id per line, blanks ignored; empty file → `ValueError` | real — `splits.tile_allowlist` |
| `test_a_train_only_root_resolves_wholly_to_train` | `get_train_tile_ids`: every tile of a `data.train_only_roots` root goes to train whatever its region (val, test, `none`); without the setting train stays region-resolved; a root not among the data roots is an error | real — the held-out root's only route into training (`data/mining.md` §9) |

### [test_normalization.py](test_normalization.py)

| Test | Checks | Strictness |
|---|---|---|
| `test_welford_matches_numpy` | 8-chunk streamed Welford ≈ `np.mean`/`np.std` at atol/rtol 1e-4 | real |
| `test_build_stats_no_extra` | No `"extra"` block when `extra=None` | shallow |
| `test_build_stats_with_extra_variable_channels` | Arbitrary EXTRA channel names (`"custom_signal"`) survive | real — flexible-EXTRA guarantee |
| `test_save_load_roundtrip` | JSON write → read preserves values | shallow |
| `test_stats_to_arrays_rgb_only` | `with_extra=False` returns RGB only | shallow |
| `test_stats_to_arrays_with_extra` | Concatenation order: RGB first, then EXTRA in declared order | real |
| `test_fill_nodata_inference_convention_chw_perpixel_float` | Shared `fill_nodata_with_mean` on the inference path (CHW float32, per-pixel mask broadcast across channels) fills exact (unrounded) mean; rest untouched — Rule-3 train/inference parity | real |
| `test_fill_nodata_rounds_for_integer_raster` | uint8 raster → mean rounded to dtype (on-disk raw-value contract) | real |
| `test_build_norm_arrays_modes_and_clip` | `build_norm_arrays` maps the stats `mode`/`clip`/`scale` to per-channel arrays (RGB plain z-score; EXTRA zscore-with-clip vs fixed_scale) — data.md §9 | real |
| `test_apply_norm_zscore_clip_and_fixed_scale` | `apply_norm` clips before z-score on zscore channels; divides by `scale` (no z-score) on fixed_scale (SE_PROTO) channels | real — the §9 dispatch contract |
| `test_apply_norm_neutralizes_nonfinite_extra` | Non-finite EXTRA pixels (SE coverage gaps, NDVI/NBR div-zero) → 0 post-norm (channel mean / no-signal), so NoData can't propagate NaN into the network — fixes the Phase-4 validation crash (2026-06-17) | real |
| `test_apply_norm_rgb_only_matches_plain_zscore` | No EXTRA/modes ⇒ dispatch == plain `(x-μ)/σ` (backward-compat) | real |
| `test_build_stats_dict_records_modes` | `build_stats_dict` carries `extra_modes`/`extra_clips`/`extra_scales` into the `extra` block | shallow |

### [test_extra_channels.py](test_extra_channels.py)

EXTRA derivation SSoT (`data/extra_channels.py`). SE + ArcticDEM math only — Earth Engine is
mocked or bypassed (`dem_derivatives` is pure numpy/scipy; the grid builders are pure arithmetic).

| Test | Checks | Strictness |
|---|---|---|
| `test_band_norm_mode` | `band_norm_mode` returns "zscore" for NDVI/SE_PCA/TC and "fixed_scale" for SE_PROTO; unknown band → `ValueError` | real — §9 SSoT |
| `test_se_bands_projection_and_cosine` | With `fetch_se_raw` mocked: `se_bands` returns {2,3,4,5} of shape (H,W); SE_PROTO ∈ [-1,1]; SE_PCA1 == manual `flat @ component[0]` projection | real — SE derivation math |
| `test_se_bands_nan_propagates` | A no-coverage (NaN) SE pixel yields NaN SE bands; finite pixels stay finite (matches S2 NaN handling) | real |
| `test_se_bands_zero_vector_is_nan` | A no-coverage SE pixel arriving as an all-zero vector (not NaN) → NaN SE_PCA *and* SE_PROTO, so `(0-pca_mean)@comps.T` can't leak a nonzero artifact | real — B1 NoData contract |
| `test_group_bands_have_no_duplicate_indices` | `GROUP_BANDS` indices are unique and cover `0..N_EXTRA_BANDS_DEM-1` — `band_norm_mode` resolves by index, so a collision would silently mis-normalize | real — §9 SSoT |
| `test_dem_slope_is_in_ground_degrees` | 1 m rise per pixel at 1 m/px → exactly 45° | real — terrain math |
| `test_dem_slope_scales_with_ground_scale_not_map_scale` | Doubling ground m/px halves `tan(slope)` | **real — regression for the Web-Mercator map-unit bug** (2.0–4.1× latitude-dependent slope error) |
| `test_dem_curvature_sign_and_planar_zero` | Curvature ≈ 0 on a plane; > 0 everywhere in a concave bowl (slump-floor sign convention) | real |
| `test_dem_relative_elevation_zero_on_uniform_slope_center` | On a plane, elevation − own focal mean ≈ 0 at tile centre | real |
| `test_dem_derivatives_shape_and_bands` | Returns exactly `DEM_BAND_IDX`, each `(H,W)` float32 with the halo cropped | real |
| `test_dem_void_stays_nan_and_does_not_poison_the_window` | An ArcticDEM void is NaN in **every** band at that pixel (not displaced by the gradient stencil), while >90 % of the tile stays finite | real — NoData contract |
| `test_nan_uniform_filter_matches_plain_mean_without_nans` | NaN-aware box mean == `scipy.uniform_filter` when there are no NaNs | real |
| `test_ground_scale_shrinks_with_latitude` | `ground_scale_m` == map scale × cos(lat) at 60°/74° N | real |
| `test_coarse_grid_pads_by_the_relev_radius_in_ground_metres` | Coarse grid is square, centred, and pads ≥ `DEM_RELEV_RADIUS_M` of *ground* so the focal window is never edge-extended | real |
| `test_halo_grid_grows_symmetrically` | Halo grid grows `2*DEM_HALO_PX` per axis with the origin shifted correctly, same CRS/pixel size | real |

### [test_generate_extra_tiles.py](test_generate_extra_tiles.py)

Covers the CSV-bbox footprint source added for the 2025 inference EXTRA handoff (doc §6.5) — pure logic only; the GEE fetch is not exercised.

| Test | Checks | Strictness |
|------|--------|------------|
| `test_load_ids_and_bounds_inference_schema` | `tile_id,minx,miny,maxx,maxy` CSV → ids + correct `{id: bounds}` map | real |
| `test_load_ids_training_schema_has_no_bounds` | Legacy `Tile_ID` CSV (no bbox cols) → ids only, bounds `None` (falls back to `--rgb-dir`) | real |
| `test_profile_from_bounds_coregisters` | Profile is EPSG:3857, 512², 8-band float32; transform maps pixel (0,0)→(minx,maxy) and (512,512)→(maxx,miny) | real — co-registration contract |
| `test_write_bands_creates_then_resumes` | First write creates 8-band NaN stack + fills NDVI; tile "done" for `--groups s2` only once {0,1,6,7} all non-NaN | real — resumability |
| `test_dem_sidecar_is_12_bands_and_leaves_canonical_alone` | `--groups dem` writes a 12-band tile with 8–11 filled and 0–7 NaN, while an 8-band canonical tile stays "complete" at its own count (else a DEM run would mark all 22,259 EXTRA tiles stale) | real — sidecar contract |
| `test_needs_work_flags_wrong_band_count` | An 8-band file can't satisfy a 12-band request — the reason DEM goes to a sidecar instead of being appended in place | real |
| `test_read_band_roundtrips_ndvi` | `--copy-ndvi-from` reads band 0 verbatim, so sidecar NDVI is bit-identical to canonical (no GEE re-query, no drift vs the comparator) | real — comparability |

### [test_export_s2_composites.py](test_export_s2_composites.py)

Covers the bulk S2 export grid/domain geometry (doc §3); EE + GCS not exercised.

| Test | Checks | Strictness |
|------|--------|------------|
| `test_latlon_grid_aligns_and_covers` | `latlon_grid` cells are origin-aligned `dlon×dlat` and cover the bbox corners | real |
| `test_cell_id_deterministic_and_sign_safe` | `cell_id` stable + sign-safe (`W1500_N0740`, `E0000_S0025`); distinct corners → distinct ids | real |
| `test_domain_cells_keeps_only_intersecting` | Cells filtered to those intersecting the (reprojected) domain polygon; clip ⊆ domain ∩ cell; far cell excluded | real |
| `test_queue_full_error_is_recognised` | the per-user ceiling arrives as a message, not a typed exception | real |
| `test_submit_with_backoff_waits_out_a_full_queue` | a full queue is a wait, not a failure | real — three years' launches died at 3,002 tasks because the per-project slot check cannot see the per-user ceiling |
| `test_submit_with_backoff_reraises_other_errors` | a real export bug surfaces at once | real — otherwise it would be retried for a day |
| `test_submit_with_backoff_gives_up_eventually` | a queue that never drains is not waited on forever | real |

### [test_sampler.py](test_sampler.py)

| Test | Checks | Strictness |
|---|---|---|
| `test_parse_schedule_sorted` | Schedule dict parses and sorts by epoch range | real |
| `test_ratio_for_epoch` | Epoch bucket lookup + clamp-to-last on out-of-range | real |
| `test_sampler_ratio_1_1` | batch=8, ratio 1:1 → exactly 4 pos / 4 neg | real |
| `test_sampler_ratio_1_5_shifts_distribution` | batch=12, ratio 1:5 → exactly 2 pos / 10 neg | real |
| `test_sampler_determinism_across_epochs` | Same seed+epoch → identical sequence; different epoch → different sequence | real — reproducibility lock |
| `test_sampler_requires_both_classes` | Zero negatives → `ValueError("both classes")` | real |
| `test_filter_train_positive_subset_keeps_negatives_intact` | `_filter_train_positive_subset` (in `scripts/train.py`): subset_pct=25 keeps 25% of positives, all negatives untouched | real — Phase 0 §3.2 + Phase 2 §5.1 contract |
| `test_filter_train_positive_subset_is_deterministic` | Two invocations with the same input give the same output (seed=42 hard-coded) | real — reproducibility |
| `test_filter_train_positive_subset_full_pct_no_op` | subset_pct=100 keeps every tile | shallow — boundary case |

### [test_config.py](test_config.py)

| Test | Checks | Strictness |
|---|---|---|
| `test_load_config_without_base_unchanged` | no `base:` key → behavior identical to before | shallow |
| `test_base_merge_nested_override` | `base: baseline.yaml` inherits all keys; overrides win at any nesting depth; sibling keys preserved; `base` key consumed | real — config-inheritance contract |
| `test_base_merge_lists_replace_not_concat` | lists replace wholesale (no concat surprises) | real |
| `test_missing_base_raises` | dangling base path → FileNotFoundError naming both files | real |
| `test_chained_base_rejected` | base-of-base → ValueError (one level only, by design) | real |
| `test_deep_merge_does_not_mutate_inputs` | merge is pure | real |
| `test_validate_accepts_only_known_top_level_keys` | a valid training cfg passes `validate_training_config` | real |
| `test_validate_rejects_top_level_early_stopping` | the recurring bug — top-level `early_stopping:` (silently ignored by train.py) → ValueError naming `training.early_stopping` | real — guards a known GPU-h-wasting foot-gun |
| `test_validate_rejects_unknown_key_and_lists_all_stray` | every stray top-level key is listed in the error | real |
| `test_validate_schema_matches_base_recipe_keys` | canonical `base_v2_fast.yaml` validates cleanly; its keys ⊆ allow-list (schema stays in sync with the recipe) | real |
| `test_no_new_configs_inherit_the_frozen_phase0c_schedule` | exactly 68 configs declare `base: phase0c_seed42.yaml` — a new one would inherit the FROZEN `start_epoch: 101` floor | real — guards the recurring stop-schedule regression |
| `test_g4_rebaseline_configs_are_the_locked_recipe` (×3) | `aug_trivialaugment_deploy_g4_seed42/43/44` pass `validate_training_config` and equal `aug_trivialaugment_deploy` except the seed and the run name | real — the three runs are the G4 re-baseline and the control of the `cgm` pair |
| `test_subset_roots_are_resolved_from_the_registry` | `data.subsets_dir` + `data.version` → every train-only subset's `main` root, plus `holdout` with `data.holdout: true`; both root lists equal | real — configs do not copy the subset list |
| `test_a_config_without_subsets_dir_is_left_alone` | hand-listed roots are untouched; a one-subset id resolves to no extra roots | real |
| `test_subset_roots_fail_loudly[...]` (3 cases) | hand-listed roots together with `subsets_dir`, an unknown data id, a legacy id without subsets → `ValueError` | real |
| `test_vectorize_min_blob_px_prefers_new_key` | `vectorize_min_blob_px` is read when present | shallow |
| `test_vectorize_min_blob_px_reads_legacy_key_with_warning` | deployment packages already on GCS carry the pre-2026-08-12 `min_blob_size_px`; still resolves, and warns | real — back-compat contract for shipped packages |
| `test_vectorize_min_blob_px_new_key_wins_over_legacy` | new key takes precedence when both are present | real |
| `test_vectorize_min_blob_px_default_when_absent` | neither key → caller's default | shallow |
| `test_deployment_yaml_uses_the_renamed_key` | `configs/deployment.yaml` carries `vectorize_min_blob_px` and no longer the eval-colliding `min_blob_size_px` | real — guards the name split that caused the 10/80/2000 manuscript confusion |

### [test_dataset.py](test_dataset.py)

| Test | Checks | Strictness |
|---|---|---|
| `test_parse_extra_spec_empty` | `None` and `[]` both → `[]` | shallow |
| `test_parse_extra_spec_flexible_names` | Arbitrary names parsed, band indices preserved | real — flexible-EXTRA guarantee |
| `test_parse_extra_spec_rejects_missing_keys` | Missing `name` or `band` → `ValueError` | real |
| `test_dataset_rejects_soft_labels` | `boundary_handling="soft_labels"` raises `NotImplementedError` (deferred to a later iteration, training.md §5.5) | real — guards a config option that isn't wired to code |
| `test_dataset_rejects_unknown_boundary_handling` | Unknown value (e.g. `"bogus"`) raises `ValueError` | real |
| `test_dataset_rgb_only` | `(3, 64, 64) float32` image, `(64, 64) int64` label, str `tile_id`; negative tiles return synthetic all-zero label (no label file needed) | real — end-to-end plumbing |
| `test_dataset_with_variable_extra` | Bands [0, 2] + arbitrary names → `(5, 64, 64)` | real — flexible-EXTRA end-to-end |
| `test_dataset_label_values_in_set` | Every label's unique values ⊂ {0, 1, 255} | real |
| `test_mixing_is_seed_reproducible` | With copy-paste `p=1`: same `(seed, idx)` → identical `__getitem__` output; a different `seed` changes it (proves the mixing RNG is seeded, not fixed) | real — B2 reproducibility lock |
| `test_boundary_dilation_adds_ignore` | Width=2 dilation creates 255 band and preserves interior 1s | real |
| `test_substitute_nodata_all_band_zero_becomes_ignore_and_mean` | §4.4: all-band-zero pixel → label 255 + per-channel mean; single-band dropout → mean substitution only (label kept); non-zero untouched | real — pure-function NoData logic |
| `test_substitute_nodata_noop_when_no_zeros` | No zeros → rgb and label returned unchanged | real |
| `test_init_raises_on_rgb_channel_name_mismatch` | RTSDataset refuses stats with permuted RGB channel names (training.md §4.5) | real — Critical C1 (2026-05-02) |
| `test_init_raises_on_extra_channel_name_mismatch` | RTSDataset refuses stats with mis-ordered EXTRA channel names | real — Critical C1 (2026-05-02) |
| `test_read_with_retry_recovers_from_transient_failure` | Transient GCS/VSI read error is retried; eventual success returned (no real backoff) | real — guards against single transient read crashing a multi-hour run (2026-06-04) |
| `test_read_with_retry_raises_after_exhausting_attempts` | Persistently corrupt tile fails all 4 attempts and raises `RuntimeError` naming the tile id | real — corrupt tiles surface loudly, not silently |
| `test_dataset_per_tile_data_root_column` | Multiscale POC: a `data_root` metadata column routes a tile's RGB/EXTRA/label paths to its own root; tiles without it fall back to the ctor `data_root`; both load end-to-end | real — multi-root plumbing (2026-07-02) |

### [test_mixing.py](test_mixing.py)

Sample-mixing augs (`data/mixing.py`, family F). Pure array ops; synthetic tiles + fake sampler.
The sampler callback is `sample_fn(positive_only, rng)` — the rng is threaded through so source-tile
selection is reproducible under the run seed (B2).

| Test | Checks | Strictness |
|---|---|---|
| `test_copy_paste_adds_positives_and_preserves_dtype` | copy-paste pastes an instance: positives appear, shape/dtype preserved | real — the rare-object lever |
| `test_copy_paste_no_source_instances_is_identity` | negative source ⇒ identity (nothing to paste) | real — edge case |
| `test_copy_paste_preserves_ignore_pixels` | pasted positives never overwrite ignore(255) | real — label-integrity guard |
| `test_copy_paste_rgb_only_path` | works with `extra=None` | real — RGB-only compat |
| `test_mosaic_output_shape_and_density` | mosaic returns tile_size, valid labels, positives present | real |
| `test_cutmix_swaps_patch` | source patch (incl. positives) enters target | real |
| `test_mixup_blends_and_unions_labels` | pixel blend + label union of both positive blocks | real |
| `test_augmenter_off_by_default_is_identity` | no `mixing` config ⇒ bit-identical passthrough (default-off guarantee) | real — protects existing runs |
| `test_augmenter_copy_paste_p1_fires` | `copy_paste.p=1` ⇒ op fires (positives added) | real — dispatch guard |

### [test_transforms.py](test_transforms.py)

| Test | Checks | Strictness |
|---|---|---|
| `test_color_aug_does_not_touch_extra` | EXTRA channels are bit-identical after color-only augmentation (training.md §9.2) | real — Critical C3 (2026-05-02) |
| `test_geometric_aug_applies_to_extra_and_mask` | HorizontalFlip applies to RGB, EXTRA, and mask jointly | real |
| `test_extra_none_path_still_works` | RGB-only call path (no `extra` kwarg) preserved through the split | real — backward-compat for baseline RGB-only |
| `test_pad_mask_ignore_default_is_background` | Default RandomScale pad border in the mask is background (0) — documents the baked-in baseline | real — Stage 3B A/B control |
| `test_pad_mask_ignore_true_labels_border_ignore` | `multi_scale.pad_mask_ignore: true` labels the pad border ignore (255), not background | real — Stage 3B pad-fix (albumentations 2.x `fill_mask`) |
| `test_auto_policy_default_none_is_handtuned` | No `auto_policy` (and explicit-null) ⇒ color stage is **exactly** the baseline op list `[RandomBrightnessContrast, HueSaturationValue, GaussNoise, CLAHE]` (structural bit-identity), EXTRA untouched | real — the locked-baseline contract |
| `test_trivialaugment_runs_preserves_shape_and_mask` | `mode=trivialaugment` → color stage is exactly `[OneOf]`; runs; shape/dtype preserved; mask + EXTRA untouched | real — family-F auto-policy contract |
| `test_randaugment_runs_with_num_ops` | `mode=randaugment, num_ops=2` → color stage is exactly `[SomeOf]`; runs; mask untouched | real — family-F auto-policy contract |
| `test_auto_policy_pool_excludes_shadow_scramblers` | op pool omits solarize/invert/posterize/equalize/channel-shuffle/grayscale (shadow-cue safety) | real — the RTS shadow-safety guard |
| `test_auto_policy_invalid_mode_raises` | unknown `auto_policy.mode` → `ValueError` | shallow |
| `test_annealed_magnitude_schedule` | `_annealed_magnitude` = start at ep≤1, end at ep≥end_epoch, monotone-decreasing between | real — anneal schedule contract |
| `test_set_epoch_noop_without_anneal` | no `anneal` block ⇒ `set_epoch` leaves the auto-policy magnitude + structure unchanged (off-by-default) | real — identity guard |
| `test_set_epoch_anneals_magnitude` | `anneal` block ⇒ `set_epoch(1)` magnitude > `set_epoch(end_epoch)`; exact start/end values; stage still runs | real — family-F annealing contract |

### [test_train_helpers.py](test_train_helpers.py)

Module-level helpers in `scripts/train.py` (CPU, no training loop). Added 2026-06-22.

| Test | Checks | Strictness |
|---|---|---|
| `test_deploy_state_dict_live_weights_when_no_ema` | `_deploy_state_dict(model, ema=None)` → live weights (the freeze-phase / permanently-frozen-probe path that would otherwise never write a deployment checkpoint) | real — guards the frozen-encoder checkpoint fix |
| `test_deploy_state_dict_uses_ema_and_restores_model` | with EMA present → captures swapped-in EMA weights and restores the live model after | real — EMA-path superset guarantee |

### [test_models.py](test_models.py)

| Test | Checks | Strictness |
|---|---|---|
| `test_build_model_rgb_only_output_shape` | `(B, 1, 512, 512)` from UNet++/EffB5 on RGB-only config | real |
| `test_build_model_with_extra_channels` | 7-channel (RGB+4 EXTRA) forward pass returns correct shape | real — flexible-EXTRA in models |
| `test_output_bias_initialized_to_class_prior` | Final-conv bias at prior=0.5 equals 0.0 | real — focal-paper init |
| `test_output_bias_for_imbalanced_prior` | prior=0.01 → bias ≈ -log(99) | real |
| `test_output_is_logits_not_probabilities` | Random-input outputs span beyond [0, 1] | real — logits contract |
| `test_invalid_bias_prior_rejected` | Prior outside (0, 1) → `ValueError` | shallow |
| `test_build_model_segformer_output_shape_and_bias` | SegFormer (mit_b5) builds, returns (B,1,H,W) logits at input res, and the class prior flows through its `.segmentation_head[0]` bias (fair arch comparison) | real — guards the new architecture branch (2026-06-06) |
| `test_build_model_smp_decoder_sweep` | §8.2 arch sweep: each smp decoder (`deeplabv3plus`/`fpn`/`pspnet`/`manet`) builds on EffB5, returns (B,1,H,W) logits, shares the `.segmentation_head[0]` bias path (parametrized) | real — guards the decoder-sweep branch (2026-06-15) |
| `test_unknown_architecture_rejected` | Unsupported arch (`bogusnet`) → clear `ValueError` (`segformer` is now supported) | shallow |
| `test_fusion_default_and_ensemble_are_plain_models` | `model.fusion` absent (=early) and `ensemble` both build a normal single-encoder model (F4 averaging is eval-side) | real — fusion default + back-compat (2026-06-18) |
| `test_fusion_stem_init_zeroes_extra_input_channels` | F1: encoder stem-conv weights zero on EXTRA channels (≥3), nonzero RGB | real — guards the F1 init |
| `test_fusion_stem_init_invariant_to_extra_at_init` | F1: at init, changing only EXTRA channels leaves the output unchanged (epoch-0 == RGB-only) | real — the F1 contract |
| `test_fusion_chan_attn_shape_gate_and_delegation` | F2: wrapper returns (B,1,H,W) logits, delegates `.encoder`/`.segmentation_head` (bias-init flows through), gate per-channel in (0,1) | real — guards F2 + freeze/bias compat |
| `test_fusion_chan_attn_param_groups_split` | F2: gate params land in the non-encoder (decoder) group so freeze schedule + backbone-LR target correctly | real — F2 × freeze.py integration |
| `test_fusion_unknown_rejected` | Unsupported `model.fusion` → clear `ValueError` | shallow |
| `test_heavy_fusion_shape_delegation_and_uses_extra` | F3/F5: (B,1,H,W) logits, delegates `.encoder`/`.segmentation_head`, has 2nd `.extra_encoder`, output depends on EXTRA channels | real — guards F3/F5 dual-encoder wiring |
| `test_heavy_fusion_rejects_rgb_only` | F3/F5 with no EXTRA channels → `ValueError` | shallow — guard |
| `test_build_model_foundation_rgb` | `arch='foundation'` (DINOv3 ViT) builds, (B,1,H,W) logits, class-prior bias flows through `.segmentation_head[0]` | real — guards the FM branch (2026-06-18) |

### [test_foundation.py](test_foundation.py)

Forward-path tests for `models/foundation.py` (FoundationSegmenter: DINOv3/ViT encoder → simple feature pyramid → FPN decoder → logits). CPU, `pretrained=False`. Added 2026-06-18 (second-wave Step 4).

| Test | Asserts | Strictness |
|---|---|---|
| `test_foundation_forward_shape` | ViT `forward_intermediates` → pyramid → decoder → `(B,1,H,W)` at input res | real — the core ViT→dense chain |
| `test_foundation_taps_four_blocks_incl_deepest` | 4 evenly-spaced block taps, deepest included, sorted | real — pyramid-diversity contract |
| `test_foundation_exposes_encoder_and_head` | `.encoder` (freeze/LLRD) + `.segmentation_head[0]` bias-init compatible | real — integration hooks |
| `test_foundation_output_is_logits` | random-input outputs span beyond [0,1] | shallow — logits contract |
| `test_foundation_extra_channels_forward_shape` | RGB+EXTRA (in_channels=4): patch-embed widened to 4, forward → `(B,1,H,W)` | real — guards the DINOv3+EXTRA adapter |
| `test_foundation_extra_channels_zero_init_is_rgb_only_at_init` | EXTRA channels zero-init ⇒ epoch-0 invariant to EXTRA (fair F1-style start) | real — fairness/init guarantee |
| `test_sam2_hierarchical_forward_shape` | SAM2/Hiera (`sam2_hiera_tiny`): native {/4,/8,/16,/32} pyramid → 1×1 proj (4) → FPN → `(B,1,H,W)` | real — guards the hierarchical foundation branch (2026-06-22) |
| `test_sam2_exposes_encoder_and_head` | `.encoder.parameters()` (LP-FT/freeze) + `.segmentation_head[0]` bias-init compatible | real — integration hooks for the no-LLRD path |
| `test_sam2_rejects_extra_channels` | SAM2/Hiera path is RGB-only (stem not exposed) → `in_channels≠3` raises `NotImplementedError` | shallow — guard |
| `test_sam2_features_only_wrapper_exposes_inner_model` | timm's `features_only` wrapper DOES expose `.model` → HieraDet with `.blocks` (16) and `.patch_embed` | real — pins the reach-through that disproves the "no LLRD / no EXTRA possible" premise `fm_sam2_rgb` was built on (2026-07-28) |
| `test_sam2_pretrained_weights_are_actually_loaded` | `pretrained=True` changes **every** encoder tensor vs random init (audited: 202/202, 33,947,328 params) | real — closes the "nothing ever verified SAM2 weights load" gap; skipped unless the weights are already in the local HF cache, so the module's no-download contract holds (2026-07-28) |
| `test_dinov3_sat_vitl_forward_shape` | Satellite DINOv3 ViT-L (`vit_large_patch16_dinov3.sat493m`) builds via the isotropic-ViT path → `(B,1,H,W)`; non-hierarchical + has `.blocks` (LP-FT/LLRD apply) | real — guards the satellite-DINOv3 branch (2026-06-22) |

### [test_losses.py](test_losses.py)

| Test | Checks | Strictness |
|---|---|---|
| `test_focal_loss_matches_hand_computed` | logit=0, γ=2, α=0.25 → FL = 0.25²·ln2 | real — reference value |
| `test_focal_loss_zero_at_perfect_prediction` | logit=30 on positive → ≈ 0 | real |
| `test_focal_loss_ignore_mask_respected` | ignore=255 pixels don't contribute to mean | real — ignore contract |
| `test_focal_loss_finite_gradient_at_extreme_logits[±30, y∈{0,1}]` | Finite gradient across logit range | real — numerical stability |
| `test_dice_loss_perfect_prediction_near_zero` | Confident correct → dice ≈ 1, loss ≈ 0 | real |
| `test_dice_loss_empty_mask_stable` | All-negative tile with eps > 0 → finite loss | real — edge case |
| `test_tversky_reduces_to_dice_at_half_half` | Tversky(0.5, 0.5, ε) == Dice(2ε) algebraic identity | real — generalization check |
| `test_tversky_beta_greater_alpha_penalizes_fps_more` | β>α loss > α>β loss on FP-heavy input | real |
| `test_compound_loss_weighted_sum` | Compound equals λ_f·focal + λ_d·dice | real |
| `test_build_loss_dispatch[focal|dice|tversky|compound]` | Dispatcher returns the right class per config | shallow |
| `test_build_loss_unknown_raises` | Unknown name → `ValueError` | shallow |

### [test_ema.py](test_ema.py)

| Test | Checks | Strictness |
|---|---|---|
| `test_ema_init_matches_model_state` | Shadow is a clone of initial params | shallow |
| `test_ema_update_converges_to_target` | With constant target, shadow converges | real — update math |
| `test_ema_swap_in_restores_live_weights` | Context manager puts EMA in, then puts live back | real — swap contract |
| `test_ema_swap_in_restores_on_exception` | Live restored even if caller raises | real — error path |
| `test_ema_state_dict_roundtrip` | save → fresh instance → load reproduces shadow | real — resumption |

### [test_scheduler.py](test_scheduler.py)

| Test | Checks | Strictness |
|---|---|---|
| `test_phase1_holds_frozen_lr_on_both_groups` | Phase 1 LR = frozen_lr for all groups | real |
| `test_phase2_decoder_linear_warmup` | Decoder LR linearly ramps over warmup_epochs | real |
| `test_phase2_backbone_linear_warmup_shorter` | Backbone independent short warmup, then plateau until decoder joins | real — plan risk #17 |
| `test_cosine_anneal_reaches_min_lr_at_max_epoch` | LR at max_epochs = min_lr | real |
| `test_cosine_lr_between_peak_and_min_during_decay` | Interior cosine LR strictly in (min_lr, base_lr), monotone decreasing | real |
| `test_cosine_exact_halfway_at_t_over_tmax_0p5` | Mid-cosine LR brackets (base_lr + min_lr)/2 | real |
| `test_phase1_epoch_zero_handled_safely` | epoch=0 treated as Phase 1, no crash | shallow |
| `test_lr_range_test_endpoints_and_log_midpoint` | lr_range_test: step 0 → lr_min, last step → lr_max, midpoint → geometric mean | real — Phase 0 §3.2 implementation |
| `test_phase2_backbone_lr_scale_applied` | LLRD: a backbone group's per-epoch LR is multiplied by its `lr_scale`; groups without it (decoder/legacy) unaffected | real — §8.2a LLRD × scheduler (2026-06-18) |
| `test_lr_range_test_applies_same_lr_to_all_groups` | All param groups receive the same LR under range-test mode | real |
| `test_lr_range_test_rejects_invalid_bounds` | lr_min ≥ lr_max → `ValueError` | shallow — guard |
| `test_unknown_scheduler_raises` | Unknown `scheduler:` value → `ValueError` | shallow — dispatch guard |
| `test_decoder_phase2_start_epoch_defaults_to_freeze_epochs` | Omitting `decoder_phase2_start_epoch` reproduces the pre-existing flat-frozen behavior exactly | real — backward-compat guard |
| `test_decoder_anneals_early_while_backbone_stays_permanently_frozen` | With `freeze_backbone_epochs≥max_epochs` (permanent freeze, e.g. a 7B ViT), setting `decoder_phase2_start_epoch` lets the decoder warmup/anneal on its own early timeline while the backbone group stays pinned at frozen_lr | real — fixes the fm_dinov3sat_7b_frozen flat-LR collapse (2026-07-10) |

### [test_early_stopping.py](test_early_stopping.py)

| Test | Checks | Strictness |
|---|---|---|
| `test_monotone_increase_always_improving` | Strict monotone gain → no-improve counter stays 0 | real |
| `test_plateau_triggers_stop_after_patience` | Flat smoothed metric past patience → stopped=True | real |
| `test_start_epoch_gates_stopping_but_not_best_tracking` | Stop suppressed pre-start_epoch; best still tracked | real — plan risk #5 |
| `test_min_delta_ignores_noise` | Gains below min_delta don't reset counter | real |
| `test_missing_metric_key_raises` | Metric name absent from dict → `KeyError` | real |
| `test_state_dict_restores_observation_state` | save/load reproduces history + best + counters | real |
| `test_load_state_dict_keeps_config_hyperparameters` | Resume takes patience/min_delta/start_epoch from **config**, not the checkpoint | real — regression, M3.0 gate resume silently kept a stale start_epoch=101 |
| `test_lowered_start_epoch_takes_effect_after_resume` | End-to-end: a resumed run stops on the new, lower start_epoch | real — regression |

### [test_checkpoint.py](test_checkpoint.py)

| Test | Checks | Strictness |
|---|---|---|
| `test_save_deployment_contains_contracted_fields` | best_deployment.pth has model_state_dict, channel_names, git_sha, trained_with, etc. (no separate stats hash; channel-name binding is the integrity guarantee per training.md §4.5) | real — training.md §4.3 |
| `test_save_resume_contains_full_state` | resume_latest-*.pth carries live+ema+optimizer+scheduler+scaler+epoch+es+rng | real |
| `test_save_resume_omits_encoder_when_frozen` | `encoder.*` keys dropped from `live_state_dict` when the whole encoder is frozen (untouched pretrained weights — avoids re-serializing a multi-billion-param encoder every rotation) | real — 2026-07-10 disk-exhaustion fix |
| `test_save_resume_keeps_encoder_when_trainable` | Once unfrozen (diverged from pretrained), `encoder.*` keys are saved in full | real — regression guard |
| `test_resume_rotation_keeps_last_n` | Beyond keep_last_n=2, only newest 2 snapshots survive | real |
| `test_update_best_tracks_smoothed_monotone` | update_best returns True only on strict improvement | real |

### [test_metrics.py](test_metrics.py)

| Test | Checks | Strictness |
|---|---|---|
| `test_filter_small_blobs_drops_undersized` | min_size=4 drops 1-px speckle | real — plan risk for object FPs |
| `test_filter_small_blobs_passthrough_when_min_leq_one` | min_size=1 preserves input | shallow |
| `test_match_objects_empty_both` | (0, 0) preds vs GT → (0, 0, 0) | real — edge case |
| `test_match_objects_empty_pred_positive_tile` | Empty pred, 2 GT → FN=2 | real — plan §6.2 edge case |
| `test_match_objects_empty_gt_negative_tile` | 3 preds, empty GT → FP=3 | real |
| `test_match_objects_greedy_confidence_sort` | Higher-conf prediction wins the GT | real |
| `test_detail_tp_fp_fn_parity_with_match_objects` | `_object_match_detail` (report-only scorecard) tp/fp/fn bit-identical to `_match_objects` (frozen gate path) | real — drift guard |
| `test_detail_clean_one_to_one_no_split_no_merge` | Clean 1↦1 → n_splits=0, n_merges=0, matched IoU=1.0 | real |
| `test_detail_split_one_gt_two_preds` | One GT, two pred blobs → n_splits=1 (over-segmentation) | real |
| `test_detail_merge_two_gt_one_pred` | Two GT, one pred blob → n_merges=1 (under-segmentation) | real |
| `test_accumulator_perfect_prediction_pixel_iou_one` | Exact match → all metrics 1.0 | real |
| `test_accumulator_ignore_index_masks_pixels` | ignore pixels contribute nothing to TP/FP/FN | real — ignore contract |
| `test_accumulator_speckle_fp_filtered` | 1-px FP below min_blob_size doesn't count | real |
| `test_accumulator_pr_auc_ranges_between_zero_and_one` | PR-AUC in [0, 1]; geomean equals single-ratio value | real |
| `test_accumulator_no_positive_tiles_produces_zero_pr_auc` | No-positive val → PR-AUC=0.0 gracefully | real — edge case |
| `test_bootstrap_off_by_default` | No `bootstrap_ratios` → no boot keys emitted (default frozen) | real — Stage 0.2 guard |
| `test_bootstrap_emits_mean_and_ci_within_range` | Enabled → per-ratio mean/lo/hi in [0,1], lo ≤ mean ≤ hi | real — Stage 0.2 bootstrap readout |
| `test_bootstrap_does_not_change_gate_metric` | Enabling bootstrap leaves the gate geomean bit-identical (separate RNG) | real — eval-freeze guarantee |

### [test_object_scorecard.py](test_object_scorecard.py)

Object-level scorecard + applicability probes (Phase 0 of the v3 object-improvement plan). All report-only / synthetic; modules import `training.metrics` → torch (test dep). `make_invisible_contact_sheet` imports matplotlib lazily (in `render`), so `find_invisible_objects` is testable without it.

| Test | Checks | Strictness |
|---|---|---|
| `test_detail_counts_match_object_counts_and_flag_split` | `object_detail_counts` obj tp/fp/fn == `object_counts`; 1-GT/2-pred tile → n_splits≥1 | real — parity + split |
| `test_detail_counts_merge` | One pred spanning two GTs → n_merges≥1 | real — merge |
| `test_bootstrap_point_and_ci_ordering` | Tile-cluster bootstrap: point P/R match counts; lo ≤ point ≤ hi in [0,1] | real |
| `test_bootstrap_empty_region_is_none` | Empty region → None point/CI (not spurious 0) | real — edge case |
| `test_bootstrap_deterministic` | Same seed → identical CIs | real — reproducibility |
| `test_geometry_summary_basic` | Matched-pair IoU median/quantiles | real |
| `test_geometry_summary_empty_none` | No matches → None | shallow |
| `test_build_scorecard_selfcheck_and_signals` | End-to-end: self-check (detail==score_by_region), recall=3/5, precision=3/4, splits+merges flagged, invisible counted, low-sample + per-region invisible_floor | real — instrument integration |
| `test_sampler_caps_dense_regions_keeps_sparse` | Region-stratified sample caps dense regions, keeps sparse, drops none, deterministic + sorted | real |
| `test_sampler_cap_above_sizes_keeps_all` | cap > region sizes → all candidates kept | shallow |
| `test_change_probe_bright_blank_and_excludes_detected` | D2: invisible object above ambient change → bright, flat → blank; detected objects excluded; change_blank_fraction correct | real — change-arm go/no-go |
| `test_change_probe_no_invisible_objects` | No invisible objects → n=0, blank-fraction None | real — edge case |
| `test_seed_noise_stats` | Cross-seed mean/std/spread of aggregate obj metrics | real |
| `test_seed_noise_handles_none_metric` | None metric values dropped before stats | shallow |
| `test_find_invisible_objects_selects_only_below_threshold` | Contact-sheet selection: only max_prob<thr GT objects, with correct area + bbox | real — D1 audit selection |

### [test_score_product_rule.py](test_score_product_rule.py)

Scoring of the **shipped adaptive product rule** (`scripts/score_product_rule.py`) on a frozen prediction cache — the rule the delivered South map actually uses (0.30 contour → per-polygon `max_prob` → `conf_class`/`rts_class`), as opposed to the fixed-min-size anchors of ledger J/K. Synthetic 32×32 tiles, report-only, no GPU/GCS; imports `training.metrics` → torch (test dep). The real-cache parity gate against ledger J/K is a Tier-2 check (Coverage gaps #8).

| Test | Checks | Strictness |
|---|---|---|
| `test_cut_points_match_the_product_arithmetic` | `vector_cut_u8(0.30)==75` (round, as `_polygonize_block`); `tier_cut_u8(0.65)==163` (ceil, since `conf_class` tests the *decoded* `u8/250`); 162/250 < 0.65 ≤ 163/250 | real — the 1/250 grid arithmetic |
| `test_tier_boundary_is_on_the_quantised_grid[4 cases]` | conf_class decided by the **quantised** max, not the raw float: 0.6499→u8 162→medium (excluded), 0.652→u8 163→high, 0.99→high, 0.50→medium | real — the core subtlety; guards the documented t65-vs-high_confidence mismatch |
| `test_floor_drops_one_pixel_blobs_and_keeps_two` | `vectorize_region`'s `max(2, …)` technical floor: 1-px blob dropped, 2-px kept | real |
| `test_floor_is_applied_before_the_tier_test` | Ordering: a lone 0.99 pixel must NOT become a high_confidence object (floor in `_polygonize_block` precedes banding in `export_south_products`) | real — ordering guard |
| `test_high_tier_is_a_subset_and_geometry_row_preserves_identity` | Medium-only blob in candidates but not high; `geom065` keeps the same object count with a smaller outline (36 px skirt → 4 px core) | real — row-relationship invariant |
| `test_edge_touching_counts_border_blobs` | `n_pred_edge` counts only border-touching blobs (measures the un-replicable seam-dissolve population) | real |
| `test_ignore_regions_are_excluded_from_predictions` | 255-ignore suppresses predictions, matching the J/K `valid` convention | real |
| `test_anchor_tile_counts_match_object_counts` | Anchor path obj tp/fp/fn bit-identical to `object_counts`; pixel counts intentionally post-filter (≤ pre-filter) and coincide at `min_blob=1` | real — parity with the ledger machinery |
| `test_aggregate_row_sums_counts_and_flags_low_sample` | Count roll-up, P/R, `n_pred_objects`, geometry; None recall for 0-GT regions; `low_sample` boundary at exactly 5 GT | real |
| `test_load_product_constants_reads_the_shipped_rule` | `ast` reader returns `TIER_BOUNDS==(0.45,0.65)` / `CANDIDATE_MAX_AREA_M2==500.0` from `export_south_products.py` without importing it (geopandas absent from the image) | real — SSoT guard |
| `test_load_product_constants_raises_on_missing_name` | Missing constant → `KeyError`, never a silent local fallback | real — SSoT guard |

### [test_estimate_rts_area.py](test_estimate_rts_area.py)

The three-number RTS area estimate (`scripts/estimate_rts_area.py`, spec `post-inference/rts_area_estimate.md`). Synthetic boxes and a four-row census, no GCS.

| Test | Checks | Strictness |
|---|---|---|
| `test_band_precision_area_weighted_and_filled_from_above` | Precision is rts area / (rts + false) area per max_prob band; an empty band takes the nearest decided band above it | real |
| `test_map_area_three_numbers` | Conservative = confirmed core; central counts unsure as not a slump, inclusive weights it by band precision; both weight unreviewed and divide by recall; ordering conservative < central < inclusive | real — the arithmetic of the three numbers |
| `test_dissolve_overlaps_counted_once` | Overlapping ARTS records merge into one footprint, counted once | real — ARTS de-duplication |
| `test_outside_domain_keeps_only_the_outer_pieces` | Only the parts of footprints outside the domain are kept; a footprint crossing the edge is clipped | real |
| `test_area_not_covered_with_overlapping_covers` | Ground under two overlapping cover shapes is subtracted once | real — de-duplication primitive |
| `test_arts_never_counts_ground_twice` | One synthetic scene with every overlap path (ARTS×ARTS, ARTS×confirmed, ARTS×our polygon beyond the edge, box×outline, box×ours): each estimate's ARTS addition counts no ground twice | real — the ARTS / map de-duplication |

### [test_gt_mmu_scoring.py](test_gt_mmu_scoring.py)

Minimum Mapping Unit (sub-MMU positive → ignore) *metric/loss semantics* — validates the data-v1.1 fix composing through the existing 255-ignore machinery (the primitive itself is covered by `test_label_cleaning.py`). Synthetic, CPU-only; imports `training.metrics` → torch + `losses` (test deps).

| Test | Checks | Strictness |
|---|---|---|
| `test_apply_min_mapping_unit_off_is_identity` | `mmu_px≤1` returns the input object unchanged (reproducibility-preserving default) | real — guards the off-default |
| `test_sub_mmu_gt_plus_correct_pred_zero_fp_zero_fn` | sub-MMU GT + correct pred: without floor → 1 FN; with floor → (0,0,0) — the core ignore assertion | real — core semantics |
| `test_real_object_survives_mmu` | ≥3000px GT + matching pred → 1 TP unchanged at mmu=600 (no over-exclusion) | real |
| `test_straddle_pred_still_fp_on_background` | Pred straddling a sub-MMU sliver + genuine background → exactly 1 FP (background FP not masked away) | real — FP-carve-out edge case |
| `test_scorecard_self_check_holds_with_mmu` | Clean labels once → `build_scorecard` parity self-check stays True (all 3 paths see identical labels) | real — parity regression guard |
| `test_pixel_metrics_and_loss_ignore_sub_mmu` | Real-object pixel counts unmoved; sliver's 4px leave the FN count; focal loss invariant to logits under the 255 sliver | real — pixel + loss ignore |

### [test_freeze.py](test_freeze.py)

| Test | Checks | Strictness |
|---|---|---|
| `test_freeze_backbone_disables_grad_on_encoder_only` | Encoder params requires_grad=False; decoder untouched | real |
| `test_unfreeze_backbone_restores_grad` | After unfreeze, all encoder params trainable again | real |
| `test_build_param_groups_partitions_by_id` | Every model param appears in exactly one named group | real |
| `test_build_param_groups_lrs_set` | Decoder/backbone LRs + weight_decay set as requested | shallow |
| `test_optimizer_respects_frozen_encoder` | After freeze + step, encoder weights unchanged | real — integration check |
| `test_build_llrd_param_groups_decay_and_coverage` | LLRD (§8.2a): per-layer `lr_scale` increases stem→top (top=1.0), decoder group=1.0, every model param covered exactly once | real — guards LLRD grouping (2026-06-18) |
| `test_build_llrd_rejects_bad_decay` | `llrd_decay` outside (0,1] → `ValueError` | shallow |

### [test_mlflow_utils.py](test_mlflow_utils.py)

| Test | Checks | Strictness |
|---|---|---|
| `test_flatten_params_nested_dict` | Dotted-key flatten handles dict + list + scalar | real |
| `test_flatten_params_truncates_long_values` | Values > 500 chars truncated (MLflow limit) | real |
| `test_config_sha_deterministic_and_order_independent` | Same config (any key order) → same SHA | real |
| `test_config_sha_changes_on_value_difference` | Value delta produces different SHA | real |

### [test_visualizations.py](test_visualizations.py)

| Test | Checks | Strictness |
|---|---|---|
| `test_prediction_preview_grid_writes_png` | Grid writes a non-empty PNG | shallow |
| `test_pr_curves_at_ratios_handles_zero_positives` | Ratio with all-negative labels doesn't crash | real — edge case |
| `test_probability_histogram_log_scale_safe` | All-zero input doesn't break log-scale y | real |
| `test_confusion_matrix_pixel_subsampled` | Scaled counts + writes PNG | shallow |
| `test_pick_preview_tiles_pass1_partitions_positives_and_negatives` | 3 pos + 3 neg disjoint, from correct TrainClass | real — preview contract |

### [test_package_model.py](test_package_model.py)

| Test | Checks | Strictness |
|---|---|---|
| `test_null_threshold_rejected` | deployment config with threshold=null → `ValueError` | real — plan Step 8 guard |
| `test_null_temperature_rejected` | temperature=null → `ValueError` | real |
| `test_both_null_rejected_together` | Both null → error mentions threshold first | shallow |
| `test_both_set_accepted` | Properly calibrated config passes guard | shallow |
| `test_package_from_rundir_writes_all_files` | no-MLflow run-dir packaging writes all 6 files; run_metadata carries source/seed/git_sha/channel_names/epoch from the checkpoint+config | real — Phase 2 deploy-package path (the 3 ensemble seeds were built this way) |
| `test_package_from_rundir_rejects_uncalibrated` | null threshold/temperature → `ValueError` (guard also on the run-dir path) | real |
| `test_package_from_rundir_missing_input_raises` | absent checkpoint/config/norm-stats → `FileNotFoundError` | shallow |

> **Coverage note:** the run-dir packaging path (`package_model_from_rundir`,
> used to build the 3 deployment packages from `/mnt/outputs/v1.0/runs/<run>/`)
> is now unit-tested end-to-end above. The **MLflow**-run path
> (`package_model`, run resolution + artifact download) is still exercised only
> via `_assert_calibration_complete`; it relies on real MLflow runs at deploy
> time. The deploy seeds did not use it (they are run-dir packaged).

### [test_calibrate.py](test_calibrate.py)

Covers the GPU-free math in `scripts/calibrate.py` (Phase D calibration). The
forward-pass / checkpoint-load paths need GPU + real checkpoints and are
exercised by the live calibration run, not here.

| Test | Checks | Strictness |
|---|---|---|
| `test_logit_sigmoid_roundtrip` | `_sigmoid(_logit(p)) ≈ p` | shallow |
| `test_fit_temperature_recovers_known_scaling` | logits inflated ×2 → fitted T ∈ (1.6, 2.4) | real |
| `test_fit_temperature_bounds` | T stays within the [0.25, 5] search bounds | shallow |
| `test_pr_auc_geomean_separable_is_high` | separable signal → geomean > 0.8; higher ratio ≤ lower | real |
| `test_pr_auc_geomean_empty_returns_zero` | no positive tiles → 0.0 | shallow |
| `test_precision_at_threshold_monotone` | raising the threshold does not lower precision (separable) | real |
| `test_select_threshold_meets_target_when_separable` | finds a threshold with precision ≥ 0.8, `target_met=True` | real |
| `test_select_threshold_falls_back_to_f1_when_unreachable` | unreachable target → max-F1 fallback, `target_met=False` | real |

> **Coverage gap (acknowledged 2026-06-25):** the forward-pass collection
> (`collect_probs`, `load_checkpoint`), TTA selection, and single-vs-ensemble
> orchestration in `main()` are validated only by the live Val-Realistic run
> (`/mnt/outputs/v1.0/calibration/effb5_trivialaug/`), whose fresh PR-AUC
> reproduced each run's training `best_smoothed` (parity check). Not unit-tested.

### [test_inference_pipeline.py](test_inference_pipeline.py)

Inference pipeline (`inference/` + grid/merge entry scripts), GPU-free. Fixtures: synthetic 512px RGBA quads written on the **real zoom-15 mosaic grid** (production grid constants, small rasters), so quad-bounds math is exercised against an observed Planet quad coordinate; plus synthetic 4-band S2 composite COGs (B4,B3,B2,B8 export order) for the EXTRA=NDVI windowed reader.

| Test | Checks | Strictness |
|---|---|---|
| `test_quad_bounds_match_observed_planet_quad` | grid math reproduces real quad 0-1515's GCS bounds | real — grid anchor |
| `test_grid_constants_consistent` | GRID_N × QUAD_SIZE_M = world extent; resolution derivation | shallow |
| `test_load_quad_index_validates_columns` | missing index columns → ValueError | shallow |
| `test_read_tile_interior` | full-quad window read, no NoData | real |
| `test_read_tile_straddles_quads` | tile spanning 2 quads mosaics correctly; alpha=0 → NoData | real — §4.1 quad-straddling |
| `test_read_tile_outside_coverage_is_all_nodata` | no indexed quad → all-NoData | real — §5.3 |
| `test_is_missing_object_distinguishes_gap_from_transient` | "does not exist"/"no such file" → gap (skip); "HTTP 503" → transient (retry) | real — the missing-quad classifier |
| `test_read_tile_missing_quad_degrades_to_nodata` | quad in the index but absent from the bucket → NoData footprint, no crash (the gap that stalled South) | real — §5.3 robustness |
| `test_read_ndvi_missing_cell_degrades_to_nan` | absent S2 cell → NDVI stays NaN, no crash | real — §5.3 robustness |
| `test_dataset_normalizes_and_mean_substitutes` | NoData pixels mean-substituted pre-z-score (normalize to 0); valid pixels z-scored | real — §5.3/§4.4 parity |
| `test_dataset_flags_all_nodata` | all-NoData tile flagged for skip+manifest | real |
| `test_dataset_rejects_missing_columns` | tile-list schema guard | shallow |
| `test_load_s2_index_validates_columns` | missing S2-index columns → ValueError | shallow |
| `test_read_ndvi_tile_value_and_coregistration` | NDVI=(B8−B4)/(B8+B4) from a composite cell, resampled to the tile grid; no-coverage (zeroed) → NaN | real — §5 NDVI reader / Rule 3 |
| `test_read_ndvi_tile_outside_coverage_is_nan` | tile with no intersecting S2 cell → all-NaN | real — §5 |
| `test_dataset_with_ndvi_extra_stacks_and_neutralizes` | RGB+NDVI → 4-ch image; NDVI z-scored via shared `apply_norm`; no-coverage NaN → 0 | real — §5 / Rule 3 EXTRA parity |
| `test_dataset_extra_requires_s2_index` | EXTRA declared but no s2_index → ValueError | shallow |
| `test_dataset_rejects_non_ndvi_extra` | EXTRA other than ndvi → NotImplementedError | shallow |
| `test_tile_grid_counts_and_determinism` | deterministic ids, unique, every tile intersects a quad, tile = 512 px | real — §4.4 |
| `test_tile_grid_aoi_filter` | AOI subset preserves global grid alignment | real |
| `test_tta_inverse_correctness` | flip/rot-equivariant model ⇒ TTA mean == identity pass (exposes wrong inverse) | real — §7.2 |
| `test_temperature_applied_to_logits_before_sigmoid` | sigmoid(logit/T), not T on probabilities | real — §7.3 |
| `test_tta_pass_counts` | none/minimal/standard/full = 1/2/4/8 passes | shallow |
| `test_predict_probs_rejects_unknown_tta` | bad tta config → ValueError | shallow |
| `test_ensemble_single_member_equals_predict_probs` | 1-member ensemble at T reduces to `predict_probs(·, T)` (fused-prob temperature inversion is exact) | real — Phase-D ensemble recipe |
| `test_ensemble_mean_prob_then_temperature_math` | 2 const-logit models → mean of per-model sigmoids, then T on the fused logit (matches deployment.yaml recipe) | real |
| `test_ensemble_identical_members_equal_single` | N identical members == single model | shallow |
| `test_ensemble_empty_raises` | empty model list → ValueError | shallow |
| `test_gcs_package_path_is_staged` | gs:// package dir routes through `_stage_gcs_package`, not the local config loader | real — regression: fleet workers crashed on gs:// packages (2026-07-05 audit) |
| `test_runtime_package_mismatch_aborts` | runtime vs package precision/tta mismatch aborts; null defers | real — §14 calibration-mismatch guard |
| `test_probability_tile_roundtrip` | float32, NoData −1.0, EPSG:3857 roundtrip | real — §9.1 |
| `test_scaled_uint8_roundtrip_precision_and_nodata` | scaled_uint8 (prob×250/NoData 255): on-disk uint8+255, decode within 0.004, NoData preserved | real — §9.1 scaled_uint8 encoding |
| `test_read_probability_tile_reads_float32` | `read_probability_tile` auto-detects float32 encoding (returns as-is) | real — §9.1 decode dispatch |
| `test_merge_decodes_scaled_uint8_tiles` | `merge_tiles` decodes scaled_uint8 COGs → same mean 0.5 + NoData strip as float32 | real — §4.3 merge dtype-agnostic |
| `test_binary_mask_roundtrip` | uint8, NoData 255 roundtrip | real — §9.2 |
| `test_manifest_resume_skips_completed` | restart resumes from inference_log.json; skip reasons + counts kept | real — §8.3 |
| `test_gaussian_weights_peak_center_symmetric` | σ=128 weight grid peaks center, symmetric | shallow |
| `test_merge_weighted_average_and_nodata` | equal-weight overlap → exact mean; NoData strip falls back to valid tile | real — §4.3 |
| `test_merge_ignores_missing_tiles` | absent (skipped) tile rasters don't break the merge | real |
| `test_read_tile_scale05_expands_fov` | scale=0.5 decimated read: 2× ground bbox → same px dims, values survive bilinear | real — §6.2 scale path |
| `test_read_tile_scale05_nodata_stays_crisp` | alpha resampled nearest: NoData boundary exact under decimation | real |
| `test_bbox_index_matches_boolean_mask` | `_BBoxIndex` STRtree hits == boolean-mask rows (interior/straddle/outside) | real — §11.3 spatial hit-test parity |
| `test_read_tile_hits_path_identical_to_mask` | spatial-index `hits=` path byte-identical to full-scan mask path | real — §11.3 cache must not change pixels |
| `test_open_dataset_cache_reuses_handle` | two reads of one quad → `rasterio.open` called once (per-worker LRU) | real — §11.3 quad-cache |
| `test_spatial_sort_permutes_without_dropping_tiles` | `_spatial_sort` keeps the tile set, groups same-quad tiles contiguously | real — §11.3 cache-locality ordering |
| `test_crop_center_upsample_recovers_uniform_center` | `_crop_center_upsample` crops the centre `frac` + bilinear-resizes (§6.3 scale-s→1× map) | real — multiscale geometry |
| `test_fuse_two_scales_averages_where_both_valid` | §7.3 arithmetic mean where both scales valid (0.8,0.4→0.6) | real — §7.3 fusion |
| `test_fuse_falls_back_to_1x_where_05_invalid` | 0.5× invalid → 1×-only (§6.3 graceful degradation) | real — §6.3 |
| `test_fuse_partial_05_coverage_mixes_per_pixel` | per-pixel mix: covered→mean, uncovered→1× | real — §7.3 per-pixel |
| `test_fuse_all_invalid_is_nan` | all scales NoData → NaN (runner masks to −1.0) | real — §7.3/§5.3 |
| `test_multiscale_dataset_yields_per_scale_images` | `scales=[1.0,0.5]` item carries per-scale image+valid; 0.5× reads the 2×-expanded bbox | real — §6.3 context read |
| `test_run_inference_multiscale_writes_fused_cog` | end-to-end `run_inference` multiscale dispatch → fused COG (const model 0.5 at both scales → fused 0.5) | real — §6.3/§7.3 integration |

> Not covered (deliberate): `scripts/inference.py` main loop is exercised by the
> Tier-2 real-data smoke (see inference.md §13 pre-inference checklist), not unit
> tests — it is thin glue over the tested modules.

### [test_vectorize_predictions.py](test_vectorize_predictions.py)

`scripts/vectorize_predictions.py` — mask→polygon vectorization with the
deployment `min_blob_size_px` object filter + windowed prob pixel-stats.
GPU-free; synthetic mask/prob rasters.

| Test | Checks | Strictness |
|---|---|---|
| `test_min_blob_filter_drops_small_and_keeps_large` | min_blob=2000 keeps the 3600px blob, drops the 144px one; compact rts_id; windowed `mean_prob`==0.8; CRS 3857 | real — object filter + rasterio-1.4 window-rounding regression |
| `test_no_filter_keeps_both_blobs` | min_blob=0 vectorizes both blobs | real — filter off path |

### [test_vectorize_region.py](test_vectorize_region.py)

`scripts/vectorize_region.py` — parallel block-mask polygonize + cross-seam
dissolve (post-inference.md §9.3 at region scale; mandatory for South where the
merged mask exceeds RAM). Validated bit-for-bit against the monolithic
`vectorize_predictions` on Banks (3010 polys / 69.42 km², both). GPU-free; two
synthetic adjacent block masks sharing a seam.

| Test | Checks | Strictness |
|---|---|---|
| `test_seam_split_slump_reassembles_and_survives_min_blob` | a slump split into two 200px halves (each < min_blob 300) reassembles to one 400px polygon and is KEPT — proves min_blob is applied AFTER the dissolve, no double-count | real — the core seam-stitch invariant |
| `test_scaled_uint8_prob_raster_decodes_mean_prob` | with a scaled_uint8 prob COG, `mean_prob` decodes to 0.8 (not raw 200) | real — regression of `de981b2` |
| `test_min_blob_zero_keeps_all_including_tiny` | min_blob=0 → interior + tiny + reassembled seam slump all kept | real — filter-off path |
| `test_threshold_mode_matches_mask_mode` | `threshold=0.65` on `probability_*.tif` shards reproduces the mask-mode result, incl. window seams (`window_px=50` splits the seam slump) | real — threshold-mode ≡ mask-mode equivalence |
| `test_threshold_mode_scaled_u8_nodata_not_above_threshold` | scaled_uint8 NoData 255 (> any scaled thr) excluded — no polygons over the NoData sea | real — the NoData-vs-threshold trap |
| `test_threshold_mode_lower_threshold_recovers_lower_prob_blob` | prob-0.5 blob invisible at thr 0.65, present at 0.30 with decoded `max_prob` | real — the permissive-product path |
| `test_multi_threshold_area_attributes` | `area_m2_t45/t65/t80` = geodesic area × fraction of in-polygon pixels ≥ t (half-0.9/half-0.5 blob) | real — boundary-uncertainty attributes |
| `test_min_area_m2_is_latitude_invariant` | identical-px blobs at lat 0 vs 60°N: geodesic 5,000 m² MMU keeps only the low-lat one (px filter can't separate); px prefilter didn't pre-drop either | real — the geodesic-MMU contract |
| `test_parallel_record_matches_serial` | workers=1 ≡ workers=4 on all `_record` attributes | real — parallel-stats regression guard |
| `test_arithmetic_tile_join_matches_scan` | stride-grid arithmetic `tile_ids` ≡ bbox scan on a holey t{col}_{row} grid, incl. sub-stride bounds | real — replaces the 41.5M-row scan |

### [test_aggregate_probability.py](test_aggregate_probability.py)

`scripts/aggregate_probability.py` — one-pass streaming aggregation of the
probability shards into threshold-free density grids (D2 products): per-cell
expected RTS area Σ decoded P × geodesic pixel area (cos²lat Mercator
correction) on a metric 3857 grid and a 0.5° WGS84 grid. GPU-free; tiny
synthetic scaled_uint8 shards with analytic ground truth.

| Test | Checks | Strictness |
|---|---|---|
| `test_expected_area_near_equator_matches_analytic` | Σ expected ≈ 0.5·100·res² for a P=0.5 blob at lat≈0; NoData sea contributes 0 | real — the core expectation math |
| `test_expected_area_at_60N_applies_cos2_correction` | same blob at 60°N shrinks by cos²(60°)=0.25 | real — geodesic correction |
| `test_blobs_land_in_their_own_cells` | blobs 2 cells apart occupy exactly 2 cells at the right offsets | real — metric binning |
| `test_half_degree_grid_bins_by_lonlat` | blob at (0.3°E, 0.1°N) lands in the containing 0.5° cell, analytic total | real — WGS84 binning |
| `test_multi_shard_sums_are_additive` | 2 shards sum; 3857 and 0.5° grids agree on the canvas total | real — the plan's independent-total check |
| `test_write_grids_products_and_per_class_join` | cell GPKGs (valid cells only) + GeoTIFFs written; `n_<class>`/`rts_m2_<class>` joined into the centroid's cell | real — product writer |

### [test_downsample_max.py](test_downsample_max.py)

`scripts/downsample_max.py` — exact block-max downsample for the browse
likelihood surface (replaces `gdalwarp -r max`, which bled NoData-edge values
251–254 > the 250 ceiling onto coverage seams). GPU-free; synthetic rasters.

| Test | Checks | Strictness |
|---|---|---|
| `test_block_max_and_nodata_semantics` | per-block max of valid pixels; all-NoData block stays 255; mixed block ignores 255; valid output ≤ 250 | real — the artifact regression |
| `test_non_divisible_edges_are_padded` | 50×30 @ factor 20 → 3×2; partial blocks don't fabricate values; transform scales by factor | real — edge handling |

### [test_retile_wmts_z10.py](test_retile_wmts_z10.py)

`scripts/retile_wmts_z10.py` — re-cuts the probability canvas into COGs that
each correspond to precisely one WMTS WebMercatorQuad z10 tile (the ADC
handover requirement). Grid math only — no rasters, GPU-free. (The raster
path is verified operationally: sampled output tiles are pixel-compared
against the source mosaic on every production run.)

| Test | Checks | Strictness |
|---|---|---|
| `test_grid_constants_are_consistent` | tile size = 8192 px × z15 res; 1024 tiles span the world exactly | real — grid arithmetic |
| `test_corner_tiles_span_the_world` | tiles (0,0) and (1023,1023) hit the matrix corners (z10 is 1024×1024) | real — caught the 2048-row bug |
| `test_adjacent_tiles_share_edges_exactly` | neighbouring tiles share edge coords bit-exactly (index-based edges) | real — caught float-drift edges |
| `test_candidate_tiles_cover_a_bbox_and_only_it` | bbox inside one tile → that tile; 2×2 straddle → exactly 4 | real — shard→candidate mapping |
| `test_candidate_tiles_clamped_to_matrix_extent` | whole-world bbox clamps to 1024×1024 indices | real — bounds guard |

### [test_export_south_products.py](test_export_south_products.py)

`scripts/export_south_products.py` — packages the raw thr-0.30 candidates into
the four D1 access forms (flagship tiered GPKG / high_confidence / centroids /
csv+parquet attribute table) with the QC-calibrated `rts_class` and the
`nodata_frac` soft-triage attribute. GPU-free; synthetic GPKG + tiny raster.

| Test | Checks | Strictness |
|---|---|---|
| `test_conf_class_boundaries_are_inclusive` | max_prob 0.45→medium, 0.65→high (inclusive bounds), below→low | real — tier SSoT |
| `test_rts_class_qc_calibrated_rule` | high_confidence = all high; candidate = medium <500 m² (inclusive/exclusive edge); marginal = rest | real — the locked 2026-07 QC rule |
| `test_export_products_writes_four_access_forms` | 4 files incl. `south_rts_high_confidence.gpkg` (no stale `south_rts_high`); rts_class column; representative points INSIDE a C-shaped polygon; csv/parquet without geometry | real — packaging correctness |
| `test_nodata_frac_from_probability_raster` | fraction of 255s in the (padded) bbox: clean → 0.0, half-NoData straddle → 0.5 | real — the soft-filter math |
| `test_export_products_plumbs_nodata_frac` | `prob_raster=` plumbs `nodata_frac` into flagship gpkg + csv | plumbing |

### [test_score_qc_ratings.py](test_score_qc_ratings.py)

`scripts/score_qc_ratings.py` — rated QC verdicts → precision per (tier ×
size band) with Wilson CIs → the adaptive-MMU acceptance grid. GPU-free.

| Test | Checks | Strictness |
|---|---|---|
| `test_precision_grid_counts_and_wilson` | counts, unsure excluded+reported, Wilson bounds bracket p, accept at floor | real — the calibration math |
| `test_empty_cells_are_reported_not_dropped` | full tier×band grid; unmeasured cells n=0/NaN and never accepted | real — the no-silent-acceptance guard |
| `test_export_false_polygons_hard_negative_seed` | rated-false polygons (only) export with geometry + verdict + tier/size in 3857 — the v3 hard-negative seed | real — join + filter correctness |

### [test_build_qc_rating_page.py](test_build_qc_rating_page.py)

`scripts/build_qc_rating_page.py` — offline single-file HTML rater (embedded
JPEG crops, localStorage autosave, CSV download) replacing the GEE rater whose
per-polygon tile loads were the rating bottleneck. GPU-free.

| Test | Checks | Strictness |
|---|---|---|
| `test_page_embeds_images_and_rating_machinery` | 2 data-URI crops per polygon; ITEMS JSON; localStorage/keydown/export tokens | real — generator contract |
| `test_tiny_polygon_gets_minimum_context_window` | tight ≥250 m, wide ≥1.5 km, centred | real — context floors |

Crop geometry + rendering now live in `review/crops.py`, shared with the review
campaign so both surfaces show pixel-identical views; this file's second test
imports `crop_bounds` from there. The refactor was verified by rebuilding the
shipped `qc_rater.html` and confirming a byte-identical MD5.

### [test_build_ee_qc_rater.py](test_build_ee_qc_rater.py)

`scripts/build_ee_qc_rater.py` — generates the GEE Code Editor rating app
with embedded WGS84 outlines + chip COG URIs. GPU-free.

| Test | Checks | Strictness |
|---|---|---|
| `test_rater_embeds_features_and_chip_uris` | FEATURES JSON parses, chip URIs from tile_ids on the usc1 mirror prefix, rings in lon/lat, loadGeoTIFF/Export present | real — generator contract |

### [test_build_ee_app_stats.py](test_build_ee_app_stats.py)

`scripts/build_ee_app_stats.py` — precomputes the public app's MMU retention
ladders so the size slider needs no server-side aggregation. GPU-free;
synthetic 9-polygon inventory.

| Test | Checks | Strictness |
|---|---|---|
| `test_retention_starts_whole_and_decreases` | MMU 0 keeps every polygon and the whole area; both series monotone non-increasing | real — ladder contract |
| `test_retention_filter_is_inclusive_at_the_threshold` | `area_m2 >= mmu`, matching `ee.Filter.gte` and `vectorize_region`'s geodesic filter | real — off-by-one guard |
| `test_tier_series_sum_to_the_whole_inventory` | per-tier ladders sum to the pooled ladder at every step (the disjointness the app relies on to combine tiers client-side) | real — the app's core assumption |
| `test_non_exhaustive_conf_class_is_rejected` | an unclassified polygon raises rather than silently vanishing from the readout | real — fail-loud |
| `test_min_blob_ground_area_shrinks_with_latitude` | pixel MMU ground area is `res²·cos²(lat)`; ~7× spread across the domain | real — the latitude-bias claim the panel makes |
| `test_ladder_carries_arts_p1_and_the_representative_min_blob` | 79 m² and the derived min_blob value are ladder members, so both presets land exactly | real — preset contract |
| `test_write_js_emits_a_parseable_literal` | `var APP_STATS = {…};` round-trips through JSON.parse equal to the input | real — generator contract |

### [test_sample_qc_polygons.py](test_sample_qc_polygons.py)

`scripts/sample_qc_polygons.py` — fixed-seed stratified QC sample (n per
conf_class band, longitude × area strata) with an empty `qc_verdict` column
for the ArcGIS rating pass. GPU-free; synthetic 600-polygon gdf.

| Test | Checks | Strictness |
|---|---|---|
| `test_sample_counts_and_verdict_column` | exactly n per band, empty verdicts, seed-reproducible | real — sample contract |
| `test_sample_spreads_across_longitude` | each band hits ≥5 of 6 longitude bins | real — the cross-region-variation guard |
| `test_small_band_returns_all_its_polygons` | band smaller than quota returned whole | real — degenerate band |

### [test_prob_writer.py](test_prob_writer.py)

`inference/runner.py::_ProbWriter` — background thread-pool prob-COG writer that
un-blocks the GPU from the per-tile GCS upload (the A100 throughput bottleneck;
benchmark 2026-07-07: 2.8 → 33 t/s on the real worker once writes went async +
the GCS client was cached). GPU-free.

| Test | Checks | Strictness |
|---|---|---|
| `test_writes_all_tiles_and_marks_done_after_success` | all tiles written + marked done via the pool | real — async write correctness |
| `test_backpressure_caps_inflight` | pending writes never exceed `max_inflight` on any submit | real — bounded-memory backpressure |
| `test_write_error_propagates_and_tile_not_marked_done` | a failed write re-raises on the owning thread; the tile is NOT marked done (crash-safe resume) | real — the done-only-after-success invariant |

Also covers the South-readiness fork-safety fix in `inference/runner.py` (2026-07-07):
`_make_loader` (forkserver worker start, avoiding the fork+gRPC deadlock that stranded Banks GPU-0).
The stall-watchdog tests moved to [test_watchdog.py](test_watchdog.py) when the watchdog was
lifted into `utils/` for the acquisition loop (2026-08-18).

| Test | Checks | Strictness |
|---|---|---|
| `test_make_loader_uses_forkserver_only_with_workers` | num_workers>0 → ForkServerContext; num_workers=0 → in-process (None) | real — the deadlock fix |
| `test_stall_watchdog_disabled_is_noop` | `stall_timeout_s<=0` returns a no-op stop fn, starts no thread | shallow — off-switch |
| `test_stall_watchdog_does_not_kill_while_progressing` | a live `last_active` never triggers os._exit | real — no false positives |
| `test_stall_watchdog_exits_process_on_hard_stall` | a stale `last_active` os._exit(3)s (asserted in a subprocess) | real — the self-heal trigger |

### [test_quad_drift.py](test_quad_drift.py)

`scripts/check_inference_normalization.py` quad mode — the interannual drift check. The original
script only read pre-cut training-layout tiles, so there was no way to drift-check a year that
exists only as 4096x4096 RGBA quads. GPU-free and GCS-free: synthetic RGBA quads on disk.

| Test | Checks | Strictness |
|------|--------|------------|
| `test_nodata_is_excluded_from_stats` | a half-NoData quad still reports the true mean | real — including alpha-0 zeros would halve the mean and fake radiometric drift on every coastal quad |
| `test_fully_nodata_quad_contributes_nothing` | an empty quad does not skew the sample | real |
| `test_unreadable_quad_is_skipped_not_fatal` | one bad object does not abort a 300-quad pass | real |
| `test_drift_flags_a_real_shift` | a >0.5σ mean shift trips `concerning`, and only on the shifted channel | real — the gate itself |

### [test_interannual_inference.py](test_interannual_inference.py)

`interannual_inference/` — the multi-year inference coordinator (6 years x 12 stages, two people, months of
wall clock). Its only job is to be trustworthy about what has and has not run, so the tests
concentrate on the ways it could *lie*: losing state on a crashed write, re-running finished work,
starting a stage whose inputs are not ready, walking past a human gate, or alerting either never
or every ten minutes forever. No Docker, no GCS, no network — stage commands are stubbed to
`true`/`false` and every path lives under `tmp_path`.

| Test | Checks | Strictness |
|------|--------|------------|
| `test_state_round_trip` | state survives save/load | shallow |
| `test_save_is_atomic_no_tmp_left_behind` | no `.tmp` orphan after a write | real — a half-written state file strands a whole year |
| `test_new_stage_added_later_reads_as_pending` | the stage table may grow mid-campaign | real |
| `test_set_stage_rejects_unknown_status` | typo'd status is refused, not stored | real |
| `test_running_sets_heartbeat_done_sets_finished` | timestamps follow the transition | real — the alerter reads these |
| `test_refuses_stage_with_unmet_prereq` | refuses, and *names* the missing stage | real |
| `test_runs_once_prereq_is_done` | the gate opens when it should | real |
| `test_done_stage_is_a_noop_without_force` | finished work is never repeated | real — re-running `infer` is 2.5 A100-days |
| `test_force_reruns_a_done_stage` | the deliberate override works | real |
| `test_failure_records_exit_code_and_log` | a failure says where to look | real |
| `test_external_stage_is_not_run_here` | `acquire` is Heidi's; the driver refuses it | real |
| `test_dry_run_executes_nothing` | `--dry-run` prints, does not run | real |
| `test_gate_stage_ends_blocked_not_done` | a gate stage stops at `blocked` | real — the whole point of gating |
| `test_blocked_gate_blocks_its_dependents` | inference cannot start behind an unsigned drift check | real |
| `test_sign_off_clears_the_gate` | a human can release it | real |
| `test_detached_stage_stays_running_after_its_launcher_exits` | launcher rc=0 != work finished | real — GEE/nohup both exit immediately |
| `test_quad_evidence_counts_rows_not_lines` | header is not counted as a quad | real |
| `test_acquire_evidence_reads_the_order_loop_status` | reads Heidi's status JSON shape | real |
| `test_drift_evidence_compares_against_the_quad_baseline` | drift is measured vs the 2025 *quad* sample | real — vs training-tile stats even 2025 trips the gate |
| `test_s2_export_passes_the_EE_project_not_the_gcs_one` | `--project` (EE quota) is not `GOOGLE_CLOUD_PROJECT` (GCS billing) | real — pdg cannot run batch exports at all; conflating these broke the first launch |
| `test_docker_wrapper_sets_the_gcs_billing_project` | the GCS billing project reaches the container | real — omitting it fails with "Project was not passed" |
| `test_unset_ee_project_refuses_loudly` | no authorised EE project fails fast | real — must never silently borrow another team's pdg-wg-* quota |
| `test_ee_project_guard_names_both_real_options` | the error names the two legitimate fixes and warns off pdg-wg-* | real |
| `test_evidence_failure_is_recorded_not_raised` | a missing artifact is data, not a crash | real |
| `test_matrix_shows_one_row_per_year_and_marks_each_stage` | the status grid renders | shallow |
| `test_cell_shows_percentage_when_a_probe_reported` | live progress reaches the cell | shallow |
| `test_detached_stage_making_progress_shows_no_heartbeat_warning` | a GEE launcher exiting is normal, not a fault | real — otherwise every export run looks broken |
| `test_detached_stage_with_no_progress_still_warns` | the warning survives where it matters | real |
| `test_dry_run_does_not_block_on_a_running_detached_stage` | `--dry-run` always returns | real — a running detached stage used to fall into the polling loop and hang |
| `test_shard_does_not_wait_on_the_s2_export` | sharding reads no imagery | real — would idle ~11 days for nothing |
| `test_infer_still_requires_the_s2_index` | NDVI prerequisite moved, did not vanish | real |
| `test_infer_refuses_until_a_gpu_type_is_chosen` | `_infer_cmd` raises, naming `fleet`, while `config.yaml` `fleet:` is empty or lacks `zones` | real — the GPU type is decided at the 2019 launch; nothing may be created before it |
| `test_infer_creates_that_years_fleet` | the launcher gets the year's own run base, both index paths, all three seed packages, the fleet shape, Spot by default, and the GCS billing project | real — a wrong year's run base would put two years' tiles in one queue |
| `test_infer_can_run_on_demand_and_across_zones` | `spot: false` reaches the launcher as `SPOT=0`; a zone list becomes a comma-joined `ZONES` (→ regional MIG) | real |
| `test_year_detail_names_the_gate` | a blocked year says what is wanted | real |
| `test_failure_alerts_once_not_every_tick` | announce-once, not every cron tick | real — the reason anyone keeps reading the channel |
| `test_gate_alert_names_the_stage` | the alert is actionable | real |
| `test_year_complete_alerts` | a finished year is announced | shallow |
| `test_stale_heartbeat_alone_is_not_stuck` | a still-advancing stage is not "stuck" | real — the false-alarm guard |
| `test_stale_heartbeat_plus_no_progress_is_stuck` | both signals together do alert | real |
| `test_first_sighting_never_alerts` | nothing to compare against yet | real — would cry wolf on every restart |
| `test_fresh_heartbeat_is_never_stuck` | a live stage is never flagged | real |
| `test_expect_quads_for_year_picks_that_years_delivered_count` | the reconciliation target is per-year, defaulting when unmeasured | real — 2019 delivered 308,459 against 2022's 309,107; the Dove constellation grew across the archive |
| `test_expect_quads_for_still_accepts_a_plain_int` | an unmigrated scalar config keeps working | real — `/opt/rts/RTSmapping_v2` is a live shared checkout |
| `test_quad_index_reconciles_against_the_years_own_count` | the year's own count reaches `--expect-quads`, and the default does not | real — as a single scalar this guard fired on genuine early-year coverage gaps instead of the filename regressions it exists to catch |

### [test_gpu_watcher.py](test_gpu_watcher.py)

`scripts/gpu_watcher.py` — the cron job on `rts-ops` that starts, stops and resizes paid GPU
machines ([`computing/gpu_operations.md`](../computing/gpu_operations.md) §2). Its mistakes cost
money both ways — a missed restart idles a training wave for hours, a wrong start or a missed stop
bills a GPU nobody uses — so the tests pin each rule to the exact states that should and should not
fire it, plus the safety filter that keeps it off anything not ours. Pure functions only: no
`gcloud`, no GCS. The I/O layer was exercised read-only against the live project (`--status`,
`--dry-run`, 2026-11-19: nothing to act on).

| Test | Checks | Strictness |
|------|--------|------------|
| `test_starts_a_stopped_vm_whose_wave_is_not_done` | TERMINATED + active wave → `start` | real — the preemption recovery |
| `test_leaves_a_stopped_vm_alone_when_its_wave_is_done_or_absent` | done or no queue → nothing | real — a finished wave must never be restarted |
| `test_watcher_off_leaves_even_an_active_wave_alone` | `watcher=off` overrides every rule | real — hand work on the VM |
| `test_stops_a_running_vm_whose_wave_is_done` | RUNNING + done → `stop` | real — the failed power-off |
| `test_never_stops_a_running_vm_that_has_no_wave` | started by hand: nothing for 12 h, then only a reminder alert | real |
| `test_transitional_states_are_left_for_the_next_pass` | STAGING/PROVISIONING/STOPPING/SUSPENDING → nothing | real |
| `test_a_stale_log_on_a_running_wave_alerts_with_a_per_boot_key` | log 2 h old → one alert keyed on the boot time | real |
| `test_no_stuck_alert_in_the_first_hour_after_a_boot` | grace period while the new heartbeat starts | real — the old wave's heartbeat is still there |
| `test_a_fresh_heartbeat_is_not_stuck` | recent heartbeat + log → nothing | real |
| `test_a_missing_heartbeat_after_the_grace_period_is_stuck` | no heartbeat object after an hour → alert | real |
| `test_heartbeat_age_takes_the_older_signal` | the staler of loop-alive and log-moving wins | real |
| `test_a_finished_wave_is_announced` | final heartbeat with `wave_done` → one alert keyed on the wave | shallow |
| `test_a_previous_waves_heartbeat_does_not_announce_the_current_one` | `wave_id` must match | real |
| `test_no_capacity_alert_only_after_the_threshold` | `start` every pass; the alert only after 3 h | real |
| `test_the_no_capacity_count_runs_through_a_start_that_is_under_way` | `waits_to_start` holds in every state but RUNNING, and never for a finished wave or `watcher=off` | real — a pass that landed in a start began the count again on 2026-12-28 |
| `test_resizes_a_fleet_once_every_shard_is_done` | done == total → `resize0` + announcement | real — the fleet's only automatic stop |
| `test_does_not_resize_a_fleet_with_shards_left` | one shard short → nothing | real |
| `test_an_unreadable_or_empty_queue_never_resizes` | total 0 or no snapshot is not "all done" | real — would kill a fleet whose index had not been read yet |
| `test_a_fleet_already_at_zero_is_left_alone` | size 0 → nothing | shallow |
| `test_an_empty_fleet_alerts_after_the_threshold` | no VM running for 3 h → alert | real |
| `test_select_vms_keeps_only_our_training_and_cpu_vms` | needs `owner=rts`, role train/cpu, a matching name, and name/role agreement; `rts-ops` is never selected | real — the safety filter |
| `test_select_migs_keeps_only_year_fleets` | only `rts-infer-<4 digits>` | real — pilot fleets and other teams' groups are invisible |
| `test_update_since_sets_once_and_clears` | first sighting kept; cleared when the condition ends | real |
| `test_unannounced_drops_seen_alerts_but_keeps_actions` | announce-once applies to alerts only | real |
| `test_parse_time_handles_gce_offsets` | RFC 3339 offsets and `Z` compare correctly | real |

### [test_watchdog.py](test_watchdog.py)

`utils/watchdog.py::start_stall_watchdog` — the shared process-level stall guard. Lifted out of
`inference/runner.py` (2026-08-18) so the acquisition order loop can use it: both have the same
failure mode, where a wedged call holds its claim and reports no error rather than crashing.
GPU-free; the hard-stall cases run in a subprocess so `os._exit` cannot kill pytest.

| Test | Checks | Strictness |
|------|--------|------------|
| `test_disabled_is_noop` | `timeout_s <= 0` returns a no-op stop fn (tests / single-shot CLI) | real — opt-out path |
| `test_does_not_kill_while_progressing` | a 0.5 s timeout does not fire while `last_active` keeps moving | real — no false positives |
| `test_exits_process_on_hard_stall` | a stale `last_active` exits 3, the code the inference supervisor restarts on | real — the whole point of the module |
| `test_exit_code_is_configurable` | `exit_code=` is honoured, so callers can distinguish stall from crash | real — supervisor contract |

### [test_planetscope_download.py](test_planetscope_download.py)

`planetscope-download/` — the acquisition scripts ported from Heidi Rodenhizer's
`circumpolar_planet_basemaps` notebooks, carrying the four changes from her PR #61 review
(2026-08-17). Network-free and GCS-free: the Planet API is a scripted fake session, so the retry
policy is exercised without waiting on real back-off (`time.sleep` is patched out).

| Test | Checks | Strictness |
|------|--------|------------|
| `test_202_succeeds_first_try` | the happy path places exactly one request | real |
| `test_401_fails_fast_without_retrying` | auth failure raises immediately instead of burning 5 attempts | real — retrying a dead key only delays the fix |
| `test_transient_status_retries_then_succeeds` | 500 → 409 → 202 recovers within the attempt budget | real — the failures Heidi actually sees |
| `test_retries_are_bounded_then_recorded_as_failed` | exhaustion returns `failed` after `MAX_ATTEMPTS`, so the loop continues | real — a 5-day run is never abandoned over one quad |
| `test_non_retryable_status_gives_up_immediately` | a 404 is not retried | real |
| `test_connection_errors_are_retried` | transport exceptions are retried like transient statuses | real |
| `test_order_payload_matches_the_2025_delivery_shape` | quad id, COG `file_format` tool, delivery bucket/prefix, and a non-None timeout on every call | real — payload drift would change delivered filenames |
| `test_progress_counts_and_writes_status` | counters and `pct_done` are right; the status file lands | real |
| `test_prior_deliveries_are_counted_from_the_first_tick` | `n_skipped` is seeded from the listing, so a resume's `pct_done` starts at the truth | real — regression; accumulating it per row showed 68.7% → 45.2% on the 2026-08-31 resume and was read as data loss |
| `test_seen_advances_the_watchdog_without_double_counting` | `seen()` bumps `last_active` / `last_quad_id` but does not re-count a seeded quad | real — the seeding fix must not starve the stall watchdog, which kills a run that goes quiet |
| `test_retry_sweep_does_not_claim_the_year_status_file` | `--retry-failed` writes `{year}_retry.json`, not `{year}.json` | real — regression; a 2-quad sweep overwrote 2019's record on 2026-09-02 |
| `test_the_alerter_ignores_a_retry_sweep_file` | the alerter's `[0-9][0-9][0-9][0-9].json` glob skips a sweep file | real — this glob is the whole mechanism; it announced "`--expect-quads 2`" against a true 308,459 |
| `test_status_write_failure_does_not_kill_the_run` | an unwritable status path is warned, not raised | real — monitoring must not take down the job |
| `test_watchdog_timestamp_advances_on_progress` | `last_active` is bumped per completed quad | real — wires the loop to the watchdog |
| `test_filter_to_domain_clips_and_derives_columns` | the R→geopandas port drops out-of-domain quads and derives `delivery_location` | real — a wrong prefix mis-delivers the imagery |
| `test_filter_to_domain_sorts_by_column_then_row` | column-major order preserved (the original `arrange`) | real — delivery order is spatially contiguous |
| `test_filter_to_domain_survives_an_empty_clip` | an all-miss grid returns an empty frame with the schema intact | real — regression, this KeyError'd in the first end-to-end smoke |
| `test_flatten_name_strips_uuid_and_folds_mosaic_dir` | the optional tidy-up's path mapping | real |
| `test_flatten_name_is_idempotent` | re-running the tidy-up is a no-op, not a second mangling | real — it is resumed by re-running |
| `test_flattened_names_still_index` | both raw and flattened names match `_QUAD_NAME_RE` | real — the claim that the rename is optional |
| `test_finished_year_is_not_reported_stale` | a 100%-done year reads `complete`, not `STALE` | real — regression; a finished run stops heartbeating by design, and the false alarm sends the operator chasing a process that succeeded |
| `test_incomplete_and_quiet_is_reported_stale` | an unfinished year gone quiet is flagged | real — the alarm that matters |
| `test_live_run_is_flagged_neither` | a progressing run is unflagged | real — no false positives |
| `test_failed_quads_are_counted_as_csv_rows_not_lines` | the failed-quad tally parses CSV rows, not physical lines | real — regression; `detail` holds Planet's multi-line 503 HTML, so 2 failures printed as "16 failed quads", and that line is a prompt to re-order |
| `test_runtime_outputs_default_outside_the_repo` | `DEFAULT_WORK` / `DEFAULT_STATUS_DIR` are not under the checkout | real — regression; the shared checkout is read-only to collaborators, which broke Heidi's first run |
| `test_psd_work_env_var_overrides_the_default` | `PSD_WORK` relocates runtime output | real — the documented escape hatch |
| `test_silent_while_the_run_is_healthy` | no alert while ordering is progressing | real — a checker that chatters trains you to ignore it |
| `test_silent_when_stale_but_process_still_alive` | a live process suppresses the alarm during the slow startup listing | real — otherwise it cries wolf on every restart |
| `test_alerts_when_stale_and_no_process` | both signals together do fire, with the resume command | real — the case the cron exists for |
| `test_alert_is_not_repeated_every_tick` | one alert per incident, not one per 10 min | real — dedupe |
| `test_recovery_rearms_the_alert` | a resumed run clears the marker so the next stop alerts again | real — the failure mode of naive dedupe |
| `test_completion_alerts_once` | a finished year alerts once, carrying `--expect-quads` | real — hands off to the next step |


### [test_assemble_region.py](test_assemble_region.py)

`scripts/assemble_region.py` — blocked windowed merge that assembles a whole
region's per-tile prob COGs into one mosaicked COG without holding the
(200k×310k) canvas in RAM (post-inference.md §7). GPU-free; synthetic
constant-value overlapping tile COGs.

| Test | Checks | Strictness |
|---|---|---|
| `test_blocked_merge_matches_single_shot` | blocked `merge_window` reconstruction == single-shot `merge_tiles` (incl. NoData mask) at 3 block sizes — the seamlessness guarantee | real — §7 mosaic == merge |
| `test_cog_grid_mosaic_matches_single_cog` | the parallel super-tile-COG grid + `.vrt` (`cog_tile_px>0`, the South-scale path) reads back pixel-identical to the monolithic single-COG path (`cog_tile_px=0`) | real — grid is a scale/perf change only; skips w/o GDAL CLI |
| `test_iter_blocks_tiles_the_canvas_without_gaps` | `iter_blocks` partitions the canvas exactly once (no gap/overlap) | real — block grid |

### [test_build_rgb_chips.py](test_build_rgb_chips.py)

`scripts/build_rgb_chips.py` — generates RGB "underlying tile" context chips
for the ArcGIS Pro QC package, but only for the tiles a detected RTS polygon's
`tile_ids` column references (not the whole region). Reuses the real
`inference.tiles.read_tile` quad-windowing path. GPU-free; synthetic gpkg +
one synthetic RGBA quad COG.

| Test | Checks | Strictness |
|---|---|---|
| `test_collect_flagged_tile_ids_dedupes_across_polygons` | comma-separated `tile_ids` across rows dedupe into one set | real |
| `test_collect_flagged_tile_ids_empty_gpkg_returns_empty_set` | zero-polygon gpkg → empty set, no crash | shallow |
| `test_build_tile_bboxes_returns_only_requested_ids` | join against the tile-list CSV returns exactly the requested ids with correct bounds | real |
| `test_build_tile_bboxes_raises_on_missing_tile_id` | a `tile_id` referenced by the gpkg but absent from the tile list raises (surfaced data-integrity mismatch, not silently dropped) | real |
| `test_write_rgb_chip_is_georeferenced_uint8_and_matches_quad_values` | `write_rgb_chip` → `read_tile` end-to-end: output is a 3-band uint8 GeoTIFF, EPSG:3857, correct bounds, pixel values match the source quad | real — exercises the actual inference read path |
| `test_chip_write_is_atomic` | a failed write leaves neither a truncated `.tif` nor a `.partial` | real — the resume path skips any existing file, so a truncated chip would be skipped forever |
| `test_context_tiles_cover_the_whole_wide_crop` | every corner of a polygon's wide review crop falls inside some selected tile | real — the direct regression for §4.1's context gap |
| `test_context_tiles_outnumber_the_polygons_own_tiles` | `--wide-context` selects more than the polygon's own tiles | real |
| `test_context_tiles_are_deduped_across_polygons` | neighbouring polygons share context; each tile is chipped once | real — at inventory scale duplicates would be hundreds of thousands of wasted quad reads |
| `test_context_tile_bounds_match_the_stride_grid` | computed bounds reproduce the grid `generate_tile_grid.py` writes | real — bounds are arithmetic here, not a tile-list lookup, so they must agree or chips land off-grid |
| `test_black_imagery_and_absent_imagery_are_written_differently` | a quad painted `(0,0,0)` in both halves, separated only by alpha, must come out of `write_rgb_chip` as 0 where alpha=0 and >0 where alpha=255 | real — **the regression guard for §4.4**; it fails on the old `clip(rgb, 0, 255)` and is the whole contract in one assertion |
| `test_chip_floor_leaves_real_values_untouched` | only the 0 sentinel is reserved; 1, 7 and 255 round-trip | real — pins that the floor is a sentinel reservation, not a brightness change |
| `test_a_tile_with_no_quad_at_all_is_written_as_nodata` | the other half of absence: no quad covers the tile | real |

Gained `--workers`, skip-existing resume, and a `-input_file_list` VRT build on
2026-08-03 for the review campaign: the 0.30 candidate inventory references
118,586 tiles (vs 29,850 chipped for the 0.65 product), and 118k paths overflow
argv. See `post-inference/review_campaign.md` §4.1.

Gained `--wide-context` on 2026-09-23. Chipping by `tile_ids` covers the
detection but not the ground around it, so the review app's wide view was
part-blank for ~87% of polygons (400-polygon sample); the flag selects tiles by
the wide crop window instead and computes their bounds from the stride grid,
since a context window legitimately runs past the domain tile list. Same section.

### [test_claim.py](test_claim.py)

`inference/claim.py` — the GCS-atomic shard-claim queue for the dual-fleet run (plan Phase 1). GPU-free, network-free: a FakeBucket emulates GCS `if_generation_match=0` create-if-absent atomicity + listing + download + delete; a clock is injected for staleness.

| Test | Checks | Strictness |
|---|---|---|
| `test_two_workers_never_win_one_shard` | atomic create-if-absent → exactly one of two contenders wins; claim records the winner | real — the core "use both fleets" invariant |
| `test_claim_next_skips_done_and_returns_first_free` | `claim_next` skips done shards, returns first free | real |
| `test_done_skip_on_restart` | a shard with a done marker is never reprocessed | real — §8.3 resumability |
| `test_mark_done_clears_claim` | `mark_done` writes done marker + drops the claim | real |
| `test_fresh_claim_is_not_reclaimed` | a claim younger than the TTL is not stolen | real |
| `test_stale_claim_is_reclaimed_and_reassigned` | a crashed worker's stale claim (heartbeat > TTL) is reclaimed + reassigned | real — straggler/preemption recovery |
| `test_heartbeat_keeps_claim_fresh` | heartbeat refreshes the claim so a long shard isn't seen as stale | real |
| `test_heartbeat_does_not_steal_others_claim` | heartbeat by a non-owner is a no-op | real — ownership guard |
| `test_reclaim_absent_claim_is_false` | reclaiming a missing claim returns False | shallow |
| `test_claiming_still_works_without_delete_permission` | create-if-absent needs only `objectCreator`; the half that never broke | real |
| `test_heartbeat_surfaces_a_missing_delete_permission` | refreshing a claim is an *overwrite*, which `objectCreator` cannot do, and must raise | real — the live review app beat every 60 s into a 500 for seven weeks and nothing showed it |
| `test_stale_reclaim_surfaces_a_missing_delete_permission` | a 403 on reclaim is not swallowed as someone-else-got-there-first | real — the blanket `except` here stranded 18 batches |
| `test_lost_reclaim_race_is_still_swallowed` | narrowing the `except` keeps the case it was written for: another worker deleting first returns False | real — guards against over-correcting |

The `_CreateOnlyBucket` fixture models GCS's `roles/storage.objectCreator`:
create-if-absent succeeds, overwrite and delete both 403. The original
`_FakeBucket` modelled atomicity but not IAM, which is exactly why the
2026-08/09 review-campaign failure was untestable. See
`post-inference/review_campaign.md` §6.2.

### [test_gcs_parity.py](test_gcs_parity.py)

`scripts/gcs_parity.py` — the object-level parity check that gates deletion of the PDG buckets (`computing/pdg_migration.md` §5). GPU-free, network-free: a FakeClient serves canned listings. The tool compares *every* object by walking both lexicographic listings in lockstep, so these tests pin each way a copy can be wrong rather than trusting a sample.

| Test | Checks | Strictness |
|---|---|---|
| `test_split_uri` (4 cases) | `gs://bucket/prefix` parsing, trailing slash, bare bucket | shallow |
| `test_split_uri_rejects_non_gs` | a local path raises rather than being silently treated as a URI | real |
| `test_entries_are_named_relative_to_the_prefix` | two prefixes at different absolute paths yield identical entry lists | real — the premise the whole comparison rests on |
| `test_entries_skips_directory_placeholders` | zero-byte `dir/` objects are not counted as data | real |
| `test_entries_tolerates_null_size_and_md5` | absent size/MD5 in the projection degrade to `0`/`""` instead of raising | shallow |
| `test_identical_listings_match` | a clean copy passes; counts and bytes agree | real |
| `test_both_empty_is_a_pass` | a legitimately empty prefix is not a failure | shallow |
| `test_missing_object_is_reported_by_name` | a dropped object fails and is named | real |
| `test_missing_object_at_the_end_is_caught` | the walk drains the longer side rather than stopping at the shorter | real — the classic lockstep off-by-one |
| `test_missing_object_at_the_start_is_caught` | divergence at the first element is caught | real |
| `test_extra_object_at_destination_is_reported` | an unexpected object at the destination fails | real |
| `test_truncated_object_is_caught_by_size` | same count, wrong bytes — the partial write | real |
| `test_corrupt_object_is_caught_by_md5` | same count *and* same bytes; only the MD5 differs | real — the failure a sampling check would miss |
| `test_every_corruption_is_caught_not_just_a_sample` | 500/500 corrupt objects counted, reporting capped at `MAX_REPORTED` | real — pins full coverage vs capped display |
| `test_reported_names_are_capped_but_the_walk_completes` | capping the report never truncates the counts | real |
| `test_main_exits_zero_on_a_clean_copy` | exit 0 on parity | real — this is what the gate reads |
| `test_main_exits_nonzero_on_a_bad_copy` | exit 1 on corruption | real |
| `test_main_exits_nonzero_on_an_empty_destination` | exit 1 when nothing arrived | real |

### [test_shard_tiles.py](test_shard_tiles.py)

`scripts/shard_tiles.make_shards` — splits the tile list into spatially-contiguous shards (plan Phase 1). GPU-free, I/O-free (the pure split logic; the CLI's GCS writes are thin glue).

| Test | Checks | Strictness |
|---|---|---|
| `test_every_tile_in_exactly_one_shard` | union of shards == input, no dup/drop | real — exactly-once coverage invariant |
| `test_shard_count_and_sizes` | ceil(N/size) shards; full shards + remainder; sizes sum to N | real |
| `test_shard_ids_are_sequential_and_padded` | ids `shard_000000…` sequential | shallow |
| `test_shards_concatenate_to_spatial_order` | shards in order == `_spatial_sort` (cache-locality contract) | real — §11.3 |
| `test_single_shard_when_size_exceeds_count` | size > N → one shard with all tiles | shallow |
| `test_nonpositive_shard_size_rejected` | shard_size <= 0 → ValueError | shallow |

### [test_run_inference_worker.py](test_run_inference_worker.py)

`scripts/run_inference_worker.work_loop` — the queue-drain loop (plan Phase 1). GPU-free: real `ClaimStore` over the in-memory fake bucket + a stub `process_shard` (the inference body itself, `inference.runner.run_inference`, is covered by the pipeline tests + the Tier-2 real-data smoke).

| Test | Checks | Strictness |
|---|---|---|
| `test_single_worker_drains_all_exactly_once` | claims every shard in order, once; all marked done | real — drain completeness |
| `test_mark_done_only_after_process` | at process time the shard is claimed but not yet done (crash-mid-shard leaves a reclaimable claim, not a false done) | real — crash-safety ordering |
| `test_resume_skips_already_done` | pre-done shards are skipped on (re)start | real — §8.3 resume |
| `test_two_workers_cover_all_disjointly` | A (capped) + B drain cooperatively → union complete, intersection empty | real — multi-VM exactly-once |
| `test_max_shards_stops_early` | `--max-shards` stops after N | shallow |
| `test_time_based_heartbeat_during_slow_shard` | claim heartbeat refreshed by wall-clock thread while process_shard runs | real — an active worker's shard was reclaimed live when heartbeats depended on progress ticks (2026-07-05 drill) |

### [test_inference_progress.py](test_inference_progress.py)

`scripts/inference_progress` pure math (plan Phase 0/4 monitor). GPU-free, network-free, injected clock (the GCS listing + dashboard rendering around it is thin glue, exercised live against the bucket).

| Test | Checks | Strictness |
|---|---|---|
| `test_progress_counts_and_pct` | shards done/active/remaining + tiles done (exact, from per-shard counts) + per-host | real |
| `test_progress_recent_rate_and_eta` | windowed tiles/s + ETA; empty → rate 0, ETA None | real |
| `test_progress_falls_back_to_average_rate` | no completions in window → since-start average rate | real |
| `test_progress_flags_stale_worker` | claim heartbeat older than window → stale (silent-idle alarm, pre-mortem #4) | real |
| `test_progress_aggregates_per_host` | active claims grouped by worker host (per-VM view) | real |
| `test_s2_counts_and_eta` | S2 cells done/remaining/pct, launched passthrough, cells/hr + ETA | real |
| `test_s2_empty_has_no_eta` | no cells yet → rate 0, ETA None | shallow |

### [test_tune_object_operating_point.py](test_tune_object_operating_point.py)

Tier-1 object operating-point tuner (`scripts/tune_object_operating_point.py`, report-only). GPU-free; synthetic prob/label maps with known objects. Load-bearing test is parity with the training object metric.

| Test | Checks | Strictness |
|---|---|---|
| `test_parity_with_validation_accumulator` | at defaults (thr 0.5, min_blob 10, no morph) the tuner's obj_tp/fp/fn == `ValidationAccumulator` for identical input | real — parity guarantee |
| `test_min_blob_filters_small_predictions` | raising `min_blob_size` drops sub-size FP blobs | real |
| `test_morph_closing_merges_fragments` | morph-close radius bridges a 1-px gap → fragment FP removed (1 TP, 0 FP/FN) | real — morphology lever |
| `test_decompose_categories` | object-error decomposition routes a no-overlap FP → `fp_no_overlap`, an unpredicted GT → `fn_missed` | real |
| `test_evaluate_grid_shape_and_threshold_monotonicity` | grid yields one row per cell; raising threshold past the prob drops obj_tp to 0 | real |

### [test_pretrain_corpus.py](test_pretrain_corpus.py)

M3.0 SSL corpus sampling/exclusion/quality logic (`pretraining/corpus.py`), CPU-only, no GCS.

| Test | Checks | Strictness |
|---|---|---|
| `test_filter_to_s2_footprint_keeps_only_intersecting` | Envelope pre-filter + STRtree exact-intersect keeps only tiles over an S2 cell | real — defines the south-covered corpus domain |
| `test_drop_excluded_removes_tiles_over_polygons` | Tiles intersecting a val/test polygon are dropped | real — leakage hygiene |
| `test_drop_excluded_empty_tree_is_noop` | No exclusion polygons → all tiles kept | shallow |
| `test_load_exclusion_polygons_reprojects_from_3413` | Subregions GeoJSON is EPSG:3413 (polar stereo); polygons reprojected to 3857 before the tree, else intersections silently miss → eval-region leakage | real — leakage-hygiene regression (caught pre-build 2026-07-15) |
| `test_load_exclusion_polygons_no_reproject_when_already_3857` | CRS already 3857 → geometry unchanged | shallow |
| `test_stratified_sample_balances_across_strata` | Two far-apart clusters → roughly even draw per stratum | real |
| `test_stratified_sample_returns_all_when_target_exceeds_pool` | `n_target ≥ pool` → returns everything | shallow |
| `test_stratified_sample_oversamples_marked_tiles` | `oversample_mask` tiles drawn first within a stratum | real — near-label oversampling |
| `test_quality_ok_rejects_high_nodata_and_empty_ndvi` | >50% NoData or all-NaN NDVI → rejected | real — corpus quality filter |

### [test_pretrain_mim.py](test_pretrain_mim.py)

M3.0 MAE masking + item loading (`pretraining/mim_dataset.py`), CPU-only.

| Test | Checks | Strictness |
|---|---|---|
| `test_random_patch_mask_ratio_and_shape` | Exactly `round(ratio·N)` patches masked, right shape/dtype | real |
| `test_random_patch_mask_varies_with_generator` | Different RNG → different mask | shallow |
| `test_expand_mask_upsamples_to_pixels` | Patch mask → pixel mask block-upsampled correctly | real |
| `test_mae_patchify_shape_and_layout` | `MaskedAutoencoderViT.patchify` shape + per-patch pixel layout (top-left patch → row 0) | real — target-construction correctness (full ViT forward/backward is GPU-smoke-covered, not in the CPU suite) |
| `test_dataset_item_shapes_and_nan_neutralization` | 4-ch image + patch mask shapes; NaN NDVI neutralized to 0 by `apply_norm` | real — training/inference norm parity |

### [test_train_smoke.py](test_train_smoke.py)

End-to-end training loop on the synthetic fixture (~130 s, still Tier 1 — no GCS, no GPU). Asserts the hardened criteria from the plan Step 7a.

An autouse fixture `_isolate_mlflow_tracking_uri` clears `MLFLOW_TRACKING_URI` before each test: MLflow 3.x's `set_tracking_uri()` writes that env var into `os.environ`, and since these tests call `train.main()` in-process (and train.py prefers the env var over cfg), the first test's tracking URI would otherwise leak into later tests and send their runs to the wrong store — `test_mlflow_run_written` / `test_train_iou_logged` failed only in full-suite order without it (2026-06-26).

| Test | Checks | Strictness |
|---|---|---|
| `test_run_produces_log_file` | train.log exists, validation ran at least once | shallow |
| `test_figures_written` | prob_hist / confusion / pr_curves PNGs produced | real — figure plumbing |
| `test_deployment_checkpoint_contract` | best_deployment.pth has all contracted keys | real — training.md §4.3 end-to-end |
| `test_resume_checkpoint_rotation` | resume_latest-*.pth exists post-training | real |
| `test_no_nan_in_model_params` | Final EMA weights all finite | real — numerical guard |
| `test_mlflow_run_written` | MLflow directory populated | shallow |
| `test_train_iou_logged` | `train_iou` logged per epoch ∈ [0,1] (needed for experiments.md §5.4 data-scaling gap + §8.1 Phase-5 gate) | real — guards the train-metric add (2026-06-07) |
| `test_ema_divergent_from_live_after_training` | EMA ≠ live weights after unfreeze (exercises update path) | real — plan risk #15 |
| `test_prediction_shows_response_on_positive_region` | max pred prob > 0.1 on a positive tile (collapse guard) | real — plan risk (mode collapse) |
| `test_train_smoke_resume_then_continue` | Resume from epoch-2 snapshot for 1 more epoch; EMA shadow is restored and continues decaying (key set unchanged, post-resume ≠ saved) | real — Important I5 (2026-05-02); guards EMA-restore-on-resume audit fix |
| `test_train_smoke_with_tile_head` (×2) | `model.cgm` and `model.tile_filter` through `train.main()`: one frozen and two unfrozen epochs, `train_tile_loss` and `val_tile_loss` logged and finite at every epoch, the deployment checkpoint loads through `scripts/calibrate.load_checkpoint` and gives a tile logit, and the run resumes from its newest snapshot | real — `cgm` is off by default, so only this test sees a break in its wiring inside `train.py`; seen failing with `cgm_cfg=None` passed to the epoch function |
| `test_select_preview_tiles_uses_fixed_list` | A `preview_tiles.yaml` UID list is used verbatim (intersected with val, order preserved) | real — fixed preview contract (2026-06-05) |
| `test_select_preview_tiles_is_seed_independent` | Same fixed list → identical previews for seed 42 vs 43 (cross-experiment comparability) | real — guards the seed-coupling bug fix |
| `test_select_preview_tiles_falls_back_when_none_in_val` | If no configured tile is in val, fall back to the seeded heuristic | real — graceful fallback |
| `test_resume_ema_shadow_on_model_device` | `_resume_from` moves the restored EMA shadow to the model's device; `ema.update` must not raise cpu/cuda mismatch (skipped without CUDA) | real — regression for 2026-06-11 A100 resume crash |

### [test_review_crops.py](test_review_crops.py)

`review/crops.py` (crop geometry + rendering, shared with the offline pack) and
`chip_index` in `scripts/build_review_crops.py`. GPU-free; builds a real 2-chip
VRT with `gdalbuildvrt`.

| Test | Checks | Strictness |
|---|---|---|
| `test_crop_bounds_apply_the_minimum_context_floors` | tight ≥250 m, wide ≥1.5 km for a tiny feature | real — context floors |
| `test_crop_bounds_scale_with_a_large_feature` | above the floor the crop is 3×/10× the feature | real |
| `test_crop_bounds_are_square_and_centred` | square, centred on a non-square feature | real |
| `test_index_bounds_match_the_chips_own_bounds` | indexed bounds equal rasterio's own per file | real — a wrong index silently selects no chips and yields blank crops |
| `test_index_paths_are_absolute_and_readable` | VRT-relative sources resolved to absolute, openable paths | real — workers run from another cwd |
| `test_index_lists_each_chip_once_not_once_per_band` | band-1 sources only; all 3 bands would triple the index | real |
| `test_has_imagery_is_true_over_a_populated_chip` | probe sees real pixels | real |
| `test_has_imagery_is_false_over_a_nodata_chip` | an all-NoData chip reads as absent | real — the coverage report depends on it |
| `test_has_imagery_is_false_off_the_mosaic` | boundless fill reads as absent, not as dark imagery | real — replaced a colour-based check that mistook antialiased outline for content |
| `test_render_crop_returns_a_jpeg` | output is JPEG-encoded | shallow |
| `test_outline_false_renders_the_same_view_without_the_red` | `outline=False` drops the red outline pixels and keeps the imagery | real — counts red pixels, not bytes; the toggle's whole premise |
| `test_imagery_fraction_is_one_over_a_populated_chip` | full coverage reads as 1.0 | real |
| `test_imagery_fraction_is_zero_over_a_nodata_chip` | an all-NoData chip reads as 0.0 | real |
| `test_imagery_fraction_is_zero_off_the_mosaic` | boundless fill reads as absent, not dark imagery | real |
| `test_imagery_fraction_is_partial_over_the_mosaic_edge` | a window half on the chips returns a middling fraction | real — the case `has_imagery`'s boolean cannot express, and the one that hid §4.1's context gap for seven weeks |
| `test_neighbours_are_drawn_and_are_not_red` | neighbour outlines appear in their own colour and the target's red survives unchanged | real — counts pixels per colour, not bytes |
| `test_neighbour_colour_stays_out_of_the_red_predicate` | `NEIGHBOUR_COLOR` fails `R>150 & G<90 & B<90` | real — without it the outline-toggle test above silently stops meaning anything |
| `test_neighbours_are_suppressed_in_the_plain_view` | `outline=False` drops neighbours too, however many are passed | real — the plain view's whole point is an unprimed look |
| `test_no_neighbours_renders_byte_identically` | the 4-positional-arg call used by `build_qc_rating_page.py` is byte-for-byte unchanged | real — guards the MD5 sign-off noted above |
| `test_absent_imagery_is_striped_not_black` | a gap renders as two-tone striping, not flat black | real — black is also dark water; this is what makes absence legible |
| `test_fully_covered_crop_is_not_striped` | no false alarms over real imagery | real |
| `test_a_gap_is_labelled_in_both_views` | the `NO IMAGERY` caption appears in the outlined *and* plain views, and not on a full crop | real — a plain view without it would still be lying |
| `test_valid_dark_imagery_is_not_striped` | a chip at the post-fix floor of 1 renders near-black and uncaptioned | real — the user-visible half of §4.4: striping deleted riverbank shadow and headwall shading from the crops used to judge a slump |

### [test_build_review_crops.py](test_build_review_crops.py)

`scripts/build_review_crops.py` — the crop-archive builder's resume rule and its
two per-process bbox lookups. GPU-free; no VRT needed (the chip index itself is
covered in `test_review_crops.py`, next to the crop geometry it serves).

| Test | Checks | Strictness |
|---|---|---|
| `test_all_four_crops_present_counts_as_rendered` | all four JPEGs on disk → already rendered | real |
| `test_any_missing_crop_means_not_rendered` (4 cases) | three of four is a half-written polygon, not a finished one | real |
| `test_resume_skips_a_polygon_that_already_has_crops` | without `--overwrite` the mosaic is never opened, so a stale crop is never revisited | real — **the regression guard**: this is how a completed chip archive changed nothing in August |
| `test_overwrite_re_renders_an_existing_archive` | `--overwrite` gets past the resume check and reaches the mosaic | real |
| `test_chips_for_selects_only_overlapping_chips` | the vectorized bbox filter picks exactly the touching chips | real |
| `test_neighbours_exclude_the_polygon_being_rated` | the target is not drawn twice, once red and once cyan | real |
| `test_neighbours_outside_the_window_are_not_drawn` | bbox filter excludes distant candidates | real |
| `test_polygon_index_carries_bounds_and_wkb` | what workers receive in place of the parent's GeoDataFrame | real |

Before this file, `_render_one`, `_chips_for`, `_render_chunk` and `build_crops`
were entirely untested — only `chip_index` had coverage. The four-JPEG contract
and the `no_imagery.csv` sweep remain unasserted.

### [test_review_manifest.py](test_review_manifest.py)

`scripts/build_review_manifest.py` — the review campaign's queue construction
(`post-inference/review_campaign.md` §3, §5). GPU-free, network-free.

| Test | Checks | Strictness |
|---|---|---|
| `test_every_polygon_appears_exactly_once_as_coverage` | the coverage invariant — no polygon skipped, none reviewed twice by accident | real — the census claim rests on it |
| `test_batches_are_full_except_the_last` | batch sizes 300/300/300/100 for 1,000 items | real |
| `test_batch_and_item_ids_never_collide_within_a_batch` | (batch_id, rts_id) unique — a duplicate would collapse two items into one verdict | real — caught a live bug (replicate clamped into its own batch) |
| `test_batches_are_cut_in_descending_probability_order` | each batch's floor ≥ the next batch's ceiling | real — the "every polygon with p ≥ x is reviewed" headline |
| `test_item_order_within_a_batch_is_shuffled` | a batch is not probability-sorted internally; `seq` is still 0..n-1 | real — response-bias defence |
| `test_replicates_are_injected_into_later_batches` | every replicate sits exactly `REPLICATE_OFFSET` batches after its source | real — caught the clamping bug |
| `test_replicates_are_spread_through_the_campaign` | replicate batches span the queue rather than clustering | real — else kappa measures one slice |
| `test_zero_replicates_is_allowed` | `n_replicates=0` yields a pure coverage queue | shallow |
| `test_rebuild_is_identical` | deterministic under seed 42 | real — rebuildable manifest |
| `test_duplicate_input_ids_are_rejected` | a duplicated `rts_id` in the inventory is an error | real |
| `test_order_col_ascending_cuts_batches_by_rank` | `order_col='rank', ascending=True` cuts batches in rank order | real — the categorisation queue (`data/mining.md` §6) |
| `test_append_leaves_every_existing_row_unchanged` | `existing=` keeps every earlier row identical, covers each new item once, numbers new batches after the last | real — done batches, claims and verdicts stay valid as the queue grows (§10) |
| `test_append_with_nothing_new_returns_the_manifest_unchanged` | re-appending the same items is a no-op | real |

### [test_review_store.py](test_review_store.py)

`review/store.py` — campaign queue + verdict store over `inference/claim.py`
(§6, §9). Network-free; reuses `test_claim.py`'s FakeBucket.

| Test | Checks | Strictness |
|---|---|---|
| `test_two_reviewers_never_get_the_same_batch` | atomic claiming across reviewers | real — the core collaboration invariant |
| `test_queue_is_served_in_probability_order` | batches handed out in ascending id = descending probability | real |
| `test_exhausted_queue_returns_none` | a finished campaign reports completion | real |
| `test_a_claim_outlives_any_rating_session` | a two-day-old claim is still held | real — a reviewer's part-rated batch must not be handed to someone else overnight |
| `test_a_claim_older_than_the_ttl_returns_to_the_pool` | past one week the batch is presumed abandoned and re-served | real |
| `test_the_ttl_is_one_week_in_seconds` | `STALE_AFTER_S == 604800.0` | real — a wrong unit here silently steals live batches |
| `test_a_released_claim_is_re_servable` | deleting the claim object frees the batch before the TTL | real |
| `test_fresh_claim_is_not_stolen` | a live claim is respected | real |
| `test_submitted_batch_is_never_re_served` | done markers survive restart | real |
| `test_submit_is_idempotent` | a retried submit neither doubles nor overwrites | real — double-click / retry safety |
| `test_submit_rejects_an_id_from_another_batch` | cross-batch verdicts are an error | real |
| `test_submit_rejects_an_unknown_verdict` | vocabulary is enforced | real |
| `test_the_default_vocabulary_is_the_census_one` | `ReviewStore.verdicts` defaults to rts / false / unsure | real — the census is unchanged |
| `test_a_campaign_can_set_its_own_vocabulary` | a store built with asis / adjust / drop accepts those and rejects `rts` | real — the mining categorisation campaign |
| `test_submit_rejects_an_unknown_batch` | unknown batch is an error | shallow |
| `test_injected_items_are_flagged_in_the_record` | replicates are marked in the JSONL, so the merge can separate them | real |
| `test_batch_items_are_in_presentation_order_with_crop_keys` | shuffled order preserved; all four crop keys (outlined + plain) derived from the prefix | real |
| `test_headline_counts_only_a_contiguous_prefix` | finishing a later batch does not inflate the headline claim | real — the product's honesty guard |
| `test_progress_counts_coverage_items_not_injected_ones` | injected items excluded from coverage totals | real |
| `test_census_status_reads_the_latest_coverage_verdict` | `CensusStatus` reads new census files on refresh, latest coverage verdict wins, a replicate never changes it | real — the colours and the banner of the re-visit app |
| `test_revisit_submit_writes_census_overrides_once` | a re-visit submit with `false`/`unsure` writes one create-only `override_revisit_<batch>.jsonl` with the census batch and `previous_verdict`; a retry keeps the first file | real — the write-back to the verdict app (`data/mining.md` §8) |
| `test_a_campaign_without_a_census_writes_no_override` | no `CENSUS_PREFIX` → `false` is an ordinary verdict and nothing is written to the census | real |
| `test_an_override_for_an_id_the_census_lacks_is_refused` | an unknown id or a non-override verdict is a `ValueError` | real |
| `test_a_tile_item_points_at_its_one_image` | `unit="tile"`: an item carries `tile_key` (`<n>_tile.jpg`) and no polygon crop keys | real |
| `test_a_tile_record_keeps_its_tile_id_and_the_polygons_shown_as_rts` | a tile record holds `tile_id` and `polygons`; a polygon change is one create-only `override_tile_<batch>.jsonl` with source `tile-review/<batch>` | real — staging reads `polygons` to decide what may be 1; the file name keeps the two campaigns' same-numbered batches apart |
| `test_a_tile_submit_with_inconsistent_polygons_is_refused` (×6) | a `select` that approves nothing; an approved polygon cut by the edge, of another tile, or changed in the same submit; a change outside the batch; a change that is not `unsure`/`false` → `ValueError`, nothing written | real — the record is the only proof of what the reviewer saw |
| `test_a_tile_campaign_without_a_census_refuses_a_polygon_change` | no census → a polygon change is an error, not dropped | real |
| `test_an_unknown_unit_is_refused` | `unit` outside polygon / tile → `ValueError` | shallow |

### [test_review_app.py](test_review_app.py)

`review/app.py` — the campaign's HTTP contract (§6). Network-free: FakeBucket
plus a stubbed IAP verifier, via FastAPI's `TestClient`.

| Test | Checks | Strictness |
|---|---|---|
| `test_claim_returns_items_with_crop_urls` | items carry proxy URLs and never leak raw object keys, and carry the centroid `lat`/`lon` the UI prints under the crops | real — the "no imagery on the host" design |
| `test_crop_urls_carry_the_archive_version` | every crop URL ends in `?v=<CROP_VERSION>` | real — crops are cached `max-age=86400` under a stable key, so a re-rendered archive reaches nobody without this |
| `test_crop_is_served_with_the_version_query_string` | the proxy keys off the path, so the token neither 404s nor changes the bytes | real |
| `test_crop_streams_the_jpeg` | `/crop/<key>` returns the bytes as `image/jpeg`, cacheable | real — the whole imagery path |
| `test_crop_refuses_objects_outside_the_crop_prefix` | verdicts/manifest are unreachable through the proxy, including via `..` | real — otherwise the proxy reads the whole bucket |
| `test_crop_of_a_missing_object_is_404_not_500` | the 20 no-imagery polygons degrade gracefully | real |
| `test_two_reviewers_get_different_batches` | claiming is atomic through the API | real |
| `test_exhausted_campaign_reports_null_batch` | the UI's completion signal | real |
| `test_reopen_serves_a_held_batch_again` | browser-reload resume returns the same items | real — reload safety |
| `test_reopen_of_a_submitted_batch_is_a_conflict` | 409 so the UI can discard stale local verdicts | real |
| `test_reopen_of_an_unknown_batch_is_404` | unknown batch is not a 500 | shallow |
| `test_submit_persists_and_is_idempotent` | written=True then written=False | real |
| `test_bad_verdict_is_a_400_not_a_500` | store `ValueError` maps to a client error | real |
| `test_progress_tracks_submissions` | progress reflects a completed batch | real |
| `test_index_serves_the_rater` | the UI is served at `/` and contains the `#coord` line, the `#idtxt` polygon id and copy button, the outline `#legend`, the `#verdict_row` (1 2 3) and `#label_row` (Q W E) boxes, and fetches `/api/config` for its buttons (the JS is not run; the button states were checked by screenshot) | shallow |
| `test_iap_identity_is_used_when_present` | a verified IAP assertion sets the reviewer | real |
| `test_client_cannot_override_the_iap_identity` | a supplied name is ignored behind IAP | real — attribution feeds κ and the audit trail, so it must not be typeable |
| `test_claim_is_recorded_under_the_iap_identity` | the verdict JSONL carries the authenticated address, not the client's | real |
| `test_an_unverifiable_assertion_is_rejected` | a forged assertion 401s rather than falling back to the typed name | real — the fallback would otherwise be a bypass |
| `test_supplied_name_is_used_when_there_is_no_iap` | local runs and the offline pack still work | real |
| `test_no_identity_at_all_is_a_403` | no name and no assertion is refused | real |
| `test_me_reports_no_identity_rather_than_failing` | `/api/me` answers before the UI has a name | real — the UI calls it first |
| `test_connect_bills_the_configured_project` | `_connect` opens the bucket with `user_project=$REVIEW_BILLING_PROJECT` (None when unset) | real — the bucket went Requester Pays 2026-10-28 and every call without a billing project 400s; the fake bucket cannot model this, so the test pins the argument |
| `test_config_reports_the_census_vocabulary_by_default` | `/api/config` returns the default name, rts / false / unsure, no census overrides, and one button row (`verdict_row` rts / false / unsure, empty `label_row`) when the env is unset | real — the census is unchanged |
| `test_a_campaign_vocabulary_comes_from_the_environment` | with `REVIEW_VERDICTS=asis,adjust,drop`: `/api/config` reports it, `rts` is a 400, `adjust` is written | real — the mining campaign on :8080 (`data/mining.md` §8) |
| `test_revisit_config_names_the_app_and_its_census_overrides` | with `REVIEW_NAME` and `CENSUS_PREFIX`: `/api/config` reports the name, `unsure`/`false` as census overrides, `verdict_row` rts / false / unsure in the verdict app's order whatever the `REVIEW_VERDICTS` order, and `label_row` asis / adjust / drop | real — keys 1 2 3 mean the same in both apps |
| `test_revisit_items_carry_outlines_coloured_by_the_census_now` | a batch with an outline file: each ring is tagged `target`, its census verdict, or `unreviewed`; the target's `census_verdict` is served | real — the page's colours |
| `test_a_batch_without_an_outline_file_has_no_outlines` | no outline file → no `outlines` key (the page falls back to burned-in crops); `census_verdict` is None for an unreviewed id | real |
| `test_revisit_unsure_and_no_overwrite_the_census_on_submit` | end to end: submit writes the override file, `merge_verdicts` over the census files returns the override, the re-visit record keeps all four verdicts | real — the user-facing promise |
| `test_the_tile_app_serves_its_own_page_and_its_verdicts` | `REVIEW_UNIT=tile`: `/` is `tile.html`, `/api/config` reports select / rework / drop | shallow — the page JS is not run; it was driven by hand in a browser on fake data (2026-12-23) |
| `test_a_tile_item_carries_its_image_and_its_polygons_with_the_census_verdict_now` | an item has `tile_url`, `tile_id`, `win`, `nodata` and its polygons with `inside` and the census verdict now (`unreviewed` when none); the image is served | real — what the page draws as the label |
| `test_a_tile_batch_submits_verdicts_polygon_changes_and_what_was_approved` | end to end: `verdicts` + `changes` + `polygons` → the tile record and the census override | real |
| `test_the_tile_page_drops_a_tile_with_no_rts_left` (8 cases) | the page's own script, run in node: a tile whose RTS are all changed to no / unsure counts as drop, a pressed rework stands, a polygon set back to yes restores the verdict, and an open tile is found | real — skipped where node is missing; drawing and clicks are not covered |
| `test_a_tile_select_that_approves_nothing_is_a_400` | the store's refusal reaches the client as a 400 | real |

### [test_review_merge.py](test_review_merge.py)

`scripts/merge_review_verdicts.py` — pooling verdicts into the verified
inventory plus the agreement statistics (§7–§8). GPU-free, network-free.

| Test | Checks | Strictness |
|---|---|---|
| `test_kappa_matches_a_hand_computed_table` | kappa = 0.4 for a 2×2 with po=0.7, pe=0.5 | real — pins the statistic against a hand computation |
| `test_kappa_is_one_for_perfect_agreement` | identical series → 1.0 | real |
| `test_kappa_is_nan_when_one_label_is_universal` | degenerate case is NaN, not a spurious 1.0 | real — would otherwise flatter the campaign |
| `test_kappa_of_an_empty_sample_is_nan` | no pairs → NaN | shallow |
| `test_replicate_pairs_join_a_replicate_to_its_coverage_verdict` | pairing carries both verdicts and both reviewers | real |
| `test_a_replicate_without_its_coverage_verdict_is_dropped` | unpaired replicates are not counted | real |
| `test_coverage_verdict_wins_over_the_replicate` | precedence rule; `n_reviews`/`reviewers` populated | real — decides what the product says |
| `test_agreement_is_true_when_both_reviewers_match` | agreement flag set | real |
| `test_unreplicated_polygons_have_no_agreement_value` | NaN rather than a fabricated True | real |
| `test_a_stray_id_is_an_error_not_a_silent_drop` | a verdict outside the manifest raises | real — data-integrity guard |
| `test_duplicate_coverage_verdicts_keep_the_latest` | deterministic conflict resolution | real |
| `test_a_partial_campaign_merges_only_what_was_rated` | partial campaigns produce partial products | real — stop-anytime design |
| `test_an_empty_campaign_merges_to_an_empty_frame` | schema preserved when nothing is rated | shallow |
| `test_report_counts_coverage_and_excludes_injected_from_the_total` | denominators exclude injected rows | real — else "% reviewed" is wrong |
| `test_kappa_is_only_computed_across_different_reviewers` | self-agreement is not reported as inter-rater | real — the statistic's meaning |
| `test_report_compares_against_the_2026_07_pass` | drift check against the prior solo ratings | real |
| `test_read_verdicts_reads_every_batch_file` | all batch JSONLs are pooled | real |
| `test_read_verdicts_of_an_empty_campaign_is_an_empty_frame` | empty campaign has a usable schema | shallow |
| `test_duplicate_coverage_verdicts_do_not_inflate_the_pair_count` | joining on a non-unique id must not multiply the agreement sample | real — guards a silent kappa inflation |
| `test_an_override_wins_but_kappa_keeps_the_original_verdict` | a census override is the merged verdict, while the replicate pairs with the original coverage verdict | real — overrides must not move κ |

### [test_unsure_package.py](test_unsure_package.py)

`scripts/build_unsure_package.py` — the self-contained ArcGIS Pro folder for adjudicating `unsure`
polygons (`review_campaign.md` §7.1). Pandas only: no geopandas, GDAL or GCS. `gdalbuildvrt` is faked by
recording its calls; the chip source is a local directory. Mutation-checked (break the serpentine, count
replicates, leak `max_prob`: each fails a test).

| Test | Checks | Strictness |
|---|---|---|
| `test_only_coverage_unsure_polygons_are_selected` | `rts` / `false` are left out | real |
| `test_an_injected_replicate_never_makes_a_polygon_unsure` | a replicate `unsure` on a coverage `rts` is ignored | real — else the package disagrees with the merged inventory |
| `test_a_later_coverage_verdict_replaces_an_earlier_unsure` | latest coverage verdict wins | real |
| `test_already_issued_ids_are_excluded` | `--exclude` drops issued ids | real — what makes re-runs incremental |
| `test_an_empty_campaign_selects_nothing` | no verdicts → empty list | shallow |
| `test_order_walks_the_grid_in_a_serpentine` | row 0 west→east, row 1 east→west, from shuffled input | real |
| `test_order_breaks_ties_on_rts_id_whatever_the_input_order` | same-cell polygons order deterministically | real |
| `test_a_shared_chip_is_listed_once_in_the_first_polygons_region` | a chip two polygons touch is assigned to one region only | real |
| `test_a_polygon_with_no_tile_ids_contributes_no_chips` | empty `tile_ids` adds nothing | shallow |
| `test_the_layer_carries_no_blinded_column` | exact column list (no verdict field either); `max_prob`, `conf_class`, `batch_id`, `reviewer` never reach the layer; `no_planet` flagged | real — the blinding rule, against a literal list not the constant |
| `test_no_layer_field_is_a_reserved_sql_word` | no field named `order` | shallow — a regression pin for an ArcGIS quirk |
| `test_fetch_copies_missing_chips_and_reports_what_it_cannot_find` | missing chips are returned; no `.partial` left behind | real |
| `test_fetch_does_not_recopy_a_chip_that_is_already_there` | resume skips existing chips | real |
| `test_vrts_use_relative_paths_and_zero_nodata` | members are relative to each VRT's own dir; `-srcnodata 0 -vrtnodata 0`; top VRT lists the regional ones | real — absolute paths would break the folder when moved |
| `test_the_zip_keeps_the_folder_and_the_paths_relative` | archive paths start at the package folder | real |

### [test_diag_fp_census.py](test_diag_fp_census.py)

`scripts/diag_fp_census.py` — cgm Phase 0.1/0.2: where the census false positives sit, and how many a tile-level gate could remove. Synthetic polygons built in EPSG:3857 metres and converted to lon/lat, so the projected-window logic is tested exactly. Network-free; the split-assignment test needs geopandas and is skipped without it.

| Test | Checks | Strictness |
|---|---|---|
| `test_tile_half_is_half_a_512px_web_mercator_tile` | `TILE_HALF_M` ≈ 1,223 m (256 px × 4.7773 m) | shallow — pins the constant |
| `test_removable_bounds_flag_neighbours_inside_the_projected_window` | a rts at 1,100 m and an unsure at 1,200 m are in the window; an unreviewed one at 1,300 m is not; a polygon 50 km away is alone | real |
| `test_the_window_is_square_not_circular` | a rts at the (1,200, 1,200) corner counts (1,697 m apart); one at 1,250 m on-axis does not | real — a circular test would silently give a different removable share |
| `test_removable_bounds_are_ordered_and_separate_unreviewed_neighbours` | lower 1/3, upper 2/3 on a hand-built case; lower ≤ upper | real — the gate decision rests on this bracket |
| `test_rate_table_false_rate_excludes_unsure_and_shares_sum_to_one` | false rate 1/4 and 3/4 with unsure ignored; shares of all false sum to 1 | real |
| `test_rate_table_shares_use_all_false_even_when_a_group_key_is_missing` | a NaN group key (centroid outside every region) must not shrink the denominator: share 0.5, not 1.0 | real — the first run overstated the top-5-region share (62% vs 58%) this way |
| `test_confidence_profile_precision_and_auroc` | precision at a cut, false kept, AUROC 0.8 on a hand-counted 16-of-20 case, unsure excluded | real — pins the baseline a tile gate must beat |
| `test_bands_are_left_closed` | 0.65 opens its band; 1.0 lands in the top band, not NaN | real — a right-closed band would move every boundary polygon |
| `test_assign_split_maps_regions_through_splits_yaml` | train / val_realistic / unassigned from region polygons and `splits.yaml` | real — skipped without geopandas |

### [test_cgm.py](test_cgm.py)

The `cgm` tile existence gate (`docs/cgm.md`, `training/training.md` §3.4): `gate_logits`, `ExistenceGate`, `build_model` with `model.cgm`, `tile_targets` / `tile_existence_loss`, the train/validate wiring in `scripts/train.py`, and the shipped screen configs. CPU; resnet18 at 64 px except the last test (EfficientNet-B5 at 512 px, `pretrained=False`).

| Test | Checks | Strictness |
|---|---|---|
| `test_no_cgm_key_builds_the_plain_model` | no `model.cgm` → plain `smp.UnetPlusPlus`, no classification head, no head keys in `state_dict` | real — the default-off guarantee for M1.0 and every existing config |
| `test_cgm_model_contract` | `(B,1,H,W)` logits, `(B,1)` tile logit, `.encoder` / `.segmentation_head[0].bias` delegated, `last_tile_logit` not in `state_dict` | real |
| `test_cgm_inner_model_has_the_plain_architecture` | inner model has the plain model's tensor names and shapes; encoder init equal at the same seed | real — documents that the decoder init differs (smp draws the head first) |
| `test_cgm_head_trains_with_the_decoder_and_survives_freeze` | `freeze_backbone` leaves the head trainable; the head is in the `decoder` param group, not `backbone` | real |
| `test_cgm_pooling_is_passed_to_smp` (×2) | `max` / `avg` reach the head's pool layer | shallow |
| `test_cgm_rejects_unsupported_combinations` (×2) | FPN, `chan_attn` → `ValueError` | shallow |
| `test_gate_logits_equals_logit_of_product` | float64 reference `logit(σ(d)σ(z))` | real |
| `test_gate_logits_finite_values_and_grads_at_extremes` (fp32, bf16) | ±100 logits: finite output and finite gradients, float32 out | real — guards the `torch.where` NaN-gradient trap |
| `test_gate_never_raises_the_dense_probability` | gated ≤ dense for any `z` | real |
| `test_neutral_start_gate_is_open_and_input_independent` | init `z` = 3 for any input; gated = `logit(σ(d)σ(3))`; pixel ranking unchanged | real |
| `test_tile_targets_rule` | 0 → 0, ≥ 50 → 1, 1–49 dropped, ignore pixels not counted | real |
| `test_tile_loss_matches_bce_on_kept_tiles` | equals BCE over kept tiles; dropped tile gets zero gradient | real |
| `test_tile_loss_is_zero_when_no_tile_is_kept` | 0, not NaN, zero gradient | real |
| `test_train_one_epoch_adds_the_tile_loss_only_when_enabled` (×2) | with `cgm_cfg`: finite `train_tile_loss`, the head moves; without: no key | real |
| `test_validate_reports_tile_loss_only_when_enabled` (×2) | `val_tile_loss` only with `model.cgm`; `val_loss` always | real |
| `test_package_round_trip_reproduces_logits` | save → rebuild with `pretrained=False` → strict load → same logits | real — what `predictor.load_deployment_package` does |
| `test_cgm_configs_differ_from_their_control_only_in_cgm` (×2) | `cgm_{max,avg}_seed42` pass `validate_training_config` and equal `aug_trivialaugment_deploy` except `model.cgm` and the run name | real — enforces the pair rule |
| `test_real_recipe_forward` | the configured EffB5 + NDVI model: `(1,1,512,512)` logits, 513-parameter head | real |

---

### [test_tile_filter.py](test_tile_filter.py)

`tile_filter`, the tile existence filter (`docs/tile_filter.md`): what differs from `cgm`. CPU; resnet18 at 64 px.

| Test | Checks | Strictness |
|---|---|---|
| `test_the_output_is_the_dense_map_and_the_tile_logit_is_kept` | the output equals the inner model's dense logits; `last_tile_logit` equals its tile logit and is not in `state_dict` | real |
| `test_the_dense_loss_does_not_reach_the_head_and_the_tile_loss_does_not_reach_the_decoder` | gradients of each output: the head and the decoder are apart, the encoder is shared | real — the difference from `cgm` |
| `test_train_and_validate_use_the_tile_loss` | finite tile loss in training and validation, the head moves | real |
| `test_cgm_and_tile_filter_exclude_each_other` | both blocks, or FPN with `tile_filter` → `ValueError` | shallow |
| `test_tile_filter_configs_differ_from_their_control_only_in_tile_filter` (×2) | `tile_filter_{max,avg}_seed42` equal `aug_trivialaugment_deploy_g4_seed42` except `model.tile_filter` and the run name | real |

### [test_eval_cgm.py](test_eval_cgm.py)

`scripts/eval_cgm.py` — the scoring of the `cgm` test (`docs/cgm.md` §6): the E2 polygons, the E2 AUROC, the control's operating point, matched recall, the screen and the equal-treatment report; and the gate check of §8.2. Hand-made tables and geometries, and for the gate check a small resnet18 on the CPU; no GPU and no network.

| Test | Checks | Strictness |
|---|---|---|
| `test_centred_window_is_on_the_tile_grid_and_centred_on_the_outline` | a 512 px window that starts on a pixel of the tile grid and whose centre is within half a pixel of the outline's centre | real |
| `test_e2_polygons_keep_the_firm_verdicts_of_the_val_regions` | a train-region polygon and an `unsure` one are left out; each kept polygon has its window; an outline wider than the window is marked clipped | real — defines the E2 set |
| `test_inside_mask_counts_touched_pixels_and_keeps_a_sliver` | a box over 20 x 10 pixels gives exactly those pixels; a sliver a fifth of a pixel wide still has one pixel | real — a polygon with no pixel would have no score |
| `test_auroc_counts_pairs_and_gives_a_tie_half` | hand-counted pairs; a tie counts half; one class only → NaN | real |
| `test_e2_figures_read_the_primary_region_and_same_region_pairs` | the primary region's AUROC, each region's, the pair-weighted within-region figure, the pooled figure, and the count of polygons with no score | real — the primary metric of the test |
| `test_hard_val_regions_need_the_false_rate_and_the_count` | exactly 90% false counts, 85% does not, 19 polygons are too few | real |
| `test_tuned_point_is_the_best_f1_above_the_pixel_precision_floor` | the best F1 below the precision floor is passed over; no cell above the floor → error | real — the rule of `tune_object_operating_point.py` |
| `test_at_recall_reads_the_highest_threshold_that_reaches_the_control_recall` | recall that does not fall evenly with the threshold; recall equal to the control's counts; no threshold reaches it → `None` | real — every E1 figure is read here |
| `test_screen_needs_both_gains_and_the_right_signs` | σ over three seeds; the E2 target from the spread and from the fixed floor; too small a gain, the wrong sign and an arm that never reaches the control's recall all fail | real — the pre-registered screen |
| `test_equal_treatment_reads_the_arm_where_it_keeps_as_many_real_polygons` | the arm's threshold keeps as many real polygons as the control; a hard-region RTS that the arm loses and the control keeps is listed by `rts_id` | real |
| `test_gate_summary_counts_low_gates_by_tile_kind` | gate values below 0.5 and below 0.1 are counted apart for tiles with and without RTS pixels; a positive tile under 50 px is counted as skipped by the tile loss; no tile of a kind → empty quantiles | real |
| `test_gate_pass_reads_the_output_with_and_without_the_gate` (×3; `tile_filter`: the output and the tile score) | with `cgm`: the metrics of the output equal those of the model's own forward; the metrics before the gate equal those of the dense logits; the metrics with the gate open on the positive tiles equal those of the dense logits on the tiles with RTS pixels and the gated logits on the others; the three PR-AUC values differ; each tile's gate value is σ(z). Without `cgm`: only the output, no tile rows | real — it fails when the dense and the gated logits are swapped and when the tile selection is inverted (both tried); skipped where torch is missing |

Not covered: `score` (it runs a model and reads the imagery bucket), `e1_rows` (object counts on the cached probability maps, through `evaluate_grid`), the two report commands and the `gate` command around `gate_pass` (checkpoint and validation loader); they are checked by the real run on the training VM, `score` first with `--limit`.

---

### [test_mining.py](test_mining.py)

`data/mining.py` — the shared rules that turn census verdicts into tiles (`data/mining.md`). Synthetic polygons on the z15 grid; GPU-free, network-free.

| Test | Checks | Strictness |
|---|---|---|
| `test_geohash_reproduces_d1_tile_ids` | geohash-12 of two D1.0 centroids equals their Tile_IDs | real — mined ids follow data.md §3.2 |
| `test_window_bounds_sit_on_the_z15_pixel_grid` | a real D1.0 tile edge is a whole pixel from WORLD_MIN; windows are 512 px | real — `read_tile` reads without resampling |
| `test_candidate_windows_contain_the_seed_with_margin` | every candidate holds the seed bbox with ≥ `margin_px` | real |
| `test_a_seed_too_large_for_one_window_has_no_candidates` | a seed wider than 512 − 2·margin gets none | real |
| `test_negative_window_excludes_open_and_rts_polygons` | a hard-negative window avoids nearby rts and unreviewed polygons | real — rule 2 |
| `test_negative_seed_without_a_pure_window_is_not_placed` | an unsure polygon closer than the margin leaves the seed unplaced | real |
| `test_a_seed_inside_an_accepted_window_joins_it` | the second seed joins; one window | real |
| `test_positive_windows_never_overlap` | two nearby positive seeds get windows with no shared area | real — a tile is reviewed once and a hand-drawn shape belongs to one tile (§4, §8) |
| `test_a_negative_window_may_overlap_a_positive_one_up_to_the_iou_cap` | a positive–negative pair still overlaps, by IoU ≤ 0.25 | real — the stricter rule is for positive pairs only |
| `test_uncovered_windows_and_taken_tile_ids_are_skipped` | `covered` and `taken_ids` rule windows out | real |
| `test_a_staged_tile_id_carries_the_imagery_year_and_a_bare_id_is_2024` | `staged_tile_id` appends `_<year>`; `taken_windows` returns only the pool's windows of that year, a bare id counting as 2024 | real — the same ground in another year is a different tile |
| `test_placement_is_deterministic` | same input, same windows | real |
| `test_a_rerun_keeps_every_earlier_window` | `fixed` windows keep tile_id and origin; earlier seeds join them; new windows respect the IoU cap against them | real — append-only (§10) |
| `test_region_of_points_falls_back_to_none` | inside → region name, outside → `none` | real |
| `test_heldout_is_decided_by_footprint` | a window grazing a held-out region counts as touching it | real — leakage guard (§9) |
| `test_false_rate_pools_small_regions` | < 20 decided → pooled rate, also for unseen regions | real |
| `test_priority_fills_unrepresented_regions_first_and_interleaves` | v = (1+fr)/(1+N+k) puts B (no positives) before A, lowest max_prob first | real — §6 |
| `test_false_rate_doubles_a_regions_share` | fr = 1 vs 0 → 4 vs 2 of the top 6 | real |
| `test_asis_polygon_is_one_in_the_core_and_ignore_on_the_ring` | ring-width formula; 1 only inside the eroded core, 255 at the outline | real — §5 |
| `test_anything_that_may_be_rts_without_a_usable_outline_is_ignore[...]` (6 cases) | uncategorised, drop, adjust without edit, unsure, unreviewed, disputed → 255, never 1 | real |
| `test_rts_cut_by_the_window_edge_is_ignore` | a cut asis polygon is 255 | real — partial-target rule |
| `test_false_polygon_is_background` | false → 0 | real |
| `test_a_core_under_ten_pixels_makes_the_polygon_ignore` | a tiny asis polygon → 255 | real |
| `test_ignore_wins_over_a_neighbours_core` | an unsure ring overwrites the next asis core | real — paint order |
| `test_adjusted_polygon_is_labelled_as_drawn` | an edit replaces the outline, with no ring | real |
| `test_an_edit_that_leaves_the_window_falls_back_to_ignore` | a value-1 edit crossing the edge → 255 | real |
| `test_census_status_marks_disputes_and_unreviewed` | replicate disagreement → `disputed`; no verdict → `unreviewed` | real |
| `test_census_parity_requires_one_coverage_verdict_per_item_of_every_done_batch` | counts match the done batches; a missing coverage verdict names its batch | real — the gate against the VM's record (§12) |
| `test_census_parity_accepts_an_override_and_counts_its_verdict` | an override is not a duplicate; the verdict counts use it and the snapshot hash changes | real — otherwise the first override would block selection |

### [test_build_revisit_outlines.py](test_build_revisit_outlines.py)

`scripts/build_revisit_outlines.py` — outline geometry for the positive re-visit app (`data/mining.md` §8).

| Test | Checks | Strictness |
|---|---|---|
| `test_a_ring_lands_at_its_place_in_the_crop` | 0–1 crop coordinates with y down, as `render_crop` maps the crop to the image | real — a wrong axis draws every outline in the wrong place |
| `test_a_batch_outlines_the_target_and_its_neighbours_in_both_views` | tight and wide views hold the polygons whose bbox meets them, target included | real |

### [test_build_tile_review.py](test_build_tile_review.py)

`scripts/build_tile_review.py` — the image frame and outline entry of a tile under per-tile review (`data/mining.md` §8.1). Geometry only; the image read needs torch and the quads.

| Test | Checks | Strictness |
|---|---|---|
| `test_the_image_is_the_tile_plus_a_margin_on_the_pixel_grid` | the view is the window grown by 64 px on every side, 640 px across | real — read without resampling |
| `test_an_entry_says_where_the_tile_is_and_which_polygons_lie_wholly_inside_it` | `win` in image coordinates; `inside` 1 only for a polygon wholly in the tile; a polygon outside the image is left out | real — `inside` decides 1 against 255 on the page |
| `test_rings_are_image_coordinates_with_y_down` | a polygon at the tile's lower-left corner lands at the image's lower left | real — a wrong axis draws every label in the wrong place |

### [test_mine_select.py](test_mine_select.py)

`scripts/mine_select.py` — census → windows, tile review queue, cross check, report (`data/mining.md` §3–§7, §9, §10, §12). Synthetic census and three regions; GPU-free, network-free.

| Test | Checks | Strictness |
|---|---|---|
| `test_windows_touching_a_held_out_region_go_to_the_held_out_root` | root = held-out exactly when the footprint touches a val/test region | real — leakage guard |
| `test_the_queue_holds_each_positive_tile_once_and_the_unrepresented_region_first` | one row per positive tile, its id the tile's plan rank; order by region priority; negatives are not queued; context columns present | real |
| `test_a_tile_a_root_already_holds_is_not_queued_again` | a positive window staged for this year leaves the queue | real |
| `test_a_restart_keeps_staged_and_negative_windows_and_places_the_other_positives_anew` | `restart_positives`: staged positives and negatives keep their windows; an unstaged positive that overlapped is placed again without overlap and is queued | real — the one-time switch of plan lineage (§10) |
| `test_known_slumps_block_negatives_and_are_reported` | false on a known slump → listed, no window; rts on one → confirmation; negatives avoid known slumps | real — §7 |
| `test_a_rerun_on_a_larger_census_keeps_every_earlier_window` | `previous=` keeps every tile_id, origin and rank; newly decided polygons get windows; the queue holds positive tiles only | real — append-only; a tile's number is its rank |
| `test_an_earlier_negative_window_that_is_no_longer_pure_is_retired` | a fixed negative window whose seed became `disputed` is inactive, reason `impure` | real |
| `test_a_polygon_touching_a_negative_window_edge_does_not_retire_it` | an edge contact (no pixel inside) leaves the window active | real — found on the live census: 29 grid-aligned polygons touch negative windows |
| `test_a_window_is_taken_only_by_a_pool_tile_of_the_same_imagery_year` | a pool tile at the same centre blocks the window when it is `_2025`, not when it is a bare (2024) id | real |
| `test_selection_is_deterministic` | 60 random polygons → identical tiles and queue | real |
| `test_main_writes_the_plan_and_records_the_census` | end to end through files: tiles.gpkg (EPSG:3857), queue order, census record in report.json; the report names the `source`, never a data id | real |
| `test_main_stops_when_the_census_does_not_match_the_vm_record` | a batch file missing a coverage verdict stops the run, naming the batch | real |

### [test_mine_stage.py](test_mine_stage.py)

`scripts/mine_stage.py` — plan + review verdicts + edits → one staged subset (`data/mining.md` §5, §8, §9, §10, §12; `versions.yaml` SCHEME 4). Imagery faked; GPU-free, network-free, torch-free.

| Test | Checks | Strictness |
|---|---|---|
| `test_stage_writes_one_kind_into_main_and_holdout_laid_out_like_d1` | `<subset>/main` and `<subset>/holdout`; RGB 3×uint8, EXTRA 1×float32, EPSG:3857 at 4.777 m; Tile_ID = geohash of the centroid + `_2025`; `Version` = the subset name; counts | real |
| `test_negatives_are_staged_as_their_own_subset_without_label_files` | `--kind negative` writes only negatives, no label dir, no positive subset, no adjust list | real |
| `test_positive_labels_follow_categories_and_edits` | an edited polygon is labelled as drawn; `category` and `UIDs` provenance | real |
| `test_pixels_are_read_in_bounded_batches` | `batched_map` hands the pool at most `batch` windows at a time and keeps the order | real — an unbounded `ex.map` ran the 7 GB ops VM out of memory |
| `test_ground_outside_the_reviewed_views_is_ignore` | a 20 px asis polygon judged on a 1.5 km view: inside the view the tile is background and label, outside it no 0 remains | real — the tile is wider than what the reviewer saw (§5) |
| `test_unedited_adjust_polygons_go_to_the_adjust_list_and_are_not_staged` | adjust without edit → adjust_list.gpkg, tile skipped as `few_ones` | real — §8 |
| `test_a_window_with_missing_imagery_is_dropped` | one NoData pixel drops the tile | real |
| `test_staging_reports_drift_against_the_lineage_stats` | per-channel mean shift in σ of the fixed stats | real — §11 |
| `test_bad_edits_fail_loudly` | value ∉ {1, 255} or a non-rts id → `ValueError` | real |
| `test_an_increment_holds_only_windows_no_earlier_subset_of_that_year_staged` | a window the pool holds as `_2025` is skipped and counted `already_staged`; the same window as a bare id or `_2023` is not | real — a later freeze holds only new tiles |
| `test_an_existing_subset_folder_is_never_overwritten` | staging into an existing subset folder → `FileExistsError` | real |
| `test_version_json_records_the_freeze` | subset name, folder, snapshot hashes, counts; no data id | real |
| `test_staging_takes_only_a_name_the_registry_holds_open_for_this_census` | `check_registered`: unregistered, frozen (has `sha256`), another source, a name whose kind is not `--kind`, or a `heldout_from` that is not where the pool's splits come from → `ValueError` | real |
| `test_only_a_selected_or_redrawn_tile_is_staged` | per-tile review: `select` is staged; `rework`, `drop` and unreviewed are skipped and counted; a `rework` goes to the rework list | real — nothing reaches training without a tile verdict (§8.1) |
| `test_a_selected_tile_labels_only_the_polygons_the_reviewer_saw_as_rts` | a census `rts` the tile record does not list is 255; the background is 0 to the corners | real — the first round alone never makes a 1 (§1) |
| `test_a_rework_tile_waits_in_the_rework_list_with_a_draft_label` | `rework_list.gpkg`: `windows` with `done` 0; draft `labels` give 1 only to polygons the reviewer saw as RTS | real |
| `test_a_redrawn_tile_is_staged_exactly_as_drawn` | a done window: 1 and 255 as drawn (255 wins), category `reworked`; a window not marked done stays in the list | real |
| `test_bad_redrawn_labels_fail_loudly` | a value outside {1, 255}, or a done window the plan lacks → `ValueError` | real |
| `test_tile_reviews_come_from_the_campaign_records` | `tile_reviews_from`: verdict + approved ids per tile; a replicate disagreement leaves the tile unreviewed; a record whose `tile_id` is not the plan's window of that number is refused | real — verdicts of another plan lineage must not land on other tiles |

The real imagery path (`inference.tiles` readers, Requester Pays, the S2 bucket rewrite) is not unit-tested; it was smoke-run on 3 live 2025 windows on 2026-11-20.

### [test_check_versions.py](test_check_versions.py)

`scripts/check_versions.py` — keeps `versions.yaml` (the data/model/epoch version SSoT) honest. Synthetic repos under `tmp_path`, GPU-free, network-free.

| Test | Checks | Strictness |
|---|---|---|
| `test_real_repo_is_clean` | the checked-in registry, configs, docs and code all agree — fails the day someone writes a retired name in a doc or points `baseline.yaml` at another root | real |
| `test_good_registry_is_clean` | a minimal valid registry produces no problems | real |
| `test_integrity_rejects[...]` (11 cases) | duplicate id, malformed data/model id, rejected without verdict, no/two deployed-or-current, dangling `data`, cross-kind `parent`, epoch naming a non-model, retired name → unknown id, invalid status — each fails with its own message | real |
| `test_candidate_status_is_allowed` | a data entry with status `candidate` (staged, under evaluation) passes and does not count as `current` | real |
| `test_doc_pointer_must_exist` | an entry's `doc` path must exist | real |
| `test_config_data_version_must_be_a_data_id` | only the config with `data.version: '1.0'` is flagged; `D1.0` and configs with no version pass | real |
| `test_baseline_roots_must_sit_under_current_data_root` | exactly the one baseline path under a different bucket is flagged | real |
| `test_version_json_must_match_registry` | `data/version.json` version and gcs_root must equal the registry entry | real |
| `test_unknown_id_mentioned_in_prose_is_flagged` | an unregistered id in a doc is reported with file:line; known ids are not | real |
| `test_retired_name_flagged_as_bare_word` | a retired name used bare, in a doc or a docstring, is flagged with its replacement id | real |
| `test_legacy_names_inside_paths_and_filenames_are_left_alone` | `training/v1.0`, `docs/v1.0_qc.md`, `v1_1_seed42.yaml`, `RTS_MODEL_V21`, branch `v2.1-pretraining`, `v1.0.3` are not flagged | real |
| `test_history_and_run_configs_are_not_scanned` | `docs/archive/`, `docs/superpowers/` and `configs/` comments are exempt | real |
| `test_registry_with_subsets_is_clean` | D1.0 as a one-subset list plus a candidate D4.0 with an unhashed subset passes | real |
| `test_data_root_comes_from_the_splits_subset` | `baseline.yaml` and `data/version.json` are checked against the splits subset's folder | real |
| `test_subset_rules_reject[...]` (9 cases) | unregistered subset, duplicate, bad name, no splits subset, `heldout_from` wrong or missing, bad hash, an unhashed subset under a non-candidate id, two ids of one MAJOR with different splits subsets | real |
| `test_virtualenvs_are_not_scanned` | files under a `.venv` are skipped | real — a gitignored venv made the real-repo test fail on 25 third-party hits |

The legacy-name check is regex-based, so it is deliberately blind to a retired name that appears inside a longer token; that is the design (physical paths keep their legacy label and are looked up through each entry's `physical` field), not a gap.

### [test_render_contact_sheets.py](test_render_contact_sheets.py)

`scripts/render_contact_sheets.py` — the look-by-eye pages of a staged subset's positives (`data/mining.md` §12). Synthetic 64 px tiles; GPU-free, network-free. Whether a page is legible is not testable: the first real pages (379 positives, 2 pages) were looked at on 2026-12-22.

| Test | Checks | Strictness |
|---|---|---|
| `test_a_thumbnail_outlines_ones_and_darkens_ignore` | the edge of a label-1 region is the outline colour, its interior and the background keep the imagery, ignore is darkened | real |
| `test_every_positive_of_both_roots_is_on_a_page_and_in_the_index` | positives of `main` and `holdout` are numbered in region order, negatives left out; page files, page size and `index.csv` (8 columns) | real |

### [test_subset_hash.py](test_subset_hash.py)

`scripts/subset_hash.py` — the freeze hash of a staged subset (`versions.yaml` SCHEME 4). Synthetic listings; no bucket, no network. The `gcloud` listing itself is not unit-tested; it was run on the D1.0 folder on 2026-12-22 (24,053 files).

| Test | Checks | Strictness |
|---|---|---|
| `test_hash_ignores_listing_order_and_unhashed_files` | order, `EXTRA/`, backup files, label variants and `qc/` do not change the hash | real |
| `test_hash_changes_when_a_label_or_the_tile_list_changes` | a changed label checksum or an added tile changes it | real — a hash of `metadata.csv` alone would miss a rewritten label |
| `test_main_and_holdout_folders_of_a_mined_subset_are_hashed` | files under `main/` and `holdout/` count; `version.json` and `EXTRA/` do not | real |

## Coverage gaps (known)

Deliberately deferred — most are better caught by Tier 2 against real data than by more synthetic fixtures. Don't close these by adding fake tests; address them when real data lands or when a bug motivates it.

1. **`scripts/create_splits.py` constraint solver** — no test for ecoregion-diversity, test-positive-minimum, or drift-tolerance enforcement. Would need a synthetic GeoJSON + metadata combination. Close this when the solver misbehaves on real domain regions.
2. **Augmentation pipeline behavior** — `test_dataset.py` uses `build_eval_transforms()` (no-op). Bugs in `build_train_transforms()` aren't caught by pytest. Caught instead by `scripts/check_data.py` previews (Tier 2).
3. **Normalization-through-dataset** — `RTSDataset` currently only runs against the "zero mean, unit std" fallback in tests. The full path (load JSON → `stats_to_arrays` → subtract/divide in `__getitem__`) isn't tested end-to-end.
4. **`BalancedBatchSampler.__len__`** — the integer returned is not asserted to match the number of batches actually yielded. If DataLoader relies on `__len__`, an off-by-one would slip through.
5. **Error paths on corrupted rasters** — unreadable GeoTIFF, wrong CRS, size mismatch between RGB/label/EXTRA. All raise somewhere in `RTSDataset` but no test exercises those branches.
6. **Numerical edge cases in Welford** — single distribution, realistic scale. No adversarial `1e10 + 1e-10` test for catastrophic cancellation. Fine for imagery in practice.
7. **Malformed metadata** — missing column, bad `TrainClass`, duplicate `Tile_id`. `load_metadata()` has the guards but they're not exercised.
8. **Object-scorecard real-data execution (Tier 2)** — `test_object_scorecard.py` covers all report-only *logic* on synthetic arrays, but the GPU/real-data runs are not in pytest: (a) `score_insample_train.py` `_build_cache` (ensemble inference over the train sample → `*_probs.npz`) is exercised only on the L4 VM; (b) `probe_change_signal.py` needs an L4-built `*_change.npz` (|ΔNDVI| over the 2024−2023 train year-pair for the val tiles) — its construction is imagery-layout-dependent and not yet written; (c) parity of the scorecard's aggregate against the frozen Finding-K numbers is a Tier-2 check on the real val/test caches.
9. **Job-machine shell scripts** — `computing/create_train_vm.sh`, `train_vm_startup.sh`,
   `train_wave.sh`, `run_in_train_image.sh`, `create_inference_fleet.sh` and the resume/archive branches of
   `scripts/run_gpu_pool.sh` have no tests; they are syntax-checked (`bash -n`) and verified by the
   live drills in `computing/gpu_operations.md` (preemption, wave end, a 1-VM MIG on a scratch base).
   `gpu_watcher.py`'s `gcloud`/GCS layer is likewise covered only by read-only live runs.
10. **Stage tests write the repo's `interannual_inference/PROGRESS.md`** — `run_stage.run` calls
    `refresh_progress`, which rewrites the tracked file's timestamp, breaking convention 7. Restore
    the file after a local run until the path is taken from the config.

---

## Conventions for adding tests

1. **Name the file after the module under test**: `test_<module>.py` (no `test_utils_config.py` for multi-module tests — split them).
2. **One assertion concern per test function.** If you need to check five things, write five tests; small focused failures are easier to diagnose than one big test that says "something broke."
3. **Use the `synthetic_dataset` fixture** when you need a real on-disk dataset. Don't manufacture paths by hand in each test.
4. **Tests must be GPU-free and GCS-free.** Anything needing a real bucket goes in a Tier 2 script, not pytest.
5. **Prefer `pytest.raises(ErrType, match="…")` over `except: pass`** — assert that the error message mentions the relevant identifier.
6. **Seed RNGs** for any randomized test (`np.random.default_rng(42)`, `random.Random(seed)`). Never leave test outcomes dependent on unseeded randomness.
7. **No network, no sleep, no disk writes outside `tmp_path`.** pytest's `tmp_path` fixture cleans up; `Path.cwd()` writes do not.
8. **Update this file**:
   - Add your test to the relevant inventory table above with a strictness rating.
   - If you knowingly leave something untested, add it to "Coverage gaps".
   - If you added a new fixture, document it in the Fixtures table.

---

## Dev log

- 2026-12-30 — `tile_filter` (`docs/tile_filter.md`): new `test_tile_filter.py` (6); `test_train_smoke_with_cgm` is now `test_train_smoke_with_tile_head` and `test_gate_pass_reads_the_output_with_and_without_the_gate` has a third case, both for the new block. Written with the code, before any run.
- 2026-12-29 — Watcher, no-capacity count: `+1` in `test_gpu_watcher.py` (`waits_to_start`). In the first stockout after a preemption (2026-12-28) a second loop also tried to start `rts-train`; one watcher pass saw the VM in the middle of that start, not `TERMINATED`, and began its count again, so the alert came 4.3 h after the preemption and not 3 h after it. The count now runs in every state but RUNNING. The condition was inline in `main()`, which no test reaches, so it became a function. Written after the fault was seen in `state.json` and the watcher's log. Green: 25 passed in the file on the PC (`rts_dataset`).
- 2026-12-28 — Gate check, third reading (`docs/cgm.md` §8.2, changed before any `cgm` checkpoint was evaluated): `gate_pass` also gives the metrics with the gate open on the positive tiles. `test_gate_pass_reads_the_output_and_the_dense_output_before_the_gate` is now `test_gate_pass_reads_the_output_with_and_without_the_gate` and checks that reading too; no test was added. Green: 13 passed in `test_eval_cgm.py` on the PC in the venv with torch, and it failed with the tile selection inverted.
- 2026-12-28 — Gate check of the `cgm` test (`docs/cgm.md` §8.2): `+3` in `test_eval_cgm.py` (`gate_summary`, `gate_pass` with and without `cgm`), written with the `gate` command and before it ran on any `cgm` checkpoint. Green: 13 passed on the PC in the venv with torch; in `rts_dataset`, which has no torch, 11 passed and 2 were skipped.
- 2026-12-28 — A tile with no RTS left counts as drop (`data/mining.md` §8.1): `+1` in `test_review_app.py` (8 cases), the first test that runs `tile.html`'s script (in node). Clicks, the submit button and the resume were driven by hand in a browser on fake data.
- 2026-12-27 — `cgm` end to end: `+1` in `test_train_smoke.py` (`test_train_smoke_with_cgm`), written before the first `cgm` wave started, while it waited for Spot capacity. Green on the PC in a venv built from `requirements_frozen.txt` (torch 2.11 CPU): 1 passed, and the 24 of `test_cgm.py`. Its MLflow URI comes from `Path.as_uri()`, so unlike the older smoke tests it also runs on Windows.
- 2026-12-27 — G4 re-baseline configs: `+3` in `test_config.py` (`test_g4_rebaseline_configs_are_the_locked_recipe`), written with the configs. Green: 24 passed in the file on the PC (`rts_dataset`).
- 2026-12-27 — Scoring of the `cgm` test (`docs/cgm.md` §6): new `test_eval_cgm.py` (10), written with `scripts/eval_cgm.py` and before any run was scored. Green: 10 passed on the PC (`rts_dataset`).
- 2026-12-23 — Per-tile positive review (`data/mining.md` §8.1): new `test_build_tile_review.py` (3); `+6` in `test_mine_stage.py` (select / rework / redrawn / lineage guard), `+10` in `test_review_store.py` and `+4` in `test_review_app.py` (tile unit), `+2` in `test_mine_select.py` (staged tile leaves the queue, restart), `+1` in `test_mining.py` (positive windows never overlap). The queue tests were rewritten: a queue row is now a tile, not a polygon. Written after the code, not before. Green: 245 passed across the 14 mining, review, claim, versions and config files (geopandas env without torch). The page JS is not run by pytest; it was driven in a browser against the app on fake data — keys, the imagery-gap refusal, a polygon change, submit. Not run: `build_tile_review.py` `main` (needs torch and the quads) and anything on the VM.
- 2026-12-23 — `+1` in `test_mine_stage.py` (`batched_map`), after the first full negative run was killed for memory.
- 2026-12-22 — Contact sheets: new `test_render_contact_sheets.py` (2), written with the script, not before it. Green: 2 passed.
- 2026-12-22 — Unseen ground (`data/mining.md` §5): `+1` in `test_mining.py` (`ignore_unseen`) and `+1` in `test_mine_stage.py` (end to end through staging). Written before the code and seen failing. Green: 46 passed in the two files.
- 2026-12-22 — Subsets (`versions.yaml` SCHEME 4): `+12` in `test_check_versions.py` (subset rules, `.venv` skip — `test_real_repo_is_clean` had been failing on a gitignored venv), new `test_subset_hash.py` (3), `+5` in `test_config.py` (`resolve_subset_roots`), `+1` each in `test_mining.py` and `test_mine_select.py` (year-aware window ids); `test_mine_stage.py` rewritten for one subset per staging (11: `main`/`holdout` folders, `<geohash>_<year>` ids, one kind, increments, no overwrite, the registry guard) — the pool-collision test is gone because a window already staged for that year is now skipped, not an error. Written before the code and seen failing. Green: 112 passed across the versions, hash, config and mining files (geopandas env without torch). Not run here: `test_mlflow_utils.py` (no `mlflow` locally) — `run_summary.json` gained `data_version` and `data_roots`, untested.

- 2026-11-27 — Re-visit buttons in two rows (verdict `1 2 3`, label for RTS `Q W E`): `test_review_app.py` config tests now pin `verdict_row` / `label_row`, and the index test checks both boxes. The key behaviour lives in page JS that pytest does not run; it was checked by headless-Chrome screenshots of a fresh item, a label, a verdict change and its undo, and the verdict app. Green: 188 passed across the review, mining, merge and versions files.
- 2026-11-27 — Positive re-visit app: new `test_build_revisit_outlines.py` (2); `+4` each in `test_review_store.py` (census status, create-only overrides) and `test_review_app.py` (name, live outline colours, write-back end to end); `+1` in `test_review_merge.py` (override wins, kappa keeps the original) and `test_mining.py` (parity accepts an override). Green: 188 passed across the review, mining, merge and versions files in a venv without torch.
- 2026-11-20 — `cgm` build: new `test_cgm.py` (24 tests). One first-draft assertion was wrong, not the code: it expected the `cgm` model's inner UNet++ to match the plain model tensor for tensor at the same seed. The encoder does, but smp builds the classification head before drawing the decoder's init, so the decoder differs like a seed change; the test now pins names, shapes and the encoder only. Green: 96 passed across `test_cgm.py` and the model, loss, freeze, train-helper, package and census files. Full suite on the laptop: the same 36 laptop-only failures in the same six files as before (`docs/cgm.md` §4), none new.
- 2026-11-20 — Review mining, step 1: `+1` in `test_check_versions.py` (`test_candidate_status_is_allowed`). D4.0 is registered as `candidate` before it is staged, so the registry needed a status for "staged, under evaluation" that is neither `current` nor `rejected`. Green: 22 passed.
- 2026-11-20 — Review mining, steps 2–6 (`data/mining.md`): new `test_mining.py` (31), `test_mine_select.py` (9), `test_mine_stage.py` (8); `+1` in `test_splits.py` (train-only roots), `+3` in `test_review_manifest.py` (`--order-col`, `--append`), `+2` each in `test_review_store.py` and `test_review_app.py` (per-campaign vocabulary); `test_index_serves_the_rater` also checks the rater reads `/api/config`. Written before the code and seen failing. The edge-contact test came from running selection on the live census. Run locally in a geopandas env without torch.
- 2026-11-19 — Compute after PDG: new `test_gpu_watcher.py` (24 tests) for `scripts/gpu_watcher.py`, and +3 in `test_interannual_inference.py` for the `infer` stage, which now creates a per-year Spot fleet (`computing/create_inference_fleet.sh`) instead of starting a supervisor on the retired 8×A100 master. The watcher acts on paid machines, so its tests pin both directions — every state that must trigger a start/stop/resize and the neighbouring states that must not (a finished wave, `watcher=off`, a queue not yet readable). `_infer_cmd` refuses while `config.yaml` `fleet:` is empty, because the GPU type is chosen at the 2019 launch. All synthetic/CPU. Green here: 72 passed (24 + 48), plus the 2 Windows-only failures recorded on 2026-09-22. Found, not fixed: stage tests rewrite the tracked `PROGRESS.md` (Coverage gaps #10). Shell scripts untested (gap #9).
- 2026-11-18 — cgm Phase 0: new `test_diag_fp_census.py` (9 tests) for `scripts/diag_fp_census.py`, the census error analysis behind the `cgm` go/no-go. The tile window is a *projected* square (+-1,223 m in EPSG:3857, about 420 m on the ground at 70N), and two tests exist only to keep it that way. A first draft asserted the last band's right edge was 1.0001; pandas rounds interval labels to 3 d.p., so it read 1.0. The band was right and the assertion wrong, so the test now checks that 1.0 lands in the top band. All synthetic/CPU. Green: 9 passed (8 pandas-only, 1 geopandas).
- 2026-11-18 — Version registry: new `test_check_versions.py` (21 tests, 11 of them one parametrized integrity test) for `scripts/check_versions.py`. The test that runs the *real* repo is the point: the renumber (v1.0/v1.1/v2.1/… → `D`/`M` ids in `versions.yaml`) cannot quietly regress, because any new bare legacy name in a doc or docstring fails it. The checker's first run doubled as the audit (188 hits, cleared by a mechanical pass plus hand edits to the ledger). One false positive surfaced, the `v2.1-pretraining` branch name, which is why hyphenated compounds are exempt from the generic names. All synthetic/CPU. Green: 21 passed here; the rest of the suite needs `torch`, absent in this environment.
- 2026-09-28 — Zero was never reserved for NoData: **+4 tests** (`test_build_rgb_chips.py` 10→13, `test_review_crops.py` 23→24). The operator spotted crops striped `NO IMAGERY` over ground that opened complete in QGIS. Planet's 8-bit basemaps clamp deep shadow and dark water to exactly `(0,0,0)` with `alpha=255`; `write_rgb_chip` wrote NoData as 0 as well, so the chip could not say which was which and `render_crop` striped both — pooled over seven sampled quads, **68.8% of striped pixels were valid imagery**. No threshold could have separated them; the ambiguity was in the sentinel. The fix floors valid imagery at 1. The guard that matters is `test_black_imagery_and_absent_imagery_are_written_differently`: one quad, the same `(0,0,0)` in both halves, alpha the only difference — verified red on `clip(rgb, 0, 255)` and green on `clip(rgb, 1, 255)`. The older `test_write_rgb_chip_is_georeferenced_uint8_and_matches_quad_values` could never have caught it: its fixture paints `(10,20,30)`, so the sentinel collision it was blind to never arose. **126 passed** across the nine review/chip/claim files in `rts-infer:v1`. See `post-inference/review_campaign.md` §4.4 and `training/training.md` §4.4.
- 2026-09-23 — Review-app context, neighbours and a claim TTL that never fired: **+22 tests** (`test_review_crops.py` 12→23, new `test_build_review_crops.py` with 11, `test_claim.py` 9→13, `test_build_rgb_chips.py` 6→10, `test_review_app.py` +2). Three of them exist because a fake was too kind. `test_claim.py`'s `_FakeBucket` modelled GCS's create-if-absent atomicity but not its IAM, so nothing could catch that the live review app's runtime identity held `objectCreator` — which grants neither overwrite nor delete. Heartbeats 500'd into a `fetch` with no `.catch` and stale reclaims swallowed their 403 for seven weeks, stranding 18 batches and freezing the campaign's headline claim. The new `_CreateOnlyBucket` reproduces it in four lines. The rest guard the crop archive: `test_resume_skips_a_polygon_that_already_has_crops` pins the rule that let a rebuilt chip mosaic change nothing, `test_context_tiles_cover_the_whole_wide_crop` pins the tile selection that was only ever wide enough for the detection itself, and `test_absent_imagery_is_striped_not_black` pins the reason none of it was noticed — missing pixels rendered as black, which is also what dark water looks like. Green in `rts-infer:v1` (**128 passed** across the nine review/claim/chip files). See `post-inference/review_campaign.md` §4.1, §4.3, §6.2.
- 2026-04-22 — Initial suite: 24 tests across 4 files, all green. Covers Phase 0 data pipeline. See plan for context.
- 2026-04-23 — Phase 1 additions: 81 new tests across 10 files covering models, losses, EMA, scheduler, metrics, checkpointing, freeze/unfreeze, early stopping, MLflow utilities, visualizations, deployment-package guards, and an end-to-end training smoke. Fast suite 105 tests (~12 s), plus the train-smoke at ~130 s. Total 113 tests. All green.
- 2026-06-30 — Object-scorecard instrument (v3 object-improvement plan, Phase 0): +4 `_object_match_detail` tests in `test_metrics.py` (tp/fp/fn parity with the frozen gate path + split/merge/geometry), and new `test_object_scorecard.py` (14 tests) covering `object_detail_counts`, per-region bootstrap CIs, `_geometry_summary`, `build_scorecard` self-check, the region-stratified train sampler, the D2 change-signal probe, and the seed-noise aggregator. All report-only/synthetic; verified green off-VM under a torch stub (real torch on the L4 runs them in the full suite). Tier-2 execution gaps recorded in Coverage gaps #8.
- 2026-07-04 — Minimum Mapping Unit fix (data-v1.1): new `test_gt_mmu_scoring.py` (6 tests) validating `apply_min_mapping_unit` composing through the 255-ignore machinery — sub-MMU GT + correct pred → (0,0,0); real object survives; straddle keeps 1 FP; `build_scorecard` parity self-check holds; pixel counts unmoved + focal loss invariant to logits under the 255 sliver. The primitive itself stays covered by `test_label_cleaning.py`. All synthetic/CPU. Green under real torch (`test_gt_mmu_scoring.py` + `test_label_cleaning.py` + `test_object_scorecard.py` = 28 passed; `test_dataset.py` + `test_metrics.py` = 35 passed).
- 2026-08-12 — Shipped-product-rule scoring: new `test_score_product_rule.py` (14 tests) for `scripts/score_product_rule.py`, which scores the delivered adaptive rule (0.30 contour → `max_prob` → `conf_class`/`rts_class`) on the frozen test cache alongside the ledger-J/K anchors. Concentrates on the failure modes the replication invites: the 1/250 quantisation boundary that makes the 0.65 tier cut `u8 >= 163` rather than the `u8 >= 162` of a raster cut, the 2-px technical floor and its ordering *before* banding, and `load_product_constants` reading `export_south_products.py`'s constants via `ast` (geopandas is absent from the scoring image, so importing it is not an option and retyping the constants would fork the SSoT). Also pins the intentional pixel-count basis change vs `object_counts` (final mask, not pre-filter). All synthetic/CPU. Green in `rts-train:v2` (14 passed).
- 2026-08-28 — Parity gate hardened against composite objects: `test_gcs_parity.py` 21 → **25 tests**. GCS stores **no `md5Hash`** for composite objects — anything `gcloud storage cp` uploads with a parallel composite upload, i.e. the large files — so the MD5-only comparison saw `"" == ""` and passed the biggest objects in the migration on *size alone*. Found by hash-verifying the t65 build before discarding the local SSD copy: three files (171 MB, 216 MB, 3.6 GB) reported no MD5 and were only proved identical via CRC32C. `same_content()` now prefers MD5, falls back to CRC32C, and **reports rather than passes** a pair sharing no checksum — absence of evidence is not agreement. The four new tests pin each branch, including that MD5 still wins when both sides have it. Sampling 400 objects per leg showed 0 % of the STS-copied bulk lacks MD5, so the hole was narrow — but it sat exactly on the hand-uploaded files, which are the ones no transfer service checked. All synthetic/CPU.
- 2026-09-22 — Earth Engine Partner Tier landed on `abruptthawmapping`, so the interannual campaign restarts and three tests pin the config changes it forced. The quad-count reconciliation target moved from one `expect.n_quads: 309100` scalar to a per-year map: delivered counts are genuinely year-dependent (2019 **308,459** delivered vs 309,107 for 2022 — 215 of 2019's 227 missing quads have a missing 4-neighbour and the gaps form orbit-track stripes, i.e. real coverage, not lost deliveries), and at `quad_tolerance: 0.01` a thinner early year would have tripped a guard built to catch *filename* regressions. `stages.expect_quads_for()` still accepts a plain int, because `/opt/rts/RTSmapping_v2` is a live shared checkout. Also in this change but not test-visible: `years` re-sequenced to `[2019, 2020, 2021, 2024, 2022, 2023]` (2022/2023 held behind the QA60 mask bake-off), `accounts` collapsed to one entry (the per-year `accounts.2019` path did not exist on disk, and `adc_for` falls back to `default`, so a run "under rtsmapping" would silently have been yyang — two accounts on one year, which the config's own rule forbids). **Two pre-existing failures are Windows-only and unrelated**: `test_adc_for_year_picks_that_years_account` and `test_s2_export_mounts_the_years_own_credential` assert POSIX literals against `str(Path(p).expanduser())`, which yields `\adc\...` on Windows; both pass on `rts-ops`. Suite: **45 passed, 2 failed (pre-existing, Windows-only)**.
- 2026-08-27 — PDG migration parity gate: new `test_gcs_parity.py` (21 tests) for `scripts/gcs_parity.py`, the check that decides whether the PDG buckets may be deleted. The tool was first written to MD5-sample 200 objects per leg; the test that corrupted one object in twenty exposed why that is worthless here — a 200-object sample over the 41.7M-object `probs/` leg would essentially never touch the bad one. Rewritten as a constant-memory lockstep walk of both lexicographic listings, which is both stronger (every object compared) and simpler (no reservoir, no RNG, no seed flag). The tests pin each failure mode separately — missing at start/middle/end, extra, truncated, corrupt-but-same-size — because they exercise different branches of the three-way merge. All synthetic/CPU. Green in `rts-train:v2` (21 passed); full suite **668 passed, 2 skipped** (620 before the `interannual-campaign` merge landed its 48). Fixed en route: `test_quad_drift.py` hardcoded `REPO = Path("/w")`, so the whole suite failed collection unless the container happened to mount the repo at `/w` — now derived from `__file__` like every other test.
- 2026-10-15 — ArcGIS adjudication package for the review campaign's `unsure` polygons: new `test_unsure_package.py` (15 tests) for `scripts/build_unsure_package.py`. The package goes to a collaborator with only ArcGIS Pro, so the tests pin what they receive: exactly the polygons the merge would call unsure (coverage verdict, latest wins, replicates ignored), none of the blinded columns, each chip in one regional VRT, and relative VRT paths. A first draft of the blinding test compared the output to the `LAYER_COLUMNS` constant — circular, it passed with `max_prob` added to both — so it now asserts a literal list. All synthetic/CPU, pandas only (geopandas and GDAL are absent locally); the GDAL and shapefile steps are **not** exercised by any test. Green: 15 passed, plus `test_review_merge.py` 19 unchanged.
- 2026-07-07 — ArcGIS Pro QC package (Banks Island team review): new `test_build_rgb_chips.py` (5 tests) for `scripts/build_rgb_chips.py`, which generates RGB "underlying tile" context chips for the ArcGIS Pro QC package — only for the tiles a detected RTS polygon references, reusing `inference.tiles.read_tile`. All synthetic/GPU-free. Full suite 356 passed, 1 skipped (pre-existing) + these 5 = 361 green.

## `scripts/verify_frozen_model.py` — not a pytest test

Added 2026-08-28 for the PDG migration gate (`computing/pdg_migration.md` §5 row 3). Checks the
migrated deployment packages against the `model_checkpoint_sha` every production shard manifest
recorded on 2026-07-07, so the anchor is the run that made the delivered map rather than the PDG
copy of it. Operational, not part of the suite: it needs live ADC and reads a live bucket, so it has
no place in a GPU-free offline run. Listed here so nobody adds it to CI looking for missing coverage.
Object-level parity is `scripts/gcs_parity.py`, which *is* covered (`test_gcs_parity.py`, 21 tests).

**A duplication caught and reverted the same day.** I wrote two more verifiers —
`verify_migration_parity.py` (counts + bytes per prefix) and `sample_hash_check.py` (reservoir MD5
sample per leg) — without noticing `gcs_parity.py` already existed and did both, over *every*
object. Worse, `gcs_parity.py`'s own docstring records that the 200-object sample was written first
and rejected, because the test that corrupts 1 object in 20 showed a sample cannot cover a 42 M-object
prefix. Both were deleted and the gate re-measured with `gcs_parity.py`. Checking `scripts/` before
writing a script would have cost a minute.

### [test_export_candidates_geojson.py](test_export_candidates_geojson.py)

`scripts/export_candidates_geojson.py` — candidates + review status as GeoJSON. GPU-free, network-free.

| Test | Checks | Strictness |
|---|---|---|
| `test_status_mapping_and_unverified` | rts/false/unsure map to rts/false_positive/unsure; no verdict → unverified; an injected replicate does not override the coverage verdict | real |
| `test_all_rows_kept_in_4326` | row count preserved, CRS is EPSG:4326, `tile_ids` dropped | real |

### [test_train_tile_filter.py](test_train_tile_filter.py)

`scripts/train_tile_filter.py` — the tile-wise filter trained on the review verdicts (docs/tile_filter.md §7.3). GPU-free, network-free.

| Test | Checks | Strictness |
|---|---|---|
| `test_every_allowed_tile_holds_the_whole_polygon`, `test_small_polygon_moves_and_large_one_stays_centred` | the range of the jitter: polygon 16 px inside, too large = centred; the five scoring tiles stay in the range | real |
| `test_255_outside_the_view_and_in_other_polygons_but_never_on_the_polygon` | what is 255 in a 2025 canvas | real |
| `test_pooling_skips_255_cells_and_keeps_the_polygons_own`, `test_a_skipped_cell_cannot_change_the_score` | the 255 rule reaches the logit | real |
| `test_ndvi_round_trip`, `test_black_water_stays_black_and_only_missing_image_is_filled` | the cache loses no more than 0.005 NDVI; 0 in all bands is an image value | real |
| `test_training_rows_keep_their_distance_in_both_years` | no training sample of 2025 or 2024 within 10 km of a test polygon; *open* never trains | real |
| `test_a_run_trains_scores_and_resumes` | two epochs on the CPU, a stop before scoring, resume, and a finished run is not repeated | smoke |
