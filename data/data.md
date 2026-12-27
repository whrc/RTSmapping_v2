# RTS Segmentation Model v2: Data Specification

## Project Context

**Objective**: Semantic segmentation of Retrogressive Thaw Slumps (RTS) in Arctic satellite imagery for pan-arctic mapping (60-74°N).

---
**Data versioning**: ids are `D<major>.<minor>`; the rule, the list of versions and what each means live in [`versions.yaml`](../versions.yaml) (SSoT).
- Major: Added new training data or significant changes to processing
- Minor: No new training data but changes in existing labels

## 1. Data Sources

### 1.1 Primary Training Data: PlanetScope Basemap

| Attribute | Value |
|-----------|-------|
| Product | Global Quarterly PlanetScope Basemap |
| Temporal window | July–September (growing season) |
| Training year | 2024 composites |
| Inference year | 2025 composites |
| Bands | RGB (3 channels) |
| Resolution | 4.77 m projected (EPSG:3857; Web Mercator zoom 15; constant in projected space). Ground sample = 4.77 × cos(latitude) m: ~1.63 m at 70°N, ~1.32 m at 74°N. |
| Effective GSD | ~10 m (due to mosaic processing) |
| Coverage | Below 74°N only |
| Notes | Proprietary color-correction optimized for CV analytics |


### 1.2 Auxiliary Data Sources

| Source | Resolution | Purpose |
|--------|------------|---------|
| Sentinel-2 | 10 m | Vegetation / burn / spectral indices (NDVI, NBR, Tasselled Cap pair) |
| Google Satellite Embedding | varies | Pretrained feature representation (PCA axes + RTS-prototype cosine similarity) |

The full EXTRA channel layout — group IDs, band indices, total band count — lives in §9 (single source of truth). Other auxiliary sources (ArcticDEM derivatives, NDMI, SAR backscatter, etc.) were considered but not included; see §9 for the deferred-to-a-later-iteration list.

Sentinel-2 is also exported as standalone **RGB(+NIR) imagery** for a separate pure-S2 RTS model (74–84°N where no PlanetScope exists, plus the South) — distinct from the EXTRA channels above. Spec/usage: [`data/s2_rgb_data.md`](s2_rgb_data.md); design: [`docs/s2_extra_data_prep.md`](../docs/s2_extra_data_prep.md).

### 1.3 Secondary Training Data (Optional)

| Source | Resolution | Volume | Use Case |
|--------|------------|--------|----------|
| Maxar (Yang et al. 2023) | 4 m | 900+ images | Cross-sensor generalisation experiments |

**Note**: Sentinel-2, Maxar, and other sensors exhibit domain shift from PlanetScope. Cross-sensor models require separate experimentation.

---

## 2. Label Source and Refinement

### 2.1 Source Dataset
- **ARTS** (Arctic RTS compilation dataset) provides initial polygon locations
- Polygons were manually refined on 2024 PlanetScope imagery
- From D4.0 on, each year's review census adds mined tiles as train-only subsets
  (`versions.yaml` SCHEME 4) — rules in `data/mining.md`

| Category | Count | Notes |
|----------|-------|-------|
| Positive tiles  | TBD | From ARTS polygon refinement |
| Negative tiles  | TBD | From ARTS confirmed negatives + hard negatives |

### 2.2 Labeling Criteria
**Include in label** (AND):
- Visible headwall with cast shadow (visually concaved landscape)
- Barren slump floor (indicates active RTS)
- Clear morphological distinction from surrounding terrain

**Exclude from label** (OR):
- Features too small to show clear diagnostic characteristics at PlanetScope resolution 
- Ambiguous features lacking obvious headwall shadow
- Inactive/stabilized RTS without barren floor
- Long debris tongue or mudflow that is distance from the slump floor (no thawing)

### 2.3 Consistency

HOW TO DEFINE BOUNDARY: enforcing perfect consistency would be exhausting and arguably impossible for gradational geomorphic boundaries. The label boundary always try to follow the visible colour/texture contrast between disturbed and undisturbed ground; where no clear contrast exists, connect the endpoints of the headwall arc with a natural curve. 

PATTERN: made sure the overall morphology read as a collapsed landscape (concaved).

### 2.3 Partial Target Handling

This is critical for training data quality:

| Scenario | Action |
|----------|--------|
| Complete RTS fully within tile | Label as RTS |
| Partial RTS with **both** headwall and floor visible | Label as RTS |
| Partial RTS with **only** floor visible (no headwall in tile) | Ignore Index：255 |
| Partial RTS with **only** headwall visible (no floor in tile) | Ignore Index：255 |


**Rationale**: The model learns that "only barren floor associated with a headwall with shadow is RTS." Overlapping inference tiles ensure partial targets are detected where both features are visible. Use an Ignore Index （255） for pixels that are part of an RTS but lack the diagnostic headwall in that specific tile. This prevents the model from learning conflicting information while maintaining strict detection criteria. This is feature engineering with domain knowledge which especially important when training data is limited.

How to make the decision of whether a partial object should be trained: put the partial object to isolation (masking the adjacent tiles when labelling), if the partial object can be confirmed without neighbour tiles context, train it.


### 2.4 Label Values

| Value | Meaning |
|-------|---------|
| 0 | Background (no RTS) |
| 1 | RTS (positive class) |
| 255 | Ignore |
---
The ignore values could be applied to several conditions, for example:
- partial object that can't be confirmed without neighbouring tile context, even if it's obvious if with context
- RTS-like features that can't be confirmed under the Planet image quality/resolution, even if it's clear in Esri basemap



## 3. Training Image Specification

### 3.1 Tile Configuration

| Parameter | Value |
|-----------|-------|
| Tile size | 512 × 512 pixels |
| Spatial coverage | ~2.4 km × 2.4 km projected (512 × 4.77 m); ground coverage shrinks with latitude. |
| CRS | EPSG:3857 (Pseudo-Mercator -- Spherical Mercator, Google Maps, OpenStreetMap, Bing, ArcGIS, ESRI) |
| Format | GeoTIFF |
| Grid alignment | Planet tile grid (same grid used for polygon refinement) |

### 3.2 File Naming Convention

Files' UIDs are 12 char geohashed references to their centroid location, where each uid is a alpahnumeric encoding of the tile's center lat and lon at a set precision level. Since there are no overlap in tiles this allows for unique checks and easy backtracing of tiles without supporting tables. This does require a reprojection so there is a level of area conservation that has to be considered, but this mainly operates as a differentiator and a topical organization tool.

New tiles — mined (`data/mining.md` §4) or from `scripts/{positive,negative}_tile_creation.py` — add the imagery year to the id, `<geohash>_<year>`: the same ground in another year is a different tile. An id without a year is 2024 imagery (D1.0, not renamed).
```
{tile_id}.tif
```
### 3.3 File Structure
Data lives in the GCS bucket, mounted via gcsfuse at training time. All paths are configured in the YAML config — no hardcoded paths in code (see `configs/baseline.yaml:data`).

GCS directory layout:
```
{data.root}/
├── PLANET-RGB/
│   ├── 000001.tif
│   ├── 000002.tif
│   └── ...
├── EXTRA/
│   ├── 000001.tif          ← multi-band, channel order per §9
│   ├── 000002.tif
│   └── ...
├── labels/
│   ├── 000001.tif
│   └── ...
├── metadata.csv
├── splits.yaml             ← lists region names per split (see below)
└── splits_summary.json     ← generated by scripts/create_splits.py; reports tile counts
```

**splits.yaml example format** — lists Arctic region names per split (not individual tile IDs):
more details see domain/inference_domain.md
```yaml
train:
  - elias range tundra
val:
  - arctic foothills tundra
test:
  - beringia lowland tundra
```
The DataLoader cross-references `metadata.csv` (which has `RegionName` per tile) to resolve tile IDs for each split. `scripts/create_splits.py` generates both `splits.yaml` and `splits_summary.json` (with per-split tile counts); both are committed to the repo for reproducibility.
metadata.csv:

| Tile_id |centroid_lat|centroid_lon| TrainClass | RegionName | UIDs |
|---------|------------|---------|-----------|--------|------|
0001| xx|xx |negative | yakutia| |
0002| xx|xx |positive | yakutia| xxx, xxx|

Note: TrainClass values are `positive` or `negative` only. Hard negatives, if exist (e.g. from Lingcao Huang's model false positives), are stored as `negative` — no separate class needed.
UIDs are RTS UIDs contained within the tile (used for tracking individual RTS); empty for Negative tiles.
RegionName is Arctic subregion defined by ecology/permafrost extent (boundaries provided by Heidi Rodenhizer, see files in '/domain').

**PLANET-RGB: derived from PlanetScope Basemap**
```
Image: (512, 512, 3) — RGB
Label: (512, 512, 1) — uint8, values {0, 1， 255}
```

**EXTRA: derived from other sources, resolution resampled to match the RGB**
```
Image: (512, 512, 8) — multi-band GeoTIFF; layout fixed by §9
Label: (512, 512, 1) — uint8, values {0, 1, 255}
```
The EXTRA disk layout and its 8 channels (NDVI, NBR, SE_PCA×3, SE_PROTO, TC×2) are fixed by §9; experiment configs select which subset to load.

**Channel selection at training time**: Specified in the YAML config (see `configs/baseline.yaml:channels.extra`) as a list of `{name, band}` entries. `name` is an arbitrary label used in `normalization_stats.json` and logs; `band` is the 0-indexed position inside the EXTRA GeoTIFF (band positions per §9). Example loading the NDVI group only:
```yaml
channels:
  extra:
    - {name: ndvi, band: 0}
```
Changing which channels load at training time = edit the experiment YAML. The disk layout itself does not change; that's a later-iteration concern.

**Build order**: Generate planet_rgb first for positive and negative samples, then derive EXTRA by extracting auxiliary channels with the planet_rgb extent (footprint).

### 3.4 EXTRA Channel Processing

All auxiliary data must be:
1. Reprojected to EPSG:3857
2. Resampled to match PlanetScope nominal resolution (~4.77 m projected) using **bilinear interpolation** for all channels
3. Co-registered with RGB using GeoTIFF bounding box information
4. Stacked as channels in an order you keep stable across the dataset (that same order is what you reference by `band` index in the YAML config). §9 shows one example layout.

### 3.5 0.5x-scale staging (multiscale POC, 2026-07-02)

A second dataset root, `gs://rts-mapping-v2/training/v1.0_scale05/`, holds 512×512 tiles at
**~9.55 m/px** (2× GSD, 4× FOV area): each tile is a 1024×1024-px native window
**bilinear**-downsampled to 512 — the identical decimated read the inference pipeline uses at
scale 0.5 (`inference/tiles.py`), per Rule 3. Built by `scripts/scale05_tile_creation.py` from the
verified D1.0 vector sources (provenance: 57/60 sampled D1.0 label tiles reproduce exactly; the
3 misses are later hotfix edits).

- **Positive tiles**: quad-aligned 1024-px blocks (2×2 groups of the Planet 512 grid) covering the
  D1.0 `train_selected` footprints; alignment guarantees a single-quad read (4096 = 4×1024).
- **Negative tiles**: 1024-px windows on the ARTS v6 Negative centroids (D1.0 negative source),
  clamped inside their quad; windows intersecting any positive/ignore/unrefined-ARTS geometry are
  skipped (the expanded context must not smuggle RTS into background tiles).
- **Label rules at 0.5x** (delta vs §2.4):
  1. ignore features intersecting ≥1 refined positive are **auto-converted to positive** — they
     were ignore for lack of within-tile context, which the 4× FOV provides (user decision);
  2. remaining ignore features stay 255;
  3. **unrefined-ARTS guard**: ARTS positives with no overlap with any refined positive rasterize
     as 255 (+50 m buffer) — known-but-undelineated RTS must not train as background;
  4. sub-pixel guard: positive features < 10 px at 0.5x re-burn as 255 (below diagnostic size, §2.2).
- **Normalization**: reuses the D1.0 stats file (bilinear downsampling preserves channel means);
  drift verified at staging QC.
- Consumed at training time via `data.additional_roots` (train split only — val/test stay 1x;
  see `configs/multiscale_poc_seed42.yaml`).

---

## 4. Data Values

**Both PLANET-RGB and EXTRA should store raw values**

Both PLANET-RGB and EXTRA store **raw values** (no normalization applied to stored files).

### 4.1 Normalization
Before computing statistics, apply percentage clipping to remove outliers. This is a **one-off step** during statistics computation (not applied per-image at load time):
- Run `scripts/check_data.py` first to visualise per-channel histograms and choose appropriate percentile bounds
- PlanetScope pre-processing may have already handled normalisation and outliers, the normalisation in this step is mostly for value alignment with the pretrained backbone, rather than improving image quality.
- Pass clipping percentiles as arguments to `scripts/compute_normalization_stats.py`
- Clipping percentile decision should be decided by looking at the histogram. to use histogram to decide the clipping optimal value: calculate a histogram with all available postive and negative tiles and save the figure and raw data for manual assessment. 
- The computed mean/std (on clipped data) are saved in `normalization_stats.json` — the DataLoader uses only those stored values

**Normalisation** Should be calculated per-dataset, rather than per-image, to:
- Consistent inference behavior regardless of batch composition
- Satellite imagery has consistent acquisition conditions within a sensor

Normalisation for EXTRA should be done channel-specific to respect the physical signal meanings

Use **per-dataset statistics** computed once over the entire training set. This preserves absolute radiometric information critical for distinguishing RTS features.

### 4.2 Statistics Computation

Compute mean and standard deviation for each channel across all training tiles:
- For RGB: compute over all training images (both positive and negative)
- For EXTRA: compute separately for each channel respecting physical meaning

### 4.3 Storage Specification

Store normalization statistics in a JSON file that travels with the model:

```
models/
├── experiment_name/
│   ├── normalization_stats.json
```

**normalization_stats.json structure**:

| Field | Description |
|-------|-------------|
| dataset_version | Version string from `data/version.json` (e.g. "2.0"). This file is created as part of the data pipeline and committed to the repo. |
| computed_date | ISO timestamp of computation |
| n_tiles_used | Number of tiles used in computation |
| rgb.channel_names | Fixed: `["R", "G", "B"]` |
| rgb.mean | List of 3 values, order matches `rgb.channel_names` |
| rgb.std | List of 3 values, order matches `rgb.channel_names` |
| extra.channel_names | List of N names declared in the experiment config's `channels.extra` (e.g. `["ndvi", "nbr", "se_pca_1", "se_pca_2", "se_pca_3", "se_proto", "tc_1", "tc_2"]` for the full EXTRA stack per §9). Omit the whole `extra` block when training RGB-only. |
| extra.mean | List of N values, order matches `extra.channel_names` |
| extra.std | List of N values, order matches `extra.channel_names` |

Note: the above extracts mean and std for z-score standardisation, can also get mins and maxs for 0-1 normalisation.

**compute**: Loading terabytes of GeoTIFFs to calculate mean/std can be challenging. Suggestion: Use Welford’s Online Algorithm to compute mean/variance in a single pass without loading all data

## 5. Imbalance and Split

| Estimation | Value |
|-----------|-------|
| Within Positive tiles | 5–70% of tile area |
| Real Arctic prevalance | 0.1-0.5% |

### 5.1 Split Ratios

| Split | Positive | Negative | Purpose |
|-------|----------|----------|---------|
| Train | 80% of N | 80% * M / f1 | Model training by curriculum learning |
| Val-Balanced | 10% of N | 10% * M / f2a | quick val during training |
| Val-Realistic | 10% of N | 10% * M / f2b | Early stopping, full val during training  |
| Test-Realistic | 10% of N | 10% * M / f3 | Final test score to report |

| Factor | Value | 
|--------|-------|
|N | Number of positive tiles|
|M | Number of negative tiles|
|f1 (training) | Start at 1:1, warm up to 1:20 |
|f2a (val-balanced) | 1:20 (physical pool size; subsampled to 1:1 at evaluation time) |
|f2b (val-realistic) | 1:200, 1:1000 | 
|f3 (test-realistic) | 1:200, 1:1000 |

## 6 Spatial Blocking
### 6.1 Purpose
Prevent geographic data leakage between train/val/test splits. RTS in nearby tiles may share visual characteristics due to:
- Similar geology and permafrost conditions
- Similar vegetation patterns
- Correlated image acquisition conditions

### 6.2 Blocking Strategy

Group tiles by Arctic subregion based on ecology/permafrost extent. Entire regions are assigned to train, val, or test — no region spans multiple splits.

**Region definitions**: Provided by Heidi Rodenhizer (boundaries complete). Storage format is geojson. see files in '/domain'.

**Implementation**: `scripts/create_splits.py` reads `metadata.csv` (which has `RegionName` per tile) and assigns each region to train/val/test according to the target ratios. The output `splits.yaml` is committed to the repo for reproducibility.

### 6.3 Tie-Break Rules for Region Assignment 

- Whole-region assignment and 80/10/10 tile-count targets cannot both be satisfied exactly when regions vary in size and RTS density. ‘scripts/create_splits.py’ resolves conflicts using the following priority order. Constraints earlier in the list take precedence; when one fails, the script exits with an error rather than silently producing a degenerate split.

1. Test set minimum positives — Test set must contain at least 100 positive tiles to enable statistically meaningful PR-AUC reporting at 1:1000 prevalence. If no whole-region assignment achieves this, fail loudly.
2. Validation set ecoregion diversity — Val set must span at least 2 distinct ecoregions, so that early-stopping decisions are not tied to a single regional artifact. If only one region can be assigned to val without breaking constraint 1, fail loudly.
3. Train set positive coverage — Train set should hold at least 70% of total positive tiles. Below this, emit a warning; do not fail.
4. Tile-count ratio drift tolerance — Once constraints 1–3 are satisfied, accept up to ±10% drift from the 80/10/10 target (train: 70–90% of total tiles). Beyond this, fail loudly.

- Geographic priority: assign the largest, most RTS-dense regions to train, the most diverse subset to val, and morphologically representative regions to test. The script logs its assignment reasoning.

Outputs:

- splits.yaml — region assignments per split (committed)
splits_summary.json — per-split tile counts, positive counts, region list, observed vs. target drift, and the constraint-resolution log (committed)

If the available regions cannot satisfy constraints 1–2, the project needs more labelled regions before splitting — not a softer split rule.

## 7. Negative Data Strategy

### 7.1 Sources

1. **ARTS confirmed negatives**: Known non-RTS locations
2. **Hard negatives**: the review census's verified false positives, mined automatically from D4.0
   on (`data/mining.md`); provenance columns (`track = hard_negative`, `year`, `seed_max_prob`)
   tell them apart without a new class

Both are stored with `TrainClass = Negative` in `metadata.csv`. No separate class distinction is needed in code — treated identically during sampling.

### 7.2 Augmentation

Negative samples can be inflated on-the-fly through augmentation to achieve desired imbalance ratios. See Training Guide for augmentation strategy.

---

## 8. Data Check
Run before training:

- [ ] All positive tiles contain RTS pixels (label sum > 0)
- [ ] All negative tiles contain no RTS pixels (label sum = 0)
- [ ] RGB values are in valid range (0-255 for uint8)
- [ ] All tiles have matching image and label dimensions
- [ ] No *unexpected* NaN/inf in EXTRA channels — NaN is the deliberate NoData sentinel for
      no-coverage pixels (cloud/edge gaps in S2; all-zero SE vectors), dropped by
      `compute_normalization_stats.py` and neutralized by `apply_norm` (§5 / data/extra_channels.py).
      The check is that *covered* pixels are finite, not that NaN is absent.
- [ ] GeoTIFF metadata (CRS, bounds) is consistent across tiles
- [ ] metadata.csv has entries for all tiles
- [ ] Spatial blocking is respected (no region spans train/val/test)

---

## 9. Channel Index Reference

> **D1.0 status:** EXTRA stack is **live** — `gs://rts-mapping-v2/training/v1.0/EXTRA/` contains the
> full 8-band tiles (22,259 files, 27 GB) mirrored to `/mnt/outputs/v1.0/data_local/EXTRA/` locally.
> Phase 4 EXTRA experiments have been run and are in the ledger.

RGB band order is fixed. EXTRA is the **canonical 8-band stack** — one multi-band GeoTIFF in `EXTRA/{tile_id}.tif` with the band order below. Per-experiment configs select which subset to load via `configs/*.yaml:channels.extra` (a list of `{name, band}` entries; see §3.3). Adding a new group later = appending bands to the EXTRA GeoTIFF and adding a row here. This section is the single source of truth for EXTRA channel composition; other docs cross-reference rather than enumerate.

### RGB (PLANET-RGB GeoTIFF, fixed)

| Band index | Channel |
|------------|---------|
| 0 | Red |
| 1 | Green |
| 2 | Blue |

### EXTRA (8-band stack — 8 bands; selection rationale and per-channel diagnostics in `./plots/extra_channel_vis/`)

Each row is one **group** — a semantic unit treated together by the Phase 4 ablation (see `training/experiments.md §7`). Single-band groups occupy one index; multi-band groups span a contiguous range. Group IDs are the names referenced from experiment configs and from Phase 4 results docs.

| Group ID | Band indices | N bands | Source | Description | Normalization treatment (intended; see note below) |
|----------|--------------|---------|--------|-------------|------|
| `NDVI` | 0 | 1 | Sentinel-2 | Normalized Difference Vegetation Index — vegetation density signal | Per-dataset z-score with `[0.1, 99.9]` percentile clip. Bounded but no load-bearing zero for a randomly-initialised first conv. Standard treatment. |
| `NBR` | 1 | 1 | Sentinel-2 | Normalized Burn Ratio — sensitive to bare/burned ground vs. healthy vegetation | Per-dataset z-score with `[0.1, 99.9]` percentile clip. Same family as NDVI; same logic. |
| `SE_PCA` | 2, 3, 4 | 3 | Google Satellite Embedding | First 3 Global PCA axes of the SE feature vector — generic pretrained representation | Per-dataset z-score, **per band independently**, with `[0.1, 99.9]` percentile clip. Global-PCA orthogonality isn't load-bearing for this task; the network re-learns its own use of PC1/2/3 from the Arctic subset distribution. |
| `SE_PROTO` | 5 | 1 | Google Satellite Embedding | Cosine similarity (contrast) to a hand-curated RTS prototype embedding | **No z-score.** Already bounded (cosine similarity ∈ [-1, 1]). Either pass raw, or apply fixed `(x − 0) / 0.5` to give a unit-scale signal without erasing the meaningful zero. Per-channel mode required (see note). |
| `TC` | 6, 7 | 2 | Sentinel-2 (Tasselled Cap transform) | TCB, TCW | Per-dataset z-score, **per band independently**, with `[0.1, 99.9]` percentile clip. Tasselled-cap components are radiometric quantities with no semantic zero; standard treatment. Two bands → two independent (μ, σ). |
| `DEM` | 8, 9, 10, 11 | 4 | ArcticDEM V4 2m mosaic | Relative elevation (500 m), slope, TPI (300 m), curvature — see the sidecar note below | Per-dataset z-score, **per band independently**, with `[0.1, 99.9]` percentile clip. Metric terrain quantities with no semantic zero. |

Total EXTRA band count: **8** in the canonical `EXTRA/` stack; **12** in the `EXTRA_DEM/` sidecar.

#### The `DEM` group lives in a 12-band sidecar, not in `EXTRA/`

Band indices 8–11 are reserved for `DEM` so that a `band:` value in a config means the
same thing everywhere and `data/extra_channels.py:band_norm_mode()` resolves correctly.
But those bands are **not** in the canonical `EXTRA/` tiles and cannot be appended to
them: `scripts/generate_extra_tiles.py:_write_bands` only creates the band skeleton when
the file is absent, so widening the existing 22,259 8-band tiles would mean rebuilding
all 27 GB.

Instead `--groups dem` writes `EXTRA_DEM/{tile_id}.tif` — **12 bands**, with 8–11 filled,
band 0 (NDVI) copied verbatim from `EXTRA/` via `--copy-ndvi-from`, and bands 1–7 left
NaN. A config reads it by setting `data.extra_dir: EXTRA_DEM`. Copying NDVI rather than
re-querying Earth Engine is what makes an RGB+NDVI+DEM arm's NDVI values bit-identical
to its RGB+NDVI comparator's while still coming from one file per tile.

Two properties of the source constrain how the group is used, both measured in
[docs/arcticdem_diagnostic.md](../docs/arcticdem_diagnostic.md):

- **Partial coverage, correlated with the label.** ArcticDEM covers 100 % of positive
  tiles but only 78.3 % of negatives, and 71.8 % of the deployed south domain by area.
  Since missing DEM is NaN → post-norm 0, coverage is itself a label cue; arms using
  this group must restrict every split to covered tiles via `splits.tile_allowlist`.
- **The DEM predates the labels.** No tile has an ArcticDEM observation after 2021.5
  (median `maxdate` 2020.6) against 2024-refined labels, so the group cannot leak a
  post-2021 slump scar — but it is uniformly 3–4 years stale.

Derivatives are computed in **ground metres**, converted from EPSG:3857 map units by
`ground_scale_m()` (Web Mercator scale factor 1/cos φ). Deriving them on the map grid
instead understates slope by 2.0–4.1× across 60–76° N — a latitude fingerprint rather
than terrain. `plots/extra_channel_vis/extra_channel_plot.py` has this bug and is
visualization-only; `data/extra_channels.py` is the training path.

> **Implementation status (2026-05-02):** the per-band z-score column reflects what `data/normalization.py:WelfordStats` already computes (each EXTRA channel gets its own μ, σ — see [data/normalization.py:74-75](../data/normalization.py#L74-L75)). The `[0.1, 99.9]` percentile clipping and the `SE_PROTO` per-channel-mode bypass are **not yet implemented**; `scripts/compute_normalization_stats.py` runs Welford on raw values, and `RTSDataset.__getitem__` applies z-score uniformly to every channel. The treatments above are the **design intent** for when Phase 4 EXTRA experiments fire — see `training/experiments.md §7`. Implementing them requires (a) clipping in `compute_normalization_stats.py` and (b) a per-channel `normalization_mode` schema entry in `normalization_stats.json` plus a dispatch in the loader. Both are deferred to a later iteration.

Channels considered but **not** included: NIR (Sentinel-2), Shaded Relief / aspect (ArcticDEM — illumination artifacts, redundant with slope), NDMI, SAR backscatter. These remain available for a later iteration if Phase 4 results or post-inference analysis flags a gap that the included groups cannot fill.

ArcticDEM was previously in this list in full. It is now an implemented group (`DEM`, above) under test as ledger family **D-DEM**; absolute elevation stays excluded deliberately, being a geographic fingerprint rather than a property of the landform.

### Label File (labels GeoTIFF, fixed)

| Value | Meaning |
|-------|---------|
| 0 | Background |
| 1 | RTS |
| 255 | Ignore |