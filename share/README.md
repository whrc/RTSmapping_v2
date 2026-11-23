# RTS mapping — test materials for the Snakemake port

This branch is for sharing only and will not be merged. It describes a small, complete test set:
the deployed RTS model (M1.0, a 3-seed ensemble) and the 2025 Q3 inputs for a 39 × 39 km test area
on Banks Island, Canada. The files are in a private Google Cloud bucket. The code and specs are on
`main`.

## Getting the files

Read access is granted to `tcnichol@illinois.edu`, `drshika2@illinois.edu` and `lmarini@illinois.edu`. Downloads are free
for you: no billing account and no billing project are needed. If you need another account added,
ask Yili.

```bash
gcloud auth login                 # sign in with one of the accounts above
gcloud storage cp -r gs://rts-arctic-share/m1.0_2025q3_banks_test .
```

You can also browse and download in the Cloud Console:
<https://console.cloud.google.com/storage/browser/rts-arctic-share/m1.0_2025q3_banks_test>

Total size: 36 files, 686 MB. [`manifest.csv`](manifest.csv) gives the bytes and MD5 (base64) of
each file. To check a download, run `gcloud storage hash <file>`.

**Please do not redistribute the PlanetScope quads.** They are under Planet's license.

## What is in the bucket

```
m1.0_2025q3_banks_test/
├── packages/seed{42,43,44}/          the 3 ensemble members (one deployment package each)
│   ├── weights.pth                   PyTorch state_dict (128.6 MB)
│   ├── normalization_stats.json      per-channel statistics, applied at load time
│   ├── model_config.yaml             architecture and input channels
│   ├── deployment_config.yaml        threshold, temperature, ensemble, stride, precision
│   ├── run_metadata.json             training-run provenance
│   └── requirements_frozen.txt       library versions of the training environment
├── quads/global_quarterly/2025/q3/<x>/<y>/   PlanetScope 2025 Q3 basemap, 4 quads (2 × 2)
│   ├── ..._quad_file_format.tif      4096 × 4096 RGBA uint8, EPSG:3857, 4.777 m
│   ├── ..._ortho_udm2_file_format.tif   Planet usable-data mask
│   └── ..._metadata.json
├── s2/W1230_N0710_roi.tif            Sentinel-2 2025 Jul–Sep median composite, clipped
│                                     (bands B4,B3,B2,B8; float32; EPSG:3857; 10 m)
├── index/
│   ├── quad_index_roi.csv            the 4 quads (same columns as the production quad index)
│   ├── s2_index_roi.csv              the S2 clip (same columns as the production S2 index)
│   ├── tiles_roi.csv                 650 inference tiles (tile_id, bounds), production grid
│   └── roi.geojson                   the test area outline (EPSG:4326)
└── reference/south_rts_roi.gpkg      71 RTS polygons from the delivered 2025 map, in this area
```

The test area is quads x 337–338, y 1621–1622, centred at 71.86° N, −120.59° W. In EPSG:3857
its bounds are x −13443133 to −13403997, y 11682024 to 11721160. It contains known RTS and
crosses quad seams, so it also tests how tiles are stitched.

## Things a reimplementation must match

All four model inputs must be present: the model has **4 channels, R, G, B and NDVI**.
NDVI is not stored as a raster. It is computed from the S2 clip as (B8 − B4) / (B8 + B4)
(bands 4 and 1), resampled to the tile grid. The S2 file is included for this reason.
Spec: [inference.md §3.3](https://github.com/whrc/RTSmapping_v2/blob/main/inference/inference.md).

The package files are the source of truth for every value below. The specs explain them:

| Step | Where the value is | Spec |
|---|---|---|
| Tiles: 512 px, stride 344 | `deployment_config.yaml` → `inference.stride_px`; grid in `index/tiles_roi.csv` | inference.md §4.1–4.4 |
| Normalization (per dataset, not per image) and NoData fill | `normalization_stats.json` | inference.md §5; code `data/normalization.py` |
| Ensemble: mean of the 3 seed probabilities, then temperature and threshold | `deployment_config.yaml` → `ensemble`, `temperature`, `threshold` | inference.md §7–8; code `inference/predictor.py` |
| Overlap fusion of tiles into a mosaic | `deployment_config.yaml` → `inference.fusion_sigma_px` | inference.md §4.3; code `scripts/merge_predictions.py` |
| Polygons (minimum blob size) | `deployment_config.yaml` → `min_blob_size_px` | post-inference.md §5–6 |

## Running the existing pipeline as a baseline

The paths in `index/*.csv` point at the bucket. After you download, change them to local paths:

```bash
D=$PWD/m1.0_2025q3_banks_test
sed -i "s#gs://rts-arctic-share/m1.0_2025q3_banks_test#$D#g" $D/index/*_roi.csv
```

Then, from a checkout of `main` (dependencies in `requirements.txt`):

```bash
python scripts/inference.py \
  --tile-list  $D/index/tiles_roi.csv \
  --quad-index $D/index/quad_index_roi.csv \
  --s2-index   $D/index/s2_index_roi.csv \
  --package $D/packages/seed42 --package $D/packages/seed43 --package $D/packages/seed44 \
  --output out/probs --device cpu
```

The output is one probability GeoTIFF per tile: uint8, probability = value / 250, 255 = NoData.
No internet access is needed when the packages load.

We ran this on 2026-11-23 on CPU, on 4 tiles. The 3 tiles over known RTS gave a maximum probability
of 0.95–1.0, and a background tile gave 0.16. It took about 2 s per tile for the 3 models on CPU,
so the 650 tiles take roughly 20 minutes. A GPU is much faster.

Edge tiles extend up to 2.4 km past the test area, where there are no quads. Those pixels are NoData.
That is expected.

`reference/south_rts_roi.gpkg` is what the production run delivered for this area. Use it to compare
with your Snakemake output.

## How these files were made

[`stage_share.sh`](stage_share.sh) and [`make_roi_files.py`](make_roi_files.py) record each command.
The packages and quads are byte-identical copies of the production objects (MD5 checked).
