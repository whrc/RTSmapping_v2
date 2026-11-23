#!/usr/bin/env bash
# How gs://rts-arctic-share/m1.0_2025q3_banks_test/ was built (2026-11-23).
# A record, not a tool: run once by the data owner, who has billing on the
# Requester Pays source bucket. Colleagues do not need to run this.
set -euo pipefail

SRC=gs://rts-arctic-usw1
DST=gs://rts-arctic-share/m1.0_2025q3_banks_test
BP=--billing-project=abruptthawmapping
WORK=${WORK:-./share_work}

# 1. Private bucket: Standard, us-west1, NOT Requester Pays, never public.
gcloud storage buckets create gs://rts-arctic-share --project=abruptthawmapping \
  --location=us-west1 --default-storage-class=STANDARD \
  --uniform-bucket-level-access --public-access-prevention

# 2. Server-side copies: the three M1.0 deployment packages and the 2x2 ROI quads.
for s in 42 43 44; do
  gcloud storage cp $BP "$SRC/inference/2025q3_south/packages/seed$s/*" "$DST/packages/seed$s/"
done
for x in 337 338; do for y in 1621 1622; do
  p=global_quarterly/2025/q3/$x/$y
  m=global_quarterly_2025q3_mosaic_${x}-${y}
  gcloud storage cp $BP "$SRC/$p/${m}_quad_file_format.tif" \
    "$SRC/$p/${m}_ortho_udm2_file_format.tif" "$SRC/$p/${m}_metadata.json" "$DST/quads/$p/"
done; done

# 3-4. S2 clip, index CSVs, ROI outline, reference polygons, tile list.
mkdir -p "$WORK"
gcloud storage cp $BP "$SRC/S2_RGB/2025_south/W1230_N07100000000000-0000016384.tif" "$WORK/"
gcloud storage cp $BP "$SRC/inference/2025q3_south/products/south_rts.gpkg" "$WORK/"
python share/make_roi_files.py --s2-cell "$WORK/W1230_N07100000000000-0000016384.tif" \
  --south-gpkg "$WORK/south_rts.gpkg" --out-dir "$WORK/out"
ROI=$(python -c "import sys; sys.path[:0]=['.','share']; from make_roi_files import roi_bounds; print(','.join(repr(v) for v in roi_bounds()))")
python scripts/generate_tile_grid.py --quad-index "$WORK/out/index/quad_index_roi.csv" \
  --config configs/deployment.yaml --aoi="$ROI" --output "$WORK/out/index/tiles_roi.csv"
for d in s2 index reference; do gcloud storage cp -r "$WORK/out/$d" "$DST/"; done

# 5. Read access for the named colleagues only (lmarini added 2026-11-23).
for u in tcnichol@illinois.edu drshika2@illinois.edu lmarini@illinois.edu; do
  gcloud storage buckets add-iam-policy-binding gs://rts-arctic-share \
    --member="user:$u" --role=roles/storage.objectViewer
done

# 6. Manifest (path, bytes, md5).
gcloud storage objects list "$DST/**" --format="csv[no-heading](name,size,md5_hash)" \
  | sed 's#^m1.0_2025q3_banks_test/##' | sort | { echo "path,bytes,md5_base64"; cat; } > share/manifest.csv
