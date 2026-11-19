#!/usr/bin/env bash
# Create one year's inference fleet: an instance template and a managed instance group (MIG),
# both named rts-infer-<year>. Runbook: computing/gpu_operations.md §4.
#
# Each VM runs inference_fleet_startup.sh (pulls rts-infer, starts one queue worker per GPU).
# Workers claim shards from the GCS queue (inference/claim.py), so VMs can come and go:
#   * Spot by default. A preempted VM is deleted; the MIG creates a replacement, and the
#     shard it held is reclaimed by another worker once its claim goes stale.
#   * When every shard is done, scripts/gpu_watcher.py (cron on rts-ops) resizes the MIG to
#     0. Delete the MIG and template after the year's reconcile.
#
# No GPU type is assumed: MACHINE, GPUS_PER_VM, N_VMS and ZONES are required. One zone gives
# a zonal MIG (A100 is sold only in us-west1-b); several give a regional MIG that places VMs
# in whichever zone has capacity. The interannual `infer` stage calls this with the shape in
# interannual_inference/config.yaml `fleet:`.
#
# Re-running is safe: an existing template is kept (templates are immutable), and an existing
# MIG is resized to N_VMS.
#
# Usage:
#   YEAR=2019 RUN_BASE=gs://rts-arctic-us/inference/2019q3_south \
#   QUAD_INDEX=gs://.../quad_index_2019q3.csv S2_INDEX=gs://.../s2_index_2019_south.csv \
#   MACHINE=a2-highgpu-1g GPUS_PER_VM=1 N_VMS=8 ZONES=us-west1-b \
#   bash computing/create_inference_fleet.sh
#
#   NAME=rts-infer-pilot-l4 ...  — a scratch fleet (pilot). The watcher ignores any name that
#   is not rts-infer-<year>, so delete a pilot fleet by hand.
set -euo pipefail

PROJECT="${PROJECT:-abruptthawmapping}"
REGION="${REGION:-us-west1}"
: "${YEAR:?set YEAR=2019}"
: "${RUN_BASE:?set RUN_BASE=gs://.../inference/<year>q3_south}"
: "${QUAD_INDEX:?set QUAD_INDEX=gs://.../quad_index_<year>q3.csv}"
: "${S2_INDEX:?set S2_INDEX=gs://.../s2_index_<year>_south.csv}"
: "${MACHINE:?set MACHINE (decided at the 2019 launch — gpu_operations.md §5)}"
: "${GPUS_PER_VM:?set GPUS_PER_VM to the GPUs MACHINE carries}"
: "${N_VMS:?set N_VMS}"
: "${ZONES:?set ZONES, e.g. us-west1-b or us-west1-a,us-west1-b,us-west1-c}"
NAME="${NAME:-rts-infer-$YEAR}"
SPOT="${SPOT:-1}"
IMAGE="${IMAGE:-us-west1-docker.pkg.dev/abruptthawmapping/rts/rts-infer:v1}"
DL_WORKERS="${DL_WORKERS:-8}"                  # DataLoader workers per GPU worker
# DLVM image with the NVIDIA driver; the startup script adds Docker if it is missing.
IMAGE_FAMILY="${IMAGE_FAMILY:-common-cu129-ubuntu-2204-nvidia-580}"
IMAGE_PROJECT="${IMAGE_PROJECT:-deeplearning-platform-release}"
BOOT_DISK_GB="${BOOT_DISK_GB:-200}"
BOOT_DISK_TYPE="${BOOT_DISK_TYPE:-pd-balanced}"   # hyperdisk-balanced for G4
PACKAGES="${PACKAGES:-$RUN_BASE/packages/seed42,$RUN_BASE/packages/seed43,$RUN_BASE/packages/seed44}"

STARTUP="$(dirname "$0")/inference_fleet_startup.sh"
[ -f "$STARTUP" ] || { echo "missing $STARTUP"; exit 1; }

IFS=',' read -r -a ZONE_LIST <<< "$ZONES"
echo "Fleet $NAME: $N_VMS x $MACHINE ($GPUS_PER_VM GPU each) in ${ZONES}, spot=$SPOT"
echo "  run base: $RUN_BASE"
echo "  packages: $PACKAGES"

# Always cloud-platform scopes: without them the VM gets the legacy read-only storage scope
# and every GCS write 403s regardless of IAM (found live, 2026-07-05 audit).
provisioning=()
[ "$SPOT" = 1 ] && provisioning=(--provisioning-model SPOT --instance-termination-action DELETE)

if gcloud compute instance-templates describe "$NAME" --project "$PROJECT" >/dev/null 2>&1; then
  echo "  template $NAME exists — keeping it (templates are immutable; delete it to change the shape)"
else
  gcloud compute instance-templates create "$NAME" \
    --project "$PROJECT" \
    --machine-type "$MACHINE" \
    --maintenance-policy TERMINATE \
    "${provisioning[@]}" \
    --image-family "$IMAGE_FAMILY" --image-project "$IMAGE_PROJECT" \
    --boot-disk-size "${BOOT_DISK_GB}GB" --boot-disk-type "$BOOT_DISK_TYPE" \
    --no-address --scopes cloud-platform \
    --labels "owner=rts,role=infer,job=$YEAR" \
    --metadata "^|^install-nvidia-driver=True|docker-image=$IMAGE|run-base=$RUN_BASE|quad-index=$QUAD_INDEX|s2-index=$S2_INDEX|packages=$PACKAGES|gpus-per-vm=$GPUS_PER_VM|dataloader-workers=$DL_WORKERS" \
    --metadata-from-file "startup-script=$STARTUP"
fi

if [ "${#ZONE_LIST[@]}" -eq 1 ]; then
  where=(--zone "${ZONE_LIST[0]}")
  create_where=("${where[@]}")
else
  where=(--region "$REGION")
  create_where=("${where[@]}" --zones "$ZONES"
                --target-distribution-shape ANY --instance-redistribution-type NONE)
fi

if gcloud compute instance-groups managed describe "$NAME" "${where[@]}" \
     --project "$PROJECT" >/dev/null 2>&1; then
  gcloud compute instance-groups managed resize "$NAME" "${where[@]}" \
    --project "$PROJECT" --size "$N_VMS"
  echo "  MIG $NAME existed — resized to $N_VMS"
else
  gcloud compute instance-groups managed create "$NAME" "${create_where[@]}" \
    --project "$PROJECT" --template "$NAME" --size "$N_VMS"
  echo "  MIG $NAME created with $N_VMS VMs"
fi

echo "Watch: python scripts/inference_progress.py --base $RUN_BASE --watch 60"
echo "Fleet: python scripts/gpu_watcher.py --status"
