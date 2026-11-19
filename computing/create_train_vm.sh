#!/usr/bin/env bash
# Create rts-train once: a G4 (RTX PRO 6000) Spot VM that keeps its disk between waves.
#
# Retries across zones while there is no capacity, and stops at the first error that
# retrying cannot fix (quota, permission, spec) — the loop of vm_provisioning/create_h100_vm.sh.
# The VM stays in the zone it is created in, because its disk is zonal; us-west1-b is tried
# first as the one us-west1 zone that sells every GPU type considered.
#
# The new VM boots RUNNING with no wave, so its startup script does nothing. Do the one-time
# setup in computing/gpu_operations.md §2, stop it, and from then on start waves with
# computing/train_wave.sh.
#
# Usage:
#   bash computing/create_train_vm.sh
#   ZONES="us-west1-a us-west1-c" bash computing/create_train_vm.sh
set -u

VM="${VM:-rts-train}"
PROJECT="${PROJECT:-abruptthawmapping}"
MACHINE="${MACHINE:-g4-standard-48}"
read -r -a ZONES <<< "${ZONES:-us-west1-b us-west1-a us-west1-c}"
BOOT_DISK_GB="${BOOT_DISK_GB:-500}"
BOOT_DISK_TYPE="${BOOT_DISK_TYPE:-hyperdisk-balanced}"   # G4 takes Hyperdisk
IMAGE_FAMILY="${IMAGE_FAMILY:-common-cu129-ubuntu-2204-nvidia-580}"
IMAGE_PROJECT="${IMAGE_PROJECT:-deeplearning-platform-release}"
INTERVAL="${INTERVAL:-60}"
STARTUP="$(dirname "$0")/train_vm_startup.sh"
[ -f "$STARTUP" ] || { echo "missing $STARTUP"; exit 1; }

CAPACITY_RE="ZONE_RESOURCE_POOL_EXHAUSTED|does not have enough resources|resource pool exhausted|currently unavailable|stockout"

if gcloud compute instances list --project "$PROJECT" --filter="name=$VM" \
     --format="value(name)" | grep -qx "$VM"; then
  echo "$VM already exists — nothing to do"
  exit 0
fi

attempt=0
while :; do
  attempt=$((attempt + 1))
  for ZONE in "${ZONES[@]}"; do
    echo "[$(date -u '+%F %T UTC')] attempt #$attempt — $MACHINE in $ZONE"
    OUT=$(gcloud compute instances create "$VM" \
      --project "$PROJECT" --zone "$ZONE" --machine-type "$MACHINE" \
      --provisioning-model SPOT --instance-termination-action STOP \
      --maintenance-policy TERMINATE \
      --image-family "$IMAGE_FAMILY" --image-project "$IMAGE_PROJECT" \
      --boot-disk-size "${BOOT_DISK_GB}GB" --boot-disk-type "$BOOT_DISK_TYPE" \
      --no-address --scopes cloud-platform \
      --labels owner=rts,role=train \
      --metadata enable-oslogin=TRUE,install-nvidia-driver=True \
      --metadata-from-file startup-script="$STARTUP" 2>&1); rc=$?
    echo "$OUT"
    if [ $rc -eq 0 ]; then
      echo "created $VM in $ZONE. It is RUNNING and billing: do the one-time setup, then stop it."
      exit 0
    fi
    if ! echo "$OUT" | grep -qiE "$CAPACITY_RE"; then
      echo "non-capacity error (quota / permission / spec) — fix it, then re-run"
      exit 1
    fi
  done
  sleep "$INTERVAL"
done
