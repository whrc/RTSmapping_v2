#!/usr/bin/env bash
# Run one command in the training image on rts-train, with the mounts of a training run.
#
#   bash run_in_train_image.sh <commit> <command ...>            (run it ON the VM)
#   bash run_in_train_image.sh 6679457 python scripts/eval_cgm.py score --polygons ...
#
# For a one-off GPU job: scoring, calibration, a check. It can run next to a wave, or on a VM
# that was started by hand (computing/gpu_operations.md §2: set watcher=off first).
#
# The command runs in /app, which is this script's own checkout of <commit> (/opt/rts/oneoff).
# The wave's checkout (/opt/rts/RTSmapping_v2), which every training container mounts, is not
# touched, so a job can use newer code than the wave. /outputs is /mnt/outputs, as in a training
# run. The image is the one a running training container uses, else the newest rts-train image
# on the VM. The job uses GPU 0 (GPU=<n> for another) and shares it with a run that trains there.
#
# From a PC, copy this file to the VM first (gcloud compute scp); on Windows, gcloud compute ssh
# does not pass a script through stdin.
set -euo pipefail
COMMIT="${1:?usage: run_in_train_image.sh <commit> <command ...>}"; shift
[ "$#" -gt 0 ] || { echo "usage: run_in_train_image.sh <commit> <command ...>" >&2; exit 2; }
SRC=/opt/rts/RTSmapping_v2
OWN=/opt/rts/oneoff
G="sudo git -c safe.directory=$OWN -c safe.directory=$SRC -c safe.directory=$SRC/.git -c advice.detachedHead=false"

if [ ! -d "$OWN/.git" ]; then
  $G clone --quiet "$SRC" "$OWN"
  $G -C "$OWN" remote set-url origin "$($G -C "$SRC" remote get-url origin)"
fi
$G -C "$OWN" fetch --quiet origin
$G -C "$OWN" checkout --quiet --detach "$COMMIT"
echo "[one-off] /app is at $($G -C "$OWN" rev-parse --short HEAD)"

IMAGE=$(sudo docker ps --format '{{.Image}}' | grep rts-train | head -1 || true)
[ -n "$IMAGE" ] || IMAGE=$(sudo docker images --format '{{.Repository}}:{{.Tag}}' | grep rts-train | head -1 || true)
[ -n "$IMAGE" ] || { echo "no rts-train image on this VM" >&2; exit 1; }
# The cv2 typing fix of scripts/run_gpu_pool.sh (PATCH). Drop both when the image is rebuilt.
PATCH='sed -i "s/LayerId = cv2.dnn.DictValue/LayerId = object/" /usr/local/lib/python3.10/dist-packages/cv2/typing/__init__.py 2>/dev/null || true'
CMD=$(printf '%q ' "$@")

sudo docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES="${GPU:-0}" --privileged --shm-size=16g \
  --name "oneoff_$(date +%H%M%S)" -v "$OWN:/app" -v /mnt/outputs:/outputs \
  -e GOOGLE_CLOUD_PROJECT="${GCP_PROJECT:-abruptthawmapping}" \
  -e GDAL_HTTP_MAX_RETRY=3 -e GDAL_HTTP_RETRY_DELAY=1 \
  --entrypoint bash "$IMAGE" -c "set -o pipefail; ${PATCH} && ${CMD}"
