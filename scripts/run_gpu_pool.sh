#!/usr/bin/env bash
# Dynamic multi-GPU work-pool dispatcher for the ablation program.
#
# Unlike run_ablation_queue.sh (one STATIC sequential queue per GPU — idle GPUs
# when a queue drains early), this keeps NGPU runs in flight at ALL times: when
# any run finishes, the next pending config launches on the freed GPU. Drive one
# *independent* wave per invocation; sequential-elimination dependencies
# (e.g. loss → boundary) are enforced by invoking the pool once per wave.
#
# Args are config BASENAMES → configs/<name>.yaml. Outputs match the versioned
# convention (see /mnt/outputs/README.md):
#   run dir : /outputs/<VERSION>/runs/<name>
#   mlflow  : /outputs/<VERSION>/mlflow/<name>
#   run log : /outputs/<VERSION>/logs/<name>.log
#
# Usage (detach so it survives the session):
#   nohup bash scripts/run_gpu_pool.sh phase2_scale_25 phase2_scale_50 ... \
#       > /mnt/outputs/v1.0/logs/pool.log 2>&1 &
#
# Resumable: skips any config whose run dir already has a non-crash run_summary.md
# (a summary with `best_epoch | -1` is a crash artifact → rerun). A config that was
# interrupted mid-run (Spot preemption, crash) and left a checkpoints/resume_latest-*.pth
# continues from the newest one via train.py --resume, instead of restarting at epoch 0.
# Env: VERSION (default v1.0), NGPU (default 8), ADC_PATH, GCP_PROJECT,
#      IMAGE (default rts-train:v2).
#      ADC_PATH is mounted only if the file exists; otherwise the container uses the VM's
#      service account through the metadata server (a missing path would make Docker
#      mount an empty directory — the failure computing/infrastructure.md §8 records).
#      ARCHIVE_URI (optional, e.g. gs://rts-arctic-us/runs/D1.0) — after each run, copy
#      its slim run dir (everything but resume_latest-*.pth), MLflow store and log there,
#      so a lost disk loses only the run in flight.
#      NVME_OUT (optional, e.g. /mnt/nvme_scratch) — write run/mlflow/logs to local NVMe during
#      training, then rsync keeper artifacts back to the durable /outputs/<VERSION> on each run's
#      completion (local SSD is ephemeral — lost on VM stop — so keepers must land on the boot disk;
#      that boot-disk copy is what sync_experiments.py harvests). Unset = write to /outputs directly.
# Requires bash >= 4.3 (wait -n).
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${IMAGE:-us-west1-docker.pkg.dev/abruptthawmapping/rts/rts-train:v2}"
# ${HOME:-}: GCE runs a VM's startup script with no HOME, and under `set -u` a bare $HOME ends the pool.
ADC="${ADC_PATH:-${HOME:-}/.config/gcloud/application_default_credentials.json}"
ARCHIVE_URI="${ARCHIVE_URI:-}"
adc_args=()
[ -f "${ADC}" ] && adc_args=(-v "${ADC}:/gcp_adc.json:ro" -e GOOGLE_APPLICATION_CREDENTIALS=/gcp_adc.json)
PATCH='sed -i "s/LayerId = cv2.dnn.DictValue/LayerId = object/" /usr/local/lib/python3.10/dist-packages/cv2/typing/__init__.py 2>/dev/null || true'

VERSION="${VERSION:-v1.0}"
NGPU="${NGPU:-8}"
# Shared, persistent HF cache (foundation-encoder weights) — avoids re-downloading into each
# ephemeral --rm container and the anonymous-Hub rate limits under concurrent downloads.
HF_CACHE="${HF_CACHE:-/mnt/outputs/hf_cache}"
mkdir -p "${HF_CACHE}" 2>/dev/null || sudo mkdir -p "${HF_CACHE}"
OUTROOT="/mnt/outputs/${VERSION}"
mkdir -p "${OUTROOT}"/{runs,mlflow,logs} 2>/dev/null || sudo mkdir -p "${OUTROOT}"/{runs,mlflow,logs}

# Optional local-NVMe scratch for the hot run output (see Env note above). HOTROOT is where the
# container writes during training; on the boot disk it IS OUTROOT (so run_one's sync-back no-ops).
#
# HOTROOT is a HOST path (used by the sync-back rsync). HOTROOT_C is the SAME tree as seen from
# INSIDE the container, and is what --out-dir / MLFLOW_TRACKING_URI / tee must use. The two differ
# on the boot disk, where /mnt/outputs is bind-mounted at /outputs — passing the host path there
# makes the container write into its own ephemeral layer, which --rm then destroys (silently,
# apart from a `tee: No such file or directory` line at startup). That cost 3 completed runs on
# 2026-07-29. In NVMe mode they coincide because the scratch tree is bind-mounted at its own path.
NVME_OUT="${NVME_OUT:-}"
if [ -n "${NVME_OUT}" ]; then
  HOTROOT="${NVME_OUT}/${VERSION}"
  HOTROOT_C="${HOTROOT}"
  mkdir -p "${HOTROOT}"/{runs,mlflow,logs} 2>/dev/null || sudo mkdir -p "${HOTROOT}"/{runs,mlflow,logs}
else
  HOTROOT="${OUTROOT}"
  HOTROOT_C="/outputs/${VERSION}"
fi

run_one() {  # $1=name  $2=gpu  — one container to completion (blocking; called in background)
  local name="$1" gpu="$2"
  sudo docker rm "${name}" >/dev/null 2>&1 || true
  # Interrupted earlier? Continue from the newest resume snapshot (host path to find it,
  # container path to pass it). Zero-padded epochs, so a lexical sort is an epoch sort.
  local resume=() latest
  latest=$(ls "${HOTROOT}/runs/${name}/checkpoints/"resume_latest-*.pth 2>/dev/null | sort | tail -1)
  if [ -n "${latest}" ]; then
    resume=(--resume "${HOTROOT_C}/runs/${name}/checkpoints/$(basename "${latest}")")
    echo "[pool] $(date) RESUME ${name} from $(basename "${latest}")"
  fi
  # In NVMe mode, expose the scratch tree at the same path in-container so --out-dir resolves.
  local nvme_mount=()
  [ -n "${NVME_OUT}" ] && nvme_mount=(-v "${NVME_OUT}:${NVME_OUT}")
  # --privileged exposes ALL GPUs regardless of `--gpus device=N`, so pin via
  # CUDA_VISIBLE_DEVICES (see run_ablation_queue.sh note, fixed 2026-06-13).
  sudo docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES="${gpu}" --privileged --shm-size=16g \
      --name "${name}" \
      -v "${REPO}:/app" -v /mnt/outputs:/outputs "${nvme_mount[@]}" \
      -v "${HF_CACHE}:/root/.cache/huggingface" -e HF_HOME=/root/.cache/huggingface \
      "${adc_args[@]}" \
      -e GOOGLE_CLOUD_PROJECT="${GCP_PROJECT:-abruptthawmapping}" \
      -e MLFLOW_TRACKING_URI="file://${HOTROOT_C}/mlflow/${name}" \
      -e GDAL_HTTP_MAX_RETRY=3 -e GDAL_HTTP_RETRY_DELAY=1 \
      --entrypoint bash "$IMAGE" \
      -c "set -o pipefail; ${PATCH} && python scripts/train.py --config configs/${name}.yaml \
            --out-dir ${HOTROOT_C}/runs/${name} ${resume[*]} 2>&1 | tee -a ${HOTROOT_C}/logs/${name}.log"
  # NVMe mode: persist keepers to the durable boot-disk OUTROOT (harvest reads there), then free the
  # NVMe copy. HOTROOT==OUTROOT on the boot disk → the paths match and this whole block is skipped.
  if [ -n "${NVME_OUT}" ]; then
    sudo mkdir -p "${OUTROOT}"/{runs,mlflow,logs}
    if sudo rsync -a "${HOTROOT}/runs/${name}/" "${OUTROOT}/runs/${name}/" \
       && sudo rsync -a "${HOTROOT}/mlflow/${name}/" "${OUTROOT}/mlflow/${name}/"; then
      sudo cp -f "${HOTROOT}/logs/${name}.log" "${OUTROOT}/logs/${name}.log" 2>/dev/null || true
      sudo rm -rf "${HOTROOT}/runs/${name}" "${HOTROOT}/mlflow/${name}"
    else
      echo "[pool] $(date) WARN sync-back FAILED for ${name} — kept on NVMe at ${HOTROOT}/runs/${name}"
    fi
  fi
  # Off-disk copy of the finished run (the slim archive convention: no resume snapshots).
  if [ -n "${ARCHIVE_URI}" ]; then
    if gcloud storage rsync -r -x 'resume_latest-.*\.pth$' \
         "${OUTROOT}/runs/${name}" "${ARCHIVE_URI}/runs/${name}" --quiet \
       && gcloud storage rsync -r "${OUTROOT}/mlflow/${name}" "${ARCHIVE_URI}/mlflow/${name}" --quiet \
       && gcloud storage cp "${OUTROOT}/logs/${name}.log" "${ARCHIVE_URI}/logs/${name}.log" --quiet; then
      echo "[pool] $(date) ARCHIVED ${name} -> ${ARCHIVE_URI}"
    else
      echo "[pool] $(date) WARN archive copy FAILED for ${name} — still on local disk"
    fi
  fi
}

queue=("$@")
# GPUS (optional): explicit space-separated GPU indices to use (e.g. "0 1 2 3 4 6"
# to skip GPUs already busy with non-pool runs). Falls back to 0..NGPU-1.
if [ -n "${GPUS:-}" ]; then free_gpus=(${GPUS}); else free_gpus=(); for ((g=0; g<NGPU; g++)); do free_gpus+=("$g"); done; fi
declare -A pid_gpu pid_name   # pid -> gpu, pid -> name
i=0

while (( i < ${#queue[@]} )) || (( ${#pid_gpu[@]} > 0 )); do
  # Fill every free GPU with the next pending config.
  while (( ${#free_gpus[@]} > 0 )) && (( i < ${#queue[@]} )); do
    name="${queue[$i]}"; ((i++))
    out="${OUTROOT}/runs/${name}"
    if [ -f "${out}/run_summary.md" ] && ! grep -q 'best_epoch | -1' "${out}/run_summary.md"; then
      echo "[pool] $(date) SKIP ${name} (run_summary.md exists)"; continue
    fi
    gpu="${free_gpus[0]}"; free_gpus=("${free_gpus[@]:1}")
    run_one "${name}" "${gpu}" &
    pid=$!; pid_gpu[$pid]="${gpu}"; pid_name[$pid]="${name}"
    echo "[pool] $(date) START ${name} on GPU ${gpu} (pid ${pid})"
  done

  (( ${#pid_gpu[@]} > 0 )) || continue
  wait -n   # block until ANY background run exits
  # Reclaim every GPU whose run has finished (wait -n doesn't say which).
  for pid in "${!pid_gpu[@]}"; do
    if ! kill -0 "${pid}" 2>/dev/null; then
      gpu="${pid_gpu[$pid]}"; free_gpus+=("${gpu}")
      echo "[pool] $(date) END ${pid_name[$pid]} on GPU ${gpu}"
      unset 'pid_gpu[$pid]' 'pid_name[$pid]'
    fi
  done
done
echo "[pool] $(date) ALL DONE (${#queue[@]} configs)"
