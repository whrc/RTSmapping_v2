#!/usr/bin/env bash
# Startup script for rts-train. GCE runs it as root at every boot.
#
# A boot whose metadata names an active wave (queue set, wave-done != 1) runs that wave:
# check out its commit, run the configs through scripts/run_gpu_pool.sh, then mark the wave
# done and power off. A boot without one does nothing, so the VM can be started by hand for
# setup or inspection (set metadata watcher=off first if a finished wave's queue is still in
# the metadata, or scripts/gpu_watcher.py will stop the VM).
#
# Preemption-safe: a Spot preemption stops the VM mid-wave; scripts/gpu_watcher.py starts it
# again, this script re-runs, and run_gpu_pool.sh skips finished configs and resumes the one
# in flight from its newest resume_latest-*.pth.
#
# Metadata it reads (set by computing/train_wave.sh):
#   queue      space-separated config basenames (configs/<name>.yaml)
#   commit     git SHA checked out before anything reads the tree
#   wave-id    this wave's label, carried into the heartbeat and the alerts
#   wave-done  "1" once finished
#   version    output tree /mnt/outputs/<version>, named by data id (default D1.0)
#   image      training image                                  (default rts-train:v3)
#   archive    where each finished run is copied   (default gs://rts-arctic-us/runs/<version>)
set -uo pipefail

REPO=/opt/rts/RTSmapping_v2
MD=http://metadata.google.internal/computeMetadata/v1
md() { curl -sf -H "Metadata-Flavor: Google" "$MD/$1" || true; }
attr() { md "instance/attributes/$1"; }
log() { echo "[train-startup $(date -u +%H:%M:%S)] $*"; }

NAME=$(hostname)
ZONE=$(md instance/zone | awk -F/ '{print $NF}')
PROJECT=$(md project/project-id)
QUEUE=$(attr queue); DONE=$(attr wave-done); COMMIT=$(attr commit); WAVE=$(attr wave-id)
VERSION=$(attr version); VERSION=${VERSION:-D1.0}
IMAGE=$(attr image); IMAGE=${IMAGE:-us-west1-docker.pkg.dev/abruptthawmapping/rts/rts-train:v3}
ARCHIVE=$(attr archive); ARCHIVE=${ARCHIVE:-gs://rts-arctic-us/runs/$VERSION}
HB_URI=gs://rts-arctic-us/ops/heartbeat/${NAME}.json
LOGDIR=/mnt/outputs/${VERSION}/logs

if [ -z "${QUEUE// }" ] || [ "$DONE" = "1" ]; then
  log "no active wave in metadata — idle"
  exit 0
fi
mkdir -p "$LOGDIR"

heartbeat() {  # $1: extra JSON fields, e.g. '"wave_done": true, "pool_rc": 0'
  local newest mtime line
  newest=$(ls -t "$LOGDIR"/*.log 2>/dev/null | grep -v '/pool\.log$' | head -1)
  mtime=$(stat -c %Y "$newest" 2>/dev/null || echo 0)
  line=$(tail -n 1 "$newest" 2>/dev/null | tr -d '"\\\r' | cut -c1-200)
  printf '{"at": %s, "wave_id": "%s", "log": "%s", "log_mtime": %s, "line": "%s"%s}\n' \
    "$(date +%s)" "$WAVE" "$newest" "$mtime" "$line" "${1:+, $1}" \
    | gcloud storage cp - "$HB_URI" --quiet >/dev/null 2>&1 || true
}

finish() {  # $1: extra heartbeat fields. Mark the wave done so nothing restarts it; power off.
  heartbeat "\"wave_done\": true, $1"
  # The pool's log leaves the VM too. A wave that fails at once powers the VM off, and with no
  # Spot capacity the VM cannot be started again to read the log.
  gcloud storage cp "$LOGDIR/pool.log" "$ARCHIVE/logs/pool.log" --quiet >/dev/null 2>&1 || true
  gcloud compute instances add-metadata "$NAME" --zone "$ZONE" --project "$PROJECT" \
    --metadata wave-done=1 --quiet || log "WARN: could not mark the wave done"
  log "powering off"
  shutdown -h now
  exit 0
}

# GPU and container runtime. The DLVM image ships the driver but not Docker.
for i in $(seq 1 60); do
  nvidia-smi >/dev/null 2>&1 && break
  log "waiting for nvidia-smi ($i/60)"; sleep 10
done
nvidia-smi -L >/dev/null 2>&1 || finish '"error": "no GPU visible"'
NGPU=$(nvidia-smi -L | wc -l)
if ! command -v docker >/dev/null 2>&1; then
  log "installing docker.io and the NVIDIA runtime"
  apt-get update -qq && apt-get install -y -qq docker.io \
    && nvidia-ctk runtime configure --runtime=docker && systemctl restart docker
fi
gcloud auth configure-docker us-west1-docker.pkg.dev --quiet >/dev/null 2>&1

# The wave's code, checked out before anything reads the tree (nothing else runs yet).
if [ -n "$COMMIT" ]; then
  git -c safe.directory="$REPO" -C "$REPO" fetch --quiet origin \
    && git -c safe.directory="$REPO" -C "$REPO" checkout --quiet --detach "$COMMIT" \
    || finish "\"error\": \"cannot check out $COMMIT\""
fi
log "wave $WAVE: commit $(git -c safe.directory="$REPO" -C "$REPO" rev-parse --short HEAD)," \
    "$NGPU GPU(s), version $VERSION, queue: $QUEUE"

# Heartbeat for scripts/gpu_watcher.py every 10 min while the pool runs.
( while true; do heartbeat ""; sleep 600; done ) &
HB_PID=$!

# shellcheck disable=SC2086  # QUEUE is a word list on purpose
VERSION="$VERSION" NGPU="$NGPU" IMAGE="$IMAGE" ARCHIVE_URI="$ARCHIVE" GCP_PROJECT="$PROJECT" \
  bash "$REPO/scripts/run_gpu_pool.sh" $QUEUE >> "$LOGDIR/pool.log" 2>&1
rc=$?
kill "$HB_PID" 2>/dev/null
log "pool exited rc=$rc"
finish "\"pool_rc\": $rc"
