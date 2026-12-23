#!/usr/bin/env bash
# Start or end a training wave on rts-train. Run from ARCHITECTURE or rts-ops, in a checkout.
#
#   computing/train_wave.sh --commit <sha> [--machine g4-standard-192] [--version D1.0] \
#                           [--image <uri>] cfg_a cfg_b ...
#   computing/train_wave.sh --stop      # end the wave now: mark it done, stop the VM
#
# A wave is active while metadata `queue` is set and `wave-done` != 1. scripts/gpu_watcher.py
# keeps an active wave running: it starts the VM again after a Spot preemption and keeps
# trying while there is no capacity. To pause, --stop, and later start a new wave with the
# same configs: finished ones are skipped and the interrupted one resumes from its checkpoint.
set -euo pipefail

VM="${VM:-rts-train}"
PROJECT="${PROJECT:-abruptthawmapping}"
COMMIT=""; MACHINE=""; VERSION="D1.0"; IMAGE=""; STOP=0; CONFIGS=()   # VERSION: data id naming the output tree
while [ $# -gt 0 ]; do
  case "$1" in
    --commit)  COMMIT="$2"; shift 2 ;;
    --machine) MACHINE="$2"; shift 2 ;;
    --version) VERSION="$2"; shift 2 ;;
    --image)   IMAGE="$2"; shift 2 ;;
    --stop)    STOP=1; shift ;;
    -*)        echo "unknown flag $1"; exit 2 ;;
    *)         CONFIGS+=("$1"); shift ;;
  esac
done

ZONE=$(gcloud compute instances list --project "$PROJECT" --filter="name=$VM" \
         --format="value(zone.basename())")
[ -n "$ZONE" ] || { echo "$VM does not exist — create it with computing/create_train_vm.sh"; exit 1; }

if [ "$STOP" = 1 ]; then
  gcloud compute instances add-metadata "$VM" --zone "$ZONE" --project "$PROJECT" \
    --metadata wave-done=1
  gcloud compute instances stop "$VM" --zone "$ZONE" --project "$PROJECT"
  exit 0
fi

[ -n "$COMMIT" ] || { echo "--commit <sha> is required: every wave records the code it ran"; exit 2; }
[ ${#CONFIGS[@]} -gt 0 ] || { echo "name at least one config (configs/<name>.yaml)"; exit 2; }
for c in "${CONFIGS[@]}"; do
  [ -f "configs/$c.yaml" ] || { echo "no configs/$c.yaml in this checkout"; exit 2; }
done
git fetch --quiet origin
if [ -z "$(git branch -r --contains "$COMMIT" 2>/dev/null)" ]; then
  echo "$COMMIT is not on origin — push it first; the VM fetches from GitHub"
  exit 2
fi

STATUS=$(gcloud compute instances describe "$VM" --zone "$ZONE" --project "$PROJECT" \
           --format="value(status)")
if [ "$STATUS" != TERMINATED ]; then
  echo "$VM is $STATUS — a wave starts only from a stopped VM (end the current one with --stop)"
  exit 1
fi

if [ -n "$MACHINE" ]; then
  gcloud compute instances set-machine-type "$VM" --zone "$ZONE" --project "$PROJECT" \
    --machine-type "$MACHINE"
fi

WAVE="w$(date -u +%Y%m%d-%H%M)"
META="^|^queue=${CONFIGS[*]}|commit=$COMMIT|wave-id=$WAVE|wave-done=0|version=$VERSION"
if [ -n "$IMAGE" ]; then META="$META|image=$IMAGE"; fi
gcloud compute instances add-metadata "$VM" --zone "$ZONE" --project "$PROJECT" --metadata "$META"
gcloud compute instances update "$VM" --zone "$ZONE" --project "$PROJECT" --update-labels "job=$WAVE"
echo "wave $WAVE: ${#CONFIGS[@]} config(s) at ${COMMIT:0:12} on $VM ($ZONE)"
gcloud compute instances start "$VM" --zone "$ZONE" --project "$PROJECT" \
  || echo "start failed (no Spot capacity?) — scripts/gpu_watcher.py keeps trying every 5 min"
