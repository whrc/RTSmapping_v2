# Job machines — how the GPU and CPU VMs are run

How to create, run, recover and stop the machines that do the paid work: the training VM
`rts-train`, the CPU VM `rts-cpu`, and the per-year inference fleets `rts-infer-<year>`, plus
the watcher on `rts-ops` that keeps them honest. Machine registry: [README.md](README.md).
Projects, quota, prices and the cost model: [infrastructure.md](infrastructure.md) §3a and §5.

**Decisions this rests on (2026-11-18).** No fixed budget cap: minimise cost per result, but do
not trade schedule for small savings, and pay a little where it makes the system simpler.
Training runs on G4 (RTX PRO 6000) Spot. The inference GPU is chosen at the 2019 launch (§5).
Machines stop when their work is finished; there are no hard time limits.

---

## 1. Rules

- **Stopped machines are fine where they make things simpler.** `rts-train` and `rts-cpu`
  keep their disks between jobs (≈ $70/month together), so a new wave or job is "start the
  VM", with no setup. Each has its own checkout, moved only between jobs and never under a
  running one (the `rts-ops` lesson in [pdg_migration.md](pdg_migration.md) §4a). A fleet keeps
  nothing — all inference state is in GCS — so it is deleted after its year.
- **Spot only where preemption is already handled**: fleets (the MIG recreates a preempted VM
  and the claim queue reclaims its shard) and `rts-train` (the watcher restarts it and the
  pool resumes the run). `rts-cpu` is on-demand: its jobs are short, `tile_grid` cannot resume
  mid-run, and Spot would save about $1/h.
- **Machines stop when their work is finished.** `rts-train` powers itself off at the end of
  its queue; an `rts-cpu` job ends with `sudo shutdown -h now`; the watcher resizes a finished
  fleet to 0.
- **The watcher does the routine; you or Claude Code decide the rest** (§2). It never switches
  GPU types or zones on its own.
- **Everything in us-west1**, beside the imagery, the outputs and the Artifact Registry.
  Training reads `gs://rts-arctic-us` (US multi-region), which is free from us-west1 too.
- **Labels**: `owner=rts`, `role=train|cpu|infer`, `job=<wave>|<year>`. Costs are read by label.
- VMs run as the default compute service account (`roles/editor` on the project).

**When each machine is created.** Nothing exists before it has a job:

| Machine | Created when |
|---|---|
| `rts-cpu` | when the first heavy CPU job is ready (2019's `tile_grid`, the G4 image build) |
| `rts-train` | when the G4 stack starts: right after the image builds, so the benchmark and re-baseline (§3.4) surface capacity or image problems early. It then waits stopped (≈ $35/month) |
| `rts-infer-<year>` | when that year's Planet and S2 have both landed and §5 has fixed the GPU type |
| the watcher's cron | with the first GPU VM |

---

## 2. The watcher — `scripts/gpu_watcher.py`

One pass every 5 minutes from cron on `rts-ops`; a reboot cannot orphan it. Thresholds live in
[`configs/gpu_watcher.yaml`](../configs/gpu_watcher.yaml).

| Machine | State | Action |
|---|---|---|
| `rts-train` | stopped, wave active (`queue` set, `wave-done` ≠ 1) | start it — Spot preemption, or a start that found no capacity |
| `rts-train` | stopped that way for 3 h | alert once: no Spot capacity? |
| `rts-train` | running, wave done | stop it (its power-off failed) |
| `rts-train` | running, wave active, newest log line older than 60 min (after the first hour of a boot) | alert once: stuck |
| `rts-train` | stopped, wave just finished | announce once, with the pool's exit code |
| `rts-infer-<year>` | every shard done | resize to 0, announce |
| `rts-infer-<year>` | size > 0 but no VM running for 3 h | alert once: no Spot capacity? |
| `rts-cpu`, or `rts-train` without a wave | running 12 h | a reminder, never a stop |

It touches only resources labelled `owner=rts` whose names match `rts-train*`, `rts-cpu*` or
`rts-infer-<four digits>`, and only starts, stops or resizes — it never creates or deletes.
A pilot fleet named anything else is invisible to it and must be deleted by hand.

**Working on a VM by hand:** set `watcher=off` first, or the watcher may stop it (a running
`rts-train` whose last wave is done) — and clear it afterwards:

```bash
gcloud compute instances add-metadata rts-train --zone <zone> --metadata watcher=off
gcloud compute instances remove-metadata rts-train --zone <zone> --keys watcher
```

While `watcher=off` is set, nothing stops the VM for you. So schedule a power-off on the VM itself
as soon as it answers (`sudo shutdown -h +120`), before the work starts: a session that is lost
then cannot leave the VM running. Stop the VM yourself when the work is done. This was used on
2026-12-29 for the scoring of `cgm_avg_seed42` (27 min of VM time).

**What a person or Claude Code reads first:**

```bash
python scripts/gpu_watcher.py --status     # every owner=rts machine, its job, and what the watcher would do
python scripts/gpu_watcher.py --dry-run    # the actions of the next pass, without taking them
python interannual_inference/status.py     # the year × stage matrix
```

**Install on `rts-ops`** (as `$U`, the user whose `gcloud` login and ADC exist there):

```
# /etc/cron.d/rts-gpu-watcher
*/5 * * * * $U cd /opt/rts/gpu_watcher/RTSmapping_v2 && /opt/rts/venv/bin/python scripts/gpu_watcher.py >> /mnt/outputs/gpu_watcher/watcher.log 2>&1
```

Installed 2026-12-27 with `$U` = `rtsmapping_woodwellclimate_org`. The watcher runs from a checkout
of its own, `/opt/rts/gpu_watcher/RTSmapping_v2` (a clone of `main`). The shared checkout
`/opt/rts/RTSmapping_v2` stays on the commit that the jobs running from it need, so it cannot follow
`main`. After a change to `scripts/gpu_watcher.py` or `configs/gpu_watcher.yaml`, run `git pull` in
the watcher's checkout.

**`rts-ops` is the single point of failure.** If it is down for hours, nobody restarts a
preempted training VM or stops a finished fleet. Keep it on while any GPU job runs
([control_node.md](control_node.md) §5).

---

## 3. Training on `rts-train`

### 3.1 Create it once

```powershell
bash computing/create_train_vm.sh      # g4-standard-48, Spot, retries until a zone has capacity
```

It boots with no wave, so its startup script ([`train_vm_startup.sh`](train_vm_startup.sh))
does nothing and the VM waits for setup.

### 3.2 One-time setup on the VM

Over IAP (`gcloud compute ssh rts-train --zone <zone> --tunnel-through-iap`):

```bash
nvidia-smi                       # driver >= 580.95.05 and an RTX PRO 6000; else use the ubuntu-2404 DLVM family
sudo mkdir -p /opt/rts /mnt/outputs/v1.0/staging
sudo git clone https://github.com/whrc/RTSmapping_v2.git /opt/rts/RTSmapping_v2   # public: no credential on the VM
sudo apt-get update && sudo apt-get install -y docker.io && sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
sudo gcloud auth configure-docker us-west1-docker.pkg.dev --quiet
sudo docker pull us-west1-docker.pkg.dev/abruptthawmapping/rts/rts-train:v3   # or build it here, see below
# D1.0 at the physical paths the configs read: data_root (RGB, labels, EXTRA/NDVI,
# metadata.csv, splits.yaml) and the normalization stats. ~45 GiB, free from us-west1.
sudo gcloud storage rsync -r gs://rts-arctic-us/training/v1.0 /mnt/outputs/v1.0/data_local
sudo gcloud storage rsync -r gs://rts-arctic-us/RTS_MODEL_V2/staging/v1_splits /mnt/outputs/v1.0/staging/v1_splits
sudo docker run --rm --gpus all --entrypoint python us-west1-docker.pkg.dev/abruptthawmapping/rts/rts-train:v3 \
  -c "import torch; print(torch.cuda.get_device_capability())"       # (12, 0)
sudo shutdown -h now
```

`rts-train:v3` was built on `rts-train` itself during this setup (2026-12-27), with the two commands
in the header of [`Dockerfile.train_v3`](Dockerfile.train_v3), and pushed from there; no `rts-cpu` was
created for it. In the pushed image `torch.cuda.get_arch_list()` includes `sm_120`, the capability on
the RTX PRO 6000 is `(12, 0)`, and a bf16 convolution runs on the GPU. Its digest is
`sha256:488a9844e8b3dc3dc2d9985c7a9ae44246268dc62b510716f3497ff1a0b2477a`.

The VM's service account can read `rts-arctic-us`: it holds `roles/editor` in
`abruptthawmapping`. (`scripts/stage_local.py` says otherwise; that was true of PDG VMs, and it
copies only `PLANET-RGB/` and `labels/`, not `EXTRA/` or the split files.)

### 3.3 A wave

From a checkout on `ARCHITECTURE` or `rts-ops`, after pushing the commit:

```bash
computing/train_wave.sh --commit <sha> cfg_a cfg_b cfg_c                     # 1 GPU
computing/train_wave.sh --commit <sha> --machine g4-standard-192 s42 s43 s44 # 4 GPUs, one config each
computing/train_wave.sh --stop                                               # end a wave early
```

[`train_wave.sh`](train_wave.sh) writes the wave into the VM's metadata (`queue`, `commit`,
`wave-id`, `wave-done=0`) and starts it. At boot the startup script checks out that commit, runs
the queue through [`run_gpu_pool.sh`](../scripts/run_gpu_pool.sh), writes a heartbeat to
`gs://rts-arctic-us/ops/heartbeat/rts-train.json` every 10 min, marks the wave done and powers
off. Outputs go to `/mnt/outputs/D1.0/{runs,mlflow,logs}` (`--version` names the tree by data
id), and each finished run is copied to `gs://rts-arctic-us/runs/D1.0/`. When the wave ends, the
pool's own log goes there too (`logs/pool.log`), so a wave that failed can be read while the VM
is off.

The VM runs the startup script from its metadata, not from the checkout. After a change to
`train_vm_startup.sh`, install it again while the VM is stopped:

```powershell
gcloud compute instances add-metadata rts-train --zone <zone> --project abruptthawmapping --metadata-from-file startup-script=computing/train_vm_startup.sh
```

A preemption stops the VM; the watcher starts it again and the pool resumes the interrupted
run from its newest `resume_latest-*.pth`. Those are written at validation epochs (every 5),
so a preemption costs at most ~1 h. A resumed run logs into a second MLflow run; its
`run_summary.json`, which the ledger reads, covers the whole run. To pause, `--stop`, then
start a new wave with the same configs later: finished ones are skipped.

**The first preemption, 2026-12-28** (`cgm_avg_seed42`, the fifth run of wave `w20261227-2004`).
The VM was preempted at 20:43 UTC, 15 s before the end of epoch 53. Spot had no G4 capacity for
5.1 h, and a start at 01:46 UTC found some. The boot found the wave active. The pool skipped the
four finished runs and resumed `cgm_avg_seed42` from `resume_latest-0050.pth` at epoch 51. The
early stop kept its best value and its count of validations without a gain. The run stopped at
epoch 60, and the wave ended as a wave with no preemption does: archive, `wave-done=1`, power-off.
The preemption cost 19 min of training (epochs 51 and 52 ran twice, and epoch 53 was lost), which
is $0.35, and 5.1 h of waiting, which is free. Three things it showed:

- `training_duration_s` in `run_summary.json` counts the last session only (1.09 h of 4.58 h
  here). Add the sessions from `train.log` when the time of a resumed run matters.
- The epochs after a resume do not repeat the first session bit for bit (the training loss of
  epoch 51 was 0.00180 before the preemption and 0.00165 after it).
- Two loops tried to start the VM: the watcher, every 5 min (58 failed starts), and a loop on the
  PC, every 75 s (182 failed starts, then the start that worked). The watcher counted the time
  without capacity only while it saw the VM `TERMINATED`. One of its passes saw the VM in the
  middle of a start by the other loop, and its count began again. So its alert came 4.3 h after
  the preemption and not 3 h after it (`state.json`: posted at 01:00 UTC, counted from 22:00 UTC).
  The watcher now counts in every state but `RUNNING` (`waits_to_start`); its checkout on
  `rts-ops` gets the change with `git pull` once it is on `main`. Leave the restart to the
  watcher alone all the same.

A wave that ends gives its Spot capacity back, and the next wave has to find capacity again.
On 2026-12-27 the benchmark wave ended at 20:03 UTC, and the start of the next wave one
minute later found none. When the configs of two waves are ready, put them in one queue.

### 3.4 First waves: benchmark, then re-baseline

1. **Benchmark** — done 2026-12-27: `bench_g4_w8` and `bench_g4_w40`, two epochs of
   `aug_trivialaugment_deploy` at `training.num_workers` 8 and 40, on g4-standard-48. An epoch
   took 31–35 s at 8 workers and 34–36 s at 40, and at 8 the GPU was already at 99 %. So the
   G4 stack keeps the 8 workers of `base_v2_fast.yaml` and needs no base config of its own.
   With 40 workers the run also needed 7 min from its last log line to its end in the
   pool's log, against 1.5 min with 8.
   The numbers are in [infrastructure.md](infrastructure.md) §3a. The two epochs are the first
   stage of the schedule (backbone frozen, one negative per positive), so they do not give the
   time or the cost of a full run. The re-baseline gives those.
2. **Re-baseline** — the locked recipe at seeds 42/43/44:
   `aug_trivialaugment_deploy_g4_seed42`, `_seed43`, `_seed44`. They are M1.0's configs under
   new run names, because a run's name is its path in the archive and its row in the ledger,
   and M1.0's runs keep theirs. Pass: mean within G = 0.0112 of M1.0's 0.9218. This separates
   the stack change from the coming data change; the new data's own baseline then runs on the
   same stack.

   **Result on 2026-12-28: pass, by 0.0015.** The mean of the three G4 runs is 0.9121, which is
   0.0097 below M1.0's 0.9218 and inside G.

   | seed | G4: best smoothed PR-AUC | G4: stopped at epoch | M1.0 on the old node: best smoothed PR-AUC | G4 minus M1.0 |
   |---:|---:|---:|---:|---:|
   | 42 | 0.9134 | 60 | 0.9167 | −0.0033 |
   | 43 | 0.9128 | 60 | 0.9216 | −0.0088 |
   | 44 | 0.9102 | 60 | 0.9270 | −0.0168 |
   | mean | 0.9121 | | 0.9218 | −0.0097 |

   **The G4 stack trains this recipe about 0.010 lower than the old node did.** The pass says
   that this is inside the tolerance that was fixed before the runs. It does not say that the
   two stacks are equal. Each of the three G4 runs is below each of the three M1.0 runs, and if
   the stack made no difference, that order would occur in one case out of twenty. The three G4
   runs lie within 0.0032 of each other, and the three M1.0 runs within 0.0103.

   The difference first shows at the validation of epoch 35. That is the first validation after
   epoch 31, where the schedule goes from 5 to 10 negative tiles for each positive tile, so that
   a batch of 32 has 2 positive tiles and no longer 5. Up to epoch 30 the G4 runs are not lower:
   the mean of their three validations is 0.010 and 0.038 above that of the M1.0 runs at epochs
   5 and 10, and within 0.004 of it from epoch 15 to epoch 30. From epoch 30 to epoch 35 the
   PR-AUC rises in all three M1.0 runs, by 0.002 to 0.010, and falls in all three G4 runs, by
   0.006 to 0.011. At epoch 35 each G4 run is 0.009 to 0.016 below the lowest M1.0 run. From
   epoch 35 to epoch 60 the mean of the G4 runs is 0.004 to 0.027 below that of the M1.0 runs.
   Whether the stage with 2 positive tiles in a batch is the cause is not tested.

   `best_smoothed` rises only on a gain of at least 0.005 (the `min_delta` of the early stop),
   so it is not always the highest smoothed value of a run. Read by the highest smoothed value,
   the runs are 0.9134, 0.9128 and 0.9144 on G4 and 0.9198, 0.9238 and 0.9270 for M1.0, and the
   two means differ by 0.0100. So the difference does not come from that rule.

   **What follows.** A result of the G4 stack is compared with these three runs (mean 0.9121),
   and not with M1.0's 0.9218. The cause of the difference is not known. What was checked is
   below. Finding the cause needs training runs, and none is planned.

   What was checked on 2026-12-28:

   - *The evaluation is the same on both stacks.* `scripts/eval_cgm.py gate` read the three
     M1.0 checkpoints on `rts-train` with the wave's code. Each is the checkpoint of epoch 40.
     Their PR-AUC is 0.9161, 0.9217 and 0.9301, and the M1.0 logs have 0.9161, 0.9216 and 0.9302
     at epoch 40. So the same weights give the same value, and a difference between the runs
     comes from the training.
   - *The config is the same.* The resolved configs of the M1.0 run and the G4 run at seed 43
     differ only in the run name, the label of the data version and the bucket of one path.
   - *The code.* The commits since 2026-06-22 that touch the training are switched off in this
     config (the minimum mapping unit, the annealing of the augmentation, `cgm`, extra data
     roots, the tile allowlist), or they act only on a resume. A read of their diff found none
     that changes this recipe.
   - *What differs.* The GPU, and PyTorch: 2.8 in `rts-train:v3`, 2.4 on the old node.
     `segmentation-models-pytorch`, `timm`, `albumentations`, `numpy` and `scipy` have the same
     versions. `torchvision` and Pillow differ too, but no module of the data path, the model,
     the loss or the training loop imports them: the augmentation (`data/transforms.py`) uses
     `albumentations`, `numpy` and `scipy`.

### 3.5 Harvest

On `ARCHITECTURE`, copy the run summaries down and run the usual ritual (`CLAUDE.md`):

```powershell
gcloud storage rsync -r --exclude=".*checkpoints/.*" gs://rts-arctic-us/runs/D1.0/runs E:\rts_runs\D1.0
python scripts/sync_experiments.py --runs-dir E:\rts_runs\D1.0
```

The `--exclude` leaves the checkpoints in the archive. An archived run is 1.65 GB, and all but
10 MB of it is checkpoints, which the harvest does not read.

### 3.6 A one-off job in the training image

A job that needs the GPU and the training data but is not a training run (scoring, calibration,
a check) runs on the VM through [`run_in_train_image.sh`](run_in_train_image.sh):

```bash
bash run_in_train_image.sh <sha> python scripts/eval_cgm.py score ...
```

The command runs in the training image with the mounts of a training run, in a checkout of
`<sha>` that belongs to the script. The wave's checkout is not touched, so the job may use
newer code than the wave. The job can run next to a wave: it shares GPU 0 with the run that
trains there, and that run is slower while the job works. A wave powers the VM off when its
last run ends, so a job on that last run needs the VM started by hand (§2: `watcher=off`
first, and clear it afterwards).

---

## 4. Inference fleets — `rts-infer-<year>`

### 4.1 Per year

1. **Light stages on `rts-ops`:** `drive.py --year Y` runs `quad_index`, `s2_index` and
   `drift_check`, then waits for the sign-off. Upload the two indexes to the run base, where
   the fleet reads them:
   `gcloud storage cp /mnt/outputs/inference/{quad_index_Yq3.csv,s2_index_Y_south.csv} gs://rts-arctic-usw1/inference/Yq3_south/`
2. **Heavy stages on `rts-cpu`** (`tile_grid` holds the whole grid in memory — tens of GB — and
   `shard` loads the 3.6 GB tile list; `rts-ops` has 8 GB). The year's state moves with the work:

   ```bash
   # on rts-cpu
   gcloud storage cp gs://rts-arctic-usw1/interannual_inference/state/Y.json /mnt/outputs/interannual_inference/state/Y.json
   gcloud storage cp gs://rts-arctic-usw1/inference/Yq3_south/quad_index_Yq3.csv /mnt/outputs/inference/
   python interannual_inference/run_stage.py --year Y --stage tile_grid
   python interannual_inference/run_stage.py --year Y --stage shard      # both mirror state to GCS
   sudo shutdown -h now
   # back on rts-ops: take the state back before anything else drives the year
   gcloud storage cp gs://rts-arctic-usw1/interannual_inference/state/Y.json /mnt/outputs/interannual_inference/state/Y.json
   ```

   Never drive one year from both hosts at once. Record `tile_grid` and `shard` wallclock and
   peak memory in [infrastructure.md](infrastructure.md) §3a.
3. **Imagery to Standard** (§4.2), for a year that arrived more than 30 days ago.
4. **Fleet:** `drive.py --year Y` on `rts-ops` reaches `infer`, which runs
   [`create_inference_fleet.sh`](create_inference_fleet.sh) with the shape in
   `interannual_inference/config.yaml` `fleet:`. Watch with
   `python scripts/inference_progress.py --base gs://rts-arctic-usw1/inference/Yq3_south --watch 60`.
5. The watcher resizes the fleet to 0 when every shard is done. Then `reconcile` on `rts-ops`,
   `merge` and `vectorize` on `rts-cpu` (record their time and memory — nothing records them yet),
   review chips. The imagery returns to Coldline by the bucket rule, with no step here (§4.2).
6. **Teardown:**
   `gcloud compute instance-groups managed delete rts-infer-Y --region us-west1` (or `--zone`),
   then `gcloud compute instance-templates delete rts-infer-Y`.

### 4.2 Storage class around a run

Coldline reads bill $0.02/GB plus $0.01 per 1,000 GETs, which for a year of per-tile reads
could cost more than the GPUs. So a year waits on Coldline and is read on Standard. The bucket
rule is not changed for this (decided 2026-12-23, with the numbers, in
[infrastructure.md](infrastructure.md) §4): everything under `global_quarterly/` and `S2_RGB/`
goes to Coldline 30 days after it arrives.

- **Right before a year's fleet starts**, on `rts-cpu`, inside a detached container (snap
  `gcloud` dies with the SSH session — [review_campaign.md](../post-inference/review_campaign.md) §4.4):
  `gcloud storage objects update "gs://rts-arctic-usw1/global_quarterly/Y/**" --storage-class=STANDARD`,
  and the same for `S2_RGB/Y_south/`. About $400 a year in retrieval, plus a small
  early-deletion charge for objects under 90 days in Coldline. A year that arrived less than
  30 days ago is still on Standard and needs nothing.
- **After the run, nothing by hand.** The rewrite makes new objects, so the same rule sends
  them back to Coldline 30 days later. If the per-tile reads are still going after 25 days,
  rewrite the year again.
- **Check on the first year** that the rewrite reset the objects' creation time (one
  `gcloud storage objects describe`, field `creation_time`). If it did not, the rule would turn
  the year cold again within a day; then, and only then, take that year out of the rule for the
  length of its run.

---

## 5. Choosing the inference GPU — deferred to the 2019 launch

| GPU (Spot, us-west1) | $/GPU-h | tiles/s per GPU | GPU cost per year | Note |
|---|---|---|---|---|
| L4 (g2-standard-12) | 0.60 | 4.2 measured | $1,650 | the only measured rate; all three zones |
| A100-40GB (a2-highgpu-1g) | 2.19 | 20–25 estimated | $1,000–1,250 | same image and Ampere family as the 2025 map; us-west1-b only |
| RTX PRO 6000 (g4-standard-48) | 1.36 | 20–30 estimated | $520–790 | needs an inference image on the G4 base; `boot_disk_type: hyperdisk-balanced` |
| H100 (a3-highgpu-1g) | 6.59 | 35–50 estimated | $1,500–2,200 | on-demand quota 0 |

Estimates scale the measured A100-80GB rate by memory bandwidth (the measured L4/A100 ratio
matches their bandwidth ratio). To decide (≈ 2 h, ≈ $10):

1. **Pilot** on a scratch base, never the production one, so no year mixes hardware: copy a few
   2019 shards to `gs://rts-arctic-usw1/inference/pilot_2019/`, then per candidate
   `NAME=rts-infer-pilot-<gpu> YEAR=2019 RUN_BASE=gs://…/pilot_2019 … bash computing/create_inference_fleet.sh`
   with `N_VMS=1`. Read tiles/s per GPU from `inference_progress.py`; delete the pilot fleets.
2. **Agreement**, only if the choice is not A100 with `rts-infer:v1`: re-run ~2,000 delivered
   2025 tiles on it and compare with the delivered probabilities (pass, e.g., ≥ 99.9 % of pixels
   on the same side of 0.65). Needs the 2025 quad index regenerated — the committed one points at
   the deleted `gs://pdg-planet-data` — and a small comparison script.
3. Write the shape into `interannual_inference/config.yaml` `fleet:` and the pilot numbers into
   [infrastructure.md](infrastructure.md) §3a.

---

## 6. `rts-cpu`

Create once (on-demand, kept stopped between jobs):

```powershell
gcloud compute instances create rts-cpu --project abruptthawmapping --zone us-west1-b `
  --machine-type n2-highmem-32 --image-family ubuntu-2204-lts --image-project ubuntu-os-cloud `
  --boot-disk-size 500GB --boot-disk-type pd-balanced --no-address --scopes cloud-platform `
  --labels owner=rts,role=cpu --metadata enable-oslogin=TRUE
```

One-time setup, as on `rts-ops` ([pdg_migration.md](pdg_migration.md) §5b): Docker, the repo
at `/opt/rts/RTSmapping_v2`, the venv at `/opt/rts/venv`, `rts-train:v2` pulled, and a user ADC
(`gcloud auth application-default login --no-browser`) — the interannual stages mount it into
their container, and a missing file would be mounted as an empty directory. Run each job in
`tmux` and end it with `sudo shutdown -h now`. Resize between jobs if one needs more memory
(`gcloud compute instances set-machine-type` while stopped).

---

## 7. How it fails

| Failure | What happens | Who acts |
|---|---|---|
| Spot preemption of a fleet VM | The MIG recreates it; its shard's claim goes stale and another worker reclaims it (exactly-once held over 41.57 M tiles in 2025) | nobody |
| Spot preemption of `rts-train` | The VM stops; the watcher starts it on its next pass; the pool resumes the run (≤ 5 epochs lost) | watcher |
| No Spot capacity | The watcher keeps restarting `rts-train`, the MIG keeps creating; alert after 3 h. A regional MIG spreads over three zones; A100 has only us-west1-b | you / Claude Code: wait, change shape or zone, or go on-demand |
| A worker or a run hangs | Inference: the worker's stall watchdog kills it at 900 s and Docker restarts it. Training: the log stops moving and the watcher alerts | nobody / you |
| A training run crashes | The pool moves on; the crashed config (`best_epoch \| -1`) re-runs in the next wave | you |
| `rts-ops` reboots | Cron resumes; Heidi's `tmux` loops need a manual restart, as today | Heidi / you |
| `rts-ops` down for hours | Nobody restarts preempted training or stops a finished fleet | keep `rts-ops` on |
| `rts-train`'s disk is lost | In-flight runs are lost; finished runs are already in `gs://rts-arctic-us/runs/` | re-run |

**Before you change shape or zone, ask where the capacity is.** Compute Engine's capacity advice
gives a Spot machine type in a region an *obtainability* score from 0 to 1 (the chance that the VM
starts), an estimated uptime, and the zone it recommends. Its capacity history gives the Spot price
and the share of Spot VMs preempted per day. Both only read. `gcloud alpha compute advice capacity`
asks the same, but it needs Alpha Access, which this project does not have, so call the beta API:

```bash
API=https://compute.googleapis.com/compute/beta/projects/abruptthawmapping/regions/us-west1/advice
AUTH="Authorization: Bearer $(gcloud auth print-access-token)"
curl -s -X POST -H "$AUTH" -H "Content-Type: application/json" "$API/capacity" -d '{"size": 1,
  "distributionPolicy": {"targetShape": "ANY_SINGLE_ZONE"},
  "instanceFlexibilityPolicy": {"instanceSelections": {"s": {"machineTypes": ["g4-standard-48"]}}},
  "instanceProperties": {"scheduling": {"provisioningModel": "SPOT"}}}'
curl -s -X POST -H "$AUTH" -H "Content-Type: application/json" "$API/capacityHistory" -d '{
  "instanceProperties": {"machineType": "g4-standard-48", "scheduling": {"provisioningModel": "SPOT"}},
  "locationPolicy": {"location": "zones/us-west1-b"}, "types": ["PREEMPTION", "PRICE"]}'
```

To ask about one zone, add `"zones": [{"zone": "zones/us-west1-b"}]` to `distributionPolicy`. A
first reading, on 2026-12-27 at 19:25 UTC, after three hours of stockouts for `rts-train`: G4 Spot
scored 0.1 in every US region that sells it, and A100-40GB Spot scored 0.9 in us-west1-b. So
another zone would not have helped, and another GPU would have.

A second reading, on 2026-12-29 at 03:01 UTC, in the third stockout of three days: in us-west1,
G4 Spot scored 0.1 and A100-40GB Spot scored 0.1 too, so this time another GPU would not have
helped. The capacity history of g4-standard-48 Spot in us-west1-b, read the same day:

- Share of the Spot VMs preempted in a day: 0.23 to 1.0 from 2026-12-02 to 2026-12-15, and 0.04
  to 0.14 from 2026-12-16 to 2026-12-27, with 0.36 on 2026-12-24.
- Price per hour: $1.43 in the first week of November, then lower about every week, down to $1.11
  in the week to 2026-12-28.

What the first full wave met (`w20261227-2004`, 2026-12-27 to 2026-12-29): 3.5 h with no capacity
before its first start, one preemption after 21.1 h of running, and 5.1 h with no capacity after
it. Of the 30.8 h from the launch to the end, the VM ran 22.3 h. A start by hand right after the
wave, for the scoring of its last run, waited another 1.8 h (81 failed starts).

---

## 8. Weekly

```bash
python scripts/gpu_watcher.py --status
gcloud compute instances list --filter=labels.owner=rts
gcloud compute disks list --filter="-users:*"          # disks attached to nothing
```

Once a month, compare billing by label with the cost model in
[infrastructure.md](infrastructure.md) §3a; if they disagree by more than ±25 %, fix the model
before the next year.
