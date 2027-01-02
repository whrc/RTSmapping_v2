# `cgm` — a classification-guided tile existence gate

**Purpose: test whether a tile-level existence gate reduces false positives.** `cgm` is one model
parameter (architecture family E): the `model.cgm` block in a training config switches it on; without
the block the model is the plain UNet++ and nothing changes. M1.0 (deployed) is not changed by anything
here. Whether `cgm` is adopted is decided by the criteria in §6, on whatever data version it is tested.
It gets a model id (`versions.yaml`) only if it becomes a deployment candidate.

**Status (2026-12-29): TESTED ON D1.0. NEITHER `cgm_max_seed42` NOR `cgm_avg_seed42` PASSES THE
SCREEN.** Code is on `main` (§5). The wave of §7 trained on the G4 stack and ended on 2026-12-29.
The control passed the re-baseline of the stack (§8.1), and its three seeds are scored (§8.3).
Each `cgm` run is read against the control at the same seed, at matched recall. `cgm_max_seed42`
has 105 FP objects against 94, where the screen asks for 73 or fewer, and an E2 AUROC of 0.8396
against 0.8215, where the screen asks for 0.8475. `cgm_avg_seed42` has an E2 AUROC of 0.8636,
which meets the screen, and 234 FP objects, which does not. Their PR-AUC is 0.8403 and 0.8039
against 0.9134, which is too far for the lock. The gate is shut on 16 and on 27 of the 98 positive
validation tiles, and that is 83 % and 69 % of the PR-AUC gap (§8.2). Read after the scores were
seen (§8.4): in E1 nearly every FP object of every run is on a positive tile, so E1 cannot show
what a tile gate removes; on the map's polygons the gate is shut on 33 % and 52 % of the false
ones and on 1.6 % and 6.6 % of the real ones. A check after the test (§8.5) adds the polygon
score of each `cgm` run to the free baseline of the embedding post-filter. With 99 % of the real
polygons kept, the precision rises by 5.5 and 8.4 points, and the score of a control run adds
0.2 to 1.9. So by that check the design that keeps the gate value as a second output (§8.4) is
worth a training run. M1.0 continues unchanged. The details are in §8.
(The work was done on the branch `v3-cgm`, now merged and deleted; "v3" meant nothing under the version
scheme, so the name was dropped.)

## 1. Spec

**Problem.** Too many false positives (FPs) in the delivered 2025 South map: 9,636 of 22,008 decided census
verdicts are `false` (43.8%, snapshot 2026-11-17). Scope is model architecture only.

**Arm: `cgm`.** Add a tile-level existence head to the existing UNet++/EfficientNet-B5 and let its
probability gate the dense output (classification-guided module of UNet 3+, soft gate).

- Head: smp's built-in `aux_params` classification head on the deepest encoder features
  (max-pool → dropout → linear). Verified on the pinned smp 0.5.0: `UnetPlusPlus(aux_params=...)` returns
  `(mask, tile logit)` with shapes `(B,1,512,512)` and `(B,1)`; the head has 513 parameters.
- Tile label from existing labels: ≥ 50 positive pixels → 1, none → 0, 1–49 → skipped.
- Output contract unchanged: one logit map `logit(σ(dense)·σ(z))`, one temperature, one threshold.
- Why UNet++ and not UNet 3+: the gate is separable from the decoder; swapping decoders would confound
  the test; the decoder sweep never moved the gate (`training/experiments.md:478` made UNet 3+ conditional
  on it); UNet 3+ is not in smp.

**Evaluation.** E1 = the data version's Val-Realistic (PR-AUC non-inferiority, FP objects per 1,000 tiles
at matched object recall). E2 = verified 2025 polygons in the val regions (polygon-max-probability AUROC,
`rts` vs `false`; primary: within Canadian Low Arctic, see §3.2), compared against the control scored on
the same polygons. The adoption criteria are in §6.

**Build gate 0.1(b)** (passed, §2): ≥ 50% of census FPs have no verified `rts` in their own tile. The
frozen-encoder probe (0.4) was dropped on 2026-11-20 — see §6.

## 2. Phase 0.1 / 0.2 — census error analysis (done 2026-11-18)

Reproduce: `python scripts/diag_fp_census.py --snapshot rts_candidates_review_status_20261117T230236Z.geojson.gz
--attrs south_rts_attributes.parquet --regions circumpolar_subregions.geojson --splits splits.yaml --out-dir ...`
(inputs: `gs://rts-arctic-usw1/inference/2025q3_south/products/` and `gs://rts-arctic-us/training/v1.0/`).
Tables are in [cgm_phase0/](cgm_phase0/). Status counts reproduce the documented snapshot exactly
(12,372 rts · 9,636 false · 5,792 unsure · 32,367 unreviewed; 60,167 polygons).

**The reviewed set.** The queue runs in descending `max_prob`, so the high tier (≥ 0.65) is fully reviewed,
the medium tier (0.45–0.65) is 74% reviewed, and the low tier (0.30–0.45) is untouched. Every number below
describes the reviewed part only.

### 0.1a — where the FPs are

| `max_prob` band | rts | false | decided | false rate | share of all FPs |
|---|---:|---:|---:|---:|---:|
| 0.45–0.65 | 1,336 | 5,250 | 6,586 | 79.7% | 54.5% |
| 0.65–0.80 | 2,229 | 2,393 | 4,622 | 51.8% | 24.8% |
| 0.80–0.90 | 1,777 | 1,310 | 3,087 | 42.4% | 13.6% |
| 0.90–0.95 | 1,684 | 406 | 2,090 | 19.4% | 4.2% |
| 0.95–1.00 | 5,346 | 277 | 5,623 | 4.9% | 2.9% |

- **92.9% of FPs have `max_prob` < 0.9, and 79.3% are < 0.8.** Only 683 FPs are ≥ 0.9.
- **Latitude.** False rate by |lat|: < 55° 96.6% · 55–60° 95.6% · 60–65° 72.0% · 65–70° 50.3% · ≥ 70° 35.5%.
  FPs below 65°N number 2,076 (21.5%).
- **Region.** The top 5 regions hold **58.2%** of all FPs: Taimyr–Central Siberian tundra 2,538 (42% false),
  Canadian Middle Arctic 1,063 (17%), Kalaallit Nunaat Arctic steppe (Greenland) 1,051 (98%), Canadian High
  Arctic 622 (80%), Canadian Low Arctic 330 (28%). The 13 regions with false rate ≥ 0.9 hold **26.2%** of all
  FPs and only 83 verified RTS. 607 FPs (6.3%) have a centroid outside every region polygon.
- **Area.** FPs sit at 2,000–50,000 m² (90%); the false rate is roughly flat (33–49%) across size bands.
- **NoData.** Polygons with `nodata_frac` ≥ 0.05 are **61 FPs = 0.63%** of all FPs (137 decided polygons).

### 0.1b — how many FPs a tile-level gate could remove

Tile = ±1,223 m *projected* in EPSG:3857 (512 px × 4.7773 m), centred on the polygon; that is about 420 m on
the ground at 70°N.

| bound | share of FPs | meaning |
|---|---:|---|
| lower | **74.3%** | the tile holds no other rts / unsure / unreviewed polygon (certainly alone) |
| upper | **98.8%** | the tile holds no *verified* rts (unreviewed neighbours counted as not-rts) |

By `max_prob` band the lower bound is 71.8% (0.45–0.65), 77.4%, 77.0%, 78.6% (≥ 0.9). **Gate 0.1(b) passes**
(≥ 50% required). This is co-location, not recognisability: it says most FPs are not next to a real slump,
not that a head can tell them apart.

### 0.2 — decided verdicts per split

| split | rts | false | decided |
|---|---:|---:|---:|
| train regions | 11,169 | 7,883 | 19,052 |
| val_realistic regions | 912 | 697 | 1,609 |
| test_realistic regions (one-shot only) | 247 | 448 | 695 |
| unassigned (region not in `splits.yaml`, or no region) | 44 | 608 | 652 |

The val regions are Canadian Low Arctic (831 rts / 330 false), Interior Alaska–Yukon lowland taiga (7 / 155),
Northeast Siberian coastal tundra (55 / 101), Novosibirsk Islands Arctic desert (7 / 86), Beringia lowland
tundra (12 / 25).

## 3. Corrections to the approved plan

1. **"Precision peaks at 0.65 and falls above it" does not hold at the polygon level.** The plan took it
   from `south_products.md` caveat 1 and used it to argue that the dense head's confidence is a poor
   existence signal. In the census, precision rises monotonically with `max_prob`:

   | keep `max_prob` ≥ | decided | precision | FPs kept |
   |---|---:|---:|---:|
   | 0.45 | 22,008 | 56.2% | 9,636 |
   | 0.65 | 15,422 | 71.6% | 4,386 |
   | 0.80 | 10,800 | 81.5% | 1,993 |
   | 0.90 | 7,713 | 91.1% | 683 |
   | 0.95 | 5,623 | 95.1% | 277 |

   Caveat 1 describes the *pixel-threshold* sweep of the H.2 object-precision grid (re-cutting the map at a
   higher probability fragments true slumps). That is a different quantity. **`max_prob` is already a
   decent ranker** (AUROC 0.839 over all decided polygons, 0.799 in the high tier, 0.752 in the val
   regions). The FP problem is mostly mid-confidence polygons, not confident look-alikes. The `cgm` motivation
   is therefore weaker than the plan stated: it has to add information *beyond* a score that already ranks
   well.
2. **The E2 metric needs to be within-region.** Pooled val-region AUROC mixes regions that are almost all
   FPs (taiga 7 rts / 155 false; Novosibirsk 7 / 86) with one RTS-rich region (Canadian Low Arctic
   831 / 330). A tile head can gain pooled AUROC just by learning that taiga scenes host no RTS, a regional
   prior, which is not the look-alike rejection `cgm` is for. The primary E2 metric should be the AUROC
   **within Canadian Low Arctic** (baseline `max_prob` AUROC 0.772, n = 1,161), plus a region-stratified
   pooled number. Power is limited: one region.
3. **`s1` (NoData) is now measured, not assumed.** The build gate needed ≥ 10% of FPs to have
   `nodata_frac` ≥ 0.05; the census gives 0.63%. `s1` stays dropped.
4. **Tile neighbourhood.** The plan said "within 1.2 km". The tile is a projected square, so the test uses
   ±1,223 m in EPSG:3857, which is much smaller on the ground at high latitude.

**Re-check on the census of 2026-12-27** (§7 step 3, before the D1.0 screen; counted from the verdict
files, 34,400 reviewed polygons). The census grew to 27,649 decided polygons, and 3,538 of them lie
below `max_prob` 0.45, a tier the November snapshot did not hold. Correction 1 stands: precision is 51.9%,
71.4%, 81.4%, 91.0% and 95.0% at `max_prob` ≥ 0.45, 0.65, 0.80, 0.90 and 0.95. Correction 2 stands, and
its baseline moved: within Canadian Low Arctic the `max_prob` AUROC is now **0.847** (n = 1,418: 857
`rts`, 561 `false`), against 0.772 in November. Part of the rise is the new low tier, which is easy to
rank: 155 of those polygons are below 0.45, and 143 of them are false. On the 1,263 polygons at 0.45 or
above the AUROC is 0.808. These figures belong to the deployed map (the three-seed M1.0 ensemble). The
E2 AUROC of each run of the test is measured as §6 describes.

## 4. Environment notes (this laptop)

`.venv` in the worktree (gitignored) built from `requirements_frozen.txt` (smp 0.5.0, timm 1.0.26,
torch 2.11.0+cpu) plus `requirements-cgm.txt` (geopandas, shapely, pyogrio). Two local deviations:
`rasterio==1.4.4` instead of 1.5.0 (1.5 needs Python ≥ 3.12; this machine has 3.11.5), and a venv-local
`sitecustomize.py` that preloads scikit-learn's `msvcp140.dll`, because the system copy is older than
torch 2.11 needs (`import torch` otherwise dies with WinError 1114). Run with `PYTHONNOUSERSITE=1`; the
user-site NumPy 2.4.6 there is built against a mismatched scipy.

**Baseline of the existing suite on this laptop (before any model change).** About 590 tests pass and 36
fail or error, in six files: `test_review_crops.py` (19), `test_train_smoke.py` (10), `test_downsample_max.py`
(3), `test_interannual_inference.py` (2), `test_prob_writer.py` (1), `test_planetscope_download.py` (1). The
causes are the laptop, not the code: no GDAL command-line tools (`WinError 2`), no `osgeo` Python bindings,
POSIX-path assertions that see backslashes, and mlflow file URIs on Windows. None touches this branch's files.
The run used `-q` twice, which drops pytest's summary line, so the counts come from the progress lines.
Treat the VM run as the authoritative baseline.

## 5. Build (done 2026-11-20)

| piece | where |
|---|---|
| `gate_logits(dense, z)` — `logit(σ(d)·σ(z))` in log space, float32, NaN-free gradients at saturation | `models/segmentation.py` |
| `ExistenceGate` — wraps the smp model built with `aux_params`; head linear starts at weight 0, bias `init_bias`; keeps `last_tile_logit` for the loss; delegates `.encoder`/`.segmentation_head` | `models/segmentation.py` |
| `build_model` reads `model.cgm`; UNet++ with `fusion` `early`/`stem_init` only | `models/segmentation.py` |
| `tile_targets`, `tile_existence_loss` — tile label from the augmented mask; 0 (not NaN) when a batch keeps no tile | `losses/segmentation_losses.py` |
| loss = dense loss + `loss_weight` × tile BCE; logs `train_tile_loss`, `val_tile_loss` | `scripts/train.py` |
| user-facing spec and the config block | `training/training.md` §3.4 |
| tests | `tests/test_cgm.py` |

Inference, calibration, packaging and evaluation need no change: the output contract is the same and the
package's `model_config.yaml` carries the whole `model` block, so `predictor.load_deployment_package`
rebuilds the gate.

**Keys and defaults** (`model.cgm`): `pooling: max` · `dropout: 0.2` · `init_bias: 3.0` · `loss_weight: 0.1`
· `min_pos_px: 50`.

**Why `loss_weight` (λ) = 0.1.** The focal loss (α 0.25, γ 2, mean over valid pixels) is about
0.005–0.05 per batch. The tile BCE starts near 0.7 and should fall to about 0.1–0.3. At λ = 1 the tile term
would be 10× the dense term and could pull the shared encoder toward tile classification. λ = 0.1 keeps the
two the same size. The dense loss also trains `z` through the gate, so the BCE does not need to be large.
This is a judgement, not a measurement: if the screen passes, a λ ∈ {0.03, 0.3} check is cheap.
**Measured since (2026-12-31, on `tile_filter`, which has the same tile loss):** the dense loss is only about 0.002
from epoch 14 on, and at λ = 0.1 the tile loss gives the encoder the larger gradient by far
([tile_filter.md](tile_filter.md) §4.1).

**Facts found while building.** At the same seed the `cgm` model's encoder init equals the plain model's,
but smp draws the head's init before the decoder's, so the decoder init differs like a seed change. The
gate can only lower a pixel's probability (σ(d)·σ(z) ≤ σ(d)); at init it lowers every logit by about
0.05 and keeps the ranking.

## 6. How to test `cgm` on any data version — and the adoption criteria

**Pair rule.** Every test is a pair: two runs identical in every key except `model.cgm` (same data
version, recipe, seed), trained on the same stack. On D1.0 the recipe of the control is M1.0's
`aug_trivialaugment_deploy` (`_seed43`, `_seed44`). M1.0's own runs were trained on the 8×A100 node,
which is retired, and `cgm` trains on the G4 stack. So the control is trained again there, as
`aug_trivialaugment_deploy_g4_seed42`, `_seed43` and `_seed44`: the same configs under new run names
(added 2026-12-27, before any `cgm` run exists). These three runs are also the re-baseline of the G4
stack (`computing/gpu_operations.md` §3.4). If they fail it, no `cgm` score is read. On D4.0 or a
later set, the control is that set's own baseline run, which that training needs anyway; the arm is
its config plus the `model.cgm` block (`training/training.md` §3.4).

**Pre-registered criteria** (fixed before any `cgm` result is read):

| step | runs | passes if |
|---|---|---|
| Screen | seed 42, `pooling: max` and `avg` | Δ has the right sign and reaches half the lock target on E2 AUROC and E1 FP objects at matched recall |
| Lock | the better pooling on 3 seeds, 3/3 signs | E2 AUROC Δ ≥ max(0.02, 2 × paired SE) **and** E1 FP objects at matched recall down by ≥ 2σ_ctrl **and** E1 PR-AUC Δ ≥ −0.01 |
| Adoption candidate | one Test-Realistic one-shot | lock met **and** test object F1 not below the control's beyond the bootstrap CI |

E1 FP objects at matched recall: each model's threshold is set so its object recall equals the control's at
the control's own val-tuned point (MMU 600). A fail at any step is a recorded finding (ledger family E);
the incumbent continues unchanged.

**How E1 and E2 are read (fixed 2026-12-27, before any `cgm` run exists).** The table leaves the
readings open, so they are fixed here. `scripts/eval_cgm.py` computes them with the values of
`configs/eval_cgm.yaml`. Every run is read the same way: its `best_deployment.pth`, temperature 1, no
test-time augmentation.

- **E2 polygons.** The polygons of the 2025 South census with a firm verdict (`rts` or `false`) in the
  val regions of the data version under test. `unsure` is left out. E2 holds only what M1.0 detected, so
  it measures how well a model tells real from false among those detections and says nothing about
  recall. E1 covers recall.
- **E2 score.** For each polygon the script reads one 512 px tile, centred on the polygon and snapped to
  the tile grid, through the reader of the inference pipeline (`inference.tiles.InferenceTileDataset`).
  The run's score is the highest probability on the pixels that the outline touches and that have
  imagery. An outline larger than its tile is scored on the part inside.
- **E2 AUROC** is the AUROC of that score, `rts` against `false`, among the polygons of Canadian Low
  Arctic tundra (§3.2). Δ is the arm's AUROC minus the control's of the same seed. The script also
  reports the AUROC of each val region and the AUROC over pairs from the same region.
- **The control's val-tuned point.** Ground-truth objects below 600 px are set to ignore (MMU 600). The
  point is the cell of the default grid of `scripts/tune_object_operating_point.py` with the best object
  F1 among the cells whose pixel precision is at least 0.80, which is the rule of that script. It gives
  a threshold, a min blob, a closing radius and an object recall *R*.
- **E1 FP objects at matched recall.** Every run, the control included, keeps the control's min blob and
  closing radius and is read at the highest threshold from 0.01 to 0.99 (step 0.01) at which its object
  recall is at least *R*. Recall moves by one object at a time, about 0.8 points, so "equals" is read as
  "is not below". The figure is the number of false-positive objects at that threshold per 1,000 val
  tiles. A run that reaches *R* at no threshold fails the criterion.
- **σ_ctrl** is the standard deviation (n − 1) over the control's three seeds: of their FP objects per
  1,000 tiles, each read at the recall *R* of the seed-42 control, and of their E2 AUROC.
- **Screen.** One pair for each pooling: `cgm` seed 42 against the control seed 42. Half the E1 lock
  target is σ_ctrl of E1. The E2 lock target needs the paired SE of three pairs, which does not exist at
  the screen, so the control's spread stands in for it. Two runs that differ only by seed differ by
  √2 σ, so the mean of three such differences has SE √(2/3) σ. An arm passes the screen if its E2 AUROC
  is above the control's by at least 0.5 × max(0.02, 2 × √(2/3) × σ_ctrl of E2) **and** its FP objects
  per 1,000 tiles are below the control's by at least σ_ctrl of E1. The stand-in assumes that the seed
  does not pair the two runs, which §5 supports: at one seed the two decoders start from different
  weights.
- **Lock.** Δ is the mean over the three pairs, and the paired SE is the standard deviation of the three
  Δ divided by √3. E1 PR-AUC is each run's `best_smoothed` in `run_summary.json`, the figure the ledger
  holds.

The E2 polygons of the D1.0 test, from the census of 2026-12-27 (34,400 reviewed polygons; D1.0's val
regions):

| val region | `rts` | `false` |
|---|---:|---:|
| Canadian Low Arctic tundra | 857 | 561 |
| Northeast Siberian coastal tundra | 55 | 157 |
| Beringia lowland tundra | 11 | 37 |
| Interior Alaska–Yukon lowland taiga | 5 | 232 |
| Novosibirsk Islands Arctic desert | 3 | 132 |
| all | 931 | 1,119 |

Fourteen of the 2,050 outlines are larger than their tile. The list is
`gs://rts-arctic-us/runs/D1.0/cgm_eval/e2_polygons.gpkg` (sha256
`66048cfdc568ac38a2f1280b4a33319a6b3ca2ae549bceb98e4c372dd7da2a6a`), written by
`eval_cgm.py polygons`. It is not in the repository, because it holds a verdict for each polygon. The
scores of each run are kept next to it.

**Equal-treatment report (added 2026-12-27, before any `cgm` run exists).** `cgm` is one network with
one threshold for every region, so no rule in it sorts regions. A tile gate can still learn that a kind
of landscape hosts no RTS, and then it treats hard regions differently in effect. Hard regions and easy
regions get the same treatment (`CLAUDE.md`, *One standard for every region*; the rule and its worked
test arrive with `docs/embedding_postfilter.md`). §3.2 already reads E2 inside one region, so such a
prior earns nothing in the primary metric. This report shows the other side, on the E2 polygons of the
val regions that are at least 90% false. The control is read at its own val-tuned threshold, and `cgm`
at the threshold that keeps the same share of all E2 `rts` polygons. The report gives:

- how many real RTS of those regions the control keeps, and how many `cgm` keeps;
- each real RTS there that `cgm` loses and the control keeps, by `rts_id`.

On the census of 2026-12-27 these regions are Interior Alaska–Yukon lowland taiga (5 `rts`, 232
`false`) and Novosibirsk Islands Arctic desert (3 `rts`, 132 `false`): 8 real RTS. That is too few for
a test, so the report sets no threshold and does not change the criteria above. A loss there is shown
to the user, who decides.

**Phase 0.3–0.5, decided 2026-11-20.**

| phase | status | why |
|---|---|---|
| 0.3 E2 tile set | **moved to after training, before any verdict** | E2 is the primary lock metric, so no result can be judged without it. Build it for the data version under test (its split may move regions). |
| 0.4 frozen-encoder probe | **dropped** | It only protected GPU money; it never decided adoption. The screen does: a `cgm` that adds nothing fails it. The probe's one extra — a *reason* for a fail (no existence signal in the encoder vs the head did not learn it) — can still be had afterwards on the saved control checkpoint. |
| 0.5 control scoring (σ_ctrl) | **moved to after training, before the arm is scored** | σ_ctrl sets the lock thresholds. It must be written here before anyone looks at a `cgm` score, or the thresholds are no longer pre-registered. On a new data version it needs the new control's 3 seeds. |

## 7. Pickup — launch order

1. Train the pair. On D1.0, in one wave: `computing/train_wave.sh --commit <sha> cgm_max_seed42
   aug_trivialaugment_deploy_g4_seed42 aug_trivialaugment_deploy_g4_seed43
   aug_trivialaugment_deploy_g4_seed44 cgm_avg_seed42` (the control is trained again on the same
   stack, §6; a `cgm` run comes first, so that a fault in the `cgm` training path shows in the
   first minutes of the wave). On a new data version: copy its control config, add the `model.cgm`
   block, name it `cgm_<pooling>_seed42`, and train it next to the control.
2. Check the run: `train_tile_loss` falls; `val_tile_loss` is finite; `val_realistic_pr_auc_geomean` is in
   the control's range. A gate that collapses shut shows up as PR-AUC near 0.
3. Build the E2 polygons for that data version (Phase 0.3): `python scripts/eval_cgm.py polygons`, on
   any machine with geopandas. It takes the merged verdict table (`scripts/merge_review_verdicts.py`),
   the attribute table, the outlines and that version's `splits.yaml`. Re-check §3 on the same census.
4. Score the control's three seeds on E1 and E2, in the training image on one GPU: `eval_cgm.py score
   --run ctrl42=<run dir> ...`, then `eval_cgm.py control --runs ctrl42 ctrl43 ctrl44`. Write the
   control's point and σ_ctrl into this doc and commit (Phase 0.5).
5. Only then score the `cgm` runs (`eval_cgm.py score`, then `eval_cgm.py arm --runs ...`) and apply
   §6. Record the result under family E in `docs/experiment_ledger.md` and run the update ritual
   (`CLAUDE.md`).

**Steps 4 and 5 on `rts-train`.** `score` needs a finished run (it reads the run's
`run_summary.json`), the GPU, the Val-Realistic tiles and the 2025 imagery. So it runs on the
training VM, through [`computing/run_in_train_image.sh`](../computing/run_in_train_image.sh)
([gpu_operations.md](../computing/gpu_operations.md) §3.6), and it can run while the wave still
trains. The training image has no `gcloud`, so three files go onto the VM's disk first: the E2
polygons, and the two imagery indexes that the mining config names (`imagery.quad_index` and
`imagery.s2_index`; `configs/mining/2025q3_south.yaml` for the 2025 South map). `score` looks
for each index under `<dir>/cache/<its URI without gs://>`.

```bash
# on the VM, once per data version
D=/mnt/outputs/D1.0/cgm_eval
sudo mkdir -p $D && sudo gcloud storage cp gs://rts-arctic-us/runs/D1.0/cgm_eval/e2_polygons.gpkg $D/
for uri in <imagery.quad_index> <imagery.s2_index>; do          # a Requester Pays bucket
  sudo mkdir -p $(dirname $D/cache/${uri#gs://})
  sudo gcloud storage cp --billing-project abruptthawmapping $uri $D/cache/${uri#gs://}
done

# <sha> is the commit whose eval_cgm.py scores; every step writes into --dir
E="--polygons /outputs/D1.0/cgm_eval/e2_polygons.gpkg --dir /outputs/D1.0/cgm_eval"
R=/outputs/D1.0/runs
bash run_in_train_image.sh <sha> python scripts/eval_cgm.py score $E \
    --run ctrl42=$R/aug_trivialaugment_deploy_g4_seed42 --run ctrl43=... --run ctrl44=...
bash run_in_train_image.sh <sha> python scripts/eval_cgm.py control $E --runs ctrl42 ctrl43 ctrl44
# after the control's point and sigma are committed:
bash run_in_train_image.sh <sha> python scripts/eval_cgm.py score $E --run cgm_max=$R/cgm_max_seed42
bash run_in_train_image.sh <sha> python scripts/eval_cgm.py arm $E --runs cgm_max
```

The three commands were tried on 2026-12-28 on the two benchmark runs of the G4 stack (two-epoch
models of the control's recipe, so no `cgm` score was read), next to the first `cgm` run of the
wave. `score` took about 30 s a run for E1 and about 2 min for the 2,050 E2 polygons, and every
polygon had imagery. `control` and `arm` use no GPU and one CPU core: they count objects at each
threshold. On a small trial grid one threshold took about 5 s, which gives an estimate of 30 min
for `control` (351 thresholds: the grid, and 99 for each of three runs) and 10 min for each run
in `arm` (99). On the full grid one threshold took 8 s on average next to a run that trains
(§8.3). A threshold of the grid counts objects at six min blobs and one of a run at one, so the
8 s give upper figures: 50 min for `control` on three seeds and 14 min for each run in `arm`.
`control` on the three seeds then took 51 min (§8.3).

**Still open from the data side (asked 2026-11-18):** how to treat `rts` outlines as positives (model-drawn
0.30 contours: hand refine, or boundary-ignore ring); whether to cap or balance hard negatives by scene type;
whether the 652 polygons from regions in no split may be used for training. These belong to the data
version, not to `cgm`.

**Environment to recreate (laptop):** `python -m venv .venv`, install `requirements_frozen.txt` (with
`--extra-index-url https://download.pytorch.org/whl/cpu`) then `requirements-cgm.txt`; see §4 for the two
laptop-only workarounds. Raw inputs live in GCS (paths in §2), not in the repo. The original approved plan
is in `C:/Users/Yili Yang/.claude/plans/plan-for-a-new-temporal-kitten.md` (outside the repo; §3 and §6
above supersede it).

## 8. The D1.0 test (wave `w20261227-2004`)

The results of the test of §7 go here, step by step. The wave trains on one RTX PRO 6000 (`rts-train`,
commit `e1135da`), so its five runs go one after another.

### 8.1 Run check (§7 step 2)

**`cgm_max_seed42`** finished on 2026-12-28 after 4.81 h. It stopped at epoch 65. Its best smoothed
PR-AUC is 0.8403, at epoch 40.

| check | result |
|---|---|
| `train_tile_loss` falls | yes: 1.04 at epoch 1, 0.028 at epoch 30, 0.006 at epoch 60 |
| `val_tile_loss` is finite | yes, but it rises again after epoch 40 (table below) |
| `val_realistic_pr_auc_geomean` is in the control's range | **no**: its best smoothed value is 0.8403. The control at the same seed on G4 ended at 0.9134, and the three seeds of M1.0 on the old node ended at 0.9167, 0.9216 and 0.9270 |

**The gap is `cgm`'s, not the G4 stack's.** The first control run of this wave,
`aug_trivialaugment_deploy_g4_seed42`, has the same stack, data and seed, and no gate. It finished on
2026-12-28 after 4.23 h. It stopped at epoch 60, and its best smoothed PR-AUC is 0.9134, at epoch 35.
From epoch 15 to epoch 55 it is 0.05 to 0.12 above `cgm_max` at every validation, and at epoch 60 it
is 0.22 above.

| epoch | `cgm_max` PR-AUC | control seed 42 (G4) PR-AUC | M1.0, three seeds (old node) PR-AUC | `cgm_max` tile loss, train | `cgm_max` tile loss, validation |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.3422 | 0.4983 | 0.4747–0.4869 | 0.875 | 0.976 |
| 10 | 0.4909 | 0.5287 | 0.4618–0.5813 | 0.841 | 0.910 |
| 15 | 0.6169 | 0.7002 | 0.7119–0.7214 | 0.089 | 0.056 |
| 20 | 0.7582 | 0.8692 | 0.8589–0.8704 | 0.048 | 0.036 |
| 25 | 0.7936 | 0.9158 | 0.8990–0.9152 | 0.035 | 0.035 |
| 30 | 0.8321 | 0.9159 | 0.9199–0.9206 | 0.028 | 0.032 |
| 35 | 0.8534 | 0.9085 | 0.9226–0.9306 | 0.013 | 0.042 |
| 40 | 0.8355 | 0.8989 | 0.9161–0.9302 | 0.012 | 0.032 |
| 45 | 0.8220 | 0.8752 | 0.9020–0.9189 | 0.009 | 0.055 |
| 50 | 0.8300 | 0.8973 | 0.8831–0.9162 | 0.007 | 0.068 |
| 55 | 0.8170 | 0.8833 | 0.8885–0.9208 | 0.007 | 0.080 |
| 60 | 0.6459 | 0.8638 | 0.8575–0.9108 | 0.006 | 0.106 |
| 65 | 0.6849 | stopped at 60 | 0.9068 (seed 44 only) | 0.008 | 0.114 |

The backbone is frozen up to epoch 10. PR-AUC is the value of one validation; the early stop reads
its mean over three validations (the smoothed PR-AUC). The M1.0 column is from the training logs of
`aug_trivialaugment_deploy`, `_seed43` and `_seed44` in `gs://rts-arctic-us/RTS_MODEL_V2/runs/`.
Those three runs stopped at epochs 60, 60 and 65.

**Does the control on G4 repeat M1.0?** That question is the re-baseline of the G4 stack. Its
rule, its result and what was checked are in
[`computing/gpu_operations.md`](../computing/gpu_operations.md) §3.4. In short: the rule passed on
2026-12-28, so the `cgm` scores may be read (§6). The three control runs ended at 0.9134, 0.9128
and 0.9102. Their mean, 0.9121, is 0.0097 below M1.0's 0.9218, and the rule allows 0.0112. Each of
the three is below each M1.0 run, so the G4 stack trains this recipe about 0.010 lower than the
old node did. The same weights give the same PR-AUC on both stacks, so the difference comes from
the training. It does not enter the comparison of `cgm` with the control, because both train on
the G4 stack.

What the validations of `cgm_max` show:

- The gate did not shut. From epoch 30 to the end, at threshold 0.5, the object recall stays
  between 0.47 and 0.55 and the pixel IoU between 0.43 and 0.51.
- The tile loss keeps falling on the training tiles. On the validation tiles it is lowest at epochs
  30 to 40 (0.032) and reaches 0.114 at epoch 65.
- PR-AUC is highest at epoch 35 and falls to 0.65–0.68 at epochs 60 and 65. In those two
  validations the dense validation loss is 0.0012–0.0016, against 0.0004–0.0006 from epoch 20 to 55.
- From epoch 35 the PR-AUC at 5, 10 and 20 negative tiles for each positive tile agree within 0.003
  (0.8363, 0.8349 and 0.8352 at epoch 40). At epochs 5 and 10 they differ by 0.12 to 0.15.

What the control adds at the same epochs:

- In the control, PR-AUC falls as negative tiles are added. At epoch 40 it is 0.9035, 0.8985 and
  0.8949 at 5, 10 and 20 negative tiles for each positive tile. That spread is 0.020 and 0.015 at
  epochs 25 and 30, and 0.009 at epochs 35 and 40, where the schedule has gone to 30 negative tiles
  in a batch. In `cgm_max` the spread is 0.016 and 0.013 at epochs 25 and 30, and 0.001–0.003 from
  epoch 35. So the gate does remove highly ranked pixels of negative tiles, which is what it was
  built for.
- That part is small in this metric. Between 5 and 20 negative tiles for each positive tile the
  control loses 0.009. If the loss grows in proportion to the number of negative tiles, all 20 cost
  it about 0.012. `cgm_max` is 0.063 below the control at epoch 40, so most of what it loses is not on
  the negative tiles. By inference it is among the pixels of the 98 positive tiles.
- The dense validation loss is the same loss on the model's output in both runs. At epochs 25 to 40
  it is 0.00024–0.00027 for the control and 0.0004–0.0005 for `cgm_max`.

**Two readings fit these facts**, and the validations do not tell them apart:

1. *The gate is wrong on some positive validation tiles.* A gate value scales every pixel of its tile,
   so the RTS pixels of a positive tile with a low gate value fall behind background pixels of other
   tiles. The tile loss fits this reading: it keeps falling on the training tiles and rises on the
   validation tiles after epoch 40.
2. *The dense output itself is worse.* The dense loss is computed on the gated output (§5), so the
   dense logits of a tile get their gradient scaled by the tile's gate value. At epoch 40 the tile
   loss on the training tiles is 0.012. If that loss is spread evenly, the gate value on a negative
   training tile is about 0.01, and the dense logits of that tile get a hundredth of their gradient
   or less. The decoder then learns far less from the negative tiles than it does in the control.

§8.2 is the check that separates the two.

**What it means for §6.** The screen is not changed by this check: it is read on E1 FP objects and on
E2 AUROC, as fixed. The lock also asks for an E1 PR-AUC no more than 0.01 below the control's. At the
same seed the control's best smoothed PR-AUC is 0.9134, which is 0.073 above the 0.8403 of
`cgm_max`, and the standard deviation over the three seeds of M1.0 is 0.004. So `cgm` with max pooling,
trained this way, cannot reach the lock, whatever the screen shows. The screen still says whether the
gate removes false positive objects at all, which decides whether another way to train it is worth a
run.

**`cgm_avg_seed42`** finished on 2026-12-29. It stopped at epoch 60. Its best smoothed PR-AUC is
0.8039, at epoch 35. Its best checkpoint is the one of epoch 40: the smoothed PR-AUC there is
0.8089, which is less than `min_delta` above 0.8039, so the early stop does not count it as a gain.

| check | result |
|---|---|
| `train_tile_loss` falls | yes: 0.59 at epoch 1, 0.028 at epoch 30, 0.007 at epoch 60 |
| `val_tile_loss` is finite | yes; it is lowest at epoch 30 (0.033) and rises to 0.072 at epoch 60 |
| `val_realistic_pr_auc_geomean` is in the control's range | **no**: its best smoothed value is 0.8039, which is 0.110 below the control at the same seed (0.9134) and 0.036 below `cgm_max` |

| epoch | `cgm_avg` PR-AUC | `cgm_max` PR-AUC | control seed 42 (G4) PR-AUC | `cgm_avg` tile loss, train | `cgm_avg` tile loss, validation |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.4510 | 0.3422 | 0.4983 | 0.463 | 0.442 |
| 10 | 0.5169 | 0.4909 | 0.5287 | 0.449 | 0.370 |
| 15 | 0.6437 | 0.6169 | 0.7002 | 0.099 | 0.073 |
| 20 | 0.7594 | 0.7582 | 0.8692 | 0.043 | 0.039 |
| 25 | 0.7931 | 0.7936 | 0.9158 | 0.036 | 0.035 |
| 30 | 0.8160 | 0.8321 | 0.9159 | 0.028 | 0.033 |
| 35 | 0.8026 | 0.8534 | 0.9085 | 0.014 | 0.047 |
| 40 | 0.8081 | 0.8355 | 0.8989 | 0.016 | 0.049 |
| 45 | 0.6734 | 0.8220 | 0.8752 | 0.015 | 0.054 |
| 50 | 0.6814 | 0.8300 | 0.8973 | 0.010 | 0.065 |
| 55 | 0.7056 | 0.8170 | 0.8833 | 0.007 | 0.058 |
| 60 | 0.7867 | 0.6459 | 0.8638 | 0.007 | 0.072 |

The pattern of `cgm_max` repeats. The tile loss keeps falling on the training tiles. On the
validation tiles it is 0.033 at epoch 30 and 0.047 to 0.072 at every later validation. From epoch
40 the PR-AUC at 5, 10 and 20 negative tiles for each positive tile agree within 0.004. The PR-AUC falls by 0.13 from epoch 40 to epoch 45 and
stays below its level of epoch 40 until the stop. At the same seed the control's best smoothed
PR-AUC is 0.110 above that of `cgm_avg`, so `cgm` with average pooling, trained this way, cannot
reach the lock either.

**The run was preempted once.** The VM was preempted on 2026-12-28 at 20:43 UTC, during epoch 53.
Spot had no capacity for 5 h, and the VM started again on 2026-12-29 at 01:46 UTC. The run resumed
from the checkpoint of epoch 50, so epochs 51 and 52 ran twice. The early stop kept its state: the
smoothed PR-AUC of epoch 55 (0.6868) is the mean of the validations of epochs 45, 50 and 55, and
the count of validations without a gain went on from 3. The best checkpoint was written at epoch
40, before the preemption, so the preemption did not touch the checkpoint that is scored. The
epochs after the resume do not repeat the first session bit for bit: the training loss of epoch 51
is 0.00180 in the first session and 0.00165 in the second. So an uninterrupted run could have
stopped at another epoch. The smoothed PR-AUC after the resume is 0.69 and 0.72, far below the
best. `training_duration_s` in `run_summary.json` counts the second session only (1.09 h). The two
sessions together ran for 4.58 h.

### 8.2 Check of the two readings (planned 2026-12-28, before any `cgm` checkpoint is evaluated)

The order of §7 does not change: this check runs only after the control's point and σ_ctrl are
committed. It does not enter the screen or the lock. The command is `scripts/eval_cgm.py gate`,
written with its tests on 2026-12-28. On `rts-train` it runs as the scoring does (§7), with `R` as
there:

```bash
bash run_in_train_image.sh <sha> python scripts/eval_cgm.py gate --dir /outputs/D1.0/cgm_eval \
    --run ctrl42=$R/aug_trivialaugment_deploy_g4_seed42 --run cgm_max=$R/cgm_max_seed42
```

For a run without the gate it gives only the metrics of its output. They must equal what the run's
log shows at the epoch of its best checkpoint, which the command prints. That checks the command on
the stack before it reads a `cgm` checkpoint.

The command passed this check on 2026-12-28, on the control at seed 42, at commit `764c550` and
again at `7063aee`, which has the change described below. The best checkpoint of that run is the
one of epoch 35. Its PR-AUC (0.9085), the PR-AUC at 5, 10 and 20 negative tiles for each positive
tile, the pixel IoU and the object precision, recall and F1 all equal the values that the run
logged at epoch 35, to five decimals.

One forward pass of the best checkpoint of `cgm_max` over the Val-Realistic tiles gives, for each
tile, the gate value σ(z), and for each pixel the gated probability and the dense probability
before the gate. The check reads:

- the gate value on the 98 positive and on the 2,053 negative tiles, and how many positive tiles have
  a gate value below 0.5;
- `val_realistic_pr_auc_geomean` of three outputs of that pass, next to the control's at its best
  checkpoint:
  1. the model's output, which has the gate on every tile;
  2. the output with the gate open on the positive tiles: the dense probability on the tiles whose
     label has an RTS pixel, and the gated probability on all others. It is what a gate that is
     right on every positive tile would give;
  3. the dense probability before the gate, on every tile.

**Changed on 2026-12-28, 08:58 UTC (commit `7063aee`), before any `cgm` checkpoint is evaluated.**
The first version of this plan read outputs 1 and 3 only, and took a PR-AUC of output 3 near that
of output 1 as the sign of reading 2. That rule does not hold. The loss of §5 is computed on the
gated output, so nothing asks the dense output to be low on a negative tile whose gate is shut.
Output 3 can then be far below the control for that reason alone, whichever reading is true.
Output 2 leaves that part out, because it differs from the model's output on the positive tiles
only.

The gap between the control and output 1 has two parts:

- Output 2 minus output 1 is what the gate costs on the positive tiles (reading 1). It is also the
  most that a better gate can win back.
- The control minus output 2 is what is left when the gate is right on every positive tile. It is
  the loss of the dense output on the positive tiles (reading 2), less what the gate wins on the
  negative tiles. §8.1 puts that win at about 0.01.

Output 3 is reported and does not tell the readings apart. It shows how far the dense output
depends on the gate on the negative tiles.

If the first part is most of the gap, the follow-up is a gate that holds on new regions: more
regularisation of the head, or a floor under the gate value. If the second part is most of it, the
follow-up is to compute the dense loss before the gate and to apply the gate at inference only,
which changes the design of §5. Either follow-up is a new run and is not part of this wave.

**Result for `cgm_max_seed42`, 2026-12-28** (after the control's point and σ_ctrl were committed,
§8.3). Its best checkpoint is the one of epoch 40. The PR-AUC of the model's output in this pass,
0.8355, equals what the run logged at epoch 40.

| output | PR-AUC | at 5 / 10 / 20 negative tiles for each positive tile |
|---|---:|---|
| control at seed 42, best checkpoint (epoch 35) | 0.9085 | 0.9133 / 0.9080 / 0.9041 |
| 1. `cgm_max`, the model's output | 0.8355 | 0.8363 / 0.8349 / 0.8352 |
| 2. `cgm_max`, the gate open on the positive tiles | 0.8960 | 0.8961 / 0.8963 / 0.8956 |
| 3. `cgm_max`, before the gate | 0.1858 | 0.2885 / 0.2031 / 0.1094 |

| gate value σ(z) | tiles | below 0.5 | below 0.1 | at 5 % | at 25 % | median | at 75 % | at 95 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| positive tiles | 98 | 16 | 8 | 0.033 | 0.975 | 0.997 | 0.9986 | 0.9995 |
| negative tiles | 2,053 | 2,052 | 2,049 | 9 × 10⁻²⁰ | 2.5 × 10⁻⁸ | 1.0 × 10⁻⁶ | 1.7 × 10⁻⁵ | 0.0008 |

The control is 0.0730 above the model's output. The two parts of that gap:

- Output 2 minus output 1 is 0.0605, which is 83 % of the gap. It is what the gate costs on the
  positive tiles.
- The control minus output 2 is 0.0125. It is what is left when the gate is right on every
  positive tile.

**Reading 1 is most of the gap.** The gate is right on the negative tiles: its value is below 0.5
on 2,052 of the 2,053. It is shut on 16 of the 98 positive tiles, and every RTS pixel of those
tiles then ranks behind the background of other tiles.

Reading 2 is the smaller part. With the gate right on every positive tile, `cgm_max` no longer
loses PR-AUC as negative tiles are added (0.8961, 0.8963 and 0.8956), and the control loses 0.009
from 5 to 20 negative tiles. So the control's lead over output 2 falls from 0.017 at 5 negative
tiles to 0.009 at 20. The lead with no negative tiles was not measured; by this trend it is above
0.017. The 0.0125 is that lead, less what the gate wins on the negative tiles.

Output 3 shows that the dense output alone does not hold on the negative tiles: its PR-AUC is
0.19, and it falls from 0.29 to 0.11 as negative tiles are added. The dense output relies on the
gate there, as the change of 08:58 UTC expected.

By the rule above, the follow-up that fits is a gate that holds on new regions. §8.4 shows on
which tiles the gate is shut.

**Result for `cgm_avg_seed42`, 2026-12-29.** Its best checkpoint is the one of epoch 40 (§8.1).
The PR-AUC of the model's output in this pass, 0.8081, equals what the run logged at epoch 40.

| output | PR-AUC | at 5 / 10 / 20 negative tiles for each positive tile |
|---|---:|---|
| control at seed 42, best checkpoint (epoch 35) | 0.9085 | 0.9133 / 0.9080 / 0.9041 |
| 1. `cgm_avg`, the model's output | 0.8081 | 0.8102 / 0.8075 / 0.8065 |
| 2. `cgm_avg`, the gate open on the positive tiles | 0.8777 | 0.8794 / 0.8772 / 0.8766 |
| 3. `cgm_avg`, before the gate | 0.3628 | 0.4583 / 0.3736 / 0.2790 |

| gate value σ(z) | tiles | below 0.5 | below 0.1 | at 5 % | at 25 % | median | at 75 % | at 95 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| positive tiles | 98 | 27 | 16 | 0.004 | 0.431 | 0.998 | 1.0000 | 1.0000 |
| negative tiles | 2,053 | 2,051 | 2,047 | 9.0 × 10⁻⁵ | 2.2 × 10⁻⁴ | 4.0 × 10⁻⁴ | 7.3 × 10⁻⁴ | 0.0023 |

The control is 0.1004 above the model's output. Output 2 minus output 1 is 0.0696, which is 69 %
of the gap. The control minus output 2 is 0.0308.

**Reading 1 is again most of the gap, and both parts are larger than for `cgm_max`** (0.0605 and
0.0125 there). The gate of `cgm_avg` is shut on 27 of the 98 positive tiles, against 16. With the
gate right on every positive tile its output is 0.8777, which is 0.018 below that of `cgm_max`
(0.8960). Both gates are right on nearly every negative tile (2,051 and 2,052 of the 2,053), so
the 0.018 is read as a weaker dense output on the positive tiles. The two were not measured apart.
Output 3 is 0.36 and falls from 0.46 to 0.28 as negative tiles are added, so the dense output of
`cgm_avg` relies on the gate on the negative tiles too.

### 8.3 Scoring (§7 steps 4 and 5)

Every run is scored on `rts-train`. The scoring commit is `7063aee`. The control at seed 42 was
scored at `764c550`; between the two commits only the `gate` command changed. The first four runs
were scored next to the run that trained. `cgm_avg` was scored after the wave, on the VM started
by hand for it ([gpu_operations.md](../computing/gpu_operations.md) §3.6).

| run | scored | E1 tiles | E2 polygons | with no imagery |
|---|---|---:|---:|---:|
| `ctrl42` (`aug_trivialaugment_deploy_g4_seed42`) | 2026-12-28 | 2,151 | 2,050 | 0 |
| `ctrl43` (`aug_trivialaugment_deploy_g4_seed43`) | 2026-12-28 | 2,151 | 2,050 | 0 |
| `ctrl44` (`aug_trivialaugment_deploy_g4_seed44`) | 2026-12-28 | 2,151 | 2,050 | 0 |
| `cgm_max` (`cgm_max_seed42`) | 2026-12-28 | 2,151 | 2,050 | 0 |
| `cgm_avg` (`cgm_avg_seed42`) | 2026-12-29 | 2,151 | 2,050 | 0 |

**The control's point.** §6 reads it from the control at seed 42 alone, so it does not wait for the
other seeds. A trial of `control` with that one run, on the full grid, gave it on 2026-12-28:
threshold 0.40, min blob 80 px, closing radius 2. There the control at seed 42 finds 81 of the 121
objects of at least 600 px, so the object recall *R* is 0.6694. It has 94 false-positive objects,
which is 43.70 for each 1,000 tiles. Its pixel precision is 0.9289 and its object F1 0.5473. Its
E2 AUROC is 0.8215 in Canadian Low Arctic tundra and 0.8194 over pairs from the same region.

The min blob and the closing radius of the point are the largest values of the grid, so a wider
grid could give another point. The grid is the default one of
`scripts/tune_object_operating_point.py` and was fixed in §6 before any run, so it stays.

The trial took 21 min for 153 thresholds (the 54 of the grid, which are 18 thresholds at 3 closing
radii, and the 99 of one run), 8 s each on average, on one CPU core next to a run that trains.

**The control on three seeds.** `control` ran on the three seeds on 2026-12-28 and took 51 min.
It gives the same point as the trial. Each run is read at the highest threshold at which its object
recall is at least *R* = 0.6694, at min blob 80 px and closing radius 2:

| run | threshold | objects found, of 121 | FP objects | FP objects per 1,000 tiles | E2 AUROC, Canadian Low Arctic tundra | E2 AUROC, pairs from the same region | best smoothed PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ctrl42` | 0.40 | 81 | 94 | 43.70 | 0.8215 | 0.8194 | 0.9134 |
| `ctrl43` | 0.41 | 81 | 99 | 46.03 | 0.7828 | 0.7799 | 0.9128 |
| `ctrl44` | 0.46 | 83 | 62 | 28.82 | 0.8461 | 0.8419 | 0.9102 |

**σ_ctrl** (n − 1 over the three seeds) is 9.33 FP objects per 1,000 tiles, which is 20 objects
on the 2,151 tiles, and 0.0319 in E2 AUROC. The three seeds span 37 FP objects and 0.063 in E2
AUROC.

**The screen targets**, by §6, for a `cgm` run at seed 42 against `ctrl42`:

- E2 AUROC at least 0.0260 above 0.8215, so at least 0.8475. The 0.0260 is
  0.5 × max(0.02, 2 × √(2/3) × 0.0319).
- FP objects per 1,000 tiles at least 9.33 below 43.70, so at most 73 FP objects.

The E2 AUROC of the control in each val region:

| val region | `rts` | `false` | `ctrl42` | `ctrl43` | `ctrl44` |
|---|---:|---:|---:|---:|---:|
| Canadian Low Arctic tundra | 857 | 561 | 0.8215 | 0.7828 | 0.8461 |
| Northeast Siberian coastal tundra | 55 | 157 | 0.6973 | 0.6083 | 0.6316 |
| Beringia lowland tundra | 11 | 37 | 0.7776 | 0.8292 | 0.6966 |
| Interior Alaska–Yukon lowland taiga | 5 | 232 | 0.8996 | 0.8940 | 0.7647 |
| Novosibirsk Islands Arctic desert | 3 | 132 | 0.6881 | 0.5745 | 0.6679 |
| pairs from the same region | | | 0.8194 | 0.7799 | 0.8419 |
| all polygons, pooled | 931 | 1,119 | 0.7949 | 0.7871 | 0.8083 |

For reference, the `max_prob` of the 2025 map on the same polygons has an AUROC of 0.8472 in
Canadian Low Arctic tundra and 0.8444 over pairs from the same region.

This block was committed before any `cgm` run was scored.

**`cgm_max_seed42` against `ctrl42`** (`score` and `arm`, 2026-12-28, after the commit of the
block above; `arm` took 14.5 min):

| | `ctrl42` | `cgm_max` | change | the screen asks for |
|---|---:|---:|---:|---|
| threshold at matched recall | 0.40 | 0.40 | | |
| objects found, of 121 | 81 | 84 | | at least 81 |
| FP objects | 94 | 105 | +11 | at most 73 |
| FP objects per 1,000 tiles | 43.70 | 48.81 | +5.11 | a drop of at least 9.33 |
| E2 AUROC, Canadian Low Arctic tundra | 0.8215 | 0.8396 | +0.0181 | a gain of at least 0.0260 |
| E2 AUROC, pairs from the same region | 0.8194 | 0.8368 | +0.0174 | |
| best smoothed PR-AUC | 0.9134 | 0.8403 | −0.0731 | the lock: at most 0.01 below |

**`cgm_max_seed42` does not pass the screen.** At matched recall it has more FP objects than the
control, where the screen asks for fewer. Its E2 AUROC is above the control's at the same seed by
less than the screen asks for, and it lies inside the range of the three control seeds (0.7828 to
0.8461).

**`cgm_avg_seed42` against `ctrl42`** (`score`, `arm` and `gate`, 2026-12-29; `arm` took 14 min):

| | `ctrl42` | `cgm_avg` | change | the screen asks for |
|---|---:|---:|---:|---|
| threshold at matched recall | 0.40 | 0.31 | | |
| objects found, of 121 | 81 | 81 | | at least 81 |
| FP objects | 94 | 234 | +140 | at most 73 |
| FP objects per 1,000 tiles | 43.70 | 108.79 | +65.09 | a drop of at least 9.33 |
| E2 AUROC, Canadian Low Arctic tundra | 0.8215 | 0.8636 | +0.0421 | a gain of at least 0.0260 |
| E2 AUROC, pairs from the same region | 0.8194 | 0.8597 | +0.0403 | |
| best smoothed PR-AUC | 0.9134 | 0.8039 | −0.1095 | the lock: at most 0.01 below |

**`cgm_avg_seed42` does not pass the screen.** §6 asks for both criteria, and it meets one. Its E2
AUROC is 0.0421 above the control's at the same seed, where the screen asks for 0.0260, and it is
0.0175 above the highest of the three control seeds (0.8461). But at matched recall it has 234 FP
objects, two and a half times the control's 94, where the screen asks for 73 or fewer. §8.4 shows
where they are.

The E2 AUROC of the two `cgm` runs in each val region, next to the control at the same seed:

| val region | `rts` | `false` | `ctrl42` | `cgm_max` | `cgm_avg` |
|---|---:|---:|---:|---:|---:|
| Canadian Low Arctic tundra | 857 | 561 | 0.8215 | 0.8396 | 0.8636 |
| Northeast Siberian coastal tundra | 55 | 157 | 0.6973 | 0.6921 | 0.6709 |
| Beringia lowland tundra | 11 | 37 | 0.7776 | 0.9091 | 0.8698 |
| Interior Alaska–Yukon lowland taiga | 5 | 232 | 0.8996 | 0.7448 | 0.6879 |
| Novosibirsk Islands Arctic desert | 3 | 132 | 0.6881 | 0.7096 | 0.7601 |
| pairs from the same region | | | 0.8194 | 0.8368 | 0.8597 |
| all polygons, pooled | 931 | 1,119 | 0.7949 | 0.8175 | 0.8430 |

**Checked by a second method (2026-12-28, and 2026-12-29 with `cgm_avg`).** The objects of each
scored run at its matched point were counted again, tile by tile, with `object_counts`
(`posthoc_fp_split.py`, §8.4). The E2 AUROC of each run in each region was counted again over all
pairs of a real and a false polygon (`check_e2_auroc.py`, next to the scores). Both give the
figures of `control` and `arm`, for all five runs.

**Equal-treatment report (§6).** The control keeps a polygon whose score reaches its threshold of
0.40, and that keeps 885 of the 931 real polygons. `cgm_max` keeps 885 at a threshold of 0.274,
and `cgm_avg` at a threshold of 0.0265. Of the 8 real RTS in the two val regions that are at least
90 % false, the control keeps 8, `cgm_max` keeps 6 and `cgm_avg` keeps 7. The one that `cgm_avg`
loses is one of the two that `cgm_max` loses. The lost polygons are named, by `rts_id`, in
`arm_cgm_max.json` and `arm_cgm_avg.json` next to the scores. Eight polygons are too few for a
test, so by §6 the loss is shown to the user, who decides. These thresholds keep 95 % of the real
polygons. §8.4 reads the same eight polygons at thresholds that keep more.

### 8.4 Where the gate acts (read after the scores were seen, 2026-12-28 and 2026-12-29)

These readings were chosen after the scores of `cgm_max` were seen, to find why it has more FP
objects in E1 while its E2 AUROC is higher. On 2026-12-29 the same scripts ran again with
`cgm_avg` added. The readings do not enter the screen or the lock, and they rest on one seed of
each `cgm` run. Four scripts made them from the scores of §8.3 (`e1_<run>.npz`, `e2_<run>.csv`,
`gate_<run>.csv`): `posthoc_fp_split.py`, `posthoc_by_region.py`, `posthoc_e2_low.py` and
`posthoc_e2_filter.py`. A fifth, `posthoc_gate_overlap.py`, compares the gates of the two `cgm`
runs tile by tile. They are kept next to the scores, in `gs://rts-arctic-us/runs/D1.0/cgm_eval/`.
The `e1` files are on the disk of `rts-train` only, and `score` writes them again in 30 s a run.

**E1: the FP objects are on the positive tiles.** Each run at its matched point of §8.3. A positive
tile has an RTS pixel in its label.

| run | FP objects | on the 98 positive tiles | on the 2,053 negative tiles |
|---|---:|---:|---:|
| `ctrl42` | 94 | 90 | 4 |
| `ctrl43` | 99 | 89 | 10 |
| `ctrl44` | 62 | 62 | 0 |
| `cgm_max` | 105 | 103 | 2 |
| `cgm_avg` | 234 | 229 | 5 |

At the control's point the control has 0 to 10 FP objects on the negative tiles. A tile gate
removes FP objects by shutting negative tiles, so in E1 it can remove 4 at seed 42, and the screen
asks for 21 fewer. The E1 criterion of §6 can therefore be met only with fewer FP objects on the
positive tiles, where the gate is meant to stay open. The criterion was fixed before this was
known, and it stays for this test. A later test of a tile gate needs negative tiles on which the
control has FP objects.

Neither `cgm` run has an FP object on a negative tile whose gate is shut. The 2 of `cgm_max` are
on the one negative tile where its gate is open, and the 5 of `cgm_avg` on the two where its gate
is open.

**E1: where the gate is shut on positive tiles.** Objects are the ground-truth objects of at
least 600 px, and "found" is read at each run's matched point.

| val region | positive tiles | with the gate below 0.5, `cgm_max` / `cgm_avg` | objects | on those tiles, `cgm_max` / `cgm_avg` | found by `ctrl42` / `ctrl43` / `ctrl44` | found by `cgm_max` / `cgm_avg` |
|---|---:|---|---:|---|---|---|
| Canadian Low Arctic tundra | 87 | 12 / 21 | 107 | 16 / 27 | 78 / 76 / 80 | 78 / 77 |
| Northeast Siberian coastal tundra | 9 | 4 / 6 | 12 | 4 / 9 | 1 / 3 / 1 | 4 / 2 |
| Beringia lowland tundra | 2 | 0 / 0 | 2 | 0 / 0 | 2 / 2 / 2 | 2 / 2 |
| all | 98 | 16 / 27 | 121 | 20 / 36 | 81 / 81 / 83 | 84 / 81 |

Interior Alaska–Yukon lowland taiga and Novosibirsk Islands Arctic desert have no positive tile
in Val-Realistic (346 and 49 negative tiles). So E1 says nothing about the real RTS of the two
regions that are at least 90 % false.

The 16 tiles on which the gate of `cgm_max` is shut hold 20 objects. `cgm_max` finds none of them,
and the three control seeds find 4, 3 and 5. So the gate is shut where the control also finds few
objects: 15 to 25 % there, against 67 % on all tiles. On the other 82 positive tiles `cgm_max`
finds 84 of the 101 objects with 103 FP objects, and `ctrl42` finds 77 with 87 FP objects. With 20
objects out of reach, `cgm_max` needs 81 of those 101 to reach *R*.

The 27 tiles on which the gate of `cgm_avg` is shut hold 36 objects. `cgm_avg` finds none of them,
and the three control seeds find 12, 10 and 13 (28 to 36 %). On the other 71 positive tiles
`cgm_avg` finds 81 of the 85 objects with 229 FP objects, and `ctrl42` finds 69 with 80 FP
objects. With 36 objects out of reach, `cgm_avg` needs 81 of those 85 to reach *R*. Its threshold
falls to 0.31 for that, and 64 of the 71 tiles then have an FP object.

So the more objects the gate puts out of reach, the lower the threshold at matched recall and the
more FP objects: 20 objects, a threshold of 0.40 and 105 FP objects for `cgm_max`; 36 objects,
0.31 and 234 for `cgm_avg`. The two runs fit this reading. It was not tested, because no run was
counted at a threshold other than its matched one. §8.2 also reads the dense output of `cgm_avg`
as the weaker one on the positive tiles, so part of its FP objects may come from there.

**The two gates are shut on nearly the same positive tiles** (`posthoc_gate_overlap.py`). Of the
16 positive tiles of `cgm_max`, 15 are among the 27 of `cgm_avg`. The tiles with a shut gate hold
less RTS: the median is 2,926 RTS pixels on the 16 and 3,819 on the 27, against 9,593 on the 70
positive tiles where both gates are open.

| RTS pixels in the tile's label | positive tiles | gate shut, `cgm_max` | gate shut, `cgm_avg` |
|---|---:|---:|---:|
| under 600 | 2 | 2 | 2 |
| 600 to 1,999 | 13 | 3 | 6 |
| 2,000 to 9,999 | 45 | 9 | 15 |
| 10,000 and more | 38 | 2 | 4 |

The two runs share their seed and differ in the pooling. So the tiles on which the gate fails
depend little on the pooling. Whether they depend on the seed was not tested.

**E2: the gate on the map's polygons.** The E2 score is the highest probability inside a polygon,
and `cgm` multiplies every probability of a tile by the tile's gate value. The three control seeds
score no real polygon below 0.05, and 3, 10 and 15 false ones. So a score below 0.05 from a `cgm`
run is read as a shut gate. The gate values of the E2 tiles were not saved.

| val region | `rts` | below 0.05, `cgm_max` / `cgm_avg` | `false` | below 0.05, `cgm_max` / `cgm_avg` |
|---|---:|---|---:|---|
| Canadian Low Arctic tundra | 857 | 12 / 47 | 561 | 198 / 305 |
| Northeast Siberian coastal tundra | 55 | 3 / 11 | 157 | 52 / 79 |
| Beringia lowland tundra | 11 | 0 / 1 | 37 | 22 / 28 |
| Interior Alaska–Yukon lowland taiga | 5 | 0 / 1 | 232 | 58 / 104 |
| Novosibirsk Islands Arctic desert | 3 | 0 / 1 | 132 | 37 / 69 |
| all | 931 | 15 / 61 | 1,119 | 367 / 585 |

The gate of `cgm_max` is shut on 33 % of the false polygons of the map and on 1.6 % of the real
ones. In the two regions that are at least 90 % false it is shut on 26 % of the false polygons (95
of 364) and on none of the 8 real ones. In the other three regions it is shut on 36 % (272 of
755). So the shut gate does not remove more in the hard regions than elsewhere.

The gate of `cgm_avg` is shut on more of both: 52 % of the false polygons and 6.6 % of the real
ones. In the two hard regions it is shut on 48 % of the false polygons (173 of 364), against 55 %
in the other three (412 of 755), so it does not remove more false polygons there either. But it is
shut on 2 of the 8 real RTS of the hard regions, against 6.4 % of the real ones elsewhere (59 of
923). Eight polygons are too few to tell the two rates apart: at 6.4 %, 2 or more of 8 come about
one time in eleven.

**E2 read as a filter.** A filter keeps a polygon whose score reaches one threshold, the same in
every region. The threshold is set to keep a given share of the 931 real polygons. The table gives
the false polygons that it removes, of 1,119. `max_prob` is the confidence that the 2025 map
itself gives the polygon.

| share of the real polygons kept | `max_prob` | `ctrl42` | `ctrl43` | `ctrl44` | `cgm_max` | `cgm_avg` |
|---|---:|---:|---:|---:|---:|---:|
| 99.5 % | 122 | 139 | 117 | 202 | 182 | 210 |
| 99 % | 218 | 189 | 247 | 240 | 315 | 262 |
| 98 % | 347 | 225 | 331 | 346 | 433 | 349 |
| 95 % | 482 | 410 | 455 | 465 | 575 | 507 |
| precision after the filter at 99 % (45.4 % with no filter) | 50.6 % | 49.8 % | 51.4 % | 51.2 % | 53.4 % | 51.8 % |
| real RTS lost in the two hard regions, of 8, at 99.5 / 99 / 98 / 95 % | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 1 / 1 / 1 / 1 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 2 | 1 / 1 / 1 / 1 |

From 99 % to 95 % `cgm_max` removes more false polygons than each control seed and than the map's
own confidence. At 99.5 % it is inside the control's range. Of the 8 real RTS of the hard regions
it loses none down to 98 %, and 2 at 95 %, which is the threshold of the equal-treatment report
(§8.3).

`cgm_avg` removes a few more false polygons than the best control seed at every share (210 against
202, 262 against 247, 349 against 346, 507 against 465), and fewer than `cgm_max` from 99 % down.
It loses one of the 8 real RTS of the hard regions at every share, as `ctrl43` does. So the run
with the higher E2 AUROC (0.8636 against 0.8396) is the weaker filter where nearly all real
polygons must be kept. Its gate is shut on 61 real polygons, against 15. A threshold that keeps
99 % of the real ones then has to go down to 0.004, and only 262 of the 585 false polygons with a
shut gate lie below it.

Three things limit this reading: it is one seed of each `cgm` run against three control seeds, it
was chosen after the scores were seen, and each threshold is read on the polygons that it is
applied to. It is a reason to look further, and it is not a result of the test.

**What the readings say together.**

- The gate separates tiles as it was built to, with either pooling. It is shut on 2,052
  (`cgm_max`) and 2,051 (`cgm_avg`) of the 2,053 negative val tiles. On the map's polygons it is
  shut on 33 % and 52 % of the false ones, against 1.6 % and 6.6 % of the real ones.
- E1 cannot show that, because the control has almost no FP object on the negative val tiles.
- The cost is on the positive tiles. The gate is shut on 16 and on 27 of the 98, on nearly the
  same tiles in both runs, and that is 83 % and 69 % of the PR-AUC gap (§8.2). At matched recall
  the objects on those tiles have to be made up on the other tiles, at a lower threshold. That
  fits the higher counts of FP objects, and it was not tested.
- Average pooling costs more than max pooling: in PR-AUC (−0.110 against −0.073), in positive
  tiles with a shut gate (27 against 16), in real polygons of the map with a shut gate (6.6 %
  against 1.6 %) and in FP objects at matched recall (234 against 105). Its E2 AUROC is the higher
  one (0.8636 against 0.8396). Each is one seed, and the control's seeds span 0.063 in E2 AUROC,
  so the order of the two in E2 is not settled.
- The design of §5 makes that cost final. The dense output is trained through the gate and does
  not hold without it (output 3 of §8.2), so the gate cannot be opened or weakened after training.

**What is open.** By §6 each fail is a recorded finding, and M1.0 continues unchanged. Neither
`cgm` run passes its screen and no embedding passes its rule, so the comparison of the four arms
(`docs/embedding_postfilter.md` §10, PR #66) is not run. Whether `cgm` gets another run is the
user's decision, and no such run is part of this wave. Two designs fit what the readings show:

1. A gate that holds on the positive tiles of new regions: more regularisation of the head, or a
   floor under the gate value. It is the follow-up that the rule of §8.2 names.
2. The dense loss before the gate, with the gate value kept as a second output. The model's own
   output is then trained as the control's is. The gate value can be read as a filter on the
   polygons, as in the table above, at a strength that is chosen after training. This changes the
   design of §5.

§8.5 checks design 2 on the scores of this test, with no training run. Design 2 is now built under
its own name, `tile_filter`: [tile_filter.md](tile_filter.md).

### 8.5 Check: the `cgm` score in a filter on the map's polygons (2026-12-29; the rule was committed before the check ran)

Design 2 of §8.4 keeps the gate value as a second output that a filter on the polygons can read.
This check asks, with no training run, whether that design is worth one. It adds the polygon
score of a `cgm` run to the free baseline of the embedding post-filter and reads the result by
the rule of that test (`docs/embedding_postfilter.md` §5, PR #66). It runs on the PC and costs
nothing.

**What is already known.** The check is planned after §8.3 and §8.4 were read, so the single
scores are known (the table "E2 read as a filter" of §8.4). What is not known is how a score does
next to the free baseline, in a fitted filter, with an interval. The rule below is written and
committed before that is run.

**Polygons.** The 2,050 E2 polygons of §8.3: 931 real and 1,119 false, in 346 cells of 50 km.
They are all polygons of the val regions with a firm verdict in the census snapshot of the
embedding test (2026-12-27), and the two lists give each polygon the same verdict. The `cgm` runs
and the control runs trained on the train regions only, so every score is for a region that its
model did not train on.

| region | polygons | real | false |
|---|---:|---:|---:|
| Canadian Low Arctic tundra | 1,418 | 857 | 561 |
| Interior Alaska-Yukon lowland taiga (hard) | 237 | 5 | 232 |
| Northeast Siberian coastal tundra | 212 | 55 | 157 |
| Novosibirsk Islands Arctic desert (hard) | 135 | 3 | 132 |
| Beringia lowland tundra | 48 | 11 | 37 |

**The gate value was not saved for the polygons.** `score` keeps one number for each polygon:
the highest probability of the model's output inside it. For a `cgm` run the output is the dense
probability times the gate value. So a shut gate shows as a score near 0: on 2,037 of the 2,053
negative val tiles the gate value is below 0.01, in both runs (counted from the `gate_<run>.csv`
files of §8.2). The check reads the gate through that score. It cannot tell a polygon with a shut
gate from one with an open gate and a dense probability near 0.

**Filters.** Every filter is the model of the embedding test (standardise, then L2 logistic
regression), fitted and scored by the functions of `scripts/eval_postfilter.py` with the settings
of `configs/postfilter.yaml`: five folds by cells of 50 km, made on the 2,050 polygons; training
polygons within 10 km of a test polygon dropped; one threshold for all polygons, set to keep 99 %
of the real ones. A score enters as its logit, which is the scale of the model's output, after it
is clipped to the range from 1e-6 to 1 - 1e-6.

| filter | features | what it shows |
|---|---|---|
| F1 | the map's confidence and the polygon's shape (`F1` of the embedding test) | the free baseline |
| F1 + control | F1 and the score of one control run; three filters, one per seed | what a second model with no gate adds |
| F1 + `cgm` | F1 and the score of `cgm_max`, or of `cgm_avg` | what a model with a gate adds |
| F1 + two controls | F1 and the scores of two control runs; three filters, one per pair | what two models with no gate add |
| F1 + control + `cgm` | F1, one control run and one `cgm` run; three filters per `cgm` run | the stand-in for design 2: a dense score of a model with no gate, and the gate |

**Rule.** Design 2 is worth a training run if one of the two `cgm` runs meets both:

1. *Gain over the free baseline.* F1 + `cgm` has a precision at least 3 points above that of F1,
   and the 95 % interval of the gain, from the bootstrap over cells, lies above 0. This is rule 1
   of the embedding test.
2. *The gain is the gate's.* A model with no gate also adds to F1, because it is a second opinion
   on the polygon. In design 2 the gate belongs to the model that made the map, so that part of
   the gain would not be there. What is left is read with one control score already in the
   filter: the mean precision of the three F1 + control + `cgm` is at least 3 points above the
   mean of the three F1 + two controls, the 95 % interval of that difference lies above 0, and
   each of the three is above each of the other three. The last part keeps the result outside the
   spread of the control's seeds (§8.3).

*Equal treatment* is reported and is not tested: the two hard regions hold 8 real RTS. The report
gives how many of the 8 each filter keeps, and the false polygons that it removes in the hard
regions and in the other three.

**Reported, deciding nothing:** the same figures at 98 % and 95 %; the AUROC over all polygons and
over pairs from the same region; and one gradient-boosting run for F1, F1 + control and
F1 + `cgm`, which shows whether a linear model misses a step in the score.

**One second version, for robustness.** F1 fitted on 2,050 polygons may be a weaker baseline than
F1 fitted on the whole census. So every filter is fitted once more with the six F1 features
replaced by one: the F1 score of the embedding test, which was fitted on all regions and is out of
fold for every polygon. If the two versions give different answers to the rule, the check is read
as not settled.

**What the check cannot show.** It is one seed of each `cgm` run. The gate of these runs was
trained with the dense loss passing through it, and the gate of design 2 would not be. The
polygons are those of the val regions only, and each fold is fitted on four fifths of them.

**Result (2026-12-29): both `cgm` runs meet the rule, in both versions.** The functions are those
of `scripts/eval_postfilter.py` at `955e340` (branch `embedding-postfilter`), called by
`run_filter_check.py`. The script, its output and the second method below are kept in
`gs://rts-arctic-us/runs/D1.0/cgm_eval/filter_check/`.

*The scores before any model.* No control run gives any of the 2,050 polygons a score below 0.016.
The `cgm` runs give a third to a half of the false polygons a score below 0.05:

| polygons with a score below 0.05 | control, seeds 42 / 43 / 44 | `cgm_max` | `cgm_avg` |
|---|---:|---:|---:|
| of the 931 real ones | 0 / 0 / 0 % | 1.6 % | 6.6 % |
| of the 1,119 false ones | 0.3 / 0.9 / 1.3 % | 32.8 % | 52.3 % |

*The filters.* Every figure is at the one threshold that keeps 99 % of the real polygons, so each
filter loses 9 of the 931. With no filter the precision is 45.4 %.

| filter | precision | false removed, of 1,119 | hard regions: real kept, of 8 | hard regions: false removed, of 364 | other regions: false removed, of 755 |
|---|---:|---:|---:|---:|---:|
| F1 | 50.4 % | 212 | 8 | 78 | 134 |
| F1 + control (seeds 42 / 43 / 44) | 52.4 / 50.9 / 50.6 % | 280 / 229 / 219 | 8 / 8 / 8 | 88 / 84 / 70 | 192 / 145 / 149 |
| F1 + `cgm_max` | 55.9 % | 392 | 8 | 114 | 278 |
| F1 + `cgm_avg` | 58.8 % | 473 | 7 | 154 | 319 |
| F1 + two controls (42 and 43 / 42 and 44 / 43 and 44) | 52.4 / 51.7 / 51.5 % | 283 / 258 / 250 | 8 / 8 / 8 | 94 / 82 / 85 | 189 / 176 / 165 |
| F1 + control + `cgm_max` (control 42 / 43 / 44) | 56.6 / 56.6 / 56.4 % | 412 / 411 / 406 | 8 / 8 / 8 | 120 / 125 / 122 | 292 / 286 / 284 |
| F1 + control + `cgm_avg` (control 42 / 43 / 44) | 58.8 / 58.7 / 56.9 % | 472 / 469 / 421 | 8 / 8 / 8 | 152 / 159 / 128 | 320 / 310 / 293 |

*The rule.* Gains are in points of precision, with the 95 % interval from the bootstrap over cells.

| | `cgm_max` | `cgm_avg` |
|---|---|---|
| rule 1: F1 + `cgm` above F1 | +5.5 (+2.6 to +8.4): met | +8.4 (+4.4 to +11.6): met |
| for comparison: F1 + control above F1, seeds 42 / 43 / 44 | +1.9 (−0.1 to +3.0) / +0.5 (−0.5 to +2.6) / +0.2 (−1.1 to +3.2) | the same |
| rule 2: the three with the `cgm` score above the three with two controls | +4.6 (+2.2 to +6.7), each above each: met | +6.2 (+3.6 to +8.0), each above each: met |
| second version, rule 1 | +5.0 (+2.3 to +8.5): met | +7.9 (+3.8 to +11.2): met |
| second version, rule 2 | +3.6 (+1.1 to +6.8), each above each: met | +6.7 (+3.3 to +8.8), each above each: met |

In the second version the baseline is the F1 score fitted on all regions. It has 51.3 %, against
50.4 % for F1 fitted on these polygons, so the baseline of the main version is not much the weaker
one, and both versions give the same answer.

**By the rule, design 2 is worth a training run.** The check starts none.

*Where the gain is.* F1 + `cgm_max` removes 392 false polygons, and 297 of them have a `cgm_max`
score below 0.05. That is 81 % of the 367 false polygons with such a score. Of the 15 real
polygons with such a score the filter keeps 10. F1 + `cgm_avg` removes 473, among them 399 of the
585 false polygons with a low score, and it keeps 55 of the 61 real ones. The single score of §8.4
could not do this: its threshold had to stay below nearly all of those real polygons. In the
filter the other features are the map's confidence and the polygon's shape, so it is those that
keep them.

*Every region.* F1 + `cgm` removes more false polygons than F1 and than F1 + control in each of the
five regions. The table gives the false polygons removed.

| filter | Beringia lowland tundra (37 false) | Canadian Low Arctic tundra (561) | Interior Alaska-Yukon lowland taiga (232, hard) | Northeast Siberian coastal tundra (157) | Novosibirsk Islands Arctic desert (132, hard) |
|---|---:|---:|---:|---:|---:|
| F1 | 4 | 110 | 42 | 20 | 36 |
| F1 + control, seed 42 | 5 | 156 | 48 | 31 | 40 |
| F1 + `cgm_max` | 19 | 206 | 66 | 53 | 48 |
| F1 + `cgm_avg` | 22 | 241 | 86 | 56 | 68 |

F1 loses its 9 real polygons in the Canadian Low Arctic tundra, which holds 857 of the 931. Each
`cgm` filter loses 8 there and one elsewhere.

*Equal treatment, as far as 8 polygons show it.* Neither filter removes a larger share of the
false polygons in the hard regions than in the others: 31 % against 37 % for `cgm_max`, and 42 %
against 42 % for `cgm_avg` (F1: 21 % against 18 %). F1 + `cgm_max` keeps all 8 real RTS of the
hard regions. F1 + `cgm_avg` loses one, the polygon that `cgm_avg` also loses in §8.3. The AUROC
over pairs from the same region rises from 0.868 (F1) to 0.905 and 0.908, against 0.874 to 0.895
with a control, so the gain does not come from knowing the region.

*Other readings, deciding nothing.* With 98 % of the real polygons kept the precision is 52.6 %
(F1), 53.4 to 54.2 % (F1 + control), 59.8 % (`cgm_max`) and 61.9 % (`cgm_avg`). With 95 % it is
59.4 %, 59.3 to 61.8 %, 66.2 % and 65.2 %. Gradient boosting on the same features gives 50.9 %
(F1), 52.1 to 52.7 % (F1 + control), 55.2 % and 55.8 % at 99 %: the same order, with a smaller
gain for `cgm_avg` (+4.9 points against +8.4).

**Checked by a second method.** `verify_filter_check.py` shares no code with
`scripts/eval_postfilter.py`. It computes the features from the attribute table, shifts the grid
by half a cell, deals the cells into folds with no stratification, and repeats that for ten fold
assignments.

| | F1 | F1 + control (seeds 42 / 43 / 44) | F1 + `cgm_max` | F1 + `cgm_avg` |
|---|---:|---:|---:|---:|
| precision, mean of the ten (lowest to highest) | 50.4 % (49.4 to 51.0) | 51.8 / 51.6 / 51.3 % | 56.1 % (55.0 to 56.5) | 58.3 % (56.9 to 59.6) |
| rule 1, gain over F1 | | | +5.7 (+5.0 to +6.2) | +8.0 (+6.1 to +9.3) |
| rule 2, difference of the means | | | +4.2 (+4.0 to +4.3) | +6.3 (+5.5 to +7.0) |

Both parts of the rule hold in ten of the ten assignments, for both runs. Three more readings of
that script:

- *The form of the score.* With the logit clipped at 1e-4, 1e-3 or 1e-2 in place of 1e-6, the
  gain over F1 is +5.4 to +5.9 points (`cgm_max`) and +7.9 to +8.8 (`cgm_avg`). With the raw
  probability and no logit it is +4.2 and +6.0. A control adds +0.7 to +1.6 in every form.
- *No fit at all.* The score is the mean of two ranks: that of the map's confidence and that of
  the model's score. The precision is 55.7 % (`cgm_max`) and 55.8 % (`cgm_avg`), against 50.7,
  53.1 and 53.0 % with a control and 50.6 % for the confidence alone. With the F1 score fitted on
  all regions in place of the confidence it is 54.9 % and 58.9 %, against 53.6, 52.6 and 52.0 %
  and 51.2 % alone. So with no fit the `cgm` score is still above every control, by 1.3 to 5.3
  points.
- *A score that carries nothing.* The `cgm` score shuffled among the polygons adds −0.2 points
  (−0.7 to +0.3 over twenty shuffles). On the same folds the score as it is adds +6.1 and +9.1.

**What the result does not show.**

- Equal treatment is not tested. The hard regions of these polygons hold 8 real RTS, and a filter
  that reads a model's gate can be tested only on regions that the model did not train on.
- It is one seed of each `cgm` run. The two runs share their seed, and their gates fail on nearly
  the same positive tiles (§8.4), so they are not two independent results.
- The score is the gate value times the dense probability. The gate value alone was not saved for
  the polygons.
- The gate of these runs learned with the dense loss passing through it. In design 2 it would
  learn from the tile loss alone, and whether it then still separates the polygons is what a run
  would show. That run would also have to show that the model's own output stays with the
  control's.
- The screen of §6 is not changed by this check: neither run can be adopted as the model.
