# `tile_filter` — a tile-wise filter next to the pixel-wise segmenter

**Purpose: test whether a tile-level existence score, given by the segmentation model as a second
output, removes false polygons from the map after it is drawn.** `tile_filter` is one model parameter
(architecture family E): the `model.tile_filter` block in a training config switches it on; without the
block the model is the plain UNet++. Nothing here changes M1.0. The design comes from the `cgm`
test: it is design 2 of [cgm.md](cgm.md) §8.4. Yili decided on 2026-12-30 to train it.

**Names (settled by Yili on 2026-12-30).** The model has two parts. The **pixel-wise segmenter** says
for each pixel whether it is RTS, and post-processing joins the pixels into polygons. The
**tile-wise filter** says for a whole tile whether it holds an RTS, and its score decides which
polygons are kept.

**Status (2026-12-30): built; the rule of §3 is fixed; the wave `w20261230-0057` (commit `38a13ff`)
waits for G4 Spot capacity.**

## 1. Design

| | `cgm` | `tile_filter` |
|---|---|---|
| tile head on the deepest encoder features (pool → dropout → linear) | yes | the same |
| what the model puts out as its map | dense probability × tile probability | dense probability |
| what trains the tile head | the dense loss, through the product, and the tile loss | the tile loss alone |
| where the tile score acts | inside the map, before any polygon exists | after the map: a filter on the polygons reads it |
| how strict it is | fixed by the training | chosen after the training |

- **Why.** The shut gate of `cgm` removed real RTS from the map on 16 and 27 of the 98 positive
  validation tiles, and nothing could undo that after training (`cgm.md` §8.2, §8.4). As one
  feature of a filter the same signal was useful: the other features kept most of the real
  polygons with a low score (`cgm.md` §8.5).
- **One model.** Both outputs come from one training and one forward pass.
- **What the outputs still share is the encoder.** The tile loss trains it too, so `tile_filter` can change
  the segmentation. §3 therefore tests the map first.
- **What is not known.** The result of `cgm.md` §8.5 used the gated polygon score of `cgm`, not a
  tile score alone. So `tile_filter` is untested by it.
- **Loss.** dense loss + `loss_weight` × tile BCE, with the tile label, `loss_weight` 0.1 and
  `min_pos_px` 50 of `cgm` (`cgm.md` §5). The linear layer keeps the default start of
  `segmentation_models_pytorch`: there is no gate that has to start open, so `init_bias` is gone.
- **Code.** `TileWiseFilter` and `tile_head_cfg` in `models/segmentation.py`; the loss term in
  `scripts/train.py`; `scripts/eval_cgm.py score` writes the tile logit of each E2 polygon to
  `tile_<run>.csv`, and `gate` gives the tile score of each val tile. The inference pipeline
  reads the map only. It does not write the tile score yet: that is built if `tile_filter` is adopted.

## 2. Runs

`tile_filter_max_seed42` and `tile_filter_avg_seed42`: the locked recipe on D1.0, equal to the control
`aug_trivialaugment_deploy_g4_seed42` but for `model.tile_filter` and the run name, on the G4 stack. The
control's three seeds are trained and scored (`cgm.md` §8.3) and are not run again. Seeds 43 and 44
of `tile_filter` are not part of this wave.

## 3. Rule (committed before any `tile_filter` run was trained)

Each run is read alone, with the scoring of `cgm.md` §6: `best_deployment.pth`, temperature 1, no
test-time augmentation. A run **passes** if A and B both hold.

**A. The map is not worse than the control's** (seed 42 against `ctrl42`):

1. best smoothed PR-AUC at least 0.9134 − 0.01 = 0.9034 (the margin of the lock in `cgm.md` §6);
2. at matched object recall, FP objects per 1,000 val tiles at most 43.70 + 9.33 = 53.03, which is
   114 objects (one σ of the control's seeds above the control).

**B. The tile score helps the filter.** The polygons, features, folds, buffer, threshold (99 % of
the real polygons kept) and bootstrap are those of `cgm.md` §8.5: 2,050 reviewed polygons of the val
regions, 931 real and 1,119 false. The tile score enters as the tile logit of the 512 px tile
centred on the polygon, and a dense score as the logit of the highest probability in the polygon.

1. *Gain over the free baseline.* F1 + tile score has a precision at least 3 points above F1, and
   the 95 % interval of the gain lies above 0.
2. *The gain is the tile score's.* In use the filter also has the run's own dense score. So
   F1 + dense + tile score is at least 3 points above F1 + dense, with the interval above 0. It is
   also above each of the three filters F1 + two controls (51.5 to 52.4 % in `cgm.md` §8.5), so that
   the result lies outside what a second model with no tile head adds.

Both parts are read a second time with F1 replaced by the F1 score that was fitted on the whole
census. If the two versions disagree, B is read as not settled.

**The command** is `run_tile_filter_check.py`, kept with its output in
`gs://rts-arctic-us/runs/D1.0/tile_filter_eval/`. Run it in the conda environment `rts_dataset`
(scikit-learn 1.6.1), because the folds of `StratifiedGroupKFold` change with the scikit-learn version.
In a dry run on 2026-12-30 with the scores of the `cgm` runs in place of a tile score, it gave the
figures of `cgm.md` §8.5 there (F1 50.4 %, with `cgm_max` 55.9 %, with `cgm_avg` 58.8 %). With
scikit-learn 1.8 and 1.10 the folds differ, F1 has 50.6 %, and both dry runs meet B as well.

**What follows.** If a run passes, seeds 43 and 44 are proposed to Yili; one seed adopts nothing. If
both pass, the one with the higher precision of F1 + dense + tile score is proposed. If A fails and B
holds, the finding is that the tile loss costs the shared encoder too much. If B fails, the
filter value seen in `cgm.md` §8.5 did not carry over to a tile score.

**Reported, deciding nothing:** the AUROC of the tile score on the polygons, by region; the tile
score on the 98 positive and 2,053 negative val tiles; the E2 AUROC of the dense score; the
filters at 98 % and 95 %; and, for the hard regions, the real RTS kept (of 8) and the false polygons
removed there and elsewhere (`CLAUDE.md` Rule 6). Every real RTS lost in a hard region is shown to
Yili, who decides.

**Limits known now.** The 2,050 polygons were already used to choose this design, so B is a check on
the same polygons and not a fresh test. 8 real RTS in the hard regions are too few to test equal
treatment. It is one seed of each pooling.

## 4. Why the map got worse, and a frozen variant (fixed on 2026-12-30, before any result of this section)

`tile_filter_max_seed42` ended at a best smoothed PR-AUC of 0.8668, below the 0.9034 of rule A1. Yili asked
for the cause, and then to go on only if it is worth it.

**Two diagnostic runs** (`diag_train.py`, with their output in
`gs://rts-arctic-us/runs/D1.0/tile_filter_eval/`), both on the config of `tile_filter_max_seed42`:

- `detach`, to epoch 30: the tile head reads the encoder features and passes no gradient back. All
  else is as in the `tile_filter` run. If the PR-AUC at epochs 20 to 30 is that of the control's three
  seeds, the tile gradient in the encoder is the cause. If it is as low as in the `tile_filter` run, the
  cause is elsewhere: a bug, or a difference from the control that was not seen.
- `probe`, to epoch 20: the unchanged run, with the gradient of each loss on the encoder measured apart.

**The frozen variant.** The segmenter is the finished control, and nothing in it changes, so its map
stays the same bit for bit and rule A holds by construction. The tile head is a linear layer on the
pooled deepest encoder features (`max` or `avg`), fitted afterwards on the train tiles without
augmentation: logistic regression on standardised features, target and dropped tiles as in the tile loss,
L2 strength from 1e-5 to 1 (powers of 10) with the lowest log loss in 5 folds grouped by region of the train tiles.
It is fitted on each of the three control seeds.

**Rule for it:** B of §3 as it stands, with the control's own dense score as the dense score. A pooling
passes if B holds on all three seeds. If neither passes, the tile-wise filter is stopped.

## 5. The filter as a model of its own (fixed on 2026-12-30, before seeds 43 and 44 were trained)

**What was seen before this section was written.** The frozen variant of §4 does not pass (`max`: one seed
of three meets B with F1, none with both baselines; `avg`: one of three passes). `tile_filter_max_seed42` fails A1 and meets B, with
F1 + tile score at 60.8 % against 50.4 % for F1. `tile_filter_avg_seed42`, scored from its best checkpoint
just before its run ended, does not meet B2. So the map and the filter want different encoders.

**Design.** Two models. The map comes from the segmenter as it is (M1.0), unchanged. A `tile_filter` model
with `max` pooling runs afterwards, only on the tile centred on each polygon, and gives the tile score. Its own
map is not used, so rule A has no part here. The cost at inference is one tile for each polygon and not
one for each place on the map. The E2 polygons are polygons of M1.0's map, so F1 + tile score of
rule B is a reading of this very design.

**This design was chosen after its result on seed 42 was known, on polygons that were used before.** So
seed 42 is not evidence for it. Seeds 43 and 44 (`tile_filter_max_seed43`, `_seed44`) test whether the gain comes
back with other seeds, and polygons that no choice has used test it a second time.

**Rule.** The design passes if all of these hold:

1. For seed 43 and for seed 44, each alone: F1 + tile score is at least 3 points above F1 in precision at 99 % of
   the real polygons kept, with the 95 % interval above 0, and above each of the three filters F1 + two
   controls. The same with F1all in place of F1.
2. On the reviewed polygons in regions of no split (31 real, 455 false; no model trained there and no choice
   used them), the AUROC of the mean tile score of the three seeds is not below that of the map's `max_prob`.
   31 real polygons are too few to ask for more.

A pass proposes the filter to Yili. It adopts nothing: the threshold, and the review of what it removes from
the whole map, come after that. If it does not pass, the tile-wise filter is stopped.
