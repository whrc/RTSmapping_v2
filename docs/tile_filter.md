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

**Status (2027-01-01).** As a second output of the segmenter, `tile_filter` is stopped: its map is worse than
the control's (rule A of §3), because the tile loss changes the shared encoder (§4). As a model of its own that
only filters the polygons, it passes the rule of §5 (§5.1). This proposes the filter to Yili and adopts nothing:
M1.0 and its map are unchanged. §6 says what the filter is worth, where its ceiling is and what its weak points are.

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

### 3.1 Result (wave `w20261230-0057`, seed 42)

| run | best smoothed PR-AUC (A1 needs 0.9034) | rule A | precision at 99 % kept: F1, F1 + tile, F1 + dense + tile | rule B |
|---|---:|---|---|---|
| `tile_filter_max_seed42` | 0.8668 (epoch 35) | fails A1; meets A2 with 47.88 false polygons per 1,000 tiles | 50.4 %, 60.8 %, 61.8 % | passes |
| `tile_filter_avg_seed42` | 0.8644 (epoch 40) | fails A1; A2 not measured | 50.4 %, 56.5 %, 56.4 % | does not pass (B2) |

With F1all, `max` gives 59.1 % and 58.4 % against 51.3 %. `F1 + dense + tile` of `max` removes 549 of the 1,119 false
polygons where F1 removes 212, and keeps 8 of the 8 real RTS of the hard regions. This is the case that §3 names:
A fails and B holds, so the tile loss costs the shared encoder too much.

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

### 4.1 Result: the cause is the tile gradient in the encoder

**`detach`** (2026-12-31, one seed, to epoch 30). Without the tile gradient the map is as good as the control's:

| validation PR-AUC (not smoothed) at epoch | control, three seeds | `detach` | `tile_filter_max_seed42` |
|---|---|---:|---:|
| 20 | 0.853–0.869 | 0.856 | 0.783 |
| 25 | 0.905–0.916 | 0.911 | 0.846 |
| 30 | 0.916–0.920 | 0.915 | 0.872 |

At epoch 30 `detach` is 0.001 below the lowest control seed, and 0.043 above the `tile_filter` run. So the
cause is not a bug elsewhere. `tile_filter_max_seed43` is low too (0.846 at epoch 25, 0.859 at epoch 30).

**`probe`** (measured every 25 steps, to epoch 20; 121 readings after the encoder is unfrozen). The gradient of the
weighted tile loss on the encoder is 26 times as large as that of the dense loss (median; the middle half of
the readings is 13 to 43 times), and larger in 98 % of the readings. The two point in almost unrelated
directions (median cosine 0.10). So the tile loss leads the encoder, although its weight λ is 0.1. The weight was
chosen for a dense loss of 0.005–0.05 (`cgm.md` §5); from epoch 14 on it is about 0.002.

**Not tested:** a smaller λ. It would have to be about 0.004 for gradients of equal size, and it is not known if
the filter keeps its value there. The frozen variant is the limit of that path (no tile gradient at all).

**The frozen variant does not pass.** Precision at 99 % of the real polygons kept, F1 being 50.4 %:

| pooling, control seed | F1 + tile | F1 + dense + tile | rule B |
|---|---:|---:|---|
| `max`, 42 | 56.7 % | 56.6 % | does not pass |
| `max`, 43 | 52.4 % | 52.1 % | does not pass |
| `max`, 44 | 56.0 % | 55.8 % | not settled: it loses one real RTS of a hard region |
| `avg`, 42 | 56.2 % | 55.8 % | does not pass |
| `avg`, 43 | 53.2 % | 53.2 % | does not pass |
| `avg`, 44 | 55.1 % | 55.1 % | passes |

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

### 5.1 Result (seeds 43 and 44, wave `w20261230-1339`): passes

Part 1, on the 2,050 reviewed polygons of the val regions, precision with 99 % of the real polygons kept:

| filter | seed 43 | seed 44 | best of the three filters with two controls |
|---|---:|---:|---:|
| F1 | 50.4 % | 50.4 % | |
| F1 + tile score | 57.9 % | 58.7 % | 52.4 % |
| gain over F1 (95 % interval) | +7.5 (+3.1 to +12.1) | +8.3 (+5.3 to +11.4) | |
| F1all | 51.3 % | 51.3 % | |
| F1all + tile score | 58.8 % | 58.1 % | 52.9 % |
| gain over F1all (95 % interval) | +7.5 (+3.2 to +12.4) | +6.9 (+4.4 to +10.6) | |

Of the 1,119 false polygons, F1 removes 212, and F1 + tile score removes 449 (seed 43) and 471 (seed 44).

Part 2, on the 486 polygons in regions of no split: the AUROC of the mean tile score (logit) of the three seeds is
0.8652, and that of `max_prob` is 0.8519. Part 2 is met, but it is weak evidence: the difference is +0.013 with a
95 % interval of -0.061 to +0.087 (31 real polygons). The seeds differ: 0.8447 (42), 0.8059 (43), 0.8854 (44). One seed
alone can be below `max_prob`, so a filter should use the mean of the three.

**Hard regions** (8 real RTS). F1 + tile score keeps 8 of 8 with both seeds. F1all + tile score keeps 7 of 8:
it loses polygon 5367 with seed 43 and 42304 with seed 44, where F1all alone keeps 8. Eight polygons are too few to
show equal treatment. The whole-map review has to show it.

**Not part of the rule.** With the mean of the three seeds, F1 + tile score reaches 60.8 % (525 false removed, 8 of 8
kept), but seed 42 was known when the design was chosen. With seeds 43 and 44 only it is 60.1 % (507, 7 of 8).

**How it was scored.** Seeds 42 and 43 were scored on the G4 VM. The VM had no Spot capacity after seed 44, so seed
44 was scored on the PC (RTX 4090) with the same code without its E1 part. Seed 43 was scored on both: the
rank correlation of the tile scores is above 0.999 on both polygon sets, and part 2 gives 0.8646 with the PC's
scores. E1 and the PR-AUC of the map have no part in this rule. The best smoothed PR-AUC is 0.8939 (43) and 0.8685 (44),
below the control again, as §4 explains.

**What is open.** The threshold, and a run over the whole 2025 South map (60,167 polygons, one tile each for
each seed) with a review of what the filter removes, by region. Yili decided on 2027-01-01 not to do that run now (§6).

## 6. What the filter is worth, its ceiling and its weak points (2027-01-01)

On 2027-01-01 Yili decided not to score the whole map, and asked whether the method works, how much it
gives, where its ceiling is, and what is wrong with it. This section reads scores that exist already; nothing was trained.
**It was written after the result of §5.1 and decides nothing by a rule fixed beforehand.** Polygons: the 2,050 of the val regions
(931 real, 1,119 false) and the 486 in regions of no split (31 real, 455 false). "Tile filter" is F1 + the mean tile logit of seeds 42, 43 and 44. With seeds
43 and 44 only, the two that did not take part in the choice of the design, the precision at 99 % is 60.1 % in place of 60.8 %.
Intervals are 95 %, from 2,000 resamples of the 50 km cells. The scripts are in `gs://rts-arctic-us/runs/D1.0/tile_filter_eval/limits/`.

### 6.1 Does it work, and how much does it give

Precision (false polygons removed, of 1,119) when a given share of the real polygons is kept. With no filter it is 45.4 %.

| filter | 99 % kept | 98 % | 95 % | 90 % |
|---|---:|---:|---:|---:|
| a higher `max_prob` threshold | 50.6 % (218) | 54.2 % (347) | 58.1 % (482) | 61.1 % (584) |
| F1 (confidence and shape; free) | 50.4 % (212) | 52.6 % (297) | 59.4 % (514) | 67.7 % (719) |
| tile filter | 60.8 % (525) | 66.2 % (653) | 71.2 % (761) | 78.8 % (893) |

- Over `max_prob` the gain is +10.2 points at 99 % (+4.4 to +15.9) and +13.1 at 95 % (+9.3 to +16.9).
- To remove the same 525 false polygons, a `max_prob` threshold loses 61 real RTS, F1 loses 47 and the tile filter loses 9.

### 6.2 The ceiling

- **A perfect filter** would remove all 1,119. The tile filter removes 47 % of them at 99 % kept, and F1 19 %.
- **Missed RTS stay missed.** The map finds 58.1 % of the real slumps of the test region (51.2 to 65.4 %, `post-inference/rts_area_estimate.md`).
  A filter can only lower that.
- **The labels are not the limit yet.** Where two different reviewers both gave a firm verdict on a polygon they agree on 35 of 38
  (reviewer names that look like one person were joined by hand). With `unsure` counted as a verdict they agree on 39 of 56.
- **More can be had from the same polygons.** F1 + a 10 m embedding (`docs/embedding_postfilter.md`), fitted here on the 24,135 firm
  verdicts of the train regions and on none of these polygons, reaches 67.3 % (AlphaEarth) and 70.4 % (Tessera) at 99 %, and 79.3 % and 87.2 % at 95 %. Over the tile filter that is
  +6.4 (−4.3 to +12.3) and +9.6 (−4.4 to +19.2) at 99 %, and +8.1 (+1.3 to +14.8) and +16.0 (+10.4 to +22.3) at 95 %. The tile score
  adds little on top of them (+1.4 and +0.6 points at 99 %). Those filters do not pass their own rule: they lose too many real RTS of the hard regions.
- **Where the gap comes from is not settled.** The embeddings differ from the tile filter in two ways: they were fitted on the 2025 verdicts, and they see
  other sensors. With 500 verdicts they give 57.8 % and 59.4 %, no more than the tile filter; with all of them, 67 % and 70 %. So the number of reviewed examples matters. The
  test that would separate the two is a tile filter trained on the verdicts of the train regions.

### 6.3 Weak points

1. **The gain over the free F1 is shown in one region only.** The Canadian Low Arctic tundra holds 857 of the 931 real polygons, and there the AUROC
   rises by 0.074 (0.054 to 0.099). Outside it (74 real in the four other val regions and 31 in the regions of no split) it rises by 0.025 (−0.003 to
   0.055): not shown. In the four other val regions, each filter with a threshold set there at 99 %, F1 removes 63 % of the false polygons and the tile filter 50 %. With
   one threshold for all regions the tile filter does remove more there, 245 against 102 of 558, and neither loses a real one. Over `max_prob` the gain holds
   outside that region too (+0.136, 0.088 to 0.182).
2. **The 99 % does not carry over to a new region with certainty.** With the threshold of the val regions, the tile filter keeps 29 of the 31 real
   polygons in the regions of no split (94 %, 79 to 99 %) and removes 336 of 455 false. F1 and `max_prob` keep 31 and remove 128 and 91. At
   29 kept for each, the false removed are 364, 293 and 245.
3. **Most of the map's weak polygons were never tested.** 25,767 of the 60,167 polygons (43 %) have no verdict. Their mean `max_prob` is 0.34, and
   the lowest value tested is 0.408. The 680 `unsure` polygons of the val regions have no tile score.
4. **It loses other RTS than a threshold does.** At 99 % kept each loses 8 or 9 real polygons, but `max_prob` loses small ones (0.06 % of the real
   area) and the tile filter larger ones (1.0 %), among them three with a `max_prob` above 0.7. F1 loses 1.0 % too. At 525 false removed
   the areas lost are 0.9 %, 1.0 % and, for F1, 5.7 %.
   The 11 real polygons that the tile filter loses (9 here, 2 of point 2) are true errors of the filter and not label errors: Yili looked at
   all 11 on the 2025 imagery on 2027-01-01 and confirmed each as an RTS (43111, 39757, 39796, 38948, 38781, 39745, 38670, 35454, 39073, 58843, 18881).
5. **Hard regions.** 8 of 8 real RTS are kept at 99 %, and 6 of 8 at 95 %, where F1 and `max_prob` keep 8. Eight are too few for
   Rule 6, so a strict threshold is not shown to be safe there.
6. **Seeds disagree.** At 99 % kept, two seeds give a different answer on 10 to 12 % of the polygons. In a series of years a filter like this could
   make an RTS appear or vanish by itself. That is not tested.
7. **The val regions are not fully clean.** The checkpoint of each `tile_filter` run was chosen by the map's PR-AUC on tiles of the same regions, as it was for the
   controls. Only the 486 polygons of point 2 are free of this.

## 7. Wrong `rts` labels, and a filter trained on the verdicts (proposed 2027-01-01, not approved, nothing trained)

Yili decided on 2027-01-01 to go on with the filter, and said that the `rts` verdicts of the census hold false positives, while a
`false` verdict is not wrong.

### 7.1 How many `rts` labels are wrong, and where

**Source.** Yili's second round (`data/mining.md` §8): the per-polygon review (four batches, 800 polygons) and the first five batches of the
tile review. Together they show 865 polygons that the first round rated `rts`. Yili changed 40 of them (4.6 %): 26 to `false` and 14 to `unsure`. The
apps record no change in the other direction.

**These 865 are not a random sample:** the queue puts poorly represented regions first. By the share of `false` verdicts in the polygon's region:

| false share of the region | `rts` seen in round 2 | changed | `rts` in the census now | of those, seen in round 2 |
|---|---:|---:|---:|---:|
| up to 50 % | 219 | 0 | 11,976 | 219 |
| 50–80 % | 233 | 5 (2 %) | 234 | 229 |
| 80–90 % | 247 | 8 (3 %) | 312 | 242 |
| above 90 % | 166 | 27 (16 %) | 143 | 140 |

- The wrong labels lie where RTS are rare, and there nearly all `rts` labels have been checked. The open part is the first row: 0 of 219 were wrong, so the
  rate is below about 1.7 % (95 %), if the 219 stand for the rest.
- **Yili's check of 80 test polygons (2027-01-02, §7.2): 79 are RTS and one, 43411, is unsure.** It is one of the 20 suspicious ones. Of the 60 drawn at random none is wrong, so the rate
  among the unchecked test polygons is below about 5 % (95 %).
- **A *drop* is not a confirmed RTS.** 276 of the 800 were rated *drop* (unusable label). Yili said on 2027-01-02 that some were dropped because they are no RTS, and the record does not tell which.
  So they are neither `rts` nor `false` from here on: **unresolved**. The table counts them as not changed. They are 43, 72, 89 and 72 of its four rows, so without them the first
  row is 0 of 176 (below about 1.7 %), and the last is 27 of 94 (29 %).
- **Labels in use.** The label table of §3 to §6 holds the 35 changes of the per-polygon review and not the 5 of the tile review. Two of the five are test polygons: 34554
  (val regions) and 58417 (no split).
- **`false` verdicts.** 23 of them lie on a slump known from the 2024 labels, against 1,700 `rts` (`cross_check.csv` of plan 2026-12-23). In 16 `false` polygons that a second person
  judged, one was called `rts`. This agrees with "almost never wrong".

### 7.2 What it does to the results of §5 and §6

- With 34554 and 58417 corrected, every precision of §6.1 moves by at most 0.1 points, and the filter keeps 28 of 30 real polygons in the regions of no split.
- 835 of the 930 real test polygons have been confirmed by nobody in a second look, and all but a few lie in the Canadian Low Arctic tundra. If a share of them were wrong:

| wrong among the real | F1 | tile filter |
|---|---:|---:|
| 0 % | 50.4 % | 60.8 % |
| 5 %, at random | 47.8 % | 57.4 % |
| 10 %, at random | 45.3 % | 54.3 % |
| 10 %, all among those that F1 scores lowest (worst case) | 49.6 % | 54.3 % |

  The order of the filters stays. The comparison "9 real RTS lost against 61" is more fragile: if the wrong labels were all among the polygons with the lowest `max_prob`, 5 % of them would
  bring 61 down to 17. The 9 stay, since Yili confirmed them.
- **Without the unresolved ones.** 29 of the real polygons of the val regions and 8 of the 30 in the regions of no split are *drop*. Precision at 99 % kept, with 43411 left out as unsure:

| the *drop* polygons are | real, val regions | `max_prob` | F1 | tile filter | regions of no split: real kept by the tile filter |
|---|---:|---:|---:|---:|---:|
| real | 929 | 50.5 % | 50.3 % | 61.8 % | 28 of 30 |
| left out | 900 | 49.7 % | 49.5 % | 61.0 % | 21 of 22 |
| false | 900 | 48.9 % | 48.7 % | 59.8 % | 21 of 22 |

  So the result holds either way. (61.8 % is above the 60.8 % of §6.1 only because one real polygon fewer moves the threshold by a step.)
- **The hard regions of §5.1 and §6.3 lose most of their evidence:** 5 of their 8 real RTS are *drop*, so 3 are confirmed. "8 of 8 kept" says next to nothing about equal treatment.
- **Check by Yili.** 80 polygons (`gs://rts-arctic-us/runs/D1.0/tile_filter_eval/label_check/`): 60 drawn at random from the 835, which give the rate, and the 20 that F1 and the two
  embedding filters together find least like an RTS. The tile filter took no part in the choice, so the check does not favour it. The two kinds are mixed and not marked.

### 7.3 Training on the verdicts (approved by Yili on 2027-01-02, at most 18 USD for the test and 6 USD for the final model)

**What is new.** The runs so far learned from the 2024 tiles of D1.0. This filter learns from the 2025 verdicts, and from 2024 if that helps. It answers one question for one polygon: is it an RTS?
It needs no outline, so an *adjust* polygon can be used too.

**Model.** EfficientNet-B5 encoder from ImageNet weights, max pooling, dropout, linear layer; RGB + NDVI with the statistics of M1.0. There is no decoder. It does not start from M1.0, which has seen these regions.

**Labels.** `rts` and `false` with every second-round change and Yili's check merged. `unsure` and the unresolved *drop* polygons (273 of the 12,410 `rts`) are left out of training and of the rule.
Against the wrong labels that remain, the target of an `rts` is 0.95 and of a `false` 0. No region is treated in a way of its own (`CLAUDE.md` Rule 6).

**The tile is not centred on the polygon** (Yili, 2027-01-02: centring gives a bias). Each time a tile is drawn, its centre moves by up to 128 px in x and in y at random, with the whole polygon kept at least 16 px inside; a polygon too large for that
stays centred (243 have a side above 480 px). 2024 and 2025 use the same shift.

**What nobody reviewed is 255** (Yili, 2027-01-02). The filter has one label for a tile and no label for each pixel, so 255 works through the pooling: the max pooling runs over 16 by 16 cells of 32 px, and it skips a cell with a 255 pixel in it, unless the polygon itself reaches into the cell. 255 are

- the ground outside the view that the reviewer saw, which is the wide crop of `review.crops.crop_bounds` (`data/mining.md` §5 has the same rule);
- every other polygon of the map in the tile, whatever its verdict. Without this, 1.8 % of the `false` tiles hold a real RTS and another 27 % hold a polygon that is unsure, *drop* or unreviewed;
- in a 2024 tile, its own 255 pixels, and the strip that the shift uncovers, because the staged tile has no pixels there.

In a 2025 tile the image keeps its real pixels everywhere. Scoring uses the same rule, and never a verdict. The score is the mean logit of five fixed positions: the centre, and 64 px to each side.

**2024 data.** The first version left 2024 out with no reason given. D1.0 has 1,513 positive tiles in the train regions and 98 in the val regions. All positives are used, with so many random negatives that the share of RTS is the same as in 2025, so that the
year says nothing about the label. The other 2024 negatives are left out: they are mostly plain ground, and the filter never has to judge plain ground.

- **In the test, 2024 tiles within 10 km of a test polygon are left out** (decided by Yili on 2027-01-02). The images of two years are nearly the same, so a filter that saw a place in 2024 may
  know it by heart in 2025. Then a higher score would not say what it does at a new place.
- **The final model leaves nothing of this out** (below).

**Runs**, eight epochs each, fixed: no checkpoint is chosen on test polygons.

The runs of the test train the **evaluation models**; the filter to use is the **final model**. Training changes the colours as M1.0 did, and turns and flips the tile.
Code: `scripts/train_tile_filter.py`, settings: `configs/tile_filter_verdicts.yaml`.

| run | trained on | read on |
|---|---|---|
| A | 2025, train regions | the polygons of §6 |
| B | 2025 and 2024, train regions | the same |
| C0 to C4 | the data of A or B; five folds of `docs/embedding_postfilter.md` §4 with its 10 km buffer | all 26,397 polygons with a firm verdict outside the test region, each by the run that did not train near it |
| final, only after a pass; three seeds | all of it, test folds included | nothing: it is the filter to use |

**Choice between A and B (fixed before training).** 2024 is used unless the AUROC of B on the val polygons of §6, without the *drop* and unsure ones, is more than 0.005 below that of A.

**Rule (fixed before training).** The filter is F1 + the new tile score, with 99 % of the real polygons kept. It passes if all four hold:

1. On C0 to C4 its precision is at least 3 points above F1, with the 95 % interval above 0. It is also read without the polygons that chose between A and B.
2. Hard regions: the share of real RTS kept is not below that of F1, which means that the 95 % interval of the difference is not wholly below 0. This is the check that the embeddings failed. Of the 139 real RTS there, 67 are confirmed, 69 are *drop* and 3
   were never seen in round 2. Only confirmed ones count, so Yili is asked to look at the other 72 before the result is read. They are not needed for the training.
3. Outside the Canadian Low Arctic tundra the AUROC over pairs from the same region is above that of F1, with the interval above 0.
4. On the 2,050 polygons of §6 the chosen one of A and B is not below the tile filter of §6, read with the same labels (61.0 % without the *drop* polygons).

If 1 holds and 2 fails, the filter may only order the review queue. If 1 or 4 fails, the filter stays at §6 and this line stops. Reported and deciding nothing: the embeddings on the same folds, and the result with the labels as they were.

**After a pass** (decided by Yili on 2027-01-02) the final model trains on all 2025 verdicts and all 2024 positives. The 107 positive tiles of D1.0's test split stay out, because they are the frozen test of the whole chain. Whether it removes polygons from a map stays Yili's decision.

**Cost**, on one G4 Spot VM at 1.11 to 1.36 USD an hour. The speed is an estimate: 46 images a second is that of the whole UNet++, and 90 is a guess without the decoder.

| step | hours | USD |
|---|---:|---:|
| read the tiles with the margin for the shift, and score | about 2.5 | 3 |
| runs A, B and C0 to C4 (about 1.4 million images) | 4 to 8.5 | 5 to 12 |
| **test, together** | 7 to 11 | **8 to 15, hard stop at 18** |
| final model, three seeds, only after a pass | 2 to 4.5 | 3 to 6, hard stop at 6 |
