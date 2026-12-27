# Embedding post-filter — can public embeddings tell real RTS from false ones?

**Purpose: test whether a simple classifier on public satellite embeddings removes false positives
from the polygon inventory, beyond what is already free: the model's confidence, the polygon's shape
and its coordinates.** The post-filter works outside the segmentation model. It takes the finished
polygons, reads an embedding at each one, and scores it with a logistic regression trained on the
review verdicts. It never sees PlanetScope imagery, and it changes nothing in M1.0.

**Status (2026-12-27): THE FREE FILTERS AND THE CONTROL ARE SCORED (§9.1); NO EMBEDDING IS READ YET.**
The decision rule in §5 was fixed before any filter was fitted. §8 holds what the data looks like.

The post-filter is one of two ideas against false positives. The other is `cgm`, a tile existence gate
inside the model ([cgm.md](cgm.md)). Each is tested alone first. If both help, §10 compares them
together.

## 1. Why, and where it would be used

In the 2025 South census, 14,984 of the 27,649 polygons with a firm verdict are `false` (54.2%,
verdicts recounted 2026-12-27; §2). Each false polygon costs review time, and the same model now runs on
2019–2024.

The 2025 map is already reviewed by people, so the filter cannot help there. Its use is in the other
years, at step 3 of the `qc` protocol (`interannual_inference/README.md`, Human gates): every candidate
that inherits no verdict from a reviewed year is rated by a person, highest `max_prob` first. A filter
score that separates real from false better than `max_prob` can order that queue, or remove polygons
before review. Which of the two is decided after the result, and it is the user's decision.

**The principle that governs every filter here** is in [CLAUDE.md](../CLAUDE.md), *One standard for every
region*: hard regions and easy regions get the same treatment. §5 turns it into a test.

## 2. The census table

One row per reviewed polygon. Every number in this doc is counted from these inputs, and none is taken
from an older doc.

| Input | Source |
|---|---|
| Verdicts | `gs://rts-arctic-usw1/inference/2025q3_south/review/verdicts/*.jsonl` (Requester Pays), merged by `scripts/merge_review_verdicts.py` into `review_verdicts.csv`. Second-round overrides win (`data/mining.md` §8). |
| Attributes | `.../products/south_rts_attributes.parquet` |
| Outlines | `.../products/south_rts_candidates.gpkg` |
| Ecoregion and split | `domain/circumpolar_subregions.geojson` (`ECO_NAME`) and `splits.yaml` of D1.0, joined by `assign_split` of `scripts/diag_fp_census.py` |

Count on 2026-12-27: 34,400 reviewed polygons = 12,665 `rts` + 14,984 `false` + 6,751 `unsure`. The
review site reports the same 34,400 (`/api/progress`).

**Labels.** `rts` = 1 and `false` = 0. These two are the *firm* verdicts. `unsure` polygons are left out
of fitting. They are scored, and a second precision figure counts every kept `unsure` polygon as not
RTS, because Heidi reports that almost all of them are negatives.

**Evaluation population.** Polygons in the four test regions are left out of every fit and every score
(249 `rts`, 729 `false`). They stay untouched for one final check if a filter is adopted. What remains
is **26,671 polygons with a firm verdict: 12,416 `rts` and 14,255 `false`**. With no filter the
precision is 46.6%.

**What the table does not cover.** The review queue ran by descending `max_prob`, so the table is the
upper part of the inventory (`max_prob` from 0.41 to 1.0). Nothing here describes the 25,767 unreviewed
polygons below it.

## 3. Filters

Every filter is the same model with the same fixed settings: standardise each feature, then an
L2-regularised logistic regression (`C = 1.0`), in one scikit-learn `Pipeline`, so the scaling is fitted
on the training side only. Every filter has **one threshold for all polygons**. The filters differ only
in their features.

| Filter | Features | Role |
|---|---|---|
| F0 | `max_prob`, `mean_prob` | the model's own confidence |
| F1 | F0 + `log10(area_m2)`, compactness (4π · area / perimeter²), `area_m2_t65 / area_m2`, `nodata_frac` | knows nothing about the place; the reference of the equal-treatment check |
| F2 | F1 + the coordinates of the centroid | **the free baseline** |
| F2 + TerriFi | F2 + the TerriFi vector at the centroid (the place, at about 3 km) | candidate |
| F2 + AlphaEarth | F2 + the AlphaEarth mean over the polygon and the mean over its ring (10 m) | candidate |
| F2 + Tessera | F2 + the Tessera mean over the polygon and the mean over its ring (10 m) | candidate |
| embedding-only | the best candidate's embedding alone | no model output enters it; §10 uses it |
| control | F1 + the name of the ecoregion | never a candidate; shows what different treatment looks like (§5) |

- **Coordinates** enter as the unit vector of the centroid on the sphere (three numbers), so that a
  linear model has no break at 180° longitude.
- **The ring** of a polygon is the band from 10 m to 150 m outside its outline, in ground metres. It
  holds the surroundings without the object.
- **The name of the ecoregion is not a feature of any filter except the control.** A name gives each
  region its own offset, which is a threshold per region.
- **A polygon with no embedding is kept.** A filter never removes what it cannot judge. Such a polygon
  is left out of the fit and counts as kept in every score.
- **A candidate is the free baseline in force plus the embedding.** The table shows the candidates on
  F2. If F2 fails the equal-treatment check, F1 is the free baseline (§5) and the candidates are
  F1 + TerriFi, F1 + AlphaEarth and F1 + Tessera. (Stated on 2026-12-27, before any embedding was
  read. The first version of this doc did not say which base a candidate takes in that case.)

The three candidates are the three embeddings of the idea note. Variants are reported next to them and
are not candidates: the polygon mean alone, the ring mean alone, and the polygon mean minus the ring
mean (how the object differs from its surroundings). §5 names the one case in which a variant takes a
candidate's place.

## 4. Validation

**Spatial blocks.** Polygons are grouped into cells of 50 km on the north-polar equal-area grid
(`EQUAL_AREA` in `scripts/estimate_rts_area.py`). The cells are split into 5 folds with scikit-learn's
`StratifiedGroupKFold` (seed 42), which keeps every cell whole and gives each fold a similar share of
real RTS. Training polygons within 10 km of any test polygon are dropped. The script records the
smallest train–test distance of every fold and draws the fold map. Each polygon is scored once, by the
model that did not see its cell. All figures below use these out-of-fold scores.

Why blocks: neighbouring polygons share terrain, imagery and embedding pixels. A random split would let
a filter recognise a test polygon by its neighbour in the training set.

**Operating point.** Each filter's threshold is the score that keeps 99% of the real RTS of the
evaluation population. All filters are read there, so they are compared at the same retention.

**Figures and why.**

| Figure | Why |
|---|---|
| Precision at 99% retention | the use: remove false polygons under a fixed limit on lost real ones |
| Retention weighted by area | a filter that loses a few large slumps loses more of the mapped area |
| AUROC over all polygons | the ranking as a whole, for the queue-ordering use |
| AUROC over pairs from the same ecoregion | a filter that only knows the region gains nothing here |
| The same at 99.5%, 98% and 95% retention | whether the result depends on the operating point |

**Intervals.** A bootstrap over cells (2,000 replicates, seed 42): cells are drawn with replacement,
and thresholds are set again in each replicate. Differences between two filters are taken inside one
replicate. The models are not refitted, so the intervals describe the evaluation sample and not the
training.

**Checks of the method itself**, in `tests/test_eval_postfilter.py`: a planted feature gives AUROC 1,
shuffled labels give AUROC near 0.5, no training polygon lies within the buffer of a test polygon, and
on a synthetic census the equal-treatment check of §5 fails a filter that knows the region's name and
does not fail one that judges the object.

**How to run.** Settings are in `configs/postfilter.yaml`.

```bash
python scripts/eval_postfilter.py --verdicts review_verdicts.csv --attrs south_rts_attributes.parquet \
    --regions domain/circumpolar_subregions.geojson --splits splits.yaml \
    --embeddings alphaearth=emb_alphaearth.parquet terrifi=emb_terrifi.parquet --out-dir <dir>
```

Without `--embeddings` it scores the free filters and the control only. It writes `summary.md` (the
tables of §9), `run_meta.json` (config, commit, every figure), `filter_groups.csv` (every filter by
ecoregion, `max_prob` band, latitude band and region group), `lost_in_hard_regions.csv`,
`oof_scores.parquet`, the `data_*.csv` tables of §8 and `folds.png`.

## 5. Decision rule

Fixed on 2026-12-27, before any filter was fitted.

**Words.** *Precision* is the share of kept polygons that are real RTS. *Retention* is the share of
census `rts` polygons that a filter keeps; it stands for recall, because true recall on 2025 imagery
cannot be measured. A *hard region* is an ecoregion in which at least 90% of the polygons with a firm
verdict are false, with at least 20 such polygons. Hard regions are used to check and to report. No
filter takes them as an input.

A candidate passes only if both hold.

1. **Gain (+3/−1).** At 99% retention its precision is at least 3 percentage points above the free
   baseline's at 99% retention, and the 95% interval of that gain excludes 0. The "−1" is the operating
   point: every filter gives up at most 1 point of retention.
2. **Equal-treatment check.** At that threshold the candidate keeps at least as large a share of the
   real RTS of the hard regions as F1 keeps at its own 99% threshold. F1 cannot know the place, so it
   cannot treat a region differently. The candidate fails if the 95% interval of the difference lies
   wholly below 0.

Four rules follow from these two.

- **The free baseline is checked too.** If F2 fails the equal-treatment check, the coordinates leave the
  baseline and F1 becomes the free baseline.
- **Is a filter worth having at all?** The same gain rule, free baseline against no filter.
- **One fallback.** If a 10 m embedding fails the check with polygon and ring together, the
  polygon-minus-ring variant is read in its place.
- **The best embedding** is the passing candidate with the largest gain. If the interval of the
  difference between two passing candidates includes 0, the cheaper source wins: TerriFi (computed on
  the PC), then AlphaEarth (Earth Engine requests), then Tessera (large downloads).

**The control comes first.** The control filter repeats on purpose the mistake of selective deletion:
it knows each polygon's ecoregion by name. The equal-treatment check must flag it. If the check does not
flag the control, the check is too weak to protect anything, and no candidate is read until the user has
decided what to do.

**What is reported for every filter,** whether it passes or not: one table over all ecoregions with the
same columns for each (polygons removed, real RTS lost, precision before and after); every real RTS lost
in a hard region, by `rts_id`, so that each can be looked at; and the splits by `max_prob` band and by
latitude band. One gradient-boosting run on the best candidate's features shows whether the linear model
loses much. It is a side number and decides nothing.

Three candidates are tested and the rule has no correction for that. The 3-point margin is the
protection.

## 6. The embeddings and how each is read

| Source | What it is | How it is read |
|---|---|---|
| AlphaEarth | Google Satellite Embedding V1, annual, 64 numbers per 10 m pixel (`SE_COLLECTION` in `data/extra_channels.py`) | Earth Engine `reduceRegions` with a mean reducer at 10 m, in interactive requests of a few hundred polygons. It uses no batch task, so the project's one batch slot stays free for the S2 exports. |
| Tessera v1.1 | Cambridge TESSERA, annual, 128 numbers per 10 m pixel | the `geotessera` package. First a test on 200 random polygons: Tessera goes on only if at least 95% of them have data. It is read as one small window per polygon from the Zarr store of the complete global run (`v1.1-dclimate`). The tiles that can be downloaded are a test run and hold 1% of the polygons (§9.2). |
| TerriFi | MVRL location encoder: the Earth divided into territories of about 3 km, each with a learned code of 1,580 numbers (768 from Sentinel-2, 768 from ground photos, 44 from climate) | the `terrifi` package on the PC, at the polygon centroid. No year. |

- **One rule for both 10 m sources.** The value of a polygon is the mean over its pixels, and so is
  the value of its ring. Each pixel counts by the share of it that lies inside the shape. The outline
  is first simplified by 2 m on the ground, because it follows image pixels of 1–2 m that a 10 m
  embedding cannot see.
- **Year.** 2025, the year of the imagery behind the map, if at least 99% of the polygons have a vector
  for it. Otherwise 2024 for all polygons. For another year of the series the filter would read that
  year's embedding.
- **Limits on Tessera.** If the download passes 50 GB or 6 hours, Tessera is read for the polygons of
  the val regions plus 5,000 random others, and the doc says so.
- **A source that cannot be read** for this domain or on this PC is recorded here and left out.
- Sampling is done by `scripts/sample_polygon_embeddings.py`, which writes one parquet per source and
  can be stopped and started again. Its extra packages are in `requirements-postfilter.txt`.

```bash
python scripts/sample_polygon_embeddings.py --source alphaearth --ids review_verdicts.csv \
    --polygons south_rts_candidates.gpkg --out emb/alphaearth_2025.parquet      # also: tessera, terrifi
```

## 7. The open questions of the idea note

1. **Are the rejected polygons kept as labels?** Yes. Every verdict is an immutable JSONL record, and
   the `false` polygons are the negatives here. Nothing blocks the test.
2. **Does `cgm` change the labels the filter is trained on?** No. A verdict belongs to a polygon of the
   2025 map, and that map does not change. A model with `cgm` would produce a different set of
   polygons, with a different mix of false-positive types. §10 measures the filter on that set.
3. **Should the filter use `cgm`'s tile score as a feature?** No. The tile score already acts through
   the model's probability, which F0 reads. Adding it would tie the filter to one model, and the filter
   is meant to work on any model's polygons.
4. **Which scale fits the dominant false-positive type, about 3 km or 10 m?** The result answers it:
   TerriFi against the two 10 m embeddings, and for those the polygon, ring and polygon-minus-ring
   variants.

Already known and not the same question: AlphaEarth was tested as extra input channels of the
segmentation model and added nothing on top of NDVI (ledger family D, SE_PCA and SE_PROTO). That test
asked whether the embedding helps to outline a slump. This one asks whether it helps to tell a finished
polygon from a look-alike.

## 8. What the data looks like (2026-12-27)

The evaluation population is 33,193 reviewed polygons outside the test regions: 12,416 `rts`,
14,255 `false` and 6,522 `unsure`. They lie in 53 ecoregions; 110 polygons lie outside every ecoregion
and belong to no region here. The false rate below is the share of `false` among the firm verdicts.

| `max_prob` | `false` | `rts` | `unsure` | False rate |
|---|---:|---:|---:|---:|
| 0.40–0.45 | 3,244 | 152 | 512 | 95.5% |
| 0.45–0.55 | 3,917 | 744 | 1,200 | 84.0% |
| 0.55–0.65 | 2,922 | 732 | 1,285 | 80.0% |
| 0.65–0.80 | 2,271 | 2,162 | 1,342 | 51.2% |
| 0.80–0.90 | 1,244 | 1,730 | 1,194 | 41.8% |
| 0.90–1.00 | 657 | 6,896 | 989 | 8.7% |

| Latitude | `false` | `rts` | `unsure` | False rate |
|---|---:|---:|---:|---:|
| 45–60°N | 1,072 | 30 | 214 | 97.3% |
| 60–65°N | 1,770 | 514 | 659 | 77.5% |
| 65–70°N | 3,543 | 2,201 | 1,528 | 61.7% |
| 70–75°N | 6,632 | 7,083 | 3,259 | 48.4% |
| above 75°N | 1,238 | 2,588 | 862 | 32.4% |

| Region group (D1.0 `splits.yaml`) | `false` | `rts` | `unsure` | False rate |
|---|---:|---:|---:|---:|
| train regions | 12,681 | 11,454 | 5,773 | 52.5% |
| val regions | 1,119 | 931 | 680 | 54.6% |
| in no split | 455 | 31 | 69 | 93.6% |

The model's confidence and the latitude both carry much of the answer before any filter is fitted.
Two regions hold 73% of the real RTS: Canadian Middle Arctic Tundra (5,394) and Taimyr-Central Siberian
tundra (3,613).

**Hard regions.** 22 ecoregions are at least 90% false with at least 20 firm polygons. They hold
4,790 `false` polygons, which is 33.6% of all, and **140 real RTS**. With the line at 80%, 29 regions
hold 6,730 `false` (47.2%) and 452 real RTS.

| Hard region | Group | `rts` | `false` |
|---|---|---:|---:|
| Kalaallit Nunaat Arctic steppe | train | 18 | 1,659 |
| East Siberian taiga | train | 55 | 599 |
| Pacific Coastal Mountain icefields and tundra | train | 5 | 298 |
| Cherskii-Kolyma mountain tundra | train | 15 | 263 |
| Davis Highlands tundra | train | 3 | 246 |
| Interior Alaska-Yukon lowland taiga | val | 5 | 232 |
| Scandinavian and Russian taiga | train | 1 | 201 |
| Russian Bering tundra | train | 12 | 200 |
| Scandinavian Montane Birch forest and grasslands | train | 5 | 178 |
| Iceland boreal birch forests and alpine tundra | train | 7 | 141 |
| Mid-Canada Boreal Plains forests | none | 3 | 140 |
| Novosibirsk Islands Arctic desert | val | 3 | 132 |
| Midwest Canadian Shield forests | train | 2 | 112 |
| Interior Yukon-Alaska alpine tundra | train | 4 | 84 |
| Sakhalin Island taiga | none | 0 | 52 |
| Southern Hudson Bay taiga | none | 0 | 52 |
| Central Canadian Shield forests | none | 1 | 49 |
| Eastern Canadian Shield taiga | train | 1 | 45 |
| Eastern Canadian forests | none | 0 | 34 |
| Kola Peninsula tundra | train | 0 | 31 |
| Alaska Peninsula montane taiga | train | 0 | 21 |
| Arctic coastal tundra | train | 0 | 21 |

**Polygon size against the 10 m pixel.** Firm polygons: smallest 230 m², 5th percentile 1,496 m²,
median 9,999 m², 95th percentile 67,449 m², largest 825,690 m². One 10 m pixel covers 100 m². No
polygon is smaller than one pixel, and 0.14% are smaller than four. A polygon mean at 10 m is an average
over about 100 pixels at the median.

**Blocks and folds.** The polygons fall into 3,642 cells of 50 km. The largest cell holds 2.9% of them.
The five folds hold 5,899 to 7,150 polygons each, and the share of real RTS among their firm verdicts
runs from 40% to 53%. The 10 km buffer drops 1,459 to 2,510 training polygons per fold, and the
smallest train–test distance is 10.0 km in every fold. The fold map is `folds.png` of the run.

Missing embeddings by source and latitude are in §9.2.

## 9. Results

### 9.1 The free filters and the control (2026-12-27)

Run at commit `3d1dba0`, with no `--embeddings`. Outputs: `E:\rts_postfilter\eval\free\` on the PC.
All figures are at the threshold that keeps 99% of the real RTS, so every filter loses 124 of the
12,416. Intervals are 95%, from 2,000 cell-bootstrap replicates.

| Filter | Precision | Gain over F1, points | `false` removed | Hard regions: real RTS kept | Difference to F1, points | AUROC | AUROC within region |
|---|---:|---:|---:|---:|---:|---:|---:|
| no filter | 46.6% | | 0 | 140 of 140 | | | |
| F0 | 51.3% | −1.8 [−3.0, +0.3] | 2,589 (18.2%) | 139 of 140 | +1.4 [−1.2, +4.7] | 0.878 | 0.878 |
| **F1** | **53.1%** | | 3,410 (23.9%) | 137 of 140 | | 0.914 | 0.915 |
| F2 | 56.6% | +3.5 [+2.2, +5.2] | 4,832 (33.9%) | 116 of 140 | −15.0 [−22.1, −8.7], fails | 0.935 | 0.925 |
| control | 59.5% | +6.4 [+4.8, +8.1] | 5,892 (41.3%) | 102 of 140 | −25.0 [−33.7, −16.5], fails | 0.944 | 0.913 |

What the rule says:

1. **The check flags the control.** A filter that knows the ecoregion by name gains 6.4 points of
   precision over F1 and loses 38 of the 140 real RTS of the hard regions, where F1 loses 3. The check
   is strong enough to see this, so the candidates may be read.
2. **F2 fails the check, so the coordinates leave the baseline and F1 is the free baseline.** With
   coordinates the filter gains 3.5 points and loses 24 of the 140.
3. **A filter is worth having.** F1 against no filter: +6.6 points [+5.3, +7.5]. F1 removes 3,410
   `false` polygons, 23.9% of all, with one standard for every region.

Where the extra gain comes from is the main finding of this step:

| Filter | Hard regions: `false` removed (of 4,790) | Hard regions: real RTS lost (of 140) | Other regions: `false` removed (of 9,465) | Other regions: real RTS lost (of 12,276) |
|---|---:|---:|---:|---:|
| F1 | 1,349 | 3 | 2,061 | 121 |
| F2 | 2,782 | 24 | 2,050 | 100 |
| control | 3,832 | 38 | 2,060 | 86 |

Outside the hard regions the three filters remove the same number of `false` polygons. All of the
extra precision of F2 and of the control is taken from the hard regions, and it is paid with their
real RTS. This is selective deletion, learned from the data and not written as a rule, and it is what
*One standard for every region* forbids. The gain rule alone would have passed both.

Further figures, which decide nothing:

- With the line at 80% the check gives the same answer: F2 −6.2 points [−9.0, −3.1], control −10.2
  [−13.4, −6.4].
- F1 in the region groups: train regions 47.5% → 53.8%, val regions 45.4% → 52.6%, regions in no
  split 6.4% → 10.2%.
- Counting every kept `unsure` polygon as not RTS, the precision of F1 is 42.2%.
- F1 keeps 99.2% of the real RTS area. The real RTS it removes are of ordinary size.
- The shape features add 1.8 points to the confidence alone (F0 to F1), and the interval of that
  difference reaches 0.
- Gradient boosting on the features of F1 gives 54.7%, against 53.1% for the linear model.
- At other retentions the precision of F1 is 50.6% (99.5%), 56.8% (98%) and 65.0% (95%).
- The three real RTS that F1 removes in hard regions are `rts_id` 21949 (Kalaallit Nunaat Arctic
  steppe), 50281 (Iceland boreal birch forests and alpine tundra) and 58120 (Midwest Canadian Shield
  forests).

**A candidate now has to reach 56.1% precision** at 99% retention (F1 plus 3 points) without failing
the check.

### 9.2 The embeddings

Not run yet.

## 10. Four arms: model, `cgm`, post-filter, both

Run only if the post-filter passes §5 and `cgm` passes its screen ([cgm.md](cgm.md) §6). If either
fails, this section says so with the numbers and the comparison is not run.

The polygons are the verified 2025 polygons of the val regions, scored by each model (E2 of `cgm.md`).

| Arm | Polygons kept |
|---|---|
| A | by the control model at its operating point |
| B | by the `cgm` model, with its threshold set so that its retention equals A's |
| C | A's polygons minus those the post-filter rejects |
| D | B's polygons minus those the post-filter rejects |

The post-filter here is the embedding-only filter of the best embedding, fitted on the polygons of the
train regions, with its threshold fixed at 99% retention there. No model output enters it, so the same
filter applies to A and to B.

Reported: precision and retention of each arm; the real RTS of hard regions that each arm keeps; the
share of false positives that B, C and D remove (f_B, f_C, f_D). D is compared with what two independent
filters would remove, 1 − (1 − f_B)(1 − f_C), and with the larger of f_B and f_C. Above the first, the
two help each other; near the second, they are redundant; below it, they interfere. The overlap of the
removed sets is given too. Intervals come from the cell bootstrap and from the spread over seeds.

## 11. Limits

- **The labels are noisy.** Two reviewers agree on 71% of the replicated polygons (Cohen's κ 0.53,
  63 pairs). No filter can score far above what two people agree on.
- **The reviewed set is the confident part of the inventory** (§2). A result here says nothing about
  polygons with `max_prob` below 0.41.
- **M1.0 was trained in the train regions**, on 2024 imagery of many of the same slumps. Its confidence
  is therefore a stronger feature there than in a new place, and the free baseline may look better in
  the train regions than it will elsewhere. The results are split by region group for this reason.
- **Few real RTS lie in hard regions**, so the equal-treatment check sees only large shifts. The table
  over all ecoregions and the list of lost polygons show the small ones.
- **The 90% line** that defines a hard region is a choice. The check is also read at 80%.
- **One year.** The test uses 2025 only. Whether a filter fitted on 2025 holds in 2019 is not measured
  here.
