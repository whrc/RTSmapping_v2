# Embedding post-filter — can public embeddings tell real RTS from false ones?

**Purpose: test whether a simple classifier on public satellite embeddings removes false positives
from the polygon inventory, beyond what is already free: the model's confidence, the polygon's shape
and its coordinates.** The post-filter works outside the segmentation model. It takes the finished
polygons, reads an embedding at each one, and scores it with a logistic regression trained on the
review verdicts. It never sees PlanetScope imagery, and it changes nothing in M1.0.

**Status (2026-12-27): ALL FILTERS ARE SCORED. NO EMBEDDING PASSES THE RULE (§9.2).** The decision
rule in §5 was fixed before any filter was fitted. F1, the free filter that knows nothing about the
place, is the baseline in force, and it is worth having (§9.1). The two 10 m embeddings raise the
precision by 21 and 23 points over F1, but with one threshold they remove the real RTS of the hard
regions far more often than the others, so they fail the equal-treatment check. The polygon-minus-ring
variant fails it by a few polygons. §10 is not run. What to do with the result is open (end of §9.2).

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
polygons. Of these, 25,116 lie below the reviewed range. The other 651 lie inside it: 600 at `max_prob`
0.488 to 0.496, where every polygon below and above has a verdict, and 51 at the lowest reviewed value,
0.408. A review batch may still be open there; the verdict files do not say.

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
`StratifiedGroupKFold` (seed 42), which keeps every cell whole. Training polygons within 10 km of any
test polygon are dropped. The script records the smallest train–test distance of every fold and draws
the fold map. Each polygon is scored once, by the model that did not see its cell. All figures below
use these out-of-fold scores.

Details that this text left open, as the script has them (the independent check of §9.2 found them):

- A cell is `floor(x / 50 km)`, `floor(y / 50 km)` of the polygon's centroid on the grid.
- The folds are drawn over all polygons of the evaluation population, `unsure` included, with the
  verdict as the class. With a seed, `StratifiedGroupKFold` shuffles the cells, and the balance is then
  loose: the five folds hold 15.5% to 23.7% of the real RTS, where an even split is 20%.
- The buffer is the distance between centroids on the grid, and a test polygon is any scored polygon
  of the fold. A distance on this grid differs from the ground distance by up to 1.5% at 70°N and up
  to 8% at 46°N.
- The threshold is the highest one that keeps at least 99% of the real RTS. It removes 124 of the
  12,416.
- The model is `StandardScaler` and `LogisticRegression(C=1.0, max_iter=5000)` with no class weights.
  The scores of the five fold models are pooled as they are.
- Hard regions are counted on the evaluation population.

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

Added on 2026-12-27, after the first embeddings were scored, to show where a filter acts. These decide
nothing: for each filter, the `false` polygons removed and the real RTS lost in the hard regions and in
the others; the AUROC over pairs from the same hard region; the real RTS of hard regions kept at the
other retentions; and three more retentions (99.9%, 99.8% and 99.7%).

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
| Tessera | Cambridge TESSERA, release `v1.1-dclimate`, annual, 128 numbers per 10 m pixel | the `geotessera` package. First a test on 200 random polygons: Tessera goes on only if at least 95% of them have data. It is read as one small window per polygon from the Zarr store of the complete global run. The tiles that can be downloaded are a test run and hold 1% of the polygons (§9.2). |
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
4. **Which scale fits the dominant false-positive type, about 3 km or 10 m?** 10 m, at the object
   (§9.2). Added to F1, which has 53.1% precision at 99% retention, the polygon mean of a 10 m
   embedding gives 71.0% (AlphaEarth) and 73.4% (Tessera), the ring mean 62.6% and 62.5%, and TerriFi
   57.0%. TerriFi gains only in the hard regions, as the coordinates do, so the code of a place adds
   nothing that holds under one standard.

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

### 9.2 The embeddings (2026-12-27)

Run at commit `b1ba916`, with all three sources. Outputs: `E:\rts_postfilter\eval\all\` on the PC. A
copy, with the embedding tables and the inputs, is at `gs://rts-arctic-us/runs/postfilter/2026-12-27/`.
As in §9.1, every figure is at the threshold that keeps 99% of the real RTS, so every filter loses 124
of the 12,416. Intervals are 95%, from 2,000 cell-bootstrap replicates.

**No embedding passes the rule.** Each of the three candidates passes the gain rule and fails the
equal-treatment check. The two 10 m embeddings raise the precision by a large amount, in the hard
regions and in the others. But with one threshold they remove a real RTS of a hard region far more
often than a real RTS elsewhere, and F1 does not.

**What could be read.**

| Source | Year | Read as | Polygons with data |
|---|---|---|---:|
| AlphaEarth | 2025 | mean over the polygon and mean over its ring, 64 numbers each | 34,400 of 34,400 |
| Tessera | 2025 | the same, 128 numbers each | 34,375 of 34,400 |
| TerriFi | none | value at the centroid, 1,580 numbers | 34,400 of 34,400 |

- **Tessera.** The tiles that `geotessera` downloads by default are a test run, and they hold 355 of
  the 34,400 polygons (1.0%). The complete global run is the Zarr store `v1.1-dclimate`, which the
  script reads as one small window per polygon. In the test of §6, 200 of 200 random polygons had data
  for 2025. The full read took 91 minutes, so the limits of §6 were not reached.
- **The 25 polygons with no Tessera value** are 23 of the 35 polygons within 0.75° of the 180°
  meridian in Chukotka, and 2 on the coast of south-west Alaska. By latitude that is 2 of 1,407
  polygons at 45–60°N, 1 of 3,339 at 60–65°N, 22 of 7,669 at 65–70°N and none north of 70°N. Their
  verdicts are 21 `false`, 1 `rts` and 3 `unsure`. Whether the store has a gap at the meridian or the
  reader fails there was not checked.
- **TerriFi.** The weights are `terrifi-v1.safetensors` of the Hugging Face repository `MVRL/Terrifi`,
  revision `440295985ed309f40a66251c51fb6b486bd28fa1`. The script takes the newest revision and does
  not pin this one.
- **A polygon with no embedding is not judged,** so the filter keeps it (§3). The last column of the
  next table counts these polygons among those with a firm verdict.
- **Each table was made twice.** AlphaEarth and Tessera were assembled again from their parts, TerriFi
  was computed again, and 200 polygons were read again from the Tessera store. The files and the
  values were identical. The sha256 of each table is in `SHA256SUMS.txt` of the copy.

**The candidates and their variants.** In the names, `[p]` is the polygon mean alone, `[r]` the ring
mean alone, and `[p-r]` the polygon mean minus the ring mean.

| Filter | Role | Precision | Gain over F1, points | `false` removed | Hard regions: real RTS kept | Difference to F1, points | AUROC | AUROC within region | Not judged |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F1 | free baseline | 53.1% |  | 3,410 (23.9%) | 137 of 140 |  | 0.914 | 0.915 | 0 |
| **F1 + AlphaEarth** | candidate | 73.9% | +20.8 [+17.9, +23.1] | 9,916 (69.6%) | 104 of 140 | −23.6 [−33.6, −15.6], fails | 0.982 | 0.981 | 0 |
| F1 + AlphaEarth [p] | variant | 71.0% | +17.9 [+14.7, +20.1] | 9,235 (64.8%) | 99 of 140 | −27.1 [−36.3, −18.5], fails | 0.977 | 0.974 | 0 |
| F1 + AlphaEarth [r] | variant | 62.6% | +9.4 [+7.9, +11.1] | 6,902 (48.4%) | 104 of 140 | −23.6 [−32.0, −15.5], fails | 0.960 | 0.951 | 0 |
| F1 + AlphaEarth [p-r] | variant | 65.4% | +12.3 [+10.1, +14.4] | 7,765 (54.5%) | 129 of 140 | −5.7 [−10.0, −1.3], fails | 0.968 | 0.972 | 0 |
| AlphaEarth only | embedding only | 64.9% | +11.8 [+7.9, +15.0] | 7,614 (53.4%) | 99 of 140 | −27.1 [−38.7, −17.4], fails | 0.958 | 0.953 | 0 |
| **F1 + Tessera** | candidate | 76.1% | +22.9 [+20.2, +25.6] | 10,388 (72.9%) | 118 of 140 | −13.6 [−21.8, −7.3], fails | 0.983 | 0.983 | 22 |
| F1 + Tessera [p] | variant | 73.4% | +20.3 [+17.2, +22.8] | 9,797 (68.7%) | 116 of 140 | −15.0 [−23.1, −7.8], fails | 0.981 | 0.981 | 22 |
| F1 + Tessera [r] | variant | 62.5% | +9.3 [+7.8, +12.3] | 6,867 (48.2%) | 125 of 140 | −8.6 [−14.7, −2.4], fails | 0.962 | 0.952 | 21 |
| F1 + Tessera [p-r] | variant | 70.3% | +17.2 [+13.7, +19.5] | 9,062 (63.6%) | 127 of 140 | −7.1 [−13.1, −2.4], fails | 0.977 | 0.979 | 22 |
| Tessera only | embedding only | 66.8% | +13.7 [+9.1, +17.2] | 8,147 (57.2%) | 113 of 140 | −17.1 [−27.5, −9.5], fails | 0.965 | 0.960 | 22 |
| **F1 + TerriFi** | candidate | 57.0% | +3.9 [+2.5, +6.5] | 4,975 (34.9%) | 107 of 140 | −21.4 [−31.5, −13.0], fails | 0.940 | 0.925 | 0 |
| TerriFi only | embedding only | 52.0% | −1.1 [−2.9, +0.9] | 2,911 (20.4%) | 103 of 140 | −24.3 [−36.1, −13.8], fails | 0.845 | 0.757 | 0 |

**What the rule says.**

1. **AlphaEarth does not pass.** With polygon and ring together it gains 20.8 points and keeps 104 of
   the 140 real RTS of the hard regions, where F1 keeps 137. That fails the check, so the fallback of
   §5 applies and the polygon-minus-ring variant is read in its place. The variant gains 12.3 points
   [+10.1, +14.4], which passes the gain rule. It keeps 129 of 140, a difference to F1 of −5.7 points
   [−10.0, −1.3]. The whole interval lies below 0, so the variant fails the check too.
2. **Tessera does not pass.** With polygon and ring together it gains 22.9 points and keeps 118 of the
   140. That fails the check, so the variant is read. The variant gains 17.2 points [+13.7, +19.5]
   and keeps 127 of 140, a difference of −7.1 points [−13.1, −2.4]. It fails the check too.
3. **TerriFi does not pass.** It gains 3.9 points [+2.5, +6.5], which passes the gain rule. It keeps
   107 of 140, a difference of −21.4 points [−31.5, −13.0].
4. **There is no best embedding,** so §10 is not run.

**Where the gain comes from, and who pays for it.**

| Filter | Hard regions: `false` removed (of 4,790) | Hard regions: real RTS lost (of 140) | Other regions: `false` removed (of 9,465) | Other regions: real RTS lost (of 12,276) | AUROC within region, hard regions only |
|---|---:|---:|---:|---:|---:|
| F1 | 1,349 | 3 | 2,061 | 121 | 0.848 |
| F1 + AlphaEarth | 4,072 | 36 | 5,844 | 88 | 0.897 |
| F1 + AlphaEarth [p] | 3,987 | 41 | 5,248 | 83 | 0.867 |
| F1 + AlphaEarth [r] | 3,644 | 36 | 3,258 | 88 | 0.861 |
| F1 + AlphaEarth [p-r] | 2,810 | 11 | 4,955 | 113 | 0.892 |
| AlphaEarth only | 3,752 | 41 | 3,862 | 83 | 0.822 |
| F1 + Tessera | 3,971 | 22 | 6,417 | 102 | 0.912 |
| F1 + Tessera [p] | 3,779 | 24 | 6,018 | 100 | 0.902 |
| F1 + Tessera [r] | 3,238 | 15 | 3,629 | 109 | 0.884 |
| F1 + Tessera [p-r] | 3,140 | 13 | 5,922 | 111 | 0.902 |
| Tessera only | 3,280 | 27 | 4,867 | 97 | 0.842 |
| F1 + TerriFi | 3,025 | 33 | 1,950 | 91 | 0.760 |
| TerriFi only | 2,318 | 37 | 593 | 87 | 0.644 |

1. **A 10 m embedding helps in every kind of region.** Outside the hard regions, F1 + AlphaEarth
   removes 5,844 `false` polygons and F1 + Tessera 6,417, where F1 removes 2,061. Both lose fewer real
   RTS there than F1 (88 and 102 against 121). F2 and the control were different (§9.1): they gained
   nothing outside the hard regions.
2. **Its cost falls on the hard regions.** With one threshold, F1 + AlphaEarth removes 36 of the 140
   real RTS of the hard regions (26%) and 88 of the 12,276 others (0.7%). F1 + Tessera removes 22 of
   the 140 (16%) and 102 of the others (0.8%). F1 removes 3 of the 140 (2%) and 121 of the others
   (1.0%).
3. **The filter does not rank the polygons of a hard region worse. It scores them lower.** Inside a
   hard region, both 10 m embeddings rank real above false better than F1 does: the AUROC over pairs
   from the same hard region is 0.897 with AlphaEarth and 0.912 with Tessera, against 0.848. But
   they place the real RTS of a hard region lower among all real RTS than F1 does. The threshold
   removes the lowest 1% of all real RTS, so it reaches them first. The next table shows where they
   sit.
4. **TerriFi acts as the coordinates do.** Outside the hard regions, F1 + TerriFi removes 1,950
   `false` polygons, which is fewer than F1 alone. All of its gain is taken from the hard regions, and
   it costs 33 of their 140 real RTS. Inside a hard region it ranks worse than F1 (0.760, and 0.644
   for TerriFi alone).

Where the polygons of the hard regions sit on each filter's scale. A value of 50% is the middle of
all real RTS, or of all `false` polygons. This table was computed after the result was seen.

| Filter | Real RTS of hard regions: median rank among all real RTS | `false` polygons of hard regions: median rank among all `false` polygons |
|---|---:|---:|
| F1 | 22% | 44% |
| F2 | 9% | 27% |
| control | 4% | 20% |
| F1 + AlphaEarth | 7% | 28% |
| F1 + AlphaEarth [p] | 7% | 26% |
| F1 + AlphaEarth [r] | 6% | 22% |
| F1 + AlphaEarth [p-r] | 20% | 46% |
| F1 + Tessera | 7% | 40% |
| F1 + Tessera [p] | 7% | 41% |
| F1 + Tessera [r] | 7% | 31% |
| F1 + Tessera [p-r] | 11% | 49% |
| F1 + TerriFi | 7% | 24% |

With F1, the real RTS of the hard regions sit at the 22nd percentile of all real RTS. With either
10 m embedding they sit at the 7th. Two things lower them:

- **The land around the polygon.** The ring lies outside the object. A filter with the ring mean
  alone still loses 36 (AlphaEarth) and 15 (Tessera) of the 140. With AlphaEarth the `false` polygons
  of the hard regions move down the scale as well, from the 44th percentile to the 28th, as they do
  with the coordinates and with the region's name. So the whole region gets a lower score, and one
  threshold on such a scale works as a threshold per region, although nobody gave the model the
  region. With Tessera this shift is small (40th).
- **The object.** With the ring subtracted, the loss falls to 11 and 13 of the 140. It stays above
  the 3 of F1.

This test cannot say why. The model may have learned that RTS are rare in such a landscape. Or an RTS
there may look different from the RTS of the two ecoregions that hold 73% of all real RTS (Canadian
Middle Arctic Tundra and Taimyr-Central Siberian tundra). Both lead to the same result: the hard
regions keep their real RTS less well than under a method that cannot know the place. That is the
test of *One standard for every region*.

**The polygon-minus-ring variant keeps most of the gain and less of the cost.** It holds only how the
object differs from the land around it. It removes 7,765 `false` polygons with AlphaEarth and 9,062
with Tessera, against 3,410 for F1. It loses 11 and 13 of the 140 real RTS of the hard regions,
against 3. That is the fail of the rule.

**How firm each answer is.**

- *The three candidates as §3 defines them: firm.* The interval of the difference ends far below 0:
  at −15.6 for F1 + AlphaEarth, −7.3 for F1 + Tessera and −13.0 for F1 + TerriFi. The line at 80%
  gives the same answer (−10.0 [−13.7, −6.5], −7.5 [−12.1, −3.8] and −8.2 [−12.0, −4.5]).
- *The polygon-minus-ring variants: a fail by a few polygons.* One real RTS of a hard region is 0.7
  points. For AlphaEarth the interval ends at −1.3 points, and with the line at 80% it is −2.9
  [−5.3, −0.8]. In the independent run below it ends at −0.7. Over nine ways to draw the folds it
  ends between −1.3 and 0.0, and in one of the nine it reaches 0, where the check does not fail. For
  Tessera the interval ends at −2.4, in this run and in the independent one, and with the line at 80%
  it is −4.4 [−7.1, −2.0]. The nine fold splits were not run for Tessera. The rule was fixed
  before the result, so the answer stays "does not pass". It is not a settled answer about the
  variant, because 140 polygons are a small set and a few more of them kept would have changed it.
  More verdicts in the hard regions would settle it.

**Checks of the result.**

1. *An independent run.* A second agent wrote its own evaluation from the text of §2–§5, without
   `eval_postfilter.py` and without these results. Its population is identical. Its figures are 52.9%
   and 137 of 140 for F1, 73.2% and 102 of 140 for F1 + AlphaEarth, and 65.0% and 130 of 140 for
   F1 + AlphaEarth [p-r]. Of the real RTS lost in hard regions, the two runs share all 3 for F1, 34
   for F1 + AlphaEarth (36 here, 38 there) and 10 for the variant (11 here, 10 there). The two runs
   differ in how the folds are drawn, which this doc did not fix in detail (§4 now does).
   That run was made before Tessera was read. Its functions were then given the Tessera table by a
   short driver. They give 76.0% and 119 of 140 for F1 + Tessera, and 70.1% and 127 of 140 for
   F1 + Tessera [p-r]. Of the real RTS lost in hard regions, the two runs share 20 for F1 + Tessera
   (22 here, 21 there) and all 13 for the variant.
2. *A shuffled embedding.* The rows of the AlphaEarth table were permuted among the polygons. Over
   five permutations, F1 with the shuffled embedding gives 52.5% to 53.2% precision and keeps 136 or
   137 of 140, which is the level of F1 alone. So the gain comes from the embedding at the polygon's
   own place, and not from a fault in the pipeline.
3. *Leave one ecoregion out,* with no buffer: each ecoregion is scored by a model that saw none of
   it. F1 gives 52.3% and keeps 137 of 140. F1 + AlphaEarth gives 65.7% and keeps 112, and its
   variant 59.7% and 133. F1 + Tessera gives 70.7% and keeps 125, and its variant 63.7% and 131. So a
   part of the gain needs polygons of the same region in the training set (73.2% falls to 65.7%, and
   76.0% to 70.7%). The loss in the hard regions stays when the region was never seen, so the model
   does not remember a place. It reads the kind of land.
4. *Other fold splits,* with AlphaEarth. Over the nine splits, F1 gives 52.8% to 53.0% and keeps 136
   or 137. F1 + AlphaEarth gives 73.2% to 74.2% and keeps 101 to 105. The variant gives 65.0% to
   65.8% and keeps 129 to 131.

The script and the outputs of the independent run, and the driver for Tessera, are in `independent/`
of the copy. The independent run checks the evaluation. It reads the same embedding tables, so it
does not check the sampling.

**Further figures, which decide nothing.**

- *Which part of a 10 m embedding carries the gain.* The polygon mean alone gives 71.0% (AlphaEarth)
  and 73.4% (Tessera). The ring mean alone gives 62.6% and 62.5%. TerriFi, the code of a place of
  about 3 km, gives 57.0%. This answers question 4 of §7.
- *The embedding with no model output,* so with no confidence and no shape: AlphaEarth 64.9%, Tessera
  66.8%, TerriFi 52.0%. F1 has 53.1%. All three fail the check.
- *Counting every kept `unsure` polygon as not RTS:* F1 42.2%, F1 + AlphaEarth 55.7%, F1 + Tessera
  57.0%, the two [p-r] variants 50.2% and 53.4%, F1 + TerriFi 44.7%.
- *By area,* F1, the candidates and the [p-r] variants each keep 99.1% to 99.2% of the real RTS area.
- *Gradient boosting* on the same features gives 54.7% for F1, 73.2% for F1 + AlphaEarth [p-r], 76.2%
  for F1 + Tessera [p-r] and 62.4% for F1 + TerriFi. So a non-linear model gains more. It keeps
  97.9%, 87.1%, 90.0% and 83.6% of the real RTS of the hard regions, so the embeddings stay below F1
  there.
- *Other retentions.* Precision, and in brackets the real RTS of the hard regions kept, of 140:

| Filter | 99.9% | 99.8% | 99.7% | 99.5% | 98% | 95% |
|---|---:|---:|---:|---:|---:|---:|
| F1 | 47.9% (138) | 48.8% (137) | 49.3% (137) | 50.6% (137) | 56.8% (134) | 65.0% (121) |
| F1 + AlphaEarth | 54.1% (132) | 58.2% (126) | 61.9% (120) | 66.0% (112) | 81.9% (93) | 90.4% (81) |
| F1 + AlphaEarth [p-r] | 51.9% (138) | 54.7% (135) | 56.7% (134) | 60.0% (132) | 71.6% (122) | 82.1% (107) |
| F1 + Tessera | 56.1% (134) | 59.7% (133) | 62.5% (130) | 68.2% (125) | 83.8% (101) | 91.5% (78) |
| F1 + Tessera [p-r] | 52.6% (138) | 56.2% (136) | 59.1% (136) | 62.7% (133) | 78.6% (120) | 88.4% (89) |
| F1 + TerriFi | 48.6% (132) | 50.4% (128) | 51.7% (125) | 53.6% (118) | 63.0% (94) | 73.0% (74) |

**Computed after the result was seen.** These figures describe the result. No decision should rest on
them alone.

- *The rank table above.*
- *A threshold that protects the hard regions.* For each filter, take the highest threshold that
  still keeps 137 of the 140, as F1 does at 99% retention. F1 then removes 3,463 `false` polygons and
  133 real RTS. F1 + AlphaEarth removes 2,183 and 4, F1 + AlphaEarth [p-r] 3,515 and 19, F1 + Tessera
  3,653 and 8, F1 + Tessera [p-r] 4,204 and 20, and F1 + TerriFi 229 and 3. So when the hard regions
  are treated as F1 treats them, a 10 m embedding removes 2,183 to 4,204 `false` polygons, where F1
  removes 3,463, and it loses 4 to 20 real RTS, where F1 loses 133. Most of the gain in precision is
  then given up, and what stays is a much smaller loss of real RTS. Each of these thresholds rests on
  the scores of three or four polygons, so the figures are rough.
- *Chukchi Peninsula tundra* is one verdict away from the 90% line (287 `false` of 319 firm).
  Of its 32 real RTS, F1 loses none and the candidates and [p-r] variants lose 2 to 5. Counted as
  hard, it would leave the differences to F1 about as they are. The intervals were not computed
  again.
- *Where the 124 lost real RTS lie.* F1 loses 65 of its 124 in the two ecoregions that hold 73% of
  the real RTS. F1 + AlphaEarth loses 25 there, F1 + Tessera 38, the [p-r] variants 48 and 49, and
  F1 + TerriFi 37. An embedding moves the loss from the regions with many RTS to the regions with
  few.

**Every ecoregion,** with the same columns for each: the `false` polygons that a filter removes and
the real RTS that it loses. The `rts_id` of every real RTS lost in a hard region is in
`lost_in_hard_regions.csv` of the run.

| Ecoregion | Hard | `rts` | `false` | F1 | F1 + AlphaEarth | F1 + AlphaEarth [p-r] | F1 + Tessera | F1 + Tessera [p-r] | F1 + TerriFi |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Taimyr-Central Siberian tundra |  | 3,613 | 3,553 | 488, 21 | 2,428, 14 | 2,043, 15 | 2,916, 32 | 2,687, 29 | 531, 29 |
| Canadian Middle Arctic Tundra |  | 5,394 | 1,779 | 478, 44 | 754, 11 | 814, 33 | 747, 6 | 819, 20 | 281, 8 |
| Kalaallit Nunaat Arctic steppe | yes | 18 | 1,659 | 412, 1 | 1,509, 6 | 802, 1 | 1,457, 4 | 978, 1 | 1,177, 9 |
| Canadian High Arctic tundra |  | 157 | 979 | 225, 2 | 559, 7 | 426, 4 | 652, 9 | 476, 6 | 252, 3 |
| East Siberian taiga | yes | 55 | 599 | 210, 0 | 512, 7 | 436, 4 | 463, 4 | 416, 2 | 363, 8 |
| Canadian Low Arctic tundra |  | 857 | 561 | 157, 15 | 369, 7 | 271, 5 | 383, 10 | 324, 4 | 153, 9 |
| Northeast Siberian taiga |  | 85 | 448 | 126, 3 | 333, 3 | 232, 1 | 310, 5 | 278, 3 | 148, 3 |
| Pacific Coastal Mountain icefields and tundra | yes | 5 | 298 | 80, 0 | 280, 4 | 194, 0 | 215, 1 | 190, 0 | 242, 4 |
| Chukchi Peninsula tundra |  | 32 | 287 | 75, 0 | 238, 3 | 201, 2 | 238, 2 | 232, 2 | 105, 5 |
| Cherskii-Kolyma mountain tundra | yes | 15 | 263 | 49, 0 | 181, 4 | 143, 1 | 203, 4 | 183, 3 | 77, 0 |
| Ogilvie-MacKenzie alpine tundra |  | 959 | 258 | 73, 11 | 100, 11 | 115, 16 | 95, 4 | 106, 8 | 12, 2 |
| Brooks-British Range tundra |  | 262 | 252 | 49, 4 | 190, 6 | 183, 8 | 191, 5 | 212, 8 | 60, 1 |
| Davis Highlands tundra | yes | 3 | 246 | 61, 0 | 220, 2 | 165, 0 | 226, 1 | 180, 0 | 169, 2 |
| Interior Alaska-Yukon lowland taiga | yes | 5 | 232 | 53, 0 | 168, 0 | 105, 0 | 187, 0 | 139, 0 | 125, 0 |
| Yamal-Gydan tundra |  | 221 | 204 | 58, 6 | 120, 1 | 86, 1 | 131, 5 | 115, 5 | 36, 5 |
| Scandinavian and Russian taiga | yes | 1 | 201 | 45, 0 | 185, 0 | 152, 0 | 173, 0 | 147, 0 | 170, 0 |
| Russian Bering tundra | yes | 12 | 200 | 62, 0 | 144, 1 | 132, 1 | 149, 0 | 153, 0 | 72, 2 |
| Scandinavian Montane Birch forest and grasslands | yes | 5 | 178 | 71, 0 | 149, 3 | 121, 0 | 144, 2 | 128, 2 | 133, 3 |
| Russian Arctic desert |  | 275 | 173 | 45, 7 | 71, 5 | 59, 9 | 82, 3 | 67, 3 | 34, 8 |
| Northeast Siberian coastal tundra |  | 55 | 157 | 32, 0 | 93, 1 | 72, 0 | 104, 1 | 82, 0 | 39, 1 |
| Iceland boreal birch forests and alpine tundra | yes | 7 | 141 | 32, 1 | 104, 4 | 67, 1 | 109, 2 | 66, 1 | 97, 3 |
| Mid-Canada Boreal Plains forests | yes | 3 | 140 | 55, 0 | 134, 2 | 119, 2 | 131, 2 | 114, 1 | 89, 1 |
| Arctic foothills tundra |  | 78 | 134 | 22, 2 | 88, 2 | 70, 1 | 85, 4 | 87, 5 | 32, 5 |
| Novosibirsk Islands Arctic desert | yes | 3 | 132 | 46, 0 | 50, 0 | 40, 0 | 79, 0 | 62, 1 | 42, 0 |
| Northwest Territories taiga |  | 149 | 129 | 36, 1 | 75, 1 | 43, 4 | 84, 1 | 66, 4 | 21, 1 |
| Midwest Canadian Shield forests | yes | 2 | 112 | 48, 1 | 99, 2 | 79, 1 | 105, 2 | 87, 2 | 71, 1 |
| Alaska-St. Elias Range tundra |  | 19 | 97 | 33, 1 | 77, 0 | 68, 1 | 68, 3 | 72, 3 | 41, 1 |
| Interior Yukon-Alaska alpine tundra | yes | 4 | 84 | 20, 0 | 59, 0 | 51, 0 | 55, 0 | 55, 0 | 30, 0 |
| outside every ecoregion |  | 21 | 75 | 24, 0 | 63, 0 | 46, 0 | 56, 0 | 52, 0 | 40, 1 |
| Muskwa-Slave Lake taiga |  | 27 | 68 | 26, 0 | 49, 0 | 40, 0 | 46, 0 | 36, 0 | 25, 2 |
| Watson Highlands taiga |  | 32 | 61 | 14, 0 | 39, 5 | 27, 4 | 36, 2 | 34, 2 | 16, 0 |
| Northern Cordillera forests |  | 6 | 53 | 19, 1 | 44, 4 | 34, 2 | 37, 0 | 36, 1 | 23, 0 |
| Sakhalin Island taiga | yes | 0 | 52 | 26, 0 | 51, 0 | 50, 0 | 49, 0 | 48, 0 | 30, 0 |
| Southern Hudson Bay taiga | yes | 0 | 52 | 15, 0 | 52, 0 | 46, 0 | 50, 0 | 46, 0 | 36, 0 |
| Central Canadian Shield forests | yes | 1 | 49 | 18, 0 | 49, 1 | 34, 0 | 48, 0 | 44, 0 | 24, 0 |
| Okhotsk-Manchurian taiga |  | 6 | 45 | 29, 0 | 33, 1 | 37, 1 | 39, 4 | 36, 3 | 36, 4 |
| Eastern Canadian Shield taiga | yes | 1 | 45 | 14, 0 | 43, 0 | 28, 0 | 41, 0 | 39, 0 | 24, 0 |
| Beringia lowland tundra |  | 11 | 37 | 7, 0 | 33, 0 | 11, 0 | 31, 0 | 27, 0 | 9, 0 |
| Eastern Canadian forests | yes | 0 | 34 | 13, 0 | 34, 0 | 10, 0 | 33, 0 | 24, 0 | 12, 0 |
| Kamchatka tundra |  | 7 | 31 | 15, 3 | 22, 4 | 25, 4 | 25, 2 | 24, 2 | 12, 1 |
| Kola Peninsula tundra | yes | 0 | 31 | 5, 0 | 17, 0 | 11, 0 | 20, 0 | 14, 0 | 20, 0 |
| Alaska Peninsula montane taiga | yes | 0 | 21 | 7, 0 | 18, 0 | 15, 0 | 17, 0 | 16, 0 | 13, 0 |
| Arctic coastal tundra | yes | 0 | 21 | 7, 0 | 14, 0 | 10, 0 | 17, 0 | 11, 0 | 9, 0 |
| Beringia upland tundra |  | 1 | 18 | 3, 0 | 11, 0 | 6, 0 | 12, 0 | 13, 0 | 5, 0 |
| Kamchatka-Kurile meadows and sparse forests |  | 4 | 15 | 10, 0 | 12, 0 | 12, 1 | 12, 2 | 10, 1 | 9, 1 |
| Wrangel Island Arctic desert |  | 0 | 13 | 3, 0 | 9, 0 | 5, 0 | 5, 0 | 4, 0 | 5, 0 |
| Urals montane forest and taiga |  | 0 | 8 | 3, 0 | 8, 0 | 8, 0 | 8, 0 | 7, 0 | 8, 0 |
| Trans-Baikal conifer forests |  | 0 | 7 | 2, 0 | 7, 0 | 5, 0 | 5, 0 | 5, 0 | 5, 0 |
| Copper Plateau taiga |  | 4 | 6 | 3, 0 | 2, 1 | 2, 0 | 3, 1 | 2, 1 | 3, 1 |
| Ahklun and Kilbuck Upland Tundra |  | 1 | 6 | 2, 0 | 6, 1 | 5, 1 | 5, 1 | 5, 1 | 2, 0 |
| Trans-Baikal Bald Mountain tundra |  | 0 | 6 | 3, 0 | 6, 0 | 6, 0 | 6, 0 | 5, 0 | 4, 0 |
| Kamchatka taiga |  | 0 | 3 | 1, 0 | 3, 0 | 3, 0 | 3, 0 | 2, 0 | 3, 0 |
| Aleutian Islands tundra |  | 0 | 1 | 0, 0 | 1, 0 | 0, 0 | 1, 0 | 0, 0 | 0, 0 |
| Torngat Mountain tundra |  | 0 | 1 | 0, 0 | 1, 0 | 0, 0 | 1, 0 | 1, 0 | 0, 0 |
| **All** | | 12,416 | 14,255 | 3,410, 124 | 9,916, 124 | 7,765, 124 | 10,388, 124 | 9,062, 124 | 4,975, 124 |

**What is open.** The rule gives no embedding a pass, so nothing is adopted here. What follows is the
user's decision (§1):

- whether F1, which is free and keeps the hard regions' real RTS, removes polygons before the review
  of another year, or only orders the queue;
- whether a 10 m embedding orders the review queue. That removes nothing only if the whole queue is
  still reviewed;
- whether the polygon-minus-ring variant gets a test of its own, with the rule fixed beforehand, on
  verdicts that this test did not use;
- whether to leave the embeddings.

## 10. Four arms: model, `cgm`, post-filter, both

Run only if the post-filter passes §5 and `cgm` passes its screen ([cgm.md](cgm.md) §6). If either
fails, this section says so with the numbers and the comparison is not run.

**Not run (2026-12-27; `cgm` added 2026-12-29).** No embedding passes §5: each of the three
candidates fails the equal-treatment check (§9.2), so there is no post-filter to put into arms C
and D. `cgm` does not pass its screen either, with max pooling or with average pooling
([cgm.md](cgm.md) §8.3, which is on the branch `g4-cgm-screen` until it is merged), so there is no
arm B. The design below stays as it was written.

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
