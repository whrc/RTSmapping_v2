# Embedding post-filter — can public embeddings tell real RTS from false ones?

**Purpose: test whether a simple classifier on public satellite embeddings removes false positives
from the polygon inventory, beyond what is already free: the model's confidence, the polygon's shape
and its coordinates.** The post-filter works outside the segmentation model. It takes the finished
polygons, reads an embedding at each one, and scores it with a logistic regression trained on the
review verdicts. It never sees PlanetScope imagery, and it changes nothing in M1.0.

**Status (2026-12-27): SPEC WRITTEN, NO FILTER SCORED.** The decision rule in §5 was fixed before any
filter was fitted. §8 holds what the data looks like; §9 will hold the results.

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
| Tessera v1.1 | Cambridge TESSERA, annual, 128 numbers per 10 m pixel | the `geotessera` package. First a test on 200 random polygons: Tessera goes on only if at least 95% of them have data. |
| TerriFi | MVRL location encoder: the Earth divided into territories of about 3 km, each with a learned code | the `terrifi` package on the PC, at the polygon centroid. No year. |

- **Year.** 2025, the year of the imagery behind the map, if at least 99% of the polygons have a vector
  for it. Otherwise 2024 for all polygons. For another year of the series the filter would read that
  year's embedding.
- **Limits on Tessera.** If the download passes 50 GB or 6 hours, Tessera is read for the polygons of
  the val regions plus 5,000 random others, and the doc says so.
- **A source that cannot be read** for this domain or on this PC is recorded here and left out.
- Sampling is done by `scripts/sample_polygon_embeddings.py`, which writes one parquet per source and
  can be stopped and started again. Its extra packages are in `requirements-postfilter.txt`.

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

To be filled by the first run of `scripts/eval_postfilter.py`, before any model is read: verdicts by
ecoregion, latitude and `max_prob` band; the hard regions and the real RTS in them; polygon size against
the 10 m pixel; the cells and the fold map; missing embeddings by source and latitude.

## 9. Results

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
