# Mining review verdicts into training data — spec SSoT

How a year's review census becomes training tiles. This file owns the **rules**: which polygons
become tiles, how each pixel is labelled, how held-out regions and a still-running census are handled,
and what a staged root contains. It does not own the census protocol (`post-inference/review_campaign.md`),
the version ids (`versions.yaml`), or training and evaluation of the mined data (a later spec).

Supersedes `docs/future_work/mining_2025_tiles.md`. Code: `data/mining.py` (shared logic),
`scripts/mine_select.py`, `scripts/mine_stage.py`; parameters in `configs/mining/<data id>.yaml`.

## 1. Why the census cannot be used as-is

The census is a precision pass over the model's own candidates. Its positives are only what the model
found, their outlines are the model's 0.30 contours, and the rest of every tile is unverified. Every
rule below exists to keep those three facts from turning into wrong labels.

## 2. Rules

1. **Census polygons are the only source of samples and labels.** D1.0's 2024 labels are a cross
   check only (§7).
2. **Negatives are decided automatically.** A verified `false` polygon becomes a hard-negative tile
   when a 512 × 512 window around it contains no `rts`, `unsure` or unreviewed census polygon.
3. **Every true positive is categorised by hand** as *asis*, *adjust* or *drop* (§8).
4. **Poorly represented regions first, well-represented regions last** in the categorisation queue (§6).
5. **Every region is mined, val and test included**; held-out-region tiles live in their own root (§9).
6. **Mining is append-only** (§10).

## 3. Seeds

- A **seed** is a census polygon with a coverage verdict of `rts` or `false`. Verdicts are read
  straight from the campaign's `verdicts/*.jsonl` with `scripts/merge_review_verdicts.py`'s merge
  rules (coverage verdict authoritative).
- A polygon whose injected replicate disagrees with its coverage verdict is not a seed; it is labelled
  like an `unsure` polygon.
- A seed's region is the `circumpolar_subregions` region containing its centroid, or `none` when no
  region does (`none` is a region like any other for §6; §9 still applies by footprint).

## 4. Windows

- 512 × 512 px on the z15 pixel grid (4.7773 m, EPSG:3857), so `inference.tiles.read_tile` reads
  without resampling. `Tile_ID` is the 12-character geohash of the window centre (data.md §3.2).
- A coarse offset grid (`search_step_px`) is searched that keeps the seed's bounding box inside with
  ≥ `margin_px` on every side. Feasible windows are ranked by fewest census polygons cut by the edge,
  then fewest open (`unsure`/unreviewed) polygons, then distance to the seed, then a jitter seeded by
  (42, `rts_id`). Ranking uses bounding boxes; labels (§5) use exact geometry.
- A window must lie wholly inside the year's quad index, and its `Tile_ID` must not exist in any
  existing root. At staging any alpha = 0 pixel drops the tile.
- Positive seeds are placed first in queue order (§6), then negative seeds by `max_prob` descending
  (the model's most confident mistakes first). A seed whose bounding box lies inside an accepted
  window joins it; otherwise its best window with IoU ≤ `max_window_iou` against every accepted window
  is accepted. A negative window additionally holds no `rts`, `unsure` or unreviewed polygon (bounding
  boxes, so the test errs towards rejecting).

## 5. Labels

**Negatives.** `RTSDataset._read_label` returns zeros for every negative and never opens a label file
(`data/dataset.py`), so a negative cannot carry a mask. A negative window therefore holds nothing but
`false` polygons and unmarked ground, and is written without a label file. The residual risk — a slump
the model never detected inside the window — is accepted.

`TrainClass` stays `negative` (data.md §7.1). Mined negatives are told apart only by provenance
columns (`track = hard_negative`, `year`, `seed_max_prob`), so a later experiment can treat them
differently without restaging.

**Positives** carry a label file:

| Census polygon in the window | Label |
| --- | --- |
| `rts`, categorised *asis* | 1 in the core, 255 on a ring around the 0.30 outline |
| `rts`, adjusted in ArcGIS | as drawn (1 or 255), no extra ring |
| `rts` cut by the window edge, not yet categorised, *drop*, or *adjust* without an edit | 255 |
| `false` | 0 |
| `unsure`, unreviewed, or replicate disagreement | 255 |
| everything else | 0 |

Painted in the order 0, then 1, then 255, so ignore always wins.

**Ring.** w = clip(0.15·R, 2, 8) px, R the polygon's equivalent radius in pixels; the ring is the
polygon dilated by w minus the polygon eroded by w (the core). On Test-Realistic the 0.30 outlines
match the reference polygons at a median IoU of 0.73–0.76 (`docs/experiment_ledger.md`, family J,
product-rule block); for concentric shapes that is a boundary offset of 13–15 % of R. A core under
10 px makes the polygon and its ring 255. The loader's ±2 px boundary ignore
(`loss.boundary_handling: ignore`) still applies on top.

A tile is staged as positive when it has at least 10 pixels of 1; a positive window short of that is
not staged and waits for more categorisation.

## 6. Categorisation queue order

Accepted positive windows are ranked by their seed's priority, and every `rts` polygon wholly inside
a positive window enters the categorisation queue at its window's rank. Seed priority:

    v(r, k) = (1 + fr(r)) / (1 + N(r) + k)

- N(r): positive tiles region r already has in the existing roots.
- k: how many of r's positive seeds are queued ahead of this one (within a region, lowest `max_prob`
  first — where the model is least sure of a true slump).
- fr(r): the census false rate in r (`false / (rts + false)`); the pooled rate when r has under 20
  decided polygons.

Seeds are queued by v descending. This fills regions towards equal positive counts: an unrepresented
region comes first, a region that already holds many positives comes last, and a hot-spot keeps
contributing once the small regions are exhausted. A region where the model is always wrong fills
to twice the count of one where it is always right. `v` is written to staged metadata as
`region_value`.

## 7. Cross check against known slumps

D1.0's 2024 labels are not a source. Its positive label polygons and ignore regions are the known
slumps (`known_slumps` in the config); they are a subset of ARTS v6, so ARTS itself adds nothing.
The overlap goes to `cross_check.csv`:

- census `rts` on a known slump: a confirmation, reported;
- census `false` on a known slump, or a negative window touching one: the window is not accepted and
  the row is listed for a look.

## 8. Categorisation and adjustment

- **Campaign.** The **positive re-visit app**: a second review campaign on the same VM (port 8080
  beside the census, the verdict app, on 80), items = the queued TP polygons, crops = the census crops
  already rendered. Vocabulary `asis,adjust,drop,unsure,false` (`REVIEW_VERDICTS`, see
  `post-inference/review_campaign.md` §10.3). The page shows it as two rows: the verdict (keys
  `1 2 3` = yes · no · unsure, starting at yes) and, for a yes, the label (keys `Q W E` = as-is ·
  adjust · drop).
  - *asis*: the red outline is an acceptable label.
  - *adjust*: an RTS whose outline is wrong enough to redraw (merges slumps, includes a lake or a long
    debris tongue, misses the floor).
  - *drop*: unusable.
  - *unsure* and *no* (`false`): the census `rts` was wrong. On submit these are written back to the
    census as overrides (review_campaign.md §10.3), so the polygon is labelled from its new census
    status (§5: 255 or 0); its categorisation verdict is then not used.
- **Outlines.** The page draws every candidate outline over the plain crop, coloured by its census
  verdict now, from `scripts/build_revisit_outlines.py`. Re-run it after each `--append` (§13).
- **Adjustment is optional and done in ArcGIS.** Staging writes `adjust_list.gpkg` (every *adjust*
  polygon not yet edited: `rts_id`, region, queue rank, window). Edits come back as `adjusted.gpkg`
  (`rts_id`, `value` ∈ {1, 255}, geometry) and are checked for valid geometry, values and containment
  in the window. An *adjust* polygon without an edit is 255.

## 9. Held-out regions

Val and test regions are major slump areas (2026-11-20: 929 census `rts` in val regions, 248 in test
regions), so they are mined too. A window goes to the **held-out root** (`<data id>_holdout/`) when
its footprint touches any val or test region polygon, or its region is a val or test region;
otherwise to the **delta root** (`<data id>_delta/`).

Both roots are **train-only**: `data.train_only_roots` resolves every tile of a listed root to train,
whatever its `RegionName`. So D1.0's `splits.yaml` never changes, and a region missing from it (the
Aleutian Islands, `none`) needs no entry.

- The **gated** model of a turn lists the delta root only; its numbers on held-out regions are the
  ones reported.
- The **serving** model lists both.
- Val and test evaluation read the primary root only, so D1.0's Val-Realistic and Test-Realistic
  tiles never enter either model.

## 10. A census that keeps going: append-only

- Done census batches never change, so snapshots only grow.
- A negative window holds no unreviewed polygon, so no later verdict can land inside it.
- In a positive tile an unreviewed polygon is 255, so a later verdict can only turn ignore into a label.
- A census override (§8) only turns `rts` into `unsure` or `false`. A negative window holds no `rts`,
  so it is never touched; a positive window's labels are recomputed at the next selection, and a
  window left with under 10 px of 1 is not staged.

So selection takes the previous plan as input: accepted windows stay fixed (`Tile_ID`s stable), new
seeds get new windows that avoid them, and every window's labels are recomputed from the current
verdicts. The categorisation manifest grows by `build_review_manifest.py --append`, leaving every
existing batch unchanged. Selection and categorisation re-run whenever census batches land.
**Staging is the only freeze**: each staging gets a data id in `versions.yaml`, and re-staging later is
a new id.

## 11. Normalization

One stats file for the whole model lineage: D1.0's `normalization_stats_ndvi.json`, for every model in
the loop and every year it infers. The stats are an input convention that training and inference must
share, not a description of a year.

- Inter-year shift is small and gated: `drift_check` stops each year until signed off; against the
  2025 quad baseline 2022's worst mean drift is 0.095σ against a 0.5σ threshold
  (`interannual_inference/README.md`).
- Training on several years is what absorbs the remaining difference; re-standardising each year would
  also remove part of any real change between years.
- Recomputing stats per data version would change every model's input and confound each turn's
  comparison.

Staging reports each mined year's per-channel mean and std against those stats, on the mined tiles. A
year whose `drift_check` trips is not mined until the cause is understood.

## 12. Pipeline and outputs

| Step | Script | Output |
| --- | --- | --- |
| select | `scripts/mine_select.py` | `plan/`: `tiles.gpkg`, `queue.parquet`, `cross_check.csv`, `report.json` |
| categorise | review app, `scripts/build_review_manifest.py --order-col rank --ascending --append` | verdict JSONLs |
| adjust | ArcGIS (optional) | `adjusted.gpkg` |
| stage | `scripts/mine_stage.py` | delta root + held-out root, `adjust_list.gpkg` |
| review positives | not written yet | contact-sheet pages of every staged positive |

Plans live under `gs://rts-arctic-usw1/inference/<Y>q3_south/mining/<data id>/`.

**Census parity, checked by `mine_select.py` before anything is selected.** The census it reads must
match the VM's own record: every coverage item of every batch with a verdict file has exactly one
coverage verdict, so the decided count equals `/api/progress` `items_done` for those batches.
`report.json` records the batch list, its hash and the verdict split. Checked against the live VM on
2026-11-20: 150 batches, 30,000 polygons — 12,524 `rts` · 11,302 `false` · 6,174 `unsure`.

**A staged root** holds `PLANET-RGB/` (uint8, read by `inference.tiles.read_tile` with the year's quad
index), `EXTRA/` (one band, NDVI, from `read_ndvi_tile` with the year's S2 index — a config asking for
another band fails loudly), `labels/` (positives only), `metadata.csv` (required columns plus `year`,
`track`, `seed_rts_ids`, `seed_max_prob`, `category`, `region_value`, `snapshot`) and `version.json`
(git sha, config and snapshot hashes, counts). It has no `splits.yaml`: it is train-only (§9).

**QC, failing loudly:** data.md §8; positives have ≥ 10 px of 1; negatives have no label file; no
`Tile_ID` collides across roots; no delta-root window touches a val or test region;
`scripts/check_data.py` over all roots.

**Visual review of positives — a gate before training.** Every staged positive tile, in both roots, is
rendered for a look by eye before any training config lists the roots: the RGB tile with its label
drawn over it (1 and 255 told apart), a few hundred thumbnails to a page, so one page is checked at a
glance. Negatives are not reviewed. No training config lists the delta or held-out root until the
positives have been reviewed.

A **rejected** tile is a whole tile judged unfit for training on the contact sheet (a wrong-looking
label, an unlabelled slump beside it, cloud or bad imagery) — not the per-polygon *drop* of §8. The
review runs before upload and before the data id goes into `versions.yaml`, so a rejected tile is
deleted from the local staged root and staging itself is not re-run. The record is kept in the plan
directory:

- `review_rejected.csv`: `Tile_ID`, root (`delta` or `holdout`), an optional one-line reason;
- the reviewed contact-sheet pages as they were, with the rejected tiles marked.

The rejected tile files are not kept: the plan's `tiles.gpkg` holds every window, so a tile can be
re-rendered from the same plan.

## 13. Runbook (one turn)

```bash
# select — re-run whenever census batches land; --previous keeps earlier windows (§10)
python scripts/mine_select.py --config configs/mining/D4.0.yaml --out /outputs/mining/D4.0/plan_<date> \
    [--previous /outputs/mining/D4.0/plan_<earlier date>]
gcloud storage rsync --billing-project abruptthawmapping /outputs/mining/D4.0/plan_<date> <config plan>

# categorise — build or grow the queue, then (first time) start the :8080 app
python scripts/build_review_manifest.py --attributes /outputs/mining/D4.0/plan_<date>/queue.parquet \
    --out manifest.parquet --order-col rank --ascending --n-replicates <5 % of new items> [--append]
gcloud storage cp --billing-project abruptthawmapping manifest.parquet <config categorise.manifest>
python scripts/build_revisit_outlines.py --config configs/mining/D4.0.yaml --out /outputs/mining/D4.0/outlines
gcloud storage rsync --billing-project abruptthawmapping /outputs/mining/D4.0/outlines \
    gs://rts-arctic-usw1/<config categorise.prefix>/outlines
MINING_PREFIX=inference/2025q3_south/mining/D4.0/categorise scripts/deploy_review_vm.sh
#   after a later --append: `docker restart rts-mining` on the VM (the app reads the manifest at start)

# stage — the freeze; --limit N for a pilot. Needs torch (inference.tiles): run in rts-train.
python scripts/mine_stage.py --config configs/mining/D4.0.yaml --plan /outputs/mining/D4.0/plan_<date> \
    --out /outputs/mining/D4.0/staged [--limit 100] [--workers 16]
#   give adjust_list.gpkg to ArcGIS

# review positives — render every staged positive as contact sheets and look at them (§12);
#   delete rejected tiles from the staged roots, keep review_rejected.csv + the pages in the plan dir.
#   Only then upload <data id>_delta/ and <data id>_holdout/, and run scripts/check_data.py with both
#   roots in data.additional_roots and data.train_only_roots
```
