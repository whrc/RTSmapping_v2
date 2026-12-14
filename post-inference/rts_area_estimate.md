# How much ground do RTS cover? Three area estimates

Written 2026-12-14 for a proposal that scales carbon and CH₄ by RTS area. It gives one range,
from the most conservative estimate to the most inclusive, and lists every assumption under it so
the reader can choose a value within it, or rebuild it. Script: `scripts/estimate_rts_area.py`.
Product facts it cites (tiers, outlines, the census) live in `south_products.md` and
`review_campaign.md`.

## The answer

| Estimate | Area | What it counts |
|---|---|---|
| **Conservative** | **354 km²** | Only slumps a person has confirmed: our confirmed slumps at their tight outline, plus ARTS slumps on ground our confirmed outlines do not cover. No allowance for slumps nobody has found. |
| **Central** | **594 km²** | Our best estimate of the RTS area that exists in our domain, including the slumps the map missed, plus ARTS slumps outside our domain. Doubtful calls count as not slumps. |
| **Inclusive** | **793 km²** | The same as central, but doubtful calls count at the rate reviewers confirm firm calls of the same model confidence, and the map is assumed to miss more. |

A separate model-only figure, 1,037 km² for our domain alone, sits above the inclusive estimate
(see *Cross-check*).

All areas are planimetric (map) areas of the whole slump footprint, in an equal-area projection.

## Where each number comes from

Three sources go in.

- **Our 2025 map.** The South 2025 Q3 candidate inventory: 60,167 polygons, 688 km², covering
  20.7 million km² of the permafrost zone up to about 76°N. Each polygon has two outlines: a
  wide one, where the model's probability is at least 0.30, and a tight core, where it is at
  least 0.65.
- **The review census.** Five reviewers, three of whom did nearly all of it, have judged 34,400 of the 60,167 polygons on the
  2025 Planet imagery: 12,673 slump (`rts`), 14,977 not a slump (`false`), 6,750 `unsure`. The
  review went from the most confident polygon down, so every high-confidence polygon has a
  verdict. The 25,767 polygons not reviewed are the least confident ones and cover only 26 km².
- **ARTS v6.0.0.** 40,102 slump records from many labs, mapped on imagery from 1984 to 2022.
  6,410 are points and 2,494 are bounding boxes; 31,198 are true outlines. Records of the same
  slump overlap, so I merge overlapping shapes and count each footprint once. That reduces the
  true outlines from 406 km² to 240 km²: 187 km² inside our domain and 54 km² outside it.

The three estimates are built from these parts (km²):

| Part | Conservative | Central | Inclusive |
|---|---|---|---|
| Confirmed slumps | 181 (tight outline) | 313 (wide outline) | 313 (wide outline) |
| `unsure` polygons (122 km² wide) | 0 | 0 | 58, weighted by precision |
| Unreviewed polygons (26 km² wide) | 0 | 0.6, weighted by precision | 0.6, weighted by precision |
| Correction for missed slumps | none | ÷ 0.581 | ÷ 0.512 |
| **Our map, after correction** | **181** | **540** | **727** |
| ARTS outlines inside our domain, off our confirmed slumps | 120 | — | — |
| ARTS outlines outside our domain, off our polygons | 54 | 54 | 54 |
| ARTS bounding boxes outside our domain, off ARTS outlines and our polygons | — | — | 12 |
| **Total** | **354** | **594** | **793** |

The same totals, grouped by how the area is known (km²):

| How it is known | Conservative | Central | Inclusive |
|---|---|---|---|
| Seen and confirmed by a person (our census + ARTS) | 354 | 367 | 379 |
| Seen, but the reviewer was unsure | 0 | 0 | 58 |
| Statistical estimate (unreviewed polygons + missed slumps) | 0 | 227 | 355 |

**Precision weighting.** An unreviewed polygon, and in the inclusive estimate an `unsure` one,
counts by the share of area that the reviewers called `rts` among the decided polygons of the same
model confidence. That share is 0.89 at confidence ≥ 0.9, 0.30–0.36 at 0.65–0.9, about 0.10 at
0.5–0.65 and 0.02–0.05 below 0.5.

**Doubtful calls.** Heidi, who made about 30% of the census verdicts, reports that the `unsure`
polygons are almost all not slumps. So the central estimate counts them as zero. The inclusive
estimate keeps them at the firm-call rate above, which on her account is an upper bound.

**Missed slumps.** The review only judges what the model found; it cannot see what the model
missed. The correction divides by the map's recall on the held-out test region: the full
candidate inventory found 58.1% of the real slumps there (95% interval 51.2–65.4%; 215 slumps,
`docs/experiment_ledger.md`, *Shipped product rule on Test-Realistic*). Central uses 0.581,
inclusive the lower end, 0.512.

**Why ARTS enters differently.** In the conservative estimate, ARTS adds slumps a person mapped
that our review has not confirmed, inside and outside our domain. In the other two, the recall
correction already stands for the slumps our map missed inside the domain. Adding ARTS there as
well would count the same misses twice, so only ARTS outside our domain is added.

## No ground is counted twice

Every overlap between sources is removed before anything is added; `estimate_rts_area.py`
does it geometrically, and the tests build a case with every overlap below.

| Possible double count | How it is removed | Size on this run |
|---|---|---|
| ARTS records of the same slump (several labs, several years) | Overlapping records merge into one footprint | 406 → 240 km² of outlines |
| Our polygons overlapping each other | None needed: the map is cut from one raster and joined across tiles, so polygons cannot overlap | 0 m², measured |
| ARTS on our confirmed slumps (conservative) | ARTS adds only ground outside our confirmed wide outlines; the wider outline removes more than the tight one we count | 67 km² removed |
| ARTS on our slumps inside our domain (central, inclusive) | ARTS inside our domain is not added; the missed-slump correction stands for it | all 187 km² left out |
| ARTS on our polygons beyond the domain edge (central, inclusive) | ARTS adds only ground outside every polygon of ours the estimate counts | 0.08 km² removed |
| ARTS boxes on ARTS outlines or on our polygons (inclusive) | Boxes add only ground outside both | 5.4 km² removed |

One kind of duplicate cannot be removed by overlap: the same slump in ARTS and in our map, with
outlines that do not touch because the images are offset or the slump moved. In the conservative
estimate, 2.7 km² of ARTS lies within 30 m of a confirmed slump without touching it, and 6.9 km²
within 100 m. Part of that is separate neighbouring slumps, since slumps cluster. So at most
about 1–2% of the conservative estimate could be counted twice this way.

## Limitations

In order of how much each could move the answer.

1. **The recall correction rests on one test region.** 0.581 is measured on 215 slumps in one
   region, and it counts objects, not area. An independent check against ARTS points lower. Of
   the ARTS slumps inside our domain and outside our training areas, mapped on imagery from 2020
   or later (4,299 slumps, 82 km²), our candidate polygons cover 50% of the area; for slumps mapped
   on 2016–2019 imagery the figure is 35%, and before 2016, 15%. Some of the older slumps will
   have stabilised by 2025 and should not be found, so this check is a floor on recall, not a
   measurement. If the true recall is 0.45, the inclusive estimate becomes about **890 km²**.
2. **The recall correction assumes missed slumps are as large as found ones.** If the map mostly
   misses small slumps, dividing area by an object recall overstates the missing area. In the ARTS
   check the area share and the object share are close (39% and 37% outside training areas), which
   suggests size bias is modest.
3. **The outline changes the confirmed area by 1.7×.** The same 12,673 confirmed slumps cover
   181 km² at the tight outline and 313 km² at the wide one. On the test region, the wide outline
   matched human outlines better (median overlap, IoU, 0.76 against 0.62 for the tight one), so
   the tight outline probably undercounts slump size. Confirmed slumps where the model never
   reached 0.65 have no tight outline at all and add zero to the conservative estimate.
4. **The `unsure` calls are not resolved.** 6,750 polygons, 122 km². Counting them as not slumps
   rests on a reviewer's report, not on a measurement; if they were confirmed at the firm-call rate,
   the central estimate would rise by about 100 km² (58 km², divided by the recall). An adjudication
   pass with a second imagery source is planned but not done.
5. **Reviewers agree only moderately.** On 63 polygons judged by two different reviewers, Cohen's
   κ is 0.53 (71% raw agreement). Most disagreements are between `unsure` and a firm verdict; direct
   `rts`/`false` flips are rare (10 of 222 against the 2026-07 QC pass).
6. **North of about 76°N, only ARTS counts.** Our map stops where the Planet basemaps stop.
   Outside it, the estimates contain only what ARTS mapped, with no correction for slumps nobody
   mapped, so the high Arctic is undercounted in all three numbers.
7. **ARTS mixes dates.** Its records span 1984–2022. Merging overlaps gives the largest extent any
   lab ever mapped, not the extent in one year; slumps that grew are counted at their combined
   outline, and stabilised slumps are kept. The 6,410 point records have no area and are left out,
   which undercounts; bounding boxes overstate area and enter only the inclusive estimate.
8. **Our map is one season.** It shows summer 2025. RTS area changes from year to year; the
   2019–2024 runs now in progress will show by how much.
9. **Very small slumps are invisible.** At 4.8 m pixels the model cannot find slumps much smaller
   than about 100 m². Their area is small, but their number may not be.
10. **Footprint area is not active area.** These are areas of the whole disturbed footprint,
    including parts that may have stabilised inside it. What fraction of that footprint is actively
    releasing carbon or CH₄ is a question for the carbon calculation, not for this one.

## Cross-check: the model's own estimate

Summing the model's calibrated probability over every pixel of our domain gives an expected RTS
area of **1,037 km²** (`deliverables/hsf_slides/data/south_rts_summary.md`). It needs no outline, no
threshold and no review, and it includes weak signal that never became a polygon. It was calibrated
on validation tiles where about one tile in twenty contains a slump; across our domain the share is
far lower, so small probabilities spread over a vast empty area add up. No reviewer has checked it. I read it as an upper reference, not as a fourth estimate. Our central estimate for the
same domain is 540 km².

## Reproduce

```
python scripts/merge_review_verdicts.py --verdicts gs://rts-arctic-usw1/inference/2025q3_south/review/verdicts \
    --manifest manifest.parquet --candidates south_rts_candidates.gpkg --out-dir verified
python scripts/estimate_rts_area.py --verified verified/south_rts_verified.gpkg \
    --arts ARTS_main_dataset_v.6.0.0.geojson --domain domain/circumpolar_south_domain.geojson \
    --out rts_area_estimate.json
```

Inputs used on 2026-12-14: the census at 34,400 reviewed polygons (172 batches); ARTS v6.0.0 from
github.com/whrc/ARTS; the South domain, whose area matches the 20,672,416 km² imaged. The run takes
about a minute on a laptop.
