# RTSmappingDL

## Project Overview

Semantic segmentation of Retrogressive Thaw Slumps (RTS) in Arctic satellite imagery for pan-arctic mapping (60–74°N). Trains on 2024 PlanetScope basemap imagery. The 2025 map is delivered; the deployed model is now being run over **2019–2024** as well, to turn that single epoch into an interannual series — see `interannual_inference/`. Each year is also a turn of a feedback loop: its review census is mined into training data (`data/mining.md`), so a later year may be inferred by a better model; `versions.yaml` records which model ran each epoch.

This is a **solo research project**. Prioritise simplicity, maintainability, and reproducibility. Do not over-engineer with unnecessary abstractions, factory patterns, or deep class hierarchies. Flat is better than nested. A solo researcher needs to read and debug this code quickly.

## Project Structure
```
RTSmappingDL/
├── CLAUDE.md                  ← you are here
├── data/
│   ├── data.md                ← data pipeline spec
│   └── data_format.md         ← format standards for all data
├── training/
│   └── training.md            ← training loop, model, experiments
├── inference/
│   └── inference.md           ← inference pipeline and deployment
├── post-inference/
│   └── post-inference.md      ← post-processing, evaluation (spec TBD)
├── planetscope-download/      ← Planet basemap acquisition (Heidi runs these; see its README)
├── interannual_inference/     ← multi-year run coordinator: year × stage state, driver, alerts
├── computing/
│   ├── docker_training.md     ← Docker environment
│   └── vm_instruction.md      ← GCP VM setup
├── models/                    ← model definitions
├── losses/                    ← loss functions
├── utils/                     ← shared utilities
├── tests/                     ← unit and integration tests
├── configs/                   ← experiment YAML configs (one per experiment)
├── scripts/                   ← entry-point scripts
│   ├── train.py               ← single training entry point (config-driven)
│   ├── inference.py           ← inference entry point
│   ├── check_data.py          ← standalone data validation script
│   └── create_splits.py       ← generate splits.yaml from metadata + regions
└── docs/                      ← living documentation of results and decisions
```
Not every directory is listed — `domain/`, `review/`, `deliverables/`, `plots/` and
`outputs/` also exist; see [README.md](README.md) for the full document map.

## How to Work in This Repo

### Rule 1: Spec First, Code Second

Every component has a detailed markdown spec. **Always read the relevant spec before implementing anything.** The spec is the source of truth.

| Task | Read first |
|------|-----------|
| Data loading, labels, splits, normalization | `data/data.md` and `data/data_format.md` |
| Model, loss, training loop, experiments | `training/training.md` |
| Tiling, inference pipeline, merging | `inference/inference.md` |
| Vectorization, QC, evaluation | `post-inference/post-inference.md` |
| Docker setup | `computing/docker_training.md` |
| VM provisioning | `computing/vm_instruction.md` |
| Multi-year run: stages, gates, state, alerts | `interannual_inference/README.md` |
| Mining review verdicts into training data | `data/mining.md` |
| Planet basemap acquisition (Heidi's side) | `planetscope-download/README.md` |
| Progress Log | `current_working_status.md` |

If a spec is unclear or incomplete, **ask — do not assume**.

### Rule 2: One Component at a Time

Build in this order: **data → training → inference → post-inference**. Do not implement ahead of the current component unless explicitly asked. Each component should be code-complete and tested before moving on. However, when building early component, their impact on the late components should also be considered.

### Rule 3: Shared Preprocessing

Data normalization and transforms **must** be implemented as shared modules in `data/` that both training and inference import from. Never duplicate preprocessing logic. Training–inference consistency is critical (see `training/training.md` §4).

### Rule 4: Test Before Moving On

Write tests in `tests/` for each module. Tests should be runnable without GPU where possible. For the data pipeline, create a standalone `scripts/check_data.py` that iterates through the DataLoader to verify augmentations, normalization, and tensor collation work end-to-end (see `training/training.md` §10.1).

See `tests/tests.md` for the test-suite living doc — per-test inventory, strictness ratings, known coverage gaps, and conventions. **When you add, remove, or meaningfully change a test, update `tests/tests.md` in the same change.**

### Rule 5: Single Source of Truth

This repo follows SSoT standard, if one variable is mentioned multiple places, reference to the place where the SSoT exist.

Versions follow this rule too: `versions.yaml` is the SSoT for what every data (`D1.0`) and model (`M1.0`) version and inference epoch means, and holds the numbering scheme. A data id is a list of **subsets** (frozen staged folders, registered there by name; a data id is never written into a path or metadata). Add a new version or subset there **first**, cite it by id (never the old `vX.Y`-style names), and run `python scripts/check_versions.py`.

### Rule 6: One Standard for Every Region

Hard regions (many false positives, few real RTS) and easy regions get the same treatment: one model, one threshold and one rule judge every polygon. No step sorts regions into hard and easy and handles them differently, whether by switching a region off, by a threshold per region, or by a filter that takes the region's name as an input. Selective deletion biases the map, and it loses the real RTS found where none was expected, which is an important finding. Location itself may be an input (coordinates, location embeddings). A method that uses it shows, in one table over all regions, that the hard regions keep their real RTS as well as under a method that cannot know the place; `docs/embedding_postfilter.md` §5 is the worked test.

## Technical Constraints

- **CRS**: EPSG:3857 everywhere. No exceptions.
- **Tile size**: 512×512 pixels.
- **Label values**: 0 = background, 1 = RTS, 255 = ignore.
- **Normalization**: Per-dataset statistics (not per-image). Saved as `normalization_stats.json` alongside model checkpoints.
- **Data formats**: Raw values stored on disk. Normalization applied at load time only.
- **Reproducibility**: Seed 42, deterministic CUDNN, pinned library versions.
- **Stop schedule**: new training configs use `base: base_v2_fast.yaml` (start_epoch 45 / patience 5 / max_epochs 120). Never template from `phase0c_seed42.yaml` — FROZEN at start_epoch 101.

## Technical Stack

- **Framework**: PyTorch 2.x
- **Geospatial**: rasterio, geopandas
- **Augmentation**: albumentations
- **Experiment tracking**: MLflow
- **Environment**: Docker (see `computing/docker_training.md`)
- **Compute**: GCP VMs only. Dev/test on L4 VM via VSCode Remote-SSH; production training on A100/H100 VM. No Colab. See `computing/vm_instruction.md`.
- **MLflow**: GCS-backed; tracking URI is configured in `configs/baseline.yaml:mlflow.tracking_uri` (single source).
- **Data storage**: training data lives in GCS bucket `gs://abrupt_thaw/` (in the non-PDG project `abruptthawmapping`, proj# 801926669176 — note `abruptthawmapping` is a *project*, not a bucket). Mounted via gcsfuse in Docker. All paths configured in YAML — no hardcoded GCS paths. Projects, buckets, VMs, and the compute budget are documented in `computing/infrastructure.md` (infra SSoT).

## Code Style

- Type hints on all function signatures.
- Docstrings on all public functions (Google style).
- Config via YAML files in `configs/`, not hardcoded values.
- Log with Python `logging` module, not print statements.
- No wildcard imports.
- Install packages via requirements.txt, not ad-hoc pip install

## Documentation

Process and results go in `docs/` as living markdowns. Each major experiment has a single md document (major model version). For each sub-experiment (minor model version) iteration records: design decision, implementation details, results, and analysis on the same md document.

### The three living docs — one SSoT, fixed ownership

Each fact has exactly one home. Do **not** duplicate run scores, the recipe, or verdicts across docs.

| Doc | Owns | Format |
|-----|------|--------|
| `docs/experiment_ledger.md` | **experiments SSoT** — run registry, locked recipe, build-up, per-family findings, dropped ideas, gate | hand/agent-edited markdown; the `score` column is machine-harvested |
| `current_working_status.md` | **project diary** — rolling progress (1 just-completed step · *Now* · all future plans); decisions inline | agent-edited markdown, *Now* overwritten each update |
| `docs/report.html` | **analytical + visual view** — stats, findings, build-up chart, curves, map overlays | **generated** from the ledger; never hand-edited |

Per-run truth flows: `train.py` → `run_summary.json` (per run dir) → harvested into the ledger's score
column. The report renders the ledger + reads MLflow metric files; it states no fact the ledger doesn't.

### Update ritual — when a run finishes / a decision lands
1. `python scripts/sync_experiments.py` — harvest scores into the ledger; review the drift/gap report.
2. Edit `docs/experiment_ledger.md` — add/flip the run's row; update Findings/Recipe/Build-up/Dropped if a verdict changed.
3. `python scripts/build_report.py` — regenerate `docs/report.html`.
4. Project-level only: edit `current_working_status.md` — overwrite the *Now* section, roll the *Just-completed* step.

(`scripts/sync_experiments.py --backfill` is a one-time bootstrap for legacy run dirs lacking a `run_summary.json`.)

## andrej-karpathy rules

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.