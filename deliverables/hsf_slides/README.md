# Heising-Simons slide materials

Six slides on the pan-Arctic thaw-slump map for the Heising-Simons Foundation.
Each slide works alone, so any subset can go into another deck.

Only the scripts are in git. Fetched data, fonts and built outputs (`data/`, `fonts/`, `out/`) are ignored; the finished deck is kept outside the repository.

Built outputs are in `out/`. The deck is `out/hsf_slides_dark.pptx`; if that file is open in PowerPoint when the deck is rebuilt, the new build is written to `out/hsf_slides_dark_new.pptx`.

| Deck slide | Files in `out/` | What it shows | Motion |
|---|---|---|---|
| 1 | `slide2_zoom.png` `.mp4` `.gif` | Zoom from the whole Arctic to one slump on Banks Island, with the width of each view | zoom |
| 2 | `slide3_effort.png` `.mp4` `.gif` | Size of the effort: land imaged, squares searched, candidates checked by people | grids fill |
| 3 | `slide4_how.png` | How the map is made: satellites, model, review, open data, and the tool behind each step | still |
| 4 | `slide5_before_after.png` | Where slumps were known before (ARTS v6) and where this survey added them, in one unit: 50 km squares | still |
| 5 | `slide6_carbon.png` | Soil carbon (pale sand is little carbon, deep red is much) with the squares that hold confirmed slumps, the carbon figure, and why it matters | still |
| 6 | `slide7_next.png` `.mp4` `.gif` | The 2019-2025 record, 2026 onward (yearly, then more often), and what a yearly map gives | clip on entry, then two clicks |

File names keep their first numbering; the old slide 1 (a drawn cross-section) was dropped, and its three sourced facts moved to the carbon slide.

## How to use the files

- **The deck:** each slide has the dark stone ground, a title, a one-sentence takeaway, a picture and a source line. Copy any slide into another deck; keep its dark background, or the picture shows as a dark panel.
- **Editable text:** captions, numbers, labels and sentences are real text boxes laid over the picture, so they can be edited in PowerPoint. Only text that belongs to the drawing stays in the picture: place names on maps, the imagery credit, colour-bar ticks, the review buttons, and the year labels on the slump outlines.
- **Fonts:** the text boxes use Albert Sans and IBM Plex Mono (Regular, Medium, SemiBold). `build_pptx.py` has PowerPoint embed them in the deck, so the text looks right on a machine without them. The fonts must be installed on the building machine: `fetch_data.py` downloads them into `fonts/`; install the six static files for the current user. PowerPoint embeds the characters in use by default; to edit freely on a machine without the fonts, tick "Embed all characters" in PowerPoint's save options and save again, or install the fonts there.
- **The last slide builds up in steps.** Its clip (the 2019-2025 record) plays when the slide appears. The first click fades in 2026 onward; the second click fades in what a yearly map gives. The steps are ordinary PowerPoint animations and can be changed in the Animation Pane.
- **Light motion:** all three clips (zoom, effort, last slide) start when their slide appears. Key numbers rise in, captions fade in as the clip reaches their picture, and on the before/now slide the bars are real shapes that grow from the left. The times are set next to each text in the slide scripts (`at=` seconds after the slide appears). All of it is ordinary PowerPoint animation and can be changed or removed in the Animation Pane.
- **Each clip sits on top of its still,** and the still is the clip's last frame; if a program cannot play it, delete it and the full picture remains.
- **Files per slide in `out/`:** `<name>.png` (picture with its text, for use outside the deck), `<name>_art.png` (picture without text, used by the deck), `<name>.texts.json` (the texts and their positions), and for animated slides `<name>.mp4` and `.gif` (picture only, 1920 x 840, no sound). The last slide also has `_base`, `_future` and `_gives` layers.

## Rebuild

```
uv venv .venv --python 3.11
uv pip install --python .venv -r requirements.txt
.venv/Scripts/python fetch_data.py        # products, ARTS v6, fonts (about 1 GB with the items below)
.venv/Scripts/python stats.py             # every number -> out/stats.json
.venv/Scripts/python slide2_zoom.py       # ... and slide3_effort.py to slide7_next.py
.venv/Scripts/python build_pptx.py        # needs PowerPoint on this machine for the click steps
.venv/Scripts/python -m pytest test_slides.py
```

Two inputs are fetched by hand, once:
- **Soil carbon:** download the URL in `config.yaml` `carbon.url` to `data/ncscd/`, and unzip `NCSCDv2_Circumpolar_raster_005deg.zip` into `data/ncscd/r005/`.
- **Planet quads for the zoom site:** copy the quads around the site from `planet_quads_uri` into `data/planet/` (columns 338–340, rows 1624–1626 for Banks Island; quad 340-1624 does not exist and is not needed).

## Where things are decided

- **Numbers:** `stats.py` computes all of them from the delivered products. No slide script holds a number. To move to a newer review cut, change `review_cut` and `review_date` in `config.yaml`, then re-run from `fetch_data.py`.
- **Slide text:** `config.yaml` `slides`. A title may have 60 characters and a takeaway 140; `build_pptx.py` refuses longer text.
- **Outside facts:** `SOURCES.md` lists each one with its quote, citation and DOI.
- **Look:** `style.py`, on top of `visual_preference.py`: the dark theme, Albert Sans and IBM Plex Mono (fetched into `fonts/`), lichen as the one accent.

## Things to know before presenting

- **"Confirmed" means one reviewer looked at it and said yes.** Review is still running; `out/stats.json` has the current counts (`n_reviewed`, `n_confirmed`, `n_candidates`). Unreviewed candidates are never counted as slumps.
- **The carbon figure is carbon in disturbed ground, not carbon released.** It is slump area times the mapped soil carbon under each slump's centre, for the top 1 m and the top 3 m, using the conservative (0.65) outline. Slumps that fall where the soil-carbon map has no value are left out and counted (`n_no_data` in `out/stats.json`).
- **The reviewer count (3) is a stated constant** in `config.yaml`, not read from the verdict files, which list more typed names.
- **The before/after slide counts 50 km squares with a known slump.** Only slump records of ARTS v6 count as "before"; its negative entries were sampled as training data and say nothing about where earlier studies looked.
- **The survey stops at 76° north for now.** The earlier compilation has slumps north of that line.
- **Planet imagery** appears on the zoom and how-it-is-made slides with its credit line. Keep the credit when reusing them.
- **The growing slump on the last slide is an illustration,** made by scaling one real outline. It is labelled as such.
