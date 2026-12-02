"""Tests for the Heising-Simons slide materials.

They live here, not in the repo's ``tests/``, because they need this folder's own
environment (geopandas, cartopy, python-pptx). Run from this folder:
``.venv/Scripts/python -m pytest test_slides.py``.

Only the pure pieces are tested: number handling, the carbon sum, the text layer,
video writing and the finished deck's structure. Figures are checked by eye.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

SLIDES = Path(__file__).resolve().parent
sys.path.insert(0, str(SLIDES))


def _write_soc(tmp_path: Path) -> Path:
    """2x2 EPSG:4326 raster in kg C/m2: [[50, 20], [nodata, 10]], 1 degree cells from (100E, 70N)."""
    path = tmp_path / "soc.tif"
    arr = np.array([[50.0, 20.0], [-9999.0, 10.0]], dtype="float32")
    with rasterio.open(path, "w", driver="GTiff", width=2, height=2, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(100.0, 70.0, 1.0, 1.0),
                       nodata=-9999.0) as dst:
        dst.write(arr, 1)
    return path


def test_coverage_counts_compare_like_with_like():
    """Before and now are counted over the same set of squares; a slump square outside the land grid still counts."""
    from stats import coverage_counts
    c = coverage_counts(domain={"a", "b", "c", "d"}, before_slump={"a", "x"}, now_slump={"a", "c", "y"})
    assert c == {"n_squares": 5, "n_before_slump": 1, "n_now_slump": 3, "n_new_slump": 2}


def test_carbon_skips_nodata_and_counts_it(tmp_path):
    from stats import carbon_in_footprint
    tif = _write_soc(tmp_path)
    r = carbon_in_footprint(lon=np.array([100.5, 101.5, 100.5, 170.0]),
                            lat=np.array([69.5, 69.5, 68.5, -80.0]),
                            area_m2=np.array([1000.0, 2000.0, 5000.0, 5000.0]),
                            soc_tif=tif, to_kg_per_m2=1.0)
    assert r["tonnes_c"] == pytest.approx((50 * 1000 + 20 * 2000) / 1000)
    assert r["n_used"] == 2 and r["n_no_data"] == 2


def test_carbon_applies_unit_factor(tmp_path):
    from stats import carbon_in_footprint
    tif = _write_soc(tmp_path)  # read the same values as hg C/m2 -> factor 0.1
    r = carbon_in_footprint(lon=np.array([100.5]), lat=np.array([69.5]),
                            area_m2=np.array([1000.0]), soc_tif=tif, to_kg_per_m2=0.1)
    assert r["tonnes_c"] == pytest.approx(5.0)


def test_no_slide_script_holds_a_headline_number():
    for p in SLIDES.glob("slide*.py"):
        assert not re.search(r"60[,_]?167|41[,_]?567[,_]?572|12[,_]?700|34[,_]?400", p.read_text(encoding="utf-8")), p.name


@pytest.mark.parametrize("n,expected", [(41567572, "41.6 million"), (12700, "12,700"),
                                        (20672416, "20.7 million"), (999999, "999,999"),
                                        (1_200_000_000, "1.2 billion")])
def test_fmt_big(n, expected):
    from style import fmt_big
    assert fmt_big(n) == expected


def test_save_video_writes_mp4_and_gif(tmp_path):
    import imageio.v3 as iio
    from style import save_video
    frames = [np.full((1080, 1920, 3), i * 20, dtype=np.uint8) for i in range(10)]
    mp4, gif = save_video(frames, "probe", out_dir=tmp_path)
    meta = iio.immeta(mp4)
    assert tuple(meta["size"]) == (1920, 1080) and meta["fps"] == pytest.approx(30)
    g = iio.imread(gif)
    assert g.shape[1:3] == (360, 640)


def test_deck_structure():
    decks = sorted((SLIDES / "out").glob("hsf_slides_dark*.pptx"), key=lambda p: p.stat().st_mtime)
    if not decks:
        pytest.skip("deck not built")
    deck = decks[-1]                            # the newest build; a locked deck is rebuilt beside itself
    from pptx import Presentation
    from pptx.util import Inches
    prs = Presentation(str(deck))
    assert len(prs.slides) == 6
    assert (prs.slide_width, prs.slide_height) == (12192000, 6858000)          # 16:9
    animated = {1, 2, 6}
    for i, slide in enumerate(prs.slides, start=1):
        texts = {s.name: s.text_frame.text for s in slide.shapes if s.has_text_frame}
        assert 0 < len(texts["title"]) <= 60, (i, texts["title"])
        assert 0 < len(texts["takeaway"]) <= 140, (i, texts["takeaway"])
        assert len(texts["source"]) > 0
        assert sum(name.startswith("txt_") for name in texts) >= 8, i      # the picture's words are editable text
        for s in slide.shapes:
            if s.has_text_frame:
                for para in s.text_frame.paragraphs:
                    for run in para.runs:
                        assert run.font.name.startswith(("Albert Sans", "IBM Plex Mono")), run.font.name
        names = [s.name for s in slide.shapes]
        assert names.count("art") == 1, i
        assert names.count("movie") == (1 if i in animated else 0), i
    last = [s.name for s in prs.slides[5].shapes]
    assert "layer_future" in last and "layer_gives" in last               # the last slide builds up in click steps
    assert any(n.startswith("txt_future_") for n in last) and any(n.startswith("txt_gives_") for n in last)


def test_stats_carbon_uses_conservative_outline_and_arts_split():
    """Review fix: the headline carbon uses the 0.65 outline; the 0.30 outline is kept as the wider case."""
    import json
    path = SLIDES / "out" / "stats.json"
    if not path.exists():
        pytest.skip("stats not built")
    s = json.loads(path.read_text())
    core, wide = s["carbon"]["confirmed"]["core"], s["carbon"]["confirmed"]["envelope"]
    assert core["0_1m"]["tonnes_c"] < wide["0_1m"]["tonnes_c"]
    assert core["0_1m"]["tonnes_c"] < core["0_3m"]["tonnes_c"]
    assert core["0_1m"]["area_km2_used"] < wide["0_1m"]["area_km2_used"]
    assert s["arts_n_sites_south"] + s["arts_n_sites_north"] == s["arts_n_sites"]
    assert s["ground_detail_m"] == 3
    assert s["n_reviewers"] == 3
    cov = s["coverage"]
    assert cov["n_now_slump"] < cov["n_squares"] and cov["n_now_slump"] == cov["n_before_slump"] + cov["n_new_slump"]


def test_textset_keeps_text_apart_and_draws_it():
    """Slide text is collected apart from the picture, can be drawn onto it, and maps to a slide text box."""
    from PIL import Image
    import style as st
    ts = st.TextSet()
    ts.add(1.0, 2.0, "Hello\nworld", size=20, weight="SemiBold")
    ts.add(8.0, 1.0, "42 km", size=30, mono=True, align="center", group="later")
    assert [i["text"] for i in ts.items] == ["Hello\nworld", "42 km"] and ts.items[1]["group"] == "later"
    img = ts.render(Image.new("RGB", (1600, 700), st.GROUND))          # 100 px per inch
    px = np.asarray(img)
    assert (px[200:260, 100:300] != px[0, 0]).any()                    # text where it was placed
    assert (px[400:700, 900:1600] == px[0, 0]).all()                   # nothing elsewhere
    box = st.slide_box(ts.items[1], left=0.2, top=1.4, k=0.5)          # picture at (0.2, 1.4) in, half scale
    assert box["size"] == 15 and box["align"] == "center"
    assert box["left"] + box["width"] / 2 == pytest.approx(0.2 + 8.0 * 0.5) and box["top"] == pytest.approx(1.9)


def test_textset_carries_timed_effects_and_bars():
    """A text or bar can name when it enters and how; bars are drawn on the full picture."""
    from PIL import Image
    import style as st
    ts = st.TextSet()
    ts.add(1.0, 1.0, "590", size=26, mono=True, at=0.9, effect="rise")
    ts.add_bar(2.0, 3.0, 4.0, 0.5, "#a3b86c", at=0.3)
    assert ts.items[0]["at"] == 0.9 and ts.items[0]["effect"] == "rise"
    assert ts.items[1]["kind"] == "bar" and ts.items[1]["effect"] == "wipe" and ts.items[1]["at"] == 0.3
    px = np.asarray(ts.render(Image.new("RGB", (1600, 700), st.GROUND)))
    assert tuple(px[325, 400]) == (0xa3, 0xb8, 0x6c)                   # inside the bar, at 100 px per inch
    with pytest.raises(ValueError):
        ts.add(0, 0, "x", size=10, at=1.0, effect="spin")


def test_deck_has_light_motion():
    """Key numbers and the before/now bars enter with PowerPoint's own effects; the bars are real shapes."""
    decks = sorted((SLIDES / "out").glob("hsf_slides_dark*.pptx"), key=lambda p: p.stat().st_mtime)
    if not decks:
        pytest.skip("deck not built")
    from pptx import Presentation
    prs = Presentation(str(decks[-1]))
    ns = {"p": "http://schemas.openxmlformats.org/presentationml/2006/main"}
    for i in (1, 2, 4, 5, 6):
        effects = prs.slides[i - 1]._element.findall(".//p:timing//p:animEffect", ns)
        assert len(effects) >= 2, (i, len(effects))
    bars = [s.name for s in prs.slides[3].shapes if s.name.startswith("bar_")]
    assert len(bars) == 3                                              # before, and the two parts of now
