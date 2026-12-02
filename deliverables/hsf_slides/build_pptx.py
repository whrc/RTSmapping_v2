"""Assemble ``out/hsf_slides_dark.pptx``: six 16:9 slides, each standing alone.

Every slide has the dark stone ground, a title, a one-sentence takeaway, a
picture without text, the texts of that picture as real text boxes (so they can
be edited in PowerPoint), and a source line. Animated slides carry the video on
top of the still, so a slide whose video is dropped still shows the full picture.

A slide can also be built up in steps (``layers`` in ``config.yaml``): its clip
plays on entry and each click fades in the next layer with its texts. Those
steps are added through PowerPoint itself, which also embeds the fonts on save.
Both need PowerPoint and the fonts on the building machine; without them the
deck is still written, with everything shown and the fonts named, not embedded.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_AUTO_SIZE, PP_ALIGN
from pptx.util import Inches, Pt

import style as st
from fetch_data import HERE, load_config
from slide6_carbon import _two_sig

log = logging.getLogger("build_pptx")
# The visual system's faces by weight, as PowerPoint lists the installed static fonts. They are embedded on save.
FACE = {(False, "Regular"): "Albert Sans", (False, "Medium"): "Albert Sans Medium", (False, "SemiBold"): "Albert Sans SemiBold",
        (True, "Regular"): "IBM Plex Mono", (True, "Medium"): "IBM Plex Mono Medium", (True, "SemiBold"): "IBM Plex Mono SemiBold"}
MARGIN, PIC_W, PIC_TOP = 0.45, 12.9, 1.42
PIC_LEFT = (13.333 - PIC_W) / 2
K = PIC_W / st.FIG_IN[0]                      # picture inches -> slide inches
PIC_H = PIC_W * st.FIG_IN[1] / st.FIG_IN[0]
ALIGN = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}
# PowerPoint effect ids: msoAnimEffectFade, msoAnimEffectAscend (fade while rising), msoAnimEffectWipe, msoAnimEffectMediaPlay
EFFECT = {"fade": 10, "rise": 39, "wipe": 22}
FADE, MEDIA_PLAY, FROM_LEFT = 10, 83, 4       # FROM_LEFT = msoAnimDirectionLeft
ON_CLICK, WITH_PREVIOUS = 1, 2


def _rgb(colour: str) -> RGBColor:
    return RGBColor.from_string(colour.lstrip("#").upper())


def _text(slide, name: str, text: str, left: float, top: float, width: float, height: float, size: float, color: str,
          weight: str = "Regular", mono: bool = False, align: str = "left", spacing: float | None = None, track: float = 0.0) -> None:
    """Add one editable text box; a line break in ``text`` starts a new paragraph."""
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    box.name = name
    frame = box.text_frame
    frame.word_wrap = name in ("title", "takeaway", "source")
    frame.auto_size = MSO_AUTO_SIZE.NONE
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    for n, line in enumerate(text.split("\n")):
        para = frame.paragraphs[0] if n == 0 else frame.add_paragraph()
        para.alignment = ALIGN[align]
        if spacing:
            para.line_spacing = Pt(spacing * size)
        run = para.add_run()
        run.text = line
        run.font.name, run.font.size, run.font.bold = FACE[(mono, weight)], Pt(size), False
        run.font.color.rgb = _rgb(color)
        if track:
            run.font._element.set("spc", str(round(track * size * 100)))   # letter-spacing, hundredths of a point


def finish_in_powerpoint(deck: Path, steps: list[dict]) -> bool:
    """Add entry play and click-to-reveal steps with PowerPoint itself, and save with the fonts embedded.

    Args:
        deck: The saved deck.
        steps: One entry per slide with motion: ``slide`` (1-based), ``play`` (movie shapes that start on entry),
            ``timed`` (``(seconds, shape name, effect)``: shapes that enter by themselves) and ``clicks``
            (a list of shape-name lists; each list fades in on one click).

    Returns:
        True when PowerPoint did it; False when PowerPoint or its Python bridge is missing.
    """
    try:
        import win32com.client
        app = win32com.client.Dispatch("PowerPoint.Application")
    except Exception as err:                                   # no PowerPoint here: the deck stays as written
        log.warning("click steps and embedded fonts not added (%s)", err)
        return False
    embedded = deck.with_name(deck.stem + "_embedding.pptx")
    pres = app.Presentations.Open(str(deck), False, False, False)
    try:
        for step in steps:
            slide = pres.Slides(step["slide"])
            shapes = {slide.Shapes(i + 1).Name: slide.Shapes(i + 1) for i in range(slide.Shapes.Count)}
            seq = slide.TimeLine.MainSequence
            for name in step["play"]:
                seq.AddEffect(shapes[name], MEDIA_PLAY, 0, WITH_PREVIOUS)
            for at, name, effect in sorted(step["timed"]):
                fx = seq.AddEffect(shapes[name], EFFECT[effect], 0, WITH_PREVIOUS)
                fx.Timing.TriggerDelayTime = at
                fx.Timing.Duration = 0.7 if effect == "wipe" else 0.5
                if effect == "wipe":
                    fx.EffectParameters.Direction = FROM_LEFT
            for names in step["clicks"]:
                for n, name in enumerate(names):
                    seq.AddEffect(shapes[name], FADE, 0, ON_CLICK if n == 0 else WITH_PREVIOUS)
        pres.SaveAs(str(embedded), 24, -1)                     # 24 = .pptx; -1 = embed the TrueType fonts
    finally:
        pres.Close()
        if app.Presentations.Count == 0:
            app.Quit()
    embedded.replace(deck)                                     # PowerPoint embeds only when saving under a new name
    return True


def main() -> int:
    """Write the deck; return 0 on success."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg, s = load_config(), st.load_stats()
    out = HERE / cfg["out_dir"]
    k = s["carbon"]["confirmed"]["core"]
    cov = s["coverage"]
    fill = {"squares": st.fmt_big(s["n_image_squares"]), "confirmed": f"{s['n_confirmed']:,}",
            "lo": _two_sig(k["0_1m"]["tonnes_c"]), "hi": _two_sig(k["0_3m"]["tonnes_c"]),
            "review_date": cfg["review_date"], "timeline_date": cfg["timeline"]["as_of"],
            "sq_before": f"{cov['n_before_slump']:,}", "sq_new": f"{cov['n_new_slump']:,}",
            "sq_growth": f"{cov['n_new_slump'] / cov['n_before_slump']:.0%}"}
    prs = Presentation()
    prs.slide_width, prs.slide_height = 12192000, 6858000   # 16:9, the size PowerPoint itself writes
    steps = []
    for number, spec in enumerate(cfg["slides"], start=1):
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        ground = slide.background.fill
        ground.solid()
        ground.fore_color.rgb = _rgb(st.GROUND)
        title, takeaway = spec["title"].format(**fill), spec["takeaway"].format(**fill)
        if len(title) > 60 or len(takeaway) > 140:
            raise ValueError(f"{spec['file']}: title {len(title)}/60, takeaway {len(takeaway)}/140 characters")
        wide = 13.333 - 2 * MARGIN
        _text(slide, "title", title, MARGIN, 0.28, wide, 0.5, 26, st.INK, weight="SemiBold")
        _text(slide, "takeaway", takeaway, MARGIN, 0.86, wide, 0.45, 14, st.MUTED)
        box = (Inches(PIC_LEFT), Inches(PIC_TOP), Inches(PIC_W), Inches(PIC_H))
        art = out / f"{spec.get('art', spec['file'] + '_art')}.png"
        slide.shapes.add_picture(str(art), *box).name = "art"
        mp4 = out / f"{spec['file']}.mp4"
        if mp4.exists():
            slide.shapes.add_movie(str(mp4), *box, poster_frame_image=str(art), mime_type="video/mp4").name = "movie"
        groups: dict[str, list[str]] = {}
        timed: list[tuple[float, str, str]] = []
        for layer in spec.get("layers", []):
            name = f"layer_{layer['group']}"
            slide.shapes.add_picture(str(out / f"{layer['file']}.png"), *box).name = name
            groups.setdefault(layer["group"], []).append(name)
        for n, item in enumerate(json.loads((out / f"{spec['file']}.texts.json").read_text(encoding="utf-8"))):
            if item["kind"] == "bar":
                name = f"bar_{n}"
                bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(PIC_LEFT + item["x"] * K), Inches(PIC_TOP + item["y"] * K),
                                             Inches(item["w"] * K), Inches(item["h"] * K))
                bar.name = name
                bar.fill.solid()
                bar.fill.fore_color.rgb = _rgb(item["color"])
                bar.line.fill.background()
                bar.shadow.inherit = False
                if item["at"] is not None:
                    timed.append((item["at"], name, item["effect"]))
                continue
            b = st.slide_box(item, PIC_LEFT, PIC_TOP, K)
            name = f"txt_{item['group'] or 'base'}_{n}"
            if item["at"] is not None:
                timed.append((item["at"], name, item["effect"]))
            _text(slide, name, item["text"], b["left"], b["top"] - 0.1 * b["size"] / 72, b["width"], b["height"], b["size"],
                  item["color"], weight=item["weight"], mono=item["mono"], align=item["align"],
                  spacing=item["spacing"], track=item["track"])
            if item["group"]:
                groups.setdefault(item["group"], []).append(name)
        _text(slide, "source", spec["source"].format(**fill), MARGIN, 7.14, wide, 0.25, 9, st.MUTED)
        if mp4.exists() or timed or spec.get("layers"):
            steps.append({"slide": number, "play": ["movie"] if mp4.exists() else [], "timed": timed,
                          "clicks": [groups[layer["group"]] for layer in spec.get("layers", [])]})
    deck = out / "hsf_slides_dark.pptx"
    try:
        prs.save(deck)
    except PermissionError:                     # the deck is open in PowerPoint: write beside it
        deck = out / "hsf_slides_dark_new.pptx"
        prs.save(deck)
    finish_in_powerpoint(deck, steps)
    log.info("wrote %s", deck)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
