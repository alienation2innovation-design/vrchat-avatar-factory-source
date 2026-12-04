"""Compose the replay diagnostic's renders into LABELLED sheets.

Gary's instruction was that the state a sheet shows must be readable
from the sheet itself -- BASELINE, ITERATION 0, ITERATION 1 or REFUSED
TRIAL -- so the label is burned into the image rather than living in a
filename a reviewer has to trust.

This is a pure composition step over PNGs that already exist. It reads
no geometry, changes no candidate, and writes only into its own
``sheets/`` subdirectory.

    python -m tools.af.replay_label_sheets --dir <replay diag dir>
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BOLD = "C:/Windows/Fonts/arialbd.ttf"
MONO = "C:/Windows/Fonts/consolab.ttf"

SIDES = ("left", "right")
VIEWS = ("front", "outer", "three_quarter")
TREATS = ("clay", "textured", "collision")

BG = (24, 24, 26)
FG = (242, 242, 244)
DIM = (168, 168, 174)
RED = (232, 72, 64)
GREEN = (96, 196, 120)


def _font(path: str, size: int):
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def _flatten(p: Path, cell: int) -> Image.Image:
    """Composite an RGBA render onto the sheet background."""
    im = Image.open(p).convert("RGBA")
    bg = Image.new("RGBA", im.size, BG + (255,))
    bg.alpha_composite(im)
    return bg.convert("RGB").resize((cell, cell), Image.LANCZOS)


def _tag_of(name: str) -> str:
    return name.split("__")[0].replace("_", " ")


def _label_for(tag: str) -> str:
    """The four labels Gary named, and nothing invented beside them."""
    if tag.startswith("REFUSED TRIAL"):
        return "REFUSED TRIAL"
    return tag


def _subtitle(tag: str, rep: dict) -> str:
    if tag == "BASELINE":
        b = rep.get("baseline", {})
        return ("taper baseline  |  %s crossings  |  %s mm overlap  |  "
                "%s clusters" % (b.get("crossings"), b.get("overlap_mm"),
                                 b.get("clusters")))
    m = re.fullmatch(r"ITERATION (\d+)", tag)
    if m:
        for r in rep.get("replay", []):
            if r["iteration"] == int(m.group(1)):
                return ("ACCEPTED  scale %.2f  |  %s crossings  |  %s mm "
                        "overlap  |  max move %s mm  |  cumulative %s mm"
                        % (r["scale"], r["crossings"], r["overlap_mm"],
                           r["max_move_mm"], r["cum_max_mm"]))
        return ""
    m = re.fullmatch(r"REFUSED TRIAL scale ([0-9.]+)", tag)
    if m:
        sc = float(m.group(1))
        for r in rep.get("iteration2_scales", []):
            if abs(r["scale"] - sc) < 1e-9:
                return ("iteration 2  scale %.2f  |  %s -> %s crossings  |  "
                        "%s -> %s mm  |  %s vertices over cap  |  max move "
                        "%s mm  |  REFUSED BY %s  |  ROLLED BACK"
                        % (sc, r["crossings_before"], r["crossings_after"],
                           r["overlap_before_mm"], r["overlap_after_mm"],
                           r["vertices_exceeding_cap"], r["max_move_mm"],
                           ", ".join(r["refused_by"]) or "nothing"))
    return ""


def _wrap(text: str, dr, font, width: int) -> list[str]:
    """Break a metric strip on its own separators, never mid-number."""
    if not text:
        return [""]
    parts = text.split("  |  ")
    lines, cur = [], ""
    for part in parts:
        trial = part if not cur else cur + "  |  " + part
        if dr.textlength(trial, font=font) <= width:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = part
    if cur:
        lines.append(cur)
    return lines


def compose(d: Path) -> list[Path]:
    rep = json.loads((d / "solve-replay-diagnostic.json").read_text())
    sheets = d / "sheets"
    sheets.mkdir(exist_ok=True)

    tags = []
    for p in sorted(d.glob("*.png")):
        t = _tag_of(p.name)
        if t not in tags and "character" not in p.name:
            tags.append(t)
    order = (["BASELINE"] + [t for t in tags if t.startswith("ITERATION")]
             + [t for t in tags if t.startswith("REFUSED")])
    tags = [t for t in order if t in tags]

    cell, pad = 420, 14
    big = _font(BOLD, 74)
    sub = _font(MONO, 21)
    cap = _font(BOLD, 26)
    small = _font(MONO, 19)

    made = []
    for tag in tags:
        for treat in TREATS:
            names = [(s, v, d / ("%s__%s_%s__%s.png"
                                 % (tag.replace(" ", "_"), s, v, treat)))
                     for s in SIDES for v in VIEWS]
            if not all(p.exists() for _s, _v, p in names):
                continue
            w = pad + 3 * (cell + pad)
            nsub = max(1, len(_wrap(_subtitle(tag, rep),
                                    ImageDraw.Draw(Image.new("RGB", (4, 4))),
                                    sub, w - 2 * pad)))
            head = 16 + 82 + nsub * (sub.size + 6) + 16
            h = head + 2 * (cap.size + 8 + cell + pad) + pad
            sheet = Image.new("RGB", (w, h), BG)
            dr = ImageDraw.Draw(sheet)

            lab = _label_for(tag)
            dr.text((pad, 16), lab, font=big,
                    fill=RED if lab == "REFUSED TRIAL" else FG)
            ty = 16 + 82
            for line in _wrap(_subtitle(tag, rep), dr, sub, w - 2 * pad):
                dr.text((pad, ty), line, font=sub,
                        fill=RED if lab == "REFUSED TRIAL" else DIM)
                ty += sub.size + 6
            dr.text((w - pad - 190, 24), treat.upper(), font=cap, fill=DIM)

            y = head
            for si, side in enumerate(SIDES):
                dr.text((pad, y), "%s WRIST" % side.upper(), font=cap,
                        fill=FG)
                y += cap.size + 8
                for vi, view in enumerate(VIEWS):
                    p = d / ("%s__%s_%s__%s.png"
                             % (tag.replace(" ", "_"), side, view, treat))
                    x = pad + vi * (cell + pad)
                    sheet.paste(_flatten(p, cell), (x, y))
                    dr.rectangle([x, y, x + cell - 1, y + cell - 1],
                                 outline=(64, 64, 70))
                    dr.text((x + 8, y + cell - 26), view, font=small,
                            fill=DIM)
                y += cell + pad
            if treat == "collision":
                dr.text((pad, h - pad - 20),
                        "red = body face in a genuine triangle crossing "
                        "with a cuff", font=small, fill=RED)
            out = sheets / ("SHEET__%s__%s.png"
                            % (tag.replace(" ", "_"), treat))
            sheet.save(out)
            made.append(out)

    # the whole-character views, which exist for ITERATION 1 only --
    # they carry Gary's standing invariant, so the sheet states it
    ch = sorted(d.glob("ITERATION_1__character_*.png"))
    if ch:
        big2 = _font(BOLD, 74)
        cells = [(p.stem.split("__")[1].replace("character_", ""),
                  p.stem.split("__")[2], p) for p in ch]
        n = len(cells)
        cw = 660
        w = pad + n * (cw + pad)
        head = 16 + 82 + (sub.size + 6) + 16
        h = head + cap.size + 8 + cw + pad + 34
        sheet = Image.new("RGB", (w, h), BG)
        dr = ImageDraw.Draw(sheet)
        dr.text((pad, 16), "ITERATION 1", font=big2, fill=FG)
        dr.text((pad, 16 + 82), _subtitle("ITERATION 1", rep), font=sub,
                fill=DIM)
        dr.text((pad, head), "WHOLE CHARACTER", font=cap, fill=FG)
        y = head + cap.size + 8
        for i, (view, treat, p) in enumerate(cells):
            x = pad + i * (cw + pad)
            sheet.paste(_flatten(p, cw), (x, y))
            dr.rectangle([x, y, x + cw - 1, y + cw - 1],
                         outline=(64, 64, 70))
            dr.text((x + 8, y + cw - 28), "%s / %s" % (view, treat),
                    font=small, fill=DIM)
        dr.text((pad, h - 28),
                "invariant: exactly TWO arms and TWO hands must be "
                "visible in this sheet", font=small, fill=GREEN)
        out = sheets / "SHEET__ITERATION_1__whole_character.png"
        sheet.save(out)
        made.append(out)
    return made


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    made = compose(Path(a.dir).resolve())
    print(json.dumps({"sheets": [p.name for p in made],
                      "count": len(made)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
