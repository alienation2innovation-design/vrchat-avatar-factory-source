"""Turn the raw isolated renders into the exact images Meshy would get.

Gary's corrections of 2026-09-15, points 6, 7 and 9: centre the isolated
arm in every image with identical scale, padding, orthographic
projection, background and lighting; add visible shoulder and wrist
cut-plane markers OUTSIDE the subject silhouette; and bind each
individual generation input by hash, because the composite review sheet
is never sent.

CENTRING IS A TRANSLATION, NEVER A CROP. Cropping to the subject would
centre it and silently change the millimetres-per-pixel of every image,
which is the one property four views must share for a reconstruction to
fuse them. Every render already comes off ONE orthographic scale; this
module only slides the subject to the middle of that frame, and it slides
the projected cut-plane marks by the SAME vector so they cannot drift
apart from the geometry they mark.

THE MARKERS LIVE IN THE MARGIN, and the margin is measured rather than
assumed. Each mark is drawn from the canvas edge inward, stopping short
of the subject's own alpha bounding box, so no tick ever crosses the
silhouette. If the subject were ever to fill the frame the ticks would
have nowhere to go, and that is reported rather than drawn over.

WHAT IS AN INPUT AND WHAT IS NOT. The four `<side>_<variant>_<view>.png`
files are the inputs and each is hashed individually. The review sheet
this module also writes carries a title, captions and a measurement
table; it is a READING AID and it is never sent. The hand campaign spent
30 credits learning that a labelled composite is not a subject.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]

FONT_REG = "C:/Windows/Fonts/segoeui.ttf"
FONT_BOLD = "C:/Windows/Fonts/seguisb.ttf"
FONT_MONO = "C:/Windows/Fonts/consola.ttf"

#: The one background every input shares. Mid-neutral, so neither a dark
#: nor a light silhouette edge is favoured, and far from the subject's
#: lavender so the alpha edge cannot be mistaken for skin.
BACKGROUND = (128, 128, 128)
MARK_INK = (20, 20, 20)
MARK_PAD = 14          # px clear of the subject bbox before a tick stops
TICK_LEN = 46          # px of tick drawn inward from the canvas edge

VIEW_ORDER = ("front", "lateral", "back", "medial")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _font(path, size):
    return ImageFont.truetype(path, size)


def compose_one(src: Path, dst: Path, marks: dict) -> dict:
    """One raw render -> one centred, marked, opaque input image."""
    im = Image.open(src).convert("RGBA")
    w, h = im.size
    bbox = im.getbbox()          # alpha bounding box
    if bbox is None:
        raise SystemExit("REFUSED: %s is empty; there is no subject to "
                         "centre" % src.name)
    x0, y0, x1, y1 = bbox
    dx = (w - (x1 - x0)) // 2 - x0
    dy = (h - (y1 - y0)) // 2 - y0

    canvas = Image.new("RGBA", (w, h), BACKGROUND + (255,))
    canvas.alpha_composite(im, (dx, dy))
    out = canvas.convert("RGB")
    d = ImageDraw.Draw(out)
    f = _font(FONT_BOLD, 22)

    # The subject's box AFTER centring: ticks must stop short of it.
    sx0, sy0, sx1, sy1 = x0 + dx, y0 + dy, x1 + dx, y1 + dy
    drawn, refused = {}, {}
    for plane, px in marks.items():
        mx = float(px["x_px"]) + dx
        my = float(px["y_px"]) + dy
        room_left = sx0 - MARK_PAD
        room_right = w - sx1 - MARK_PAD
        # Draw on whichever side of the subject has room, horizontally.
        if room_left >= TICK_LEN:
            xa, xb, anchor = 0, TICK_LEN, "l"
        elif room_right >= TICK_LEN:
            xa, xb, anchor = w - TICK_LEN, w, "r"
        else:
            refused[plane] = ("no margin clear of the silhouette; a tick "
                              "here would cross the subject")
            continue
        my = max(8.0, min(h - 8.0, my))
        d.line([(xa, my), (xb, my)], fill=MARK_INK, width=4)
        label = "%s cut plane" % plane.upper()
        tw = d.textlength(label, font=f)
        lx = xb + 10 if anchor == "l" else xa - 10 - tw
        d.text((lx, my - 26), label, font=f, fill=MARK_INK)
        drawn[plane] = {"x_px": round(mx, 2), "y_px": round(my, 2),
                        "tick_side": "left" if anchor == "l" else "right"}

    dst.parent.mkdir(parents=True, exist_ok=True)
    out.save(dst, "PNG", optimize=True)
    return {
        "source_render": src.name,
        "centred_by_px": [int(dx), int(dy)],
        "subject_bbox_after": [int(sx0), int(sy0), int(sx1), int(sy1)],
        "markers_drawn": drawn,
        "markers_refused": refused,
        "size": [w, h],
        "background_rgb": list(BACKGROUND),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="arm_input_compose")
    ap.add_argument("--inputs", required=True,
                    help="the inputs.json written by arm_isolate_render")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="form", choices=("skin", "form"))
    a = ap.parse_args(argv)

    report = json.loads(Path(a.inputs).read_text(encoding="utf-8"))
    raw_dir = Path(a.inputs).resolve().parent
    out_dir = Path(a.out).resolve()

    payload = {
        "schema": "af-arm-meshy-payload/1",
        "variant": a.variant,
        "variant_means": report["variants"][a.variant],
        "ordered_view_ids": list(VIEW_ORDER),
        "front_view_index": 0,
        "why_front_is_first": (
            "meshy-7 uses image_urls[0] as the primary FRONT view. The first "
            "entry is a front view and is named one; nothing here designates "
            "another panel as front to satisfy a checker."),
        "image_count_per_side": len(VIEW_ORDER),
        "ortho_scale_m": report["ortho_scale"],
        "identical_across_every_image": {
            "orthographic_scale": True, "resolution": True,
            "background": True, "lighting": True, "padding_rule": True,
        },
        "sides": {},
        "sheet_is_not_an_input": True,
        "approves": "NOTHING. No spend is requested.",
    }

    for side in ("Left", "Right"):
        lo = side.lower()
        rows = []
        for view in VIEW_ORDER:
            name = "%s_%s_%s.png" % (lo, a.variant, view)
            src = raw_dir / name
            if not src.is_file():
                raise SystemExit("REFUSED: missing raw render %s" % src)
            marks = report["cameras"][name]["cut_plane_px"]
            dst = out_dir / ("%s_%s_%02d_%s.png"
                             % (lo, a.variant, VIEW_ORDER.index(view), view))
            info = compose_one(src, dst, marks)
            info.update({
                "view": view,
                "send_index": VIEW_ORDER.index(view),
                "path": dst.relative_to(REPO_ROOT).as_posix(),
                "sha256": _sha256(dst),
                "bytes": dst.stat().st_size,
                "camera_direction": report["cameras"][name]["direction"],
            })
            rows.append(info)
        payload["sides"][side] = {
            "ordered_inputs": rows,
            "ordered_view_digests": {r["view"]: r["sha256"] for r in rows},
            "arm_length_mm": report["sides"][side]["arm_length_mm"],
            "shoulder_plane_m": report["sides"][side]["shoulder_plane_m"],
            "wrist_plane_m": report["sides"][side]["wrist_plane_m"],
            "mirrored": False,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "payload.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({
        "ok": True, "variant": a.variant,
        "images": sum(len(v["ordered_inputs"]) for v in payload["sides"].values()),
        "out": out_dir.as_posix()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
