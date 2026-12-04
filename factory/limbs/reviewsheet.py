"""Review views defined ONCE in a reference frame, and a Blender-free
contact sheet over the renders they produce.

WHY THIS EXISTS. A matched comparison is evidence only when every
column was photographed from the SAME registered camera: position,
viewing direction AND up (roll), with a reflected subject flipped back
so the three columns align. The earlier renderer mapped position and
direction and let the up vector fall where Blender's tracking put it,
so a mapped hand could roll against its neighbour and the eye read the
roll as a defect. Here a view is a record -- target, direction
(scene -> camera), up, orthographic span -- in the reference subject's
metres, derived from a `frames.SegmentFrame` so that "the palm" means
"the camera on the +depth side with the fingertips pointing up" on
either hand, and the Blender driver
(`blender_scripts/qa/matched_source_views.py`) maps that record through
each subject's registration.

WHAT IS HERE:

  * `views_for_hand`  -- the standard hand review set (palm, back of
                         hand, thumb pad, fingertips profile, wrist
                         front/side/back, whole character front and
                         three-quarter) from a hand frame, an optional
                         forearm frame and the character's bounds. Every
                         span is a multiple of a frame length or a bounds
                         extent; nothing here is a millimetre.
  * `new_report` / `record_render` -- the `matched-views.json` shape the
                         driver writes and the sheet reads (`pairs` index:
                         view key -> subject label -> file).
  * `contact_sheet`   -- rows = views, columns = subjects, labelled with
                         PIL's default font; isolation rows carry the
                         "diagnostic isolation" tag and a mirrored subject
                         says so in its column header.
  * `pixel_delta`     -- changed-pixel count, max and mean between two
                         renders of the same view.

Nothing here opens Blender, names a product or sets a threshold.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from . import frames as _frames

VIEWS_SCHEMA = "af-review-views/1"
REPORT_SCHEMA = "af-matched-views/2"
ISOLATION_TAG = "diagnostic isolation"
MIRRORED_TAG = "mirrored"

#: Proportions of the FRAME'S OWN lengths (dimensionless). The hand
#: frame runs wrist -> MCP row centroid, which is roughly half of the
#: wrist -> fingertip reach, so a palm view centred 1.1 lengths past the
#: wrist and spanning 2.2 lengths frames the whole open hand with margin.
PALM_SPAN_PER_HAND_LENGTH = 2.2
HAND_CENTRE_PER_HAND_LENGTH = 1.1
WRIST_SPAN_PER_HAND_LENGTH = 1.6
WRIST_SPAN_PER_FOREARM_LENGTH = 0.5
CHARACTER_SPAN_PER_EXTENT = 1.15

#: Below sin(10 deg) of the requested up left after removing its
#: component along the viewing direction, the up is nearly the viewing
#: axis and the fallback is used instead (recorded as `up_source`).
UP_DEGENERATE = math.sin(math.radians(10.0))


class ReviewError(ValueError):
    """The inputs cannot yield a view or a sheet; nothing is guessed."""


def _unit(v, what: str) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ReviewError(f"{what} has zero length")
    return v / n


def orthogonal_up(up, direction, fallback=None):
    """`up` with its component along `direction` removed, unit.

    Returns (up, source) where source is "requested" or "fallback".
    Refuses when both are degenerate against the direction.
    """
    d = _unit(direction, "view direction")
    for cand, src in ((up, "requested"), (fallback, "fallback")):
        if cand is None:
            continue
        u = np.asarray(cand, dtype=np.float64)
        p = u - d * float(np.dot(u, d))
        if float(np.linalg.norm(p)) >= UP_DEGENERATE * max(float(np.linalg.norm(u)), 1e-12):
            return p / float(np.linalg.norm(p)), src
    raise ReviewError("the view's up vector is within 10 degrees of its viewing "
                      "direction and no usable fallback was supplied")


def make_view(name: str, target, direction, up, span: float, isolate=None,
              context: bool = True, subjects=None, why: str = "",
              up_fallback=None) -> dict:
    """One view record in the REFERENCE frame. `direction` is scene ->
    camera (the camera sits at target + direction * distance); `up` is
    re-orthogonalised against it and the source of the up recorded."""
    d = _unit(direction, f"view {name!r} direction")
    u, src = orthogonal_up(up, d, up_fallback)
    if span <= 0.0:
        raise ReviewError(f"view {name!r}: span must be positive")
    if isolate is not None and not ({"part", "side"} <= set(isolate)):
        raise ReviewError(f"view {name!r}: isolate needs 'part' and 'side'")
    return {"name": str(name),
            "target_m": [float(x) for x in np.asarray(target, dtype=np.float64)],
            "direction": [float(x) for x in d],
            "up": [float(x) for x in u],
            "up_source": src,
            "ortho_span_m": float(span),
            "isolate": dict(isolate) if isolate else None,
            "context": bool(context),
            "subjects": list(subjects) if subjects else None,
            "why": why}


def _frame(doc) -> _frames.SegmentFrame:
    if isinstance(doc, _frames.SegmentFrame):
        return doc
    return _frames.SegmentFrame.from_json(doc)


def thumb_side(frame: _frames.SegmentFrame) -> np.ndarray:
    """The radial (thumb-side) direction of a hand frame.

    `frames.from_hand_registration` runs the MCP row first -> last digit
    and REVERSES it for a Left hand so that `depth` points out of the
    palm on both sides. With the row listed thumb-side first (the
    anatomical order a contract declares: index, middle, ring, little),
    `flexion` therefore points AWAY from the thumb on a Right hand and
    TOWARD it on a Left hand. That is what this returns; the assumption
    about the row order is recorded on every view that uses it.
    """
    left = str(frame.side).strip().upper().startswith("L")
    return frame.flexion.copy() if left else -frame.flexion


def _axis_extent(bounds) -> tuple[np.ndarray, np.ndarray]:
    lo = np.asarray(bounds["min"], dtype=np.float64)
    hi = np.asarray(bounds["max"], dtype=np.float64)
    if lo.shape != (3,) or hi.shape != (3,) or bool((hi <= lo).any()):
        raise ReviewError("body_bounds needs 'min' and 'max' with max > min on every axis")
    return (lo + hi) * 0.5, hi - lo


def views_for_hand(hand_frame, forearm_frame=None, body_bounds=None,
                   forward=None, world_up=(0.0, 0.0, 1.0),
                   character_subjects=None) -> list[dict]:
    """The standard hand review set, in the reference frame.

    `hand_frame` is a `SegmentFrame` (or its `to_json()`), origin at the
    wrist, `axis` wrist -> MCP row, `depth` OUT of the palm. The optional
    `forearm_frame` sets the wrist span from the forearm length (else it
    comes from the hand length). `body_bounds` = {"min": xyz, "max": xyz}
    and `forward` (the character's facing direction) add the whole-
    character front and three-quarter views; without bounds there are no
    character views, and bounds without a forward direction are refused.

    Hand views: fingertips point UP (up = hand axis). Wrist and character
    views: up = `world_up`, falling back to the hand axis when a wrist
    view looks along it.
    """
    hf = _frame(hand_frame)
    L = float(hf.length)
    axis, depth = hf.axis, hf.depth
    radial = thumb_side(hf)
    side = hf.side
    iso = {"part": "hand", "side": side}
    row_note = ("thumb side taken as %sflexion for a %s hand (row listed thumb-side "
                "first, reversed for Left by frames.from_hand_registration)"
                % ("+" if str(side).upper().startswith("L") else "-", side))
    centre = hf.origin + axis * (HAND_CENTRE_PER_HAND_LENGTH * L)
    span = PALM_SPAN_PER_HAND_LENGTH * L
    views = [
        make_view("palm", centre, depth, axis, span, iso, True,
                  why="camera on the +depth side (depth points OUT of the palm); "
                      "fingertips up"),
        make_view("back_of_hand", centre, -depth, axis, span, iso, True,
                  why="camera on the -depth side; fingertips up"),
        make_view("thumb_pad", centre, radial + depth, axis, span, iso, True,
                  why="camera on the thumb side, half toward the palm, where the "
                      "pad faces; fingertips up; " + row_note),
        make_view("fingertips_profile", centre, -radial, axis, span, iso, True,
                  why="camera on the little-finger side looking along the flexion "
                      "axis toward the thumb: the digits in profile, tips up; "
                      + row_note),
    ]
    if forearm_frame is not None:
        ff = _frame(forearm_frame)
        wrist_span = WRIST_SPAN_PER_FOREARM_LENGTH * float(ff.length)
        wrist_from = "forearm length"
    else:
        wrist_span = WRIST_SPAN_PER_HAND_LENGTH * L
        wrist_from = "hand length"
    wrist = hf.origin
    for nm, d, why in (("wrist_front", depth, "palmar side of the wrist (+depth)"),
                       ("wrist_side", radial, "thumb side of the wrist; " + row_note),
                       ("wrist_back", -depth, "dorsal side of the wrist (-depth)")):
        views.append(make_view(nm, wrist, d, world_up, wrist_span, None, True,
                               why=f"{why}; up = world up; span from the {wrist_from}",
                               up_fallback=axis))
    if body_bounds is not None:
        if forward is None:
            raise ReviewError("body_bounds given without a forward direction: a "
                              "character view cannot pick its front")
        fwd = _unit(forward, "forward")
        c, extent = _axis_extent(body_bounds)
        cspan = CHARACTER_SPAN_PER_EXTENT * float(extent.max())
        up = _unit(world_up, "world up")
        lateral = _unit(np.cross(fwd, up), "lateral")
        s = 1.0 if float(np.dot(hf.origin - c, lateral)) >= 0.0 else -1.0
        views.append(make_view("character_front", c, fwd, up, cspan, None, True,
                               subjects=character_subjects,
                               why="whole character from the front; up = world up; "
                                   "span from the bounds extent"))
        views.append(make_view("character_three_quarter", c, fwd + lateral * s, up,
                               cspan, None, True, subjects=character_subjects,
                               why=f"whole character, three-quarter toward the {side} "
                                   "hand's side; up = world up"))
    return views


def write_views(views: list[dict], path, meta: dict | None = None) -> Path:
    doc = {"schema": VIEWS_SCHEMA, "frame": "reference subject metres",
           "direction_is": "scene -> camera", "views": list(views)}
    if meta:
        doc["meta"] = dict(meta)
    p = Path(path)
    p.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return p


def load_views(path) -> list[dict]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("schema") != VIEWS_SCHEMA:
        raise ReviewError(f"{path}: not a {VIEWS_SCHEMA} document")
    out = []
    for v in doc["views"]:
        out.append(make_view(v["name"], v["target_m"], v["direction"], v["up"],
                             v["ortho_span_m"], v.get("isolate"), v.get("context", True),
                             v.get("subjects"), v.get("why", "")))
    return out


# ---- the report shape ------------------------------------------------------

def sanitize_label(label: str) -> str:
    """A subject label as it appears in a filename."""
    keep = [c if (c.isalnum() or c in "-_.") else "_" for c in str(label)]
    s = "".join(keep).strip("_.")
    if not s:
        raise ReviewError(f"label {label!r} leaves nothing usable in a filename")
    return s


def pair_key(view: str, treatment: str, isolated: bool) -> str:
    return f"{view}{'__iso' if isolated else ''}__{treatment}"


def render_filename(view: str, label: str, treatment: str, isolated: bool,
                    suffix: str = "") -> str:
    return "%s__%s__%s%s%s.png" % (view, sanitize_label(label), treatment,
                                   "__iso" if isolated else "",
                                   ("__" + suffix) if suffix else "")


def new_report(reference: str, subject_order: list[str]) -> dict:
    if not subject_order or subject_order[0] != reference:
        raise ReviewError("the reference subject must be first in subject_order")
    if len(set(subject_order)) != len(subject_order):
        raise ReviewError("subject labels must be unique")
    return {"schema": REPORT_SCHEMA, "read_only": True, "reference": reference,
            "subject_order": list(subject_order), "subjects": {}, "maps": {},
            "views": [], "review_scene": {}, "renders": [], "pairs": {}}


def record_render(report: dict, view: str, subject: str, treatment: str,
                  isolated: bool, file: str, sha256: str, camera: dict,
                  **extra) -> dict:
    row = {"view": view, "subject": subject, "treatment": treatment,
           "isolated": bool(isolated),
           "isolation": ISOLATION_TAG if isolated else "assembled context",
           "file": file, "sha256": sha256, "camera": camera}
    row.update(extra)
    report["renders"].append(row)
    report["pairs"].setdefault(pair_key(view, treatment, isolated), {})[subject] = file
    return row


def _load_report(report):
    if isinstance(report, dict):
        return report, Path(report.get("_dir", "."))
    p = Path(report)
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("schema") != REPORT_SCHEMA:
        raise ReviewError(f"{p}: not a {REPORT_SCHEMA} report")
    return doc, p.parent


# ---- the sheet -------------------------------------------------------------

def _font(size: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                     # Pillow < 10.1: fixed-size bitmap font
        return ImageFont.load_default()


def _text_size(draw, text, font):
    l, t, r, b = draw.textbbox((0, 0), text, font=font)
    return r - l, b - t


def contact_sheet(report_path, out_png, views=None, subjects=None,
                  treatment: str = "clay", thumb: int = 360, isolated=None,
                  max_width: int = 1400, gutter: int = 8) -> dict:
    """A labelled grid: rows = views (an isolated row beside its context
    row, tagged), columns = subjects. White background, PIL's default
    font, `gutter` px between cells, thumbnails shrunk so the sheet is
    at most `max_width` px wide. `isolated`: None = both kinds of row,
    True/False = only that kind. Returns the layout (positions, labels)
    so a test can check what was drawn without reading pixels back."""
    from PIL import Image, ImageDraw

    doc, base = _load_report(report_path)
    cols = list(subjects) if subjects else list(doc["subject_order"])
    for c in cols:
        if c not in doc["subject_order"]:
            raise ReviewError(f"unknown subject {c!r}")
    order = []
    for r in doc["renders"]:
        if r["view"] not in order:
            order.append(r["view"])
    wanted = list(views) if views else order
    rows = []
    for v in wanted:
        for iso in (False, True):
            if isolated is not None and iso != bool(isolated):
                continue
            key = pair_key(v, treatment, iso)
            if key in doc["pairs"]:
                rows.append({"view": v, "isolated": iso, "key": key,
                             "label": v + (f"  [{ISOLATION_TAG}]" if iso else "")})
    if not rows:
        raise ReviewError(f"no {treatment!r} renders for views {wanted} in the report")

    font = _font(14)
    small = _font(12)
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    headers = []
    for c in cols:
        m = doc.get("maps", {}).get(c, {})
        tag = f"  [{MIRRORED_TAG}]" if m.get("reflected") else ""
        headers.append(c + tag)
    label_w = max(_text_size(probe, r["label"], font)[0] for r in rows) + 2 * gutter
    line_h = max(_text_size(probe, h, font)[1] for h in headers + [r["label"] for r in rows]) + 4
    header_h = 2 * line_h + gutter
    n = len(cols)
    cell = int(min(thumb, (max_width - label_w - gutter * (n + 1)) // max(1, n)))
    if cell < 32:
        raise ReviewError("too many columns for the width: cells would be under 32 px")
    width = label_w + gutter + n * (cell + gutter)
    height = header_h + len(rows) * (cell + gutter) + gutter
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    labels = [f"{treatment} views; reference = {doc['reference']}"]
    draw.text((gutter, gutter), labels[0], fill="black", font=small)
    columns = []
    for j, h in enumerate(headers):
        x = label_w + gutter + j * (cell + gutter)
        draw.text((x, gutter + line_h), h, fill="black", font=font)
        labels.append(h)
        columns.append({"label": cols[j], "header": h, "x": x,
                        "reflected": bool(doc.get("maps", {}).get(cols[j], {}).get("reflected"))})
    cells = []
    for i, r in enumerate(rows):
        y = header_h + i * (cell + gutter)
        draw.text((gutter, y + 2), r["label"], fill="black", font=font)
        labels.append(r["label"])
        r["y"] = y
        for j, c in enumerate(cols):
            x = label_w + gutter + j * (cell + gutter)
            f = doc["pairs"][r["key"]].get(c)
            rec = {"view": r["view"], "isolated": r["isolated"], "subject": c,
                   "file": f, "x": x, "y": y, "w": cell, "h": cell, "present": False}
            p = (base / f) if f else None
            if p is not None and p.is_file():
                im = Image.open(p).convert("RGB")
                im.thumbnail((cell, cell))
                sheet.paste(im, (x, y))
                rec.update(present=True, drawn_w=im.width, drawn_h=im.height)
            else:
                draw.rectangle([x, y, x + cell - 1, y + cell - 1], fill=(200, 200, 200))
                draw.text((x + 4, y + 4), "missing", fill="black", font=small)
                labels.append("missing")
            if r["isolated"]:
                tw, th = _text_size(draw, ISOLATION_TAG, small)
                draw.rectangle([x, y, x + tw + 6, y + th + 6], fill=(255, 255, 210))
                draw.text((x + 3, y + 3), ISOLATION_TAG, fill="black", font=small)
            cells.append(rec)
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return {"file": out.as_posix(), "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
            "width": width, "height": height, "cell": cell, "treatment": treatment,
            "rows": rows, "columns": columns, "cells": cells, "labels": labels,
            "label_column_width": label_w, "header_height": header_h}


def pixel_delta(report, view: str, a: str, b: str, treatment: str = "clay",
                isolated: bool = False) -> dict:
    """Changed-pixel count, max and mean of |a - b| (0..255, the largest
    channel difference per pixel) for one view's renders of subjects
    `a` and `b`. Different sizes are refused, not resampled."""
    from PIL import Image

    doc, base = _load_report(report)
    key = pair_key(view, treatment, isolated)
    files = doc["pairs"].get(key, {})
    if a not in files or b not in files:
        raise ReviewError(f"{key}: no render for {a!r} and {b!r} (have {sorted(files)})")
    ia = np.asarray(Image.open(base / files[a]).convert("RGB"), dtype=np.int16)
    ib = np.asarray(Image.open(base / files[b]).convert("RGB"), dtype=np.int16)
    if ia.shape != ib.shape:
        raise ReviewError(f"{key}: {a!r} is {ia.shape[:2]} and {b!r} is {ib.shape[:2]}; "
                          "unequal renders are not compared")
    d = np.abs(ia - ib).max(axis=2)
    return {"view": view, "treatment": treatment, "isolated": bool(isolated),
            "a": a, "b": b, "files": {a: files[a], b: files[b]},
            "pixels": int(d.size), "changed_px": int((d > 0).sum()),
            "max": int(d.max()), "mean": float(d.mean())}
