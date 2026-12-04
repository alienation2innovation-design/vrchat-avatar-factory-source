"""Does the derived .blend render and measure as the approved GLB does?

Gary's ruling, 2026-09-18. The approved visual authority is the GLB at
54cde75e28d6. The derived master .blend at 7f6fdab0 is NOT independently
approved and is never upgraded merely for being derived from it. It
earns use as a measurement source by passing this check, read-only, and
on a pass it is classified DERIVED_WORKING_PROXY_FOR_APPROVED_GLB --
never APPROVED_VISUAL.

THE PIXEL HALF LIVES HERE, ON THE HOST, and not in Blender. Blender's
bundled Python has no Pillow, which is the immediate reason, but the
better one is that a comparison belongs where it can be unit-tested
without a 200 MB scene. Blender writes the images; this reads them.

A render is not bit-deterministic across a re-import, so a view is
compared as a FRACTION of pixels differing by more than a channel
tolerance -- never as a digest. Two identical digests would be a
stronger claim than the process can make.
"""
from __future__ import annotations

from pathlib import Path

PROXY_CLASS = "DERIVED_WORKING_PROXY_FOR_APPROVED_GLB"
REFUSED_CLASS = "REFUSED_NOT_EQUIVALENT"
NOT_APPROVED = "APPROVED_VISUAL"

#: Share of pixels in one view allowed to differ before the view is
#: called mismatched, and how far a channel may move before a pixel
#: counts as differing at all.
PIXEL_TOLERANCE = 0.02
CHANNEL_TOLERANCE = 8


def compare_renders(glb_rows, blend_rows) -> dict:
    """Per-camera pixel difference between two matched boards.

    `glb_rows` and `blend_rows` are {camera_id: {"path", "camera"}}.
    """
    import numpy as np
    from PIL import Image, ImageChops

    views = []
    for camera_id in sorted(set(glb_rows) & set(blend_rows)):
        left_row, right_row = glb_rows[camera_id], blend_rows[camera_id]
        left_path, right_path = Path(left_row["path"]), Path(right_row["path"])
        if not left_path.is_file() or not right_path.is_file():
            views.append({"camera_id": camera_id, "comparable": False,
                          "why": "a rendered image is missing"})
            continue
        left = Image.open(left_path).convert("RGB")
        right = Image.open(right_path).convert("RGB")
        if left.size != right.size:
            views.append({"camera_id": camera_id, "comparable": False,
                          "why": f"sizes differ: {left.size} {right.size}"})
            continue
        array = np.asarray(ImageChops.difference(left, right), dtype=np.int16)
        changed = int((array.max(axis=2) > CHANNEL_TOLERANCE).sum())
        total = left.size[0] * left.size[1]
        fraction = changed / float(total)
        views.append({
            "camera_id": camera_id, "comparable": True,
            "changed_pixels": changed, "total_pixels": total,
            "changed_fraction": round(fraction, 6),
            "max_channel_delta": int(array.max()),
            "within_tolerance": fraction <= PIXEL_TOLERANCE,
            "cameras_identical": left_row.get("camera") == right_row.get("camera"),
        })
    comparable = [v for v in views if v.get("comparable")]
    return {
        "views": views,
        "compared": len(comparable),
        "all_within_tolerance": bool(comparable) and all(
            v["within_tolerance"] for v in comparable),
        "all_cameras_identical": bool(comparable) and all(
            v["cameras_identical"] for v in comparable),
        "mismatched_views": [v["camera_id"] for v in comparable
                             if not v["within_tolerance"]],
        "tolerances": {"pixel_fraction": PIXEL_TOLERANCE,
                       "channel": CHANNEL_TOLERANCE,
                       "why": ("a render is not bit-deterministic across a "
                               "re-import, so this is a fraction and never "
                               "a digest")},
    }


def classify(structural, visual) -> dict:
    """The verdict, and the two things it deliberately does not say."""
    equivalent = bool(structural.get("equivalent")
                      and visual.get("all_within_tolerance")
                      and visual.get("all_cameras_identical"))
    return {
        "equivalent": equivalent,
        "classification": PROXY_CLASS if equivalent else REFUSED_CLASS,
        "is_not": NOT_APPROVED,
        "why_not_approved": (
            "the VERIFIED GATE-LB-VR1-VISUAL approval binds the GLB's "
            "bytes. Equivalence says the proxy renders and measures the "
            "same; it grants no visual approval of its own, and a derived "
            "artifact is never upgraded for being derived."),
        "what_a_pass_permits": (
            "using the .blend as a Phase 1 measurement and comparison "
            "source, with every later board naming the GLB as the "
            "authority and carrying both hashes"),
        "what_a_failure_requires": (
            "refusing the .blend, showing Gary the mismatched views, and "
            "using a fresh read-only import of the approved GLB for "
            "subsequent measurement unless he rules otherwise"),
    }
