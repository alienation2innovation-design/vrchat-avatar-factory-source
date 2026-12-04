"""The approved FORM v2 arm views, sent EXACTLY as Gary approved them.

Gary's decision, 2026-09-15: FORM v2 for both arm campaigns; SKIN v2
rejected as a production input, because the source carries no forearm
skin beneath the cuff and a skin-only input therefore cannot produce a
complete shoulder-to-wrist arm.

THIS BUILDER DERIVES NOTHING. It copies eight approved PNGs byte for
byte and declares their real digests. No cut, no crop, no plate fill, no
feather -- the images were produced upstream by
`blender_scripts/qa/arm_isolate_render.py` and
`tools/af/arm_input_compose.py`, Gary approved those exact bytes, and
here the exact bytes ARE the deliverable.

BOTH SIDES LIVE IN ONE PACK, and each campaign takes four of them. The
view ids are side-prefixed, so `zyvrax-arm-left-1` asks for
`left_front, left_lateral, left_back, left_medial` and the right
campaign asks for its own four. Nothing is shared between them and
nothing is mirrored: the two arms measure 330.745 mm and 320.940 mm and
every landmark differs.

WHY INDEX 0 NEEDS NO DESIGNATION HERE. `campaign_refs._is_front` reads
the front view FROM THE PACK, never from the position in the list, and
it accepts a view whose name ends in `_front`. `left_front` and
`right_front` are front views and are named as such. The withdrawn
hand-3 campaign designated a DORSAL view as front to satisfy that
checker; Gary ruled it must not be done, and it is not done here.

ONE FAMILY PER VIEW, on purpose. `_registration` requires every view of
a family to share one vertical span, which is right for crops of a
single sheet. These are four separate orthographic camera directions
about the arm axis -- they share a scale but they are not crops of one
another -- so each declares its own family rather than asserting a
registration that was never measured.

THE ALPHA CLAIM IS HONEST. These are opaque 8-bit RGB images on a flat
neutral background, composited from transparent renders upstream. There
is no alpha channel in the file to honour or discard, so `alpha_cut` is
false and the reason says why rather than leaving a bare flag behind.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import struct
from pathlib import Path

from factory.generation.handreference import excluded_proof

__all__ = ["build_arm_pack", "ARM_PACK_VERSION", "APPROVED", "ORDERED"]

ARM_PACK_VERSION = "af-arm-form-v2-pack-0.1.0"

#: Where the approved images live, relative to the repo root.
REFERENCE_DIR = "docs/r14/reference-proposals/lord-z-arm-inputs-v2/form"

#: The send order, per side. front FIRST.
VIEW_ORDER = ("front", "lateral", "back", "medial")

ORDERED = tuple("%s_%s" % (side, view)
                for side in ("left", "right") for view in VIEW_ORDER)

#: view id -> (file stem, approved sha256, what the view is for).
#: Gary approved these exact bytes on 2026-09-15.
APPROVED = {
    "left_front": (
        "left_form_00_front",
        "103ec8a1ff938d2c3187f4d370114a1c23c7733ff2d28cecce60c4cc446160b5",
        "index 0 - the authoritative front view"),
    "left_lateral": (
        "left_form_01_lateral",
        "8cea5ddfc6699ca2140d8d893437da479a849ac75b85a8e1e5e57bcd5a48fabb",
        "outer arm, deltoid to wrist"),
    "left_back": (
        "left_form_02_back",
        "a8ada171918c94d1accec3a1464ced5286ab62aa6c128f14f46bbb9b0030d7b6",
        "triceps mass, posterior contour"),
    "left_medial": (
        "left_form_03_medial",
        "90761cbfca47fef66395c8ff69976bef4fa76055151cb82dc5aaf1e770b2a9fd",
        "inner arm, torso-facing surface"),
    "right_front": (
        "right_form_00_front",
        "41997167b7bedee2054f540d3ff37054f894f0e8bccbda25db429053144a4cee",
        "index 0 - the authoritative front view"),
    "right_lateral": (
        "right_form_01_lateral",
        "30024fd677d099331b75024e8b1693df6d7536e9f1d8f3bc1fbcb695813fe7a7",
        "outer arm, deltoid to wrist"),
    "right_back": (
        "right_form_02_back",
        "6af1bd86c8330597f6c7da30f3da16d94863e029aedf11dd559de40174ac6e8c",
        "triceps mass, posterior contour"),
    "right_medial": (
        "right_form_03_medial",
        "3f957490ceb3085cf8e16ed2e46d458bda2c1819e30a4ad897c21609ef3d15f0",
        "inner arm, torso-facing surface"),
}

#: The SKIN v2 set, rejected by Gary as a production input. Listed by
#: hash so its absence from any request is provable rather than
#: promised. It is PRESERVED on disk, not deleted.
REJECTED_SKIN = {
    "458781605f98": "left_skin_00_front",
    "1510111f911e": "right_skin_00_front",
}


def _png_size(data: bytes) -> tuple[int, int]:
    """Width and height from the IHDR chunk. No decoder needed."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    width, height = struct.unpack(">II", data[16:24])
    return int(width), int(height)


def build_arm_pack(out_dir, repo_root=None) -> dict:
    """Copy the eight approved views into `out_dir` and describe them.

    Called by `campaign_refs.resolve_references` through the campaign's
    `reference.pack_builder`. Returns the pack document that the
    resolver checks against `reference.expected_view_digests`.
    """
    root = Path(repo_root) if repo_root is not None else Path(".")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    views = []
    for view_id in ORDERED:
        stem, expected, purpose = APPROVED[view_id]
        source = root / REFERENCE_DIR / ("%s.png" % stem)
        data = source.read_bytes()

        # THE HASH IS CHECKED BEFORE THE COPY AND AFTER IT. Before,
        # because a file that is not the approved one must never reach
        # the request; after, because a copy that changed the bytes
        # would send something Gary never approved while the record
        # still named his digest.
        got = hashlib.sha256(data).hexdigest()
        if got != expected:
            raise ValueError(
                "%s: %s hashes %s, and the approved digest is %s. Nothing is "
                "substituted here." % (view_id, source, got, expected))

        target = out_dir / ("%s.png" % view_id)
        shutil.copyfile(source, target)
        after = hashlib.sha256(target.read_bytes()).hexdigest()
        if after != expected:
            raise ValueError("%s: the copy changed the bytes" % view_id)

        width, height = _png_size(data)
        views.append({
            "view": view_id,
            "family": view_id,
            "caption": purpose,
            "path": target.name,
            "sha256": expected,
            "bytes": len(data),
            "size": [width, height],
            "crop": {"x0": 0, "y0": 0, "x1": width, "y1": height},
            "outputs": {"rgba": {
                "path": target.name,
                "sha256": expected,
                "bytes": len(data),
                "size": [width, height],
                # HONEST. These are opaque 8-bit RGB images on a flat
                # neutral background; the variant key is the
                # machinery's name for "the image that gets sent", not
                # a claim about the file's channel count.
                "channels": 3,
            }},
            "alpha_cut": False,
            "alpha_cut_reason": (
                "NOT CUT, and not claimed to be. The subject was isolated in "
                "3D -- one arm between a shoulder and a wrist cut plane, with "
                "torso, vest, tail, hand and the other arm removed before "
                "rendering -- and then composited onto a flat neutral "
                "background. There is no alpha channel in the file to honour "
                "or discard, and no 2D cut was ever made."),
            "approved_digest_verified_twice": True,
        })

    document = {
        "schema": "af-arm-form-pack/1",
        "version": ARM_PACK_VERSION,
        "what": ("the eight approved FORM v2 arm views, copied byte for byte. "
                 "NOTHING IS DERIVED here: no cut, no crop, no plate fill, no "
                 "feather."),
        "ordered_view_ids": list(ORDERED),
        "views": views,
        "views_by_id": {v["view"]: v for v in views},
        "sides_independent": (
            "Left and Right are separate subjects in separate campaigns. "
            "Neither was mirrored from or substituted for the other: they "
            "measure 330.745 mm and 320.940 mm and every landmark differs."),
        "variant": (
            "FORM v2. Gary selected it on 2026-09-15 and rejected SKIN v2 as a "
            "production input, because the source carries no forearm skin "
            "beneath the cuff. Choosing FORM does NOT waive the "
            "separate-component requirement -- see "
            "contracts/arm/lord-z-arm-component-separation.json."),
        "camera_invariants": (
            "orthographic, cardinal about the ARM axis (every view "
            "perpendicular to it, opposites true), scale 0.429968067 m, "
            "1400x1400, background RGB(128,128,128), Workbench STUDIO. "
            "Centred by translation only; cropping would have changed the "
            "millimetres per pixel."),
        # THE CANONICAL PROOF COMES FROM THE EXISTING INSTRUMENT, which
        # re-hashes the excluded image on disk. `campaign_refs` refuses
        # a pack that cannot make it, and hand-writing the entry would
        # satisfy the check while proving nothing.
        "excluded_views_proven_absent": excluded_proof(repo_root),
        "rejected_variant_proven_absent": {
            "what": "the SKIN v2 view set, rejected by Gary as a production "
                    "input on 2026-09-15",
            "preserved_at": "docs/r14/reference-proposals/"
                            "lord-z-arm-inputs-v2/skin/",
            "appears_as_any_view_source": False,
            "digests_sent": sorted(v["sha256"] for v in views),
        },
    }
    (out_dir / "arm_form_pack.json").write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n")
    return document
