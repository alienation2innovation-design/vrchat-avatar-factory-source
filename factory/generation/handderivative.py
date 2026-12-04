"""The submission pack: the approved panels with the furniture removed.

WHY A SECOND BUILDER RATHER THAN A CHANGE TO THE FIRST.
`handreference.build_pack` produces the bytes the rejected attempt
actually sent, and their digests are in the ledger. Those bytes are
evidence and must keep reproducing exactly, so this wraps that builder
and post-processes its output into NEW files. Both packs exist; neither
overwrites the other.

WHAT IT REPAIRS, measured on all four panels of the original pack:

1. FURNITURE HIDDEN UNDER TRANSPARENT ALPHA -- 240 / 578 / 840 / 636
   pixels of caption text, border rule and plate sitting in the RGB
   channels beneath alpha=0, including the literal strings "RTER" and
   "PALM".

   PROPER ALPHA COMPOSITING HIDES THEM COMPLETELY, and an earlier
   wording here saying a consumer that FLATTENS would see them was
   wrong. src-over is out = src.rgb*a + dst.rgb*(1-a), so at a=0 the
   hidden RGB contributes EXACTLY ZERO. Measured over white on all four
   panels: 0 of 240 / 578 / 840 / 636 ink pixels survive.

   What CAN expose them is DISCARDING OR IGNORING the alpha channel --
   reading the RGB planes alone, or converting to RGB without
   compositing. Measured the same way, every ink pixel is reproduced
   exactly. Whether Meshy does that is UNKNOWN and untested here.

   Every transparent pixel is reset to a flat white plate; subject
   colour is then carried three pixels outward so the feathered rim has
   something of the hand to composite against.

2. A HARD BINARY CUT -- ZERO partial-alpha pixels against ~2,100
   boundary pixels per panel, which is what makes the edges read as
   ragged. A one-pixel feather is added.

NEITHER DEFECT IS ESTABLISHED AS THE CAUSE of the rejected hand. They
are input hygiene, repaired because they are real and cheap to repair.
The provider's alpha handling is untested and the cause of the rejected
result remains UNPROVEN.

THE APPROVED APPEARANCE CANNOT MOVE. Every opaque pixel keeps its exact
RGB and stays fully opaque, and the feather is added OUTSIDE the
existing silhouette, so the subject is bit-identical and the outline can
only gain a soft rim -- never lose a pixel. Asserted per view in the
returned pack and by `tests/unit/generation_reference/test_hand_view_derivatives.py`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from factory.generation.handreference import (
    HAND_PACK_VERSION, build_pack, write_rgba_png)
from factory.rc1.pngio import read_png

__all__ = ["build_submission_pack", "SUBMISSION_PACK_VERSION",
           "BLEED_PX", "FEATHER_PX", "PLATE", "INK_LUM"]

SUBMISSION_PACK_VERSION = "af-hand-submission-pack-0.1.0"

#: Pixels of subject colour carried past the silhouette. Enough that a
#: consumer which DISCARDS alpha sees a halo instead of a hard ring;
#: small enough that it cannot invent anatomy. A consumer that
#: composites properly never sees this region at all.
BLEED_PX = 3

#: Width of the feathered rim, added OUTSIDE the silhouette.
FEATHER_PX = 1

#: The flat plate every transparent pixel becomes. White, because a
#: consumer that DISCARDS alpha and lands the image on a white ground
#: then sees nothing at all. The point is not the colour; it is that
#: the field is FLAT and carries no typography, whatever is done with
#: the alpha channel.
PLATE = 255

#: Mean RGB below this is "ink": caption glyphs and border rules.
INK_LUM = 120

_NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _shift(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """A 4-neighbour shift that does not wrap.

    `np.roll` wraps, and a wrapped row would drag colour from one edge
    of the canvas to the other -- which on these crops means the cuff
    bleeding into the fingertips.
    """
    out = np.roll(mask, (dy, dx), axis=(0, 1))
    if dy == 1:
        out[0, :] = False
    elif dy == -1:
        out[-1, :] = False
    if dx == 1:
        out[:, 0] = False
    elif dx == -1:
        out[:, -1] = False
    return out


def _grow(mask: np.ndarray, rounds: int) -> np.ndarray:
    ring = mask.copy()
    for _ in range(rounds):
        grown = ring.copy()
        for dy, dx in _NEIGHBOURS:
            grown |= _shift(ring, dy, dx)
        ring = grown
    return ring


def _edge_extend(rgb: np.ndarray, solid: np.ndarray,
                 rounds: int) -> np.ndarray:
    """Carry subject colour outward one ring at a time.

    A plain dilation, deliberately, and not an inpaint: an inpaint
    invents plausible content, and inventing content is the one thing a
    reference image for a 3D reconstructor must never do.
    """
    out = rgb.astype(np.float32).copy()
    known = solid.copy()
    for _ in range(rounds):
        if known.all():
            break
        acc = np.zeros_like(out)
        cnt = np.zeros(known.shape, dtype=np.float32)
        for dy, dx in _NEIGHBOURS:
            shifted_known = _shift(known, dy, dx)
            acc += np.roll(out, (dy, dx), axis=(0, 1)) \
                * shifted_known[:, :, None]
            cnt += shifted_known
        fill = (~known) & (cnt > 0)
        out[fill] = acc[fill] / cnt[fill][:, None]
        known |= fill
    return out


def _feather(solid: np.ndarray, width: int) -> np.ndarray:
    """255 on the subject, ramping down just outside it. GROWS ONLY."""
    alpha = np.where(solid, 255.0, 0.0)
    ring = solid.copy()
    for step in range(1, width + 1):
        grown = ring.copy()
        for dy, dx in _NEIGHBOURS:
            grown |= _shift(ring, dy, dx)
        alpha[grown & ~ring] = 255.0 * (1.0 - step / (width + 1.0))
        ring = grown
    return alpha


def derive_view(source: Path, target: Path) -> dict:
    """Write one submission derivative; return what measurably changed."""
    image = read_png(source)
    if image.ndim != 3 or image.shape[2] != 4:
        raise ValueError(f"{source.name} has no alpha channel to honour")

    rgb = image[:, :, :3]
    alpha = image[:, :, 3]
    solid = alpha > 127
    clear = alpha == 0
    ink_before = int((rgb[clear].mean(axis=1) < INK_LUM).sum())

    # THE FLAT PLATE COMES FIRST, and it is the half that removes the
    # caption. An edge-extend alone reaches only BLEED_PX, so "RTER"
    # and the border survive out where they actually live -- while the
    # bled nails and cuff make a naive dark-pixel count report the
    # repair going backwards. Measured that way once: 240 -> 3,816.
    filled = np.full(rgb.shape, float(PLATE), dtype=np.float32)
    bled = _edge_extend(rgb, solid, BLEED_PX)
    reach = _grow(solid, BLEED_PX) & ~solid
    filled[reach] = bled[reach]

    # RESTORED BIT-FOR-BIT. `_edge_extend` averages, and an average that
    # touched a subject pixel would quietly restyle the approved
    # appearance, so the original RGB is written back rather than
    # trusted not to have moved.
    filled[solid] = rgb[solid].astype(np.float32)
    out_alpha = np.maximum(_feather(solid, FEATHER_PX),
                           np.where(solid, 255.0, 0.0))

    out_rgb = np.rint(filled).astype(np.uint8)
    out_a = np.rint(out_alpha).astype(np.uint8)
    write_rgba_png(target, out_rgb, out_a)

    out_clear = out_a == 0
    was_ink = clear & (rgb.mean(axis=2) < INK_LUM)
    unchanged = (out_rgb == rgb).all(axis=2)
    return {
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "bytes": target.stat().st_size,
        "size": [int(out_rgb.shape[1]), int(out_rgb.shape[0])],
        "channels": 4,
        "subject_pixels": int(solid.sum()),
        "subject_rgb_identical": bool((out_rgb[solid] == rgb[solid]).all()),
        "subject_fully_opaque": bool((out_a[solid] == 255).all()),
        "hidden_ink_before": ink_before,
        "hidden_ink_surviving": int((was_ink & unchanged & out_clear).sum()),
        "flat_plate_px": int((out_rgb[out_clear] == PLATE).all(axis=1).sum()),
        "transparent_px": int(out_clear.sum()),
        "feathered_rim_px": int(((out_a > 0) & (out_a < 255)).sum()),
        "alpha_coverage": round(float((out_a > 127).sum())
                                / float(out_a.size), 6),
    }


def build_submission_pack(out_dir, *, repo_root=None) -> dict:
    """The pack a NEW attempt sends. Deterministic, like its source.

    Signature-compatible with `handreference.build_pack`, so a campaign
    names it in `reference.pack_builder` and nothing else changes.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_dir = out_dir / "_source"
    base = build_pack(base_dir, repo_root=repo_root)

    views = []
    for entry in base["views"]:
        name = str(entry["view"])
        source = base_dir / str(entry["outputs"]["rgba"]["path"])
        target = out_dir / f"{name}.png"
        measured = derive_view(source, target)

        derived = dict(entry)
        derived.update({
            "path": target.name,
            "sha256": measured["sha256"],
            "bytes": measured["bytes"],
            "size": measured["size"],
            "alpha_coverage": measured["alpha_coverage"],
            "outputs": {"rgba": {
                "path": target.name,
                "sha256": measured["sha256"],
                "bytes": measured["bytes"],
                "size": measured["size"],
                "channels": 4,
            }},
            "alpha_cut": True,
            "alpha_cut_reason": (
                "inherited from the approved cut, then repaired: the RGB "
                "under transparent alpha is a flat plate instead of "
                "caption text and border rules, and the hard binary "
                "boundary carries a one-pixel feather"),
            "derived_from": {
                "path": f"{name}.png",
                "sha256": measured["source_sha256"],
                "builder": "factory.generation.handreference:build_pack",
            },
            "repair": measured,
        })
        views.append(derived)

    document = {
        "schema": "af-hand-submission-pack/1",
        "version": SUBMISSION_PACK_VERSION,
        "derived_from_version": HAND_PACK_VERSION,
        "what": ("the approved panels with the furniture removed from "
                 "beneath their alpha and the hard cut feathered. The "
                 "SUBJECT is bit-identical to the approved cut."),
        "appearance": (
            "PRESERVED BY CONSTRUCTION AND VERIFIED PER VIEW: every "
            "opaque pixel keeps its exact RGB and stays fully opaque, "
            "and the feather is added OUTSIDE the silhouette, so the "
            "outline can only gain a soft rim and never lose a pixel."),
        "source": base["source"],
        "sheet": base["sheet"],
        "excluded_views_proven_absent": base["excluded_views_proven_absent"],
        "ordered_view_ids": list(base["ordered_view_ids"]),
        "views": views,
        "views_by_id": {str(v["view"]): v for v in views},
        "bleed_px": BLEED_PX,
        "feather_px": FEATHER_PX,
        "plate": PLATE,
    }
    (out_dir / "hand_submission_pack.json").write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n")
    return document
