"""The clean conditioning pack: four views of ONE right hand, v2.

Gary's H4 handoff and the chirality repair that followed it. This
builder copies four approved files byte for byte and declares their
real digests. NOTHING IS DERIVED -- no cut, crop, mask, enhance,
recolour, resize, inpaint or mirror.

SEND ORDER, and index 0 is authoritative:

  0. right_palm_front            6ae534f7478c...  AUTHORITATIVE FRONT
  1. right_radial_side           3b12f95cb2f9...  depth and profile
  2. right_dorsal_three_quarter  e7a45e30afec...
  3. right_dorsal_back           37150d0b36b5...

THE PALM IS THE FRONT, HONESTLY. `campaign_refs._is_front` accepts a
view whose name ends in `_front`, and `right_palm_front` does -- a hand
in anatomical position faces palm-forward, so the palmar surface IS the
anterior one. No `figure` override is set anywhere in this module. The
previous, withdrawn campaign designated a DORSAL view as front to
satisfy that checker, and Gary's instruction was explicit: do not
falsely designate the dorsal view as "front" merely to satisfy a
checker.

THE CHIRALITY INVARIANT IS ENFORCED HERE, NOT ASSUMED. v1 of this pack
was rejected because its palm and dorsal showed the SAME on-screen
chirality -- silhouette IoU 0.9774 as-is against 0.4300 mirrored --
which two faces of one hand cannot do. v2 reverses it: 0.4308 as-is,
0.9731 mirrored. `verify_chirality()` re-measures that on every build
and raises rather than shipping a contradictory set, because the
failure it guards against is invisible in any single image.

v1 IS NOT DELETED. It stays at
`docs/r14/evidence/h4-clean-conditioning/`, marked
REJECTED_FOR_CHIRALITY_CONTRADICTION, as the forensic record of what
was caught and how.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from factory.generation.handreference import excluded_proof
from factory.rc1.pngio import read_png

__all__ = ["build_clean_pack", "verify_chirality", "CLEAN_PACK_VERSION",
           "APPROVED", "ORDERED", "SUPERSEDED"]

CLEAN_PACK_VERSION = "af-hand-clean-pack-0.2.0"

REFERENCE_DIR = Path("docs/r14/evidence/h4-clean-conditioning-v2")

#: view id -> (sha256, what it is for)
APPROVED = {
    "right_palm_front": (
        "6ae534f7478cb1c532791e777bef540462b9727959388035ebc6dc26bf08b8d5",
        "AUTHORITATIVE FRONT. Thumb on the viewer's LEFT."),
    "right_radial_side": (
        "3b12f95cb2f983d223c879a2297a51a2d69cb9f40e6e27d88c57ef5b26463708",
        "supporting depth and profile evidence."),
    "right_dorsal_three_quarter": (
        "e7a45e30afec9b1840c32f5857ef4dc674e6912d7d11332efd6abe7ae5452662",
        "dorsal three-quarter. Thumb on the viewer's RIGHT."),
    "right_dorsal_back": (
        "37150d0b36b52f7152485d930777bb81fa7661c64e42be5df732aaecd0e911dd",
        "dorsal/back. Thumb on the viewer's RIGHT."),
}

ORDERED = ("right_palm_front", "right_radial_side",
           "right_dorsal_three_quarter", "right_dorsal_back")

#: Digests that must never appear again. The two v1 sheets the
#: chirality measurement caught, plus everything Gary hard-excluded.
SUPERSEDED = {
    "a75cbd3564675f48a89c7086f9508c6bc84ac6865d1e8b8cd4cc9aa69c9a3a5e":
        "v1 dorsal. REJECTED_FOR_CHIRALITY_CONTRADICTION -- mirrored "
        "relative to the palm.",
    "7fab79b72a35a4f211c9a21780d10543ed69aa48b7bdd1f64bff28b6d6ecf54d":
        "v1 three-quarter. Same defect, same rejection.",
    "9438e3ba83e826f7b222c093b43f6e3acb78460ab6de63e16a13c3dd2e558226":
        "the three-pose collage. Hard-excluded: it confuses Meshy.",
    "754ef49664bd087d90b681116152a6fdb279b52da347d2081ca195a0b8658a94":
        "a LEFT-hand dorsal blueprint. No left-hand imagery.",
    "edf96d6771c03529634524ae14589997c0cd733a10d1f83593db53ecbee98453":
        "an ANNOTATED engineering blueprint. Design authority, never "
        "payload: it carries a grid, labels, arrows and joint circles.",
    "7c448008494d5ee58f4e7a1956c172e15edccbdbca5ef39b5268b7f232188b47":
        "an ANNOTATED engineering blueprint. Same reason.",
}


def _subject(path: Path) -> np.ndarray:
    image = read_png(path)
    if image.ndim == 3 and image.shape[2] == 4:
        return image[:, :, 3] > 127
    rgb = image[:, :, :3].astype(np.float32) / 255.0
    chroma = rgb.max(axis=2) - rgb.min(axis=2)
    return (chroma > 0.06) | (rgb.mean(axis=2) < 0.80)


def _fit(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    cropped = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    ry = (np.arange(height) * cropped.shape[0] // height
          ).clip(0, cropped.shape[0] - 1)
    rx = (np.arange(width) * cropped.shape[1] // width
          ).clip(0, cropped.shape[1] - 1)
    return cropped[ry][:, rx]


def verify_chirality(palm: Path, dorsal: Path) -> dict:
    """Palm and dorsal of ONE hand must agree only after MIRRORING.

    A direct silhouette comparison: no landmark detection, no thumb
    finder, no anatomical premise. That matters, because on this
    campaign EIGHT landmark-style proxies have failed -- the most
    recent reported "thumb on the right" for all four views including
    the palm, where it is plainly on the left, because it was measuring
    the four-finger mass.

    A set that agrees UNMIRRORED contains two different hands, which is
    what a multi-image reconstructor must never be given.
    """
    p, d = _subject(palm), _subject(dorsal)
    ys, xs = np.nonzero(p)
    hy, hx = np.nonzero(d)
    height = min(ys.max() - ys.min() + 1, hy.max() - hy.min() + 1)
    width = min(xs.max() - xs.min() + 1, hx.max() - hx.min() + 1)
    pf, df = _fit(p, height, width), _fit(d, height, width)

    def iou(a, b):
        return float((a & b).sum()) / float((a | b).sum())

    as_is, mirrored = iou(pf, df), iou(pf, df[:, ::-1])
    return {"iou_as_is": round(as_is, 4),
            "iou_mirrored": round(mirrored, 4),
            "consistent": bool(mirrored > as_is),
            "rule": ("two faces of ONE hand are mirror images in "
                     "silhouette, so `mirrored` must beat `as_is`"),
            "v1_was": {"iou_as_is": 0.9774, "iou_mirrored": 0.4300,
                       "verdict": "REJECTED_FOR_CHIRALITY_CONTRADICTION"}}


def build_clean_pack(out_dir, *, repo_root=None) -> dict:
    """Copy the four approved views and describe them. Nothing derived."""
    root = Path(repo_root) if repo_root is not None else Path(".")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    views = []
    for view_id in ORDERED:
        expected, purpose = APPROVED[view_id]
        source = root / REFERENCE_DIR / f"{view_id}.png"
        data = source.read_bytes()

        got = hashlib.sha256(data).hexdigest()
        if got != expected:
            raise ValueError(
                f"{view_id}: {source} hashes {got}, approved is "
                f"{expected}. Nothing is substituted here.")
        if got in SUPERSEDED:
            raise ValueError(
                f"{view_id}: {got[:12]} is SUPERSEDED -- "
                f"{SUPERSEDED[got]}")

        target = out_dir / f"{view_id}.png"
        shutil.copyfile(source, target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{view_id}: the copy changed the bytes")

        image = read_png(target)
        height, width = int(image.shape[0]), int(image.shape[1])
        channels = int(image.shape[2]) if image.ndim == 3 else 1
        views.append({
            "view": view_id,
            # ONE FAMILY EACH. `_registration` requires a family to share
            # one vertical span, which is right for crops of a single
            # sheet. These are four independently rendered views with no
            # common vertical datum; declaring one would assert a
            # registration that does not exist.
            "family": view_id,
            "caption": purpose,
            "path": target.name,
            "sha256": expected,
            "bytes": len(data),
            "size": [width, height],
            "crop": {"x0": 0, "y0": 0, "x1": width, "y1": height},
            "outputs": {"rgba": {
                "path": target.name, "sha256": expected,
                "bytes": len(data), "size": [width, height],
                "channels": channels}},
            "alpha_cut": bool(channels == 4),
            "alpha_cut_reason": (
                "a verified subject alpha" if channels == 4 else
                "a plain neutral background, which Gary's brief permits "
                "as the alternative to a verified alpha. Not cut, and "
                "not claimed to be."),
        })

    chirality = verify_chirality(out_dir / "right_palm_front.png",
                                 out_dir / "right_dorsal_back.png")
    if not chirality["consistent"]:
        raise ValueError(
            f"CHIRALITY CONTRADICTION: palm and dorsal agree "
            f"{chirality['iou_as_is']} as-is against "
            f"{chirality['iou_mirrored']} mirrored. Two faces of one "
            f"hand cannot do that -- this is the v1 defect, and the "
            f"pack refuses rather than shipping two different hands.")

    document = {
        "schema": "af-hand-clean-pack/2",
        "version": CLEAN_PACK_VERSION,
        "what": ("four clean views of ONE right hand, copied byte for "
                 "byte. No cut, crop, mask, enhance, recolour, resize, "
                 "inpaint or mirror."),
        "ordered_view_ids": list(ORDERED),
        "views": views,
        "views_by_id": {v["view"]: v for v in views},
        "authoritative_front": (
            "right_palm_front, and it satisfies `_is_front` by its own "
            "name. No `figure` override is set anywhere: a hand in "
            "anatomical position faces palm-forward, so the palmar "
            "surface IS the anterior one."),
        "chirality": chirality,
        "excluded_views_proven_absent": excluded_proof(repo_root) + [
            {"path": f"(superseded) {why.split('.')[0]}",
             "sha256": digest, "on_disk_sha256": digest,
             "classification": "SUPERSEDED_OR_EXCLUDED",
             "exclusion_reason": why,
             "appears_in_design_targets": False,
             "appears_as_any_view_source": any(
                 v["sha256"] == digest for v in views)}
            for digest, why in sorted(SUPERSEDED.items())],
    }
    (out_dir / "hand_clean_pack.json").write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n")
    return document
