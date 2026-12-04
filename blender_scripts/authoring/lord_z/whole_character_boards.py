"""The whole-character board: one definition, two uses. Pure.

A diagnostic board is a SUBSET of the checkpoint -- same cameras, same
row shape -- so the two cannot drift apart. If a view looks right in a
diagnostic and wrong at the checkpoint, that is the model changing and
not the camera.

Neither carries a verdict, and neither can claim anyone saw it.
`review_packet.packet_spec` refuses the decision keys by name, and
`shown_to_gary` is refused alongside them.

WHAT THIS MODULE DOES NOT DECIDE. It says which rows a board must have.
Whether those rows were actually produced, with the right subjects,
through matching cameras, is `factory/qa/boardevidence.py`, which reads
the bytes. A row here is a requirement, not evidence.
"""
from __future__ import annotations

from blender_scripts.authoring.lord_z import review_packet

PACKET_SCHEMA = "af-lord-z-whole-character-packet/1"

#: Gary's eight, 2026-09-17. Order matches the foundation's ring.
CANONICAL_CAMERAS = ("front", "back", "profile-left", "profile-right",
                     "three-quarter-front-left", "three-quarter-front-right",
                     "three-quarter-rear-left", "three-quarter-rear-right")

#: The minimum a diagnostic shows. Front and one three-quarter.
DIAGNOSTIC_CAMERAS = ("front", "three-quarter-front-left")

TREATMENTS = ("clay", "textured", "wireframe")

#: Every row carries BOTH, on the same camera. A row with one subject is
#: not a comparison.
SUBJECTS = ("meshy-target", "candidate")

KINDS = ("diagnostic", "checkpoint")


def _rows(candidate_id: str, cameras, treatments) -> list:
    rows = []
    for camera_id in cameras:
        for treatment in treatments:
            rows.append({
                "candidate_id": str(candidate_id),
                "camera_id": camera_id,
                "treatment": treatment,
                "scope": "whole-character",
                "subjects": SUBJECTS,
                "path": f"review/{candidate_id}-{camera_id}-{treatment}.png",
            })
    return rows


def diagnostic_boards(candidate_id: str, cameras=None,
                      treatments=("textured",)) -> list:
    """Rows that materially explain a measurement.

    A diagnostic may SELECT cameras from the canonical set. It may not
    invent one: a camera outside the ring has no matching checkpoint
    view, so nothing later could be compared against it.
    """
    chosen = tuple(cameras) if cameras is not None else DIAGNOSTIC_CAMERAS
    unknown = [c for c in chosen if c not in CANONICAL_CAMERAS]
    if unknown:
        raise review_packet.PacketError(
            f"{unknown} are not canonical cameras; a diagnostic selects "
            f"from {list(CANONICAL_CAMERAS)} and never invents a view")
    bad = [t for t in treatments if t not in TREATMENTS]
    if bad:
        raise review_packet.PacketError(
            f"{bad} are not treatments; choose from {list(TREATMENTS)}")
    return _rows(candidate_id, chosen, tuple(treatments))


def checkpoint_boards(candidate_id: str) -> list:
    """All eight cameras, all three treatments: the binding checkpoint."""
    return _rows(candidate_id, CANONICAL_CAMERAS, TREATMENTS)


def packet_spec(*, candidate_id, defect_id, changed, remains, boards,
                kind: str, **extra) -> dict:
    if kind not in KINDS:
        raise review_packet.PacketError(
            f"a whole-character packet is {' or '.join(KINDS)}, not {kind!r}")
    cameras = (DIAGNOSTIC_CAMERAS if kind == "diagnostic"
               else CANONICAL_CAMERAS)
    treatments = ("textured",) if kind == "diagnostic" else TREATMENTS
    packet = review_packet.packet_spec(
        schema=PACKET_SCHEMA, cameras=cameras, treatments=treatments,
        candidate_id=candidate_id, defect_id=defect_id, changed=changed,
        remains=remains, boards=boards, **extra)
    packet["kind"] = kind
    packet["binding"] = (kind == "checkpoint")
    packet["approves"] = (
        "NOTHING" if kind == "diagnostic"
        else "nothing until Gary records the console ceremony")
    return packet
