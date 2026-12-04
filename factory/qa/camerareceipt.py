"""Validate a render-diagnostic receipt before its camera specs are reused.

Gary's ruling 2026-09-21 (D13): the medallion writer accepted ANY JSON as
the source of its before/after camera specs. A receipt is evidence only
when it is the receipt its launch record attested, it was made on THIS
candidate against THIS target under the ruled lighting, and it carries
the approved diagnostic jewellery camera. Every clause here is a
refusal, never a note. Pure; no bpy.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from factory.qa import launchrecord

RECEIPT_SCHEMA = "af-lord-z-whole-character-board/1"
LAUNCH_SCHEMA = "af-lord-z-stage-launch/1"
ACTION = "render-diagnostic"
INSTRUMENT = ("whole_character_render", "2")
PROFILE = "BRIGHT_VIVID_REVIEW_V2"
EXPOSURE_EV = 1.5
#: The approved diagnostic jewellery close-up: fast_preview.CLOSE_UPS entry
#: ("jewellery", ("UpperChest", "Chest"), 3.4, (0.0, -1.0, 0.10)) at 85 mm.
JEWELLERY = {"bones": ["UpperChest", "Chest"], "focal_mm": 85.0, "reach": 3.4}


class CameraReceiptError(ValueError):
    """The receipt is not one the writer may take its cameras from."""


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_diagnostic_receipt(receipt_path, *, candidate_sha256: str, target_sha256: str,
                                candidate_object: str, views=("jewellery",)) -> dict:
    """Return `{"specs": {...}, "receipt_sha256": ..., "operation_id": ...}` or raise.

    Refuses: a receipt that does not hash to its launch record (edited or
    substituted), an unattested launch, the wrong schema/action/instrument,
    a checkpoint, a STALE receipt (made on another candidate), the wrong
    visual authority, any lighting other than BRIGHT_VIVID_REVIEW_V2 at
    +1.5 EV on every row, a candidate allow-list other than the one object,
    and a jewellery spec that is not the approved close-up.
    """
    receipt_path = Path(receipt_path)
    if not receipt_path.is_file():
        raise CameraReceiptError(f"no diagnostic receipt at {receipt_path}")
    sha = _sha(receipt_path)
    launch_path = receipt_path.with_name(receipt_path.name + ".launch.json")
    if not launch_path.is_file():
        raise CameraReceiptError(f"{receipt_path.name} has no sibling launch record; an unattested receipt is not evidence")
    launch = json.loads(launch_path.read_text(encoding="utf-8"))
    ok, why = launchrecord.attested(launch, sha)
    if not ok:
        raise CameraReceiptError(f"{why}: edited after the stage wrote it, not the record's own, or not attested")
    doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    problems = []
    if doc.get("schema") != RECEIPT_SCHEMA:
        problems.append(f"schema {doc.get('schema')!r}")
    if doc.get("action") != ACTION:
        problems.append(f"action {doc.get('action')!r} is not {ACTION}")
    if (doc.get("instrument"), str(doc.get("instrument_version"))) != INSTRUMENT:
        problems.append(f"instrument {doc.get('instrument')!r} v{doc.get('instrument_version')!r} is not {INSTRUMENT}")
    m = doc.get("manifest") or {}
    if m.get("kind") != "diagnostic":
        problems.append(f"manifest kind {m.get('kind')!r} is not 'diagnostic'")
    if m.get("candidate_sha256") != candidate_sha256:
        problems.append(f"STALE: the receipt was made on candidate {str(m.get('candidate_sha256'))[:12]}, not {candidate_sha256[:12]}")
    if (m.get("approved_visual_authority") or {}).get("sha256") != target_sha256:
        problems.append("the receipt's visual authority is not the approved target")
    lighting = m.get("lighting") or {}
    if lighting.get("setup") != PROFILE or lighting.get("profile") != PROFILE:
        problems.append(f"lighting {lighting.get('setup')!r}/{lighting.get('profile')!r} is not {PROFILE}")
    if lighting.get("exposure_ev") != EXPOSURE_EV:
        problems.append(f"exposure_ev {lighting.get('exposure_ev')!r} is not {EXPOSURE_EV}")
    rows = list(m.get("rows") or []) + list((m.get("diagnostic_only_views") or {}).get("rows") or [])
    if not rows:
        problems.append("the receipt has no rendered rows")
    for row in rows:
        for subj, s in (row.get("subjects") or {}).items():
            exp = ((s.get("camera") or {}).get("colour_management") or {}).get("exposure")
            if exp != EXPOSURE_EV:
                problems.append(f"row {row.get('camera_id')}/{subj} rendered at exposure {exp!r}, not {EXPOSURE_EV}")
    allow = ((m.get("subject_selection") or {}).get("candidate") or {}).get("allow_list")
    if allow != [candidate_object]:
        problems.append(f"candidate allow-list {allow!r} is not [{candidate_object!r}]")
    specs = (m.get("diagnostic_only_views") or {}).get("specs") or {}
    for view in views:
        spec = specs.get(view)
        if not isinstance(spec, dict):
            problems.append(f"no diagnostic-only spec for {view!r}")
            continue
        if view == "jewellery":
            got = {"bones": list(spec.get("bones") or []), "focal_mm": spec.get("focal_mm"), "reach": spec.get("reach")}
            if got != JEWELLERY:
                problems.append(f"the jewellery spec {got} is not the approved close-up {JEWELLERY}")
        for key in ("position_m", "look_at_m", "focal_mm"):
            if key not in spec:
                problems.append(f"spec {view!r} lacks {key}")
    if problems:
        raise CameraReceiptError("; ".join(problems))
    return {"specs": {v: specs[v] for v in views}, "receipt_path": str(receipt_path), "receipt_sha256": sha,
            "operation_id": doc.get("operation_id"), "candidate_sha256": candidate_sha256}
