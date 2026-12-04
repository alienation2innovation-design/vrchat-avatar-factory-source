"""Hand landmark contract + record validation for AF-R14 W1.

This package deliberately does not measure anything. It defines the
five-digit hand landmark vocabulary and refuses records that try to
smuggle in substitution, undeclared mirroring, or landmarks borrowed
from another mesh.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CONTRACT_SCHEMA = "af-hand-landmark-contract/1"
RECORD_SCHEMA = "af-hand-landmark-record/1"

SIDES = ("Left", "Right")
DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")
THUMB_JOINTS = ("CMC", "MCP", "IP", "TIP")
FINGER_JOINTS = ("MCP", "PIP", "DIP", "TIP")
PROVENANCE = ("MEASURED", "DERIVED", "AUTHORED")
WRIST_SOURCE_KINDS = ("ANATOMY", "COSTUME_BOUNDARY")

SURFACE_REGIONS = (
    "palm",
    "thenar",
    "hypothenar",
    "web_thumb_index",
    "web_index_middle",
    "web_middle_ring",
    "web_ring_little",
)
PAD_SURFACES = ("pad_thumb", "pad_index", "pad_middle", "pad_ring", "pad_little")

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class HandMapError(ValueError):
    """A hand landmark contract or record cannot be trusted."""

    def __init__(self, message: str, *, problems: list[str] | None = None):
        super().__init__(message)
        self.problems = list(problems or [])


@dataclass(frozen=True)
class HandLandmarkContract:
    """Parsed hand landmark contract."""

    data: dict[str, Any]
    path: str | None = None

    @property
    def contract_id(self) -> str:
        return str(self.data.get("contract_id", ""))

    @property
    def digit_joints(self) -> dict[str, tuple[str, ...]]:
        joints = self.data.get("digits", {}).get("joints", {})
        return {name: tuple(joints.get(name, ())) for name in DIGITS}

    def required_landmark_ids(self, side: str) -> tuple[str, ...]:
        _require_side(side)
        out: list[str] = []
        for digit in DIGITS:
            for joint in self.digit_joints[digit]:
                out.append(f"{side}.digit.{digit}.{joint}")
        for surface in SURFACE_REGIONS:
            out.append(f"{side}.surface.{surface}")
        for pad in PAD_SURFACES:
            out.append(f"{side}.surface.{pad}")
        out.append(f"{side}.wrist.attachment_ring")
        return tuple(out)


def contract_path(repo_root: str | Path, contract_id: str = "zyvrax-hand-5") -> Path:
    return Path(repo_root) / "contracts" / "hand-landmarks" / f"{contract_id}.json"


def load_contract(path: str | Path) -> HandLandmarkContract:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    problems = validate_contract(data)
    if problems:
        raise HandMapError("hand landmark contract is invalid", problems=problems)
    return HandLandmarkContract(data=data, path=str(path))


def validate_contract(doc: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    required = (
        "schema",
        "contract_id",
        "avatar_id",
        "units",
        "frame",
        "digits",
        "surfaces",
        "wrist_interface",
        "landmark_requirements",
    )
    for key in required:
        if key not in doc:
            problems.append(f"missing required key {key!r}")

    if doc.get("schema") != CONTRACT_SCHEMA:
        problems.append(f"schema must be {CONTRACT_SCHEMA!r}")
    if doc.get("units") != "metres":
        problems.append("units must be 'metres'")

    frame = doc.get("frame", {})
    axes = frame.get("axes", {})
    expected_axes = {"x": "+character-left", "y": "-forward", "z": "+up"}
    if axes != expected_axes:
        problems.append(
            "frame.axes must declare +X character-left, -Y forward, +Z up"
        )
    if frame.get("s0_pre_translation_may_mix_with_rig") is not False:
        problems.append("frame.s0_pre_translation_may_mix_with_rig must be false")

    digits = doc.get("digits", {})
    if tuple(digits.get("order", ())) != DIGITS:
        problems.append(f"digits.order must be exactly {list(DIGITS)}")
    joints = digits.get("joints", {})
    for digit in DIGITS:
        expect = THUMB_JOINTS if digit == "Thumb" else FINGER_JOINTS
        got = tuple(joints.get(digit, ()))
        if got != expect:
            problems.append(f"digits.joints.{digit} must be exactly {list(expect)}")

    surfaces = doc.get("surfaces", {})
    regions = tuple(surfaces.get("regions", ()))
    if set(regions) != set(SURFACE_REGIONS):
        problems.append(
            f"surfaces.regions must contain exactly {list(SURFACE_REGIONS)}"
        )
    pad_rows = surfaces.get("pads", [])
    if not isinstance(pad_rows, list):
        problems.append("surfaces.pads must be an array")
    else:
        names = [row.get("name") for row in pad_rows if isinstance(row, dict)]
        if set(names) != set(PAD_SURFACES):
            problems.append(f"surfaces.pads must declare {list(PAD_SURFACES)}")
        for row in pad_rows:
            if not isinstance(row, dict):
                problems.append("surfaces.pads entries must be objects")
                continue
            if row.get("requires_contact_normal") is not True:
                problems.append(
                    f"surfaces.pads.{row.get('name')}.requires_contact_normal "
                    "must be true"
                )

    wrist = doc.get("wrist_interface", {})
    if tuple(wrist.get("source_kinds", ())) != WRIST_SOURCE_KINDS:
        problems.append(
            f"wrist_interface.source_kinds must be exactly {list(WRIST_SOURCE_KINDS)}"
        )

    req = doc.get("landmark_requirements", {})
    if tuple(req.get("provenance", ())) != PROVENANCE:
        problems.append(
            f"landmark_requirements.provenance must be exactly {list(PROVENANCE)}"
        )
    confidence = req.get("confidence", {})
    if confidence.get("min") != 0.0 or confidence.get("max") != 1.0:
        problems.append("landmark_requirements.confidence must be min=0.0 max=1.0")
    return problems


def validate_record(
    doc: dict[str, Any], contract: HandLandmarkContract
) -> list[str]:
    """Return all record validation problems at once."""
    problems: list[str] = []
    if doc.get("schema") != RECORD_SCHEMA:
        problems.append(f"schema must be {RECORD_SCHEMA!r}")

    subject = doc.get("subject", {})
    subject_digest = str(subject.get("mesh_sha256", ""))
    if not SHA256_RE.match(subject_digest):
        problems.append("subject.mesh_sha256 must be a 64-char lowercase sha256")

    mirrored = bool(doc.get("mirrored", False))
    bilateral_requirement = doc.get("bilateral_requirement")
    if not isinstance(bilateral_requirement, bool):
        problems.append("bilateral_requirement must be true or false")
    elif mirrored and bilateral_requirement:
        problems.append(
            "mirrored:true may not satisfy a bilateral requirement; "
            "set bilateral_requirement:false"
        )

    sides = doc.get("sides", {})
    if not isinstance(sides, dict):
        return problems + ["sides must be an object with Left and Right keys"]

    for side in SIDES:
        side_block = sides.get(side)
        at = f"sides.{side}"
        if not isinstance(side_block, dict):
            problems.append(f"{at} must be an object")
            continue
        rows = side_block.get("landmarks")
        if not isinstance(rows, list):
            problems.append(f"{at}.landmarks must be an array")
            continue

        required_ids = set(contract.required_landmark_ids(side))
        seen_ids: set[str] = set()
        for i, row in enumerate(rows):
            row_at = f"{at}.landmarks[{i}]"
            if not isinstance(row, dict):
                problems.append(f"{row_at} must be an object")
                continue
            lid = str(row.get("id", ""))
            if not lid:
                problems.append(f"{row_at}.id is required")
                continue
            if lid in seen_ids:
                problems.append(f"{row_at}.id {lid!r} is duplicated for {side}")
            seen_ids.add(lid)

            if row.get("substituted") is True:
                problems.append(
                    f"{lid}: substituted:true is forbidden; extraction must fail loudly"
                )

            if row.get("mirrored_from") and not mirrored:
                problems.append(
                    f"{lid}: mirrored_from is present but record.mirrored is not true"
                )

            if "borrowed_vertex_index" in row or "borrowed_vertex_indices" in row:
                problems.append(
                    f"{lid}: borrowed vertex indices are forbidden for hand landmarks"
                )

            provenance = row.get("provenance")
            if provenance not in PROVENANCE:
                problems.append(
                    f"{lid}: provenance must be one of {list(PROVENANCE)}, "
                    f"got {provenance!r}"
                )
            confidence = row.get("confidence")
            if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
                problems.append(f"{lid}: confidence must be numeric in [0,1]")
            elif not 0.0 <= float(confidence) <= 1.0:
                problems.append(f"{lid}: confidence must be in [0,1], got {confidence}")

            if provenance == "MEASURED":
                source_digest = row.get("source_mesh_sha256")
                if source_digest != subject_digest:
                    problems.append(
                        f"{lid}: MEASURED landmarks must cite subject mesh "
                        "digest exactly"
                    )

            kind = row.get("kind")
            if kind == "digit_joint":
                _validate_digit_joint(row, lid, problems)
            elif kind == "surface":
                _validate_surface(row, lid, problems)
            elif kind == "wrist_interface":
                _validate_wrist(row, lid, problems)
            else:
                problems.append(
                    f"{lid}: kind must be one of digit_joint, surface, "
                    f"wrist_interface, got {kind!r}"
                )

        missing = sorted(required_ids - seen_ids)
        if missing:
            problems.append(
                f"{at}: missing {len(missing)} required landmark(s), e.g. "
                f"{missing[:3]}"
            )
    return problems


def require_valid_record(doc: dict[str, Any], contract: HandLandmarkContract) -> dict[str, Any]:
    problems = validate_record(doc, contract)
    if problems:
        raise HandMapError("hand landmark record is invalid", problems=problems)
    return doc


def _validate_digit_joint(row: dict[str, Any], lid: str, problems: list[str]) -> None:
    digit = row.get("digit")
    joint = row.get("joint")
    if digit not in DIGITS:
        problems.append(f"{lid}: unknown digit {digit!r}")
    if digit == "Thumb" and joint == "PIP":
        problems.append(f"{lid}: thumb may not declare PIP; valid joints are {list(THUMB_JOINTS)}")
    expected = THUMB_JOINTS if digit == "Thumb" else FINGER_JOINTS
    if joint not in expected:
        problems.append(
            f"{lid}: joint {joint!r} is invalid for {digit!r}; expected {list(expected)}"
        )
    _validate_vec3(row.get("position_m"), f"{lid}.position_m", problems)


def _validate_surface(row: dict[str, Any], lid: str, problems: list[str]) -> None:
    surface = row.get("surface")
    allowed = set(SURFACE_REGIONS) | set(PAD_SURFACES)
    if surface not in allowed:
        problems.append(f"{lid}: unknown surface {surface!r}")
    _validate_vec3(row.get("position_m"), f"{lid}.position_m", problems)
    if surface in PAD_SURFACES:
        _validate_vec3(row.get("contact_normal"), f"{lid}.contact_normal", problems)


def _validate_wrist(row: dict[str, Any], lid: str, problems: list[str]) -> None:
    source_kind = row.get("source_kind")
    if source_kind not in WRIST_SOURCE_KINDS:
        problems.append(
            f"{lid}: source_kind must be one of {list(WRIST_SOURCE_KINDS)}, "
            f"got {source_kind!r}"
        )
    if source_kind == "COSTUME_BOUNDARY" and row.get("anatomical_provenance") is True:
        problems.append(
            f"{lid}: cuff-sourced wrist interface may not claim anatomical "
            "provenance"
        )
    _validate_vec3(row.get("position_m"), f"{lid}.position_m", problems)


def _validate_vec3(value: Any, path: str, problems: list[str]) -> None:
    if not isinstance(value, list) or len(value) != 3:
        problems.append(f"{path} must be a 3-vector list")
        return
    for i, coord in enumerate(value):
        if not isinstance(coord, (int, float)) or isinstance(coord, bool):
            problems.append(f"{path}[{i}] must be numeric")


def _require_side(side: str) -> None:
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
