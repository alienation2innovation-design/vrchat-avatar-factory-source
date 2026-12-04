"""Validation for the Lord Zyvrax garment/item mapping contract.

This lane defines a small, explicit contract format for components that were
historically fused into a single mesh. The validator refuses claims that would
misstate repository reality (for example, treating a colour class as an item).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "af-itemmap/0.1.0"
CHARACTER_ID = "lord-zyvrax"

CONSTRUCTION_CLASSES = {
    "SOFT_CLOTH",
    "RIGID_HARDWARE",
    "TOGGLEABLE",
    "FUSED_DECORATION",
}
IMPLEMENTATION_STATES = {
    "NOT_IMPLEMENTED",
    "MAPPED",
    "AUTHORED",
    "FITTED",
    "VERIFIED",
}

_COLOUR_CLASS_KIND = "lb_matclass"
_KAIRO_GUMBO_TOKENS = ("kairo", "gumbo")
_PHYSICS_TOKENS = ("physbone", "cloth", "simulation", "spring", "dynamic")
_WRIST_ABSENT_ANATOMY = "anatomical_wrist_radius"
_WRIST_ABSENT_BASIS = "contracts/reference/zyvrax-limb-authority.json:143"


def _error(path: str, message: str) -> dict[str, str]:
    return {"path": path, "message": message}


def load_contract(path: Path | str) -> dict[str, Any]:
    """Load one JSON contract document."""
    raw = Path(path).read_text(encoding="utf-8")
    return json.loads(raw)


def _validate_item(
    item: Any,
    index: int,
    *,
    character_id: str,
    repo_root: Path | None,
) -> list[dict[str, str]]:
    at = f"$.items[{index}]"
    problems: list[dict[str, str]] = []
    if not isinstance(item, dict):
        return [_error(at, "each item must be an object")]

    item_id = str(item.get("item_id", "")).strip()
    if not item_id:
        problems.append(_error(f"{at}.item_id", "item_id is required"))

    construction_class = item.get("construction_class")
    if construction_class not in CONSTRUCTION_CLASSES:
        problems.append(
            _error(
                f"{at}.construction_class",
                f"construction_class must be one of {sorted(CONSTRUCTION_CLASSES)}",
            )
        )

    implementation_state = item.get("implementation_state")
    if implementation_state not in IMPLEMENTATION_STATES:
        problems.append(
            _error(
                f"{at}.implementation_state",
                f"implementation_state must be one of {sorted(IMPLEMENTATION_STATES)}",
            )
        )

    panel_map = item.get("panel_map")
    if not isinstance(panel_map, list) or not panel_map:
        problems.append(_error(f"{at}.panel_map", "panel_map must be a non-empty array"))
    else:
        for panel_i, panel in enumerate(panel_map):
            panel_at = f"{at}.panel_map[{panel_i}]"
            if not isinstance(panel, dict):
                problems.append(_error(panel_at, "each panel entry must be an object"))
                continue
            panel_id = str(panel.get("panel_id", "")).strip()
            if not panel_id:
                problems.append(_error(f"{panel_at}.panel_id", "panel_id is required"))

    for seq_key in ("openings", "seam_boundaries"):
        seq = item.get(seq_key)
        if not isinstance(seq, list) or not seq:
            problems.append(_error(f"{at}.{seq_key}", f"{seq_key} must be a non-empty array"))

    attachment = item.get("attachment")
    if not isinstance(attachment, dict):
        problems.append(_error(f"{at}.attachment", "attachment must be an object"))
        attachment = {}
    mechanism = str(attachment.get("mechanism", ""))

    evidence = item.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        problems.append(_error(f"{at}.evidence", "evidence must be a non-empty array"))
        evidence = []

    evidence_kinds: list[str] = []
    for ev_i, ev in enumerate(evidence):
        ev_at = f"{at}.evidence[{ev_i}]"
        if not isinstance(ev, dict):
            problems.append(_error(ev_at, "each evidence row must be an object"))
            continue
        kind = str(ev.get("kind", "")).strip()
        source = str(ev.get("source", "")).strip()
        if not kind:
            problems.append(_error(f"{ev_at}.kind", "evidence.kind is required"))
        if not source:
            problems.append(_error(f"{ev_at}.source", "evidence.source is required"))
        evidence_kinds.append(kind)
        if character_id == CHARACTER_ID and source:
            source_l = source.lower()
            if any(token in source_l for token in _KAIRO_GUMBO_TOKENS):
                problems.append(
                    _error(
                        ev_at,
                        "Kairo/Gumbo design references are not Lord Z execution evidence",
                    )
                )

    # Rule 1: colour classes are allowed as supporting evidence, but not as the
    # only evidence proving that something is an item.
    if evidence_kinds and all(kind == _COLOUR_CLASS_KIND for kind in evidence_kinds):
        problems.append(
            _error(
                f"{at}.evidence",
                "an item cannot be justified only by lb_matclass colour classes",
            )
        )

    # Rule 2: if an item claims cloth physics, it must point at a live path.
    if construction_class == "SOFT_CLOTH":
        mechanism_l = mechanism.lower()
        claims_physics = any(token in mechanism_l for token in _PHYSICS_TOKENS)
        if claims_physics:
            implementation_path_raw = item.get("implementation_path", "")
            implementation_path = (
                implementation_path_raw.strip()
                if isinstance(implementation_path_raw, str)
                else ""
            )
            if not implementation_path:
                problems.append(
                    _error(
                        f"{at}.implementation_path",
                        "SOFT_CLOTH physics claims require implementation_path",
                    )
                )
            elif repo_root is not None:
                resolved = repo_root / implementation_path
                if not resolved.exists():
                    problems.append(
                        _error(
                            f"{at}.implementation_path",
                            "SOFT_CLOTH physics implementation_path does not exist",
                        )
                    )

    # Rule 4: a fused cuff cannot claim present wrist anatomy that is known absent.
    body_coverage = item.get("body_coverage")
    if not isinstance(body_coverage, dict):
        problems.append(_error(f"{at}.body_coverage", "body_coverage must be an object"))
        body_coverage = {}

    regions = body_coverage.get("regions")
    if not isinstance(regions, list) or not regions:
        problems.append(_error(f"{at}.body_coverage.regions", "regions must be a non-empty array"))
        regions = []
    regions_l = {str(region).strip().lower() for region in regions}

    anatomy_rows = body_coverage.get("anatomy_under_item")
    if not isinstance(anatomy_rows, list):
        problems.append(
            _error(
                f"{at}.body_coverage.anatomy_under_item",
                "anatomy_under_item must be an array",
            )
        )
        anatomy_rows = []

    wrist_row: dict[str, Any] | None = None
    for an_i, row in enumerate(anatomy_rows):
        row_at = f"{at}.body_coverage.anatomy_under_item[{an_i}]"
        if not isinstance(row, dict):
            problems.append(_error(row_at, "each anatomy row must be an object"))
            continue
        anatomy_id = str(row.get("anatomy_id", "")).strip()
        if not anatomy_id:
            problems.append(_error(f"{row_at}.anatomy_id", "anatomy_id is required"))
            continue
        if anatomy_id == _WRIST_ABSENT_ANATOMY:
            wrist_row = row

    if "wrist" in regions_l:
        if wrist_row is None:
            problems.append(
                _error(
                    f"{at}.body_coverage.anatomy_under_item",
                    "wrist coverage must explicitly declare anatomical_wrist_radius absence",
                )
            )
        else:
            if wrist_row.get("exists_under_item") is not False:
                problems.append(
                    _error(
                        f"{at}.body_coverage.anatomy_under_item",
                        "anatomical_wrist_radius is recorded absent under the fused cuff and "
                        "must be declared exists_under_item: false",
                    )
                )
            basis = str(wrist_row.get("absence_basis", "")).strip()
            if _WRIST_ABSENT_BASIS not in basis:
                problems.append(
                    _error(
                        f"{at}.body_coverage.anatomy_under_item",
                        "wrist absence_basis must cite contracts/reference/zyvrax-limb-authority.json:143",
                    )
                )

    return problems


def validate_contract(
    doc: Any,
    *,
    repo_root: Path | str | None = None,
) -> list[dict[str, str]]:
    """Return every validation problem. Empty list is pass."""
    problems: list[dict[str, str]] = []
    if not isinstance(doc, dict):
        return [_error("$", "contract must be an object")]

    if doc.get("schema_version") != SCHEMA_VERSION:
        problems.append(
            _error(
                "$.schema_version",
                f"schema_version must be {SCHEMA_VERSION!r}",
            )
        )

    character_id = str(doc.get("character_id", "")).strip()
    if not character_id:
        problems.append(_error("$.character_id", "character_id is required"))

    items = doc.get("items")
    if not isinstance(items, list) or not items:
        problems.append(_error("$.items", "items must be a non-empty array"))
        return problems

    root = Path(repo_root) if repo_root is not None else None
    for index, item in enumerate(items):
        problems.extend(
            _validate_item(
                item,
                index,
                character_id=character_id,
                repo_root=root,
            )
        )
    return problems

