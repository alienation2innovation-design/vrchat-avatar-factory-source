"""Rejection is CONTROL, not prose (audit P0.6): an open rejection of a garment component blocks the construction of the other components until it is resolved or Gary records an explicit override.

`avatar-projects/<product>/PROJECT.json#/regional_authority/garment_rebuild/open_rejections` lists entries

    {"id": ..., "components": ["cuff_left", "cuff_right"], "blocks": ["vest", "belt", "trousers", "stole", ...], "reason": ..., "recorded_by": ..., "recorded_utc": ..., "override": null | {"by": "Gary", "utc": ..., "note": ...}}

Only an `override` object written by a human into that file lifts a block; a session cannot supply one.  `refuse_if_blocked(project, stage, keys)` is called by the build driver before any work starts."""
from __future__ import annotations

import json
from pathlib import Path

#: build stage -> the garment families it constructs ("keys" of torso-form add their own)
STAGE_FAMILIES = {
    "vest-form": ("vest",), "vest-uv": ("vest",), "vest-textured": ("vest",),
    "collar-form": ("collar",),
    "belt-ornaments": ("belt",), "belt-all": ("belt",),
    "trousers-form": ("trousers",), "trousers-fit": ("trousers",), "trousers-join": ("trousers",), "trousers-all": ("trousers",),
    "stole-all": ("stole",),
    "tubes": ("armband",), "pipeline-tubes": ("armband",), "tubes-form": ("armband",), "tubes-textured": ("armband",), "pipeline-all": ("vest", "belt", "trousers", "stole", "armband"),
    "rebake": ("vest", "belt", "trousers", "stole", "armband"),
    "cuff-all": ("cuff",), "cuff-proto": ("cuff",),
}
KEY_FAMILY = {"vest": "vest", "belt": "belt", "skirt": "trousers", "leg_l": "trousers", "leg_r": "trousers", "stole_front": "stole", "stole_back": "stole"}


def families_of(stage: str, keys=()) -> tuple:
    fams = set(STAGE_FAMILIES.get(stage, ()))
    if stage in ("torso-form", "torso-uv", "torso-textured"):
        fams |= {KEY_FAMILY.get(k, k) for k in keys}
    return tuple(sorted(fams))


def open_rejections(project: dict) -> list:
    gr = ((project.get("regional_authority") or {}).get("garment_rebuild") or {})
    return [r for r in (gr.get("open_rejections") or []) if isinstance(r, dict)]


def _override_ok(r: dict) -> bool:
    o = r.get("override")
    return isinstance(o, dict) and bool(o.get("by")) and bool(o.get("utc")) and bool(o.get("note"))


def blocked_problems(project: dict, stage: str, keys=()) -> list:
    """Problems that must stop `stage` (empty = allowed).  A stage that builds the rejected component itself is the way out and is never blocked by its own rejection."""
    fams = families_of(stage, keys)
    out = []
    for r in open_rejections(project):
        rejected_fams = {c.split("_")[0] for c in r.get("components", [])}
        if _override_ok(r):
            continue
        if set(fams) & rejected_fams:
            continue
        blocked = set(r.get("blocks") or [])
        hit = sorted(set(fams) & blocked) if fams else []
        if hit:
            out.append(f"stage {stage} builds {', '.join(hit)} while the rejection {r.get('id')!r} of {', '.join(r.get('components', []))} is open ({r.get('reason', '')[:140]}); resolve the rejected component first or record Gary's explicit override in PROJECT.json")
    return out


def refuse_if_blocked(project_json: Path, stage: str, keys=(), job=None) -> None:
    project = json.loads(Path(project_json).read_text("utf-8"))
    probs = blocked_problems(project, stage, keys)
    # BODY_FIRST_LAYERED_OUTFIT/1 (Gary 2026-10-12): production needs approved base regions, a layer contract, assembly-only face removal (factory/avatar/build_order.py)
    from factory.avatar import build_order as _BO
    probs += _BO.stage_problems(Path(project_json).resolve().parents[2], project, stage, job)
    if probs:
        raise SystemExit("REFUSED: " + " | ".join(probs))
