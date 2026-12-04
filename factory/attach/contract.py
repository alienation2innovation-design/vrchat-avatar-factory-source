"""The region attachment contract, and the gate that enforces it.

WHY THIS EXISTS, and it is not hypothetical. On 2026-09-09 a generated
hand was scaled by one uniform factor, placed with its wrist ring on
the live Hand bone head, and RENDERED AGAINST THE ARM -- and that
picture was offered as progress toward integration. It was two cut
surfaces near each other. Nothing was bridged, nothing was welded, the
live hand had merely been deleted in memory so the two would not
overlap, and both meshes still carried their own flat caps.

Gary's correction: the factory can inspect and position an isolated
part and has never encoded how a part BECOMES the body. So:

    NO GENERATED REPLACEMENT REACHES RETOPOLOGY WITHOUT A COMPLETE
    ATTACHMENT CONTRACT.

`refusals()` is the choke point. It returns every reason the part may
not proceed, in one pass, and an EMPTY list is the only thing that
authorises retopology. There is deliberately no severity field and no
warning tier: a contract is complete or the part waits.

REUSABLE BY CONSTRUCTION. Nothing here knows what a hand is. The same
contract governs feet, limbs, tail, head and clothing interfaces,
because the failure it prevents -- two caps placed near each other and
called joined -- is identical in all of them.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

__all__ = ["SCHEMA_ID", "SCHEMA_PATH", "load", "refusals",
           "may_retopologize", "is_attached", "AttachmentRefused",
           "PLAN_STAGES", "RESULT_STAGES", "STAGES"]

SCHEMA_ID = "af-region-attachment-1"
SCHEMA_PATH = Path("schema") / f"{SCHEMA_ID}.schema.json"

#: The stages a contract must clear, in the order the work happens.
#: Named so a refusal can say WHICH stage is missing rather than
#: emitting a schema path nobody reads.
STAGES = (
    ("body_side_cut", "where the live body is opened"),
    ("part_side_cut", "where the generated part is opened"),
    ("overlap_zone", "the adapter that spans them"),
    ("alignment", "joint centre, axis, plane and handedness"),
    ("topology_integration", "caps removed, loops bridged, welded"),
    ("appearance_continuity", "normals, UVs, texture and material"),
    ("rigging", "weights across the transition"),
    ("required_proof", "measured, not asserted"),
)


class AttachmentRefused(Exception):
    """A part may not proceed. Carries every reason at once."""

    def __init__(self, reasons):
        self.reasons = list(reasons)
        super().__init__("; ".join(self.reasons))


def _schema(repo_root=None) -> dict:
    root = Path(repo_root) if repo_root is not None else Path(".")
    return json.loads((root / SCHEMA_PATH).read_text(encoding="utf-8"))


def load(path, *, repo_root=None) -> dict:
    """Read a contract and refuse it whole if it does not validate."""
    contract = json.loads(Path(path).read_text(encoding="utf-8"))
    problems = refusals(contract, repo_root=repo_root)
    if problems:
        raise AttachmentRefused(problems)
    return contract


def _schema_problems(contract, repo_root) -> list[str]:
    try:
        import jsonschema
    except ImportError:                                  # pragma: no cover
        return ["jsonschema is unavailable, so the contract cannot be "
                "validated; an unvalidated contract does not authorise "
                "anything"]
    validator = jsonschema.Draft202012Validator(_schema(repo_root))
    out = []
    for error in sorted(validator.iter_errors(contract),
                        key=lambda e: list(e.path)):
        where = "/".join(str(p) for p in error.path) or "(root)"
        out.append(f"{where}: {error.message}")
    return out


#: Stages that can be MEASURED before any authoring happens.
PLAN_STAGES = ("body_side_cut", "part_side_cut", "overlap_zone",
               "alignment")

#: Stages that can only be TRUE once the work is done.
RESULT_STAGES = ("topology_integration", "appearance_continuity",
                 "rigging", "required_proof")


def refusals(contract: Mapping[str, Any], *, repo_root=None,
             phase: str = "complete") -> list[str]:
    """EVERY reason this part may not proceed, in one pass.

    An empty list is the only thing that authorises proceeding. Callers
    must treat a non-empty list as a hard stop; there is no severity to
    sort by and no warning anyone may ignore.

    TWO PHASES, because the gate runs BEFORE the work and half the
    contract cannot be true until after it.

    `phase="plan"` is the gate before retopology. It requires the four
    stages that are MEASURABLE up front -- both cut stations, the
    overlap zone and the alignment -- and requires the result stages to
    be DECLARED, so the acceptance criteria are fixed before anyone
    knows whether they were met. A target written after the fact is not
    a target.

    `phase="complete"` is the gate before the part is called attached.
    It requires everything, and every result value to be true.

    Writing `welded_to_one_manifold: true` before welding would be a
    false claim, and splitting the phases is what stops the contract
    inviting one.
    """
    if not isinstance(contract, Mapping):
        return [f"contract: must be an object; got "
                f"{type(contract).__name__}"]

    out = list(_schema_problems(contract, repo_root))

    # A schema can say a field is present. It cannot say the stage was
    # actually done, so the semantic rules a JSON Schema cannot state
    # are checked here by name.
    if phase not in ("plan", "complete"):
        return [f"phase: must be 'plan' or 'complete'; got {phase!r}"]

    for key, what in STAGES:
        if key not in contract:
            out.append(f"{key}: MISSING -- {what}. A part with no {key} "
                       f"has not been attached, whatever else is true.")

    overlap = contract.get("overlap_zone") or {}
    if isinstance(overlap, Mapping):
        span = overlap.get("longitudinal_overlap_mm")
        if isinstance(span, (int, float)) and span <= 0:
            out.append(
                "overlap_zone.longitudinal_overlap_mm: zero or negative "
                "is a BUTT JOINT between two flat caps, which is exactly "
                "what this contract refuses. A transition needs length "
                "to blend over.")

    align = contract.get("alignment") or {}
    if isinstance(align, Mapping):
        if align.get("anisotropic_scale_used") is True:
            out.append(
                "alignment.anisotropic_scale_used: a non-uniform scale "
                "HIDES a mismatched source part rather than joining it. "
                "If one uniform scale cannot satisfy both stations, the "
                "part's proportions are unsuitable and that is the "
                "finding, not a thing to squash away.")
        for row in align.get("approved_dimensions_preserved") or []:
            if not isinstance(row, Mapping):
                continue
            before, after = row.get("before_mm"), row.get("after_mm")
            tol = row.get("tolerance_mm", 0.0) or 0.0
            if isinstance(before, (int, float)) and \
                    isinstance(after, (int, float)) and \
                    abs(after - before) > tol:
                out.append(
                    f"alignment.approved_dimensions_preserved: "
                    f"{row.get('name')} moved {before} -> {after} mm, "
                    f"beyond its {tol} mm tolerance. The approved design "
                    f"outside the adapter mask does not change.")

    # SIDE AND HANDEDNESS DESCRIBE THE SAME FACT, so they can disagree.
    # A contract whose `side` says left while `handedness` says right
    # would place a MIRRORED part and pass every other check -- and a
    # mirrored dorsal is exactly what the v1 conditioning set got wrong.
    side = contract.get("side")
    handed = align.get("handedness") if isinstance(align, Mapping) else None
    if side in ("left", "right") and handed != side:
        out.append(
            f"alignment.handedness is {handed!r} but the contract's side "
            f"is {side!r}. Two fields for one fact, disagreeing, is how a "
            f"mirrored part gets attached.")
    if side == "centre" and handed != "n/a":
        out.append(
            f"alignment.handedness is {handed!r} for a CENTRE region. A "
            f"tail or a head has no handedness, and claiming one asserts "
            f"an orientation that does not exist.")

    appearance = contract.get("appearance_continuity") or {}
    conceal = (appearance.get("seam_concealment") or {}
               if isinstance(appearance, Mapping) else {})
    if isinstance(conceal, Mapping):
        if conceal.get("structurally_valid_without_it") is not True:
            out.append(
                "appearance_continuity.seam_concealment: a cuff may HIDE "
                "a seam and may never SUBSTITUTE for joining the mesh. "
                "The join must stand with the concealment removed.")

    proof = contract.get("required_proof") or {}
    if isinstance(proof, Mapping):
        preserved = proof.get("preservation_outside_mask") or {}
        if isinstance(preserved, Mapping):
            dev = preserved.get("max_deviation_mm")
            tol = preserved.get("tolerance_mm")
            if isinstance(dev, (int, float)) and \
                    isinstance(tol, (int, float)) and dev > tol:
                out.append(
                    f"required_proof.preservation_outside_mask: the body "
                    f"outside the adapter mask moved {dev} mm against a "
                    f"{tol} mm tolerance. Attaching a part may not "
                    f"reshape the rest of the avatar.")
    if phase == "plan":
        # The result stages must be DECLARED, not yet TRUE. A schema
        # complaint about a result value is the plan describing a target
        # it has not reached -- which is the normal state before the
        # work, not a reason to refuse it.
        keep = []
        for reason in out:
            head = reason.split(":", 1)[0].split("/", 1)[0]
            if head in RESULT_STAGES and "MISSING" not in reason:
                continue
            keep.append(reason)
        out = keep
    return out


def may_retopologize(contract: Mapping[str, Any], *, repo_root=None) -> bool:
    """May authoring START? The PLAN gate: stations, overlap, alignment."""
    return not refusals(contract, repo_root=repo_root, phase="plan")


def is_attached(contract: Mapping[str, Any], *, repo_root=None) -> bool:
    """May the part be CALLED attached? Everything, and every value true."""
    return not refusals(contract, repo_root=repo_root, phase="complete")
