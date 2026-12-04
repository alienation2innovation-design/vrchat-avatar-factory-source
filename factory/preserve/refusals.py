# factory/preserve/refusals.py
"""Typed refusals. A stage never returns a status string.

`Refused` subclasses `factory.fidelity.identity.FidelityRefused` so every
existing `except FidelityRefused` boundary already treats it as a fact
that could not be established. The CODE is the vocabulary the spec
names; a code outside it is itself refused, so a typo cannot invent a
new kind of refusal at runtime.
"""
from __future__ import annotations

from typing import NoReturn

from factory.fidelity.identity import FidelityRefused

CODES: frozenset[str] = frozenset({
    # section 3
    "SOURCE_HASH_MISMATCH", "IMPORT_NOT_CERTIFIED", "PROXY_NOT_EQUIVALENT",
    "DENSITY_TRANSFORM_NOT_INVERTIBLE", "OWNERSHIP_BOUNDARY_AMBIGUOUS",
    "SYMMETRY_NOT_AUTHORISED", "PROJECTION_DOMAIN_AMBIGUOUS",
    "OWNERSHIP_CHANGED_IN_HISTORY", "CORRESPONDENCE_MISSING",
    "REPROJECTION_INCOMPLETE", "RELAXATION_BOUND_EXCEEDED", "SNAPSHOT_MISMATCH",
    "BAKE_HIT_COVERAGE_BELOW_FLOOR", "MISSING_SOURCE_INFERRED_FROM_NEIGHBOURS",
    "QUALITY_MASTER_DENSITY_UNRESOLVED", "ITEM_PROVENANCE_LOST", "ITEM_REMOVED_WITHOUT_REPLACEMENT",
    # section 2
    "SURFACE_CLASS_UNRESOLVED", "VISIBILITY_UNRESOLVED",
    "STATE_DECLARATION_INVALID", "STATE_KIND_MISMATCH",
    # section 4 / 5
    "TEMPLATE_NOT_APPROVED", "TEMPLATE_EXCEEDS_ENVELOPE",
    "TEMPLATE_LOOP_UNANCHORED", "TEMPLATE_OUTSIDE_ABSENCE_REGION",
    "SOURCE_SEPARATION_UNRESOLVED", "SEPARATION_MOVED_THE_EXTERIOR",
    "SEPARATION_RENDER_DIFFERS", "PROTECTED_VERTEX_MOVED", "MASK_NOT_DECLARED",
    "SOURCE_HAS_SURFACE_HERE", "PROVISIONALLY_EXPOSED", "CANDIDATE_NOT_FINAL",
    "PROVISIONAL_USED_AS_FINAL", "DRAFT_IN_CANDIDATE",
    # section 3.7 / 6 / 7 / 9
    "UNAUTHORISED_VERTEX_WRITER", "GATE_UNCALIBRATED", "FIDELITY_REFUSED",
    "VISUAL_REGRESSION_REFUSED", "RECEIPT_ROW_WITHOUT_EVIDENCE", "CENSUS_FAILED",
    "CERTIFICATION_FIXTURES_ABSENT", "BUDGET_REQUIRES_FEATURE_LOSS",
    # implementation-level codes beneath the spec: B0 evidence (3.11), paired
    # interface loops (3.7), product-state completeness (2.1), the template's
    # review request (4.3)
    "B0_EVIDENCE_INVALID", "INTERFACE_LOOP_MOVED", "PRODUCT_STATE_UNEVALUABLE",
    "TEMPLATE_REQUEST_INVALID", "PREDECESSOR_NOT_FROZEN",
    "ASSEMBLY_DUPLICATE_FACE", "ASSEMBLY_OVERLAP", "ASSEMBLY_RIG_INCOMPLETE", "UNITY_NOT_BOOTSTRAPPED",
    # this module
    "UNKNOWN_REFUSAL_CODE",
})


class Refused(FidelityRefused):
    """A typed refusal: code, one sentence, and the evidence it rests on."""

    def __init__(self, code: str, why: str, evidence: dict | None = None):
        self.code = code
        self.why = why
        self.evidence = dict(evidence or {})
        super().__init__(f"{code}: {why}")


def refuse(code: str, why: str, **evidence) -> NoReturn:
    if code not in CODES:
        raise Refused("UNKNOWN_REFUSAL_CODE",
                      f"{code!r} is not a refusal this pipeline knows; "
                      f"original reason: {why}", {"attempted_code": code})
    raise Refused(code, why, evidence)
