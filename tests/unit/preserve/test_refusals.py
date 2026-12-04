# tests/unit/preserve/test_refusals.py
"""A refusal is typed, carries its code, and is never a bare string."""
import pytest

from factory.fidelity.identity import FidelityRefused


def test_refuse_raises_refused_with_code_and_evidence():
    from factory.preserve import refusals
    with pytest.raises(refusals.Refused) as info:
        refusals.refuse("CORRESPONDENCE_MISSING", "no history for vertex 7",
                        vertex=7)
    exc = info.value
    assert isinstance(exc, FidelityRefused)
    assert exc.code == "CORRESPONDENCE_MISSING"
    assert exc.why == "no history for vertex 7"
    assert exc.evidence == {"vertex": 7}
    assert str(exc).startswith("CORRESPONDENCE_MISSING: ")


def test_unknown_code_is_itself_refused():
    from factory.preserve import refusals
    with pytest.raises(refusals.Refused) as info:
        refusals.refuse("NOT_A_CODE", "x")
    assert info.value.code == "UNKNOWN_REFUSAL_CODE"


@pytest.mark.parametrize("code", [
    "SOURCE_HASH_MISMATCH", "IMPORT_NOT_CERTIFIED", "PROXY_NOT_EQUIVALENT",
    "DENSITY_TRANSFORM_NOT_INVERTIBLE", "OWNERSHIP_BOUNDARY_AMBIGUOUS",
    "SYMMETRY_NOT_AUTHORISED", "PROJECTION_DOMAIN_AMBIGUOUS",
    "OWNERSHIP_CHANGED_IN_HISTORY", "CORRESPONDENCE_MISSING",
    "REPROJECTION_INCOMPLETE", "RELAXATION_BOUND_EXCEEDED", "SNAPSHOT_MISMATCH",
    "BAKE_HIT_COVERAGE_BELOW_FLOOR", "MISSING_SOURCE_INFERRED_FROM_NEIGHBOURS",
    "QUALITY_MASTER_DENSITY_UNRESOLVED", "SURFACE_CLASS_UNRESOLVED",
    "VISIBILITY_UNRESOLVED", "STATE_DECLARATION_INVALID", "STATE_KIND_MISMATCH",
    "TEMPLATE_NOT_APPROVED", "TEMPLATE_EXCEEDS_ENVELOPE", "TEMPLATE_LOOP_UNANCHORED",
    "TEMPLATE_OUTSIDE_ABSENCE_REGION", "SOURCE_SEPARATION_UNRESOLVED",
    "SEPARATION_MOVED_THE_EXTERIOR", "SEPARATION_RENDER_DIFFERS",
    "PROTECTED_VERTEX_MOVED", "MASK_NOT_DECLARED", "SOURCE_HAS_SURFACE_HERE",
    "PROVISIONALLY_EXPOSED", "CANDIDATE_NOT_FINAL", "PROVISIONAL_USED_AS_FINAL",
    "DRAFT_IN_CANDIDATE", "UNAUTHORISED_VERTEX_WRITER", "GATE_UNCALIBRATED",
    "FIDELITY_REFUSED", "VISUAL_REGRESSION_REFUSED", "RECEIPT_ROW_WITHOUT_EVIDENCE",
    "CENSUS_FAILED", "CERTIFICATION_FIXTURES_ABSENT", "BUDGET_REQUIRES_FEATURE_LOSS",
    # implementation-level codes beneath the spec's sections (3.11, 3.7, 2.1, 4.3):
    "B0_EVIDENCE_INVALID", "INTERFACE_LOOP_MOVED", "PRODUCT_STATE_UNEVALUABLE",
    "TEMPLATE_REQUEST_INVALID", "PREDECESSOR_NOT_FROZEN",
    "ASSEMBLY_DUPLICATE_FACE", "ASSEMBLY_OVERLAP", "ASSEMBLY_RIG_INCOMPLETE", "UNITY_NOT_BOOTSTRAPPED",
    "UNKNOWN_REFUSAL_CODE",
])
def test_every_spec_code_is_known(code):
    from factory.preserve import refusals
    assert code in refusals.CODES
