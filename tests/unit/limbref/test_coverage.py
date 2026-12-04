"""The REFERENCE_COVERAGE gate, and the register it grades against.

A gate that has never failed has never been tested, so most of this
file makes it fail: on an unmapped image, on a claim with no picture,
on a claim citing the wrong reference, and on a claim asserting an
origin stronger than the register grades.

The last one is criterion 7 below the neck:

    A `REFERENCE_PIXEL` value that actually came from `feline_anatomy`
    is a gate failure, not a detail.
"""

from __future__ import annotations

import pytest

from factory.limbref import coverage as C
from factory.limbref import features as F
from factory.limbref.contracts import LimbRefError, Origin
from factory.limbref.features import Grounding


# ---------------------------------------------------------------------
# The register grades itself honestly
# ---------------------------------------------------------------------


def test_every_feature_id_is_unique():
    ids = [f["id"] for f in F.LIMB_FEATURES]
    assert len(ids) == len(set(ids))


def test_a_reference_grounded_feature_passes_the_gate_rule():
    """Enforced at import by `_f`, asserted here so the invariant is
    visible in the suite rather than only in a constructor."""
    for f in F.features_by_grounding(Grounding.REFERENCE_GROUNDED):
        assert f["gate_eligible"] is True, f["id"]
        assert f["origin"] is Origin.REFERENCE_PIXEL, f["id"]


def test_a_prior_only_feature_can_never_gate():
    for grounding in (Grounding.PRIOR_ONLY, Grounding.UNGROUNDED):
        for f in F.features_by_grounding(grounding):
            assert f["gate_eligible"] is False, f["id"]
            assert f["origin"] is Origin.ANATOMY_PRIOR, f["id"]


def test_measurable_unmeasured_carries_no_value():
    """An unmeasured quantity is not a weak measurement."""
    rows = F.features_by_grounding(Grounding.MEASURABLE_UNMEASURED)
    assert rows, "the SILENT-but-visible rows must survive"
    for f in rows:
        assert f["current_value"] is None, f["id"]
        assert f["confidence"].value == "UNKNOWN", f["id"]
        assert f["gate_eligible"] is False, f["id"]
        assert f.get("action"), f["id"]


def test_the_expected_failure_is_the_actual_result():
    """The brief predicted running criterion 7 against the current
    limb specs would fail them. It does, and by how much is
    recorded."""
    summary = C.register_summary()
    assert summary["features"] == len(F.LIMB_FEATURES)
    grounded = len(summary["reference_grounded"])
    assert 0 < grounded < summary["features"] / 2, (
        "if most features were reference-grounded, either the "
        "register or this expectation is wrong")


def test_the_no_authority_list_contains_what_the_brief_predicted():
    """'Palm construction and thumb opposition are expected to be on
    that list; say so rather than deriving them.'"""
    assert "thumb_trajectory" in F.NO_AUTHORITY_EXISTS
    assert "anatomical_wrist_radius" in F.NO_AUTHORITY_EXISTS
    assert "axilla_shape" in F.NO_AUTHORITY_EXISTS
    palm = F.feature("palm_transverse_arch")
    assert palm["grounding"] is Grounding.SOURCE_PENDING
    assert palm["gate_eligible"] is False


def test_the_two_conflicts_are_carried_on_their_features():
    for fid in ("deltoid_cap_depth", "elbow_fraction"):
        f = F.feature(fid)
        assert f["grounding"] is Grounding.CONFLICTED, fid
        assert f.get("conflict"), fid
        assert f["gate_eligible"] is False, fid


def test_a_millimetre_is_never_a_reference_pixel():
    """The rule that decides most of the register: every mm in the arm
    spec went through 2.67083 mm/px, which is the RIG's stature over a
    sheet span."""
    for f in F.LIMB_FEATURES:
        if f["basis"].value == "WORLD_M":
            assert f["origin"] is not Origin.REFERENCE_PIXEL, f["id"]


def test_an_inconsistent_row_is_refused_at_construction():
    from factory.limbref.contracts import (
        AuthoritySource, Basis, Confidence, Plane)
    from factory.limbref.features import _f
    with pytest.raises(LimbRefError, match="REFERENCE_GROUNDED"):
        _f(id="bogus", region="deltoid", quantity="x",
           current_value=1.0, current_value_source="nowhere",
           basis=Basis.RATIO, plane=Plane.FRONTAL, views=(),
           sources=(), origin=Origin.ANATOMY_PRIOR,
           authority_source=AuthoritySource.PRIOR,
           confidence=Confidence.MEASURED,
           grounding=Grounding.REFERENCE_GROUNDED, why="x")


# ---------------------------------------------------------------------
# before_stage
# ---------------------------------------------------------------------


def test_before_stage_passes_on_the_current_register():
    v = C.before_stage("z2-limb-authoring",
                       will_author=["deltoid_cap_depth"])
    assert v["verdict"] == "PASS"
    assert v["digest"]


def test_before_stage_warns_when_a_stage_will_author_a_conflict():
    v = C.before_stage("z2", will_author=["deltoid_cap_depth"])
    assert any("CONFLICTED" in w for w in v["warnings"])


def test_before_stage_warns_when_no_view_governs_the_region():
    v = C.before_stage("z2", will_author=["thumb_trajectory"])
    assert any("NO view is PRIMARY" in w for w in v["warnings"])
    assert v["verdict"] == "PASS", (
        "authoring the thumb must be ALLOWED and LABELLED; refusing "
        "would only mean the thumb never gets built")


def test_before_stage_fails_on_an_unregistered_feature():
    v = C.before_stage("z2", will_author=["invented_feature"])
    assert v["verdict"] == "FAIL"
    assert any("not in the limb feature register" in r
               for r in v["reasons"])
    assert v["routing"]["never"]


# ---------------------------------------------------------------------
# before_pass — the z-blender-1 failure, made impossible
# ---------------------------------------------------------------------


_SHA = "a" * 64


def _good_claim():
    return C.claim("deltoid_over_supracondylar",
                   cites=["sheet_primary"],
                   visual_evidence=[("arm_anterior_l.png", _SHA)],
                   asserted_origin=Origin.REFERENCE_PIXEL)


def test_a_well_formed_claim_passes():
    v = C.before_pass("z2", claims=[_good_claim()])
    assert v["verdict"] == "PASS", v["reasons"]


def test_a_stage_that_claims_nothing_fails():
    v = C.before_pass("z-blender-1", claims=[])
    assert v["verdict"] == "FAIL"
    assert any("z-blender-1 failure" in r for r in v["reasons"])


def test_a_claim_with_no_picture_fails():
    """THE z-blender-1 CASE: seven markdown files pinned, zero
    images, 5,000 vertices moved, finished green."""
    v = C.before_pass("z-blender-1", claims=[
        C.claim("deltoid_over_supracondylar",
                cites=["sheet_primary"], visual_evidence=[])])
    assert v["verdict"] == "FAIL"
    assert any("no visual evidence" in r for r in v["reasons"])


def test_a_claim_citing_the_wrong_reference_fails():
    v = C.before_pass("z2", claims=[
        C.claim("deltoid_over_supracondylar",
                cites=["graffiti_logo_excluded"],
                visual_evidence=[("x.png", _SHA)])])
    assert v["verdict"] == "FAIL"
    assert any("the register says this feature is controlled by" in r
               for r in v["reasons"])


def test_a_claim_citing_an_unregistered_source_fails():
    v = C.before_pass("z2", claims=[
        C.claim("deltoid_over_supracondylar",
                cites=["some_png_i_found"],
                visual_evidence=[("x.png", _SHA)])])
    assert v["verdict"] == "FAIL"
    assert any("not in the source lock" in r for r in v["reasons"])


def test_upgrading_a_prior_to_a_reference_pixel_fails():
    """Criterion 7, below the neck."""
    v = C.before_pass("z2", claims=[
        C.claim("thumb_trajectory",
                cites=["sheet_primary"],
                visual_evidence=[("thumb.png", _SHA)],
                asserted_origin=Origin.REFERENCE_PIXEL)])
    assert v["verdict"] == "FAIL"
    assert any("gate failure, not a detail" in r for r in v["reasons"])


def test_asserting_a_weaker_origin_than_the_register_is_allowed():
    """Downgrading is honesty, not a violation."""
    v = C.before_pass("z2", claims=[
        C.claim("deltoid_over_supracondylar",
                cites=["sheet_primary"],
                visual_evidence=[("x.png", _SHA)],
                asserted_origin=Origin.ANATOMY_PRIOR)])
    assert v["verdict"] == "PASS", v["reasons"]


def test_visual_evidence_must_be_a_digest_not_a_path():
    """builds/ is gitignored and a path can outlive its file."""
    with pytest.raises(C.CoverageError, match="not a sha256"):
        C.claim("deltoid_over_supracondylar",
                cites=["sheet_primary"],
                visual_evidence=[("x.png", "builds/x.png")])


def test_a_sole_supporting_source_is_warned_not_silently_gated():
    v = C.before_pass("z2", claims=[
        C.claim("wrist_height_over_stature",
                cites=["sheet_primary"],
                visual_evidence=[("x.png", _SHA)])])
    assert v["verdict"] == "PASS"
    assert any("SOLELY source" in w for w in v["warnings"])


def test_measurable_unmeasured_is_warned_when_authored():
    v = C.before_pass("z2", claims=[
        C.claim("triceps_belly", cites=["sheet_primary"],
                visual_evidence=[("x.png", _SHA)])])
    assert any("authoring blind" in w for w in v["warnings"])


def test_a_fail_routes_back_to_blender_and_nowhere_else():
    v = C.before_pass("z2", claims=[])
    assert v["routing"]["on_fail"].endswith("BACK AROUND IN BLENDER.")
    joined = " ".join(v["routing"]["never"])
    assert "Unity" in joined and "Gary" in joined


def test_a_generator_of_claims_is_not_silently_emptied():
    """A generator would be consumed by the evaluation loop and then
    report zero claims evaluated — a PASS on nothing, which is the
    false-green shape this gate exists to refuse."""
    v = C.before_pass("z2", claims=(c for c in [_good_claim()]))
    assert v["claims_evaluated"] == 1
    assert v["verdict"] == "PASS"


def test_a_verdict_is_digested_so_it_cannot_be_edited_afterwards():
    v = C.before_pass("z2", claims=[_good_claim()])
    from factory.limbref.contracts import digest
    body = {k: val for k, val in v.items() if k != "digest"}
    assert v["digest"] == digest(body)
