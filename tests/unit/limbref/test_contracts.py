"""The limb contract must not drift from the head contract it mirrors.

The valuable test in this file is `test_gate_eligible_mirrors_rc1g`:
it runs BOTH implementations over the whole input cross-product and
asserts they agree. `factory.limbref.contracts.gate_eligible` is a
hand-written mirror of `rc1g.pixel_targets._gate_eligible` — a private
function in a module this lane may not edit — so the only thing
keeping them the same is a test that would fail the day they differ.
"""

from __future__ import annotations

import itertools

import pytest

from factory.rc1g.pixel_targets import (
    Authority,
    RESTRICTION_REASON,
    _gate_eligible as rc1g_gate_eligible,
)
from factory.limbref.contracts import (
    AuthoritySource,
    CameraStatus,
    Confidence,
    LIMB_REGION_ORDER,
    LIMB_VIEW_ORDER,
    LIMB_VIEW_ROLE,
    LimbAnnotationError,
    LimbRegion,
    LimbViewError,
    LimbViewId,
    Origin,
    Plane,
    PoseClass,
    Side,
    VIEW_SHOWS_SIDE,
    ViewRole,
    Basis,
    gate_eligible,
    limb_target,
    limb_viewer_side_of,
    require_side_visible,
    rest_form_comparable,
    unknown_limb_target,
)

CAMERA_STATUSES = (None, CameraStatus.USABLE.value,
                   CameraStatus.LOW_CONFIDENCE.value,
                   CameraStatus.EXCLUDED_FROM_METRIC_GATE.value)


# ---------------------------------------------------------------------
# The mirror
# ---------------------------------------------------------------------


def test_gate_eligible_mirrors_rc1g():
    """Every input, both implementations, identical verdicts.

    Passing `restriction_reason=RESTRICTION_REASON` makes the strings
    comparable too: the limb default extends the head's reason with a
    limb-specific paragraph, which is a deliberate difference, so the
    equivalence is asserted on the SHARED text.
    """
    combos = itertools.product(Origin, Authority, Confidence,
                               CAMERA_STATUSES)
    checked = 0
    for origin, auth, conf, cam in combos:
        mine = gate_eligible(origin=origin, authority=auth,
                             confidence=conf, camera_status=cam,
                             restriction_reason=RESTRICTION_REASON)
        theirs = rc1g_gate_eligible(origin=origin, authority=auth,
                                    confidence=conf,
                                    camera_status=cam)
        assert mine == theirs, (
            f"limbref and rc1g disagree for "
            f"({origin}, {auth}, {conf}, {cam}): {mine} != {theirs}")
        checked += 1
    assert checked == 3 * 3 * 3 * 4


def test_limb_restriction_reason_extends_the_head_one():
    """The limb default must CONTAIN the head's wording, not replace
    it. A restriction that was reworded is a restriction that can be
    argued with."""
    from factory.limbref.contracts import TQ_RESTRICTION_REASON
    assert RESTRICTION_REASON.rstrip() in TQ_RESTRICTION_REASON
    assert len(TQ_RESTRICTION_REASON) > len(RESTRICTION_REASON)


def test_a_prior_is_never_gate_eligible():
    """The load-bearing refusal, asserted on its own so a failure
    reads plainly."""
    ok, why = gate_eligible(
        origin=Origin.ANATOMY_PRIOR, authority=Authority.PRIMARY,
        confidence=Confidence.MEASURED, camera_status=None)
    assert ok is False
    assert any("not a reference pixel" in r for r in why)


# ---------------------------------------------------------------------
# The back-view handedness rule — the one thing the head never needed
# ---------------------------------------------------------------------


def test_front_view_mirrors_and_back_view_does_not():
    """Standing in front of someone, their left is on your right.
    Standing behind them, their left is on your left."""
    front = LimbViewId.SHEET_FRONT_ARM_R
    back = LimbViewId.SHEET_BACK_ARM_R
    assert limb_viewer_side_of(Side.LEFT, front) == "viewer-right"
    assert limb_viewer_side_of(Side.RIGHT, front) == "viewer-left"
    assert limb_viewer_side_of(Side.LEFT, back) == "viewer-left"
    assert limb_viewer_side_of(Side.RIGHT, back) == "viewer-right"
    assert (limb_viewer_side_of(Side.LEFT, front)
            != limb_viewer_side_of(Side.LEFT, back))


def test_front_and_back_agree_with_rc1g_where_rc1g_answers():
    """rc1g only answers for FRONT roles. Where it answers, the limb
    contract must give the same answer; the back view is the strict
    extension."""
    from factory.rc1g.contracts import ViewId as HeadViewId
    from factory.rc1g.contracts import viewer_side_of as head_side
    for side in (Side.LEFT, Side.RIGHT, Side.CENTRE):
        assert (head_side(side, HeadViewId.SHEET_FRONT)
                == limb_viewer_side_of(side,
                                       LimbViewId.SHEET_FRONT_ARM_R))


@pytest.mark.parametrize("view", [
    LimbViewId.SHEET_PROFILE_ARM_L,
    LimbViewId.SHEET_TQ_ARM,
    LimbViewId.SHEET_WRIST_HAND,
    LimbViewId.SHEET_CLOSEUP_SHOULDER,
])
def test_non_coronal_views_refuse_a_viewer_side(view):
    for side in (Side.LEFT, Side.RIGHT, Side.CENTRE):
        assert (limb_viewer_side_of(side, view)
                == "not-well-defined-in-this-view")


def test_centre_is_centre_in_both_coronal_roles():
    for view in (LimbViewId.SHEET_FRONT_ARM_R,
                 LimbViewId.SHEET_BACK_ARM_L):
        assert limb_viewer_side_of(Side.CENTRE, view) == "centre"


# ---------------------------------------------------------------------
# A limb view is single-sided
# ---------------------------------------------------------------------


def test_no_limb_view_is_bilateral():
    from factory.limbref.contracts import BILATERAL_LIMB_VIEWS
    assert BILATERAL_LIMB_VIEWS == frozenset()


def test_asking_a_view_for_the_wrong_arm_is_refused():
    require_side_visible(Side.RIGHT, LimbViewId.SHEET_FRONT_ARM_R)
    with pytest.raises(LimbViewError, match="character's right"):
        require_side_visible(Side.LEFT, LimbViewId.SHEET_FRONT_ARM_R)
    with pytest.raises(LimbViewError, match="anatomical side"):
        require_side_visible(Side.LEFT, LimbViewId.SHEET_WRIST_HAND)


def test_every_view_declares_a_role_and_a_side():
    for view in LimbViewId:
        assert view in LIMB_VIEW_ROLE
        assert view in VIEW_SHOWS_SIDE
        assert isinstance(LIMB_VIEW_ROLE[view], ViewRole)
    assert set(LIMB_VIEW_ORDER) == set(LimbViewId)
    assert len(LIMB_VIEW_ORDER) == len(LimbViewId)


def test_every_region_is_ordered_exactly_once():
    assert set(LIMB_REGION_ORDER) == set(LimbRegion)
    assert len(LIMB_REGION_ORDER) == len(LimbRegion)


def test_the_digit_regions_are_four():
    """Four digits is canon and permanent. A fifth is not a
    stylisation choice this vocabulary may express."""
    from factory.limbref.contracts import DIGIT_REGIONS
    assert len(DIGIT_REGIONS) == 4
    assert LimbRegion.THUMB in DIGIT_REGIONS


# ---------------------------------------------------------------------
# rest_form_comparable — Gary's authority split, in code
# ---------------------------------------------------------------------


def test_a_candidate_can_never_be_its_own_reference():
    ok, why = rest_form_comparable(
        authority_source=AuthoritySource.CANDIDATE,
        pose=PoseClass.REST, authority=Authority.PRIMARY,
        confidence=Confidence.MEASURED)
    assert ok is False
    assert any("cannot be its own reference" in r for r in why)


def test_a_posed_design_authority_is_refused_outright():
    for src in (AuthoritySource.SHEET,
                AuthoritySource.APPROVED_ORIGINAL):
        ok, why = rest_form_comparable(
            authority_source=src, pose=PoseClass.DEFORMED,
            authority=Authority.PRIMARY,
            confidence=Confidence.MEASURED)
        assert ok is False
        assert any("deformed-pose acceptance" in r.lower()
                   for r in why)


def test_the_approved_original_at_rest_is_comparable():
    ok, why = rest_form_comparable(
        authority_source=AuthoritySource.APPROVED_ORIGINAL,
        pose=PoseClass.REST, authority=Authority.PRIMARY,
        confidence=Confidence.MEASURED)
    assert ok is True and why == []


def test_rest_form_comparable_is_not_gate_eligible_in_disguise():
    """The two predicates must be able to disagree, or one of them is
    redundant. A master render is rest-form comparable and is NOT a
    reference pixel."""
    src = AuthoritySource.APPROVED_ORIGINAL
    comparable, _ = rest_form_comparable(
        authority_source=src, pose=PoseClass.REST,
        authority=Authority.PRIMARY, confidence=Confidence.MEASURED)
    gated, _ = gate_eligible(
        origin=Origin.DERIVED, authority=Authority.PRIMARY,
        confidence=Confidence.MEASURED, camera_status=None)
    assert comparable is True
    assert gated is False


# ---------------------------------------------------------------------
# The target record
# ---------------------------------------------------------------------


def _t(**over):
    kw = dict(
        name="deltoid_over_supracondylar", value=1.75,
        basis=Basis.RATIO, view=LimbViewId.SHEET_FRONT_ARM_R,
        region=LimbRegion.DELTOID, origin=Origin.REFERENCE_PIXEL,
        authority=Authority.PRIMARY, confidence=Confidence.MEASURED,
        rests_on=["deltoid_crest", "supracondylar_min"],
        provenance="silhouette trace", plane=Plane.FRONTAL,
        source="the PRIMARY concept sheet",
        authority_source=AuthoritySource.SHEET, side=Side.RIGHT)
    kw.update(over)
    value = kw.pop("value")
    name = kw.pop("name")
    basis = kw.pop("basis")
    return limb_target(name, value, basis, **kw)


def test_a_target_carries_the_rc1g_field_set():
    rec = _t()
    for field in ("view_id", "region", "origin", "authority", "plane",
                  "side", "gate_eligible", "rests_on", "camera_digest",
                  "camera_status"):
        assert field in rec, field
    # and the two fields this contract adds
    assert rec["authority_source"] == "SHEET"
    assert rec["pose"] == "REST"
    assert rec["gate_eligible"] is True
    assert rec["rest_form_comparable"] is True


def test_reference_pixel_from_a_non_sheet_source_is_refused():
    """Criterion 7, with the labels swapped: a render of the approved
    original is excellent evidence and it is not a sheet pixel."""
    with pytest.raises(LimbAnnotationError, match="READ OFF THE"):
        _t(authority_source=AuthoritySource.APPROVED_ORIGINAL)
    with pytest.raises(LimbAnnotationError, match="READ OFF THE"):
        _t(authority_source=AuthoritySource.PRIOR)


def test_a_restricted_target_says_why_it_cannot_gate():
    rec = _t(authority=Authority.RESTRICTED_DIAGNOSTIC)
    assert rec["gate_eligible"] is False
    assert any("RESTRICTED_DIAGNOSTIC" in r
               for r in rec["not_gate_eligible_because"])


def test_an_unknown_target_carries_no_value_and_names_its_blocker():
    rec = unknown_limb_target(
        "anatomical_wrist_radius",
        view=LimbViewId.SHEET_WRIST_HAND,
        region=LimbRegion.WRIST,
        reason="the cuff covers the whole wrist",
        blocking=["wrist_cuff"], basis=Basis.WORLD_M,
        plane=Plane.FRONTAL, authority=Authority.SUPPORTING,
        source="the PRIMARY concept sheet")
    assert rec["value"] is None
    assert rec["confidence"] == Confidence.UNKNOWN.value
    assert rec["blocked_by"] == ["wrist_cuff"]
    assert rec["gate_eligible"] is False
