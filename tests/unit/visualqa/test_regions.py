"""Region -> reference. The bicep/tricep split is the point of this file."""

from __future__ import annotations

import pytest

from factory.limbref.authority import regions_with_no_primary_view
from factory.visualqa import cameraplan, regions as R
from factory.visualqa.contracts import (
    Aspect,
    BRIEF_REGION_ORDER,
    BriefRegion,
    GroundingState,
    LimbRegion,
    VisualQAError,
)


def test_every_brief_region_resolves():
    assert set(R.RESOLUTION) == set(BRIEF_REGION_ORDER)
    for region in BRIEF_REGION_ORDER:
        canonical, aspect, why = R.RESOLUTION[region]
        assert isinstance(canonical, LimbRegion)
        assert isinstance(aspect, Aspect)
        assert why.strip()


def test_bicep_and_tricep_are_the_same_region_and_different_masses():
    assert R.canonical_of("bicep") is LimbRegion.UPPER_ARM
    assert R.canonical_of("tricep") is LimbRegion.UPPER_ARM
    assert R.aspect_of("bicep") is Aspect.ANTERIOR
    assert R.aspect_of("tricep") is Aspect.POSTERIOR


def test_the_back_views_own_the_triceps_and_never_the_biceps():
    """The limb authority contract's own grant note: the back owns the
    POSTERIOR mass and the two must not be pooled — they are different
    muscles, and docs/r10 section 5.3 requires a groove between them."""
    bicep = {v for v, _ in R.sheet_views_for("bicep")}
    tricep = {v for v, _ in R.sheet_views_for("tricep")}
    assert "sheet_back_arm_r" in tricep
    assert "sheet_back_arm_l" in tricep
    assert "sheet_back_arm_r" not in bicep
    assert "sheet_back_arm_l" not in bicep
    assert "sheet_front_arm_r" in bicep
    assert "sheet_front_arm_r" not in tricep


def test_the_profile_view_is_shared_because_it_shows_both_contours():
    """Shared is not pooled: one view carrying both contours is a fact
    about the drawing, not permission to average the two masses."""
    bicep = {v for v, _ in R.sheet_views_for("bicep")}
    tricep = {v for v, _ in R.sheet_views_for("tricep")}
    assert "sheet_profile_arm_l" in bicep & tricep


def test_the_rendered_views_split_the_same_way():
    assert "arm_anterior_l" in R.rendered_views_for("bicep")
    assert "arm_posterior_l" not in R.rendered_views_for("bicep")
    assert "arm_posterior_l" in R.rendered_views_for("tricep")
    assert "arm_anterior_l" not in R.rendered_views_for("tricep")


def test_axilla_is_added_back_and_flagged_as_not_in_the_brief():
    row = R.row("axilla")
    assert row["in_the_briefs_twelve"] is False
    assert all(R.row(r.value)["in_the_briefs_twelve"]
               for r in BRIEF_REGION_ORDER if r is not BriefRegion.AXILLA)


def test_grounding_agrees_with_the_authority_contract():
    """A region the contract says has no primary view must never come
    back GROUNDED, and vice versa."""
    contract_gaps = {r.value for r in regions_with_no_primary_view()}
    for region in BRIEF_REGION_ORDER:
        state = R.grounding_of(region)
        canonical = R.canonical_of(region).value
        if canonical in contract_gaps:
            assert state is not GroundingState.GROUNDED, region
        else:
            assert state is GroundingState.GROUNDED, region


def test_a_diagnostic_only_view_does_not_ground_a_region():
    """`axilla_apose_l` is the live case. It is a real rendered picture
    of the axilla that nothing may cite, so counting it would move the
    axilla off REFERENCE_GAP on evidence its own author forbade."""
    assert R.rendered_views_for("axilla") == ("axilla_apose_l",)
    assert "axilla_apose_l" in cameraplan.DIAGNOSTIC_ONLY_VIEWS
    assert R.grounding_of("axilla") is GroundingState.REFERENCE_GAP


def test_the_wrist_has_no_rendered_view_at_all():
    assert R.rendered_views_for("wrist") == ()
    assert R.grounding_of("wrist") is GroundingState.REFERENCE_GAP


def test_the_palm_is_grounded_by_the_sheets_hand_callout():
    primary = [v for v, a in R.sheet_views_for("palm") if a == "PRIMARY"]
    assert primary == ["sheet_wrist_hand_callout"]
    assert R.grounding_of("palm") is GroundingState.GROUNDED


def test_restricted_views_are_labelled_rather_than_dropped():
    """`sheet_closeup_shoulder` is captioned HEAD & SHOULDER CLOSE-UP and
    contains no shoulder anatomy at all. A packet that silently dropped
    it is a packet nobody can argue with."""
    shoulder = dict(R.sheet_views_for("shoulder"))
    assert shoulder["sheet_closeup_shoulder"] == "RESTRICTED_DIAGNOSTIC"
    assert shoulder["sheet_three_quarter_arm"] == "RESTRICTED_DIAGNOSTIC"


def test_an_unknown_region_is_refused_with_the_list():
    with pytest.raises(VisualQAError, match="shoulder"):
        R.canonical_of("forearm_extensor")


def test_the_region_map_is_deterministic():
    assert R.region_map_digest() == R.region_map_digest()
    assert len(R.region_map()["rows"]) == 13
