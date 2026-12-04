"""The limb authority grant, and the refusals it is mostly made of.

A grant is only worth having if it can say NO. Most of these assert a
refusal: that a restricted view stays restricted, that four regions
have no PRIMARY view at all, and that the table cannot quietly acquire
one by an edit that forgets to update the reason list.
"""

from __future__ import annotations

import pytest

from factory.limbref import authority as A
from factory.limbref import views as V
from factory.limbref.contracts import (
    Authority,
    LIMB_REGION_ORDER,
    LimbRegion,
    LimbViewError,
    LimbViewId,
)


def test_every_view_has_a_grant_row():
    """A view missing from the table would fall through to
    SUPPORTING everywhere, which reads exactly like a deliberate
    decision and is not one."""
    assert set(A.LIMB_AUTHORITY_GRANT) == set(LimbViewId)


def test_authority_of_mirrors_the_rc1g_three_way_rule():
    for view in LimbViewId:
        for region in LimbRegion:
            got = A.authority_of(view, region)
            if view in A.RESTRICTED_LIMB_VIEWS:
                assert got is Authority.RESTRICTED_DIAGNOSTIC
            elif region in A.LIMB_AUTHORITY_GRANT[view]:
                assert got is Authority.PRIMARY
            else:
                assert got is Authority.SUPPORTING


def test_a_restricted_view_is_restricted_for_every_region():
    for view in A.RESTRICTED_LIMB_VIEWS:
        for region in LimbRegion:
            assert (A.authority_of(view, region)
                    is Authority.RESTRICTED_DIAGNOSTIC)


def test_every_restricted_view_states_why():
    assert (set(A.LIMB_RESTRICTION_REASONS)
            == set(A.RESTRICTED_LIMB_VIEWS))
    for view, reason in A.LIMB_RESTRICTION_REASONS.items():
        assert len(reason) > 120, view


def test_a_restricted_view_grants_nothing():
    for view in A.RESTRICTED_LIMB_VIEWS:
        assert A.LIMB_AUTHORITY_GRANT[view] == frozenset()


def test_the_closeup_shoulder_is_restricted_on_measured_grounds():
    """Not restricted by policy — restricted because the crop was
    taken and looked at, and it contains no shoulder."""
    reason = A.LIMB_RESTRICTION_REASONS[
        LimbViewId.SHEET_CLOSEUP_SHOULDER]
    assert "no shoulder anatomy" in reason
    assert "(1020,330)-(1445,462)" in reason
    box = V.LIMB_VIEWS[LimbViewId.SHEET_CLOSEUP_SHOULDER]["crop"]
    assert (box["x0"], box["y0"], box["x1"], box["y1"]) == (
        1020, 330, 1445, 462)


def test_the_back_view_is_primary_for_the_posterior_arm():
    """The whole reason the back view was reinstated. If this ever
    reverts, the triceps has no source again."""
    for view in (LimbViewId.SHEET_BACK_ARM_L,
                 LimbViewId.SHEET_BACK_ARM_R):
        assert (A.authority_of(view, LimbRegion.UPPER_ARM)
                is Authority.PRIMARY)
        assert (A.authority_of(view, LimbRegion.FOREARM)
                is Authority.PRIMARY)


def test_the_profile_is_not_granted_the_shoulder():
    """An x span in a profile is a DEPTH, not a width. Granting the
    profile the shoulder region would license reading a bideltoid
    there, which is a category error rather than a weak
    measurement."""
    assert (A.authority_of(LimbViewId.SHEET_PROFILE_ARM_L,
                           LimbRegion.SHOULDER)
            is not Authority.PRIMARY)


def test_four_regions_have_no_primary_view():
    """The headline refusal. Axilla, wrist and thumb are structural;
    the three finger regions are a resolution limit."""
    ungoverned = set(A.regions_with_no_primary_view())
    assert LimbRegion.AXILLA in ungoverned
    assert LimbRegion.WRIST in ungoverned
    assert LimbRegion.THUMB in ungoverned
    assert LimbRegion.INDEX in ungoverned
    assert LimbRegion.DELTOID not in ungoverned
    assert LimbRegion.PALM not in ungoverned


def test_regions_with_no_primary_view_is_computed_not_listed():
    """It must fall out of the grant, so it cannot go stale when the
    grant changes."""
    ungoverned = A.regions_with_no_primary_view()
    assert all(r in LIMB_REGION_ORDER for r in ungoverned)
    covered = set()
    for view, regions in A.LIMB_AUTHORITY_GRANT.items():
        if view not in A.RESTRICTED_LIMB_VIEWS:
            covered |= set(regions)
    assert set(ungoverned) == set(LIMB_REGION_ORDER) - covered


def test_grant_notes_name_real_views():
    for (view, quantity), note in A.GRANT_NOTES.items():
        assert isinstance(view, LimbViewId)
        assert quantity and note


def test_an_unregistered_view_is_an_error_not_a_silent_supporting():
    class Fake(str):
        pass

    with pytest.raises(Exception):
        A.authority_of(Fake("sheet_nonexistent"), LimbRegion.PALM)


def test_the_grant_says_it_is_not_a_human_gate():
    """The head's grant transcribes Gary's visual gate. This one does
    not, and must not be read as though it did."""
    assert A.GRANT_PROVENANCE["status"].startswith("PROPOSED")
    assert "Gary is the visual gate" in A.GRANT_PROVENANCE["therefore"]


def test_every_ungoverned_region_appears_in_the_prior_table():
    """A region with no PRIMARY view must have an entry saying what
    the Factory authors it from and what would settle it. Silence
    there is how a prior becomes invisible."""
    table = A.PRIOR_QUANTITIES_REFERENCE_CANNOT_SUPPLY
    named = set()
    for entry in table.values():
        named.add(entry["region"])
        named.update(entry.get("also", ()))
    for region in A.regions_with_no_primary_view():
        assert region in named, region


def test_every_prior_entry_says_what_would_settle_it():
    for key, entry in \
            A.PRIOR_QUANTITIES_REFERENCE_CANNOT_SUPPLY.items():
        assert entry["why_reference_cannot"], key
        assert entry["what_would_settle_it"], key
        assert entry["authored_as"], key


def test_the_impossible_answers_are_marked_impossible():
    """Three entries were corrected after the approved original was
    inspected: it is unrigged and single-object, so 'pose it' and
    'hide the cuff' are not available. The corrections must survive,
    or a later wave will plan the same impossible job."""
    table = A.PRIOR_QUANTITIES_REFERENCE_CANNOT_SUPPLY
    assert table["anatomical_wrist_radius"][
        "what_would_settle_it"].startswith("NOTHING THAT EXISTS")
    assert table["axilla_shape"][
        "what_would_settle_it"].startswith("NOTHING THAT EXISTS")
    assert table["thumb_trajectory"][
        "what_would_settle_it"].startswith("NOTHING ON THE SHEET")
    assert "component_map.json" in table[
        "anatomical_wrist_radius"]["what_would_settle_it"]
    assert "armatures: 0" in table["axilla_shape"][
        "what_would_settle_it"]
