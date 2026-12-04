# -*- coding: utf-8 -*-
"""The station resolver, pinned (Gary's ruling, 2026-09-24).

Every fixture is a record that WOULD have produced the stale conclusion,
asserted to no longer produce it. The live defect it replaces: an older
`UNMEASURED` in `foundation.json` was read as "the avatar has no wrist
station", while `pre-authoring-geometry.json` -- BINDS, same lineage, same
approved GLB, seven days later -- carried both wrist rings.
"""
import pytest

from factory.components import stations as ST


def unmeasured(name, **kw):
    return ST.Candidate(name=name, kind=ST.UNMEASURED, source=kw.pop("source", "old/foundation.json"),
                        authority=kw.pop("authority", "BINDS"), utc=kw.pop("utc", "2026-09-11T00:00:00Z"), **kw)


def section(name, **kw):
    return ST.Candidate(name=name, kind=ST.SECTION, source=kw.pop("source", "new/pre-authoring-geometry.json"),
                        authority=kw.pop("authority", "BINDS"), utc=kw.pop("utc", "2026-09-18T00:00:00Z"),
                        value=kw.pop("value", {"station": {"t": 0.7375}}), **kw)


def test_an_older_unmeasured_never_overrides_a_newer_binding_measurement():
    """The exact defect, in one line."""
    ans = ST.resolve_station(".", "wrist-left", wanted=ST.SECTION, scan=False, extra=[
        unmeasured("wrist-left", lineage_id="L", subject_sha256="s"),
        section("wrist-left", lineage_id="L", subject_sha256="s")])
    assert ans.resolved, ans.refusals
    assert ans.kind == ST.SECTION
    assert "pre-authoring" in ans.source


def test_the_unmeasured_record_does_not_even_have_to_be_older():
    """Order is not the reason it loses. A measurement outranks an absence."""
    ans = ST.resolve_station(".", "wrist-left", wanted=ST.SECTION, scan=False, extra=[
        unmeasured("wrist-left", lineage_id="L", subject_sha256="s", utc="2027-01-01T00:00:00Z"),
        section("wrist-left", lineage_id="L", subject_sha256="s", utc="2020-01-01T00:00:00Z")])
    assert ans.resolved
    assert ans.kind == ST.SECTION


def test_chronology_alone_decides_nothing_between_two_measurements():
    """Two binding measurements, same subject, same lineage, neither superseding.

    The later one does NOT win. This is the rule that stops the next reader
    from picking a date and calling it live state.
    """
    a = section("wrist-left", source="a.json", lineage_id="L", subject_sha256="s", utc="2026-09-18T00:00:00Z")
    b = section("wrist-left", source="b.json", lineage_id="L", subject_sha256="s", utc="2026-09-19T00:00:00Z")
    ans = ST.resolve_station(".", "wrist-left", wanted=ST.SECTION, scan=False, extra=[a, b])
    assert not ans.resolved
    assert any("later date does not decide" in r for r in ans.refusals)


def test_a_declared_supersession_does_decide_it():
    a = section("wrist-left", source="a.json", lineage_id="L", subject_sha256="s")
    b = section("wrist-left", source="b.json", lineage_id="L", subject_sha256="s", supersedes=("a.json",))
    ans = ST.resolve_station(".", "wrist-left", wanted=ST.SECTION, scan=False, extra=[a, b])
    assert ans.resolved
    assert ans.source == "b.json"


def test_the_join_is_over_the_subject_hash_not_just_the_name():
    a = section("wrist-left", source="a.json", lineage_id="L", subject_sha256="subject-one")
    b = section("wrist-left", source="b.json", lineage_id="L", subject_sha256="subject-two")
    ans = ST.resolve_station(".", "wrist-left", wanted=ST.SECTION, scan=False, extra=[a, b])
    assert not ans.resolved
    assert any("different subjects" in r for r in ans.refusals)


def test_the_join_is_over_the_lineage_too():
    a = section("wrist-left", source="a.json", lineage_id="lineage-one", subject_sha256="s")
    b = section("wrist-left", source="b.json", lineage_id="lineage-two", subject_sha256="s")
    ans = ST.resolve_station(".", "wrist-left", wanted=ST.SECTION, scan=False, extra=[a, b])
    assert not ans.resolved
    assert any("lineages" in r for r in ans.refusals)


def test_a_section_is_not_silently_returned_as_a_pivot():
    """The substitution Gary's wrist rule forbids, and the elbow's own history.

    A measured limb section is an input to finding the bend pivot. Handed back
    as the pivot, it is how a bone ends up 49-55 mm from the joint it names.
    """
    ans = ST.resolve_station(".", "wrist-left", wanted=ST.PIVOT, scan=False, extra=[
        section("wrist-left", lineage_id="L", subject_sha256="s")])
    assert not ans.resolved
    assert any("is not a PIVOT" in r for r in ans.refusals)


def test_a_connector_is_not_a_pivot_either():
    conn = ST.Candidate(name="wrist-left", kind=ST.CONNECTOR, source="h4.json", authority="BINDS",
                        lineage_id="L", subject_sha256="s", value={"station_mm": -58.364})
    ans = ST.resolve_station(".", "wrist-left", wanted=ST.PIVOT, scan=False, extra=[conn])
    assert not ans.resolved
    assert any("is not a PIVOT" in r for r in ans.refusals)


def test_everything_unmeasured_refuses_rather_than_guessing():
    ans = ST.resolve_station(".", "knee-left", wanted=ST.SECTION, scan=False, extra=[
        unmeasured("knee-left", lineage_id="L", subject_sha256="s")])
    assert not ans.resolved
    assert any("UNMEASURED" in r for r in ans.refusals)
    assert ans.value is None


def test_a_station_no_record_mentions_refuses_and_says_so():
    ans = ST.resolve_station(".", "there-is-no-such-joint", wanted=ST.SECTION)
    assert not ans.resolved
    assert ans.refusals == ["no record mentions this station"]


# ---------------------------------------------------------------------
# against the live tree
# ---------------------------------------------------------------------
def test_the_live_tree_resolves_both_wrists_as_sections():
    """The regression in its real setting: the wrist IS measured."""
    for name, t in (("wrist-left", 0.7375), ("wrist-right", 0.779167)):
        ans = ST.resolve_station(".", name, wanted=ST.SECTION)
        assert ans.resolved, (name, ans.refusals)
        assert ans.source.endswith("pre-authoring-geometry.json")
        assert ans.value["station"]["t"] == pytest.approx(t)
        assert ans.value["centroid_m"] and ans.value["normal"]


def test_the_live_tree_refuses_to_call_a_wrist_section_a_pivot():
    ans = ST.resolve_station(".", "wrist-left", wanted=ST.PIVOT)
    assert not ans.resolved
    assert any("is not a PIVOT" in r for r in ans.refusals)


@pytest.mark.parametrize("name", ["hip-left", "hip-right", "knee-left", "knee-right"])
def test_the_live_tree_still_has_no_hip_or_knee_station(name):
    """The half of my claim that survived the join, pinned so it cannot drift."""
    ans = ST.resolve_station(".", name, wanted=ST.SECTION)
    assert not ans.resolved
    assert ans.value is None
