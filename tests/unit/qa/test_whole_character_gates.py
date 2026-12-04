"""The whole-character gates derive the present and read only bound facts.

A gate reads a number ONLY through measuredfacts.measurement_of, which
re-reads and re-hashes the receipt, so these tests build real receipts
and real envelopes on disk. There is no in-memory shortcut, and that is
the point.
"""
from __future__ import annotations

import pytest

from factory.qa import measuredfacts as M
from factory.qa import wholecharacter as W

from tests.unit.qa.test_measured_facts import repo, sha  # noqa: F401

OP = "lord-z-phase1-run-1"


def fact(repo, measurement, *, instrument="instance_census", name=None,
         **over):
    name = name or f"{instrument}-{abs(hash(str(measurement))) % 10 ** 8}.json"
    path = repo / "docs/r14/evidence" / name
    _, digest = M.write_receipt(path, measurement=measurement,
                                instrument=instrument,
                                instrument_version="1", operation_id=OP)
    env = M.envelope(
        receipt_path=f"docs/r14/evidence/{name}", receipt_sha256=digest,
        candidate_path="builds/candidate.blend",
        candidate_sha256=sha(repo / "builds/candidate.blend"),
        input_geometry_path="builds/master.blend",
        input_geometry_sha256=sha(repo / "builds/master.blend"),
        instrument=instrument, instrument_version="1", operation_id=OP)
    env.update(over)
    return env


def ctx(repo, **over):
    base = {
        "repo_root": repo,
        "operation_id": OP,
        "candidate_sha256": sha(repo / "builds/candidate.blend"),
        "lineage_id": "lord-z-full-rebuild-v1",
        "active_candidates": [sha(repo / "builds/candidate.blend")],
        "historical_candidates": [],
        "live_region_events": [],
        "superseded_region_events": [],
        "allocation_total": 70000,
        "facts": [],
    }
    base.update(over)
    return base


def run(name, values):
    return W.BY_NAME[name].check(values)


# --- every gate names a real incident ---------------------------------

def test_every_gate_names_a_real_incident_it_would_have_caught():
    for gate in W.GATES:
        assert gate.fails_on, f"{gate.name} has no fails_on"


def test_there_are_seven_gates_one_per_documented_failure():
    assert len(W.GATES) == 7
    assert len(W.BY_NAME) == 7


# --- self-reported measurements ---------------------------------------

def test_a_self_asserted_instance_count_is_refused(repo):
    passed, _, _ = run("visible_feature_instances_from_a_measurement_receipt",
                       ctx(repo, instances_fact={"counted_by": "ray_crossings",
                                                 "instances": 1}))
    assert passed is False


def test_a_bound_receipt_of_one_instance_passes(repo):
    passed, measured, _ = run(
        "visible_feature_instances_from_a_measurement_receipt",
        ctx(repo, instances_fact=fact(
            repo, {"instances": 1, "method": "ray_crossings"})))
    assert passed is True
    assert measured == 1


def test_two_stacked_instances_are_refused_even_at_zero_collision(repo):
    passed, measured, _ = run(
        "visible_feature_instances_from_a_measurement_receipt",
        ctx(repo, instances_fact=fact(
            repo, {"instances": 2, "collisions": 0,
                   "method": "ray_crossings"})))
    assert passed is False
    assert measured == 2


def test_a_count_by_object_name_is_refused_however_it_is_bound(repo):
    passed, measured, limit = run(
        "visible_feature_instances_from_a_measurement_receipt",
        ctx(repo, instances_fact=fact(
            repo, {"instances": 1, "method": "object_name"})))
    assert passed is False
    assert (measured, limit) == ("object_name", "ray_crossings")


def test_a_tampered_receipt_cannot_deliver_a_number(repo):
    env = fact(repo, {"instances": 1, "method": "ray_crossings"})
    env["receipt_sha256"] = "0" * 64
    passed, _, _ = run("visible_feature_instances_from_a_measurement_receipt",
                       ctx(repo, instances_fact=env))
    assert passed is False


def test_a_fact_measured_on_a_different_candidate_is_refused(repo):
    values = ctx(repo, facts=[fact(repo, {"instances": 1})],
                 candidate_sha256="d" * 64)
    assert run("measured_facts_are_bound", values)[0] is False


def test_a_fact_bound_to_this_candidate_and_run_passes(repo):
    values = ctx(repo, facts=[fact(repo, {"instances": 1})])
    assert run("measured_facts_are_bound", values)[0] is True


# --- live state, not surviving records --------------------------------

def test_a_historical_rejected_candidate_does_not_refuse_the_present(repo):
    """m4-m10 are preserved as rejected evidence by instruction. Their
    files, receipts and directory names all still exist, and none of
    that says anything about what this operation is building."""
    passed, _, _ = run("one_active_candidate_for_this_operation", ctx(
        repo, historical_candidates=["m4", "m5", "m6", "m7", "m8", "m9",
                                     "m10", "s1", "s2", "v16"]))
    assert passed is True


def test_two_candidates_active_in_one_operation_are_refused(repo):
    assert run("one_active_candidate_for_this_operation",
               ctx(repo, active_candidates=["a" * 64, "b" * 64]))[0] is False


def test_a_superseded_region_freeze_does_not_refuse_the_live_lineage(repo):
    passed, _, _ = run(
        "no_region_frozen_promoted_or_approved_in_the_current_lineage",
        ctx(repo, superseded_region_events=[
            {"kind": "freeze", "component": "torso-back-pelvis",
             "lineage_id": "lord-z-full-rebuild-v1"}]))
    assert passed is True


def test_a_region_event_from_another_lineage_does_not_refuse(repo):
    passed, _, _ = run(
        "no_region_frozen_promoted_or_approved_in_the_current_lineage",
        ctx(repo, live_region_events=[
            {"kind": "freeze", "component": "head-face-ears",
             "lineage_id": "some-other-lineage"}]))
    assert passed is True


def test_a_region_freeze_in_the_live_lineage_is_refused(repo):
    passed, _, _ = run(
        "no_region_frozen_promoted_or_approved_in_the_current_lineage",
        ctx(repo, live_region_events=[
            {"kind": "freeze", "component": "upper-garments",
             "lineage_id": "lord-z-full-rebuild-v1"}]))
    assert passed is False


def test_a_region_visual_decision_in_the_live_lineage_is_refused(repo):
    passed, _, _ = run(
        "no_region_frozen_promoted_or_approved_in_the_current_lineage",
        ctx(repo, live_region_events=[
            {"kind": "decided", "component": "upper-garments",
             "lineage_id": "lord-z-full-rebuild-v1"}]))
    assert passed is False


def test_an_underivable_lineage_refuses_rather_than_guessing(repo):
    passed, measured, _ = run(
        "no_region_frozen_promoted_or_approved_in_the_current_lineage",
        ctx(repo, lineage_id=W.ABSENT))
    assert passed is False
    assert "not derivable" in str(measured)


# --- the remaining documented failures --------------------------------

def test_a_deny_list_subject_selector_is_refused(repo):
    passed, _, _ = run("render_subjects_are_an_allow_list", ctx(
        repo, subject_selector_fact=fact(
            repo, {"selector_kind": "deny_list_by_prefix"},
            instrument="subject_selector")))
    assert passed is False


def test_an_allow_list_subject_selector_passes(repo):
    passed, _, _ = run("render_subjects_are_an_allow_list", ctx(
        repo, subject_selector_fact=fact(
            repo, {"selector_kind": "allow_list"},
            instrument="subject_selector")))
    assert passed is True


def test_a_surviving_scaffold_is_refused(repo):
    passed, measured, _ = run(
        "no_duplicate_or_scaffolding_object_in_the_active_candidate", ctx(
            repo, duplicates_fact=fact(
                repo, {"duplicates": 0, "scaffolding": 2},
                instrument="duplicate_census")))
    assert passed is False
    assert measured == 2


def test_a_self_asserted_triangle_count_is_refused(repo):
    passed, _, _ = run("triangles_within_the_current_allocation",
                       ctx(repo, triangles_fact={"triangles": 69000}))
    assert passed is False


def test_seventy_thousand_and_one_measured_triangles_fails(repo):
    passed, measured, limit = run(
        "triangles_within_the_current_allocation",
        ctx(repo, triangles_fact=fact(repo, {"triangles": 70001},
                                      instrument="triangle_census")))
    assert passed is False
    assert (measured, limit) == (70001, 70000)


def test_exactly_seventy_thousand_passes(repo):
    passed, _, _ = run("triangles_within_the_current_allocation",
                       ctx(repo, triangles_fact=fact(
                           repo, {"triangles": 70000},
                           instrument="triangle_census")))
    assert passed is True


def test_an_allocation_cannot_raise_the_ceiling(repo):
    """A live allocation may be smaller than 70,000 and never larger."""
    passed, _, limit = run("triangles_within_the_current_allocation", ctx(
        repo, allocation_total=120000,
        triangles_fact=fact(repo, {"triangles": 80000},
                            instrument="triangle_census")))
    assert passed is False
    assert limit == 70000


# --- reachable from the compiler --------------------------------------

def test_all_gates_resolve_by_name_from_the_compiler():
    from factory.workflow.compile import _gate_registries
    known = set()
    for registry in _gate_registries():
        known.update(registry["gates"])
    for gate in W.GATES:
        assert gate.name in known, f"{gate.name} is not reachable"


def test_register_all_is_defined_and_not_called_at_import():
    from factory.motion import gates as library
    assert callable(W.register_all)
    for name in W.REGISTERED_GATE_NAMES:
        assert name not in library.GATE_LIBRARY, (
            f"{name} was registered as an import side effect, which makes "
            f"len(GATE_LIBRARY) depend on import order")


# --- live_state joins real producers ----------------------------------

def test_live_state_names_a_producer_for_every_field():
    from pathlib import Path
    repo = Path(__file__).resolve().parents[3]
    state = W.live_state(repo, operation_id=OP)
    assert state["operation_id"] == OP
    assert state["producers"], "live_state must say where each field came from"


def test_live_state_reports_scheduler_authority_as_declared():
    """UNRESOLVED is a DECLARED value, not an absent field."""
    from pathlib import Path
    repo = Path(__file__).resolve().parents[3]
    state = W.live_state(repo, operation_id=OP)
    if "scheduler_authority" in state:
        assert state["scheduler_authority"] == W.UNRESOLVED
        assert not any(a.startswith("scheduler_authority")
                       for a in state["absent"])


def test_live_state_cross_checks_the_lineage_in_both_declarations():
    from pathlib import Path
    repo = Path(__file__).resolve().parents[3]
    state = W.live_state(repo, operation_id=OP)
    sources = state.get("lineage_sources")
    if sources:
        assert set(sources) == {"mission.load_direct_plan",
                                "contracts.load_foundation"}
        assert state["lineage_id"] == "lord-z-full-rebuild-v1"
