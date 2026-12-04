"""Face assembly: inventory, state machines, acceptance records, schemas, eligibility (host only).

The 9f03d8ed / v5 / v6 hashes appear ONLY here as negative fixtures; the module itself has no denylist.
`synthetic_control: true` fixtures are never Relay evidence and never satisfy source fidelity or visual review.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from factory.qa import face_assembly as FA
from tests.unit.chronicle.region_glb import NODES_9F03D8ED, NODES_COMPLETE, make_glb

H = "a" * 64
REJECTED = {"9f03d8ed" + "0" * 56, "5" * 64, "6" * 64}  # negative fixtures: stand-ins for rejected predecessors


def _live_eligibility(sha):
    """Stand-in for the Lead's packet_guard.candidate_eligibility: a live join, not consulted by the module itself."""
    return (sha not in REJECTED, "rejected predecessor" if sha in REJECTED else "")


def _acceptance(**kw):
    r = {"schema": "region-acceptance/1", "state": "REGION_ACCEPTED", "product": "relay", "lineage": "relay-r1", "side": "left",
         "packet_sha256": H, "source_sha256": "b" * 64, "control_set_hash": "c" * 64, "verdict_ref": "verdict:gary:2026-10-08#1"}
    r.update(kw)
    return r


# --- inventory
def test_missing_and_duplicate_nodes_are_named():
    assert FA.inventory_problems(NODES_COMPLETE) == []
    assert any("Relay_LeftEye is missing" in p for p in FA.inventory_problems(NODES_9F03D8ED))
    p = FA.inventory_problems(NODES_COMPLETE + ["Relay_RightEye"])
    assert p == ["Relay_RightEye is duplicated (2 nodes)"]
    assert len(FA.inventory_problems([])) == 3


def test_glb_node_names_refuses_non_glb(tmp_path):
    p = tmp_path / "x.glb"
    p.write_bytes(b"not a glb at all, just text bytes")
    with pytest.raises(ValueError):
        FA.glb_node_names(p)
    make_glb(p, NODES_COMPLETE)
    assert FA.glb_node_names(p) == NODES_COMPLETE


# --- operations
def test_baseline_less_normal_assembly_is_refused_even_when_complete():
    assert any("no verified complete baseline" in x for x in FA.assembly_problems(NODES_COMPLETE, baseline=None))


def test_normal_assembly_needs_a_verified_baseline_state():
    bad = FA.assembly_problems(NODES_COMPLETE, baseline={"sha256": H, "state": "COMPLETE_ASSEMBLY_REVIEW_REQUIRED"})
    assert any("not VERIFIED_COMPLETE_BASELINE" in x for x in bad)
    assert FA.assembly_problems(NODES_COMPLETE, baseline={"sha256": H, "state": "VERIFIED_COMPLETE_BASELINE"}) == []


def test_unknown_operation_raises():
    with pytest.raises(ValueError):
        FA.assembly_problems(NODES_COMPLETE, operation="WHATEVER")


def test_baseline_construction_without_evidence_lists_every_unmet_precondition():
    r = FA.baseline_construction_report(NODES_COMPLETE)
    assert r["ok"] is False and {u["id"] for u in r["unmet"]} == set(FA.BASELINE_PRECONDITIONS)
    assert "state" not in r and r["authority"]["current"] is False
    assert FA.validate(r, "face-assembly") == []


def test_baseline_construction_reachable_with_a_synthetic_complete_control():
    ev = {k: True for k in FA.BASELINE_PRECONDITIONS}
    r = FA.baseline_construction_report(NODES_COMPLETE, evidence=ev, synthetic_control=True)
    assert r["ok"] is True and r["state"] == "COMPLETE_ASSEMBLY_REVIEW_REQUIRED"
    assert r["synthetic_control"] is True
    assert r["satisfies_source_fidelity"] is False and r["satisfies_visual_review"] is False
    assert r["authority"] == {"current": False, "certified": False, "promoted": False}
    assert FA.validate(r, "face-assembly") == []
    # the synthetic control still cannot hide a missing eye
    assert FA.baseline_construction_report(NODES_9F03D8ED, evidence=ev, synthetic_control=True)["ok"] is False


def test_rejected_predecessor_is_refused_through_the_injected_eligibility():
    bad = "9f03d8ed" + "0" * 56
    p = FA.assembly_problems(NODES_COMPLETE, baseline={"sha256": H, "state": "VERIFIED_COMPLETE_BASELINE"},
                             eligibility=_live_eligibility, candidate_sha256=bad)
    assert any("not eligible" in x for x in p)
    p = FA.assembly_problems(NODES_COMPLETE, baseline={"sha256": "5" * 64, "state": "VERIFIED_COMPLETE_BASELINE"},
                             eligibility=_live_eligibility)
    assert any("baseline" in x and "not eligible" in x for x in p)
    assert FA.assembly_problems(NODES_COMPLETE, operation="BASELINE_CONSTRUCTION", eligibility=_live_eligibility, candidate_sha256=H) == []
    # no eligibility callable => the module has no opinion (no hidden denylist)
    assert FA.assembly_problems(NODES_COMPLETE, operation="BASELINE_CONSTRUCTION", candidate_sha256=bad) == []


# --- state machines
@pytest.mark.parametrize("machine,states,edges", [
    ("region", FA.REGION_STATES, {("FOCUSED_DIAGNOSTIC_PASS", "REGION_REVIEW_REQUIRED"), ("REGION_REVIEW_REQUIRED", "REGION_ACCEPTED")}),
    ("assembly", FA.ASSEMBLY_STATES, {("REGION_ACCEPTED", "COMPLETE_ASSEMBLY_REVIEW_REQUIRED"),
                                      ("COMPLETE_ASSEMBLY_REVIEW_REQUIRED", "VERIFIED_COMPLETE_BASELINE")})])
def test_every_pair_of_each_machine(machine, states, edges):
    for a, b in itertools.product(states, states):
        assert FA.transition_allowed(machine, a, b) is ((a, b) in edges)


def test_diagnostic_fail_is_terminal_and_unknown_machine_raises():
    assert not any(FA.transition_allowed("region", "FOCUSED_DIAGNOSTIC_FAIL", d) for d in FA.REGION_STATES)
    with pytest.raises(ValueError):
        FA.transition_allowed("nope", "a", "b")


def test_review_required_assembly_has_no_authority():
    assert FA.authority_of("COMPLETE_ASSEMBLY_REVIEW_REQUIRED") == {"current": False, "certified": False, "promoted": False}
    assert FA.authority_of("REGION_ACCEPTED")["current"] is False
    assert FA.authority_of("VERIFIED_COMPLETE_BASELINE") == {"current": True, "certified": False, "promoted": False}


# --- region acceptance
SYNTHETIC_LOOKUP_OK = lambda record: (True, "SYNTHETIC lookup used only by this test; no such live lookup exists")
SYNTHETIC_LOOKUP_NO = lambda record: (False, "no verdict row binds these bytes")


def test_a_well_formed_acceptance_is_unverified_without_a_live_lookup_and_clean_only_with_one():
    """Shape validity is not acceptance: with no live, hash-bound verdict lookup the record is reported UNVERIFIED and never validates clean."""
    out = FA.region_acceptance_problems(_acceptance(), live_packet_sha256=H)
    assert out and all("UNVERIFIED" in x for x in out), out
    assert FA.region_acceptance_problems(_acceptance(), live_packet_sha256=H, verdict_lookup=SYNTHETIC_LOOKUP_OK) == []
    assert any("lookup refused" in x for x in FA.region_acceptance_problems(_acceptance(), live_packet_sha256=H, verdict_lookup=SYNTHETIC_LOOKUP_NO))


def test_acceptance_stale_superseded_missing_verdict():
    assert any("stale" in x for x in FA.region_acceptance_problems(_acceptance(), live_packet_sha256="d" * 64))
    assert any("UNMEASURED" in x for x in FA.region_acceptance_problems(_acceptance()))
    assert any("voided" in x for x in FA.region_acceptance_problems(_acceptance(superseded_by="acc-2"), live_packet_sha256=H))
    assert any("voided" in x for x in FA.region_acceptance_problems(_acceptance(), live_packet_sha256=H, superseded=True))
    for blank in ("", "   "):
        p = FA.region_acceptance_problems(_acceptance(verdict_ref=blank), live_packet_sha256=H)
        assert any("verdict" in x for x in p)
    r = _acceptance()
    del r["verdict_ref"]
    assert FA.region_acceptance_problems(r, live_packet_sha256=H)
    assert any("synthetic" in x for x in FA.region_acceptance_problems(_acceptance(synthetic_control=True), live_packet_sha256=H))


# --- schemas: valid + invalid each
def _packet(**kw):
    r = {"schema": "region-packet/1", "packet_kind": "REGION_ONLY", "authored_sides": ["right"], "result_kind": "FOCUSED_DIAGNOSTIC_PASS",
         "certifiable": False, "source_sha256": H}
    r.update(kw)
    return r


def test_region_packet_schema():
    assert FA.validate(_packet(), "region-packet") == []
    for bad in (_packet(certifiable=True), _packet(packet_kind="COMPLETE"), _packet(authored_sides=[]), _packet(result_kind="PASS"),
                _packet(source_sha256="xyz")):
        assert FA.validate(bad, "region-packet"), bad


def test_region_acceptance_schema():
    assert FA.validate(_acceptance(), "region-acceptance") == []
    for bad in (_acceptance(side="middle"), _acceptance(verdict_ref=""), _acceptance(state="VERIFIED_COMPLETE_BASELINE"),
                _acceptance(packet_sha256="short")):
        assert FA.validate(bad, "region-acceptance"), bad


def test_face_assembly_schema():
    good = FA.baseline_construction_report(NODES_COMPLETE)
    assert FA.validate(good, "face-assembly") == []
    assert FA.validate({**good, "operation": "FREEFORM"}, "face-assembly")
    assert FA.validate({**good, "satisfies_visual_review": True}, "face-assembly")
    assert FA.validate({**good, "synthetic_control": True, "authority": {"current": True, "certified": False, "promoted": False}}, "face-assembly")
    with pytest.raises(ValueError):
        FA.validate({}, "no-such-schema")


# --- protected regions
def _inv(n=6):
    rng = np.random.default_rng(1)
    return {"objects": list(NODES_COMPLETE), "materials": ["skin", "eye"], "positions": rng.normal(size=(n, 3)),
            "uvs": rng.random((n, 2)), "normals": rng.normal(size=(n, 3)), "shape_keys": {"Blink": rng.normal(size=(n, 3))}}


def test_protected_regions_identical_and_changed():
    a = _inv()
    b = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in a.items()}
    b["shape_keys"] = {"Blink": a["shape_keys"]["Blink"].copy()}
    assert FA.protected_region_problems(a, b) == []
    b["positions"][2] += 0.5
    assert any("positions changed" in x for x in FA.protected_region_problems(a, b))
    assert FA.protected_region_problems(a, b, transition_vertices=[2]) == []  # inside the declared transition region
    b["materials"] = ["skin"]
    b["objects"] = ["Relay_Body"]
    del b["uvs"]
    p = FA.protected_region_problems(a, b, transition_vertices=[2])
    assert {"materials changed", "object identity changed"} <= set(p) and any("uvs inventory missing" in x for x in p)
