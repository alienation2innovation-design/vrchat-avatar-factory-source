"""The repair loop catches its own failures (tools/phase/repair_cycle.py on top of visual_review): synthetic fixtures built from the actual trousers situation (crumpled lobe vs smooth drape, a numeric pass beside a visible defect), differently
proportioned and posed.  Synthetic coverage of the loop's decisions only; no other avatar has been run through it."""
import hashlib

import numpy as np
import pytest

from tests.unit.pipeline.test_fit_ops import POSES, ellipsoid, pose
from tests.unit.pipeline.test_visual_review import approved_references      # noqa: F401  (autouse fixture: the approved reference images of the registry fixtures)
from tools.phase import repair_cycle as RC, visual_review as VR

SHA_A, SHA_B = "a" * 64, "b" * 64
POLICY = {"cloth": {"allowed": {"CRUMPLE": ["relax_displacement_field", "membrane_fair", "projection_to_source"], "*": ["projection_to_source"]}, "forbidden": []},
          "rigid_jewelry": {"allowed": {"*": ["rigid_refit", "local_boolean_cleanup"]}, "forbidden": ["relax_displacement_field", "membrane_fair", "projection_to_source"]}}


INV = ("G1", "G2", "G3")                                                 # a stage-defined inventory (any product's own)


def test_a_numeric_pass_cannot_clear_a_serious_visible_defect(tmp_path, monkeypatch):
    from tests.unit.pipeline import test_visual_review as TVR
    monkeypatch.setattr(TVR, "LIN", "L")
    for v in VR.REQUIRED_VIEWS:
        TVR._review(tmp_path, v)
    TVR._obs(tmp_path, "front")                                                       # one SERIOUS observation on exactly these bytes
    s = RC.stage_status("replay", {"G1": True, "G2": True, "G3": True}, TVR.CAND, inventory=INV, later_stage=("T17", "bake"), repo=tmp_path, lineage="L")
    assert s["numeric_readiness"] == "PASS" and s["overall"] == "BLOCKED_VISIBLE_DEFECT"
    assert s["gary_approval"] == "NOT_GRANTED" and s["later_stage_pending"] == ["T17", "bake"]


def test_a_missing_required_review_cannot_become_acceptance(tmp_path):
    s = RC.stage_status("replay", {"G1": True, "G2": True, "G3": True}, SHA_A, inventory=INV, repo=tmp_path)             # an empty registry: nothing was reviewed
    assert s["automated_visual"] == "UNVERIFIED" and s["overall"] == "NOT_QUALIFIED_VISUAL_UNVERIFIED"


def test_the_complete_review_of_exactly_this_candidate_qualifies_and_nothing_else_does(tmp_path, monkeypatch):
    from tests.unit.pipeline import test_visual_review as TVR
    monkeypatch.setattr(TVR, "LIN", "L")
    for v in VR.REQUIRED_VIEWS:
        TVR._review(tmp_path, v)
    ok = {"G1": True, "G2": True, "G3": True}
    assert RC.stage_status("replay", ok, TVR.CAND, inventory=INV, repo=tmp_path, lineage="L")["overall"] == "QUALIFIED_FOR_ATTEMPT"
    assert RC.stage_status("replay", ok, TVR.NEXT, inventory=INV, repo=tmp_path, lineage="L")["overall"] == "NOT_QUALIFIED_VISUAL_UNVERIFIED"          # another candidate's bytes
    assert RC.stage_status("replay", {**ok, "G2": False}, TVR.CAND, inventory=INV, repo=tmp_path, lineage="L")["overall"] == "NOT_QUALIFIED_NUMERIC"        # a failing gate, however good the review


def test_an_unmeasured_gate_is_unmeasured_not_a_pass(tmp_path):
    s = RC.stage_status("replay", {"G1": True, "G2": None, "G3": True}, SHA_A, inventory=INV, repo=tmp_path)
    assert s["numeric_readiness"] == "UNMEASURED" and s["overall"] == "NOT_QUALIFIED_NUMERIC" and s["unmeasured_gates"] == ["G2"]


@pytest.mark.parametrize("gates", [
    {},                                                                  # codex: stage_status("replay", {}, {"status": "REVIEWED"}) was QUALIFIED_FOR_ATTEMPT
    {"G2": "FAIL"},                                                      # codex: {"T12": "FAIL"} with a REVIEWED visual was QUALIFIED_FOR_ATTEMPT
    {"G1": True, "G2": True},                                            # a required gate has no evidence
    {"G1": True, "G2": True, "G3": 1},                                   # a truthy non-boolean
    {"G1": True, "G2": True, "G3": "PASS"},
    {"G1": True, "G2": True, "G3": True, "G9": True},                    # a gate nobody classified
    None, [], "ok",
])
def test_missing_empty_or_malformed_gate_evidence_is_refused(tmp_path, gates):
    with pytest.raises(RC.RepairCycleError):
        RC.stage_status("replay", gates, SHA_A, inventory=INV, repo=tmp_path)


@pytest.mark.parametrize("inventory", [(), [], None, ("G1", "G1"), ("G1", ""), "G1"])
def test_a_missing_or_malformed_stage_inventory_is_refused(tmp_path, inventory):
    with pytest.raises(RC.RepairCycleError):
        RC.stage_status("replay", {"G1": True}, SHA_A, inventory=inventory, repo=tmp_path)


def test_the_visual_verdict_cannot_be_handed_in_and_the_candidate_must_be_named(tmp_path):
    with pytest.raises(TypeError):
        RC.stage_status("replay", {"G1": True, "G2": True, "G3": True}, SHA_A, {"status": "REVIEWED"}, inventory=INV, repo=tmp_path)        # no visual argument exists any more
    with pytest.raises(RC.RepairCycleError):
        RC.stage_status("replay", {"G1": True, "G2": True, "G3": True}, "not-a-sha", inventory=INV, repo=tmp_path)
    with pytest.raises(RC.RepairCycleError):
        RC.stage_status("replay", {"G1": True, "G2": True, "G3": True}, SHA_A, inventory=INV, repo=tmp_path, gary_approval="APPROVED")


def test_reviews_of_a_different_candidate_do_not_certify_this_one(tmp_path):
    p = tmp_path / VR.STORE
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"schema": VR.SCHEMA, "kind": "view_review", "id": "vr-%04d" % i, "candidate_sha256": SHA_A, "component": "trousers", "view": v, "verdict": "CLEAN", "notes": "x", "product": "lord-z"} for i, v in enumerate(VR.REQUIRED_VIEWS)]
    p.write_text("".join(__import__("json").dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert VR.status(SHA_B, repo=tmp_path)["status"] == "UNVERIFIED"
    assert VR.status(SHA_B, repo=tmp_path)["missing_views"] == list(VR.REQUIRED_VIEWS)


def test_a_defect_record_needs_the_exact_image_and_keeps_facts_apart_from_hypotheses(tmp_path):
    img = tmp_path / "v.png"
    img.write_bytes(b"png-bytes")
    good = {"product": "lord-z", "source_sha256": SHA_A, "candidate_sha256": SHA_B, "region": "front-right hip", "view": "hip_front_right", "evidence_image": {"path": str(img), "sha256": hashlib.sha256(b"png-bytes").hexdigest()},
            "symptom": "crumpled wrinkles", "severity": "SERIOUS", "measured": {"fine3mm_p95": 0.394}, "hypotheses": ["lobe flatten direction noise"], "intended_appearance": "smooth drape", "acceptance_criterion": "no crumple at 3 mm scale"}
    assert RC.defect_record(good, repo=tmp_path)["id"] == "dr-0001"
    with pytest.raises(RC.RepairCycleError):
        RC.defect_record({**good, "evidence_image": {"path": str(img), "sha256": "0" * 64}}, repo=tmp_path)             # a different/stale image
    with pytest.raises(RC.RepairCycleError):
        RC.defect_record({**good, "hypotheses": "it is the lobe flatten"}, repo=tmp_path)                                # a hypothesis string in place of the separate list
    with pytest.raises(RC.RepairCycleError):
        RC.defect_record({k: v for k, v in good.items() if k != "source_sha256"}, repo=tmp_path)                         # not bound to the untouched source


def test_repeated_ineffective_repairs_are_detected_and_a_method_is_never_repeated():
    st = lambda p: {"fine3mm_p95": p, "p95": 1.0}
    flat = [{"attempt": 1, "method": "m1", "metrics": {"r": st(0.40)}}, {"attempt": 2, "method": "m1", "metrics": {"r": st(0.39)}}, {"attempt": 3, "method": "m1", "metrics": {"r": st(0.39)}}]
    assert RC.ineffective(flat, "r")
    good = flat[:1] + [{"attempt": 2, "method": "m2", "metrics": {"r": st(0.30)}}, {"attempt": 3, "method": "m2", "metrics": {"r": st(0.20)}}]
    assert not RC.ineffective(good, "r")
    assert RC.next_method(POLICY, "cloth", "CRUMPLE", []) == "relax_displacement_field"
    assert RC.next_method(POLICY, "cloth", "CRUMPLE", ["relax_displacement_field"]) == "membrane_fair"
    with pytest.raises(RC.MethodsExhausted):
        RC.next_method(POLICY, "cloth", "CRUMPLE", ["relax_displacement_field", "membrane_fair", "projection_to_source"])


def test_rigid_items_never_receive_a_cloth_smoothing_method():
    tried = []
    seen = []
    while True:
        try:
            m = RC.next_method(POLICY, "rigid_jewelry", "CRUMPLE", tried)
        except RC.MethodsExhausted:
            break
        seen.append(m)
        tried.append(m)
    assert seen == ["rigid_refit", "local_boolean_cleanup"]
    with pytest.raises(RC.RepairCycleError):
        RC.next_method(POLICY, "unknown_class", "CRUMPLE", [])


def test_a_damaging_correction_rolls_back_and_an_improving_one_is_kept_as_best():
    s = lambda p: {"fine3mm_p95": p}
    best = {"gates": {"T5": True, "T12": True}, "regions": {"fr": s(0.40), "br": s(0.36), "waist": s(0.30)}, "visual": "UNVERIFIED"}
    ok = {"gates": {"T5": True, "T12": True}, "regions": {"fr": s(0.34), "br": s(0.35), "waist": s(0.30)}, "visual": "UNVERIFIED", "target": ["fr"]}
    assert RC.decide(best, ok)["decision"] == "ACCEPT_AS_BEST"
    breaks_gate = {**ok, "gates": {"T5": True, "T12": False}}
    assert RC.decide(best, breaks_gate)["decision"] == "ROLLBACK"
    damages_other = {**ok, "regions": {"fr": s(0.34), "br": s(0.36), "waist": s(0.40)}}
    r = RC.decide(best, damages_other)
    assert r["decision"] == "ROLLBACK" and any("waist" in x for x in r["reasons"])
    no_effect = {**ok, "regions": {"fr": s(0.399), "br": s(0.36), "waist": s(0.30)}}
    assert RC.decide(best, no_effect)["decision"] == "ROLLBACK"
    visibly_broken = {**ok, "visual": "BLOCKED"}
    assert RC.decide(best, visibly_broken)["decision"] == "ROLLBACK"


def crumple(V, F, amp, seed):
    """vertex-to-vertex noise along the vertex normal-ish direction (radial about the centroid): the crumple of the lobe flatten, at mm scale"""
    rng = np.random.default_rng(seed)
    d = V - V.mean(0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return V + d * rng.normal(0, amp, len(V))[:, None]


@pytest.mark.parametrize("prop", [(0.10, 0.07, 0.55), (0.22, 0.16, 0.30), (0.15, 0.15, 0.17)])
@pytest.mark.parametrize("pz", POSES)
def test_the_region_measure_sees_a_crumple_the_same_in_any_pose_and_proportion_and_ranks_it_above_a_smooth_surface(prop, pz):
    a, b, c = prop
    V, F = ellipsoid(a, b, c, nu=140, nv=90)
    centre = V[np.argmax(V[:, 0])]
    reg_local = {"r": {"centre": centre, "radius_m": 0.03 * max(prop) / 0.15 * 1.0 + 0.02}}
    smooth = RC.evaluate_regions(V, F, reg_local)["r"]
    rough_V = crumple(V, F, 0.0004, 1)
    rough = RC.evaluate_regions(rough_V, F, reg_local)["r"]
    assert rough["fine3mm_p95"] > 1.5 * smooth["fine3mm_p95"]
    R, t = POSES[pz]
    posed = RC.evaluate_regions(pose(rough_V, pz), F, {"r": {"centre": R @ centre + t, "radius_m": reg_local["r"]["radius_m"]}})["r"]
    assert abs(posed["fine3mm_p95"] - rough["fine3mm_p95"]) < 0.08 * rough["fine3mm_p95"] + 0.01       # same value under a rigid motion (sampling noise only)
