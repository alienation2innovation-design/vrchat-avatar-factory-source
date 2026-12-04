"""Region mechanics: a region's mechanical status is computed from its own avatar's evidence FOR ONE CANDIDATE (factory/avatar/region_mechanics.py, contracts/workflow/region-mechanics.json).

The negative fixtures are the point: each is a record that WOULD pass a reader that believes what it is told.  Review rounds kept as named controls:
Codex 2026-11-12 (codex-region-review-4ac4494p) and Codex update 34 (codex-region-review-update34-mncey_hc)."""
import copy
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from factory.avatar import region_mechanics as RM

REPO = Path(__file__).resolve().parents[3]
SHA_A = "a" * 64


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _motion_doc(cand, export_sha=None, driver="recorded_runtime"):
    """a motion-evidence file whose CONTENTS say what moved: one pose per movement family a ball joint needs"""
    rest = {"elevation_deg": -40.0, "flexion_deg": 0.0, "axial_twist_deg": 0.0}
    co = {"status": "RECORDED"}
    d = {"schema": RM.MOTION_SCHEMA, "candidate_sha256": cand, "driver_kind": driver, "derived_from": [],
         "poses": {"raise": {"region": None, "rest": rest, "requested": {"elevation_deg": 45.0}, "achieved": {**rest, "elevation_deg": 44.6}, "tolerance": 2.0, "coordination": co},
                   "reach": {"region": None, "rest": rest, "requested": {"flexion_deg": 60.0}, "achieved": {**rest, "flexion_deg": 59.2}, "tolerance": 2.0, "coordination": co},
                   "turn": {"region": None, "rest": rest, "requested": {"axial_twist_deg": 40.0}, "achieved": {**rest, "axial_twist_deg": 39.5}, "tolerance": 2.0, "coordination": co}}}
    if export_sha:
        d["driven_asset_sha256"] = export_sha
    return d


@pytest.fixture()
def repo(tmp_path):
    (tmp_path / "contracts/workflow").mkdir(parents=True)
    shutil.copy(REPO / RM.CONTRACT, tmp_path / RM.CONTRACT)
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/candidate.blend").write_bytes(b"candidate A bytes")
    (tmp_path / "assets/candidate_b.blend").write_bytes(b"candidate B bytes: a later build")
    (tmp_path / "assets/candidate.fbx").write_bytes(b"export of A")
    a, e = _sha(tmp_path / "assets/candidate.blend"), _sha(tmp_path / "assets/candidate.fbx")
    (tmp_path / "evidence").mkdir()
    (tmp_path / "evidence/export-record.json").write_text(json.dumps({"source_sha256": a, "export": {"sha256": e}}), encoding="utf-8")
    (tmp_path / "evidence/motion.json").write_text(json.dumps(_motion_doc(a)), encoding="utf-8")
    return tmp_path


def good_record(repo, product="avatar-a", region="hip-left"):
    """a region whose evidence is complete FOR CANDIDATE A: two independent measured landmarks, the existing joint inside the evidenced region, valid recorded motion covering every family
    the structure needs, passing deformation on A's bytes, and an export proven to be A's export"""
    sha, esha = _sha(repo / "assets/candidate.blend"), _sha(repo / "assets/candidate.fbx")
    src = {"product_id": product, "asset_sha256": sha}
    msha = _sha(repo / "evidence/motion.json")

    def t(tid, pose):
        return {"id": tid, "source": {"kind": "recorded_runtime", "ref": "evidence/motion.json#" + pose, "sha256": msha}, "used_for": ["anatomy"]}

    def bound(rel, doc):
        p = Path(repo) / rel
        p.write_text(json.dumps(doc), encoding="utf-8")
        return {"path": rel, "sha256": _sha(p)}

    def deformation(pose):                                                                         # one measured deformation result per movement family, each in its own bound file
        ev = bound("evidence/deformation-%s.json" % pose, {"schema": RM.DEFORMATION_SCHEMA, "candidate_sha256": sha, "motion_test": "runtime-" + pose, "result": "PASS",
                                                           "measurements": {"max_volume_loss_pct": 3.1, "max_self_intersection_mm": 0.0}})
        return {"id": pose + "-deformation", "subject_sha256": sha, "motion_test": "runtime-" + pose, "result": "PASS", "evidence": ev}
    axes = {"status": "MEASURED", "vectors": {"flexion": [1.0, 0.0, 0.0], "abduction": [0.0, 1.0, 0.0], "twist": [0.0, 0.0, 1.0]},
            "evidence": bound("evidence/hip-axes.json", {"measured_on": sha, "method": "principal directions of the recorded motion"})}
    return {
        "schema": RM.SCHEMA, "product_id": product, "region": region, "candidate": {"id": "A", "sha256": sha},
        "structure": {"kind": "ball_joint", "human_mechanics": True},
        "subject": {"assets": [{"role": "candidate", "path": "assets/candidate.blend", "sha256": sha}]},
        "landmarks": [{"name": "shaft_axis", "kind": "axis", "location_m": [0.1, 0.0, 0.9], "status": "MEASURED", "method": "cross-section centroid line", "source": src, "uses_existing_rig": False},
                      {"name": "socket_curvature", "kind": "surface_derived", "location_m": [0.1, 0.0, 0.9], "status": "MEASURED", "method": "sphere fit", "source": src, "uses_existing_rig": False}],
        "joints": [{"name": "hip", "structure_role": "ball_joint", "existing": {"bone": "LeftUpperLeg", "location_m": [0.102, 0.001, 0.901]}, "evidenced_region": {"centre_m": [0.1, 0.0, 0.9], "radius_mm": 10},
                    "status": "INDEPENDENTLY_CHECKED", "basis": ["shaft_axis", "socket_curvature"], "axes": axes}],
        "motion_tests": [t("runtime-raise", "raise"), t("runtime-reach", "reach"), t("runtime-turn", "turn")],
        "evidence": {"deformation": [deformation("raise"), deformation("reach"), deformation("turn")],
                     "export": [{"id": "fbx-parity", "source_sha256": sha, "export_sha256": esha, "path": "assets/candidate.fbx", "result": "PASS",
                                 "relationship": {"path": "evidence/export-record.json", "sha256": _sha(repo / "evidence/export-record.json")}}]},
        "retained": {"components": [{"name": "hip_rest_skin", "kind": "geometry", "fingerprint": "f1", "component": "leg_left", "data_type": "positions", "rows": {"Body": [10, 11, 12]}},
                                    {"name": "hip_weights", "kind": "weights", "fingerprint": "f2", "component": "leg_left", "data_type": "weights", "rows": {"Body": [10, 11, 12]}},
                                    {"name": "foot", "kind": "geometry", "fingerprint": "f3", "component": "foot_left", "data_type": "positions", "rows": {"Body": [40, 41]}}]},
        "depends_on": [],
    }


def _write(repo, rec):
    p = RM.record_path(repo, rec["product_id"], rec["region"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec), encoding="utf-8")
    return p


# ---- the meaningful passing control ------------------------------------------------------------------------------------------------------------------
def test_a_complete_region_is_mechanically_verified_and_says_what_it_does_not_cover(repo):
    rec = good_record(repo)
    assert RM.problems(repo, rec) == []
    s = RM.status(repo, rec, candidate_sha256=rec["candidate"]["sha256"])
    assert s["overall"] == RM.VERIFIED and set(s["classes"].values()) == {RM.OK} and s["action"] is None and s["bound_to_candidate"] is True
    assert s["motion_coverage"]["covered"] == ["axial_rotation", "elevation_or_abduction", "flexion_extension"] and s["motion_coverage"]["missing"] == []
    assert s["visual_approval"] == "SEPARATE_GATE_NOT_COMPUTED" and s["runtime_verification"] == "SEPARATE_GATE_NOT_COMPUTED" and s["diagnostic_inspection"] == "AVAILABLE"


# ---- 1. a misplaced joint despite correct bone names -------------------------------------------------------------------------------------------------
def test_a_misplaced_joint_is_rejected_although_its_bone_is_correctly_named(repo):
    rec = good_record(repo)
    rec["joints"][0]["existing"] = {"bone": "LeftUpperLeg", "location_m": [0.19, 0.06, 0.82]}          # the right NAME, 12 cm from where the evidence puts the joint
    s = RM.status(repo, rec)
    assert s["classes"]["anatomical"] == RM.FAILED and s["overall"] == RM.NOT_VERIFIED
    assert any("OUTSIDE its evidenced region" in f and "bone names do not place a joint" in f for f in s["failed"])


def test_an_existing_bone_a_midpoint_or_a_proportion_does_not_establish_a_joint(repo):
    rec = good_record(repo)
    rec["joints"][0]["basis"] = ["existing_bone", "surface_midpoint", "generic_fraction"]
    assert any("rests on 0 evidenced landmark" in p and "do not establish anatomy" in p for p in RM.problems(repo, rec))
    rig_lm = good_record(repo)
    rig_lm["landmarks"][0]["uses_existing_rig"] = True                                             # a 'measurement' taken around the existing bone confirms nothing
    assert any("located from the existing rig" in p for p in RM.problems(repo, rig_lm))
    honest = good_record(repo)
    honest["joints"][0].update(status="ASSUMED", basis=["existing_bone"])                          # saying ASSUMED is honest: no problem, and no verification either
    assert RM.problems(repo, honest) == []
    s = RM.status(repo, honest)
    assert s["classes"]["anatomical"] == RM.GAP and s["overall"] == RM.NOT_VERIFIED and s["action"] == "VERIFY"


# ---- 2. an invalid motion presented as a valid anatomy test: validity comes from the CONTENTS of the cited evidence -----------------------------------
def _edit_motion(repo, rec, fn):
    """rewrite the motion evidence file and re-bind its hash in the record, so only the CONTENT differs (a matching hash is never the test)"""
    p = repo / "evidence/motion.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    fn(d)
    p.write_text(json.dumps(d), encoding="utf-8")
    for t in rec["motion_tests"]:
        t["source"]["sha256"] = _sha(p)


@pytest.mark.parametrize("fn, expect", [
    (lambda d: d.update(driver_kind="scripted_convention"), "produced by driver 'scripted_convention' but the record presents it as 'recorded_runtime'"),
    (lambda d: d["poses"]["raise"]["achieved"].update(elevation_deg=20.0), "requested 45.0 but achieved 20.0"),
    (lambda d: d["poses"]["raise"]["coordination"].update(status="GUESSED"), "coordination is GUESSED"),
    (lambda d: d["poses"]["raise"].pop("achieved"), "no achieved movement"),
    (lambda d: d["poses"]["raise"].pop("rest"), "no rest values"),
    (lambda d: d["poses"]["raise"].update(region="knee-left"), "is a movement of knee-left, not of hip-left"),
])
def test_an_invalid_motion_cannot_establish_a_defect_or_justify_a_repair(repo, fn, expect):
    rec = good_record(repo)
    _edit_motion(repo, rec, fn)
    rec["motion_tests"][0]["used_for"] = ["defect:hip-fold", "repair:move-hip-joint"]
    probs = RM.problems(repo, rec)
    assert any("'runtime-raise' is INVALID" in p and expect in p and "cannot establish defect:hip-fold, repair:move-hip-joint" in p for p in probs), probs
    s = RM.status(repo, rec)
    assert s["classes"]["deformation"] == RM.GAP and s["overall"] == RM.NOT_VERIFIED                   # deformation seen under an invalid pose proves nothing either way


def test_a_scripted_source_is_refused_as_evidence_but_allowed_for_diagnosis(repo):
    rec = good_record(repo)
    (repo / "evidence/scripted.json").write_text(json.dumps(_motion_doc(rec["candidate"]["sha256"], driver="scripted_convention")), encoding="utf-8")
    rec["motion_tests"].append({"id": "scripted", "source": {"kind": "scripted_convention", "ref": "evidence/scripted.json#raise", "sha256": _sha(repo / "evidence/scripted.json")}, "used_for": []})
    assert RM.problems(repo, rec) == []
    s = RM.status(repo, rec)
    assert s["motion_tests"]["scripted"].startswith("INVALID") and "does not qualify" in s["motion_tests"]["scripted"] and s["overall"] == RM.VERIFIED


# Codex update 34, case 1: a hash-matching `{}` motion file with a nonexistent pose fragment computed MECHANICALLY_VERIFIED
@pytest.mark.parametrize("content, expect", [
    ("{}", "is not af-region-motion-evidence/1"),
    ("not json at all", "is not readable JSON"),
    (json.dumps({"schema": RM.MOTION_SCHEMA, "poses": {}}), "is of candidate None"),
])
def test_a_motion_file_with_a_matching_hash_but_no_motion_in_it_is_not_evidence(repo, content, expect):
    rec = good_record(repo)
    (repo / "evidence/motion.json").write_text(content, encoding="utf-8")
    for t in rec["motion_tests"]:
        t["source"]["sha256"] = _sha(repo / "evidence/motion.json")                                     # the hash MATCHES; the file says nothing
    s = RM.status(repo, rec)
    assert all(v.startswith("INVALID") for v in s["motion_tests"].values()) and expect in " ".join(s["motion_tests"].values())
    assert s["classes"]["motion"] == RM.GAP and s["overall"] == RM.NOT_VERIFIED


def test_a_pose_fragment_that_does_not_exist_in_the_file_is_not_a_pose(repo):
    rec = good_record(repo)
    rec["motion_tests"][0]["source"]["ref"] = "evidence/motion.json#a-pose-nobody-recorded"
    s = RM.status(repo, rec)
    assert "does not exist in evidence/motion.json" in s["motion_tests"]["runtime-raise"] and s["overall"] == RM.NOT_VERIFIED
    rec["motion_tests"][0]["source"]["ref"] = "evidence/motion.json"                                    # no fragment at all
    assert "names no pose" in RM.status(repo, rec)["motion_tests"]["runtime-raise"]


def test_a_covers_label_is_ignored_and_coverage_is_measured_from_the_movement(repo):
    rec = good_record(repo)
    rec["motion_tests"] = rec["motion_tests"][:1]                                                       # only the raise remains ...
    rec["motion_tests"][0]["covers"] = ["elevation_or_abduction", "flexion_extension", "axial_rotation"]   # ... labelled as covering everything
    s = RM.status(repo, rec)
    assert s["motion_coverage"]["covered"] == ["elevation_or_abduction"] and s["motion_coverage"]["missing"] == ["flexion_extension", "axial_rotation"]
    assert s["classes"]["motion"] == RM.GAP and s["overall"] == RM.NOT_VERIFIED
    small = good_record(repo)

    def tiny(d):
        d["poses"]["turn"]["requested"]["axial_twist_deg"] = 5.0
        d["poses"]["turn"]["achieved"]["axial_twist_deg"] = 5.0
    _edit_motion(repo, small, tiny)
    assert RM.status(repo, small)["motion_coverage"]["missing"] == ["axial_rotation"]                    # a 5 degree turn is not an axial-rotation test
    hinge = good_record(repo, region="knee-left")
    hinge["structure"]["kind"] = "hinge_joint"
    assert RM.status(repo, hinge)["motion_coverage"]["missing"] == []                                    # a hinge needs flexion only, and the reach pose flexes


# Codex 2026-11-12: nonexistent or unhashed reference
@pytest.mark.parametrize("mutate, expect", [
    (lambda repo, src: (repo / "evidence/motion.json").unlink(), "does not exist"),
    (lambda repo, src: src.pop("sha256"), "carries no sha256"),
    (lambda repo, src: src.update(ref="evidence/a-reference-nobody-has.json#raise"), "does not exist"),
    (lambda repo, src: (repo / "evidence/motion.json").write_text("edited after the fact"), "no longer matches its sha256"),
])
def test_a_motion_reference_must_exist_and_match_its_hash(repo, mutate, expect):
    rec = good_record(repo)
    mutate(repo, rec["motion_tests"][0]["source"])
    s = RM.status(repo, rec)
    assert s["motion_tests"]["runtime-raise"].startswith("INVALID") and expect in s["motion_tests"]["runtime-raise"] and s["overall"] == RM.NOT_VERIFIED
    assert any("is INVALID" in p for p in RM.problems(repo, rec))


# ---- 3. the candidate boundary: references and comparison assets are not the candidate ------------------------------------------------------------------
def test_landmarks_borrowed_from_another_avatar_or_another_asset_are_refused(repo):
    rec = good_record(repo)
    rec["landmarks"][0]["source"] = {"product_id": "lord-z", "asset_sha256": rec["candidate"]["sha256"]}
    assert any("another avatar, another build or a comparison asset is not evidence here" in p for p in RM.problems(repo, rec))
    rec = good_record(repo)
    rec["landmarks"][1]["source"]["asset_sha256"] = SHA_A
    assert any("was not found on the candidate" in p for p in RM.problems(repo, rec))


# Codex update 34, case 2: adding candidate B as a comparison asset let A's measurements and export verify B
def test_listing_candidate_b_as_a_comparison_asset_does_not_let_as_evidence_verify_b(repo):
    a_rec = good_record(repo)
    b = _sha(repo / "assets/candidate_b.blend")
    a_rec["subject"]["assets"].append({"role": "comparison", "path": "assets/candidate_b.blend", "sha256": b})
    assert RM.problems(repo, a_rec) == []                                                               # a comparison asset may be listed ...
    assert RM.status(repo, a_rec, candidate_sha256=a_rec["candidate"]["sha256"])["overall"] == RM.VERIFIED
    s = RM.status(repo, a_rec, candidate_sha256=b)                                                      # ... but it is not what the record verifies
    assert s["overall"] == RM.NOT_VERIFIED and s["bound_to_candidate"] is False and any(g.startswith("NOT THIS CANDIDATE") for g in s["gaps"]) and s["action"] == "VERIFY"
    assert all(v != RM.OK for v in s["classes"].values())


def test_evidence_measured_on_a_comparison_asset_is_not_evidence_for_the_candidate(repo):
    b = _sha(repo / "assets/candidate_b.blend")
    rec = good_record(repo)
    rec["subject"]["assets"].append({"role": "comparison", "path": "assets/candidate_b.blend", "sha256": b})
    rec["landmarks"][0]["source"]["asset_sha256"] = b                                                   # a landmark found on B
    rec["evidence"]["deformation"][0]["subject_sha256"] = b                                             # deformation seen on B
    rec["evidence"]["export"][0]["source_sha256"] = b                                                   # an export of B
    probs = RM.problems(repo, rec)
    assert any("landmark 'shaft_axis' was not found on the candidate" in p for p in probs) and any("evidenced landmark(s) of the candidate" in p for p in probs)
    s = RM.status(repo, rec)
    assert s["classes"]["deformation"] == RM.GAP and s["classes"]["export"] == RM.GAP and s["overall"] == RM.NOT_VERIFIED
    assert any("is an export of" in g and "not of the candidate" in g for g in s["gaps"])


def test_a_record_must_name_exactly_one_candidate(repo):
    rec = good_record(repo)
    rec["subject"]["assets"].append({"role": "candidate", "path": "assets/candidate_b.blend", "sha256": _sha(repo / "assets/candidate_b.blend")})
    assert any("exactly one subject asset must have role 'candidate'" in p for p in RM.problems(repo, rec))
    rec = good_record(repo)
    rec.pop("candidate")
    assert any("names no candidate" in p for p in RM.problems(repo, rec)) and RM.status(repo, rec)["overall"] == RM.NOT_VERIFIED


def test_motion_recorded_on_another_candidate_or_on_an_unproven_export_is_not_this_candidates_motion(repo):
    rec = good_record(repo)
    _edit_motion(repo, rec, lambda d: d.update(candidate_sha256=_sha(repo / "assets/candidate_b.blend")))
    assert "is of candidate" in RM.status(repo, rec)["motion_tests"]["runtime-raise"]
    rec = good_record(repo)
    _edit_motion(repo, rec, lambda d: d.update(candidate_sha256=rec["candidate"]["sha256"], driven_asset_sha256=SHA_A))        # driven on bytes nobody proved are A's export
    assert "is not proven to be an export of the candidate" in RM.status(repo, rec)["motion_tests"]["runtime-raise"]
    rec = good_record(repo)
    _edit_motion(repo, rec, lambda d: d.update(candidate_sha256=rec["candidate"]["sha256"], driven_asset_sha256=_sha(repo / "assets/candidate.fbx")))
    assert RM.status(repo, rec)["overall"] == RM.VERIFIED                                                # driven on the proven export: this candidate's motion


def test_a_record_copied_into_another_avatars_folder_is_not_that_avatars_evidence(repo):
    rec = good_record(repo, product="avatar-a")
    p = RM.record_path(repo, "avatar-b", "hip-left")
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(rec), encoding="utf-8")
    s = RM.product_status(repo, "avatar-b")["regions"]["hip-left"]
    assert s["overall"] == RM.NOT_VERIFIED and "not this avatar's evidence" in s["integrity_problems"][0]


# ---- 4. stale evidence, missing files -------------------------------------------------------------------------------------------------------------------
def test_evidence_goes_stale_when_the_bound_asset_changes(repo):
    rec = good_record(repo)
    assert RM.status(repo, rec)["overall"] == RM.VERIFIED
    (repo / "assets/candidate.blend").write_bytes(b"candidate bytes v2: the joint was moved")
    s = RM.status(repo, rec)
    assert s["overall"] == RM.NOT_VERIFIED and s["stale"] and any(g.startswith("STALE") for g in s["gaps"])
    assert all(v != RM.OK for v in s["classes"].values()) and s["action"] == "VERIFY"                 # stale means re-verify, never rebuild


def test_a_candidate_file_that_cannot_be_found_is_a_gap_not_a_pass(repo):
    rec = good_record(repo)
    (repo / "assets/candidate.blend").unlink()
    s = RM.status(repo, rec)
    assert s["overall"] == RM.NOT_VERIFIED and s["assets_not_found"] == ["assets/candidate.blend"]


# Codex 2026-11-12: a missing exported file passed
@pytest.mark.parametrize("mutate, expect", [
    (lambda repo, e: (repo / "assets/candidate.fbx").unlink(), "exported file assets/candidate.fbx does not exist"),
    (lambda repo, e: (repo / "assets/candidate.fbx").write_bytes(b"a later export"), "no longer matches its sha256"),
    (lambda repo, e: e.pop("relationship"), "relationship document names no file"),
    (lambda repo, e: (repo / "evidence/export-record.json").unlink(), "relationship document evidence/export-record.json does not exist"),
    (lambda repo, e: e.update(result="RELATIONSHIP_ONLY"), "has no passing export check"),
])
def test_an_export_counts_only_when_it_exists_matches_passed_and_is_proven_to_be_the_candidates(repo, mutate, expect):
    rec = good_record(repo)
    mutate(repo, rec["evidence"]["export"][0])
    s = RM.status(repo, rec)
    assert s["classes"]["export"] == RM.GAP and s["overall"] == RM.NOT_VERIFIED and expect in " ".join(s["gaps"])


def test_an_export_relationship_document_must_actually_carry_both_hashes(repo):
    rec = good_record(repo)
    (repo / "evidence/export-record.json").write_text(json.dumps({"note": "an export happened"}), encoding="utf-8")
    rec["evidence"]["export"][0]["relationship"]["sha256"] = _sha(repo / "evidence/export-record.json")       # hash matches; the document does not relate the two
    assert "does not carry both" in " ".join(RM.status(repo, rec)["gaps"])


# ---- 5. preservation: generic change check; an unchanged retained region keeps its status -------------------------------------------------------------
def test_an_out_of_scope_alteration_to_a_retained_part_is_rejected(repo):
    rec = good_record(repo)
    change = {"region": "hip-left", "scope": ["hip_weights"], "depends_on": ["knee-left"], "fingerprints_after": {"hip_rest_skin": "f1", "hip_weights": "CHANGED", "foot": "f3-CHANGED"}}
    probs = RM.change_problems(rec, change)
    assert len(probs) == 1 and "OUT-OF-SCOPE alteration: retained 'foot'" in probs[0]
    assert RM.change_problems(rec, dict(change, fingerprints_after={"hip_rest_skin": "f1", "hip_weights": "CHANGED", "foot": "f3"})) == []
    assert any("was not re-fingerprinted" in p for p in RM.change_problems(rec, dict(change, fingerprints_after={"hip_weights": "x"})))
    assert {"the change names no region", "the change declares no scope (the components it is allowed to alter)", "the change does not list its dependencies (an empty list must be explicit)"} <= set(RM.change_problems(rec, {}))


def test_a_valid_unchanged_retained_region_keeps_its_status(repo):
    rec = good_record(repo)
    assert RM.retained_status(rec, {"hip_rest_skin": "f1", "hip_weights": "f2", "foot": "f3"}) == {"hip_rest_skin": "RETAINED", "hip_weights": "RETAINED", "foot": "RETAINED"}
    assert RM.retained_status(rec, {"hip_rest_skin": "f1"})["foot"] == "UNVERIFIED"                    # missing verification is a gap, not permission to rebuild
    before = RM.status(repo, rec)
    assert RM.status(repo, copy.deepcopy(rec)) == before and before["overall"] == RM.VERIFIED


# ---- completion honesty, required regions ----------------------------------------------------------------------------------------------------------------
def test_a_region_cannot_be_marked_verified_or_carry_other_gates(repo):
    rec = good_record(repo)
    rec["evidence"]["export"] = []
    rec["claims"] = {"mechanically_verified": True, "visual_approval": "Gary", "runtime_verified": True}
    probs = RM.problems(repo, rec)
    assert any("claims mechanically_verified but its evidence does not support it" in p for p in probs) and sum("separate gates" in p for p in probs) == 2
    assert RM.status(repo, rec)["classes"]["export"] == RM.GAP


def test_a_differently_structured_part_declares_its_own_structure(repo):
    tail = good_record(repo, region="tail")
    tail["structure"] = {"kind": "bone_chain", "human_mechanics": False}
    assert RM.problems(repo, tail) == []
    tail["structure"] = {"kind": "ball_joint"}
    assert any("human_mechanics must say" in p for p in RM.problems(repo, tail))
    tail["structure"] = {"kind": "humanoid_default", "human_mechanics": True}
    assert any("declare this avatar's own structure" in p for p in RM.problems(repo, tail))


def test_a_verification_gap_prevents_a_completion_claim_and_asks_to_verify_not_rebuild(repo):
    gap = good_record(repo, product="avatar-a", region="knee-left")
    gap["evidence"]["export"] = []
    bad = good_record(repo, product="avatar-a", region="hip-left")
    bad["joints"][0]["existing"]["location_m"] = [0.3, 0.0, 0.5]
    ok = good_record(repo, product="avatar-a", region="hip-right")
    for r in (gap, bad, ok):
        _write(repo, r)
    reasons = RM.completion_reasons(repo, "avatar-a")
    assert any(r.startswith("REGION_MECHANICS:hip-left: anatomical") for r in reasons)
    assert any(r.startswith("REGION_MECHANICS_VERIFY:knee-left: not mechanically verified") and "export" in r for r in reasons)
    assert not any("hip-right" in r for r in reasons)                                                    # an independently verified region keeps its status
    st = RM.product_status(repo, "avatar-a")["regions"]
    assert st["knee-left"]["action"] == "VERIFY" and st["hip-right"]["overall"] == RM.VERIFIED


def _declare_anatomy(repo, product, extra=None):
    d = {"schema": "af-anatomy-contract/1", "avatar_id": product, "kind": "humanoid_derived", "arm_chains": [{"side": "Left"}, {"side": "Right"}], "hands": {"sides": ["Left", "Right"]}}
    d.update(extra or {})
    (repo / "contracts/anatomy").mkdir(parents=True, exist_ok=True)
    (repo / "contracts/anatomy" / (product + ".json")).write_text(json.dumps(d), encoding="utf-8")


def test_required_regions_come_from_this_avatars_declared_anatomy_and_never_disappear(repo):
    _declare_anatomy(repo, "avatar-a", {"additional_regions": [{"region": "tail", "structure_kind": "bone_chain", "human_mechanics": False}]})
    _write(repo, good_record(repo, product="avatar-a", region="hip-left"))
    st = RM.product_status(repo, "avatar-a")
    assert st["coverage"] == "DERIVED_FROM_ANATOMY_CONTRACT" and {"shoulder-left", "elbow-right", "wrist-left", "hand-right", "knee-left", "spine", "tail"} <= set(st["required_regions"])
    assert st["regions"]["hip-left"]["overall"] == RM.VERIFIED
    miss = st["regions"]["shoulder-left"]
    assert miss["record"] == "MISSING" and miss["overall"] == RM.NOT_VERIFIED and miss["action"] == "VERIFY" and "do not rebuild" in miss["gaps"][0]
    reasons = RM.completion_reasons(repo, "avatar-a")
    assert any(r.startswith("REGION_MECHANICS_VERIFY:tail:") for r in reasons) and not any(":hip-left:" in r for r in reasons)
    _declare_anatomy(repo, "avatar-c", {"kind": "creature", "arm_chains": [{"side": "Left"}], "hands": {"sides": []}})
    assert RM.product_status(repo, "avatar-c")["required_regions"] == ["elbow-left", "shoulder-left", "wrist-left"]      # a one-armed creature is asked only for what IT declares


def test_the_structure_a_record_declares_must_match_the_avatars_anatomy(repo):
    _declare_anatomy(repo, "avatar-a")
    _write(repo, good_record(repo, product="avatar-a", region="knee-left"))                              # recorded as a ball joint; the anatomy says hinge
    s = RM.product_status(repo, "avatar-a")["regions"]["knee-left"]
    assert s["overall"] == RM.NOT_VERIFIED and any("implies hinge_joint" in g for g in s["gaps"])


def test_an_avatar_with_a_project_but_no_declared_anatomy_cannot_claim_completion(repo):
    (repo / "avatar-projects/avatar-d").mkdir(parents=True)
    (repo / "avatar-projects/avatar-d/PROJECT.json").write_text("{}", encoding="utf-8")
    st = RM.product_status(repo, "avatar-d")
    assert st["coverage"] == "UNDECLARED" and "cannot be derived" in st["coverage_gap"]
    assert RM.completion_reasons(repo, "avatar-d")[0].startswith("REGION_MECHANICS_VERIFY:anatomy:")
    assert RM.completion_reasons(repo, "nothing-known-about-this-id") == []


# ---- writer protection: the rule itself ---------------------------------------------------------------------------------------------------------------------
SCOPE_WEIGHTS = [{"component": "leg_left", "data_types": ["weights"], "rows": {"Body": [10, 11]}}]
CHANGE = {"region": "hip-left", "scope": ["hip_weights"], "depends_on": []}


def test_a_writer_scope_may_not_reach_retained_rows_outside_its_declared_region_scope(repo):
    rec = good_record(repo)
    _write(repo, rec)
    c = rec["candidate"]["sha256"]
    assert RM.mutable_scope_problems(repo, "avatar-a", c, SCOPE_WEIGHTS, CHANGE) == []                    # the declared component's own rows: allowed
    assert "must declare region_change" in RM.mutable_scope_problems(repo, "avatar-a", c, SCOPE_WEIGHTS, None)[0]
    assert "no mutable_scope" in RM.mutable_scope_problems(repo, "avatar-a", c, None, CHANGE)[0]
    reach = [{"component": "leg_left", "data_types": ["weights", "positions"], "rows": {"Body": [10, 11]}}]
    assert any("reaches 2 retained row(s) of 'hip_rest_skin'" in p for p in RM.mutable_scope_problems(repo, "avatar-a", c, reach, CHANGE))
    everything = [{"component": "foot_left", "data_types": ["positions"], "rows": "all"}]
    assert any("ALL positions of part foot_left" in p and "'foot'" in p for p in RM.mutable_scope_problems(repo, "avatar-a", c, everything, CHANGE))
    assert RM.mutable_scope_problems(repo, "avatar-a", SHA_A, None, None) == []                             # another candidate: these records do not protect it, and say nothing about it


# Codex update 34, case 3: an unreadable retained-region record was silently skipped, removing its writer protection
@pytest.mark.parametrize("content, expect", [
    ("{ this is not json", "cannot be read"),
    (json.dumps({"schema": "something-else"}), "cannot be validated"),
    (json.dumps([1, 2, 3]), "cannot be validated"),
])
def test_an_unreadable_or_invalid_region_record_refuses_the_writer_instead_of_vanishing(repo, content, expect):
    rec = good_record(repo)
    _write(repo, rec)
    broken = RM.record_path(repo, "avatar-a", "knee-left")
    broken.write_text(content, encoding="utf-8")
    probs = RM.mutable_scope_problems(repo, "avatar-a", rec["candidate"]["sha256"], SCOPE_WEIGHTS, CHANGE)
    assert len(probs) == 1 and "knee-left.json" in probs[0] and expect in probs[0] and "no writer runs" in probs[0]
    assert RM.mutable_scope_problems(repo, "avatar-a", SHA_A, None, None) == probs                          # even for a candidate the readable records do not cover: the broken one might
    broken.unlink()
    assert RM.mutable_scope_problems(repo, "avatar-a", rec["candidate"]["sha256"], SCOPE_WEIGHTS, CHANGE) == []


def test_a_retained_part_with_no_binding_to_the_preservation_gate_cannot_be_protected_and_refuses(repo):
    rec = good_record(repo)
    for k in ("component", "data_type", "rows"):
        rec["retained"]["components"][2].pop(k)
    _write(repo, rec)
    assert any("retained 'foot' is not bound to a preservation-gate part" in p for p in RM.mutable_scope_problems(repo, "avatar-a", rec["candidate"]["sha256"], SCOPE_WEIGHTS, CHANGE))


# ---- writer protection in the repair path (factory.avatar.finish.run_repair) ----------------------------------------------------------------------------------
def _repair_setup(tmp_path, monkeypatch, gate_record=None):
    """gate_record(job, out) -> dict | None: what the EXISTING preservation gate wrote beside the output (None = it did not run)"""
    from subprocess import CompletedProcess
    from types import SimpleNamespace
    from factory.avatar import finish as FIN, blender_lock as BL
    from tools.phase import finish_methods as FM
    from tests.unit.pipeline.test_finish_execution import setup_job
    monkeypatch.setattr(FM, "locate_blender", lambda config: SimpleNamespace(exe=Path("verified-blender.exe")), raising=False)
    job = setup_job(tmp_path)
    (tmp_path / "contracts/workflow").mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO / RM.CONTRACT, tmp_path / RM.CONTRACT)
    cand = job["candidate_sha256"]
    base = {"schema": RM.SCHEMA, "product_id": job["product"], "candidate": {"id": "c", "sha256": cand}, "structure": {"kind": "attachment_point", "human_mechanics": False},
            "subject": {"assets": [{"role": "candidate", "path": "input.blend", "sha256": cand}]}, "landmarks": [], "joints": [], "motion_tests": [], "evidence": {}, "depends_on": []}
    _write(tmp_path, dict(base, region="collar", retained={"components": [{"name": "collar_geometry", "kind": "geometry", "fingerprint": "g1", "component": "collar", "data_type": "positions", "rows": {"Clothes": [1, 2, 3]}},
                                                                             {"name": "collar_weights", "kind": "weights", "fingerprint": "w1", "component": "collar", "data_type": "weights", "rows": {"Clothes": [1, 2, 3]}}]}))
    _write(tmp_path, dict(base, region="shoulder-left", retained={"components": [{"name": "shoulder_rest_skin", "kind": "geometry", "fingerprint": "s1", "component": "*", "data_type": "positions", "rows": {"Skin": [7, 8, 9]}}]}))
    calls = []

    def process(cmd, label, **kw):
        calls.append(cmd)
        spec = json.loads(Path(cmd[-1]).read_text())
        Path(spec["out_blend"]).write_bytes(b"repaired candidate")
        Path(spec["report"]).write_text(json.dumps({"invariants": {"ok": True}, "retained_fingerprints": {"everything": "is fine, says the writer"}}))
        rec = gate_record(job, Path(spec["out_blend"])) if gate_record else None
        if rec is not None:
            Path(spec["out_blend"] + ".preservation.json").write_text(json.dumps(rec), encoding="utf-8")
        return CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(BL, "run_registered", process)
    job["region_change"] = {"region": "collar", "scope": ["collar_geometry"], "depends_on": ["neck-head"]}
    job["spec"]["mutable_scope"] = [{"component": "collar", "data_types": ["positions"], "rows": {"Clothes": [1, 2]}}]
    return FIN, job, calls


def _gate_ok(job, out):
    return {"schema": "af-component-preservation/1", "input": {"sha256": job["candidate_sha256"]}, "output": {"sha256": _sha(out)}, "ok": True, "problems": [], "changed": [["collar", "positions", 2]]}


def test_a_scoped_writer_whose_preservation_record_is_clean_proceeds_to_verification(tmp_path, monkeypatch):
    FIN, job, calls = _repair_setup(tmp_path, monkeypatch, _gate_ok)
    result = FIN.run_repair(tmp_path, job)
    assert len(calls) == 1 and result["state"] == "AWAITING_VERIFICATION" and result["preservation_problems"] == []      # positive control: still only work to verify


@pytest.mark.parametrize("mutate, expect", [
    (lambda job: job.pop("region_change"), "must declare region_change"),
    (lambda job: job["region_change"].update(scope=[]), "declares no scope"),
    (lambda job: job["spec"].pop("mutable_scope"), "no mutable_scope"),
    (lambda job: job["spec"].update(mutable_scope=[{"component": "collar", "data_types": ["positions", "weights"], "rows": {"Clothes": [1, 2]}}]), "retained row(s) of 'collar_weights'"),
    (lambda job: job["spec"].update(mutable_scope=[{"component": "torso", "data_types": ["positions"], "rows": {"Skin": [8]}}]), "shoulder-left: mutable_scope reaches 1 retained row(s) of 'shoulder_rest_skin'"),
])
def test_a_writer_does_not_launch_without_a_declared_scope_or_with_one_that_reaches_a_retained_part(tmp_path, monkeypatch, mutate, expect):
    FIN, job, calls = _repair_setup(tmp_path, monkeypatch, _gate_ok)
    mutate(job)
    with pytest.raises(ValueError, match="PRESERVATION_SCOPE_REQUIRED") as e:
        FIN.run_repair(tmp_path, job)
    assert expect in str(e.value) and calls == []                                                          # negative control: nothing ran


def test_an_unreadable_region_record_stops_the_repair_before_it_launches(tmp_path, monkeypatch):
    FIN, job, calls = _repair_setup(tmp_path, monkeypatch, _gate_ok)
    RM.record_path(tmp_path, job["product"], "shoulder-left").write_text("{ truncated", encoding="utf-8")
    with pytest.raises(ValueError, match="PRESERVATION_SCOPE_REQUIRED.*shoulder-left.json cannot be read"):
        FIN.run_repair(tmp_path, job)
    assert calls == []


@pytest.mark.parametrize("gate_record, expect", [
    (None, "no preservation record"),                                                                       # the gate did not run; the writer's own report says all is fine
    (lambda job, out: dict(_gate_ok(job, out), ok=False, problems=["hand_left: weights changed outside the authorized scope (1 rows)"]), "reports problems: hand_left: weights changed"),
    (lambda job, out: dict(_gate_ok(job, out), input={"sha256": SHA_A}), "compares another input"),
    (lambda job, out: dict(_gate_ok(job, out), output={"sha256": SHA_A}), "is not of this output"),
])
def test_a_run_is_not_work_awaiting_verification_unless_the_gates_own_record_proves_preservation(tmp_path, monkeypatch, gate_record, expect):
    FIN, job, calls = _repair_setup(tmp_path, monkeypatch, gate_record)
    result = FIN.run_repair(tmp_path, job)
    assert len(calls) == 1 and result["state"] == "PRESERVATION_NOT_PROVEN" and expect in " ".join(result["preservation_problems"])     # the writer's self-report is never read


# ---- the real records: Lord Z's shoulders and a differently structured region of another avatar --------------------------------------------------------
@pytest.mark.parametrize("product, region", [("lord-z", "shoulder-left"), ("lord-z", "shoulder-right"), ("relay", "eyes")])
def test_the_committed_records_are_honest_and_not_verified(product, region):
    rec = RM.load(REPO, product, region)
    assert RM.problems(REPO, rec) == [], RM.problems(REPO, rec)
    s = RM.status(REPO, rec)
    assert s["overall"] == RM.NOT_VERIFIED and s["action"] == "VERIFY" and s["classes"]["anatomical"] == RM.GAP and s["classes"]["export"] == RM.GAP


def test_lord_z_shoulders_are_measured_independently_not_mirrored():
    left, right = RM.load(REPO, "lord-z", "shoulder-left"), RM.load(REPO, "lord-z", "shoulder-right")
    for a, b in zip(left["landmarks"], right["landmarks"]):
        assert a["name"] == b["name"] and a["location_m"] is not None
    assert not all([-a["location_m"][0]] + a["location_m"][1:] == b["location_m"] for a, b in zip(left["landmarks"], right["landmarks"]))
    for rec in (left, right):
        j = rec["joints"][0]
        assert j["status"] == "INFERRED" and RM.joint_inside(j) is False and "not_proof" in j          # an open observation, not a ruling that the joint is wrong
        assert rec["candidate"]["sha256"].startswith("2039ce4a") and [a["role"] for a in rec["subject"]["assets"]] == ["candidate", "export"]
        assert rec["motion_tests"][-1]["source"]["kind"] == "scripted_convention" and rec["motion_tests"][-1]["used_for"] == []
        assert all(c.get("component") and c.get("data_type") for c in rec["retained"]["components"])
    assert left["retained"]["components"][0]["fingerprint"] != right["retained"]["components"][0]["fingerprint"]


def test_relay_eyes_are_a_declared_non_human_structure_and_stay_unresolved():
    rec = RM.load(REPO, "relay", "eyes")
    assert rec["structure"]["kind"] == "rigid_pivot" and rec["structure"]["human_mechanics"] is False
    assert {j["status"] for j in rec["joints"]} == {"UNRESOLVED"} and all(lm["source"]["product_id"] == "relay" for lm in rec["landmarks"])
