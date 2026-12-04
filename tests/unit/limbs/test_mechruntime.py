"""factory.limbs.mechruntime: the mechanics oracle on runtime evidence.

  * the declarations builder, proven on the C1 synthetic rig first: it
    reproduces the hand-written C1 declarations, passes the clean control and
    fails every C1 mutation for the right reason through the new path;
  * the derivation's claim (exact for pure twist and hinge swing, a
    design-geometry roll for any other swing), shown on the fixture;
  * named refusals for everything the derivation needs and does not get;
  * the runtime tolerance profile: formulas, refusals, and independence from
    the outcome being judged;
  * candidate binding by join, and UNBOUND on any broken link.
No Unity, no Blender. The real-evidence excerpt is in test_mechruntime_d5f8fe43.py.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from factory.limbs import mechfixtures as F
from factory.limbs import mechoracle as O
from factory.limbs import mechruntime as M

REQ = {"required": True, "kind": "aim", "segments": ["LowerArm"], "sides": ["Left", "Right"],
       "name_pattern": "Z{side}{bone}Twist"}
NAMES = ["rest.play", "forearm_twist_+4", "forearm_twist_+30", "forearm_twist_+60", "forearm_twist_-60",
         "forearm_twist_+90", "combined_bend90_twist60_dev20", "elbow_bend_90", "reach_forward_twist60"]
POSES = [F.pose(n) for n in NAMES]


def _codes(xs):
    return [x["code"] for x in xs]


def _decl(doc, rows=None, **kw):
    return M.declarations_from_constraints(rows or F.helper_constraint_rows(), kw.pop("req", REQ), doc,
                                           subject_sha256=F.SUBJECT_SHA256, spec_sha256=F.SPEC_SHA256)


@pytest.fixture(scope="module")
def clean_doc():
    return F.build_dump(POSES, helpers=("forearm",))


# ------------------------------------------------------------ the builder on C1
def test_the_builder_reproduces_the_c1_declarations(clean_doc):
    decl, bad, facts = _decl(clean_doc)
    assert bad == []
    ref = F.declarations()
    assert decl["subject_sha256"] == ref["subject_sha256"] and decl["spec_sha256"] == ref["spec_sha256"]
    for got, want in zip(decl["helpers"], ref["helpers"]):
        for k in ("bone", "side", "carrier", "driven", "axis_from", "axis_to", "signed_gain", "constraint_strength",
                  "strength_relation"):
            assert got[k] == want[k], k
        assert np.allclose(got["aim_axis_local"], want["aim_axis_local"], atol=1e-12)
    # the design facts the derivation rests on: head on the axis, up on the hinge
    for f in facts:
        assert f["helper_head_off_forearm_axis_m"] <= f["off_axis_limit_m"]
        assert f["up_direction_from_bind_hinge_deg"] < 0.01
        assert f["up_object_along_forearm_deg"] == pytest.approx(90.0, abs=0.01)


def test_the_clean_control_passes_through_the_builder(clean_doc):
    decl, _, _ = _decl(clean_doc)
    assert O.evaluate(clean_doc, decl, F.SPEC)["verdict"] == "PASS"


@pytest.mark.parametrize("mutation,diag", [("wrong_sign", "WRONG_SIGN"), ("doubled", "GAIN_ERROR"),
                                           ("disconnected", "DISCONNECTED"), ("mirrored_up", "OFFSET")])
def test_every_c1_mutation_fails_for_the_right_reason_through_the_builder(mutation, diag):
    doc = F.build_dump(POSES, helpers=("forearm",), mutation=mutation)
    decl, bad, _ = _decl(doc)
    assert bad == []                              # the declarations are the same: the EVIDENCE is wrong
    r = O.evaluate(doc, decl, F.SPEC)
    for h in r["helpers"]:
        assert h["verdict"] == "FAIL" and "RESIDUAL" in _codes(h["reasons"]) and _codes(h["diagnosis"]) == [diag]


def test_partial_weight_declares_a_partial_gain():
    tw = [F.pose(n) for n in ("rest.play", "forearm_twist_+30", "forearm_twist_-60", "forearm_twist_+90")]
    doc = F.build_dump(tw, helpers=("forearm",), strength=0.5)
    decl, bad, _ = _decl(doc, F.helper_constraint_rows(weight=0.5))
    assert bad == [] and {h["signed_gain"] for h in decl["helpers"]} == {-0.5}
    assert O.evaluate(doc, decl, F.SPEC)["verdict"] == "PASS"
    # and the full-weight declaration on the half-weight evidence is a gain error, not a pass
    full, _, _ = _decl(doc)
    r = O.evaluate(doc, full, F.SPEC)
    assert r["verdict"] == "FAIL" and _codes(r["helpers"][0]["diagnosis"]) == ["GAIN_ERROR"]


# ------------------------------------------------------------ the derivation's claim
@pytest.mark.parametrize("deg,roll", [(20.0, 1.7808), (40.0, 7.5462), (80.0, 35.149)])
def test_exact_for_hinge_or_in_plane_swing_and_a_design_geometry_roll_for_an_oblique_one(deg, roll):
    mk = lambda ax: F._pose("%s_%g" % (ax, deg), "t", {"LowerArm": [["f", 30.0], [ax, deg]]}, forearm=30.0)  # noqa
    doc = F.build_dump([F.pose("rest.play"), mk("h"), mk("n"), mk("s")], helpers=("forearm",))
    decl, _, _ = _decl(doc)
    res = O.evaluate(doc, decl, F.SPEC)
    rows = {(t["helper"], t["sweep"]): t for t in M.table(doc, decl, res, F.SPEC)}
    for h, sign in (("ZLeftLowerArmTwist", 1.0), ("ZRightLowerArmTwist", -1.0)):
        for ax in ("h", "n"):                         # about the up direction, or inside the aim/up plane
            exact = rows[(h, "%s_%g" % (ax, deg))]
            assert abs(exact["residual_deg"]) < 0.01 and abs(exact["design_geometry_residual_deg"]) < 0.01
        geo = rows[(h, "s_%g" % deg)]
        # an OBLIQUE swing (the h-n diagonal): the look-at frame itself rolls,
        # and the runtime executed the design exactly
        assert geo["residual_deg"] == pytest.approx(sign * roll, abs=1e-3) and geo["verdict"] == "FAIL"
        assert geo["execution_departure_deg"] == pytest.approx(0.0, abs=0.01)
        assert geo["residual_deg"] == pytest.approx(geo["design_geometry_residual_deg"], abs=0.01)


def test_swing_families_separate_a_gain_from_a_swing_offset():
    P = [F.pose("rest.play")] + [F._pose("off_%g" % a, "t", {"LowerArm": [["f", a], ["s", 40.0]]}, forearm=a)
                                 for a in (-60.0, 0.0, 60.0)]
    doc = F.build_dump(P, helpers=("forearm",))
    decl, _, _ = _decl(doc)
    res = O.evaluate(doc, decl, F.SPEC)
    fam = M.swing_families(res, F.SPEC)["ZLeftLowerArmTwist"]
    swung = [f for f in fam if f["n"] == 3]
    assert len(swung) == 1 and swung[0]["residual_spread_deg"] < 0.01
    assert swung[0]["response_slope"] == pytest.approx(-1.0, abs=1e-3)       # the gain is intact
    assert abs(swung[0]["mean_residual_deg"]) > 1.0                           # the swing adds a roll


# ------------------------------------------------------------ named refusals
def _rows_with(**change):
    rows = F.helper_constraint_rows()
    rows["helpers"][0].update(change)
    return rows


@pytest.mark.parametrize("change,code", [
    ({"kind": "rotation"}, "HELPER_KIND"),
    ({"world_up": "none"}, "HELPER_UP_MODE"),
    ({"up_object": None}, "HELPER_UP_MODE"),
    ({"solve_in_local_space": True}, "HELPER_LOCAL_SPACE"),
    ({"rotation_offset": {"x": 0, "y": 5.0, "z": 0}}, "HELPER_OFFSET"),
    ({"weight": 0.0}, "HELPER_WEIGHT"),
    ({"weight": True}, "HELPER_WEIGHT"),
    ({"ok": False}, "HELPER_NOT_ADDED"),
    ({"aim_axis_local": None}, "HELPER_AXES"),
    ({"source": "LeftFoot"}, "MISSING_TRANSFORM"),
    ({"target_path": "Armature/Elsewhere/ZLeftLowerArmTwist"}, "PATH_MISMATCH"),
])
def test_a_constraint_the_derivation_does_not_cover_is_refused_by_name(clean_doc, change, code):
    decl, bad, _ = _decl(clean_doc, _rows_with(**change))
    assert code in _codes(bad)
    assert "ZLeftLowerArmTwist" not in [h["bone"] for h in decl["helpers"]]
    assert "ZRightLowerArmTwist" in [h["bone"] for h in decl["helpers"]]      # the other side is not touched


def test_a_required_helper_that_is_not_declared_is_refused(clean_doc):
    rows = F.helper_constraint_rows()
    rows["helpers"] = rows["helpers"][1:]
    _, bad, _ = _decl(clean_doc, rows)
    assert _codes(bad) == ["HELPER_NOT_DECLARED"]


def test_an_up_object_that_does_not_ride_the_upper_arm_is_refused(clean_doc):
    doc = copy.deepcopy(clean_doc)
    for b in doc["bones"]:
        if b["name"] == "ZLeftLowerArmTwistUp":
            b["path"] = "Armature/Chest/LeftShoulder/ZLeftLowerArmTwistUp"
    rows = _rows_with(up_object_path=None)
    _, bad, _ = _decl(doc, rows)
    assert _codes(bad) == ["HELPER_TOPOLOGY"]


def test_a_helper_head_off_the_forearm_axis_is_refused(clean_doc):
    doc = copy.deepcopy(clean_doc)
    i = [b["name"] for b in doc["bones"]].index("ZLeftLowerArmTwist")
    doc["poses"][0]["transforms"][i][2] += 0.002          # 2 mm, on the bind row
    _, bad, _ = _decl(doc)
    assert _codes(bad) == ["HELPER_HEAD_OFF_AXIS"]


def test_an_unsupported_recipe_kind_and_a_dump_without_its_quantum_are_refused(clean_doc):
    _, bad, _ = _decl(clean_doc, req=dict(REQ, kind="rotation"))
    assert _codes(bad) == ["UNSUPPORTED_KIND"]
    doc = copy.deepcopy(clean_doc)
    doc["space"] = "metres"
    assert "QUANTUM_UNDECLARED" in _codes(_decl(doc)[1])


# ------------------------------------------------------------ the runtime profile
def _rt(err=(0.0014, 0.0015)):
    return {"records": [{"bone": "ZLeftLowerArmTwist", "design_error_deg": err[0], "design_error_at": "a",
                         "reset_deg": 0.07, "poses_read": len(POSES)},
                        {"bone": "ZRightLowerArmTwist", "design_error_deg": err[1], "design_error_at": "b",
                         "reset_deg": 0.0, "poses_read": len(POSES)}]}


def test_the_runtime_profile_follows_its_formulas(clean_doc):
    spec, bad = M.runtime_profile(clean_doc, _rt(), REQ)
    assert bad == []
    t = spec["tolerances"]
    q, c = 1e-6, 0.0015
    L = min(spec["inputs"]["forearm_length_m"].values())
    assert L == pytest.approx(F.F_LEN, abs=1e-5)
    assert t["residual_deg"] == c and t["offset_deg"] == c
    assert t["twist_quantum_rad"] == pytest.approx(8 * q)
    assert t["quaternion_norm"] == pytest.approx(q + 4 * 2.0 ** -23)
    assert t["aim_residual_deg"] == pytest.approx(c + math.degrees(math.sqrt(3) * q / L + 2 * q))
    assert t["slope"] == pytest.approx(2 * c / t["fit_min_driver_span_deg"])
    assert set(O.REQUIRED_TOLERANCES) <= set(t)
    assert t["residual_deg"] != F.TOLERANCES["residual_deg"]              # not the analytic profile
    assert spec["inputs"]["recorded_not_used"]["ZLeftLowerArmTwist"]["reset_deg"] == 0.07


def test_the_profile_does_not_depend_on_the_outcome_it_judges(clean_doc):
    """Same noise controls, opposite outcomes: the bound spec is identical."""
    bad_doc = F.build_dump(POSES, helpers=("forearm",), mutation="wrong_sign")
    a, _ = M.runtime_profile(clean_doc, _rt(), REQ)
    b, _ = M.runtime_profile(bad_doc, _rt(), REQ)
    assert O.spec_digest(a) == O.spec_digest(b)


def test_the_profile_refuses_unmeasured_noise_rather_than_inventing_it(clean_doc):
    spec, bad = M.runtime_profile(clean_doc, _rt(err=(None, 0.0015)), REQ)
    assert spec is None and _codes(bad) == ["NOISE_UNMEASURED"]
    doc = copy.deepcopy(clean_doc)
    doc["space"] = "metres"
    spec, bad = M.runtime_profile(doc, _rt(), REQ)
    assert spec is None and "QUANTUM_UNDECLARED" in _codes(bad)


def test_the_runtime_tolerance_grows_toward_the_validity_limit(clean_doc):
    spec, _ = M.runtime_profile(clean_doc, _rt(), REQ)
    sha = O.spec_digest(spec)
    decl, _, _ = M.declarations_from_constraints(F.helper_constraint_rows(), REQ, clean_doc,
                                                 subject_sha256=F.SUBJECT_SHA256, spec_sha256=sha)
    r = O.evaluate(clean_doc, decl, spec)
    assert r["verdict"] == "PASS"
    tols = [p["residual_tolerance_deg"] for p in r["helpers"][0]["poses"] if p["residual_tolerance_deg"]]
    assert min(tols) >= 0.0015 + math.degrees(16e-6) - 1e-12
    # a spec edited after the declarations were bound is refused
    edited = copy.deepcopy(spec)
    edited["tolerances"]["residual_deg"] = 5.0
    assert _codes(O.evaluate(clean_doc, decl, edited)["refusals"]) == ["SPEC_UNBOUND"]


# ------------------------------------------------------------ binding
FBX = "f" * 64
CAND = "d5f8fe43" + "a" * 56


def _play(doc):
    return {"schema": "af-unity-play-probe/1", "probe_version": doc["probe_version"], "avatar": "lord-z-replay-r1",
            "instance": doc["avatar_root"]["name"], "binding": {"model_assets": [{"sha256": FBX}]},
            "pose_transforms": {"recorded": True, "pose_count": len(doc["poses"]), "bone_count": len(doc["bones"])},
            "steps": [{"sweep": p["sweep"]} for p in doc["poses"] if p["source"] == "sweep"]}


def _bind(doc, play, **kw):
    args = dict(certified_sha256=CAND, fbx_sha256=FBX, lineage="lord-z-replay-r1", verify_dir_name="verify-d5f8fe43",
                runtime_helpers=_rt())
    args.update(kw)
    return M.bind_run(doc, play, **args)


def test_a_consistent_run_binds_to_the_certified_candidate(clean_doc):
    b = _bind(clean_doc, _play(clean_doc))
    assert b["bound"] and b["evidence_subject_sha256"] == CAND and b["failed"] == []


@pytest.mark.parametrize("breakage,check", [
    (lambda p, kw: p.update(probe_version="other"), "probe_version"),
    (lambda p, kw: p["binding"].update(model_assets=[{"sha256": "0" * 64}]), "play_report_imported_fbx"),
    (lambda p, kw: p.update(steps=p["steps"][:-1]), "sweep_sequence"),
    (lambda p, kw: p["pose_transforms"].update(pose_count=3), "pose_count"),
    (lambda p, kw: p.update(avatar="someone-else"), "play_report_avatar"),
    (lambda p, kw: p.update(instance="Other"), "instance"),
    (lambda p, kw: kw.update(verify_dir_name="verify-00000000"), "verify_dir_names_candidate"),
    (lambda p, kw: kw.update(certified_sha256=None), "certified_candidate_sha256"),
    (lambda p, kw: kw.update(assemble_sha256="1" * 64, assemble_sha256_recorded="2" * 64), "assemble_report_sha256"),
])
def test_any_broken_link_leaves_the_evidence_unbound(clean_doc, breakage, check):
    play, kw = _play(clean_doc), {}
    breakage(play, kw)
    b = _bind(clean_doc, play, **kw)
    assert not b["bound"] and b["evidence_subject_sha256"] is None and check in [c["check"] for c in b["failed"]]


def test_unbound_evidence_is_refused_by_the_oracle(clean_doc):
    doc = copy.deepcopy(clean_doc)
    del doc["subject_sha256"]                          # a real dump carries none
    play = _play(doc)
    play["probe_version"] = "stale"
    rows = F.helper_constraint_rows()
    out = M.evaluate_run(doc, {"helper_constraints": rows}, play, {"recipe_id": "arm-mechanics", "version": "x",
                         "runtime_requirements": {"helpers": REQ}}, _rt(), certified_sha256=CAND, fbx_sha256=FBX,
                         lineage="lord-z-replay-r1")
    assert out["status"] == "REFUSED" and "UNBOUND_SUBJECT" in _codes(out["refusals"])
    assert out["not_a_motion_verdict"] is True and out["blocks_acceptance"] is False



@pytest.mark.parametrize("name,bound", [
    ("verify-d5f8fe43-20260929T070517Z", True),     # the verify tool's rerun dir (was refused UNBOUND)
    ("verify-d5f8fe43-20260929T070517", False),
    ("verify-d5f8fe43-x", False),
    ("verify-00000000-20260929T070517Z", False),
])
def test_a_timestamped_rerun_dir_names_its_candidate_and_a_lookalike_does_not(clean_doc, name, bound):
    b = _bind(clean_doc, _play(clean_doc), verify_dir_name=name)
    assert b["bound"] is bound
