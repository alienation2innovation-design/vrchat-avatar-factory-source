"""Acceptance defects found after leg check v2 (Gary, 2026-11-07).  Each test was written to fail on the code at 26e42ada, then the code was changed.

1. A NOT_QUALIFIED profile never supplies completion evidence; its measurements stay available as diagnostics.
2. A fully folded knee (180 degrees) fails a declared 165 degree limit instead of becoming non-blocking ambiguity.
3. A named sample is the pose it names: requested, achieved, solver status and residual are kept and checked against the profile's own targets.
4. A review whose evidence hashes are wrong or stale is not presented as currently applicable; its verdict and completed work stay, as history.
"""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from factory.avatar import coverage as C
from factory.motion import leg_direction as L
from factory.motion import leg_evidence as LE
from factory.motion import review_status as R
from tests.unit.motion.leg_twist_fixture import rolled, untwisted, with_twist
from tests.unit.motion.test_leg_direction import angled, lim
from tests.unit.pipeline.test_finish_coverage import A
from tests.unit.pipeline.test_leg_motion_coverage import put, qualified, record

pytestmark = pytest.mark.record_not_live


# ----------------------------------------------------------------------------------------------- 2. fully folded
def test_a_fully_folded_knee_fails_the_declared_range_and_is_not_ambiguous():
    folded = {"frame": "pelvis_rotation_local_metres", "thigh_local": [0, -1, 0], "shin_local": [0, 1, 0]}
    r = L.measure(folded, lim()["hinge_axis"], 1)
    assert r["flexion_deg"] == pytest.approx(180) and r["signed_flexion_deg"] is None
    limits = lim(max_signed_flexion_deg=165)
    assert L.classify(r, limits) == ("FAIL", "bend beyond the declared range")


def test_a_nearly_folded_knee_without_a_plane_still_fails_the_range():
    r = L.measure(angled(6, 178.5), lim()["hinge_axis"], 2)
    assert r["signed_flexion_deg"] is None
    assert L.classify(r, lim(max_signed_flexion_deg=165))[0] == "FAIL"


def test_a_folded_transition_frame_blocks_the_check():
    p = {"schema": L.PROFILE_SCHEMA, "assess_all_transition_frames": True, "required_samples": {"Left": ["pose:a"]}, "chains": {"Left": lim(max_signed_flexion_deg=165)},
         "sample_targets": {"pose:a": {"Left": {"knee_flexion_deg": 60}}}, "target_tolerance_deg": 1.0}
    c = {"poses": [{"pose": "a", "leg_motion": {"Left": angled(6, 60)}, "solve": [solve("Left", "knee", 60, 60)]}],
         "transition": [{"frame": 0, "leg_motion": {"Left": {"frame": "pelvis_rotation_local_metres", "thigh_local": [0, -1, 0], "shin_local": [0, 1, 0]}}}]}
    out = L.assess(with_twist(c), p, ["Left"])
    assert out["status"] == "FAIL" and out["failures"] == ["frame:0/Left: bend beyond the declared range"]


# ----------------------------------------------------------------------------------------------- 3. requested vs achieved
def solve(chain, joint, requested, achieved, status="REACHED", residual=None):
    return {"chain": chain, "joint": joint, "measure": "unsigned_three_point", "requested_deg": requested, "achieved_deg": achieved,
            "residual_deg": abs(achieved - requested) if residual is None else residual, "status": status}


def targeted(**over):
    p = {"schema": L.PROFILE_SCHEMA, "required_samples": {"Left": ["pose:lknee135"]}, "chains": {"Left": lim(max_signed_flexion_deg=165)},
         "sample_targets": {"pose:lknee135": {"Left": {"knee_flexion_deg": 135}}}, "target_tolerance_deg": 1.0}
    p.update(over)
    return p


def pose(bend, solves):
    return with_twist({"poses": [{"pose": "lknee135", "leg_motion": {"Left": angled(6, bend)}, "solve": solves}]})


def test_a_knee135_sample_achieved_at_45_and_unreachable_does_not_cover_knee135():
    out = L.assess(pose(45, [solve("Left", "knee", 135, 45, "UNREACHABLE")]), targeted(), ["Left"])
    assert out["status"] == "UNVERIFIED", out
    assert any("UNREACHABLE" in p for p in out["problems"])
    assert out["measured"]["pose:lknee135/Left"]["class"] == "NOT_THE_REQUESTED_POSE"


def test_a_solver_that_claims_reached_is_checked_against_the_bones():
    out = L.assess(pose(45, [solve("Left", "knee", 135, 135)]), targeted(), ["Left"])
    assert out["status"] == "UNVERIFIED" and any("bones read 45.0" in p for p in out["problems"]), out


def test_a_solve_for_another_target_than_the_profile_declares_does_not_count():
    out = L.assess(pose(45, [solve("Left", "knee", 45, 45)]), targeted(), ["Left"])
    assert out["status"] == "UNVERIFIED" and any("requested 45.0" in p for p in out["problems"])


def test_a_capture_without_solver_records_is_unverified_and_a_profile_without_targets_is_too():
    assert L.assess(pose(135, []), targeted(), ["Left"])["status"] == "UNVERIFIED"
    assert L.assess(pose(135, [solve("Left", "knee", 135, 135)]), targeted(sample_targets={}), ["Left"])["status"] == "UNVERIFIED"


def test_the_requested_pose_reached_and_confirmed_by_the_bones_is_judged():
    out = L.assess(pose(135, [solve("Left", "knee", 135, 134.6)]), targeted(), ["Left"])
    assert out["status"] == "PASS", out
    assert out["measured"]["pose:lknee135/Left"]["pose_check"]["achieved_from_bones_deg"] == pytest.approx(135, abs=1e-6)


# ----------------------------------------------------------------------------------------------- 1. qualification at admission and coverage
def test_a_not_qualified_profile_never_covers_and_its_measurement_stays_diagnostic(tmp_path):
    p, conf, doc, oid = qualified(tmp_path)
    pro = json.loads((tmp_path / "profile.json").read_text())
    pro["qualification"] = {"state": "NOT_QUALIFIED", "why": "fixture"}
    d = json.loads(p.read_text()); d["components"]["parts"][0]["leg_motion"]["profile"] = put(tmp_path, "profile.json", pro); p.write_text(json.dumps(d))
    row = record(tmp_path, doc, oid)
    assert row["admitted_as"] == "DIAGNOSTIC" and "NOT_QUALIFIED" in row["admission_why"]
    st = C.status(tmp_path, "p", A, configuration=conf)
    assert oid not in st["covered"]
    why = next(u["why"] for u in st["unverified"] if u["id"] == oid)
    assert "NOT_QUALIFIED" in why
    diag = LE.diagnose(tmp_path, doc, next(o for o in C.obligations(tmp_path, "p")[0] if o["id"] == oid), A)
    assert diag["qualification"]["state"] == "NOT_QUALIFIED" and diag["assessment"]["measured"]


def test_a_profile_with_no_qualification_at_all_does_not_cover(tmp_path):
    p, conf, doc, oid = qualified(tmp_path)
    pro = json.loads((tmp_path / "profile.json").read_text()); pro.pop("qualification", None); pro.pop("author", None)
    d = json.loads(p.read_text()); d["components"]["parts"][0]["leg_motion"]["profile"] = put(tmp_path, "profile.json", pro); p.write_text(json.dumps(d))
    record(tmp_path, doc, oid)
    assert oid not in C.status(tmp_path, "p", A, configuration=conf)["covered"]


@pytest.mark.parametrize("damage", ["self_qualified", "signed_control_solve", "control_passes", "missing_kind", "changed_profile", "record_changed", "verdict", "no_tool_identity", "mixed_tool_identity", "no_hinge_review"])
def test_a_qualification_that_is_not_independent_or_not_shown_does_not_count(tmp_path, damage):
    p, conf, doc, oid = qualified(tmp_path)
    pro = json.loads((tmp_path / "profile.json").read_text())
    q = json.loads((tmp_path / "qualification.json").read_text())
    if damage == "self_qualified":
        q["qualifier"] = pro["author"]
    elif damage == "signed_control_solve":
        c = json.loads((tmp_path / "control-reversed.json").read_text()); c["knee_targets"] = "signed, floor 5.0 degrees"
        q["controls"][0]["capture"] = put(tmp_path, "control-reversed.json", c)
    elif damage == "control_passes":
        q["controls"][0]["capture"] = q["controls"][-1]["capture"]
    elif damage == "missing_kind":
        q["controls"] = [x for x in q["controls"] if x["expect_reason"] != "bend beyond the declared range"]
    elif damage == "changed_profile":
        pro["chains"]["Left"]["max_out_of_plane_deg"] = 40
    elif damage == "verdict":
        q["verdict"] = "NOT_QUALIFIED"
    elif damage in ("no_tool_identity", "mixed_tool_identity"):
        c = json.loads((tmp_path / "control-reversed.json").read_text())
        if damage == "no_tool_identity":
            c.pop("capture_tools_loaded")
        else:
            c["capture_tools_loaded"] = {"AFGarment.cs": "2" * 64}
        q["controls"][0]["capture"] = put(tmp_path, "control-reversed.json", c)
    elif damage == "no_hinge_review":
        q.pop("hinge_axis_review")
    qref = put(tmp_path, "qualification.json", q)
    if damage == "record_changed":
        (tmp_path / "qualification.json").write_text(json.dumps({**q, "note": "edited"}))
    pro["qualification"]["record"] = qref
    d = json.loads(p.read_text()); d["components"]["parts"][0]["leg_motion"]["profile"] = put(tmp_path, "profile.json", pro); p.write_text(json.dumps(d))
    record(tmp_path, doc, oid)
    assert oid not in C.status(tmp_path, "p", A, configuration=conf)["covered"]


def test_an_independent_qualification_with_failing_controls_lets_bound_evidence_cover(tmp_path):
    p, conf, doc, oid = qualified(tmp_path)
    row = record(tmp_path, doc, oid)
    assert row["admitted_as"] == "COMPLETION_CANDIDATE"
    assert C.status(tmp_path, "p", A, configuration=conf)["covered"] == [oid]


# ----------------------------------------------------------------------------------------------- 4. review evidence binding
def _review(tmp_path, evidence_sha):
    builds = tmp_path / "builds"; ev = builds / "_avatar" / "x" / "garment.json"; ev.parent.mkdir(parents=True); ev.write_text("{}", "utf-8")
    real = hashlib.sha256(ev.read_bytes()).hexdigest()
    d = builds / "_agents" / "t1"; d.mkdir(parents=True)
    rows = [{"region": "legs", "motion": "knee", "side": "Left", "verdict": "FAIL", "evidence": [{"path": "builds/_avatar/x/garment.json", "sha256": evidence_sha or real}]}]
    (d / "motions.json").write_text(json.dumps({"schema": R.SCHEMA, "identity": {"product": "lord-z", "candidate": "z4m", "blend": {"sha256": "a" * 64}}, "rows": rows}), "utf-8")
    (d / "report.md").write_text("r", "utf-8")
    return builds


def test_a_review_with_a_wrong_evidence_hash_is_history_not_a_current_review(tmp_path):
    out = R.derive(tmp_path, _review(tmp_path, "f" * 64), "lord-z", "z4m", "a" * 64)
    assert out["latest"] is None and out["current"] is None
    h = out["latest_historical"]
    assert (h["work_state"], h["verdict"], h["currently_applicable"]) == ("COMPLETED", "FAIL", False)
    assert h["stale_evidence"] == ["builds/_avatar/x/garment.json"]


def test_a_review_whose_evidence_changed_after_it_was_written_is_not_current(tmp_path):
    builds = _review(tmp_path, None)
    assert R.derive(tmp_path, builds, "lord-z", "z4m", "a" * 64)["current"]["currently_applicable"] is True
    (builds / "_avatar/x/garment.json").write_text('{"changed": 1}', "utf-8")
    out = R.derive(tmp_path, builds, "lord-z", "z4m", "a" * 64)
    assert out["current"] is None and out["latest_historical"]["verdict"] == "FAIL"


def test_evidence_with_no_hash_is_unbound_and_not_current(tmp_path):
    builds = _review(tmp_path, None)
    f = builds / "_agents/t1/motions.json"; d = json.loads(f.read_text("utf-8")); d["rows"][0]["evidence"][0].pop("sha256"); f.write_text(json.dumps(d), "utf-8")
    out = R.derive(tmp_path, builds, "lord-z", "z4m", "a" * 64)
    assert out["current"] is None and out["latest_historical"]["unbound_evidence"] == ["builds/_avatar/x/garment.json"]


def test_a_changed_identity_file_makes_the_review_not_current(tmp_path):
    builds = _review(tmp_path, None)
    prefab = builds / "_unity/p.prefab"; prefab.parent.mkdir(parents=True); prefab.write_text("x", "utf-8")
    f = builds / "_agents/t1/motions.json"; d = json.loads(f.read_text("utf-8"))
    d["identity"]["capture_prefab"] = {"path": "builds/_unity/p.prefab", "sha256": "0" * 64}; f.write_text(json.dumps(d), "utf-8")
    out = R.derive(tmp_path, builds, "lord-z", "z4m", "a" * 64)
    assert out["current"] is None and "builds/_unity/p.prefab" in out["latest_historical"]["stale_evidence"]


def _qual_world(tmp_path, chains=("Left",), clean_sample="pose:c"):
    from tests.unit.pipeline.test_leg_motion_coverage import TOOLS_LOADED
    from tests.unit.motion.test_leg_direction import profile, limits
    pro = profile()
    for ch in chains:
        pro["chains"][ch] = limits(); pro["required_samples"].setdefault(ch, ["pose:knee45"])
    ctl = []
    for ch in ("Left",):
        for name, shin, expect, reason in (("reversed", [0, -1, 1], "FAIL", "reversed knee"), ("sideways", [1, -1, 0], "FAIL", "shin swings sideways, out of the hinge plane"),
                                           ("folded", [0, 1, 0], "FAIL", "bend beyond the declared range"), ("clean", [0, -1, -1], "PASS", "")):
            key = (clean_sample if expect == "PASS" else "pose:c").partition(":")[2]
            cap = with_twist({"knee_targets": "unsigned three-point angle", "capture_tools_loaded": TOOLS_LOADED,
                              "poses": [{"pose": key, "leg_motion": {ch: {"frame": "pelvis_rotation_local_metres", "thigh_local": [0, -1, 0], "shin_local": shin}}}]})
            ctl.append({"name": name, "chain": ch, "sample": "pose:" + key, "expect": expect, "expect_reason": reason, "capture": put(tmp_path, "c-%s-%s.json" % (ch, name), cap)})
    rec = {"schema": L.QUALIFICATION_SCHEMA, "verdict": "QUALIFIED", "qualifier": "independent", "profile_digest": L.profile_digest(pro), "controls": ctl,
           "hinge_axis_review": {ch: {"verdict": "ACCEPTED", "evidence": "x"} for ch in chains}}
    pro["qualification"] = {"state": "QUALIFIED", "record": put(tmp_path, "q.json", rec)}
    def load(ref):
        b = Path(ref["path"]).read_bytes()
        assert hashlib.sha256(b).hexdigest() == ref["sha256"]
        return json.loads(b)
    return pro, load


def test_left_only_controls_do_not_qualify_a_two_leg_profile(tmp_path):
    pro, load = _qual_world(tmp_path, chains=("Left",))
    assert L.qualification(pro, load)["state"] == "QUALIFIED"
    pro, load = _qual_world(tmp_path, chains=("Left", "Right"))
    q = L.qualification(pro, load)
    assert q["state"] == "NOT_QUALIFIED" and any("no Right control" in x for x in q["problems"])


def test_a_clean_control_that_is_also_a_judged_sample_does_not_count(tmp_path):
    pro, load = _qual_world(tmp_path, clean_sample="pose:knee45")
    q = L.qualification(pro, load)
    assert q["state"] == "NOT_QUALIFIED" and any("also a judged sample" in x for x in q["problems"])


# ----------------------------------------------------------------------------------------------- 5. zero-twist scope (review 2026-11-08)
def _knee45(sample):
    p = {"schema": L.PROFILE_SCHEMA, "required_samples": {"Left": ["pose:k"]}, "chains": {"Left": lim(max_signed_flexion_deg=165)},
         "sample_targets": {"pose:k": {"Left": {"knee_flexion_deg": 45}}}, "target_tolerance_deg": 1.0}
    c = {"poses": [{"pose": "k", "leg_motion": {"Left": sample}, "solve": [solve("Left", "knee", 45, 45)]}], "leg_twist_reference": {"Left": dict(ZERO_REF)}}
    return L.assess(c, p, ["Left"])


from tests.unit.motion.leg_twist_fixture import ZERO_REF  # noqa: E402


def test_identical_joint_positions_with_a_rolled_thigh_are_outside_the_qualified_scope():
    """Joint positions cannot show twist: the same hip, knee and ankle with the thigh rolled 20 degrees about its length gives the same direction readings, so the reading must not be admitted."""
    straight = untwisted(angled(6, 45))
    turned = rolled(straight, 20.0)
    assert [straight[k] for k in ("hip_world_m", "knee_world_m", "ankle_world_m", "thigh_local", "shin_local")] == [turned[k] for k in ("hip_world_m", "knee_world_m", "ankle_world_m", "thigh_local", "shin_local")]
    assert L.measure(straight, lim()["hinge_axis"], 1) == L.measure(turned, lim()["hinge_axis"], 1)          # the direction check alone cannot tell them apart
    ok, bad = _knee45(straight), _knee45(turned)
    assert ok["status"] == "PASS" and abs(ok["measured"]["pose:k/Left"]["leg_twist"]["thigh_twist_deg"]) < 1e-6
    row = bad["measured"]["pose:k/Left"]
    assert bad["status"] == "UNVERIFIED" and not bad["failures"] and row["class"] == "TWIST_OUT_OF_SCOPE" and row["diagnostic_class"] == "PASS"
    assert abs(abs(row["leg_twist"]["thigh_twist_deg"]) - 20.0) < 1e-6


def test_a_rolled_thigh_that_reads_as_a_failure_is_a_diagnostic_not_a_failure():
    out = _knee45(rolled(untwisted(angled(6, 45, sideways_deg=40)), 25.0))
    assert out["status"] == "UNVERIFIED" and out["failures"] == [] and out["measured"]["pose:k/Left"]["diagnostic_class"] == "FAIL"


def test_unknown_twist_is_never_a_pass():
    """A sample with no twist record, or a capture with no zero-twist reference, keeps its reading as a diagnostic."""
    out = _knee45(angled(6, 45))
    assert out["status"] == "UNVERIFIED" and out["measured"]["pose:k/Left"]["class"] == "TWIST_UNKNOWN"
    p = {"schema": L.PROFILE_SCHEMA, "required_samples": {"Left": ["pose:k"]}, "chains": {"Left": lim(max_signed_flexion_deg=165)},
         "sample_targets": {"pose:k": {"Left": {"knee_flexion_deg": 45}}}, "target_tolerance_deg": 1.0}
    no_ref = L.assess({"poses": [{"pose": "k", "leg_motion": {"Left": untwisted(angled(6, 45))}, "solve": [solve("Left", "knee", 45, 45)]}]}, p, ["Left"])
    assert no_ref["status"] == "UNVERIFIED" and no_ref["measured"]["pose:k/Left"]["class"] == "TWIST_UNKNOWN"


def test_a_declared_twist_muscle_is_out_of_scope_even_when_the_bones_look_untwisted():
    out = _knee45(untwisted(angled(6, 45), muscles=(0.2, 0.0)))
    assert out["status"] == "UNVERIFIED" and out["measured"]["pose:k/Left"]["class"] == "TWIST_OUT_OF_SCOPE"


def test_a_control_capture_with_a_rolled_leg_does_not_qualify(tmp_path):
    pro, load = _qual_world(tmp_path)
    assert L.qualification(pro, load)["state"] == "QUALIFIED"
    rec = load(pro["qualification"]["record"])
    for c in rec["controls"]:
        cap = load(c["capture"]); cap = with_twist(cap)
        if c["name"] == "clean":
            cap["poses"][0]["leg_motion"]["Left"] = rolled(cap["poses"][0]["leg_motion"]["Left"], 30.0)
        c["capture"] = put(tmp_path, "rolled-" + c["name"] + ".json", cap)
    pro["qualification"]["record"] = put(tmp_path, "q-rolled.json", rec)
    q = L.qualification(pro, load)
    assert q["state"] == "NOT_QUALIFIED" and any("control clean" in x and "outside the qualified zero-twist scope" in x for x in q["problems"])


def test_a_control_capture_that_does_not_measure_twist_does_not_qualify(tmp_path):
    """The v4 controls recorded no twist; measured again in v5 (identical joints) the sideways ones were a 30 degree thigh twist.  Unmeasured twist cannot qualify a zero-twist check."""
    pro, load = _qual_world(tmp_path)
    rec = load(pro["qualification"]["record"])
    for c in rec["controls"]:
        cap = load(c["capture"]); cap.pop("leg_twist_reference")
        c["capture"] = put(tmp_path, "unmeasured-" + c["name"] + ".json", cap)
    pro["qualification"]["record"] = put(tmp_path, "q-unmeasured.json", rec)
    q = L.qualification(pro, load)
    assert q["state"] == "NOT_QUALIFIED" and sum("leg twist UNKNOWN" in x for x in q["problems"]) == 4
