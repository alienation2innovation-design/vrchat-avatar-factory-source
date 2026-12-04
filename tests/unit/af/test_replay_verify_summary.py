"""`tools.af.lord_z_replay_verify.deformation_failures`: the machine-readable
summary carries every deformation failure, attributes a hard defect to a pose
only by what it ADDS over the same side's neutral, and never reads an absent
instrument as a pass."""
from __future__ import annotations

import json

from tools.af import lord_z_replay_verify as V


def _write(out, deform=None, board=None):
    if deform is not None:
        (out / "digit-deform").mkdir(parents=True)
        (out / "digit-deform" / "deform.json").write_text(json.dumps({"summary": deform}))
    if board is not None:
        (out / "arm-board").mkdir(parents=True)
        (out / "arm-board" / "arm-deformation.json").write_text(json.dumps({"poses": board}))


def _side(flipped, pairs, p01=1.0):
    return {"hard": {"flipped_faces": flipped, "self_intersecting_pairs": pairs, "torn_edges": 0},
            "lower": {"p01": p01}}


def test_missing_instruments_are_not_a_pass(tmp_path):
    rows = V.deformation_failures(tmp_path)
    assert {r["failure"] for r in rows} == {"NOT_MEASURED"}
    assert len(rows) == 2


def test_happened_failures_are_listed_and_quiet_ones_are_not(tmp_path):
    _write(tmp_path, deform={"clipping": {"happened": True, "at": "wrist_flex Right", "deepest_crossing_mm": 2.466},
                             "collapsing": {"happened": False}}, board={})
    rows = [r for r in V.deformation_failures(tmp_path) if r["instrument"] == "lord_z_digit_deform"]
    assert [(r["failure"], r["at"]) for r in rows] == [("clipping", "wrist_flex Right")]
    # a LENGTH, named as one; the instrument's "depth" key is not carried
    assert rows[0]["facts"]["longest_intersection_segment_mm"] == 2.466
    assert "deepest_crossing_mm" not in rows[0]["facts"]
    assert "not a penetration depth" in rows[0]["facts"]["labels"]["longest_intersection_segment_mm"]


def test_a_pose_is_charged_only_for_what_it_adds_over_neutral(tmp_path):
    _write(tmp_path, deform={}, board={
        "neutral": {"sides": {"Left": _side(13, 1)}},
        "flex45": {"sides": {"Left": _side(13, 1)}},
        "flex90": {"sides": {"Left": _side(26, 65, 0.637)}}})
    rows = V.deformation_failures(tmp_path)
    assert [r["at"] for r in rows if r["failure"] == "rest_state_defects"] == ["neutral Left"]
    added = [r for r in rows if r["failure"] == "hard_defects_added_by_pose"]
    assert [r["at"] for r in added] == ["flex90 Left"]
    assert added[0]["facts"]["self_intersecting_pairs"] == {"count": 65, "neutral": 1, "added": 64}


import pytest  # noqa: E402


@pytest.mark.parametrize("deform", [
    {},                                             # empty summary
    {"clipping": "yes"},                            # malformed entry
    {"clipping": {"at": "x"}},                      # no verdict
])
def test_an_empty_or_malformed_digit_report_is_not_a_pass(tmp_path, deform):
    _write(tmp_path, deform=deform, board={"neutral": {"sides": {}}, "flex90": {"sides": {}}})
    rows = V.deformation_failures(tmp_path)
    assert [r["failure"] for r in rows if r["instrument"] == "lord_z_digit_deform"] == ["MALFORMED"]


def test_unreadable_json_is_malformed_not_a_crash(tmp_path):
    (tmp_path / "digit-deform").mkdir()
    (tmp_path / "digit-deform" / "deform.json").write_text("{not json")
    (tmp_path / "arm-board").mkdir()
    (tmp_path / "arm-board" / "arm-deformation.json").write_text("[]")
    rows = V.deformation_failures(tmp_path)
    assert sorted(r["failure"] for r in rows) == ["MALFORMED", "MALFORMED"]


def test_a_board_without_a_neutral_baseline_is_malformed(tmp_path):
    _write(tmp_path, deform={"clipping": {"happened": False}}, board={"flex90": {"sides": {}}})
    rows = V.deformation_failures(tmp_path)
    assert [r["failure"] for r in rows] == ["MALFORMED"]



def test_torn_edges_are_reported_as_a_stretch_threshold_not_an_opening(tmp_path):
    def side(torn):
        return {"hard": {"flipped_faces": 0, "self_intersecting_pairs": 0, "torn_edges": torn}, "lower": {"p01": 1.0}}
    _write(tmp_path, deform={}, board={"neutral": {"sides": {"Right": side(0)}},
                                       "hand_roll_in": {"sides": {"Right": side(3)}}})
    row = [r for r in V.deformation_failures(tmp_path) if r["failure"] == "hard_defects_added_by_pose"][0]
    assert row["facts"]["edges_stretched_over_3x_rest"]["added"] == 3
    assert "torn_edges" not in row["facts"]
    assert "not a mesh opening" in row["facts"]["labels"]["edges_stretched_over_3x_rest"]


def test_a_defect_both_hands_share_is_reported_for_both(tmp_path):
    (tmp_path / "digit-deform").mkdir(parents=True)
    clip = lambda n, m: {"clipping": {"over_depth_floor": n, "max_depth_mm": m, "region_pairs": ["Middle/palm"]}}
    (tmp_path / "digit-deform" / "deform.json").write_text(json.dumps({
        "summary": {"clipping": {"happened": True, "at": "fist Left", "deepest_crossing_mm": 3.58}},
        "poses": {"fist": {"sides": {"Left": clip(7, 3.58), "Right": clip(11, 2.55)}},
                  "open": {"sides": {"Left": clip(0, 0), "Right": clip(0, 0)}}}}))
    by_side = [r for r in V.deformation_failures(tmp_path) if r["failure"] == "clipping_by_side"]
    assert sorted(r["at"] for r in by_side) == ["fist Left", "fist Right"]
    right = [r for r in by_side if r["at"] == "fist Right"][0]
    assert right["facts"]["pairs_over_floor"] == 11 and right["facts"]["longest_intersection_segment_mm"] == 2.55


# --------------------------------------------------------------------
# the Motion Certificate line: a THIRD verdict, beside the other two
# --------------------------------------------------------------------

def _certificate_payload(satisfied, gates, stored="builds/_avatar/x/motion/certificates/c.json"):
    return {"schema": "af-motion-certificate/1", "satisfied": satisfied, "gates": gates,
            "required_failed": [n for n, r in gates.items() if r["status"] == "FAIL"],
            "required_unmeasured": [n for n, r in gates.items() if r["status"] == "UNMEASURED"],
            "refusals": [] if satisfied else ["required gates are RED"],
            "certificate_id": "x:candidate-16e0b1eb7bee:16e0b1eb7bee:abc",
            "stored": {"path": stored}}


def test_a_refused_certificate_names_its_gates_and_is_not_satisfied():
    payload = _certificate_payload(False, {
        "rest_is_t_pose": {"status": "FAIL", "measured": 46.718, "limit": 5.0},
        "twist_consumed_at_rest": {"status": "FAIL", "measured": 1.3611, "limit": 0.1},
        "sweep_symmetry": {"status": "UNMEASURED", "missing": ["arms.sweep_mirror_worst_mm"]},
        "visemes": {"status": "PASS", "measured": 15}})
    s = V.motion_certificate_summary(1, "some warning line\n" + json.dumps(payload))
    assert s["attempted"] and s["exit"] == 1
    assert s["status"] == V.REFUSED and s["satisfied"] is False
    assert s["refused_on"] == ["rest_is_t_pose", "twist_consumed_at_rest"]
    assert s["unmeasured"] == ["sweep_symmetry"]
    assert s["measured"] == {"rest_is_t_pose": 46.718, "twist_consumed_at_rest": 1.3611}
    assert s["record"] == "builds/_avatar/x/motion/certificates/c.json"


def test_a_certified_record_is_the_only_way_to_be_satisfied():
    s = V.motion_certificate_summary(0, json.dumps(_certificate_payload(True, {
        "rest_is_t_pose": {"status": "PASS", "measured": 1.2, "limit": 5.0}})))
    assert s["status"] == V.CERTIFIED and s["satisfied"] is True and s["refused_on"] == []


@pytest.mark.record_not_live
def test_a_blocked_certify_is_blocked_not_refused_and_not_certified():
    """`certify-motion` exits 1 with `{"result": "BLOCKED"}` when it could
    not evaluate at all (no anatomy contract, no evidence dir); that is a
    different fact from gates failing and is reported as one."""
    s = V.motion_certificate_summary(1, json.dumps({"result": "BLOCKED", "why": "no anatomy contract at ..."}))
    assert s["status"] == V.BLOCKED and s["satisfied"] is False
    assert s["refused_on"] == [] and "no anatomy contract" in s["why"]


@pytest.mark.record_not_live
def test_exit_zero_with_no_readable_certificate_is_not_a_pass():
    s = V.motion_certificate_summary(0, "Traceback (most recent call last):\n  ...\n")
    assert s["status"] == V.UNREADABLE and s["satisfied"] is False


@pytest.mark.record_not_live
def test_a_satisfied_record_beside_a_nonzero_exit_believes_neither():
    s = V.motion_certificate_summary(1, json.dumps(_certificate_payload(True, {})))
    assert s["status"] == V.UNREADABLE and s["satisfied"] is False


def test_a_step_that_never_ran_is_not_attempted():
    s = V.motion_certificate_summary(None, "")
    assert s == {**s, "attempted": False, "status": V.NOT_ATTEMPTED, "satisfied": False}


def test_the_three_verdicts_stay_distinct_lines_each_from_its_own_source():
    """Probe acceptance, deformation verification and the motion certificate
    are three questions. Flipping one may not move another."""
    base = {"acceptance": {"motion_probe": "ACCEPTED", "motion_probe_failures": [],
                           "deformation": "ACCEPTED", "deformation_failures": []},
            "motion_certificate": V.motion_certificate_summary(0, json.dumps(_certificate_payload(True, {})))}
    lines = V.verdict_lines(base)
    assert len(lines) == 3
    assert [l.split(":")[0].strip() for l in lines] == [
        "probe acceptance", "deformation verification", "motion certificate"]
    assert "ACCEPTED" in lines[0] and "ACCEPTED" in lines[1] and "CERTIFIED" in lines[2]

    # a refused certificate changes ONLY the third line
    refused = dict(base, motion_certificate=V.motion_certificate_summary(1, json.dumps(_certificate_payload(
        False, {"rest_is_t_pose": {"status": "FAIL", "measured": 46.718}}))))
    r = V.verdict_lines(refused)
    assert r[:2] == lines[:2] and "REFUSED" in r[2] and "rest_is_t_pose" in r[2]

    # a rejected probe changes ONLY the first line; the certificate line does not move
    rejected = dict(base, acceptance=dict(base["acceptance"], motion_probe="REJECTED",
                                          motion_probe_failures=["Left pinch surface is not in the bones' frame"]))
    p = V.verdict_lines(rejected)
    assert "REJECTED (1 failure)" in p[0] and p[1:] == lines[1:]

    # deformation failures change ONLY the second line
    deformed = dict(base, acceptance=dict(base["acceptance"], deformation="REJECTED",
                                          deformation_failures=[{"failure": "clipping"}, {"failure": "stretching"}]))
    d = V.verdict_lines(deformed)
    assert "REJECTED (2 failures)" in d[1] and d[0] == lines[0] and d[2] == lines[2]

    # and a missing certificate key reads NOT_ATTEMPTED, never as certified
    assert "NOT_ATTEMPTED" in V.verdict_lines({"acceptance": base["acceptance"]})[2]


def test_the_chain_records_the_certificate_steps_as_not_required():
    """Source-level: the two new steps are launched `required=False` and are
    excluded from `execution.completed`, like the probe. A refusal is a
    finding, not a reason to lose the rest of the evidence."""
    import inspect
    src = inspect.getsource(V.main)
    for step in ("rigpose_facts", "certify_motion"):
        assert 'ch.run("%s"' % step in src
    assert '"rigpose_facts",' in src and '"certify_motion"' in src
    # both step-8 commands are keyed by the EVIDENCE candidate (the prepared
    # blend the export was bound to), never the certified rig `C`: keying
    # the certificate by `C` while the Unity sweep was filed under
    # sha256(blend_source) split one candidate's evidence in two (2026-09-27)
    assert '"--candidate", str(ev), "--json"' in src
    assert '"--candidate-sha", ev_sha' in src
    assert '"--candidate", str(C)' not in src
    assert "ev = evidence_candidate(certified=C, prepared=cand)" in src
    assert '"motion_certificate": motion_certificate' in src
