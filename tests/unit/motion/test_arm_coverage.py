"""factory.motion.arm_coverage: the required arm motions come from the contract, never from the rows a review happens to contain (whole-arm plan 2026-11-08).  Negative fixtures first."""
import hashlib
import json
from pathlib import Path

from factory.motion import arm_coverage as AC

REPO = Path(__file__).resolve().parents[3]
CONTRACT = AC.load(REPO)


def _all_pass(side="both"):
    return [{"id": "R%d" % i, "motion_id": r["id"], "side": side, "verdict": "PASS", "pose_check": "VALID"} for i, r in enumerate(CONTRACT["required"])]


def test_contract_is_present_and_names_the_shoulders():
    assert CONTRACT and {"shoulder.lateral", "shoulder.forward", "shoulder.overhead", "shoulder.cross_body"} <= {r["id"] for r in CONTRACT["required"]}


def test_one_passing_elbow_row_is_not_whole_arm_completion():
    st = AC.assess([{"id": "R1", "motion_id": "elbow.90", "side": "both", "verdict": "PASS", "pose_check": "VALID"}], CONTRACT)
    assert st["state"] == "UNVERIFIED" and "shoulders" in st["regions_missing"]


def test_a_passing_elbow_with_a_failed_shoulder_fails():
    rows = _all_pass()
    rows.append({"id": "X", "motion_id": "shoulder.forward", "side": "Left", "verdict": "FAIL"})
    st = AC.assess(rows, CONTRACT)
    assert st["state"] == "FAIL" and st["failed"][0]["motion_id"] == "shoulder.forward"


def test_a_pass_without_a_valid_pose_does_not_count():
    rows = [r for r in _all_pass() if r["motion_id"] != "raise.forward"] + [{"id": "F", "motion_id": "raise.forward", "side": "both", "verdict": "PASS"}]
    st = AC.assess(rows, CONTRACT)
    assert st["state"] == "UNVERIFIED" and len(st["not_valid_pose"]) == 2


def test_free_text_rows_count_for_nothing():
    st = AC.assess([{"id": "T", "region": "arms_hands", "motion": "all arm motions", "side": "both", "verdict": "PASS"}], CONTRACT)
    assert st["state"] == "UNVERIFIED" and not st["passed"]


def test_one_side_only_leaves_the_other_missing():
    st = AC.assess(_all_pass("Left"), CONTRACT)
    assert st["state"] == "UNVERIFIED" and {m["side"] for m in st["missing"]} == {"Right"}


def test_every_required_row_passing_in_valid_poses_passes():
    assert AC.assess(_all_pass(), CONTRACT)["state"] == "PASS"


def _review(tmp, rows, blend):
    ev = tmp / "ev.png"; ev.write_bytes(b"x")
    rows = [dict(r, evidence=[{"path": str(ev), "sha256": hashlib.sha256(b"x").hexdigest()}]) for r in rows]
    d = tmp / "_agents" / "rev"; d.mkdir(parents=True)
    doc = {"schema": "af-vr-motion-review/1", "identity": {"product": "lord-z", "candidate": "z4m", "blend": {"sha256": blend}}, "rows": rows}
    p = d / "motions.json"; p.write_text(json.dumps(doc), encoding="utf-8"); (d / "report.md").write_text("r", encoding="utf-8")
    return {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}, ev


def test_verify_review_binds_candidate_evidence_and_coverage(tmp_path):
    blend = "a" * 64
    ref, ev = _review(tmp_path, _all_pass(), blend)
    assert AC.verify_review(REPO, tmp_path, ref, blend) == []
    assert AC.verify_review(REPO, tmp_path, ref, "b" * 64)                       # another candidate's bytes
    ev.write_bytes(b"changed")
    assert any("evidence" in p or "match" in p for p in AC.verify_review(REPO, tmp_path, ref, blend))   # stale evidence


def test_verify_review_refuses_an_elbow_only_review(tmp_path):
    blend = "c" * 64
    ref, _ = _review(tmp_path, [{"id": "R1", "motion_id": "elbow.90", "side": "both", "verdict": "PASS", "pose_check": "VALID"}], blend)
    probs = AC.verify_review(REPO, tmp_path, ref, blend)
    assert probs and "UNVERIFIED" in probs[0]
