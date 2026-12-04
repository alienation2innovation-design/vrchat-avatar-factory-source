"""A motion review's completed work and its verdict are separate things, read from the review's own rows and bound to exact bytes."""
import json

import pytest

from factory.motion import review_status as R

pytestmark = pytest.mark.record_not_live
BLEND, OTHER = "a" * 64, "b" * 64


def row(verdict, motion="walk", evidence=None):
    return {"region": "legs_feet", "motion": motion, "side": "Left", "verdict": verdict, "direct_observation": "seen", "hypothesis": "", "smallest_evidence_request": "ask", "evidence": evidence or []}


def write(tmp_path, rows, *, task="t1", tag="z4m", blend=BLEND, report=True, **extra):
    builds = tmp_path / "builds"; d = builds / "_agents" / task; d.mkdir(parents=True)
    doc = {"schema": R.SCHEMA, "identity": {"product": "lord-z", "task_id": task, "candidate": tag, "blend": {"sha256": blend}}, "rows": rows, **extra}
    (d / "motions.json").write_text(json.dumps(doc), encoding="utf-8")
    if report:
        (d / "report.md").write_text("report", encoding="utf-8")
    return builds


def derive(tmp_path, builds, sha=BLEND):
    return R.derive(tmp_path, builds, "lord-z", "z4m", sha)


def test_a_finished_review_of_a_failing_motion_is_completed_work_with_a_fail_verdict(tmp_path):
    latest = derive(tmp_path, write(tmp_path, [row("PASS"), row("FAIL", "hip raise"), row("UNVERIFIED", "locomotion")]))["latest"]
    assert (latest["work_state"], latest["verdict"]) == ("COMPLETED", "FAIL")
    assert [f["motion"] for f in latest["failures"]] == ["hip raise"]
    assert [m["motion"] for m in latest["missing_coverage"]] == ["locomotion"]


def test_a_stated_pass_does_not_outrank_a_failing_row(tmp_path):
    latest = derive(tmp_path, write(tmp_path, [row("FAIL")], aggregate="PASS", counts={"PASS": 1, "FAIL": 0, "UNVERIFIED": 0}))["latest"]
    assert latest["verdict"] == "FAIL"
    assert len(latest["problems"]) == 2


def test_rows_with_missing_coverage_are_not_a_pass(tmp_path):
    assert derive(tmp_path, write(tmp_path, [row("PASS"), row("UNVERIFIED")]))["latest"]["verdict"] == "UNVERIFIED"


def test_a_review_with_no_rows_is_not_completed_and_not_a_pass(tmp_path):
    latest = derive(tmp_path, write(tmp_path, []))["latest"]
    assert (latest["work_state"], latest["verdict"]) == ("INCOMPLETE", "UNVERIFIED")


def test_rows_without_a_saved_report_are_not_completed(tmp_path):
    assert derive(tmp_path, write(tmp_path, [row("PASS")], report=False))["latest"]["work_state"] == "INCOMPLETE"


def test_a_review_of_other_bytes_under_the_same_tag_does_not_apply(tmp_path):
    out = derive(tmp_path, write(tmp_path, [row("PASS")], blend=OTHER))
    assert out["latest"] is None
    assert out["reviews"][0]["applies"] is False and "not z4m" in out["reviews"][0]["why_not"]


def test_a_review_of_another_candidate_is_not_listed(tmp_path):
    assert derive(tmp_path, write(tmp_path, [row("PASS")], tag="z4i"))["reviews"] == []


def test_missing_evidence_is_reported(tmp_path):
    out = derive(tmp_path, write(tmp_path, [row("PASS", evidence=[{"path": "builds/_avatar/gone.json"}])]))
    assert out["latest"] is None                                       # a review whose evidence is gone is not presented as current
    assert any("missing" in p for p in out["latest_historical"]["problems"])


def test_a_review_under_an_older_profile_says_so(tmp_path):
    builds = write(tmp_path, [row("FAIL")])
    f = builds / "_agents/t1/motions.json"; doc = json.loads(f.read_text("utf-8")); doc["identity"]["profile"] = [{"sha256": "old"}]; f.write_text(json.dumps(doc), "utf-8")
    cov = tmp_path / "avatar-projects/lord-z"; cov.mkdir(parents=True)
    (cov / "coverage.json").write_text(json.dumps({"components": {"parts": [{"leg_motion": {"profile": {"sha256": "new"}}}]}}), "utf-8")
    assert derive(tmp_path, builds)["latest"]["profile_current"] is False
