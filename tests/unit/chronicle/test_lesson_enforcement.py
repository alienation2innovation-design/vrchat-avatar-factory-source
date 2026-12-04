"""The enforcement ladder: RECORDED -> IMPLEMENTED -> VERIFIED_ON_PRODUCTION_PATH.

Gary, 2026-09-28: "A file existing, a symbol appearing, or a test naming
a rule is not proof that the protection works ... A test listed in
tests_selected but skipped or never executed is not PASS. 'Another
candidate in the same lineage passed' is not sufficient. Preserve
historical verification while showing when current verification is
stale or missing."

Every negative here is a record that WOULD have read as a working
protection under the old `path exists` rule (lessons.py:429 at
85942401), asserted to no longer do so. A positive control sits beside
each, so a ladder that refuses everything cannot pass.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from factory.chronicle import enforcement as EN
from factory.chronicle import lessons as L
from factory.chronicle.writer import Chronicle
from tools.af import lessons as CLI

REPO = Path(__file__).resolve().parents[3]
CAND = "c" * 64
OTHER = "d" * 64
CHECK = "checks/guard.py::refuse_fold"
NODE = "tests/test_guard.py::test_a_fold_is_refused"
NOT_A_TEST = "tests/test_guard.py::helper_that_is_not_a_test"


def _repo(tmp_path):
    for rel in ("contracts/identity", "contracts/lessons", "schema"):
        shutil.copytree(REPO / rel, tmp_path / rel)
    (tmp_path / "contracts/lessons/lord-z-lesson-transfer.json").unlink()
    (tmp_path / "evidence.md").write_text("measured\n", encoding="utf-8")
    (tmp_path / "checks").mkdir()
    (tmp_path / "checks/guard.py").write_text(
        "def refuse_fold(crossings):\n    if crossings:\n"
        "        raise ValueError('fold')\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_guard.py").write_text(
        "import pytest\n\n\n"
        "def test_a_fold_is_refused():\n    assert True\n\n\n"
        "def helper_that_is_not_a_test():\n    pass\n\n\n"
        "@pytest.mark.skip(reason='fixture')\n"
        "def test_skipped_regression():\n    pass\n", encoding="utf-8")
    return tmp_path


def _admit(repo, node=NODE, key="lesson:t:fold"):
    body = {"logical_key": key, "lesson_kind": "FALSE_GREEN",
            "headline": "a restoration that folds restored nothing",
            "the_general_rule": "refuse a move that creates a crossing",
            "scope": "every projection stage",
            "evidence_path": "evidence.md",
            "applies_to": {"kind": "general", "regions": [], "stages": []},
            "enforcement": [{"check": CHECK, "negative_regression": node}]}
    return L.admit_lesson(repo, "lord-z", body)[0]


def _receipt(repo, junit_path=None, *, candidate=CAND, operation="op-1",
             record=True, name="receipt.json", **over):
    """A run receipt. With `record`, the run wrote an explicit
    check-level result for CHECK -- the only thing a verification reads.
    `over` edits that record (outcome, executed, check_revision, ...)."""
    run = repo / "builds/_work/run"
    run.mkdir(parents=True, exist_ok=True)
    doc = {"schema": "af-lord-z-replay-receipt/1", "operation_id": operation,
           "candidate": {"path": "x.blend", "sha256": candidate},
           "recipe_replay": {"families": [{"family": "f", "stages": [{
               "stage": "s1", "role": "production", "stage_outcome": "PASS",
               "stage_returncode": 0,
               "report": {"summary": {"refusals": []}, "problems": []}}]}]}}
    if record:
        rec = {"check": CHECK, "executed": True, "outcome": "PASS",
               "candidate_sha256": candidate, "operation_id": operation,
               "check_revision": EN.blob_sha(repo / "checks/guard.py"),
               "negative_regression_revision":
                   EN.blob_sha(repo / "tests/test_guard.py"),
               "junit_sha256": (EN.sha256_file(junit_path)
                                if junit_path is not None else None)}
        rec.update(over)
        doc["check_results"] = [rec]
    path = run / name
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _junit(repo, node=NODE, *, state="passed", name="junit.xml"):
    classname, test = EN._node_parts(node)
    child = {"passed": "", "skipped": "<skipped message='x'/>",
             "failed": "<failure message='x'/>", "absent": ""}[state]
    cases = ("" if state == "absent" else
             f"<testcase classname='{classname}' name='{test}'>{child}"
             f"</testcase>")
    path = repo / name
    path.write_text(f"<?xml version='1.0'?><testsuites><testsuite "
                    f"name='pytest'>{cases}</testsuite></testsuites>",
                    encoding="utf-8")
    return path


def _real_junit(repo, *node_ids):
    """junit from an ACTUAL pytest run, so the classname mapping is the
    one pytest writes and not the one this module assumes."""
    out = repo / "real-junit.xml"
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-p",
                    "no:cacheprovider", "--rootdir", str(repo),
                    f"--junitxml={out}", *node_ids], cwd=repo,
                   capture_output=True, check=False)
    return out


def _verify(repo, lesson, **over):
    args = dict(over)
    # defaults are built only when not overridden: each writes files. The
    # junit comes first: the run's check-level record binds its sha256.
    if "junit_path" not in args:
        args["junit_path"] = _real_junit(repo, NODE)
    if "receipt_path" not in args:
        args["receipt_path"] = _receipt(repo, args["junit_path"])
    args.setdefault("candidate_sha256", CAND)
    return EN.record_verification(repo, "lord-z", lesson["event_id"],
                                  **args)[0]


def _ladder(repo, lesson, candidate=None):
    row = next(r for r in Chronicle(repo, "lord-z").read()
               if r["event_id"] == lesson["event_id"])
    return EN.ladder(row, repo, EN.verification_rows(repo, "lord-z"),
                     candidate_sha256=candidate)


# --- RECORDED vs IMPLEMENTED ---------------------------------------------

@pytest.mark.record_not_live
def test_an_existing_check_whose_regression_is_not_collected_stays_recorded(
        tmp_path):
    repo = _repo(tmp_path)
    # the file exists, the symbol exists -- and pytest collects nothing
    lesson = _admit(repo, node=NOT_A_TEST)
    got = _ladder(repo, lesson)
    assert got["status"] == EN.RECORDED
    assert any("not collected" in w for w in got["why"])


def test_positive_control_a_collected_regression_is_implemented(tmp_path):
    repo = _repo(tmp_path)
    got = _ladder(repo, _admit(repo))
    assert got["status"] == EN.IMPLEMENTED
    assert got["verification"]["state"] == EN.V_NOT_QUERIED


@pytest.mark.record_not_live
def test_a_legacy_file_only_citation_is_recorded_not_implemented(tmp_path):
    """seq 34: two production files cited, no regression at all."""
    repo = _repo(tmp_path)
    row = {"event_id": "x", "enforcement": ["checks/guard.py",
                                            "tests/test_guard.py"]}
    got = EN.ladder(row, repo, [])
    assert got["status"] == EN.RECORDED and got["legacy"]
    row = {"event_id": "y", "enforcement": [
        "docs/r14/evidence/x.json::runs[].status"]}
    assert EN.ladder(row, repo, [])["status"] == EN.RECORDED
    row = {"event_id": "z", "enforcement": ["checks/guard.py", NODE]}
    assert EN.ladder(row, repo, [])["status"] == EN.IMPLEMENTED


# --- VERIFIED needs an EXECUTED regression ---------------------------------

def test_positive_control_a_real_run_verifies_the_queried_candidate(tmp_path):
    repo = _repo(tmp_path)
    lesson = _admit(repo)
    ver = _verify(repo, lesson)
    assert ver["event_type"] == "note"
    assert ver["note_kind"] == EN.VERIFICATION_EVENT
    assert EN.is_verification_row(ver)
    [entry] = ver["entries"]
    assert entry["regression_result"]["outcome"] == EN.PASSED
    assert entry["check_result"]["source"] == "check_results"
    assert entry["check_result"]["executed"] is True
    got = _ladder(repo, lesson, CAND)
    assert got["status"] == EN.VERIFIED_ON_PRODUCTION_PATH
    assert got["verification"]["current"]["operation_id"] == "op-1"


@pytest.mark.record_not_live
@pytest.mark.parametrize("state", ["skipped", "absent", "failed"])
def test_a_regression_that_did_not_execute_and_pass_is_refused(tmp_path,
                                                                state):
    repo = _repo(tmp_path)
    lesson = _admit(repo)
    rows = len(Chronicle(repo, "lord-z").read())
    with pytest.raises(EN.EnforcementError, match=state.upper()):
        _verify(repo, lesson, junit_path=_junit(repo, state=state))
    assert len(Chronicle(repo, "lord-z").read()) == rows
    assert _ladder(repo, lesson, CAND)["status"] == EN.IMPLEMENTED


@pytest.mark.record_not_live
def test_a_really_skipped_test_is_not_pass(tmp_path):
    repo = _repo(tmp_path)
    node = "tests/test_guard.py::test_skipped_regression"
    assert EN.junit_outcome(_real_junit(repo, node), node)["outcome"] == \
        EN.SKIPPED
    assert EN.junit_outcome(_real_junit(repo, NODE), node)["outcome"] == \
        EN.ABSENT


@pytest.mark.record_not_live
def test_a_forged_row_with_a_skipped_regression_never_reads_verified(
        tmp_path):
    """Even if a row bypassed `verify`, the ladder re-reads the outcome."""
    repo = _repo(tmp_path)
    lesson = _admit(repo)
    ver = _verify(repo, lesson)
    forged = json.loads(json.dumps(ver))
    forged["entries"][0]["regression_result"]["outcome"] = EN.SKIPPED
    row = next(r for r in Chronicle(repo, "lord-z").read()
               if r["event_id"] == lesson["event_id"])
    got = EN.ladder(row, repo, [forged], candidate_sha256=CAND)
    assert got["status"] == EN.IMPLEMENTED
    assert got["verification"]["state"] == EN.V_STALE


# --- candidate scope ----------------------------------------------------

@pytest.mark.record_not_live
def test_another_candidates_verification_is_historical_not_current(tmp_path):
    repo = _repo(tmp_path)
    lesson = _admit(repo)
    junit = _real_junit(repo, NODE)
    _verify(repo, lesson, junit_path=junit,
            receipt_path=_receipt(repo, junit, candidate=OTHER),
            candidate_sha256=OTHER)
    got = _ladder(repo, lesson, CAND)
    assert got["status"] == EN.IMPLEMENTED
    assert got["verification"]["state"] == EN.V_MISSING
    [hist] = got["verification"]["historical"]
    assert hist["role"] == EN.HISTORICAL
    assert hist["candidate_sha256"] == OTHER
    # the historical verification is preserved, and is current for ITS sha
    assert _ladder(repo, lesson, OTHER)["status"] == \
        EN.VERIFIED_ON_PRODUCTION_PATH


@pytest.mark.record_not_live
def test_a_receipt_for_another_candidate_is_refused_at_verify(tmp_path):
    repo = _repo(tmp_path)
    lesson = _admit(repo)
    with pytest.raises(EN.EnforcementError, match="another candidate"):
        junit = _real_junit(repo, NODE)
        _verify(repo, lesson, junit_path=junit,
                receipt_path=_receipt(repo, junit, candidate=OTHER))


def test_no_candidate_queried_never_reads_verified(tmp_path):
    repo = _repo(tmp_path)
    lesson = _admit(repo)
    _verify(repo, lesson)
    got = _ladder(repo, lesson)
    assert got["status"] == EN.IMPLEMENTED
    assert got["verification"]["historical"][0]["current_now"]


# --- staleness ------------------------------------------------------------

@pytest.mark.record_not_live
def test_a_check_edited_after_verification_is_stale(tmp_path):
    repo = _repo(tmp_path)
    lesson = _admit(repo)
    _verify(repo, lesson)
    guard = repo / "checks/guard.py"
    guard.write_text(guard.read_text(encoding="utf-8")
                     + "\n# loosened\n", encoding="utf-8")
    got = _ladder(repo, lesson, CAND)
    assert got["status"] == EN.IMPLEMENTED
    assert got["verification"]["state"] == EN.V_STALE
    assert any("STALE" in w for w in got["why"])
    # history preserved: the row is still there, unedited
    assert Chronicle(repo, "lord-z").verify()["ok"]
    assert len(EN.verification_rows(repo, "lord-z")) == 1


@pytest.mark.record_not_live
def test_a_regression_edited_after_verification_is_stale(tmp_path):
    repo = _repo(tmp_path)
    lesson = _admit(repo)
    _verify(repo, lesson)
    test = repo / "tests/test_guard.py"
    test.write_text(test.read_text(encoding="utf-8").replace(
        "assert True", "pass"), encoding="utf-8")
    assert _ladder(repo, lesson, CAND)["verification"]["state"] == \
        EN.V_STALE


# --- the receipt must carry the check's EXECUTED result -------------------

@pytest.mark.record_not_live
def test_codex_case_1_an_unrelated_empty_field_is_not_the_checks_pass(tmp_path):
    """Reproduced 2026-09-28: `field:problems==[]` accepted an unrelated
    empty list as the named check's PASS. The receipt below HAS such a
    field (and a PASS stage) but no check-level record: refused."""
    repo = _repo(tmp_path)
    lesson = _admit(repo)
    junit = _real_junit(repo, NODE)
    receipt = _receipt(repo, junit, record=False)
    assert json.loads(receipt.read_text())["recipe_replay"]["families"][0][
        "stages"][0]["report"]["problems"] == []
    rows = len(Chronicle(repo, "lord-z").read())
    with pytest.raises(EN.EnforcementError, match="UNAVAILABLE"):
        _verify(repo, lesson, junit_path=junit, receipt_path=receipt)
    assert len(Chronicle(repo, "lord-z").read()) == rows


@pytest.mark.record_not_live
def test_codex_case_2_a_pass_stage_that_names_the_check_did_not_run_it(tmp_path):
    """Reproduced 2026-09-28: `stage:s1` accepted a PASS stage whose note
    said the check's filename "was not executed". Filename substring
    matching is not execution proof: refused without a check-level record."""
    repo = _repo(tmp_path)
    lesson = _admit(repo)
    junit = _real_junit(repo, NODE)
    receipt = _receipt(repo, junit, record=False)
    doc = json.loads(receipt.read_text())
    doc["recipe_replay"]["families"][0]["stages"][0]["note"] = (
        "checks/guard.py was not executed")
    receipt.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(EN.EnforcementError, match="UNAVAILABLE"):
        _verify(repo, lesson, junit_path=junit, receipt_path=receipt)


@pytest.mark.record_not_live
@pytest.mark.parametrize("over, match", [
    ({"executed": False}, "not recorded as EXECUTED"),
    ({"outcome": "FAIL"}, "not PASS"),
    ({"candidate_sha256": "e" * 64}, "names candidate"),
    ({"operation_id": "op-other"}, "names operation"),
    ({"check_revision": None}, "check_revision"),
    ({"negative_regression_revision": "HEAD"}, "negative_regression_revision"),
    ({"junit_sha256": "f" * 64}, "regression results"),
])
def test_a_check_level_record_that_does_not_bind_this_run_is_refused(
        tmp_path, over, match):
    repo = _repo(tmp_path)
    lesson = _admit(repo)
    junit = _real_junit(repo, NODE)
    rows = len(Chronicle(repo, "lord-z").read())
    with pytest.raises(EN.EnforcementError, match=match):
        _verify(repo, lesson, junit_path=junit,
                receipt_path=_receipt(repo, junit, **over))
    assert len(Chronicle(repo, "lord-z").read()) == rows


@pytest.mark.record_not_live
def test_two_records_for_one_check_are_refused_not_picked_between(tmp_path):
    repo = _repo(tmp_path)
    lesson = _admit(repo)
    junit = _real_junit(repo, NODE)
    receipt = _receipt(repo, junit)
    doc = json.loads(receipt.read_text())
    doc["check_results"].append(dict(doc["check_results"][0], outcome="FAIL"))
    receipt.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(EN.EnforcementError, match="exactly one"):
        _verify(repo, lesson, junit_path=junit, receipt_path=receipt)


@pytest.mark.record_not_live
def test_todays_revision_is_never_stamped_onto_an_older_runs_evidence(tmp_path):
    """The run executed an OLDER check revision. The verification row keeps
    the run's revision, so the ladder reads it STALE at once -- it is not
    re-labelled with the current blob."""
    repo = _repo(tmp_path)
    lesson = _admit(repo)
    junit = _real_junit(repo, NODE)
    old = "0" * 40
    ver = _verify(repo, lesson, junit_path=junit,
                  receipt_path=_receipt(repo, junit, check_revision=old))
    assert ver["entries"][0]["check_revision"] == old
    got = _ladder(repo, lesson, CAND)
    assert got["status"] == EN.IMPLEMENTED
    assert got["verification"]["state"] == EN.V_STALE


@pytest.mark.record_not_live
def test_a_legacy_row_cannot_be_verified(tmp_path):
    repo = _repo(tmp_path)
    from factory.chronicle.event import build
    row, _ = Chronicle(repo, "lord-z").append_event(build(
        avatar_id="lord-z", event_type="lesson_retained", actor_type="lead",
        status="REPORTED", logical_key="lesson:legacy", headline="h",
        the_general_rule="r", enforcement=["checks/guard.py", NODE]))
    junit = _real_junit(repo, NODE)
    with pytest.raises(EN.EnforcementError, match="no link"):
        EN.record_verification(repo, "lord-z", row["event_id"],
                               receipt_path=_receipt(repo, junit),
                               candidate_sha256=CAND, junit_path=junit)


def test_a_linked_historical_row_verifies_through_the_same_read_view(tmp_path):
    """A historical row is never duplicated to be verified: its link in
    contracts/lessons/enforcement-links.json is read by record_verification
    exactly as the ladder reads it."""
    repo = _repo(tmp_path)
    from factory.chronicle.event import build
    row, _ = Chronicle(repo, "lord-z").append_event(build(
        avatar_id="lord-z", event_type="lesson_retained", actor_type="lead",
        status="REPORTED", logical_key="lesson:linked", headline="h",
        the_general_rule="r", enforcement=["checks/guard.py"]))
    links = repo / EN.LINKS_PATH
    links.parent.mkdir(parents=True, exist_ok=True)
    links.write_text(json.dumps({"schema": "af-lesson-enforcement-links/1",
                                 "links": {row["event_id"]: {
                                     "seq": row["seq"], "enforcement": [
                                         {"check": CHECK,
                                          "negative_regression": NODE}]}}}),
                     encoding="utf-8")
    junit = _real_junit(repo, NODE)
    ver, _ = EN.record_verification(repo, "lord-z", row["event_id"],
                                    receipt_path=_receipt(repo, junit),
                                    candidate_sha256=CAND, junit_path=junit)
    assert ver["entries"][0]["entries_via"] == "link overlay"
    got = EN.ladder(row, repo, EN.verification_rows(repo, "lord-z"),
                    candidate_sha256=CAND)
    assert got["status"] == EN.VERIFIED_ON_PRODUCTION_PATH


# --- the row itself -------------------------------------------------------

def test_the_verification_row_is_the_leads_and_never_verdict_shaped(tmp_path):
    repo = _repo(tmp_path)
    lesson = _admit(repo)
    before = L.retrieve(repo, "lord-z")["lesson_set_digest"]
    ver = _verify(repo, lesson)
    assert ver["actor_type"] == "lead" and ver["admitted_by"] == "lead"
    assert ver["gary_verdict_effect"] == "NONE"
    assert not set(ver) & {"decision", "verdict", "gate",
                           "candidate_verdict"}
    assert ver["candidate_sha256"] == CAND
    assert ver["receipt"]["sha256"] == ver["subject"]["sha256"]
    after = L.retrieve(repo, "lord-z")
    assert after["lesson_set_digest"] == before, \
        "a verification is not a lesson and moves no plan's digest"
    assert ver["event_id"] not in {l["event_id"] for l in after["lessons"]}


@pytest.mark.record_not_live
def test_a_plain_note_that_looks_like_a_verification_is_not_one(tmp_path):
    """The kind is keyed on note_kind AND the verification schema: a
    `note` merely carrying a lesson id and a sha is not a verification."""
    repo = _repo(tmp_path)
    lesson = _admit(repo)
    real = _verify(repo, lesson)
    for drop in ("note_kind", "verification_schema"):
        fake = {k: v for k, v in real.items() if k != drop}
        row = next(r for r in Chronicle(repo, "lord-z").read()
                   if r["event_id"] == lesson["event_id"])
        got = EN.ladder(row, repo, [fake], candidate_sha256=CAND)
        assert got["status"] == EN.IMPLEMENTED, drop


def test_the_cli_verifies_and_reports_the_ladder(tmp_path, capsys):
    repo = _repo(tmp_path)
    lesson = _admit(repo)
    unverified = _admit(repo, node=NOT_A_TEST, key="lesson:t:other")
    junit = _real_junit(repo, NODE)
    code = CLI.main(["--repo", str(repo), "verify", "--avatar", "lord-z",
                     "--lesson", lesson["event_id"],
                     "--run", str(_receipt(repo, junit)),
                     "--candidate-sha256", CAND,
                     "--pytest-junit", str(junit)])
    assert code == 0
    # the old free-form source flag is gone: a stage or field is never a result
    with pytest.raises(SystemExit):
        CLI.main(["--repo", str(repo), "verify", "--avatar", "lord-z",
                  "--lesson", lesson["event_id"], "--run", str(_receipt(repo, junit)),
                  "--candidate-sha256", CAND, "--pytest-junit", str(junit),
                  "--check-result", "stage:s1"])
    capsys.readouterr()
    assert CLI.main(["--repo", str(repo), "enforcement-status", "--avatar",
                     "lord-z", "--candidate-sha256", CAND, "--json"]) == 0
    table = json.loads(capsys.readouterr().out)
    by_id = {r["event_id"]: r for r in table["lessons"]}
    assert by_id[lesson["event_id"]]["status"] == \
        EN.VERIFIED_ON_PRODUCTION_PATH
    assert by_id[unverified["event_id"]]["status"] == EN.RECORDED
    assert CLI.main(["--repo", str(repo), "enforcement-status", "--avatar",
                     "lord-z", "--candidate-sha256", OTHER]) == 0
    text = capsys.readouterr().out
    assert "VERIFIED_ON_PRODUCTION_PATH" not in text.split("counts:")[1] \
        .splitlines()[0]
    assert f"HISTORICAL {CAND[:12]}" in text
    # a refusal is exit 1 and writes nothing
    rows = len(Chronicle(repo, "lord-z").read())
    skipped = _junit(repo, state="skipped")
    assert CLI.main(["--repo", str(repo), "verify", "--avatar", "lord-z",
                     "--lesson", lesson["event_id"],
                     "--run", str(_receipt(repo, skipped, name="r2.json")),
                     "--candidate-sha256", CAND,
                     "--pytest-junit", str(skipped)]) == 1
    assert len(Chronicle(repo, "lord-z").read()) == rows
