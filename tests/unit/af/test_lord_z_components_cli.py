"""`tools.af.lord_z_components`: the closed CLI the Lead drives.

Every verb takes only the arguments the plan writes, reads its exact
committed inputs, and returns 0 only on a verified outcome. The
ceremony verb prints exactly two copy-ready PowerShell lines when it is
not at a console and records nothing.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (str(REPO_ROOT), str(REPO_ROOT / "tools" / "af"),
          str(REPO_ROOT / "tests" / "unit" / "components")):
    if p not in sys.path:
        sys.path.insert(0, p)

import lord_z_components as CLI  # noqa: E402
from factory.components import runner, visual  # noqa: E402
from lordz_synthetic import (ORDINARY, FakeGit, TrackedGit, Tty,  # noqa: E402
                             fake_producer, write_contract_tree)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    write_contract_tree(tmp_path)
    (tmp_path / "contracts/components/lord-z/source-import.json").write_text(
        json.dumps({"schema": "af-lord-z-source-import-pin/1", "package_path": "x",
                    "package_digest": "1" * 64, "sources": []}), encoding="utf-8")
    (tmp_path / "contracts/pipeline").mkdir(parents=True)
    (tmp_path / "contracts/pipeline/lord-z-components.json").write_bytes(
        (REPO_ROOT / "contracts/pipeline/lord-z-components.json").read_bytes())
    (tmp_path / "agents/dag").mkdir(parents=True)
    (tmp_path / "agents/dag/af-r14.json").write_bytes(
        (REPO_ROOT / "agents/dag/af-r14.json").read_bytes())
    monkeypatch.setattr(CLI, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(CLI, "_producer", fake_producer)
    monkeypatch.setattr(CLI, "_git", lambda root: FakeGit())
    monkeypatch.setattr(CLI, "_ceremony_git", lambda root: TrackedGit(root))
    monkeypatch.setattr(CLI, "_ancestry", lambda: ORDINARY)
    monkeypatch.setattr(CLI, "_env", lambda: {})
    return tmp_path


def run(argv, capsys):
    rc = CLI.main([str(a) for a in argv])
    out = capsys.readouterr().out
    try:
        doc = json.loads(out)
    except ValueError:
        doc = out
    return rc, doc


def _run_iteration(repo, capsys, run_id="r0"):
    plan = repo / "contracts/components/lord-z/plans/torso-back-pelvis.json"
    staging = repo / f"builds/_components/lord-z/lord-z-full-rebuild-v1/.incoming/{run_id}"
    receipt = repo / f"builds/_avatar/lord-z/runs/{run_id}/torso-back-pelvis/iteration-receipt.json"
    rc, doc = run(["run", "--plan", plan, "--iteration", "i000",
                   "--source-import", repo / "contracts/components/lord-z/source-import.json",
                   "--staging", staging, "--receipt", receipt], capsys)
    assert rc == 0, doc
    return plan, receipt, staging


def _inspect(repo, capsys, plan, receipt, staging):
    result = receipt.parent / "review" / "inspect-result.json"
    rc, doc = run(["inspect", "--plan", plan, "--iteration-receipt", receipt,
                   "--staging", staging, "--out", receipt.parent / "review",
                   "--result", result], capsys)
    assert rc == 0, doc
    return doc


def test_plan_status_reopens_the_static_plan_and_the_exact_intake(repo, capsys):
    record_dir = repo / "builds/_lead/lord-z-intake/20260911T000000"
    record_dir.mkdir(parents=True)
    record = {"schema": "af-lord-z-intake/1", "repo_root": str(repo), "branch": "m1",
              "git_sha": "a" * 40, "tracked_status": [],
              "untracked": [{"path": "x.py", "sha256": "b" * 64}],
              "worktrees": [], "process_snapshot": [], "current_status": {},
              "frontiers": {}, "baselines": {}}
    (record_dir / "intake.json").write_bytes(json.dumps(record).encode())
    import hashlib
    sel = repo / "runtime/lord-z/active-intake.json"
    sel.parent.mkdir(parents=True)
    sel.write_bytes(json.dumps({
        "schema": "af-lord-z-intake-selection/1",
        "intake_record_path": "builds/_lead/lord-z-intake/20260911T000000/intake.json",
        "intake_record_sha256": hashlib.sha256(
            (record_dir / "intake.json").read_bytes()).hexdigest()}).encode())
    rc, doc = run(["plan-status", "--plan", repo / "contracts/pipeline/lord-z-components.json",
                   "--intake-checkpoint", "runtime/lord-z/active-intake.json", "--json"], capsys)
    assert rc == 0
    assert doc["intake_record_sha256"] == hashlib.sha256(
        (record_dir / "intake.json").read_bytes()).hexdigest()
    assert doc["execution_mode"] == "CANONICAL_LEAD_DIRECT"
    assert doc["untracked_count"] == 1


def test_run_then_inspect_then_review_status_prints_the_ceremony_lines(repo, capsys):
    plan, receipt, staging = _run_iteration(repo, capsys)
    doc = _inspect(repo, capsys, plan, receipt, staging)
    assert doc["schema"] == "af-lord-z-inspect-result/1"
    assert doc["status"] == "COMPLETE"
    assert doc["request_path"].startswith("chronicle/lord-z/visual-evidence/")
    rc, status = run(["review-status", "--pipeline",
                      repo / "contracts/pipeline/lord-z-components.json", "--json"],
                     capsys)
    assert rc == 0
    assert status["phase"] == "AWAITING_VISUAL_DECISION"
    assert status["interactive_command"].startswith("& ")
    assert "--interactive" in status["interactive_command"]


def test_record_visual_decision_outside_a_console_prints_two_lines_and_records_nothing(
        repo, capsys, monkeypatch):
    plan, receipt, staging = _run_iteration(repo, capsys)
    doc = _inspect(repo, capsys, plan, receipt, staging)
    monkeypatch.setattr(CLI, "_ancestry", lambda: ORDINARY + [{"pid": 9, "name": "node.exe"}])
    result = receipt.parent / "review" / "visual-decision-result.json"
    rc = CLI.main(["record-visual-decision", "--request", str(repo / doc["request_path"]),
                   "--interactive", "--result", str(result)])
    out = capsys.readouterr().out.strip().splitlines()
    assert rc == 1
    assert len(out) == 2
    assert out[0] == "Set-Location -LiteralPath 'C:\\Projects\\vrchat-avatar-factory'"
    assert "record-visual-decision --request '" in out[1]
    assert str((repo / doc["request_path"]).resolve()) in out[1]
    assert "--interactive" in out[1] and str(result.resolve()) in out[1]
    assert not list((repo / doc["request_path"]).parent.glob("response-*.json"))


def test_the_ceremony_verb_takes_no_actor_verdict_or_candidate(repo, capsys):
    for extra in (["--actor", "gary"], ["--by", "Gary"], ["--verdict", "APPROVE_VISUAL"],
                  ["--candidate", "x"], ["--gate", "g"], ["--evidence-source", "s"]):
        with pytest.raises(SystemExit):
            CLI.main(["record-visual-decision", "--request", "r", "--interactive",
                      "--result", "o", *extra])


def test_freeze_verify_pin_and_a_reject_route_through_the_cli(repo, capsys, monkeypatch):
    plan, receipt, staging = _run_iteration(repo, capsys)
    doc = _inspect(repo, capsys, plan, receipt, staging)
    request = repo / doc["request_path"]
    result = receipt.parent / "review" / "visual-decision-result.json"
    monkeypatch.setattr(CLI.sys, "stdin", Tty("APPROVE_VISUAL c0ffee\n"))
    monkeypatch.setattr(CLI, "_challenge", lambda: "c0ffee")
    monkeypatch.setattr(CLI, "_stdout_tty", lambda: True)
    rc = CLI.main(["record-visual-decision", "--request", str(request), "--interactive",
                   "--result", str(result)])
    capsys.readouterr()
    assert rc == 0
    rc, status = run(["review-status", "--pipeline",
                      repo / "contracts/pipeline/lord-z-components.json", "--json"], capsys)
    assert status["phase"] == "DECIDED" and status["resolution"] == "VERIFIED_APPROVAL"
    freeze_result = receipt.parent / "review" / "freeze-result.json"
    rc, frozen = run(["freeze", "--plan", plan, "--iteration-receipt", receipt,
                      "--visual-request", request, "--candidate-location", staging,
                      "--result", freeze_result], capsys)
    assert rc == 0, frozen
    rc, pin = run(["verify-pin", "--pin", repo / frozen["pin_path"], "--json"], capsys)
    assert rc == 0 and pin["result"] == "VERIFIED"
    assert pin["candidate_sha256"] == frozen["candidate_sha256"]


def test_record_defect_and_correction_red_from_a_rejection(repo, capsys, monkeypatch):
    plan, receipt, staging = _run_iteration(repo, capsys)
    doc = _inspect(repo, capsys, plan, receipt, staging)
    request = repo / doc["request_path"]
    result = receipt.parent / "review" / "visual-decision-result.json"
    monkeypatch.setattr(CLI.sys, "stdin", Tty("REJECT_VISUAL c0ffee\n"))
    monkeypatch.setattr(CLI, "_challenge", lambda: "c0ffee")
    monkeypatch.setattr(CLI, "_stdout_tty", lambda: True)
    assert CLI.main(["record-visual-decision", "--request", str(request),
                     "--interactive", "--result", str(result)]) == 0
    capsys.readouterr()
    rc, status = run(["review-status", "--pipeline",
                      repo / "contracts/pipeline/lord-z-components.json",
                      "--require-resolution", "REJECTED", "--json"], capsys)
    assert status["phase"] == "DECIDED" and status["resolution"] == "REJECTED"
    decision = json.loads(result.read_text("utf-8"))
    spec = receipt.parent / "correction-spec-i001.json"
    spec.write_text(json.dumps({
        "schema": runner.CORRECTION_SPEC_SCHEMA, "component_id": "torso-back-pelvis",
        "defect_slug": "lumbar", "visible_defect": "flat lower back",
        "intended_visible_change": "restore the curve",
        "mutable_mask": {"vertex_ids": [1], "material_slots": [], "interface_ids": []}}),
        encoding="utf-8")
    defect = receipt.parent / "defect-i001.json"
    rc, packet = run(["record-defect", "--plan", plan, "--parent-receipt", receipt,
                      "--visual-request", repo / decision["request_path"],
                      "--visual-response", repo / decision["response_receipt_path"],
                      "--correction-spec", spec, "--out", defect], capsys)
    assert rc == 0, packet
    assert packet["schema"] == "af-component-defect/1"
    assert packet["target_component_id"] == "torso-back-pelvis"
    assert packet["parent_candidate_sha256"] == json.loads(
        receipt.read_text("utf-8"))["candidate_sha256"]
    rc, corr = run(["correction-status", "--pipeline",
                    repo / "contracts/pipeline/lord-z-components.json", "--json"], capsys)
    assert corr["phase"] == "TEST_REQUIRED"
    test_path = repo / packet["iteration_test_path"]
    test_path.parent.mkdir(parents=True)
    test_path.write_text("def test_red():\n    assert False\n", encoding="utf-8")
    junit = receipt.parent / "red-i001.xml"
    junit.write_text('<testsuite tests="1" failures="1" errors="0"><testcase name="t">'
                     '<failure/></testcase></testsuite>', encoding="utf-8")
    rc, red = run(["record-correction-red", "--defect", defect, "--test", test_path,
                   "--junit", junit, "--exit-code", "1"], capsys)
    assert rc == 0, red
    rc, corr = run(["correction-status", "--pipeline",
                    repo / "contracts/pipeline/lord-z-components.json",
                    "--require-phase", "READY_TO_RUN", "--json"], capsys)
    assert corr["phase"] == "NONE"
    rc, corr = run(["correction-status", "--pipeline",
                    repo / "contracts/pipeline/lord-z-components.json", "--json"], capsys)
    assert corr["phase"] == "IMPLEMENTATION_REQUIRED"


def test_withdraw_records_the_leads_measured_rejection_and_refuses_an_asked_candidate(
        repo, capsys):
    """The Lead looked at the boards of a produced candidate and it still
    shows the defect its packet exists to remove. `withdraw` records
    that beside the receipt (reason, measurements, boards) so the packet
    can run again; once `inspect` has asked Gary about a candidate,
    withdrawing it is refused."""
    plan, receipt, staging = _run_iteration(repo, capsys)
    measured = receipt.parent / "withdraw-measured.json"
    measured.write_text(json.dumps({"ring_second_difference_mm": 57.7}), encoding="utf-8")
    board = staging / "review" / "front-clay.png"        # a member the producer wrote
    assert board.is_file()
    rc, doc = run(["withdraw", "--iteration-receipt", receipt,
                   "--reason", "the rings zig-zag 57 mm; the correction did not do what it says",
                   "--measured", measured, "--board", board], capsys)
    assert rc == 0, doc
    assert doc["result"] == "WITHDRAWN"
    withdrawal = Path(doc["withdrawal_path"])
    wdoc = json.loads(withdrawal.read_text("utf-8"))
    assert wdoc["schema"] == "af-component-candidate-withdrawn/1"
    assert wdoc["measured"] == {"ring_second_difference_mm": 57.7}
    assert wdoc["boards"][0]["path"].endswith("front-clay.png")
    assert receipt.is_file() and staging.is_dir()

    plan2, receipt2, staging2 = _run_iteration(repo, capsys, run_id="r1")
    _inspect(repo, capsys, plan2, receipt2, staging2)
    rc, doc = run(["withdraw", "--iteration-receipt", receipt2,
                   "--reason", "too late", "--measured", measured, "--board", board], capsys)
    assert rc == 1 and doc["result"] == "REFUSED" and "asked" in doc["why"]


def test_verify_source_pin_refuses_a_missing_or_unbound_pin(repo, capsys):
    rc, doc = run(["verify-source-pin", "--pin", repo / "nope.json"], capsys)
    assert rc == 1
    rc, doc = run(["verify-source-pin", "--pin",
                   repo / "contracts/components/lord-z/source-import.json"], capsys)
    assert rc == 1 and doc["result"] == "REFUSED"


def test_this_agent_session_itself_is_refused_by_the_ceremony(repo, capsys, monkeypatch):
    """The environment this test runs in is an agent session; with the
    real environment the verb prints the two lines and records nothing."""
    plan, receipt, staging = _run_iteration(repo, capsys)
    doc = _inspect(repo, capsys, plan, receipt, staging)
    monkeypatch.setattr(CLI, "_env", lambda: {"CLAUDECODE": "1"})
    monkeypatch.setattr(CLI.sys, "stdin", Tty("APPROVE_VISUAL x" + chr(10)))
    monkeypatch.setattr(CLI, "_stdout_tty", lambda: True)
    rc = CLI.main(["record-visual-decision", "--request", str(repo / doc["request_path"]),
                   "--interactive", "--result",
                   str(receipt.parent / "review" / "visual-decision-result.json")])
    out = capsys.readouterr().out.strip().splitlines()
    assert rc == 1 and len(out) == 2
    assert not list((repo / doc["request_path"]).parent.glob("response-*.json"))
