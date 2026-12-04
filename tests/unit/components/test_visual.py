"""The local-console ceremony, the sixth resolver clause, the freeze
that depends on it, and the status readers.

The wrapper refuses a caller-created event id, a plain JSON verdict, a
chat transcript, a default, piped input, an agent parent, a missing or
changed receipt and a mismatched request. It does NOT claim to defeat a
malicious same-user process that bypasses the wrapper.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pytest

from factory import visualapproval as VA
from factory.chronicle import verdict as V
from factory.chronicle.writer import Chronicle
from factory.components import review, runner, store, visual
from factory.components.review import ReviewError
from factory.components.visual import (
    VisualError,
    console_refusals,
    freeze,
    record_correction_red,
    record_visual_decision,
    review_status,
)

from lordz_synthetic import (ORDINARY, FakeGit, TrackedGit, Tty, UntrackedGit,
                             fake_producer, write_contract_tree)

NL = '\\n'
GATE = "GATE-LZ-COMPONENT-TORSO-BACK-PELVIS-VISUAL"


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def repo(tmp_path):
    write_contract_tree(tmp_path)
    (tmp_path / "contracts/components/lord-z/source-import.json").write_text(
        json.dumps({"schema": "af-lord-z-source-import-pin/1", "package_path": "x",
                    "package_digest": "1" * 64, "sources": []}), encoding="utf-8")
    (tmp_path / "contracts/pipeline").mkdir(parents=True)
    src = Path(__file__).resolve().parents[3] / "contracts/pipeline/lord-z-components.json"
    (tmp_path / "contracts/pipeline/lord-z-components.json").write_bytes(src.read_bytes())
    return tmp_path


def opened(repo, run_id="r0", tag=b""):
    plan = repo / "contracts/components/lord-z/plans/torso-back-pelvis.json"

    def producer(job):
        result = fake_producer(job)
        if tag:
            (Path(job["staging"]) / "candidate.blend").write_bytes(b"BLEND:" + tag)
        return result
    receipt = runner.run_iteration(
        plan, "i000", repo / "contracts/components/lord-z/source-import.json",
        staging=repo / "builds/_components/lord-z/lord-z-full-rebuild-v1/.incoming" / run_id,
        receipt_out=repo / "builds/_avatar/lord-z/runs" / run_id / "torso-back-pelvis/iteration-receipt.json",
        repo_root=repo, producer=producer, git=FakeGit())
    run_dir = receipt.path.parent
    from tests.unit.qa.test_approval_readiness import evidence
    evidence(repo, "lord-z", "torso-back-pelvis", subject=Path(receipt.staging_root) / "candidate.blend")
    out = review.inspect(plan, receipt.path, receipt.staging_root, run_dir / "review",
                         run_dir / "review" / "inspect-result.json", repo_root=repo)
    return plan, receipt, out


def decide(repo, out, word="APPROVE_VISUAL", challenge="abc123", git=None,
           stdin=None, env=None, ancestry=None, typed=None):
    result = out.result_path.parent / "visual-decision-result.json"
    stdin = stdin if stdin is not None else Tty(typed or f"{word} {challenge}\n")
    return record_visual_decision(
        out.request_path, interactive=True, result=result, repo_root=repo,
        stdin=stdin, stdout=Tty(), env=env if env is not None else {},
        ancestry=ancestry if ancestry is not None else ORDINARY,
        git=git or TrackedGit(repo), challenge=challenge)


def test_actual_console_rejection_blocks_a_new_request_even_without_component_on_verdict(repo):
    from factory.qa import approval_readiness as AR
    _, receipt, out = opened(repo)
    decide(repo, out, word="REJECT_VISUAL")
    row = Chronicle(repo, "lord-z").by_type("decided")[-1]
    assert "component_id" not in row
    state = AR.status(repo, "lord-z", receipt.candidate_sha256, "torso-back-pelvis")
    assert state["state"] == "REWORK_REQUIRED"


def test_stale_internal_review_hides_approval_prompt_but_records_garys_feedback(repo):
    _, receipt, out = opened(repo)
    image = repo / "evidence/lord-z/torso-back-pelvis/front.png"
    image.write_bytes(b"changed after internal review")
    st = visual.review_status(repo / "contracts/pipeline/lord-z-components.json", repo_root=repo)
    assert st["phase"] == "INTERNAL_REVIEW_REQUIRED"
    assert st["interactive_command"] is None
    decide(repo, out, word="REJECT_VISUAL")
    assert Chronicle(repo, "lord-z").by_type("decided")[-1]["decision"]["verdict"] == "REJECT_VISUAL"


# --- console refusals ------------------------------------------------------------

def test_piped_input_an_agent_env_and_an_agent_ancestor_all_refuse():
    assert console_refusals(stdin=io.StringIO(), stdout=Tty(), env={},
                            ancestry=ORDINARY)
    assert console_refusals(stdin=Tty(), stdout=Tty(), env={"CLAUDECODE": "1"},
                            ancestry=ORDINARY)
    agent = ORDINARY[:1] + [{"pid": 9, "name": "node.exe"}] + ORDINARY[1:]
    assert any("ancestor" in r for r in console_refusals(
        stdin=Tty(), stdout=Tty(), env={}, ancestry=agent))
    assert console_refusals(stdin=Tty(), stdout=Tty(), env={}, ancestry=ORDINARY) == []


def test_the_ceremony_refuses_without_interactive_or_piped_stdin(repo):
    plan, receipt, out = opened(repo)
    with pytest.raises(VisualError, match="interactive"):
        record_visual_decision(out.request_path, interactive=False,
                               result=out.result_path.parent / "d.json",
                               repo_root=repo)
    with pytest.raises(VisualError, match="console"):
        decide(repo, out, stdin=io.StringIO("APPROVE_VISUAL abc123\n"))
    with pytest.raises(VisualError, match="console"):
        decide(repo, out, env={"CLAUDECODE": "1"})


def test_the_ceremony_refuses_an_untracked_request_or_missing_event(repo):
    plan, receipt, out = opened(repo)
    with pytest.raises(VisualError, match="tracked at HEAD"):
        decide(repo, out, git=UntrackedGit(repo))

    class NoEvent(TrackedGit):
        def head_blob_contains(self, rel, needle):
            return False
    with pytest.raises(VisualError, match="event"):
        decide(repo, out, git=NoEvent(repo))


def test_a_wrong_challenge_a_bare_word_or_a_default_records_nothing(repo):
    plan, receipt, out = opened(repo)
    for typed in ("APPROVE_VISUAL wrong\n", "APPROVE_VISUAL\n", "\n", "yes abc123\n"):
        with pytest.raises(VisualError):
            decide(repo, out, typed=typed)
    assert not list(out.request_path.parent.glob("response-*.json"))
    assert [e["event_type"] for e in Chronicle(repo, "lord-z").read()] == [
        "visual_review_requested"]


def test_a_copy_under_builds_is_not_the_tracked_request(repo, tmp_path):
    plan, receipt, out = opened(repo)
    copy = repo / "builds" / "copy" / "request.json"
    copy.parent.mkdir(parents=True)
    copy.write_bytes(out.request_path.read_bytes())
    with pytest.raises(VisualError, match="visual-evidence"):
        record_visual_decision(copy, interactive=True,
                               result=out.result_path.parent / "d.json",
                               repo_root=repo, stdin=Tty("APPROVE_VISUAL x\n"),
                               stdout=Tty(), env={}, ancestry=ORDINARY,
                               git=TrackedGit(repo), challenge="x")


# --- the happy path and the sixth clause ------------------------------------------

def test_an_approval_typed_at_the_console_resolves_to_verified_approval(repo):
    plan, receipt, out = opened(repo)
    result = decide(repo, out)
    assert result["status"] == "COMPLETE"
    assert result["response"] == "APPROVE_VISUAL"
    assert result["resolution"] == "VERIFIED_APPROVAL"
    response_path = repo / result["response_receipt_path"]
    response = json.loads(response_path.read_text("utf-8"))
    assert response["decision_by"] == "Gary Barrios"
    assert response["challenge_sha256"] == hashlib.sha256(b"abc123").hexdigest()
    assert response["candidate_sha256"] == receipt.candidate_sha256
    assert "not cryptographic proof" in response["trust_limits"]
    assert result["response_receipt_sha256"] == sha(response_path)
    events = Chronicle(repo, "lord-z").read()
    decided = [e for e in events if e["event_type"] == "decided"][0]
    assert decided["actor_type"] == "gary" and decided["status"] == "VERIFIED"
    assert decided["decision"]["verdict"] == "APPROVE_VISUAL"
    assert decided["evidence_source"] == V.RUNTIME_LOG
    assert decided["response_receipt_path"] == result["response_receipt_path"]
    assert result["decision_event_id"] == decided["event_id"]
    for key in ("chronicle_path", "request_path", "request_receipt_path",
                "response_receipt_path"):
        assert (repo / result[key]).is_file()
    assert result["chronicle_sha256"] == sha(repo / result["chronicle_path"])


def test_a_rejection_resolves_to_rejected_and_is_not_an_approval(repo):
    plan, receipt, out = opened(repo)
    result = decide(repo, out, word="REJECT_VISUAL")
    assert result["resolution"] == "REJECTED"
    assert VA.resolve_visual_approval(repo, "lord-z", GATE, receipt.candidate_id,
                                      receipt.candidate_sha256)["resolution"] == "REJECTED"


def test_a_second_answer_to_the_same_request_refuses(repo):
    plan, receipt, out = opened(repo)
    decide(repo, out, word="CHANGE_AGAIN")
    with pytest.raises(VisualError, match="already carries a response"):
        decide(repo, out, word="APPROVE_VISUAL")


@pytest.mark.parametrize("tamper", ["response", "receipt", "request", "board"])
def test_the_sixth_clause_refuses_a_changed_or_missing_receipt(repo, tamper):
    plan, receipt, out = opened(repo)
    result = decide(repo, out)
    assert result["resolution"] == "VERIFIED_APPROVAL"
    if tamper == "response":
        p = repo / result["response_receipt_path"]
        doc = json.loads(p.read_text("utf-8"))
        doc["response"] = "APPROVE_VISUAL"
        doc["feedback_text"] = "edited after the fact"
        p.write_text(json.dumps(doc), encoding="utf-8")
    elif tamper == "receipt":
        (repo / result["request_receipt_path"]).unlink()
    elif tamper == "request":
        p = repo / result["request_path"]
        doc = json.loads(p.read_text("utf-8"))
        doc["what_changed"] = "swapped"
        p.write_text(json.dumps(doc), encoding="utf-8")
    else:
        (out.review_package_path / "review" / "front-clay.png").write_bytes(b"X")
    answer = VA.resolve_visual_approval(repo, "lord-z", GATE, receipt.candidate_id,
                                        receipt.candidate_sha256)
    assert answer["resolution"] == "PENDING"
    assert answer["failed_clause"] == VA.CLAUSE_LZ_RECEIPTS


def test_a_plain_json_verdict_without_the_ceremony_cannot_approve_a_lz_gate(repo):
    """A `decided` row built directly -- the old route -- carries no
    receipt files, so clause 6 refuses it for GATE-LZ-*."""
    plan, receipt, out = opened(repo)
    chronicle = Chronicle(repo, "lord-z")
    V.record(chronicle, candidate_id=receipt.candidate_id,
             candidate_sha256=receipt.candidate_sha256,
             human_test_request_id=out.request_id,
             request_receipt_sha256=out.receipt_sha256, verdict=V.APPROVE_VISUAL,
             decision_by="Gary Barrios", decision_utc="2026-09-11T00:00:00Z",
             user_quote=V.APPROVE_VISUAL, evidence_path="chronicle/lord-z/evidence/plain.json",
             gate=GATE, evidence_source=V.ARTIFACT_VERIFIED)
    answer = VA.resolve_visual_approval(repo, "lord-z", GATE, receipt.candidate_id,
                                        receipt.candidate_sha256)
    assert answer["resolution"] == "PENDING"
    assert answer["failed_clause"] == VA.CLAUSE_LZ_RECEIPTS


def test_historical_gates_keep_their_five_clause_semantics(repo):
    chronicle = Chronicle(repo, "lord-z")
    V.record(chronicle, candidate_id="cand-h", candidate_sha256="d" * 64,
             human_test_request_id="req-h", request_receipt_sha256="e" * 64,
             verdict=V.APPROVE_VISUAL, decision_by="Gary Barrios",
             decision_utc="2026-09-11T00:00:00Z", gate="GATE-LB-VR1-VISUAL",
             user_quote=V.APPROVE_VISUAL, evidence_path="chronicle/lord-z/evidence/historical.json",
             evidence_source=V.ARTIFACT_VERIFIED)
    answer = VA.resolve_visual_approval(repo, "lord-z", "GATE-LB-VR1-VISUAL",
                                        "cand-h", "d" * 64)
    assert answer["resolution"] == "VERIFIED_APPROVAL"


# --- the freeze -------------------------------------------------------------------------

def test_freeze_publishes_and_pins_only_on_verified_approval(repo):
    plan, receipt, out = opened(repo)
    freeze_result = out.result_path.parent / "freeze-result.json"
    with pytest.raises(VisualError, match="VERIFIED_APPROVAL"):
        freeze(plan, receipt.path, out.request_path, receipt.staging_root,
               freeze_result, repo_root=repo)
    decide(repo, out)
    doc = freeze(plan, receipt.path, out.request_path, receipt.staging_root,
                 freeze_result, repo_root=repo)
    assert doc["candidate_sha256"] == receipt.candidate_sha256
    assert not Path(receipt.staging_root).exists()
    frozen = store.resolve_component(repo / doc["pin_path"], repo_root=repo)
    assert frozen.candidate_sha256 == receipt.candidate_sha256
    assert frozen.visual_decision_event_id == json.loads(
        (out.result_path.parent / "visual-decision-result.json").read_text("utf-8")
    )["decision_event_id"]
    selector = json.loads(out.selector_path.read_text("utf-8"))
    assert selector["frozen"] is True
    assert review_status(repo / "contracts/pipeline/lord-z-components.json",
                         repo_root=repo)["phase"] == "NONE"


def test_freeze_refuses_a_redirected_candidate_location(repo):
    plan, receipt, out = opened(repo)
    decide(repo, out)
    elsewhere = repo / "elsewhere"
    elsewhere.mkdir()
    with pytest.raises(VisualError, match="candidate-location"):
        freeze(plan, receipt.path, out.request_path, elsewhere,
               out.result_path.parent / "freeze-result.json", repo_root=repo)


def test_a_reported_chat_answer_cannot_freeze(repo):
    plan, receipt, out = opened(repo)
    V.record(Chronicle(repo, "lord-z"), candidate_id=receipt.candidate_id,
             candidate_sha256=receipt.candidate_sha256,
             human_test_request_id=out.request_id,
             request_receipt_sha256=out.receipt_sha256, verdict=V.APPROVE_VISUAL,
             decision_by="Gary Barrios", decision_utc="2026-09-11T00:00:00Z",
             user_quote=V.APPROVE_VISUAL, evidence_path="chronicle/lord-z/evidence/chat.json",
             gate=GATE, evidence_source=V.SESSION_TRANSCRIPT)
    with pytest.raises(VisualError, match="VERIFIED_APPROVAL"):
        freeze(plan, receipt.path, out.request_path, receipt.staging_root,
               out.result_path.parent / "freeze-result.json", repo_root=repo)


# --- status ----------------------------------------------------------------------------------

def test_review_status_reports_the_one_open_review_and_its_phases(repo):
    pipeline = repo / "contracts/pipeline/lord-z-components.json"
    assert review_status(pipeline, repo_root=repo)["phase"] == "NONE"
    plan, receipt, out = opened(repo)
    status = review_status(pipeline, repo_root=repo)
    assert status["phase"] == "AWAITING_VISUAL_DECISION"
    assert status["component_id"] == "torso-back-pelvis"
    assert status["request_path"].endswith("/request.json")
    assert "record-visual-decision" in status["interactive_command"]
    assert "--interactive" in status["interactive_command"]
    assert str(out.request_path.resolve()) in status["interactive_command"]
    assert status["task_id"] == "r15-torso-back-pelvis"
    decide(repo, out)
    status = review_status(pipeline, repo_root=repo)
    assert status["phase"] == "DECIDED" and status["resolution"] == "VERIFIED_APPROVAL"
    assert review_status(pipeline, repo_root=repo, require_resolution="REJECTED")[
        "phase"] == "NONE"


def test_review_status_refuses_a_changed_selector_input(repo):
    pipeline = repo / "contracts/pipeline/lord-z-components.json"
    plan, receipt, out = opened(repo)
    (Path(receipt.staging_root) / "candidate.blend").write_bytes(b"X")
    with pytest.raises(Exception):
        review_status(pipeline, repo_root=repo)


# --- corrections -------------------------------------------------------------------------

def _open_packet(repo, slug="lumbar"):
    plan, receipt, out = opened(repo)
    decide(repo, out, word="CHANGE_AGAIN")
    decision = json.loads((out.result_path.parent / "visual-decision-result.json")
                          .read_text("utf-8"))
    spec_path = out.result_path.parent.parent / f"correction-spec-{slug}.json"
    spec_path.write_text(json.dumps({
        "schema": runner.CORRECTION_SPEC_SCHEMA, "component_id": "torso-back-pelvis",
        "defect_slug": slug, "visible_defect": "flat lower back",
        "intended_visible_change": "restore the curve",
        "mutable_mask": {"vertex_ids": [1], "material_slots": [], "interface_ids": []}}),
        encoding="utf-8")
    rejected = runner.RejectedVisual(
        request_id=out.request_id, gate=GATE, candidate_id=receipt.candidate_id,
        candidate_sha256=receipt.candidate_sha256, verdict="CHANGE_AGAIN",
        request_path=decision["request_path"], request_sha256=decision["request_sha256"],
        response_path=decision["response_receipt_path"],
        response_sha256=decision["response_receipt_sha256"])
    return receipt, rejected, spec_path


def test_a_packet_premised_wrongly_is_withdrawn_on_record_before_any_red(repo):
    """i004: the packet was recorded against a construction Gary then
    ruled out (a rebuilt torso; the chest is exposed source skin). A
    packet with no RED, no module and no run is withdrawn with the
    reason, kept as history, and the component takes a new packet from
    the same rejection; a packet with a sealed RED is not withdrawable
    this way."""
    receipt, rejected, spec_path = _open_packet(repo, "rebuild-torso")
    packet = runner.record_defect(rejected, receipt, runner.load_correction_spec(spec_path),
                                  repo_root=repo, out=spec_path.with_name("defect-i001.json"))
    visual.open_correction_selector(packet, repo_root=repo)
    pipeline = repo / "contracts/pipeline/lord-z-components.json"
    with pytest.raises(VisualError, match="reason"):
        visual.withdraw_defect(packet.path, repo_root=repo, reason="  ")
    record = visual.withdraw_defect(
        packet.path, repo_root=repo,
        reason="Gary: the chest and abdomen are exposed source skin; do not rebuild the torso")
    doc = json.loads(record.read_text("utf-8"))
    assert doc["schema"] == "af-component-defect-withdrawn/1"
    assert doc["defect_id"] == packet.defect_id and doc["actor_type"] == "lead"
    assert packet.path.is_file()                                       # history, not deletion
    sel = json.loads((repo / "runtime/lord-z/corrections/torso-back-pelvis.json").read_text("utf-8"))
    assert sel["closed"] and "withdrawn" in sel["closed_why"]
    assert visual.correction_status(pipeline, repo_root=repo)["phase"] == "NONE"
    with pytest.raises(VisualError, match="already"):
        visual.withdraw_defect(packet.path, repo_root=repo, reason="twice")
    # the same rejection takes a new packet with a new slug
    spec2 = spec_path.with_name("correction-spec-bind-source.json")
    spec2.write_text(json.dumps({
        "schema": runner.CORRECTION_SPEC_SCHEMA, "component_id": "torso-back-pelvis",
        "defect_slug": "bind-source", "visible_defect": "a procedural shell",
        "intended_visible_change": "the source skin, bound",
        "mutable_mask": {"vertex_ids": [1], "material_slots": [], "interface_ids": []}}),
        encoding="utf-8")
    packet2 = runner.record_defect(rejected, receipt, runner.load_correction_spec(spec2),
                                   repo_root=repo, out=spec_path.with_name("defect-i001-2.json"))
    visual.open_correction_selector(packet2, repo_root=repo)
    assert visual.correction_status(pipeline, repo_root=repo)["phase"] == "TEST_REQUIRED"
    # a packet whose RED is sealed stays: it is corrected or superseded by a run, not withdrawn
    test_path = repo / packet2.iteration_test_path
    test_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.write_text("def test_red():" + NL + "    assert False" + NL, encoding="utf-8")
    junit = spec_path.with_name("red.xml")
    junit.write_text('<testsuites><testsuite name="p" tests="1" failures="1" errors="0">'
                     '<testcase name="test_red"><failure/></testcase></testsuite></testsuites>',
                     encoding="utf-8")
    record_correction_red(packet2.path, test_path, junit, 1, repo_root=repo)
    with pytest.raises(VisualError, match="RED"):
        visual.withdraw_defect(packet2.path, repo_root=repo, reason="no")


def test_the_correction_route_is_file_backed_and_phased(repo):
    plan, receipt, out = opened(repo)
    decide(repo, out, word="REJECT_VISUAL")
    decision = json.loads((out.result_path.parent / "visual-decision-result.json")
                          .read_text("utf-8"))
    spec_path = out.result_path.parent.parent / "correction-spec-i001.json"
    spec_path.write_text(json.dumps({
        "schema": runner.CORRECTION_SPEC_SCHEMA, "component_id": "torso-back-pelvis",
        "defect_slug": "lumbar", "visible_defect": "flat lower back",
        "intended_visible_change": "restore the curve",
        "mutable_mask": {"vertex_ids": [1], "material_slots": [], "interface_ids": []}}),
        encoding="utf-8")
    rejected = runner.RejectedVisual(
        request_id=out.request_id, gate=GATE, candidate_id=receipt.candidate_id,
        candidate_sha256=receipt.candidate_sha256, verdict="REJECT_VISUAL",
        request_path=decision["request_path"], request_sha256=decision["request_sha256"],
        response_path=decision["response_receipt_path"],
        response_sha256=decision["response_receipt_sha256"])
    packet = runner.record_defect(rejected, receipt, runner.load_correction_spec(spec_path),
                                  repo_root=repo, out=spec_path.with_name("defect-i001.json"))
    visual.open_correction_selector(packet, repo_root=repo)
    pipeline = repo / "contracts/pipeline/lord-z-components.json"
    assert visual.correction_status(pipeline, repo_root=repo)["phase"] == "TEST_REQUIRED"
    test_path = repo / packet.iteration_test_path
    test_path.parent.mkdir(parents=True)
    test_path.write_text("def test_red():\n    assert False\n", encoding="utf-8")
    junit = spec_path.with_name("red.xml")
    junit.write_text('<testsuites><testsuite name="p" tests="1" failures="1" errors="0">'
                     '<testcase name="test_red"><failure/></testcase></testsuite></testsuites>',
                     encoding="utf-8")
    with pytest.raises(VisualError, match="exit"):
        record_correction_red(packet.path, test_path, junit, 0, repo_root=repo)
    record_correction_red(packet.path, test_path, junit, 1, repo_root=repo)
    status = visual.correction_status(pipeline, repo_root=repo)
    assert status["phase"] == "IMPLEMENTATION_REQUIRED" and status["red_proven"]
    module = repo / packet.iteration_module_path
    module.parent.mkdir(parents=True)
    module.write_text(f'MUTABLE_MASK_SHA256 = "{packet.mutable_mask_sha256}"\n',
                      encoding="utf-8")
    assert visual.correction_status(pipeline, repo_root=repo,
                                    require_phase="READY_TO_RUN")["phase"] == "READY_TO_RUN"
    test_path.write_text("def test_red():\n    assert True\n", encoding="utf-8")
    with pytest.raises(VisualError, match="changed after RED"):
        visual.correction_status(pipeline, repo_root=repo)


def test_a_test_refined_after_red_is_re_sealed_red_with_the_module_absent_and_the_history_kept(repo):
    """i003: the focused test's instruments were refined while the
    module was written (a radius measured about the wrong centre, a
    synthetic vest edge under the pectorals). The rule stands -- the
    test that failed is the test that passes -- so RED is proven again
    for the refined text with the module ABSENT; the earlier seal is
    kept as history, never overwritten in silence."""
    plan, receipt, out = opened(repo)
    decide(repo, out, word="REJECT_VISUAL")
    decision = json.loads((out.result_path.parent / "visual-decision-result.json")
                          .read_text("utf-8"))
    spec_path = out.result_path.parent.parent / "correction-spec-i001.json"
    spec_path.write_text(json.dumps({
        "schema": runner.CORRECTION_SPEC_SCHEMA, "component_id": "torso-back-pelvis",
        "defect_slug": "lumbar", "visible_defect": "flat lower back",
        "intended_visible_change": "restore the curve",
        "mutable_mask": {"vertex_ids": [1], "material_slots": [], "interface_ids": []}}),
        encoding="utf-8")
    rejected = runner.RejectedVisual(
        request_id=out.request_id, gate=GATE, candidate_id=receipt.candidate_id,
        candidate_sha256=receipt.candidate_sha256, verdict="REJECT_VISUAL",
        request_path=decision["request_path"], request_sha256=decision["request_sha256"],
        response_path=decision["response_receipt_path"],
        response_sha256=decision["response_receipt_sha256"])
    packet = runner.record_defect(rejected, receipt, runner.load_correction_spec(spec_path),
                                  repo_root=repo, out=spec_path.with_name("defect-i001.json"))
    visual.open_correction_selector(packet, repo_root=repo)
    pipeline = repo / "contracts/pipeline/lord-z-components.json"
    test_path = repo / packet.iteration_test_path
    test_path.parent.mkdir(parents=True)
    red_text = "def test_red():" + NL + "    assert False" + NL
    refined_text = "def test_red():" + NL + "    assert 1 == 2" + NL
    test_path.write_text(red_text, encoding="utf-8")
    junit = spec_path.with_name("red.xml")
    junit.write_text('<testsuites><testsuite name="p" tests="1" failures="1" errors="0">'
                     '<testcase name="test_red"><failure/></testcase></testsuite></testsuites>',
                     encoding="utf-8")
    first = record_correction_red(packet.path, test_path, junit, 1, repo_root=repo)
    first_sha = first["red_receipt"]["test_sha256"]
    module = repo / packet.iteration_module_path
    module.parent.mkdir(parents=True)
    module.write_text('MUTABLE_MASK_SHA256 = "' + packet.mutable_mask_sha256 + '"' + NL,
                      encoding="utf-8")
    test_path.write_text(refined_text, encoding="utf-8")                          # refined
    with pytest.raises(VisualError, match="changed after RED"):
        visual.correction_status(pipeline, repo_root=repo)
    with pytest.raises(VisualError, match="module exists"):                       # never with the module present
        record_correction_red(packet.path, test_path, junit, 1, repo_root=repo)
    aside = module.with_suffix(".py.aside")
    module.rename(aside)
    junit2 = spec_path.with_name("red-2.xml")
    junit2.write_text('<testsuites><testsuite name="p" tests="1" failures="1" errors="0">'
                      '<testcase name="test_red"><failure/></testcase></testsuite></testsuites>',
                      encoding="utf-8")
    test_path.write_text(red_text, encoding="utf-8")
    with pytest.raises(VisualError, match="same"):                                # the same text again is refused
        record_correction_red(packet.path, test_path, junit2, 1, repo_root=repo)
    test_path.write_text(refined_text, encoding="utf-8")
    sel = record_correction_red(packet.path, test_path, junit2, 1, repo_root=repo)
    assert sel["red_receipt"]["test_sha256"] != first_sha
    assert [r["test_sha256"] for r in sel["superseded_red_receipts"]] == [first_sha]
    aside.rename(module)
    assert visual.correction_status(pipeline, repo_root=repo,
                                    require_phase="READY_TO_RUN")["phase"] == "READY_TO_RUN"


# --- a corrected candidate supersedes its rejected review, on the record -------------

def _correct_after_rejection(repo, out, receipt, word="CHANGE_AGAIN"):
    """Reject i000 at the console, record the defect, open the correction,
    produce i001 against the rejected parent. Returns (i001 receipt, packet)."""
    decide(repo, out, word=word)
    decision = json.loads((out.result_path.parent / "visual-decision-result.json")
                          .read_text("utf-8"))
    spec_path = out.result_path.parent.parent / "correction-spec-i001.json"
    spec_path.write_text(json.dumps({
        "schema": runner.CORRECTION_SPEC_SCHEMA, "component_id": "torso-back-pelvis",
        "defect_slug": "lumbar", "visible_defect": "flat lower back",
        "intended_visible_change": "restore the curve",
        "mutable_mask": {"vertex_ids": [1], "material_slots": [], "interface_ids": []}}),
        encoding="utf-8")
    rejected = runner.RejectedVisual(
        request_id=out.request_id, gate=GATE, candidate_id=receipt.candidate_id,
        candidate_sha256=receipt.candidate_sha256, verdict=word,
        request_path=decision["request_path"], request_sha256=decision["request_sha256"],
        response_path=decision["response_receipt_path"],
        response_sha256=decision["response_receipt_sha256"])
    packet = runner.record_defect(rejected, receipt, runner.load_correction_spec(spec_path),
                                  repo_root=repo, out=spec_path.with_name("defect-i001.json"))
    visual.open_correction_selector(packet, repo_root=repo)
    test_path = repo / packet.iteration_test_path
    test_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.write_text("def test_red():\n    assert False\n", encoding="utf-8")
    junit = spec_path.with_name("red.xml")
    junit.write_text('<testsuites><testsuite name="p" tests="1" failures="1" errors="0">'
                     '<testcase name="test_red"><failure/></testcase></testsuite></testsuites>',
                     encoding="utf-8")
    record_correction_red(packet.path, test_path, junit, 1, repo_root=repo)
    module = repo / packet.iteration_module_path
    module.parent.mkdir(parents=True, exist_ok=True)
    module.write_text(f'MUTABLE_MASK_SHA256 = "{packet.mutable_mask_sha256}"\n',
                      encoding="utf-8")
    plan = repo / "contracts/components/lord-z/plans/torso-back-pelvis.json"
    git = FakeGit(tracked={packet.iteration_module_path, packet.iteration_test_path})
    corrected = runner.run_iteration(
        plan, "i001", repo / "contracts/components/lord-z/source-import.json",
        staging=repo / "builds/_components/lord-z/lord-z-full-rebuild-v1/.incoming/r1",
        receipt_out=repo / "builds/_avatar/lord-z/runs/r1/torso-back-pelvis/iteration-receipt.json",
        repo_root=repo, parent_receipt=receipt.path, defect=packet.path,
        producer=fake_producer, git=git)
    return corrected, packet


def test_inspecting_the_correction_supersedes_the_rejected_review_on_the_record(repo):
    plan, receipt, out = opened(repo)
    corrected, packet = _correct_after_rejection(repo, out, receipt)
    pipeline = repo / "contracts/pipeline/lord-z-components.json"
    assert visual.correction_status(pipeline, repo_root=repo)["phase"] == "READY_TO_RUN"
    run_dir = corrected.path.parent
    from tests.unit.qa.test_approval_readiness import evidence
    evidence(repo, "lord-z", "torso-back-pelvis", subject=Path(corrected.staging_root) / "candidate.blend")
    out2 = review.inspect(plan, corrected.path, corrected.staging_root, run_dir / "review",
                          run_dir / "review" / "inspect-result.json", repo_root=repo)
    selector = json.loads(out2.selector_path.read_text("utf-8"))
    assert selector["request_id"] == out2.request_id
    assert selector["supersedes"]["request_id"] == out.request_id
    assert selector["supersedes"]["response"] == "CHANGE_AGAIN"
    assert selector["supersedes"]["defect_id"] == packet.defect_id
    # the superseded selector is archived beside it, never deleted
    archived = out2.selector_path.with_name(
        f"torso-back-pelvis.{out.request_id}.superseded.json")
    assert archived.is_file()
    assert json.loads(archived.read_text("utf-8"))["superseded_by"] == out2.request_id
    # the one open review is now the corrected candidate, and the
    # correction is closed by the review it reached
    status = visual.review_status(pipeline, repo_root=repo)
    assert status["request_id"] == out2.request_id
    assert status["phase"] == "AWAITING_VISUAL_DECISION"
    assert visual.correction_status(pipeline, repo_root=repo)["phase"] == "NONE"


def test_a_candidate_that_does_not_correct_the_open_review_cannot_replace_it(repo):
    plan, receipt, out = opened(repo)
    # an unrelated iteration zero, while the review is still open (undecided)
    plan2, receipt2, _ = plan, None, None
    receipt2 = runner.run_iteration(
        plan, "i000", repo / "contracts/components/lord-z/source-import.json",
        staging=repo / "builds/_components/lord-z/lord-z-full-rebuild-v1/.incoming/rx",
        receipt_out=repo / "builds/_avatar/lord-z/runs/rx/torso-back-pelvis/iteration-receipt.json",
        repo_root=repo, producer=lambda job: (fake_producer(job), (Path(job["staging"]) / "candidate.blend").write_bytes(b"other"))[0],
        git=FakeGit())
    run_dir = receipt2.path.parent
    from tests.unit.qa.test_approval_readiness import evidence
    evidence(repo, "lord-z", "torso-back-pelvis", subject=Path(receipt2.staging_root) / "candidate.blend")
    with pytest.raises(ReviewError, match="already selects"):
        review.inspect(plan, receipt2.path, receipt2.staging_root, run_dir / "review",
                       run_dir / "review" / "inspect-result.json", repo_root=repo)
