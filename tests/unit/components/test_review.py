"""`inspect`: the review package, the tracked request pair, the event,
the selector, and a journal that survives a crash at every boundary."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from factory.chronicle.writer import Chronicle
from factory.components import review, runner
from factory.components.review import ReviewError, inspect, verify_request_pair

from lordz_synthetic import (FakeGit, fake_boundary, fake_producer, fake_technical_rows,
                             write_contract_tree)


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def repo(tmp_path):
    write_contract_tree(tmp_path)
    pin = tmp_path / "contracts/components/lord-z/source-import.json"
    pin.write_text(json.dumps({"schema": "af-lord-z-source-import-pin/1",
                               "package_path": "x", "package_digest": "1" * 64,
                               "sources": []}), encoding="utf-8")
    return tmp_path


def produce(repo, run_id="r0", tag=b""):
    plan = repo / "contracts/components/lord-z/plans/torso-back-pelvis.json"
    staging = repo / "builds/_components/lord-z/lord-z-full-rebuild-v1/.incoming" / run_id
    receipt = repo / "builds/_avatar/lord-z/runs" / run_id / "torso-back-pelvis/iteration-receipt.json"

    def producer(job):
        result = fake_producer(job)
        if tag:
            (Path(job["staging"]) / "candidate.blend").write_bytes(b"BLEND:" + tag)
        return result
    receipt = runner.run_iteration(
        plan, "i000", repo / "contracts/components/lord-z/source-import.json",
        staging=staging, receipt_out=receipt, repo_root=repo,
        producer=producer, git=FakeGit())
    from tests.unit.qa.test_approval_readiness import evidence
    evidence(repo, "lord-z", "torso-back-pelvis", subject=Path(receipt.staging_root) / "candidate.blend")
    return plan, receipt


def do_inspect(repo, plan, receipt, **kw):
    run_dir = receipt.path.parent
    return inspect(plan, receipt.path, receipt.staging_root, run_dir / "review",
                   run_dir / "review" / "inspect-result.json", repo_root=repo, **kw)


def test_inspect_publishes_package_request_receipt_event_and_selector(repo):
    plan, receipt = produce(repo)
    out = do_inspect(repo, plan, receipt)
    assert out.request_id == f"vr-torso-back-pelvis-i000-{receipt.candidate_sha256[:8]}"
    assert out.request_path == repo / "chronicle/lord-z/visual-evidence" / out.request_id / "request.json"
    assert out.receipt_path.name == "request-receipt.json"
    request = json.loads(out.request_path.read_text("utf-8"))
    assert request["schema"] == review.REQUEST_SCHEMA
    assert request["candidate_sha256"] == receipt.candidate_sha256
    assert request["gate"] == "GATE-LZ-COMPONENT-TORSO-BACK-PELVIS-VISUAL"
    assert {b["path"] for b in request["boards"]} == {"review/front-clay.png",
                                                      "review/front-textured.png"}
    assert {b["treatment"] for b in request["boards"]} == {"clay", "textured"}
    assert out.review_package_path.name == out.review_package_sha256
    assert review.rehash_review_package(out.review_package_path) == out.review_package_sha256
    rec = json.loads(out.receipt_path.read_text("utf-8"))
    assert rec["request_sha256"] == sha(out.request_path) == out.request_sha256
    assert rec["chronicle_event_id"] == out.event_id
    events = Chronicle(repo, "lord-z").read()
    assert [e["event_type"] for e in events] == ["visual_review_requested"]
    assert events[0]["logical_key"] == f"visual:{out.request_id}"
    assert events[0]["subject"]["sha256"] == receipt.candidate_sha256
    assert events[0]["status"] == "VERIFIED" and events[0]["actor_type"] == "lead"
    result = json.loads(out.result_path.read_text("utf-8"))
    assert result["status"] == "COMPLETE" and result["request_event_id"] == out.event_id
    selector = json.loads(out.selector_path.read_text("utf-8"))
    assert selector["request_id"] == out.request_id
    assert selector["candidate_location"] == receipt.staging_root
    # the request does not hash the result; the result hashes the request
    assert "inspect_result" not in json.dumps(request)
    assert result["request_sha256"] == out.request_sha256


@pytest.mark.parametrize("boundary", ["review_package", "request", "event", "receipt"])
def test_a_crash_after_any_boundary_is_completed_by_an_exact_retry(repo, boundary):
    plan, receipt = produce(repo)
    with pytest.raises(RuntimeError, match="crash injected"):
        do_inspect(repo, plan, receipt, crash_after=boundary)
    result_path = receipt.path.parent / "review" / "inspect-result.json"
    assert json.loads(result_path.read_text("utf-8"))["status"] == "INCOMPLETE"
    out = do_inspect(repo, plan, receipt)
    assert json.loads(out.result_path.read_text("utf-8"))["status"] == "COMPLETE"
    events = Chronicle(repo, "lord-z").read()
    assert len(events) == 1
    evidence = repo / "chronicle/lord-z/visual-evidence"
    assert [p.name for p in evidence.iterdir()] == [out.request_id]
    assert sorted(p.name for p in (evidence / out.request_id).iterdir()) == [
        "request-receipt.json", "request.json"]
    packages = [p for p in (receipt.path.parent / "review").iterdir()
                if p.is_dir() and p.name != ".review-incoming"]
    assert len(packages) == 1


def test_a_completed_result_is_immutable_and_a_changed_input_refuses(repo):
    plan, receipt = produce(repo)
    out = do_inspect(repo, plan, receipt)
    with pytest.raises(ReviewError, match="COMPLETE"):
        do_inspect(repo, plan, receipt)
    # an INCOMPLETE journal owned by another operation refuses a retry
    # with different inputs
    plan2, receipt2 = produce(repo, run_id="r1", tag=b"B")
    with pytest.raises(RuntimeError):
        inspect(plan2, receipt2.path, receipt2.staging_root,
                receipt2.path.parent / "review",
                receipt2.path.parent / "review" / "inspect-result.json",
                repo_root=repo, crash_after="review_package")
    plan3, receipt3 = produce(repo, run_id="r2", tag=b"C")
    with pytest.raises(ReviewError, match="different operation"):
        inspect(plan3, receipt3.path, receipt3.staging_root,
                receipt3.path.parent / "review",
                receipt2.path.parent / "review" / "inspect-result.json",
                repo_root=repo)


def test_inspect_rehashes_the_staging_and_refuses_a_moved_candidate(repo):
    plan, receipt = produce(repo)
    (Path(receipt.staging_root) / "candidate.blend").write_bytes(b"MOVED")
    with pytest.raises(runner.IterationError, match="rehash|sha256"):
        do_inspect(repo, plan, receipt)


def test_inspect_refuses_a_staging_that_is_not_the_receipts(repo):
    plan, receipt = produce(repo)
    other = repo / "elsewhere"
    other.mkdir()
    with pytest.raises(ReviewError, match="staging"):
        inspect(plan, receipt.path, other, receipt.path.parent / "review",
                receipt.path.parent / "review" / "r.json", repo_root=repo)


def test_a_candidate_without_boards_cannot_be_reviewed(repo):
    plan = repo / "contracts/components/lord-z/plans/torso-back-pelvis.json"

    def boardless(job):
        staging = Path(job["staging"])
        (staging / "candidate.blend").write_bytes(b"BLEND")
        # a CLEAR visual-regression report, so the guard that runs first
        # passes and the missing boards are what refuses
        (staging / "technical.json").write_text(
            json.dumps(fake_technical_rows(staging)), encoding="utf-8")
        return {"ok": True, "transaction_attestation": "PASS", "returncode": 0,
                **fake_boundary(job)}
    receipt = runner.run_iteration(
        plan, "i000", repo / "contracts/components/lord-z/source-import.json",
        staging=repo / "builds/_components/lord-z/lord-z-full-rebuild-v1/.incoming/rb",
        receipt_out=repo / "builds/_avatar/lord-z/runs/rb/iteration-receipt.json",
        repo_root=repo, producer=boardless, git=FakeGit())
    from tests.unit.qa.test_approval_readiness import evidence
    evidence(repo, "lord-z", "torso-back-pelvis", subject=Path(receipt.staging_root) / "candidate.blend")
    with pytest.raises(ReviewError, match="boards"):
        do_inspect(repo, plan, receipt)


@pytest.mark.parametrize("tamper", ["request", "receipt", "board", "packet"])
def test_verify_request_pair_refuses_every_tampered_binding(repo, tamper):
    plan, receipt = produce(repo)
    out = do_inspect(repo, plan, receipt)
    if tamper == "request":
        doc = json.loads(out.request_path.read_text("utf-8"))
        doc["candidate_sha256"] = "0" * 64
        out.request_path.write_text(json.dumps(doc), encoding="utf-8")
    elif tamper == "receipt":
        doc = json.loads(out.receipt_path.read_text("utf-8"))
        doc["gate"] = "GATE-LZ-COMPONENT-TAIL-VISUAL"
        out.receipt_path.write_text(json.dumps(doc), encoding="utf-8")
    elif tamper == "board":
        (out.review_package_path / "review" / "front-clay.png").write_bytes(b"X")
    else:
        (out.review_package_path / "review-packet.json").write_bytes(b"{}")
    with pytest.raises(ReviewError):
        verify_request_pair(out.request_path, out.receipt_path, repo_root=repo)


def test_verify_request_pair_accepts_the_intact_pair(repo):
    plan, receipt = produce(repo)
    out = do_inspect(repo, plan, receipt)
    pair = verify_request_pair(out.request_path, out.receipt_path, repo_root=repo)
    assert pair["request_sha256"] == out.request_sha256
    assert pair["receipt"]["candidate_sha256"] == receipt.candidate_sha256


def test_one_open_review_per_component(repo):
    plan, receipt = produce(repo)
    do_inspect(repo, plan, receipt)
    plan2, receipt2 = produce(repo, run_id="r1", tag=b"B")
    with pytest.raises(ReviewError, match="one open review"):
        do_inspect(repo, plan2, receipt2)
