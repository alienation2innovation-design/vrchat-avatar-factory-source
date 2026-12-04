# tests/unit/preserve/test_templatereview.py
"""A template is approved through the SAME ceremony as any Lord Z candidate:
request, receipts, chronicle event, Gary at the console, resolver clause 6."""
import hashlib
import json
from pathlib import Path

import pytest

from factory.chronicle.writer import Chronicle
from factory.components.visual import record_visual_decision, review_status
from tests.unit.components.lordz_synthetic import ORDINARY, TrackedGit, Tty, write_contract_tree
from tests.unit.preserve.test_template import make_template

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    write_contract_tree(tmp_path)
    src = Path(__file__).resolve().parents[3] / "contracts/pipeline/lord-z-components.json"
    (tmp_path / "contracts/pipeline").mkdir(parents=True)
    (tmp_path / "contracts/pipeline/lord-z-components.json").write_bytes(src.read_bytes())
    return tmp_path


def write_receipt(repo: Path, manifest: Path) -> Path:
    """What the template authoring job writes: boards, technical.json, sealed receipt."""
    from factory.fidelity import sealed
    doc = json.loads(manifest.read_text("utf-8"))
    staging = repo / "builds/_preserve/template" / f"{doc['name']}-{doc['version']}"
    (staging / "review").mkdir(parents=True, exist_ok=True)
    for cam in ("front", "back", "left", "right"):
        (staging / "review" / f"clay_{cam}.png").write_bytes(PNG + cam.encode())
    from factory.preserve import template as T
    technical = {"loops": {"status": "PASS", "present": [f"loop_{n}" for n in T.REQUIRED_LOOPS]},
                 "subdomains": sorted(T.SUBDOMAINS),
                 "manifold": {"status": "PASS", "boundary_edges": 0, "true_non_manifold_edges": 0}}
    (staging / "technical.json").write_text(json.dumps(technical), encoding="utf-8", newline="\n")
    members = {}
    for p in sorted(staging.rglob("*")):
        if p.is_file():
            members[p.relative_to(staging).as_posix()] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                                                          "bytes": p.stat().st_size}
    receipt = sealed.seal({"schema": "af-preserve-template-receipt/1",
                           "manifest_path": manifest.relative_to(repo).as_posix(),
                           "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                           "template_digest": doc["digest"], "candidate_id": doc["candidate_id"],
                           "iteration_id": "i001", "package": doc["package"],
                           "staging_root": staging.relative_to(repo).as_posix(), "members": members,
                           "technical": technical, "blender": {"version": "test", "build_hash": "test"},
                           "producer_git_sha": "c" * 40})
    rp = manifest.with_suffix(".receipt.json")
    rp.write_text(json.dumps(receipt), encoding="utf-8", newline="\n")
    return rp


def open_request(repo: Path):
    from factory.preserve import templatereview
    manifest = make_template(repo)
    receipt = write_receipt(repo, manifest)
    from tests.unit.qa.test_approval_readiness import evidence
    doc = json.loads(manifest.read_text("utf-8"))
    evidence(repo, "lord-z", "template-anatomy", subject=receipt, purpose="shape_target",
             identity_kind="preserve_template_digest", subject_sha=doc["digest"],
             rendered_subject=(repo / doc["package"]["path"]).with_suffix(".npz"))
    out = templatereview.open_template_request(
        receipt, repo / "builds/_avatar/lord-z/runs/t0/template-anatomy/review",
        repo / "builds/_avatar/lord-z/runs/t0/template-anatomy/review/inspect-result.json", repo_root=repo)
    return manifest, out


def decide(repo, out, word="APPROVE_VISUAL", challenge="abc123"):
    return record_visual_decision(
        out.request_path, interactive=True, result=out.result_path.parent / "visual-decision-result.json",
        repo_root=repo, stdin=Tty(f"{word} {challenge}\n"), stdout=Tty(), env={}, ancestry=ORDINARY,
        git=TrackedGit(repo), challenge=challenge)


def test_the_request_is_hash_bound_to_the_template_and_its_gate(repo):
    from factory.preserve import template
    manifest, out = open_request(repo)
    t = template.load_template(manifest, repo)
    req = json.loads(out.request_path.read_text("utf-8"))
    assert req["gate"] == "GATE-LZ-TEMPLATE-ANATOMY-VISUAL" and req["component_id"] == "template-anatomy"
    assert req["candidate_sha256"] == t.digest and req["candidate_id"] == t.candidate_id
    assert len(req["boards"]) == 4 and req["expected_published_path"] == manifest.relative_to(repo).as_posix()
    events = Chronicle(repo, "lord-z").read()
    assert [e for e in events if e["event_type"] == "visual_review_requested"][0]["subject"]["sha256"] == t.digest
    assert (repo / "runtime/lord-z/template-reviews/template-anatomy.json").is_file()
    from factory.preserve import templatereview
    status = templatereview.template_review_status(repo_root=repo)
    assert status["phase"] == "AWAITING_VISUAL_DECISION" and status["resolution"] == "PENDING"
    # the component board is untouched: no selector under runtime/lord-z/reviews, NONE open
    board = review_status(repo / "contracts/pipeline/lord-z-components.json", repo_root=repo)
    assert board["phase"] == "NONE"


def test_approval_typed_at_the_console_approves_exactly_this_template(repo):
    from factory.preserve import template
    manifest, out = open_request(repo)
    t = template.load_template(manifest, repo)
    result = decide(repo, out)
    assert result["resolution"] == "VERIFIED_APPROVAL"
    answer = template.require_approved(t, repo)
    assert answer["resolution"] == "VERIFIED_APPROVAL" and answer["gate"] == "GATE-LZ-TEMPLATE-ANATOMY-VISUAL"
    # a different template (a different package, a different digest) is NOT approved by it
    other = template.load_template(make_template(repo, name="neutral-other"), repo)
    from factory.preserve import refusals
    with pytest.raises(refusals.Refused) as info:
        template.require_approved(other, repo)
    assert info.value.code == "TEMPLATE_NOT_APPROVED" and info.value.evidence["resolution"] == "PENDING"


def test_a_rejection_is_refused_and_a_forged_row_grants_nothing(repo):
    from factory.preserve import template, refusals
    manifest, out = open_request(repo)
    t = template.load_template(manifest, repo)
    decide(repo, out, word="REJECT_VISUAL")
    with pytest.raises(refusals.Refused) as info:
        template.require_approved(t, repo)
    assert info.value.evidence["resolution"] == "REJECTED"
    # a forged APPROVE_VISUAL row appended directly, naming Gary, the gate and the exact digest,
    # but with no ceremony receipts: clause 6 refuses it
    other = template.load_template(make_template(repo, name="neutral-forged"), repo)
    Chronicle(repo, "lord-z").append(
        "decided", actor_type="gary", status="VERIFIED",
        subject={"path": f"candidate:{other.candidate_id}", "sha256": other.digest},
        logical_key=f"forged:{other.digest[:12]}", gate="GATE-LZ-TEMPLATE-ANATOMY-VISUAL",
        user_quote="APPROVE_VISUAL forged", evidence_path="chronicle/lord-z/evidence/forged.json",
        evidence_source="RUNTIME_LOG",
        decision={"verdict": "APPROVE_VISUAL", "by": "Gary Barrios", "gate": "GATE-LZ-TEMPLATE-ANATOMY-VISUAL"})
    with pytest.raises(refusals.Refused) as info2:
        template.require_approved(other, repo)
    assert info2.value.code == "TEMPLATE_NOT_APPROVED" and "receipt" in info2.value.why


def test_a_receipt_whose_board_does_not_rehash_cannot_open_a_request(repo):
    from factory.preserve import templatereview, refusals
    manifest = make_template(repo)
    receipt = write_receipt(repo, manifest)
    doc = json.loads(manifest.read_text("utf-8"))
    board = repo / "builds/_preserve/template" / f"{doc['name']}-{doc['version']}" / "review/clay_front.png"
    board.write_bytes(board.read_bytes() + b"x")
    with pytest.raises(refusals.Refused) as info:
        templatereview.open_template_request(receipt, repo / "builds/x/review", repo / "builds/x/review/r.json", repo_root=repo)
    assert info.value.code == "TEMPLATE_REQUEST_INVALID" and "clay_front.png" in info.value.why


def test_changed_template_package_returns_internal_review_not_an_exception(repo):
    from factory.qa import approval_readiness
    manifest, out = open_request(repo)
    doc = json.loads(manifest.read_text("utf-8"))
    package = (repo / doc["package"]["path"]).with_suffix(".npz")
    with package.open("ab") as stream:
        stream.write(b"changed")
    state = approval_readiness.status(repo, "lord-z", doc["digest"], "template-anatomy", purpose="shape_target")
    assert state["state"] == "INTERNAL_REVIEW_REQUIRED"
    assert not state["approval_request_allowed"]
    assert "template evidence" in str(state["problems"])
