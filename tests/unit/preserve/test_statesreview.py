# tests/unit/preserve/test_statesreview.py
"""Gary's review of a product-state declaration goes through the local
console, or it does not exist. Same refusals as the visual ceremony."""
import hashlib
import io
import json
from pathlib import Path

import pytest

from factory.chronicle.writer import Chronicle
from tests.unit.components.lordz_synthetic import ORDINARY, TrackedGit, Tty, UntrackedGit
from tests.unit.preserve.test_states import _product


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    d = tmp_path / "contracts/components/synthetic"
    d.mkdir(parents=True)
    (d / "product-states.json").write_text(json.dumps(_product(), indent=2) + "\n", encoding="utf-8", newline="\n")
    return tmp_path


def _review(repo, word="APPROVE_STATES", challenge="abc123", stdin=None, git=None, env=None, ancestry=None):
    from factory.preserve import statesreview
    return statesreview.record_states_review(
        "contracts/components/synthetic/product-states.json", interactive=True,
        result=repo / "builds/_preserve/states-review/result.json", repo_root=repo,
        stdin=stdin if stdin is not None else Tty(f"{word} {challenge}\n"), stdout=Tty(),
        env=env if env is not None else {}, ancestry=ancestry if ancestry is not None else ORDINARY,
        git=git or TrackedGit(repo), challenge=challenge)


def test_piped_input_an_agent_env_and_an_untracked_declaration_all_refuse(repo):
    from factory.preserve import refusals
    for kwargs in ({"stdin": io.StringIO("APPROVE_STATES abc123\n")}, {"env": {"CLAUDECODE": "1"}},
                   {"git": UntrackedGit(repo)}):
        with pytest.raises(refusals.Refused) as info:
            _review(repo, **kwargs)
        assert info.value.code == "PRODUCT_STATE_UNEVALUABLE"
    assert not (repo / "chronicle").exists()                       # nothing was recorded


def test_a_wrong_challenge_or_a_bare_word_records_nothing(repo):
    from factory.preserve import refusals
    for typed in ("APPROVE_STATES wrong\n", "APPROVE_STATES\n", "\n", "yes abc123\n"):
        with pytest.raises(refusals.Refused):
            _review(repo, stdin=Tty(typed))
    assert not (repo / "chronicle").exists()


def test_an_approval_typed_at_the_console_binds_the_declaration(repo):
    from factory.preserve import states
    result = _review(repo)
    assert result["status"] == "COMPLETE" and result["response"] == "APPROVE_STATES"
    doc = json.loads((repo / "contracts/components/synthetic/product-states.json").read_text(encoding="utf-8"))
    assert doc["review"]["status"] == "REVIEWED" and doc["review"]["chronicle_event_id"] == result["event_id"]
    events = Chronicle(repo, "synthetic").read()
    ev = [e for e in events if e["event_type"] == "product_states_reviewed"][0]
    assert ev["actor_type"] == "gary" and ev["status"] == "VERIFIED" and ev["evidence_source"] == "RUNTIME_LOG"
    assert ev["subject"]["sha256"] == result["declaration_sha256"] == states.declaration_digest(doc)
    receipt = repo / result["response_receipt_path"]
    assert hashlib.sha256(receipt.read_bytes()).hexdigest() == ev["response_receipt_sha256"]
    ps = states.declare_product_states("synthetic", repo / "contracts/components/synthetic/product-states.json", repo_root=repo)
    assert ps.review.event_id == ev["event_id"] and ps.digest == ev["subject"]["sha256"]


def test_a_rejection_leaves_the_declaration_proposed(repo):
    from factory.preserve import states, refusals
    result = _review(repo, word="REJECT_STATES")
    assert result["response"] == "REJECT_STATES"
    doc = json.loads((repo / "contracts/components/synthetic/product-states.json").read_text(encoding="utf-8"))
    assert doc["review"] == {"status": "PROPOSED"}
    with pytest.raises(refusals.Refused):
        states.declare_product_states("synthetic", repo / "contracts/components/synthetic/product-states.json", repo_root=repo)


def test_a_second_answer_to_the_same_digest_refuses(repo):
    from factory.preserve import refusals
    _review(repo)
    with pytest.raises(refusals.Refused) as info:
        _review(repo, word="REJECT_STATES")
    assert "already carries a response" in info.value.why


def test_a_tampered_receipt_or_edited_declaration_is_refused_at_declare(repo):
    from factory.preserve import states, refusals
    result = _review(repo)
    path = repo / "contracts/components/synthetic/product-states.json"
    # 1. the receipt bytes change -> the event's sha no longer matches
    receipt = repo / result["response_receipt_path"]
    receipt.write_text(receipt.read_text(encoding="utf-8") + " ", encoding="utf-8", newline="\n")
    with pytest.raises(refusals.Refused) as info:
        states.declare_product_states("synthetic", path, repo_root=repo)
    assert "rehash" in info.value.why
    receipt.write_text(receipt.read_text(encoding="utf-8")[:-1], encoding="utf-8", newline="\n")
    states.declare_product_states("synthetic", path, repo_root=repo)          # restored, accepted
    # 2. a pose is added after the review -> the digest the event names is not this document
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["poses"].append({"id": "later", "bone_rotations": {"Chest": [1, 0, 0, 10.0]}, "applies_to": ["*"]})
    path.write_text(json.dumps(doc), encoding="utf-8", newline="\n")
    with pytest.raises(refusals.Refused) as info2:
        states.declare_product_states("synthetic", path, repo_root=repo)
    assert "digest" in info2.value.why
