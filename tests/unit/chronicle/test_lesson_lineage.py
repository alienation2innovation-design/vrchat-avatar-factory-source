"""The lineage split, pinned: lessons cross the rename, verdicts never do.

Measured 2026-09-24: `chronicle/lord-zyvrax/` held 20 `lesson_retained`
rows and `chronicle/lord-z/` held none, because `Chronicle` keys its file
on the literal avatar id and nothing ever read lessons across the
Beeruz -> Zyvrax -> Lord Z renames. These tests pin the repair and, just
as hard, the boundary it must not cross.
"""
from __future__ import annotations

import ast
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from factory import visualapproval
from factory.chronicle import lessons as L
from factory.chronicle import verdict as V
from factory.chronicle.event import build
from factory.chronicle.writer import Chronicle

REPO = Path(__file__).resolve().parents[3]

#: Byte preservation. The whole predecessor log, and the first 19 lines
#: of the current one as checkpointed at c4dfb605 before any lesson was
#: appended. Appending is allowed; editing a single existing byte is not.
ZYVRAX_SHA256 = ("bbc466d912de749d691e6bdbaa6b54e1786681732a1571154d47e2e45"
                 "cc33572")
ZYVRAX_ROWS = 443
LORD_Z_PREFIX_ROWS = 19
LORD_Z_PREFIX_SHA256 = ("4df7ed1d66f10789fc7f715a5362e8e0de2e4afd6ca3cc53951"
                        "9d9525dbd9c27")


# --- byte preservation ----------------------------------------------

def test_the_predecessor_chronicle_is_byte_identical():
    raw = (REPO / "chronicle/lord-zyvrax/events.jsonl").read_bytes()
    assert raw.count(b"\n") == ZYVRAX_ROWS
    assert hashlib.sha256(raw).hexdigest() == ZYVRAX_SHA256


def test_the_current_chronicle_prefix_is_byte_identical():
    raw = (REPO / "chronicle/lord-z/events.jsonl").read_bytes()
    lines = raw.split(b"\n")
    prefix = b"\n".join(lines[:LORD_Z_PREFIX_ROWS]) + b"\n"
    assert hashlib.sha256(prefix).hexdigest() == LORD_Z_PREFIX_SHA256


def test_both_live_logs_still_verify():
    for avatar in ("lord-z", "lord-zyvrax"):
        assert Chronicle(REPO, avatar).verify()["ok"], avatar


# --- the exact split, live --------------------------------------------

def test_live_lord_z_retrieval_reaches_every_zyvrax_lesson():
    result = L.retrieve(REPO, "lord-z")
    zyvrax = [l for l in result["lessons"]
              if l["origin_avatar_id"] == "lord-zyvrax"]
    raw = Chronicle(REPO, "lord-zyvrax").by_type("lesson_retained")
    assert len(raw) == 20
    assert {l["event_id"] for l in zyvrax} == {r["event_id"] for r in raw}
    assert all(l["origin_role"] == L.PREDECESSOR for l in zyvrax)
    assert not result["warnings"], "every predecessor lesson is classified"


def test_live_lord_z_lessons_come_only_from_its_own_log_as_current():
    result = L.retrieve(REPO, "lord-z")
    own = [l for l in result["lessons"] if l["origin_avatar_id"] == "lord-z"]
    raw = Chronicle(REPO, "lord-z").by_type("lesson_retained")
    assert {l["event_id"] for l in own} == {r["event_id"] for r in raw}
    assert all(l["transfer"] == L.CURRENT for l in own)


def test_beeruz_has_no_chronicle_and_is_reported_absent_not_skipped():
    scope = L.product_scope(REPO, "lord-z")
    members = {m["avatar_id"]: m for m in scope["chronicles"]}
    assert members["lord-beeruz"]["state"] == L.ABSENT
    assert members["lord-zyvrax"]["role"] == L.PREDECESSOR
    assert members["lord-z"]["role"] == L.CURRENT


@pytest.mark.parametrize("token", ["lord-z", "lord-zyvrax", "Lord Zyvrax",
                                   "lord_beeruz", "Lord Z"])
def test_every_alias_resolves_to_one_product_scope(token):
    scope = L.product_scope(REPO, token)
    assert scope["product"] == "lord-z"
    assert [m["avatar_id"] for m in scope["chronicles"]] == [
        "lord-z", "lord-zyvrax", "lord-beeruz"]


@pytest.mark.parametrize("token", ["lord-z-full-rebuild-v1",
                                   "beeruz-meshy-7-live1",
                                   "lord-beeruz-references"])
def test_a_token_that_only_contains_an_alias_is_refused(token):
    with pytest.raises(L.LessonError):
        L.product_scope(REPO, token)


def test_an_unrelated_avatar_reads_only_its_own_chronicle():
    scope = L.product_scope(REPO, "kairo")
    assert [m["avatar_id"] for m in scope["chronicles"]] == ["kairo"]


def test_the_hand_master_rejection_never_reaches_lord_z():
    """Zyvrax seq 436 -- Gary's REJECT_VISUAL of the hand master."""
    rows = Chronicle(REPO, "lord-zyvrax").read()
    seq436 = next(r for r in rows if r.get("seq") == 436)
    assert seq436["event_type"] == "decided"
    result = L.retrieve(REPO, "lord-z")
    ids = {l["event_id"] for l in result["lessons"]}
    assert seq436["event_id"] not in ids
    assert {l["event"]["event_type"] for l in result["lessons"]} == {
        "lesson_retained"}


# --- fixtures: a private repo with the real identity contracts ---------

def _repo(tmp_path):
    for rel in ("contracts/identity", "contracts/lessons", "schema"):
        shutil.copytree(REPO / rel, tmp_path / rel)
    (tmp_path / "contracts/lessons/lord-z-lesson-transfer.json").unlink()
    # admission requires evidence and an enforcement reference that exist
    (tmp_path / "evidence.md").write_text("measured\n", encoding="utf-8")
    (tmp_path / "regression_fixture.py").write_text("# holds it\n",
                                                    encoding="utf-8")
    (tmp_path / "tests").mkdir(exist_ok=True)
    (tmp_path / "tests" / "test_fixture.py").write_text(
        "def test_holds():\n    pass\n", encoding="utf-8")
    return tmp_path


def _lesson(avatar, key, **extra):
    return build(avatar_id=avatar, event_type="lesson_retained",
                 actor_type="lead", status="REPORTED", logical_key=key,
                 headline=f"lesson {key}", **extra)


def _put(repo, avatar, event):
    return Chronicle(repo, avatar).append_event(event)[0]


SHA_A = "a" * 64


def _decided(avatar, verdict, gate, sha=SHA_A, cid="cand-x"):
    return build(avatar_id=avatar, event_type="decided", actor_type="gary",
                 status="REPORTED", subject={"path": f"candidate:{cid}",
                                             "sha256": sha},
                 logical_key=f"verdict:{verdict}:{gate}",
                 decision={"verdict": verdict, "by": "Gary Barrios",
                           "scope": "fixture"},
                 gate=gate, candidate_id=cid,
                 evidence_source="SESSION_TRANSCRIPT")


# --- no verdict leakage ------------------------------------------------

def test_predecessor_verdicts_never_appear_in_lesson_retrieval(tmp_path):
    repo = _repo(tmp_path)
    _put(repo, "lord-zyvrax", _lesson("lord-zyvrax", "k1"))
    _put(repo, "lord-zyvrax", _decided("lord-zyvrax", "REJECT_VISUAL", "GATE-X"))
    _put(repo, "lord-zyvrax", _decided("lord-zyvrax", "APPROVE_VISUAL",
                                       "GATE-Y"))
    result = L.retrieve(repo, "lord-z")
    assert [l["logical_key"] for l in result["lessons"]] == ["k1"]
    assert result["lessons"][0]["transfer"] == L.UNCLASSIFIED
    assert result["warnings"], "an unclassified lesson is flagged, not dropped"


def test_a_predecessor_gate_verdict_does_not_answer_a_lord_z_gate(tmp_path):
    repo = _repo(tmp_path)
    _put(repo, "lord-zyvrax", _decided("lord-zyvrax", "REJECT_VISUAL",
                                       "GATE-X"))
    _put(repo, "lord-z", _lesson("lord-z", "k0"))
    # positive control: the refusal IS visible in its own lineage
    own = visualapproval.resolve_visual_approval(
        repo, "lord-zyvrax", "GATE-X", "cand-x", SHA_A)
    assert own["resolution"] == visualapproval.REJECTED
    # and it is invisible from Lord Z, same gate name, same bytes
    theirs = visualapproval.resolve_visual_approval(
        repo, "lord-z", "GATE-X", "cand-x", SHA_A)
    assert theirs["resolution"] == visualapproval.PENDING


def test_verdict_state_on_lord_z_is_untouched_by_zyvrax_rows(tmp_path):
    repo = _repo(tmp_path)
    _put(repo, "lord-zyvrax", _decided("lord-zyvrax", "REJECT_VISUAL",
                                       "GATE-X"))
    _put(repo, "lord-z", _lesson("lord-z", "k0"))
    state = V.state_of(Chronicle(repo, "lord-z"), candidate_id="cand-x")
    assert state["verdicts"] == 0


# --- supersession scope ------------------------------------------------

def test_a_lesson_superseded_in_its_own_log_is_excluded(tmp_path):
    repo = _repo(tmp_path)
    old = _put(repo, "lord-zyvrax", _lesson("lord-zyvrax", "old"))
    _put(repo, "lord-zyvrax", _lesson("lord-zyvrax", "new",
                                      supersedes=[old["event_id"]]))
    keys = [l["logical_key"] for l in L.retrieve(repo, "lord-z")["lessons"]]
    assert keys == ["new"]


def test_a_cross_lineage_supersedes_edge_removes_nothing(tmp_path):
    repo = _repo(tmp_path)
    old = _put(repo, "lord-zyvrax", _lesson("lord-zyvrax", "old"))
    _put(repo, "lord-z", _lesson("lord-z", "claims-to-replace",
                                 supersedes=[old["event_id"]]))
    keys = {l["logical_key"] for l in L.retrieve(repo, "lord-z")["lessons"]}
    assert keys == {"old", "claims-to-replace"}


# --- admission guard ---------------------------------------------------

def _proposal(**over):
    body = {"logical_key": "lesson:t:one", "lesson_kind": "RETRACTION",
            "headline": "h", "the_general_rule": "r", "scope": "s",
            "evidence_path": "evidence.md",
            "enforcement": [{"check": "regression_fixture.py",
                             "negative_regression":
                                 "tests/test_fixture.py::test_holds"}],
            "applies_to": {"kind": "general", "regions": [], "stages": []}}
    body.update(over)
    return body


def test_admission_lands_in_the_current_log_as_the_lead(tmp_path):
    repo = _repo(tmp_path)
    event, created = L.admit_lesson(repo, "lord-z", _proposal())
    assert created and event["actor_type"] == "lead"
    assert event["gary_verdict_effect"] == "NONE"
    assert event["status"] == "REPORTED"


@pytest.mark.parametrize("over", [
    {"event_type": "decided"},
    {"actor_type": "gary"},
    {"decision": {"verdict": "APPROVE_VISUAL"}},
    {"gate": "GATE-X"},
    {"lesson_kind": "WHATEVER"},
])
def test_admission_refuses_verdict_shape(tmp_path, over):
    repo = _repo(tmp_path)
    with pytest.raises(L.LessonError):
        L.admit_lesson(repo, "lord-z", _proposal(**over))


def test_admission_refuses_a_predecessor_lineage(tmp_path):
    with pytest.raises(L.LessonError):
        L.admit_lesson(_repo(tmp_path), "lord-zyvrax", _proposal())


def test_admission_refuses_verified_without_rehashable_bytes(tmp_path):
    repo = _repo(tmp_path)
    (repo / "e.json").write_text("{}", encoding="utf-8")
    with pytest.raises(L.LessonError):
        L.admit_lesson(repo, "lord-z", _proposal(
            status="VERIFIED", subject={"path": "e.json", "sha256": SHA_A}))
    real = hashlib.sha256(b"{}").hexdigest()
    event, _ = L.admit_lesson(repo, "lord-z", _proposal(
        status="VERIFIED", subject={"path": "e.json", "sha256": real}))
    assert event["status"] == "VERIFIED"


def test_the_digest_moves_when_a_lesson_is_admitted(tmp_path):
    repo = _repo(tmp_path)
    before = L.retrieve(repo, "lord-z")["lesson_set_digest"]
    L.admit_lesson(repo, "lord-z", _proposal())
    assert L.retrieve(repo, "lord-z")["lesson_set_digest"] != before


# --- no egress ---------------------------------------------------------

_NETWORK = {"socket", "http", "urllib", "requests", "httpx", "aiohttp",
            "ftplib", "smtplib"}


@pytest.mark.parametrize("rel", ["factory/chronicle/lessons.py",
                                 "factory/chronicle/iteration.py",
                                 "tools/af/lessons.py"])
def test_the_recorder_imports_no_network(rel):
    tree = ast.parse((REPO / rel).read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    assert not names & _NETWORK, names & _NETWORK
    # the removed upstream tool may be NAMED in prose (to say why this is
    # not it) but never defined, imported or called
    identifiers = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            identifiers.add(node.name)
        elif isinstance(node, ast.Name):
            identifiers.add(node.id)
        elif isinstance(node, ast.Attribute):
            identifiers.add(node.attr)
        elif isinstance(node, ast.alias):
            identifiers.add(node.asname or node.name)
    assert "record_trajectory_feedback" not in identifiers


def test_the_transfer_overlay_names_only_real_predecessor_lessons():
    doc = json.loads((REPO / "contracts/lessons/lord-z-lesson-transfer.json")
                     .read_text(encoding="utf-8"))
    raw = {r["event_id"] for r in
           Chronicle(REPO, "lord-zyvrax").by_type("lesson_retained")}
    assert {r["event_id"] for r in doc["lessons"]} == raw
