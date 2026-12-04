"""The iteration protocol: lessons before a writer, accounting after.

Each test runs in a private git repository carrying the real identity
contracts, so product scope resolves exactly as it does live and
nothing touches this checkout's chronicles or builds/.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from factory.chronicle import iteration as IT
from factory.chronicle import lessons as L

REPO = Path(__file__).resolve().parents[3]


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True,
                   capture_output=True)


@pytest.fixture
def repo(authority_repo):
    """The shared real-contract repo (conftest.py), plus the evidence and
    regression files a fully-formed lesson must cite."""
    root = authority_repo
    (root / "regression_fixture.py").write_text("# holds the lesson\n",
                                                encoding="utf-8")
    (root / "evidence.md").write_text("measured\n", encoding="utf-8")
    (root / "tests").mkdir(exist_ok=True)
    (root / "tests" / "test_fixture.py").write_text(
        "def test_holds():\n    pass\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "fixtures")
    return root


def _plan(repo):
    return IT.open_iteration(repo, "lord-z", kind="plan", subject="wrist",
                             scope="wrist recovery",
                             source_sha256=IT.NONE_SOURCE)


def _lesson(key, kind="METHOD", headline="h"):
    """A lesson with every part admission now requires."""
    return {"logical_key": key, "lesson_kind": kind, "headline": headline,
            "the_general_rule": "a rule", "scope": "fixture work",
            "evidence_path": "evidence.md",
            "enforcement": [{"check": "regression_fixture.py",
                             "negative_regression":
                                 "tests/test_fixture.py::test_holds"}],
            "applies_to": {"kind": "general", "regions": [], "stages": []}}


def _writer(repo, plan):
    return IT.open_iteration(repo, "lord-z", kind="writer",
                             subject="wrist run", parent=plan["iteration_id"])


def _none(reason="nothing was corrected"):
    return {"schema": IT.CLOSE_SCHEMA, "none_declared": True,
            "reason": reason}


# --- the writer gate ---------------------------------------------------

def test_a_writer_is_refused_with_no_open_iteration(repo):
    with pytest.raises(IT.IterationError, match="no OPEN writer"):
        IT.require_open(repo, "lord-z")


def test_a_writer_iteration_needs_a_plan_parent(repo):
    with pytest.raises(IT.IterationError, match="--parent"):
        IT.open_iteration(repo, "lord-z", kind="writer", subject="x")
    plan = _plan(repo)
    _writer(repo, plan)
    assert IT.require_open(repo, "lord-z")["parent"] == plan["iteration_id"]


def test_a_plan_is_not_a_writer(repo):
    _plan(repo)
    with pytest.raises(IT.IterationError, match="no OPEN writer"):
        IT.require_open(repo, "lord-z")


def test_a_writer_is_refused_when_a_lesson_landed_since_open(repo):
    plan = _plan(repo)
    _writer(repo, plan)
    L.admit_lesson(repo, "lord-z", _lesson("lesson:t:new"))
    with pytest.raises(IT.IterationError, match="lesson set is now"):
        IT.require_open(repo, "lord-z")


def test_the_open_receipt_records_what_was_retrieved(repo):
    receipt = _plan(repo)
    fresh = L.retrieve(repo, "lord-z")
    assert receipt["lesson_set_digest"] == fresh["lesson_set_digest"]
    assert receipt["brief"] == L.brief(fresh)
    assert receipt["product"] == "lord-z"


def test_an_alias_opens_the_same_product(repo):
    receipt = IT.open_iteration(repo, "Lord Zyvrax", kind="plan",
                                subject="x", scope="s",
                                source_sha256=IT.NONE_SOURCE)
    assert receipt["product"] == "lord-z"


# --- sequencing --------------------------------------------------------

def test_open_is_refused_while_another_iteration_is_unclosed(repo):
    _plan(repo)
    with pytest.raises(IT.IterationError, match="still OPEN"):
        _plan(repo)


def test_a_plan_cannot_close_under_an_open_writer(repo):
    plan = _plan(repo)
    _writer(repo, plan)
    with pytest.raises(IT.IterationError, match="before their plan"):
        IT.close_iteration(repo, "lord-z", plan["iteration_id"], _none())


# --- close -------------------------------------------------------------

def test_close_succeeds_with_nothing_to_account_for(repo):
    plan = _plan(repo)
    IT.close_iteration(repo, "lord-z", plan["iteration_id"], _none())
    _plan(repo)  # and the next one may open


def test_none_declared_needs_a_reason(repo):
    plan = _plan(repo)
    with pytest.raises(IT.IterationError, match="reason"):
        IT.close_iteration(repo, "lord-z", plan["iteration_id"], _none(""))


def test_close_refuses_an_unaccounted_correction(repo):
    plan = _plan(repo)
    (repo / "docs").mkdir()
    (repo / "docs/finding.md").write_text(
        "the 63.7 mm figure is WITHDRAWN\n", encoding="utf-8")
    with pytest.raises(IT.IterationError, match="docs/finding.md"):
        IT.close_iteration(repo, "lord-z", plan["iteration_id"], _none())


def test_a_correction_committed_in_a_file_is_still_caught(repo):
    """Committed FILE changes are scanned through the diff since open."""
    plan = _plan(repo)
    (repo / "finding.md").write_text("figure WITHDRAWN\n", encoding="utf-8")
    _git(repo, "add", "finding.md")
    _git(repo, "commit", "-q", "-m", "a neutral message")
    with pytest.raises(IT.IterationError, match="finding.md"):
        IT.close_iteration(repo, "lord-z", plan["iteration_id"], _none())


def test_a_commit_message_is_never_read(repo):
    """The named limit: message text is not scanned, because nothing in
    factory/ may read commit prose (it would become a ruling)."""
    plan = _plan(repo)
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "a.py")
    _git(repo, "commit", "-q", "-m", "three of my numbers are withdrawn")
    IT.close_iteration(repo, "lord-z", plan["iteration_id"], _none())


def test_close_accepts_the_correction_once_it_is_admitted(repo):
    plan = _plan(repo)
    (repo / "docs").mkdir()
    (repo / "docs/finding.md").write_text(
        "the 63.7 mm figure is WITHDRAWN\n", encoding="utf-8")
    event, _ = L.admit_lesson(repo, "lord-z", _lesson(
        "lesson:t:centre", "RETRACTION", "a radius needs its centre named"))
    declaration = {"schema": IT.CLOSE_SCHEMA, "items": [{
        "kind": "RETRACTION", "evidence_path": "docs/finding.md",
        "disposition": f"ADMITTED:{event['event_id']}"}]}
    receipt = IT.close_iteration(repo, "lord-z", plan["iteration_id"],
                                 declaration)
    assert receipt["scan_hits"][0]["source"] == "docs/finding.md"


def test_not_a_lesson_needs_a_why(repo):
    plan = _plan(repo)
    (repo / "notes.md").write_text("status: REFUSED\n", encoding="utf-8")
    bare = _none() | {"not_lessons": [{"source": "notes.md"}]}
    with pytest.raises(IT.IterationError, match="notes.md"):
        IT.close_iteration(repo, "lord-z", plan["iteration_id"], bare)
    reasoned = _none() | {"not_lessons": [
        {"source": "notes.md", "why": "a run status, not a correction"}]}
    IT.close_iteration(repo, "lord-z", plan["iteration_id"], reasoned)


def test_close_refuses_a_cited_event_that_does_not_exist(repo):
    plan = _plan(repo)
    declaration = {"schema": IT.CLOSE_SCHEMA, "items": [{
        "kind": "FALSE_GREEN", "evidence_path": "x.json",
        "disposition": "ADMITTED:00000000-0000-5000-8000-000000000000"}]}
    with pytest.raises(IT.IterationError, match="no chronicle"):
        IT.close_iteration(repo, "lord-z", plan["iteration_id"],
                           declaration)


def test_admitted_must_be_a_current_lesson_not_any_row(repo):
    from factory.chronicle.event import build
    from factory.chronicle.writer import Chronicle
    plan = _plan(repo)
    note, _ = Chronicle(repo, "lord-z").append_event(build(
        avatar_id="lord-z", event_type="note", actor_type="lead",
        status="REPORTED", logical_key="n"))
    declaration = {"schema": IT.CLOSE_SCHEMA, "items": [{
        "kind": "RETRACTION", "evidence_path": "x.json",
        "disposition": f"ADMITTED:{note['event_id']}"}]}
    with pytest.raises(IT.IterationError, match="lesson_retained"):
        IT.close_iteration(repo, "lord-z", plan["iteration_id"],
                           declaration)
    # an UNRELATED note is not "already recorded" either (2026-09-24
    # audit); tests/unit/chronicle/test_iteration_authority.py holds the
    # positive control, a row whose subject IS the evidence
    declaration["items"][0]["disposition"] = \
        f"ALREADY_RECORDED:{note['event_id']}"
    with pytest.raises(IT.IterationError, match="relevant"):
        IT.close_iteration(repo, "lord-z", plan["iteration_id"],
                           declaration)


def test_work_already_dirty_at_open_is_not_blamed_on_the_iteration(repo):
    (repo / "old.md").write_text("an old retraction\n", encoding="utf-8")
    plan = _plan(repo)
    IT.close_iteration(repo, "lord-z", plan["iteration_id"], _none())
    # ...but touching it after open makes it this iteration's again
    plan = _plan(repo)
    (repo / "old.md").write_text("an old retraction\nand a new one\n",
                                 encoding="utf-8")
    with pytest.raises(IT.IterationError, match="old.md"):
        IT.close_iteration(repo, "lord-z", plan["iteration_id"], _none())


# --- the launch gate, wired --------------------------------------------

def test_the_lord_z_launch_refuses_before_run_stage(monkeypatch, repo):
    from tools.af import lord_z_components as LZ

    def forbidden(*a, **k):
        raise AssertionError("run_stage was reached without an iteration")

    monkeypatch.setattr(LZ, "_run_stage", forbidden, raising=False)
    from tests.unit.chronicle.conftest import make_lord_z_package
    make_lord_z_package(repo)
    with pytest.raises(IT.IterationError, match="no OPEN writer"):
        LZ.require_writer_iteration(repo, action="fixture-read")
    with pytest.raises(IT.IterationError, match="names no action"):
        LZ.require_writer_iteration(repo)
    plan = IT.open_iteration(repo, "lord-z", kind="plan", subject="wrist",
                             scope="wrist recovery", source_sha256=IT.NONE_SOURCE,
                             actions=["fixture-read"])
    _writer(repo, plan)
    doc = LZ.require_writer_iteration(repo, action="fixture-read")
    assert doc["lesson_set_digest"] == \
        L.retrieve(repo, "lord-z")["lesson_set_digest"]
