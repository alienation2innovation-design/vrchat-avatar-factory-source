"""NEW lesson rows carry `applies_to` and STRUCTURED enforcement.

The 2026-09-28 lessons-transfer audit (§3a, §3c) found `applies_to` on
0 of 78 rows and "enforced" meaning only that the path before `::` was a
file: a docs JSON (seq 40) and prose symbols (seq 35-39) were admitted
exactly like a real negative regression. Admission now refuses what it
cannot resolve and COMPUTES the check's revision. It never declares a
status: the ladder in factory/chronicle/enforcement.py derives that.

Historical rows are never rewritten and still load (last tests).
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from factory.chronicle import enforcement as EN
from factory.chronicle import lessons as L
from factory.chronicle.event import build
from factory.chronicle.writer import Chronicle

REPO = Path(__file__).resolve().parents[3]
GENERAL = {"kind": "general", "regions": ["wrists"], "stages": ["retopo"]}
CHECK = "checks/guard.py::refuse_fold"
NODE = "tests/test_guard.py::test_a_fold_is_refused"


def _repo(tmp_path):
    for rel in ("contracts/identity", "contracts/lessons", "schema"):
        shutil.copytree(REPO / rel, tmp_path / rel)
    (tmp_path / "contracts/lessons/lord-z-lesson-transfer.json").unlink()
    (tmp_path / "evidence.md").write_text("measured\n", encoding="utf-8")
    (tmp_path / "checks").mkdir()
    (tmp_path / "checks/guard.py").write_text(
        "LIMIT = 0\n\n\ndef refuse_fold(crossings):\n"
        "    if crossings > LIMIT:\n        raise ValueError('fold')\n\n\n"
        "class Gate:\n    def run(self):\n        return True\n",
        encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_guard.py").write_text(
        "def test_a_fold_is_refused():\n    pass\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/evidence.json").write_text("{}", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("a note\n", encoding="utf-8")
    return tmp_path


def _proposal(**over):
    body = {"logical_key": "lesson:t:one", "lesson_kind": "METHOD",
            "headline": "h", "the_general_rule": "r", "scope": "s",
            "evidence_path": "evidence.md", "applies_to": dict(GENERAL),
            "enforcement": [{"check": CHECK, "negative_regression": NODE}]}
    body.update(over)
    return body


def test_a_structured_lesson_is_admitted_with_a_computed_revision(tmp_path):
    repo = _repo(tmp_path)
    event, created = L.admit_lesson(repo, "lord-z", _proposal())
    assert created
    [entry] = event["enforcement"]
    assert entry == {"check": CHECK, "negative_regression": NODE,
                     "check_revision": EN.blob_sha(repo / "checks/guard.py")}
    assert event["applies_to"] == GENERAL
    # admission declares nothing about whether it works
    assert "status" not in entry


def test_the_revision_is_the_git_blob_sha(tmp_path):
    repo = _repo(tmp_path)
    out = subprocess.run(["git", "hash-object", str(repo / "checks/guard.py")],
                         capture_output=True, text=True, check=True)
    assert EN.blob_sha(repo / "checks/guard.py") == out.stdout.strip()
    crlf = repo / "crlf.py"
    crlf.write_bytes(b"x = 1\r\ny = 2\r\n")
    lf = repo / "lf.py"
    lf.write_bytes(b"x = 1\ny = 2\n")
    assert EN.blob_sha(crlf) == EN.blob_sha(lf), \
        "a Windows checkout must not read as a changed check"


@pytest.mark.parametrize("over, match", [
    ({"applies_to": None}, "applies_to"),
    ({"applies_to": {"kind": "universal", "regions": [], "stages": []}},
     "applies_to.kind"),
    ({"applies_to": {"kind": "general", "regions": "wrists", "stages": []}},
     "applies_to.regions"),
    ({"applies_to": {"kind": "general", "regions": [], "stages": [],
                     "status": "VERIFIED"}}, "applies_to keys"),
    ({"applies_to": {"kind": "mixed", "regions": [], "stages": []}},
     "reusable_principle"),
])
def test_applies_to_is_required_and_bounded(tmp_path, over, match):
    repo = _repo(tmp_path)
    body = _proposal(**over)
    if body["applies_to"] is None:
        body.pop("applies_to")
    with pytest.raises(L.LessonError, match=match):
        L.admit_lesson(repo, "lord-z", body)


def test_a_mixed_lesson_carries_its_reusable_principle(tmp_path):
    repo = _repo(tmp_path)
    event, _ = L.admit_lesson(repo, "lord-z", _proposal(
        applies_to={"kind": "mixed", "regions": ["wrists"], "stages": []},
        reusable_principle="name the centre before the radius"))
    assert event["applies_to"]["kind"] == "mixed"
    assert event["reusable_principle"]


@pytest.mark.record_not_live
@pytest.mark.parametrize("entry, match", [
    # seq 34-style: a bare file path is a legacy string
    ("checks/guard.py", "bare string"),
    # seq 40: an evidence JSON cited as the check
    ({"check": "docs/evidence.json::runs[].status",
      "negative_regression": NODE}, "evidence or output"),
    ({"check": "notes.txt", "negative_regression": NODE}, "not code"),
    # seq 35-39: prose after `::` is not a symbol
    ({"check": "checks/guard.py::uv_sharing ledger (faces)",
      "negative_regression": NODE}, "prose"),
    ({"check": "checks/guard.py::refuse_twist",
      "negative_regression": NODE}, "not defined"),
    ({"check": "checks/missing.py", "negative_regression": NODE},
     "not a file"),
    # a test FILE names a subject, not a regression
    ({"check": CHECK, "negative_regression": "tests/test_guard.py"},
     "node id"),
    ({"check": CHECK, "negative_regression": "tests/nope.py::test_x"},
     "not a file"),
    ({"check": CHECK, "negative_regression": NODE,
      "check_revision": "0" * 40}, "computed at admission"),
    ({"check": CHECK, "negative_regression": NODE,
      "status": "VERIFIED_ON_PRODUCTION_PATH"}, "DERIVED"),
])
def test_unprovable_enforcement_is_refused_at_admission(tmp_path, entry,
                                                        match):
    repo = _repo(tmp_path)
    before = Chronicle(repo, "lord-z").read()
    with pytest.raises(L.LessonError, match=match):
        L.admit_lesson(repo, "lord-z", _proposal(enforcement=[entry]))
    assert Chronicle(repo, "lord-z").read() == before


def test_a_dotted_symbol_resolves_by_parse_not_by_mention(tmp_path):
    repo = _repo(tmp_path)
    assert EN.resolve_symbol(repo, "checks/guard.py", "Gate.run")["ok"]
    assert EN.resolve_symbol(repo, "checks/guard.py", "LIMIT")["ok"]
    # `fold` appears in the file only inside a string literal
    assert not EN.resolve_symbol(repo, "checks/guard.py", "fold")["ok"]


# --- historical rows load unchanged -----------------------------------

def test_a_legacy_string_row_still_loads_and_is_not_rewritten(tmp_path):
    repo = _repo(tmp_path)
    legacy = build(avatar_id="lord-z", event_type="lesson_retained",
                   actor_type="lead", status="REPORTED",
                   logical_key="lesson:legacy", headline="old",
                   the_general_rule="r",
                   enforcement=["checks/guard.py", NODE])
    Chronicle(repo, "lord-z").append_event(legacy)
    raw = (repo / "chronicle/lord-z/events.jsonl").read_bytes()
    result = L.retrieve(repo, "lord-z")
    [lesson] = result["lessons"]
    assert lesson["enforcement"] == ["checks/guard.py", NODE]
    assert EN.structured_entries(lesson["event"]) is None
    roles = [e["role"] for e in EN.legacy_entries(lesson["event"])]
    assert roles == ["check", "negative_regression"]
    assert (repo / "chronicle/lord-z/events.jsonl").read_bytes() == raw


def test_every_live_lord_z_row_is_read_as_legacy_and_nothing_is_rewritten():
    before = {a: (REPO / f"chronicle/{a}/events.jsonl").read_bytes()
              for a in ("lord-z", "lord-zyvrax")}
    result = L.retrieve(REPO, "lord-z")
    assert result["lessons"]
    for lesson in result["lessons"]:
        row = lesson["event"]
        if EN.structured_entries(row) is None:
            # the view reads it; it never gains a field
            EN.legacy_entries(row)
            assert "applies_to" not in row or isinstance(row["applies_to"],
                                                         dict)
    after = {a: (REPO / f"chronicle/{a}/events.jsonl").read_bytes()
             for a in before}
    assert after == before
