"""A generated tracked artefact cannot land with CRLF.

`test_line_endings.py` catches CRLF in a file that is ALREADY TRACKED.
That is the right guard and it is the wrong end of the problem: it fires
after the bytes are committed, and both times it fired this session the
repair was a commit of its own. These tests are the other end -- the
writer cannot emit CRLF in the first place.

WHAT IS NOT COVERED HERE, DELIBERATELY. Byte-preserved evidence under a
`-text` rule must keep exactly the bytes its producer wrote, CRLF
included, because a run record's `log_sha256` binds them. Normalising
those would break the provenance chain this repository spent two
commits repairing. `factory.gitattrs` decides which paths those are;
`factory.textio` is for everything else.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from factory import gitattrs, textio

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_write_text_lf_emits_lf_on_every_platform(tmp_path):
    out = textio.write_text_lf(tmp_path / "a.txt", "one\ntwo\n")
    assert out.read_bytes() == b"one\ntwo\n"
    assert b"\r" not in out.read_bytes()


def test_write_text_lf_normalises_crlf_the_caller_supplied(tmp_path):
    """The case `newline="\\n"` does NOT fix.

    That argument governs translation of "\\n"; an "\\r" already in the
    string is passed through untouched. A document assembled from
    something that had CRLF therefore still lands with CRLF.
    """
    out = textio.write_text_lf(tmp_path / "b.txt", "one\r\ntwo\rthree\n")
    assert out.read_bytes() == b"one\ntwo\nthree\n"


def test_write_json_lf_is_deterministic_and_lf(tmp_path):
    doc = {"b": 2, "a": [1, 2], "c": {"z": 1, "y": 2}}
    first = textio.write_json_lf(tmp_path / "1.json", doc).read_bytes()
    second = textio.write_json_lf(tmp_path / "2.json", dict(reversed(list(
        doc.items())))).read_bytes()
    assert b"\r" not in first
    assert first == second, "key order changed the bytes"
    assert first.endswith(b"\n")
    assert json.loads(first.decode("utf-8")) == doc


def test_the_naive_writers_are_why_this_module_exists(tmp_path):
    """Reproduces the actual defect, so the fix is not folklore.

    On Windows `Path.write_text` and `open(..., "w")` translate; on
    POSIX they do not. Either way `write_text_lf` gives the same bytes,
    which is the entire point of not asking authors to remember.
    """
    naive = tmp_path / "naive.json"
    naive.write_text('{"a": 1}\n', encoding="utf-8")
    ours = textio.write_json_lf(tmp_path / "ours.json", {"a": 1})

    import os
    if os.name == "nt":
        assert b"\r\n" in naive.read_bytes(), (
            "expected Path.write_text to emit CRLF on Windows")
    assert b"\r" not in ours.read_bytes()


def test_a_generated_tracked_artefact_lands_lf_and_git_agrees(tmp_path):
    """End to end, through a real git index.

    The guard in test_line_endings.py asks whether a tracked file
    carries CRLF. This asks the question one step earlier: does a file
    this module wrote survive `git add` as LF, under the same
    `* text=auto eol=lf` policy the repository pins.
    """
    subprocess.run(("git", "init", "-q", str(tmp_path)), check=True)
    (tmp_path / ".gitattributes").write_bytes(b"* text=auto eol=lf\n")
    textio.write_json_lf(tmp_path / "generated.json", {"k": [1, 2, 3]})
    subprocess.run(("git", "add", "-A"), cwd=str(tmp_path), check=True)

    blob = subprocess.run(("git", "cat-file", "-p", ":generated.json"),
                          cwd=str(tmp_path), capture_output=True).stdout
    worktree = (tmp_path / "generated.json").read_bytes()
    assert b"\r" not in worktree
    assert blob == worktree, (
        "the staged blob differs from the file on disk, which is the "
        "drift that makes a sha256-before comparison miss")


def test_the_repos_own_generated_artefacts_are_lf():
    """The two this session generated, checked in the live tree."""
    for rel in ("audit/ownership-groups.json",
                "audit/known-red-baseline.json",
                "audit/loop-condition-map-20260905T141512Z.json"):
        path = REPO_ROOT / rel
        if not path.is_file():
            continue
        assert b"\r\n" not in path.read_bytes(), f"{rel} carries CRLF"


def test_byte_preserved_evidence_is_not_this_modules_business():
    """The exception, asserted so nobody 'fixes' it later.

    Run logs are `-text` because their `log_sha256` binds the exact
    bytes the producer wrote. Normalising them would break every run
    record's ability to verify itself after a checkout -- the defect
    this session repaired at some cost.
    """
    log = REPO_ROOT / "audit" / "runs" / "attest-gate.log"
    if not log.is_file():
        pytest.skip("no committed run log yet")
    assert gitattrs.is_byte_preserved(REPO_ROOT, "audit/runs/attest-gate.log")
    assert not gitattrs.is_byte_preserved(
        REPO_ROOT, "audit/ownership-groups.json"), (
        "an ordinary generated artefact must stay under eol=lf; widening "
        "the -text exemption to cover it would hide the next CRLF slip")
