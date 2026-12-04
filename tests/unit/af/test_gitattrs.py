"""Git decides what `-text` means. These prove we never second-guess it.

`.gitattributes` semantics are not a small grammar. Precedence runs last
match wins, nested `.gitattributes` files apply per directory, an
attribute can be SET, UNSET (`-text`), set to a VALUE, or left
unspecified, and the pattern language has its own rules for `/`, `**`,
negation and case. A partial reimplementation of that would be wrong in
exactly the cases nobody thought to test, and it would be wrong
silently -- the guard it feeds would simply stop reporting offenders.

So `factory.gitattrs` asks `git check-attr`. These tests exist to keep
it that way: the delegation is proven structurally (no git, no answer)
and behaviourally (our answer equals git's own, including on a later
rule that overrides an earlier broad one).
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import pytest

from factory import gitattrs

REPO_ROOT = Path(__file__).resolve().parents[3]


def _repo(tmp_path: Path, attributes: str) -> Path:
    subprocess.run(("git", "init", "-q", str(tmp_path)), check=True)
    (tmp_path / ".gitattributes").write_text(attributes, encoding="utf-8",
                                             newline="\n")
    return tmp_path


def _git_says_unset(repo: Path, rel: str) -> bool:
    """git's OWN answer, obtained independently of the module."""
    done = subprocess.run(("git", "check-attr", "text", "--", rel),
                          cwd=str(repo), capture_output=True, text=True)
    return done.stdout.strip().endswith(": unset")


# ---------------------------------------------------------------------
# the delegation itself
# ---------------------------------------------------------------------

def test_without_git_it_answers_nothing_rather_than_guessing(tmp_path,
                                                            monkeypatch):
    """STRUCTURAL PROOF OF DELEGATION.

    A module that parsed `.gitattributes` itself would still produce an
    answer with git unavailable. This one cannot, and the direction of
    its failure is the safe one: an empty exempt set means the CRLF
    guard treats everything as text and stays maximally strict.
    """
    repo = _repo(tmp_path, "* text=auto eol=lf\nkeep/** -text\n")
    (repo / "keep").mkdir()
    (repo / "keep" / "a.log").write_bytes(b"x\r\n")

    assert gitattrs.byte_preserved(repo, ["keep/a.log"]) == {"keep/a.log"}

    def _no_git(*a, **k):
        raise OSError("git is not available")

    monkeypatch.setattr(gitattrs.subprocess, "run", _no_git)
    assert gitattrs.byte_preserved(repo, ["keep/a.log"]) == set()


def test_our_answer_equals_gits_answer_path_for_path(tmp_path):
    """BEHAVIOURAL PROOF. Every path, compared against git directly."""
    repo = _repo(tmp_path, "\n".join((
        "* text=auto eol=lf",
        "keep/** -text",
        "keep/nested/*.txt text",          # a later, narrower override
        "*.bin -text",
        "docs/*.md text",
        "")))
    for rel in ("plain.py", "keep/a.log", "keep/nested/note.txt",
                "keep/nested/other.log", "asset.bin", "docs/readme.md"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_bytes(b"x\r\n")

    paths = ["plain.py", "keep/a.log", "keep/nested/note.txt",
             "keep/nested/other.log", "asset.bin", "docs/readme.md"]
    ours = gitattrs.byte_preserved(repo, paths)
    theirs = {rel for rel in paths if _git_says_unset(repo, rel)}
    assert ours == theirs, {"ours": sorted(ours), "git": sorted(theirs)}


# ---------------------------------------------------------------------
# 1 and 2 - the two classes the CRLF guard depends on
# ---------------------------------------------------------------------

def test_1_an_ordinary_text_path_is_subject_to_the_crlf_guard(tmp_path):
    repo = _repo(tmp_path, "* text=auto eol=lf\nkeep/** -text\n")
    (repo / "plain.py").write_bytes(b"x = 1\r\n")
    assert gitattrs.byte_preserved(repo, ["plain.py"]) == set()
    assert not gitattrs.is_byte_preserved(repo, "plain.py")


def test_2_a_minus_text_path_is_byte_preserved(tmp_path):
    repo = _repo(tmp_path, "* text=auto eol=lf\nkeep/** -text\n")
    (repo / "keep").mkdir()
    (repo / "keep" / "evidence.log").write_bytes(b"x\r\n")
    assert gitattrs.is_byte_preserved(repo, "keep/evidence.log")


# ---------------------------------------------------------------------
# 3 - a later, narrower rule overrides an earlier broad one
# ---------------------------------------------------------------------

def test_3_a_later_narrower_rule_overrides_an_earlier_broad_one(tmp_path):
    """LAST MATCH WINS, and we report what git reports.

    A substring check for "keep/** -text" in the file would call
    `keep/exception.txt` byte-preserved. Git does not, because the
    following line puts `text` back. This is the precedence case a
    hand-rolled parser gets wrong.
    """
    repo = _repo(tmp_path, "\n".join((
        "* text=auto eol=lf",
        "keep/** -text",
        "keep/exception.txt text",
        "")))
    (repo / "keep").mkdir()
    (repo / "keep" / "evidence.log").write_bytes(b"x\r\n")
    (repo / "keep" / "exception.txt").write_bytes(b"x\r\n")

    preserved = gitattrs.byte_preserved(
        repo, ["keep/evidence.log", "keep/exception.txt"])
    assert preserved == {"keep/evidence.log"}
    assert _git_says_unset(repo, "keep/evidence.log")
    assert not _git_says_unset(repo, "keep/exception.txt")


def test_3b_a_nested_gitattributes_file_is_honoured(tmp_path):
    """Per-directory files, which live nowhere near the root one."""
    repo = _repo(tmp_path, "* text=auto eol=lf\n")
    (repo / "sub").mkdir()
    (repo / "sub" / ".gitattributes").write_text("*.log -text\n",
                                                 encoding="utf-8",
                                                 newline="\n")
    (repo / "sub" / "a.log").write_bytes(b"x\r\n")
    (repo / "sub" / "a.txt").write_bytes(b"x\r\n")

    preserved = gitattrs.byte_preserved(repo, ["sub/a.log", "sub/a.txt"])
    assert preserved == {"sub/a.log"}


# ---------------------------------------------------------------------
# 4 - the commit-to-be is judged on the STAGED blob
# ---------------------------------------------------------------------

def test_4_index_bytes_are_the_ones_validated_not_head(tmp_path):
    """THE BUG THIS REPRODUCES, in miniature.

    A log is staged while `* text=auto eol=lf` still applies, so git
    normalises it into the index. The `-text` rule is added afterwards.
    HEAD knows nothing yet -- there is no commit -- and the WORKING TREE
    still holds the producer's CRLF, so a worktree-only check is green.
    The index is the only place the damage is visible before it lands.
    """
    repo = _repo(tmp_path, "* text=auto eol=lf\n")
    (repo / "audit").mkdir()
    body = b"pytest output\r\n1 passed\r\n"
    (repo / "audit" / "run.log").write_bytes(body)
    recorded = hashlib.sha256(body).hexdigest()

    subprocess.run(("git", "add", "-A"), cwd=str(repo), check=True)

    def staged() -> bytes:
        return subprocess.run(("git", "cat-file", "-p", ":audit/run.log"),
                              cwd=str(repo), capture_output=True).stdout

    assert hashlib.sha256((repo / "audit" / "run.log").read_bytes()
                          ).hexdigest() == recorded, "worktree is fine"
    assert hashlib.sha256(staged()).hexdigest() != recorded, (
        "the staged blob should already be normalised and wrong")

    # adding the rule alone does NOT fix the already-staged blob
    (repo / ".gitattributes").write_text("* text=auto eol=lf\naudit/** -text\n",
                                         encoding="utf-8", newline="\n")
    subprocess.run(("git", "add", ".gitattributes"), cwd=str(repo), check=True)
    assert hashlib.sha256(staged()).hexdigest() != recorded, (
        "adding the rule must not silently re-hash what is already staged")

    # only a forced re-hash does
    subprocess.run(("git", "add", "--renormalize", "-A"), cwd=str(repo),
                   check=True)
    assert hashlib.sha256(staged()).hexdigest() == recorded


# ---------------------------------------------------------------------
# 5 - removing the rule breaks evidence integrity
# ---------------------------------------------------------------------

def test_5_removing_the_audit_runs_rule_breaks_evidence_integrity(tmp_path):
    """`audit/runs/** -text` is load-bearing, proven by deleting it."""
    repo = _repo(tmp_path, "* text=auto eol=lf\naudit/runs/** -text\n")
    (repo / "audit" / "runs").mkdir(parents=True)
    body = b"pytest output\r\n1 passed\r\n"
    (repo / "audit" / "runs" / "r.log").write_bytes(body)
    recorded = hashlib.sha256(body).hexdigest()

    subprocess.run(("git", "add", "-A"), cwd=str(repo), check=True)

    def staged() -> str:
        blob = subprocess.run(
            ("git", "cat-file", "-p", ":audit/runs/r.log"),
            cwd=str(repo), capture_output=True).stdout
        return hashlib.sha256(blob).hexdigest()

    assert staged() == recorded, "with the rule, the record verifies"

    (repo / ".gitattributes").write_text("* text=auto eol=lf\n",
                                         encoding="utf-8", newline="\n")
    subprocess.run(("git", "add", "--renormalize", "-A"), cwd=str(repo),
                   check=True)
    assert staged() != recorded, (
        "without audit/runs/** -text the committed bytes stop matching the "
        "run record, and every run record becomes unverifiable off the "
        "machine that wrote it")


def test_5b_the_live_repo_still_carries_the_rule(tmp_path):
    """The real tree, not a fixture."""
    assert gitattrs.is_byte_preserved(
        REPO_ROOT, "audit/runs/loop-condition-map.log"), (
        "audit/runs/** -text is gone; committed run records can no longer "
        "verify their own logs after a checkout")
