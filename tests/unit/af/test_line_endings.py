"""AF-R14 / Z17 -- the working tree's line endings must match its declared state.

`.gitattributes` pins `* text=auto eol=lf`, because the factory's integrity
mechanism is the digest: a proposal declares `sha256 before`, the Lead compares
it against the live file, and applies only on a match. Twice on 2026-09-04 that
comparison reported drift on files that had not drifted -- they were LF in the
blob and CRLF in the working tree. A digest check that cries wolf teaches the
Lead to ignore digest checks, which is worse than the line endings.

WHY THIS GUARD DOES NOT USE `git status`
----------------------------------------
`git status` is not a reliable instrument for this. Git decides whether to
re-hash a file by comparing the index entry's cached stat (size + mtime) with
the file on disk. Once anything primes that cache against the drifted bytes,
`git status` reports CLEAN while the working tree genuinely differs from the
blob. That state is measured, reproduced and documented in
`docs/r14/ZYVRAX-LINE-ENDINGS.md`; it is live right now on eight `-text` files
under `vendor/blender-mcp/**`.

So this guard compares WORKING-TREE BYTES against BLOB BYTES itself, via
`git cat-file`, and never asks git whether it thinks the file is modified.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from factory import gitattrs

REPO_ROOT = Path(__file__).resolve().parents[3]

# WHICH PATHS ARE `-text` IS ASKED OF GIT, NOT RESTATED HERE.
#
# This was a hand-maintained tuple -- `vendor/blender-mcp/` and
# `blender_scripts/builder/v2/data/` -- kept in step with `.gitattributes` by
# memory alone. It drifted the first time somebody added a rule: committing
# run records under `audit/runs/`, whose `log_sha256` binds the exact bytes the
# producer wrote, needs `audit/runs/** -text`, and adding it there while
# leaving this tuple alone turned nine evidence files into CRLF offenders. The
# policy was correct in one file and absent from the other.
#
# `factory.gitattrs` resolves the real rules through `git check-attr`, so there
# is now one source of truth and a new `-text` rule cannot be half-applied.
# Their blobs may legitimately contain CRLF, so the CRLF rule does not apply --
# but blob equality still does, and for them git cannot self-heal a mismatch.


# ---------------------------------------------------------------------------
# the helper the Lead asked for: is this drift, or is it only line endings?
# ---------------------------------------------------------------------------

IDENTICAL = "identical"
LINE_ENDINGS_ONLY = "line-endings-only"
CONTENT_DRIFT = "content-drift"


def _to_lf(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def classify_mismatch(actual: bytes, expected: bytes) -> str:
    """Why do these two byte strings differ?

    `IDENTICAL`          -- they do not.
    `LINE_ENDINGS_ONLY`  -- they agree once CRLF and lone CR are folded to LF.
                            A `sha256 before` miss of this class is NOT drift;
                            the file's content is intact and the proposal may
                            proceed against the normalised form.
    `CONTENT_DRIFT`      -- somebody changed the file. Do not apply.
    """
    if actual == expected:
        return IDENTICAL
    if _to_lf(actual) == _to_lf(expected):
        return LINE_ENDINGS_ONLY
    return CONTENT_DRIFT


def explain_digest_miss(path: Path, expected_sha256: str) -> dict:
    """Diagnose a proposal's `sha256 before` miss on a real file.

    Returns the verdict plus both digests, so the Lead can tell a file that
    drifted from a file that was merely rewritten with the wrong newline. The
    `normalised_sha256` is the digest of the LF form -- the value a proposal
    should have recorded.
    """
    raw = path.read_bytes()
    raw_sha = hashlib.sha256(raw).hexdigest()
    norm_sha = hashlib.sha256(_to_lf(raw)).hexdigest()
    if raw_sha == expected_sha256:
        verdict = IDENTICAL
    elif norm_sha == expected_sha256:
        verdict = LINE_ENDINGS_ONLY
    else:
        verdict = CONTENT_DRIFT
    return {
        "path": str(path),
        "verdict": verdict,
        "expected_sha256": expected_sha256,
        "raw_sha256": raw_sha,
        "normalised_sha256": norm_sha,
        "worktree_has_crlf": b"\r\n" in raw,
    }


# ---------------------------------------------------------------------------
# the tree scan
# ---------------------------------------------------------------------------

def _git(*args: str) -> bytes:
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "--no-optional-locks", *args],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "git " + " ".join(args) + f" failed rc={proc.returncode}: "
            + proc.stderr.decode("utf-8", "replace")[:400]
        )
    return proc.stdout


def _tracked_files() -> list[str]:
    return [f.decode("utf-8") for f in _git("ls-files", "-z").split(b"\x00") if f]


_BYTE_PRESERVED: set | None = None


def _byte_preserved() -> set:
    """Resolved ONCE per session -- one git process for the whole tree."""
    global _BYTE_PRESERVED
    if _BYTE_PRESERVED is None:
        _BYTE_PRESERVED = gitattrs.byte_preserved(REPO_ROOT, _tracked_files())
    return _BYTE_PRESERVED


def _is_exempt(rel: str) -> bool:
    return rel in _byte_preserved()


def _looks_binary(data: bytes) -> bool:
    # git's own heuristic: a NUL in the first 8000 bytes means "not text".
    return b"\x00" in data[:8000]


@pytest.fixture(scope="module")
def worktree_bytes() -> dict:
    out = {}
    for rel in _tracked_files():
        try:
            out[rel] = (REPO_ROOT / rel).read_bytes()
        except OSError:
            continue          # sparse checkout / absent: not this guard's business
    return out


def test_no_tracked_text_file_carries_crlf_in_the_working_tree(worktree_bytes):
    """The declared state is LF. A tracked text file with CRLF has drifted.

    `git status` will not tell you about this once the stat cache is primed,
    and a `sha256 before` comparison against such a file reports drift where
    there is none.
    """
    offenders = sorted(
        rel
        for rel, data in worktree_bytes.items()
        if not _is_exempt(rel) and not _looks_binary(data) and b"\r\n" in data
    )
    assert offenders == [], (
        f"{len(offenders)} tracked text file(s) carry CRLF in a working tree "
        "whose .gitattributes pins '* text=auto eol=lf'.\n"
        "These make every sha256-before comparison miss.\n"
        "Repair with:  rm <path> && git checkout -- <path>\n"
        "`git checkout --` ALONE IS NOT ENOUGH once the index stat cache has "
        "been primed against the drifted bytes: git believes the file is up to "
        "date and silently skips it. Measured both ways -- see "
        "docs/r14/ZYVRAX-LINE-ENDINGS.md.\n"
        "Then fix the writer -- Path.write_text() emits CRLF on Windows unless "
        'it is passed newline="\\n".\n'
        + "\n".join("  " + rel for rel in offenders[:40])
    )


def test_the_verbatim_trees_still_match_their_blobs(worktree_bytes):
    """`-text` files are the dangerous class: git will not normalise them.

    For a `text=auto` file a CRLF working tree still hashes to the LF blob, so
    the commit is safe even while the bytes on disk are wrong. For a `-text`
    file there is no filter, so a CRLF working tree is a genuine content
    difference -- and because the index stat cache masks it, `git status`
    reports clean. `git checkout --` will NOT repair it, for the same reason.
    """
    mismatched = {}
    for rel, data in worktree_bytes.items():
        if not _is_exempt(rel):
            continue
        # THE INDEX, NOT HEAD. `:rel` is the blob the next commit will
        # contain, and for an unmodified file it IS the HEAD blob -- so
        # in steady state this asks exactly what it asked before. During
        # a change it asks earlier: a `-text` rule added AFTER a file was
        # staged leaves a normalised blob in the index, and reading HEAD
        # cannot see that until it has already been committed. That is
        # the defect this file was repaired for, and HEAD would have let
        # it land.
        blob = _git("cat-file", "blob", ":" + rel)
        if data != blob:
            mismatched[rel] = classify_mismatch(data, blob)
    assert mismatched == {}, (
        f"{len(mismatched)} file(s) in a `-text` tree differ from the blob "
        "staged for them. "
        "blob. `.gitattributes` exempts these trees precisely because their "
        "bytes are hash-verified (vendor MANIFEST, canonical production base), "
        "so this is real content drift that git cannot self-heal.\n"
        "`git status` reports these CLEAN and `git checkout --` is a no-op on "
        "them -- the index stat cache already matches the drifted file.\n"
        "Repair each one with:  rm <path> && git checkout -- <path>\n"
        + "\n".join(f"  {rel}: {why}" for rel, why in sorted(mismatched.items()))
    )


# ---------------------------------------------------------------------------
# negative controls -- a guard that has never failed has never been tested
# ---------------------------------------------------------------------------

def test_the_crlf_rule_fires_on_a_planted_offender():
    """Drive the CRLF rule to failure on synthetic bytes."""
    clean = {"a.py": b"one\ntwo\n", "img.png": b"\x00\r\nblob"}
    drifted = dict(clean)
    drifted["b.py"] = b"one\r\ntwo\r\n"

    def offenders(tree):
        return sorted(
            rel for rel, d in tree.items()
            if not _is_exempt(rel) and not _looks_binary(d) and b"\r\n" in d
        )

    assert offenders(clean) == [], "a clean tree must not trip the rule"
    assert offenders(drifted) == ["b.py"], "the rule must catch a CRLF text file"


def test_the_blob_equality_rule_fires_on_a_planted_exempt_offender():
    """Drive the `-text` rule to failure: LF blob, CRLF on disk."""
    blob = b'{"pypi_wheel_sha256": "4f34"}\n'
    on_disk = blob.replace(b"\n", b"\r\n")
    assert on_disk != blob
    assert classify_mismatch(on_disk, blob) == LINE_ENDINGS_ONLY


def test_a_binary_file_containing_crlf_is_not_an_offender():
    """51 PNGs and JPEGs in this repo contain the byte pair. They are not drift."""
    png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
    assert _looks_binary(png)
    assert b"\r\n" in png


def test_an_exempt_path_is_allowed_to_be_crlf():
    """The `-text` trees are stored verbatim; 14 canonical JSONs are CRLF in
    the blob itself and must never be 'fixed'."""
    assert _is_exempt("blender_scripts/builder/v2/data/feline/cranium.json")
    assert _is_exempt("vendor/blender-mcp/MANIFEST.json")
    assert not _is_exempt("tests/unit/motion/test_envelope_matrix.py")


@pytest.mark.parametrize("actual,expected,verdict", [
    (b"a\nb\n", b"a\nb\n", IDENTICAL),
    (b"a\r\nb\r\n", b"a\nb\n", LINE_ENDINGS_ONLY),
    (b"a\nb\n", b"a\r\nb\r\n", LINE_ENDINGS_ONLY),
    (b"a\rb\r", b"a\nb\n", LINE_ENDINGS_ONLY),
    (b"a\nB\n", b"a\nb\n", CONTENT_DRIFT),
    (b"a\r\nb\r\nc\n", b"a\nb\n", CONTENT_DRIFT),
    (b"a\nb", b"a\nb\n", CONTENT_DRIFT),
])
def test_classify_mismatch_separates_drift_from_line_endings(actual, expected, verdict):
    """Including the two cases that matter most: a dropped trailing newline and
    an added line are CONTENT_DRIFT, not line endings, even though a naive
    CRLF-tolerant comparison would wave them through."""
    assert classify_mismatch(actual, expected) == verdict


def test_explain_digest_miss_names_a_line_ending_miss_as_such(tmp_path):
    """The Lead's actual failure mode, reproduced end to end."""
    lf = b"def solve():\n    return 1\n"
    recorded = hashlib.sha256(lf).hexdigest()      # digest taken from the LF form

    drifted = tmp_path / "c19_thumb_solver.py"
    drifted.write_bytes(lf.replace(b"\n", b"\r\n"))   # a writer emits CRLF

    verdict = explain_digest_miss(drifted, recorded)
    assert verdict["verdict"] == LINE_ENDINGS_ONLY
    assert verdict["worktree_has_crlf"] is True
    assert verdict["raw_sha256"] != recorded
    assert verdict["normalised_sha256"] == recorded


def test_explain_digest_miss_still_reports_real_drift(tmp_path):
    """The negative control: the helper must not launder an actual edit."""
    recorded = hashlib.sha256(b"def solve():\n    return 1\n").hexdigest()
    edited = tmp_path / "c19_thumb_solver.py"
    edited.write_bytes(b"def solve():\r\n    return 2\r\n")   # CRLF *and* a real change

    verdict = explain_digest_miss(edited, recorded)
    assert verdict["verdict"] == CONTENT_DRIFT
    assert verdict["normalised_sha256"] != recorded


#: The trees whose bytes are hash-verified and must stay verbatim. Named,
#: because losing one silently is the failure this whole module guards.
#: The MEMBERSHIP TEST is git's, not a prefix match on this tuple -- these
#: are sentinels, not the policy.
BYTE_PRESERVED_SENTINELS = (
    "vendor/blender-mcp/MANIFEST.json",
    "blender_scripts/builder/v2/data/feline/cranium.json",
    "audit/runs/loop-condition-map.log",
)


def test_gitattributes_still_pins_lf_and_still_exempts_the_hashed_trees():
    """If this ever stops being true the guard above is measuring nothing.

    Asserted through `git check-attr`, so it answers "does git actually
    treat this path as verbatim" rather than "does a substring appear in
    .gitattributes". A rule that is present but overridden later in the
    file would pass the substring form and fail this one.
    """
    attrs = (REPO_ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "* text=auto eol=lf" in attrs

    preserved = gitattrs.byte_preserved(REPO_ROOT, BYTE_PRESERVED_SENTINELS)
    missing = [rel for rel in BYTE_PRESERVED_SENTINELS if rel not in preserved]
    assert missing == [], (
        f"{missing} lost their -text exemption. Their bytes are bound by a "
        f"sha256 somewhere -- a vendor MANIFEST, the canonical production "
        f"base, or a run record -- and git will now rewrite their line "
        f"endings on checkout.")


def test_an_ordinary_tracked_text_file_is_not_exempt():
    """The exemption must be narrow. If everything were byte-preserved
    the CRLF guard would pass by excusing the whole tree."""
    ordinary = ("factory/supervisor/census.py", "tools/af/runner.py")
    preserved = gitattrs.byte_preserved(REPO_ROOT, ordinary)
    assert preserved == set(), f"{sorted(preserved)} are exempt from eol=lf"


def test_a_crlf_text_file_is_reported_and_a_verbatim_one_is_not(tmp_path):
    """The guard's two halves, exercised on a real throwaway repo.

    Without this, "no offenders" could mean the rule works or that
    `_is_exempt` had started returning True for everything -- and the
    second is exactly how this module broke: a `-text` rule was added to
    .gitattributes and the guard's own hand-kept prefix list was not
    updated, so nine evidence files became offenders. One source of
    truth is now asserted, not assumed.
    """
    subprocess.run(("git", "init", "-q", str(tmp_path)), check=True)
    (tmp_path / ".gitattributes").write_text(
        "* text=auto eol=lf\nkeep/** -text\n", encoding="utf-8", newline="\n")
    (tmp_path / "keep").mkdir()
    (tmp_path / "plain.txt").write_bytes(b"a\r\nb\r\n")
    (tmp_path / "keep" / "evidence.log").write_bytes(b"a\r\nb\r\n")
    subprocess.run(("git", "add", "-A"), cwd=str(tmp_path), check=True)

    preserved = gitattrs.byte_preserved(
        tmp_path, ["plain.txt", "keep/evidence.log"])
    assert preserved == {"keep/evidence.log"}

    offenders = sorted(
        rel for rel in ("plain.txt", "keep/evidence.log")
        if rel not in preserved
        and b"\r\n" in (tmp_path / rel).read_bytes())
    assert offenders == ["plain.txt"], offenders


def test_dropping_the_rule_would_break_the_run_record_chain(tmp_path):
    """WHY `audit/runs/** -text` MAY NOT SIMPLY BE DELETED.

    A run record binds `log_sha256` to the bytes the producer wrote. If
    the log is eol-filtered on checkout, the record verifies on the
    machine that made it and nowhere else -- a false green of exactly
    the kind runner.py exists to refuse. This reproduces both outcomes
    in a throwaway repo rather than asserting the danger in prose.
    """
    subprocess.run(("git", "init", "-q", str(tmp_path)), check=True)
    body = b"pytest output\r\n1 passed\r\n"
    recorded = hashlib.sha256(body).hexdigest()

    (tmp_path / "audit").mkdir()
    (tmp_path / "audit" / "run.log").write_bytes(body)

    # WITHOUT the -text rule: git normalises, and the blob no longer
    # hashes to what the record captured.
    (tmp_path / ".gitattributes").write_text(
        "* text=auto eol=lf\n", encoding="utf-8", newline="\n")
    subprocess.run(("git", "add", "-A"), cwd=str(tmp_path), check=True)
    blob = subprocess.run(("git", "cat-file", "-p", ":audit/run.log"),
                          cwd=str(tmp_path), capture_output=True).stdout
    assert hashlib.sha256(blob).hexdigest() != recorded, (
        "expected eol=lf to rewrite the log and break the digest")

    # WITH it: the committed bytes are the producer's bytes.
    (tmp_path / ".gitattributes").write_text(
        "* text=auto eol=lf\naudit/** -text\n", encoding="utf-8",
        newline="\n")
    subprocess.run(("git", "add", "--renormalize", "-A"), cwd=str(tmp_path),
                   check=True)
    blob = subprocess.run(("git", "cat-file", "-p", ":audit/run.log"),
                          cwd=str(tmp_path), capture_output=True).stdout
    assert hashlib.sha256(blob).hexdigest() == recorded


def test_committed_run_logs_hash_to_what_a_checkout_would_give():
    """THE ONE THAT WOULD HAVE CAUGHT IT.

    tests/unit/test_run_record_integrity.py hashes the WORKING TREE file,
    which passes on the machine that wrote it whatever git stored. This
    hashes the STAGED BLOB -- what any other checkout receives once this
    lands. When the `-text` rule was added but the already-staged logs
    were never re-hashed, the working-tree test stayed green and this
    one failed, naming every log whose committed bytes would not verify.
    """
    records = sorted((REPO_ROOT / "audit" / "runs").glob("*.record.json"))
    if not records:
        pytest.skip("no committed run records yet")

    mismatched = {}
    for record_path in records:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        rel = record["log_path"].replace("\\", "/")
        blob = subprocess.run(("git", "cat-file", "-p", f":{rel}"),
                              cwd=str(REPO_ROOT), capture_output=True)
        if blob.returncode != 0:
            continue                      # not committed yet
        got = hashlib.sha256(blob.stdout).hexdigest()
        if got != record["log_sha256"]:
            mismatched[rel] = {"blob": got, "record": record["log_sha256"]}

    assert mismatched == {}, {
        "logs_whose_committed_bytes_do_not_match_their_record": mismatched,
        "what_to_do": (
            "git stored different bytes than the producer wrote -- almost "
            "always because the log was staged BEFORE its `-text` rule "
            "existed and the index stat cache made the re-add a no-op. "
            "Repair with `git add --renormalize audit/runs/`."),
    }
