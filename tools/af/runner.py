"""Run a producer, and report the producer's exit code.

THE DEFECT THIS CLOSES, quoted from the lane that hit it. AF-F1 Lane C
recorded, in its own findings, against itself:

    "The background wrapper reported 'exited with code 0' for that run
    while pytest had reported 2 failed. The command was piped through
    tail, so the shell reported TAIL's exit status, not pytest's."

That is the whole bug. In every POSIX shell, `a | b` exits with b's
status. `pytest | tail` is therefore a command that reports SUCCESS
whenever `tail` can write its output, which is always. The pipe was
added to keep a long log readable, and it converted a failing
certification run into a green one. The lane caught it only because it
also read the summary line by eye and refused to record a number it had
not measured; nothing in the machinery would have.

`pytest -q | tail -5` is not a rare idiom in this repository's history.
It is how a long suite gets read. So the fix cannot be "stop doing
that" -- it has to be a runner that makes the readable-log case and the
true-exit-code case the SAME case.

HOW. The producer's stdout and stderr go to a FILE, not a pipe. The
file is then read and the tail printed. Nothing is ever piped, so
nothing downstream can supply a status, and `main` exits with exactly
the producer's returncode. Reading the log is a separate step that
happens after the producer has already been waited on.

THIS IS NOT PYTEST-SPECIFIC. It records any subprocess: a pytest run, a
Blender build, a Unity batch-mode invocation, a certification verb. The
record is the same shape for all of them, which is what makes a run
comparable to the one before it.

WHAT IS RECORDED, and why each field. `command` and `exit_code` are the
claim. `started_at`/`finished_at` bound when the claim was true.
`git_sha` and `git_status_porcelain` say WHICH TREE was tested -- a
green run against a dirty tree is not a green run against a commit, and
this repository has already paid for a certificate that could not name
what it certified. `log_path` and `log_sha256` make the output
tamper-evident. `candidate` and `generation` are optional and are what
tie a run to the thing it was certifying.

A run that was never executed has no exit code, and this module refuses
to invent one: a launch failure records `exit_code: null` with
`outcome: LAUNCH_FAILED`. An unmeasured exit is not a zero.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from factory.gitenv import git_env

SCHEMA_VERSION = "af-run-record/1"
JOURNAL_SCHEMA = "af-run-owner-journal/1"

#: `main` exits with this when `--exclusive` refuses before spawning.
#: Distinct from every producer status and from 70 (unmeasured), so a
#: gate can tell "the producer failed" from "nothing ran".
EXCLUSIVE_REFUSED_EXIT = 75

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

PASSED = "PASSED"
FAILED = "FAILED"
EXPECTED_RED = "EXPECTED_RED"
LAUNCH_FAILED = "LAUNCH_FAILED"
TIMED_OUT = "TIMED_OUT"


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git(repo_root: Path, *args: str) -> str:
    try:
        done = subprocess.run(("git", *args), cwd=str(repo_root),
                              capture_output=True, text=True, timeout=30,
                              env=git_env())
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()



# ---------------------------------------------------------------------
# KNOWN-RED DIFF
#
# A suite that fails 54 nodes every time teaches you to ignore red, and
# an ignored red is where the 55th hides. `audit/r14-failure-triage.md`
# was written because nobody could tell, by eye, whether a red run was
# the usual red -- and the triage that produced it cost six full runs.
#
# So the baseline is PINNED and the runner diffs against it. Three
# outcomes, and only one of them is a regression:
#
#   still_red  -- in the baseline and still failing. Expected.
#   new        -- failing and NOT in the baseline. A REGRESSION, and the
#                 only thing that makes a diffed run FAILED.
#   fixed      -- in the baseline and no longer failing. Reported, never
#                 silently dropped: a node that stops failing must be
#                 removed from the baseline deliberately, by a human,
#                 or the next real failure of it reads as expected.
#
# PINNING IS NOT FIXING. Every node in the baseline is a real failure
# classified PRE_EXISTING against a named base commit. This makes them
# visible as a set; it does not forgive them.
# ---------------------------------------------------------------------

#: pytest's short summary lines: "FAILED path::test - reason", "ERROR
#: path::test". The node id ends at the first " - " that is NOT inside a
#: parametrize bracket, which is where pytest puts the reason. A parameter
#: id may contain spaces ("test_x[a b]") and even " - "; a pattern that stops
#: at the first whitespace silently dropped every such node (22
#: `test_must_fail__*` nodes went unclassified in the 2026-10-17 triage).
_SUMMARY_HEAD_RE = re.compile(r"^(FAILED|ERROR)\s+(\S.*)$")


def _split_summary_nodeid(rest: str) -> str:
    """The node id at the start of `rest` (the text after FAILED/ERROR)."""
    depth = 0
    for i, ch in enumerate(rest):
        if ch == "[":
            depth += 1
        elif ch == "]" and depth:
            depth -= 1
        elif depth == 0 and rest.startswith(" - ", i):
            return rest[:i].rstrip()
    return rest.rstrip()


def parse_pytest_failures(log_path: Path | str) -> dict[str, str]:
    """Node ids pytest reported FAILED or ERROR, from its own summary.

    Read from the SHORT TEST SUMMARY, not from a count and not from an
    exit code: the count says how many and the exit code says whether,
    and neither says WHICH. Returns `{nodeid: outcome}`.
    """
    path = Path(log_path)
    if not path.is_file():
        return {}
    found: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8",
                               errors="replace").splitlines():
        match = _SUMMARY_HEAD_RE.match(line.strip())
        if match:
            outcome, nodeid = match.group(1), _split_summary_nodeid(match.group(2))
            # ERROR lines can name a file with no ::test when collection
            # itself failed; that is a real node id and is kept.
            found.setdefault(nodeid.replace("\\", "/"), outcome)
    return found


def load_known_red(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def diff_known_red(observed: dict[str, str],
                   baseline: dict[str, Any],
                   scope: str = "full") -> dict[str, Any]:
    """Classify one run's failures against the pinned baseline.

    `scope` IS NOT COSMETIC. "fixed" means a pinned node ran and did not
    fail, and a SUBSET run did not run most of them -- so on a subset
    every un-run node looks fixed, and a baseline trimmed on that
    reading would forgive 50 real failures at once. That is the exact
    false-green shape this repository keeps paying for, so a subset run
    refuses to compute `fixed` at all. `new` stays meaningful in both
    scopes: a node that failed is a node that ran.
    """
    pinned = {n["nodeid"]: n for n in baseline.get("nodes", [])}
    seen = set(observed)
    new = sorted(seen - set(pinned))
    still = sorted(seen & set(pinned))
    if scope == "full":
        fixed = sorted(set(pinned) - seen)
        fixed_why = None
    else:
        fixed = []
        fixed_why = ("not determinable from a subset run: a pinned node "
                     "that did not run is indistinguishable from one "
                     "that passed. Re-run with --known-red-scope full "
                     "before removing anything from the baseline.")
    return {
        "scope": scope,
        "fixed_undeterminable_why": fixed_why,
        "baseline_schema": baseline.get("schema"),
        "baseline_measured_at": baseline.get("measured_at_commit"),
        "baseline_size": len(pinned),
        "observed_failures": len(seen),
        "new_failures": [{"nodeid": n, "outcome": observed[n]} for n in new],
        "fixed_since_baseline": fixed,
        "still_red": still,
        "regression": bool(new),
        "verdict": ("REGRESSION -- "
                    f"{len(new)} node(s) fail that the baseline does not "
                    f"pin" if new else
                    f"no regression -- {len(still)} of "
                    f"{len(pinned)} pinned nodes still red, "
                    f"{len(fixed)} fixed"),
    }


def run(command: Sequence[str],
        *,
        repo_root: Path | str = REPO_ROOT,
        log_path: Path | str,
        cwd: Path | str | None = None,
        env: dict[str, str] | None = None,
        timeout: float | None = None,
        candidate: str | None = None,
        generation: str | None = None,
        label: str | None = None,
        expect_output: Sequence[str] | None = None,
        known_red: Path | str | None = None,
        known_red_scope: str = "full") -> dict[str, Any]:
    """Execute one producer and return its run record.

    The producer's output is written to `log_path` by the operating
    system, never piped through another process. There is consequently
    no downstream command whose status could be mistaken for the
    producer's.

    SOME PRODUCERS LIE ABOUT THEIR OWN EXIT CODE, AND THIS ONE IS
    MEASURED. `blender --background --python X` exits **0** when X
    raises an uncaught exception — verified on the pinned 4.5.12 with a
    script whose entire body is `raise TypeError(...)`. A probe that
    crashed and wrote nothing was therefore recorded here as
    `exit_code: 0, outcome: PASSED`. This module was correct: it
    faithfully reported the status it was handed, and the status was a
    lie.

    `expect_output` is the guard. Name the files a successful run must
    produce, and a run that exits 0 without producing them becomes
    FAILED, with `missing_expected_output` naming which. It cannot see
    through every lie, but it catches the one that matters — a process
    claiming success having done nothing.

    Opt-in, because only the caller knows what its producer owes. A run
    with no declared outputs behaves exactly as before.
    """
    repo_root = Path(repo_root)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = list(command)

    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "label": label,
        "command": command,
        "cwd": str(Path(cwd) if cwd else repo_root),
        "candidate": candidate,
        "generation": generation,
        "git_sha": _git(repo_root, "rev-parse", "HEAD"),
        "git_branch": _git(repo_root, "rev-parse", "--abbrev-ref", "HEAD"),
        "git_status_porcelain": _git(repo_root, "status", "--porcelain"),
        "started_at": _utc(),
        "finished_at": None,
        "duration_seconds": None,
        "exit_code": None,
        "outcome": None,
        "log_path": str(log_path),
        "log_sha256": None,
        "log_bytes": None,
    }

    run_env = dict(os.environ)
    if env:
        run_env.update(env)

    started = datetime.now(timezone.utc)
    try:
        with open(log_path, "wb") as sink:
            completed = subprocess.run(
                command,
                cwd=str(Path(cwd) if cwd else repo_root),
                stdout=sink,
                stderr=subprocess.STDOUT,
                env=run_env,
                timeout=timeout,
            )
        record["exit_code"] = completed.returncode
        record["outcome"] = PASSED if completed.returncode == 0 else FAILED
    except subprocess.TimeoutExpired:
        record["outcome"] = TIMED_OUT
        record["exit_code"] = None
    except (OSError, ValueError) as exc:
        record["outcome"] = LAUNCH_FAILED
        record["exit_code"] = None
        record["launch_error"] = str(exc)

    # A zero exit that produced nothing is not a pass. Evaluated AFTER the
    # exit code so the record shows both what the process claimed and
    # whether it delivered.
    if expect_output:
        missing = [
            str(p) for p in expect_output
            if not (Path(p) if Path(p).is_absolute() else repo_root / p).exists()
        ]
        record["expected_output"] = [str(p) for p in expect_output]
        record["missing_expected_output"] = missing
        if missing and record["outcome"] == PASSED:
            record["outcome"] = FAILED
            record["outcome_why"] = (
                "the producer exited 0 but did not write "
                + ", ".join(missing)
                + " — a zero exit that produced nothing is not a pass")

    # THE DIFF IS EVIDENCE, SO IT RUNS EVEN WHEN THE PRODUCER PASSED.
    # A green run against a baseline of 54 reds is not a green run; it
    # is 54 nodes that quietly started passing, and that needs saying
    # out loud before somebody trusts the baseline again.
    if known_red is not None:
        try:
            baseline = load_known_red(known_red)
        except (OSError, ValueError) as exc:
            record["known_red"] = {
                "error": f"{type(exc).__name__}: {exc}",
                "baseline_path": str(known_red)}
        else:
            observed = parse_pytest_failures(log_path)
            diff = diff_known_red(observed, baseline,
                                  scope=known_red_scope)
            diff["baseline_path"] = str(known_red)
            record["known_red"] = diff
            # A producer that failed ONLY the pinned nodes is not a
            # regression, and saying FAILED there is how a standing red
            # stops being read. It is still not PASSED -- tests did
            # fail -- so it gets its own word.
            if record["outcome"] == FAILED and not diff["regression"]                     and observed:
                record["outcome"] = EXPECTED_RED
                record["outcome_why"] = diff["verdict"]
            elif diff["regression"]:
                record["outcome"] = FAILED
                record["outcome_why"] = diff["verdict"]

    finished = datetime.now(timezone.utc)
    record["finished_at"] = finished.strftime("%Y-%m-%dT%H:%M:%SZ")
    record["duration_seconds"] = round(
        (finished - started).total_seconds(), 3)
    if log_path.is_file():
        record["log_sha256"] = _sha256_file(log_path)
        record["log_bytes"] = log_path.stat().st_size
    return record


# ---------------------------------------------------------------------
# EXCLUSIVE MODE -- immutable run evidence, opt in.
#
# A run record is evidence, and evidence that can be overwritten by the
# next run is evidence nobody can rehash later. In exclusive mode the
# exact normalized log/record pair is CLAIMED through a sibling owner
# journal created O_EXCL, both files are created without replacement,
# the record binds argv, cwd, source commit, owner token and expected
# outputs, and a completed record is never written again. The ONE
# resumable case is a transaction whose journal says INCOMPLETE and
# whose owner token the caller presents back; a foreign journal, a
# finished record, or a second contender refuses before anything spawns.
#
# The parent directory is not the claim target: other immutable stage
# evidence may already live beside the pair. Higher-level status verbs,
# not runner path guessing, decide whether a completed run is reusable.
# ---------------------------------------------------------------------

class ExclusiveRunRefused(RuntimeError):
    """Refused before spawning. Nothing was written, nothing ran."""


@dataclass(frozen=True, slots=True)
class ExclusiveClaim:
    journal_path: Path
    log_path: Path
    record_path: Path
    owner_token: str
    resumed: bool


def _normalize(path: Path | str) -> Path:
    """Absolute, with the caller's spelling kept for display."""
    return Path(os.path.abspath(str(path)))


def _same_path(a, b) -> bool:
    return os.path.normcase(str(_normalize(a))) == os.path.normcase(
        str(_normalize(b)))


def owner_journal_path(log_path: Path | str, record_path: Path | str) -> Path:
    """Derived from the exact normalized pair (case-folded on this
    platform), so two different pairs in one directory own two different
    journals and one pair spelled two ways owns one."""
    log_n = _normalize(log_path)
    rec_n = _normalize(record_path)
    key = hashlib.sha256(
        (os.path.normcase(str(log_n)) + "\n" + os.path.normcase(str(rec_n)))
        .encode("utf-8")).hexdigest()[:16]
    return rec_n.parent / f"{rec_n.name}.owner-{key}.json"


def _new_owner_token() -> str:
    return f"{socket.gethostname()}:{os.getpid()}:{os.urandom(8).hex()}"


def _write_exclusive_bytes(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                 | getattr(os, "O_BINARY", 0), 0o644)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _journal_bytes(doc: dict) -> bytes:
    return (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _preserve_attempt(path: Path) -> Path | None:
    """Move a partial file aside under a fresh name. Never deletes."""
    if not path.exists():
        return None
    n = 1
    while True:
        aside = path.with_name(f"{path.name}.attempt-{n}")
        if not aside.exists():
            os.rename(path, aside)
            return aside
        n += 1


def claim_exclusive(command: Sequence[str], *, log_path: Path | str,
                    record_path: Path | str, repo_root: Path | str = REPO_ROOT,
                    cwd: Path | str | None = None,
                    expect_output: Sequence[str] | None = None,
                    resume_owner_token: str | None = None) -> ExclusiveClaim:
    """Claim the pair, or refuse. Spawns nothing."""
    log_path = _normalize(log_path)
    record_path = _normalize(record_path)
    journal = owner_journal_path(log_path, record_path)
    command = [str(c) for c in command]
    cwd_text = str(_normalize(cwd) if cwd else _normalize(repo_root))
    expected = [str(p) for p in (expect_output or [])]

    if record_path.exists():
        raise ExclusiveRunRefused(
            f"a run record already exists at {record_path}; a completed "
            f"record is never overwritten. Retry into a fresh namespace.")

    if journal.exists():
        try:
            doc = json.loads(journal.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ExclusiveRunRefused(
                f"owner journal {journal} is unreadable: {exc}") from exc
        if doc.get("schema") != JOURNAL_SCHEMA:
            raise ExclusiveRunRefused(
                f"owner journal {journal} carries schema {doc.get('schema')!r}")
        if doc.get("status") == "COMPLETE":
            raise ExclusiveRunRefused(
                f"the transaction at {journal} is complete; its record is "
                f"immutable and nothing may launch against it again")
        if not resume_owner_token or doc.get("owner_token") != resume_owner_token:
            raise ExclusiveRunRefused(
                f"{journal} is owned by another transaction "
                f"({doc.get('owner_token')!r}); a foreign owner journal is "
                f"never resumed and never replaced")
        if doc.get("command") != command:
            raise ExclusiveRunRefused(
                f"the owned transaction at {journal} binds a different argv; "
                f"a resume must repeat the exact command")
        if doc.get("cwd") != cwd_text or doc.get("expected_output") != expected:
            raise ExclusiveRunRefused(
                f"the owned transaction at {journal} binds a different cwd "
                f"or expected-output set")
        if not _same_path(doc.get("log_path", ""), log_path) or \
                not _same_path(doc.get("record_path", ""), record_path):
            raise ExclusiveRunRefused(
                f"the owned transaction at {journal} names a different "
                f"log/record pair")
        aside = _preserve_attempt(log_path)
        doc.setdefault("attempts_preserved", [])
        if aside is not None:
            doc["attempts_preserved"].append(str(aside))
        doc["resumed_at"] = _utc()
        doc["resumed_by_pid"] = os.getpid()
        tmp = journal.with_name(journal.name + ".resume")
        _write_exclusive_bytes(tmp, _journal_bytes(doc))
        os.replace(tmp, journal)
        _write_exclusive_bytes(log_path, b"")
        return ExclusiveClaim(journal, log_path, record_path,
                              resume_owner_token, True)

    if log_path.exists():
        raise ExclusiveRunRefused(
            f"a log already exists at {log_path} and no owned transaction "
            f"claims it; exclusive mode never replaces a log")

    token = _new_owner_token()
    journal.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema": JOURNAL_SCHEMA,
        "status": "INCOMPLETE",
        "owner_token": token,
        "claimed_at": _utc(),
        "claimed_by_pid": os.getpid(),
        "log_path": str(log_path),
        "record_path": str(record_path),
        "command": command,
        "cwd": cwd_text,
        "expected_output": expected,
        "git_sha": _git(Path(repo_root), "rev-parse", "HEAD"),
    }
    try:
        _write_exclusive_bytes(journal, _journal_bytes(doc))
    except FileExistsError:
        raise ExclusiveRunRefused(
            f"another contender claimed {journal} first; only one "
            f"transaction may own a log/record pair") from None
    try:
        _write_exclusive_bytes(log_path, b"")
    except FileExistsError:
        raise ExclusiveRunRefused(
            f"the log {log_path} appeared after the claim; refusing rather "
            f"than replacing it") from None
    return ExclusiveClaim(journal, log_path, record_path, token, False)


def run_exclusive(command: Sequence[str], *, log_path: Path | str,
                  record_path: Path | str, repo_root: Path | str = REPO_ROOT,
                  cwd: Path | str | None = None,
                  env: dict[str, str] | None = None,
                  timeout: float | None = None,
                  candidate: str | None = None,
                  generation: str | None = None,
                  label: str | None = None,
                  expect_output: Sequence[str] | None = None,
                  resume_owner_token: str | None = None) -> dict[str, Any]:
    """Claim, run, write the record once, seal the journal."""
    claim = claim_exclusive(command, log_path=log_path,
                            record_path=record_path, repo_root=repo_root,
                            cwd=cwd, expect_output=expect_output,
                            resume_owner_token=resume_owner_token)
    record = run(command, repo_root=repo_root, log_path=claim.log_path,
                 cwd=cwd, env=env, timeout=timeout, candidate=candidate,
                 generation=generation, label=label,
                 expect_output=expect_output)
    record["exclusive"] = True
    record["owner_token"] = claim.owner_token
    record["owner_journal_path"] = str(claim.journal_path)
    record["record_path"] = str(claim.record_path)
    record["resumed"] = claim.resumed
    record["source_commit"] = record["git_sha"]
    body = (json.dumps(record, indent=2) + "\n").encode("utf-8")
    try:
        _write_exclusive_bytes(claim.record_path, body)
    except FileExistsError:
        raise ExclusiveRunRefused(
            f"a record appeared at {claim.record_path} while the producer "
            f"ran; the completed record is not overwritten") from None
    doc = json.loads(claim.journal_path.read_text(encoding="utf-8"))
    doc["status"] = "COMPLETE"
    doc["completed_at"] = _utc()
    doc["record_sha256"] = hashlib.sha256(body).hexdigest()
    doc["outcome"] = record["outcome"]
    tmp = claim.journal_path.with_name(claim.journal_path.name + ".seal")
    _write_exclusive_bytes(tmp, _journal_bytes(doc))
    os.replace(tmp, claim.journal_path)
    return record


def tail(log_path: Path | str, lines: int = 40) -> str:
    """Read the end of a log AFTER the producer has been waited on.

    Reading is a separate step from running, which is the entire point:
    a reader that fails cannot change the producer's recorded status,
    and a reader that succeeds cannot supply one.
    """
    path = Path(log_path)
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    return "\n".join(text.splitlines()[-lines:])


def write_record(record: dict[str, Any], path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, indent=2) + "\n")
    return path


def exit_code_for(record: dict[str, Any]) -> int:
    """The status a caller must exit with.

    An unmeasured exit is never a zero. A launch failure and a timeout
    both produce a non-zero status even though no producer exit code
    exists, because "we did not find out" is not "it passed".
    """
    code = record.get("exit_code")
    if code is None:
        return 70
    from factory.qa import packet_guard as _PG
    if int(code) == 0 and _PG.marker_in_result(record):
        return 3  # the diagnostic completed; a REGION_ONLY / focused result is not a success any caller may read as readiness
    return int(code)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="af-run",
        description="Run a producer and report the PRODUCER's exit code.")
    parser.add_argument("--log", required=True,
                        help="file the producer's output is written to")
    parser.add_argument("--record", default=None,
                        help="write the JSON run record here")
    parser.add_argument("--tail", type=int, default=40,
                        help="lines of the log to print after the run")
    parser.add_argument("--label", default=None)
    parser.add_argument("--candidate", default=None)
    parser.add_argument("--generation", default=None)
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument("--cwd", default=None)
    parser.add_argument(
        "--expect-output", action="append", default=None,
        help="a file a successful run must write; repeatable. A run that "
             "exits 0 without writing them is recorded FAILED. Blender "
             "exits 0 on an uncaught exception, so an exit code alone "
             "does not prove a probe did anything.")
    parser.add_argument(
        "--known-red", default=None,
        help="a pinned baseline of node ids this suite ALREADY fails "
             "(audit/known-red-baseline.json). The run's failures are "
             "diffed against it: only a node the baseline does not pin "
             "makes the run FAILED, and a run that reproduces exactly "
             "the baseline is EXPECTED_RED. Nodes that stopped failing "
             "are reported, never dropped.")
    parser.add_argument(
        "--known-red-scope", choices=("full", "subset"), default="full",
        help="'full' only when the whole suite ran. A subset run cannot "
             "tell a pinned node that PASSED from one that never ran, so "
             "'subset' refuses to report anything as fixed.")
    parser.add_argument(
        "--fail-on-known-red", action="store_true",
        help="exit non-zero even when every failure was pinned. Off by "
             "default so a gate can ask 'did anything get WORSE'; on "
             "when a gate needs 'is it green'.")
    parser.add_argument(
        "--exclusive", action="store_true",
        help="immutable evidence mode: claim the exact --log/--record pair "
             "through an owner journal before spawning, create both "
             "without replacement, bind argv/cwd/commit/owner/expected "
             "outputs into the record, never overwrite a completed one. "
             f"Refuses with exit {EXCLUSIVE_REFUSED_EXIT} before spawning.")
    parser.add_argument(
        "--resume-owner-token", default=None,
        help="with --exclusive: resume the one INCOMPLETE transaction this "
             "token owns; the partial log is preserved aside, never deleted.")
    parser.add_argument("command", nargs=argparse.REMAINDER,
                        help="-- then the producer command")
    args = parser.parse_args(argv)

    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("no producer command given (use: ... -- pytest -q)")

    if args.exclusive:
        if not args.record:
            parser.error("--exclusive requires --record")
        if args.known_red:
            parser.error("--exclusive does not combine with --known-red; "
                         "a diffed baseline run is not immutable evidence")
        try:
            record = run_exclusive(command,
                                   log_path=args.log,
                                   record_path=args.record,
                                   cwd=args.cwd,
                                   timeout=args.timeout,
                                   candidate=args.candidate,
                                   generation=args.generation,
                                   label=args.label,
                                   expect_output=args.expect_output,
                                   resume_owner_token=args.resume_owner_token)
        except ExclusiveRunRefused as exc:
            print(json.dumps({"outcome": "EXCLUSIVE_REFUSED",
                              "exit_code": None, "why": str(exc)}, indent=2))
            return EXCLUSIVE_REFUSED_EXIT
    else:
        record = run(command,
                     log_path=args.log,
                     cwd=args.cwd,
                     timeout=args.timeout,
                     candidate=args.candidate,
                     generation=args.generation,
                     label=args.label,
                     expect_output=args.expect_output,
                     known_red=args.known_red,
                     known_red_scope=args.known_red_scope)
        if args.record:
            write_record(record, args.record)

    if args.tail:
        print(tail(args.log, args.tail))
    if record.get("known_red") and "verdict" in record["known_red"]:
        diff = record["known_red"]
        print()
        print(f"known-red: {diff['verdict']}")
        for row in diff["new_failures"]:
            print(f"  NEW  {row['outcome']}  {row['nodeid']}")
        for nodeid in diff["fixed_since_baseline"]:
            print(f"  FIXED (remove from baseline deliberately)  {nodeid}")
        if diff.get("fixed_undeterminable_why"):
            print(f"  fixed: {diff['fixed_undeterminable_why']}")

    print(json.dumps({
        "label": record["label"],
        "command": record["command"],
        "exit_code": record["exit_code"],
        "outcome": record["outcome"],
        "duration_seconds": record["duration_seconds"],
        "git_sha": record["git_sha"],
        "tree_dirty": bool(record["git_status_porcelain"]),
        "log_path": record["log_path"],
        "log_sha256": record["log_sha256"],
        "outcome_why": record.get("outcome_why"),
    }, indent=2))

    # An EXPECTED_RED run exits 0 so a gate can ask "did anything get
    # worse". `--fail-on-known-red` restores the producer's status for a
    # gate that needs "is it green". The producer's real exit code is in
    # the record either way and is never overwritten.
    if record["outcome"] == EXPECTED_RED and not args.fail_on_known_red:
        return 0
    return exit_code_for(record)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
