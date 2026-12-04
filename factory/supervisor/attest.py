"""Two halves of one transaction, correlated by something neither owns.

THE GAP THIS CLOSES, measured before it was written. `transaction_env()`
mints `AF_BLENDER_TRANSACTION` and refuses to do so unless the caller
holds the capacity-1 lease -- and a census of the whole tree found the
CHILD side used by nobody: `inherited_transaction()` and
`assert_inherited_transaction()` appear only inside `lease.py` itself.
Every launcher stamps a token onto a child that never reads it.

`census.launchers()` checks `passes_token` with a regex, which proves a
launcher CALLS `transaction_env`. It cannot prove any child received
what was stamped, so run 20260905T223801Z recorded a real, owned Blender
transaction with `transaction_owner: null` -- the honest answer, because
nothing had asked the child.

WHY A CHILD MAY NOT ANSWER FOR ITSELF. The tempting fix is for the stage
to write `"lease_held_across_subprocess": true`. That is a process
attesting to its own supervision: a script run by hand outside any
transaction would write exactly the same line, and the field would mean
nothing anywhere. So neither half asserts the conclusion. The parent
records what it did, the child records what it received, and `verify()`
DERIVES `transaction_owner` and `lease_held_across_subprocess` from
whether the two agree -- refusing when they do not.

WHAT MAKES THE CORRELATION WORTH ANYTHING. The token is
`{holder}:{uuid4[:12]}`, minted per ACQUISITION inside a process that
holds the OS lock. A child cannot guess it, a stale one from an earlier
run does not match, and two different runs cannot be spliced because the
run id is carried on both halves and compared. The token is a
cooperation marker, not a security boundary -- the real exclusion is the
lock the launcher holds while the child runs -- but as EVIDENCE it is
exactly the thing only a genuinely-spawned child could hold.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from factory.supervisor import lease as L

SCHEMA = "af-transaction-attestation/1"

#: THREE STATES, AND THE MIDDLE ONE IS NOT A SOFTER FAIL.
#:
#:   PASS      -- ownership is positively proven: both halves exist and
#:                every correlation holds.
#:   UNPROVEN  -- the evidence is INSUFFICIENT to decide. A half is
#:                missing or unreadable. Nothing here says the run was
#:                unsafe; it says nobody can tell.
#:   FAIL      -- the evidence positively CONTRADICTS ownership: the
#:                tokens differ, the recording process is not the one
#:                that was spawned, the token is stale, the child
#:                recorded outside the spawn window, or a launcher
#:                spawned Blender without holding the lease.
#:
#: This distinction was absent at first -- `verify()` read
#: `"PASS" if not problems else "FAIL"`, so a run with no child half
#: (evidence merely missing) was reported identically to one whose
#: tokens disagreed (evidence actively wrong). Collapsing "not proven"
#: into "proven unsafe" is wrong in both directions: it defames a run
#: nobody measured, and it flattens the signal that would distinguish an
#: unwired launcher from a broken one.
#:
#: `lb_qa`'s host mode is the canonical UNPROVEN: the stage spawns its
#: own Blender later, so there is no child of that process to correlate
#: and there never was anything to contradict.
PASS = "PASS"
UNPROVEN = "UNPROVEN"
FAIL = "FAIL"

#: Where the child is told to write its half. The launcher chooses the
#: path and passes it down; the child never invents one, so a child
#: writing somewhere unexpected is a child the parent will not find.
CHILD_ENV = "AF_TRANSACTION_CHILD_RECORD"
RUN_ENV = "AF_TRANSACTION_RUN_ID"
#: The source the launcher expects the child to see. Passed down so
#: both halves hash the SAME path -- a child left to guess from the
#: stage's own arguments hashes whatever file those name, which is
#: not the file the launcher recorded.
SOURCE_ENV = "AF_TRANSACTION_SOURCE"

BOOTSTRAP = Path("blender_scripts") / "_attest_child.py"


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path) -> str | None:
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def token_digest(token: str | None) -> str | None:
    """The token is recorded by DIGEST as well as in full.

    The full value is the correlation key and is not a secret, but a
    digest is what a later reader can compare without the log becoming
    the place tokens are harvested from.
    """
    if not token:
        return None
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------
# PARENT
# ---------------------------------------------------------------------

def parent_record(*, run_id, lane, stage, launcher, source_path,
                  child_pid, returncode, token, started_utc,
                  finished_utc, repo_root=".", resource=L.BLENDER,
                  extra=None) -> dict:
    """What the launcher observed. It does NOT conclude ownership."""
    record = {
        "schema": SCHEMA,
        "half": "parent",
        "run_id": run_id,
        "lane": lane,
        "stage": stage,
        "launcher": launcher,
        "launcher_pid": os.getpid(),
        "spawned_child_pid": child_pid,
        "resource": resource,
        "transaction_token": token,
        "transaction_token_sha256": token_digest(token),
        "lease_holder_identity": L._HOLDER.get(resource),
        "lease_held_by_this_process_at_spawn": resource in L._HELD,
        "lease_path": str(L.WriterLease(repo_root, resource).path),
        "source_path": Path(source_path).as_posix() if source_path else None,
        "source_sha256": sha256_file(source_path) if source_path else None,
        "child_returncode": returncode,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
    }
    if extra:
        record.update(extra)
    return record


#: What THIS process really spawned: {resolved parent-half path: (parent sha256, child sha256)}, held in memory only.  It is not evidence a reader can use (a reader is another
#: process); it lets the launcher refuse to admit anything that is not the pair this very process wrote, so a pair that merely sits in the workspace is not admitted by the supported path (same-user code that appends a row directly is still trusted).
_LAUNCHED: dict = {}


def note_launch(parent_path, child_path) -> None:
    """Remember the exact bytes of the pair this process just produced by spawning.  Called by `spawn_blender` and by nothing that reads files a caller supplied."""
    _LAUNCHED[str(Path(parent_path).resolve())] = (sha256_file(parent_path), sha256_file(child_path))


def launched_by_this_process(parent_path, child_path) -> bool:
    """Is this pair, byte for byte, the one this process produced by spawning?  False for any handwritten pair, and for a real pair edited afterwards."""
    got = _LAUNCHED.get(str(Path(parent_path).resolve()))
    return bool(got) and got == (sha256_file(parent_path), sha256_file(child_path))


def spawn_blender(*, blender_exe, script, args, run_id, lane, stage,
                  launcher, source_path, out_dir, repo_root=".",
                  timeout=3600, python_exit_code=17, resource=L.BLENDER,
                  extra=None):
    """THE shared spawn. Every launcher family should route through it.

    The caller must already hold the lease -- `transaction_env()`
    enforces that and raises otherwise, which is the behaviour wanted:
    the launcher is the only thing alive for the whole
    open-mutate-save cycle, so it is the only thing that can own it.

    The real stage is not invoked directly. `blender_scripts/
    _attest_child.py` runs first, records the child half from INSIDE
    Blender -- where `os.getpid()` is the Blender process -- and then
    executes the stage under `__main__`. That is why 46 stage scripts
    need no edit: the bootstrap is the only thing that had to learn
    about attestation.

    Returns `(completed_process, parent_record, child_record_path)`.
    """
    repo_root = Path(repo_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    child_path = out_dir / f"{stage}.child-attestation.json"
    if child_path.exists():
        child_path.unlink()          # never read a previous run's half

    env = L.transaction_env()        # refuses unless the lease is held
    env[CHILD_ENV] = str(child_path)
    env[RUN_ENV] = str(run_id)
    if source_path:
        env[SOURCE_ENV] = str(source_path)
    token = env.get(L.TRANSACTION_ENV)

    command = [str(blender_exe), "--background", "--factory-startup",
               "--python-exit-code", str(python_exit_code),
               "--python", str(repo_root / BOOTSTRAP),
               "--", "--af-stage", str(script), *list(args)]

    started = _utc()
    proc = subprocess.Popen(command, cwd=str(repo_root), env=env,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    child_pid = proc.pid
    stdout, _ = proc.communicate(timeout=timeout)
    proc.stdout_text = stdout
    finished = _utc()

    record = parent_record(
        run_id=run_id, lane=lane, stage=stage, launcher=launcher,
        source_path=source_path, child_pid=child_pid,
        returncode=proc.returncode, token=token, started_utc=started,
        finished_utc=finished, repo_root=repo_root, resource=resource,
        extra=extra)
    record["child_record_path"] = child_path.as_posix()
    record["command"] = command
    (out_dir / f"{stage}.parent-attestation.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n")
    note_launch(out_dir / f"{stage}.parent-attestation.json", child_path)
    return proc, record, child_path


# ---------------------------------------------------------------------
# CHILD  (runs inside Blender, called by the bootstrap)
# ---------------------------------------------------------------------

def child_record(*, stage, source_path=None) -> dict:
    """What the child RECEIVED. It concludes nothing either.

    Deliberately absent: any field shaped like "I was supervised". The
    child reports the token it was handed and its own pid, and if it was
    handed nothing it says so -- which is how an unsanctioned
    `blender -b --python foo.py` shows up as unowned instead of
    silently passing.
    """
    token = L.inherited_transaction()
    return {
        "schema": SCHEMA,
        "half": "child",
        "run_id": os.environ.get(RUN_ENV),
        "stage": stage,
        "child_pid": os.getpid(),
        "inherited_transaction": token,
        "inherited_transaction_sha256": token_digest(token),
        "source_path": Path(source_path).as_posix() if source_path else None,
        "source_sha256": sha256_file(source_path) if source_path else None,
        "recorded_utc": _utc(),
    }


def write_child_record(record: dict, path=None) -> Path | None:
    path = Path(path or os.environ.get(CHILD_ENV, ""))
    if not str(path):
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8", newline="\n")
    return path


# ---------------------------------------------------------------------
# VERIFIER -- the only thing allowed to say "owned"
# ---------------------------------------------------------------------

def verify(parent: dict | None, child: dict | None) -> dict:
    """Derive ownership from two halves that agree, or refuse.

    Every refusal below is a real way the pair can disagree, and each is
    exercised by a negative control in
    `tests/unit/supervisor/test_attestation.py`. `transaction_owner`
    stays None and `lease_held_across_subprocess` stays False unless
    every one of them passes -- there is no partial credit, because a
    partially-correlated transaction is an uncorrelated one.
    """
    problems = []          # every reason, for a human
    missing = []           # evidence that is absent  -> UNPROVEN
    contradictions = []    # evidence that is wrong   -> FAIL

    def absent(why):
        problems.append(why)
        missing.append(why)

    def contradicts(why):
        problems.append(why)
        contradictions.append(why)

    if not parent:
        absent("no parent attestation: nothing observed the spawn")
    if not child:
        absent(
            "no child attestation: the stage never recorded what it was "
            "handed, so nothing distinguishes a supervised run from a "
            "bare `blender --background --python`")
    if problems:
        # PARENT AND CHILD ARE STILL PASSED. The early return used to
        # drop them, so a run with no child half reported
        # `stage_returncode: None` -- losing the execution outcome in
        # exactly the case where the two dimensions matter most: work
        # that succeeded while nothing can prove it was supervised.
        return _verdict(None, problems, parent=parent, child=child,
                        missing=missing, contradictions=contradictions)

    if parent.get("schema") != SCHEMA or child.get("schema") != SCHEMA:
        # unreadable evidence is absent evidence, not wrong evidence
        absent("attestation schema mismatch")

    p_token = parent.get("transaction_token")
    c_token = child.get("inherited_transaction")
    if not p_token:
        contradicts("the parent minted no transaction token")
    if not c_token:
        contradicts(
            "the child inherited no transaction: it was not launched "
            "inside an owned transaction")
    if p_token and c_token and p_token != c_token:
        contradicts(
            f"transaction identities differ -- parent minted "
            f"{token_digest(p_token)[:12]}…, child received "
            f"{token_digest(c_token)[:12]}…. A token from another run "
            f"does not become this run's evidence")

    if not parent.get("lease_held_by_this_process_at_spawn"):
        contradicts(
            "the launcher did not hold the lease when it spawned; a "
            "token stamped without the lock is a claim")

    p_pid = parent.get("spawned_child_pid")
    c_pid = child.get("child_pid")
    if p_pid is None or c_pid is None:
        absent("a pid is missing from one half")
    elif p_pid != c_pid:
        contradicts(
            f"the child that recorded ({c_pid}) is not the process the "
            f"launcher spawned ({p_pid})")

    p_run, c_run = parent.get("run_id"), child.get("run_id")
    if p_run != c_run:
        contradicts(
            f"evidence from two runs: parent {p_run!r}, child {c_run!r}")

    p_src, c_src = parent.get("source_sha256"), child.get("source_sha256")
    if p_src and c_src and p_src != c_src:
        contradicts(
            "the child opened a different source than the launcher "
            "recorded")

    # THE STAGE'S RETURN CODE IS NOT AN OWNERSHIP FACT, and treating it
    # as one was a real defect here. This block used to read "a failed
    # transaction is not an owned one", which is false: a Blender
    # subprocess can be correctly held inside the capacity-1 lease, with
    # the token correlated and the pids matching, and still exit 17
    # because the stage's INPUT DATA was stale. That is a safely owned
    # failure, and it is the ordinary case during development.
    #
    # Collapsing the two dimensions is dangerous in both directions: it
    # reports a properly-supervised failing stage as unowned (hiding
    # that the safety mechanism worked), and it invites the mirror
    # error of reading a passing stage as evidence of ownership. So
    # ownership is derived from correlation alone, and execution
    # outcome is carried beside it, never mixed in.
    #
    # TIMING, WHICH IS an ownership fact. The child must have recorded
    # itself between the launcher's spawn and its return -- a half
    # written outside that window belongs to a different transaction
    # however well its token matches.
    started, finished = parent.get("started_utc"), parent.get("finished_utc")
    recorded = child.get("recorded_utc")
    if started and finished and recorded and not (
            started <= recorded <= finished):
        contradicts(
            f"the child recorded at {recorded}, outside the launcher's "
            f"window {started}..{finished}: evidence from another "
            f"transaction")

    return _verdict(p_token if not problems else None, problems,
                    parent=parent, child=child, missing=missing,
                    contradictions=contradictions)


def _verdict(token, problems, parent=None, child=None, *,
             missing=None, contradictions=None) -> dict:
    """TWO INDEPENDENT DIMENSIONS, reported side by side.

    `transaction_attestation` / `lease_held_across_subprocess` answer
    "was this Blender subprocess safely owned". `stage_returncode` /
    `stage_outcome` answer "did the work succeed". They move
    independently and all four combinations are legitimate:

      owned + succeeded   -- the ordinary good case
      owned + failed      -- a safely supervised failure; the mechanism
                             worked and the stage did not
      unproven + succeeded -- the DANGEROUS one. Work happened that
                             nothing can show was supervised, and a
                             green stage must never launder it
      unproven + failed   -- unowned and broken

    `tests/unit/supervisor/test_attestation.py` pins all four.
    """
    missing = list(missing or [])
    contradictions = list(contradictions or [])
    # CONTRADICTION OUTRANKS ABSENCE. A run that is both missing a half
    # AND has a token mismatch is FAIL: something is actively wrong, and
    # reporting only the gap would understate it.
    if contradictions:
        state = FAIL
    elif missing or problems:
        state = UNPROVEN
    else:
        state = PASS
    rc = (parent or {}).get("child_returncode")
    return {
        "schema": SCHEMA,
        # --- dimension 1: OWNERSHIP -------------------------------
        "transaction_attestation": state,
        "evidence_missing": missing,
        "evidence_contradicts": contradictions,
        "transaction_owner": token if not problems else None,
        "transaction_owner_sha256": token_digest(token) if not problems
        else None,
        "lease_held_across_subprocess": not problems,
        "correlated": not problems,
        "problems": problems,
        "launcher_pid": (parent or {}).get("launcher_pid"),
        "blender_pid": (child or {}).get("child_pid"),
        "run_id": (parent or {}).get("run_id"),
        "source_sha256": (parent or {}).get("source_sha256"),
        # --- dimension 2: EXECUTION OUTCOME -----------------------
        "stage_returncode": rc,
        "stage_outcome": ("PASS" if rc == 0 else
                          "FAIL" if rc is not None else "UNKNOWN"),
        "why": ("ownership derived by correlating the launcher's record "
                "with the child's; neither half asserted it. The stage's "
                "outcome is reported beside it and is not part of the "
                "derivation."),
    }


def load(path) -> dict | None:
    path = Path(path)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None


def verify_paths(parent_path, child_path) -> dict:
    return verify(load(parent_path), load(child_path))
