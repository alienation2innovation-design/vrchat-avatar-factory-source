"""AF-A0B task broker/launcher — prepare and execute isolated Avatar
Factory agent tasks on top of the AF-A0A contracts.

The broker is a thin, Windows-native orchestrator around the frozen
primitives in tools/af/manifest.py. It redesigns nothing: manifests are
validated fail-closed BEFORE any mutation, worktrees/branches carry the
deterministic AF-A0A names inside the sanctioned repo root, namespaces
are claimed only when fresh, and cleanup is own-resource-only.

Per-task runtime state lives in the task's OWN namespace
(builds/_agents/<task-id>/task.state.json) — one task, one state file,
one writer. There is deliberately NO shared mutable current-task
pointer: concurrent tasks never touch the same file (the Gary OS
one-marker-per-launch lesson, applied to tasks).

What the broker can never do (and never needs to):
  - mint or touch Developer Mode sanction (.gary-dev-sessions/ is the
    launcher's; the Gatekeeper governs every session this broker runs
    in, unchanged);
  - write canonical production state (NEVER_OWNABLE is enforced by the
    manifest contract at validation, by the freshness claims at
    prepare, and by diff-scope at finish; authoring/promote_base.py
    remains the sole canonical writer);
  - clean a resource its task did not record (cleanup_allowed gates
    every deletion), or kill anything by executable name (only PIDs
    this task recorded, and by default it refuses while they live).

CLI (run from the repo root; <task> is a task id under agents/tasks/
or a path to a manifest JSON):

    python tools/af/broker.py validate  <task>
    python tools/af/broker.py prepare   <task>
    python tools/af/broker.py run       <task> [--name N] [--timeout S] -- CMD...
    python tools/af/broker.py blender   <task> --script PATH [--timeout S] [-- ARGS...]
    python tools/af/broker.py handshake <task> [--watch SECONDS]
    python tools/af/broker.py status    [<task>]
    python tools/af/broker.py rebase    <task>
    python tools/af/broker.py finish    <task>
    python tools/af/broker.py reopen    <task> [--why TEXT]
    python tools/af/broker.py cleanup   <task> [--keep-worktree]
"""

from __future__ import annotations

import argparse
import hashlib
import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from pathlib import Path as pathlib_Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gitenv  # noqa: E402
import laneresult  # noqa: E402
import manifest as af  # noqa: E402

from factory.fidelity import collectability  # noqa: E402

REPO_ROOT = af.REPO_ROOT
sys.path.insert(0, str(REPO_ROOT))
from factory.supervisor import lease as _lease  # noqa: E402
from tools.af import bounded_shell as _bounded  # noqa: E402
STATE_VERSION = "af-broker-0.1.0"
PREPARABLE_STATUSES = ("created", "assigned", "in_progress")
DEFAULT_JOB_TIMEOUT = 1800

# Blender per-task isolation: every user-state surface Blender reads is
# redirected into the task namespace, on top of --factory-startup.
BLENDER_ENV_DIRS = {
    "TMP": "blender/tmp",
    "TEMP": "blender/tmp",
    "BLENDER_USER_CONFIG": "blender/config",
    "BLENDER_USER_SCRIPTS": "blender/scripts",
    "BLENDER_USER_EXTENSIONS": "blender/extensions",
    "BLENDER_USER_DATAFILES": "blender/datafiles",
}


class BrokerError(Exception):
    """A broker refusal or failure (fail closed, reason included)."""


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _git(repo_root: Path, *args: str,
         cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(cwd or repo_root), *args],
                          capture_output=True, text=True, timeout=120,
                          env=gitenv.git_env())


def _pid_alive(pid: int) -> bool:
    """tasklist is authoritative on Windows (see tools/mcp/session.py —
    os.kill(pid, 0) is unreliable there for exited processes)."""
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                                 capture_output=True, text=True, timeout=10)
        except Exception:
            return False
        return str(pid) in out.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


# ---------------------------------------------------------------------------
# Manifest lookup + per-task state (one file per task, no shared state)
# ---------------------------------------------------------------------------

def tasks_dir(repo_root: Path = REPO_ROOT) -> Path:
    return repo_root / "agents" / "tasks"


def find_manifest_path(task: str, repo_root: Path = REPO_ROOT) -> Path:
    """Resolve a task id (agents/tasks/<id>.json) or a manifest path."""
    as_path = Path(task)
    if as_path.suffix == ".json" and as_path.is_file():
        return as_path.resolve()
    candidate = tasks_dir(repo_root) / f"{task}.json"
    if candidate.is_file():
        return candidate
    raise BrokerError(f"no task manifest for {task!r} (looked for "
                      f"{candidate} and a literal .json path)")


def load_task(task: str, repo_root: Path = REPO_ROOT) -> tuple[dict, Path]:
    path = find_manifest_path(task, repo_root)
    m = af.load_manifest(path)
    af.require_valid(m)
    return m, path


def committed_manifests(repo_root: Path = REPO_ROOT) -> list[dict]:
    out = []
    if tasks_dir(repo_root).is_dir():
        for path in sorted(tasks_dir(repo_root).glob("*.json")):
            if path.name.endswith(".schema.json"):
                continue
            out.append(af.load_manifest(path))
    return out


def state_path(m: dict, repo_root: Path = REPO_ROOT) -> Path:
    return repo_root / m["output_namespace"] / "task.state.json"


def _task_files(name: str, repo_root: Path) -> list[Path]:
    """Every task's <name> file: one per registered manifest's
    output_namespace, plus anything under builds/_agents/ (runtime
    namespaces of tasks without a committed manifest)."""
    found: dict[str, Path] = {}
    for m in committed_manifests(repo_root):
        ns = m.get("output_namespace")
        if isinstance(ns, str):
            path = repo_root / ns / name
            found[str(path.resolve()).lower()] = path
    for path in (repo_root / af.AGENT_NAMESPACE_ROOT).glob(f"*/{name}"):
        found.setdefault(str(path.resolve()).lower(), path)
    return [p for p in sorted(found.values()) if p.is_file()]


def require_manifest_bound(state: dict, manifest_path: Path) -> str:
    """The digest recorded at prepare is the contract this task runs
    under. Any later lifecycle step (run/finish/cleanup) must prove the
    manifest bytes are still exactly those bytes — a drifted manifest
    would silently change ownership, scope or outputs mid-task. Returns
    the verified digest (fail closed on any mismatch)."""
    actual = hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()
    recorded = state.get("manifest_sha256")
    if recorded != actual:
        raise BrokerError(
            f"manifest drift detected: {manifest_path} hashes to "
            f"{actual[:12]}… but the digest recorded at prepare was "
            f"{str(recorded)[:12]}…; refusing to act on a contract that "
            "changed after prepare")
    return actual


def read_state(m: dict, repo_root: Path = REPO_ROOT) -> dict | None:
    path = state_path(m, repo_root)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_state(state: dict, m: dict, repo_root: Path) -> None:
    path = state_path(m, repo_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def _event(state: dict, event: str, **detail) -> None:
    state["lifecycle"].append({"event": event, "utc": _utc(),
                               "pid": os.getpid(), **detail})


# ---------------------------------------------------------------------------
# validate — read-only, everything at once, before any mutation
# ---------------------------------------------------------------------------

def validate_task(task: str, repo_root: Path = REPO_ROOT,
                  extra_manifests: list[dict] | None = None) -> list[str]:
    """Every reason this task must not run, as strings; [] is the only
    go. Combines the AF-A0A validator, cross-manifest exclusivity
    against all committed manifests (plus any extras), base-SHA
    freshness and namespace freshness."""
    problems: list[str] = []
    path = find_manifest_path(task, repo_root)
    m = af.load_manifest(path)
    problems += [f"{e['path']}: {e['message']}"
                 for e in af.validate_manifest(m)]
    if problems:
        return problems  # structural errors first; the rest needs a valid m

    peers = [p for p in committed_manifests(repo_root)
             + list(extra_manifests or [])
             if p.get("task_id") != m["task_id"]]
    problems += [f"{e['path']}: {e['message']}"
                 for e in af.namespace_conflicts([m] + peers)]

    sha_state, sha_why = af.base_sha_status(m["base_sha"], repo_root)
    if sha_state != "ok":
        problems.append(f"base_sha {sha_state}: {sha_why}")
    if m["status"] not in PREPARABLE_STATUSES:
        problems.append(f"status {m['status']!r} is not preparable "
                        f"(needs one of {PREPARABLE_STATUSES})")
    return problems


# ---------------------------------------------------------------------------
# prepare — claim fresh resources, create the isolated checkout
# ---------------------------------------------------------------------------

def _branch_exists(branch: str, repo_root: Path) -> bool:
    return _git(repo_root, "show-ref", "--verify", "--quiet",
                f"refs/heads/{branch}").returncode == 0


def _worktree_registered(worktree: Path, repo_root: Path) -> bool:
    listing = _git(repo_root, "worktree", "list", "--porcelain").stdout
    return any(line.startswith("worktree ")
               and Path(line[9:].strip()).resolve() == worktree.resolve()
               for line in listing.splitlines())


def _refuse_if_e0_quarantined(m: dict, repo_root: Path) -> None:
    """Refuse to spawn an E0 lane, in the type this module's callers catch.

    DERIVED FROM THE COMMITTED MANIFEST. Asking the lane's own result
    would let a lane relabel itself out of the quarantine, and asking
    the in-memory manifest would let a caller hand us one.

    `require_e0_schedulable` has existed in manifest.py all along and had
    NO CALLER. A gate nothing calls is a comment; this is the door.
    """
    from factory.fidelity import e0quarantine
    from factory.fidelity.identity import FidelityRefused
    try:
        if e0quarantine.manifest_version(repo_root, m["task_id"]) ==                 e0quarantine.V2_MANIFEST:
            e0quarantine.guard("SPAWN", "task %r" % m["task_id"])
    except FidelityRefused as exc:
        raise BrokerError(str(exc)) from exc


def prepare(task: str, repo_root: Path = REPO_ROOT,
            extra_manifests: list[dict] | None = None) -> dict:
    problems = validate_task(task, repo_root, extra_manifests)
    if problems:
        raise BrokerError("refusing to prepare:\n  " + "\n  ".join(problems))
    m, manifest_path = load_task(task, repo_root)
    # BEFORE the worktree, the branch, the namespace and the state file.
    # A guard placed after any of those still raises, still reads as
    # working, and has already made the thing it was meant to prevent.
    _refuse_if_e0_quarantined(m, repo_root)
    worktree = repo_root / m["worktree_path"]

    # fresh-claim: nothing this task would create may already exist
    fresh_ok, fresh_why = af.namespace_fresh(m, repo_root)
    claims = {
        "task state": read_state(m, repo_root) is None,
        "worktree directory": not worktree.exists(),
        "worktree registration": not _worktree_registered(worktree,
                                                          repo_root),
        "branch": not _branch_exists(m["branch"], repo_root),
        "output namespace": fresh_ok,
    }
    stale = [name for name, ok in claims.items() if not ok]
    if stale:
        raise BrokerError(
            f"refusing to prepare {m['task_id']}: already exists: "
            + ", ".join(stale)
            + (f" ({fresh_why})" if "output namespace" in stale else "")
            + " — a fresh claim is the only claim")

    state = {
        "state_version": STATE_VERSION,
        "task_id": m["task_id"],
        "manifest_path": str(manifest_path),
        "manifest_sha256": hashlib.sha256(
            manifest_path.read_bytes()).hexdigest(),
        "base_sha": m["base_sha"],
        "status": "preparing",
        "lifecycle": [],
        "resources": [],
        "jobs": [],
        "sightings": [],
        "completion": None,
    }
    _event(state, "prepare-start")

    def claim(resource: dict) -> None:
        state["resources"].append({**resource, "created_utc": _utc()})
        _write_state(state, m, repo_root)

    (repo_root / m["output_namespace"]).mkdir(parents=True, exist_ok=True)
    claim({"type": "output_namespace", "path": m["output_namespace"]})

    add = _git(repo_root, "worktree", "add", m["worktree_path"],
               "-b", m["branch"], m["base_sha"])
    if add.returncode:
        state["status"] = "failed"
        _event(state, "prepare-failed", stderr=add.stderr.strip())
        _write_state(state, m, repo_root)
        raise BrokerError(f"git worktree add failed: {add.stderr.strip()}")
    claim({"type": "worktree", "path": m["worktree_path"]})
    claim({"type": "branch", "name": m["branch"]})

    # input pins: the bytes this task consumes, verified in ITS checkout
    mismatched = {}
    for rel, expected in m.get("input_artifact_hashes", {}).items():
        actual = hashlib.sha256((worktree / rel).read_bytes()).hexdigest()
        if actual != expected:
            mismatched[rel] = {"expected": expected, "actual": actual}
    if mismatched:
        state["status"] = "failed"
        _event(state, "input-hash-mismatch", mismatched=mismatched)
        _write_state(state, m, repo_root)
        raise BrokerError(f"input artifact hashes do not match the "
                          f"base checkout: {mismatched}")

    af.write_task_marker(m, repo_root)
    claim({"type": "task_marker",
           "path": m["output_namespace"] + "task.marker.json"})

    state["status"] = "prepared"
    _event(state, "prepared", worktree=str(worktree))
    _write_state(state, m, repo_root)
    return state


# ---------------------------------------------------------------------------
# run / blender — worker jobs, isolated per task
# ---------------------------------------------------------------------------

def _job_env(m: dict, repo_root: Path, blender: bool = False) -> dict:
    """The worker environment: imports pinned to the task's worktree
    (the measured editable-install hazard), Blender state pinned to the
    task's namespace."""
    env = dict(os.environ)
    worktree = str(repo_root / m["worktree_path"])
    prior = env.get("PYTHONPATH")
    env["PYTHONPATH"] = worktree + (os.pathsep + prior if prior else "")
    if blender:
        for var, rel in BLENDER_ENV_DIRS.items():
            target = repo_root / m["output_namespace"] / rel
            target.mkdir(parents=True, exist_ok=True)
            env[var] = str(target)
    return env


_SHELL_NAMES = {"bash", "sh", "zsh", "cmd", "powershell", "pwsh"}


def refuse_unbounded_shell(argv: list[str]) -> None:
    """A worker shell pipeline must go through `run_shell_job` (resolved shell, bounded, tree reaped). A shell launched as a plain argv here would be a bypass."""
    exe = Path(argv[0]).name.lower() if argv else ""
    stem = exe[:-4] if exe.endswith(".exe") else exe
    if stem in _SHELL_NAMES and any(a.lower() in ("-c", "/c", "-command", "-lc") for a in argv[1:]):
        raise BrokerError(
            f"refusing to launch a shell pipeline ({argv[0]}) as a plain job: use run_shell_job "
            "(tools.af.bounded_shell: explicit shell, parent-level timeout, whole tree reaped)")


def run_shell_job(task: str, command: str, repo_root: Path = REPO_ROOT,
                  name: str = "shell", timeout: int = DEFAULT_JOB_TIMEOUT,
                  shell: str | None = None) -> dict:
    """The sanctioned way to run a worker shell pipeline: the shell is resolved and verified
    (never a bare `bash`), then the job goes through `run_job`'s bounded path."""
    try:
        sh = _bounded.resolve_shell(shell)
    except _bounded.ShellUnavailable as exc:
        raise BrokerError(f"SHELL_UNAVAILABLE: {exc}")
    return run_job(task, [sh["path"], "-c", command], repo_root, name=name,
                   timeout=timeout, _shell=sh)


def run_job(task: str, argv: list[str], repo_root: Path = REPO_ROOT,
            name: str = "job", timeout: int = DEFAULT_JOB_TIMEOUT,
            blender_env: bool = False, _shell: dict | None = None) -> dict:
    if _shell is None:
        refuse_unbounded_shell(argv)
    m, manifest_path = load_task(task, repo_root)
    # BEFORE the jobs directory, the log files, the state write and Popen.
    _refuse_if_e0_quarantined(m, repo_root)
    state = read_state(m, repo_root)
    if state is None or state["status"] not in ("prepared", "running"):
        raise BrokerError(
            f"task {m['task_id']} is not prepared "
            f"(state: {state and state['status']}); run `prepare` first")
    require_manifest_bound(state, manifest_path)
    worktree = repo_root / m["worktree_path"]
    ns = repo_root / m["output_namespace"]
    jobs_dir = ns / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    index = len(state["jobs"]) + 1
    stdout_log = jobs_dir / f"{index:03d}-{name}.stdout.log"
    stderr_log = jobs_dir / f"{index:03d}-{name}.stderr.log"

    job = {"index": index, "name": name, "argv": argv,
           "cwd": str(worktree), "started_utc": _utc(),
           "stdout_log": str(stdout_log), "stderr_log": str(stderr_log),
           "timeout_s": timeout, "pid": None, "exit": None,
           "ended_utc": None, "timed_out": False}
    state["jobs"].append(job)
    state["status"] = "running"
    _event(state, "job-start", index=index, name=name)
    _write_state(state, m, repo_root)

    # THE LAUNCHER OWNS THE BLENDER TRANSACTION. A lane runs in its
    # own worktree and the lease resolves to the CANONICAL checkout, so
    # two lanes cannot both be inside Blender -- which is what capacity
    # 1 has always meant and never enforced. It is held across Popen
    # AND the wait: Blender opens the .blend before the --python script
    # runs and flushes after it, so releasing at spawn would leave both
    # ends of the mutation unprotected.
    env = _job_env(m, repo_root, blender_env)
    txn = (_lease.WriterLease(repo_root, holder=f"broker:{m['task_id']}")
           if blender_env else contextlib.nullcontext())
    with txn:
        if blender_env:
            env = _lease.transaction_env(env)
        with open(stdout_log, "w", encoding="utf-8") as out_fh, \
                open(stderr_log, "w", encoding="utf-8") as err_fh:
            def _record_pid(pid: int) -> None:
                job["pid"] = pid
                state["resources"].append({"type": "pid", "pid": pid,
                                           "created_utc": _utc(),
                                           "note": f"job {index:03d}-{name}"})
                _write_state(state, m, repo_root)

            # BOUNDED: parent-level TTL, heartbeat, stall breaker, and the
            # WHOLE process tree is reaped (a bare proc.kill() left a
            # shell's pipeline partners alive). docs/afgen/ORCHESTRATION-LIMITS.md
            end = _bounded.run_argv_bounded(
                argv, worker_id=m["task_id"], operation=f"{index:03d}-{name}",
                timeout_s=timeout, stdout=out_fh, stderr=err_fh,
                heartbeat_path=jobs_dir / f"{index:03d}-{name}.heartbeat.jsonl",
                cwd=worktree, env=env, on_start=_record_pid, shell=_shell)
            job["exit"] = end["exit_code"]
            job["timed_out"] = end["status"] == _bounded.TIME_BUDGET_EXCEEDED
            job["bounded_status"] = end["status"]
            job["tree_reaped"] = end["tree_reaped"]

    job["ended_utc"] = _utc()
    state["status"] = "prepared"  # ready for the next job
    _event(state, "job-end", index=index, exit=job["exit"],
           timed_out=job["timed_out"])
    _write_state(state, m, repo_root)
    return job


def blender_job(task: str, script: str, script_args: list[str] | None = None,
                repo_root: Path = REPO_ROOT,
                timeout: int = DEFAULT_JOB_TIMEOUT) -> dict:
    """A deterministic headless job on the PINNED Blender: version
    verified via factory.blender_locator (hard fail on any mismatch),
    --factory-startup --background, and every Blender user-state
    surface + TMP/TEMP redirected into the task namespace."""
    script_path = Path(script)
    if not script_path.is_file():
        raise BrokerError(f"blender script not found: {script}")
    sys.path.insert(0, str(repo_root))
    from factory.blender_locator import locate_blender
    info = locate_blender(repo_root / "config" / "factory.toml")
    argv = [str(info.exe), "--background", "--factory-startup",
            "--python-exit-code", "1", "--python", str(script_path)]
    if script_args:
        argv += ["--", *script_args]
    return run_job(task, argv, repo_root, name="blender",
                   timeout=timeout, blender_env=True)


# ---------------------------------------------------------------------------
# handshake — concurrent-session mutual visibility (two-terminal proof)
# ---------------------------------------------------------------------------

def handshake(task: str, repo_root: Path = REPO_ROOT,
              watch: int = 0) -> list[dict]:
    """Refresh THIS task's marker, then look for OTHER live tasks by
    their markers (never touching their files). With --watch S the
    session stays visible and keeps scanning for the WHOLE window — an
    early exit on first sighting would make the first-launched session
    invisible to the laggards, which is exactly the mutual proof this
    exists for. Each session records what it saw into its OWN state;
    mutual live sightings from concurrent terminals are the proof."""
    m, _ = load_task(task, repo_root)
    state = read_state(m, repo_root)
    if state is None:
        raise BrokerError(f"task {m['task_id']} has no state; "
                          "run `prepare` first")
    af.write_task_marker(m, repo_root)

    deadline = time.time() + max(watch, 0)
    merged: dict[str, dict] = {}
    while True:
        for marker_path in _task_files("task.marker.json", repo_root):
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            if marker.get("task_id") == m["task_id"]:
                continue
            sighting = {"task_id": marker.get("task_id"),
                        "pid": marker.get("pid"),
                        "worktree_path": marker.get("worktree_path"),
                        "alive": _pid_alive(int(marker.get("pid", 0))),
                        "seen_utc": _utc()}
            prev = merged.get(sighting["task_id"])
            if prev is None or sighting["alive"] or not prev["alive"]:
                merged[sighting["task_id"]] = sighting
        if time.time() >= deadline:
            break
        time.sleep(1.0)
    sightings = sorted(merged.values(), key=lambda s: str(s["task_id"]))

    state["sightings"].append({"utc": _utc(), "own_pid": os.getpid(),
                               "seen": sightings})
    _event(state, "handshake", live=[s["task_id"] for s in sightings
                                     if s["alive"]])
    _write_state(state, m, repo_root)
    return sightings


# ---------------------------------------------------------------------------
# rebase — Lead-only re-binding of a lane whose base moved after prepare
# ---------------------------------------------------------------------------

def rebase(task: str, repo_root: Path = REPO_ROOT) -> dict:
    """Re-bind a prepared lane to an ADVANCED `base_sha`.

    A relaunched lane is handed a branch that already carries Lead
    commits above the recorded base — a preserved work-in-progress, a
    briefing, an audit doc. `finish` then diffs base..HEAD and charges
    the worker for the Lead's own paths. That refusal is correct given
    its inputs and wrong about who did it; the defect is the stale
    `base_sha`, not the check.

    So the Lead advances the manifest's `base_sha` to the commit the
    worker was actually handed, and runs this. It re-binds the state to
    the edited manifest and re-opens the lane for `finish`. It never
    decides scope itself: `finish` still runs the same unmodified diff,
    over the new range.

    Fail-closed. The new base must be a descendant of the old one and a
    proper ancestor of the branch head, so the range can only ever
    shrink from the front — never jump sideways, never swallow the
    worker's own commits. Every path this moves out of worker-scope is
    written into the lifecycle together with the commits that carry it
    and their authors, so the record shows exactly what was
    re-attributed and to whom.
    """
    m, manifest_path = load_task(task, repo_root)
    state = read_state(m, repo_root)
    if state is None:
        raise BrokerError(f"task {m['task_id']} has no state; there is "
                          "nothing to rebase")

    old_base, new_base = state.get("base_sha"), m["base_sha"]
    if old_base == new_base:
        raise BrokerError(
            f"manifest base_sha is still {str(new_base)[:12]}…; rebase "
            "re-binds a lane to an ADVANCED base — advance it in the "
            "manifest first, or there is nothing here to do")
    if state.get("completion"):
        raise BrokerError(f"task {m['task_id']} already recorded a "
                          "completion; refusing to move its base")

    def _resolve(ref: str) -> str:
        proc = _git(repo_root, "rev-parse", "--verify", f"{ref}^{{commit}}")
        if proc.returncode:
            raise BrokerError(f"not a commit in this repo: {ref}")
        return proc.stdout.strip()

    old_sha, new_sha = _resolve(old_base), _resolve(new_base)
    head = _resolve(m["branch"])

    def _ancestor(a: str, b: str) -> bool:
        return _git(repo_root, "merge-base",
                    "--is-ancestor", a, b).returncode == 0

    if not _ancestor(old_sha, new_sha):
        raise BrokerError(
            f"refusing to rebase {m['task_id']}: the new base "
            f"{new_sha[:12]}… is not a descendant of the recorded base "
            f"{old_sha[:12]}… — a base may only advance along the "
            "branch it was cut from")
    if not _ancestor(new_sha, head):
        raise BrokerError(
            f"refusing to rebase {m['task_id']}: the new base "
            f"{new_sha[:12]}… is not an ancestor of {m['branch']} "
            f"({head[:12]}…) — that base was never handed to this lane")
    if new_sha == head:
        raise BrokerError(
            f"refusing to rebase {m['task_id']}: the new base is the "
            "branch head, which would leave the worker no diff at all "
            "and make finish a rubber stamp")

    reattributed = _git(repo_root, "diff", "--name-only",
                        f"{old_sha}..{new_sha}").stdout.split()
    commits = [line for line in _git(
        repo_root, "log", "--format=%H %an %s",
        f"{old_sha}..{new_sha}").stdout.splitlines() if line]

    state["base_sha"] = new_sha
    state["manifest_sha256"] = hashlib.sha256(
        manifest_path.read_bytes()).hexdigest()
    state["status"] = "prepared"
    _event(state, "rebased", old_base=old_sha, new_base=new_sha,
           branch_head=head, reattributed_to_base=sorted(reattributed),
           commits_now_in_base=commits)
    _write_state(state, m, repo_root)
    return {"old_base": old_sha, "new_base": new_sha, "branch_head": head,
            "reattributed_to_base": sorted(reattributed),
            "commits_now_in_base": commits}


# ---------------------------------------------------------------------------
# finish — completion commit, diff scope, output hashes
#
# VALIDATE, THEN WRITE. Measured 2026-09-05 on `z31-visual-gates`: this
# function used to check in sequence and write state in the middle of the
# sequence, so its FIRST refusal (required outputs, looked for in the main
# repo — see `_locate_required_output`) hid its SECOND (the result
# contract), and the second latched `failed` on the way out. Every later
# call then answered "not in a finishable state (state: failed)", and
# `rebase` addresses a stale base_sha rather than a failed status. The
# lane could have edited its own `task.state.json` — it is inside its own
# output namespace — and deliberately did not. It was right, and it had no
# other way home.
#
# So: every check runs, every reason is collected, and the function makes
# exactly ONE write. `failed` is still recorded, because `plan.py` and
# `schedule.py` read it as REJECT and a scope breach must stay visible —
# but it is no longer TERMINAL. `FINISHABLE_STATUSES` includes it, and
# `reopen` is the explicit, logged way to clear the flag.
# ---------------------------------------------------------------------------

#: A refusal must never be a dead end. `failed` is here deliberately:
#: `finish` re-derives every fact from the worktree and the manifest on
#: each call, so a stale `failed` guards nothing and only blocks recovery.
FINISHABLE_STATUSES = ("prepared", "running", "failed")


def _locate_required_output(rel: str, m: dict, repo_root: Path
                            ) -> tuple[Path | None, str, dict]:
    """Where a required output actually is, and whether the two copies
    disagree.

    THE LANE WRITES IN ITS WORKTREE. `builds/` is gitignored, so a
    worktree has its own `builds/_agents/<id>/` and the worker's real
    artifact is there — while this function used to hash `repo_root/rel`,
    i.e. the MAIN repo, which for a fresh lane does not exist. That is the
    refusal `z31-visual-gates` hit first. Worse, it meant a lane could
    satisfy `finish` by copying a file into the main repo that its
    worktree never held.

    Worktree first, then the repo root, and a divergence is REPORTED
    rather than silently resolved.
    """
    candidates = {
        "worktree": repo_root / m["worktree_path"] / rel,
        "repo_root": repo_root / rel,
    }
    found = {k: p for k, p in candidates.items() if p.is_file()}
    detail: dict = {"searched": {k: str(p) for k, p in candidates.items()}}
    if not found:
        return None, "absent", detail
    if len(found) == 2:
        digests = {k: hashlib.sha256(p.read_bytes()).hexdigest()
                   for k, p in found.items()}
        if digests["worktree"] != digests["repo_root"]:
            detail["divergent"] = digests
    where = "worktree" if "worktree" in found else "repo_root"
    return found[where], where, detail


def finish(task: str, repo_root: Path = REPO_ROOT) -> dict:
    m, manifest_path = load_task(task, repo_root)
    state = read_state(m, repo_root)
    if state is None or state["status"] not in FINISHABLE_STATUSES:
        raise BrokerError(f"task {m['task_id']} is not in a finishable "
                          f"state (state: {state and state['status']})")
    require_manifest_bound(state, manifest_path)
    worktree = repo_root / m["worktree_path"]

    # ---- collect every reason first; nothing is written in this block ----
    refusals: list[tuple[str, str, dict]] = []

    dirty = _git(repo_root, "status", "--porcelain", cwd=worktree).stdout
    if dirty.strip():
        # An uncommitted tree has no commit to certify, so there is
        # nothing further to measure and this one refusal stands alone.
        raise BrokerError(
            f"worker must commit its work on {m['branch']} before finish; "
            f"the worktree has uncommitted changes:\n{dirty}")
    commit = _git(repo_root, "rev-parse", "HEAD", cwd=worktree).stdout.strip()

    violations = af.diff_scope_violations(m, repo_root, to_ref=commit)
    if violations:
        refusals.append((
            "diff-scope-violation",
            "the branch touched paths outside owned_paths: "
            + ", ".join(violations),
            {"paths": violations}))

    output_hashes: dict[str, str] = {}
    output_sources: dict[str, str] = {}
    missing: list[str] = []
    divergent: dict[str, dict] = {}
    for rel in m.get("required_outputs", []):
        path, where, detail = _locate_required_output(rel, m, repo_root)
        if path is None:
            missing.append(rel)
            continue
        output_hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
        output_sources[rel] = where
        if "divergent" in detail:
            divergent[rel] = detail["divergent"]
    if missing:
        refusals.append((
            "required-outputs-missing",
            "required outputs missing: " + ", ".join(missing),
            {"missing": missing,
             "searched": ["<worktree>/<path>", "<repo_root>/<path>"]}))
    if divergent:
        refusals.append((
            "required-output-divergent",
            "a required output differs between the worktree and the repo "
            "root, so there is no single artifact to certify: "
            + ", ".join(sorted(divergent)),
            {"divergent": divergent}))

    # THE LANE'S REPORT IS AN OUTPUT LIKE ANY OTHER, and it is checked
    # here rather than at collection time because `finish` is the last
    # moment the worker is still around to fix it. Only a lane that
    # DECLARES a result.json in required_outputs is held to the contract;
    # a brief that genuinely produces no report is not failed for it, and
    # a pre-contract document (no `schema_version`) is left alone so the
    # 41 finished lanes that predate this are not retroactively broken.
    result_doc, result_file = _read_lane_result(m, repo_root)
    declared_version = (result_doc.get("schema_version")
                        if isinstance(result_doc, dict) else None)
    claims_contract = (result_file is not None
                       and isinstance(result_doc, dict)
                       and declared_version in laneresult.SCHEMA_VERSIONS)
    if claims_contract:
        problems = laneresult.validate_result(result_doc, m)
        if problems:
            lines = [f"{p['path']}: {p['message']}" for p in problems]
            refusals.append((
                "lane-result-invalid",
                f"{result_file.name} declares {declared_version} "
                f"and does not satisfy it:\n  " + "\n  ".join(lines),
                {"problems": lines}))

    # ---- E0: the evidence chain, validated here and nowhere else ------
    #
    # THE ANCHOR IS SEALED HERE, INDEPENDENTLY, AND THAT IS THE POINT.
    # `finish` has just hashed every required output from the files
    # themselves. It compares those hashes against what the receipt
    # CLAIMS, and only then records the receipt's digest in the broker
    # state. Nothing later can change that record: `seal_receipt_anchor`
    # refuses a reseal to a different digest.
    #
    # So swapping the receipt and the lane result together -- the obvious
    # move, since they then agree with each other perfectly -- still
    # fails at collection, against a number written before either of
    # them could be touched. A receipt handed back as its own alleged
    # anchor would prove nothing at all.
    receipt_doc = _read_lane_evidence(m, repo_root,
                                      laneresult.RECEIPT_BASENAME)
    sealed_anchor = None
    if declared_version == laneresult.SCHEMA_VERSION_V2 and not refusals:
        if receipt_doc is None:
            refusals.append((
                "receipt-absent",
                f"{result_file.name} declares "
                f"{laneresult.SCHEMA_VERSION_V2}, which requires a "
                f"{laneresult.RECEIPT_BASENAME} beside it. A result that "
                f"names a receipt digest with no receipt behind it is a "
                f"claim.",
                {}))
        else:
            try:
                sealed_anchor = _seal_receipt_anchor(
                    state, m, receipt_doc, output_hashes)
            except Exception as exc:
                refusals.append((
                    "receipt-invalid",
                    f"the lane's {laneresult.RECEIPT_BASENAME} cannot be "
                    f"sealed as this run's anchor: {exc}",
                    {"error": str(exc)}))

    # ---- one write, whichever way it went --------------------------------
    if refusals:
        state["status"] = "failed"
        _event(state, "finish-refused",
               reasons=[{"kind": k, "detail": d} for k, _why, d in refusals],
               recoverable=("run `broker reopen` to clear this flag; the "
                            "refusal is a record, not a dead end"))
        _write_state(state, m, repo_root)
        raise BrokerError(
            "completion refused — " + "; ".join(why for _k, why, _d in
                                                refusals))

    # WORKTREE-ONLY IS NOT DURABLE, and finish already knew. It recorded
    # `source: worktree` for all four W1 lanes whose records were later
    # destroyed, and said nothing about it -- so the fact was in the
    # state file all along and nobody was told until the files were gone.
    # `cleanup` now refuses on this; saying it HERE means a reader knows
    # before the destructive step rather than during it.
    # NOT from `output_sources`. That field records which copy
    # `_locate_required_output` PREFERRED, and it prefers the worktree
    # whenever both exist -- so a properly collected output reads
    # "worktree" there and would have been called non-durable. Ask the
    # main namespace directly.
    not_durable = sorted(
        rel for rel in m.get("required_outputs", [])
        if _durable_state(rel, m, repo_root,
                          output_hashes.get(rel))["state"] != ALREADY)
    state["completion"] = {"commit": commit, "output_hashes": output_hashes,
                           "output_sources": output_sources,
                           "outputs_not_yet_durable": not_durable,
                           "outputs_durable": not not_durable,
                           "durability_why": (
                               "`builds/` is gitignored, so an output that "
                               "exists only in the worktree does NOT travel "
                               "with this commit and does NOT survive "
                               "`cleanup`. Run `broker collect` before "
                               "cleaning up."
                               if not_durable else
                               "every required output is in the main "
                               "namespace and survives cleanup"),
                           "diff_scope_violations": [], "utc": _utc(),
                           "lane_result": (declared_version
                                           if claims_contract
                                           else "legacy-or-absent")}
    if sealed_anchor:
        state[collectability.RECEIPT_ANCHOR_KEY] = sealed_anchor
        state["completion"]["receipt_anchor_why"] = (
            "sealed by finish, independently of the receipt and of the lane "
            "result, after re-hashing every required output from disk. "
            "Replacing both of those together still fails against this.")
    state["status"] = "finished"
    _event(state, "finished", commit=commit)
    _write_state(state, m, repo_root)
    return state["completion"]


def _read_lane_evidence(m: dict, repo_root: Path, basename: str):
    """A v2 lane's receipt or certificate, worktree-first like everything.

    Looked for beside the declared `result.json` rather than at a path of
    this module's own invention, so a `builds/_review/` lane's evidence
    is found in the namespace that lane actually owns.
    """
    declared = laneresult.result_path(m, repo_root)
    if declared is None:
        return None
    rel = str((declared.parent / basename).relative_to(repo_root)).replace(
        "\\", "/")
    path, _where, _detail = _locate_required_output(rel, m, repo_root)
    if path is None:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _seal_receipt_anchor(state: dict, m: dict, receipt: dict,
                         output_hashes: dict) -> str:
    """Check the receipt against what finish MEASURED, then seal it.

    The receipt is not believed. `finish` has already hashed every
    required output from the file on disk; those hashes are compared with
    the ones the receipt claims, and a disagreement refuses. Only then is
    the digest recorded -- and `seal_receipt_anchor` makes that record
    write-once, so a second finish cannot move it.
    """
    from factory.fidelity import context as fcontext

    fcontext.verify_digest(receipt)
    if receipt.get("schema") != fcontext.RECEIPT_SCHEMA:
        raise BrokerError(f"not a {fcontext.RECEIPT_SCHEMA}")
    if receipt.get("task_id") != m["task_id"]:
        raise BrokerError(
            f"the receipt is filed under {receipt.get('task_id')!r} and this "
            f"lane is {m['task_id']!r}")

    claimed = receipt.get("artifact_byte_hashes") or {}
    disagreed = sorted(
        rel for rel, measured in output_hashes.items()
        if rel in claimed and claimed[rel] != measured)
    if disagreed:
        raise BrokerError(
            "the receipt's artefact hashes disagree with what finish "
            "measured from disk for: " + ", ".join(disagreed)
            + ". The receipt is describing different bytes.")

    # A RECEIPT THAT OVERLAPS NOTHING PROVES NOTHING. Comparing hashes
    # only where the two sets intersect means an empty intersection
    # passes vacuously -- and a receipt describing artefacts the broker
    # never measured would then be sealed as this run's anchor on the
    # strength of no agreement whatsoever. `positive_control()` in
    # `factory/connector/canonical.py` exists because exactly this shape
    # of vacuous pass once cleared a 0.05 mm gate against zero vertices.
    if output_hashes and not (set(claimed) & set(output_hashes)):
        raise BrokerError(
            "the receipt names none of this lane's required outputs "
            f"({', '.join(sorted(output_hashes))}), so there is no overlap "
            "to check and sealing it would certify an agreement nobody "
            "measured")

    updated = collectability.seal_receipt_anchor(
        {collectability.RECEIPT_ANCHOR_KEY:
            state.get(collectability.RECEIPT_ANCHOR_KEY)}
        if state.get(collectability.RECEIPT_ANCHOR_KEY) else {},
        receipt["digest"])
    return collectability.read_receipt_anchor(updated)


def _read_lane_result(m: dict, repo_root: Path):
    """`laneresult.read_result`, but honouring the worktree-first rule
    that `_locate_required_output` applies to every other output."""
    declared = laneresult.result_path(m, repo_root)
    if declared is None:
        return None, None
    rel = str(declared.relative_to(repo_root)).replace("\\", "/")
    path, _where, _detail = _locate_required_output(rel, m, repo_root)
    if path is None:
        return None, declared
    try:
        return json.loads(path.read_text(encoding="utf-8")), path
    except (OSError, ValueError):
        return None, path


# ---------------------------------------------------------------------------
# reopen — the supported way back from a refusal
# ---------------------------------------------------------------------------

def reopen(task: str, repo_root: Path = REPO_ROOT,
           why: str | None = None) -> dict:
    """Clear a `failed` flag so the lane reads as in flight again.

    This exists because the alternative was a worker editing its own
    `task.state.json`. That file lives inside the lane's own output
    namespace, so nothing stopped it — and a lane that did it would be
    laundering a broker refusal into a clean record with no trace. The
    transition is therefore a COMMAND with a lifecycle entry naming the
    reasons being cleared, and it refuses the one case where it would
    destroy evidence: a lane that genuinely finished.
    """
    m, manifest_path = load_task(task, repo_root)
    state = read_state(m, repo_root)
    if state is None:
        raise BrokerError(f"task {m['task_id']} has no broker state; "
                          "there is nothing to reopen")
    require_manifest_bound(state, manifest_path)

    completion = state.get("completion") or {}
    if state["status"] == "finished" or completion.get("commit"):
        raise BrokerError(
            f"refusing to reopen {m['task_id']}: it has a completion "
            f"record at {str(completion.get('commit'))[:12]}… "
            f"(status {state['status']!r}). Reopening would discard the "
            "one durable statement that this lane finished; a lane whose "
            "finished work must change gets a new task, not an erased "
            "completion")
    if state["status"] != "failed":
        raise BrokerError(
            f"refusing to reopen {m['task_id']}: status is "
            f"{state['status']!r}, which `finish` already accepts. There "
            "is no flag to clear, and a reopen that did nothing would "
            "still leave a log entry saying something happened")

    cleared = [e for e in state.get("lifecycle", [])
               if e.get("event") in ("finish-refused", "diff-scope-violation",
                                     "lane-result-invalid", "prepare-failed",
                                     "input-hash-mismatch",
                                     "cleanup-refused")]
    # `prepared`, not `running` — the same landing state `rebase` uses.
    # A lane being reopened has no live worker, and `plan.py` reads
    # `running` as IN FLIGHT while it reads `prepared` as schedulable. A
    # dead lane advertising a live worker is the worse of the two lies.
    state["status"] = "prepared"
    _event(state, "reopened", why=why or "unspecified",
           cleared_after=[{"event": e["event"], "utc": e.get("utc")}
                          for e in cleared])
    _write_state(state, m, repo_root)
    return {"task_id": m["task_id"], "status": state["status"],
            "cleared_after": [e["event"] for e in cleared],
            "why": why or "unspecified"}


# ---------------------------------------------------------------------------
# cleanup — own-resource-only, gated by the AF-A0A rules
# ---------------------------------------------------------------------------

#: What `collect` and `cleanup` say about one required output.
COLLECTED = "collected"
ALREADY = "already-durable"
WORKTREE_ONLY = "worktree-only"
DIVERGENT = "divergent"
ABSENT = "absent"


def _durable_state(rel: str, m: dict, repo_root: Path, expected: str | None):
    """Is this required output durable in the MAIN namespace, and correct?

    "Durable" means: present at `repo_root/rel`, and hashing to the digest
    `finish` recorded. Anything else is named rather than rounded to fine.
    """
    main = repo_root / rel
    wt = repo_root / m["worktree_path"] / rel
    main_digest = (hashlib.sha256(main.read_bytes()).hexdigest()
                   if main.is_file() else None)
    wt_digest = (hashlib.sha256(wt.read_bytes()).hexdigest()
                 if wt.is_file() else None)
    row = {"output": rel, "expected": expected,
           "main": main_digest, "worktree": wt_digest,
           "main_path": str(main), "worktree_path": str(wt)}
    if main_digest is not None:
        if expected and main_digest != expected:
            row["state"] = DIVERGENT
        else:
            row["state"] = ALREADY
    elif wt_digest is not None:
        row["state"] = WORKTREE_ONLY
    else:
        row["state"] = ABSENT
    return row


def collect(task: str, repo_root: Path = REPO_ROOT) -> dict:
    """Copy a finished lane's required outputs into the MAIN namespace,
    hash-verified against what `finish` recorded.

    THE RECORD THAT WAS DESTROYED. `builds/` is gitignored, so a lane's
    `result.json` never travels with its completion commit -- and four
    W1 lanes wrote theirs ONLY in the worktree. `cleanup` then removed
    the worktree, which is what cleanup is for, and the only copy went
    with it. Nothing was corrupt and nothing was wrong; the record simply
    stopped existing, and the frontier read four delivered lanes as never
    started.

    THIS IS A COPY, NOT A RECONSTRUCTION. It moves bytes the lane really
    wrote and refuses when they are not there. A missing output stays
    missing and is reported; fabricating a lane's receipt is the one
    thing this function must never make easy.

    Idempotent: an output already durable and matching is left alone.
    """
    m, _ = load_task(task, repo_root)
    state = read_state(m, repo_root)
    if state is None:
        raise BrokerError(f"task {m['task_id']} has no broker state")
    completion = state.get("completion") or {}
    expected_all = completion.get("output_hashes") or {}

    rows, copied = [], 0
    for rel in m.get("required_outputs", []):
        row = _durable_state(rel, m, repo_root, expected_all.get(rel))
        if row["state"] == WORKTREE_ONLY:
            source = pathlib_Path(row["worktree_path"])
            target = pathlib_Path(row["main_path"])
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
            after = hashlib.sha256(target.read_bytes()).hexdigest()
            if after != row["worktree"]:
                raise BrokerError(
                    f"{rel}: the copy does not match its source "
                    f"({after[:12]} vs {row['worktree'][:12]})")
            expected = row["expected"]
            if expected and after != expected:
                raise BrokerError(
                    f"{rel}: the worktree copy hashes {after[:12]} but "
                    f"finish recorded {expected[:12]}. The lane's output "
                    f"changed after it finished; collect refuses rather "
                    f"than making the newer bytes look certified.")
            row["state"] = COLLECTED
            row["main"] = after
            copied += 1
        rows.append(row)

    # ---- E0 evidence: validated, then made durable --------------------
    #
    # PRESERVING EVIDENCE IS NOT ADOPTING A CANDIDATE. Every terminal
    # outcome is validated through the SAME shared validator, quarantine
    # included, and every one of them is then hash-copied out of the
    # worktree -- because a lane's evidence lives in its worktree until
    # something copies it, and `cleanup` removes worktrees. Refusing to
    # collect quarantine would not protect anybody from it; it would
    # delete the only record that it happened.
    #
    # What collection does NOT do is decide anything. It returns the
    # disposition and lets the caller ask `assert_adoptable`.
    evidence = _collect_evidence(m, repo_root, state)

    return {"task_id": m["task_id"], "outputs": rows, "copied": copied,
            "durable": all(r["state"] in (COLLECTED, ALREADY)
                           for r in rows),
            "evidence": evidence}


def _collect_evidence(m: dict, repo_root: Path, state: dict) -> dict:
    """Validate the chain and hash-copy certificate, receipt and result.

    Returns a plain description. It deliberately does not say
    "integration ready": `wave.py` may not infer that from process
    completion or output hashes, and neither may this.
    """
    from factory.fidelity.identity import FidelityRefused

    result_doc = _read_lane_result(m, repo_root)[0]
    declared_version = (result_doc.get("schema_version")
                        if isinstance(result_doc, dict) else None)
    if declared_version != laneresult.SCHEMA_VERSION_V2:
        return {"state": "LEGACY_OR_ABSENT",
                "why": ("this lane filed no af-lane-result/2 evidence chain, "
                        "so there is nothing here to validate. Its outputs "
                        "were collected as bytes and nothing about them is "
                        "certified.")}

    receipt = _read_lane_evidence(m, repo_root, laneresult.RECEIPT_BASENAME)
    certificate = _read_lane_evidence(m, repo_root,
                                      laneresult.CERTIFICATE_BASENAME)
    anchor = collectability.read_receipt_anchor(state)
    try:
        disposition = collectability.validate_evidence_binding(
            certificate, receipt, result_doc, anchor, manifest=m,
            repo_root=repo_root)
    except FidelityRefused as exc:
        raise BrokerError(
            f"the evidence chain for {m['task_id']} does not validate: {exc}")

    durable_rel = (disposition.quarantine_namespace
                   or collectability.receipts_namespace(m,
                                                        disposition.run_id))
    durable_root = repo_root / durable_rel
    durable_root.mkdir(parents=True, exist_ok=True)
    copied = {}
    for basename, doc in ((laneresult.RESULT_BASENAME, result_doc),
                          (laneresult.RECEIPT_BASENAME, receipt),
                          (laneresult.CERTIFICATE_BASENAME, certificate)):
        if doc is None:
            continue
        body = json.dumps(doc, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False).encode("utf-8")
        target = durable_root / basename
        if target.exists():
            # IT USED TO LEAVE THIS ALONE AND THEN HASH IT. Whatever
            # happened to be at the destination was reported as this
            # run's evidence -- a digest that looks like proof and is a
            # description of something else. Equal bytes are fine and
            # keep collection re-runnable; different bytes are a
            # different document and refuse.
            existing = target.read_bytes()
            if existing != body:
                raise BrokerError(
                    "%s already exists at %s and differs from the validated "
                    "evidence (%s on disk, %s validated). Unrelated bytes at "
                    "the destination are not this run's evidence, and "
                    "hashing whatever was already there would report them "
                    "as if they were."
                    % (basename, target,
                       hashlib.sha256(existing).hexdigest()[:12],
                       hashlib.sha256(body).hexdigest()[:12]))
        else:
            target.write_bytes(body)
        copied[basename] = hashlib.sha256(target.read_bytes()).hexdigest()

    return {"state": "VALIDATED",
            "disposition": disposition.to_dict(),
            "durable_root": durable_rel,
            "durable_digests": copied,
            "what_this_is_not": (
                "not an adoption. Collection preserves evidence; whether it "
                "may be USED is a separate question, asked with "
                "factory.fidelity.collectability.assert_adoptable.")}


def uncollected(task: str, repo_root: Path = REPO_ROOT) -> list[dict]:
    """Required outputs that are NOT durable in the main namespace.

    A lane with no `completion` has not finished, so it has no outputs to
    lose and this is empty -- cleaning up after a failed `prepare` must
    stay possible.
    """
    m, _ = load_task(task, repo_root)
    state = read_state(m, repo_root)
    if state is None:
        return []
    completion = state.get("completion") or {}
    if not completion:
        return []
    expected_all = completion.get("output_hashes") or {}
    bad = []
    for rel in m.get("required_outputs", []):
        row = _durable_state(rel, m, repo_root, expected_all.get(rel))
        if row["state"] not in (ALREADY,):
            bad.append(row)
    return bad


def cleanup(task: str, repo_root: Path = REPO_ROOT,

            keep_worktree: bool = False) -> dict:
    # NOTE: cleanup deliberately does NOT require_manifest_bound — the
    # avatar-lead legitimately updates a manifest after finish
    # (completion_commit, qa_status), and cleanup only ever deletes
    # resources recorded in this task's own state, each re-gated by
    # cleanup_allowed. The binding guarantee covers prepare/run/finish.
    m, _ = load_task(task, repo_root)
    state = read_state(m, repo_root)
    if state is None:
        raise BrokerError(f"task {m['task_id']} has no broker state; "
                          "nothing this broker created, nothing it may clean")

    # DURABLE COLLECTION IS A PRECONDITION OF DESTRUCTION.
    #
    # Removing the worktree is the whole point of cleanup, and it is also
    # the only copy of anything the lane wrote under `builds/`, which is
    # gitignored and therefore never travels with the completion commit.
    # Four W1 lanes lost their `result.json` exactly this way: a correct
    # cleanup, run after a correct integration, destroying a record
    # nobody had copied out.
    #
    # So cleanup refuses while a required output is worktree-only,
    # divergent or absent, and names each one. A lane with no completion
    # has not finished and has nothing to lose, so cleaning up after a
    # failed prepare stays possible.
    if not keep_worktree:
        pending = uncollected(task, repo_root)
        if pending:
            state["status"] = "failed"
            _event(state, "cleanup-refused-uncollected",
                   outputs=[r["output"] for r in pending])
            _write_state(state, m, repo_root)
            raise BrokerError(
                "refusing destructive cleanup: "
                + str(len(pending))
                + " required output(s) are not durable in the main "
                  "namespace — "
                + "; ".join(f"{r['output']} ({r['state']})"
                            for r in pending)
                + f". Run `python -m tools.af.broker collect "
                  f"{m['task_id']}` first. `builds/` is gitignored, so a "
                  f"worktree-only output does not survive this command "
                  f"and does not travel with the completion commit.")

    live = [r for r in state["resources"]
            if r.get("type") == "pid" and _pid_alive(int(r["pid"]))]
    if live:
        raise BrokerError(
            "refusing cleanup while this task's recorded processes are "
            "alive: " + ", ".join(str(r["pid"]) for r in live)
            + " — wait for them or let their owners exit; the broker "
            "never kills outside a job's own timeout")

    # The gate judges each deletion against the manifest WITH the
    # broker's own recorded resources — still this task's record only.
    effective = dict(m)
    effective["created_resources"] = [
        {k: v for k, v in r.items() if k in ("type", "path", "name", "pid",
                                             "note")}
        for r in state["resources"]]

    removed, kept, refused = [], [], []
    for res in effective["created_resources"]:
        allowed, why = af.cleanup_allowed(effective, res)
        if not allowed:
            refused.append({"resource": res, "why": why})
            continue
        if res["type"] not in ("worktree", "branch") or keep_worktree:
            kept.append(res)  # namespace, marker, logs, pids = evidence
            continue
        # ALREADY GONE IS NOT A REFUSAL. A second cleanup used to raise
        # `cleanup incomplete` -- "'worktrees/x' is not a working tree",
        # "branch not found" -- and set `status: failed`, turning a
        # correctly cleaned lane into a broken-looking one because
        # somebody ran the command twice. Found by the repeated-cleanup
        # regression this change ships with.
        if res["type"] == "worktree":
            if not (repo_root / res["path"]).exists():
                kept.append({**res, "note": "already removed"})
                continue
            gone = _git(repo_root, "worktree", "remove", "--force",
                        res["path"])
        else:
            present = _git(repo_root, "rev-parse", "--verify", "--quiet",
                           res["name"])
            if present.returncode != 0:
                kept.append({**res, "note": "already removed"})
                continue
            gone = _git(repo_root, "branch", "-D", res["name"])
        if gone.returncode == 0:
            removed.append({"resource": res})
        else:
            refused.append({"resource": res, "why": gone.stderr.strip()})

    if refused:
        state["status"] = "failed"
        _event(state, "cleanup-refused", refused=refused)
        _write_state(state, m, repo_root)
        raise BrokerError(f"cleanup incomplete: {refused}")
    state["status"] = "cleaned"
    _event(state, "cleaned", removed=[r["resource"]["type"] for r in removed],
           kept=[r["type"] for r in kept],
           # What survived, so a second cleanup and a later reader can
           # both see that the outputs were durable BEFORE the worktree
           # went, rather than inferring it from the files being there.
           outputs_durable=sorted(m.get("required_outputs", [])))
    _write_state(state, m, repo_root)
    return {"removed": removed, "kept": kept}


# ---------------------------------------------------------------------------
# status — read-only reporting from the per-task state files
# ---------------------------------------------------------------------------

def status(repo_root: Path = REPO_ROOT,
           task: str | None = None) -> list[dict]:
    rows = []
    for path in _task_files("task.state.json", repo_root):
        s = json.loads(path.read_text(encoding="utf-8"))
        if task and s.get("task_id") != task:
            continue
        jobs = s.get("jobs", [])
        rows.append({
            "task_id": s.get("task_id"),
            "status": s.get("status"),
            "base_sha": (s.get("base_sha") or "")[:12],
            "jobs": len(jobs),
            "last_exit": jobs[-1]["exit"] if jobs else None,
            "completion_commit": (s.get("completion") or {}).get("commit"),
        })
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    tail: list[str] = []
    if "--" in argv:
        split = argv.index("--")
        argv, tail = argv[:split], argv[split + 1:]

    parser = argparse.ArgumentParser(prog="broker")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "prepare", "finish", "rebase", "collect"):
        sub.add_parser(name).add_argument("task")
    p_run = sub.add_parser("run")
    p_run.add_argument("task")
    p_run.add_argument("--name", default="job")
    p_run.add_argument("--timeout", type=int, default=DEFAULT_JOB_TIMEOUT)
    p_bl = sub.add_parser("blender")
    p_bl.add_argument("task")
    p_bl.add_argument("--script", required=True)
    p_bl.add_argument("--timeout", type=int, default=DEFAULT_JOB_TIMEOUT)
    p_hs = sub.add_parser("handshake")
    p_hs.add_argument("task")
    p_hs.add_argument("--watch", type=int, default=0)
    p_st = sub.add_parser("status")
    p_st.add_argument("task", nargs="?")
    p_cl = sub.add_parser("cleanup")
    p_cl.add_argument("task")
    p_cl.add_argument("--keep-worktree", action="store_true")
    p_ro = sub.add_parser("reopen")
    p_ro.add_argument("task")
    p_ro.add_argument("--why", default=None,
                      help="what was adjudicated; it is logged verbatim")
    args = parser.parse_args(argv)
    root = args.repo_root

    try:
        if args.command == "validate":
            problems = validate_task(args.task, root)
            for p in problems:
                print(f"FAIL {p}")
            print("VALID" if not problems else f"{len(problems)} problem(s)")
            return 0 if not problems else 1
        if args.command == "prepare":
            state = prepare(args.task, root)
            m = af.load_manifest(Path(state["manifest_path"]))
            print(f"prepared {state['task_id']} at {state['base_sha'][:12]} "
                  f"-> worktree + branch + namespace claimed")
            print("worker terminal next step (absolute cd, per the "
                  "cwd-drift rule):")
            print(f"  cd {root / m['worktree_path']}")
            return 0
        if args.command == "run":
            if not tail:
                raise BrokerError("run needs a command after `--`")
            job = run_job(args.task, tail, root, name=args.name,
                          timeout=args.timeout)
            print(f"job {job['index']:03d}-{job['name']} pid {job['pid']} "
                  f"exit {job['exit']}"
                  + (" TIMED OUT" if job["timed_out"] else ""))
            return 0 if job["exit"] == 0 else 1
        if args.command == "blender":
            job = blender_job(args.task, args.script, tail, root,
                              timeout=args.timeout)
            print(f"blender job pid {job['pid']} exit {job['exit']}"
                  + (" TIMED OUT" if job["timed_out"] else ""))
            return 0 if job["exit"] == 0 else 1
        if args.command == "handshake":
            seen = handshake(args.task, root, watch=args.watch)
            for s in seen:
                print(f"{'LIVE' if s['alive'] else 'gone'} "
                      f"{s['task_id']} pid {s['pid']} ({s['worktree_path']})")
            print(f"{sum(s['alive'] for s in seen)} live sibling task(s)")
            return 0
        if args.command == "status":
            for row in status(root, args.task):
                print(json.dumps(row, sort_keys=True))
            return 0
        if args.command == "rebase":
            info = rebase(args.task, root)
            print(f"rebased {info['old_base'][:12]}… -> "
                  f"{info['new_base'][:12]}… "
                  f"(branch head {info['branch_head'][:12]}…)")
            for line in info["commits_now_in_base"]:
                print(f"  now base:   {line}")
            for path in info["reattributed_to_base"]:
                print(f"  re-attributed to base: {path}")
            print("lane re-opened; run `finish` to re-check the diff")
            return 0
        if args.command == "finish":
            completion = finish(args.task, root)
            print(f"finished at {completion['commit'][:12]}; "
                  f"{len(completion['output_hashes'])} output(s) hashed")
            return 0
        if args.command == "reopen":
            info = reopen(args.task, root, why=args.why)
            print(f"reopened {info['task_id']} -> {info['status']} "
                  f"(why: {info['why']})")
            for event in info["cleared_after"]:
                print(f"  cleared after: {event}")
            print("the refusal record is KEPT in lifecycle; run `finish` "
                  "once the reason is actually fixed")
            return 0
        if args.command == "collect":
            result = collect(args.task, root)
            for row in result["outputs"]:
                print(f"  {row['state']:16} {row['output']}")
            print(f"copied {result['copied']}; durable "
                  f"{'YES' if result['durable'] else 'NO'}")
            return 0 if result["durable"] else 1
        if args.command == "cleanup":
            result = cleanup(args.task, root,
                             keep_worktree=args.keep_worktree)
            print(f"removed {len(result['removed'])}, "
                  f"kept {len(result['kept'])} (evidence)")
            return 0
    except (BrokerError, af.TaskManifestError) as exc:
        print(f"broker: {exc}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
