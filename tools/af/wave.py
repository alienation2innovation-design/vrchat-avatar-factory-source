"""AF-WAVE — one operator command, N concurrent sanctioned workers.

This is an OPERATOR convenience layer over the launch architecture that
already exists. It invents no lifecycle. Specifically, it:

  - mints NO sanction and never touches .gary-dev-sessions/. Every worker
    is started by running the real Gary OS launcher, which mints one
    token and one marker per launch, deletes exactly its own marker on
    exit, and whose sweep never removes a live owner's file. N launches
    therefore give N independent sanctions with N independent lifetimes.
  - creates NO tasks, claims NO resources and widens NO ownership. A wave
    is a launch plan over manifests that agents/tasks/ already defines
    and `broker prepare` has already claimed. Preflight is read-only.
  - treats the BROKER as the authority on lane lifecycle. This module
    reports what task.state.json says; it never asserts a lane's status
    from its own process bookkeeping.

WHY IT REFUSES TO RUN INSIDE A WAVE WORKER
------------------------------------------
It used to refuse to run inside any Claude session at all, and the note
here said that a change needing the guard relaxed was a wrong change.
That warning was right about its own case — relaxing a control because
it is inconvenient is how controls die — and it is not what happened.
THE GUARD'S PREMISE WAS REMOVED UNDERNEATH IT.

The premise was: a sanctioned session cannot mint its own sanction, so a
session launching workers would be minting sanctions by proxy. Gary OS
ADR-028 deleted the Gatekeeper. A sanction no longer selects any
capability; what `gary-dev.cmd` still does is ATTRIBUTION (which human
deliberately started this, for which repo) plus credential isolation.
Minting attribution by proxy, for workers a Lead started on purpose, is
accurate rather than a leak — there is no longer any authority to
launder, because there is no longer any authority attached to the token.

WHAT IS STILL REAL IS RECURSION. A worker that could launch a wave gives
you a wave of waves, and that is exponential rather than merely untidy.
So the refusal is now keyed to process LINEAGE instead of to "am I inside
Claude": every worker this module spawns carries `AF_WAVE_WORKER`, and a
launch from a process holding it is refused. A Lead session — which is
what Gary drives — does not hold it and may launch.

`--dry-run` remains exempt everywhere, because it still spawns nothing.

WHY THE PROMPT GOES ON STDIN
-----------------------------
gary-dev.cmd collects its trailing arguments with `set ARGS=%ARGS% %1`
and hands them to claude. A multi-line prompt containing %, &, ^, | or
quotes would be mangled or would break the batch parse. `claude -p`
reads the prompt from stdin when none is given as an argument, so the
prompt travels as a file handle and cmd.exe never parses a byte of it.

CLI (run from the repo root, in an ORDINARY shell):

    af-wave.cmd <wave-id>                 preflight, launch, live board
    af-wave.cmd <wave-id> --no-wait       launch and return; no wave barrier
    af-wave.cmd <wave-id> --dry-run       validate everything, launch nothing
    af-wave.cmd <wave-id> --smoke         one lane, bounded read-only probe
    af-wave.cmd status <wave-id>          one-shot board
    af-wave.cmd stop   <wave-id>          terminate this wave's own workers
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import broker  # noqa: E402
import gitenv  # noqa: E402
import laneresult  # noqa: E402
import manifest as af  # noqa: E402
import workers as _workers  # noqa: E402

REPO_ROOT = af.REPO_ROOT
WAVE_SCHEMA_VERSION = "af-wave-0.1.0"
WAVES_DIR = "agents/waves"
WAVE_NAMESPACE_ROOT = "builds/_agents/_waves/"

# Any one of these in the environment means we are inside a Claude and/or
# sanctioned Gary OS session. GARY_OS_MODE is only a marker when it is
# actually set to dev; an empty value is an ordinary shell.
SANCTION_ENV_KEYS = (
    "GARY_OS_DEV_SESSION",
    "CLAUDECODE",
    "CLAUDE_CODE_ENTRYPOINT",
    "CLAUDE_CODE_SSE_PORT",
)
CREATE_NO_WINDOW = 0x08000000

#: Stamped on every worker this module spawns, and inherited by anything a
#: worker starts. Its PRESENCE is the only thing that refuses a launch now:
#: a wave may be launched from a Lead session, and may not be launched from
#: inside a lane of one.
WAVE_WORKER_ENV = "AF_WAVE_WORKER"
PLACEHOLDER = re.compile(r"\{\{([a-z_]+)\}\}")


class WaveError(Exception):
    """A wave refusal (fail closed, reason included)."""


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


#: How much of a lane's stdout to read when classifying why it stopped.
#: The terminal `result` line is last and these logs run to hundreds of
#: kilobytes, so read the tail rather than the file.
_TERMINAL_TAIL_BYTES = 65536

#: A lane stopped by the PROVIDER rather than by its own work. Data, not
#: branches, so the reason a board shows is greppable and a new provider
#: signature is one line.
BACKEND_SIGNATURES = (
    ("session limit", "BACKEND_LIMIT"),
    ("rate_limit", "BACKEND_LIMIT"),
    ('"api_error_status":429', "BACKEND_LIMIT"),
    ('"api_error_status":529', "BACKEND_OVERLOADED"),
    ("overloaded_error", "BACKEND_OVERLOADED"),
)


def terminal_cause(stdout_log):
    """Why a lane stopped, from ITS OWN stream-json. -> (cause, detail).

    (None, None) when the log says nothing about a provider fault --
    INCLUDING when it cannot be read. ABSENCE IS NOT A CLASSIFICATION: a
    lane whose log is missing keeps the verdict its exit code earns,
    because guessing here would let a genuinely broken lane hide behind
    a provider excuse.

    ONLY THE TERMINAL `result` LINE COUNTS. A `rate_limit_event` is a
    transient throttle the worker recovers from -- the Lead's own
    monitor filtered on one and declared a live, working lane dead.
    """
    if not stdout_log:
        return None, None
    path = Path(stdout_log)
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            if size > _TERMINAL_TAIL_BYTES:
                fh.seek(size - _TERMINAL_TAIL_BYTES)
            tail = fh.read().decode("utf-8", "replace")
    except OSError:
        return None, None

    # SPACE-INSENSITIVE ON BOTH HALVES. This looked for the compact
    # spelling while matching signatures with spaces squashed, so a
    # pretty-printed stream never found its terminal line at all and
    # every such lane silently classified as "no provider fault" -- the
    # exact false negative this function exists to prevent. Caught by
    # the regression's own fixtures, which use json.dumps.
    terminal = None
    for line in reversed(tail.splitlines()):
        if '"type":"result"' in line.replace(" ", ""):
            terminal = line
            break
    if terminal is None:
        return None, None

    squashed = terminal.replace(" ", "")
    for needle, cause in BACKEND_SIGNATURES:
        if needle.replace(" ", "") in squashed:
            # PARSE, don't slice. The slice looked for '"result":"'
            # and json.dumps writes '"result": "', so the detail came
            # back None on any stream that was not compact -- the same
            # space sensitivity that broke the terminal-line search one
            # line above. A line that will not parse still classifies;
            # only its human-readable detail is lost.
            detail = None
            try:
                detail = (json.loads(terminal).get("result") or None)
            except Exception:
                pass
            if isinstance(detail, str):
                detail = detail[:160]
            else:
                detail = None
            return cause, detail
    return None, None


def _parse_utc(stamp) -> datetime | None:
    if not stamp:
        return None
    try:
        return datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError:
        return None


def _git(repo_root: Path, *args: str,
         cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(cwd or repo_root), *args],
                          capture_output=True, text=True, timeout=120,
                          env=gitenv.git_env())


# ---------------------------------------------------------------------------
# The security boundary
# ---------------------------------------------------------------------------

def sanctioned_session_markers(env: dict | None = None) -> list[str]:
    """Which environment markers say we are inside a sanctioned session.

    NO LONGER A GATE. It was the input to the refusal that ADR-028's
    premise-removal retired; it survives as PROVENANCE, recorded on each
    run so a wave's record says whether a human drove it from an ordinary
    shell or a Lead session did. That is worth knowing and was never worth
    refusing.
    """
    env = os.environ if env is None else env
    found = [k for k in SANCTION_ENV_KEYS if env.get(k)]
    if str(env.get("GARY_OS_MODE", "")).strip().lower() == "dev":
        found.append("GARY_OS_MODE")
    return sorted(set(found))


def wave_worker_marker(env: dict | None = None) -> str | None:
    """The wave id this process is a WORKER for, if it is one.

    Set by `_spawn` on every child. Inherited, so it is true for anything
    a worker starts in turn -- which is exactly the property a depth guard
    needs, and one that no amount of environment sniffing for "am I inside
    Claude" could give.
    """
    env = os.environ if env is None else env
    return (env.get(WAVE_WORKER_ENV) or "").strip() or None


def refuse_if_worker() -> None:
    """Refuse a wave launched from inside a wave worker.

    Always judged against the REAL environment. There is deliberately no
    injection point here and no override flag: a guard you can ask to look
    the other way is not a guard. Tests clear the environment instead.

    This REPLACED a guard that refused any sanctioned session. See the
    module docstring: that guard's premise was that a session launching
    workers would mint sanctions by proxy, and ADR-028 removed the
    authority a sanction carried, so there is nothing left to launder.
    Recursion is the part that was always independently true.
    """
    worker_of = wave_worker_marker()
    if worker_of is None:
        return
    raise WaveError(
        f"refusing to launch from inside a worker of wave {worker_of!r} "
        f"({WAVE_WORKER_ENV} is set). A wave of waves is exponential, and a "
        "lane that wants more hands should say so in its result rather than "
        "spawn them. Run a wave from your Lead session or an ordinary "
        "PowerShell.\n"
        "(`--dry-run` is allowed anywhere: it spawns nothing.)")


# ---------------------------------------------------------------------------
# Wave definition
# ---------------------------------------------------------------------------

def waves_dir(repo_root: Path = REPO_ROOT) -> Path:
    return repo_root / WAVES_DIR


def wave_root(repo_root: Path = REPO_ROOT) -> Path:
    return repo_root / WAVE_NAMESPACE_ROOT


def load_wave(wave_id: str, repo_root: Path = REPO_ROOT) -> dict:
    path = waves_dir(repo_root) / f"{wave_id}.json"
    if not path.is_file():
        known = sorted(p.stem for p in waves_dir(repo_root).glob("*.json")
                       if not p.name.endswith(".schema.json")) \
            if waves_dir(repo_root).is_dir() else []
        raise WaveError(f"no wave definition for {wave_id!r} (looked for "
                        f"{path}). Known waves: {', '.join(known) or 'none'}")
    wave = json.loads(path.read_text(encoding="utf-8"))
    if wave.get("wave_id") != wave_id:
        raise WaveError(f"{path} declares wave_id "
                        f"{wave.get('wave_id')!r} but is named {wave_id!r}")
    return wave


def validate_wave(wave: dict, repo_root: Path = REPO_ROOT) -> list[str]:
    """Every reason this wave definition must not be used, at once."""
    problems: list[str] = []
    schema_path = waves_dir(repo_root) / f"{WAVE_SCHEMA_VERSION}.schema.json"
    if schema_path.is_file():
        try:
            from jsonschema import Draft202012Validator
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            for e in sorted(Draft202012Validator(schema).iter_errors(wave),
                            key=lambda e: list(e.path)):
                loc = "$." + ".".join(str(p) for p in e.path) if e.path else "$"
                problems.append(f"{loc}: {e.message}")
        except ImportError:                              # pragma: no cover
            problems.append("jsonschema is not installed; cannot validate")
    if problems:
        return problems

    ids = [lane["task_id"] for lane in wave["lanes"]]
    for task_id in sorted({t for t in ids if ids.count(t) > 1}):
        problems.append(f"$.lanes: duplicate task_id {task_id!r} — a lane "
                        "may appear in a wave exactly once")

    smoke = wave.get("smoke_task_id")
    if smoke and smoke not in ids:
        problems.append(f"$.smoke_task_id: {smoke!r} is not one of the lanes")

    for rel in (wave["prompt_template"], wave["smoke_prompt_template"],
                wave["protocol_doc"]):
        if not (repo_root / rel).is_file():
            problems.append(f"missing file: {rel}")

    for lane in wave["lanes"]:
        brief = lane.get("brief")
        if brief and not (repo_root / brief).is_file():
            problems.append(f"lane {lane['task_id']}: missing brief {brief}")

    excluded = {x["task_id"] for x in wave.get("excluded", [])}
    for clash in sorted(excluded & set(ids)):
        problems.append(f"$.excluded: {clash!r} is both excluded and a lane")
    return problems


def launcher_path(wave: dict) -> str:
    return os.environ.get("GARY_DEV_LAUNCHER") or wave["launcher"]


# ---------------------------------------------------------------------------
# Preflight — read-only, fail closed, every reason at once
# ---------------------------------------------------------------------------

def _worktree_registered(worktree: Path, repo_root: Path) -> bool:
    listing = _git(repo_root, "worktree", "list", "--porcelain").stdout
    return any(line.startswith("worktree ")
               and Path(line[9:].strip()).resolve() == worktree.resolve()
               for line in listing.splitlines())


def lane_preflight(lane: dict, repo_root: Path, relaunch: bool) -> dict:
    """Everything that must be true before this lane may be launched."""
    task_id = lane["task_id"]
    row: dict = {"task_id": task_id, "label": lane.get("label", task_id),
                 "problems": [], "manifest": None, "state": None,
                 "worktree_abs": None, "branch_head": None}
    problems = row["problems"]

    try:
        manifest_path = broker.find_manifest_path(task_id, repo_root)
    except broker.BrokerError as exc:
        problems.append(str(exc))
        return row

    problems += broker.validate_task(task_id, repo_root)
    try:
        m = af.load_manifest(manifest_path)
        af.require_valid(m)
    except (af.TaskManifestError, OSError, ValueError) as exc:
        problems.append(f"manifest unreadable: {exc}")
        return row
    row["manifest"] = m

    # E0 LANES ARE NOT LAUNCHABLE. Reported as a problem rather than
    # raised, because that is this function's contract: it returns a row
    # whose `problems` list is the answer and it has no `ok` key. Raising
    # here would crash the wave instead of withholding one lane.
    from factory.fidelity import e0quarantine
    from factory.fidelity.identity import FidelityRefused
    try:
        if e0quarantine.manifest_version(repo_root, m["task_id"]) ==                 e0quarantine.V2_MANIFEST:
            e0quarantine.guard("SPAWN", "lane %r" % m["task_id"])
    except FidelityRefused as exc:
        problems.append(str(exc))
        return row

    worktree = repo_root / m["worktree_path"]
    row["worktree_abs"] = str(worktree.resolve()) if worktree.exists() \
        else str(worktree)

    state = broker.read_state(m, repo_root)
    row["state"] = state
    if state is None:
        problems.append("not prepared: no task.state.json — run "
                        f"`python tools/af/broker.py prepare {task_id}`")
    else:
        if state.get("status") not in ("prepared", "running"):
            problems.append(f"not prepared: broker state is "
                            f"{state.get('status')!r}")
        try:
            broker.require_manifest_bound(state, manifest_path)
        except broker.BrokerError as exc:
            problems.append(f"manifest drift: {exc}")

    if not worktree.is_dir():
        problems.append(f"worktree missing: {worktree}")
    elif not _worktree_registered(worktree, repo_root):
        problems.append(f"worktree not registered with git: {worktree}")
    else:
        dirty = _git(repo_root, "status", "--porcelain", cwd=worktree)
        if dirty.stdout.strip():
            problems.append("worktree has uncommitted changes; a lane must "
                            "start clean")

    head = _git(repo_root, "rev-parse", m["branch"])
    if head.returncode:
        problems.append(f"branch {m['branch']} does not exist")
    else:
        row["branch_head"] = head.stdout.strip()
        if row["branch_head"] != m["base_sha"] and not relaunch:
            ahead = _git(repo_root, "rev-list", "--count",
                         f"{m['base_sha']}..{m['branch']}").stdout.strip()
            problems.append(
                f"branch is ahead of base by {ahead or '?'} commit(s) — this "
                "lane has already done work. Pass --relaunch to launch it "
                "anyway.")
    return row


def preflight(wave: dict, repo_root: Path = REPO_ROOT,
              lanes: list[str] | None = None, relaunch: bool = False) -> dict:
    problems = validate_wave(wave, repo_root)
    selected = [lane for lane in wave["lanes"]
                if lanes is None or lane["task_id"] in lanes]
    if lanes:
        unknown = sorted(set(lanes) - {x["task_id"] for x in wave["lanes"]})
        problems += [f"--lanes: {u!r} is not in wave {wave['wave_id']!r}"
                     for u in unknown]
    if not selected:
        problems.append("no lanes selected")

    rows = [lane_preflight(lane, repo_root, relaunch) for lane in selected]

    # Cross-lane exclusivity, over the lanes ACTUALLY being launched.
    manifests = [r["manifest"] for r in rows if r["manifest"]]
    problems += [f"{e['path']}: {e['message']}"
                 for e in af.namespace_conflicts(manifests)]
    seen: dict[str, str] = {}
    for m in manifests:
        key = str((repo_root / m["worktree_path"]).resolve()).lower()
        if key in seen:
            problems.append(f"worktree collision: {m['task_id']} and "
                            f"{seen[key]} both target {m['worktree_path']}")
        seen[key] = m["task_id"]

    ok = not problems and all(not r["problems"] for r in rows)
    return {"ok": ok, "problems": problems, "lanes": rows}


# ---------------------------------------------------------------------------
# prepare — the wave-level claim, so N lanes cost ONE command
#
# `launch` refuses any lane that was not broker-prepared, and there was
# no wave-level prepare, so an N-lane wave cost N hand-typed broker
# commands before the one command that was supposed to be the whole
# operator interface. This closes that.
#
# There used to be an asymmetry here: `prepare` was ungated and `launch`
# refused any sanctioned session, because a session "may not mint
# sanctions by proxy". ADR-028 removed the authority a sanction carried,
# so that reason is gone and both commands are now Lead work. What both
# still refuse is a launch from inside a WORKER, which is recursion.
#
# CROSS-LANE EXCLUSIVITY IS CHECKED BEFORE ANY MUTATION. Preparing lane
# A and only then discovering it collides with lane B would leave half a
# wave claimed on disk, and the operator holding a cleanup they did not
# ask for.
# ---------------------------------------------------------------------------

def prepare_wave(wave_id: str, repo_root: Path = REPO_ROOT,
                 lanes: list[str] | None = None,
                 dry_run: bool = False) -> dict:
    """Claim every lane of a wave. Idempotent, and every reason at once.

    A lane already `prepared` or `running` is reported `already` and
    left completely alone — re-running this after fixing one manifest
    prepares the remainder and touches nothing that was working.

    TWO KINDS OF FAULT, TWO SCOPES, said here rather than inferred:

      * a WAVE-level fault (an invalid wave file, two lanes claiming
        overlapping namespaces or the same worktree) refuses the whole
        prepare and claims nothing, because the fault is about the SET;
      * a LANE-level fault (that one manifest does not validate, that
        one lane is already `finished`) refuses only that lane. The
        healthy lanes are claimed, the report names the sick one, and
        the next run picks it up. A lane that was skipped cannot collide
        with anything, because `broker.prepare` re-runs the full
        cross-manifest check against the committed set when it is
        eventually claimed.
    """
    wave = load_wave(wave_id, repo_root)
    problems = validate_wave(wave, repo_root)
    selected = [lane for lane in wave["lanes"]
                if lanes is None or lane["task_id"] in lanes]
    if lanes:
        unknown = sorted(set(lanes) - {x["task_id"] for x in wave["lanes"]})
        problems += [f"--lanes: {u!r} is not in wave {wave['wave_id']!r}"
                     for u in unknown]
    if not selected:
        problems.append("no lanes selected")

    # Read every manifest first: nothing below may mutate until the
    # whole set has been shown to be mutually exclusive.
    rows: list[dict] = []
    manifests: list[dict] = []
    for lane in selected:
        task_id = lane["task_id"]
        row = {"task_id": task_id, "label": lane.get("label", task_id),
               "action": "refused", "why": None, "problems": [],
               "worktree": None, "branch": None}
        rows.append(row)
        try:
            manifest_path = broker.find_manifest_path(task_id, repo_root)
            m = af.require_valid(af.load_manifest(manifest_path))
        except (broker.BrokerError, af.TaskManifestError, OSError,
                ValueError) as exc:
            row["problems"].append(str(exc))
            continue
        manifests.append(m)
        row["worktree"] = m["worktree_path"]
        row["branch"] = m["branch"]
        state = broker.read_state(m, repo_root)
        if state is not None and state.get("status") in ("prepared",
                                                         "running"):
            row["action"] = "already"
            row["why"] = f"broker state is {state.get('status')!r}"
            continue
        if state is not None:
            row["action"] = "refused"
            row["problems"].append(
                f"broker state is {state.get('status')!r}, not preparable; "
                f"`python tools/af/broker.py cleanup {task_id}` first if "
                f"this lane is finished with")
            continue
        row["action"] = "prepare"
        row["problems"] += broker.validate_task(task_id, repo_root)
        if row["problems"]:
            row["action"] = "refused"

    problems += [f"{e['path']}: {e['message']}"
                 for e in af.namespace_conflicts(manifests)]
    seen: dict[str, str] = {}
    for m in manifests:
        key = str((repo_root / m["worktree_path"]).resolve()).lower()
        if key in seen:
            problems.append(f"worktree collision: {m['task_id']} and "
                            f"{seen[key]} both target {m['worktree_path']}")
        seen[key] = m["task_id"]

    result = {"wave_id": wave_id, "dry_run": bool(dry_run),
              "problems": problems, "lanes": rows, "ok": False,
              "prepared": [], "already": [], "refused": []}

    # A wave-level fault (a bad wave file, a namespace collision) refuses
    # the WHOLE prepare: those faults are about the set, so claiming any
    # member of it would be claiming against a set nobody validated.
    if problems or dry_run:
        for row in rows:
            if row["action"] == "prepare" and problems:
                row["action"] = "refused"
                row["why"] = "the wave itself did not validate"
        result["ok"] = not problems and not any(
            r["problems"] for r in rows)
        _tally(result)
        return result

    for row in rows:
        if row["action"] != "prepare":
            continue
        try:
            state = broker.prepare(row["task_id"], repo_root)
            row["action"] = "prepared"
            row["why"] = f"claimed at {state.get('base_sha', '')[:12]}"
        except (broker.BrokerError, af.TaskManifestError, OSError) as exc:
            row["action"] = "refused"
            row["why"] = str(exc)
            row["problems"].append(str(exc))

    result["ok"] = not any(r["problems"] for r in rows)
    _tally(result)
    return result


def _tally(result: dict) -> None:
    for key, wanted in (("prepared", ("prepare", "prepared")),
                        ("already", ("already",)),
                        ("refused", ("refused",))):
        result[key] = [r["task_id"] for r in result["lanes"]
                       if r["action"] in wanted]


# ---------------------------------------------------------------------------
# collect — N lanes into ONE report the Lead can act on
#
# `status` answers "are they still running". It does not answer the
# question integration actually asks: did each lane deliver, is its
# evidence still the evidence it finished with, and what is left for a
# human to decide? That was assembled by hand out of N broker states and
# N free-form result.json files.
#
# THE OUTPUT-DRIFT CHECK IS THE NEW ONE. `finish` records a sha256 for
# every required output and nothing ever looked at it again, so an
# output edited after finish -- by a rerun, a stray tool, an integration
# that touched the wrong tree -- read as the finished artifact. This is
# the same defect class as the parity chain's "digest at build time
# versus digest now", and it is checked the same way: by comparison.
#
# READ-ONLY. Collect measures; it never repairs, never re-runs a lane and
# never marks anything integrated.
# ---------------------------------------------------------------------------

def collect_wave(wave_id: str, repo_root: Path = REPO_ROOT,
                 lanes: list[str] | None = None) -> dict:
    """One consolidated, machine-readable report over a wave's lanes."""
    wave = load_wave(wave_id, repo_root)
    problems = validate_wave(wave, repo_root)
    selected = [lane for lane in wave["lanes"]
                if lanes is None or lane["task_id"] in lanes]
    if lanes:
        unknown = sorted(set(lanes) - {x["task_id"] for x in wave["lanes"]})
        problems += [f"--lanes: {u!r} is not in wave {wave['wave_id']!r}"
                     for u in unknown]

    rows = [_collect_lane(lane, repo_root) for lane in selected]

    decisions = [{"task_id": r["task_id"], **item}
                 for r in rows for item in r["open_for_the_lead"]]
    blockers = [{"task_id": r["task_id"], **item}
                for r in rows for item in r["blockers"]]
    ready = [r["task_id"] for r in rows if r["integration_ready"]]
    not_ready = [r["task_id"] for r in rows if not r["integration_ready"]]

    return {
        "schema": "af-wave-collection/1",
        "wave_id": wave_id,
        "utc": _utc(),
        "problems": problems,
        "lanes": rows,
        "integration_ready": ready,
        "not_integration_ready": not_ready,
        "open_for_the_lead": decisions,
        "blockers": blockers,
        # `ok` is deliberately NOT "every lane delivered". It is "nothing
        # here is unreadable or drifted" — whether the wave's FINDINGS
        # are good is the Lead's judgement and never this function's.
        "ok": not problems and not not_ready,
    }


def _collect_lane(lane: dict, repo_root: Path) -> dict:
    task_id = lane["task_id"]
    row: dict = {
        "task_id": task_id, "label": lane.get("label", task_id),
        "broker_status": None, "commit": None,
        "outputs": [], "drifted_outputs": [], "missing_outputs": [],
        "diff_scope_violations": [], "conformance": laneresult.ABSENT,
        "outcome": None, "headline": None, "tests": [],
        "open_for_the_lead": [], "blockers": [],
        "problems": [], "integration_ready": False,
    }
    try:
        manifest_path = broker.find_manifest_path(task_id, repo_root)
        m = af.require_valid(af.load_manifest(manifest_path))
    except (broker.BrokerError, af.TaskManifestError, OSError,
            ValueError) as exc:
        row["problems"].append(str(exc))
        return row

    row["qa_status"] = m.get("qa_status")
    row["integration_status"] = m.get("integration_status")

    state = broker.read_state(m, repo_root)
    if state is None:
        row["problems"].append("no broker state; this lane never ran")
        return row
    row["broker_status"] = state.get("status")
    completion = state.get("completion") or {}
    row["commit"] = completion.get("commit")

    if state.get("status") != "finished" or not row["commit"]:
        row["problems"].append(
            f"broker status is {state.get('status')!r}; only a finished "
            f"lane carries evidence to integrate")

    # Did the evidence move after finish? Compare, never trust.
    for rel, recorded in sorted(
            (completion.get("output_hashes") or {}).items()):
        path = repo_root / rel
        if not path.is_file():
            row["missing_outputs"].append(rel)
            continue
        now = _sha256_file(path)
        row["outputs"].append({"path": rel, "sha256": now,
                               "unchanged": now == recorded})
        if now != recorded:
            row["drifted_outputs"].append(
                {"path": rel, "at_finish": recorded, "now": now})
    if row["missing_outputs"]:
        row["problems"].append(
            "required outputs recorded at finish are gone: "
            + ", ".join(row["missing_outputs"]))
    if row["drifted_outputs"]:
        row["problems"].append(
            "outputs changed since finish, so the recorded evidence is "
            "not the evidence on disk: "
            + ", ".join(d["path"] for d in row["drifted_outputs"]))

    # Re-check scope against the finished commit rather than believing
    # the state's own note that it was clean.
    if row["commit"]:
        try:
            violations = af.diff_scope_violations(m, repo_root,
                                                  to_ref=row["commit"])
        except af.TaskManifestError as exc:
            row["problems"].append(f"diff scope unanswerable: {exc}")
        else:
            row["diff_scope_violations"] = violations
            if violations:
                row["problems"].append(
                    "branch touched paths outside owned_paths: "
                    + ", ".join(violations))

    report = laneresult.classify(m, repo_root)
    row.update({k: report[k] for k in
                ("conformance", "outcome", "headline", "tests",
                 "open_for_the_lead", "blockers")})
    if report["conformance"] == laneresult.MALFORMED:
        row["problems"] += report["problems"]

    # INTEGRATION-READINESS IS NOT INFERRED HERE. Until now this line was
    # the single decision point, and it derived the answer from process
    # completion plus output hashes -- which is to say, from the fact that
    # a worker exited and its files did not move. Neither says anything
    # about whether the work may be USED.
    #
    # A lane that filed an af-lane-result/2 evidence chain gets its answer
    # from the shared validator instead, so a QUARANTINED_UNMEASURED lane
    # -- terminal, durably collected, adoptable by nobody -- cannot be
    # called integration-ready by a route that only looked at exit codes.
    # A legacy lane keeps the old reading, and says so.
    row["integration_ready"] = not row["problems"]
    row["integration_ready_basis"] = "no problems were found by this route"
    if not row["problems"]:
        disposition = _lane_disposition(m, repo_root)
        if disposition is not None:
            row["disposition"] = disposition.to_dict()
            row["integration_ready"] = disposition.integration_ready
            row["integration_ready_basis"] = (
                "factory.fidelity.collectability, from the lane's own "
                "evidence chain: %s" % disposition.why)
            if not disposition.integration_ready:
                row["problems"].append(
                    "outcome %s: %s" % (disposition.outcome, disposition.why))
    from factory.qa import packet_guard as _PG
    region_only = _PG.scan_directory(repo_root / m["output_namespace"])
    if region_only:
        row["integration_ready"] = False
        row["integration_ready_basis"] = "the lane's output holds a REGION_ONLY diagnostic packet (packet_guard); exit 0 is not readiness"
        row["problems"].append("REGION_ONLY packet in the lane output: " + ", ".join(region_only[:3]))
    return row


def _lane_disposition(m: dict, repo_root: Path):
    """The lane's validated disposition, or None for a legacy lane.

    None means "this lane filed no evidence chain, so there is nothing
    here to validate and the old reading stands" -- NOT "it is fine".
    The caller keeps its own answer in that case and records that it did.
    """
    from factory.fidelity import collectability as _collect
    from factory.fidelity.identity import FidelityRefused

    namespace = repo_root / m["output_namespace"]
    try:
        result = json.loads((namespace / laneresult.RESULT_BASENAME)
                            .read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if result.get("schema_version") != _collect.V2_SCHEMA_VERSION:
        return None

    def _read(basename):
        try:
            return json.loads((namespace / basename).read_text(
                encoding="utf-8"))
        except (OSError, ValueError):
            return None

    receipt = _read(laneresult.RECEIPT_BASENAME)
    certificate = _read(laneresult.CERTIFICATE_BASENAME)
    state = _read("task.state.json") or {}
    try:
        return _collect.validate_evidence_binding(
            certificate, receipt, result,
            _collect.read_receipt_anchor(state), manifest=m,
            repo_root=repo_root)
    except FidelityRefused as exc:
        raise BrokerLikeEvidenceError(
            "%s filed an %s evidence chain that does not validate: %s"
            % (m["task_id"], _collect.V2_SCHEMA_VERSION, exc))


class BrokerLikeEvidenceError(RuntimeError):
    """A wave-side evidence failure.

    Named rather than folded into the lane's `problems` list, because a
    chain that does not validate is not the same kind of fact as a
    missing output: one says the work is incomplete, the other says the
    record of it cannot be trusted.
    """


def _sha256_file(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Deterministic prompt generation
# ---------------------------------------------------------------------------

def render_template(text: str, values: dict) -> str:
    rendered = PLACEHOLDER.sub(
        lambda m: str(values[m.group(1)]) if m.group(1) in values
        else m.group(0), text)
    leftover = sorted(set(PLACEHOLDER.findall(rendered)))
    if leftover:
        raise WaveError("unresolved placeholder(s) in template: "
                        + ", ".join("{{%s}}" % k for k in leftover))
    return rendered


def _bullets(items) -> str:
    return "\n                     ".join(items) if items else "(none)"


def prompt_values(wave: dict, m: dict, repo_root: Path,
                  smoke: bool = False) -> dict:
    task_id = m["task_id"]
    lane = next((x for x in wave["lanes"] if x["task_id"] == task_id), {})
    brief = lane.get("brief") or f"docs/rc1g/{task_id}.md"
    watch = wave["smoke_handshake_watch_seconds"] if smoke \
        else wave["handshake_watch_seconds"]
    return {
        "milestone": wave["milestone"],
        "wave_id": wave["wave_id"],
        "task_id": task_id,
        "role": m["role"],
        "branch": m["branch"],
        "base_sha": m["base_sha"],
        "worktree_abs": str((repo_root / m["worktree_path"]).resolve()),
        "broker_abs": str((repo_root / "tools" / "af" / "broker.py").resolve()),
        "handshake_watch": watch,
        "output_namespace": m["output_namespace"],
        "owned_paths": _bullets(m.get("owned_paths") or []),
        "forbidden_paths": _bullets(m.get("forbidden_paths") or []),
        "required_tests": _bullets(m.get("required_tests") or []),
        "required_outputs": _bullets(m.get("required_outputs") or []),
        "manifest_rel": f"agents/tasks/{task_id}.json",
        "brief_rel": brief,
        "protocol_rel": wave["protocol_doc"],
    }


def build_prompt(wave: dict, m: dict, repo_root: Path = REPO_ROOT,
                 smoke: bool = False) -> str:
    rel = wave["smoke_prompt_template"] if smoke else wave["prompt_template"]
    template = (repo_root / rel).read_text(encoding="utf-8")
    return render_template(template, prompt_values(wave, m, repo_root, smoke))


# ---------------------------------------------------------------------------
# Worker command — always THROUGH the launcher, never claude directly
# ---------------------------------------------------------------------------

def _is_cursor(launcher: str) -> bool:
    name = Path(launcher).name.lower()
    return "cursor-agent" in name or name.split(".")[0] == "agent"


def worker_argv(wave: dict, worktree_abs: str = "") -> list[str]:
    """The command that starts one worker, in ITS OWN launcher's flags.

    `cmd.exe /c <launcher>` is not ceremony: that cmd.exe IS the session
    owner. gary-dev.cmd's `devsession claim` records its parent's pid and
    creation time, and the same shell runs `close` after claude exits, so
    the marker's lifetime is exactly the session's. Popen cannot exec a
    .cmd directly anyway.

    The prompt is deliberately absent — it arrives on stdin, and BOTH CLIs
    read it there. Measured against the installed binary, not assumed.

    THIS USED TO EMIT ONE SHAPE FOR EVERY LAUNCHER, and the shape was
    Claude Code's: `<project_id> -p --output-format stream-json --verbose`.
    af-w2 points `launcher` at cursor-agent, whose CLI has no `--verbose`
    at all -- so every af-w2 worker died instantly with

        error: unknown option '--verbose'

    and the wave could never have run, whatever any authority layer did or
    did not permit. It was never launched, so nothing found out.

    The Cursor flags below are read from the installed CLI's own `--help`
    (2026.08.31-4057e58), and match `garyos/fanout.py`, which has been
    driving Cursor lanes correctly all along:

      --print                 non-interactive, full tool access
      --output-format         stream-json, same as the Claude lane
      --trust                 do not prompt about the workspace
      --force                 allow-unless-denied; without it a writing
                              worker edits nothing and reports success
                              having done nothing
      --workspace <abs>       THE LANE'S OWN WORKTREE. Structural rather
                              than a `cd` the prompt asks for politely.
                              Deliberately never `--worktree`, which would
                              cut a tree under ~/.cursor/worktrees, outside
                              the repo and invisible to the broker.

    WHY THE CLAUDE LANE CARRIES `--permission-prompts none`.

    The launcher already passes `--permission-mode bypassPermissions`
    (gary-dev.cmd), so in the normal case nothing prompts and this flag is
    inert. It exists for the ABNORMAL case. Gary was being asked to approve
    ordinary engineering tool calls by worker sessions, and the failure was
    invisible from inside: a worker blocked on a dialog looks exactly like a
    worker that is thinking, and the tool cannot see its own prompts -- only
    the human in front of the UI can. `none` means "nobody answers: anything
    that would prompt is DENIED automatically; the permission mode still
    decides everything else". So a permission fault becomes a denial recorded
    in the lane's own stream-json and a non-zero exit, instead of a silent
    stall that spends a human's attention and a wave's wall-clock.

    It is belt-and-braces, NOT a substitute for the bypass flag, and it grants
    nothing: `none` can only ever deny more than `host`.
    """
    launcher = launcher_path(wave)
    if not _is_cursor(launcher):
        return ["cmd.exe", "/c", launcher, wave["project_id"],
                "-p", "--output-format", "stream-json", "--verbose",
                "--permission-prompts", "none"]

    argv = ["cmd.exe", "/c", launcher,
            "--print", "--output-format", "stream-json",
            "--trust", "--force"]
    if worktree_abs:
        argv += ["--workspace", worktree_abs]
    if wave.get("model"):
        argv += ["--model", wave["model"]]
    return argv


# ---------------------------------------------------------------------------
# Run layout
# ---------------------------------------------------------------------------

def new_run_id() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def run_dir(wave_id: str, run_id: str, repo_root: Path = REPO_ROOT) -> Path:
    return wave_root(repo_root) / wave_id / run_id


def latest_run(wave_id: str, repo_root: Path = REPO_ROOT) -> Path | None:
    base = wave_root(repo_root) / wave_id
    runs = sorted((p for p in base.glob("*/wave.json")), key=lambda p: p.name)
    return runs[-1].parent if runs else None


# ---------------------------------------------------------------------------
# Overlap arithmetic — the question this whole wave exists to answer
# ---------------------------------------------------------------------------

def lane_windows(rows: list[dict]) -> list[dict]:
    """Each lane's execution window, from the BROKER's own lifecycle
    timestamps. A lane with no timestamps contributes nothing — absence of
    evidence is not evidence of overlap."""
    windows = []
    for row in rows:
        events = ((row.get("state") or {}).get("lifecycle") or [])
        windows.append({
            "task_id": row["task_id"],
            "start": events[0].get("utc") if events else None,
            "end": events[-1].get("utc") if events else None,
        })
    return windows


def overlaps(windows: list[dict]) -> dict:
    parsed = [(w["task_id"], _parse_utc(w["start"]), _parse_utc(w["end"]))
              for w in windows]
    parsed = [(t, s, e) for t, s, e in parsed if s and e]
    found = []
    for i, (ta, sa, ea) in enumerate(parsed):
        for tb, sb, eb in parsed[i + 1:]:
            start, end = max(sa, sb), min(ea, eb)
            seconds = (end - start).total_seconds()
            if seconds > 0:
                found.append({"a": ta, "b": tb,
                              "overlap_seconds": round(seconds, 1),
                              "window": [start.isoformat(), end.isoformat()]})
    found.sort(key=lambda o: -o["overlap_seconds"])
    return {
        "lanes_with_timestamps": len(parsed),
        "overlapping_pairs": len(found),
        "max_overlap_seconds": found[0]["overlap_seconds"] if found else 0.0,
        "overlaps": found[:20],
        "verdict": ("ACTUAL TEMPORAL PARALLELISM OBSERVED" if found else
                    "NO OVERLAP OBSERVED - nothing has yet been shown to "
                    "run at the same time"),
    }


# ---------------------------------------------------------------------------
# Board — one console, composed from the broker's state, not our guesses
# ---------------------------------------------------------------------------

def board_rows(wave: dict, repo_root: Path, record: dict) -> list[dict]:
    by_task = {w["task_id"]: w for w in record.get("workers", [])}
    rows = []
    for lane in wave["lanes"]:
        task_id = lane["task_id"]
        worker = by_task.get(task_id, {})
        try:
            m = af.load_manifest(broker.find_manifest_path(task_id, repo_root))
            state = broker.read_state(m, repo_root) or {}
        except (broker.BrokerError, af.TaskManifestError, OSError):
            m, state = {}, {}
        completion = state.get("completion") or {}
        backend_cause = backend_detail = None
        alive = (broker._pid_alive(int(worker["pid"]))
                 if worker.get("pid") and worker.get("exit") is None
                 else False)

        if completion.get("commit"):
            status = "PASS"
        elif worker.get("exit") not in (None, 0):
            # A LANE KILLED BY THE PROVIDER IS NOT A LANE THAT FAILED ITS
            # WORK. Both exit non-zero, and both used to read FAILED, so a
            # session-limit 429 was indistinguishable from red tests.
            backend_cause, backend_detail = terminal_cause(
                worker.get("stdout_log"))
            status = backend_cause or "FAILED"
        elif alive:
            status = "RUNNING"
        elif worker.get("exit") == 0:
            status = "EXITED"
        elif worker:
            status = "GONE"
        else:
            status = "WAITING"

        started = _parse_utc(worker.get("started_utc"))
        ended = _parse_utc(worker.get("ended_utc"))
        rows.append({
            "task_id": task_id,
            "label": lane.get("label", task_id),
            "status": status,
            "alive": alive,
            "pid": worker.get("pid"),
            "exit": worker.get("exit"),
            "broker_status": state.get("status"),
            "handshakes": len(state.get("sightings") or []),
            "backend_detail": backend_detail,
            "commit": (completion.get("commit") or "")[:7] or None,
            "outputs": len(completion.get("output_hashes") or {}),
            "elapsed": _elapsed(started, ended),
            "state": state,
            "stdout_log": worker.get("stdout_log"),
        })
    return rows


def _elapsed(started, ended) -> str:
    if not started:
        return "--:--"
    delta = (ended or datetime.now(timezone.utc)) - started
    if delta < timedelta(0):
        delta = timedelta(0)
    total = int(delta.total_seconds())
    return f"{total // 60:02d}:{total % 60:02d}"


def render_board(wave: dict, rows: list[dict], started: datetime | None,
                 run_id: str) -> str:
    lines = [f"{wave['milestone']} {wave['wave_id'].upper()}   run {run_id}",
             ""]
    width = max([len(r["label"]) for r in rows] + [12])
    # The status column is measured, not guessed. BACKEND_LIMIT is 13
    # characters against the old hard-coded 8, so it overflowed and
    # pushed every following column out of line on exactly the runs
    # where the board most needed to be readable.
    swidth = max([len(r["status"]) for r in rows] + [8])
    for row in rows:
        commit = row["commit"] or ""
        hs = f"hs{row['handshakes']}" if row["handshakes"] else "   "
        lines.append(f"  {row['label']:<{width}}  {row['status']:<{swidth}} "
                     f"{row['elapsed']:>6}  {hs:<4} {commit}")
        # A CLASSIFICATION NOBODY READS IS NOT A CLASSIFICATION. The
        # whole point of telling a provider fault apart from a work
        # failure is that the reader sees WHY, so the provider's own
        # words go on the board rather than only into the JSON.
        if row.get("backend_detail"):
            lines.append(f"  {'':<{width}}  {'':<{swidth}} "
                         f"     -> {row['backend_detail']}")
    conc = overlaps(lane_windows(rows))
    active = sum(1 for r in rows if r["status"] == "RUNNING")
    lines += [
        "",
        f"  ACTIVE WORKERS: {active}    "
        f"OVERLAPPING: {'YES' if conc['overlapping_pairs'] else 'no'} "
        f"({conc['overlapping_pairs']} pair(s), "
        f"max {conc['max_overlap_seconds']:.0f}s)",
        f"  ELAPSED: {_elapsed(started, None)}    "
        f"detail in per-lane logs (af-wave.cmd status {wave['wave_id']})",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Launch
# ---------------------------------------------------------------------------

def _spawn(argv: list[str], prompt_path: Path, stdout_log: Path,
           stderr_log: Path, repo_root: Path, wave_id: str = ""):
    """One worker: its own launcher shell, its own logs, no visible window.

    CREATE_NO_WINDOW keeps the owner cmd.exe off Gary's desktop without
    detaching it — the shell still lives for the session and still runs
    `devsession close`, which is what makes the marker's lifetime correct.
    """
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = CREATE_NO_WINDOW
    # The depth mark. Inherited by everything the worker starts, which is
    # what makes `refuse_if_worker` a lineage check rather than a guess.
    kwargs["env"] = {**os.environ, WAVE_WORKER_ENV: wave_id or "1"}
    stdin_fh = open(prompt_path, "rb")
    out_fh = open(stdout_log, "wb")
    err_fh = open(stderr_log, "wb")
    try:
        proc = subprocess.Popen(argv, cwd=str(repo_root), stdin=stdin_fh,
                                stdout=out_fh, stderr=err_fh, **kwargs)
    finally:
        stdin_fh.close()
        out_fh.close()
        err_fh.close()
    return proc


def _image_name(pid: int) -> str | None:
    if os.name != "nt":
        return None
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH",
                              "/FO", "CSV"], capture_output=True, text=True,
                             timeout=10).stdout.strip()
    except Exception:                                    # noqa: BLE001
        return None
    return out.split(",")[0].strip('"') if out.startswith('"') else None


#: Said at the top of every launch record, and printed before the board.
#:
#: THIS COST A FLEET, TWICE, ON 2026-09-08. `launch` does not return
#: when the workers start -- it renders a live board and blocks for the
#: LIFETIME OF THE LANES. Run under `timeout 280`, it was killed at
#: 4:29 with every lane still RUNNING, and the workers died with it.
#: Then the same mistake killed the second wave at 4:30 while the first
#: loss was being reported.
#:
#: The lanes' broker state stayed `prepared`, so a relaunch works and
#: nothing needs cleaning up. What is gone is the elapsed time, and the
#: only visible symptom is a fleet that stopped.
LAUNCH_BLOCKS_NOTICE = (
    "af-wave launch BLOCKS for the lifetime of its lanes. Do not wrap "
    "it in a timeout: killing the launcher kills the workers. Background "
    "it instead and watch progress with `af-wave status` or "
    "`frontier.live_workers_detail()`."
)


def _admits_another(already_started: int) -> tuple[bool, str]:
    """May this launcher start one more worker right now?

    Delegates to `frontier.memory_admits`, which owns the floor and the
    per-worker cost -- there is no second opinion about memory in this
    file, because two limits that can disagree are worse than one.

    `already_started` is charged against the live reading. A worker
    spawned seconds ago has not grown into its footprint yet, so the
    machine still looks free and the same headroom would be admitted
    again and again inside one wave.

    FAILS CLOSED. If the probe cannot answer, nothing is admitted: not
    knowing how much memory is free is not the same as there being
    plenty, and this is the boundary where being wrong costs a fleet.
    """
    try:
        from tools.af import frontier
    except Exception as exc:                       # pragma: no cover
        return False, f"the memory probe could not be imported: {exc}"
    admits, why = frontier.memory_admits()
    remaining = admits - already_started
    if remaining <= 0:
        return False, (f"{why}; {already_started} already started in this "
                       f"wave, so {remaining} remain")
    return True, (f"{why}; {already_started} already started, "
                  f"{remaining} remain")


def _arm_kill_notice(wave_id: str) -> None:
    """Make a killed launcher leave EVIDENCE instead of just stopping.

    A fleet that dies because its launcher was killed looks, from every
    artifact, exactly like a fleet that never started: the lanes stay
    `prepared` and no result is written. That ambiguity is what made the
    same mistake happen twice in one session.

    So the launcher says so on the way out. Best-effort by design --
    signal handling is not available in every host, and a launcher that
    refused to start because it could not install a handler would be
    worse than one that cannot explain its own death.
    """
    import signal

    def _note(signum, _frame):                # pragma: no cover - signal
        sys.stderr.write(
            f"\n*** af-wave launch for {wave_id!r} was KILLED "
            f"(signal {signum}). Its workers are children of this "
            f"process and are probably dead too. This is not a lane "
            f"failure: the lanes stay `prepared` and can be relaunched. "
            f"{LAUNCH_BLOCKS_NOTICE}\n")
        sys.stderr.flush()
        raise SystemExit(130)

    for name in ("SIGTERM", "SIGINT", "SIGBREAK"):
        handler = getattr(signal, name, None)
        if handler is None:
            continue
        try:
            signal.signal(handler, _note)
        except (ValueError, OSError, RuntimeError):
            # Not the main thread, or unsupported here. Not fatal.
            pass


def launch(wave_id: str, repo_root: Path = REPO_ROOT, dry_run: bool = False,
           smoke: bool = False, lanes: list[str] | None = None,
           relaunch: bool = False, board: bool = True,
           wait: bool = True) -> dict:
    wave = load_wave(wave_id, repo_root)
    if smoke and lanes is None:
        chosen = wave.get("smoke_task_id") or wave["lanes"][0]["task_id"]
        lanes = [chosen]

    # The boundary. Only a run that spawns nothing is exempt.
    if not dry_run:
        refuse_if_worker()
        _arm_kill_notice(wave_id)

    report = preflight(wave, repo_root, lanes, relaunch)
    run_id = new_run_id()
    rd = run_dir(wave_id, run_id, repo_root)
    rd.mkdir(parents=True, exist_ok=True)

    plan = []
    for row in report["lanes"]:
        m = row["manifest"]
        if not m:
            continue
        task_id = row["task_id"]
        prompt_path = rd / f"{task_id}.prompt.txt"
        prompt_path.write_text(build_prompt(wave, m, repo_root, smoke),
                               encoding="utf-8")
        plan.append({
            "task_id": task_id,
            "label": row["label"],
            "argv": worker_argv(
                wave, str((repo_root / m["worktree_path"]).resolve())),
            "prompt_path": str(prompt_path),
            "stdout_log": str(rd / f"{task_id}.stdout.log"),
            "stderr_log": str(rd / f"{task_id}.stderr.log"),
            "worktree": row["worktree_abs"],
            "branch": m["branch"],
            "base_sha": m["base_sha"],
        })

    result = {"wave_id": wave_id, "run_id": run_id, "run_dir": str(rd),
              "dry_run": dry_run, "smoke": smoke, "ok": report["ok"],
              "preflight": report, "plan": plan, "workers": [],
              "launcher_notice": LAUNCH_BLOCKS_NOTICE}

    if dry_run or not report["ok"]:
        if not report["ok"]:
            result["ok"] = False
        _write_record(rd, result)
        return result

    started = datetime.now(timezone.utc)
    procs = []
    result["admission"] = []
    for i, item in enumerate(plan):
        if i and wave["stagger_seconds"]:
            time.sleep(wave["stagger_seconds"])

        # ADMISSION IS ENFORCED HERE, AT THE THING THAT ACTUALLY SPAWNS.
        #
        # The frontier's memory arithmetic was correct and `launch` never
        # asked it: a mocked launch reached `_spawn` with ZERO calls to
        # the memory probe. A limit the launcher does not consult is a
        # limit that does not exist, and the 2026-09-08 OOM took three
        # launchers and every worker with them.
        #
        # ALREADY-ADMITTED LAUNCHES ARE ACCOUNTED FOR. The probe reads
        # free memory NOW, and a worker spawned two seconds ago has not
        # finished growing into its footprint yet -- so asking the
        # machine alone would admit the same headroom repeatedly and
        # oversubscribe within one wave. Each worker this loop has
        # already started is charged against the reading.
        admitted, why = _admits_another(len(procs))
        result["admission"].append({
            "task_id": item.get("task_id"), "index": i,
            "already_started": len(procs), "admitted": admitted,
            "why": why})
        if not admitted:
            result["ok"] = False
            result["refused_for_memory"] = [
                row["task_id"] for row in result["admission"]
                if not row["admitted"]]
            _write_record(rd, result)
            break

        # THE AGENT-LEVEL BUDGET IS BOUND BEFORE THE SPAWN: worker id, backend,
        # model, effort, TTL (<= 45 min), task, deliverable, namespace, parent
        # mission and the mission-packet hash. A refusal here (reused id, stale
        # packet, missing field) means no worker is started.
        try:
            binding = _workers.register_wave_launch(
                repo_root, wave, item, f"{wave_id}/{run_id}")
        except _workers.WorkerRefused as exc:
            result["ok"] = False
            result.setdefault("refused_launch_binding", []).append(
                {"task_id": item.get("task_id"), "why": str(exc)})
            _write_record(rd, result)
            break
        proc = _spawn(item["argv"], Path(item["prompt_path"]),
                      Path(item["stdout_log"]), Path(item["stderr_log"]),
                      repo_root, wave_id)
        _workers.record_pid(repo_root, binding["worker_id"], proc.pid)
        worker = {**item, "pid": proc.pid, "image": _image_name(proc.pid),
                  "started_utc": _utc(), "ended_utc": None, "exit": None,
                  "status": "RUNNING"}
        result["workers"].append(worker)
        procs.append((worker, proc))
        _write_record(rd, result)

    if wait:
        _wait(wave, repo_root, result, procs, rd, started, board)
        # A MEMORY REFUSAL SURVIVES THE EXIT SUMMARY. This line read
        # `all(exit == 0)` unconditionally, and `all([])` is True -- so a
        # launch that admitted ZERO workers reported ok:True and the
        # refusal above it was overwritten by a vacuous truth. The
        # `--no-wait` branch never had the bug because it also requires
        # len(workers) == len(plan).
        #
        # Refused is not "no workers failed". It is "the wave did not
        # start", and it has to reach the caller from both modes.
        refused = bool(result.get("refused_for_memory"))
        result["ok"] = (
            not refused
            and len(result["workers"]) == len(plan)
            and all(w["exit"] == 0 for w in result["workers"]))
    else:
        # UNDER --no-wait, `ok` MEANS SPAWNED, NOT SUCCEEDED.
        #
        # This used to be the same line for both modes, and it is wrong
        # for exactly one of them. With wait=False nothing has been
        # polled, so every worker's `exit` is still None by
        # construction; `all(exit == 0)` therefore reads False for a
        # perfectly healthy launch and the CLI returns 1. An operator
        # who saw that would reasonably conclude the detached launch had
        # failed, kill it, and go back to waiting -- which is the wave
        # barrier reinstated by a bug rather than by a decision.
        #
        # So the claim is narrowed to what was actually observed: every
        # planned lane got a process. Whether those processes SUCCEED is
        # a later question, answered by `af-wave.cmd status <wave>`,
        # which re-attaches and reads the recorded pids.
        result["ok"] = bool(result["workers"]) \
            and len(result["workers"]) == len(plan) \
            and all(isinstance(w["pid"], int) and w["pid"] > 0
                    for w in result["workers"])
    _write_record(rd, result)
    _write_result(wave, repo_root, rd, result)
    return result


def _wait(wave, repo_root, result, procs, rd, started, board) -> None:
    """Hold the console with one live board until every worker exits.

    Ctrl+C detaches by default: workers keep running in their own sessions
    and `af-wave.cmd status` re-attaches. A second Ctrl+C within five
    seconds terminates this wave's OWN recorded processes — an hours-long
    lane is not something to lose to a stray keypress.
    """
    interrupted_at = None
    redraw = _Redraw(enabled=board)
    try:
        while any(p.poll() is None for _, p in procs):
            for worker, proc in procs:
                code = proc.poll()
                if code is not None and worker["exit"] is None:
                    worker["exit"] = code
                    worker["ended_utc"] = _utc()
                    worker["status"] = "EXITED" if code == 0 else "FAILED"
                    _write_record(rd, result)
            if board:
                rows = board_rows(wave, repo_root, result)
                redraw(render_board(wave, rows, started, result["run_id"]))
            try:
                time.sleep(wave["board_refresh_seconds"])
            except KeyboardInterrupt:
                raise
    except KeyboardInterrupt:
        now = time.time()
        if interrupted_at and now - interrupted_at < 5:
            pass
        print("\n[af-wave] detaching; workers keep running in their own "
              "sessions.\n"
              f"          re-attach:  af-wave.cmd status {result['wave_id']}\n"
              f"          stop them:  af-wave.cmd stop {result['wave_id']}")
        for worker, proc in procs:
            if proc.poll() is None:
                worker["status"] = "DETACHED"
        _write_record(rd, result)
        return

    for worker, proc in procs:
        if worker["exit"] is None:
            worker["exit"] = proc.poll()
            worker["ended_utc"] = _utc()
            worker["status"] = "EXITED" if worker["exit"] == 0 else "FAILED"
    if board:
        rows = board_rows(wave, repo_root, result)
        redraw(render_board(wave, rows, started, result["run_id"]), final=True)


class _Redraw:
    """In-place board redraw where the console supports it, plain appends
    where it does not. Never garbles the terminal to look clever."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.lines = 0
        self.vt = _enable_vt() if enabled else False

    def __call__(self, text: str, final: bool = False) -> None:
        if not self.enabled:
            return
        if self.vt and self.lines:
            sys.stdout.write(f"\x1b[{self.lines}A\x1b[0J")
        elif self.lines:
            sys.stdout.write("\n")
        sys.stdout.write(text + "\n")
        sys.stdout.flush()
        self.lines = text.count("\n") + 1 if not final else 0


def _enable_vt() -> bool:
    if os.name != "nt":
        return sys.stdout.isatty()
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))
    except Exception:                                    # noqa: BLE001
        return False


def _write_record(rd: Path, result: dict) -> None:
    record = {k: v for k, v in result.items() if k != "preflight"}
    record["preflight_ok"] = result["preflight"]["ok"]
    record["preflight_problems"] = result["preflight"]["problems"] + [
        f"{lane['task_id']}: {p}" for lane in result["preflight"]["lanes"]
        for p in lane["problems"]]
    tmp = rd / "wave.json.tmp"
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True, default=str)
                   + "\n", encoding="utf-8")
    os.replace(tmp, rd / "wave.json")


def _write_result(wave: dict, repo_root: Path, rd: Path, result: dict) -> None:
    rows = board_rows(wave, repo_root, result)
    payload = {
        "wave_id": result["wave_id"], "run_id": result["run_id"],
        "smoke": result["smoke"], "utc": _utc(),
        "lanes": [{k: v for k, v in r.items() if k != "state"} for r in rows],
        "concurrency": overlaps(lane_windows(rows)),
        "ok": result["ok"],
    }
    (rd / "result.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    (rd / "board.json").write_text(
        json.dumps([{k: v for k, v in r.items() if k != "state"}
                    for r in rows], indent=2, sort_keys=True) + "\n",
        encoding="utf-8")


# ---------------------------------------------------------------------------
# status / stop — own resources only
# ---------------------------------------------------------------------------

def read_record(wave_id: str, repo_root: Path = REPO_ROOT,
                run_id: str | None = None) -> tuple[dict, Path]:
    rd = run_dir(wave_id, run_id, repo_root) if run_id \
        else latest_run(wave_id, repo_root)
    if rd is None or not (rd / "wave.json").is_file():
        raise WaveError(f"no recorded run for wave {wave_id!r}"
                        + (f" run {run_id!r}" if run_id else ""))
    return json.loads((rd / "wave.json").read_text(encoding="utf-8")), rd


def status(wave_id: str, repo_root: Path = REPO_ROOT,
           run_id: str | None = None) -> dict:
    wave = load_wave(wave_id, repo_root)
    try:
        record, rd = read_record(wave_id, repo_root, run_id)
    except WaveError:
        record, rd = {"workers": [], "run_id": "-"}, None
    rows = board_rows(wave, repo_root, record)
    return {"wave_id": wave_id, "run_id": record.get("run_id", "-"),
            "run_dir": str(rd) if rd else None, "lanes": rows,
            "concurrency": overlaps(lane_windows(rows))}


def may_terminate(record: dict, pid: int) -> tuple[bool, str]:
    """May this wave stop *pid*? Only if this run recorded it as one of its
    own workers. A sibling wave's process, an unrecorded pid, or anything
    matched by image name is refused — the same own-resource-only rule the
    broker's cleanup_allowed applies to resources."""
    for worker in record.get("workers", []):
        if int(worker.get("pid") or 0) == int(pid):
            if worker.get("exit") is not None:
                return False, f"pid {pid} already exited"
            return True, "recorded by this wave run"
    return False, (f"pid {pid} is not recorded in this wave run's workers; "
                   "own-resource-only shutdown refuses it")


def stop(wave_id: str, repo_root: Path = REPO_ROOT,
         run_id: str | None = None) -> dict:
    record, rd = read_record(wave_id, repo_root, run_id)
    stopped, skipped = [], []
    for worker in record.get("workers", []):
        pid = int(worker.get("pid") or 0)
        allowed, why = may_terminate(record, pid)
        if not allowed:
            skipped.append({"pid": pid, "why": why})
            continue
        if not broker._pid_alive(pid):
            skipped.append({"pid": pid, "why": "already gone"})
            continue
        image = _image_name(pid)
        if image and worker.get("image") and image != worker["image"]:
            skipped.append({"pid": pid, "why": f"pid was recycled (now "
                                               f"{image}, expected "
                                               f"{worker['image']})"})
            continue
        # by recorded PID and its tree, never by image name
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                       capture_output=True, text=True, timeout=30)
        worker["status"] = "STOPPED"
        worker["ended_utc"] = _utc()
        stopped.append(pid)
    _write_record(rd, {**record, "preflight": {"ok": record.get(
        "preflight_ok", True), "problems": [], "lanes": []}})
    return {"stopped": stopped, "skipped": skipped, "run_dir": str(rd)}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_PREPARE_MARK = {"prepared": "MADE", "already": "HAVE",
                 "prepare": "WOULD", "refused": "FAIL"}


def _print_prepare(result: dict) -> None:
    mode = " [DRY RUN]" if result["dry_run"] else ""
    print(f"\naf-wave prepare {result['wave_id']}{mode}\n")
    for row in result["lanes"]:
        print(f"  {_PREPARE_MARK.get(row['action'], '????')} "
              f"{row['task_id']}")
        if row["worktree"]:
            print(f"         worktree {row['worktree']}")
            print(f"         branch   {row['branch']}")
        if row["why"]:
            print(f"         {row['why']}")
        for problem in row["problems"]:
            print(f"         - {problem}")
    for problem in result["problems"]:
        print(f"  WAVE - {problem}")
    verb = "would prepare" if result["dry_run"] else "prepared"
    print(f"\n  {verb} {len(result['prepared'])}  "
          f"already {len(result['already'])}  "
          f"refused {len(result['refused'])}\n")
    if result["ok"] and not result["dry_run"]:
        print(f"  next: .\\af-wave.cmd launch {result['wave_id']}  "
              f"(from an ordinary PowerShell, not a session)\n")


_CONFORMANCE_MARK = {laneresult.CONFORMS: "read",
                     laneresult.LEGACY: "BY HAND",
                     laneresult.MALFORMED: "BAD",
                     laneresult.ABSENT: "none"}


def _print_collection(report: dict) -> None:
    print(f"\naf-wave collect {report['wave_id']}   {report['utc']}\n")
    for row in report["lanes"]:
        mark = "OK  " if row["integration_ready"] else "HOLD"
        print(f"  {mark} {row['task_id']}  "
              f"[{row['broker_status'] or 'no state'}]  "
              f"{(row['commit'] or '')[:12]}")
        if row["headline"]:
            # A LEGACY headline is whatever that lane happened to put in
            # the field, and one of them is a nested dict. Truncated on
            # purpose: this report is a board, not the document.
            line = " ".join(str(row["headline"]).split())
            if len(line) > 150:
                line = line[:147] + "..."
            print(f"         {row['outcome'] or '?'}: {line}")
        print(f"         report   {_CONFORMANCE_MARK.get(row['conformance'])}"
              f"   outputs {len(row['outputs'])}"
              f"   qa {row.get('qa_status')}"
              f"   integration {row.get('integration_status')}")
        for test in row["tests"]:
            print(f"         test     exit {test.get('exit_code')}  "
                  f"{test.get('command')}")
        for problem in row["problems"]:
            print(f"         - {problem}")
    if report["blockers"]:
        print("\n  BLOCKERS")
        for b in report["blockers"]:
            print(f"    {b['task_id']}: {b['what']}")
            print(f"       {b['why']}")
    if report["open_for_the_lead"]:
        print("\n  OPEN FOR THE LEAD — decisions no lane may make")
        for d in report["open_for_the_lead"]:
            print(f"    {d['task_id']}: {d['item']}")
            print(f"       {d['why']}")
    for problem in report["problems"]:
        print(f"  WAVE - {problem}")
    print(f"\n  integration-ready {len(report['integration_ready'])}"
          f"  holding {len(report['not_integration_ready'])}\n")
    # ASCII on purpose: this prints into a cp1252 console.
    print("  `ok` means nothing here is unreadable or drifted. Whether "
          "the FINDINGS are good\n  is the Lead's judgement, and Gary's "
          "at a visual gate -- never this command's.\n")


def _print_preflight(report: dict) -> None:
    for lane in report["lanes"]:
        mark = "OK  " if not lane["problems"] else "FAIL"
        print(f"  {mark} {lane['task_id']}")
        m = lane["manifest"] or {}
        if m:
            print(f"         worktree {lane['worktree_abs']}")
            print(f"         branch   {m['branch']} @ "
                  f"{(lane['branch_head'] or '?')[:12]} "
                  f"(base {m['base_sha'][:12]})")
            print(f"         broker   "
                  f"{(lane['state'] or {}).get('status', 'none')}")
        for problem in lane["problems"]:
            print(f"         - {problem}")
    for problem in report["problems"]:
        print(f"  FAIL {problem}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="af-wave")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    sub = parser.add_subparsers(dest="command")
    p_launch = sub.add_parser("launch")
    p_launch.add_argument("wave_id")
    p_launch.add_argument("--dry-run", action="store_true")
    p_launch.add_argument("--smoke", action="store_true")
    p_launch.add_argument("--relaunch", action="store_true")
    p_launch.add_argument("--no-board", action="store_true")
    p_launch.add_argument(
        "--no-wait", action="store_true",
        help="spawn the lanes and return immediately; workers keep running "
             "in their own sessions and `status` re-attaches. This is what "
             "removes the wave barrier: without it a launch blocks until the "
             "SLOWEST lane exits, so finished lanes' worker slots sit idle "
             "waiting on a sibling they have nothing to do with.")
    p_launch.add_argument("--lanes", default=None,
                          help="comma-separated subset of the wave's lanes")
    p_prepare = sub.add_parser("prepare")
    p_prepare.add_argument("wave_id")
    p_prepare.add_argument("--dry-run", action="store_true")
    p_prepare.add_argument("--json", action="store_true")
    p_prepare.add_argument("--lanes", default=None,
                           help="comma-separated subset of the wave's lanes")
    p_collect = sub.add_parser("collect")
    p_collect.add_argument("wave_id")
    p_collect.add_argument("--json", action="store_true")
    p_collect.add_argument("--lanes", default=None,
                           help="comma-separated subset of the wave's lanes")
    for name in ("status", "stop"):
        p = sub.add_parser(name)
        p.add_argument("wave_id")
        p.add_argument("--run", default=None)
        if name == "status":
            p.add_argument("--json", action="store_true")

    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] not in ("launch", "prepare", "collect", "status",
                              "stop", "-h", "--help") \
            and not raw[0].startswith("-"):
        raw = ["launch", *raw]           # af-wave.cmd <wave-id> [flags]
    args = parser.parse_args(raw)
    if args.command is None:
        parser.print_help()
        return 2
    root = args.repo_root

    try:
        if args.command == "launch":
            lanes = [x.strip() for x in args.lanes.split(",")] \
                if args.lanes else None
            result = launch(args.wave_id, root, dry_run=args.dry_run,
                            smoke=args.smoke, lanes=lanes,
                            relaunch=args.relaunch, board=not args.no_board,
                            wait=not args.no_wait)
            mode = ("DRY RUN" if args.dry_run
                    else "SMOKE" if args.smoke
                    else "LAUNCH --no-wait" if args.no_wait else "LAUNCH")
            print(f"\naf-wave {args.wave_id} [{mode}] run {result['run_id']}")
            print(f"  logs: {result['run_dir']}\n")
            _print_preflight(result["preflight"])
            if args.dry_run:
                print("\n  commands that WOULD run (nothing was launched):")
                for item in result["plan"]:
                    print(f"    {item['task_id']}")
                    print(f"      argv   {' '.join(item['argv'])}")
                    print(f"      stdin  {item['prompt_path']}")
                    print(f"      stdout {item['stdout_log']}")
                    print(f"      stderr {item['stderr_log']}")
            if args.no_wait and not args.dry_run:
                print("\n  detached; these workers keep running in their own "
                      "sessions:")
                for worker in result["workers"]:
                    print(f"    {worker['task_id']:<28} pid "
                          f"{worker['pid']}  {worker['worktree']}")
                print(f"\n  re-attach:  af-wave.cmd status {args.wave_id}")
                print(f"  stop them:  af-wave.cmd stop {args.wave_id}")
                print("  NOTE: ok here means SPAWNED. Exit codes are read "
                      "by `status`, not by this command.")
            if not result["ok"] and not args.dry_run:
                return 1
            return 0 if result["ok"] else 1
        if args.command == "prepare":
            lanes = [x.strip() for x in args.lanes.split(",")] \
                if args.lanes else None
            result = prepare_wave(args.wave_id, root, lanes=lanes,
                                  dry_run=args.dry_run)
            if args.json:
                print(json.dumps(result, indent=2, sort_keys=True,
                                 default=str))
                return 0 if result["ok"] else 1
            _print_prepare(result)
            return 0 if result["ok"] else 1
        if args.command == "collect":
            lanes = [x.strip() for x in args.lanes.split(",")] \
                if args.lanes else None
            report = collect_wave(args.wave_id, root, lanes=lanes)
            if args.json:
                print(json.dumps(report, indent=2, sort_keys=True,
                                 default=str))
                return 0 if report["ok"] else 1
            _print_collection(report)
            return 0 if report["ok"] else 1
        if args.command == "status":
            report = status(args.wave_id, root, args.run)
            if args.json:
                print(json.dumps(report, indent=2, sort_keys=True,
                                 default=str))
                return 0
            wave = load_wave(args.wave_id, root)
            print(render_board(wave, report["lanes"], None,
                               report["run_id"]))
            return 0
        if args.command == "stop":
            result = stop(args.wave_id, root, args.run)
            print(f"stopped {len(result['stopped'])}, "
                  f"skipped {len(result['skipped'])}")
            for item in result["skipped"]:
                print(f"  skip pid {item['pid']}: {item['why']}")
            return 0
    except (WaveError, broker.BrokerError, af.TaskManifestError) as exc:
        print(f"af-wave: {exc}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
