"""READY frontier and idle-slot accounting for a milestone's DAG.

WHY THIS EXISTS, and it is not a hypothetical. On 2026-09-04 the Lead held a
cut, validated, worktree-claimed lane because the machine showed a CPU queue of
48 against 32 logical processors, and classified it RESOURCE_BLOCKED. That was
wrong. Claude workers are API-latency bound; only the Cycles render was CPU
bound, and the held lane parsed JSON. A compatible READY node sat next to an
idle slot for the better part of an hour because the decision lived in the
Lead's judgement instead of in a rule.

So the rule is here instead:

    if READY_WORK > 0 and SAFE_CAPACITY > 0:  ORCHESTRATOR_DEFECT

An idle slot must classify as exactly one of NO_SAFE_WORK, RESOURCE_BLOCKED,
BACKEND_UNAVAILABLE or HUMAN_BOUNDARY. Anything else is a defect in the
orchestrator, and this prints it in those words rather than leaving it to be
noticed.

LIVENESS IS MEASURED, NOT DECLARED. A node's `state` in the DAG is an intent.
Whether a lane is actually running is read from the OS process table and from
its `result.json` on disk, because a lane that died still says RUNNING in a file
nobody updated.

Usage:
    python -m tools.af.frontier [--milestone AF-R14] [--json]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# A PARTIAL IS NOT A DEPENDENCY-SATISFYING OUTCOME.
#
# It used to be, and on 2026-09-04 that put `z12-thumb-solver` on the
# READY frontier the moment `z11-hand-shell` finished. hand-shell's
# acceptance read, in its own words: "the palm carrying the loops its
# arch and depth need, and knuckle geometry existing to be found. hand
# spread final, because ruling 5 gates the thumb on it." It delivered
# the fingertips and NONE of those three, said so plainly, and returned
# PARTIAL -- and the scheduler unblocked the thumb anyway. Ruling 5
# gates the thumb on exactly the parts that were missing.
#
# This is the campaign's own disease wearing an orchestrator's hat. A
# lane that reports honestly that it fell short of its acceptance is
# the BEST case, and the scheduler was converting that honesty into a
# green edge. So: only DELIVERED satisfies an edge on its own. A
# PARTIAL satisfies a particular successor only where the Lead has
# adjudicated it in the DAG, in writing, naming that successor and why
# the missing part does not block it.
DELIVERED_OK = {"DELIVERED"}
TERMINAL_OK = DELIVERED_OK  # kept: callers meaning "finished acceptably"
PARTIAL_OK = {"PARTIAL"}


def _live_workers():
    """Count af worker processes from the OS, or None if the count failed.

    THE QUERY IS WRAPPED IN @() FOR A REASON. PowerShell's `.Count` on
    a SINGLE object returns EMPTY, not 1 -- so one worker and zero
    workers both came back as "", and the old code turned both into 0.
    That misreports the NORMAL build-mode state, where one canonical
    writer runs alone. `@(...)` forces array semantics so a single match
    counts as 1.

    RETURNS None, NEVER 0, WHEN THE QUERY DOES NOT ANSWER. This read
    empty once on 2026-09-04 while a worker was demonstrably alive and
    holding the Blender lease, and the old code turned that into `0` --
    which renders as "every lane died". Acting on it would mean
    relaunching a live geometry writer onto shared state, which is the
    precise corruption capacity-1 exists to prevent.

    A failed count and a real zero are different facts and must not
    share a value.
    """
    rows = live_workers_detail()
    return None if rows is None else len(rows)


#: PowerShell that finds a worker of EITHER backend.
#:
#: Matched on the COMMAND LINE, not on the executable name. Cursor
#: lanes run through `cursor-agent`, which is a .cmd wrapping node, so
#: a process-name filter cannot see them at all -- and this function
#: used to filter `Name='claude.exe'`. A Cursor wave would therefore
#: have reported ZERO live workers while every one of its lanes was
#: running, and zero live workers is what authorises launching more
#: onto shared state.
#:
#: That is the same failure the docstring above already warns about in
#: its other form: a count that cannot see something and a real zero
#: must not share a value.
#: THE DETECTOR MUST NOT DETECT ITSELF, and a MENTION IS NOT A
#: PROCESS.
#:
#: Matching Cursor on a command-line substring found this query's
#: own powershell, and then found the bash processes that had
#: merely typed it -- three live 'Cursor workers' on an idle
#: machine. A census that counts its own tooling is the defect this
#: repository already paid for in `blend_writer_census`.
#:
#: So a worker is identified by WHAT IT IS. Cursor runs as the node
#: binary inside its own install tree -- the path carries
#: 'cursor-agent\versions' -- and Claude as claude.exe with the
#: non-interactive worker flags. Neither can be impersonated by a
#: shell that happens to name one, which is also Gary's rule:
#: background shells do not count as AI workers.
_WORKER_QUERY = (
    "@(Get-CimInstance Win32_Process | Where-Object { "
    "($_.Name -eq 'claude.exe' -and "
    "$_.CommandLine -like '*bypassPermissions -p*') -or "
    "($_.ExecutablePath -like '*cursor-agent\\versions*') } | "
    "Select-Object ProcessId, ParentProcessId, Name, ExecutablePath, "
    "CreationDate, "
    "CommandLine | ConvertTo-Json -Compress -Depth 3)"
)


def _backend_of(executable: str, name: str) -> str:
    """From the BINARY, never from a mention on a command line."""
    if "cursor-agent" in (executable or "").lower():
        return "cursor"
    if (name or "").lower() == "claude.exe":
        return "claude"
    return "unknown"


def _model_of(command_line: str) -> str | None:
    """The `--model` a worker was started with, if it named one."""
    parts = (command_line or "").split()
    for index, token in enumerate(parts):
        if token == "--model" and index + 1 < len(parts):
            return parts[index + 1].strip("\"'")
    return None


def _task_of(command_line: str) -> str | None:
    """The lane a worker is in, read from its `--workspace` worktree."""
    parts = (command_line or "").split()
    for index, token in enumerate(parts):
        if token == "--workspace" and index + 1 < len(parts):
            return pathlib.PurePath(parts[index + 1].strip("\"'")).name
    return None


def _launched_lanes(repo=None):
    """pid -> task_id, from the WAVES' OWN LAUNCH RECORDS.

    A Claude worker's command line carries no lane: the launcher passes
    a project id and the lane is decided by the working directory,
    which `Win32_Process` does not expose. Cursor's does, because
    `--workspace` names the worktree.

    So the lane comes from a JOIN -- the OS process tree against what
    each wave recorded launching -- rather than from a guess. Nothing
    is inferred from a name.
    """
    root = pathlib.Path(repo or REPO)
    waves = root / "builds" / "_agents" / "_waves"
    out = {}
    if not waves.is_dir():
        return out
    for wave_dir in waves.iterdir():
        if not wave_dir.is_dir():
            continue
        runs = sorted((r for r in wave_dir.iterdir() if r.is_dir()),
                      key=lambda r: r.name)
        if not runs:
            continue
        record = runs[-1] / "wave.json"
        if not record.is_file():
            continue
        try:
            data = json.loads(record.read_text(encoding="utf-8"))
        except ValueError:
            continue
        for worker in data.get("workers") or ():
            pid, task = worker.get("pid"), worker.get("task_id")
            if isinstance(pid, int) and task:
                out[pid] = task
    return out


def _resolve_lane(pid, parents, launched):
    """Walk a worker up to the pid its wave recorded launching."""
    seen, current = set(), pid
    while isinstance(current, int) and current not in seen:
        if current in launched:
            return launched[current]
        seen.add(current)
        current = parents.get(current)
    return None


def memory_headroom():
    """Physical memory, measured. `None` if the query did not answer.

    NOT a nicety. `af-wave launch --no-wait` detaches the launcher, and
    that is not an OOM prevention strategy -- on 2026-09-08 the system
    killed all three launchers and every worker with them at 83% load
    and 5.0 GiB free. The declared host capacity says nothing about
    whether the machine can hold another worker.

    Measured at idle on the same machine, with NOTHING running: 23.78 of
    31.2 GiB already in use, 6.3 GiB free, 79% load -- ChatGPT alone
    holding 8.94 GiB across 30 processes. The binding constraint here is
    memory, and it binds a long way below twelve.
    """
    import ctypes

    class _Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    try:
        status = _Status()
        status.dwLength = ctypes.sizeof(_Status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(
                ctypes.byref(status)):
            return None
    except Exception:
        return None
    gib = float(1 << 30)
    return {
        "total_gib": round(status.ullTotalPhys / gib, 2),
        "free_gib": round(status.ullAvailPhys / gib, 2),
        "load_pct": int(status.dwMemoryLoad),
        "commit_free_gib": round(status.ullAvailPageFile / gib, 2),
    }


#: Free RAM below which no further worker is admitted. Not a guess: the
#: 2026-09-08 OOM landed at 5.0 GiB free, so the floor sits above it with
#: room for the launch itself.
MEMORY_FLOOR_GIB = 6.0

#: What one worker actually costs, measured rather than assumed. Claude
#: workers ran ~0.5 GiB working set each; a Cursor lane runs TWO node
#: processes. Refined by measurement, never widened to fit a plan.
WORKER_COST_GIB = 1.0


def memory_admits(free_gib=None, floor_gib=MEMORY_FLOOR_GIB,
                  cost_gib=WORKER_COST_GIB):
    """How many more workers physical memory will hold, and why.

    Returns `(count, why)`. An UNANSWERED query admits NOTHING: not
    knowing how much memory is free is not the same as there being
    plenty, and the failure direction has to be towards launching less.
    """
    if free_gib is None:
        head = memory_headroom()
        if head is None:
            return 0, ("the memory query did not answer, so no capacity "
                       "is assumed free")
        free_gib = head["free_gib"]
    spare = free_gib - floor_gib
    if spare <= 0:
        return 0, (f"{free_gib:.1f} GiB free is at or below the "
                   f"{floor_gib:.1f} GiB floor; the 2026-09-08 OOM "
                   f"landed at 5.0 GiB and took three launchers with it")
    count = int(spare // cost_gib)
    return count, (f"{free_gib:.1f} GiB free, {floor_gib:.1f} GiB floor, "
                   f"{cost_gib:.1f} GiB per worker -> {count}")


def live_lanes():
    """LANES, not processes. `None` if the query did not answer.

    THE CENSUS COUNTS PROCESSES AND A CURSOR LANE IS TWO OF THEM. Six
    lanes read as nine workers on 2026-09-08 -- three Claude at one
    process each and three Cursor at two -- against a budget expressed
    in workers. So a Cursor lane silently cost double, and the
    admission arithmetic quietly halved the Cursor pool.

    Grouping by the lane a process belongs to is the whole fix. A
    process the census could not attribute to a lane counts as its own
    lane, because an unattributed worker is still consuming the machine.
    """
    detail = live_workers_detail()
    if detail is None:
        return None
    lanes, unattributed = set(), 0
    for row in detail:
        task = row.get("task")
        if task:
            lanes.add(task)
        else:
            unattributed += 1
    return len(lanes) + unattributed


def live_workers_detail():
    """Every live AI worker, with its backend and identity, or None.

    None means THE QUERY DID NOT ANSWER, never "there are none" -- see
    `_live_workers`. A background shell is not an AI worker and is not
    counted: the match is on a worker CLI's own non-interactive flags.
    """
    ps = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", _WORKER_QUERY],
        capture_output=True, text=True)
    raw = (ps.stdout or "").strip()
    if ps.returncode != 0:
        return None
    if raw == "":
        # An empty result set is a real zero here: ConvertTo-Json of an
        # empty array prints nothing, and the array wrapper above means
        # a single match still prints an object.
        return []
    try:
        parsed = json.loads(raw)
    except ValueError:
        return None
    if isinstance(parsed, dict):
        parsed = [parsed]
    parents = _parent_map()
    launched = _launched_lanes()
    rows = []
    for row in parsed:
        command_line = str(row.get("CommandLine") or "")
        pid = row.get("ProcessId")
        parent = row.get("ParentProcessId")
        if isinstance(pid, int) and isinstance(parent, int):
            parents.setdefault(pid, parent)
        rows.append({
            "pid": pid,
            "process": row.get("Name"),
            "backend": _backend_of(str(row.get("ExecutablePath") or ""),
                                   str(row.get("Name") or "")),
            "model": _model_of(command_line),
            # `--workspace` when the backend names it, otherwise the
            # join against the wave's own launch record.
            "task": (_task_of(command_line)
                     or _resolve_lane(pid, parents, launched)),
        })
    return rows


def _parent_map():
    """pid -> parent pid for every process, or an empty map."""
    ps = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command",
         "@(Get-CimInstance Win32_Process | Select-Object ProcessId, "
         "ParentProcessId) | ConvertTo-Json -Compress"],
        capture_output=True, text=True)
    if ps.returncode != 0 or not (ps.stdout or "").strip():
        return {}
    try:
        parsed = json.loads(ps.stdout)
    except ValueError:
        return {}
    if isinstance(parsed, dict):
        parsed = [parsed]
    return {r["ProcessId"]: r.get("ParentProcessId") for r in parsed
            if isinstance(r.get("ProcessId"), int)}


def _blender_busy() -> bool:
    ps = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command",
         "@(Get-CimInstance Win32_Process -Filter \"Name='blender.exe'\").Count"],
        capture_output=True, text=True)
    try:
        return int((ps.stdout or "0").strip() or 0) > 0
    except ValueError:
        return False


#: Task ids whose result.json declared its verdict under `status` rather
#: than the schema's `outcome`. Read from the lane's own word, not
#: invented -- see `_lane_outcome`.
_READ_FROM_STATUS: set[str] = set()


def lane_disposition(task_id, manifest=None, repo_root=None):
    """The lane's DISPOSITION, when it filed evidence that supports one.

    Returns None for a lane that filed a legacy `af-lane-result/1`
    document or none at all -- there is nothing to validate and the old
    reading stands. Returns a `Disposition` when the lane filed
    `af-lane-result/2`, and THAT is what may close a dependency edge.

    The distinction matters because `QUARANTINED_UNMEASURED` exists
    precisely so that preserved-but-unusable evidence has somewhere to
    live, and an edge closed by it would make the preservation
    indistinguishable from a delivery.
    """
    from factory.fidelity import collectability as _collect
    from factory.fidelity.identity import FidelityRefused

    root = pathlib.Path(repo_root) if repo_root else REPO
    namespace = root / "builds" / "_agents" / task_id
    try:
        result = json.loads((namespace / "result.json").read_text(
            encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if result.get("schema_version") != _collect.V2_SCHEMA_VERSION:
        return None
    try:
        receipt = json.loads((namespace / "receipt.json").read_text(
            encoding="utf-8"))
    except (OSError, ValueError):
        raise FidelityRefused(
            "%s filed an %s result and no receipt beside it; a result that "
            "names a receipt digest with no receipt behind it is a claim"
            % (task_id, _collect.V2_SCHEMA_VERSION))
    try:
        certificate = json.loads((namespace / "certificate.json").read_text(
            encoding="utf-8"))
    except (OSError, ValueError):
        certificate = None
    try:
        state = json.loads((namespace / "task.state.json").read_text(
            encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    return _collect.validate_evidence_binding(
        certificate, receipt, result,
        _collect.read_receipt_anchor(state), manifest=manifest,
        repo_root=root)


def _evidence_class(task_id: str) -> str:
    """Which rules govern this lane, from the COMMITTED manifest.

    A lane with no committed manifest is reported exactly as before.
    Refusing there would break every synthetic and historical node whose
    manifest was never committed, which is an outage rather than a
    quarantine.
    """
    from factory.fidelity import e0quarantine
    from factory.fidelity.identity import FidelityRefused
    namespace = REPO / "builds" / "_agents" / task_id
    try:
        result = json.loads(
            (namespace / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        result = None
    try:
        return e0quarantine.classify(REPO, task_id, result)
    except FidelityRefused:
        return e0quarantine.LEGACY_CUTOFF


#: Classes that may not count as progress and may not close an edge.
_QUARANTINED_CLASSES = ("E0_QUARANTINED", "LEGACY_UNBOUND_NEW",
                        "MIXED_DOWNGRADED")


def _lane_outcome(task_id: str):
    """DELIVERED/PARTIAL/... from result.json, or None if not finished.

    A MISSING `outcome` IS NOT AN UNFINISHED LANE, and reading it as one
    cost a whole evening: `z15-unity-gaps` delivered, was integrated, and
    then read as never-started because it wrote `status: "DELIVERED"`
    where `af-lane-result/1` requires `outcome`. The frontier reported
    ORCHESTRATOR_DEFECT and recommended launching finished work again.

    Measured across the tree, 55 of 158 committed result files violate
    that schema, so this is not one lane's typo. Where `outcome` is
    absent the lane's own `status` is used -- that is reading its
    declared verdict from a different key, not inventing one -- and the
    task id is recorded so the malformed file stays visible instead of
    being silently tolerated.
    """
    rp = REPO / "builds" / "_agents" / task_id / "result.json"
    if not rp.exists():
        return None
    try:
        doc = json.loads(rp.read_text(encoding="utf-8"))
    except Exception:
        return "UNREADABLE"
    outcome = doc.get("outcome")
    if outcome:
        return outcome
    fallback = doc.get("status")
    if fallback:
        _READ_FROM_STATUS.add(task_id)
        return fallback
    return None


def _has_worktree(task_id: str) -> bool:
    return (REPO / "worktrees" / task_id).exists()


def _lead_outcome(node: dict):
    """A node the LEAD delivered directly, evidenced by a committed file.

    NOT EVERY NODE IS A LANE. Resources with capacity 1 belong to the
    Lead -- `unity` is one, and the Blender lease is another between
    writers -- so the Lead sometimes does the work itself and there is no
    `builds/_agents/<id>/result.json` for `_lane_outcome` to read. Every
    such node then measures as NOT_CUT forever, gets reported as READY,
    and the tool recommends launching work that is already finished and
    committed. `unity-humanoid-parity` did exactly that on 2026-09-04.

    THIS IS STILL MEASUREMENT, NOT A DECLARATION. The DAG may not simply
    assert that the Lead finished something: it must name a path, and
    that path must EXIST. A node claiming `delivered_by: "lead"` with a
    missing or unnamed `evidence` file measures as nothing, exactly as a
    lane with no result does.
    """
    if node.get("delivered_by") != "lead":
        return None
    evidence = node.get("evidence")
    if not isinstance(evidence, str) or not evidence:
        return None
    if not (REPO / evidence).exists():
        return None
    return node.get("state") if node.get("state") in TERMINAL_OK else None


def load_dag(milestone: str) -> dict:
    p = REPO / "agents" / "dag" / f"{milestone.lower()}.json"
    return json.loads(p.read_text(encoding="utf-8"))


#: The only blocker classification the board escalates. A lane says this
#: about itself, in a field; nothing here reads prose.
HUMAN_RULING = "human_ruling"


def lane_blockers(repo=None):
    """Blockers the LANES themselves reported, classified by who can clear.

    NOTHING READ `blockers` AT ALL BEFORE THIS, and it cost exactly what
    you would expect. `z20-o4-repair` delivered with a blocker saying the
    corrected O4 metric falsifies its own 45-degree floor -- a planar paw
    scores the maximum 90.000000 and the reading FALLS as opposition
    rises -- and that only Gary could rule on it. The lane wrote it
    correctly into `result.json`. `af-lead` then reported READY_FOR_GARY
    with `human_decisions_outstanding: []` and the words "the board is
    finished; nothing is left to do", because the board's only source of
    human decisions was the DAG and nobody had copied it across.

    WHY NOT JUST SURFACE EVERY BLOCKER. Measured: 303 blocker rows across
    37 lanes, most of them historical and long since answered. Escalating
    all of them would replace one silence with a flood, and a board
    nobody can read is as useless as one that says nothing.

    WHY NOT SCAN THE PROSE. The o4 blocker's `why` literally contains "a
    ruling from Gary", and matching on that would be exactly the
    prose-as-evidence defect `census.passes_token` just shed: a lane
    could lose its escalation by rewording a sentence.

    So a lane DECLARES `needs`, and an absent `needs` is UNCLASSIFIED --
    counted and reported, never resolved either way. Unclassified is the
    honest state for 303 rows written before the field existed, and the
    count is the size of the backlog rather than a verdict on it.
    """
    empty = {"human_ruling": [], "unclassified": [], "malformed": [],
             "unclassified_count": 0, "malformed_count": 0}
    root = (Path(repo) if repo else REPO) / "builds" / "_agents"
    if not root.is_dir():
        return empty

    escalate, unclassified, malformed = [], [], []
    for path in sorted(root.glob("*/result.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception:                                # noqa: BLE001
            continue                 # _lane_outcome already reports these
        task_id = doc.get("task_id") or path.parent.name
        for i, blocker in enumerate(doc.get("blockers") or []):
            # A BLOCKER THAT IS NOT AN OBJECT CANNOT DECLARE ANYTHING,
            # and there are far more of these than of the real kind:
            # measured 272 bare strings against 31 objects, across 20
            # lanes and 17. `af-lane-result/1` requires {what, why} and
            # is not enforced anywhere, which is the same gap that let
            # 55 of 158 result files ship invalid. Counted rather than
            # skipped -- passing over them in silence is the exact
            # behaviour this function exists to end.
            if not isinstance(blocker, dict):
                malformed.append(f"{task_id}#{i}")
                continue
            needs = blocker.get("needs")
            if needs == HUMAN_RULING:
                escalate.append({
                    "id": blocker.get("decision_id")
                          or f"LANE:{task_id}#{i}",
                    "task_id": task_id,
                    "blocking": True,
                    "question": blocker.get("what"),
                    "why_it_is_gary_s": blocker.get("why"),
                    "source": f"builds/_agents/{task_id}/result.json"})
            elif needs is None:
                unclassified.append(f"{task_id}#{i}")
    return {"human_ruling": escalate,
            "unclassified": unclassified,
            "malformed": malformed,
            "unclassified_count": len(unclassified),
            "malformed_count": len(malformed)}


def evaluate(milestone: str, mission=None) -> dict:
    """Measure the frontier. `mission` binds the answer to a mission.

    ADDITIVE ON PURPOSE. Passing nothing keeps every existing caller
    working and labels the result `UNRESOLVED` -- which is not a
    formality: `factory.fidelity.e0.require_bound` REFUSES an unresolved
    answer, so nothing can be advanced or admitted on the strength of
    one. The absence is in the record instead of being something a
    reader has to know.

    WHILE E0 IS QUARANTINED, PASSING ONE REFUSES. A mission argument is a
    request for a bound answer, and there is no approved authority to
    bind to -- so this refuses loudly rather than returning an answer
    labelled UNRESOLVED that the caller asked not to get. Passing nothing
    still works and still reports UNRESOLVED: measuring the repository is
    not the thing being quarantined.
    """
    if mission is not None:
        from factory.fidelity import e0quarantine
        e0quarantine.refuse_e0(
            "SPAWN", "frontier.evaluate(mission=...) asks for a "
                     "mission-bound frontier")
    dag = load_dag(milestone)
    caps = dag["resource_classes"]
    nodes = {n["task_id"]: dict(n) for n in dag["nodes"]}

    # --- measured state, overriding the DAG's declared intent --------
    #
    # ONE EXCEPTION, and it goes first: a node the DAG marks
    # CLOSED_BY_RULING or TERMINAL is not schedulable, whatever the
    # filesystem says. Measurement overrides an INTENTION to run; it
    # does not override a DECISION not to. Without this a node Gary
    # closed keeps reappearing as READY -- its dependencies are still
    # satisfied and its worktree may still exist -- and the tool would
    # recommend relaunching work that was ruled out. A closed node also
    # does NOT satisfy a dependent: closing it says it will not be
    # done, not that it was.
    # DEFERRED joins them, and it is a THIRD thing: not ruled out, not
    # finished, and not startable. Gary deferred the full-character
    # rebuild (chronicle seq 438) while explicitly preserving its plan,
    # nodes and history -- so those nodes leave the SCHEDULE without
    # leaving the board, and they never satisfy a dependent, because
    # deferring work does not do it.
    for tid, n in nodes.items():
        if n.get("state") in ("CLOSED_BY_RULING", "TERMINAL", "DEFERRED"):
            n["measured"] = "CLOSED:" + n["state"]
    for tid, n in nodes.items():
        if n["resource"] == "human" or n.get("measured", "").startswith("CLOSED:"):
            continue
        # NOT `FINISHED:E0_QUARANTINED`. Both `satisfied()` and the
        # `done` bucket branch on the `FINISHED:` PREFIX, so a
        # quarantined lane wearing it would count as finished, close its
        # dependents' edges, and never reach `withheld` -- the
        # quarantine would read as a delivery. It gets its own prefix,
        # which belongs to no bucket that means progress.
        cls = _evidence_class(tid)
        if cls in _QUARANTINED_CLASSES:
            n["measured"] = "QUARANTINED:%s" % cls
            continue
        outcome = _lane_outcome(tid) or _lead_outcome(n)
        if outcome:
            n["measured"] = f"FINISHED:{outcome}"
        elif _has_worktree(tid):
            n["measured"] = "PREPARED_OR_RUNNING"
        else:
            n["measured"] = "NOT_CUT"

    #: Human-boundary states that GRANT permission. Anything else --
    #: NOT_ASKED, PENDING, or a state nobody has defined -- withholds it,
    #: because an unrecognised state is not a yes.
    HUMAN_ANSWERED = {"APPROVED", "EXECUTED", "RULED", "ANSWERED",
                      "GRANTED", "DONE"}

    #: And the answers that REFUSE. Listed separately from "unrecognised"
    #: so a refusal is never mistaken for a missing answer.
    HUMAN_REFUSED = {"REJECTED", "REFUSED", "DENIED", "WITHDRAWN"}

    #: Verdicts a GATE node can deliver that mean "this did not pass".
    #: A gate is a node whose job is to say yes or no; delivering the
    #: NO is the node succeeding, and it must not satisfy anything
    #: downstream.
    REJECTING_VERDICTS = {"REJECT", "REJECT_REST_FORM", "REJECT_VISUAL",
                          "FAIL", "FAILED", "REFUSED", "NO"}

    def satisfied(dep: str, dependent: str) -> bool:
        """Does `dep` satisfy `dependent`'s edge? DELIVERED, or a
        PARTIAL the Lead adjudicated for `dependent` by name.

        A DELIVERED GATE THAT SAID NO SATISFIES NOTHING, and this cost
        real money to learn. `h1-rest-form-inspection` exists to look at
        a generated mesh and reject a wrong one CHEAPLY. It looked, it
        rejected -- and because it had DELIVERED its verdict, the
        frontier immediately reported `h1-construction-loop` startable
        and told the Lead to launch a Blender writer onto the mesh that
        had just been refused. Delivering a NO is the gate WORKING.
        Reading that as permission is the `record_not_live` class one
        more time: a state field answering "did this node finish?" being
        read as "did the thing it judged pass?"
        """
        verdict = str((nodes.get(dep) or {}).get("verdict", "")).upper()
        if verdict in REJECTING_VERDICTS:
            return False

        # AN ANSWERED HUMAN BOUNDARY SATISFIES ITS DEPENDENTS.
        #
        # A `resource: human` node is skipped by the measurement loop
        # above, so it never receives a `measured` value and the
        # FINISHED: check below could never pass for one. That is
        # correct for "no lane outcome may satisfy a human edge" -- and
        # it also meant a boundary GARY HAD ANSWERED went on blocking
        # forever. Measured 2026-09-09: he authorised the bounded cost,
        # spent 30 credits and took delivery of a mesh, and the entire
        # h1 chain still computed BLOCKED behind
        # HUMAN_BOUNDARY:h1-bounded-cost.
        #
        # The invariant is unchanged: a LANE still cannot satisfy this
        # edge. What satisfies it is a HUMAN ANSWER, which is the only
        # thing that ever could.
        #
        # A REJECTION IS AN ANSWER AND DOES NOT UNLOCK. Permission
        # refused must not read as permission granted -- the same
        # distinction as the rejecting-verdict guard above.
        dep_node = nodes.get(dep) or {}
        if dep_node.get("resource") == "human":
            state = str(dep_node.get("state", "")).upper()
            if state in HUMAN_REFUSED:
                return False
            return state in HUMAN_ANSWERED

        if dep in nodes:
            m = nodes[dep].get("measured", "")
            if not m.startswith("FINISHED:"):
                return False
            outcome = m.split(":", 1)[1]
        else:
            # a dependency outside this DAG is satisfied only if its
            # namespace shows a terminal result -- never assumed.
            outcome = _lane_outcome(dep) or ""
        if outcome in DELIVERED_OK:
            return True
        if outcome not in PARTIAL_OK:
            return False
        # The reason string is required but never read by this tool.
        # It is there so the next reader can see what was waived, and
        # disagree with it.
        adj = (nodes.get(dep, {}).get("partial_adjudication") or {})
        return bool(adj.get(dependent))

    running, ready, blocked, done, closed = [], [], [], [], []
    quarantined = []
    for tid, n in nodes.items():
        if n["resource"] == "human":
            continue
        m = n.get("measured", "")
        if m.startswith("CLOSED:"):
            closed.append(tid)
            continue
        if m.startswith("QUARANTINED:"):
            quarantined.append((tid, m.split(":", 1)[1]))
            continue
        if m.startswith("FINISHED:"):
            done.append(tid)
            continue
        unmet = [d for d in n.get("depends_on", []) if not satisfied(d, tid)]
        if m == "PREPARED_OR_RUNNING":
            running.append(tid)
        elif unmet:
            n["unmet"] = unmet
            blocked.append(tid)
        else:
            ready.append(tid)

    # THE LEASE IS HELD BY A LANE, NOT BY A PROCESS. The board lane spawns
    # Blender once per render job, so between jobs `blender.exe` is absent
    # and a process check reads the lease as free. Acting on that would put
    # a second writer on the same shared state -- the exact corruption
    # capacity-1 exists to prevent. Measured on 2026-09-04: the check said
    # False while z6-shoulder-board was mid-render, and said True ninety
    # seconds later. Process presence is corroboration, never the answer.
    blender_lane = next(
        (t for t, n in nodes.items()
         if n["resource"] == "blender"
         and not n.get("measured", "").startswith("FINISHED:")
         and n.get("measured") == "PREPARED_OR_RUNNING"), None)
    blender_busy = blender_lane is not None
    blender_proc = _blender_busy()

    live = _live_workers()
    # CAPACITY IS SPENT PER LANE, SO IT MUST BE COUNTED PER LANE. This
    # subtracted `live`, the PROCESS count, from a capacity expressed in
    # workers -- and a Cursor lane is two processes against a Claude
    # lane's one. Codex reproduced it exactly: nine processes
    # representing six lanes, ample synthetic memory, capacity 12,
    # host_free 3 where it should be 6. Adding `live_lanes()` beside it
    # and leaving the arithmetic reading `live` fixed the DISPLAY and
    # left the number every admission decision uses wrong, which is
    # worse than not having added it.
    live_lane_count = live_lanes()
    # An UNKNOWN count must not free capacity. If we cannot see how many
    # lanes are running, we do not get to conclude there is room for
    # more.
    host_free = (0 if live_lane_count is None
                 else max(0, int(caps["host"]["capacity"])
                          - live_lane_count))
    # AND WHAT THE MACHINE WILL ACTUALLY HOLD. The declared capacity is a
    # CEILING; memory is the thing that binds, and on 2026-09-08 it bound
    # at zero with twelve slots nominally free.
    memory = memory_headroom()
    admits, admits_why = memory_admits(
        None if memory is None else memory["free_gib"])
    host_free = min(host_free, admits) if host_free is not None else admits

    # A lane whose worktree exists but whose process is gone is PREPARED,
    # not RUNNING, and the two must not render alike -- a dead lane looks
    # exactly like a busy one to anything that counts worktrees.
    prepared_or_running = [t for t, n in nodes.items()
                           if n.get("measured") == "PREPARED_OR_RUNNING"]
    unaccounted = (None if live is None
                   else max(0, len(prepared_or_running) - live))

    # READY nodes that could actually start right now.
    startable, withheld = [], []
    # ADDED HERE, not in the bucket loop above, because `withheld` does
    # not exist yet up there. It is also the right place semantically:
    # the loop below iterates `ready`, and a quarantined lane is
    # deliberately not ready, so it could never be added by it.
    withheld.extend(
        (tid, "E0_QUARANTINED",
         "%s: E0 has no durable approval, so this lane is neither "
         "startable nor finished and closes no dependency edge" % cls)
        for tid, cls in quarantined)
    for tid in ready:
        res = nodes[tid]["resource"]
        if res == "blender" and blender_busy:
            withheld.append((tid, "RESOURCE_BLOCKED",
                             f"the capacity-1 geometry lease is held by "
                             f"{blender_lane}"))
        elif res == "unity" and int(caps["unity"]["capacity"]) == 0:
            withheld.append((tid, "HUMAN_BOUNDARY",
                             "Unity stays at capacity 0 until Gary approves"))
        elif res == "host" and host_free <= 0:
            # NAME THE THING THAT ACTUALLY BINDS. Saying "capacity 12"
            # while memory is the constraint reads like a broken board
            # and sends the reader to the wrong lever.
            if admits <= 0:
                withheld.append((tid, "MEMORY_BLOCKED", admits_why))
                continue
            withheld.append((tid, "RESOURCE_BLOCKED",
                             f"{live} host workers live, capacity "
                             f"{caps['host']['capacity']}"))
        else:
            startable.append(tid)

    # ---- WORK STOPPED BEHIND A BOUNDARY NOBODY HAS ASKED ------------
    #
    # THE BOARD COULD NOT SEE THIS AT ALL, and it is the failure
    # CLAUDE.md records in as many words: `af-lead` reported "the board
    # is finished; nothing is left to do" while the whole limb pipeline
    # waited on a ruling. The mechanism is precise and worth naming,
    # because it is invisible from any single record:
    #
    #   a `resource: human` node is skipped by the loop above, so it is
    #   never READY, so it is never WITHHELD -- and `withheld` is the
    #   only place `verdict.decide()` learns about a HUMAN_BOUNDARY.
    #   Meanwhile `blocked` was never a board key. So nodes waiting on
    #   an unasked boundary appeared in neither input, and the ladder
    #   fell through to FINISHED.
    #
    # THIS IS A JOIN, not a record read. A boundary counts only if the
    # DAG actually holds that node, it really is `resource: human`, its
    # state is genuinely unresolved, and some non-human node's unmet
    # dependency actually points at it. Any of those failing means no
    # honest question exists and nothing is reported -- inventing one
    # from an absence is how Gary gets asked about what he has answered.
# AN ANSWER IS AN ANSWER, WHICHEVER WAY IT WENT. REJECTED and
    # EXECUTED belong here as squarely as APPROVED: Gary decided, and
    # re-raising a decided boundary is the same defect as inventing one
    # from an absence -- it interrupts him about something he has
    # already settled.
    RESOLVED = {"APPROVED", "REJECTED", "EXECUTED", "RULED", "ANSWERED",
                "CLOSED_BY_RULING", "DELIVERED", "TERMINAL", "DEFERRED",
                "SUPERSEDED", "WITHDRAWN", "MOOT", "DONE"}
    #: NOT_ASKED and PENDING both stop work and they are NOT the same
    #: thing, so the reader is told which. NOT_ASKED has never been put
    #: to Gary; PENDING has, and is waiting on him. Reporting a PENDING
    #: boundary as "never asked" would be exactly the class of error
    #: this whole join exists to remove.
    NEVER_PUT_TO_HIM = "NOT_ASKED"
    open_boundaries = {}
    for tid in blocked:
        for dep in nodes[tid].get("unmet", []):
            dep_node = nodes.get(dep)
            if dep_node is None or dep_node.get("resource") != "human":
                continue
            state = str(dep_node.get("state", "")).upper()
            if state in RESOLVED:
                continue
            open_boundaries.setdefault(dep, {
                "boundary": dep,
                "state": dep_node.get("state"),
                "ever_asked": state != NEVER_PUT_TO_HIM,
                "question": dep_node.get("what") or dep_node.get("question"),
                "blocks": [],
            })["blocks"].append(tid)
    for row in open_boundaries.values():
        row["blocks"] = sorted(row["blocks"])

    defect = bool(startable) and host_free > 0
    lanes = lane_blockers()

    # The graph's AUTHORITY digest, over the allowlist projection rather
    # than the file: the file's own hash moves when a sibling lane
    # finishes and does not move when somebody edits `state`.
    from factory.fidelity import dagprojection as _projection
    from factory.fidelity import e0 as _e0
    from factory.fidelity.identity import FidelityRefused as _FidelityRefused
    # Projected from the graph `load_dag` ALREADY returned, not re-read
    # from disk. Re-reading would bypass whatever `load_dag` resolved --
    # and `tests/unit/af/test_nospend_rehearsal.py` substitutes it, so a
    # second read looked for a milestone file that was never on disk.
    # One read, one graph, one digest.
    _binding = dict(_e0.binding(mission))
    try:
        _binding["projection_digest"] = _projection.projection_digest(
            _projection.project(dag))
    except _FidelityRefused as exc:
        # A GRAPH THAT CANNOT BE PROJECTED IS NOT AN EMPTY ONE, and the
        # two callers of this want opposite things.
        #
        # UNBOUND: this evaluation is a report -- capacity arithmetic on a
        # zero-node graph is a legitimate thing to ask, and
        # `tests/unit/supervisor/test_capacity_reaches_the_verdict.py`
        # asks it. It gets no digest and is told why, and since it is
        # already UNRESOLVED, `e0.require_bound` refuses to let anything
        # be advanced on it regardless.
        #
        # BOUND: a mission was resolved, so this answer IS authority, and
        # authority with no projection digest behind it is precisely the
        # "label without the thing it labels" defect. It raises.
        if mission is not None:
            raise
        _binding["projection_digest"] = None
        _binding["projection_why"] = (
            "this graph cannot be projected (%s), so there is no authority "
            "digest for it. The evaluation is a report about capacity and "
            "state and may not be read as authority." % exc)

    return {
        "milestone": milestone,
        **_binding,
        "live_workers": live, "host_capacity": int(caps["host"]["capacity"]),
        "live_lanes": live_lane_count,
        "memory": memory,
        "memory_admits": admits,
        "memory_admits_why": admits_why,
        "host_free": host_free, "blender_busy": blender_busy,
        "blender_lease_holder": blender_lane,
        "blender_process_present": blender_proc,
        "prepared_but_unaccounted": unaccounted,
        "running": sorted(running), "ready": sorted(ready), "done": sorted(done),
        "closed": sorted(closed),
        "quarantined": sorted(tid for tid, _ in quarantined),
        "blocked": {t: nodes[t]["unmet"] for t in sorted(blocked)},
        "open_human_boundaries": [open_boundaries[k]
                                  for k in sorted(open_boundaries)],
        "startable_now": sorted(startable),
        "withheld": [{"task_id": t, "reason": r, "why": w}
                     for t, r, w in sorted(withheld)],
        "orchestrator_defect": defect,
        # TWO SOURCES, DELIBERATELY CONCATENATED RATHER THAN MERGED. The
        # DAG carries the decisions the Lead raised; `lane_blockers`
        # carries the ones a LANE raised about itself and that nothing
        # used to read. Neither is authoritative over the other and
        # neither is rewritten here.
        "human_decisions_outstanding": (
            list(dag.get("human_decisions_outstanding", []))
            + lanes["human_ruling"]),
        "lane_blockers_unclassified": lanes["unclassified_count"],
        "lane_blockers_malformed": lanes["malformed_count"],
    }


def render(r: dict) -> str:
    out = [f"af-frontier {r['milestone']}",
           (f"  host workers {r['live_workers']}/{r['host_capacity']} "
            f"(lanes {r.get('live_lanes')}, free {r['host_free']})"
            if r["live_workers"] is not None else
            "  host workers UNKNOWN — the process query did not answer, so "
            "no capacity is assumed free"),
           f"  memory: {r['memory_admits_why']}"
           + (f"   [{r['memory']['free_gib']} GiB free of "
              f"{r['memory']['total_gib']}, {r['memory']['load_pct']}% load]"
              if r.get("memory") else ""),
           f"  blender lease: "
           + (f"HELD by {r['blender_lease_holder']}" if r["blender_busy"]
              else "free")
           + f"   (blender.exe present: {r['blender_process_present']} — "
             f"corroboration only, the lease is held by a LANE)",
           ""]
    if r["prepared_but_unaccounted"]:
        out.append(f"  !! {r['prepared_but_unaccounted']} lane(s) have a "
                   f"worktree but no live process to account for them — "
                   f"prepared-and-dead reads exactly like running here; check "
                   f"before assuming they are working")
        out.append("")
    out.append(f"  RUNNING  ({len(r['running'])}): "
               + (", ".join(r["running"]) or "-"))
    out.append(f"  DONE     ({len(r['done'])}): "
               + (", ".join(r["done"]) or "-"))
    out.append(f"  READY    ({len(r['ready'])}): "
               + (", ".join(r["ready"]) or "-"))
    if r.get("closed"):
        out.append(f"  CLOSED   ({len(r['closed'])}): "
                   + ", ".join(r["closed"])
                   + "  (by ruling or terminal - not schedulable)")
    if r["blocked"]:
        out.append("  BLOCKED:")
        for t, unmet in r["blocked"].items():
            out.append(f"    {t} <- waiting on {', '.join(unmet)}")
    if r["withheld"]:
        out.append("  WITHHELD, with a reason:")
        for w in r["withheld"]:
            out.append(f"    {w['task_id']:<28} {w['reason']} — {w['why']}")
    out.append("")
    if r["orchestrator_defect"]:
        out.append("  *** ORCHESTRATOR_DEFECT: "
                   f"{len(r['startable_now'])} node(s) can start right now and "
                   f"{r['host_free']} slot(s) are free. LAUNCH THEM: "
                   + ", ".join(r["startable_now"]))
    elif r["startable_now"]:
        out.append("  startable now: " + ", ".join(r["startable_now"]))
    else:
        out.append("  no node can start: every READY node is withheld with a "
                   "reason above, or nothing is READY.")
    if r["human_decisions_outstanding"]:
        out.append("")
        out.append("  awaiting Gary:")
        for d in r["human_decisions_outstanding"]:
            out.append(f"    - {d}")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("af-frontier")
    ap.add_argument("--milestone", default="AF-R14")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    r = evaluate(a.milestone)
    print(json.dumps(r, indent=2, sort_keys=True) if a.json else render(r))
    # Exit 3 on an orchestrator defect so a wrapper can act on it.
    return 3 if r["orchestrator_defect"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
