"""One Unity MCP operation: who owns it, and whether it may start.

ADMISSION IS MEASURED, NEVER ASSUMED, and it reuses what already exists
rather than building a second orchestration framework beside it:

  * `factory.supervisor.lease.WriterLease(resource="unity")` -- the
    capacity-1 Unity lease. `agents/dag/af-r14.json` has declared
    `unity: {capacity: 1}` since Gary lifted it from 0 on 2026-09-04,
    and that same `why` already names what the lift does NOT cover:
    upload, credentials, accepting licence terms, moving
    CURRENT-PC-MASTER, recording a visual approval, and claiming a
    headset test. Nothing here widens it.
  * `factory.avatar.editor_lock` -- whose Unity is already open. It
    answers NONE / FACTORY / USER / STALE and it will never kill a Unity
    the factory did not start. A user's editor with unsaved work in it
    is not ours to close, so a USER editor REFUSES the run and Gary
    decides.
  * `tools.af.frontier.memory_admits` -- the 6.0 GiB floor. The 5.0 GiB
    figure in its message is where an OOM once took three launchers with
    it; it is a DANGER MARKER, not a launch threshold, and this module
    requires the floor and `host_free >= 1`.

WHAT A SESSION IS BOUND TO. Exactly one candidate, one operation, one
Unity version, one SDK version, one manifest and lock pair, and one
Unity MCP commit. A session token is derived from all of them, so a
token from a different operation does not open this one, and a token
from an earlier run of the same operation is STALE and refuses.

Nothing here launches anything. `admit()` decides; the caller acts.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from factory.unity.mcp.clone import CloneIdentity
from factory.unity.mcp.policy import UnityMcpRefused, load_policy

#: The floor the frontier already enforces for worker admission. Named
#: here so a reader can see the number this module refuses to lower.
MEMORY_FLOOR_GIB = 6.0

#: What a Unity MCP operation needs on top of the floor, IN LANE UNITS.
#: Necessary and NOT sufficient -- see below.
REQUIRED_HOST_FREE = 1

#: WHAT A UNITY EDITOR ACTUALLY COSTS. `None` means UNMEASURED, and
#: UNMEASURED refuses.
#:
#: `frontier.WORKER_COST_GIB` is 1.0 and its own comment says what it
#: was calibrated on: "Claude workers ran ~0.5 GiB working set each; a
#: Cursor lane runs TWO node processes." Those are API-latency-bound
#: Python lanes. A Unity Editor holding a VRChat SDK project open is
#: not one, and dividing headroom by 1.0 to admit one answers a
#: different question from the one being asked.
#:
#: So `memory_admits() >= 1` is kept as a NECESSARY condition and is no
#: longer treated as a sufficient one. The number below is written by a
#: measurement of a real Editor on this machine -- never by a plan, and
#: never widened to make a launch possible.
#: MEASURED 2026-09-19 on this machine: a real Unity 2022.3.22f1
#: opening the cloned VRChat SDK project in batchmode -nographics
#: peaked at 3.501 GiB working set and drew free RAM from 7.07 to
#: 3.12 GiB. Evidence: docs/r14/evidence/phase-2/unity-editor-memory-cost.json
#:
#: THIS IS A FLOOR ON THE REAL COST, NOT A CEILING. Batchmode with no
#: graphics is the cheapest an Editor gets; an interactive one with a
#: GUI, plus the MCP Python server beside it, costs more.
UNITY_EDITOR_COST_GIB = 3.5

#: MEASURED 2026-09-19: the local MCP server alone, held resident on
#: loopback HTTP for 45.7 s with telemetry disabled and nothing
#: connected, peaked at 0.127 GiB across its process tree.
#:
#: TWO EARLIER RUNS WERE NOT MEASUREMENTS AND ARE NOT USED. The first
#: crashed in 4.7 s on a MAX_PATH failure (0.078 GiB -- the cost of a
#: crash); the second exited cleanly in 8.8 s because the default stdio
#: transport ends at EOF (0.135 GiB -- the cost of a server that
#: started and quit). Only the resident run measures what it claims.
MCP_SERVER_COST_GIB = 0.127

#: Headroom for the launch and the import spike itself, on top of both
#: measured peaks. Gary set the minimum at 0.5 GiB.
LAUNCH_MARGIN_GIB = 0.5

#: MEASURED 2026-09-19 BY THE PILOT: both processes resident TOGETHER,
#: Unity in batchmode WITH graphics compiling the newly added package
#: while the server was up, peaked at 4.337 GiB combined (Unity 4.213 +
#: server 0.124, sampled every 3 s across the process trees).
#:
#: THIS IS HIGHER THAN THE SUM OF THE SEPARATE MEASUREMENTS (3.628) and
#: higher than the conservative pre-pilot cost (4.127). The separate
#: Unity figure was batchmode -nographics with nothing new to compile;
#: the pilot had graphics and a package import. The conservative
#: estimate under-shot by 0.21 GiB, and the pilot was still safe only
#: because it launched with 16 GiB free. When this value is present it
#: is used INSTEAD of the sum, because a measurement of the real thing
#: outranks an estimate assembled from two other things.
COMBINED_PEAK_GIB = 4.337
COMBINED_PEAK_EVIDENCE = (
    "docs/r14/evidence/phase-2/unity-mcp-pilot-2026-09-19.json")

#: Where the measured values are recorded.
UNITY_COST_EVIDENCE = (
    "docs/r14/evidence/phase-2/unity-editor-memory-cost.json")
MCP_COST_EVIDENCE = (
    "docs/r14/evidence/phase-2/mcp-server-memory-cost.json")


#: NOT SUPPLIED is a different thing from EXPLICITLY UNMEASURED, and a
#: default of `None` cannot tell them apart. That conflation is the one
#: `lease.declared_capacity` already had -- "an absence and a
#: declaration became the same answer at the one moment the difference
#: matters" -- so a sentinel keeps them separate here.
_UNSET = object()


def operation_cost_gib(unity=_UNSET, server=_UNSET, margin=_UNSET,
                       combined=_UNSET):
    """The COMPLETE cost, or None meaning UNMEASURED.

    Both processes or nothing. A cost with one component missing is
    not a conservative cost, it is an incomplete one, and admitting on
    it would be the same defect as admitting an Editor on a Python-lane
    counter. Passing `None` for a component asserts UNMEASURED and
    returns None; omitting it uses the measured module value.
    """
    unity = UNITY_EDITOR_COST_GIB if unity is _UNSET else unity
    server = MCP_SERVER_COST_GIB if server is _UNSET else server
    margin = LAUNCH_MARGIN_GIB if margin is _UNSET else margin
    combined = COMBINED_PEAK_GIB if combined is _UNSET else combined
    if margin is None:
        return None
    # A MEASURED COMBINED PEAK OUTRANKS THE SUM OF TWO SEPARATE ONES.
    # The pilot measured the real thing at 4.337 GiB, above the 3.628
    # the two separate probes added to, so when it is present it is
    # what the margin is applied to.
    if combined is not None:
        return round(float(combined) + float(margin), 3)
    if unity is None or server is None:
        return None
    return round(float(unity) + float(server) + float(margin), 3)


def required_free_gib(unity=_UNSET, server=_UNSET, margin=_UNSET,
                      combined=_UNSET):
    """What must be free for the floor to survive the launch."""
    cost = operation_cost_gib(unity, server, margin, combined)
    return None if cost is None else round(MEMORY_FLOOR_GIB + cost, 3)

UNITY_RESOURCE = "unity"

#: Editor ownership states that refuse a run outright.
REFUSING_EDITOR_STATES = ("user-owned", "stale")


@dataclass(frozen=True)
class SessionIdentity:
    """One operation, bound to everything that decides what it means."""

    identity: CloneIdentity
    clone_root: str
    started_utc: str
    pid: int = field(default_factory=os.getpid)

    @property
    def token(self) -> str:
        """Derived from the whole binding, never issued separately.

        A token that could be minted independently of the operation is
        a token that can be replayed into a different one.
        """
        payload = {
            "identity_digest": self.identity.digest(),
            "clone_root": self.clone_root,
            "started_utc": self.started_utc,
            "pid": self.pid,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def record(self) -> dict:
        return {
            "token": self.token,
            "identity": dict(self.identity.__dict__),
            "identity_digest": self.identity.digest(),
            "clone_root": self.clone_root,
            "started_utc": self.started_utc,
            "pid": self.pid,
        }


def check_token(session: SessionIdentity, presented) -> None:
    """Refuse a token from another operation, or from an earlier run."""
    if presented != session.token:
        raise UnityMcpRefused([
            "this session token does not match the operation it is being "
            "used on. A token is derived from the candidate, the "
            "operation, the clone root, the start time and the pid "
            "together, so one that does not match is either a different "
            "operation or an earlier, STALE run of this one"])


# ---------------------------------------------------------- admission


def measure_capacity(repo_root=".") -> dict:
    """Live, every time. Never cached, never read off a record."""
    from tools.af import frontier

    admits, why = frontier.memory_admits()
    free_gib = None
    try:
        free_gib = float(frontier.memory_headroom()["free_gib"])
    except Exception:                                  # pragma: no cover
        pass
    return {
        "memory_admits": int(admits),
        "free_gib": free_gib,
        "why": str(why),
        "floor_gib": MEMORY_FLOOR_GIB,
        "required_host_free": REQUIRED_HOST_FREE,
        "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def observe_editor(project_root, evidence_dir):
    """Whose Unity is open for this project, if any."""
    from factory.avatar import editor_lock

    return editor_lock.observe(Path(project_root), Path(evidence_dir))


def admit(repo_root, *, clone_root, identity: CloneIdentity,
          evidence_dir, authoritative_root,
          capacity=None, editor_state=None,
          unity_cost_gib=None) -> dict:
    """Decide whether ONE Unity MCP operation may start. Launch nothing.

    Every refusal is collected, because a caller fixing one wall at a
    time never learns how many walls there are.
    """
    refusals = []

    measured = capacity if capacity is not None else \
        measure_capacity(repo_root)
    if measured["memory_admits"] < REQUIRED_HOST_FREE:
        refusals.append(
            f"host_free is {measured['memory_admits']} and a Unity MCP "
            f"operation requires at least {REQUIRED_HOST_FREE}: "
            f"{measured['why']}. The {MEMORY_FLOOR_GIB} GiB floor is not "
            f"lowered for this, and the 5.0 GiB figure in that message is "
            f"where an OOM once took three launchers with it -- a danger "
            f"marker, not a launch threshold")

    # NECESSARY IS NOT SUFFICIENT. host_free counts PYTHON LANES at
    # frontier.WORKER_COST_GIB = 1.0, whose own comment says it was
    # measured on Claude and Cursor workers. A Unity Editor is not one,
    # so admitting one on that count answers a different question.
    cost = (unity_cost_gib if unity_cost_gib is not None
            else operation_cost_gib())
    needed = (None if cost is None
              else round(MEMORY_FLOOR_GIB + cost, 3))
    free_gib = measured.get("free_gib")
    if cost is None:
        refusals.append(
            f"the COMPLETE cost of a Unity MCP operation is UNMEASURED: "
            f"unity={UNITY_EDITOR_COST_GIB}, "
            f"server={MCP_SERVER_COST_GIB}. Both processes are accounted "
            f"for or none is, because a cost missing a component is not "
            f"conservative, it is incomplete. Record them at "
            f"{UNITY_COST_EVIDENCE} and {MCP_COST_EVIDENCE}; an "
            f"UNMEASURED cost refuses, it does not default")
    elif free_gib is not None and free_gib - cost < MEMORY_FLOOR_GIB:
        refusals.append(
            f"the complete operation costs {cost} GiB "
            f"(Unity {UNITY_EDITOR_COST_GIB} + server "
            f"{MCP_SERVER_COST_GIB} + {LAUNCH_MARGIN_GIB} margin), so "
            f"{needed} GiB must be free and {free_gib} GiB is. It would "
            f"leave {free_gib - cost:.2f} GiB, below the "
            f"{MEMORY_FLOOR_GIB} GiB floor. Refused: the floor exists to "
            f"survive the launch, not to be crossed by it")

    # THE CLONE, NEVER THE AUTHORITATIVE PROJECT.
    try:
        clone = Path(clone_root).resolve()
        authoritative = Path(authoritative_root).resolve()
        if clone == authoritative:
            refusals.append(
                "this session would attach to the AUTHORITATIVE Unity "
                "project. Unity MCP runs against a disposable clone and "
                "never against the project the bridge owns")
    except OSError:                                   # pragma: no cover
        refusals.append("the clone or authoritative root cannot be resolved")

    state = editor_state if editor_state is not None else \
        observe_editor(clone_root, evidence_dir)
    ownership = getattr(state, "ownership", None) or getattr(
        state, "state", None)
    if ownership in REFUSING_EDITOR_STATES:
        refusals.append(
            f"a Unity editor is already open for this project and it is "
            f"{ownership!r}. This session will not close it: a user's "
            f"editor with unsaved work in it is not the factory's to "
            f"close, and a stale one is evidence that something did not "
            f"finish. Gary decides")
    elif ownership == "factory-owned":
        refusals.append(
            "a factory-owned Unity editor is already running for this "
            "project. Unity capacity is 1 and a second writer on one "
            "project is a corruption risk whether or not either saves")

    for field_name in ("operation_id", "candidate_id", "candidate_sha256",
                       "unity_version", "sdk_version", "unity_mcp_commit"):
        if not getattr(identity, field_name, None):
            refusals.append(
                f"the session declares no {field_name}; an operation that "
                f"cannot name what it is working on cannot be bound to a "
                f"result")

    policy = load_policy()
    try:
        policy.check_server_identity(identity.unity_mcp_commit)
    except UnityMcpRefused as refusal:
        refusals.extend(refusal.refusals)

    if refusals:
        raise UnityMcpRefused(refusals)

    session = SessionIdentity(
        identity=identity, clone_root=str(Path(clone_root).resolve()),
        started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    return {
        "admitted": True,
        "session": session.record(),
        "capacity": measured,
        "editor_state": ownership,
        "operation_cost_gib": cost,
        "required_free_gib": needed,
        "cost_components": {
            "unity_peak_gib": UNITY_EDITOR_COST_GIB,
            "mcp_server_peak_gib": MCP_SERVER_COST_GIB,
            "launch_margin_gib": LAUNCH_MARGIN_GIB,
            "combined_peak_gib": COMBINED_PEAK_GIB,
            "cost_basis": ("measured combined peak + margin"
                           if COMBINED_PEAK_GIB is not None
                           else "sum of separate peaks + margin")},
        "admission_mode": policy.admission_mode,
        "what_this_did_not_do": (
            "start Unity, start the MCP server, or take the Unity lease. "
            "It decided that ONE operation may proceed; the caller takes "
            "the lease and acts"),
        "_session": session,
    }


def unity_lease(repo_root, *, holder):
    """The capacity-1 Unity lease, from the module that already owns it.

    Not a new lock. `agents/dag/af-r14.json` declares `unity: capacity 1`
    and `require_declared_capacity` refuses an UNDECLARED capacity rather
    than defaulting to 1 -- the conflation this repository already fixed
    once.
    """
    from factory.supervisor.lease import WriterLease

    return WriterLease(repo_root, resource=UNITY_RESOURCE, holder=holder)
