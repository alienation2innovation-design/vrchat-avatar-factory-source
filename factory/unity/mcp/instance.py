"""The clone-bound Unity instance selector. Typed, derived, and refusing.

WHY THIS EXISTS. The second pilot's server never attached to the Editor.
Attaching needs `set_active_instance`, and the policy DENIES that tool
because a caller who can name an instance can name the AUTHORITATIVE
project. This module is the one place an instance gets chosen, and the
caller supplies NOTHING that chooses it: no project path, no instance
id, no PID, no selector string. Everything is derived from the sealed
operation state, and the answer is exactly one instance or a refusal.

WHAT THE UPSTREAM ADVERTISES, and why none of it is trusted alone. At
the pinned commit the Unity-side bridge writes
`~/.unity-mcp/unity-mcp-status-<sha1(dataPath)[:8]>.json` carrying
`project_path` (the `Assets` folder), `project_name`, `unity_port`,
`unity_version` and a heartbeat. It carries NO PID. The server reads
these from `Path.home()/.unity-mcp` -- hardcoded, so the directory
cannot be isolated per operation -- and, if it cannot find the hash it
was given, it "return[s] the most recent regardless of hash". A stale
file from a dead Editor survives with `reason: ready`. So:

  * a status file is a CLAIM about a project path. It is resolved to a
    real path, junctions refused, and compared for EQUALITY (never
    prefix, never case-trick) against the clone root from the sealed
    state -- and against the authoritative root, which is never
    selectable whatever else matches.
  * process identity comes from the OPERATING SYSTEM, not the file:
    the PID that owns `unity_port`'s listening socket must equal the
    PID this operation launched, and that PID's creation time must
    equal the one sealed at launch, so a reused PID is refused.
  * because the server falls back to the most recent file, selection
    refuses if ANY other status file describes a live listener, and
    requires the clone's file to be the newest. A stale file that is
    provably this operation's own -- its path inside the operation
    namespace, its port dead -- is reaped and recorded; any other stale
    file is left alone and reported.

WHAT SELECTION IS. Session routing. It is written as such, and it is
not project evidence, not a measurement, and not a visual anything.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from factory.unity.mcp.clone import CloneRefused, _has_reparse_point
from factory.unity.mcp.policy import UnityMcpRefused

STATUS_GLOB = "unity-mcp-status-*.json"
OPERATION_STATE_NAME = "operation-state.json"
OPERATION_STATE_SCHEMA = "af-unity-mcp-operation-state/1"


def default_status_dir() -> Path:
    """Where the upstream server reads. Hardcoded there; named here."""
    return Path.home() / ".unity-mcp"


# ------------------------------------------------------ sealed state


@dataclass(frozen=True)
class OperationState:
    """What the launch sealed. The selector reads this and nothing else."""

    session_token: str
    operation_id: str
    candidate_id: str
    clone_root: str
    authoritative_root: str
    launched_unity_pid: int
    launched_unity_create_time: str
    sealed_utc: str
    transport: str = "stdio"


def seal_operation_state(path, *, session, authoritative_root,
                         launched_unity_pid, launched_unity_create_time,
                         transport="stdio") -> OperationState:
    """Write the launch facts once, mode `x`. The selector derives from
    this file; a state that can be rewritten can be re-aimed."""
    state = OperationState(
        session_token=session.token,
        operation_id=session.identity.operation_id,
        candidate_id=session.identity.candidate_id,
        clone_root=str(Path(session.clone_root).resolve()),
        authoritative_root=str(Path(authoritative_root).resolve()),
        launched_unity_pid=int(launched_unity_pid),
        launched_unity_create_time=str(launched_unity_create_time),
        sealed_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        transport=str(transport))
    if state.transport != "stdio":
        raise UnityMcpRefused([
            f"transport {state.transport!r} is not the approved pilot "
            f"transport; clone-bound instance discovery requires stdio's "
            f"status mechanism, so a non-stdio operation state is refused "
            f"at sealing"])
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8", newline="\n") as handle:
        json.dump({"schema": OPERATION_STATE_SCHEMA, **state.__dict__},
                  handle, indent=2, sort_keys=True)
        handle.write("\n")
    return state


def read_operation_state(path) -> OperationState:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if document.get("schema") != OPERATION_STATE_SCHEMA:
        raise UnityMcpRefused([
            f"{path} is not an {OPERATION_STATE_SCHEMA} record; the "
            f"selector derives from sealed launch facts and nothing else"])
    document.pop("schema")
    return OperationState(**document)


# ------------------------------------------------------- OS identity


def process_create_time(pid: int):
    """Creation time from the OS, or None if the PID is not alive."""
    script = (f"(Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}' "
              f"-ErrorAction SilentlyContinue).CreationDate")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                             capture_output=True, text=True, timeout=30)
        raw = (out.stdout or "").strip()
        return raw or None
    except Exception:
        return None


def listening_owner(port: int):
    """The PID owning a LISTENING socket on `port`, or None."""
    script = (f"(Get-NetTCPConnection -State Listen -LocalPort {int(port)} "
              f"-ErrorAction SilentlyContinue | Select-Object -First 1 "
              f"-ExpandProperty OwningProcess)")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                             capture_output=True, text=True, timeout=30)
        raw = (out.stdout or "").strip()
        return int(raw) if raw.isdigit() else None
    except Exception:
        return None


# --------------------------------------------------------- resolving


def _real(path) -> str:
    """Real path, junctions resolved, case-folded for the comparison.

    NTFS is case-insensitive, so `Clone` and `clone` are one directory
    and must compare equal -- otherwise a case trick would make the
    authoritative project look like something other than itself.
    """
    return os.path.normcase(os.path.realpath(str(path)))


def _project_root_from_data_path(data_path: str) -> str:
    text = str(data_path).replace("\\", "/").rstrip("/")
    if text.lower().endswith("/assets"):
        text = text[: -len("/assets")]
    return text


def _refuse_junctions(raw_path: str) -> None:
    lexical = Path(str(raw_path))
    for parent in [lexical, *lexical.parents]:
        if _has_reparse_point(parent):
            raise UnityMcpRefused([
                f"an advertised project path passes through a junction or "
                f"symlink at {parent}; the path is textually one place and "
                f"the bytes are another, and it is refused without being "
                f"followed"])


def instance_id_for(project_name: str, data_path: str) -> str:
    """`Name@hash` exactly as the upstream computes it: SHA-1 of the
    UTF-8 dataPath, first eight hex characters."""
    digest = hashlib.sha1(str(data_path).encode("utf-8")).hexdigest()[:8]
    return f"{project_name}@{digest}"


# --------------------------------------------------------- selection


@dataclass(frozen=True)
class Selection:
    """Session routing. Not evidence of anything else."""

    instance_id: str
    project_name: str
    unity_port: int
    owning_pid: int
    status_file: str
    clone_root_real: str
    what_this_is: str = ("SESSION ROUTING ONLY. It says which Editor the "
                         "facade's calls go to. It is not project evidence, "
                         "not a measurement, and not visual approval")


def select_clone_instance(state: OperationState, *, status_dir=None,
                          owner_of_port=listening_owner,
                          create_time_of=process_create_time) -> dict:
    """Exactly one instance that is the clone AND is ours, or refuse.

    Every refusal reason is collected so the report says how many walls
    there were, and the reap of this operation's own stale file is
    recorded rather than silent.
    """
    directory = Path(status_dir) if status_dir else default_status_dir()
    clone_real = _real(state.clone_root)
    authoritative_real = _real(state.authoritative_root)
    if clone_real == authoritative_real:
        raise UnityMcpRefused([
            "the sealed state names the AUTHORITATIVE project as the clone; "
            "nothing is selectable and the operation itself is wrong"])

    refusals, matches, others_live, stale_reaped, stale_left = [], [], [], [], []
    files = sorted(directory.glob(STATUS_GLOB),
                   key=lambda p: p.stat().st_mtime, reverse=True) \
        if directory.is_dir() else []

    for path in files:
        try:
            claim = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            refusals.append(f"{path.name} is not readable JSON; a malformed "
                            f"claim is refused, not skipped")
            continue

        data_path = claim.get("project_path")
        name = claim.get("project_name")
        port = claim.get("unity_port")
        if not isinstance(data_path, str) or not isinstance(name, str) \
                or not isinstance(port, int):
            refusals.append(f"{path.name} lacks project_path, project_name "
                            f"or an integer unity_port; forged or truncated "
                            f"metadata is refused")
            continue

        # the file name must agree with the path it claims
        expected_id = instance_id_for(name, data_path)
        if not path.stem.endswith(expected_id.split("@", 1)[1]):
            refusals.append(f"{path.name} claims dataPath {data_path!r} but "
                            f"is not named for its hash; the file and its "
                            f"claim disagree")
            continue

        root_raw = _project_root_from_data_path(data_path)
        try:
            _refuse_junctions(root_raw)
        except UnityMcpRefused as problem:
            refusals.extend(problem.refusals)
            continue
        root_real = _real(root_raw)

        if root_real == authoritative_real:
            refusals.append(f"{path.name} advertises the AUTHORITATIVE "
                            f"project; it is never selectable")
            continue

        owner = owner_of_port(port)
        live = owner is not None

        if root_real != clone_real:
            # not ours to select. Live ones are a routing hazard because
            # of the server's most-recent fallback; stale ones are noted.
            if live:
                others_live.append(path.name)
            else:
                stale_left.append(path.name)
            continue

        # it IS the clone path. Now: is it OUR Editor, alive, this launch?
        if not live:
            # a dead listener for our own clone: this operation's stale
            # file, and provably ours because the path is our clone root
            try:
                path.unlink()
                stale_reaped.append(path.name)
            except OSError:
                stale_left.append(path.name)
            continue
        if owner != state.launched_unity_pid:
            refusals.append(
                f"{path.name} is the clone, but port {port} is owned by pid "
                f"{owner} and this operation launched pid "
                f"{state.launched_unity_pid}; a different process on our "
                f"clone is not ours")
            continue
        created = create_time_of(owner)
        if created is None or str(created) != state.launched_unity_create_time:
            refusals.append(
                f"pid {owner} matches but its creation time "
                f"{created!r} is not the sealed "
                f"{state.launched_unity_create_time!r}; a reused PID is a "
                f"different process wearing the same number")
            continue
        matches.append((path, name, data_path, port, owner))

    if others_live:
        refusals.append(
            f"{len(others_live)} other live Unity instance(s) are advertising "
            f"{others_live}; the upstream server falls back to the most "
            f"recent status file regardless of hash, so selection refuses "
            f"while any other live instance could be routed to")
    if len(matches) == 0:
        refusals.append("no advertised instance is the clone AND this "
                        "operation's own live Editor; zero matches refuses")
    if len(matches) > 1:
        refusals.append(f"{len(matches)} instances match the clone; "
                        f"ambiguity refuses rather than picking one")
    if matches and files and files[0] != matches[0][0]:
        refusals.append(
            f"the clone's status file is not the newest in {directory}; "
            f"the server's most-recent fallback would out-select it")
    if refusals:
        raise UnityMcpRefused(refusals)

    path, name, data_path, port, owner = matches[0]
    selection = Selection(
        instance_id=instance_id_for(name, data_path), project_name=name,
        unity_port=port, owning_pid=owner, status_file=str(path),
        clone_root_real=clone_real)
    return {
        "selection": selection,
        "instance_id": selection.instance_id,
        "routing_only": True,
        "stale_reaped_ours": stale_reaped,
        "stale_left_not_ours": stale_left,
        "status_files_seen": [p.name for p in files],
        "derived_from": "the sealed operation state; nothing caller-supplied",
    }
