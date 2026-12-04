"""Who owns this project's Unity editor?

THE PROBLEM THIS SOLVES

The factory launched a Unity per verb and assumed it was alone. It was
not. A failed-looking upload left a visible editor open, and the next
interactive run hit Unity's project-path handoff: the launcher forwarded
to the running instance, printed

    Successfully changed project path ... return code 0

and exited with code 0 after 42 log lines, writing no report. The runner
read "exit 0, no report" as a completed run that produced nothing, and
gave up. Meanwhile Gary got Unity's "another Unity instance is running
with this project open" dialog.

So this module answers one question before any interactive verb starts:
is there already an editor for THIS project, and whose is it?

WHAT IT WILL NEVER DO

Kill a Unity that the factory did not start. A user's editor, with their
unsaved work in it, is not the factory's to close. When one is found the
run is REFUSED with the PID, and Gary decides.
"""
from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

#: Unity writes this while it holds a project -- but LATE. Measured: a
#: live editor (pid 26320) was mid-launch with no lockfile on disk at
#: all. So presence is weak evidence that an editor WAS here, and
#: absence is no evidence of anything. The process table decides;
#: this only distinguishes "stale" from "never".
LOCKFILE = Path("Temp") / "UnityLockfile"

#: What an editor of ours always has on its command line.
FACTORY_MARKER = "AvatarFactory.Bridge."

NONE = "none"
FACTORY = "factory-owned"
USER = "user-owned"
STALE = "stale"


@dataclass
class EditorState:
    """What is holding the project, and what may be done about it."""

    kind: str = NONE
    pid: int | None = None
    command_line: str | None = None
    lockfile_present: bool = False
    started_by_factory: bool | None = None
    detail: dict = field(default_factory=dict)

    @property
    def may_launch(self) -> bool:
        """A fresh editor can be started right now."""
        return self.kind in (NONE, STALE)

    @property
    def must_refuse(self) -> bool:
        """Someone else's editor. Not ours to close."""
        return self.kind == USER

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "pid": self.pid,
            "lockfile_present": self.lockfile_present,
            "started_by_factory": self.started_by_factory,
            "may_launch": self.may_launch,
            "must_refuse": self.must_refuse,
            **self.detail,
        }


def _running_editors() -> list:
    """Every Unity.exe on this machine, with its command line.

    Read through Windows' own process table. A command line is how an
    editor says which project it opened and whether the factory sent
    it, and neither is guessable from the outside.
    """
    script = (
        "Get-CimInstance Win32_Process "
        "-Filter \"Name='Unity.exe'\" "
        "| Select-Object ProcessId,CommandLine "
        "| ConvertTo-Json -Compress"
    )
    try:
        done = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive",
             "-Command", script],
            capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return []
    text = (done.stdout or "").strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except ValueError:
        return []
    if isinstance(parsed, dict):
        parsed = [parsed]
    out = []
    for row in parsed:
        if not isinstance(row, dict):
            continue
        out.append({"pid": row.get("ProcessId"),
                    "command_line": row.get("CommandLine") or ""})
    return out


def _owns(command_line: str, project_root: Path) -> bool:
    """Does this process have THIS project open?

    Compared case-insensitively with both separators normalised: Unity
    is handed a Windows path and reports it back in whichever form it
    please, and a mismatch here would classify our own editor as
    somebody else's.
    """
    if not command_line:
        return False
    wanted = str(project_root.resolve()).replace("\\", "/").lower()
    seen = command_line.replace("\\", "/").lower()
    return wanted in seen


def observe(project_root: Path, evidence_dir: Path) -> EditorState:
    """Classify whatever currently holds this project."""
    project_root = Path(project_root)
    lock = project_root / LOCKFILE
    state = EditorState(lockfile_present=lock.is_file())

    editors = [e for e in _running_editors()
               if _owns(e["command_line"], project_root)]

    if not editors:
        # A lockfile with nothing behind it is the residue of an editor
        # that died. Unity itself treats this as recoverable, and so
        # does the factory: it is not a reason to refuse.
        state.kind = STALE if state.lockfile_present else NONE
        state.detail["why"] = (
            "a lockfile remains but no Unity holds this project; the "
            "previous editor exited without cleaning up"
            if state.lockfile_present
            else "no Unity has this project open")
        return state

    editor = editors[0]
    state.pid = editor["pid"]
    state.command_line = editor["command_line"]
    state.detail["editor_count"] = len(editors)

    # THE MARKER IS THE EVIDENCE. A synchronous run has no PID to
    # write down -- the runner returns only after Unity has exited --
    # so ownership is read from the command line the factory itself
    # composed. Proven live: pid 26320 classified factory-owned.
    ours = FACTORY_MARKER in (editor["command_line"] or "")
    state.started_by_factory = ours
    state.kind = FACTORY if ours else USER
    state.detail["why"] = (
        "an editor the factory started is still running this project"
        if ours else
        "a Unity editor this factory did not start has the project "
        "open; it may hold unsaved work and will not be touched")
    return state


def refusal(state: EditorState, project_root: Path) -> str:
    """What to tell Gary about an editor that is not ours."""
    return (
        f"REFUSED: Unity (pid {state.pid}) already has this project "
        f"open and the factory did not start it:\n"
        f"    {project_root}\n"
        f"Running now would give you Unity's duplicate-instance "
        f"dialog, or hand this run off to that editor and report a "
        f"success that never happened. It is not closed automatically "
        f"because it may hold unsaved work. Close it, then re-run.")


# --- Unity's launcher handoff ----------------------------------------

#: What the launcher prints when it forwards to another instance and
#: exits. Matched on the LOG, because the exit code is 0 either way.
HANDOFF_MARKER = "Successfully changed project path"


def looks_like_handoff(returncode: int, report_written: bool,
                       log_text: str) -> bool:
    """Did Unity forward this launch to another editor and exit?

    All three together, because none is conclusive alone: a real run
    also exits 0, and a real run's log also contains the marker. Only a
    run that exited cleanly, wrote NO report, and never got past the
    project-path change is a handoff.
    """
    if returncode != 0 or report_written:
        return False
    return HANDOFF_MARKER in (log_text or "")
