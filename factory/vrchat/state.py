"""The durable checkpoint, and what it is NOT allowed to be.

A checkpoint here records history: which steps ran, when, with what exit
code, and which human gate the run stopped on. It is written before the
run stops, so an interrupted bootstrap always leaves a record of where
it got to.

**Resume never trusts it.** The next run re-probes the machine and
derives the outstanding work from what is actually there, not from what
the file says was done. A checkpoint that could skip a verification
would turn "I installed Unity last Tuesday" into a fact, and the whole
point of this capability is that facts come from the machine. The
checkpoint exists to carry the gate, the evidence trail and the
provenance across runs -- never to shortcut a probe.

That also makes resume safe after any interruption: a killed process, a
closed window, a reboot. The worst case is that a step which had
actually completed is planned again, and every step here is idempotent.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

# The liveness check this repo already has, and
# already got right on Windows. Imported, not reimplemented.
from factory.generation.lease import pid_alive

SCHEMA = "lb-env1-bootstrap-state/1"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_text(path: Path, text: str) -> None:
    """Temp file in the same directory, then replace.

    The same shape as ``factory.generation.ledger._atomic_write_text``,
    including the Windows lesson behind it: a reader holding the file
    open makes a plain write fail, so the write goes to a unique name
    and lands with one rename.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_retry(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _replace_with_retry(source: Path, target: Path,
                        attempts: int = 50, delay: float = 0.01) -> None:
    for attempt in range(attempts):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay)


class RunLock:
    """One bootstrap execution at a time, per state directory.

    WHY THIS EXISTS. A Unity Editor install takes tens of minutes. If a
    second `af-vrchat.cmd bootstrap` starts while the first is still
    downloading, two installers fight over the same editor directory --
    and the second one has no way of knowing the first is mid-flight,
    because "the editor is not installed yet" looks identical either
    way.

    The primitive is the one this repo already trusts: `O_CREAT|O_EXCL`
    is the whole mutual exclusion, and a PID that is no longer alive
    makes the lock stale. Nothing here is a compare-and-swap on file
    contents, because that is exactly the bug that had to be fixed out
    of the generation ledger and the GPU lease.

    Worth saying plainly: this guards against a second BOOTSTRAP. It
    cannot see a Unity helper orphaned by an earlier kill. The real
    protection against that is not killing the first install at all,
    which is what the execution budgets are for.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._held = False

    def read(self) -> dict | None:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def holder(self) -> dict | None:
        """Whoever holds this lock AND is still running. Else None."""
        record = self.read()
        if not record:
            return None
        pid = record.get("pid")
        if not isinstance(pid, int) or not pid_alive(pid):
            return None
        return record

    def acquire(self, *, mode: str) -> bool:
        """Take it, or say who has it. Never wait, never steal a live one."""
        payload = json.dumps({
            "pid": os.getpid(), "mode": mode, "since_utc": utc_now(),
            "host": os.environ.get("COMPUTERNAME", ""),
        }, indent=2) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            handle = os.open(str(self.path),
                             os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if self.holder() is not None:
                return False
            # The holder is gone. Clear the corpse and try once more --
            # once, so two racing reclaimers cannot loop.
            _unlink_quietly(self.path)
            try:
                handle = os.open(str(self.path),
                                 os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                return False
        except OSError:
            # An unwritable state directory must not stop a bootstrap
            # that would otherwise work.
            self._held = False
            return True
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
        self._held = True
        return True

    def release(self) -> None:
        if self._held:
            _unlink_quietly(self.path)
            self._held = False


def _unlink_quietly(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


class BootstrapState:
    """Append-only history plus the current gate, on disk."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.data = self._load()

    def _load(self) -> dict:
        try:
            raw = self.path.read_text(encoding="utf-8")
        except OSError:
            return self._fresh()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # A corrupt checkpoint is history we cannot read. It is not a
            # reason to refuse: the machine is still the source of truth,
            # so start a new record and say the old one was unreadable.
            fresh = self._fresh()
            fresh["recovered_from_corrupt_state"] = True
            return fresh
        if not isinstance(data, dict) or data.get("schema") != SCHEMA:
            fresh = self._fresh()
            fresh["recovered_from_unknown_schema"] = True
            return fresh
        return data

    @staticmethod
    def _fresh() -> dict:
        return {"schema": SCHEMA, "created_utc": utc_now(),
                "runs": 0, "history": [], "gate": None,
                "last_result": None}

    # -- recording -----------------------------------------------------

    def begin_run(self, *, mode: str, argv: list) -> str:
        run_id = uuid.uuid4().hex[:12]
        self.data["runs"] = int(self.data.get("runs", 0)) + 1
        self.data["current_run"] = {
            "run_id": run_id, "mode": mode, "argv": list(argv),
            "started_utc": utc_now(),
        }
        self.save()
        return run_id

    def record_step(self, step, ran, *, verified: bool) -> None:
        self.data.setdefault("history", []).append({
            "run_id": self.data.get("current_run", {}).get("run_id"),
            "step": step.id,
            "title": step.title,
            "argv": list(step.argv),
            "returncode": None if ran is None else ran.returncode,
            "verified": verified,
            "at_utc": utc_now(),
        })
        self.save()

    def note_module_eula(self, evidence: dict) -> None:
        """Unity asked for module licence acceptance. Remember it.

        So the next run raises the gate instead of running the same
        install again to be told the same thing. The evidence is Unity's
        own message and the module list, kept verbatim.
        """
        self.data["requires_module_eula"] = {
            **evidence, "since_utc": utc_now()}
        self.save()

    def clear_module_eula(self) -> None:
        if self.data.pop("requires_module_eula", None) is not None:
            self.save()

    @property
    def module_eula(self) -> dict | None:
        return self.data.get("requires_module_eula")

    def set_gate(self, step, action: str) -> None:
        """Written BEFORE the run stops, never after."""
        self.data["gate"] = {
            "step": step.id,
            "gate": step.human_gate,
            "action": action,
            "since_utc": utc_now(),
            "run_id": self.data.get("current_run", {}).get("run_id"),
        }
        self.save()

    def clear_gate(self) -> None:
        if self.data.get("gate") is not None:
            self.data.setdefault("history", []).append({
                "step": self.data["gate"].get("step"),
                "gate_cleared": self.data["gate"].get("gate"),
                "at_utc": utc_now(),
            })
        self.data["gate"] = None
        self.save()

    def finish_run(self, result: dict) -> None:
        current = self.data.get("current_run")
        if current is not None:
            current["finished_utc"] = utc_now()
            current["state"] = result.get("state")
        self.data["last_result"] = {
            "state": result.get("state"),
            "at_utc": utc_now(),
            "outstanding_steps": result.get("outstanding_steps"),
        }
        self.save()

    def save(self) -> None:
        _atomic_write_text(
            self.path,
            json.dumps(self.data, indent=2, sort_keys=True) + "\n")

    # -- reading -------------------------------------------------------

    @property
    def gate(self) -> dict | None:
        return self.data.get("gate")

    @property
    def completed_steps(self) -> list:
        return [h["step"] for h in self.data.get("history", [])
                if h.get("verified")]
