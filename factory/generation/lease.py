"""The single-slot GPU lease.

This is distinct from `factory.supervisor.lease`: this module controls the
single GPU/provider generation slot with a heartbeat JSON record, while the
Supervisor lease serializes Blender geometry writers using an OS descriptor
lock shared across worktrees. Neither lease substitutes for or nests the other.

One machine, one accelerator, one slot. Multi-candidate fan-out is a
**queue behind this lease**, not four processes fighting one 12 GB
card — four concurrent out-of-memory-with-retry storms look like
progress and are not.

The lease is a JSON file, by default at ``builds/_gpu/lease.json``,
holding the holder's pid, its task id, a unique holder id and a
heartbeat.

THE RULE THAT MATTERS, AND WHY
------------------------------
**A lease is reclaimed by recorded pid + heartbeat ONLY. Never by
process name, never by image name, never by "whatever else looks like
a worker".** This project has already paid for that lesson once: a
launch marker recorded an already-dead pid and each new launch swept
its *live* siblings, demoting a whole wave. Own-resource-only, exactly
like ``manifest.cleanup_allowed``.

Everything here is fail-closed. If liveness cannot be determined — the
OS refuses to answer, the record is unparseable, the clock looks wrong
— the holder is treated as ALIVE and the lease is NOT reclaimed. The
cost of waiting is a slow wave; the cost of a wrong reclaim is two
processes on one card and a corrupted run.

ACQUISITION IS ONE ATOMIC CREATE, AND ONLY THAT
-----------------------------------------------
Every path that ends in "we hold the slot" ends by winning
``os.open(O_CREAT|O_EXCL)``. Of any number of contenders exactly one
create succeeds, so two holders are not representable.

This used to read: *takeover is an optimistic compare-and-swap — a
reclaimer writes its own record with an atomic ``os.replace``, then
re-reads; two reclaimers can both write, only one can win the
re-read.* That was wrong, and the wrongness is worth keeping written
down. A write followed by a read is not a compare-and-swap: both
reclaimers can read back their own write and both conclude they hold
the slot. It also let a contender that had already LOST its exclusive
create be told "slot is free" a moment later, after the holder
released, and write itself in over whoever had legitimately taken it.

Reclaiming a genuinely stale record is now a rename, not an overwrite:
the rename is the atomic claim, the moved file is read back to confirm
it is the record that was judged, and if it is not, it goes back
untouched. See ``ledger.CampaignLock``, which was written from this
class and inherited the same defect.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

LEASE_VERSION = "afgen-gpu-lease-0.1.0"

#: A heartbeat older than this makes a lease *candidate* for reclaim.
#: Being stale is necessary, not sufficient: a live pid still holds.
DEFAULT_STALE_AFTER_SECONDS = 300.0
DEFAULT_HEARTBEAT_SECONDS = 30.0

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEASE_ROOT = _REPO_ROOT / "builds" / "_gpu"


class LeaseError(RuntimeError):
    """The lease could not be operated as asked."""


class LeaseTimeout(LeaseError):
    """``acquire()`` gave up waiting for the slot."""


class LeaseLost(LeaseError):
    """The lease this process believed it held is now held by another."""


# ---------------------------------------------------------------------
# Liveness — pid only, fail-closed
# ---------------------------------------------------------------------

_WIN_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_WIN_STILL_ACTIVE = 259
_WIN_ERROR_INVALID_PARAMETER = 87


def pid_alive(pid: int) -> bool:
    """Is *this exact pid* still running?

    Never consults a process name or image name — the identity of a
    holder is the number it recorded, nothing else. Any uncertainty
    answers True, because a false "dead" is the expensive mistake.
    """
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return True  # unparseable holder: fail closed
    if sys.platform == "win32":
        return _pid_alive_windows(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, owned by somebody else
    except OSError:
        return True  # could not tell: fail closed
    return True


def _pid_alive_windows(pid: int) -> bool:
    # os.kill() on Windows TERMINATES the target process rather than
    # probing it, so it must never be used for a liveness check here.
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    # A HANDLE is pointer-sized; without an explicit restype ctypes
    # truncates it to a C int and CloseHandle then closes the wrong
    # thing.
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int,
                                     ctypes.c_ulong]
    kernel32.GetExitCodeProcess.restype = ctypes.c_int
    kernel32.GetExitCodeProcess.argtypes = [ctypes.c_void_p,
                                            ctypes.POINTER(ctypes.c_ulong)]
    kernel32.CloseHandle.restype = ctypes.c_int
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]

    handle = kernel32.OpenProcess(
        _WIN_PROCESS_QUERY_LIMITED_INFORMATION, 0, pid)
    if not handle:
        # ERROR_INVALID_PARAMETER is the OS saying "no such pid".
        # Anything else (notably ERROR_ACCESS_DENIED) means it exists
        # and is somebody else's: alive, and not ours to reclaim.
        return ctypes.get_last_error() != _WIN_ERROR_INVALID_PARAMETER
    try:
        code = ctypes.c_ulong()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return True  # could not tell: fail closed
        return code.value == _WIN_STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


# ---------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class LeaseRecord:
    holder_id: str
    pid: int
    task_id: str
    acquired_epoch: float
    heartbeat_epoch: float
    lease_version: str = LEASE_VERSION
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "lease_version": self.lease_version,
            "holder_id": self.holder_id,
            "pid": int(self.pid),
            "task_id": self.task_id,
            "acquired_epoch": float(self.acquired_epoch),
            "heartbeat_epoch": float(self.heartbeat_epoch),
            "acquired_utc": _iso(self.acquired_epoch),
            "heartbeat_utc": _iso(self.heartbeat_epoch),
            "note": self.note,
            "reclaim_rule": "recorded pid + heartbeat ONLY; never by "
                            "process name",
        }

    @classmethod
    def from_dict(cls, payload: Any) -> "LeaseRecord | None":
        if not isinstance(payload, dict):
            return None
        try:
            return cls(
                holder_id=str(payload["holder_id"]),
                pid=int(payload["pid"]),
                task_id=str(payload.get("task_id", "")),
                acquired_epoch=float(payload.get("acquired_epoch", 0.0)),
                heartbeat_epoch=float(payload["heartbeat_epoch"]),
                lease_version=str(payload.get("lease_version",
                                              LEASE_VERSION)),
                note=str(payload.get("note", "")),
            )
        except (KeyError, TypeError, ValueError):
            return None


#: How long a Windows sharing violation is tolerated before it counts
#: as a real failure. A reader holds a lease file open for
#: microseconds; half a second is orders of magnitude of headroom.
_SHARING_RETRY_ATTEMPTS = 50
_SHARING_RETRY_DELAY = 0.01


def _retry_on_sharing_violation(operation: Callable[[], None], *,
                                sleep: Callable[[float], None] = time.sleep
                                ) -> None:
    """Run *operation*, retrying only a Windows sharing violation.

    On Windows a file another thread has open for reading cannot be
    deleted or renamed, and CPython's ``open`` does not pass
    ``FILE_SHARE_DELETE``. So a contender merely LOOKING at the lease
    makes the holder's ``release`` fail with ``PermissionError`` --
    which, from a ``finally``, leaks the card. ``ledger.py`` learned
    this and this module had not; eight threads contending for one
    slot surfaces it in about a second.

    Only ``PermissionError`` is retried. Every other ``OSError`` is a
    real failure and is raised immediately.
    """
    for attempt in range(_SHARING_RETRY_ATTEMPTS):
        try:
            operation()
            return
        except PermissionError:
            if attempt == _SHARING_RETRY_ATTEMPTS - 1:
                raise
            sleep(_SHARING_RETRY_DELAY)


def _unlink_quietly(path: Path) -> None:
    """Delete a file we ourselves parked, tolerating its absence.

    Only ever used on the uniquely-named scratch file an eviction
    renames a stale record to. Failing to remove our own litter must
    not fail an acquisition that has already succeeded.
    """
    try:
        _retry_on_sharing_violation(lambda: os.unlink(path))
    except OSError:
        pass


def _iso(epoch: float) -> str:
    from datetime import datetime, timezone
    return datetime.fromtimestamp(epoch, timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------
# The lease
# ---------------------------------------------------------------------


class GpuLease:
    """A single-slot advisory lease over the machine's accelerator.

    ``acquire()`` blocks with exponential backoff; ``release()`` is
    idempotent and only ever removes *our own* record.
    """

    def __init__(self, task_id: str, *,
                 root: Path | str | None = None,
                 stale_after_seconds: float = DEFAULT_STALE_AFTER_SECONDS,
                 clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep,
                 pid: int | None = None,
                 liveness: Callable[[int], bool] = pid_alive,
                 note: str = "") -> None:
        if not task_id:
            raise LeaseError("a lease must record the task that holds it")
        self.task_id = task_id
        self.root = Path(root) if root is not None else DEFAULT_LEASE_ROOT
        self.path = self.root / "lease.json"
        self.stale_after_seconds = float(stale_after_seconds)
        self._clock = clock
        self._sleep = sleep
        self._pid = os.getpid() if pid is None else int(pid)
        self._liveness = liveness
        self._note = note
        self._holder_id: str | None = None

    # -- introspection -------------------------------------------------

    @property
    def holder_id(self) -> str | None:
        """Our holder id while we hold the lease; None otherwise."""
        return self._holder_id

    @property
    def held(self) -> bool:
        """Do we still hold it *according to the file*, not to hope?"""
        if self._holder_id is None:
            return False
        record = self.read()
        return record is not None and record.holder_id == self._holder_id

    def read(self) -> LeaseRecord | None:
        """The current record, or None if the slot is free OR corrupt.

        Callers that must tell those two apart use :meth:`state` — a
        corrupt slot is emphatically not a free one.
        """
        return self.state()[1]

    def state(self) -> tuple[str, LeaseRecord | None]:
        """``("free"|"held"|"corrupt", record_or_None)``.

        Distinguishing *free* from *corrupt* is load-bearing: a slot
        whose record cannot be parsed carries no pid and no heartbeat,
        so nothing about it can be shown to be stale, and treating it
        as empty would hand the card to a second process while the
        first is still on it.
        """
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return "free", None
        except OSError:
            return "corrupt", None
        try:
            record = LeaseRecord.from_dict(json.loads(raw))
        except json.JSONDecodeError:
            return "corrupt", None
        if record is None:
            return "corrupt", None
        return "held", record

    def is_reclaimable(self, record: LeaseRecord | None = None) -> bool:
        """Is the current holder provably gone?

        True only when the slot is empty, or the RECORDED PID is dead,
        or its heartbeat has aged past the timeout. An unparseable
        record is NOT reclaimable — that is a corrupted slot for an
        operator to look at, not an invitation to seize the card.
        """
        return self.reclaim_reason(record) is not None

    def reclaim_reason(self, record: LeaseRecord | None = None) -> str | None:
        """Why the slot may be taken, or None if it may not."""
        if record is None:
            status, record = self.state()
            if status == "free":
                return "slot is free"
            if status == "corrupt":
                return None  # unreadable: fail closed
        if record is None:
            return None
        if not self._liveness(record.pid):
            return f"recorded pid {record.pid} is not running"
        age = self._clock() - record.heartbeat_epoch
        if age > self.stale_after_seconds:
            return (f"heartbeat is {age:.1f}s old, past the "
                    f"{self.stale_after_seconds:.1f}s timeout")
        return None

    # -- lifecycle -----------------------------------------------------

    def _create_exclusive(self, holder_id: str) -> bool:
        """Become the holder, or change nothing at all.

        ``O_CREAT|O_EXCL`` is the whole mutual exclusion: of any number
        of contenders exactly one create succeeds. Nothing else in this
        class may make a caller a holder.
        """
        now = self._clock()
        record = LeaseRecord(holder_id=holder_id, pid=self._pid,
                             task_id=self.task_id, acquired_epoch=now,
                             heartbeat_epoch=now, note=self._note)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        except PermissionError:
            # Windows: an exclusive create racing a concurrent unlink of
            # the same name reports ERROR_ACCESS_DENIED rather than
            # "already exists". We did not create it, so we do not hold
            # it.
            return False
        except OSError as exc:
            raise LeaseError(f"cannot create lease at {self.path}: {exc}")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(record.to_dict(), handle, indent=2, sort_keys=True)
        return True

    def _evict(self, stale: LeaseRecord, token: str) -> bool:
        """Remove one stale record, or leave the slot exactly as it was.

        A rename is the atomic claim: of several contenders that judged
        the same stale record, the first rename moves the file and the
        rest are told the source is gone. The moved file is read back,
        and if it is not the record that was judged then the slot
        changed hands in between, so it goes back and this round is
        lost.
        """
        parked = self.path.with_name(f"{self.path.name}.evicting.{token}")
        try:
            _retry_on_sharing_violation(
                lambda: os.rename(self.path, parked))
        except (FileNotFoundError, FileExistsError, PermissionError):
            return False
        except OSError as exc:
            raise LeaseError(f"cannot evict the stale lease at "
                             f"{self.path}: {exc}")
        raw: str | None = None
        try:
            raw = parked.read_text(encoding="utf-8")
            taken = LeaseRecord.from_dict(json.loads(raw))
            ours = taken is not None and taken.holder_id == stale.holder_id
        except (OSError, json.JSONDecodeError):
            ours = False
        if not ours:
            if raw is not None:
                try:
                    fd = os.open(self.path,
                                 os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                except OSError:
                    pass
                else:
                    with os.fdopen(fd, "w", encoding="utf-8") as handle:
                        handle.write(raw)
            _unlink_quietly(parked)
            return False
        _unlink_quietly(parked)
        return True

    def try_acquire(self) -> bool:
        """One non-blocking attempt. True if we now hold the lease.

        EVERY path that ends in "we hold it" ends by winning
        ``_create_exclusive``. That is the atomicity guarantee.

        This carried the same defect as ``ledger.CampaignLock``, which
        was written from it: the takeover branch wrote the file and
        then read it back to see whose id had landed. A write followed
        by a read is not a compare-and-swap, and it handed one slot to
        two holders two ways -- a contender told "slot is free" after
        its exclusive create had already lost, and two reclaimers of
        one stale record each reading back their own write. On the
        campaign lock the second-order effect was two writers on one
        campaign; here it is two generation runs on one card.
        """
        if self.held:
            return True
        self.root.mkdir(parents=True, exist_ok=True)
        holder_id = uuid.uuid4().hex

        if self._create_exclusive(holder_id):
            self._holder_id = holder_id
            return True

        # Contended. Read once, and judge the record that will actually
        # be evicted -- reading twice lets it change in between.
        status, existing = self.state()
        if status == "free":
            # Released between our create and our look. There is nothing
            # to evict, and writing the file here is how the slot got
            # handed out twice. Try the one atomic create again.
            if self._create_exclusive(holder_id):
                self._holder_id = holder_id
                return True
            return False
        if existing is None:
            return False                    # corrupt: fail closed
        if self.reclaim_reason(existing) is None:
            return False
        if not self._evict(existing, holder_id):
            return False
        if self._create_exclusive(holder_id):
            self._holder_id = holder_id
            return True
        return False

    def acquire(self, *, timeout: float | None = None,
                initial_backoff: float = 0.02,
                max_backoff: float = 2.0) -> "GpuLease":
        """Block until the slot is ours, with exponential backoff."""
        deadline = None if timeout is None else self._clock() + timeout
        backoff = initial_backoff
        while True:
            if self.try_acquire():
                return self
            if deadline is not None and self._clock() >= deadline:
                current = self.read()
                holder = ("free" if current is None
                          else f"task {current.task_id!r} pid {current.pid}")
                raise LeaseTimeout(
                    f"waited {timeout}s for the GPU lease at {self.path}; "
                    f"it is held by {holder}")
            self._sleep(backoff)
            backoff = min(backoff * 2.0, max_backoff)

    def heartbeat(self) -> None:
        """Refresh our heartbeat. Raises if we no longer hold the lease."""
        if self._holder_id is None:
            raise LeaseLost("this process does not hold the lease")
        current = self.read()
        if current is None or current.holder_id != self._holder_id:
            self._holder_id = None
            raise LeaseLost(
                f"the lease at {self.path} is no longer held by "
                f"{self.task_id!r}; another holder took it over")
        self._atomic_write(LeaseRecord(
            holder_id=self._holder_id, pid=self._pid, task_id=self.task_id,
            acquired_epoch=current.acquired_epoch,
            heartbeat_epoch=self._clock(), note=self._note))

    def release(self) -> bool:
        """Idempotent. Removes the slot only if WE are recorded in it.

        Returns True when this call removed our record. Calling it
        twice, or after losing the lease, is not an error — but it will
        never delete somebody else's lease, whatever the file says
        about how old it looks.
        """
        holder_id, self._holder_id = self._holder_id, None
        if holder_id is None:
            return False
        current = self.read()
        if current is None or current.holder_id != holder_id:
            return False  # not ours any more: leave it alone
        try:
            _retry_on_sharing_violation(lambda: os.unlink(self.path))
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise LeaseError(f"cannot release lease {self.path}: {exc}")
        return True

    # -- context manager ----------------------------------------------

    def __enter__(self) -> "GpuLease":
        return self.acquire()

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.release()
        return False

    # -- internals -----------------------------------------------------

    def _atomic_write(self, record: LeaseRecord) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        tmp.write_text(
            json.dumps(record.to_dict(), indent=2, sort_keys=True),
            encoding="utf-8")
        _retry_on_sharing_violation(lambda: os.replace(tmp, self.path))


class NullLease:
    """A lease-shaped object that guards nothing.

    For providers that declare ``requires_gpu=False``. It exists so the
    job runner has exactly one code path; it is never a way to skip a
    real lease for something that does touch the card.
    """

    task_id = "null"
    path = None

    def __init__(self, task_id: str = "null", **_: Any) -> None:
        self.task_id = task_id
        self.acquired = 0
        self.released = 0

    def acquire(self, **_: Any) -> "NullLease":
        self.acquired += 1
        return self

    def try_acquire(self) -> bool:
        self.acquired += 1
        return True

    def heartbeat(self) -> None:
        return None

    def release(self) -> bool:
        self.released += 1
        return False

    @property
    def held(self) -> bool:
        return self.acquired > self.released

    def __enter__(self) -> "NullLease":
        return self.acquire()

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.release()
        return False


# ---------------------------------------------------------------------
# Module-level shim
# ---------------------------------------------------------------------
#
# ADDED AT INTEGRATION, not by either lane, because neither could see
# the mismatch alone. Lane A shipped ``GpuLease`` as a class; Lane D's
# provider looked for a module-level ``acquire(...)`` and, finding
# none, generated anyway and recorded ``gpu_lease_taken: false``. That
# was the right refusal-shaped behaviour -- declining to generate
# because a helper had a different keyword would have been the wrong
# failure -- but it meant the single GPU slot was never actually
# claimed. Two concurrent providers would have discovered that the
# expensive way, on a 12 GB card.
#
# The shim is deliberately thin. It constructs the real GpuLease and
# blocks on it; nothing here re-implements the reclaim rules, which
# stay where they are audited.


def acquire(task_id: str = "afgen", *, timeout: float | None = None,
            root: Path | str | None = None,
            note: str = "") -> GpuLease:
    """Take the single GPU slot, blocking until it is ours.

    ``task_id`` is accepted positionally or by keyword, because a
    provider that cannot guess the spelling should still serialize.
    """
    return GpuLease(task_id, root=root, note=note).acquire(timeout=timeout)


def release(handle: "GpuLease | None") -> bool:
    """Release a handle from :func:`acquire`.

    Idempotent, and never touches a record it does not own.
    """
    if handle is None:
        return False
    return handle.release()
