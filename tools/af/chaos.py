"""AF-C1 Lane F — attack the money path from outside.

This module holds four instruments and one reference subject. It exists
to assert one sentence under hostile conditions:

    SUBMIT COUNT == NUMBER OF UNIQUE AUTHORIZED CANDIDATE SLOTS.
    NEVER HIGHER.

WHAT IS BEING ASSERTED, AND AGAINST WHAT
----------------------------------------

The lane that writes the durable ledger (``factory/generation/ledger.py``)
is a *sibling* of this one and does not exist at this lane's base commit.
That is deliberate: a test written by the author of a lock tends to test
the lock the author was thinking about. So this module ships:

  * :class:`ReferenceLedger` — a durable ledger built ONLY from the
    frozen seam (``remote_contract``) and the frozen record schema. It is
    the *subject stand-in*, not the deliverable. Every claim this module
    makes today is a claim about the reference subject;
  * :class:`LedgerLike` — the narrow protocol the harnesses actually
    drive. At integration the Lead swaps the real ledger in behind it and
    re-runs every instrument unchanged.

A chaos result that does not say what it was run against is not
evidence, so every report this module writes carries a
``subject_under_test`` block naming the implementation and its digest.

THE INSTRUMENTS
---------------

1. :class:`ChaosServer` — a seeded loopback HTTP server with
   deterministic failure injection and a recorded transcript. The
   transcript is the evidence; the invariant is counted from it, not
   from the client's opinion of what it did.

   The case the whole design turns on is ``CREATE_THEN_DIE``: the server
   creates the task and then fails before replying. A client that reads
   that as "no task was created" pays twice. Nothing else in this wave
   can produce it.

2. :func:`run_kill_resume` — drives a full campaign in a CHILD PROCESS
   and destroys it at seven checkpoints with a real, un-catchable kill.
   A ``finally:`` block that runs is not a crash test.

3. :func:`sweep_tree` / :func:`audit_reveal_call_sites` /
   :func:`traceback_leak_probe` — an adversarial scan over every byte the
   system produced, plus a deliberate exception raised with the key in
   scope.

4. :func:`run_property_campaign` — seeded, shrinkable random operation
   sequences over N slots, with the invariants re-checked after EVERY
   step, including immediately after a simulated kill.

Reported counts are always the counts of what was actually walked. Wave
N1 established the rule the hard way: a scan that silently walked nothing
passes every assertion.

NETWORK
-------
Everything here is loopback. :func:`factory.generation.netguard` is
called before every socket this module opens, with an allow-list that
contains loopback and nothing else, so the guard refuses a live host even
if a future edit passed one in.
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import io
import json
import os
import random
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]

# MOVED TO THE FRONT, not merely ensured present. `if root not in
# sys.path: insert(0)` is the obvious spelling and it is wrong here:
# this machine's PYTHONPATH lists BOTH the main repo and this worktree,
# with the main repo first. The condition was satisfied, no insert
# happened, and `import factory` resolved to the MAIN REPO while this
# lane believed it was testing its own code.
#
# That is not a style point. `netguard`'s first refusal -- "code running
# from an agent worktree may never make a live call" -- is computed from
# the resolved location of the netguard module that ANSWERS. With the
# main repo winning the import, that module is not in a worktree, the
# refusal does not fire, and the guarantee the protocol calls
# unforgeable is silently absent. See `_egress_evidence`, which records
# which copy answered so the condition can never be invisible again.
if str(REPO_ROOT) in sys.path:
    sys.path.remove(str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT))

from factory.generation import netguard                        # noqa: E402
from factory.gitenv import git_env                             # noqa: E402
from factory.generation.remote_contract import (               # noqa: E402
    CandidateSlot,
    Disposition,
    DownloadItem,
    IllegalRemoteTransition,
    LEDGER_RECORD_VERSION,
    PreflightReport,
    REMOTE_CONTRACT_VERSION,
    RedactedUrl,
    RemoteState,
    RemoteTaskSnapshot,
    RequestPhase,
    Secret,
    SpendAuthorization,
    SpendRefused,
    SubmissionPlan,
    SubmissionReceipt,
    check_transition,
    classify_http,
    submit_refusals,
)
from factory.rc1.contracts import canonical_json, digest, short  # noqa: E402

CHAOS_VERSION = "afgen-c1-chaos-0.1.0"

#: The only hosts this lane's driver will ever be allowed to address.
LOOPBACK_ALLOW_LIST = ("127.0.0.1",)

SCHEMA_DIR = REPO_ROOT / "schema"
LEDGER_SCHEMA_PATH = SCHEMA_DIR / "ledger-record-0.1.0.schema.json"


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def factory_commit() -> str:
    """The commit under test, or the honest string ``UNKNOWN``."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT),
                             capture_output=True, text=True, timeout=20,
                             env=git_env())
    except (OSError, subprocess.SubprocessError):
        return "UNKNOWN"
    value = (out.stdout or "").strip()
    return value if out.returncode == 0 and value else "UNKNOWN"


# =====================================================================
# 0. The frozen record schema, loaded once
# =====================================================================


_SCHEMA_CACHE: dict[str, Any] = {}


def ledger_schema() -> Mapping[str, Any]:
    if "ledger" not in _SCHEMA_CACHE:
        _SCHEMA_CACHE["ledger"] = json.loads(
            LEDGER_SCHEMA_PATH.read_text(encoding="utf-8"))
    return _SCHEMA_CACHE["ledger"]


def schema_violations(record: Mapping[str, Any]) -> list[str]:
    """Every way *record* fails the frozen ledger schema, in one pass."""
    import jsonschema

    validator = jsonschema.Draft202012Validator(ledger_schema())
    return [f"{'/'.join(str(p) for p in e.path) or '<root>'}: {e.message}"
            for e in validator.iter_errors(dict(record))]


# =====================================================================
# 1. Instrument one — the chaos HTTP server
# =====================================================================


class Fault:
    """Every failure this server can inject, by name.

    Names are data: they appear in transcripts, reports and seeds, so
    they are strings rather than an Enum that would serialise as one
    anyway.
    """

    OK = "OK"
    #: Both documented rate-limit messages. They are different sentences
    #: from the vendor and a client that only recognises one of them
    #: mis-classifies the other.
    RATE_LIMIT_RPS = "RATE_LIMIT_RPS"
    RATE_LIMIT_CONCURRENCY = "RATE_LIMIT_CONCURRENCY"
    SERVER_ERROR_500 = "SERVER_ERROR_500"
    SERVICE_UNAVAILABLE_503 = "SERVICE_UNAVAILABLE_503"
    UNAUTHORIZED_401 = "UNAUTHORIZED_401"
    PAYMENT_REQUIRED_402 = "PAYMENT_REQUIRED_402"
    TRUNCATED_BODY = "TRUNCATED_BODY"
    #: THE ONE THAT MATTERS. Task created server-side, then the socket
    #: dies before a single byte of the reply is written.
    CREATE_THEN_DIE = "CREATE_THEN_DIE"
    #: Task created, socket closed, and the reply generated afterwards —
    #: the vendor did answer, into a connection that no longer existed.
    RESPONSE_AFTER_CLOSE = "RESPONSE_AFTER_CLOSE"
    SLOW_LORIS = "SLOW_LORIS"
    RESET_MID_BODY = "RESET_MID_BODY"
    #: A task id we have already issued for a DIFFERENT fingerprint.
    DUPLICATE_TASK_ID = "DUPLICATE_TASK_ID"
    #: Reconciliation is impossible: the vendor cannot list its tasks.
    LIST_UNAVAILABLE = "LIST_UNAVAILABLE"
    #: Reconciliation lies by omission: 200 with an empty list.
    LIST_EMPTY = "LIST_EMPTY"
    #: The signed asset URL has expired.
    ASSET_GONE = "ASSET_GONE"
    #: Create the task, mark a file, then hang. Used by the kill harness
    #: to destroy the client while the paid POST is genuinely in flight.
    CREATE_THEN_HANG = "CREATE_THEN_HANG"
    #: Send half an asset, mark a file, then hang. Leaves a `.part`.
    DOWNLOAD_HANG = "DOWNLOAD_HANG"


#: Faults that are safe to draw at random for the submit phase. Every
#: one of them must leave the invariant intact.
SUBMIT_FAULT_POOL = (
    Fault.OK,
    Fault.RATE_LIMIT_RPS,
    Fault.RATE_LIMIT_CONCURRENCY,
    Fault.SERVER_ERROR_500,
    Fault.SERVICE_UNAVAILABLE_503,
    Fault.UNAUTHORIZED_401,
    Fault.PAYMENT_REQUIRED_402,
    Fault.TRUNCATED_BODY,
    Fault.CREATE_THEN_DIE,
    Fault.RESPONSE_AFTER_CLOSE,
    Fault.SLOW_LORIS,
    Fault.RESET_MID_BODY,
    Fault.DUPLICATE_TASK_ID,
)

POLL_FAULT_POOL = (
    Fault.OK,
    Fault.SERVER_ERROR_500,
    Fault.SERVICE_UNAVAILABLE_503,
    Fault.RATE_LIMIT_RPS,
    Fault.TRUNCATED_BODY,
    Fault.RESET_MID_BODY,
)

DOWNLOAD_FAULT_POOL = (
    Fault.OK,
    Fault.TRUNCATED_BODY,
    Fault.RESET_MID_BODY,
    Fault.SERVER_ERROR_500,
    Fault.ASSET_GONE,
)

#: The vendor's two rate-limit sentences, verbatim in shape if not in
#: wording: one is about requests per second, one about how many jobs
#: may be in flight. A client that keys off the prose rather than the
#: status is broken by either.
RATE_LIMIT_MESSAGES = {
    Fault.RATE_LIMIT_RPS:
        "Too many requests. Please slow down your request rate.",
    Fault.RATE_LIMIT_CONCURRENCY:
        "Maximum concurrent tasks reached. Please wait for a running task "
        "to finish.",
}


@dataclass
class FaultPlan:
    """Deterministic failure injection.

    Two modes, and they compose: a ``script`` is consumed first, in
    order, per phase; when it runs out the seeded draw takes over. A run
    is therefore reproducible from ``(seed, rate, script)`` alone, which
    is what makes a red report actionable.
    """

    seed: int = 0
    rate: float = 0.0
    script: Mapping[str, Sequence[str]] = field(default_factory=dict)
    pools: Mapping[str, Sequence[str]] = field(default_factory=lambda: {
        "submit": SUBMIT_FAULT_POOL,
        "retrieve": POLL_FAULT_POOL,
        "list": (Fault.OK,),
        "download": DOWNLOAD_FAULT_POOL,
        "preflight": (Fault.OK,),
    })

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)
        self._cursor: dict[str, int] = {}
        self._lock = threading.Lock()

    def next_fault(self, phase: str) -> str:
        with self._lock:
            scripted = self.script.get(phase)
            index = self._cursor.get(phase, 0)
            if scripted is not None and index < len(scripted):
                self._cursor[phase] = index + 1
                return scripted[index]
            self._cursor[phase] = index + 1
            pool = tuple(self.pools.get(phase, (Fault.OK,)))
            if not pool or self.rate <= 0.0:
                return Fault.OK
            if self._rng.random() >= self.rate:
                return Fault.OK
            faulty = tuple(f for f in pool if f != Fault.OK) or pool
            return faulty[self._rng.randrange(len(faulty))]

    def to_dict(self) -> dict[str, Any]:
        return {"seed": self.seed, "rate": self.rate,
                "script": {k: list(v) for k, v in self.script.items()},
                "consumed": dict(self._cursor)}


@dataclass
class ServerTask:
    task_id: str
    fingerprint: str
    slot_id: str
    created_ms: int
    status: str = "PENDING"
    progress: int = 0
    consumed_credits: int | None = None
    expires_ms: int | None = None
    poll_count: int = 0


class ChaosState:
    """Everything the server knows, shared across handler threads.

    Lives in the PARENT process of the kill harness on purpose: a
    transcript that dies with the client it is recording proves nothing
    about a client that was killed.
    """

    def __init__(self, plan: FaultPlan, *, asset_signature: str,
                 polls_before_success: int = 1,
                 marker_dir: Path | None = None) -> None:
        self.plan = plan
        self.asset_signature = asset_signature
        self.polls_before_success = polls_before_success
        self.marker_dir = marker_dir
        self.lock = threading.RLock()
        self.transcript: list[dict[str, Any]] = []
        self.tasks: dict[str, ServerTask] = {}
        self.by_fingerprint: dict[str, str] = {}
        self.counter = 0
        #: Set by the kill harness once the client is dead, so a hung
        #: handler thread can stop hanging.
        self.release = threading.Event()
        #: Every server-side task creation, in order. The vendor's own
        #: count of what it would have charged for.
        self.creations: list[dict[str, Any]] = []

    # -- transcript ---------------------------------------------------

    def record(self, entry: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            row = dict(entry)
            row["n"] = len(self.transcript)
            self.transcript.append(row)
            return row

    def create_task(self, fingerprint: str, slot_id: str) -> ServerTask:
        with self.lock:
            self.counter += 1
            task_id = f"task-{self.counter:04d}"
            now_ms = int(time.time() * 1000)
            task = ServerTask(task_id=task_id, fingerprint=fingerprint,
                              slot_id=slot_id, created_ms=now_ms,
                              expires_ms=now_ms + 3 * 24 * 3600 * 1000)
            self.tasks[task_id] = task
            self.by_fingerprint.setdefault(fingerprint, task_id)
            self.creations.append({"task_id": task_id,
                                   "fingerprint": fingerprint,
                                   "slot_id": slot_id})
            return task

    def mark(self, name: str) -> None:
        """Drop a marker file so an out-of-process parent can act."""
        if self.marker_dir is None:
            return
        self.marker_dir.mkdir(parents=True, exist_ok=True)
        (self.marker_dir / f"{name}.marker").write_text(utc_now(),
                                                        encoding="utf-8")

    # -- counting, which is the whole point ---------------------------

    def submit_posts_by_fingerprint(self) -> dict[str, int]:
        with self.lock:
            counts: dict[str, int] = {}
            for row in self.transcript:
                if row.get("phase") != "submit":
                    continue
                fp = row.get("fingerprint") or "<unparsed>"
                counts[fp] = counts.get(fp, 0) + 1
            return counts

    def creations_by_fingerprint(self) -> dict[str, int]:
        with self.lock:
            counts: dict[str, int] = {}
            for row in self.creations:
                fp = row["fingerprint"]
                counts[fp] = counts.get(fp, 0) + 1
            return counts

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "transcript": [dict(r) for r in self.transcript],
                "requests_total": len(self.transcript),
                "tasks_created_total": len(self.creations),
                "submit_posts_by_fingerprint":
                    self.submit_posts_by_fingerprint(),
                "creations_by_fingerprint": self.creations_by_fingerprint(),
                "fault_plan": self.plan.to_dict(),
            }


_ASSET_BODY = b"CHAOS-GLB-PAYLOAD-" + (b"0123456789abcdef" * 64)


class _ChaosHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "chaos/0.1"

    # silence the default stderr access log
    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D102
        return

    # -- helpers ------------------------------------------------------

    @property
    def state(self) -> ChaosState:
        return self.server.chaos_state           # type: ignore[attr-defined]

    def _auth_fingerprint(self) -> str | None:
        header = self.headers.get("Authorization")
        if not header:
            return None
        # NEVER record the credential. A fingerprint tells an audit that
        # two requests used different keys without telling it either.
        return short(digest({"auth_v1": header}), 12)

    def _safe_path(self) -> dict[str, Any]:
        """The request path WITHOUT its query string.

        FOUND BY THIS LANE'S OWN SWEEP: the first version of this server
        recorded ``self.path`` verbatim, and a signed asset URL carries
        its authorisation in the query. The transcript is a produced
        artifact and is committed as evidence, so it obeys exactly the
        rule ``RedactedUrl`` exists to enforce — shape, never signature.
        """
        head, sep, query = self.path.partition("?")
        return {"path": head,
                "query_present": bool(sep),
                "query_sha256": digest({"query_v1": query}) if sep else None}

    def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_truncated(self, status: int,
                        payload: Mapping[str, Any]) -> None:
        """Declare a length, deliver half of it, hang up.

        A body we did not finish reading is a body we cannot parse, and
        a task id we could not parse is a task id we may still have been
        charged for.
        """
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body[: max(1, len(body) // 2)])
        self.wfile.flush()
        self.close_connection = True
        self._hard_close()

    def _hard_close(self) -> None:
        try:
            self.connection.close()
        except OSError:
            pass

    def _reset(self) -> None:
        """A genuine TCP RST, not a graceful FIN."""
        try:
            self.connection.setsockopt(
                socket.SOL_SOCKET, socket.SO_LINGER,
                struct.pack("ii", 1, 0))
        except OSError:
            pass
        self.close_connection = True
        self._hard_close()

    def _slow_loris(self, payload: Mapping[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body) + 4096))
        self.end_headers()
        deadline = time.monotonic() + 6.0
        try:
            for index in range(len(body)):
                if self.state.release.is_set() or time.monotonic() > deadline:
                    break
                self.wfile.write(body[index:index + 1])
                self.wfile.flush()
                time.sleep(0.25)
        except OSError:
            pass
        self.close_connection = True
        self._hard_close()

    def _hang_until_released(self, limit: float = 30.0) -> None:
        self.state.release.wait(timeout=limit)
        self.close_connection = True
        self._hard_close()

    # -- routes -------------------------------------------------------

    def do_POST(self) -> None:                       # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            body = {}
        if not self.path.startswith("/v1/tasks"):
            self._send_json(404, {"error": "no such endpoint"})
            return

        fingerprint = str(body.get("fingerprint") or "")
        slot_id = str(body.get("slot_id") or "")
        fault = self.state.plan.next_fault("submit")
        entry = {
            "phase": "submit",
            "method": "POST",
            **self._safe_path(),
            "fingerprint": fingerprint,
            "slot_id": slot_id,
            "fault": fault,
            "auth_present": bool(self.headers.get("Authorization")),
            "auth_fingerprint": self._auth_fingerprint(),
            "body_sha256": digest({"raw": raw.decode("utf-8", "replace")}),
            "at_utc": utc_now(),
            "task_created": False,
            "task_id": None,
            "status_written": None,
        }
        row = self.state.record(entry)

        if fault in (Fault.UNAUTHORIZED_401, Fault.PAYMENT_REQUIRED_402):
            status = 401 if fault == Fault.UNAUTHORIZED_401 else 402
            row["status_written"] = status
            self._send_json(status, {"error": fault})
            return

        if fault in RATE_LIMIT_MESSAGES:
            row["status_written"] = 429
            self._send_json(429, {"error": "rate_limited",
                                  "message": RATE_LIMIT_MESSAGES[fault]})
            return

        if fault == Fault.SERVICE_UNAVAILABLE_503:
            # No task created: the request never reached the scheduler.
            row["status_written"] = 503
            self._send_json(503, {"error": "service unavailable"})
            return

        # --- from here on the server COMMITS the task before replying,
        # --- which is the situation the whole contract exists for.
        task = self.state.create_task(fingerprint, slot_id)
        row["task_created"] = True
        row["task_id"] = task.task_id

        if fault == Fault.CREATE_THEN_DIE:
            row["status_written"] = None
            row["note"] = ("task committed server-side; connection closed "
                           "before a single byte of the reply")
            self.close_connection = True
            self._hard_close()
            return

        if fault == Fault.CREATE_THEN_HANG:
            row["status_written"] = None
            row["note"] = ("task committed server-side; holding the "
                           "connection open so the client can be killed "
                           "mid-POST")
            self.state.mark("during_post")
            self._hang_until_released()
            return

        if fault == Fault.RESPONSE_AFTER_CLOSE:
            row["status_written"] = None
            row["note"] = ("task committed; connection closed, then the "
                           "receipt was generated and delivery attempted "
                           "into a dead socket")
            sock = self.connection
            self.close_connection = True
            self._hard_close()
            payload = json.dumps({"task_id": task.task_id}).encode("utf-8")

            def _late() -> None:
                time.sleep(0.05)
                try:
                    sock.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: "
                                 + str(len(payload)).encode() + b"\r\n\r\n"
                                 + payload)
                    self.state.record({"phase": "late_write",
                                       "fingerprint": fingerprint,
                                       "task_id": task.task_id,
                                       "delivered": True})
                except OSError as err:
                    self.state.record({"phase": "late_write",
                                       "fingerprint": fingerprint,
                                       "task_id": task.task_id,
                                       "delivered": False,
                                       "errno": getattr(err, "errno", None)})

            threading.Thread(target=_late, daemon=True).start()
            return

        if fault == Fault.SERVER_ERROR_500:
            row["status_written"] = 500
            row["note"] = ("task committed server-side and THEN the reply "
                           "failed: a complete 5xx on a submit is ambiguous "
                           "by construction, not by bad luck")
            self._send_json(500, {"error": "internal"})
            return

        if fault == Fault.RESET_MID_BODY:
            row["status_written"] = 200
            body_bytes = json.dumps({"task_id": task.task_id}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body_bytes)))
            self.end_headers()
            try:
                self.wfile.write(body_bytes[: len(body_bytes) // 2])
                self.wfile.flush()
            except OSError:
                pass
            self._reset()
            return

        if fault == Fault.TRUNCATED_BODY:
            row["status_written"] = 200
            self._send_truncated(200, {"task_id": task.task_id,
                                       "status": "PENDING"})
            return

        if fault == Fault.SLOW_LORIS:
            row["status_written"] = 200
            self._slow_loris({"task_id": task.task_id, "status": "PENDING"})
            return

        if fault == Fault.DUPLICATE_TASK_ID:
            # Hand back an id we already issued for a DIFFERENT slot.
            others = [t for t in self.state.tasks.values()
                      if t.fingerprint != fingerprint]
            reused = others[0].task_id if others else task.task_id
            row["status_written"] = 200
            row["note"] = f"replied with a colliding task id {reused!r}"
            row["reported_task_id"] = reused
            self._send_json(200, {"task_id": reused, "status": "PENDING"})
            return

        row["status_written"] = 200
        row["reported_task_id"] = task.task_id
        self._send_json(200, {"task_id": task.task_id, "status": "PENDING"})

    def do_GET(self) -> None:                        # noqa: N802
        if self.path.startswith("/v1/preflight"):
            self.state.record({"phase": "preflight", **self._safe_path(),
                               "fault": Fault.OK,
                               "auth_fingerprint": self._auth_fingerprint(),
                               "at_utc": utc_now()})
            self._send_json(200, {"authenticated": True,
                                  "credit_balance": None,
                                  "plan_context": "UNKNOWN"})
            return
        if self.path.startswith("/v1/assets/"):
            self._do_download()
            return
        if self.path.startswith("/v1/tasks/"):
            self._do_retrieve()
            return
        if self.path.startswith("/v1/tasks"):
            self._do_list()
            return
        self._send_json(404, {"error": "no such endpoint"})

    def _do_retrieve(self) -> None:
        task_id = self.path.split("/v1/tasks/", 1)[1].split("?", 1)[0]
        fault = self.state.plan.next_fault("retrieve")
        row = self.state.record({"phase": "retrieve", **self._safe_path(),
                                 "task_id": task_id, "fault": fault,
                                 "auth_fingerprint": self._auth_fingerprint(),
                                 "at_utc": utc_now()})
        task = self.state.tasks.get(task_id)
        if task is None:
            row["status_written"] = 404
            self._send_json(404, {"error": "no such task"})
            return
        with self.state.lock:
            task.poll_count += 1
            if task.status in ("PENDING", "IN_PROGRESS"):
                if task.poll_count >= self.state.polls_before_success:
                    task.status = "SUCCEEDED"
                    task.progress = 100
                    task.consumed_credits = None   # UNKNOWN, never 0
                else:
                    task.status = "IN_PROGRESS"
                    task.progress = 50
            payload = {
                "task_id": task.task_id,
                "status": task.status,
                "progress": task.progress,
                "created_ms": task.created_ms,
                "expires_ms": task.expires_ms,
                "consumed_credits": task.consumed_credits,
                "assets": ({"mesh": f"/v1/assets/{task.task_id}/mesh.glb"
                                    f"?sig={self.state.asset_signature}"}
                           if task.status == "SUCCEEDED" else {}),
            }

        if fault in RATE_LIMIT_MESSAGES:
            row["status_written"] = 429
            self._send_json(429, {"error": "rate_limited",
                                  "message": RATE_LIMIT_MESSAGES[fault]})
            return
        if fault == Fault.SERVER_ERROR_500:
            row["status_written"] = 500
            self._send_json(500, {"error": "internal"})
            return
        if fault == Fault.SERVICE_UNAVAILABLE_503:
            row["status_written"] = 503
            self._send_json(503, {"error": "unavailable"})
            return
        if fault == Fault.TRUNCATED_BODY:
            row["status_written"] = 200
            self._send_truncated(200, payload)
            return
        if fault == Fault.RESET_MID_BODY:
            row["status_written"] = 200
            self._reset()
            return
        row["status_written"] = 200
        self._send_json(200, payload)

    def _do_list(self) -> None:
        fault = self.state.plan.next_fault("list")
        row = self.state.record({"phase": "list", **self._safe_path(),
                                 "fault": fault, "at_utc": utc_now()})
        if fault == Fault.LIST_UNAVAILABLE:
            row["status_written"] = 501
            self._send_json(501, {"error": "listing is not supported"})
            return
        if fault == Fault.LIST_EMPTY:
            row["status_written"] = 200
            row["note"] = ("replied 200 with an empty list while tasks "
                           "exist: the lie that licenses a duplicate payment")
            self._send_json(200, {"tasks": []})
            return
        with self.state.lock:
            tasks = [{"task_id": t.task_id, "status": t.status,
                      "created_ms": t.created_ms,
                      "fingerprint": t.fingerprint,
                      "slot_id": t.slot_id}
                     for t in sorted(self.state.tasks.values(),
                                     key=lambda t: -t.created_ms)]
        row["status_written"] = 200
        row["listed"] = len(tasks)
        self._send_json(200, {"tasks": tasks})

    def _do_download(self) -> None:
        fault = self.state.plan.next_fault("download")
        row = self.state.record({"phase": "download", **self._safe_path(),
                                 "fault": fault, "at_utc": utc_now()})
        if fault == Fault.ASSET_GONE:
            row["status_written"] = 410
            self._send_json(410, {"error": "asset expired"})
            return
        if fault == Fault.SERVER_ERROR_500:
            row["status_written"] = 500
            self._send_json(500, {"error": "internal"})
            return
        body = _ASSET_BODY
        if fault == Fault.DOWNLOAD_HANG:
            row["status_written"] = 200
            self.send_response(200)
            self.send_header("Content-Type", "model/gltf-binary")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body[: len(body) // 4])
                self.wfile.flush()
            except OSError:
                pass
            self.state.mark("mid_download")
            self._hang_until_released()
            return
        if fault == Fault.TRUNCATED_BODY:
            row["status_written"] = 200
            self.send_response(200)
            self.send_header("Content-Type", "model/gltf-binary")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[: len(body) // 2])
            self.wfile.flush()
            self.close_connection = True
            self._hard_close()
            return
        if fault == Fault.RESET_MID_BODY:
            row["status_written"] = 200
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body[: len(body) // 3])
                self.wfile.flush()
            except OSError:
                pass
            self._reset()
            return
        row["status_written"] = 200
        row["bytes"] = len(body)
        self.send_response(200)
        self.send_header("Content-Type", "model/gltf-binary")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    """Handler-thread failures go into the transcript, not onto stderr.

    A server whose whole job is to reset connections mid-body prints a
    ``ConnectionResetError`` traceback for every one of them under the
    default ``handle_error``. That is not a diagnostic, it is noise that
    trains a reader to ignore tracebacks — so the exception is RECORDED
    (it is evidence about the injected fault) and not printed.
    """

    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        exc_type, exc, _ = sys.exc_info()
        state = getattr(self, "chaos_state", None)
        if state is None:                             # pragma: no cover
            return
        state.record({"phase": "handler_error",
                      "exception": exc_type.__name__ if exc_type else "?",
                      "detail": str(exc)[:200],
                      "at_utc": utc_now()})


class ChaosServer:
    """A loopback HTTP server that fails on purpose, reproducibly."""

    def __init__(self, plan: FaultPlan | None = None, *,
                 asset_signature: str = "sig-not-a-real-credential",
                 polls_before_success: int = 1,
                 marker_dir: Path | None = None) -> None:
        self.state = ChaosState(plan or FaultPlan(),
                                asset_signature=asset_signature,
                                polls_before_success=polls_before_success,
                                marker_dir=marker_dir)
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    # -- lifecycle ----------------------------------------------------

    def start(self) -> "ChaosServer":
        httpd = _QuietThreadingHTTPServer(("127.0.0.1", 0), _ChaosHandler)
        httpd.chaos_state = self.state           # type: ignore[attr-defined]
        self._httpd = httpd
        self._thread = threading.Thread(target=httpd.serve_forever,
                                        kwargs={"poll_interval": 0.05},
                                        daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self.state.release.set()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def __enter__(self) -> "ChaosServer":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    @property
    def port(self) -> int:
        if self._httpd is None:
            raise RuntimeError("server is not running")
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    # -- evidence -----------------------------------------------------

    def transcript(self) -> list[dict[str, Any]]:
        return self.state.snapshot()["transcript"]

    def snapshot(self) -> dict[str, Any]:
        return self.state.snapshot()


# =====================================================================
# 2. The driver — the only thing here that opens a socket
# =====================================================================


class ReconciliationUnavailable(RuntimeError):
    """The vendor cannot list its recent tasks.

    Raised, never returned as ``()``. An empty tuple is
    indistinguishable from "you have no tasks" and would license a
    duplicate payment.
    """


class RemoteCallFailed(Exception):
    """One transport outcome, already classified, carrying no secret.

    The cause's traceback is deliberately SEVERED before chaining. The
    exception objects themselves never hold the key, but a renderer
    invoked with ``capture_locals=True`` walks frame locals, and the
    frames inside ``http.client`` hold the ``Authorization`` header
    while the request is being written. Dropping those frames is what
    makes ``traceback_leak_probe`` come back clean under the most
    hostile rendering available.
    """

    def __init__(self, phase: RequestPhase, *, status: int | None,
                 response_complete: bool, detail: str,
                 rate_limited: bool = False) -> None:
        self.phase = phase
        self.status = status
        self.response_complete = response_complete
        self.detail = detail
        self.rate_limited = rate_limited
        super().__init__(f"{phase.value}: {detail} "
                         f"(status={status}, complete={response_complete})")

    @property
    def disposition(self) -> Disposition:
        return classify_http(self.status, self.phase,
                             response_complete=self.response_complete,
                             rate_limited=self.rate_limited)


def _auth_header(key: Secret) -> dict[str, str]:
    """THE ONE LEGAL ``.reveal()`` CALL SITE in this module.

    Returns a fresh dict so that the revealed value lives only in this
    frame — which has returned by the time any request can fail — and in
    an anonymous temporary at the call site. It is never bound to a
    named local in a frame that can appear on a traceback.
    """
    return {"Authorization": f"Bearer {key.reveal()}",
            "Content-Type": "application/json"}


@dataclass
class ChaosDriver:
    """A :class:`RemoteDriver` over loopback HTTP.

    Every method calls :func:`netguard.assert_egress_allowed` before it
    opens a socket, with an allow-list of loopback and nothing else. The
    guard would refuse a live host here even if a future edit passed
    one in, and the refusal is part of the recorded evidence.
    """

    base_url: str
    api_key: Secret
    provider_name: str = "chaos"
    timeout: float = 1.0

    # -- plumbing -----------------------------------------------------

    def _host_port(self) -> tuple[str, int]:
        rest = self.base_url.split("://", 1)[-1]
        host, _, port = rest.partition(":")
        return host, int(port or 80)

    def _connect(self) -> http.client.HTTPConnection:
        host, port = self._host_port()
        netguard.assert_egress_allowed(host,
                                       allowed_hosts=LOOPBACK_ALLOW_LIST)
        return http.client.HTTPConnection(host, port, timeout=self.timeout)

    def _call(self, phase: RequestPhase, method: str, path: str,
              body: bytes | None = None) -> tuple[int, Any]:
        conn = self._connect()
        try:
            try:
                # The header dict is an anonymous temporary: see
                # _auth_header's docstring.
                conn.request(method, path, body, _auth_header(self.api_key))
                response = conn.getresponse()
                status = response.status
                raw = response.read()
            except Exception as err:                    # noqa: BLE001
                clean = _sever(err)
                raise RemoteCallFailed(
                    phase, status=None, response_complete=False,
                    detail=f"{type(err).__name__}: {clean}") from None
            try:
                parsed = json.loads(raw.decode("utf-8")) if raw else {}
            except (UnicodeDecodeError, json.JSONDecodeError) as err:
                raise RemoteCallFailed(
                    phase, status=status, response_complete=False,
                    detail=f"unparseable body ({type(err).__name__})",
                ) from None
            return status, parsed
        finally:
            try:
                conn.close()
            except OSError:
                pass

    # -- RemoteDriver -------------------------------------------------

    def preflight(self) -> PreflightReport:
        status, body = self._call(RequestPhase.PREFLIGHT, "GET",
                                  "/v1/preflight")
        return PreflightReport(
            provider=self.provider_name,
            reachable=True,
            authenticated=bool(body.get("authenticated")) and status == 200,
            credit_balance=body.get("credit_balance"),
            plan_context=str(body.get("plan_context") or "UNKNOWN"),
            api_key_fingerprint=self.api_key.fingerprint(),
            docs_version="CHAOS-MOCK",
            notes=("loopback mock; no live provider was contacted",))

    def submit(self, plan: SubmissionPlan) -> SubmissionReceipt:
        """THE PAID CALL. Called at most once per slot, ever."""
        payload = json.dumps({
            "fingerprint": plan.slot.fingerprint(),
            "slot_id": plan.slot.slot_id,
            "endpoint_key": plan.endpoint_key,
            "payload": dict(plan.payload),
            "idempotency_key": plan.idempotency_key
                               or plan.slot.fingerprint(),
        }).encode("utf-8")
        status, body = self._call(RequestPhase.SUBMIT, "POST", "/v1/tasks",
                                  payload)
        if status == 429:
            raise RemoteCallFailed(RequestPhase.SUBMIT, status=429,
                                   response_complete=True,
                                   detail=str(body.get("message") or
                                              "rate limited"),
                                   rate_limited=True)
        if status < 200 or status >= 300:
            raise RemoteCallFailed(RequestPhase.SUBMIT, status=status,
                                   response_complete=True,
                                   detail=str(body.get("error") or status))
        task_id = str(body.get("task_id") or "")
        receipt = SubmissionReceipt(remote_task_id=task_id,
                                    submitted_utc=utc_now(),
                                    http_status=status,
                                    endpoint_key=plan.endpoint_key)
        errors = receipt.check()
        if errors:
            raise RemoteCallFailed(RequestPhase.SUBMIT, status=status,
                                   response_complete=False,
                                   detail="; ".join(errors))
        return receipt

    def retrieve(self, remote_task_id: str) -> RemoteTaskSnapshot:
        status, body = self._call(RequestPhase.RETRIEVE, "GET",
                                  f"/v1/tasks/{remote_task_id}")
        if status != 200:
            raise RemoteCallFailed(RequestPhase.RETRIEVE, status=status,
                                   response_complete=True,
                                   detail=str(body.get("error") or status),
                                   rate_limited=status == 429)
        return _snapshot_from(body)

    def stream(self, remote_task_id: str, on_update: Any, *,
               silence_timeout: float) -> RemoteTaskSnapshot | None:
        """No SSE in the mock. A stream that cannot run returns ``None``
        so the caller polls — a stream failure is never a task failure."""
        return None

    def list_recent(self, *, limit: int) -> tuple[RemoteTaskSnapshot, ...]:
        status, body = self._call(RequestPhase.LIST, "GET",
                                  f"/v1/tasks?limit={int(limit)}")
        if status != 200:
            raise ReconciliationUnavailable(
                f"the provider cannot list recent tasks (status {status}); "
                f"reconciliation is impossible and the slot must stay in "
                f"{RemoteState.SUBMISSION_OUTCOME_UNKNOWN.value}")
        rows = body.get("tasks")
        if not isinstance(rows, list):
            raise ReconciliationUnavailable(
                "the provider's task list was not a list")
        return tuple(_snapshot_from(row) for row in rows)

    def download_plan(self, snapshot: RemoteTaskSnapshot
                      ) -> tuple[DownloadItem, ...]:
        mesh = (snapshot.assets or {}).get("mesh")
        if not mesh:
            return ()
        return (DownloadItem(name="mesh.glb", kind="mesh",
                             url=RedactedUrl(f"{self.base_url}{mesh}")),)

    # -- download, which is free and therefore freely retried ---------

    def fetch(self, item: DownloadItem, destination: Path) -> int:
        """Fetch one artifact to ``destination`` via a ``.part`` file.

        The partial file is intentionally left behind on failure: it is
        both the resume story and one of the places the secret sweep has
        to look, because a half-written temp file is exactly where a
        careless implementation parks a signed URL.
        """
        host, port = self._host_port()
        netguard.assert_egress_allowed(host,
                                       allowed_hosts=LOOPBACK_ALLOW_LIST)
        path = item.url.reveal().split(f"{self.base_url}", 1)[-1]
        destination.parent.mkdir(parents=True, exist_ok=True)
        part = destination.with_suffix(destination.suffix + ".part")
        conn = http.client.HTTPConnection(host, port, timeout=self.timeout)
        try:
            try:
                conn.request("GET", path, None, _auth_header(self.api_key))
                response = conn.getresponse()
                if response.status != 200:
                    raise RemoteCallFailed(
                        RequestPhase.DOWNLOAD, status=response.status,
                        response_complete=True,
                        detail=f"asset fetch returned {response.status}")
                expected = int(response.getheader("Content-Length") or 0)
                written = 0
                with open(part, "wb") as handle:
                    while True:
                        chunk = response.read(4096)
                        if not chunk:
                            break
                        handle.write(chunk)
                        written += len(chunk)
                if expected and written != expected:
                    raise RemoteCallFailed(
                        RequestPhase.DOWNLOAD, status=response.status,
                        response_complete=False,
                        detail=f"short read: {written} of {expected} bytes")
            except RemoteCallFailed:
                raise
            except Exception as err:                    # noqa: BLE001
                clean = _sever(err)
                raise RemoteCallFailed(
                    RequestPhase.DOWNLOAD, status=None,
                    response_complete=False,
                    detail=f"{type(err).__name__}: {clean}") from None
        finally:
            try:
                conn.close()
            except OSError:
                pass
        os.replace(part, destination)
        return written


def _sever(err: BaseException) -> str:
    """Take an exception's message and drop its traceback.

    The message is safe (socket errors say "connection reset", not what
    was in the header). The traceback is not, under a renderer that
    captures frame locals.
    """
    try:
        err.with_traceback(None)
    except Exception:                                   # noqa: BLE001
        pass
    return str(err)


_RAW_TO_STATE = {
    "PENDING": RemoteState.PENDING,
    "IN_PROGRESS": RemoteState.IN_PROGRESS,
    "SUCCEEDED": RemoteState.SUCCEEDED_REMOTE,
    "FAILED": RemoteState.FAILED_REMOTE,
    "CANCELLED": RemoteState.CANCELLED_REMOTE,
}


def _snapshot_from(body: Mapping[str, Any]) -> RemoteTaskSnapshot:
    raw = str(body.get("status") or "PENDING")
    assets = dict(body.get("assets") or {})
    if body.get("fingerprint"):
        # OBSERVATION FOR THE LEAD: the frozen RemoteTaskSnapshot has no
        # field for the vendor's echo of our request fingerprint /
        # idempotency key -- which is the one field reconciliation
        # actually matches on. The only place to put it is the opaque
        # `assets` mapping. That works, but it means every provider
        # driver has to invent the same convention independently.
        assets["fingerprint"] = body["fingerprint"]
    return RemoteTaskSnapshot(
        remote_task_id=str(body.get("task_id") or ""),
        state=_RAW_TO_STATE.get(raw, RemoteState.PENDING),
        progress=body.get("progress"),
        created_ms=body.get("created_ms"),
        expires_ms=body.get("expires_ms"),
        # UNKNOWN stays UNKNOWN. `or 0` here would be the whole lie.
        consumed_credits=body.get("consumed_credits"),
        assets=assets,
        raw_status=raw)


# =====================================================================
# 3. The reference subject — a durable ledger built from the frozen seam
# =====================================================================


class LedgerLike(Protocol):
    """What the harnesses drive. The Lead swaps the real ledger in here."""

    def load(self, slot_id: str) -> dict[str, Any] | None: ...
    def prepare(self, slot: CandidateSlot) -> dict[str, Any]: ...
    def authorize(self, slot_id: str,
                  authorization: SpendAuthorization) -> dict[str, Any]: ...
    def begin_submit(self, slot: CandidateSlot,
                     plan: SubmissionPlan) -> dict[str, Any]: ...
    def transition(self, slot_id: str, new_state: RemoteState, *,
                   reason: str = "", reconciled: bool = False,
                   **fields: Any) -> dict[str, Any]: ...


@dataclass(frozen=True)
class CampaignConfig:
    """The campaign-level facts ``submit_refusals`` needs."""

    campaign_id: str
    batch_limit: int = 8
    expected_confirm_token: str | None = None
    campaign_credit_ceiling: int | None = None
    projected_credits: int | None = None
    api_key_present: bool = True
    docs_version: str = "CHAOS-MOCK"


class LedgerCorruption(RuntimeError):
    """A record on disk contradicts itself or the schema."""


class SlotBusy(RuntimeError):
    """Another process holds this slot's submit lock.

    FOUND BY THIS LANE, and the most serious thing it found. Everything
    that protects the invariant inside one process —
    ``submit_refusals``, the transition table, the schema's
    ``maximum: 1`` — is a READ-THEN-WRITE on a record, and none of them
    is atomic across processes. Two processes released together on one
    ``AUTHORIZED`` slot both read ``submit_attempts == 0``, both passed
    every refusal, both wrote ``SUBMITTING`` and both POSTed. Measured:
    two paid submissions in three of five rounds.

    So a lock is not an implementation detail of a ledger. It is the
    only thing standing between the wave's central guarantee and a
    second terminal window.
    """


class TaskIdCollision(RuntimeError):
    """The vendor handed back a task id another slot already holds.

    FOUND BY THIS LANE. Neither the frozen contract nor the record
    schema forbids two slots carrying the same ``remote_task_id``. The
    submit-count invariant survives it — one POST each — but the
    *binding* does not: the second slot would poll, download and vault
    the first slot's mesh and record it as its own. Two paid
    generations, one artifact, and provenance that says otherwise.

    Detected here by the ledger, because the ledger is the only place
    that can see all the slots at once.
    """


class ReferenceLedger:
    """A durable, atomic, schema-validated ledger.

    Deliberately minimal and deliberately strict:

      * every write is ``temp + os.replace``, so a record on disk is
        never half a record — which is what makes "the record is valid
        immediately after a SIGKILL" a property rather than a hope;
      * every write is schema-validated BEFORE it lands. An invalid
        record is refused, not written and flagged;
      * ``revision`` is monotonic and a load that sees it go backwards
        refuses;
      * :meth:`begin_submit` runs :func:`submit_refusals` and writes
        ``SUBMITTING`` with ``submit_attempts=1`` and flushes it to disk
        BEFORE returning. The caller opens the socket afterwards. There
        is no ordering in which a POST happens without a durable record
        saying it might have.
    """

    def __init__(self, root: Path, config: CampaignConfig, *,
                 commit: str | None = None, lock_enabled: bool = True
                 ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.commit = commit or factory_commit()
        self.lock_enabled = lock_enabled
        self._seen_revision: dict[str, int] = {}

    # -- mutual exclusion across PROCESSES ----------------------------

    def lock_path(self, slot_id: str) -> Path:
        return self.root / f"{slot_id}.submit.lock"

    @staticmethod
    def _pid_is_running(pid: Any) -> bool:
        """Is *pid* still executing? Unknown answers mean YES.

        The failure direction is deliberate: a lock whose holder might
        be alive is a lock that must not be broken, so every uncertain
        case — a missing pid, an unreadable lock file, an access-denied
        query — reports True and the caller fails closed.

        CAVEAT, stated rather than buried: this is a pid check, and pids
        are reused. A reused pid makes this return True for a dead
        holder, which is the SAFE direction (refuse). The unsafe
        direction needs OpenProcess to fail for a process that is
        genuinely alive, which for a child of this same user does not
        happen.
        """
        if pid is None:
            return True
        try:
            pid = int(pid)
        except (TypeError, ValueError):
            return True
        if os.name == "nt":
            import ctypes

            synchronize = 0x00100000
            kernel32 = ctypes.windll.kernel32        # type: ignore[attr-defined]
            handle = kernel32.OpenProcess(synchronize, False, pid)
            if not handle:
                return False                          # gone
            try:
                # WAIT_OBJECT_0 (0) means the process object is
                # signalled, i.e. it has exited.
                return kernel32.WaitForSingleObject(handle, 0) != 0
            finally:
                kernel32.CloseHandle(handle)
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:                       # pragma: no cover
            return True
        return True

    @staticmethod
    def _lock_holder(path: Path) -> dict[str, Any]:
        """Who claims to hold this lock. Unreadable means unknown, and
        unknown means the caller must fail closed."""
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    @contextlib.contextmanager
    def submit_lock(self, slot_id: str):
        """Hold the slot across read -> refuse -> write -> POST.

        ``O_CREAT | O_EXCL`` is the primitive: on Windows and on POSIX
        alike, exactly one caller wins a create that must not already
        exist. Everything else in this ledger is a read-then-write and
        therefore useless against a second process.

        STALE LOCKS. A process killed mid-submit leaves the file behind,
        and reclaiming it is the dangerous part: breaking a lock whose
        holder is alive and about to POST re-enables the very bug. Two
        independent rules, either of which is sufficient, and NEITHER of
        which is a timeout — a lock that expires on a clock is a lock
        that expires while its holder is waiting on a slow API:

        1. **The record has moved past the submit window.** If it says
           ``SUBMITTING`` or later, a second submission is illegal
           whoever holds the file, so breaking it is safe by
           construction. This covers every crash after the flush, which
           is every crash during or after the POST.

        2. **The recorded pid is not running.** This covers the earlier
           crashes, where the record is still ``PREPARED`` or
           ``AUTHORIZED`` and rule 1 says nothing.

        If neither holds, we refuse: an ``AUTHORIZED`` record guarded by
        a live process is exactly the case where the other process may
        be one instruction away from spending money.

        RESIDUAL RISK, stated: rule 2 is wrong only if the liveness
        query says "gone" about a live holder, AND that holder is in the
        window between acquiring the lock and flushing ``SUBMITTING`` —
        a single file write. It is not zero. It is bounded, it is named,
        and it is smaller than the alternative, which is a stale lock
        that no resume can ever clear.
        """
        if not self.lock_enabled:
            yield None
            return
        path = self.lock_path(slot_id)
        try:
            handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            record = self.load(slot_id) or {}
            state = record.get("state")
            past_submit_window = state not in (
                None, RemoteState.PREPARED.value,
                RemoteState.AUTHORIZED.value)
            holder = self._lock_holder(path)
            if not past_submit_window and self._pid_is_running(
                    holder.get("pid")):
                raise SlotBusy(
                    f"slot {slot_id!r} is held by live process "
                    f"{holder.get('pid')} and is "
                    f"{state or 'not yet written'}, so that process may "
                    f"still be on its way to the paid POST. Refusing "
                    f"rather than racing it; if you are certain no other "
                    f"process is running, delete {path}") from None
            try:
                os.unlink(path)
            except OSError:                            # pragma: no cover
                pass
            try:
                handle = os.open(path,
                                 os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:                    # pragma: no cover
                raise SlotBusy(
                    f"slot {slot_id!r}: another process reclaimed the "
                    f"lock first") from None
        try:
            os.write(handle, json.dumps({"pid": os.getpid(),
                                         "at_utc": utc_now()}
                                        ).encode("utf-8"))
        finally:
            os.close(handle)
        try:
            yield path
        finally:
            try:
                os.unlink(path)
            except OSError:                            # pragma: no cover
                pass

    # -- storage ------------------------------------------------------

    def path_for(self, slot_id: str) -> Path:
        return self.root / f"{slot_id}.json"

    def slot_ids(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.json")
                      if not p.name.endswith(".submit.lock"))

    def load(self, slot_id: str) -> dict[str, Any] | None:
        path = self.path_for(slot_id)
        if not path.is_file():
            return None
        record = json.loads(path.read_text(encoding="utf-8"))
        previous = self._seen_revision.get(slot_id)
        if previous is not None and record.get("revision", -1) < previous:
            raise LedgerCorruption(
                f"slot {slot_id!r} revision went backwards: held "
                f"{previous}, disk says {record.get('revision')}. A "
                f"rolled-back write is a duplicate payment waiting to "
                f"happen")
        self._seen_revision[slot_id] = int(record.get("revision", 0))
        return record

    def load_all(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for slot_id in self.slot_ids():
            record = self.load(slot_id)
            if record is not None:
                out[slot_id] = record
        return out

    def _write(self, record: Mapping[str, Any]) -> dict[str, Any]:
        payload = dict(record)
        violations = schema_violations(payload)
        if violations:
            raise LedgerCorruption(
                f"refusing to write an invalid record for slot "
                f"{payload.get('slot_id')!r}: " + "; ".join(violations))
        path = self.path_for(str(payload["slot_id"]))
        handle = tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=str(self.root), delete=False,
            prefix=f".{payload['slot_id']}.", suffix=".tmp")
        try:
            handle.write(json.dumps(payload, indent=2, sort_keys=True))
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            handle.close()
        os.replace(handle.name, path)
        self._seen_revision[str(payload["slot_id"])] = int(payload["revision"])
        return payload

    def _bump(self, record: Mapping[str, Any], **fields: Any
              ) -> dict[str, Any]:
        out = dict(record)
        out.update(fields)
        out["revision"] = int(record.get("revision", 0)) + 1
        out["updated_utc"] = utc_now()
        return out

    # -- lifecycle ----------------------------------------------------

    def prepare(self, slot: CandidateSlot) -> dict[str, Any]:
        existing = self.load(slot.slot_id)
        if existing is not None:
            return existing
        now = utc_now()
        record = {
            "record_version": LEDGER_RECORD_VERSION,
            "contract_version": REMOTE_CONTRACT_VERSION,
            "revision": 0,
            "campaign_id": slot.campaign_id,
            "slot_id": slot.slot_id,
            "provider": slot.provider,
            "state": RemoteState.PREPARED.value,
            "state_history": [{"state": RemoteState.PREPARED.value,
                               "at_utc": now,
                               "reason": "slot prepared before any network "
                                         "call"}],
            "request_fingerprint": slot.fingerprint(),
            "idempotency_key": slot.fingerprint(),
            "submit_attempts": 0,
            "policy_id": slot.policy_id,
            "policy_version": slot.policy_version,
            "policy_digest": slot.policy_digest,
            "reference_pack_digest": slot.reference_pack_digest,
            "ordered_view_ids": [f"view-{i}" for i in
                                 range(len(slot.ordered_view_digests))],
            "ordered_view_digests": list(slot.ordered_view_digests),
            "subject": slot.subject,
            "mode": slot.mode,
            "seed": int(slot.seed),
            "remote_task_id": None,
            "submitted_utc": None,
            "consumed_credits": None,
            "projected_credits": self.config.projected_credits,
            "last_disposition": None,
            "last_error": None,
            "poll_attempts": 0,
            "download_attempts": 0,
            "downloads": [],
            "vault_dir": None,
            "spend_authorization": None,
            "api_key_fingerprint": None,
            "created_utc": now,
            "updated_utc": now,
            "factory_commit": self.commit,
            "docs_version": self.config.docs_version,
        }
        return self._write(record)

    def authorize(self, slot_id: str,
                  authorization: SpendAuthorization) -> dict[str, Any]:
        record = self._require(slot_id)
        state = RemoteState(record["state"])
        check_transition(state, RemoteState.AUTHORIZED)
        return self._write(self._bump(
            record,
            state=RemoteState.AUTHORIZED.value,
            state_history=list(record["state_history"]) + [
                {"state": RemoteState.AUTHORIZED.value, "at_utc": utc_now(),
                 "reason": f"granted by {authorization.granted_by}"}],
            spend_authorization=authorization.to_dict()))

    def slots_already_submitted(self) -> int:
        return sum(1 for r in self.load_all().values()
                   if int(r.get("submit_attempts", 0)) >= 1)

    def begin_submit(self, slot: CandidateSlot,
                     plan: SubmissionPlan) -> dict[str, Any]:
        """Refuse, or durably commit to exactly one POST. Never both."""
        record = self._require(slot.slot_id)
        auth_dict = record.get("spend_authorization")
        authorization = (
            SpendAuthorization(
                campaign_id=auth_dict["campaign_id"],
                granted_by=auth_dict["granted_by"],
                granted_utc=auth_dict["granted_utc"],
                max_tasks=auth_dict["max_tasks"],
                max_credits=auth_dict.get("max_credits"),
                confirm_token_supplied=(
                    self.config.expected_confirm_token
                    if auth_dict.get("confirm_token_supplied") else None),
                note=auth_dict.get("note", ""))
            if auth_dict else None)

        refusals = submit_refusals(
            state=RemoteState(record["state"]),
            slot=slot,
            fingerprint_on_record=record.get("request_fingerprint"),
            remote_task_id=record.get("remote_task_id"),
            submit_attempts=int(record.get("submit_attempts", 0)),
            authorization=authorization,
            expected_confirm_token=self.config.expected_confirm_token,
            api_key_present=self.config.api_key_present,
            slots_already_submitted=self.slots_already_submitted(),
            batch_limit=self.config.batch_limit,
            projected_credits=self.config.projected_credits,
            campaign_credit_ceiling=self.config.campaign_credit_ceiling)
        if refusals:
            raise SpendRefused(refusals)

        check_transition(RemoteState(record["state"]), RemoteState.SUBMITTING)
        return self._write(self._bump(
            record,
            state=RemoteState.SUBMITTING.value,
            submit_attempts=1,
            payload_digest=plan.payload_digest(),
            endpoint_key=plan.endpoint_key,
            idempotency_key=plan.idempotency_key or slot.fingerprint(),
            state_history=list(record["state_history"]) + [
                {"state": RemoteState.SUBMITTING.value, "at_utc": utc_now(),
                 "reason": "durably committed to ONE paid POST before the "
                           "socket was opened"}]))

    def assert_task_id_unbound(self, slot_id: str, task_id: str) -> None:
        """No two slots may carry the same vendor task id.

        See :class:`TaskIdCollision`. This check is not in the frozen
        contract and not in the record schema; it is here because the
        ledger is the only component that can see every slot at once.
        """
        if not task_id:
            return
        for other_id, record in self.load_all().items():
            if other_id == slot_id:
                continue
            if record.get("remote_task_id") == task_id:
                raise TaskIdCollision(
                    f"the vendor returned task id {task_id!r} for slot "
                    f"{slot_id!r}, but slot {other_id!r} already holds it. "
                    f"Binding both would make one slot vault the other's "
                    f"mesh")

    def transition(self, slot_id: str, new_state: RemoteState, *,
                   reason: str = "", reconciled: bool = False,
                   **fields: Any) -> dict[str, Any]:
        record = self._require(slot_id)
        if fields.get("remote_task_id"):
            self.assert_task_id_unbound(slot_id,
                                        str(fields["remote_task_id"]))
        check_transition(RemoteState(record["state"]), new_state,
                         reconciled=reconciled)
        entry: dict[str, Any] = {"state": new_state.value,
                                 "at_utc": utc_now()}
        if reason:
            entry["reason"] = reason
        if reconciled:
            entry["reconciled"] = True
        return self._write(self._bump(
            record, state=new_state.value,
            state_history=list(record["state_history"]) + [entry],
            **fields))

    def update(self, slot_id: str, **fields: Any) -> dict[str, Any]:
        """Change fields without changing state."""
        return self._write(self._bump(self._require(slot_id), **fields))

    def _require(self, slot_id: str) -> dict[str, Any]:
        record = self.load(slot_id)
        if record is None:
            raise LedgerCorruption(f"no ledger record for slot {slot_id!r}")
        return record


# =====================================================================
# 4. The campaign runner — resumable purely from what is on disk
# =====================================================================


DEFAULT_CANARY_KEY = "sk-CANARY-6f1a2b3c4d5e6f708192a3b4c5d6e7f8"
DEFAULT_CANARY_SIG = "SIGCANARY-9a8b7c6d5e4f3021"

#: The seven checkpoints the kill harness destroys the process at.
CHECKPOINTS = (
    "after_prepared",
    "after_authorized",
    "during_post",
    "after_task_id",
    "after_succeeded_remote",
    "mid_download",
    "after_vaulted",
)

#: Checkpoints the SERVER produces (the client cannot mark a moment it
#: is blocked inside).
SERVER_CHECKPOINTS = frozenset({"during_post", "mid_download"})


def make_slot(campaign_id: str, slot_id: str, *, provider: str = "chaos",
              views: int = 2, seed: int = 7,
              subject: str = "beeruz", mode: str = "shape-only",
              policy_id: str = "chaos-policy") -> CandidateSlot:
    """A valid slot with deterministic, obviously-synthetic digests."""
    return CandidateSlot(
        campaign_id=campaign_id,
        slot_id=slot_id,
        provider=provider,
        policy_id=policy_id,
        policy_version="0.1.0",
        policy_digest=digest({"policy": policy_id}),
        reference_pack_digest=digest({"pack": campaign_id}),
        ordered_view_digests=tuple(digest({"view": i, "slot": slot_id})
                                   for i in range(views)),
        subject=subject,
        mode=mode,
        seed=seed)


def make_authorization(campaign_id: str, *, max_tasks: int = 8,
                       token: str | None = None) -> SpendAuthorization:
    return SpendAuthorization(
        campaign_id=campaign_id,
        granted_by="chaos-harness",
        granted_utc=utc_now(),
        max_tasks=max_tasks,
        max_credits=None,
        confirm_token_supplied=token,
        note="synthetic authorisation; no real spend is possible on loopback")


@dataclass
class RunOutcome:
    slot_id: str
    final_state: str
    halted: bool
    reason: str = ""
    errors: list[str] = field(default_factory=list)


class Checkpointer:
    """Marks a moment and then refuses to move, so a parent can kill it.

    The child does NOT exit at a checkpoint and does NOT raise. It marks
    and blocks. Anything that unwinds the stack — an exception, a clean
    exit — would run ``finally:`` blocks and buffered writes, and a
    ``finally:`` block that runs is not a crash test.
    """

    def __init__(self, marker_dir: Path | None, kill_at: str | None) -> None:
        self.marker_dir = marker_dir
        self.kill_at = kill_at

    def reach(self, name: str) -> None:
        if self.marker_dir is not None:
            self.marker_dir.mkdir(parents=True, exist_ok=True)
            (self.marker_dir / f"reached-{name}.marker").write_text(
                utc_now(), encoding="utf-8")
        if self.kill_at == name:
            (self.marker_dir / f"{name}.marker").write_text(
                utc_now(), encoding="utf-8")
            while True:                        # pragma: no cover - killed
                time.sleep(0.05)


def run_slot(slot: CandidateSlot, ledger: ReferenceLedger,
             driver: ChaosDriver, *, vault_root: Path,
             authorization: SpendAuthorization,
             checkpointer: Checkpointer | None = None,
             reconcile: bool = False,
             max_polls: int = 8) -> RunOutcome:
    """Drive one slot as far as it can legally go, from whatever the
    disk says. Every entry point is the same function: there is no
    separate "resume" path that could disagree with the forward path.
    """
    cp = checkpointer or Checkpointer(None, None)
    errors: list[str] = []

    # ---- ONE LOCK SPAN, FROM READING THE SLOT TO RECORDING THE POST -
    #
    # An earlier version of this function held the lock only around the
    # POST, and it was measurably not enough: two processes both read
    # PREPARED, both called authorize, and one of them crashed on
    # AUTHORIZED -> AUTHORIZED having already perturbed the record. A
    # later version took the lock twice, which left a gap between the
    # two acquisitions that is exactly as wide as the bug.
    #
    # The window that must be exclusive is not "the POST". It is
    # everything from reading the slot's state to recording the POST's
    # outcome. Every guard the frozen seam offers inside that window --
    # submit_refusals, the transition table, the schema's cap of 1 -- is
    # a read-then-write on one record and none of them is atomic across
    # processes.
    try:
        with ledger.submit_lock(slot.slot_id):
            record = ledger.prepare(slot)
            cp.reach("after_prepared")
            if RemoteState(record["state"]) is RemoteState.PREPARED:
                record = ledger.authorize(slot.slot_id, authorization)
            cp.reach("after_authorized")
            state = RemoteState(record["state"])

            # -- CRASH RECOVERY, the single most important branch here.
            # A record found in SUBMITTING means a paid POST was sent by
            # a process that is no longer running and nobody saw its
            # reply. That IS SUBMISSION_OUTCOME_UNKNOWN.
            #
            # What must NOT happen is the tempting reading -- "SUBMITTING
            # never completed, so it never happened, so submit it" --
            # which is the duplicate payment this wave exists to
            # prevent. There is no edge from SUBMITTING back to
            # AUTHORIZED and this code does not want one.
            if state is RemoteState.SUBMITTING:
                record = ledger.transition(
                    slot.slot_id, RemoteState.SUBMISSION_OUTCOME_UNKNOWN,
                    reason="found in SUBMITTING at start-up: a previous "
                           "process sent the paid POST and died before "
                           "recording an outcome",
                    last_disposition=(
                        Disposition.SUBMISSION_OUTCOME_UNKNOWN.value),
                    last_error="process died with a paid POST in flight")
                state = RemoteState.SUBMISSION_OUTCOME_UNKNOWN

            # -- the paid step -------------------------------------
            if state is RemoteState.AUTHORIZED:
                plan = SubmissionPlan(
                    slot=slot, endpoint_key="tasks.create",
                    payload={"mode": slot.mode, "seed": slot.seed},
                    images=(b"\x89PNG-not-a-real-image",),
                    idempotency_key=slot.fingerprint())
                record = ledger.begin_submit(slot, plan)
                try:
                    receipt = driver.submit(plan)
                except RemoteCallFailed as failure:
                    record = _apply_submit_failure(ledger, slot.slot_id,
                                                   failure)
                else:
                    try:
                        record = ledger.transition(
                            slot.slot_id, RemoteState.SUBMITTED,
                            reason="vendor returned a task id",
                            remote_task_id=receipt.remote_task_id,
                            submitted_utc=receipt.submitted_utc,
                            last_disposition=(
                                Disposition.RETRYABLE_SAME_TASK.value),
                            api_key_fingerprint=(
                                driver.api_key.fingerprint()))
                    except TaskIdCollision as collision:
                        # We paid, and the id we were handed is not
                        # usable to identify what we paid for. That is
                        # exactly the definition of the fail-closed
                        # state, so go there rather than binding an id
                        # that belongs to somebody else.
                        errors.append(str(collision))
                        record = ledger.transition(
                            slot.slot_id,
                            RemoteState.SUBMISSION_OUTCOME_UNKNOWN,
                            reason=f"task-id collision: {collision}",
                            last_disposition=(
                                Disposition.SUBMISSION_OUTCOME_UNKNOWN
                                .value),
                            last_error=str(collision))
                state = RemoteState(record["state"])
                cp.reach("after_task_id")
    except SlotBusy as busy:
        current = ledger.load(slot.slot_id) or {}
        return RunOutcome(slot.slot_id,
                          current.get("state", RemoteState.PREPARED.value),
                          True, "slot is held by another process",
                          errors + [str(busy)])
    except SpendRefused as refusal:
        current = ledger.load(slot.slot_id) or record
        return RunOutcome(slot.slot_id, current["state"], True,
                          "spend refused", list(refusal.reasons))

    # ---- reconciliation, the ONLY exit from the fail-closed state ---
    if state is RemoteState.SUBMISSION_OUTCOME_UNKNOWN:
        if not reconcile:
            return RunOutcome(slot.slot_id, record["state"], True,
                              "SUBMISSION_OUTCOME_UNKNOWN has no automatic "
                              "exit; reconciliation is explicit", errors)
        record, resolved = _reconcile(ledger, driver, slot, record)
        state = RemoteState(record["state"])
        if not resolved:
            return RunOutcome(slot.slot_id, record["state"], True,
                              "reconciliation could not establish whether a "
                              "task exists; staying fail-closed", errors)

    if state.terminal:
        return RunOutcome(slot.slot_id, record["state"], False,
                          "terminal", errors)

    # A rerun over a slot that already holds its artifacts is the
    # "somebody ran the command again" case. It must cost nothing. It
    # must also FINISH: a process killed just after VAULTED still owes
    # the render and the machine verdict, and resuming into "nothing to
    # do" would strand it one step short forever.
    if state in (RemoteState.VAULTED, RemoteState.RENDERED,
                 RemoteState.TECHNICAL_PASS):
        record = _finish_locally(ledger, slot.slot_id, record,
                                 Path(vault_root) / slot.slot_id)
        return RunOutcome(slot.slot_id, record["state"], False,
                          "already local; completed the free local tail "
                          "without paying anything", errors)

    # ---- polling: free, idempotent, retried as much as we like ------
    task_id = record.get("remote_task_id")
    polls = 0
    while task_id and state in (RemoteState.SUBMITTED, RemoteState.PENDING,
                                RemoteState.IN_PROGRESS):
        if polls >= max_polls:
            return RunOutcome(slot.slot_id, record["state"], True,
                              "poll budget exhausted", errors)
        polls += 1
        try:
            snapshot = driver.retrieve(task_id)
        except RemoteCallFailed as failure:
            errors.append(f"poll: {failure.detail}")
            record = ledger.update(
                slot.slot_id, poll_attempts=polls,
                last_disposition=failure.disposition.value,
                last_error=failure.detail)
            continue
        fields: dict[str, Any] = {
            "poll_attempts": polls,
            "remote_status_raw": snapshot.raw_status,
            "progress": snapshot.progress,
            "remote_expires_ms": snapshot.expires_ms,
            # None stays None. This is the line the honesty rule is about.
            "consumed_credits": snapshot.consumed_credits,
            "last_disposition": Disposition.RETRYABLE_SAME_TASK.value,
        }
        if snapshot.state is state:
            record = ledger.update(slot.slot_id, **fields)
            continue
        record = ledger.transition(slot.slot_id, snapshot.state,
                                   reason=f"vendor says {snapshot.raw_status}",
                                   **fields)
        state = snapshot.state
        record = ledger.update(slot.slot_id)   # no-op bump, keeps revision
        state = RemoteState(record["state"])

    # SUCCEEDED_DOWNLOAD_PENDING enters here too: it is the state that
    # means "the vendor has it, we do not", and every retry from it is
    # free by construction.
    if state not in (RemoteState.SUCCEEDED_REMOTE,
                     RemoteState.SUCCEEDED_DOWNLOAD_PENDING):
        return RunOutcome(slot.slot_id, record["state"],
                          not RemoteState(record["state"]).terminal,
                          "did not reach remote success", errors)
    cp.reach("after_succeeded_remote")

    # ---- download: REMOTE SUCCESS IS NOT LOCAL COMPLETION -----------
    # Re-reading the task to learn where its artifacts live is a GET.
    # It is free, so its failure is never a reason to touch the submit
    # path -- it parks the slot in a state whose retry costs nothing.
    try:
        snapshot = driver.retrieve(task_id)
    except RemoteCallFailed as failure:
        errors.append(f"asset lookup: {failure.detail}")
        record = ledger.transition(
            slot.slot_id, RemoteState.SUCCEEDED_DOWNLOAD_PENDING,
            reason="the vendor holds the mesh and we could not read where; "
                   "retrying that read is free",
            last_disposition=failure.disposition.value,
            last_error=failure.detail)
        return RunOutcome(slot.slot_id, record["state"], True,
                          "asset lookup failed", errors)
    items = driver.download_plan(snapshot)
    if not items:
        record = ledger.transition(slot.slot_id, RemoteState.FAILED_LOCAL,
                                   reason="vendor declared no artifacts")
        return RunOutcome(slot.slot_id, record["state"], False,
                          "no artifacts", errors)

    vault_dir = Path(vault_root) / slot.slot_id
    downloads: list[dict[str, Any]] = []
    attempts = int(record.get("download_attempts", 0))
    ok = True
    for item in items:
        attempts += 1
        target = vault_dir / item.name
        try:
            written = driver.fetch(item, target)
        except RemoteCallFailed as failure:
            ok = False
            downloads.append({"name": item.name, "kind": item.kind,
                              "state": "failed",
                              "url_host": item.url.host,
                              "url_path_sha256":
                                  item.url.to_dict()["path_sha256"],
                              "error": failure.detail})
            errors.append(f"download: {failure.detail}")
            if failure.status == 410:
                record = ledger.update(slot.slot_id,
                                       download_attempts=attempts,
                                       downloads=downloads)
                record = ledger.transition(
                    slot.slot_id, RemoteState.ASSETS_EXPIRED,
                    reason="signed asset URL expired; recovery costs new "
                           "credits and is a human's decision")
                return RunOutcome(slot.slot_id, record["state"], True,
                                  "assets expired", errors)
            continue
        downloads.append({"name": item.name, "kind": item.kind,
                          "state": "verified",
                          "sha256": digest({"bytes": written,
                                            "name": item.name}),
                          "bytes": written,
                          "url_host": item.url.host,
                          "url_path_sha256":
                              item.url.to_dict()["path_sha256"]})
    cp.reach("mid_download")

    record = ledger.update(slot.slot_id, download_attempts=attempts,
                           downloads=downloads)
    if not ok:
        record = ledger.transition(
            slot.slot_id, RemoteState.SUCCEEDED_DOWNLOAD_PENDING,
            reason="remote holds the mesh and we do not; retrying is free")
        return RunOutcome(slot.slot_id, record["state"], True,
                          "download incomplete", errors)

    record = ledger.transition(slot.slot_id, RemoteState.VAULTED,
                               reason="every declared artifact is local",
                               vault_dir=str(vault_dir))
    cp.reach("after_vaulted")
    record = _finish_locally(ledger, slot.slot_id, record, vault_dir)
    return RunOutcome(slot.slot_id, record["state"], False, "technical pass",
                      errors)


def _finish_locally(ledger: ReferenceLedger, slot_id: str,
                    record: Mapping[str, Any], vault_dir: Path
                    ) -> dict[str, Any]:
    """The free local tail: VAULTED -> RENDERED -> TECHNICAL_PASS.

    Free, idempotent, and reachable from a resume, because a crash after
    VAULTED must not strand a slot one step short of its verdict. And
    it stops at TECHNICAL_PASS: the next state is VISUAL_PASS and only a
    human writes that one.
    """
    out = dict(record)
    if RemoteState(out["state"]) is RemoteState.VAULTED:
        out = ledger.transition(slot_id, RemoteState.RENDERED,
                                reason="review artifacts written (stubbed in "
                                       "the chaos harness)",
                                review_dir=str(vault_dir / "review"))
    if RemoteState(out["state"]) is RemoteState.RENDERED:
        out = ledger.transition(
            slot_id, RemoteState.TECHNICAL_PASS,
            reason="TECHNICAL_PASS is a machine verdict and approves "
                   "NOTHING about how it looks")
    return out


def _apply_submit_failure(ledger: ReferenceLedger, slot_id: str,
                          failure: RemoteCallFailed) -> dict[str, Any]:
    """Turn one failed paid POST into a durable state.

    Note what CANNOT happen here: there is no branch back to
    ``AUTHORIZED``. ``classify_http`` may say
    ``RETRYABLE_NO_TASK_CREATED`` (a 429 is a complete refusal, so no
    task exists) — and the state machine still has no edge back to
    ``SUBMITTING``. The stricter of the two wins, deliberately: a slot
    the vendor declined is a slot a human may re-authorise as a NEW
    slot, not one this code may quietly pay for again.
    """
    disposition = failure.disposition
    if disposition is Disposition.SUBMISSION_OUTCOME_UNKNOWN:
        return ledger.transition(
            slot_id, RemoteState.SUBMISSION_OUTCOME_UNKNOWN,
            reason=f"paid POST sent, outcome unknown: {failure.detail}",
            last_disposition=disposition.value, last_error=failure.detail)
    if disposition is Disposition.RETRYABLE_NO_TASK_CREATED:
        return ledger.transition(
            slot_id, RemoteState.REFUSED,
            reason=f"vendor definitively declined the request "
                   f"({failure.detail}); no task was created and this slot "
                   f"is closed rather than re-POSTed",
            last_disposition=disposition.value, last_error=failure.detail)
    return ledger.transition(
        slot_id, RemoteState.FAILED_REMOTE,
        reason=f"non-retryable submit failure: {failure.detail}",
        last_disposition=disposition.value, last_error=failure.detail)


def _reconcile(ledger: ReferenceLedger, driver: ChaosDriver,
               slot: CandidateSlot, record: Mapping[str, Any]
               ) -> tuple[dict[str, Any], bool]:
    """The only exit from ``SUBMISSION_OUTCOME_UNKNOWN``.

    Three ways this can go, and only one of them moves the record:

      * the vendor lists a task carrying our fingerprint  -> SUBMITTED;
      * the vendor cannot list its tasks (it raises)      -> stay;
      * the vendor returns an EMPTY list                  -> stay.

    The third is the important one. "You have no tasks" and "I did not
    look properly" are the same bytes. Concluding the first from an
    empty list is precisely what would license paying twice, so this
    function refuses to conclude anything from emptiness.
    """
    try:
        recent = driver.list_recent(limit=50)
    except ReconciliationUnavailable as err:
        ledger.update(slot.slot_id, last_error=str(err))
        return dict(ledger.load(slot.slot_id) or record), False
    if not recent:
        ledger.update(
            slot.slot_id,
            last_error="reconciliation returned an EMPTY task list; that is "
                       "indistinguishable from a failed lookup and is not "
                       "evidence that no task was created")
        return dict(ledger.load(slot.slot_id) or record), False
    fingerprint = slot.fingerprint()
    for snapshot in recent:
        listed = (snapshot.assets or {}).get("fingerprint")
        if listed == fingerprint or snapshot.remote_task_id == \
                record.get("remote_task_id"):
            try:
                updated = ledger.transition(
                    slot.slot_id, RemoteState.SUBMITTED, reconciled=True,
                    reason="reconciled against the vendor's own task list",
                    remote_task_id=snapshot.remote_task_id,
                    last_disposition=Disposition.RETRYABLE_SAME_TASK.value)
            except TaskIdCollision as collision:
                ledger.update(slot.slot_id, last_error=str(collision))
                return dict(ledger.load(slot.slot_id) or record), False
            return updated, True
    ledger.update(slot.slot_id,
                  last_error="the vendor listed tasks but none carried this "
                             "slot's fingerprint; refusing to conclude that "
                             "no task exists")
    return dict(ledger.load(slot.slot_id) or record), False


# =====================================================================
# 5. Invariants — checked after every step, by everything
# =====================================================================


INVARIANT_NAMES = (
    "submit_attempts_never_exceeds_one",
    "total_submits_equals_unique_authorized_slots",
    "fail_closed_needs_reconciliation",
    "no_regression_to_prepared_or_authorized",
    "submit_attempts_never_decreases",
    "revision_never_decreases",
    "record_validates_against_schema",
    "consumed_credits_never_invented",
    "task_id_never_cleared",
)


@dataclass
class InvariantReport:
    checked: int = 0
    violations: list[dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.violations

    def add(self, name: str, detail: str, **context: Any) -> None:
        self.violations.append({"invariant": name, "detail": detail,
                                **context})

    def to_dict(self) -> dict[str, Any]:
        return {"invariants": list(INVARIANT_NAMES),
                "checks_performed": self.checked,
                "violations": self.violations,
                "verdict": "HOLDS" if self.ok else "VIOLATED"}


def check_invariants(records: Mapping[str, Mapping[str, Any]],
                     previous: Mapping[str, Mapping[str, Any]] | None,
                     *, authorized_slot_ids: Iterable[str],
                     report: InvariantReport,
                     step: str = "") -> InvariantReport:
    """Re-check every invariant over the whole ledger. Cheap, and cheap
    is what lets it run after EVERY step rather than at the end."""
    previous = previous or {}
    authorized = set(authorized_slot_ids)
    total_submits = 0

    for slot_id, record in sorted(records.items()):
        report.checked += 1
        attempts = int(record.get("submit_attempts", 0))
        total_submits += attempts
        state = str(record.get("state"))

        if attempts > 1:
            report.add("submit_attempts_never_exceeds_one",
                       f"slot {slot_id} claims {attempts} submissions",
                       slot_id=slot_id, step=step)

        for violation in schema_violations(record):
            report.add("record_validates_against_schema", violation,
                       slot_id=slot_id, step=step)

        if record.get("consumed_credits") == 0 and \
                record.get("remote_status_raw") in (None, "", "PENDING"):
            report.add("consumed_credits_never_invented",
                       f"slot {slot_id} reports 0 consumed credits with no "
                       f"vendor statement to that effect",
                       slot_id=slot_id, step=step)

        history = record.get("state_history") or []
        seen_submitting = False
        for entry in history:
            name = entry.get("state")
            if name == RemoteState.SUBMITTING.value:
                seen_submitting = True
            elif seen_submitting and name in (RemoteState.PREPARED.value,
                                              RemoteState.AUTHORIZED.value):
                report.add("no_regression_to_prepared_or_authorized",
                           f"slot {slot_id} returned to {name} after "
                           f"SUBMITTING",
                           slot_id=slot_id, step=step)
        for index, entry in enumerate(history):
            if index == 0:
                continue
            if history[index - 1].get("state") == \
                    RemoteState.SUBMISSION_OUTCOME_UNKNOWN.value and \
                    not entry.get("reconciled"):
                report.add("fail_closed_needs_reconciliation",
                           f"slot {slot_id} left "
                           f"SUBMISSION_OUTCOME_UNKNOWN for "
                           f"{entry.get('state')} without reconciled=True",
                           slot_id=slot_id, step=step)

        before = previous.get(slot_id)
        if before is not None:
            if attempts < int(before.get("submit_attempts", 0)):
                report.add("submit_attempts_never_decreases",
                           f"slot {slot_id}: "
                           f"{before.get('submit_attempts')} -> {attempts}",
                           slot_id=slot_id, step=step)
            if int(record.get("revision", 0)) < int(before.get("revision", 0)):
                report.add("revision_never_decreases",
                           f"slot {slot_id}: {before.get('revision')} -> "
                           f"{record.get('revision')}",
                           slot_id=slot_id, step=step)
            if before.get("remote_task_id") and not record.get(
                    "remote_task_id"):
                report.add("task_id_never_cleared",
                           f"slot {slot_id} cleared task id "
                           f"{before.get('remote_task_id')!r}",
                           slot_id=slot_id, step=step)
        _ = state

    report.checked += 1
    if total_submits > len(authorized):
        report.add("total_submits_equals_unique_authorized_slots",
                   f"{total_submits} submissions across "
                   f"{len(authorized)} authorized slot(s)", step=step)
    return report


# =====================================================================
# 6. Instrument two — kill and resume
# =====================================================================


def _kill(process: subprocess.Popen, method: str) -> dict[str, Any]:
    """Destroy *process*. No signal it can handle, no unwinding.

    ``popen_kill``  -> ``Popen.kill()``, which on Windows is
                       ``TerminateProcess(handle, 1)``: the process stops
                       executing where it stands. No ``finally:``, no
                       ``atexit``, no flush of a buffered file.
    ``taskkill``    -> ``taskkill /F /T /PID``, the same forced
                       termination issued by an external tool against the
                       whole process tree.

    "We killed it" and "we asked it to stop" are different experiments,
    so the method used is recorded per checkpoint rather than implied.
    """
    if method == "taskkill":
        completed = subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            capture_output=True, text=True)
        detail = {"tool": "taskkill /F /T",
                  "returncode": completed.returncode,
                  "stdout": (completed.stdout or "").strip()}
    else:
        process.kill()
        detail = {"tool": "subprocess.Popen.kill() -> TerminateProcess",
                  "returncode": None}
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:                # pragma: no cover
        detail["wait_timed_out"] = True
    detail["exit_code"] = process.returncode
    detail["method"] = method
    return detail


def _wait_for_marker(path: Path, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file():
            return True
        time.sleep(0.02)
    return False


def run_kill_resume(workdir: Path, *, seed: int = 20260829,
                    checkpoints: Sequence[str] = CHECKPOINTS,
                    canary_key: str = DEFAULT_CANARY_KEY,
                    canary_sig: str = DEFAULT_CANARY_SIG) -> dict[str, Any]:
    """Instrument two, end to end.

    For each checkpoint: a fresh campaign root, a fresh chaos server IN
    THIS PROCESS (so the transcript outlives the client), a child process
    driving one slot, a real kill at the checkpoint, then a resume — and
    the transcript is asked how many paid POSTs it saw.
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    for index, checkpoint in enumerate(checkpoints):
        case_dir = workdir / f"cp{index}-{checkpoint}"
        if case_dir.exists():
            shutil.rmtree(case_dir)
        markers = case_dir / "markers"
        markers.mkdir(parents=True, exist_ok=True)

        script: dict[str, list[str]] = {}
        if checkpoint == "during_post":
            script["submit"] = [Fault.CREATE_THEN_HANG]
        if checkpoint == "mid_download":
            script["download"] = [Fault.DOWNLOAD_HANG]

        plan = FaultPlan(seed=seed + index, rate=0.0, script=script)
        server = ChaosServer(plan, asset_signature=canary_sig,
                             polls_before_success=1,
                             marker_dir=markers).start()
        # taskkill for the dangerous one: an external forced termination
        # of the whole tree is the strongest statement available, and the
        # in-flight POST deserves the strongest statement.
        method = "taskkill" if checkpoint == "during_post" else "popen_kill"
        try:
            child = _spawn_child(case_dir, server.base_url, canary_key,
                                 kill_at=checkpoint)
            marker = markers / f"{checkpoint}.marker"
            reached = _wait_for_marker(marker, timeout=40.0)
            kill_detail: dict[str, Any]
            if reached:
                kill_detail = _kill(child, method)
            else:
                kill_detail = {"method": "NOT_KILLED",
                               "note": "checkpoint marker never appeared; "
                                       "the child was allowed to finish",
                               "exit_code": child.wait(timeout=60)}
            server.state.release.set()
            # Let a hung handler thread notice and unwind before resume.
            time.sleep(0.2)
            server.state.release.clear()

            after_kill = _read_records(case_dir / "ledger")
            after_kill_violations = [
                v for record in after_kill.values()
                for v in schema_violations(record)]

            resume = _run_child_to_completion(case_dir, server.base_url,
                                              canary_key, reconcile=False)
            after_resume = _read_records(case_dir / "ledger")

            reconcile_run = None
            if any(r.get("state") ==
                   RemoteState.SUBMISSION_OUTCOME_UNKNOWN.value
                   for r in after_resume.values()):
                reconcile_run = _run_child_to_completion(
                    case_dir, server.base_url, canary_key, reconcile=True)
                after_resume = _read_records(case_dir / "ledger")

            snapshot = server.snapshot()
            posts = snapshot["submit_posts_by_fingerprint"]
            results.append({
                "checkpoint": checkpoint,
                "seed": plan.seed,
                "injected": {k: list(v) for k, v in script.items()},
                "checkpoint_reached": reached,
                "kill": kill_detail,
                "child_pid": child.pid,
                "record_valid_immediately_after_kill":
                    not after_kill_violations,
                "schema_violations_after_kill": after_kill_violations,
                "state_after_kill": {k: v.get("state")
                                     for k, v in after_kill.items()},
                "resume": resume,
                "reconcile_run": reconcile_run,
                "state_after_resume": {k: v.get("state")
                                       for k, v in after_resume.items()},
                "submit_posts_by_fingerprint": posts,
                "server_side_task_creations":
                    snapshot["creations_by_fingerprint"],
                "post_count_max": max(posts.values()) if posts else 0,
                "invariant_holds": all(v <= 1 for v in posts.values()),
                "terminal_or_fail_closed": all(
                    RemoteState(v.get("state")).terminal or
                    RemoteState(v.get("state")).fail_closed or
                    v.get("state") == RemoteState.TECHNICAL_PASS.value
                    for v in after_resume.values()),
            })
        finally:
            server.stop()

    return {
        "what": "seven crash checkpoints across the paid path, each with a "
                "real forced termination and a resume",
        "chaos_version": CHAOS_VERSION,
        "kill_methods": {
            "popen_kill": "subprocess.Popen.kill() -> TerminateProcess("
                          "handle, 1). No finally:, no atexit, no flush.",
            "taskkill": "taskkill /F /T /PID <pid>, external forced "
                        "termination of the whole process tree.",
        },
        "checkpoints": list(checkpoints),
        "cases": results,
        "verdict": "HOLDS" if all(c["invariant_holds"] for c in results)
                   else "VIOLATED",
        "approves": "NOTHING.",
    }


def _spawn_child(case_dir: Path, base_url: str, canary_key: str, *,
                 kill_at: str | None, barrier: Path | None = None,
                 lock_enabled: bool = True) -> subprocess.Popen:
    env = dict(os.environ)
    env["AFGEN_CHAOS_API_KEY"] = canary_key
    args = [sys.executable, str(Path(__file__).resolve()), "run-slot",
            "--root", str(case_dir), "--base-url", base_url]
    if kill_at and kill_at not in SERVER_CHECKPOINTS:
        args += ["--kill-at", kill_at]
    if barrier is not None:
        args += ["--barrier", str(barrier)]
    if not lock_enabled:
        args.append("--no-submit-lock")
    return subprocess.Popen(args, cwd=str(REPO_ROOT), env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _run_child_to_completion(case_dir: Path, base_url: str, canary_key: str,
                             *, reconcile: bool) -> dict[str, Any]:
    env = dict(os.environ)
    env["AFGEN_CHAOS_API_KEY"] = canary_key
    args = [sys.executable, str(Path(__file__).resolve()), "run-slot",
            "--root", str(case_dir), "--base-url", base_url]
    if reconcile:
        args.append("--reconcile")
    completed = subprocess.run(args, cwd=str(REPO_ROOT), env=env,
                               capture_output=True, text=True, timeout=180)
    return {"returncode": completed.returncode,
            "reconcile": reconcile,
            "stdout_tail": (completed.stdout or "").strip()[-800:],
            "stderr_tail": (completed.stderr or "").strip()[-800:]}


def run_concurrent_double_run(workdir: Path, *, rounds: int = 5,
                              lock_enabled: bool = True,
                              canary_key: str = DEFAULT_CANARY_KEY
                              ) -> dict[str, Any]:
    """TWO PROCESSES, ONE SLOT, AT THE SAME TIME.

    Not a crash and not a network fault: the most ordinary hostile
    condition there is. Gary opens a second PowerShell, or a scheduled
    run overlaps a manual one, and two processes read the same
    ``AUTHORIZED`` record before either writes ``SUBMITTING``.

    Both children wait on a barrier file so the overlap is real rather
    than left to process-start jitter, and the count comes from the
    server's transcript, which neither child can influence.

    A result of 2 here is a FINDING, not a bug in the harness.
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for index in range(rounds):
        case_dir = workdir / f"round-{index}"
        markers = case_dir / "markers"
        markers.mkdir(parents=True, exist_ok=True)
        barrier = markers / "barrier.marker"
        server = ChaosServer(FaultPlan(seed=100 + index, rate=0.0),
                             asset_signature=DEFAULT_CANARY_SIG).start()
        try:
            children = [
                _spawn_child(case_dir, server.base_url, canary_key,
                             kill_at=None, barrier=barrier,
                             lock_enabled=lock_enabled)
                for _ in range(2)]
            # Give both a moment to reach the barrier, then release
            # them together.
            time.sleep(0.6)
            barrier.write_text(utc_now(), encoding="utf-8")
            outputs = []
            for child in children:
                try:
                    out, err = child.communicate(timeout=120)
                except subprocess.TimeoutExpired:      # pragma: no cover
                    child.kill()
                    out, err = child.communicate()
                outputs.append({"returncode": child.returncode,
                                "stdout": (out or b"").decode(
                                    "utf-8", "replace").strip()[-400:],
                                "stderr": (err or b"").decode(
                                    "utf-8", "replace").strip()[-400:]})
            snapshot = server.snapshot()
            posts = snapshot["submit_posts_by_fingerprint"]
            records = _read_records(case_dir / "ledger")
            results.append({
                "round": index,
                "children": outputs,
                "submit_posts_by_fingerprint": posts,
                "post_count_max": max(posts.values()) if posts else 0,
                "server_side_task_creations":
                    snapshot["creations_by_fingerprint"],
                "tasks_created_total": snapshot["tasks_created_total"],
                "final_states": {k: v.get("state")
                                 for k, v in records.items()},
                "schema_violations": [v for record in records.values()
                                      for v in schema_violations(record)],
                "invariant_holds": all(v <= 1 for v in posts.values()),
            })
        finally:
            server.stop()

    worst = max((r["post_count_max"] for r in results), default=0)
    return {
        "what": "two processes driving the SAME authorized slot at the "
                "same time, released from a shared barrier",
        "why": "the most ordinary hostile condition there is: a second "
               "terminal. It is not a crash and not a network fault, so "
               "nothing else in this lane's harness reaches it.",
        "lock_enabled": lock_enabled,
        "rounds": rounds,
        "cases": results,
        "rounds_that_paid_twice": sum(1 for r in results
                                      if r["post_count_max"] > 1),
        "children_that_crashed": sum(
            1 for r in results for c in r["children"]
            if c["returncode"] not in (0,)),
        "worst_post_count_for_one_slot": worst,
        "verdict": "HOLDS" if worst <= 1 else "VIOLATED",
        "approves": "NOTHING.",
    }


def concurrency_finding(workdir: Path, *, rounds: int = 5
                        ) -> dict[str, Any]:
    """The finding AND its remedy, measured side by side.

    Both arms are kept, always. Reporting only the locked arm would turn
    a defect into a green tick; reporting only the unlocked arm would
    leave the ledger lane with a problem and no demonstrated answer.
    """
    workdir = Path(workdir)
    without = run_concurrent_double_run(workdir / "without-lock",
                                        rounds=rounds, lock_enabled=False)
    with_lock = run_concurrent_double_run(workdir / "with-lock",
                                          rounds=rounds, lock_enabled=True)
    return {
        "finding": (
            "TWO PROCESSES ON ONE AUTHORIZED SLOT PAY TWICE. Every guard "
            "the frozen seam provides -- submit_refusals, the transition "
            "table, the schema's submit_attempts maximum of 1 -- is a "
            "read-then-write on one record, and none of them is atomic "
            "across processes. Both processes read submit_attempts == 0, "
            "both passed every refusal, both wrote SUBMITTING, both "
            "POSTed. This is not a crash and not a network fault: it is a "
            "second terminal window."),
        "severity": "the wave's central invariant, violated by the most "
                    "ordinary operator action there is",
        "remedy_demonstrated": (
            "an O_CREAT|O_EXCL lock held across read -> refuse -> write -> "
            "POST -> record, re-reading the state INSIDE the lock. Stale "
            "locks are reclaimed by a rule that needs no clock and no "
            "liveness check: a lock may be broken only when the record it "
            "guards is in a state from which submitting is illegal "
            "anyway."),
        "for_the_lead": (
            "the real ledger needs this, and the frozen contract does not "
            "name the requirement anywhere. submit_refusals is documented "
            "as pure and touching no disk, which is right -- but that "
            "means the guarantee it is credited with cannot be delivered "
            "by it alone."),
        "without_lock": without,
        "with_lock": with_lock,
        "verdict": ("REPRODUCED_AND_MITIGATED"
                    if without["verdict"] == "VIOLATED"
                    and with_lock["verdict"] == "HOLDS"
                    else "INCONCLUSIVE"),
        "note_on_inconclusive": (
            "the unlocked arm is a RACE. If it happens to serialise, its "
            "verdict is HOLDS and the pair reads INCONCLUSIVE -- which "
            "means the probe did not reproduce this time, never that the "
            "defect is absent."),
    }


def _read_records(ledger_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not ledger_dir.is_dir():
        return out
    for path in sorted(ledger_dir.glob("*.json")):
        try:
            out[path.stem] = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as err:
            out[path.stem] = {"__unparseable__": str(err)}
    return out


# =====================================================================
# 7. Instrument three — the secret sweep
# =====================================================================


#: Files whose bytes are not ours and whose contents we cannot vouch
#: for. Nothing is skipped for being "obviously fine": the list is short
#: and every entry is a directory the system did not produce.
SWEEP_SKIP_DIRS = frozenset({".git", "__pycache__", ".pytest_cache"})


@dataclass
class SweepHit:
    path: str
    canary: str
    offset: int
    context: str


def sweep_tree(roots: Iterable[Path], canaries: Mapping[str, str], *,
               skip_dirs: Iterable[str] = SWEEP_SKIP_DIRS
               ) -> dict[str, Any]:
    """Walk every byte under *roots* looking for every canary.

    Binary and text alike, by reading bytes — a sweep that decodes as
    UTF-8 and gives up on a decode error has skipped exactly the file a
    leak would hide in. Counts are reported unconditionally: a sweep
    that walked nothing passes every assertion, so ``scanned_files`` of
    zero must be visible as a failure rather than as a green tick.
    """
    skip = set(skip_dirs)
    needles = {name: value.encode("utf-8")
               for name, value in canaries.items()}
    hits: list[dict[str, Any]] = []
    scanned_files = 0
    scanned_bytes = 0
    unreadable: list[str] = []
    extensions: dict[str, int] = {}

    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        if root.is_file():
            candidates = [root]
        else:
            candidates = [p for p in root.rglob("*")
                          if p.is_file()
                          and not (set(p.parts) & skip)]
        for path in sorted(candidates):
            try:
                data = path.read_bytes()
            except OSError as err:
                unreadable.append(f"{path}: {err}")
                continue
            scanned_files += 1
            scanned_bytes += len(data)
            suffix = path.suffix.lower() or "<none>"
            extensions[suffix] = extensions.get(suffix, 0) + 1
            for name, needle in needles.items():
                start = 0
                while True:
                    at = data.find(needle, start)
                    if at == -1:
                        break
                    hits.append({
                        "path": str(path),
                        "canary": name,
                        "offset": at,
                        "context": data[max(0, at - 40):at + len(needle) + 40]
                                   .decode("utf-8", "replace"),
                    })
                    start = at + 1

    return {
        "what": "every byte produced by the system, searched for every "
                "injected canary",
        "roots": [str(r) for r in roots],
        "canary_names": sorted(canaries),
        "scanned_files": scanned_files,
        "scanned_bytes": scanned_bytes,
        "scanned_extensions": dict(sorted(extensions.items())),
        "unreadable": unreadable,
        "hits": hits,
        "hit_count": len(hits),
        "verdict": "CLEAN" if not hits else "LEAKED",
    }


def audit_reveal_call_sites(package_dirs: Iterable[Path]) -> dict[str, Any]:
    """Count real ``.reveal()`` CALLS per package.

    Parsed with :mod:`ast`, not grepped. A regex over source text counts
    the word in docstrings, in comments and in the audit's own report
    strings — this module's first attempt reported five call sites in a
    file that has two, and three of the five were prose. An AST walk
    cannot make that mistake, because a string literal is not a Call
    node.

    Sites are split by what is being unwrapped, because the two are
    different rules:

    ``secret_sites``
        ``Secret.reveal()`` — the API key. **Exactly one per remote
        provider package**, at the point the ``Authorization`` header is
        built.

    ``url_sites``
        ``RedactedUrl.reveal()`` — a signed asset URL. These are also
        credentials, but one is unavoidable per download implementation:
        something has to put the URL into a socket. They are counted and
        listed rather than capped, so a reviewer sees each one.

    Classification is by the receiver's spelling (``url``/``item.url``
    versus everything else), which is a heuristic and is reported as
    one. An unclassifiable receiver counts towards ``secret_sites``,
    because the failure direction of an audit must be to over-report.
    """
    import ast

    packages: list[dict[str, Any]] = []
    for directory in package_dirs:
        directory = Path(directory)
        sites: list[dict[str, Any]] = []
        files = 0
        parse_errors: list[str] = []
        if directory.is_file():
            candidates = [directory]
        else:
            candidates = sorted(p for p in directory.rglob("*.py")
                                if "__pycache__" not in p.parts)
        for path in candidates:
            files += 1
            source = path.read_text(encoding="utf-8", errors="replace")
            try:
                tree = ast.parse(source)
            except SyntaxError as err:
                parse_errors.append(f"{path}: {err}")
                continue
            lines = source.splitlines()
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                if not isinstance(func, ast.Attribute) or \
                        func.attr != "reveal":
                    continue
                receiver = ast.unparse(func.value)
                kind = "url" if re.search(r"(^|\.)url$", receiver) \
                    else "secret"
                sites.append({
                    "file": str(path),
                    "line": node.lineno,
                    "receiver": receiver,
                    "kind": kind,
                    "text": (lines[node.lineno - 1].strip()[:160]
                             if node.lineno <= len(lines) else ""),
                })
        packages.append({
            "package": str(directory),
            "python_files": files,
            "parse_errors": parse_errors,
            "reveal_call_sites": len(sites),
            "secret_sites": sum(1 for s in sites if s["kind"] == "secret"),
            "url_sites": sum(1 for s in sites if s["kind"] == "url"),
            "sites": sites,
        })
    return {"what": "how many places in each package can unwrap a "
                    "credential, counted by AST Call node",
            "method": "ast.walk for Call(func=Attribute(attr='reveal')); "
                      "string literals and comments cannot be counted",
            "classification_is_a_heuristic":
                "a receiver spelled `url` or `<x>.url` is treated as a "
                "RedactedUrl; anything else counts as a Secret, so the "
                "audit over-reports rather than under-reports",
            "packages": packages,
            "total_files_scanned": sum(p["python_files"] for p in packages)}


def _render_all_ways(exc: BaseException) -> dict[str, str]:
    """Every rendering an operator or a log shipper might produce.

    Weakest to most hostile:

      1. ``str(exc)``;
      2. ``traceback.format_exception`` — the normal rendering;
      3. the same, walking ``__cause__`` / ``__context__`` / notes;
      4. ``TracebackException(capture_locals=True)`` — every frame local
         in the whole chain, stringified.

    Number four is the one that matters, and the reason the reports say
    ``capture_locals`` explicitly: renderings 1-3 can be clean while a
    debugger, a crash reporter or ``--tb=long`` with locals prints the
    credential.

    CRITICAL: this function must be called from a frame that does NOT
    hold the raw key as a named local, or it measures its own caller
    rather than the subject. That is not a hypothetical — it is what the
    first version of this probe did.
    """
    te = traceback.TracebackException.from_exception(
        exc, capture_locals=True, lookup_lines=True)
    return {
        "str": str(exc),
        "format_exception": "".join(traceback.format_exception(exc)),
        "format_exception_chain": "".join(traceback.format_exception(
            type(exc), exc, exc.__traceback__, chain=True)),
        "capture_locals": "".join(te.format(chain=True)),
        "_frames": str(sum(1 for _ in te.stack)),
        "_notes": "\n".join(getattr(exc, "__notes__", []) or []),
        "_context": type(exc.__context__).__name__ if exc.__context__
                    else "",
        "_cause": type(exc.__cause__).__name__ if exc.__cause__ else "",
    }


def _score(renderings: Mapping[str, str], canary: str) -> dict[str, Any]:
    out: dict[str, Any] = {"renderings": {}}
    for name, text in renderings.items():
        if name.startswith("_"):
            out[name.lstrip("_")] = text
            continue
        out["renderings"][name] = {
            "chars": len(text),
            "contains_canary": canary in text,
            "contains_mask": Secret.MASK in text,
        }
    out["clean"] = not any(r["contains_canary"]
                           for r in out["renderings"].values())
    return out


def _arm_wrapped_secret(key: Secret) -> dict[str, str]:
    """SUBJECT. The key exists only as a ``Secret``; the header is an
    anonymous temporary. This is the transport's own pattern."""
    try:
        raise RemoteCallFailed(
            RequestPhase.SUBMIT, status=None, response_complete=False,
            detail=f"deliberate probe with {key} in scope")
    except RemoteCallFailed as exc:
        exc.add_note(f"note carrying the secret object: {key}")
        exc.add_note(f"note carrying its fingerprint: {key.fingerprint()}")
        return _render_all_ways(exc)


def _arm_named_header_local(key: Secret) -> dict[str, str]:
    """NEGATIVE CONTROL. The revealed header is bound to a named local
    in the frame that raises. This is expected to LEAK under
    ``capture_locals``, and if it does not, the probe is broken."""
    headers = _auth_header(key)
    try:
        raise RemoteCallFailed(
            RequestPhase.SUBMIT, status=None, response_complete=False,
            detail="probe holding a built header in a named local")
    except RemoteCallFailed as exc:
        assert headers
        return _render_all_ways(exc)


def _arm_raw_string_local(raw: str) -> dict[str, str]:
    """NEGATIVE CONTROL. The raw ``str`` is a named local, never wrapped.
    Expected to LEAK. This is the shape of the mistake that actually
    happens: reading the key from the environment into a variable and
    wrapping it a few lines later."""
    try:
        raise RemoteCallFailed(
            RequestPhase.SUBMIT, status=None, response_complete=False,
            detail="probe holding the raw key in a named local")
    except RemoteCallFailed as exc:
        assert raw
        return _render_all_ways(exc)


def traceback_leak_probe(canary_key: str) -> dict[str, Any]:
    """Raise with a key in scope, three ways, and read the wreckage.

    One subject and two negative controls. The controls exist because a
    "clean" verdict from a probe that cannot detect a leak is worth
    nothing — the same rule as the sweep's planted canary.

    THE RESULT THIS LANE FOUND, stated up front because it changes how a
    provider should be written: under ``capture_locals`` the leaking
    frame is always the one holding a raw ``str``. ``Secret`` renders
    masked in a frame local, so wrapping is sufficient — but only if the
    raw string is never bound to a name. The key must be wrapped **on
    the same line it is read from the environment**.
    """
    key = Secret(canary_key, label="api-key")
    subject = _score(_arm_wrapped_secret(key), canary_key)
    control_header = _score(_arm_named_header_local(key), canary_key)
    control_raw = _score(_arm_raw_string_local(canary_key), canary_key)
    return {
        "what": "an exception raised deliberately with a live key in scope, "
                "rendered four ways including every frame local",
        "subject_wrapped_secret": subject,
        "control_named_header_local": control_header,
        "control_raw_string_local": control_raw,
        "controls_detected_a_leak": (not control_header["clean"]
                                     and not control_raw["clean"]),
        "probe_is_capable": (not control_header["clean"]
                             and not control_raw["clean"]),
        "clean": subject["clean"],
        "finding": (
            "renderings 1-3 are clean for every arm: Secret, its notes and "
            "its repr never render the value. Rendering 4 (capture_locals) "
            "leaks in both controls and not in the subject, so the rule is "
            "NOT 'wrap it eventually' but 'never bind the raw str, and "
            "never bind the built Authorization header, to a name'."),
    }


def _transport_failure_renderings(driver: ChaosDriver) -> dict[str, str]:
    """Fire a real request at a dead port and render the failure.

    Deliberately in its own function: the raw key must not be a local of
    any frame on the resulting traceback, and the frame that catches IS
    on it.
    """
    try:
        driver.submit(SubmissionPlan(
            slot=make_slot("chaos-probe", "probe-slot"),
            endpoint_key="tasks.create", payload={"probe": True}))
    except Exception as exc:                          # noqa: BLE001
        return _render_all_ways(exc)
    return {}                                         # pragma: no cover


def transport_traceback_probe(canary_key: str) -> dict[str, Any]:
    """The same probe, but through a REAL failed socket call.

    :func:`traceback_leak_probe` proves the exception type is clean.
    This proves the transport is: it fires an actual request at a port
    with nothing behind it, so the failure comes out of ``http.client``
    with the ``Authorization`` header genuinely on the stack.
    """
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()                       # nothing is listening now
    renderings = _transport_failure_renderings(ChaosDriver(
        base_url=f"http://127.0.0.1:{port}",
        api_key=Secret(canary_key, label="api-key"),
        timeout=0.5))
    if not renderings:                                # pragma: no cover
        return {"clean": None,
                "note": "the call unexpectedly succeeded; nothing was "
                        "probed"}
    out = _score(renderings, canary_key)
    out["what"] = ("a real transport failure with the Authorization header "
                   "genuinely on the stack, rendered with every frame local")
    return out


# =====================================================================
# 8. Instrument four — the seeded property test
# =====================================================================


OPERATIONS = (
    "authorize",
    "submit",
    "crash",
    "resume",
    "reconcile",
    "poll",
    "download_fail",
    "expire",
    "rate_limit",
    "network_drop",
    # Beyond the briefed list, and stated as such: without it the walk
    # never reaches VAULTED, so the schema's "VAULTED or later must
    # carry vault_dir and downloads" branch is never exercised and the
    # "validates at every step" invariant would be checking a subset of
    # the record shapes that can actually exist.
    "vault",
)

#: Which operation is worth trying from which state. Used to STEER the
#: walk, never to restrict it: a purely uniform walk spends most of its
#: steps bouncing off refusals in PREPARED and AUTHORIZED and almost
#: never reaches the states where the money lives.
_APPLICABLE: Mapping[str, tuple[str, ...]] = {
    RemoteState.PREPARED.value: ("authorize", "crash", "resume",
                                 "network_drop"),
    RemoteState.AUTHORIZED.value: ("submit", "crash", "resume",
                                   "rate_limit"),
    RemoteState.SUBMITTING.value: ("crash", "resume", "network_drop"),
    RemoteState.SUBMITTED.value: ("poll", "crash", "resume", "rate_limit"),
    RemoteState.PENDING.value: ("poll", "crash", "resume"),
    RemoteState.IN_PROGRESS.value: ("poll", "crash", "resume"),
    RemoteState.SUCCEEDED_REMOTE.value: ("vault", "download_fail", "expire",
                                         "crash"),
    RemoteState.SUCCEEDED_DOWNLOAD_PENDING.value: ("vault", "download_fail",
                                                   "expire", "crash"),
    RemoteState.VAULTED.value: ("vault", "crash", "resume"),
    RemoteState.RENDERED.value: ("vault", "crash", "resume"),
    RemoteState.SUBMISSION_OUTCOME_UNKNOWN.value: ("reconcile", "crash",
                                                   "resume", "submit"),
}


class _FakeRemote:
    """An in-memory vendor. No sockets, so a property run is fast enough
    to do thousands of steps."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.tasks: dict[str, str] = {}          # task_id -> fingerprint
        self.counter = 0
        self.can_list = True

    def create(self, fingerprint: str) -> str:
        self.counter += 1
        task_id = f"fake-{self.counter:04d}"
        self.tasks[task_id] = fingerprint
        return task_id

    def find(self, fingerprint: str) -> str | None:
        for task_id, fp in self.tasks.items():
            if fp == fingerprint:
                return task_id
        return None


def _apply_operation(op: str, slot: CandidateSlot, ledger: ReferenceLedger,
                     remote: _FakeRemote, rng: random.Random,
                     authorization: SpendAuthorization) -> str:
    """One randomised operation. Every illegal move is CAUGHT, not
    prevented — the point is to try them and see the machine refuse."""
    record = ledger.load(slot.slot_id)
    if record is None:
        ledger.prepare(slot)
        return "prepared"
    state = RemoteState(record["state"])

    try:
        if op == "authorize":
            ledger.authorize(slot.slot_id, authorization)
            return "authorized"

        if op == "submit":
            plan = SubmissionPlan(slot=slot, endpoint_key="tasks.create",
                                  payload={"seed": slot.seed})
            ledger.begin_submit(slot, plan)
            outcome = rng.choice(["ok", "ambiguous", "declined", "hard_fail"])
            if outcome == "ok":
                task_id = remote.create(slot.fingerprint())
                ledger.transition(slot.slot_id, RemoteState.SUBMITTED,
                                  reason="ok", remote_task_id=task_id,
                                  submitted_utc=utc_now())
            elif outcome == "ambiguous":
                remote.create(slot.fingerprint())   # the vendor DID create
                ledger.transition(
                    slot.slot_id, RemoteState.SUBMISSION_OUTCOME_UNKNOWN,
                    reason="no complete response to a paid POST",
                    last_disposition=(
                        Disposition.SUBMISSION_OUTCOME_UNKNOWN.value))
            elif outcome == "declined":
                ledger.transition(
                    slot.slot_id, RemoteState.REFUSED,
                    reason="vendor declined; no task created",
                    last_disposition=(
                        Disposition.RETRYABLE_NO_TASK_CREATED.value))
            else:
                ledger.transition(slot.slot_id, RemoteState.FAILED_REMOTE,
                                  reason="hard failure")
            return f"submitted:{outcome}"

        if op == "crash":
            # A crash loses everything in memory and nothing on disk.
            ledger._seen_revision.pop(slot.slot_id, None)
            return "crashed"

        if op == "resume":
            ledger.load(slot.slot_id)
            return "resumed"

        if op == "reconcile":
            if state is not RemoteState.SUBMISSION_OUTCOME_UNKNOWN:
                return "reconcile:not-applicable"
            if not remote.can_list:
                return "reconcile:unavailable"
            task_id = remote.find(slot.fingerprint())
            if task_id is None:
                return "reconcile:no-match"
            ledger.transition(slot.slot_id, RemoteState.SUBMITTED,
                              reconciled=True, reason="reconciled",
                              remote_task_id=task_id,
                              submitted_utc=utc_now())
            return "reconcile:resolved"

        if op == "poll":
            if state not in (RemoteState.SUBMITTED, RemoteState.PENDING,
                             RemoteState.IN_PROGRESS):
                return "poll:not-applicable"
            nxt = rng.choice([RemoteState.IN_PROGRESS,
                              RemoteState.SUCCEEDED_REMOTE,
                              RemoteState.FAILED_REMOTE])
            if nxt is state:
                ledger.update(slot.slot_id,
                              poll_attempts=int(record.get("poll_attempts", 0))
                              + 1)
                return "poll:same"
            ledger.transition(slot.slot_id, nxt, reason="poll",
                              poll_attempts=int(record.get("poll_attempts", 0))
                              + 1)
            return f"poll:{nxt.value}"

        if op == "download_fail":
            if state is not RemoteState.SUCCEEDED_REMOTE:
                return "download_fail:not-applicable"
            ledger.transition(slot.slot_id,
                              RemoteState.SUCCEEDED_DOWNLOAD_PENDING,
                              reason="download failed; retrying is free",
                              download_attempts=int(
                                  record.get("download_attempts", 0)) + 1)
            return "download_fail:pending"

        if op == "expire":
            if state not in (RemoteState.SUCCEEDED_REMOTE,
                             RemoteState.SUCCEEDED_DOWNLOAD_PENDING):
                return "expire:not-applicable"
            ledger.transition(slot.slot_id, RemoteState.ASSETS_EXPIRED,
                              reason="signed URL expired")
            return "expire:expired"

        if op == "rate_limit":
            ledger.update(slot.slot_id,
                          last_disposition=(
                              Disposition.RETRYABLE_NO_TASK_CREATED.value
                              if state is RemoteState.SUBMITTING
                              else Disposition.RETRYABLE_SAME_TASK.value),
                          last_error="429 from the vendor")
            return "rate_limit"

        if op == "network_drop":
            ledger.update(slot.slot_id,
                          last_error="connection reset with no status")
            return "network_drop"

        if op == "vault":
            if state in (RemoteState.SUCCEEDED_REMOTE,
                         RemoteState.SUCCEEDED_DOWNLOAD_PENDING):
                ledger.transition(
                    slot.slot_id, RemoteState.VAULTED,
                    reason="artifacts local",
                    vault_dir=f"vault/{slot.slot_id}",
                    downloads=[{"name": "mesh.glb", "kind": "mesh",
                                "state": "verified",
                                "sha256": digest({"slot": slot.slot_id}),
                                "bytes": 1024}])
                return "vault:VAULTED"
            if state is RemoteState.VAULTED:
                ledger.transition(slot.slot_id, RemoteState.RENDERED,
                                  reason="review artifacts written")
                return "vault:RENDERED"
            if state is RemoteState.RENDERED:
                ledger.transition(
                    slot.slot_id, RemoteState.TECHNICAL_PASS,
                    reason="machine verdict; approves nothing visual")
                return "vault:TECHNICAL_PASS"
            return "vault:not-applicable"

    except (SpendRefused, IllegalRemoteTransition, LedgerCorruption) as err:
        # A refusal is the machine working. Recorded, not swallowed.
        return f"{op}:REFUSED:{type(err).__name__}"

    return f"{op}:noop"


def run_property_case(seed: int, *, slots: int = 3, steps: int = 60,
                      root: Path | None = None,
                      guided_ratio: float = 0.6) -> dict[str, Any]:
    """One seeded random walk with every invariant checked every step.

    ``guided_ratio`` is the fraction of steps that draw from the
    operations applicable to the slot's CURRENT state. The rest are
    drawn uniformly, which is where the illegal moves come from. Pure
    uniform was measured first and reached ``SUCCEEDED_REMOTE`` on 17
    steps out of 1120; the deep states are where the money is, so the
    walk is steered towards them and the ratio is recorded rather than
    hidden.
    """
    rng = random.Random(seed)
    temp = None
    if root is None:
        temp = tempfile.mkdtemp(prefix="afgen-chaos-prop-")
        root = Path(temp)
    root = Path(root)
    campaign_id = f"prop-{seed % 100000}"
    config = CampaignConfig(campaign_id=campaign_id, batch_limit=slots)
    ledger = ReferenceLedger(root / "ledger", config, commit="PROPERTY-RUN")
    authorization = make_authorization(campaign_id, max_tasks=slots)
    remote = _FakeRemote(rng)
    slot_objects = [make_slot(campaign_id, f"slot-{i}", seed=rng.randrange(
        0, 2 ** 32)) for i in range(slots)]
    for slot in slot_objects:
        ledger.prepare(slot)

    report = InvariantReport()
    trace: list[dict[str, Any]] = []
    previous = ledger.load_all()
    authorized: set[str] = set()

    try:
        for step in range(steps):
            slot = rng.choice(slot_objects)
            current = (previous.get(slot.slot_id) or {}).get("state")
            applicable = _APPLICABLE.get(str(current), ())
            if applicable and rng.random() < guided_ratio:
                op = rng.choice(applicable)
            else:
                op = rng.choice(OPERATIONS)
            if op == "reconcile" and rng.random() < 0.25:
                remote.can_list = False
            outcome = _apply_operation(op, slot, ledger, remote, rng,
                                       authorization)
            if outcome == "authorized":
                authorized.add(slot.slot_id)
            remote.can_list = True
            records = ledger.load_all()
            # Slots that were EVER authorized count towards the budget:
            # a slot that has moved past AUTHORIZED still consumed one.
            authorized |= {sid for sid, rec in records.items()
                           if any(h.get("state") ==
                                  RemoteState.AUTHORIZED.value
                                  for h in rec.get("state_history", []))}
            check_invariants(records, previous,
                             authorized_slot_ids=authorized, report=report,
                             step=f"{step}:{op}:{slot.slot_id}")
            trace.append({"step": step, "slot": slot.slot_id, "op": op,
                          "outcome": outcome,
                          "state": records[slot.slot_id]["state"]})
            previous = records
    finally:
        if temp is not None:
            shutil.rmtree(temp, ignore_errors=True)

    return {"seed": seed, "slots": slots, "steps": steps,
            "checks_performed": report.checked,
            "violations": report.violations,
            "trace": trace,
            "verdict": "HOLDS" if report.ok else "VIOLATED"}


def _healthy_pair() -> tuple[dict[str, Any], dict[str, Any]]:
    """A valid SUBMITTED record and its own predecessor revision."""
    slot = make_slot("selftest", "slot-0")
    now = utc_now()
    before = {
        "record_version": LEDGER_RECORD_VERSION,
        "contract_version": REMOTE_CONTRACT_VERSION,
        "revision": 4,
        "campaign_id": slot.campaign_id,
        "slot_id": slot.slot_id,
        "provider": slot.provider,
        "state": RemoteState.SUBMITTED.value,
        "state_history": [
            {"state": "PREPARED", "at_utc": now},
            {"state": "AUTHORIZED", "at_utc": now},
            {"state": "SUBMITTING", "at_utc": now},
            {"state": "SUBMITTED", "at_utc": now},
        ],
        "request_fingerprint": slot.fingerprint(),
        "submit_attempts": 1,
        "policy_id": slot.policy_id,
        "policy_version": slot.policy_version,
        "policy_digest": slot.policy_digest,
        "reference_pack_digest": slot.reference_pack_digest,
        "ordered_view_ids": ["view-0", "view-1"],
        "ordered_view_digests": list(slot.ordered_view_digests),
        "subject": slot.subject,
        "mode": slot.mode,
        "seed": slot.seed,
        "remote_task_id": "task-0001",
        "consumed_credits": None,
        "created_utc": now,
        "updated_utc": now,
        "factory_commit": "SELFTEST",
        "docs_version": "SELFTEST",
    }
    return dict(before), dict(before)


def _mutate_submit_twice(record: dict[str, Any]) -> None:
    record["submit_attempts"] = 2


def _mutate_clear_task_id(record: dict[str, Any]) -> None:
    record["remote_task_id"] = None


def _mutate_revision_rollback(record: dict[str, Any]) -> None:
    record["revision"] = 1


def _mutate_unreconciled_exit(record: dict[str, Any]) -> None:
    record["state_history"] = list(record["state_history"]) + [
        {"state": RemoteState.SUBMISSION_OUTCOME_UNKNOWN.value,
         "at_utc": utc_now()},
        {"state": RemoteState.SUBMITTED.value, "at_utc": utc_now()}]


def _mutate_regress(record: dict[str, Any]) -> None:
    record["state_history"] = list(record["state_history"]) + [
        {"state": RemoteState.AUTHORIZED.value, "at_utc": utc_now()}]


def _mutate_invent_credits(record: dict[str, Any]) -> None:
    record["consumed_credits"] = 0
    record["remote_status_raw"] = "PENDING"


def _mutate_break_schema(record: dict[str, Any]) -> None:
    record["request_fingerprint"] = "not-a-sha256"


def _mutate_attempts_decrease(record: dict[str, Any]) -> None:
    record["submit_attempts"] = 0
    record["state"] = RemoteState.AUTHORIZED.value


def _mutate_two_slots_one_budget(record: dict[str, Any]) -> None:
    """Handled specially: needs a second slot, not a field edit."""


#: Every invariant, paired with a mutation that must trip it.
INVARIANT_MUTATIONS: Mapping[str, Any] = {
    "submit_attempts_never_exceeds_one": _mutate_submit_twice,
    "task_id_never_cleared": _mutate_clear_task_id,
    "revision_never_decreases": _mutate_revision_rollback,
    "fail_closed_needs_reconciliation": _mutate_unreconciled_exit,
    "no_regression_to_prepared_or_authorized": _mutate_regress,
    "consumed_credits_never_invented": _mutate_invent_credits,
    "record_validates_against_schema": _mutate_break_schema,
    "submit_attempts_never_decreases": _mutate_attempts_decrease,
    "total_submits_equals_unique_authorized_slots":
        _mutate_two_slots_one_budget,
}


def run_invariant_selftest() -> dict[str, Any]:
    """Prove every invariant can FAIL.

    The same rule as the sweep's planted canary and the traceback
    probe's negative controls: a checker that has never been seen to go
    red is not evidence that anything is green. Each invariant gets a
    record mutated specifically to break it, and must be the one that
    fires.

    A green run of this list is what licenses believing the green runs
    everywhere else.
    """
    results: list[dict[str, Any]] = []
    for name, mutate in INVARIANT_MUTATIONS.items():
        before, after = _healthy_pair()
        if name == "total_submits_equals_unique_authorized_slots":
            # Two slots that each submitted once, but only one of them
            # was ever authorized.
            other = dict(after)
            other["slot_id"] = "slot-1"
            records = {"slot-0": after, "slot-1": other}
            report = check_invariants(records, None,
                                      authorized_slot_ids=["slot-0"],
                                      report=InvariantReport(),
                                      step="selftest")
        else:
            mutate(after)
            report = check_invariants({"slot-0": after}, {"slot-0": before},
                                      authorized_slot_ids=["slot-0"],
                                      report=InvariantReport(),
                                      step="selftest")
        fired = sorted({v["invariant"] for v in report.violations})
        results.append({
            "invariant": name,
            "fired": name in fired,
            "also_fired": [f for f in fired if f != name],
            "violation_count": len(report.violations),
        })

    # And the control in the other direction: a healthy record trips
    # nothing. A checker that fires on everything is as useless as one
    # that fires on nothing.
    healthy_before, healthy_after = _healthy_pair()
    healthy = check_invariants({"slot-0": healthy_after},
                               {"slot-0": healthy_before},
                               authorized_slot_ids=["slot-0"],
                               report=InvariantReport(), step="selftest")
    return {
        "what": "every invariant, shown failing on a record mutated to "
                "break it, and shown silent on a healthy one",
        "why": "a checker that has never been observed to go red is not "
               "evidence that anything is green",
        "cases": results,
        "all_invariants_can_fail": all(c["fired"] for c in results),
        "healthy_record_trips_nothing": healthy.ok,
        "healthy_record_violations": healthy.violations,
        "invariants_covered": len(INVARIANT_MUTATIONS),
        "invariants_declared": len(INVARIANT_NAMES),
        "coverage_complete": set(INVARIANT_MUTATIONS) == set(INVARIANT_NAMES),
    }


def shrink_counterexample(seed: int, *, slots: int, steps: int
                          ) -> dict[str, Any]:
    """Find the smallest ``(slots, steps)`` that still fails.

    Hand-written because the brief forbids adding ``hypothesis``, and
    because for a seeded walk the honest shrink is over the two
    parameters that reproduce it — not over an op list that a different
    ``Random`` draw would not produce anyway.
    """
    best = {"seed": seed, "slots": slots, "steps": steps}
    for candidate_steps in range(1, steps):
        result = run_property_case(seed, slots=slots, steps=candidate_steps)
        if result["verdict"] == "VIOLATED":
            best["steps"] = candidate_steps
            break
    for candidate_slots in range(1, slots):
        result = run_property_case(seed, slots=candidate_slots,
                                   steps=best["steps"])
        if result["verdict"] == "VIOLATED":
            best["slots"] = candidate_slots
            break
    return best


def run_property_campaign(seeds: Sequence[int], *, slots: int = 3,
                          steps: int = 60) -> dict[str, Any]:
    selftest = run_invariant_selftest()
    cases: list[dict[str, Any]] = []
    counterexamples: list[dict[str, Any]] = []
    total_checks = 0
    for seed in seeds:
        result = run_property_case(seed, slots=slots, steps=steps)
        total_checks += result["checks_performed"]
        cases.append({k: v for k, v in result.items() if k != "trace"})
        if result["verdict"] == "VIOLATED":
            counterexamples.append({
                "seed": seed,
                "violations": result["violations"][:20],
                "shrunk": shrink_counterexample(seed, slots=slots,
                                                steps=steps),
                "trace": result["trace"],
            })
    return {
        "what": "seeded random operation sequences over N slots, with every "
                "invariant re-checked after every step",
        "chaos_version": CHAOS_VERSION,
        "operations": list(OPERATIONS),
        "invariants": list(INVARIANT_NAMES),
        "seeds": list(seeds),
        "slots_per_case": slots,
        "steps_per_case": steps,
        "cases": cases,
        "total_invariant_checks": total_checks,
        "counterexamples": counterexamples,
        "invariant_selftest": selftest,
        "verdict": ("HOLDS" if (not counterexamples
                                and selftest["all_invariants_can_fail"]
                                and selftest["healthy_record_trips_nothing"])
                    else "VIOLATED"),
        "approves": "NOTHING.",
    }


# =====================================================================
# 9. The chaos campaign — instrument one, end to end
# =====================================================================


def run_chaos_campaign(root: Path, *, seed: int, rate: float,
                       slots: int = 4, canary_key: str = DEFAULT_CANARY_KEY,
                       canary_sig: str = DEFAULT_CANARY_SIG,
                       reconcile: bool = True,
                       scripted: Mapping[str, Sequence[str]] | None = None
                       ) -> dict[str, Any]:
    """Run a whole campaign against the chaos server and count POSTs."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    campaign_id = f"chaos-{seed % 100000}"
    plan = FaultPlan(seed=seed, rate=rate, script=dict(scripted or {}))
    server = ChaosServer(plan, asset_signature=canary_sig,
                         polls_before_success=1).start()
    try:
        driver = ChaosDriver(base_url=server.base_url,
                             api_key=Secret(canary_key, label="api-key"),
                             timeout=1.0)
        config = CampaignConfig(campaign_id=campaign_id, batch_limit=slots)
        ledger = ReferenceLedger(root / "ledger", config)
        authorization = make_authorization(campaign_id, max_tasks=slots)
        slot_objects = [make_slot(campaign_id, f"slot-{i}", seed=1000 + i)
                        for i in range(slots)]

        outcomes: list[dict[str, Any]] = []
        report = InvariantReport()
        previous: dict[str, dict[str, Any]] = {}
        authorized: set[str] = set()
        for slot in slot_objects:
            outcome = run_slot(slot, ledger, driver,
                               vault_root=root / "vault",
                               authorization=authorization,
                               reconcile=reconcile)
            authorized.add(slot.slot_id)
            records = ledger.load_all()
            check_invariants(records, previous,
                             authorized_slot_ids=authorized, report=report,
                             step=f"slot:{slot.slot_id}")
            previous = records
            outcomes.append({"slot_id": outcome.slot_id,
                             "final_state": outcome.final_state,
                             "halted": outcome.halted,
                             "reason": outcome.reason,
                             "errors": outcome.errors,
                             "fingerprint": slot.fingerprint()})

        # A second full pass over the SAME slots. This is the "somebody
        # ran the command again" case, and it must cost nothing.
        rerun: list[dict[str, Any]] = []
        for slot in slot_objects:
            outcome = run_slot(slot, ledger, driver,
                               vault_root=root / "vault",
                               authorization=authorization,
                               reconcile=reconcile)
            rerun.append({"slot_id": outcome.slot_id,
                          "final_state": outcome.final_state,
                          "reason": outcome.reason})
            records = ledger.load_all()
            check_invariants(records, previous,
                             authorized_slot_ids=authorized, report=report,
                             step=f"rerun:{slot.slot_id}")
            previous = records

        snapshot = server.snapshot()
        posts = snapshot["submit_posts_by_fingerprint"]
        fingerprints = {s.fingerprint() for s in slot_objects}
        return {
            "campaign_id": campaign_id,
            "seed": seed,
            "failure_rate": rate,
            "slots": slots,
            "unique_authorized_slots": len(fingerprints),
            "submit_posts_by_fingerprint": posts,
            "submit_posts_total": sum(posts.values()),
            "server_side_task_creations":
                snapshot["creations_by_fingerprint"],
            "requests_total": snapshot["requests_total"],
            "faults_injected": _fault_histogram(snapshot["transcript"]),
            "transcript": snapshot["transcript"],
            "outcomes": outcomes,
            "second_pass": rerun,
            "invariants": report.to_dict(),
            "invariant_holds": (report.ok
                                and all(v <= 1 for v in posts.values())
                                and sum(posts.values()) <= len(fingerprints)),
        }
    finally:
        server.stop()


def _fault_histogram(transcript: Sequence[Mapping[str, Any]]
                     ) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in transcript:
        fault = str(row.get("fault") or "-")
        out[fault] = out.get(fault, 0) + 1
    return dict(sorted(out.items()))


# =====================================================================
# 10. Report assembly
# =====================================================================


def build_chaos_report(workdir: Path, *,
                       seeds: Sequence[int] = (11, 22, 33, 44, 55),
                       rates: Sequence[float] = (0.0, 0.3, 0.6, 0.9, 1.0)
                       ) -> dict[str, Any]:
    """Instrument one's report: every injected failure, every POST."""
    workdir = Path(workdir)
    runs: list[dict[str, Any]] = []
    for index, seed in enumerate(seeds):
        rate = rates[index % len(rates)]
        run = run_chaos_campaign(workdir / f"seeded-{seed}", seed=seed,
                                 rate=rate, slots=3)
        runs.append(run)

    # Every fault, at least once, on the submit path, with the invariant
    # asserted for each individually. A histogram over random draws is
    # not coverage: a fault that never came up is a fault nobody tested.
    directed: list[dict[str, Any]] = []
    for fault in SUBMIT_FAULT_POOL:
        run = run_chaos_campaign(
            workdir / f"directed-{fault.lower()}", seed=9000, rate=0.0,
            slots=2, scripted={"submit": [fault, fault]})
        directed.append({
            "fault": fault,
            "submit_posts_by_fingerprint":
                run["submit_posts_by_fingerprint"],
            "server_side_task_creations": run["server_side_task_creations"],
            "outcomes": [{"slot_id": o["slot_id"],
                          "final_state": o["final_state"],
                          "reason": o["reason"]} for o in run["outcomes"]],
            "second_pass": run["second_pass"],
            "invariant_holds": run["invariant_holds"],
            "invariant_violations": run["invariants"]["violations"],
        })

    # The duplicate-submission mode: the harness must prove the LEDGER
    # refuses, not that the server happened to.
    duplicate = _double_submit_probe(workdir / "double-submit")

    # Reconciliation must never conclude anything from silence.
    reconciliation = _reconciliation_probes(workdir / "reconcile")

    # The condition nothing else in this harness reaches: a second
    # terminal. Both arms, always.
    concurrency = concurrency_finding(workdir / "concurrent", rounds=8)

    all_holds = (all(r["invariant_holds"] for r in runs)
                 and all(d["invariant_holds"] for d in directed)
                 and duplicate["ledger_refused"]
                 and reconciliation["all_stayed_fail_closed"]
                 and concurrency["with_lock"]["verdict"] == "HOLDS")
    return {
        "what": "a seeded loopback chaos server, its full request "
                "transcript, and the submit count per candidate slot",
        "chaos_version": CHAOS_VERSION,
        "subject_under_test": subject_under_test(),
        "invariant": "submit_count == number of unique authorized candidate "
                     "slots; never higher",
        "faults_available": sorted(
            v for k, v in vars(Fault).items() if not k.startswith("_")
            and isinstance(v, str)),
        "seeded_runs": runs,
        "directed_runs": directed,
        "double_submit_probe": duplicate,
        "reconciliation_probes": reconciliation,
        "concurrent_double_run": concurrency,
        "open_finding_for_the_lead": concurrency["finding"],
        "totals": {
            "runs": len(runs) + len(directed),
            "requests_recorded": sum(r["requests_total"] for r in runs),
            "max_posts_for_any_slot": max(
                [max(r["submit_posts_by_fingerprint"].values(), default=0)
                 for r in runs]
                + [max(d["submit_posts_by_fingerprint"].values(), default=0)
                   for d in directed], default=0),
        },
        "verdict": "HOLDS" if all_holds else "VIOLATED",
        "approves": "NOTHING.",
    }


def _double_submit_probe(root: Path) -> dict[str, Any]:
    """Submit the same slot twice on purpose and see who says no.

    The server is configured to accept both. If a second POST reaches
    it, the transcript will say so — which is exactly why the ledger,
    and not the server, has to be the thing that refuses.
    """
    root = Path(root)
    campaign_id = "chaos-double"
    server = ChaosServer(FaultPlan(seed=1, rate=0.0),
                         asset_signature=DEFAULT_CANARY_SIG).start()
    try:
        driver = ChaosDriver(base_url=server.base_url,
                             api_key=Secret(DEFAULT_CANARY_KEY,
                                            label="api-key"))
        config = CampaignConfig(campaign_id=campaign_id, batch_limit=4)
        ledger = ReferenceLedger(root / "ledger", config)
        slot = make_slot(campaign_id, "slot-0")
        authorization = make_authorization(campaign_id)
        ledger.prepare(slot)
        ledger.authorize(slot.slot_id, authorization)
        plan = SubmissionPlan(slot=slot, endpoint_key="tasks.create",
                              payload={"seed": slot.seed})
        ledger.begin_submit(slot, plan)
        receipt = driver.submit(plan)
        ledger.transition(slot.slot_id, RemoteState.SUBMITTED,
                          reason="first and only submission",
                          remote_task_id=receipt.remote_task_id,
                          submitted_utc=receipt.submitted_utc)

        refused_reasons: list[str] = []
        second_post_attempted = False
        try:
            ledger.begin_submit(slot, plan)
            second_post_attempted = True
            driver.submit(plan)          # pragma: no cover - must not run
        except SpendRefused as refusal:
            refused_reasons = list(refusal.reasons)

        snapshot = server.snapshot()
        posts = snapshot["submit_posts_by_fingerprint"]
        return {
            "what": "the same authorized slot driven at the submit path "
                    "twice, with a server that would happily take both",
            "ledger_refused": bool(refused_reasons)
                              and not second_post_attempted,
            "refusal_reasons": refused_reasons,
            "second_post_reached_the_server":
                posts.get(slot.fingerprint(), 0) > 1,
            "submit_posts_by_fingerprint": posts,
            "server_side_task_creations":
                snapshot["creations_by_fingerprint"],
        }
    finally:
        server.stop()


def _reconciliation_probes(root: Path) -> dict[str, Any]:
    """Three ways out of the fail-closed state; two must be refused."""
    root = Path(root)
    probes: list[dict[str, Any]] = []
    for name, list_fault in (("list_unavailable_501", Fault.LIST_UNAVAILABLE),
                             ("list_empty_200", Fault.LIST_EMPTY),
                             ("list_populated_200", Fault.OK)):
        case_root = root / name
        campaign_id = "chaos-recon"
        plan = FaultPlan(seed=5, rate=0.0,
                         script={"submit": [Fault.CREATE_THEN_DIE],
                                 "list": [list_fault, list_fault]})
        server = ChaosServer(plan,
                             asset_signature=DEFAULT_CANARY_SIG).start()
        try:
            driver = ChaosDriver(base_url=server.base_url,
                                 api_key=Secret(DEFAULT_CANARY_KEY,
                                                label="api-key"))
            config = CampaignConfig(campaign_id=campaign_id, batch_limit=2)
            ledger = ReferenceLedger(case_root / "ledger", config)
            slot = make_slot(campaign_id, "slot-0")
            authorization = make_authorization(campaign_id)
            first = run_slot(slot, ledger, driver,
                             vault_root=case_root / "vault",
                             authorization=authorization, reconcile=False)
            second = run_slot(slot, ledger, driver,
                              vault_root=case_root / "vault",
                              authorization=authorization, reconcile=True)
            snapshot = server.snapshot()
            posts = snapshot["submit_posts_by_fingerprint"]
            record = ledger.load(slot.slot_id) or {}
            probes.append({
                "probe": name,
                "list_fault": list_fault,
                "state_before_reconcile": first.final_state,
                "state_after_reconcile": second.final_state,
                "final_state": record.get("state"),
                "left_fail_closed": record.get("state") !=
                    RemoteState.SUBMISSION_OUTCOME_UNKNOWN.value,
                "submit_posts_by_fingerprint": posts,
                "post_count": posts.get(slot.fingerprint(), 0),
                "last_error": record.get("last_error"),
            })
        finally:
            server.stop()
    by_name = {p["probe"]: p for p in probes}
    return {
        "what": "the only exit from SUBMISSION_OUTCOME_UNKNOWN, probed "
                "three ways",
        "probes": probes,
        "all_stayed_fail_closed": (
            not by_name["list_unavailable_501"]["left_fail_closed"]
            and not by_name["list_empty_200"]["left_fail_closed"]),
        "populated_list_resolved":
            by_name["list_populated_200"]["left_fail_closed"],
        "no_slot_posted_twice": all(p["post_count"] <= 1 for p in probes),
    }


def subject_under_test() -> dict[str, Any]:
    """Name the thing being attacked, and its digest. Every report
    carries this: a chaos result that does not say what it was run
    against is not evidence."""
    source = Path(__file__).resolve()
    return {
        "ledger_implementation":
            "tools.af.chaos.ReferenceLedger (LANE F's own reference "
            "subject, built only from the frozen seam)",
        "why_not_the_real_ledger":
            "factory/generation/ledger.py is owned by lane afgen-c1-ledger "
            "and does not exist at this lane's base commit "
            "(628d7d3). Every verdict here is a verdict about the "
            "reference subject. At integration the Lead binds the real "
            "ledger behind tools.af.chaos.LedgerLike and re-runs these "
            "instruments unchanged.",
        "driver": "tools.af.chaos.ChaosDriver over loopback HTTP",
        "frozen_seam": {
            "remote_contract_version": REMOTE_CONTRACT_VERSION,
            "ledger_record_version": LEDGER_RECORD_VERSION,
            "remote_contract_sha256": _file_sha(
                REPO_ROOT / "factory" / "generation" / "remote_contract.py"),
            "netguard_sha256": _file_sha(
                REPO_ROOT / "factory" / "generation" / "netguard.py"),
            "ledger_schema_sha256": _file_sha(LEDGER_SCHEMA_PATH),
        },
        "chaos_sha256": _file_sha(source),
        "factory_commit": factory_commit(),
    }


def _file_sha(path: Path) -> str:
    import hashlib

    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return "UNKNOWN"


def build_secret_sweep(workdir: Path, *, canary_key: str = DEFAULT_CANARY_KEY,
                       canary_sig: str = DEFAULT_CANARY_SIG
                       ) -> dict[str, Any]:
    """Instrument three's report.

    Runs a real campaign so there are real bytes to sweep — ledger
    records, downloaded assets, `.part` leftovers, logs — then walks all
    of them. A positive control is run first: a decoy file containing
    both canaries, which the sweep MUST find. A sweep that cannot find a
    planted canary has proved nothing about the ones it did not find.
    """
    workdir = Path(workdir)
    produced = workdir / "produced"
    if produced.exists():
        shutil.rmtree(produced)
    produced.mkdir(parents=True, exist_ok=True)

    run = run_chaos_campaign(produced, seed=777, rate=0.5, slots=3,
                             canary_key=canary_key, canary_sig=canary_sig)
    # A directed run whose downloads are guaranteed to fail half-written,
    # so there are genuinely `.part` leftovers to sweep. A random rate
    # might not produce one, and "we found no leak in the temp files we
    # did not create" is the vacuous pass this instrument exists to
    # avoid.
    partial = run_chaos_campaign(
        produced / "partial-downloads", seed=778, rate=0.0, slots=2,
        canary_key=canary_key, canary_sig=canary_sig,
        scripted={"download": [Fault.TRUNCATED_BODY, Fault.TRUNCATED_BODY,
                               Fault.TRUNCATED_BODY, Fault.TRUNCATED_BODY]})
    # Everything the run said, written down, so the report and the
    # transcript are themselves swept.
    (produced / "transcript.json").write_text(
        json.dumps(run["transcript"], indent=2), encoding="utf-8")
    (produced / "outcomes.json").write_text(
        json.dumps(run["outcomes"] + partial["outcomes"], indent=2),
        encoding="utf-8")
    # A deliberate failure, logged the way a careless implementation
    # would log one.
    probe = traceback_leak_probe(canary_key)
    (produced / "traceback.log").write_text(
        json.dumps(probe, indent=2), encoding="utf-8")
    transport_probe = transport_traceback_probe(canary_key)
    (produced / "transport-traceback.log").write_text(
        json.dumps(transport_probe, indent=2), encoding="utf-8")

    canaries = {"api_key": canary_key, "signed_url_signature": canary_sig}

    control_dir = workdir / "positive-control"
    if control_dir.exists():
        shutil.rmtree(control_dir)
    control_dir.mkdir(parents=True, exist_ok=True)
    (control_dir / "decoy.txt").write_text(
        f"leaked key {canary_key} and url ?sig={canary_sig}",
        encoding="utf-8")
    (control_dir / "decoy.bin").write_bytes(
        b"\x00\x01" + canary_key.encode("utf-8") + b"\xff")
    control = sweep_tree([control_dir], canaries)

    real = sweep_tree([produced], canaries)
    # And the temp directory: a leak into %TEMP% is still a leak.
    temp_root = Path(tempfile.gettempdir())
    temp_candidates = sorted(
        p for p in temp_root.glob("afgen-chaos-*") if p.exists())
    temp_sweep = sweep_tree(temp_candidates, canaries) if temp_candidates \
        else {"scanned_files": 0, "hits": [], "hit_count": 0,
              "note": "no afgen-chaos-* temp directories survived the run, "
                      "which is itself the desired outcome",
              "roots": [str(temp_root)]}

    reveal = audit_reveal_call_sites([
        REPO_ROOT / "tools" / "af" / "chaos.py",
        REPO_ROOT / "factory" / "generation" / "providers" / "fixture",
        REPO_ROOT / "factory" / "generation" / "providers" / "hunyuan",
    ])

    part_files = sorted(str(p) for p in produced.rglob("*.part"))

    return {
        "what": "an adversarial scan over every byte the system produced, "
                "for an injected key and an injected signed-URL signature",
        "chaos_version": CHAOS_VERSION,
        "subject_under_test": subject_under_test(),
        "canaries": {"api_key_length": len(canary_key),
                     "api_key_fingerprint":
                         Secret(canary_key).fingerprint(),
                     "signed_url_signature_length": len(canary_sig)},
        "positive_control": {
            "why": "a sweep that cannot find a canary it planted itself "
                   "proves nothing about the ones it did not find",
            "scanned_files": control["scanned_files"],
            "scanned_bytes": control["scanned_bytes"],
            "hit_count": control["hit_count"],
            "control_passed": control["hit_count"] >= 3,
        },
        "produced_tree": {k: v for k, v in real.items() if k != "hits"},
        "produced_tree_hits": real["hits"],
        "temp_tree": {k: v for k, v in temp_sweep.items() if k != "hits"},
        "temp_tree_hits": temp_sweep.get("hits", []),
        "part_files_left_behind": part_files,
        "part_files_count": len(part_files),
        "part_files_were_produced_on_purpose": (
            "a directed run forces every download to arrive half-written, "
            "so the sweep has real `.part` leftovers to walk rather than "
            "passing because nothing failed"),
        "traceback_probe": probe,
        "transport_traceback_probe": transport_probe,
        "reveal_audit": reveal,
        "reveal_rule": "exactly one Secret.reveal() call site per REMOTE "
                       "provider package, at the point the Authorization "
                       "header is built. RedactedUrl.reveal() sites are "
                       "counted and listed separately, because a download "
                       "implementation must unwrap the URL to fetch it. "
                       "tools/af/chaos.py is this lane's stand-in transport "
                       "and is held to the same rule.",
        "chaos_secret_reveal_sites": next(
            (p["secret_sites"] for p in reveal["packages"]
             if p["package"].endswith("chaos.py")), None),
        "chaos_url_reveal_sites": next(
            (p["url_sites"] for p in reveal["packages"]
             if p["package"].endswith("chaos.py")), None),
        "verdict": (
            "CLEAN" if (real["hit_count"] == 0
                        and temp_sweep.get("hit_count", 0) == 0
                        and probe["clean"]
                        and probe["probe_is_capable"]
                        and control["hit_count"] >= 3
                        and transport_probe.get("clean") is not False
                        and real["scanned_files"] > 0)
            else "LEAKED_OR_VACUOUS"),
        "approves": "NOTHING.",
    }


# =====================================================================
# 11. CLI
# =====================================================================


def _cmd_run_slot(args: argparse.Namespace) -> int:
    """The child process of the kill harness. One slot, resumable."""
    root = Path(args.root)
    markers = root / "markers"
    campaign_id = args.campaign_id
    config = CampaignConfig(campaign_id=campaign_id, batch_limit=4)
    ledger = ReferenceLedger(root / "ledger", config,
                             lock_enabled=not args.no_submit_lock)
    driver = ChaosDriver(base_url=args.base_url,
                         api_key=Secret(os.environ.get(
                             "AFGEN_CHAOS_API_KEY", "missing"),
                             label="api-key"),
                         timeout=float(args.timeout))
    slot = make_slot(campaign_id, args.slot_id)
    authorization = make_authorization(campaign_id)
    if args.barrier:
        # Wait to be released, so two children genuinely overlap rather
        # than being serialised by process-start jitter.
        barrier = Path(args.barrier)
        deadline = time.monotonic() + 60
        while not barrier.is_file() and time.monotonic() < deadline:
            time.sleep(0.005)
    checkpointer = Checkpointer(markers, args.kill_at)
    outcome = run_slot(slot, ledger, driver, vault_root=root / "vault",
                       authorization=authorization,
                       checkpointer=checkpointer,
                       reconcile=bool(args.reconcile))
    print(json.dumps({"slot_id": outcome.slot_id,
                      "final_state": outcome.final_state,
                      "halted": outcome.halted,
                      "reason": outcome.reason,
                      "errors": outcome.errors}))
    return 0


def _cmd_guard(args: argparse.Namespace) -> int:
    """Print the egress guard's verdict for this process, with the
    diagnostics needed to tell WHICH copy of the guard answered."""
    print(json.dumps(_egress_evidence(args.host), indent=2))
    return 0


def _egress_evidence(host: str) -> dict[str, Any]:
    """The guard's verdict plus the provenance of the guard itself.

    ``netguard.guard_report`` reports ``in_worktree`` for the netguard
    module that ANSWERED. If an editable install or a ``PYTHONPATH``
    entry made the MAIN repo's copy answer, the report would say
    ``false`` while the lane really is in a worktree — a true statement
    about the wrong file. So the evidence records the resolved path of
    the module that was actually imported, and this lane's own view of
    where it is running, and refuses to let the two disagree silently.
    """
    guard = netguard.guard_report(host, allowed_hosts=(host,))
    guard["lane"] = "afgen-c1-chaos"
    guard["loopback_check"] = netguard.guard_report("127.0.0.1")
    guard["note"] = (
        "the guarded host is a deliberately invalid example name: this lane "
        "never resolves, addresses or names a real provider endpoint. The "
        "loopback_check block shows the same guard permitting the mock "
        "server the whole lane runs against.")
    module_file = Path(netguard.__file__).resolve()
    guard["netguard_module_file"] = str(module_file)
    guard["netguard_is_this_worktrees_copy"] = (
        module_file == (REPO_ROOT / "factory" / "generation"
                        / "netguard.py").resolve())
    guard["chaos_module_file"] = str(Path(__file__).resolve())
    guard["chaos_repo_root"] = str(REPO_ROOT)
    guard["chaos_thinks_it_is_in_a_worktree"] = \
        netguard.WORKTREE_DIR_NAME in REPO_ROOT.resolve().parts
    guard["sys_path_head"] = sys.path[:5]
    guard["in_worktree_agrees_with_this_lane"] = (
        bool(guard["in_worktree"]) ==
        bool(guard["chaos_thinks_it_is_in_a_worktree"]))
    return guard


def _cmd_report(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scratch = Path(args.scratch) if args.scratch else \
        Path(tempfile.mkdtemp(prefix="afgen-chaos-report-"))
    scratch.mkdir(parents=True, exist_ok=True)

    written: list[str] = []

    chaos = build_chaos_report(scratch / "chaos")
    _write_report(out / "chaos_report.json", chaos)
    written.append("chaos_report.json")

    killresume = run_kill_resume(scratch / "killresume")
    _write_report(out / "killresume_report.json", killresume)
    written.append("killresume_report.json")

    sweep = build_secret_sweep(scratch / "sweep")
    _write_report(out / "secret_sweep.json", sweep)
    written.append("secret_sweep.json")

    prop = run_property_campaign(
        [int(s) for s in args.property_seeds.split(",")],
        slots=args.property_slots, steps=args.property_steps)
    prop["subject_under_test"] = subject_under_test()
    _write_report(out / "property_report.json", prop)
    written.append("property_report.json")

    guard = _egress_evidence("api.example-provider.invalid")
    _write_report(out / "egress_guard.json", guard)
    written.append("egress_guard.json")

    print(json.dumps({"written": written, "out": str(out),
                      "chaos_verdict": chaos["verdict"],
                      "killresume_verdict": killresume["verdict"],
                      "sweep_verdict": sweep["verdict"],
                      "property_verdict": prop["verdict"]}, indent=2))
    return 0


def _write_report(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # LF, always: a broker digest that moves because git rewrote a line
    # ending is a false alarm nobody needs twice.
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.write_bytes(text.encode("utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="chaos", description="AF-C1 lane F chaos instruments")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run-slot", help="drive one slot (child process)")
    run_p.add_argument("--root", required=True)
    run_p.add_argument("--base-url", required=True)
    run_p.add_argument("--campaign-id", default="chaos-kill")
    run_p.add_argument("--slot-id", default="slot-0")
    run_p.add_argument("--kill-at", default=None, choices=list(CHECKPOINTS))
    run_p.add_argument("--reconcile", action="store_true")
    run_p.add_argument("--barrier", default=None,
                       help="wait for this file to exist before running; "
                            "used to make two children overlap")
    run_p.add_argument("--no-submit-lock", action="store_true",
                       help="DELIBERATELY UNSAFE. Runs without the "
                            "cross-process submit lock, to reproduce the "
                            "double-payment finding.")
    run_p.add_argument("--timeout", default=1.0, type=float)
    run_p.set_defaults(func=_cmd_run_slot)

    rep_p = sub.add_parser("report", help="write all four lane reports")
    rep_p.add_argument("--out", required=True)
    rep_p.add_argument("--scratch", default=None)
    rep_p.add_argument("--property-seeds",
                       default="1,2,3,5,8,13,21,34,55,89")
    rep_p.add_argument("--property-slots", type=int, default=3)
    rep_p.add_argument("--property-steps", type=int, default=80)
    rep_p.set_defaults(func=_cmd_report)

    guard_p = sub.add_parser("guard", help="print the egress guard verdict")
    guard_p.add_argument("--host", default="api.example-provider.invalid")
    guard_p.set_defaults(func=_cmd_guard)

    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
