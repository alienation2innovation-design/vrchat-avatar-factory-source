"""AF-C1 — the one command that runs a generation campaign.

    af-meshy.cmd preflight <campaign>                    LIVE-0. free.
    af-meshy.cmd refs      <campaign>                    build + sheet. free.
    af-meshy.cmd run       <campaign> --dry-run          submits nothing
    af-meshy.cmd run       <campaign> --confirm-spend T  THE paid path
    af-meshy.cmd resume    <campaign>                    free, always
    af-meshy.cmd status    <campaign>
    af-meshy.cmd report    <campaign>
    af-meshy.cmd live1     <campaign> --confirm-spend T  alias for run

ONE COMMAND. Not several terminals, not several confirmations. An
operator who has to run four commands in the right order to spend money
safely will one day run three.

This file lives OUTSIDE ``factory/`` and may therefore name a provider.
That asymmetry is the whole design: ``factory/`` is scanned for vendor
names and stays neutral, the campaign file chooses the generator, and
this launcher is allowed to know which launcher it is.

WHAT MAKES A SECOND PAID SUBMISSION IMPOSSIBLE HERE
-----------------------------------------------------

Four things, and none of them is a comment:

1. ``resume`` and ``--dry-run`` are the SAME code path as ``run`` with
   ``allow_submit=False``. "Resume never costs a credit" is therefore
   structural, not promised: the submit branch is unreachable.
2. The durable slot record is written and flushed to disk with
   ``submit_attempts = 1`` **before** the socket is opened. A machine
   that loses power mid-POST comes back knowing it may have paid.
3. ``remote_contract.submit_refusals`` is consulted for every slot and
   an empty list is the only thing that authorises spending. This file
   adds refusals; it never removes one.
4. The egress guard is asked BEFORE the state moves to ``SUBMITTING``,
   not after. A guard that fires once the record already says "we may
   have paid" has poisoned a slot to prevent a call it could have
   refused for free.

WHAT THIS FILE DELIBERATELY DOES NOT OWN
------------------------------------------

The vendor transport (lane A), the durable ledger (lane B), the vault
(lane D) and the textured review (lane E). Each is reached through a
named handoff that records ``UNAVAILABLE`` when the lane has not landed
— never a stub that pretends the work happened. Until they land this
command drives the committed ``fixture`` provider through
:class:`LocalProviderDriver`, which is not a mock: it is the real
committed provider, adapted to the remote seam.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]

# Put THIS checkout's `factory/` first, unconditionally. A conditional
# `if not in sys.path: insert` is not enough and the failure is silent:
# PYTHONPATH here carries both the main repo and a worktree, so when a
# script runs (sys.path[0] is the SCRIPT's directory, not the cwd) the
# main repo wins and the launcher drives somebody else's code while
# reporting on its own. A launcher must run the code it ships with.
_ON_PATH = str(REPO_ROOT)
while _ON_PATH in sys.path:
    sys.path.remove(_ON_PATH)
sys.path.insert(0, _ON_PATH)

from factory.generation import campaign_refs as REFS          # noqa: E402
from factory import source_authority                          # noqa: E402
from factory.gitenv import git_env                            # noqa: E402
from factory.generation import netguard                       # noqa: E402
# The driver's TYPED refusals. Imported so the runner can tell a
# complete no-task rejection from an outcome nobody knows -- they are
# different facts and must not share a state.
from factory.generation.providers.meshy.provider import (   # noqa: E402
    SubmitRejected as _SubmitRejected,
)
from factory.generation import remote_contract as RC          # noqa: E402
from factory.generation.remote_contract import (              # noqa: E402
    CandidateSlot,
    Disposition,
    RemoteState,
    RequestPhase,
    SpendAuthorization,
    SpendRefused,
    SubmissionPlan,
    SubmissionReceipt,
    RemoteTaskSnapshot,
    DownloadItem,
    PreflightReport,
    RedactedUrl,
    check_transition,
    classify_http,
)

CAMPAIGN_CLI_VERSION = "afgen-campaign-cli-0.1.0"

#: Exit codes, matching the factory CLI's contract exactly.
EXIT_OK = 0
EXIT_REFUSED = 1
EXIT_USAGE = 2

#: A campaign id an operator is likely to type instead of the full one.
#: Aliases live here rather than in ``factory/`` for the same reason the
#: provider name does: this file is allowed to know them.
CAMPAIGN_ALIASES: Mapping[str, str] = {
    "lord-zyvrax": "beeruz-meshy-7-live1",
    # The campaign ID keeps its original spelling on purpose: it is a
    # key in the durable spend ledger, and renaming it would orphan
    # every recorded slot. The old alias still resolves so that
    # campaign records written before the rename remain reachable.
    "lord-beeruz": "beeruz-meshy-7-live1",
    "live1": "beeruz-meshy-7-live1",
}

#: The host named in ``egress_guard.json``. A placeholder on purpose:
#: the real endpoint is lane A's knowledge, and the fact being recorded
#: is that this process may not reach ANY non-loopback host.
GUARD_PROBE_HOST = "provider.example.invalid"

_TERMINAL_BAD = frozenset({
    RemoteState.FAILED_REMOTE, RemoteState.FAILED_LOCAL,
    RemoteState.CANCELLED_REMOTE, RemoteState.REFUSED,
    RemoteState.ASSETS_EXPIRED, RemoteState.SUBMISSION_OUTCOME_UNKNOWN,
})

#: In flight at the vendor. Counted against ``limits.max_concurrent``.
_IN_FLIGHT = frozenset({
    RemoteState.SUBMITTING, RemoteState.SUBMITTED, RemoteState.PENDING,
    RemoteState.IN_PROGRESS,
})


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _stdout_utf8() -> None:
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def factory_commit(root: Path) -> str:
    """The commit this run was driven by. UNKNOWN is spelled UNKNOWN."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(root),
                             capture_output=True, text=True, timeout=20,
                             env=git_env())
    except (OSError, subprocess.SubprocessError):
        return "UNKNOWN"
    value = (out.stdout or "").strip()
    return value if out.returncode == 0 and value else "UNKNOWN"


# ---------------------------------------------------------------------
# Durable slot state
# ---------------------------------------------------------------------


class LedgerRefused(Exception):
    """A durable-state operation that must not proceed."""


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write, flush, fsync, replace. In that order, every time.

    ``os.replace`` is atomic on Windows and POSIX alike. Without the
    fsync the rename can land before the bytes do, which on a power cut
    produces an empty record where a record saying "we may have paid"
    should be.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    body = (json.dumps(payload, indent=2, sort_keys=True,
                       ensure_ascii=False) + "\n").encode("utf-8")
    with open(tmp, "wb") as handle:
        handle.write(body)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


class SlotStore:
    """Durable per-slot records, shaped to ``ledger-record-0.1.0``.

    THIS IS THE SEAM LANE B FILLS. It is written to the committed
    schema rather than to a convenient private shape precisely so that
    integrating the real ledger is a swap of the writer and not a
    reshape of the data. Every field this file sets is a field the
    schema already declares.

    It is a real durable store, not a placeholder: atomic writes, a
    monotonic revision, and a refusal to lower a revision or to clear a
    task id — because clearing a task id is the same act as
    authorising a second payment.
    """

    def __init__(self, root: Path, campaign_id: str) -> None:
        self.root = Path(root)
        self.campaign_id = campaign_id
        self.slots_dir = self.root / "slots"

    def path(self, slot_id: str) -> Path:
        return self.slots_dir / f"{slot_id}.json"

    def read(self, slot_id: str) -> dict | None:
        path = self.path(slot_id)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def all_records(self) -> list[dict]:
        """Every readable slot record. UNREADABLE ONES ARE DROPPED.

        Lenient on purpose, for display. Anything that ENFORCES A CAP
        must use `unreadable_records()` first -- see `submitted_count`.
        """
        if not self.slots_dir.is_dir():
            return []
        out = []
        for path in sorted(self.slots_dir.glob("*.json")):
            with contextlib.suppress(json.JSONDecodeError, OSError):
                out.append(json.loads(path.read_text(encoding="utf-8")))
        return out

    def unreadable_records(self) -> list[str]:
        """Slot files on disk that could not be read. Named, not hidden."""
        if not self.slots_dir.is_dir():
            return []
        bad = []
        for path in sorted(self.slots_dir.glob("*.json")):
            try:
                json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                bad.append(f"{path.name}: {type(exc).__name__}: {exc}")
        return bad

    def submitted_count(self) -> int:
        """How many slots in this campaign have ever been submitted.

        Read from disk, across processes and across reboots. This is
        what ``batch_limit`` is compared against, and computing it from
        anything held in memory would make a limit that survives a
        crash into a limit that does not.

        FAILS CLOSED ON AN UNREADABLE RECORD. `all_records` suppresses
        a corrupt slot file, which is right for display and wrong here:
        a record this cannot read is a submission this cannot count, so
        a corrupt row silently LOWERS the number that `batch_limit` and
        the credit ceiling are compared against. The failure direction
        has to be towards refusing to spend.
        """
        unreadable = self.unreadable_records()
        if unreadable:
            raise SpendRefused(
                ["cannot count prior submissions: "
                 + "; ".join(unreadable),
                 "a slot record that cannot be read is a submission that "
                 "cannot be counted, and an undercount weakens every cap "
                 "compared against it. Repair or remove the file; this "
                 "refuses rather than guessing low."])
        return sum(1 for r in self.all_records()
                   if int(r.get("submit_attempts") or 0) >= 1)

    def in_flight_count(self) -> int:
        total = 0
        for record in self.all_records():
            with contextlib.suppress(ValueError):
                if RemoteState(record.get("state")) in _IN_FLIGHT:
                    total += 1
        return total

    def write(self, record: Mapping[str, Any]) -> dict:
        record = dict(record)
        missing = [k for k in ("slot_id", "revision", "state")
                   if k not in record]
        if missing:
            raise LedgerRefused(
                f"refusing to write a slot record missing {missing}; a "
                f"record that cannot be identified or ordered is worse "
                f"than no record")
        existing = self.read(record["slot_id"])
        if existing is not None:
            if int(record["revision"]) < int(existing.get("revision", 0)):
                raise LedgerRefused(
                    f"slot {record['slot_id']!r}: refusing to write revision "
                    f"{record['revision']} over {existing.get('revision')}; a "
                    f"lower revision is a rolled-back write")
            if existing.get("remote_task_id") and not record.get(
                    "remote_task_id"):
                raise LedgerRefused(
                    f"slot {record['slot_id']!r}: refusing to clear remote "
                    f"task id {existing['remote_task_id']!r}. Clearing it is "
                    f"the same act as authorising a second payment")
        record["updated_utc"] = utc_now()
        _atomic_write_json(self.path(record["slot_id"]), record)
        return record

    def transition(self, record: Mapping[str, Any], new: RemoteState, *,
                   reason: str = "", reconciled: bool = False,
                   **updates: Any) -> dict:
        """Move a slot, through the frozen table, and flush.

        The transition is checked by ``remote_contract.check_transition``
        and never by a condition written here. A state machine with two
        implementations has none.
        """
        current = RemoteState(record["state"])
        check_transition(current, new, reconciled=reconciled)
        out = dict(record)
        out.update(updates)
        out["state"] = new.value
        out["revision"] = int(record.get("revision", 0)) + 1
        entry: dict[str, Any] = {"state": new.value, "at_utc": utc_now()}
        if reason:
            entry["reason"] = reason
        if reconciled:
            entry["reconciled"] = True
        out["state_history"] = list(record.get("state_history", [])) + [entry]
        return self.write(out)


def new_record(*, slot: CandidateSlot, ordered_view_ids: Sequence[str],
               excluded: Sequence[str], commit: str, docs_version: str,
               projected_credits: int | None, plan_context: str,
               note: str, policy_id_verbatim: str | None = None) -> dict:
    now = utc_now()
    return {
        "record_version": RC.LEDGER_RECORD_VERSION,
        "contract_version": RC.REMOTE_CONTRACT_VERSION,
        "revision": 0,
        "campaign_id": slot.campaign_id,
        "slot_id": slot.slot_id,
        "provider": slot.provider,
        "state": RemoteState.PREPARED.value,
        "state_history": [{"state": RemoteState.PREPARED.value,
                           "at_utc": now,
                           "reason": "slot prepared; nothing sent, nothing "
                                     "spent"}],
        "request_fingerprint": slot.fingerprint(),
        "idempotency_key": slot.fingerprint(),
        "submit_attempts": 0,
        # The VERBATIM campaign value. The ledger schema allows any
        # non-empty string here; only CandidateSlot narrows it, so the
        # record keeps what the operator actually wrote.
        "policy_id": str(policy_id_verbatim or slot.policy_id),
        "policy_version": slot.policy_version,
        "policy_digest": slot.policy_digest,
        "reference_pack_digest": slot.reference_pack_digest,
        "ordered_view_ids": list(ordered_view_ids),
        "ordered_view_digests": list(slot.ordered_view_digests),
        "excluded_view_digests": list(excluded),
        "subject": slot.subject,
        "mode": slot.mode,
        "seed": int(slot.seed),
        "remote_task_id": None,
        "submitted_utc": None,
        "consumed_credits": None,
        "projected_credits": projected_credits,
        "poll_attempts": 0,
        "download_attempts": 0,
        "downloads": [],
        "vault_dir": None,
        "provenance_path": None,
        "review_dir": None,
        "spend_authorization": None,
        "api_key_fingerprint": None,
        "plan_context": plan_context,
        "created_utc": now,
        "updated_utc": now,
        "factory_commit": commit,
        "docs_version": docs_version,
        "notes": note,
    }


# ---------------------------------------------------------------------
# The campaign lock
# ---------------------------------------------------------------------


class LockRefused(Exception):
    pass


class CampaignLock:
    """One orchestrator per campaign at a time.

    THIS LOCK IS NOT THE MONEY GUARD, and saying so here is deliberate.
    The money guard is the durable slot record plus
    ``submit_refusals``: those work across reboots, across machines and
    across a process that was killed with its lock still held. The lock
    exists to stop two orchestrators interleaving polls and writes, and
    it fails closed.

    A lock whose owning process is gone is reclaimed and the reclaim is
    recorded, because a crashed run must not leave ``resume`` — the
    free, always-safe command — refusing forever. Pid reuse is real, so
    reclaiming records what it took over rather than deleting it
    quietly, and ``--break-lock`` exists for the case where a human
    knows better than the liveness check.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.held = False
        self.reclaimed: dict | None = None

    @staticmethod
    def _alive(pid: int) -> bool:
        if pid <= 0:
            return False
        if os.name == "nt":
            out = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                capture_output=True, text=True)
            return str(pid) in (out.stdout or "")
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True

    def acquire(self, *, force: bool = False) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"pid": os.getpid(), "acquired_utc": utc_now(),
                   "host": os.environ.get("COMPUTERNAME")
                   or os.environ.get("HOSTNAME") or "UNKNOWN",
                   "argv": sys.argv[1:]}
        try:
            fd = os.open(str(self.path),
                         os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            owner = {}
            with contextlib.suppress(Exception):
                owner = json.loads(self.path.read_text(encoding="utf-8"))
            pid = int(owner.get("pid") or 0)
            if not force and self._alive(pid):
                raise LockRefused(
                    f"campaign lock {self.path} is held by live pid {pid} "
                    f"since {owner.get('acquired_utc')}. Another orchestrator "
                    f"is running this campaign. Nothing was sent.") from None
            self.reclaimed = dict(owner)
            self.reclaimed["reclaimed_because"] = (
                "operator passed --break-lock" if force
                else f"the owning pid {pid} is no longer running")
            payload["reclaimed_from"] = self.reclaimed
            _atomic_write_json(self.path, payload)
            self.held = True
            return
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        self.held = True

    def release(self) -> None:
        if self.held:
            with contextlib.suppress(OSError):
                self.path.unlink()
            self.held = False

    def __enter__(self) -> "CampaignLock":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


# ---------------------------------------------------------------------
# Drivers
# ---------------------------------------------------------------------


class DriverRefused(Exception):
    """No usable driver, and the reason names the decision to make."""


NO_FALLBACK = (
    'To use a different provider, re-run with --provider <name> '
    '--reason "<why>"; that reason is recorded in provenance.')


class LocalProviderDriver:
    """The committed local provider, adapted to the remote seam.

    This is NOT a mock and NOT a stub. ``registry.create(name)`` builds
    the real committed provider; this class stands where the hosted
    vendor stands and answers the six ``RemoteDriver`` questions about
    it. A generation that reaches ``SUCCEEDED_REMOTE`` through this
    driver went through the same state machine, the same durable
    record, the same fingerprint and the same ``submit_refusals`` gate
    as a paid one.

    ``api_host`` is ``None``, and that is a load-bearing DECLARATION
    rather than an omission: this driver opens no socket, so the
    orchestrator records the egress pre-check as SKIPPED rather than
    pretending a loopback host was cleared.

    The word DECLARATION matters. `_declared_api_host` distinguishes
    this deliberate ``None`` from an object that never carried the
    attribute at all; the second says nothing about sockets, and the
    orchestrator used to report both as "this driver opens no socket".

    At integration the Lead replaces this with the registry's real
    ``RemoteDriver``. Nothing else in this file changes.
    """

    api_host: str | None = None
    allowed_hosts: tuple[str, ...] = ()

    def __init__(self, provider_name: str, staging: Path, *,
                 docs_version: str = "UNKNOWN") -> None:
        from factory.generation import registry              # noqa: PLC0415

        self.provider_name = provider_name
        self.provider = registry.create(provider_name)
        self.staging = Path(staging)
        self.staging.mkdir(parents=True, exist_ok=True)
        self.docs_version = docs_version

    # -- policy ---------------------------------------------------------

    def resolve_policy(self, policy_id: str,
                       overrides: Mapping[str, Any]) -> dict:
        """A policy synthesised from the provider's DECLARED capabilities.

        This driver carries no policy catalogue, so it builds one from
        what the provider says about itself and labels it
        ``SYNTHESIZED_FROM_CAPABILITIES``. That label is not decoration:
        lane A's provider carries real, versioned policies, its digest
        will differ, and a differing policy digest is a differing
        fingerprint — which is correct, because a different policy IS a
        different request.
        """
        caps = self.provider.capabilities()
        body = {
            "policy_id": policy_id,
            "provider": self.provider_name,
            "provider_version": getattr(self.provider, "version", "UNKNOWN"),
            "modes": sorted(m.value for m in caps.modes),
            "subjects": sorted(s.value for s in caps.subjects),
            "max_candidates": caps.max_candidates,
            "produces_uv": caps.produces_uv,
            "produces_texture": caps.produces_texture,
            "overrides": dict(overrides or {}),
        }
        return {
            "policy_id": policy_id,
            "policy_version": "local-capability-policy-0.1.0",
            "body": body,
            "source": "SYNTHESIZED_FROM_CAPABILITIES",
            "source_note": (
                "this driver carries no policy catalogue; the policy was "
                "derived from the provider's declared capabilities and is "
                "labelled as such. A hosted provider supplies the real, "
                "versioned policy and the digest will change"),
        }

    # -- the six ---------------------------------------------------------

    def preflight(self) -> PreflightReport:
        mesh = getattr(self.provider, "mesh_path", None)
        notes = [
            "LOCAL PROVIDER. No network call was made and none is possible: "
            "this driver has no endpoint.",
            "credit_balance is None because there is no account to ask. "
            "None is UNKNOWN and is never rendered as 0.",
        ]
        if mesh is not None and not Path(mesh).is_file():
            notes.append(f"the provider's stand-in mesh is missing at {mesh}")
        return PreflightReport(
            provider=self.provider_name,
            reachable=True,
            authenticated=True,
            credit_balance=None,
            plan_context="LOCAL_PROVIDER_NO_PLAN",
            api_key_fingerprint=None,
            docs_version=self.docs_version,
            notes=tuple(notes),
        )

    def _task_dir(self, remote_task_id: str) -> Path:
        return self.staging / remote_task_id

    def submit(self, plan: SubmissionPlan) -> SubmissionReceipt:
        """Stands where the paid POST stands.

        It costs nothing, which is the point of the fixture: every
        guard in front of this call is exercised for real, and the call
        itself is free.
        """
        remote_task_id = f"local-{plan.slot.fingerprint()[:24]}"
        task_dir = self._task_dir(remote_task_id)
        if task_dir.exists():
            # The vendor already has this task. Refusing to overwrite is
            # the local echo of "a retry is not a new generation".
            return SubmissionReceipt(
                remote_task_id=remote_task_id, submitted_utc=utc_now(),
                http_status=200, endpoint_key=plan.endpoint_key)
        task_dir.mkdir(parents=True, exist_ok=True)
        mesh = Path(getattr(self.provider, "mesh_path"))
        if not mesh.is_file():
            raise RuntimeError(f"the provider's mesh is missing at {mesh}")
        out = task_dir / "model.glb"
        out.write_bytes(mesh.read_bytes())
        _atomic_write_json(task_dir / "task.json", {
            "remote_task_id": remote_task_id,
            "fingerprint": plan.slot.fingerprint(),
            "payload_digest": plan.payload_digest(),
            "endpoint_key": plan.endpoint_key,
            "image_count": len(plan.images),
            "created_utc": utc_now(),
            "provider": self.provider_name,
            "provider_version": getattr(self.provider, "version", "UNKNOWN"),
        })
        return SubmissionReceipt(
            remote_task_id=remote_task_id, submitted_utc=utc_now(),
            http_status=200, endpoint_key=plan.endpoint_key)

    def retrieve(self, remote_task_id: str) -> RemoteTaskSnapshot:
        task_dir = self._task_dir(remote_task_id)
        if not task_dir.is_dir():
            return RemoteTaskSnapshot(
                remote_task_id=remote_task_id,
                state=RemoteState.FAILED_REMOTE,
                error_type="not_found",
                error_message="no such task",
                raw_status="NOT_FOUND")
        mesh = task_dir / "model.glb"
        return RemoteTaskSnapshot(
            remote_task_id=remote_task_id,
            state=RemoteState.SUCCEEDED_REMOTE,
            progress=100,
            consumed_credits=None,
            assets={"model": str(mesh)},
            raw_status="SUCCEEDED")

    def stream(self, remote_task_id: str, on_update: Any, *,
               silence_timeout: float) -> RemoteTaskSnapshot | None:
        """No stream. Returning None makes the caller poll, which is
        exactly what a real stream that dropped would do — and a stream
        failure is never a task failure."""
        return None

    def list_recent(self, *, limit: int) -> tuple[RemoteTaskSnapshot, ...]:
        tasks = sorted(p for p in self.staging.glob("local-*") if p.is_dir())
        return tuple(self.retrieve(p.name) for p in reversed(tasks))[:limit]

    def download_plan(self, snapshot: RemoteTaskSnapshot
                      ) -> tuple[DownloadItem, ...]:
        mesh = snapshot.assets.get("model")
        if not mesh:
            return ()
        path = Path(mesh)
        return (DownloadItem(
            name="model.glb", kind="mesh",
            url=RedactedUrl(path.as_uri()),
            expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
            if path.is_file() else None,
            expected_bytes=path.stat().st_size if path.is_file() else None),)

    # -- reconciliation --------------------------------------------------

    def match_slot(self, snapshots: Sequence[RemoteTaskSnapshot],
                   fingerprint: str) -> RemoteTaskSnapshot | None:
        for snapshot in snapshots:
            if snapshot.remote_task_id.endswith(fingerprint[:24]):
                return snapshot
        return None


def resolve_driver(provider_name: str, *, staging: Path,
                   docs_version: str) -> Any:
    """The registry's driver for *provider_name*, or the local adapter.

    Order matters and the order is: ask the registry first. When lane
    A lands, its ``RemoteDriver`` is what the registry returns and this
    function stops choosing the adapter without a line changing here.

    There is NO fallback to another provider. A name that does not
    resolve is a refusal that names the decision an operator has to
    make.
    """
    from factory.generation import registry                  # noqa: PLC0415
    from factory.generation.contracts import GenerationRefusal  # noqa: PLC0415,E501

    try:
        entry = registry.resolve(provider_name)
    except GenerationRefusal as exc:
        raise DriverRefused(
            f"provider {provider_name!r} did not resolve: "
            f"{'; '.join(getattr(exc, 'reasons', []) or [str(exc)])}. "
            f"{NO_FALLBACK}") from exc

    candidate = entry
    with contextlib.suppress(TypeError):
        if isinstance(entry, type) or callable(entry):
            candidate = entry()
    if isinstance(candidate, RC.RemoteDriver) and \
            hasattr(candidate, "submit") and hasattr(candidate, "preflight"):
        return candidate
    return LocalProviderDriver(provider_name, staging,
                               docs_version=docs_version)


def policy_slot_id(policy_id: str) -> tuple[str, str]:
    """The campaign's ``policy_id``, in the form ``CandidateSlot`` accepts.

    SHARED_DEFECT WORKAROUND, and the workaround is narrow on purpose.

    Four committed artifacts disagree about what a ``policy_id`` may
    look like. ``schema/af-campaign-0.1.0``, ``schema/ledger-record-
    0.1.0`` and ``schema/generation-provenance-0.1.0`` all say
    ``{"type": "string", "minLength": 1}``. The committed campaign
    ``agents/campaigns/beeruz-meshy-7-live1.json`` uses
    ``MESHY_MULTI_IMAGE_HIGH_QUALITY_FULL_FIGURE``. The frozen
    ``remote_contract.CandidateSlot.check`` requires
    ``^[a-z0-9][a-z0-9._-]{1,62}$``, which that value does not match —
    so the campaign this wave exists to run cannot construct a slot at
    all. Only the Lead may change a frozen file, so this file works
    around it instead.

    The workaround preserves identity rather than papering over it:

    * the VERBATIM campaign value is what gets RECORDED — in the
      ledger record, in the dry run and in provenance, all of which
      accept it;
    * the slug is used ONLY where the frozen contract demands the
      narrow form, i.e. inside ``CandidateSlot``;
    * the verbatim value is also folded into the policy BODY, so it
      reaches ``policy_digest`` and therefore the fingerprint. Two
      policies whose slugs collide still fingerprint differently, so
      the slug can never merge two genuinely different requests.

    When the Lead settles the disagreement, a compliant campaign slugs
    to itself and this function becomes an identity.
    """
    slug = "".join(
        c if c.isalnum() or c in "._-" else "-"
        for c in str(policy_id).lower().replace("_", "-"))
    slug = slug.lstrip("._-")[:63] or "policy"
    if len(slug) < 2:
        slug = f"{slug}-policy"
    note = ("" if slug == policy_id else
            f"the campaign's policy_id {policy_id!r} does not match the "
            f"frozen CandidateSlot pattern ^[a-z0-9][a-z0-9._-]{{1,62}}$, so "
            f"the slot carries the slug {slug!r}. The verbatim value is "
            f"recorded everywhere it is legal and is folded into the policy "
            f"digest, so identity is preserved. SHARED_DEFECT: the three "
            f"0.1.0 schemas allow any non-empty string here and the frozen "
            f"contract does not")
    return slug, note


def resolve_policy(driver: Any, campaign: Mapping[str, Any],
                   overrides: Mapping[str, Any]) -> dict:
    """The named policy, from the driver, digested.

    A driver that cannot name the policy the campaign asked for is a
    refusal. Inventing a policy body here would put an unreviewed
    request behind a reviewed campaign file.
    """
    from factory.rc1.contracts import digest                 # noqa: PLC0415
    from factory.generation.contracts import GenerationRefusal  # noqa: PLC0415

    policy_id = str(campaign.get("policy_id", ""))
    resolver = getattr(driver, "resolve_policy", None)
    if not callable(resolver):
        raise DriverRefused(
            f"provider {getattr(driver, 'provider_name', '?')!r} exposes no "
            f"policy catalogue, so policy {policy_id!r} cannot be resolved. "
            f"{NO_FALLBACK}")
    try:
        policy = resolver(policy_id, overrides)
    except GenerationRefusal as exc:
        raise DriverRefused(str(exc)) from None
    if not policy or not policy.get("body"):
        raise DriverRefused(
            f"provider {getattr(driver, 'provider_name', '?')!r} declares no "
            f"policy named {policy_id!r}. {NO_FALLBACK}")
    slug, slug_note = policy_slot_id(policy_id)
    # THE PROVIDER'S MAPPING WINS. The audit found this lane and the
    # provider package had each grown an uppercase-to-slug mapping and
    # they disagreed (`-` here, `_` there). Both are legal slot ids, so
    # neither was wrong -- but two answers for a value that feeds the
    # request fingerprint is how one intended generation later looks
    # like two. The provider owns its policies, so it owns the mapping;
    # this lane's slugger stays as the fallback for a provider that
    # publishes none.
    provider_slug = policy.get("slot_policy_id")
    if isinstance(provider_slug, str) and provider_slug:
        if provider_slug != slug:
            slug_note = (
                f"slug {provider_slug!r} supplied by the provider, which owns "
                f"this policy; this lane would have derived {slug!r}. The "
                f"provider's answer wins so there is exactly one mapping.")
        slug = provider_slug
    body = dict(policy["body"])
    # The verbatim id reaches the digest, so a slug collision can never
    # merge two different policies into one fingerprint.
    body["policy_id_verbatim"] = policy_id
    return {
        "policy_id": policy_id,
        "slot_policy_id": slug,
        "slot_policy_id_note": slug_note,
        "policy_version": str(policy["policy_version"]),
        "policy_digest": digest({"policy_body_v1": body}),
        "body": body,
        "source": policy.get("source", "PROVIDER"),
        "source_note": policy.get("source_note", ""),
        "overrides": dict(overrides or {}),
    }


# ---------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------


@dataclass
class RunContext:
    campaign: Mapping[str, Any]
    root: Path
    state_root: Path
    store: SlotStore
    driver: Any
    policy: Mapping[str, Any]
    references: REFS.ResolvedReferences
    allow_submit: bool
    dry_run: bool
    confirm_token: str | None
    granted_by: str
    commit: str
    quiet: bool = False
    #: CLI `--vault-root`, or None to use the campaign file's value.
    vault_root_override: str | None = None

    def say(self, message: str = "") -> None:
        if not self.quiet:
            print(message)


def campaign_state_root(campaign: Mapping[str, Any], root: Path,
                        override: str | None) -> Path:
    if override:
        base = Path(override)
        base = base if base.is_absolute() else root / base
    else:
        base = root / str(campaign.get("ledger_root", "builds/_ledger"))
    return base / str(campaign["campaign_id"])


def build_slot(campaign: Mapping[str, Any], candidate: Mapping[str, Any],
               *, provider: str, policy: Mapping[str, Any],
               references: REFS.ResolvedReferences) -> CandidateSlot:
    """One intended generation, identified by what it asks for.

    ``reference_pack_digest`` is the PORTABLE digest, not the pack's
    own ``content_digest``. See
    ``ResolvedReferences.reference_digest`` for why: the pack's digest
    moves when the checkout moves, and a fingerprint that moves cannot
    answer "have I already paid for this?" after a re-clone.
    """
    return CandidateSlot(
        campaign_id=str(campaign["campaign_id"]),
        slot_id=str(candidate["slot_id"]),
        provider=provider,
        policy_id=str(policy.get("slot_policy_id") or policy["policy_id"]),
        policy_version=str(policy["policy_version"]),
        policy_digest=str(policy["policy_digest"]),
        reference_pack_digest=references.reference_digest(),
        ordered_view_digests=references.ordered_view_digests,
        subject=str(campaign["subject"]),
        mode=str(campaign["mode"]),
        seed=int(candidate["seed"]),
    )


def _source_hashes(references: Any, root: Path | None = None) -> dict:
    """The source art, by repo-relative path, omitting what is absent.

    A key is emitted only when there is a real 64-hex digest to put
    behind it. An absent concept sheet is recorded as ABSENCE -- not as
    an empty string, which is a lie that also fails the schema.

    Nothing is lost when there is no sheet: `ordered_view_digests` in
    the same block already pins every image that was sent, so a later
    audit can still prove which art was reconstructed.
    """
    hashes: dict[str, str] = {}
    sheet = str(getattr(references, "sheet_sha256", "") or "")
    if re.fullmatch(r"[0-9a-f]{64}", sheet):
        hashes["concept_sheet"] = sheet
    for view in getattr(references, "views", ()) or ():
        path = str(getattr(view, "source_path", "") or "")
        # The resolver measures original source bytes independently. A crop
        # or converted payload's sha256 is not evidence of its source hash.
        digest = str(getattr(view, "source_sha256", "") or "")
        if path and re.fullmatch(r"[0-9a-f]{64}", digest):
            source = Path(path)
            if root is not None and source.is_absolute():
                try:
                    source = source.relative_to(root.resolve())
                except ValueError:
                    pass  # External art retains its explicit absolute path.
            hashes[source.as_posix()] = digest
    return hashes


def build_plan(slot: CandidateSlot, ctx: RunContext,
               candidate: Mapping[str, Any]) -> SubmissionPlan:
    """The request, already decided. The payload is opaque to us."""
    policy_body = dict(ctx.policy["body"])
    payload = {
        "policy": policy_body,
        "subject": slot.subject,
        "mode": slot.mode,
        "seed": slot.seed,
        "ordered_view_ids": list(ctx.references.ordered_view_ids),
        "ordered_view_digests": list(slot.ordered_view_digests),
        "note": str(candidate.get("note", "")),
    }
    images = ctx.references.image_bytes()

    # THE LIVE-1 DEFECT, FIXED AT ITS ROOT.
    #
    # This function used to invent both halves of the request: an
    # endpoint key as f"{provider}:{mode}" -- 'meshy:multi_view', which
    # names no endpoint -- and a payload of its own abstract shape. The
    # real provider knows neither, so the first paid attempt was refused
    # before any network call and the slot was burned as
    # SUBMISSION_OUTCOME_UNKNOWN.
    #
    # It was invisible until a real key existed because the local
    # stand-in driver ignores both fields, so every test and dry run
    # passed a request nothing had ever validated.
    #
    # The side that owns the endpoints and the request schema now builds
    # them; this lane carries what it is given. The abstract payload
    # below stays as the fallback for a driver that publishes no
    # builder, which is exactly the local stand-in.
    # The VERBATIM policy name, not the slot slug: the provider's
    # catalogue is keyed by the name an operator reads in the campaign
    # file.
    policy_id = str(ctx.policy.get("policy_id") or "")
    builder = getattr(ctx.driver, "build_request", None)
    if callable(builder):
        built = builder(policy_id, images)
        return SubmissionPlan(
            slot=slot,
            endpoint_key=str(built["endpoint_key"]),
            payload=built["payload"],
            images=images,
            idempotency_key=slot.fingerprint(),
        )

    return SubmissionPlan(
        slot=slot,
        endpoint_key=f"{slot.provider}:{slot.mode}",
        payload=payload,
        images=images,
        idempotency_key=slot.fingerprint(),
    )


def _redact_dry_run(value: Any) -> Any:
    """Return a diagnostic copy, never credentials or embedded image bytes.

    Redact strings containing URIs even inside nested policy/refusal data;
    hashing the string preserves identity without persisting a signed URL.
    This never mutates the actual request body sent to the provider.
    """
    if isinstance(value, Mapping):
        return {_redact_dry_run(key): _redact_dry_run(item)
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_dry_run(item) for item in value]
    if isinstance(value, str) and re.search(r"(?:data:|https?://)", value, re.I):
        return f"<REDACTED URI sha256:{hashlib.sha256(value.encode('utf-8')).hexdigest()}>"
    return value


def dry_run_view(plan: SubmissionPlan, ctx: RunContext,
                 refusals: Sequence[str]) -> dict:
    """The exact request, with every image replaced by its shape.

    No image bytes and no base64 reach this structure or the terminal.
    An operator reviewing a dry run is checking the ORDER, the digests
    and the policy; printing two megabytes of base64 would bury all
    three.
    """
    return _redact_dry_run({
        "what": ("the exact request this campaign would submit, with "
                 "every image replaced by its identity. NOTHING WAS "
                 "SUBMITTED and no credit was spent"),
        "campaign_id": plan.slot.campaign_id,
        "slot_id": plan.slot.slot_id,
        "provider": plan.slot.provider,
        "endpoint_key": plan.endpoint_key,
        "request_fingerprint": plan.slot.fingerprint(),
        "idempotency_key": plan.idempotency_key,
        "policy": {
            "policy_id": ctx.policy["policy_id"],
            "policy_version": ctx.policy["policy_version"],
            "policy_digest": ctx.policy["policy_digest"],
            "source": ctx.policy["source"],
            "source_note": ctx.policy["source_note"],
            "overrides": dict(ctx.policy.get("overrides") or {}),
            "body": dict(ctx.policy["body"]),
        },
        "payload_digest": plan.payload_digest(),
        "payload": {k: v for k, v in plan.payload.items()},
        "images": [REFS.redacted_image_line(v) for v in ctx.references.views],
        "image_count": len(plan.images),
        "image_bytes_total": sum(len(b) for b in plan.images),
        "image_base64_bytes_total": ctx.references.total_base64_bytes,
        "images_are_sent_as": (
            "base64 data URIs. Reference art is NEVER published to a "
            "public URL in order to fetch a mesh"),
        "reference_digest": ctx.references.reference_digest(),
        "spend_refusals_at_dry_run": list(refusals),
        "submitted": False,
        "credits_spent": 0,
        "approves": "NOTHING.",
    })


def reconcile(ctx: RunContext, record: Mapping[str, Any]) -> dict:
    """Bring one slot up to date using FREE calls only.

    Three cases, and the dangerous one is last:

    * terminal — left alone;
    * a task certainly exists — polled;
    * ``SUBMISSION_OUTCOME_UNKNOWN`` — the vendor's recent tasks are
      listed and ours is looked for. A POSITIVE match moves the slot to
      ``SUBMITTED`` with ``reconciled=True``. **No match leaves it
      exactly where it is**, because a listing is limited and paginated
      and "I did not see it" is not "it does not exist". Concluding
      otherwise is how a duplicate payment happens.
    """
    state = RemoteState(record["state"])
    if state.terminal and state is not RemoteState.ASSETS_EXPIRED:
        return dict(record)

    if state is RemoteState.SUBMISSION_OUTCOME_UNKNOWN:
        try:
            snapshots = ctx.driver.list_recent(limit=50)
        except Exception as exc:                      # noqa: BLE001
            ctx.say(f"  ! {record['slot_id']}: this provider cannot list "
                    f"recent tasks ({exc}), so SUBMISSION_OUTCOME_UNKNOWN "
                    f"cannot be resolved automatically. A human must check "
                    f"the vendor's dashboard.")
            return dict(record)
        matcher = getattr(ctx.driver, "match_slot", None)
        match = (matcher(snapshots, record["request_fingerprint"])
                 if callable(matcher) else None)
        if match is None:
            ctx.say(f"  ! {record['slot_id']}: SUBMISSION_OUTCOME_UNKNOWN and "
                    f"no matching task was found among {len(snapshots)} "
                    f"recent task(s). NOT concluding that no task exists - a "
                    f"listing is limited and 'I did not see it' is not 'it "
                    f"was never created'. This slot stops here.")
            return dict(record)
        record = ctx.store.transition(
            record, RemoteState.SUBMITTED, reconciled=True,
            reason=f"reconciled against the remote: task "
                   f"{match.remote_task_id} matches this slot's fingerprint",
            remote_task_id=match.remote_task_id)
        state = RemoteState.SUBMITTED

    # Poll only while the VENDOR is still the thing we are waiting on.
    # Past SUCCEEDED_REMOTE the local side has moved ahead of the
    # remote's own report, and polling would answer a question we have
    # already answered -- the frozen table rejects the resulting
    # backwards move, correctly, and there is no reason to ask.
    if state not in (RemoteState.SUBMITTED, RemoteState.PENDING,
                     RemoteState.IN_PROGRESS):
        return dict(record)

    return poll_to_terminal(ctx, record)


def poll_to_terminal(ctx: RunContext, record: Mapping[str, Any]) -> dict:
    """Follow a task with free calls until it stops moving."""
    limits = dict(ctx.campaign.get("limits") or {})
    interval = float(limits.get("poll_interval_seconds", 2.0))
    max_interval = float(limits.get("poll_max_interval_seconds", 30.0))
    timeout = float(limits.get("task_timeout_seconds", 1800.0))
    silence = float(limits.get("stream_silence_timeout_seconds", 60.0))
    task_id = record.get("remote_task_id")
    if not task_id:
        return dict(record)

    snapshot = None
    with contextlib.suppress(Exception):
        snapshot = ctx.driver.stream(task_id, lambda s: None,
                                     silence_timeout=silence)
    deadline = time.monotonic() + timeout
    attempts = int(record.get("poll_attempts") or 0)
    while snapshot is None or snapshot.state in (
            RemoteState.PENDING, RemoteState.IN_PROGRESS,
            RemoteState.SUBMITTED):
        if time.monotonic() > deadline:
            ctx.say(f"  ! {record['slot_id']}: still running after "
                    f"{timeout}s. The TASK is fine; only our waiting timed "
                    f"out. Re-run `resume` - it costs nothing.")
            return ctx.store.write({**record, "poll_attempts": attempts,
                                    "revision": int(record.get("revision") or 0) + 1})
        try:
            snapshot = ctx.driver.retrieve(task_id)
        except Exception as exc:                      # noqa: BLE001
            disposition = classify_http(None, RequestPhase.RETRIEVE,
                                        response_complete=False)
            ctx.say(f"  . {record['slot_id']}: poll failed ({exc}); "
                    f"{disposition.value}. Polling is free; retrying.")
            snapshot = None
        attempts += 1
        if snapshot is not None and snapshot.state not in (
                RemoteState.PENDING, RemoteState.IN_PROGRESS,
                RemoteState.SUBMITTED):
            break
        time.sleep(min(interval, max_interval))
        interval = min(interval * 1.5, max_interval)

    updates = {
        "poll_attempts": attempts,
        "remote_status_raw": snapshot.raw_status,
        "progress": snapshot.progress,
        "queue_depth": snapshot.queue_depth,
        "remote_created_ms": snapshot.created_ms,
        "remote_started_ms": snapshot.started_ms,
        "remote_finished_ms": snapshot.finished_ms,
        "remote_expires_ms": snapshot.expires_ms,
        "consumed_credits": snapshot.consumed_credits,
    }
    if snapshot.error_type or snapshot.error_message:
        updates["task_error"] = {
            "type": snapshot.error_type or "",
            "message": snapshot.error_message or "",
            "code": snapshot.error_code or "",
        }
    current = RemoteState(record["state"])
    if snapshot.state is current:
        return ctx.store.write({**record, **updates,
                                "revision": int(record.get("revision") or 0) + 1})
    if snapshot.state not in RC.ALLOWED_REMOTE_TRANSITIONS[current]:
        # The remote is reporting a state we have already moved past
        # locally. That is normal and is not an error: the vendor keeps
        # saying SUCCEEDED long after we have started downloading. What
        # would be an error is forcing the record backwards, so the
        # observation is recorded and the state is left alone.
        ctx.say(f"  . {record['slot_id']}: the remote still reports "
                f"{snapshot.state.value} while this slot is {current.value}; "
                f"recording the observation and leaving the state alone - a "
                f"local record never moves backwards to match a remote that "
                f"has nothing new to say")
        return ctx.store.write({**record, **updates,
                                "revision": int(record.get("revision") or 0) + 1})
    return ctx.store.transition(record, snapshot.state,
                                reason=f"remote reported "
                                       f"{snapshot.raw_status or snapshot.state.value}",
                                **updates)


def record_download_plan(ctx: RunContext, record: Mapping[str, Any]) -> dict:
    """Record WHAT would be downloaded, and hand off to the vault.

    ``SUCCEEDED_REMOTE`` means the vendor has a mesh. ``VAULTED`` means
    we do. Without lane D there is no code in this repository that can
    honestly write the second, so this stops at
    ``SUCCEEDED_DOWNLOAD_PENDING`` — remote success, local artifacts
    incomplete — which is exactly true and from which retrying is free.
    """
    task_id = record.get("remote_task_id")
    if not task_id:
        return dict(record)
    try:
        snapshot = ctx.driver.retrieve(task_id)
        items = ctx.driver.download_plan(snapshot)
    except Exception as exc:                          # noqa: BLE001
        ctx.say(f"  ! {record['slot_id']}: could not read the download plan "
                f"({exc}). Free to retry.")
        return dict(record)

    downloads = [{
        "name": item.name,
        "kind": item.kind,
        "state": "pending",
        "sha256": item.expected_sha256,
        "bytes": item.expected_bytes,
        "url_host": item.url.host,
        "url_path_sha256": item.url.to_dict()["path_sha256"],
        "error": None,
    } for item in items]

    vault = _optional_module("factory.generation.vault")
    if vault is None:
        ctx.say(f"  - {record['slot_id']}: VAULT HANDOFF UNAVAILABLE "
                f"(factory.generation.vault has not landed). "
                f"{len(downloads)} artifact(s) are recorded by shape and "
                f"nothing was fetched. REMOTE SUCCESS IS NOT LOCAL "
                f"COMPLETION.")
        if RemoteState(record["state"]) is RemoteState.SUCCEEDED_REMOTE:
            return ctx.store.transition(
                record, RemoteState.SUCCEEDED_DOWNLOAD_PENDING,
                reason="the vendor holds a finished mesh and we do not; the "
                       "vault lane has not landed so nothing was fetched",
                downloads=downloads)
        return ctx.store.write({**record, "downloads": downloads,
                                "revision": int(record.get("revision") or 0) + 1})

    # WIRED IN AT INTEGRATION (AF-C1 Lead). Lane C deliberately stopped
    # here and said so rather than claiming a handoff it had not made;
    # this is the Lead's step it was waiting for.
    #
    # `vault_candidate` narrows the driver to retrieve-only on its first
    # line, so nothing below this comment can reach the paid method --
    # the download path is structurally incapable of submitting, which
    # is the property lane D was asked for and this call preserves.
    entry_state = RemoteState(record["state"])
    layout = vault.VaultLayout(
        root=_vault_root(ctx),
        provider=str(record.get("provider") or ctx.campaign["provider"]),
        task_id=str(task_id))

    authority_hook = None
    authority_config = ctx.campaign.get("source_authority")
    if isinstance(authority_config, Mapping):
        plates = {}
        for view in ctx.references.views:
            short = str(view.view_id)
            short = short[5:] if short.startswith("base_") else short
            if short not in source_authority.REQUIRED_VIEWS:
                continue
            source_path = Path(view.source_path) if view.source_path else view.path
            source_sha = view.source_sha256 or view.sha256
            plates[short] = {"path": str(source_path), "sha256": source_sha}
        authority_hook = source_authority.make_vault_import_hook(
            repo_root=ctx.root, campaign=dict(ctx.campaign),
            slot_record=dict(record), blueprint_plates=plates)

    # ALREADY OURS. `vault_candidate` refuses a complete directory,
    # correctly -- re-vaulting would overwrite an artifact somebody may
    # already have measured. But for a RESUME that is success, not
    # failure: this task's bytes are on our disk. So verify them against
    # their own manifest (a checksum manifest nobody checks is a
    # comment) and settle rather than re-downloading.
    if layout.is_complete():
        report = vault.verify_vault(layout)
        if report.get("verified"):
            authority_record = layout.vault_dir / "source-authority.json"
            if authority_record.is_file():
                source_authority.admit_vault_record(
                    repo_root=ctx.root, record_path=authority_record)
            elif isinstance(authority_config, Mapping):
                # Historical immutable vaults predate the hook. They may be
                # resumed only when the new registry already resolves these
                # exact bytes; the completed vault is never modified in place.
                resolved = source_authority.resolve(
                    str(authority_config.get("avatar_id")), repo_root=ctx.root)
                if (resolved.get("meshy_task_id") != str(task_id) or
                        resolved.get("glb_path") != str(layout.vault_dir / "model.glb")):
                    raise source_authority.SourceAuthorityRefused(
                        "completed historical vault has no checksum-covered source-authority record and is not the already-bound source")
            ctx.say(f"  - {record['slot_id']}: already vaulted and verified "
                    f"({report.get('checked')} file(s)) -> "
                    f"{layout.vault_dir}")
            if entry_state is RemoteState.VAULTED:
                return dict(record)
            return ctx.store.transition(
                record, RemoteState.VAULTED,
                reason=f"already vaulted; {report.get('checked')} file(s) "
                       f"re-hashed and matched their manifest",
                vault_dir=layout.vault_dir.as_posix(), downloads=downloads)
        ctx.say(f"  ! {record['slot_id']}: the vault at {layout.vault_dir} "
                f"does NOT match its manifest: "
                f"{'; '.join(report.get('reasons') or ())}")
        return ctx.store.transition(
            record, RemoteState.FAILED_LOCAL,
            reason="; ".join(report.get("reasons") or
                             ["the vault does not match its manifest"]),
            downloads=downloads)

    try:
        outcome = vault.vault_candidate(
            driver=ctx.driver, remote_task_id=str(task_id), layout=layout,
            entry_state=entry_state, repo_root=ctx.root,
            fetcher=_fetcher_for(ctx, vault),
            provenance_factory=_provenance_factory(ctx, record, vault),
            pre_finalize_hook=authority_hook)
    except Exception as exc:                          # noqa: BLE001
        # A vault failure is LOCAL and free to retry. It must never
        # reach the submit path, so it is reported and the slot is left
        # where it is rather than being moved to a state that could.
        ctx.say(f"  ! {record['slot_id']}: vaulting failed ({exc}). Remote "
                f"success stands; retrying the download costs nothing.")
        return ctx.store.write({**record, "downloads": downloads,
                                "revision": int(record.get("revision") or 0) + 1})

    merged = _merge_download_outcomes(downloads, outcome)
    if outcome.state is entry_state:
        ctx.say(f"  - {record['slot_id']}: {'; '.join(outcome.reasons) or 'no change'}")
        return ctx.store.write({**record, "downloads": merged,
                                "revision": int(record.get("revision") or 0) + 1})

    updates: dict[str, Any] = {"downloads": merged}
    if outcome.vaulted:
        authority_record = outcome.layout.vault_dir / "source-authority.json"
        if authority_hook is not None:
            try:
                source_authority.admit_vault_record(
                    repo_root=ctx.root, record_path=authority_record)
            except Exception as exc:  # noqa: BLE001
                ctx.say(f"  ! {record['slot_id']}: vault bytes are complete but source classification admission failed ({exc}); resume is free and will retry admission")
                return ctx.store.write({**record, "downloads": merged,
                                        "vault_dir": outcome.layout.vault_dir.as_posix(),
                                        "revision": int(record.get("revision") or 0) + 1})
        updates["vault_dir"] = outcome.layout.vault_dir.as_posix()
        ctx.say(f"  - {record['slot_id']}: VAULTED -> "
                f"{outcome.layout.vault_dir}")
    else:
        ctx.say(f"  - {record['slot_id']}: {outcome.state.value} "
                f"({'; '.join(outcome.reasons) or 'see the vault report'})")
    return ctx.store.transition(
        record, outcome.state,
        reason="; ".join(outcome.reasons) or "vault handoff",
        **updates)


def _provenance_factory(ctx: RunContext, record: Mapping[str, Any],
                        vault: Any):
    """Build the provenance record AFTER the download, from what landed.

    Lane D made this a factory over the finished ``VaultOutcome`` rather
    than a dict assembled beforehand, precisely so the artifact block
    carries the real hashes, the real byte counts and the real
    validation verdict instead of a caller's expectations. The
    ``artifacts`` block therefore comes from ``vault.artifacts_block``,
    which derives it from ``checksums.json`` -- so the two files agree
    by construction rather than by discipline.

    Nothing here can clear a right: ``build_provenance`` refuses a
    cleared commercial gate and any credential-shaped value, and
    ``visual_pass`` is authored ``PENDING`` because only Gary writes
    anything else.
    """
    provenance = _optional_module("factory.generation.provenance")
    if provenance is None:                            # pragma: no cover
        return None

    campaign = ctx.campaign
    rights = dict(campaign.get("rights") or {})
    policy = dict(ctx.policy or {})
    # resolve_policy wraps the provider's canonical record in `body`. Its
    # fields_sent are the non-image parameters used to build the request,
    # not the provider's catalogue of every model it could have requested.
    policy_body = dict(policy.get("body") or {})
    parameters = dict(policy_body.get("fields_sent")
                      or policy_body.get("parameters")
                      or policy.get("parameters") or {})
    requested_model = parameters.get("ai_model") or policy_body.get("ai_model")
    model_ids = ([requested_model] if requested_model else
                 policy_body.get("model_ids") or policy.get("model_ids") or
                 [policy.get("ai_model") or "UNKNOWN"])

    def factory(outcome: Any):
        return provenance.build_provenance(
            generated_utc=utc_now(),
            provider=str(record.get("provider") or campaign["provider"]),
            provider_version=str(getattr(ctx.driver, "provider_version", "")
                                 or getattr(ctx.driver, "version", "")
                                 or "UNKNOWN"),
            model_ids=list(model_ids),
            endpoint=str(record.get("endpoint_key")
                         or policy.get("endpoint") or "UNKNOWN"),
            remote_task_id=str(record["remote_task_id"]),
            policy={
                "policy_id": record.get("policy_id"),
                "policy_version": record.get("policy_version"),
                "policy_digest": record.get("policy_digest"),
                "request_fingerprint": record.get("request_fingerprint"),
                "payload_digest": record.get("payload_digest"),
                "seed": record.get("seed"),
                "subject": record.get("subject"),
                "mode": record.get("mode"),
                "parameters": parameters,
            },
            reference={
                "pack_id": str(ctx.references.campaign_id),
                "pack_digest": record.get("reference_pack_digest"),
                "ordered_view_ids": list(record.get("ordered_view_ids") or []),
                "ordered_view_digests":
                    list(record.get("ordered_view_digests") or []),
                # THE COMMITTED SOURCE ART, BY REPO-RELATIVE PATH --
                # which is what the schema asks for, and what this used
                # to get wrong. It hardcoded a single `concept_sheet`
                # key and filled it with `sheet_sha256` unconditionally.
                # For a pack whose views are CROPS OF ONE SHEET that is
                # exactly right. For a pack of independently rendered
                # views there is no sheet, `sheet_sha256` is "", and the
                # empty string fails the schema's ^[0-9a-f]{64}$ -- so
                # vaulting failed AFTER a successful paid generation,
                # with the mesh sitting on the provider and the credits
                # already spent. Measured on zyvrax-hand-4.
                #
                # `sheet_sha256` must NOT be invented to satisfy this:
                # it feeds `reference_digest()`, so a value here would
                # change the request fingerprint already recorded in the
                # ledger for a submitted slot.
                "source_hashes": _source_hashes(ctx.references, ctx.root),
                "excluded_view_digests":
                    list(record.get("excluded_view_digests") or []),
                "exclusion_proven":
                    bool(record.get("excluded_view_digests")),
            },
            artifacts=vault.artifacts_block(outcome),
            rights={
                "licence_key": rights.get("licence_key")
                or getattr(ctx.driver, "licence_key", None) or "UNKNOWN",
                "rights_mode": rights.get("rights_mode", "UNKNOWN"),
                "exact_reproduction": bool(rights.get("exact_reproduction")),
                "reconstruction_authorized":
                    bool(rights.get("reconstruction_authorized")),
                # NEVER inferred from a paid subscription. Two gates.
                "commercial_use_cleared": False,
                "usable_as_training_data":
                    bool(rights.get("usable_as_training_data", False)),
                "plan_context": rights.get("plan_context", "UNKNOWN"),
                "plan_context_source":
                    rights.get("plan_context_source", "user_declaration"),
                "plan_declared_by": rights.get("plan_declared_by", ""),
                "plan_declared_utc": rights.get("plan_declared_utc", ""),
            },
            factory_commit=ctx.commit,
            docs_version=str(campaign.get("docs_version", "UNKNOWN")),
            campaign_id=str(campaign["campaign_id"]),
            slot_id=str(record["slot_id"]),
            cost={
                "consumed_credits": record.get("consumed_credits"),
                "projected_credits": record.get("projected_credits"),
            },
            # `review` is deliberately NOT passed. `visual_pass` is not
            # in provenance's allow-list at all: the module authors it
            # itself, so no caller -- including this one -- can write
            # anything but PENDING. The boards do not exist yet at vault
            # time either, so there is nothing honest to record here.
        )

    return factory


def _fetcher_for(ctx: RunContext, vault: Any):
    """A fetcher that serves both a hosted provider and a local one.

    The hosted driver returns ``https://...`` asset URLs and the vault's
    own guarded ``http_fetcher`` is exactly right for those. A LOCAL
    stand-in driver (the committed fixture provider) returns a path with
    no host, because the artifact is already on this disk -- and the
    vault correctly refuses to fetch an unaddressed URL rather than
    guessing what it meant.

    Both still deserve the vault. Hashing, atomic promotion, checksums
    and provenance are not properties of HTTP, they are what makes a
    file ours; a local artifact that skipped them would be a candidate
    with no provenance sitting in a folder, which is the thing the vault
    exists to prevent.

    So this dispatches on the URL rather than on the provider's name:
    hostless means local, and nothing here special-cases which provider
    is in use. It lives in ``tools/`` -- outside the neutrality scan and
    outside ``factory/`` -- because choosing a transport for a driver is
    wiring, and the vault must not learn about stand-ins.
    """
    guarded = vault.http_fetcher(allowed_hosts=_allowed_hosts(ctx))

    @contextlib.contextmanager
    def fetch(url):
        if url.host:
            with guarded(url) as stream:
                yield stream
            return
        source = _local_path(url.reveal())
        if not source.is_file():
            raise FileNotFoundError(
                f"the driver offered a local artifact at {source} and it is "
                f"not there; nothing was fetched and nothing was promoted")
        size = source.stat().st_size
        with source.open("rb") as handle:
            yield _LocalStream(handle, size)

    return fetch


def _local_path(raw: str) -> Path:
    """A hostless artifact reference as a real filesystem path.

    A local driver may hand back ``file:\\C:\\...``, ``file:///C:/...``
    or a bare path. The leading slashes are stripped ONLY when a Windows
    drive letter follows, because on a POSIX path those slashes are the
    root and eating them would silently turn ``/tmp/x`` into a relative
    ``tmp/x`` that resolves against whatever the cwd happens to be.
    """
    text = str(raw)
    if text[:5].lower() == "file:":
        text = text[5:]
    if re.match(r"^[/\\]+[A-Za-z]:", text):
        text = text.lstrip("/\\")
    return Path(text)


class _LocalStream:
    """A local file wearing the response interface the vault expects.

    ``status`` is 200 and ``content_length`` is the real size, so the
    vault's short-read check is exercised against a genuine length
    rather than skipped for local files.
    """

    __slots__ = ("_handle", "status", "content_length")

    def __init__(self, handle: Any, size: int) -> None:
        self._handle = handle
        self.status = 200
        self.content_length = int(size)

    def read(self, size: int) -> bytes:
        return self._handle.read(size)


def _allowed_hosts(ctx: RunContext) -> tuple[str, ...]:
    """The hosts this campaign's provider is permitted to reach.

    Asked of the provider package, never hard-coded here: this file must
    not learn a vendor's host, and a provider that declares none gets an
    empty tuple, which the guard treats as "no allow-list" rather than
    as permission.
    """
    for attr in ("API_HOST", "api_host"):
        value = getattr(ctx.driver, attr, None)
        if isinstance(value, str) and value:
            return (value,)
    return ()


#: Sentinel for "this driver never said". Distinct from `None`, which
#: is a DECLARATION that the driver opens no socket.
_UNDECLARED = object()


def _declared_api_host(driver):
    """`(host, declared)` -- and the second half is the whole point.

    `LocalProviderDriver` sets `api_host = None` DELIBERATELY: it is a
    positive statement that the driver opens no socket, and the class
    docstring calls it load-bearing. An arbitrary object that simply
    does not carry the attribute has said NOTHING, and the two were
    being read the same way.

    That let a missing attribute be reported as proof of a local-only
    driver -- "this driver opens no socket, so there was no live call
    to permit or refuse" -- about an object that may open as many
    sockets as it likes. Absence of evidence was being printed as
    evidence of absence, in a diagnostic about EGRESS.
    """
    value = getattr(driver, "api_host", _UNDECLARED)
    if value is _UNDECLARED:
        return None, False
    return value, True


def _vault_root(ctx: RunContext) -> Path:
    """Where vaulted artifacts land.

    The CLI override wins over the campaign file, because a vault
    directory is immutable once complete: a test or a dry operational
    rehearsal that wrote into the real vault would collide with the next
    one and leave artifacts in the repository.
    """
    configured = str(ctx.vault_root_override
                     or ctx.campaign.get("vault_root") or "builds/_vault")
    base = Path(configured)
    return base if base.is_absolute() else ctx.root / base


def _merge_download_outcomes(planned: Sequence[Mapping[str, Any]],
                             outcome: Any) -> list[dict]:
    """Fold what the vault actually fetched over what was planned.

    The planned rows carry the URL shape (host + path digest) and the
    fetched rows carry the truth (sha256, bytes, state). Neither alone
    is the record: a plan with no outcome hides a failure, and an
    outcome with no plan loses where it came from.
    """
    by_name = {str(row.get("name")): dict(row) for row in planned}
    for item in getattr(outcome, "downloads", ()):
        row = item.to_dict() if hasattr(item, "to_dict") else dict(item)
        name = str(row.get("name"))
        merged = by_name.get(name, {"name": name})
        if row.get("kind") is not None:
            merged["kind"] = row["kind"]
        if row.get("sha256") is not None:
            merged["sha256"] = row["sha256"]
        # The vault counts bytes it WROTE; the ledger schema calls that
        # field `bytes`. Translating here rather than widening either
        # vocabulary keeps the frozen record shape frozen.
        if row.get("bytes_written") is not None:
            merged["bytes"] = row["bytes_written"]
        if row.get("error") is not None:
            merged["error"] = row["error"]
        # `state` is the ledger's enum, not the vault's. A file is
        # `verified` only when it was both fetched intact AND promoted
        # under its real name -- a .part that hashed correctly and never
        # got promoted is not a vaulted artifact.
        if row.get("ok") and row.get("promoted"):
            merged["state"] = "verified"
        elif row.get("ok") is False:
            merged["state"] = "failed"
        by_name[name] = merged
    return [by_name[name] for name in sorted(by_name)]


def _optional_module(name: str):
    """Import a sibling lane's module if it has landed. Absence is a
    recorded fact, never a stub."""
    try:
        from importlib import import_module              # noqa: PLC0415
        return import_module(name)
    except ImportError:
        return None


def await_concurrency_window(ctx: RunContext, max_concurrent: int, *,
                             max_wait_seconds: float = 300.0,
                             poll_seconds: float = 2.0,
                             sleep: Callable[[float], None] = time.sleep,
                             refresh: Callable[[], None] | None = None
                             ) -> list[str]:
    """Block until fewer than *max_concurrent* slots are in flight.

    Returns refusal reasons if the window never cleared — and returning
    refusals rather than submitting anyway is the whole point. A
    concurrency limit that is checked once and then ignored is not a
    limit; it is a log line. The in-flight count is read from disk each
    time round, so a sibling process holding a slot open is counted.
    """
    if refresh is None:
        def refresh() -> None:
            for other in ctx.store.all_records():
                with contextlib.suppress(Exception):
                    if RemoteState(other["state"]) in _IN_FLIGHT:
                        reconcile(ctx, other)

    waited = 0.0
    while ctx.store.in_flight_count() >= max_concurrent:
        ctx.say(f"  . the concurrency window is full "
                f"({ctx.store.in_flight_count()}/{max_concurrent} in "
                f"flight); waiting {poll_seconds}s")
        refresh()
        if ctx.store.in_flight_count() < max_concurrent:
            return []
        if waited >= max_wait_seconds:
            return [
                f"the campaign's concurrency window "
                f"(max_concurrent={max_concurrent}) is still full after "
                f"{waited:.0f}s: {ctx.store.in_flight_count()} slot(s) are "
                f"in flight. Refusing to exceed it. Nothing was sent; "
                f"`resume` is free and will pick this up once a slot "
                f"finishes."]
        sleep(poll_seconds)
        waited += poll_seconds
    return []


def submit_slot(ctx: RunContext, record: Mapping[str, Any],
                candidate: Mapping[str, Any], slot: CandidateSlot) -> dict:
    """The paid path. Every guard in front of it runs first."""
    limits = dict(ctx.campaign.get("limits") or {})
    spend = dict(ctx.campaign.get("spend") or {})
    expected_token = spend.get("require_confirm_token")
    batch_limit = int(limits.get("batch_limit", 1))
    per_task = limits.get("projected_credits_per_task")
    already = ctx.store.submitted_count()
    projected = (None if per_task is None
                 else int(per_task) * (already + 1))

    authorization = SpendAuthorization(
        campaign_id=slot.campaign_id,
        granted_by=ctx.granted_by,
        granted_utc=utc_now(),
        max_tasks=batch_limit,
        max_credits=limits.get("credit_ceiling"),
        confirm_token_supplied=ctx.confirm_token,
        note="granted on the command line for this campaign only",
    ) if ctx.confirm_token is not None else None

    api_key_present = _api_key_present(ctx)

    refusals = RC.submit_refusals(
        state=RemoteState.AUTHORIZED,
        slot=slot,
        fingerprint_on_record=record.get("request_fingerprint"),
        remote_task_id=record.get("remote_task_id"),
        submit_attempts=int(record.get("submit_attempts") or 0),
        authorization=authorization,
        expected_confirm_token=expected_token,
        api_key_present=api_key_present,
        slots_already_submitted=already,
        batch_limit=batch_limit,
        projected_credits=projected,
        campaign_credit_ceiling=limits.get("credit_ceiling"),
    )
    if authorization is None:
        refusals.append(
            "--confirm-spend was not supplied. This campaign's paid path "
            "requires it"
            + (f" with the token {expected_token!r}" if expected_token
               else " (this campaign declares no token, so the flag's "
                    "presence is the authorisation)")
            + ".")
    if not spend.get("durable_authorization", False) and already >= 1:
        refusals.append(
            "this campaign sets durable_authorization false, so one "
            "authorisation covers one slot; re-run with --confirm-spend for "
            "the next slot")

    # The egress question is asked BEFORE the record says "we may have
    # paid". A guard that fires after SUBMITTING has poisoned a slot to
    # prevent a call it could have refused for free.
    host, declared = _declared_api_host(ctx.driver)
    if host:
        reasons = netguard.egress_refusals(
            host, allowed_hosts=getattr(ctx.driver, "allowed_hosts", ()))
        refusals.extend(reasons)
        egress = {"host": host, "checked": True, "refusals": reasons}
    elif declared:
        # The driver SAID so. `LocalProviderDriver.api_host` is None on
        # purpose and its docstring calls that load-bearing.
        egress = {"host": None, "checked": False, "declared": True,
                  "why": "this driver DECLARES api_host = None, so it "
                         "opens no socket and there was no live call to "
                         "permit or refuse"}
    else:
        # It said NOTHING. This used to print the sentence above, which
        # asserts a fact about a driver that never made a claim.
        egress = {
            "host": None, "checked": False, "declared": False,
            "why": "this driver declares no api_host, so the egress "
                   "PRE-CHECK could not run. THAT IS NOT EVIDENCE THAT "
                   "IT OPENS NO SOCKET -- it is evidence that nobody "
                   "asked it. Enforcement is unchanged and lives where "
                   "it always did: the transport refuses at the socket, "
                   "and netguard refuses an assistant session outright.",
        }

    if refusals:
        raise SpendRefused(refusals)

    record = ctx.store.transition(
        record, RemoteState.AUTHORIZED,
        reason=f"operator {ctx.granted_by} authorised spending for this "
               f"campaign",
        spend_authorization=authorization.to_dict(),
        projected_credits=projected,
        notes=str(record.get("notes", "")))

    plan = build_plan(slot, ctx, candidate)

    # THE PLAN IS VALIDATED WHILE THE SLOT IS STILL AUTHORIZED.
    #
    # This is the LIVE-1 failure, and the repair for it went into the
    # wrong module. `docs/afgen/LIVE-1-RECOVERY-RECORD.md` records that
    # `CampaignLedger.submit` now validates the plan before the
    # SUBMITTING transition, and it does -- `factory/generation/
    # ledger.py` calls `driver.validate_plan` there. But THIS is the
    # runner `af-meshy run` actually executes, and it never got the
    # check. The record's claim was true of one path and false of the
    # one that would run.
    #
    # Without it, a request that the provider refuses BEFORE OPENING A
    # SOCKET -- a bad endpoint key, an image the policy will not accept
    # -- still transitions the slot to SUBMITTING and then lands in the
    # generic handler below, which cannot tell a pre-network refusal
    # from a POST that died mid-flight and must assume the expensive
    # one. A typo then costs a permanently fail-closed slot.
    #
    # Up here nothing has been sent BY CONSTRUCTION, so the same answer
    # is free: the slot stays AUTHORIZED, `submit_attempts` stays 0, and
    # the driver's `submit` is never called.
    #
    # A driver publishing no `validate_plan` gets no extra check --
    # never an assumed-good one.
    validator = getattr(ctx.driver, "validate_plan", None)
    if callable(validator):
        plan_problems = list(validator(plan) or ())
        if plan_problems:
            raise SpendRefused(
                [f"the provider will not send this request: {problem}"
                 for problem in plan_problems]
                + ["nothing was sent and this slot is untouched: it is "
                   "still AUTHORIZED with submit_attempts 0, and may be "
                   "submitted once the request is corrected. This is a "
                   "REFUSAL, not an uncertain outcome."])

    # Flushed to disk BEFORE the socket. This is the record that lets a
    # machine which loses power inside the POST come back knowing it may
    # already have been charged.
    record = ctx.store.transition(
        record, RemoteState.SUBMITTING,
        reason="the paid request is about to be sent; this record is "
               "flushed first so a crash inside the call is recoverable",
        submit_attempts=1,
        payload_digest=plan.payload_digest(),
        endpoint_key=plan.endpoint_key,
        idempotency_key=plan.idempotency_key)

    ctx.say(f"  > {slot.slot_id}: submitting (egress {egress})")
    try:
        receipt = ctx.driver.submit(plan)
    except netguard.EgressRefused as exc:
        record = ctx.store.transition(
            record, RemoteState.SUBMISSION_OUTCOME_UNKNOWN,
            reason=f"the egress guard refused inside the driver, after this "
                   f"slot was already marked SUBMITTING: {exc}")
        raise SpendRefused(
            [f"slot {slot.slot_id!r}: egress was refused inside the driver "
             f"after the record already said SUBMITTING, so this slot is "
             f"now SUBMISSION_OUTCOME_UNKNOWN and needs a human. Reasons: "
             f"{exc}"]) from exc
    except _SubmitRejected as exc:
        # A COMPLETE response in which the vendor declined and CREATED
        # NO TASK. The driver distinguishes this from an uncertain
        # outcome by type, and the generic handler below used to
        # collapse the two -- burning the only authorised slot as
        # ambiguous spend for something the vendor explicitly told us
        # produced nothing. A queue-full 429 is the example that found
        # it.
        #
        # THIS DOES NOT WEAKEN THE FAIL-CLOSED RULE. That rule is about
        # a submit whose response we did NOT get:
        # `SubmissionOutcomeUnknown` still lands in the handler below,
        # unchanged, and `classify_http`'s "SUBMIT plus incomplete means
        # UNKNOWN" is untouched. Only a typed, complete, no-task-created
        # refusal is recorded as what it is.
        #
        # AND IT ENABLES NO AUTOMATIC RESUBMISSION. FAILED_REMOTE is
        # terminal for this slot, exactly as `CampaignLedger.
        # record_definitive_rejection` makes it. Another attempt needs a
        # new slot and a new authorisation, which stays Gary's decision.
        disposition = Disposition.RETRYABLE_NO_TASK_CREATED
        record = ctx.store.transition(
            record, RemoteState.FAILED_REMOTE,
            reason=f"the vendor declined with a COMPLETE response and "
                   f"created no task ({exc}); this is a definitive "
                   f"rejection, not an uncertain outcome",
            last_disposition=disposition.value, last_error=str(exc))
        raise SpendRefused(
            [f"slot {slot.slot_id!r}: the vendor DECLINED the request with "
             f"a complete response and created no task. Reason: {exc}",
             "This slot is FAILED_REMOTE, which is terminal. Nothing was "
             "generated. Another attempt needs a new slot and a new "
             "authorisation -- this path never resubmits by itself."]) from exc
    except Exception as exc:                          # noqa: BLE001
        disposition = classify_http(None, RequestPhase.SUBMIT,
                                    response_complete=False)
        assert disposition is Disposition.SUBMISSION_OUTCOME_UNKNOWN
        record = ctx.store.transition(
            record, RemoteState.SUBMISSION_OUTCOME_UNKNOWN,
            reason=f"the paid request did not return a complete response "
                   f"({type(exc).__name__}: {exc}); we may have been charged",
            last_disposition=disposition.value, last_error=str(exc))
        raise SpendRefused(
            [f"slot {slot.slot_id!r}: the submission's outcome is UNKNOWN. "
             f"A paid request was sent and no complete response came back. "
             f"This state has no automatic exit: run `resume` to reconcile "
             f"against the provider's recent tasks. DO NOT re-run with "
             f"--confirm-spend."]) from exc

    errors = receipt.check()
    if errors:
        record = ctx.store.transition(
            record, RemoteState.SUBMISSION_OUTCOME_UNKNOWN,
            reason="the receipt did not check out: " + "; ".join(errors))
        raise SpendRefused(errors)

    return ctx.store.transition(
        record, RemoteState.SUBMITTED,
        reason=f"the provider accepted the request and returned task "
               f"{receipt.remote_task_id}",
        remote_task_id=receipt.remote_task_id,
        submitted_utc=receipt.submitted_utc,
        endpoint_key=receipt.endpoint_key)


def _api_key_present(ctx: RunContext) -> bool:
    """Is a key present for this provider?

    A driver that opens no socket needs no key, and pretending it does
    would refuse the one path a worker lane is allowed to run. A driver
    with an endpoint must say for itself; the key is read by exactly
    one module in exactly one provider package and never here.
    """
    host, declared = _declared_api_host(ctx.driver)
    if declared and not host:
        # A DECLARED local driver needs no key, and pretending it does
        # would refuse the one path a worker lane is allowed to run.
        return True
    checker = getattr(ctx.driver, "api_key_present", None)
    if callable(checker):
        return bool(checker())
    if checker is not None:
        return bool(checker)
    # Undeclared host AND no way to ask about a key. The failure
    # direction is towards refusing to spend, so this reports absent
    # rather than assuming a driver that never spoke needs nothing.
    return False


# ---------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------


def write_egress_guard(out_dir: Path) -> dict:
    payload = netguard.guard_report(GUARD_PROBE_HOST)
    payload["lane"] = "afgen-c1-campaign"
    payload["generated_by"] = CAMPAIGN_CLI_VERSION
    payload["probe_host_is_a_placeholder"] = (
        "the real endpoint is the provider package's knowledge. What is "
        "being recorded is that this process may not reach ANY non-loopback "
        "host, whatever it is called")
    payload["loopback_control"] = netguard.guard_report("127.0.0.1")
    payload["control_reads"] = (
        "the loopback control must be allowed and the probe host must be "
        "refused. A report where both are refused would mean the guard is "
        "broken rather than strict, and the lane's mock servers would be "
        "failing too")
    out = Path(out_dir) / "egress_guard.json"
    _atomic_write_json(out, payload)
    return payload


def cmd_preflight(args, campaign: Mapping[str, Any], root: Path) -> int:
    """LIVE-0. Auth, reachability, balance. Generates nothing."""
    out_dir = Path(args.out_dir) if args.out_dir else \
        root / "builds" / "_agents" / "afgen-c1-campaign"
    guard = write_egress_guard(out_dir)
    if args.provider and not args.reason:
        print("USAGE: --provider requires --reason \"<why>\". Provider "
              "substitution is always a human decision with a written "
              "cause, on the free subcommands as well as the paid one.")
        return EXIT_USAGE
    provider = args.provider or str(campaign["provider"])
    state_root = campaign_state_root(campaign, root, args.state_root)
    try:
        driver = resolve_driver(provider, staging=state_root / "remote",
                                docs_version=str(campaign.get("docs_version",
                                                              "UNKNOWN")))
        report = driver.preflight()
    except DriverRefused as exc:
        print(f"REFUSED: {exc}")
        return EXIT_REFUSED
    except netguard.EgressRefused as exc:
        print("REFUSED: the egress guard stopped this preflight.")
        for reason in exc.reasons:
            print(f"  - {reason}")
        print("\nLIVE-0 is run by Gary from an ordinary PowerShell. A "
              "sanctioned session cannot mint its own sanction, and that "
              "rule now covers money as well as workers.")
        return EXIT_REFUSED

    payload = report.to_dict()
    payload["campaign_id"] = campaign["campaign_id"]
    payload["egress_allowed_here"] = guard["allowed"]
    print(json.dumps(payload, indent=2, sort_keys=True))
    if args.out_dir or args.write:
        _atomic_write_json(out_dir / "preflight.json", payload)
    return EXIT_OK if (report.reachable and report.authenticated) \
        else EXIT_REFUSED


def cmd_refs(args, campaign: Mapping[str, Any], root: Path) -> int:
    """Build the pack, verify it against the campaign, draw the sheet."""
    out_dir = Path(args.out_dir) if args.out_dir else \
        root / "builds" / "_agents" / "afgen-c1-campaign"
    write_egress_guard(out_dir)
    try:
        resolved = REFS.resolve_references(campaign, out_dir / "reference_pack")
    except REFS.CampaignRefused as exc:
        print("REFUSED: the campaign's references cannot be sent.")
        for reason in exc.reasons:
            print(f"  - {reason}")
        return EXIT_REFUSED

    record = REFS.reference_order_record(resolved)
    sheet = REFS.write_contact_sheet(
        resolved, out_dir / "reference_contact_sheet.png")
    record["contact_sheet"] = sheet
    _atomic_write_json(out_dir / "reference_order.json", record)

    print(f"references for {campaign['campaign_id']}: "
          f"{len(resolved.views)} image(s), in send order")
    for view in resolved.views:
        print(f"  [{view.index}] {view.view_id:<22} {view.width}x"
              f"{view.height} sha256:{view.sha256[:8]} "
              f"alpha_cut={view.alpha_cut}")
    print(f"  portable reference digest {resolved.reference_digest()}")
    print(f"  contact sheet {sheet['path']} sha256:{sheet['sha256'][:8]}")
    print("  LOOK AT THE SHEET. It is the picture to disagree with before a "
          "credit is spent.")
    return EXIT_OK


def _print_refusal(header: str, reasons: Sequence[str]) -> int:
    print(f"REFUSED: {header}")
    for reason in reasons:
        print(f"  - {reason}")
    return EXIT_REFUSED


def cmd_run(args, campaign: Mapping[str, Any], root: Path, *,
            allow_submit: bool) -> int:
    """``run``, ``resume`` and ``run --dry-run`` are ONE code path.

    ``allow_submit`` is the only difference, and it is a parameter
    rather than a branch inside the submit function so that "resume
    never costs a credit" is a property of the call graph.
    """
    out_dir = Path(args.out_dir) if args.out_dir else \
        root / "builds" / "_agents" / "afgen-c1-campaign"
    guard = write_egress_guard(out_dir)
    dry_run = bool(getattr(args, "dry_run", False))
    if dry_run:
        allow_submit = False

    provider = str(campaign["provider"])
    substitution = None
    if getattr(args, "provider", None):
        if not getattr(args, "reason", None):
            print("USAGE: --provider requires --reason \"<why>\". Provider "
                  "substitution is always a human decision with a written "
                  "cause, and the cause is recorded in provenance.")
            return EXIT_USAGE
        substitution = {"campaign_provider": provider,
                        "substituted_provider": args.provider,
                        "reason": args.reason,
                        "decided_by": args.granted_by or _who(),
                        "decided_utc": utc_now()}
        provider = args.provider

    state_root = campaign_state_root(campaign, root, args.state_root)
    store = SlotStore(state_root, str(campaign["campaign_id"]))

    # 1. preflight
    try:
        driver = resolve_driver(provider, staging=state_root / "remote",
                                docs_version=str(campaign.get("docs_version",
                                                              "UNKNOWN")))
    except DriverRefused as exc:
        return _print_refusal(str(exc), [])
    try:
        preflight = driver.preflight()
    except netguard.EgressRefused as exc:
        return _print_refusal(
            "the egress guard stopped this run before anything was sent.",
            list(exc.reasons) + [
                "LIVE-0 and LIVE-1 are run by Gary from an ordinary "
                "PowerShell."])
    except Exception as exc:                          # noqa: BLE001
        return _print_refusal(f"preflight failed: {exc}. {NO_FALLBACK}", [])
    if not (preflight.reachable and preflight.authenticated):
        return _print_refusal(
            f"provider {provider!r} is not usable "
            f"(reachable={preflight.reachable}, "
            f"authenticated={preflight.authenticated}). {NO_FALLBACK}",
            list(preflight.notes))

    # 2. references
    try:
        references = REFS.resolve_references(campaign,
                                             out_dir / "reference_pack")
    except REFS.CampaignRefused as exc:
        return _print_refusal("the campaign's references cannot be sent.",
                              exc.reasons)
    sheet = REFS.write_contact_sheet(
        references, out_dir / "reference_contact_sheet.png")
    order = REFS.reference_order_record(references)
    order["contact_sheet"] = sheet
    _atomic_write_json(out_dir / "reference_order.json", order)

    # 3. policy
    try:
        policy = resolve_policy(driver, campaign,
                                campaign.get("policy_overrides") or {})
    except DriverRefused as exc:
        return _print_refusal(str(exc), [])

    ctx = RunContext(
        campaign=campaign, root=root, state_root=state_root, store=store,
        driver=driver, policy=policy, references=references,
        allow_submit=allow_submit, dry_run=dry_run,
        confirm_token=getattr(args, "confirm_spend", None),
        granted_by=args.granted_by or _who(),
        commit=factory_commit(root), quiet=bool(getattr(args, "quiet", False)),
        vault_root_override=getattr(args, "vault_root", None))

    lock = CampaignLock(state_root / "campaign.lock")
    try:
        lock.acquire(force=bool(getattr(args, "break_lock", False)))
    except LockRefused as exc:
        return _print_refusal(str(exc), [])

    dry_runs: list[dict] = []
    exit_code = EXIT_OK
    try:
        if lock.reclaimed:
            ctx.say(f"note: reclaimed a stale campaign lock "
                    f"({lock.reclaimed.get('reclaimed_because')})")

        # 4. reconcile EVERY existing slot, with free calls only
        ctx.say(f"campaign {campaign['campaign_id']}  provider {provider}  "
                f"{'DRY RUN' if dry_run else ('RESUME' if not allow_submit else 'RUN')}")
        if substitution:
            ctx.say(f"provider substitution recorded: {substitution}")
        if policy.get("slot_policy_id_note"):
            ctx.say(f"SHARED_DEFECT (worked around, not hidden): "
                    f"{policy['slot_policy_id_note']}")
        ctx.say("reconciling existing slots (free)")
        for record in store.all_records():
            reconcile(ctx, record)

        limits = dict(campaign.get("limits") or {})
        max_concurrent = int(limits.get("max_concurrent", 1))

        for candidate in campaign["candidates"]:
            slot = build_slot(campaign, candidate, provider=provider,
                              policy=policy, references=references)
            record = store.read(slot.slot_id)
            if record is None:
                record = store.write(new_record(
                    slot=slot,
                    ordered_view_ids=references.ordered_view_ids,
                    excluded=references.excluded_proof["checked_digests"],
                    commit=ctx.commit,
                    docs_version=str(campaign.get("docs_version", "UNKNOWN")),
                    projected_credits=limits.get("projected_credits_per_task"),
                    plan_context=str((campaign.get("rights") or {}).get(
                        "plan_context", "UNKNOWN")),
                    policy_id_verbatim=str(policy["policy_id"]),
                    note="; ".join(
                        p for p in (str(candidate.get("note", "")),
                                    policy.get("slot_policy_id_note", ""))
                        if p)))
            state = RemoteState(record["state"])

            if state.remote_task_exists or state.terminal or \
                    state is RemoteState.SUBMISSION_OUTCOME_UNKNOWN:
                ctx.say(f"  = {slot.slot_id}: {state.value} - a task id is "
                        f"already recorded or the slot is closed. NOT "
                        f"submitting; a retry is not a new generation.")
                record = reconcile(ctx, record)
            elif not allow_submit:
                plan = build_plan(slot, ctx, candidate)
                refusals = _preview_refusals(ctx, record, slot)
                view = dry_run_view(plan, ctx, refusals)
                dry_runs.append(view)
                ctx.say(f"  ~ {slot.slot_id}: {'DRY RUN' if dry_run else 'RESUME'} "
                        f"- nothing submitted")
                for line in view["images"]:
                    ctx.say(f"      {line}")
                ctx.say(f"      fingerprint {view['request_fingerprint']}")
                ctx.say(f"      policy {view['policy']['policy_id']} "
                        f"@{view['policy']['policy_digest'][:8]} "
                        f"({view['policy']['source']})")
                if refusals:
                    ctx.say("      the paid path would refuse:")
                    for reason in refusals:
                        ctx.say(f"        - {reason}")
            else:
                blocked = await_concurrency_window(ctx, max_concurrent)
                if blocked:
                    _print_refusal(
                        f"slot {slot.slot_id!r} was not submitted.", blocked)
                    exit_code = EXIT_REFUSED
                    continue
                try:
                    record = submit_slot(ctx, record, candidate, slot)
                except SpendRefused as exc:
                    _print_refusal(f"slot {slot.slot_id!r} was not submitted.",
                                   exc.reasons)
                    exit_code = EXIT_REFUSED
                    continue
                record = poll_to_terminal(ctx, record)

            state = RemoteState(record["state"])
            if state is RemoteState.SUCCEEDED_REMOTE:
                record = record_download_plan(ctx, record)
                state = RemoteState(record["state"])
            if state in _TERMINAL_BAD:
                exit_code = EXIT_REFUSED
    finally:
        lock.release()

    if dry_runs:
        _atomic_write_json(out_dir / "dry_run_example.json", {
            "what": ("what `run --dry-run` printed for this campaign. "
                     "NOTHING WAS SUBMITTED"),
            "cli_version": CAMPAIGN_CLI_VERSION,
            "campaign_id": campaign["campaign_id"],
            "provider": provider,
            "provider_substitution": substitution,
            "preflight": preflight.to_dict(),
            "egress_guard_allowed": guard["allowed"],
            "reference_order": order,
            "slots": dry_runs,
            "approves": "NOTHING.",
        })

    review_root = root / str(campaign.get("review_root", "builds/_review"))
    ctx.say("")
    ctx.say(f"review path: {review_root}")
    if not (root / "blender_scripts" / "authoring"
            / "afgen_textured_render.py").is_file():
        ctx.say("  (the textured review lane has not landed, so no board "
                "was built. Nothing here is a TECHNICAL_PASS, and "
                "TECHNICAL_PASS would not be a VISUAL_PASS either - only "
                "Gary writes that one.)")
    _print_status(campaign, store)
    return exit_code


def _preview_refusals(ctx: RunContext, record: Mapping[str, Any],
                      slot: CandidateSlot) -> list[str]:
    """What the paid gate WOULD say, computed without spending."""
    limits = dict(ctx.campaign.get("limits") or {})
    spend = dict(ctx.campaign.get("spend") or {})
    per_task = limits.get("projected_credits_per_task")
    already = ctx.store.submitted_count()
    authorization = SpendAuthorization(
        campaign_id=slot.campaign_id, granted_by=ctx.granted_by,
        granted_utc=utc_now(), max_tasks=int(limits.get("batch_limit", 1)),
        max_credits=limits.get("credit_ceiling"),
        confirm_token_supplied=ctx.confirm_token,
    ) if ctx.confirm_token is not None else None
    refusals = RC.submit_refusals(
        state=RemoteState.AUTHORIZED, slot=slot,
        fingerprint_on_record=record.get("request_fingerprint"),
        remote_task_id=record.get("remote_task_id"),
        submit_attempts=int(record.get("submit_attempts") or 0),
        authorization=authorization,
        expected_confirm_token=spend.get("require_confirm_token"),
        api_key_present=_api_key_present(ctx),
        slots_already_submitted=already,
        batch_limit=int(limits.get("batch_limit", 1)),
        projected_credits=(None if per_task is None
                           else int(per_task) * (already + 1)),
        campaign_credit_ceiling=limits.get("credit_ceiling"))
    if authorization is None:
        refusals.append("--confirm-spend was not supplied")
    return refusals


def _who() -> str:
    return (os.environ.get("USERNAME") or os.environ.get("USER")
            or "UNKNOWN_OPERATOR")


def _print_status(campaign: Mapping[str, Any], store: SlotStore) -> None:
    records = store.all_records()
    print("")
    print(f"campaign {campaign['campaign_id']}: {len(records)} slot(s)")
    for record in records:
        print(f"  {record['slot_id']:<14} {record['state']:<28} "
              f"submits={record.get('submit_attempts')} "
              f"task={record.get('remote_task_id')} "
              f"credits={record.get('consumed_credits')}")
    submitted = store.submitted_count()
    print(f"  submit_count={submitted}  batch_limit="
          f"{(campaign.get('limits') or {}).get('batch_limit')}")
    print("  consumed_credits None means UNKNOWN, never 0.")


def cmd_status(args, campaign: Mapping[str, Any], root: Path) -> int:
    state_root = campaign_state_root(campaign, root, args.state_root)
    store = SlotStore(state_root, str(campaign["campaign_id"]))
    _print_status(campaign, store)
    return _status_exit(store)


def _status_exit(store: SlotStore) -> int:
    for record in store.all_records():
        with contextlib.suppress(ValueError):
            if RemoteState(record["state"]) in _TERMINAL_BAD:
                return EXIT_REFUSED
    return EXIT_OK


def cmd_report(args, campaign: Mapping[str, Any], root: Path) -> int:
    state_root = campaign_state_root(campaign, root, args.state_root)
    store = SlotStore(state_root, str(campaign["campaign_id"]))
    records = store.all_records()
    payload = {
        "what": "the full state of one generation campaign",
        "cli_version": CAMPAIGN_CLI_VERSION,
        "campaign_id": campaign["campaign_id"],
        "provider": campaign["provider"],
        "policy_id": campaign["policy_id"],
        "state_root": str(state_root),
        "review_root": str(root / str(campaign.get("review_root", ""))),
        "slots": records,
        "submit_count": store.submitted_count(),
        "batch_limit": (campaign.get("limits") or {}).get("batch_limit"),
        "rights": dict(campaign.get("rights") or {}),
        "invariant": ("submit_count must never exceed the number of unique "
                      "authorised candidate slots"),
        "approves": ("NOTHING. TECHNICAL_PASS is not VISUAL_PASS and only "
                     "Gary writes the second."),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    if args.out_dir:
        _atomic_write_json(Path(args.out_dir) / "campaign_report.json",
                           payload)
    if not records:
        return EXIT_OK
    return _status_exit(store)


# ---------------------------------------------------------------------
# The CLI surface, declared once
# ---------------------------------------------------------------------

#: One table drives argparse AND ``cli_contract.json``, so the
#: published contract cannot drift from the parser that implements it.
COMMANDS: tuple[dict, ...] = (
    {"name": "preflight", "spends": False,
     "what": "LIVE-0: auth, reachability and credit balance. Generates "
             "nothing and costs nothing.",
     "exits": {"0": "reachable and authenticated",
               "1": "refused or unreachable", "2": "usage"}},
    {"name": "refs", "spends": False,
     "what": "Build the reference pack, verify it against the campaign's "
             "pins, and draw the contact sheet. Free.",
     "exits": {"0": "built and verified", "1": "refused", "2": "usage"}},
    {"name": "run", "spends": True,
     "what": "The whole campaign. --dry-run submits nothing; "
             "--confirm-spend is required for every POST that costs money.",
     "exits": {"0": "every slot reached a good state",
               "1": "a refusal or a failure", "2": "usage"}},
    {"name": "resume", "spends": False,
     "what": "Continue an interrupted run. NEVER submits: it is `run` with "
             "the submit path unreachable.",
     "exits": {"0": "resumed", "1": "a slot needs a human", "2": "usage"}},
    {"name": "status", "spends": False, "what": "One-line-per-slot state.",
     "exits": {"0": "no slot needs a human", "1": "one does", "2": "usage"}},
    {"name": "report", "spends": False,
     "what": "The full campaign record as JSON.",
     "exits": {"0": "no slot needs a human", "1": "one does", "2": "usage"}},
    {"name": "live1", "spends": True,
     "what": "Alias for `run`, for the first paid generation. Same code "
             "path, same guards, same single confirmation.",
     "exits": {"0": "submitted and followed", "1": "refused", "2": "usage"}},
)

FLAGS: tuple[dict, ...] = (
    {"flag": "--dry-run", "applies_to": ["run", "live1"],
     "what": "Print the exact request with every image replaced by "
             "<view_id sha256:8 · N bytes>, and submit nothing. THE DEFAULT "
             "POSTURE FOR ANYTHING NEW."},
    {"flag": "--confirm-spend", "applies_to": ["run", "live1"],
     "what": "The operator's authorisation to spend, compared with "
             "hmac.compare_digest against the campaign's "
             "spend.require_confirm_token. Missing, wrong, or absent means "
             "REFUSE."},
    {"flag": "--provider", "applies_to": ["run", "resume", "live1",
                                          "preflight"],
     "what": "Substitute a provider. REQUIRES --reason. There is no silent "
             "fallback anywhere in this CLI."},
    {"flag": "--reason", "applies_to": ["run", "resume", "live1",
                                        "preflight"],
     "what": "Why a provider was substituted. Required whenever --provider "
             "is given, on every subcommand that accepts it, and recorded "
             "in provenance. Substitution is always a human decision with a "
             "written cause."},
    {"flag": "--granted-by", "applies_to": ["run", "live1"],
     "what": "Who authorised the spend. Defaults to the OS user."},
    {"flag": "--state-root", "applies_to": ["run", "resume", "status",
                                            "report", "preflight"],
     "what": "Override the campaign's ledger_root. Tests and ops only."},
    {"flag": "--vault-root", "applies_to": ["run", "resume"],
     "what": "Override the campaign's vault_root, where downloaded "
             "artifacts are hashed and promoted. Tests and ops only, the "
             "same role `factory build --builds-root` plays: a vault "
             "directory is immutable once complete, so a test that wrote "
             "into the real one would collide with the next test and "
             "leave artifacts in the repository."},
    {"flag": "--out-dir", "applies_to": ["run", "resume", "refs",
                                         "preflight", "report"],
     "what": "Where artifacts are written. Defaults to this lane's "
             "output namespace. On `report` it also writes "
             "campaign_report.json, so the report is a committed "
             "artifact rather than terminal scrollback."},
    {"flag": "--break-lock", "applies_to": ["run", "resume"],
     "what": "Take a campaign lock whose owner may still be alive. A human "
             "decision; it is recorded, and it never authorises a spend."},
    {"flag": "--quiet", "applies_to": ["run", "resume", "live1"],
     "what": "Suppress the running commentary."},
)


def cli_contract() -> dict:
    return {
        "what": ("the complete command surface of the campaign runner, "
                 "generated from the same table that builds the parser so "
                 "the published contract cannot drift from the code"),
        "cli_version": CAMPAIGN_CLI_VERSION,
        "launcher": "af-meshy.cmd",
        "module": "tools/af/campaign.py",
        "one_command": ("the whole campaign is one command. Not several "
                        "terminals and not several confirmations"),
        "commands": [dict(c) for c in COMMANDS],
        "flags": [dict(f) for f in FLAGS],
        "aliases": dict(CAMPAIGN_ALIASES),
        "exit_codes": {"0": "ok", "1": "refused or failed",
                       "2": "usage error"},
        "the_only_command_that_can_spend": "run (and its alias live1), and "
                                           "only with --confirm-spend",
        "resume_is_free": ("`resume` calls the same function as `run` with "
                           "allow_submit=False, so the submit path is "
                           "unreachable rather than merely unused"),
        "no_silent_fallback": NO_FALLBACK,
        "approves": "NOTHING.",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="af-meshy",
        description="Run one generation campaign, end to end, once.")
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, name):
        p.add_argument("campaign")
        applies = lambda flag: name in next(               # noqa: E731
            f for f in FLAGS if f["flag"] == flag)["applies_to"]
        if applies("--state-root"):
            p.add_argument("--state-root", default=None)
        if applies("--out-dir"):
            p.add_argument("--out-dir", default=None)
        if applies("--vault-root"):
            p.add_argument("--vault-root", default=None)
        if applies("--provider"):
            p.add_argument("--provider", default=None)
        if applies("--reason"):
            p.add_argument("--reason", default=None)
        if applies("--granted-by"):
            p.add_argument("--granted-by", default=None)
        if applies("--dry-run"):
            p.add_argument("--dry-run", action="store_true")
        if applies("--confirm-spend"):
            p.add_argument("--confirm-spend", default=None)
        if applies("--break-lock"):
            p.add_argument("--break-lock", action="store_true")
        if applies("--quiet"):
            p.add_argument("--quiet", action="store_true")
        return p

    for entry in COMMANDS:
        p = sub.add_parser(entry["name"], help=entry["what"])
        common(p, entry["name"])
        if entry["name"] == "preflight":
            p.add_argument("--write", action="store_true")

    contract = sub.add_parser("cli-contract",
                              help="print the CLI contract as JSON")
    contract.add_argument("--out-dir", default=None,
                          help="also write cli_contract.json there")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _stdout_utf8()
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    root = Path(args.repo_root).resolve()

    if args.command == "cli-contract":
        payload = cli_contract()
        print(json.dumps(payload, indent=2, sort_keys=True))
        if args.out_dir:
            _atomic_write_json(Path(args.out_dir) / "cli_contract.json",
                               payload)
        return EXIT_OK

    for name in ("state_root", "out_dir", "provider", "reason", "granted_by",
                 "dry_run", "confirm_spend", "break_lock", "quiet", "write"):
        if not hasattr(args, name):
            setattr(args, name, False if name in ("dry_run", "break_lock",
                                                  "quiet", "write") else None)

    wanted = CAMPAIGN_ALIASES.get(str(args.campaign), str(args.campaign))
    try:
        campaign = REFS.load_campaign(wanted, root=root)
    except REFS.CampaignRefused as exc:
        return _print_refusal("the campaign file is not usable.", exc.reasons)
    except REFS.CampaignError as exc:
        print(f"USAGE: {exc}")
        return EXIT_USAGE

    if args.command == "preflight":
        return cmd_preflight(args, campaign, root)
    if args.command == "refs":
        return cmd_refs(args, campaign, root)
    if args.command in ("run", "live1"):
        return cmd_run(args, campaign, root, allow_submit=True)
    if args.command == "resume":
        return cmd_run(args, campaign, root, allow_submit=False)
    if args.command == "status":
        return cmd_status(args, campaign, root)
    if args.command == "report":
        return cmd_report(args, campaign, root)
    print(f"USAGE: unknown command {args.command!r}")
    return EXIT_USAGE


if __name__ == "__main__":
    raise SystemExit(main())
