"""Builders and the fake driver for the AF-C1 ledger lane.

Everything here is in-memory or on ``tmp_path``. There is no HTTP, no
provider, no vendor name and no network: :class:`FakeDriver` is the only
thing standing where money would be, and it counts its own calls, so
"submitted twice" is a failing assertion rather than an invoice.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable

from factory.generation.ledger import CampaignLedger
from factory.generation.remote_contract import (
    CandidateSlot,
    PreflightReport,
    RemoteState,
    RemoteTaskSnapshot,
    SpendAuthorization,
    SubmissionPlan,
    SubmissionReceipt,
)

CAMPAIGN = "beeruz-c1-tests"
TOKEN = "AF-C1-LEDGER-TEST-TOKEN"


def sha(seed: str) -> str:
    """A stable 64-char digest for a test fixture."""
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


class Clock:
    """A clock a test can move, so timestamps and windows are facts."""

    def __init__(self, start: float = 1_800_000_000.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def tick(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now

    @property
    def ms(self) -> int:
        return int(self.now * 1000)


class RecordingFsync:
    """``os.fsync`` that logs, and can be made to fail at a chosen call.

    This is how a crash is simulated honestly: not by deleting a file
    afterwards, but by failing the durability step at the instant it
    would fail on a machine losing power, and then looking at what is
    on disk.
    """

    def __init__(self, *, fail_on: int | None = None) -> None:
        self.calls = 0
        self.fail_on = fail_on
        self.log: list[str] = []

    def __call__(self, fileno: int) -> None:
        self.calls += 1
        self.log.append(f"fsync#{self.calls}")
        if self.fail_on is not None and self.calls == self.fail_on:
            raise OSError(f"simulated power loss at fsync #{self.calls}")
        os.fsync(fileno)


class RecordingReplace:
    """``os.replace`` that logs, and can fail at a chosen call."""

    def __init__(self, *, fail_on: int | None = None) -> None:
        self.calls = 0
        self.fail_on = fail_on
        self.log: list[str] = []

    def __call__(self, src: Any, dst: Any) -> None:
        self.calls += 1
        self.log.append(f"replace#{self.calls}")
        if self.fail_on is not None and self.calls == self.fail_on:
            raise OSError(f"simulated power loss at replace #{self.calls}")
        os.replace(src, dst)


class FakeDriver:
    """An in-memory ``RemoteDriver``. The only thing that "costs money".

    It counts submissions. Every test in this lane that could produce a
    second POST asserts on ``submit_calls``, because the invariant the
    whole wave exists for is a number, not a feeling.

    ``on_submit`` runs INSIDE :meth:`submit`, before anything is
    returned, which is how the ordering rule is proved: the hook reads
    the ledger file straight off disk at the instant the socket would
    open.
    """

    provider_name = "fixture"

    def __init__(self, *, receipts: list[SubmissionReceipt] | None = None,
                 submit_error: BaseException | None = None,
                 snapshots: dict[str, RemoteTaskSnapshot] | None = None,
                 recent: tuple[RemoteTaskSnapshot, ...] | None = None,
                 list_error: BaseException | None = None,
                 retrieve_error: BaseException | None = None,
                 on_submit: Callable[[SubmissionPlan], None] | None = None
                 ) -> None:
        self._receipts = list(receipts or [])
        self._submit_error = submit_error
        self.snapshots = dict(snapshots or {})
        self._recent = recent
        self._list_error = list_error
        self._retrieve_error = retrieve_error
        self._on_submit = on_submit
        self.submit_calls: list[SubmissionPlan] = []
        self.retrieve_calls: list[str] = []
        self.list_calls: list[int] = []

    # -- the paid one --------------------------------------------------

    def submit(self, plan: SubmissionPlan) -> SubmissionReceipt:
        self.submit_calls.append(plan)
        if self._on_submit is not None:
            self._on_submit(plan)
        if self._submit_error is not None:
            raise self._submit_error
        if not self._receipts:
            raise AssertionError("the fake driver was asked to submit more "
                                 "times than the test allowed for")
        return self._receipts.pop(0)

    # -- the free ones -------------------------------------------------

    def preflight(self) -> PreflightReport:
        return PreflightReport(provider=self.provider_name, reachable=True,
                               authenticated=True)

    def retrieve(self, remote_task_id: str) -> RemoteTaskSnapshot:
        self.retrieve_calls.append(remote_task_id)
        if self._retrieve_error is not None:
            raise self._retrieve_error
        try:
            return self.snapshots[remote_task_id]
        except KeyError:
            raise AssertionError(
                f"the test staged no snapshot for {remote_task_id!r}")

    def stream(self, remote_task_id: str, on_update: Any, *,
               silence_timeout: float) -> RemoteTaskSnapshot | None:
        return None

    def list_recent(self, *, limit: int) -> tuple[RemoteTaskSnapshot, ...]:
        self.list_calls.append(limit)
        if self._list_error is not None:
            raise self._list_error
        if self._recent is None:
            # The protocol is explicit: a provider that cannot list its
            # recent tasks RAISES. Returning () would be
            # indistinguishable from "you have no tasks" and would
            # licence a duplicate payment.
            raise NotImplementedError(
                "this provider cannot list recent tasks")
        return self._recent

    def download_plan(self, snapshot: RemoteTaskSnapshot) -> tuple:
        return ()


# ---------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------


def make_slot(slot_id: str = "slot-a", *, campaign_id: str = CAMPAIGN,
              seed: int = 7, **overrides: Any) -> CandidateSlot:
    kwargs: dict[str, Any] = dict(
        campaign_id=campaign_id,
        slot_id=slot_id,
        provider="fixture",
        policy_id="full-figure",
        policy_version="1.0.0",
        policy_digest=sha("policy"),
        reference_pack_digest=sha("pack"),
        ordered_view_digests=(sha("front"), sha("side")),
        subject="beeruz",
        mode="multi-view",
        seed=seed,
    )
    kwargs.update(overrides)
    return CandidateSlot(**kwargs)


def make_plan(slot: CandidateSlot, **overrides: Any) -> SubmissionPlan:
    kwargs: dict[str, Any] = dict(
        slot=slot,
        endpoint_key="generate",
        payload={"opaque": "provider-namespaced", "seed": slot.seed},
        images=(b"\x89PNG-front", b"\x89PNG-side"),
    )
    kwargs.update(overrides)
    return SubmissionPlan(**kwargs)


def make_auth(*, campaign_id: str = CAMPAIGN, max_tasks: int = 4,
              token: str | None = TOKEN, **overrides: Any
              ) -> SpendAuthorization:
    kwargs: dict[str, Any] = dict(
        campaign_id=campaign_id,
        granted_by="gary",
        granted_utc="2026-08-30T00:00:00Z",
        max_tasks=max_tasks,
        max_credits=None,
        confirm_token_supplied=token,
        note="test grant",
    )
    kwargs.update(overrides)
    return SpendAuthorization(**kwargs)


def snapshot(task_id: str, state: RemoteState = RemoteState.SUCCEEDED_REMOTE,
             **overrides: Any) -> RemoteTaskSnapshot:
    kwargs: dict[str, Any] = dict(remote_task_id=task_id, state=state,
                                  raw_status=state.value)
    kwargs.update(overrides)
    return RemoteTaskSnapshot(**kwargs)


def receipt(task_id: str = "remote-task-1", **overrides: Any
            ) -> SubmissionReceipt:
    kwargs: dict[str, Any] = dict(remote_task_id=task_id,
                                  submitted_utc="2026-08-30T00:00:01Z",
                                  http_status=200, endpoint_key="generate")
    kwargs.update(overrides)
    return SubmissionReceipt(**kwargs)


# ---------------------------------------------------------------------
# Reading what was actually written
# ---------------------------------------------------------------------


def read_raw(ledger: CampaignLedger, slot_id: str) -> dict[str, Any]:
    """The record as bytes on disk, parsed. Never via the object."""
    return json.loads(ledger.path_for(slot_id).read_text(encoding="utf-8"))


def all_written_bytes(root: Path) -> str:
    """Every byte this lane wrote under *root*, concatenated.

    "No secret appears in any written byte" is only a claim if you look
    at all of them, including the lock and the grant.
    """
    chunks = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            chunks.append(path.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(chunks)


def temp_files(root: Path) -> list[Path]:
    """Any half-written temp file left behind. Must always be empty."""
    return sorted(root.rglob("*.tmp"))


def grant(ledger: CampaignLedger, *, token: str | None = TOKEN,
          batch_limit: int = 4, max_tasks: int = 4,
          max_credits: int | None = None, **overrides: Any):
    """Store the campaign's one durable spend grant. Spends nothing."""
    return ledger.grant_spend(
        make_auth(campaign_id=ledger.campaign_id, max_tasks=max_tasks,
                  token=token, max_credits=max_credits, **overrides),
        expected_confirm_token=token, batch_limit=batch_limit)


def run_to_authorized(ledger: CampaignLedger, slot: CandidateSlot, *,
                      batch_limit: int = 4,
                      token: str | None = TOKEN,
                      max_tasks: int = 4,
                      max_credits: int | None = None,
                      api_key_fingerprint: Any = None) -> None:
    """Prepare, grant and authorise one slot. Spends nothing."""
    ledger.prepare(slot, ordered_view_ids=["front", "side"],
                   api_key_fingerprint=api_key_fingerprint)
    if ledger.load_grant(expected_confirm_token=token) is None:
        ledger.grant_spend(
            make_auth(campaign_id=slot.campaign_id, max_tasks=max_tasks,
                      token=token, max_credits=max_credits),
            expected_confirm_token=token, batch_limit=batch_limit)
    ledger.authorize(slot.slot_id, expected_confirm_token=token,
                     batch_limit=batch_limit)
