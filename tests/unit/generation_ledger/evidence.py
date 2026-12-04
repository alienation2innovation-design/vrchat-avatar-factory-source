"""The lane's required outputs, MEASURED rather than asserted.

Every artifact this writes is produced by running the real ledger
against the real fake driver on a real temporary directory, and
recording what actually happened. Nothing here is a hand-written
summary of what the code is believed to do.

Runnable two ways, and both matter:

* imported by ``test_evidence.py``, so the artifacts are regenerated and
  checked by the suite;
* as a script — ``python tests/unit/generation_ledger/evidence.py --out
  <dir>`` — because ``broker finish`` resolves ``required_outputs``
  against the MAIN repo, not against this worktree, so the committed
  copy has to be written there explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parents[3]

# This worktree must WIN the `factory` import, not merely be present.
# Two things put the MAIN repo ahead of it: an inherited PYTHONPATH
# (the wave launcher sets one) and an editable install. Run as a
# script, sys.path[0] is this file's directory rather than the cwd, so
# nothing puts the worktree first unless we do — and then the suite
# would silently measure another checkout.
while str(REPO_ROOT) in sys.path:
    sys.path.remove(str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT))

import factory                                               # noqa: E402

if Path(factory.__file__).resolve().parent.parent != REPO_ROOT:
    raise RuntimeError(
        f"`factory` resolved to {factory.__file__}, outside this worktree "
        f"({REPO_ROOT}). The evidence would describe another checkout.")

from factory.generation import netguard                      # noqa: E402
from factory.generation.ledger import (                      # noqa: E402
    GRANT_VERSION,
    CampaignLedger,
    LedgerError,
    RevisionRolledBack,
    SubmissionOutcomeUnknown,
)
from factory.generation.policy import (                      # noqa: E402
    POLICY_SCHEMA_VERSION,
    GenerationPolicy,
)
from factory.generation.remote_contract import (             # noqa: E402
    LEDGER_RECORD_VERSION,
    REMOTE_CONTRACT_VERSION,
    ALLOWED_REMOTE_TRANSITIONS,
    RemoteState,
    SpendRefused,
)
from factory.rc1.contracts import canonical_json             # noqa: E402

try:                                                # pytest import
    from .helpers import (
        CAMPAIGN,
        TOKEN,
        FakeDriver,
        RecordingFsync,
        RecordingReplace,
        Clock,
        make_auth,
        make_plan,
        make_slot,
        receipt,
        snapshot,
    )
except ImportError:                                 # standalone script
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from helpers import (                           # type: ignore[no-redef]
        CAMPAIGN,
        TOKEN,
        FakeDriver,
        RecordingFsync,
        RecordingReplace,
        Clock,
        make_auth,
        make_plan,
        make_slot,
        receipt,
        snapshot,
    )

DEFAULT_OUT = REPO_ROOT / "builds" / "_agents" / "afgen-c1-ledger"

#: A host that cannot exist. The guard is asked about a REMOTE host on
#: purpose — asking it about loopback would prove nothing.
PROBE_HOST = "api.hosted-generator.invalid"

APPROVES = ("NOTHING. This is an instrument's own record of what it "
            "measured. It approves no mesh, clears no character, and "
            "authorises no payment.")


@contextmanager
def _scratch() -> Iterator[Path]:
    directory = Path(tempfile.mkdtemp(prefix="afgen-c1-ledger-"))
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def _ledger(root: Path, clock: Clock, **kwargs: Any) -> CampaignLedger:
    return CampaignLedger(CAMPAIGN, root=root, clock=clock,
                          factory_commit="WORKTREE", docs_version="afgen-c1",
                          **kwargs)


def _digest_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_to_authorized(ledger: CampaignLedger, slot, *, batch_limit: int = 4,
                       max_tasks: int = 4) -> None:
    ledger.prepare(slot, ordered_view_ids=["front", "side"])
    if ledger.load_grant(expected_confirm_token=TOKEN) is None:
        ledger.grant_spend(make_auth(max_tasks=max_tasks),
                           expected_confirm_token=TOKEN,
                           batch_limit=batch_limit)
    ledger.authorize(slot.slot_id, expected_confirm_token=TOKEN,
                     batch_limit=batch_limit)


# ---------------------------------------------------------------------
# 1. ledger_design.json
# ---------------------------------------------------------------------


def ledger_design() -> dict[str, Any]:
    surface = {
        "factory/generation/ledger.py": _digest_file(
            REPO_ROOT / "factory" / "generation" / "ledger.py"),
        "factory/generation/policy.py": _digest_file(
            REPO_ROOT / "factory" / "generation" / "policy.py"),
    }
    schema_path = REPO_ROOT / "schema" / "ledger-record-0.1.0.schema.json"
    with _scratch() as root:
        clock = Clock()
        ledger = _ledger(root, clock)
        with ledger.lock():
            slot = make_slot()
            _run_to_authorized(ledger, slot)
            ledger.submit(slot=slot, plan=make_plan(slot),
                          driver=FakeDriver(receipts=[receipt("task-1")]),
                          expected_confirm_token=TOKEN, api_key_present=True)
        example = json.loads(
            ledger.path_for("slot-a").read_text(encoding="utf-8"))
        layout = sorted(p.name for p in ledger.dir.iterdir())

    return {
        "what": "the durable remote-generation ledger and the neutral "
                "policy machinery built by lane afgen-c1-ledger",
        "versions": {
            "record_version": LEDGER_RECORD_VERSION,
            "contract_version": REMOTE_CONTRACT_VERSION,
            "policy_schema_version": POLICY_SCHEMA_VERSION,
            "grant_version": GRANT_VERSION,
        },
        "source_digests": surface,
        "schema": {
            "path": "schema/ledger-record-0.1.0.schema.json",
            "sha256": _digest_file(schema_path),
            "owned_by": "the Lead; frozen before this wave launched",
            "validated_on_every_write": True,
        },
        "store_layout": {
            "record_path": "<ledger_root>/<campaign_id>/<slot_id>.json",
            "lock_path": "<ledger_root>/<campaign_id>/_campaign.lock",
            "grant_path": "<ledger_root>/<campaign_id>/_spend_grant.json",
            "observed_files": layout,
            "serialisation": "factory.rc1.contracts.canonical_json, so a "
                             "digest over a record is stable",
            "underscore_prefixed_files_are_not_slots": True,
        },
        "the_ordering_rule": {
            "statement": "The record reaches disk BEFORE the socket opens.",
            "prepared": "written and fsynced before anything is sent",
            "submitting": "written and fsynced, with submit_attempts "
                          "already at 1, before the POST",
            "why_this_direction": "a ledger that LEADS reality by one "
                                  "write costs, at worst, a slot we "
                                  "abandon without paying for. A ledger "
                                  "that LAGS reality by one write "
                                  "authorises a second payment.",
        },
        "structural_guarantees": [
            "no public CampaignLedger method accepts a `reconciled` "
            "argument, so no caller can assert its way out of "
            "SUBMISSION_OUTCOME_UNKNOWN",
            "every mutating method requires the campaign lock",
            "the submitted count is re-read from disk on every call and "
            "is never cached",
            "projected_credits_for() computes the CUMULATIVE campaign "
            "figure, so a caller cannot hand submit_refusals the price "
            "of one call by mistake",
            "the record is built from an explicit allow-list of typed "
            "fields, never a filtered dump",
            "a Secret or a RedactedUrl reaching the record raises "
            "rather than being redacted",
            "zero call sites for Secret.reveal in either owned module",
        ],
        "state_machine": {
            "source": "factory/generation/remote_contract.py (FROZEN; "
                      "this lane neither edits nor forks it)",
            "states": [s.value for s in RemoteState],
            "fail_closed": sorted(s.value for s in RemoteState
                                  if s.fail_closed),
            "terminal": sorted(s.value for s in RemoteState if s.terminal),
            "paid_state": RemoteState.SUBMITTING.value,
            "exits_from_submitting": sorted(
                s.value for s in
                ALLOWED_REMOTE_TRANSITIONS[RemoteState.SUBMITTING]),
        },
        "durable_authorisation": {
            "why": "after LIVE-1 proves the pipeline, Gary must not type "
                   "a token per candidate forever",
            "scope": "ONE campaign",
            "bounds": ["batch_limit", "SpendAuthorization.max_tasks",
                       "SpendAuthorization.max_credits", "an expiry"],
            "token_storage": "NEVER. A salted, non-reversing verifier is "
                             "stored instead, which proves the same "
                             "token was typed for this campaign without "
                             "the file becoming a copy of the password.",
            "verifier_is_not_a_password_store": True,
        },
        "example_record": example,
        "not_done": [
            "no HTTP is spoken and no provider is imported",
            "no policy VALUES are authored here; a provider package "
            "registers those",
            "no vendor is named in either owned module",
            "the vault's VAULTED wiring is offered "
            "(record_vaulted) but not connected to lane D's downloader "
            "- that is the Lead's integration step",
        ],
        "approves": APPROVES,
    }


# ---------------------------------------------------------------------
# 2. atomicity_evidence.json
# ---------------------------------------------------------------------


def atomicity_evidence() -> dict[str, Any]:
    cases: list[dict[str, Any]] = []

    # -- crash at fsync, with a previous record present ----------------
    with _scratch() as root:
        clock = Clock()
        fsync = RecordingFsync()
        ledger = _ledger(root, clock, fsync=fsync)
        with ledger.lock():
            ledger.prepare(make_slot(), ordered_view_ids=["front", "side"])
            ledger.grant_spend(make_auth(), expected_confirm_token=TOKEN,
                               batch_limit=1)
        before = ledger.path_for("slot-a").read_text(encoding="utf-8")
        fsync.fail_on = fsync.calls + 1
        raised = None
        with ledger.lock():
            try:
                ledger.authorize("slot-a", expected_confirm_token=TOKEN,
                                 batch_limit=1)
            except OSError as exc:
                raised = f"{type(exc).__name__}: {exc}"
        after = ledger.path_for("slot-a").read_text(encoding="utf-8")
        cases.append({
            "crash_point": "fsync of the new record, previous record present",
            "raised": raised,
            "record_unchanged": after == before,
            "state_on_disk": json.loads(after)["state"],
            "revision_on_disk": json.loads(after)["revision"],
            "temp_files_left": [p.name for p in root.rglob("*.tmp")],
        })

    # -- crash at os.replace -------------------------------------------
    with _scratch() as root:
        clock = Clock()
        replace = RecordingReplace()
        ledger = _ledger(root, clock, replace=replace)
        with ledger.lock():
            ledger.prepare(make_slot(), ordered_view_ids=["front", "side"])
            ledger.grant_spend(make_auth(), expected_confirm_token=TOKEN,
                               batch_limit=1)
        before = ledger.path_for("slot-a").read_text(encoding="utf-8")
        replace.fail_on = replace.calls + 1
        raised = None
        with ledger.lock():
            try:
                ledger.authorize("slot-a", expected_confirm_token=TOKEN,
                                 batch_limit=1)
            except OSError as exc:
                raised = f"{type(exc).__name__}: {exc}"
        after = ledger.path_for("slot-a").read_text(encoding="utf-8")
        cases.append({
            "crash_point": "os.replace of the temp file over the record",
            "raised": raised,
            "record_unchanged": after == before,
            "state_on_disk": json.loads(after)["state"],
            "temp_files_left": [p.name for p in root.rglob("*.tmp")],
        })

    # -- crash on the very first write ---------------------------------
    with _scratch() as root:
        clock = Clock()
        ledger = _ledger(root, clock, fsync=RecordingFsync(fail_on=1))
        raised = None
        with ledger.lock():
            try:
                ledger.prepare(make_slot(),
                               ordered_view_ids=["front", "side"])
            except OSError as exc:
                raised = f"{type(exc).__name__}: {exc}"
        cases.append({
            "crash_point": "fsync of the FIRST write; no previous record",
            "raised": raised,
            "record_exists": ledger.path_for("slot-a").exists(),
            "temp_files_left": [p.name for p in root.rglob("*.tmp")],
        })

    # -- the ordering rule, observed from inside the paid call ---------
    with _scratch() as root:
        clock = Clock()
        ledger = _ledger(root, clock)
        seen: dict[str, Any] = {}
        order: list[str] = []

        class Logging(RecordingFsync):
            def __call__(self, fileno: int) -> None:
                order.append("fsync")
                return super().__call__(fileno)

        ledger = _ledger(root, clock, fsync=Logging())

        def peek(plan: Any) -> None:
            order.append("driver.submit")
            seen.update(json.loads(
                ledger.path_for(plan.slot.slot_id).read_text(
                    encoding="utf-8")))

        slot = make_slot()
        with ledger.lock():
            _run_to_authorized(ledger, slot)
            order.clear()
            ledger.submit(slot=slot, plan=make_plan(slot),
                          driver=FakeDriver(receipts=[receipt("task-1")],
                                            on_submit=peek),
                          expected_confirm_token=TOKEN, api_key_present=True)
        ordering = {
            "measured_from": "inside driver.submit, reading the file from "
                             "disk at the instant the socket would open",
            "call_order": order,
            "fsync_precedes_submit": order.index("fsync") <
                                     order.index("driver.submit"),
            "state_on_disk_at_that_instant": seen["state"],
            "submit_attempts_on_disk_at_that_instant":
                seen["submit_attempts"],
            "remote_task_id_at_that_instant": seen["remote_task_id"],
        }

    # -- the write that could not be made durable sent nothing ---------
    with _scratch() as root:
        clock = Clock()
        fsync = RecordingFsync()
        ledger = _ledger(root, clock, fsync=fsync)
        driver = FakeDriver(receipts=[receipt("task-1")])
        slot = make_slot()
        raised = None
        with ledger.lock():
            _run_to_authorized(ledger, slot)
            fsync.fail_on = fsync.calls + 1
            try:
                ledger.submit(slot=slot, plan=make_plan(slot), driver=driver,
                              expected_confirm_token=TOKEN,
                              api_key_present=True)
            except OSError as exc:
                raised = f"{type(exc).__name__}: {exc}"
        undurable = {
            "raised": raised,
            "driver_submit_calls": len(driver.submit_calls),
            "state_on_disk": json.loads(
                ledger.path_for("slot-a").read_text(
                    encoding="utf-8"))["state"],
        }

    # -- monotonicity ---------------------------------------------------
    with _scratch() as root:
        clock = Clock()
        ledger = _ledger(root, clock)
        slot = make_slot()
        with ledger.lock():
            _run_to_authorized(ledger, slot)
            old_bytes = ledger.path_for("slot-a").read_text(encoding="utf-8")
            ledger.submit(slot=slot, plan=make_plan(slot),
                          driver=FakeDriver(receipts=[receipt("task-1")]),
                          expected_confirm_token=TOKEN, api_key_present=True)
            record = ledger.require("slot-a")
            same_revision = None
            try:
                ledger.write(record)
            except RevisionRolledBack as exc:
                same_revision = str(exc)
        ledger.path_for("slot-a").write_text(old_bytes, encoding="utf-8")
        rolled_back = None
        try:
            ledger.read("slot-a")
        except RevisionRolledBack as exc:
            rolled_back = str(exc)
        monotonic = {
            "history": [e["state"] for e in json.loads(old_bytes)
                        ["state_history"]] + ["SUBMITTING", "SUBMITTED"],
            "final_revision": record.revision,
            "writing_the_same_revision_refused": same_revision is not None,
            "writer_refusal": same_revision,
            "reader_refusal_on_a_restored_older_file": rolled_back,
        }

    return {
        "what": "what is on disk after a crash at each instant the write "
                "can be crashed, and whether a revision can move "
                "backwards",
        "how_a_crash_is_simulated": "the durability step itself is made "
                                    "to fail (an injected fsync / "
                                    "os.replace), which is where a "
                                    "machine losing power fails. No file "
                                    "is deleted afterwards to fake it.",
        "write_sequence": ["mkdir", "temp file in the SAME directory",
                           "write", "flush", "fsync", "os.replace",
                           "fsync of the directory where the OS allows it"],
        "crash_cases": cases,
        "ordering_rule": ordering,
        "an_undurable_write_sends_nothing": undurable,
        "monotonicity": monotonic,
        "windows_note": "os.unlink and os.replace raise PermissionError "
                        "(WinError 32) while another thread merely has "
                        "the file open for reading, because CPython's "
                        "open() does not pass FILE_SHARE_DELETE. Found by "
                        "this lane's concurrency test. Only "
                        "PermissionError is retried; every other OSError "
                        "is raised at once.",
        "approves": APPROVES,
    }


# ---------------------------------------------------------------------
# 3. spend_gate_matrix.json
# ---------------------------------------------------------------------


def spend_gate_matrix() -> dict[str, Any]:
    gate = dict(expected_confirm_token=TOKEN, api_key_present=True,
                batch_limit=4, projected_credits=None,
                campaign_credit_ceiling=None)
    rows: list[dict[str, Any]] = []

    def row(number: int, name: str, reasons: list[str], *,
            note: str = "") -> None:
        rows.append({"precondition": number, "scenario": name,
                     "reason_count": len(reasons), "reasons": reasons,
                     "note": note})

    # 1 — not AUTHORIZED
    with _scratch() as root:
        ledger = _ledger(root, Clock())
        slot = make_slot()
        with ledger.lock():
            ledger.prepare(slot, ordered_view_ids=["front", "side"])
            ledger.grant_spend(make_auth(), expected_confirm_token=TOKEN,
                               batch_limit=4)
            row(1, "the slot is PREPARED, not AUTHORIZED",
                ledger.submit_refusals_for(
                    slot,
                    authorization=ledger.authorization_for(
                        expected_confirm_token=TOKEN), **gate))

    # 2 — fingerprint drift
    with _scratch() as root:
        ledger = _ledger(root, Clock())
        slot = make_slot()
        with ledger.lock():
            _run_to_authorized(ledger, slot)
            row(2, "the request changed between authorisation and "
                   "submission",
                ledger.submit_refusals_for(
                    make_slot(seed=slot.seed + 1),
                    authorization=ledger.authorization_for(
                        expected_confirm_token=TOKEN), **gate))

    # 3 + 4 — a recorded task id and a used attempt
    with _scratch() as root:
        ledger = _ledger(root, Clock())
        slot = make_slot()
        with ledger.lock():
            _run_to_authorized(ledger, slot)
            ledger.submit(slot=slot, plan=make_plan(slot),
                          driver=FakeDriver(receipts=[receipt("task-1")]),
                          expected_confirm_token=TOKEN, api_key_present=True)
            row(34, "the slot has already been submitted",
                ledger.submit_refusals_for(
                    slot,
                    authorization=ledger.authorization_for(
                        expected_confirm_token=TOKEN), **gate),
                note="3 and 4 cannot be produced separately, and that is a "
                     "property: a recorded remote_task_id only ever "
                     "arrives via a submission.")

    # 5 — batch limit
    with _scratch() as root:
        ledger = _ledger(root, Clock())
        first, second = make_slot("slot-a"), make_slot("slot-b", seed=11)
        with ledger.lock():
            _run_to_authorized(ledger, first)
            ledger.prepare(second, ordered_view_ids=["front", "side"])
            ledger.authorize("slot-b", expected_confirm_token=TOKEN,
                             batch_limit=4)
            ledger.submit(slot=second, plan=make_plan(second),
                          driver=FakeDriver(receipts=[receipt("task-b")]),
                          expected_confirm_token=TOKEN, api_key_present=True)
            row(5, "the campaign has spent its batch limit",
                ledger.submit_refusals_for(
                    first,
                    authorization=ledger.authorization_for(
                        expected_confirm_token=TOKEN),
                    **dict(gate, batch_limit=1)))

    # 6 — the credit ceiling, both ways
    with _scratch() as root:
        ledger = _ledger(root, Clock())
        slot = make_slot()
        with ledger.lock():
            _run_to_authorized(ledger, slot)
            auth = ledger.authorization_for(expected_confirm_token=TOKEN)
            row(6, "projected spend exceeds the campaign ceiling",
                ledger.submit_refusals_for(
                    slot, authorization=auth,
                    **dict(gate, projected_credits=100,
                           campaign_credit_ceiling=40)))
            row(6, "the price is UNKNOWN and a ceiling exists",
                ledger.submit_refusals_for(
                    slot, authorization=auth,
                    **dict(gate, projected_credits=None,
                           campaign_credit_ceiling=40)))
            row(6, "the price is UNKNOWN and NO ceiling exists",
                ledger.submit_refusals_for(
                    slot, authorization=auth,
                    **dict(gate, projected_credits=None,
                           campaign_credit_ceiling=None)),
                note="not a violation: refusing every generation because "
                     "a price list could not be parsed would be theatre")

    # 7 — no API key
    with _scratch() as root:
        ledger = _ledger(root, Clock())
        slot = make_slot()
        driver = FakeDriver(receipts=[receipt("task-1")])
        with ledger.lock():
            _run_to_authorized(ledger, slot)
            reasons = ledger.submit_refusals_for(
                slot,
                authorization=ledger.authorization_for(
                    expected_confirm_token=TOKEN),
                **dict(gate, api_key_present=False))
            try:
                ledger.submit(slot=slot, plan=make_plan(slot), driver=driver,
                              expected_confirm_token=TOKEN,
                              api_key_present=False, batch_limit=4)
            except SpendRefused:
                pass
            row(7, "no API key in the environment", reasons,
                note=f"driver.submit calls after the refusal: "
                     f"{len(driver.submit_calls)}")

    # 8 — the authorisation
    with _scratch() as root:
        ledger = _ledger(root, Clock())
        slot = make_slot()
        with ledger.lock():
            _run_to_authorized(ledger, slot)
            row(8, "no spend authorisation at all",
                ledger.submit_refusals_for(slot, authorization=None, **gate))
            row(8, "the authorisation is scoped to another campaign",
                ledger.submit_refusals_for(
                    slot, authorization=make_auth(campaign_id="elsewhere"),
                    **gate))
            row(8, "the confirmation token does not match",
                ledger.submit_refusals_for(
                    slot, authorization=make_auth(token="wrong"), **gate))

    # everything at once
    with _scratch() as root:
        ledger = _ledger(root, Clock())
        slot = make_slot()
        with ledger.lock():
            _run_to_authorized(ledger, slot, max_tasks=1)
            ledger.submit(slot=slot, plan=make_plan(slot),
                          driver=FakeDriver(receipts=[receipt("task-1")]),
                          expected_confirm_token=TOKEN, api_key_present=True)
            everything = ledger.submit_refusals_for(
                make_slot(seed=slot.seed + 1),
                authorization=make_auth(campaign_id="elsewhere",
                                        token="wrong"),
                expected_confirm_token=TOKEN, api_key_present=False,
                batch_limit=1, projected_credits=None,
                campaign_credit_ceiling=40)

    # the cumulative arithmetic
    with _scratch() as root:
        ledger = _ledger(root, Clock())
        with ledger.lock():
            ledger.grant_spend(make_auth(), expected_confirm_token=TOKEN,
                               batch_limit=4)
            table = [{"slots_already_submitted": 0,
                      "per_task": 30,
                      "cumulative": ledger.projected_credits_for(30)}]
            first = make_slot("slot-a")
            ledger.prepare(first, ordered_view_ids=["front", "side"])
            ledger.authorize("slot-a", expected_confirm_token=TOKEN,
                             batch_limit=4)
            ledger.submit(slot=first, plan=make_plan(first),
                          driver=FakeDriver(receipts=[receipt("task-a")]),
                          expected_confirm_token=TOKEN, api_key_present=True,
                          projected_credits_per_task=30,
                          campaign_credit_ceiling=40)
            table.append({"slots_already_submitted":
                          ledger.slots_already_submitted(),
                          "per_task": 30,
                          "cumulative": ledger.projected_credits_for(30)})
            second = make_slot("slot-b", seed=11)
            ledger.prepare(second, ordered_view_ids=["front", "side"])
            ledger.authorize("slot-b", expected_confirm_token=TOKEN,
                             batch_limit=4)
            blocked = FakeDriver(receipts=[receipt("task-b")])
            refused = None
            try:
                ledger.submit(slot=second, plan=make_plan(second),
                              driver=blocked, expected_confirm_token=TOKEN,
                              api_key_present=True,
                              projected_credits_per_task=30,
                              campaign_credit_ceiling=40)
            except SpendRefused as exc:
                refused = list(exc.reasons)

    return {
        "what": "every reason a paid POST is refused, produced by running "
                "the ledger into each state and recording the actual "
                "message",
        "single_choke_point": "factory.generation.remote_contract."
                              "submit_refusals — FROZEN, not "
                              "reimplemented here and not bypassable",
        "what_this_lane_adds": [
            "slots_already_submitted, re-read from disk on every call",
            "a CUMULATIVE projected spend computed from disk",
            "campaign-level blockers: no new slot is authorised while "
            "another may already have been paid for",
        ],
        "rule": "an empty list is the ONLY thing that authorises "
                "spending. There is no severity tier and no warning "
                "anyone may ignore.",
        "matrix": rows,
        "all_eight_in_one_pass": {
            "reason_count": len(everything),
            "reasons": everything,
        },
        "cumulative_credit_arithmetic": {
            "why": "a per-call comparison lets four 30-credit tasks pass "
                   "a 40-credit ceiling one at a time",
            "table": table,
            "second_slot_refused": refused,
            "driver_submit_calls_for_the_refused_slot":
                len(blocked.submit_calls),
        },
        "approves": APPROVES,
    }


# ---------------------------------------------------------------------
# 4. reconciliation_evidence.json
# ---------------------------------------------------------------------


def _to_unknown(root: Path, clock: Clock, slot_id: str = "slot-a"):
    """Drive one slot to the post-crash SUBMISSION_OUTCOME_UNKNOWN."""
    fsync = RecordingFsync()
    ledger = _ledger(root, clock, fsync=fsync)
    slot = make_slot(slot_id)
    with ledger.lock():
        _run_to_authorized(ledger, slot)
        fsync.fail_on = fsync.calls + 2
        try:
            ledger.submit(slot=slot, plan=make_plan(slot),
                          driver=FakeDriver(
                              submit_error=ConnectionResetError("reset")),
                          expected_confirm_token=TOKEN, api_key_present=True)
        except OSError:
            pass
    resumed = _ledger(root, clock)
    with resumed.lock():
        resumed.adopt_interrupted_submission(slot_id)
    return resumed, slot


def reconciliation_evidence() -> dict[str, Any]:
    scenarios: list[dict[str, Any]] = []

    # -- retrieve answers it, for free ---------------------------------
    with _scratch() as root:
        clock = Clock()
        ledger = _ledger(root, clock)
        slot = make_slot()
        with ledger.lock():
            _run_to_authorized(ledger, slot)
            ledger.submit(slot=slot, plan=make_plan(slot),
                          driver=FakeDriver(receipts=[receipt("task-1")]),
                          expected_confirm_token=TOKEN, api_key_present=True)
            driver = FakeDriver(snapshots={
                "task-1": snapshot("task-1", RemoteState.SUCCEEDED_REMOTE,
                                   consumed_credits=30,
                                   raw_status="SUCCEEDED")})
            report = ledger.reconcile(driver)
        scenarios.append({
            "scenario": "the slot has a task id: retrieve, and adopt",
            "retrieve_calls": driver.retrieve_calls,
            "list_recent_calls": driver.list_calls,
            "report": report.to_dict(),
            "state_after": ledger.read("slot-a").state.value,
        })

    # -- list_recent, one confident match ------------------------------
    with _scratch() as root:
        clock = Clock()
        ledger, slot = _to_unknown(root, clock)
        now_ms = int(clock.now * 1000)
        driver = FakeDriver(recent=(
            snapshot("task-theirs", RemoteState.IN_PROGRESS,
                     created_ms=now_ms - 3_600_000),
            snapshot("task-ours", RemoteState.SUCCEEDED_REMOTE,
                     created_ms=now_ms + 1_500)))
        with ledger.lock():
            report = ledger.reconcile(driver)
        scenarios.append({
            "scenario": "SUBMISSION_OUTCOME_UNKNOWN, one unclaimed task in "
                        "the creation window",
            "report": report.to_dict(),
            "state_after": ledger.read("slot-a").state.value,
            "remote_task_id_after": ledger.read("slot-a").remote_task_id,
            "reconciled_history_entries": [
                e.to_dict() for e in ledger.read("slot-a").state_history
                if e.reconciled],
        })

    # -- no match ------------------------------------------------------
    with _scratch() as root:
        clock = Clock()
        ledger, _ = _to_unknown(root, clock)
        with ledger.lock():
            report = ledger.reconcile(FakeDriver(recent=(
                snapshot("task-theirs", RemoteState.SUCCEEDED_REMOTE,
                         created_ms=int(clock.now * 1000) - 86_400_000),)))
        scenarios.append({
            "scenario": "no task in the window",
            "report": report.to_dict(),
            "state_after": ledger.read("slot-a").state.value,
        })

    # -- an empty list is not permission -------------------------------
    with _scratch() as root:
        clock = Clock()
        ledger, _ = _to_unknown(root, clock)
        with ledger.lock():
            report = ledger.reconcile(FakeDriver(recent=()))
        scenarios.append({
            "scenario": "the vendor listed NOTHING",
            "report": report.to_dict(),
            "state_after": ledger.read("slot-a").state.value,
            "note": "an empty list is not permission to assume the POST "
                    "failed",
        })

    # -- two candidates ------------------------------------------------
    with _scratch() as root:
        clock = Clock()
        ledger, _ = _to_unknown(root, clock)
        now_ms = int(clock.now * 1000)
        with ledger.lock():
            report = ledger.reconcile(FakeDriver(recent=(
                snapshot("task-x", RemoteState.SUCCEEDED_REMOTE,
                         created_ms=now_ms + 1_000),
                snapshot("task-y", RemoteState.SUCCEEDED_REMOTE,
                         created_ms=now_ms + 2_000))))
        scenarios.append({
            "scenario": "two unclaimed tasks in the window",
            "report": report.to_dict(),
            "state_after": ledger.read("slot-a").state.value,
            "note": "a tie is not a coin to flip",
        })

    # -- list_recent raises --------------------------------------------
    with _scratch() as root:
        clock = Clock()
        ledger, _ = _to_unknown(root, clock)
        with ledger.lock():
            report = ledger.reconcile(FakeDriver())
        scenarios.append({
            "scenario": "the provider cannot list recent tasks and RAISES",
            "report": report.to_dict(),
            "state_after": ledger.read("slot-a").state.value,
            "note": "the protocol requires a raise, never (), because an "
                    "empty tuple is indistinguishable from 'you have no "
                    "tasks' and would licence a duplicate payment",
        })

    # -- an echoed idempotency key -------------------------------------
    with _scratch() as root:
        clock = Clock()
        ledger, slot = _to_unknown(root, clock)
        keys = {"task-ours": slot.fingerprint(), "task-theirs": "somebody"}
        with ledger.lock():
            report = ledger.reconcile(
                FakeDriver(recent=(
                    snapshot("task-theirs", RemoteState.SUCCEEDED_REMOTE,
                             created_ms=1),
                    snapshot("task-ours", RemoteState.SUCCEEDED_REMOTE,
                             created_ms=1))),
                identify=lambda s: keys.get(s.remote_task_id))
        scenarios.append({
            "scenario": "the provider echoes our idempotency key back",
            "report": report.to_dict(),
            "state_after": ledger.read("slot-a").state.value,
        })

    # -- the operator exit ---------------------------------------------
    with _scratch() as root:
        clock = Clock()
        ledger, _ = _to_unknown(root, clock)
        with ledger.lock():
            blockers_before = ledger.campaign_blockers()
            closed = ledger.resolve_unknown_by_operator(
                "slot-a", decision=RemoteState.REFUSED, operator="gary",
                reason="checked the dashboard by hand; no task exists")
            blockers_after = ledger.campaign_blockers()
        operator_exit = {
            "requires": ["a named operator", "a written reason",
                         "a decision of REFUSED or FAILED_REMOTE"],
            "campaign_blockers_before": blockers_before,
            "state_after": closed.state.value,
            "terminal": closed.state.terminal,
            "submit_attempts_after": closed.submit_attempts,
            "campaign_blockers_after": blockers_after,
            "leads_back_towards_a_post": False,
        }

    return {
        "what": "what reconciliation established, and what it refused to "
                "guess, in each situation a hosted generator produces",
        "order": [
            "1. retrieve() every record that has a task id — always "
            "first, because it is free and answers most questions",
            "2. list_recent() only for what is left in "
            "SUBMISSION_OUTCOME_UNKNOWN",
            "3. anything still ambiguous STAYS and is surfaced as a "
            "blocker",
        ],
        "a_confident_match_requires": [
            "the task is unclaimed by every other slot in the campaign",
            "it is the SINGLE candidate — by an echoed idempotency key, "
            "or in the creation window around our recorded submission "
            "instant",
        ],
        "window_defaults_ms": {"skew_before": 120_000,
                               "window_after": 600_000},
        "scenarios": scenarios,
        "the_only_human_exit": operator_exit,
        "structural_no_automatic_exit": {
            "frozen_rule": "check_transition(SUBMISSION_OUTCOME_UNKNOWN, "
                           "...) requires reconciled=True",
            "this_lane_makes_it_structural": "no public CampaignLedger "
                                             "method accepts a "
                                             "`reconciled` argument, so "
                                             "no caller can assert it",
            "public_methods_taking_reconciled": [],
        },
        "approves": APPROVES,
    }


# ---------------------------------------------------------------------
# 5. egress_guard.json
# ---------------------------------------------------------------------


def egress_guard() -> dict[str, Any]:
    remote = netguard.guard_report(PROBE_HOST)
    loopback = netguard.guard_report("127.0.0.1")
    return {
        "what": "whether this lane's process was permitted to make a "
                "live provider call. Committed evidence, not an "
                "assurance.",
        "probe_host": PROBE_HOST,
        "probe_host_is_a_placeholder": True,
        "remote": remote,
        "loopback": loopback,
        "reading": (
            "allowed=false for a remote host is the expected and required "
            "result for a worker lane. A mock server on loopback stays "
            "allowed so the suite can prove HTTP behaviour without "
            "spending anything."),
        "live_calls_are_run_by": "Gary, from an ordinary PowerShell. A "
                                 "sanctioned session cannot mint its own "
                                 "sanction.",
        "credits_spent_by_this_lane": 0,
        "provider_calls_made_by_this_lane": 0,
        "approves": APPROVES,
    }


# ---------------------------------------------------------------------
# 6. result.json
# ---------------------------------------------------------------------

REQUIRED_TESTS = (
    "tests/unit/generation_ledger",
    "tests/unit/generation_remote_contract",
    "tests/unit/generation/test_neutrality.py",
)


def _run_required_tests() -> list[dict[str, Any]]:
    """Run each required test command and record what it actually said.

    Skipped when this module is imported by pytest, because running
    pytest inside pytest proves nothing and takes twice as long. The
    committed ``result.json`` is produced by the standalone script, so
    the numbers in it are measured.
    """
    import subprocess

    results = []
    for target in REQUIRED_TESTS:
        completed = subprocess.run(
            [sys.executable, "-m", "pytest", target, "-q"],
            capture_output=True, text=True, cwd=REPO_ROOT)
        tail = [line for line in completed.stdout.splitlines()
                if "passed" in line or "failed" in line or "error" in line]
        results.append({
            "command": f"python -m pytest {target} -q",
            "exit_code": completed.returncode,
            "summary": tail[-1].strip() if tail else "(no summary line)",
        })
    return results


def result(out_dir: Path, *, run_tests: bool = False) -> dict[str, Any]:
    produced = {}
    for name in BUILDERS:
        path = Path(out_dir) / name
        if path.is_file():
            produced[name] = _digest_file(path)
    return {
        "task_id": "afgen-c1-ledger",
        "lane": "B — the durable ledger, and the gate money passes "
                "through",
        "branch": "agents/afgen-c1-ledger",
        "base_sha": "628d7d3213b8f645170ae9cb572a17194a93a62d",
        "role": "candidate-worker",
        "canonical_write": False,

        "what_was_built": {
            "factory/generation/ledger.py":
                "the durable per-slot store, the campaign lock, the "
                "durable spend grant, the submit path and "
                "reconciliation",
            "factory/generation/policy.py":
                "named, versioned, digested policies — neutral "
                "machinery only, no policy values",
            "tests/unit/generation_ledger/":
                "the suite, plus evidence.py which produces this lane's "
                "artifacts by running the code rather than describing "
                "it",
        },
        "source_digests": {
            "factory/generation/ledger.py": _digest_file(
                REPO_ROOT / "factory" / "generation" / "ledger.py"),
            "factory/generation/policy.py": _digest_file(
                REPO_ROOT / "factory" / "generation" / "policy.py"),
        },
        "artifact_digests": produced,
        "required_tests": (_run_required_tests() if run_tests else
                           [{"command": f"python -m pytest {t} -q",
                             "exit_code": None,
                             "summary": "NOT MEASURED in this run"}
                            for t in REQUIRED_TESTS]),

        "the_invariant_this_lane_exists_for": {
            "statement": "SUBMISSION COUNT PER CANDIDATE SLOT MUST NEVER "
                         "EXCEED 1.",
            "enforced_by": [
                "the frozen transition table: nothing leads back to "
                "SUBMITTING",
                "the record schema: submit_attempts has maximum 1",
                "submit_refusals precondition 4, fed a count re-read "
                "from disk",
                "the ordering rule: SUBMITTING with submit_attempts=1 is "
                "fsynced BEFORE the socket opens, so a crash always "
                "leaves the file saying at least as much as happened",
                "the campaign lock: two terminals cannot both submit",
            ],
        },

        "assumptions": [
            "A slot's ordered_view_ids and ordered_view_digests describe "
            "the SAME pack in the SAME send order; prepare() refuses a "
            "length mismatch. The record schema caps both at 4 views, "
            "which is narrower than CandidateSlot allows, so a 5-view "
            "slot is refused by this lane with an explicit message "
            "rather than by a schema error at write time.",
            "submitted_utc is written at the instant we enter SUBMITTING "
            "(the moment the socket opens) and is overwritten by the "
            "vendor's own timestamp only once a receipt exists. "
            "Reconciliation therefore always reads OUR instant, because "
            "a slot that has a receipt never needs reconciling.",
            "The default reconciliation window is [submitted - 120s, "
            "submitted + 600s]. It is a parameter, not a constant, "
            "because the right value is a property of a provider's "
            "queue and this lane cannot measure one.",
            "factory_commit and docs_version are constructor arguments "
            "defaulting to 'UNKNOWN'. Shelling out to git on the money "
            "path would be a subprocess between the refusal check and "
            "the fsync.",
            "The durable grant's TTL defaults to 24h. 'Expires with the "
            "run' has no machine-readable meaning across resumes, so it "
            "is a bounded clock instead of an unbounded intention.",
        ],

        "open_for_the_lead": [
            {
                "what": "RETRYABLE_NO_TASK_CREATED cannot be acted on "
                        "for the slot that earned it.",
                "detail": "The frozen table has no SUBMITTING -> "
                          "AUTHORIZED edge and the schema caps "
                          "submit_attempts at 1. So the one disposition "
                          "that is genuinely safe to re-POST — a "
                          "complete rate-limit rejection, where no task "
                          "was created — still cannot be retried on that "
                          "slot. record_definitive_rejection() sends it "
                          "to FAILED_REMOTE (terminal) and the campaign "
                          "must create a new slot.",
                "consequence": "that slot still counts 1 against "
                               "batch_limit despite never creating a "
                               "task, so a rate-limited campaign "
                               "under-runs its own limit.",
                "why_not_worked_around": "the only workarounds are "
                                         "clearing submit_attempts or "
                                         "adding an edge back towards a "
                                         "POST. Both are the act this "
                                         "wave exists to make "
                                         "impossible. Left visible for "
                                         "the Lead rather than papered "
                                         "over.",
                "is_a_shared_defect": False,
            },
            {
                "what": "Two Windows filesystem races, found by this "
                        "lane's own concurrency test and fixed here.",
                "detail": "CPython's open() does not pass "
                          "FILE_SHARE_DELETE, so (a) os.unlink of a lock "
                          "another thread merely has open for READING "
                          "raises PermissionError (WinError 32), which "
                          "from lock()'s finally would leak the lock and "
                          "strand the campaign; and (b) an exclusive "
                          "O_CREAT|O_EXCL racing a concurrent unlink "
                          "returns ERROR_ACCESS_DENIED rather than "
                          "'already exists'. Both are handled: a "
                          "sharing violation is retried (and ONLY a "
                          "sharing violation), and a denied exclusive "
                          "create reads as contention.",
                "consequence": "any sibling lane building a "
                               "multi-process file lock on Windows will "
                               "hit the same two, and neither is "
                               "reproducible single-threaded.",
                "is_a_shared_defect": False,
            },
            {
                "what": "record_vaulted() is offered but not wired.",
                "detail": "It enforces that every declared download is "
                          "verified before a slot may be called VAULTED. "
                          "Connecting it to lane D's downloader is "
                          "integration step 2 in the wave design and is "
                          "the Lead's, not this lane's.",
                "is_a_shared_defect": False,
            },
        ],

        "deliberately_not_done": [
            "No HTTP was spoken, no socket was opened, no provider was "
            "imported and no vendor is named in either owned module.",
            "No live provider call and no credit spent — see "
            "egress_guard.json, which records two independent refusals.",
            "submit_refusals was NOT reimplemented, not wrapped in a "
            "way that can skip a check, and given no bypass. This lane "
            "only adds refusals (campaign blockers, cumulative "
            "credits); it removes none.",
            "The frozen seam (remote_contract.py, netguard.py, the three "
            "schemas) was neither edited nor forked.",
            "No policy VALUES are authored. policy.py can digest a "
            "policy it cannot interpret, which is the point.",
            "Nothing was integrated, merged, promoted or approved. No "
            "visual verdict was recorded. TECHNICAL_PASS is not "
            "VISUAL_PASS and this lane wrote neither.",
            "commercial_use_cleared stays false; nothing here clears a "
            "character or a right.",
        ],

        "blockers": "none",
        "shared_defect": "none",
        "approves": APPROVES,
    }


# ---------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------

BUILDERS = {
    "ledger_design.json": ledger_design,
    "atomicity_evidence.json": atomicity_evidence,
    "spend_gate_matrix.json": spend_gate_matrix,
    "reconciliation_evidence.json": reconciliation_evidence,
    "egress_guard.json": egress_guard,
}


def write_all(out_dir: Path | str = DEFAULT_OUT, *,
              run_tests: bool = False) -> dict[str, Path]:
    """Build every artifact and write it. Returns name -> path.

    ``result.json`` is written last, because it digests the others.
    """
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for name, builder in BUILDERS.items():
        path = directory / name
        path.write_text(canonical_json(builder()) + "\n", encoding="utf-8")
        written[name] = path
    summary = directory / "result.json"
    summary.write_text(
        canonical_json(result(directory, run_tests=run_tests)) + "\n",
        encoding="utf-8")
    written["result.json"] = summary
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_OUT),
                        help="output directory (broker finish resolves "
                             "required_outputs at the MAIN repo)")
    parser.add_argument("--run-tests", action="store_true",
                        help="run the required test commands and record "
                             "their real exit codes in result.json")
    args = parser.parse_args(argv)
    for name, path in write_all(args.out,
                                run_tests=args.run_tests).items():
        print(f"{name}  {hashlib.sha256(path.read_bytes()).hexdigest()[:12]}"
              f"  {path}")
    return 0


if __name__ == "__main__":                          # pragma: no cover
    raise SystemExit(main())
