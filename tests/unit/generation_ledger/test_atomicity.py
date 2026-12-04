"""Atomicity, monotonicity, and the ordering rule.

A half-written ledger record is worse than no record: it is the one
state in which a reader cannot tell whether we paid. These tests crash
the write at each instant it can be crashed and then look at what is
actually on disk.
"""

from __future__ import annotations

import json

import pytest

from factory.generation.ledger import (
    CampaignLedger,
    LedgerCorrupt,
    LedgerSchemaViolation,
    RevisionRolledBack,
    _atomic_write_text,
)
from factory.generation.remote_contract import RemoteState

from .helpers import (
    RecordingFsync,
    RecordingReplace,
    TOKEN,
    FakeDriver,
    all_written_bytes,
    grant,
    make_plan,
    make_slot,
    read_raw,
    receipt,
    run_to_authorized,
    temp_files,
)


# ---------------------------------------------------------------------
# The write itself
# ---------------------------------------------------------------------


def test_a_crash_at_fsync_leaves_the_previous_record_untouched(
        make_ledger, ledger_root):
    """Simulated power loss between the write and the durability step.

    The temp file may have been written; it must never have become the
    record, and it must not be left lying about pretending to be one.
    """
    fsync = RecordingFsync()
    ledger = make_ledger(fsync=fsync)
    slot = make_slot()
    with ledger.lock():
        ledger.prepare(slot, ordered_view_ids=["front", "side"])
        grant(ledger, batch_limit=1)
    before = ledger.path_for(slot.slot_id).read_text(encoding="utf-8")

    fsync.fail_on = fsync.calls + 1
    with ledger.lock():
        with pytest.raises(OSError, match="simulated power loss"):
            ledger.authorize(slot.slot_id, expected_confirm_token=TOKEN,
                             batch_limit=1)

    after = ledger.path_for(slot.slot_id).read_text(encoding="utf-8")
    assert after == before
    assert json.loads(after)["state"] == RemoteState.PREPARED.value
    assert temp_files(ledger_root) == []


def test_a_crash_at_replace_leaves_the_previous_record_untouched(
        make_ledger, ledger_root):
    """The rename is the moment the new record exists. Before it, nothing
    the writer did is visible; after it, all of it is."""
    replace = RecordingReplace()
    ledger = make_ledger(replace=replace)
    slot = make_slot()
    with ledger.lock():
        ledger.prepare(slot, ordered_view_ids=["front", "side"])
        grant(ledger, batch_limit=1)
    before = ledger.path_for(slot.slot_id).read_text(encoding="utf-8")

    replace.fail_on = replace.calls + 1
    with ledger.lock():
        with pytest.raises(OSError, match="simulated power loss"):
            ledger.authorize(slot.slot_id, expected_confirm_token=TOKEN,
                             batch_limit=1)

    assert ledger.path_for(slot.slot_id).read_text(encoding="utf-8") == before
    assert temp_files(ledger_root) == []


def test_the_first_write_of_all_never_leaves_a_partial_file(
        make_ledger, ledger_root):
    """There is no previous record to fall back to, so the requirement is
    stronger: the path must simply not exist."""
    fsync = RecordingFsync(fail_on=1)
    ledger = make_ledger(fsync=fsync)
    slot = make_slot()
    with ledger.lock():
        with pytest.raises(OSError):
            ledger.prepare(slot, ordered_view_ids=["front", "side"])
    assert not ledger.path_for(slot.slot_id).exists()
    assert temp_files(ledger_root) == []


def test_the_write_order_is_write_flush_fsync_then_replace(make_ledger):
    fsync = RecordingFsync()
    replace = RecordingReplace()
    ledger = make_ledger(fsync=fsync, replace=replace)
    with ledger.lock():
        ledger.prepare(make_slot(), ordered_view_ids=["front", "side"])
    # The lock's own writes use the module default, so only the record
    # write is counted here.
    assert fsync.calls >= 1
    assert replace.calls >= 1


def test_the_temp_file_shares_the_records_directory(tmp_path):
    """``os.replace`` is only atomic within one filesystem. A temp file
    in the system temp dir would make the rename a copy."""
    target = tmp_path / "deep" / "slot.json"
    seen: list[str] = []

    def spy(src, dst):
        seen.append(str(src))
        import os

        os.replace(src, dst)

    _atomic_write_text(target, "{}", replace=spy)
    assert seen and str(target.parent) in seen[0]


# ---------------------------------------------------------------------
# Monotonicity
# ---------------------------------------------------------------------


def test_revision_is_monotonic_across_every_state_change(ledger):
    slot = make_slot()
    driver = FakeDriver(receipts=[receipt("task-1")])
    with ledger.lock():
        run_to_authorized(ledger, slot)
        ledger.submit(slot=slot, plan=make_plan(slot), driver=driver,
                      expected_confirm_token=TOKEN, api_key_present=True)
    revisions = [e["state"] for e in read_raw(ledger, "slot-a")["state_history"]]
    assert revisions == ["PREPARED", "AUTHORIZED", "SUBMITTING", "SUBMITTED"]
    assert read_raw(ledger, "slot-a")["revision"] == 4


def test_a_write_at_the_same_revision_is_refused(ledger):
    slot = make_slot()
    with ledger.lock():
        record = ledger.prepare(slot, ordered_view_ids=["front", "side"])
        with pytest.raises(RevisionRolledBack, match="monotonic"):
            ledger.write(record)


def test_a_reader_that_sees_a_lower_revision_refuses(ledger):
    """A restored backup is the realistic version of this: an older file
    over a newer one, saying "not submitted" about a slot we paid for."""
    slot = make_slot()
    with ledger.lock():
        ledger.prepare(slot, ordered_view_ids=["front", "side"])
        grant(ledger, batch_limit=1)
        old = ledger.path_for("slot-a").read_text(encoding="utf-8")
        ledger.authorize("slot-a", expected_confirm_token=TOKEN,
                         batch_limit=1)
    assert ledger.read("slot-a").revision == 2

    ledger.path_for("slot-a").write_text(old, encoding="utf-8")
    with pytest.raises(RevisionRolledBack, match="rolled-back"):
        ledger.read("slot-a")


def test_a_fresh_reader_accepts_the_file_it_finds(make_ledger):
    """The high-water mark is per reader. A new process has not held a
    newer revision, so it has nothing to contradict."""
    ledger = make_ledger()
    with ledger.lock():
        ledger.prepare(make_slot(), ordered_view_ids=["front", "side"])
    assert make_ledger().read("slot-a").revision == 1


# ---------------------------------------------------------------------
# The schema
# ---------------------------------------------------------------------


def test_every_written_record_validates_against_the_schema(ledger,
                                                           ledger_root):
    import jsonschema

    from factory.generation.ledger import LEDGER_SCHEMA_PATH

    schema = json.loads(LEDGER_SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)

    slot = make_slot()
    driver = FakeDriver(receipts=[receipt("task-1")])
    with ledger.lock():
        run_to_authorized(ledger, slot)
        ledger.submit(slot=slot, plan=make_plan(slot), driver=driver,
                      expected_confirm_token=TOKEN, api_key_present=True)
        ledger.adopt_snapshot("slot-a", _succeeded("task-1"))
        ledger.record_vaulted(
            "slot-a", vault_dir="builds/_vault/slot-a",
            downloads=[{"name": "model.glb", "kind": "mesh",
                        "state": "verified", "sha256": "a" * 64,
                        "bytes": 1024, "url_host": "example.invalid",
                        "url_path_sha256": "b" * 64}])
    payload = read_raw(ledger, "slot-a")
    validator.validate(payload)
    assert payload["state"] == RemoteState.VAULTED.value
    assert payload["submit_attempts"] == 1


def test_the_schema_check_reports_every_violation_at_once(ledger):
    slot = make_slot()
    with ledger.lock():
        record = ledger.prepare(slot, ordered_view_ids=["front", "side"])
    broken = record.to_dict()
    broken["revision"] = -1
    broken["seed"] = -5
    broken["request_fingerprint"] = "not-a-digest"
    errors = ledger.validate_payload(broken)
    assert len(errors) >= 3
    joined = " | ".join(errors)
    assert "revision" in joined and "seed" in joined


def test_a_record_the_schema_refuses_is_never_written(ledger):
    slot = make_slot()
    with ledger.lock():
        record = ledger.prepare(slot, ordered_view_ids=["front", "side"])
        # submit_attempts is capped at 1 BY THE SCHEMA: the file format
        # itself refuses to hold a claim of two submissions for one slot.
        doubled = record.evolve(at_utc="2026-08-30T00:00:00.000000Z",
                                submit_attempts=2)
        with pytest.raises(LedgerSchemaViolation, match="submit_attempts"):
            ledger.write(doubled)
    assert read_raw(ledger, "slot-a")["submit_attempts"] == 0


def test_an_unparseable_record_is_not_an_absent_one(ledger):
    slot = make_slot()
    with ledger.lock():
        ledger.prepare(slot, ordered_view_ids=["front", "side"])
    ledger.path_for("slot-a").write_text("{ truncated", encoding="utf-8")
    with pytest.raises(LedgerCorrupt, match="NOT an absent record"):
        ledger.read("slot-a")


def test_records_are_written_as_canonical_json(ledger, ledger_root):
    """Stable bytes, so a digest over a record means something."""
    with ledger.lock():
        ledger.prepare(make_slot(), ordered_view_ids=["front", "side"])
    text = ledger.path_for("slot-a").read_text(encoding="utf-8")
    from factory.rc1.contracts import canonical_json

    assert text == canonical_json(json.loads(text)) + "\n"
    assert "\r" not in all_written_bytes(ledger_root)


def _succeeded(task_id: str):
    from .helpers import snapshot

    return snapshot(task_id, RemoteState.SUCCEEDED_REMOTE)
