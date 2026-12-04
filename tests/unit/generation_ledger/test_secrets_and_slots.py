"""What is never written, and what a slot id may never be reused for.

A ledger record outlives the credential that produced it. So the test
is not "is the key masked in the string we chose to log" — it is **no
secret and no signed URL appears in any byte this lane wrote**, read
back off disk, including the lock and the grant.
"""

from __future__ import annotations

import pytest

from factory.generation.ledger import (
    DuplicateSlot,
    LedgerError,
    scrub,
)
from factory.generation.remote_contract import (
    DownloadItem,
    RedactedUrl,
    RemoteState,
    Secret,
)

from .helpers import (
    TOKEN,
    FakeDriver,
    all_written_bytes,
    grant,
    make_plan,
    make_slot,
    read_raw,
    receipt,
    run_to_authorized,
    snapshot,
)

#: Deliberately key-shaped: long, mixed case, not hex, not a uuid.
FAKE_KEY = "sk-LiVe-9Qw3rTyUiOpAsDfGhJkLzXcVbNm0987"
SIGNED = ("https://assets.example.invalid/a/b/model.glb"
          "?X-Sig=AbCdEf0123456789ZyXwVu&Expires=1800000000")


# ---------------------------------------------------------------------
# Nothing that is a credential is ever written
# ---------------------------------------------------------------------


def test_no_api_key_appears_in_any_written_byte(ledger, ledger_root):
    key = Secret(FAKE_KEY, label="provider-api-key")
    slot = make_slot()
    with ledger.lock():
        run_to_authorized(ledger, slot, api_key_fingerprint=key)
        ledger.submit(slot=slot, plan=make_plan(slot),
                      driver=FakeDriver(receipts=[receipt("task-1")]),
                      expected_confirm_token=TOKEN, api_key_present=True)

    written = all_written_bytes(ledger_root)
    assert FAKE_KEY not in written
    assert Secret.MASK not in read_raw(ledger, "slot-a")["api_key_fingerprint"]
    # What IS written tells two keys apart and reproduces neither.
    assert read_raw(ledger, "slot-a")["api_key_fingerprint"] == \
        key.fingerprint()


def test_a_secret_object_is_refused_rather_than_masked(ledger):
    """Masking is a step somebody eventually forgets. A refusal is not."""
    slot = make_slot()
    with ledger.lock():
        record = ledger.prepare(slot, ordered_view_ids=["front", "side"])
        smuggled = record.evolve(at_utc=ledger._now(),
                                 task_error={"message": Secret(FAKE_KEY)})
        with pytest.raises(LedgerError, match="may never be written"):
            ledger.write(smuggled)


def test_a_signed_url_is_recorded_by_shape_and_never_by_value(ledger,
                                                              ledger_root):
    slot = make_slot()
    item = DownloadItem(name="model.glb", kind="mesh",
                        url=RedactedUrl(SIGNED),
                        expected_sha256="d" * 64, expected_bytes=2048)
    with ledger.lock():
        run_to_authorized(ledger, slot)
        ledger.submit(slot=slot, plan=make_plan(slot),
                      driver=FakeDriver(receipts=[receipt("task-1")]),
                      expected_confirm_token=TOKEN, api_key_present=True)
        ledger.adopt_snapshot("slot-a", snapshot("task-1",
                                                 RemoteState.SUCCEEDED_REMOTE))
        ledger.record_vaulted(
            "slot-a", vault_dir="builds/_vault/slot-a",
            downloads=[{"name": item.name, "kind": item.kind,
                        "state": "verified", "sha256": item.expected_sha256,
                        "bytes": item.expected_bytes,
                        "url": RedactedUrl(SIGNED)}])

    written = all_written_bytes(ledger_root)
    assert "X-Sig" not in written
    assert "AbCdEf0123456789ZyXwVu" not in written
    assert "Expires=" not in written
    assert SIGNED.split("?", 1)[0] not in written
    download = read_raw(ledger, "slot-a")["downloads"][0]
    assert download["url_host"] == "assets.example.invalid"
    assert len(download["url_path_sha256"]) == 64
    assert download["sha256"] == "d" * 64


def test_a_raw_url_string_in_a_download_row_is_refused(ledger):
    slot = make_slot()
    with ledger.lock():
        run_to_authorized(ledger, slot)
        ledger.submit(slot=slot, plan=make_plan(slot),
                      driver=FakeDriver(receipts=[receipt("task-1")]),
                      expected_confirm_token=TOKEN, api_key_present=True)
        ledger.adopt_snapshot("slot-a", snapshot("task-1",
                                                 RemoteState.SUCCEEDED_REMOTE))
        with pytest.raises(LedgerError, match="must be a RedactedUrl"):
            ledger.record_vaulted(
                "slot-a", vault_dir="v",
                downloads=[{"name": "m.glb", "kind": "mesh",
                            "state": "verified", "url": SIGNED}])


def test_a_key_shaped_token_in_a_driver_exception_is_masked(ledger,
                                                            ledger_root):
    """Defence in depth over vendor free text — NOT the guarantee.

    The guarantee is that this module never receives the key at all.
    This is the second line: a driver that leaks one into an exception
    message does not thereby write it into a durable record.
    """
    slot = make_slot()
    driver = FakeDriver(submit_error=RuntimeError(
        f"auth failed for Bearer {FAKE_KEY} at {SIGNED}"))
    with ledger.lock():
        run_to_authorized(ledger, slot)
        with pytest.raises(Exception):
            ledger.submit(slot=slot, plan=make_plan(slot), driver=driver,
                          expected_confirm_token=TOKEN, api_key_present=True)

    written = all_written_bytes(ledger_root)
    assert FAKE_KEY not in written
    assert "X-Sig" not in written
    assert Secret.MASK in read_raw(ledger, "slot-a")["last_error"]


def test_scrub_keeps_the_digests_an_audit_actually_needs():
    """A sha256 and a uuid look credential-shaped and are not. Redacting
    them would gut every reconciliation note."""
    digest = "a" * 64
    uuid_like = "3f2504e0-4f89-11d3-9a0c-0305e82c3301"
    text = scrub(f"task {uuid_like} payload {digest} key {FAKE_KEY}")
    assert digest in text
    assert uuid_like in text
    assert FAKE_KEY not in text
    assert Secret.MASK in text


def test_scrub_states_its_own_limit_honestly():
    """A credential that is pure lowercase hex is indistinguishable from
    a digest and survives. That is why it is not the guarantee."""
    hex_key = "0123456789abcdef" * 4
    assert hex_key in scrub(f"key {hex_key}")
    assert "not the guarantee" in scrub.__doc__


def test_the_ledger_module_has_no_reveal_call_site(repo_root):
    """An audit counts these. There must be exactly zero here."""
    source = (repo_root / "factory" / "generation"
              / "ledger.py").read_text(encoding="utf-8")
    assert source.count(".reveal()") == 0
    policy = (repo_root / "factory" / "generation"
              / "policy.py").read_text(encoding="utf-8")
    assert policy.count(".reveal()") == 0


def test_image_bytes_never_reach_the_record(ledger, ledger_root):
    slot = make_slot()
    plan = make_plan(slot, images=(b"SECRET-PIXELS-FRONT", b"SECRET-PIXELS"))
    with ledger.lock():
        run_to_authorized(ledger, slot)
        ledger.submit(slot=slot, plan=plan,
                      driver=FakeDriver(receipts=[receipt("task-1")]),
                      expected_confirm_token=TOKEN, api_key_present=True)
    assert "SECRET-PIXELS" not in all_written_bytes(ledger_root)
    assert read_raw(ledger, "slot-a")["payload_digest"] == \
        plan.payload_digest()


# ---------------------------------------------------------------------
# Slot identity
# ---------------------------------------------------------------------


def test_re_preparing_an_untouched_slot_is_idempotent(ledger):
    """A resumed campaign must not have to remember which slots it
    already laid out."""
    slot = make_slot()
    with ledger.lock():
        first = ledger.prepare(slot, ordered_view_ids=["front", "side"])
        again = ledger.prepare(slot, ordered_view_ids=["front", "side"])
    assert again == first
    assert again.revision == 1


def test_a_slot_id_reused_for_a_different_request_is_refused(ledger):
    with ledger.lock():
        ledger.prepare(make_slot(seed=1), ordered_view_ids=["front", "side"])
        with pytest.raises(DuplicateSlot, match="different request"):
            ledger.prepare(make_slot(seed=2),
                           ordered_view_ids=["front", "side"])


def test_a_slot_that_has_moved_on_cannot_be_re_prepared(ledger):
    slot = make_slot()
    with ledger.lock():
        run_to_authorized(ledger, slot)
        with pytest.raises(DuplicateSlot, match="already exists in state"):
            ledger.prepare(slot, ordered_view_ids=["front", "side"])


def test_a_slot_from_another_campaign_is_refused(ledger):
    with ledger.lock():
        with pytest.raises(LedgerError, match="belongs to campaign"):
            ledger.prepare(make_slot(campaign_id="somebody-elses"),
                           ordered_view_ids=["front", "side"])


def test_view_ids_and_view_digests_must_be_the_same_ordered_pack(ledger):
    with ledger.lock():
        with pytest.raises(LedgerError, match="SAME ordered pack"):
            ledger.prepare(make_slot(), ordered_view_ids=["front"])


def test_the_record_keeps_the_view_order_it_was_given(ledger):
    """Index 0 is the authoritative front view. Sorting would silently
    merge two different requests into one."""
    with ledger.lock():
        ledger.prepare(make_slot(), ordered_view_ids=["front", "side"])
    assert read_raw(ledger, "slot-a")["ordered_view_ids"] == ["front", "side"]


def test_a_slot_never_attaches_to_a_second_remote_task(ledger):
    slot = make_slot()
    with ledger.lock():
        run_to_authorized(ledger, slot)
        ledger.submit(slot=slot, plan=make_plan(slot),
                      driver=FakeDriver(receipts=[receipt("task-1")]),
                      expected_confirm_token=TOKEN, api_key_present=True)
        with pytest.raises(LedgerError, match="one slot to two tasks"):
            ledger.adopt_snapshot("slot-a", snapshot("task-2"))


def test_a_remote_task_id_is_never_cleared(ledger):
    slot = make_slot()
    with ledger.lock():
        run_to_authorized(ledger, slot)
        ledger.submit(slot=slot, plan=make_plan(slot),
                      driver=FakeDriver(receipts=[receipt("task-1")]),
                      expected_confirm_token=TOKEN, api_key_present=True)
        ledger.adopt_snapshot(
            "slot-a", snapshot("task-1", RemoteState.SUCCEEDED_REMOTE))
    assert read_raw(ledger, "slot-a")["remote_task_id"] == "task-1"


# ---------------------------------------------------------------------
# UNKNOWN is not zero
# ---------------------------------------------------------------------


def test_unknown_consumed_credits_never_become_zero(ledger):
    slot = make_slot()
    with ledger.lock():
        run_to_authorized(ledger, slot)
        ledger.submit(slot=slot, plan=make_plan(slot),
                      driver=FakeDriver(receipts=[receipt("task-1")]),
                      expected_confirm_token=TOKEN, api_key_present=True)
        ledger.adopt_snapshot("slot-a",
                              snapshot("task-1", RemoteState.PENDING))
    assert read_raw(ledger, "slot-a")["consumed_credits"] is None
    assert ledger.summary()["consumed_credits_unknown"] == 1
    assert ledger.summary()["consumed_credits_known"] == []


def test_a_later_poll_that_knows_nothing_does_not_erase_what_we_learned(
        ledger):
    slot = make_slot()
    with ledger.lock():
        run_to_authorized(ledger, slot)
        ledger.submit(slot=slot, plan=make_plan(slot),
                      driver=FakeDriver(receipts=[receipt("task-1")]),
                      expected_confirm_token=TOKEN, api_key_present=True)
        ledger.adopt_snapshot("slot-a", snapshot(
            "task-1", RemoteState.PENDING, consumed_credits=30))
        ledger.adopt_snapshot("slot-a", snapshot(
            "task-1", RemoteState.IN_PROGRESS, consumed_credits=None))
    assert read_raw(ledger, "slot-a")["consumed_credits"] == 30


def test_vaulted_needs_verified_artifacts_not_a_promise(ledger):
    slot = make_slot()
    with ledger.lock():
        run_to_authorized(ledger, slot)
        ledger.submit(slot=slot, plan=make_plan(slot),
                      driver=FakeDriver(receipts=[receipt("task-1")]),
                      expected_confirm_token=TOKEN, api_key_present=True)
        ledger.adopt_snapshot("slot-a", snapshot("task-1",
                                                 RemoteState.SUCCEEDED_REMOTE))
        with pytest.raises(LedgerError, match="hold nothing"):
            ledger.record_vaulted("slot-a", vault_dir="v", downloads=[])
        with pytest.raises(LedgerError, match="not local completion"):
            ledger.record_vaulted(
                "slot-a", vault_dir="v",
                downloads=[DownloadItem(name="m.glb", kind="mesh",
                                        url=RedactedUrl(SIGNED))])
    assert read_raw(ledger, "slot-a")["state"] == \
        RemoteState.SUCCEEDED_REMOTE.value
