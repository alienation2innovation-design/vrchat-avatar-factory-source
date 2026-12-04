"""ZH6 request safety: the defects, and the repairs that closed them.

Written by the ZH6 lane as executable proof of three adversarial
findings (docs/r14/ZH6-REQUEST-SAFETY.md), then CONVERTED BY THE LEAD
into repair regressions when two of the three were fixed.

Converted, not deleted. Each test still states the defect it was
written for, so the docstring records what was true and the assertions
record what is true now. A deleted reproduction stops proving the
defect cannot come back.

THE THIRD IS NOT CONVERTED. `CampaignLedger.submit` is a DIFFERENT
submission path from the one `af-meshy run` executes -- the runner uses
`campaign.SlotStore` -- so its finding stands unrepaired and its test
still asserts the defect. Repairing a path nobody is about to run, in
the same change as the path Gary is about to run, would have mixed two
risks for no benefit.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import campaign as CLI
from factory.generation.ledger import CampaignLedger, SubmissionOutcomeUnknown
from factory.generation.providers.meshy.errors import read_error
from factory.generation.providers.meshy.provider import SubmitRejected
from factory.generation.remote_contract import (
    CandidateSlot,
    Disposition,
    RemoteState,
    RequestPhase,
    SpendAuthorization,
    SpendRefused,
    SubmissionPlan,
    SubmissionReceipt,
)

TOKEN = "ZYVRAX-HAND-1"


def _sha(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def make_slot(*, slot_id: str, campaign_id: str) -> CandidateSlot:
    return CandidateSlot(
        campaign_id=campaign_id,
        slot_id=slot_id,
        provider="meshy",
        policy_id="meshy-hand-high-quality",
        policy_version="1.0.0",
        policy_digest=_sha("policy"),
        reference_pack_digest=_sha("pack"),
        ordered_view_digests=(_sha("front"), _sha("back")),
        subject="hand",
        mode="multi_view",
        seed=20260908,
    )


def make_plan(slot: CandidateSlot) -> SubmissionPlan:
    return SubmissionPlan(
        slot=slot,
        endpoint_key="multi-image-to-3d",
        payload={"seed": slot.seed},
        images=(b"front", b"back"),
        idempotency_key=slot.fingerprint(),
    )


def make_auth(*, campaign_id: str, token: str, max_tasks: int) -> SpendAuthorization:
    return SpendAuthorization(
        campaign_id=campaign_id,
        granted_by="gary",
        granted_utc="2026-09-08T00:00:00Z",
        max_tasks=max_tasks,
        max_credits=30,
        confirm_token_supplied=token,
        note="test grant",
    )


def run_to_authorized(ledger: CampaignLedger, slot: CandidateSlot) -> None:
    ledger.prepare(slot, ordered_view_ids=["front", "back"])
    ledger.grant_spend(
        make_auth(campaign_id=slot.campaign_id, token=TOKEN, max_tasks=1),
        expected_confirm_token=TOKEN,
        batch_limit=1,
    )
    ledger.authorize(
        slot.slot_id,
        expected_confirm_token=TOKEN,
        batch_limit=1,
    )


def read_raw(ledger: CampaignLedger, slot_id: str) -> dict:
    path = ledger.path_for(slot_id)
    return json.loads(path.read_text(encoding="utf-8"))


class FakeDriver:
    provider_name = "fixture"

    def __init__(self, submit_error: BaseException | None = None) -> None:
        self.submit_error = submit_error
        self.submit_calls: list[SubmissionPlan] = []

    def submit(self, plan: SubmissionPlan) -> SubmissionReceipt:
        self.submit_calls.append(plan)
        if self.submit_error is not None:
            raise self.submit_error
        raise AssertionError("test staged no successful receipt")

    def preflight(self):  # pragma: no cover - not used in this file
        raise NotImplementedError

    def retrieve(self, remote_task_id: str):  # pragma: no cover - not used
        raise NotImplementedError

    def stream(self, remote_task_id: str, on_update, *, silence_timeout: float):
        raise NotImplementedError

    def list_recent(self, *, limit: int):
        raise NotImplementedError

    def download_plan(self, snapshot):
        raise NotImplementedError


def test_campaignledger_burns_slot_on_a_definitive_submit_rejection(tmp_path):
    """A complete 429/queue-full path is still recorded as UNKNOWN."""
    ledger = CampaignLedger(
        "zyvrax-hand-1",
        root=tmp_path / "ledger",
        factory_commit="0" * 40,
        docs_version="zh6-test",
    )
    slot = make_slot(slot_id="hand1-a", campaign_id="zyvrax-hand-1")
    reading = read_error(
        status=429,
        phase=RequestPhase.SUBMIT,
        response_complete=True,
        vendor_message="NoMoreConcurrentTasks",
    )
    assert reading.disposition is Disposition.RETRYABLE_NO_TASK_CREATED
    driver = FakeDriver(
        submit_error=SubmitRejected(
            "queue full; no task created",
            reading,
        )
    )

    with ledger.lock():
        run_to_authorized(ledger, slot)
        with pytest.raises(SubmissionOutcomeUnknown):
            ledger.submit(
                slot=slot,
                plan=make_plan(slot),
                driver=driver,
                expected_confirm_token=TOKEN,
                api_key_present=True,
                batch_limit=1,
                projected_credits_per_task=30,
                campaign_credit_ceiling=30,
            )

    after = read_raw(ledger, "hand1-a")
    assert after["state"] == RemoteState.SUBMISSION_OUTCOME_UNKNOWN.value
    assert after["submit_attempts"] == 1


def test_submit_slot_validates_the_plan_before_it_can_burn_the_slot(
        monkeypatch, tmp_path):
    """REPAIRED. Was: submit_slot called submit() regardless.

    THE DEFECT. `submit_slot` built the plan, transitioned the record to
    SUBMITTING, and only then called the driver -- with no
    `validate_plan` in between. A request the provider refuses BEFORE
    OPENING A SOCKET therefore landed in the generic handler, which
    cannot tell a pre-network refusal from a POST that died mid-flight
    and must assume the expensive one. A typo cost a permanently
    fail-closed slot. That is LIVE-1, and the recovery record's repair
    went into `CampaignLedger.submit` -- a path this runner does not
    use.

    THE REPAIR, asserted below: `validate_plan` runs while the slot is
    still AUTHORIZED, `submit` is NEVER CALLED, `submit_attempts` stays
    0, and the slot remains submittable once the request is corrected.
    """

    class PlanRejectingDriver:
        api_host = None
        allowed_hosts = ()

        def __init__(self) -> None:
            self.submit_calls = 0
            self.validate_calls = 0

        def validate_plan(self, plan):  # pragma: no cover - should stay unused
            self.validate_calls += 1
            return ["would refuse before network"]

        def submit(self, plan):
            self.submit_calls += 1
            raise RuntimeError("pre-network plan rejection")

    slot = make_slot(slot_id="hand1-a", campaign_id="zyvrax-hand-1")
    store = CLI.SlotStore(tmp_path / "state", "zyvrax-hand-1")
    record = store.write(
        CLI.new_record(
            slot=slot,
            ordered_view_ids=["front", "side"],
            excluded=[],
            commit="test-commit",
            docs_version="test-docs",
            projected_credits=30,
            plan_context="paid_subscription_user_declared",
            note="",
            policy_id_verbatim=slot.policy_id,
        )
    )
    driver = PlanRejectingDriver()
    ctx = CLI.RunContext(
        campaign={
            "campaign_id": "zyvrax-hand-1",
            "provider": "meshy",
            "limits": {
                "batch_limit": 1,
                "credit_ceiling": 30,
                "projected_credits_per_task": 30,
            },
            "spend": {"require_confirm_token": TOKEN, "durable_authorization": False},
        },
        root=tmp_path,
        state_root=tmp_path / "state",
        store=store,
        driver=driver,
        policy={},
        references=None,
        allow_submit=True,
        dry_run=False,
        confirm_token=TOKEN,
        granted_by="gary",
        commit="test-commit",
        quiet=True,
        vault_root_override=None,
    )

    monkeypatch.setattr(
        CLI,
        "build_plan",
        lambda _slot, _ctx, _candidate: SubmissionPlan(
            slot=slot,
            endpoint_key="bad-endpoint",
            payload={},
            images=(b"img",),
            idempotency_key=slot.fingerprint(),
        ),
    )

    with pytest.raises(SpendRefused) as raised:
        CLI.submit_slot(ctx, record, {"slot_id": "hand1-a"}, slot)

    # The plan was checked...
    assert driver.validate_calls == 1
    # ...and NOTHING WAS SENT. This is the assertion that matters: a
    # local validation failure makes ZERO submit calls.
    assert driver.submit_calls == 0

    # The paid attempt is UNCONSUMED. The slot never reached SUBMITTING,
    # so it is still submittable once the request is corrected.
    after = store.read("hand1-a")
    assert after["submit_attempts"] == 0
    assert after["state"] != RemoteState.SUBMISSION_OUTCOME_UNKNOWN.value
    assert after["state"] != RemoteState.SUBMITTING.value

    # And it reads as a refusal, not as an uncertain outcome.
    message = str(raised.value)
    assert "will not send this request" in message
    assert "still AUTHORIZED" in message


def test_slotstore_submitted_count_fails_closed_on_a_corrupt_record(tmp_path):
    """REPAIRED. Was: corrupt rows were dropped from the count.

    THE DEFECT. `all_records` suppresses `JSONDecodeError` and `OSError`,
    which is right for display and wrong for a CAP. A record that cannot
    be read is a submission that cannot be counted, so a single corrupt
    slot file silently LOWERED the number `batch_limit` and the credit
    ceiling are compared against -- and could let a second paid attempt
    through on a one-slot campaign.

    THE REPAIR: `submitted_count` refuses rather than guessing low. The
    failure direction has to be towards not spending.
    """
    store = CLI.SlotStore(tmp_path / "state", "zyvrax-hand-1")
    store.slots_dir.mkdir(parents=True, exist_ok=True)

    (store.slots_dir / "ok.json").write_text(
        json.dumps(
            {
                "slot_id": "ok",
                "state": RemoteState.SUBMITTED.value,
                "submit_attempts": 1,
                "revision": 1,
            }
        ),
        encoding="utf-8",
    )
    (store.slots_dir / "corrupt.json").write_text("{not-json", encoding="utf-8")

    # WAS: `assert store.submitted_count() == 1` -- the corrupt row
    # silently dropped, so one prior submission counted as one when it
    # might have been two.
    with pytest.raises(SpendRefused) as raised:
        store.submitted_count()
    message = str(raised.value)
    assert "cannot count prior submissions" in message
    assert "corrupt.json" in message

    # The unreadable file is NAMED rather than hidden, so the operator
    # can repair it instead of guessing what refused.
    assert any("corrupt.json" in row for row in store.unreadable_records())

    # And display is unaffected: only the CAP fails closed.
    assert len(store.all_records()) == 1

    # With the corrupt row gone, the count is the true one.
    (store.slots_dir / "corrupt.json").unlink()
    assert store.submitted_count() == 1


# ---------------------------------------------------------------------
# ABSENCE OF EVIDENCE IS NOT EVIDENCE OF ABSENCE, in a diagnostic about
# egress
# ---------------------------------------------------------------------

class _DeclaredLocal:
    """Says, deliberately, that it opens no socket."""
    api_host = None
    allowed_hosts = ()


class _SilentDriver:
    """Says nothing at all. It may open as many sockets as it likes."""
    allowed_hosts = ()


class _RealDriver:
    api_host = "api.example.com"
    allowed_hosts = ("api.example.com",)


def test_a_declared_none_and_a_missing_attribute_are_different_facts():
    """The defect: both were read as "this driver opens no socket".

    `LocalProviderDriver` sets `api_host = None` DELIBERATELY, and its
    docstring calls that load-bearing. An object that never carried the
    attribute has made no claim -- and the orchestrator printed the
    same sentence about it, asserting a fact about sockets that nobody
    had established. In a diagnostic about EGRESS, absence of evidence
    was being reported as evidence of absence.
    """
    assert CLI._declared_api_host(_DeclaredLocal()) == (None, True)
    assert CLI._declared_api_host(_SilentDriver()) == (None, False)
    assert CLI._declared_api_host(_RealDriver()) == ("api.example.com", True)


def test_an_undeclared_host_is_not_reported_as_opening_no_socket():
    """The wording is the fix, so the wording is the assertion."""
    import inspect
    source = inspect.getsource(CLI.submit_slot)
    # The claim survives ONLY on the declared branch.
    assert 'this driver DECLARES api_host = None' in source
    assert "NOT EVIDENCE THAT" in source
    # And it must point at where enforcement actually lives, rather
    # than leaving a reader thinking nothing is guarding the socket.
    assert "transport refuses at the socket" in source


def test_an_undeclared_driver_cannot_skip_the_api_key_refusal():
    """Fail closed. A driver that never spoke does not get a pass.

    `_api_key_present` returned True whenever `api_host` was falsy, so
    an object with no attribute at all was treated as needing no key --
    and the api-key refusal in `submit_refusals` was skipped for it.
    A DECLARED local driver still gets its pass, because it said so.
    """
    assert CLI._api_key_present(_ctx_with(_DeclaredLocal())) is True
    assert CLI._api_key_present(_ctx_with(_SilentDriver())) is False


def _ctx_with(driver):
    class _Ctx:
        pass
    ctx = _Ctx()
    ctx.driver = driver
    return ctx
