"""The chaos server itself: does it fail the way it claims to?

An instrument that is not itself tested is a rumour. Every fault this
server advertises is asserted here from the CLIENT's point of view —
what the driver actually saw — and from the TRANSCRIPT's, because the
invariant is counted from the transcript and a transcript that
misreports is worse than no transcript.
"""

from __future__ import annotations

import json

import pytest

from factory.generation.remote_contract import (
    Disposition,
    RequestPhase,
    Secret,
    SubmissionPlan,
    classify_http,
)
from tools.af import chaos


def _driver(server: chaos.ChaosServer) -> chaos.ChaosDriver:
    return chaos.ChaosDriver(base_url=server.base_url,
                             api_key=Secret("sk-test-key", label="api-key"),
                             timeout=1.0)


def _plan(slot_id: str = "slot-0") -> SubmissionPlan:
    slot = chaos.make_slot("chaos-unit", slot_id)
    return SubmissionPlan(slot=slot, endpoint_key="tasks.create",
                          payload={"seed": slot.seed})


# ---------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------


def test_fault_plan_is_reproducible_from_its_seed():
    a = chaos.FaultPlan(seed=4242, rate=1.0)
    b = chaos.FaultPlan(seed=4242, rate=1.0)
    drawn_a = [a.next_fault("submit") for _ in range(50)]
    drawn_b = [b.next_fault("submit") for _ in range(50)]
    assert drawn_a == drawn_b
    # and a different seed is actually different, or "seeded" means
    # nothing
    other = chaos.FaultPlan(seed=4243, rate=1.0)
    assert drawn_a != [other.next_fault("submit") for _ in range(50)]


def test_a_script_is_consumed_in_order_then_the_seed_takes_over():
    plan = chaos.FaultPlan(seed=1, rate=0.0,
                           script={"submit": [chaos.Fault.SERVER_ERROR_500,
                                              chaos.Fault.RATE_LIMIT_RPS]})
    assert plan.next_fault("submit") == chaos.Fault.SERVER_ERROR_500
    assert plan.next_fault("submit") == chaos.Fault.RATE_LIMIT_RPS
    assert plan.next_fault("submit") == chaos.Fault.OK       # rate 0.0
    # a script for one phase does not leak into another
    assert plan.next_fault("download") == chaos.Fault.OK


def test_rate_zero_never_injects_anything():
    plan = chaos.FaultPlan(seed=9, rate=0.0)
    assert {plan.next_fault("submit") for _ in range(200)} == {chaos.Fault.OK}


# ---------------------------------------------------------------------
# the faults, from the client's side
# ---------------------------------------------------------------------


@pytest.mark.parametrize("fault,status,complete,expected", [
    (chaos.Fault.RATE_LIMIT_RPS, 429, True,
     Disposition.RETRYABLE_NO_TASK_CREATED),
    (chaos.Fault.RATE_LIMIT_CONCURRENCY, 429, True,
     Disposition.RETRYABLE_NO_TASK_CREATED),
    (chaos.Fault.UNAUTHORIZED_401, 401, True, Disposition.NON_RETRYABLE),
    (chaos.Fault.PAYMENT_REQUIRED_402, 402, True, Disposition.NON_RETRYABLE),
    (chaos.Fault.SERVER_ERROR_500, 500, True,
     Disposition.SUBMISSION_OUTCOME_UNKNOWN),
    (chaos.Fault.SERVICE_UNAVAILABLE_503, 503, True,
     Disposition.SUBMISSION_OUTCOME_UNKNOWN),
])
def test_submit_faults_that_return_a_status(fault, status, complete,
                                            expected):
    plan = chaos.FaultPlan(seed=1, rate=0.0, script={"submit": [fault]})
    with chaos.ChaosServer(plan) as server:
        with pytest.raises(chaos.RemoteCallFailed) as raised:
            _driver(server).submit(_plan())
    failure = raised.value
    assert failure.status == status
    assert failure.response_complete is complete
    assert failure.disposition is expected


@pytest.mark.parametrize("fault", [
    chaos.Fault.CREATE_THEN_DIE,
    chaos.Fault.RESPONSE_AFTER_CLOSE,
    chaos.Fault.TRUNCATED_BODY,
    chaos.Fault.RESET_MID_BODY,
    chaos.Fault.SLOW_LORIS,
])
def test_every_incomplete_submit_response_is_outcome_unknown(fault):
    """No status code, no vendor hint and no retry advice may override
    this: an incomplete response to a paid POST means we may have been
    charged."""
    plan = chaos.FaultPlan(seed=1, rate=0.0, script={"submit": [fault]})
    with chaos.ChaosServer(plan) as server:
        with pytest.raises(chaos.RemoteCallFailed) as raised:
            _driver(server).submit(_plan())
        assert raised.value.response_complete is False
        assert raised.value.disposition is \
            Disposition.SUBMISSION_OUTCOME_UNKNOWN


def test_create_then_die_really_did_create_the_task():
    """The case the whole design turns on. The client saw nothing; the
    vendor has a task. Anything that reads this as 'no task created'
    pays twice."""
    plan = chaos.FaultPlan(seed=1, rate=0.0,
                           script={"submit": [chaos.Fault.CREATE_THEN_DIE]})
    with chaos.ChaosServer(plan) as server:
        with pytest.raises(chaos.RemoteCallFailed):
            _driver(server).submit(_plan())
        snapshot = server.snapshot()
    assert snapshot["tasks_created_total"] == 1
    row = [r for r in snapshot["transcript"] if r["phase"] == "submit"][0]
    assert row["task_created"] is True
    assert row["status_written"] is None


def test_a_complete_rate_limit_creates_nothing():
    """The other side of the same coin: a 429 is a COMPLETE refusal, and
    the transcript has to show no task was created or the taxonomy is
    lying."""
    plan = chaos.FaultPlan(seed=1, rate=0.0,
                           script={"submit": [chaos.Fault.RATE_LIMIT_RPS]})
    with chaos.ChaosServer(plan) as server:
        with pytest.raises(chaos.RemoteCallFailed):
            _driver(server).submit(_plan())
        snapshot = server.snapshot()
    assert snapshot["tasks_created_total"] == 0


def test_both_documented_rate_limit_messages_are_distinct():
    messages = set(chaos.RATE_LIMIT_MESSAGES.values())
    assert len(messages) == 2
    plans = {}
    for fault in (chaos.Fault.RATE_LIMIT_RPS,
                  chaos.Fault.RATE_LIMIT_CONCURRENCY):
        plan = chaos.FaultPlan(seed=1, rate=0.0, script={"submit": [fault]})
        with chaos.ChaosServer(plan) as server:
            with pytest.raises(chaos.RemoteCallFailed) as raised:
                _driver(server).submit(_plan())
            plans[fault] = raised.value.detail
    assert plans[chaos.Fault.RATE_LIMIT_RPS] != \
        plans[chaos.Fault.RATE_LIMIT_CONCURRENCY]
    # Different prose, identical classification. A client that keyed off
    # the message rather than the status would get one of them wrong;
    # the frozen taxonomy reads only the status and the completeness.
    assert classify_http(429, RequestPhase.SUBMIT, response_complete=True) \
        is Disposition.RETRYABLE_NO_TASK_CREATED


def test_duplicate_task_id_returns_another_slots_id():
    plan = chaos.FaultPlan(
        seed=1, rate=0.0,
        script={"submit": [chaos.Fault.OK, chaos.Fault.DUPLICATE_TASK_ID]})
    with chaos.ChaosServer(plan) as server:
        driver = _driver(server)
        first = driver.submit(_plan("slot-0"))
        second = driver.submit(_plan("slot-1"))
        snapshot = server.snapshot()
    assert first.remote_task_id == second.remote_task_id
    # two tasks really were created; only the REPLY collided
    assert snapshot["tasks_created_total"] == 2


def test_list_unavailable_raises_and_never_returns_empty():
    """A provider that cannot list its tasks must raise. Returning ()
    is indistinguishable from 'you have no tasks' and would license a
    duplicate payment."""
    plan = chaos.FaultPlan(seed=1, rate=0.0,
                           script={"list": [chaos.Fault.LIST_UNAVAILABLE]})
    with chaos.ChaosServer(plan) as server:
        with pytest.raises(chaos.ReconciliationUnavailable):
            _driver(server).list_recent(limit=10)


def test_list_empty_is_a_lie_the_driver_faithfully_reports():
    """The driver returns the empty tuple truthfully; refusing to draw a
    conclusion from it is the RECONCILER's job, asserted separately."""
    plan = chaos.FaultPlan(seed=1, rate=0.0,
                           script={"submit": [chaos.Fault.OK],
                                   "list": [chaos.Fault.LIST_EMPTY]})
    with chaos.ChaosServer(plan) as server:
        driver = _driver(server)
        driver.submit(_plan())
        assert driver.list_recent(limit=10) == ()
        snapshot = server.snapshot()
    assert snapshot["tasks_created_total"] == 1       # the list lied


def test_consumed_credits_stays_none_and_never_becomes_zero():
    plan = chaos.FaultPlan(seed=1, rate=0.0)
    with chaos.ChaosServer(plan, polls_before_success=1) as server:
        driver = _driver(server)
        receipt = driver.submit(_plan())
        snapshot = driver.retrieve(receipt.remote_task_id)
    assert snapshot.consumed_credits is None
    assert snapshot.to_dict()["consumed_credits"] is None


# ---------------------------------------------------------------------
# the transcript is evidence, so it obeys the redaction rules
# ---------------------------------------------------------------------


def test_the_transcript_never_records_a_signed_url_query():
    """FOUND BY THIS LANE'S OWN SWEEP. The transcript is a committed
    artifact; a signed URL carries its authorisation in the query."""
    signature = "SIGCANARY-unit-test"
    with chaos.ChaosServer(chaos.FaultPlan(seed=1, rate=0.0),
                           asset_signature=signature) as server:
        driver = _driver(server)
        receipt = driver.submit(_plan())
        snap = driver.retrieve(receipt.remote_task_id)
        items = driver.download_plan(snap)
        assert items
        blob = json.dumps(server.snapshot()["transcript"])
    assert signature not in blob
    download_rows = [r for r in server.snapshot()["transcript"]
                     if r["phase"] == "download"]
    for row in download_rows:
        assert "?" not in row["path"]


def test_the_transcript_never_records_the_authorization_header():
    with chaos.ChaosServer(chaos.FaultPlan(seed=1, rate=0.0)) as server:
        driver = chaos.ChaosDriver(
            base_url=server.base_url,
            api_key=Secret("sk-CANARY-header-value", label="api-key"))
        driver.submit(_plan())
        blob = json.dumps(server.snapshot()["transcript"])
    assert "sk-CANARY-header-value" not in blob
    assert "Bearer" not in blob
    row = [r for r in server.snapshot()["transcript"]
           if r["phase"] == "submit"][0]
    assert row["auth_present"] is True
    assert row["auth_fingerprint"]                    # present, non-reversing


def test_submit_posts_are_counted_per_fingerprint_not_per_slot_name():
    """Two slots with the same NAME in different campaigns are different
    generations; counting by name would merge them."""
    with chaos.ChaosServer(chaos.FaultPlan(seed=1, rate=0.0)) as server:
        driver = _driver(server)
        driver.submit(SubmissionPlan(
            slot=chaos.make_slot("campaign-a", "slot-0"),
            endpoint_key="tasks.create", payload={}))
        driver.submit(SubmissionPlan(
            slot=chaos.make_slot("campaign-b", "slot-0"),
            endpoint_key="tasks.create", payload={}))
        counts = server.snapshot()["submit_posts_by_fingerprint"]
    assert len(counts) == 2
    assert set(counts.values()) == {1}


# ---------------------------------------------------------------------
# the guard
# ---------------------------------------------------------------------


def test_the_driver_refuses_a_non_loopback_host():
    """The allow-list is loopback and nothing else, so the guard would
    refuse a live host even if a future edit passed one in."""
    from factory.generation.netguard import EgressRefused

    driver = chaos.ChaosDriver(base_url="http://api.example.invalid:443",
                               api_key=Secret("sk-x"))
    with pytest.raises(EgressRefused) as raised:
        driver.preflight()
    assert raised.value.reasons


def test_the_allow_list_this_lane_uses_is_loopback_only():
    assert set(chaos.LOOPBACK_ALLOW_LIST) == {"127.0.0.1"}
