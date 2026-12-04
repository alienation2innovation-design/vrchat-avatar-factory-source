"""zyvrax-hand-2 is PREPARED. It is not authorised, and it is not spent.

Gary, 2026-09-08: prepare the exact new attempt through the existing
campaign machinery -- fresh campaign/slot identity and authorization
binding, ordered image hashes, concrete seed, verified projected cost,
one-attempt ceiling, no automatic paid retries, and do not reset or
reuse the spent slot.

Each of those is a clause here, because "prepared but not authorised"
is a state that decays quietly: a token added, a ceiling raised, a slot
reused. The spent slot in particular is the one that cannot be undone.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib

import pytest

from factory.generation import remote_contract as RC
from factory.generation.campaign_refs import (campaign_refusals,
                                              load_campaign,
                                              resolve_references)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
NEW = "zyvrax-hand-2"
SPENT_CAMPAIGN, SPENT_SLOT = "zyvrax-hand-1", "hand1-a"
CAMPAIGN = json.loads(
    (REPO_ROOT / "agents" / "campaigns" / f"{NEW}.json")
    .read_text(encoding="utf-8"))


def test_the_campaign_loads_through_the_real_validator():
    assert campaign_refusals(CAMPAIGN) == []
    assert load_campaign(NEW)["campaign_id"] == NEW


# =====================================================================
# fresh identity -- the spent slot is not reused
# =====================================================================

def test_the_identity_is_new_in_every_field_that_names_a_payment():
    assert CAMPAIGN["campaign_id"] == NEW != SPENT_CAMPAIGN
    slots = [c["slot_id"] for c in CAMPAIGN["candidates"]]
    assert slots == ["hand2-a"]
    assert SPENT_SLOT not in slots, (
        "a slot id is the unit that must never be paid for twice")


def test_the_seed_is_concrete_and_not_the_spent_one():
    """A repeated seed with changed inputs implies a control that is
    not there."""
    seed = CAMPAIGN["candidates"][0]["seed"]
    assert isinstance(seed, int) and not isinstance(seed, bool)
    assert seed == 2026090802
    assert seed != 20260908, "that seed belongs to the rejected attempt"


def test_the_spent_slot_is_untouched():
    """LIVE, and the one clause that cannot be walked back.

    30 credits are gone. The record of that is the only thing stopping
    them being spent again by accident.
    """
    ledger = (REPO_ROOT / "builds" / "_ledger" / "generation"
              / SPENT_CAMPAIGN / "slots" / f"{SPENT_SLOT}.json")
    if not ledger.is_file():
        pytest.skip("the ledger record is not in this checkout")
    r = json.loads(ledger.read_text(encoding="utf-8"))
    assert r["campaign_id"] == SPENT_CAMPAIGN
    assert r["slot_id"] == SPENT_SLOT
    assert r["state"] == "VAULTED"
    assert r["submit_attempts"] == 1
    assert r["consumed_credits"] == 30
    assert r["seed"] == 20260908
    assert r["remote_task_id"] == "01a080eb-7578-7531-ae01-babd280a171b"


# ---------------------------------------------------------------------
# the consistency checker, as a FUNCTION so it can be exercised
# ---------------------------------------------------------------------

def record_problems(record, campaign=None):
    """Every way a ledger record contradicts the campaign that owns it.

    A FUNCTION, not a run of inline asserts, for one reason: the checker
    that runs against Gary's real ledger must be the SAME code the
    fixtures exercise. Inline asserts can only be checked by having a
    real record to check them against -- which is exactly the situation
    where being wrong is most expensive.

    It was wrong. `consumed_credits <= ceiling` raises TypeError the
    moment the value is None, and `new_record()` produces None
    legitimately: a PREPARED slot has spent nothing YET, and a submitted
    slot whose provider has not reported a cost has spent something
    UNKNOWN. Against a real record in either state the live check would
    have died with a TypeError -- not a clear refusal, just a crash that
    says nothing about whether the ceiling was respected.

    UNKNOWN IS PRESERVED AS UNKNOWN. `None` is never coerced to 0, never
    counted as spend, and -- the clause that matters -- never read as
    permission for another submission. "We do not know what this cost"
    is not "this cost nothing". The ledger itself says so at
    `adopt_snapshot`: a later poll reporting nothing "does not erase a
    number we already learned, and it never becomes 0".
    """
    campaign = campaign or CAMPAIGN
    limits = campaign["limits"]
    declared = {c["slot_id"] for c in campaign["candidates"]}
    problems = []

    if record.get("campaign_id") != campaign["campaign_id"]:
        problems.append(
            f"campaign_id {record.get('campaign_id')!r} is not "
            f"{campaign['campaign_id']!r}")
    if record.get("slot_id") not in declared:
        problems.append(
            f"slot_id {record.get('slot_id')!r} is not a slot this "
            f"campaign declares ({sorted(declared)})")
    if record.get("seed") != campaign["candidates"][0]["seed"]:
        problems.append(
            f"seed {record.get('seed')!r} is not the declared "
            f"{campaign['candidates'][0]['seed']!r}")

    attempts = record.get("submit_attempts")
    if isinstance(attempts, bool) or not isinstance(attempts, int):
        problems.append(f"submit_attempts is not an integer: {attempts!r}")
    elif attempts > limits["batch_limit"]:
        problems.append(
            f"submit_attempts {attempts} exceeds batch_limit "
            f"{limits['batch_limit']}")

    spent = record.get("consumed_credits")
    if spent is None:
        # UNKNOWN. Not a breach, not zero, not a licence to spend again.
        pass
    elif isinstance(spent, bool) or not isinstance(spent, int):
        problems.append(f"consumed_credits is not an integer: {spent!r}")
    elif spent > limits["credit_ceiling"]:
        problems.append(
            f"consumed_credits {spent} exceeds the ceiling "
            f"{limits['credit_ceiling']}")
    return problems


def cost_is_unknown(record) -> bool:
    """UNKNOWN is a THIRD answer, distinct from a known 0."""
    return record.get("consumed_credits") is None


def test_a_real_ledger_record_is_read_never_required_to_be_absent():
    """WITHDRAWN AND REPLACED, and the reason matters more than the test.

    This used to assert that `builds/_ledger/generation/zyvrax-hand-2`
    held no records. That assertion is TRUE TODAY AND WRONG:

      the moment Gary legitimately authorises and runs this campaign,
      the ledger record appears and the test goes red -- reporting
      normal, authorised, correct progress as a regression. The obvious
      way to make a red test green is to delete the file it is
      complaining about, and that file is the only record that 30
      credits were spent.

    A test whose green state depends on a real payment record NOT
    existing is a standing invitation to destroy evidence. So the
    absence is no longer asserted anywhere. What is asserted here is
    the thing that stays true through submission: if a record exists,
    it is INTERNALLY CONSISTENT with the campaign that owns it.

    The real behaviour -- preparation does not submit, unauthorised
    submission refuses, authorised progression is not a regression --
    is proved on FIXTURE ledgers below, in tmp_path, where a test may
    legitimately demand emptiness because it created the emptiness.
    """
    root = REPO_ROOT / "builds" / "_ledger" / "generation" / NEW / "slots"
    records = sorted(root.glob("*.json")) if root.is_dir() else []
    if not records:
        pytest.skip("this campaign has not been run in this checkout")

    for path in records:
        r = json.loads(path.read_text(encoding="utf-8"))
        problems = record_problems(r)
        assert problems == [], f"{path.name}: {problems}"


# ---------------------------------------------------------------------
# the same three properties, on FIXTURE ledgers that own their emptiness
# ---------------------------------------------------------------------

def _fixture_ledger(tmp_path):
    from factory.generation.ledger import CampaignLedger
    return CampaignLedger(NEW, root=tmp_path / "ledger",
                          factory_commit="0" * 40, docs_version="h1-test")


class _FixtureDriver:
    """In-memory. The only thing here standing in for spending money.

    It counts submissions, because the invariant these tests exist for
    is a NUMBER -- how many times a socket would have opened -- and not
    a state string that can be right while a POST happened anyway.
    """

    provider_name = "fixture"

    def __init__(self, receipts=()):
        self._receipts = list(receipts)
        self.submit_calls = []

    def submit(self, plan):
        self.submit_calls.append(plan)
        if not self._receipts:
            raise AssertionError("submitted more times than the test allowed")
        return self._receipts.pop(0)


def _fixture_receipt(task_id):
    from factory.generation.remote_contract import SubmissionReceipt
    return SubmissionReceipt(remote_task_id=task_id,
                             submitted_utc="2026-09-08T00:00:01Z",
                             http_status=200, endpoint_key="generate")


def _fixture_slot():
    from factory.generation.remote_contract import CandidateSlot
    ref = CAMPAIGN["reference"]
    ordered = ref["ordered_view_ids"]
    return CandidateSlot(
        campaign_id=NEW, slot_id=CAMPAIGN["candidates"][0]["slot_id"],
        provider="fixture", policy_id="meshy_hand_high_quality",
        policy_version="1.0.0", policy_digest="a" * 64,
        reference_pack_digest="b" * 64,
        ordered_view_digests=tuple(ref["expected_view_digests"][v]
                                   for v in ordered),
        subject=CAMPAIGN["subject"], mode=CAMPAIGN["mode"],
        seed=CAMPAIGN["candidates"][0]["seed"])


def test_preparing_a_slot_submits_nothing(tmp_path):
    """PREPARED is a state on disk, not a request in flight."""
    ledger = _fixture_ledger(tmp_path)
    slot = _fixture_slot()
    with ledger.lock():
        ledger.prepare(slot, ordered_view_ids=list(
            CAMPAIGN["reference"]["ordered_view_ids"]))

    record = json.loads(ledger.path_for(slot.slot_id)
                        .read_text(encoding="utf-8"))
    assert record["submit_attempts"] == 0
    assert record["consumed_credits"] in (0, None)
    assert not record.get("remote_task_id")
    assert record["state"] != "VAULTED"


def test_an_unauthorized_submission_refuses_and_spends_nothing(tmp_path):
    """No grant, no POST -- and the driver is never even reached."""
    from factory.generation.remote_contract import (SpendRefused,
                                                    SubmissionPlan)

    ledger = _fixture_ledger(tmp_path)
    slot = _fixture_slot()
    driver = _FixtureDriver()
    plan = SubmissionPlan(slot=slot, endpoint_key="generate",
                          payload={"seed": slot.seed},
                          images=(b"\x89PNG-a", b"\x89PNG-b", b"\x89PNG-c"))
    with ledger.lock():
        ledger.prepare(slot, ordered_view_ids=list(
            CAMPAIGN["reference"]["ordered_view_ids"]))
        with pytest.raises(SpendRefused):
            ledger.submit(slot=slot, plan=plan, driver=driver,
                          authorization=None,
                          expected_confirm_token=CAMPAIGN["spend"][
                              "require_confirm_token"],
                          api_key_present=True,
                          batch_limit=CAMPAIGN["limits"]["batch_limit"],
                          projected_credits=CAMPAIGN["limits"][
                              "projected_credits_per_task"],
                          campaign_credit_ceiling=CAMPAIGN["limits"][
                              "credit_ceiling"])

    assert driver.submit_calls == [], "the socket must never be opened"
    record = json.loads(ledger.path_for(slot.slot_id)
                        .read_text(encoding="utf-8"))
    assert record["submit_attempts"] == 0, (
        "a refused submission must not consume the one attempt")


def test_an_authorized_submission_progresses_and_is_not_a_regression(
        tmp_path):
    """The clause the old test got wrong, stated positively.

    With Gary's grant and the right token, the slot SUBMITS, the record
    advances, and none of that is a failure. Proving it here is what
    makes it safe to have deleted the absence assertion: the suite now
    says what correct progress looks like instead of forbidding it.
    """
    from factory.generation.remote_contract import (RemoteState,
                                                    SpendAuthorization,
                                                    SubmissionPlan)

    token = CAMPAIGN["spend"]["require_confirm_token"]
    lim = CAMPAIGN["limits"]
    ledger = _fixture_ledger(tmp_path)
    slot = _fixture_slot()
    auth = SpendAuthorization(
        campaign_id=NEW, granted_by="gary",
        granted_utc="2026-09-08T00:00:00Z",
        max_tasks=lim["batch_limit"], max_credits=lim["credit_ceiling"],
        confirm_token_supplied=token, note="fixture grant")
    driver = _FixtureDriver([_fixture_receipt("fixture-task-1")])
    plan = SubmissionPlan(slot=slot, endpoint_key="generate",
                          payload={"seed": slot.seed},
                          images=(b"\x89PNG-a", b"\x89PNG-b", b"\x89PNG-c"))
    with ledger.lock():
        ledger.prepare(slot, ordered_view_ids=list(
            CAMPAIGN["reference"]["ordered_view_ids"]))
        ledger.grant_spend(auth, expected_confirm_token=token,
                           batch_limit=lim["batch_limit"])
        ledger.authorize(slot.slot_id, expected_confirm_token=token,
                         batch_limit=lim["batch_limit"])
        ledger.submit(slot=slot, plan=plan, driver=driver,
                      expected_confirm_token=token, api_key_present=True,
                      batch_limit=lim["batch_limit"],
                      projected_credits=lim["projected_credits_per_task"],
                      campaign_credit_ceiling=lim["credit_ceiling"])

    assert len(driver.submit_calls) == 1
    record = json.loads(ledger.path_for(slot.slot_id)
                        .read_text(encoding="utf-8"))
    assert record["submit_attempts"] == 1
    assert record["remote_task_id"] == "fixture-task-1"
    assert record["state"] != RemoteState.PREPARED.value

    # AND THE CEILING STILL BINDS. Authorised is not unlimited: the one
    # attempt this campaign allows has now been used.
    second = _FixtureDriver([_fixture_receipt("fixture-task-2")])
    from factory.generation.remote_contract import SpendRefused
    with ledger.lock(), pytest.raises(SpendRefused):
        ledger.submit(slot=slot, plan=plan, driver=second,
                      expected_confirm_token=token, api_key_present=True,
                      batch_limit=lim["batch_limit"],
                      projected_credits=lim["projected_credits_per_task"],
                      campaign_credit_ceiling=lim["credit_ceiling"])
    assert second.submit_calls == [], "no automatic paid retry"


# =====================================================================
# the images, pinned by hash and in send order
# =====================================================================

def test_three_ordered_views_pinned_by_full_digest():
    ref = CAMPAIGN["reference"]
    ordered = ref["ordered_view_ids"]
    assert ordered == ["hand_palm_front", "hand_back", "hand_three_quarter"]
    assert "hand_thumb_palm" not in ordered, "the pose outlier is dropped"

    pins = ref["expected_view_digests"]
    assert set(pins) == set(ordered)
    for view, digest in pins.items():
        assert len(digest) == 64 and int(digest, 16) >= 0, view


def test_the_dropped_view_is_proven_absent_by_hash():
    """Named in prose is not proven. `excluded_view_digests` is."""
    excluded = CAMPAIGN["rights"]["excluded_view_digests"]
    assert len(excluded) == 1 and len(excluded[0]) == 64
    assert excluded[0] not in set(
        CAMPAIGN["reference"]["expected_view_digests"].values())


def test_the_pinned_digests_are_what_the_builder_actually_produces(tmp_path):
    """Resolved through the real path, not recomputed by hand here."""
    campaign = load_campaign(NEW)
    resolved = resolve_references(campaign, tmp_path / "pack")
    got = [v.sha256 for v in resolved.views]
    assert got == [campaign["reference"]["expected_view_digests"][v]
                   for v in campaign["reference"]["ordered_view_ids"]]


def test_the_submitted_images_carry_no_furniture(tmp_path):
    """What the repair was FOR, checked on the bytes that would go."""
    from factory.generation import handderivative as HD
    from factory.rc1.pngio import read_png

    pack = HD.build_submission_pack(tmp_path / "sub")
    for view in CAMPAIGN["reference"]["ordered_view_ids"]:
        entry = pack["views_by_id"][view]
        assert entry["repair"]["hidden_ink_surviving"] == 0, view
        img = read_png(tmp_path / "sub" / f"{view}.png")
        clear = img[:, :, 3] == 0
        assert clear.sum() > 0, view


# =====================================================================
# cost: one attempt, bounded, and no automatic retry
# =====================================================================

def test_the_ceiling_admits_exactly_one_attempt():
    lim = CAMPAIGN["limits"]
    assert lim["batch_limit"] == 1
    assert lim["max_concurrent"] == 1
    assert lim["projected_credits_per_task"] == 30
    assert lim["credit_ceiling"] == 30
    assert len(CAMPAIGN["candidates"]) == 1
    assert lim["credit_ceiling"] == lim["projected_credits_per_task"], (
        "a ceiling above one task's cost is room for a second attempt")


def test_the_projected_cost_matches_the_policy_the_campaign_names():
    """Verified against the policy, not copied from a note."""
    from factory.generation.providers.meshy.policies import (
        HAND_HIGH_QUALITY as POLICY)

    assert CAMPAIGN["policy_id"] == POLICY.policy_id
    assert CAMPAIGN["limits"]["projected_credits_per_task"] == (
        POLICY.projected_credits)
    assert POLICY.min_images <= len(
        CAMPAIGN["reference"]["ordered_view_ids"]) <= POLICY.max_images


def test_the_authorization_binding_is_fresh_and_non_durable():
    spend = CAMPAIGN["spend"]
    assert spend["durable_authorization"] is False, (
        "a durable grant would survive this attempt and fund the next")
    assert spend["require_confirm_token"] == "ZYVRAX-HAND-2"
    assert spend["require_confirm_token"] != "ZYVRAX-HAND-1", (
        "the spent campaign's token must not authorise this one")


def test_nothing_may_be_sent_without_an_explicit_grant():
    """The gate itself, on this campaign's real slot shape.

    An empty refusal list is the ONLY thing that authorises spending.
    """
    from factory.generation.providers.meshy.provider import MeshyProvider
    from tools.af import campaign as CAMP

    campaign = load_campaign(NEW)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        refs = resolve_references(campaign, pathlib.Path(tmp) / "pack")
    policy = CAMP.resolve_policy(MeshyProvider(), campaign, {})
    slot = CAMP.build_slot(campaign, campaign["candidates"][0],
                           provider=campaign["provider"], policy=policy,
                           references=refs)
    lim = campaign["limits"]
    refusals = RC.submit_refusals(
        state=RC.RemoteState.AUTHORIZED, slot=slot,
        fingerprint_on_record=None, remote_task_id=None, submit_attempts=0,
        authorization=None,
        expected_confirm_token=campaign["spend"]["require_confirm_token"],
        api_key_present=bool(os.environ.get("MESHY_API_KEY")),
        slots_already_submitted=0, batch_limit=lim["batch_limit"],
        projected_credits=lim["projected_credits_per_task"],
        campaign_credit_ceiling=lim["credit_ceiling"])
    assert refusals, "the paid POST must be refused without a grant"
    assert any("spend authorisation" in r for r in refusals), refusals


def test_the_campaign_says_it_cannot_attribute_its_outcome():
    """Three inputs move at once. It is an attempt, not an experiment.

    Recorded in the file itself, because the packet that quotes it will
    be read long after this session.
    """
    notes = CAMPAIGN["notes"]
    assert "NOT YET AUTHORISED" in notes
    assert "CANNOT ATTRIBUTE ITS OUTCOME" in notes.upper()
    assert "NO AUTOMATIC PAID RETRIES" in notes.upper()
    assert "POSE CONSISTENCY IS STILL NOT ESTABLISHED" in notes.upper()


# =====================================================================
# the checker, against records the REAL machinery produced
# =====================================================================
#
# Not hand-built dicts. A dict written here proves only that the checker
# agrees with my idea of a record; a record the ledger wrote proves it
# agrees with the ledger. The shapes below are the ones that actually
# occur, and the None that broke the original check is produced by
# `new_record()` rather than typed in.


def _prepared_record(tmp_path):
    ledger = _fixture_ledger(tmp_path)
    slot = _fixture_slot()
    with ledger.lock():
        ledger.prepare(slot, ordered_view_ids=list(
            CAMPAIGN["reference"]["ordered_view_ids"]))
    return ledger, slot, json.loads(
        ledger.path_for(slot.slot_id).read_text(encoding="utf-8"))


def _submitted(tmp_path):
    """Prepared, granted, authorised and submitted. Cost still UNKNOWN."""
    from factory.generation.remote_contract import (SpendAuthorization,
                                                    SubmissionPlan)
    token = CAMPAIGN["spend"]["require_confirm_token"]
    lim = CAMPAIGN["limits"]
    ledger = _fixture_ledger(tmp_path)
    slot = _fixture_slot()
    auth = SpendAuthorization(
        campaign_id=NEW, granted_by="gary",
        granted_utc="2026-09-08T00:00:00Z",
        max_tasks=lim["batch_limit"], max_credits=lim["credit_ceiling"],
        confirm_token_supplied=token, note="fixture grant")
    plan = SubmissionPlan(slot=slot, endpoint_key="generate",
                          payload={"seed": slot.seed},
                          images=(b"\x89PNG-a", b"\x89PNG-b", b"\x89PNG-c"))
    with ledger.lock():
        ledger.prepare(slot, ordered_view_ids=list(
            CAMPAIGN["reference"]["ordered_view_ids"]))
        ledger.grant_spend(auth, expected_confirm_token=token,
                           batch_limit=lim["batch_limit"])
        ledger.authorize(slot.slot_id, expected_confirm_token=token,
                         batch_limit=lim["batch_limit"])
        ledger.submit(slot=slot, plan=plan,
                      driver=_FixtureDriver([_fixture_receipt("task-1")]),
                      expected_confirm_token=token, api_key_present=True,
                      batch_limit=lim["batch_limit"],
                      projected_credits=lim["projected_credits_per_task"],
                      campaign_credit_ceiling=lim["credit_ceiling"])
    return ledger, slot, json.loads(
        ledger.path_for(slot.slot_id).read_text(encoding="utf-8"))


def _with_reported_cost(tmp_path, credits):
    """Submitted, then the provider reports a cost. Through the ledger."""
    from factory.generation.remote_contract import (RemoteState,
                                                    RemoteTaskSnapshot)
    ledger, slot, _ = _submitted(tmp_path)
    with ledger.lock():
        ledger.adopt_snapshot(slot.slot_id, RemoteTaskSnapshot(
            remote_task_id="task-1", state=RemoteState.SUCCEEDED_REMOTE,
            consumed_credits=credits, raw_status="SUCCEEDED"))
    return ledger, slot, json.loads(
        ledger.path_for(slot.slot_id).read_text(encoding="utf-8"))


def test_a_prepared_record_has_unknown_cost_and_is_legitimate(tmp_path):
    """THE CASE THAT CRASHED THE ORIGINAL CHECK.

    A PREPARED slot has spent nothing yet, so `new_record()` leaves
    `consumed_credits` at None. `None <= 30` is a TypeError.
    """
    _, _, record = _prepared_record(tmp_path)
    assert record["consumed_credits"] is None
    assert cost_is_unknown(record)
    assert record_problems(record) == []


def test_a_submitted_record_with_no_reported_cost_is_legitimate(tmp_path):
    """The second UNKNOWN, and the more dangerous one.

    Money has moved. The provider has not said how much. That is a
    perfectly ordinary record and must not read as a breach -- nor as a
    spend of zero.
    """
    _, _, record = _submitted(tmp_path)
    assert record["submit_attempts"] == 1
    assert record["consumed_credits"] is None
    assert cost_is_unknown(record)
    assert record_problems(record) == []


def test_a_known_thirty_credit_consumption_is_accepted(tmp_path):
    """Exactly at the ceiling is within it."""
    _, _, record = _with_reported_cost(tmp_path, 30)
    assert record["consumed_credits"] == 30
    assert not cost_is_unknown(record)
    assert record_problems(record) == []


def test_a_known_thirty_one_credit_consumption_is_refused(tmp_path):
    """One over is over. The checker must SAY so, not crash or shrug."""
    _, _, record = _with_reported_cost(tmp_path, 31)
    assert record["consumed_credits"] == 31
    problems = record_problems(record)
    assert len(problems) == 1
    assert "31" in problems[0] and "ceiling" in problems[0]


def test_unknown_is_never_coerced_to_zero(tmp_path):
    """UNKNOWN and a known 0 are different facts and stay different.

    Coercing None to 0 would make an unreported cost indistinguishable
    from a free run, and the ledger's own `adopt_snapshot` refuses that
    in as many words: a later poll reporting nothing "never becomes 0".
    """
    # SEPARATE LEDGER ROOTS, because a slot id may not be reused. The
    # first version of this test shared one and the ledger refused with
    # DuplicateSlot -- correctly: "another generation needs another slot
    # id, never a reused one". The guard is right; the fixture was wrong.
    _, _, unknown = _submitted(tmp_path / "unknown")
    _, _, free = _with_reported_cost(tmp_path / "free", 0)

    assert unknown["consumed_credits"] is None
    assert free["consumed_credits"] == 0
    assert cost_is_unknown(unknown) and not cost_is_unknown(free)
    assert record_problems(unknown) == [] and record_problems(free) == []


def test_a_later_silent_poll_does_not_erase_a_known_cost(tmp_path):
    """And UNKNOWN never overwrites a number already learned."""
    from factory.generation.remote_contract import (RemoteState,
                                                    RemoteTaskSnapshot)
    ledger, slot, record = _with_reported_cost(tmp_path, 30)
    assert record["consumed_credits"] == 30

    with ledger.lock():
        ledger.adopt_snapshot(slot.slot_id, RemoteTaskSnapshot(
            remote_task_id="task-1", state=RemoteState.SUCCEEDED_REMOTE,
            consumed_credits=None, raw_status="SUCCEEDED"))
    after = json.loads(ledger.path_for(slot.slot_id)
                       .read_text(encoding="utf-8"))
    assert after["consumed_credits"] == 30, "a silent poll erased a cost"


def test_an_unknown_cost_is_not_permission_to_submit_again(tmp_path):
    """The clause that makes UNKNOWN safe rather than merely honest.

    If "we do not know what this cost" were read as "nothing was spent",
    the obvious next move is another submission -- which is how one
    attempt becomes two. The attempt count binds regardless of what the
    cost is known to be.
    """
    from factory.generation.remote_contract import (SpendRefused,
                                                    SubmissionPlan)
    ledger, slot, record = _submitted(tmp_path)
    assert cost_is_unknown(record)

    lim = CAMPAIGN["limits"]
    plan = SubmissionPlan(slot=slot, endpoint_key="generate",
                          payload={"seed": slot.seed},
                          images=(b"\x89PNG-a", b"\x89PNG-b", b"\x89PNG-c"))
    second = _FixtureDriver([_fixture_receipt("task-2")])
    with ledger.lock(), pytest.raises(SpendRefused):
        ledger.submit(slot=slot, plan=plan, driver=second,
                      expected_confirm_token=CAMPAIGN["spend"][
                          "require_confirm_token"],
                      api_key_present=True,
                      batch_limit=lim["batch_limit"],
                      projected_credits=lim["projected_credits_per_task"],
                      campaign_credit_ceiling=lim["credit_ceiling"])
    assert second.submit_calls == [], "unknown cost funded a second POST"


def test_the_checker_still_catches_what_it_is_for(tmp_path):
    """The negative half.

    Tolerating None must not have made the checker tolerant of
    everything -- a checker that never refuses is not a checker.
    """
    _, _, record = _prepared_record(tmp_path)

    assert record_problems({**record, "campaign_id": "some-other"})
    assert record_problems({**record, "slot_id": "hand1-a"})
    assert record_problems({**record, "seed": 20260908})
    assert record_problems({**record, "submit_attempts": 2})
    assert record_problems({**record, "consumed_credits": 31})
    assert record_problems({**record, "consumed_credits": "30"})
