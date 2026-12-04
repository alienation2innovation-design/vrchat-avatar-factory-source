"""The gate money passes through.

``remote_contract.submit_refusals`` is the single choke point and is not
reimplemented here. What these tests check is the thing only the ledger
can get wrong: whether it hands that function HONEST arguments — the
submitted count re-read from disk, and a CUMULATIVE projected spend.

An empty list is the only thing that authorises spending. There is no
severity tier and no warning anyone may ignore.
"""

from __future__ import annotations

import pytest

from factory.generation.ledger import LedgerError
from factory.generation.remote_contract import (
    RemoteState,
    SpendAuthorization,
    SpendRefused,
)

from .helpers import (
    CAMPAIGN,
    TOKEN,
    FakeDriver,
    grant,
    make_auth,
    make_plan,
    make_slot,
    read_raw,
    receipt,
    run_to_authorized,
)

GATE = dict(expected_confirm_token=TOKEN, api_key_present=True,
            batch_limit=4, projected_credits=None,
            campaign_credit_ceiling=None)


def _refusals(ledger, slot, **overrides):
    kwargs = dict(GATE)
    kwargs.setdefault("authorization",
                      ledger.authorization_for(
                          expected_confirm_token=TOKEN))
    kwargs.update(overrides)
    return ledger.submit_refusals_for(slot, **kwargs)


# ---------------------------------------------------------------------
# The eight preconditions, one at a time
# ---------------------------------------------------------------------


def test_1_a_slot_that_is_not_authorized_is_refused(ledger):
    slot = make_slot()
    with ledger.lock():
        ledger.prepare(slot, ordered_view_ids=["front", "side"])
        grant(ledger)
        reasons = _refusals(ledger, slot)
    assert len(reasons) == 1
    assert "is PREPARED; a paid submission is legal only from AUTHORIZED" \
        in reasons[0]


def test_2_a_drifted_fingerprint_is_refused(ledger):
    """Something changed between authorisation and submission. Refuse
    rather than pay for an unreviewed request."""
    slot = make_slot()
    with ledger.lock():
        run_to_authorized(ledger, slot)
        drifted = make_slot(seed=slot.seed + 1)
        reasons = _refusals(ledger, drifted)
    assert len(reasons) == 1
    assert "fingerprint drift" in reasons[0]


def test_3_and_4_a_recorded_task_id_and_a_used_attempt_travel_together(
        ledger):
    """These two cannot be separated, and that is a property.

    A recorded ``remote_task_id`` only ever arrives via a submission, so
    the ledger can never produce a state where precondition 3 fires
    alone. Both messages must be present after a successful submit.
    """
    slot = make_slot()
    driver = FakeDriver(receipts=[receipt("task-1")])
    with ledger.lock():
        run_to_authorized(ledger, slot)
        ledger.submit(slot=slot, plan=make_plan(slot), driver=driver, **GATE,
                      authorization=ledger.authorization_for(
                          expected_confirm_token=TOKEN))
        reasons = _refusals(ledger, slot)
    joined = " | ".join(reasons)
    assert "already carries remote task 'task-1'" in joined
    assert "SUBMISSION COUNT PER SLOT MUST NEVER EXCEED 1" in joined
    assert "is SUBMITTED; a paid submission is legal only" in joined


def test_5_the_batch_limit_is_refused(ledger):
    slot = make_slot()
    with ledger.lock():
        run_to_authorized(ledger, slot, batch_limit=4)
        other = make_slot("slot-b", seed=11)
        ledger.prepare(other, ordered_view_ids=["front", "side"])
        ledger.authorize("slot-b", expected_confirm_token=TOKEN,
                         batch_limit=4)
        ledger.submit(slot=other, plan=make_plan(other),
                      driver=FakeDriver(receipts=[receipt("task-b")]),
                      **GATE,
                      authorization=ledger.authorization_for(
                          expected_confirm_token=TOKEN))
        reasons = _refusals(ledger, slot, batch_limit=1)
    assert len(reasons) == 1
    assert "already submitted 1 of a batch limit of 1" in reasons[0]


def test_6_the_credit_ceiling_is_refused(ledger):
    slot = make_slot()
    with ledger.lock():
        run_to_authorized(ledger, slot)
        reasons = _refusals(ledger, slot, projected_credits=100,
                            campaign_credit_ceiling=40)
    assert len(reasons) == 1
    assert "exceeds the campaign credit ceiling 40" in reasons[0]


def test_6b_an_unknowable_price_under_a_ceiling_is_refused(ledger):
    """A ceiling that cannot be evaluated is not a ceiling.

    And the mirror image: an unknown price with NO ceiling is not a
    violation, because refusing every generation over an unparseable
    price list would be theatre.
    """
    slot = make_slot()
    with ledger.lock():
        run_to_authorized(ledger, slot)
        with_ceiling = _refusals(ledger, slot, projected_credits=None,
                                 campaign_credit_ceiling=40)
        without = _refusals(ledger, slot, projected_credits=None,
                            campaign_credit_ceiling=None)
    assert len(with_ceiling) == 1 and "UNKNOWN" in with_ceiling[0]
    assert without == []


def test_7_a_missing_api_key_is_refused_before_any_call(ledger):
    slot = make_slot()
    driver = FakeDriver(receipts=[receipt("task-1")])
    with ledger.lock():
        run_to_authorized(ledger, slot)
        reasons = _refusals(ledger, slot, api_key_present=False)
        with pytest.raises(SpendRefused):
            ledger.submit(slot=slot, plan=make_plan(slot), driver=driver,
                          expected_confirm_token=TOKEN, api_key_present=False,
                          batch_limit=4)
    assert len(reasons) == 1
    assert "refusing before any network call" in reasons[0]
    assert driver.submit_calls == []
    assert read_raw(ledger, "slot-a")["state"] == RemoteState.AUTHORIZED.value


def test_8_a_missing_authorisation_is_refused(ledger):
    slot = make_slot()
    with ledger.lock():
        run_to_authorized(ledger, slot)
        reasons = _refusals(ledger, slot, authorization=None)
    assert len(reasons) == 1
    assert "no spend authorisation" in reasons[0]


def test_8b_an_authorisation_for_another_campaign_cannot_pay(ledger):
    slot = make_slot()
    with ledger.lock():
        run_to_authorized(ledger, slot)
        foreign = make_auth(campaign_id="some-other-campaign")
        reasons = _refusals(ledger, slot, authorization=foreign)
    assert len(reasons) == 1
    assert "cannot pay for" in reasons[0]


def test_8c_a_wrong_confirmation_token_is_refused(ledger):
    slot = make_slot()
    with ledger.lock():
        run_to_authorized(ledger, slot)
        wrong = make_auth(token="not-the-token")
        reasons = _refusals(ledger, slot, authorization=wrong)
    assert len(reasons) == 1
    assert "confirmation token does not match" in reasons[0]


def test_8d_an_authorisation_beyond_its_own_task_cap_is_refused(ledger):
    slot = make_slot()
    with ledger.lock():
        run_to_authorized(ledger, slot, max_tasks=1)
        other = make_slot("slot-b", seed=11)
        ledger.prepare(other, ordered_view_ids=["front", "side"])
        ledger.authorize("slot-b", expected_confirm_token=TOKEN,
                         batch_limit=4)
        ledger.submit(slot=other, plan=make_plan(other),
                      driver=FakeDriver(receipts=[receipt("task-b")]),
                      **GATE,
                      authorization=ledger.authorization_for(
                          expected_confirm_token=TOKEN))
        reasons = _refusals(ledger, slot)
    assert len(reasons) == 1
    assert "covers 1 task(s) and 1 have been submitted" in reasons[0]


# ---------------------------------------------------------------------
# All at once
# ---------------------------------------------------------------------


def test_every_precondition_fires_together_in_one_pass(ledger):
    """An operator who has to run the command four times to discover
    four problems starts disabling checks."""
    slot = make_slot()
    driver = FakeDriver(receipts=[receipt("task-1")])
    with ledger.lock():
        run_to_authorized(ledger, slot, max_tasks=1)
        ledger.submit(slot=slot, plan=make_plan(slot), driver=driver, **GATE,
                      authorization=ledger.authorization_for(
                          expected_confirm_token=TOKEN))
        drifted = make_slot(seed=slot.seed + 1)
        reasons = ledger.submit_refusals_for(
            drifted,
            authorization=make_auth(campaign_id="elsewhere",
                                    token="wrong"),
            expected_confirm_token=TOKEN,
            api_key_present=False,
            batch_limit=1,
            projected_credits=None,
            campaign_credit_ceiling=40)

    joined = " | ".join(reasons)
    for fragment in (
            "a paid submission is legal only from AUTHORIZED",   # 1
            "fingerprint drift",                                 # 2
            "already carries remote task",                       # 3
            "SUBMISSION COUNT PER SLOT MUST NEVER EXCEED 1",     # 4
            "batch limit of 1",                                  # 5
            "is UNKNOWN; a ceiling that cannot be evaluated",    # 6
            "no API key is present",                             # 7
            "cannot pay for",                                    # 8
    ):
        assert fragment in joined, fragment
    assert len(reasons) >= 8


def test_a_non_empty_refusal_list_always_stops_the_call(ledger):
    """There is no severity field to sort by and no warning tier."""
    slot = make_slot()
    driver = FakeDriver(receipts=[receipt("task-1")])
    with ledger.lock():
        ledger.prepare(slot, ordered_view_ids=["front", "side"])
        grant(ledger)
        with pytest.raises(SpendRefused):
            ledger.submit(slot=slot, plan=make_plan(slot), driver=driver,
                          expected_confirm_token=TOKEN, api_key_present=True,
                          batch_limit=4)
    assert driver.submit_calls == []


# ---------------------------------------------------------------------
# The cumulative arithmetic
# ---------------------------------------------------------------------


def test_projected_credits_are_cumulative_for_the_campaign(ledger):
    """Four 30-credit tasks must not pass a 40-credit ceiling one at a
    time. The cumulative figure is computed from disk, so a caller
    cannot supply the per-call number by mistake."""
    with ledger.lock():
        grant(ledger, batch_limit=4)
        assert ledger.projected_credits_for(30) == 30
        first = make_slot("slot-a")
        ledger.prepare(first, ordered_view_ids=["front", "side"])
        ledger.authorize("slot-a", expected_confirm_token=TOKEN,
                         batch_limit=4)
        ledger.submit(slot=first, plan=make_plan(first),
                      driver=FakeDriver(receipts=[receipt("task-a")]),
                      expected_confirm_token=TOKEN, api_key_present=True,
                      batch_limit=4, projected_credits_per_task=30,
                      campaign_credit_ceiling=40)
        # The SECOND slot's cumulative projection is 60, not 30.
        assert ledger.projected_credits_for(30) == 60

        second = make_slot("slot-b", seed=11)
        ledger.prepare(second, ordered_view_ids=["front", "side"])
        ledger.authorize("slot-b", expected_confirm_token=TOKEN,
                         batch_limit=4)
        driver = FakeDriver(receipts=[receipt("task-b")])
        with pytest.raises(SpendRefused, match="exceeds the campaign credit"):
            ledger.submit(slot=second, plan=make_plan(second), driver=driver,
                          expected_confirm_token=TOKEN, api_key_present=True,
                          batch_limit=4, projected_credits_per_task=30,
                          campaign_credit_ceiling=40)
    assert driver.submit_calls == []


def test_an_unknowable_per_task_price_stays_unknown(ledger):
    with ledger.lock():
        assert ledger.projected_credits_for(None) is None
        with pytest.raises(LedgerError, match="non-negative"):
            ledger.projected_credits_for(-1)


def test_the_authorisations_own_credit_cap_is_honoured(ledger):
    slot = make_slot()
    with ledger.lock():
        run_to_authorized(ledger, slot, max_credits=20)
        reasons = _refusals(ledger, slot, projected_credits=30)
    assert len(reasons) == 1
    assert "credit cap 20" in reasons[0]


# ---------------------------------------------------------------------
# The durable grant
# ---------------------------------------------------------------------


def test_one_grant_covers_every_slot_in_the_campaign(ledger):
    """Gary's requirement: after LIVE-1 he does not type a token per
    candidate. The token is typed once, for this campaign."""
    with ledger.lock():
        grant(ledger, batch_limit=3, max_tasks=3)
        for index, name in enumerate(("slot-a", "slot-b", "slot-c")):
            slot = make_slot(name, seed=index)
            ledger.prepare(slot, ordered_view_ids=["front", "side"])
            ledger.authorize(name, expected_confirm_token=TOKEN)
            ledger.submit(slot=slot, plan=make_plan(slot),
                          driver=FakeDriver(receipts=[receipt(f"t-{name}")]),
                          expected_confirm_token=TOKEN, api_key_present=True)
    assert ledger.slots_already_submitted() == 3
    with ledger.lock():
        fourth = make_slot("slot-d", seed=9)
        ledger.prepare(fourth, ordered_view_ids=["front", "side"])
        with pytest.raises(SpendRefused, match="batch limit of 3"):
            ledger.authorize("slot-d", expected_confirm_token=TOKEN)


def test_the_grant_never_stores_the_token(ledger, ledger_root):
    with ledger.lock():
        grant(ledger)
    text = ledger.grant_path.read_text(encoding="utf-8")
    assert TOKEN not in text
    assert "confirm_token_verifier" in text


def test_a_grant_made_for_a_different_token_is_refused(ledger):
    with ledger.lock():
        grant(ledger, token=TOKEN)
        with pytest.raises(SpendRefused, match="different confirmation"):
            ledger.load_grant(expected_confirm_token="SOME-OTHER-TOKEN")


def test_an_expired_grant_is_refused(ledger, clock):
    with ledger.lock():
        grant(ledger)
        clock.tick(60 * 60 * 25)
        with pytest.raises(SpendRefused, match="expired"):
            ledger.load_grant(expected_confirm_token=TOKEN)


def test_a_grant_is_scoped_to_one_campaign(ledger):
    with ledger.lock():
        with pytest.raises(SpendRefused, match="cannot cover"):
            ledger.grant_spend(make_auth(campaign_id="another-campaign"),
                               expected_confirm_token=TOKEN, batch_limit=2)


def test_a_grant_with_no_expiry_cannot_be_made(ledger):
    with ledger.lock():
        with pytest.raises(SpendRefused, match="must expire"):
            ledger.grant_spend(make_auth(), expected_confirm_token=TOKEN,
                               batch_limit=2, ttl_seconds=0)


def test_the_grant_survives_a_restart_without_retyping(make_ledger):
    first = make_ledger()
    with first.lock():
        grant(first, batch_limit=2)
    resumed = make_ledger()
    restored = resumed.authorization_for(expected_confirm_token=TOKEN)
    assert isinstance(restored, SpendAuthorization)
    assert restored.token_matches(TOKEN)
    assert restored.campaign_id == CAMPAIGN
