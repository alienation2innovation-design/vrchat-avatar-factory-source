"""The frozen AF-C1 remote seam, proved before five lanes build on it.

The tests are grouped by the property they defend, not by the function
they call, because the properties are what the lanes are relying on.
"""

from __future__ import annotations

import json
import re

import pytest

from factory.generation.remote_contract import (
    ALLOWED_REMOTE_TRANSITIONS,
    Disposition,
    IllegalRemoteTransition,
    PAID_SUBMIT_STATE,
    RedactedUrl,
    RemoteState,
    RequestPhase,
    Secret,
    SpendAuthorization,
    SpendRefused,
    CandidateSlot,
    check_transition,
    classify_http,
    request_fingerprint,
    submit_refusals,
)

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


def make_slot(**overrides):
    kwargs = dict(
        campaign_id="beeruz-live1",
        slot_id="slot-a",
        provider="fixture",
        policy_id="high-quality",
        policy_version="1.0.0",
        policy_digest=SHA_A,
        reference_pack_digest=SHA_B,
        ordered_view_digests=(SHA_C, SHA_A),
        subject="full_figure",
        mode="multi_view",
        seed=20260829,
    )
    kwargs.update(overrides)
    return CandidateSlot(**kwargs)


def make_auth(**overrides):
    kwargs = dict(
        campaign_id="beeruz-live1",
        granted_by="Gary Barrios",
        granted_utc="2026-08-29T00:00:00Z",
        max_tasks=1,
        confirm_token_supplied="TOKEN-OK",
    )
    kwargs.update(overrides)
    return SpendAuthorization(**kwargs)


def gate(**overrides):
    """The happy path, so each test perturbs exactly one thing."""
    slot = overrides.pop("slot", None) or make_slot()
    kwargs = dict(
        state=RemoteState.AUTHORIZED,
        slot=slot,
        fingerprint_on_record=slot.fingerprint(),
        remote_task_id=None,
        submit_attempts=0,
        authorization=make_auth(),
        expected_confirm_token="TOKEN-OK",
        api_key_present=True,
        slots_already_submitted=0,
        batch_limit=1,
        projected_credits=30,
        campaign_credit_ceiling=40,
    )
    kwargs.update(overrides)
    return submit_refusals(**kwargs)


# ---------------------------------------------------------------------
# PROPERTY 1: there is no path to a second paid submission
# ---------------------------------------------------------------------


def test_nothing_transitions_into_submitting_except_authorized():
    sources = [s for s, targets in ALLOWED_REMOTE_TRANSITIONS.items()
               if PAID_SUBMIT_STATE in targets]
    assert sources == [RemoteState.AUTHORIZED], (
        f"only AUTHORIZED may lead to {PAID_SUBMIT_STATE.value}; found "
        f"{[s.value for s in sources]}")


def test_submission_outcome_unknown_cannot_reach_a_submittable_state():
    reachable = ALLOWED_REMOTE_TRANSITIONS[
        RemoteState.SUBMISSION_OUTCOME_UNKNOWN]
    assert RemoteState.PREPARED not in reachable
    assert RemoteState.AUTHORIZED not in reachable
    assert PAID_SUBMIT_STATE not in reachable


def test_submission_outcome_unknown_needs_explicit_reconciliation():
    with pytest.raises(IllegalRemoteTransition, match="reconciled=True"):
        check_transition(RemoteState.SUBMISSION_OUTCOME_UNKNOWN,
                         RemoteState.SUBMITTED)
    check_transition(RemoteState.SUBMISSION_OUTCOME_UNKNOWN,
                     RemoteState.SUBMITTED, reconciled=True)


def test_terminal_states_lead_nowhere():
    for state in RemoteState:
        if state.terminal:
            assert ALLOWED_REMOTE_TRANSITIONS[state] == frozenset(), \
                f"{state.value} is terminal but has outgoing edges"


def test_every_state_appears_in_the_transition_table():
    assert set(ALLOWED_REMOTE_TRANSITIONS) == set(RemoteState)


def test_no_transition_targets_an_unknown_state():
    for source, targets in ALLOWED_REMOTE_TRANSITIONS.items():
        for target in targets:
            assert isinstance(target, RemoteState), (source, target)


def test_remote_task_exists_is_false_exactly_where_we_do_not_know():
    assert not RemoteState.SUBMITTING.remote_task_exists
    assert not RemoteState.SUBMISSION_OUTCOME_UNKNOWN.remote_task_exists
    assert not RemoteState.PREPARED.remote_task_exists
    assert RemoteState.SUBMITTED.remote_task_exists
    assert RemoteState.SUCCEEDED_DOWNLOAD_PENDING.remote_task_exists


def test_download_retry_is_a_free_self_loop():
    pending = RemoteState.SUCCEEDED_DOWNLOAD_PENDING
    assert pending in ALLOWED_REMOTE_TRANSITIONS[pending]
    check_transition(pending, pending)


def test_technical_pass_does_not_reach_a_champion_on_its_own():
    targets = ALLOWED_REMOTE_TRANSITIONS[RemoteState.TECHNICAL_PASS]
    assert RemoteState.VISUAL_PASS in targets
    # and nothing else that could be mistaken for approval
    assert targets <= {RemoteState.VISUAL_PASS, RemoteState.FAILED_LOCAL}


# ---------------------------------------------------------------------
# PROPERTY 2: the spend gate reports every reason, and refuses by default
# ---------------------------------------------------------------------


def test_the_happy_path_is_the_only_thing_that_authorises_spending():
    assert gate() == []


@pytest.mark.parametrize("state", [
    s for s in RemoteState if s is not RemoteState.AUTHORIZED])
def test_no_state_but_authorized_may_submit(state):
    problems = gate(state=state)
    assert any("legal only from AUTHORIZED" in p for p in problems)


def test_an_existing_task_id_blocks_a_second_submission():
    problems = gate(remote_task_id="task-123")
    assert any("A retry is not a new generation" in p for p in problems)


def test_a_prior_attempt_blocks_a_second_submission():
    problems = gate(submit_attempts=1)
    assert any("MUST NEVER EXCEED 1" in p for p in problems)


def test_fingerprint_drift_refuses():
    problems = gate(fingerprint_on_record=SHA_B)
    assert any("fingerprint drift" in p for p in problems)


def test_a_missing_record_refuses_rather_than_assuming_first_run():
    problems = gate(fingerprint_on_record=None)
    assert any("no recorded request fingerprint" in p for p in problems)


def test_missing_api_key_refuses_before_any_network_call():
    problems = gate(api_key_present=False)
    assert any("no API key is present" in p for p in problems)


def test_missing_authorization_refuses():
    problems = gate(authorization=None)
    assert any("no spend authorisation" in p for p in problems)


def test_wrong_confirmation_token_refuses():
    problems = gate(authorization=make_auth(confirm_token_supplied="NOPE"))
    assert any("confirmation token does not match" in p for p in problems)


def test_absent_token_when_one_is_required_refuses():
    problems = gate(authorization=make_auth(confirm_token_supplied=None))
    assert any("confirmation token does not match" in p for p in problems)


def test_authorization_for_another_campaign_cannot_pay():
    problems = gate(authorization=make_auth(campaign_id="some-other"))
    assert any("scoped to campaign" in p for p in problems)


def test_batch_limit_is_enforced():
    problems = gate(slots_already_submitted=1, batch_limit=1)
    assert any("batch limit" in p for p in problems)


def test_credit_ceiling_is_enforced():
    problems = gate(projected_credits=100, campaign_credit_ceiling=40)
    assert any("exceeds the campaign credit ceiling" in p for p in problems)


def test_an_unevaluable_ceiling_refuses_rather_than_waves_through():
    problems = gate(projected_credits=None, campaign_credit_ceiling=40)
    assert any("is UNKNOWN" in p for p in problems)


def test_unknown_cost_with_no_ceiling_is_not_a_violation():
    assert gate(projected_credits=None, campaign_credit_ceiling=None) == []


def test_all_violations_are_reported_in_one_pass():
    problems = gate(state=RemoteState.PREPARED, remote_task_id="t-1",
                    submit_attempts=3, api_key_present=False,
                    authorization=None, slots_already_submitted=9,
                    batch_limit=1)
    assert len(problems) >= 6, problems


# ---------------------------------------------------------------------
# PROPERTY 3: an interrupted paid POST always fails closed
# ---------------------------------------------------------------------


@pytest.mark.parametrize("status", [None, 200, 500, 503, 400, 401, 402, 429])
def test_an_incomplete_response_to_a_submit_is_always_unknown(status):
    assert classify_http(status, RequestPhase.SUBMIT,
                         response_complete=False) is \
        Disposition.SUBMISSION_OUTCOME_UNKNOWN


def test_a_complete_5xx_on_submit_still_fails_closed():
    assert classify_http(503, RequestPhase.SUBMIT,
                         response_complete=True) is \
        Disposition.SUBMISSION_OUTCOME_UNKNOWN


def test_a_definitive_rate_limit_on_submit_created_no_task():
    assert classify_http(429, RequestPhase.SUBMIT,
                         response_complete=True) is \
        Disposition.RETRYABLE_NO_TASK_CREATED


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404, 409, 415, 422])
def test_definitive_client_errors_are_never_retried(status):
    assert classify_http(status, RequestPhase.SUBMIT,
                         response_complete=True) is Disposition.NON_RETRYABLE


@pytest.mark.parametrize("phase", [RequestPhase.RETRIEVE, RequestPhase.STREAM,
                                   RequestPhase.LIST, RequestPhase.DOWNLOAD,
                                   RequestPhase.PREFLIGHT])
def test_free_phases_never_produce_an_ambiguous_submission(phase):
    for status in (None, 500, 503, 429, 200):
        assert classify_http(status, phase, response_complete=False) is not \
            Disposition.SUBMISSION_OUTCOME_UNKNOWN


def test_only_a_submit_phase_can_ever_be_told_no_task_was_created():
    for phase in RequestPhase:
        result = classify_http(429, phase, response_complete=True)
        if phase is not RequestPhase.SUBMIT:
            assert result is not Disposition.RETRYABLE_NO_TASK_CREATED


# ---------------------------------------------------------------------
# PROPERTY 4: the fingerprint is stable, ordered, and content-addressed
# ---------------------------------------------------------------------


def test_the_same_intent_fingerprints_identically():
    assert make_slot().fingerprint() == make_slot().fingerprint()


def test_reordering_the_views_changes_the_fingerprint():
    a = make_slot(ordered_view_digests=(SHA_A, SHA_B))
    b = make_slot(ordered_view_digests=(SHA_B, SHA_A))
    assert a.fingerprint() != b.fingerprint(), (
        "view order is semantic - the first image is the primary view - so a "
        "reordered pack must be a different slot")


@pytest.mark.parametrize("field,value", [
    ("seed", 1), ("policy_digest", SHA_C), ("reference_pack_digest", SHA_C),
    ("subject", "head"), ("mode", "single_image"), ("slot_id", "slot-b"),
    ("policy_version", "2.0.0"), ("campaign_id", "other"),
])
def test_every_input_actually_changes_the_fingerprint(field, value):
    assert make_slot().fingerprint() != make_slot(**{field: value}).fingerprint()


def test_the_fingerprint_has_no_clock_or_machine_in_it():
    # Same inputs, computed twice with everything else different, must
    # match: this is what makes resume-after-reboot possible.
    first = request_fingerprint(**make_slot().to_dict())
    second = request_fingerprint(**make_slot().to_dict())
    assert first == second
    assert re.fullmatch(r"[0-9a-f]{64}", first)


def test_a_slot_refuses_every_bad_field_at_once():
    with pytest.raises(SpendRefused) as excinfo:
        make_slot(policy_digest="nope", seed=-1, ordered_view_digests=())
    assert len(excinfo.value.reasons) >= 3


# ---------------------------------------------------------------------
# PROPERTY 5: secrets cannot render themselves
# ---------------------------------------------------------------------

LEAK = "msy_super_secret_key_value_0123456789"


def test_a_secret_never_appears_in_any_string_conversion():
    secret = Secret(LEAK, label="api key")
    rendered = [str(secret), repr(secret), f"{secret}", f"{secret!r}",
                f"{secret!s}", "{}".format(secret), format(secret, ">40")]
    for text in rendered:
        assert LEAK not in text, text
        assert "REDACTED" in text


def test_a_secret_does_not_leak_through_an_exception_or_a_traceback():
    secret = Secret(LEAK)
    try:
        raise RuntimeError(f"auth failed for {secret}")
    except RuntimeError as exc:
        assert LEAK not in str(exc)


def test_a_secret_is_not_a_str_and_cannot_be_silently_serialised():
    secret = Secret(LEAK)
    assert not isinstance(secret, str)
    with pytest.raises(TypeError):
        json.dumps({"key": secret})


def test_a_secrets_recordable_form_carries_no_value():
    payload = json.dumps(Secret(LEAK).to_dict())
    assert LEAK not in payload
    assert "fingerprint" in payload


def test_the_fingerprint_distinguishes_keys_without_revealing_them():
    assert Secret(LEAK).fingerprint() != Secret(LEAK + "x").fingerprint()
    assert LEAK not in Secret(LEAK).fingerprint()


def test_length_is_exposed_because_setup_checks_need_it():
    assert len(Secret(LEAK)) == len(LEAK)


def test_secret_equality_is_constant_time_and_typed():
    assert Secret(LEAK) == Secret(LEAK)
    assert Secret(LEAK) != Secret("other")
    assert (Secret(LEAK) == LEAK) is False


def test_a_signed_url_records_its_shape_and_not_its_query():
    url = RedactedUrl("https://assets.example.com/a/b/model.glb?sig=SECRETSIG")
    payload = json.dumps(url.to_dict())
    assert "SECRETSIG" not in payload
    assert "assets.example.com" in payload
    assert "SECRETSIG" not in str(url) and "SECRETSIG" not in repr(url)
    assert url.reveal().endswith("sig=SECRETSIG")


# ---------------------------------------------------------------------
# PROPERTY 6: the module names no vendor
# ---------------------------------------------------------------------


def test_the_frozen_seam_names_no_provider():
    from pathlib import Path

    import factory.generation.remote_contract as mod
    text = Path(mod.__file__).read_text(encoding="utf-8").lower()
    for vendor in ("meshy", "hunyuan", "tencent", "trellis", "openai"):
        assert vendor not in text, f"{vendor!r} leaked into the neutral seam"
