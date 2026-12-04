"""The provider: preflight spends nothing, submit spends once, list raises."""

from __future__ import annotations

import hashlib
import json

import pytest

from factory.generation import registry
from factory.generation.contracts import (
    Budget,
    GenerationMode,
    GenerationRefusal,
    GenerationRequest,
    ReferencePackRef,
    Subject,
)
from factory.generation.provider import GenerationProvider
from factory.generation.providers.meshy import licence, policies
from factory.generation.providers.meshy.endpoints import (
    Endpoint,
    MeshyProtocolError,
)
from factory.generation.providers.meshy.provider import (
    ListingUnavailable,
    MeshyProvider,
    SubmissionOutcomeUnknown,
    SubmitRejected,
)
from factory.generation.remote_contract import (
    CandidateSlot,
    Disposition,
    RemoteState,
    SubmissionPlan,
    submit_refusals,
)

from .conftest import FAKE_KEY, fixture_bytes, fixture_json, four_views
from .mockserver import ECHO_AUTH, MockResponse

TASK_ID = "0193f2c4-51a7-7b3e-9d20-6c1a4f8e0001"
CREATE_PATH = "/openapi/v1/multi-image-to-3d"
TASK_PATH = f"/openapi/v1/multi-image-to-3d/{TASK_ID}"
STREAM_PATH = f"{TASK_PATH}/stream"
BALANCE_PATH = "/openapi/v1/balance"
LIVE1 = policies.LIVE1_POLICY_ID


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_plan(images=None, policy_id: str = LIVE1):
    chosen = policies.policy(policy_id)
    images = four_views() if images is None else images
    built = policies.build_payload(chosen, images)
    slot = CandidateSlot(
        campaign_id="afgen-c1-live1",
        slot_id="slot-a",
        provider="meshy",
        policy_id=policies.slot_policy_id(chosen),
        policy_version=chosen.version,
        policy_digest=chosen.digest(),
        reference_pack_digest=_sha(b"beeruz-reference-pack"),
        ordered_view_digests=built.image_digests,
        subject=chosen.subject.value,
        mode=chosen.mode.value,
        seed=7,
    )
    return SubmissionPlan(slot=slot, endpoint_key=chosen.endpoint.value,
                          payload=built.payload, images=tuple(images))


# ---------------------------------------------------------------------
# Registration and the neutral seam
# ---------------------------------------------------------------------


def test_it_satisfies_the_frozen_remote_driver_protocol():
    from factory.generation.remote_contract import RemoteDriver

    provider = MeshyProvider()
    assert isinstance(provider, RemoteDriver)
    assert provider.provider_name == "meshy"
    for method in ("preflight", "submit", "retrieve", "stream",
                   "list_recent", "download_plan"):
        assert callable(getattr(provider, method)), method


def test_the_registry_resolves_the_provider_by_name_alone():
    """Asserted by CONTRACT, not by class identity — deliberately.

    ``tests/unit/generation/test_registry.py`` proves that resolution is
    lazy by deleting every ``factory.generation.providers.*`` entry from
    ``sys.modules``. That is legitimate, and it means a later import
    re-executes this package and produces a SECOND class object with the
    same qualified name. ``isinstance`` against a class this module
    imported earlier then fails, while nothing is actually wrong.

    Any lane that resolves this provider by name will meet the same
    thing, so the property worth asserting is that the registry hands
    back something that IS a provider named 'meshy' — not that it is
    the identical class object this module happens to hold.
    """
    built = registry.create("meshy")
    assert isinstance(built, GenerationProvider)
    assert type(built).__name__ == MeshyProvider.__name__
    assert built.name == "meshy"
    assert built.commercial_use_cleared is False
    assert "meshy" in registry.discoverable_names()


def test_the_package_survives_being_re_imported():
    """A purge of ``sys.modules`` must not leave the registry broken.

    ``__init__.py`` registers with ``replace=True`` precisely so this
    works; without it the re-import would raise "already registered"
    and every later ``create('meshy')`` in the session would fail.
    """
    import importlib
    import sys

    for name in [m for m in list(sys.modules)
                 if m.startswith("factory.generation.providers.meshy")]:
        del sys.modules[name]
    reloaded = importlib.import_module("factory.generation.providers.meshy")
    assert reloaded.PROVIDER_NAME == "meshy"
    rebuilt = registry.create("meshy")
    assert rebuilt.name == "meshy"
    assert isinstance(rebuilt, GenerationProvider)


def test_it_declares_no_weights_and_says_why():
    provider = MeshyProvider()
    assert provider.weights_digests == {}
    assert "no weight files" in provider.describe()[
        "weights_digests_empty_because"]
    assert provider.describe()["pinned_by"] == \
        "artifact hash + remote task id + policy digest"


def test_hosted_generation_is_never_described_as_deterministic():
    provider = MeshyProvider()
    assert provider.capabilities().deterministic is False
    assert "NOT deterministic" in provider.describe()["determinism"]


def test_typical_seconds_is_unknown_rather_than_zero():
    assert MeshyProvider().capabilities().typical_seconds is None


def test_commercial_use_is_not_cleared_and_training_data_is_fail_closed():
    provider = MeshyProvider()
    assert provider.commercial_use_cleared is False
    assert provider.usable_as_training_data is False
    assert "NOT READ" in licence.TRAINING_DATA_SOURCE
    assert "an unread licence grants nothing" in licence.TRAINING_DATA_SOURCE


def test_the_plan_context_is_a_declaration_and_never_an_api_fact():
    record = licence.plan_context_record()
    assert record["plan_context"] == "paid_subscription_user_declared"
    assert record["plan_context_source"] == "user_declaration"
    assert record["plan_context_source"] != "api"


def test_every_unread_rights_clause_is_listed_rather_than_guessed():
    entry = licence.ledger_entry(date="2026-08-29", verified_from=["docs"])
    assert licence.missing_ledger_fields(entry) == []
    assert entry["generated_output_rights"][
        "creator_claims_rights_in_outputs"] is None
    assert entry["commercial_use"]["permitted_by_vendor"] is None
    assert set(entry["unread_clauses"]) == set(licence.UNREAD_CLAUSES)
    assert entry["service_terms"]["terms_of_service_read"] is False


def test_the_quoted_clauses_are_verified_against_the_evidence_file():
    from pathlib import Path

    repo = Path(__file__).resolve().parents[3]
    result = licence.verify_against(repo / licence.EVIDENCE_FILE)
    assert result["verified"] is True, result["reason"]


# ---------------------------------------------------------------------
# generate() refuses
# ---------------------------------------------------------------------


def test_the_local_blocking_generate_path_refuses(provider):
    pack = ReferencePackRef(
        pack_id="beeruz", pack_digest=_sha(b"p"),
        view_ids=("front", "left"),
        view_digests={"front": _sha(b"f"), "left": _sha(b"l")})
    request = GenerationRequest(
        request_id="req-1", reference_pack=pack,
        mode=GenerationMode.MULTI_VIEW, subject=Subject.FULL_FIGURE,
        seed=1, params={"meshy": {"policy_id": LIVE1}},
        budget=Budget(max_seconds=600, max_vram_gb=0, max_candidates=1))
    with pytest.raises(GenerationRefusal) as excinfo:
        provider.generate(request, ctx=None)
    assert any("submit_refusals" in reason for reason in excinfo.value.reasons)


def test_validate_refuses_an_unknown_or_uncallable_policy(provider):
    pack = ReferencePackRef(
        pack_id="beeruz", pack_digest=_sha(b"p"), view_ids=("front",),
        view_digests={"front": _sha(b"f")})
    request = GenerationRequest(
        request_id="req-2", reference_pack=pack,
        mode=GenerationMode.SINGLE_IMAGE, subject=Subject.FULL_FIGURE,
        seed=1, params={"meshy": {"policy_id": "MESHY_REMESH"}},
        budget=Budget(max_seconds=600, max_vram_gb=0, max_candidates=1))
    errors = provider.validate(request)
    assert any("NOT CALLABLE" in error for error in errors)


# ---------------------------------------------------------------------
# preflight
# ---------------------------------------------------------------------


def test_preflight_generates_nothing_and_records_zero_credits(api, provider):
    api.on("GET", BALANCE_PATH, MockResponse(body=fixture_json(
        "balance.json")))
    report = provider.preflight()
    record = report.to_dict()
    assert record["generated_any_asset"] is False
    assert record["credits_spent"] == 0
    assert record["credit_balance"] == 1200
    assert record["authenticated"] is True
    assert record["docs_version"] == "meshy-docs-2026-08-28"
    assert record["plan_context"] == "paid_subscription_user_declared"
    # And nothing that creates a task was ever called.
    assert api.count("POST", CREATE_PATH) == 0
    assert [r.method for r in api.requests] == ["GET"]


def test_preflight_records_the_key_fingerprint_and_never_the_key(api,
                                                                 provider):
    api.on("GET", BALANCE_PATH, MockResponse(body={"balance": 5}))
    record = provider.preflight().to_dict()
    assert record["api_key_fingerprint"]
    assert FAKE_KEY not in json.dumps(record)


def test_preflight_reports_a_401_rather_than_pretending_to_be_authed(
        api, provider):
    api.on("GET", BALANCE_PATH, MockResponse(
        status=401, body=fixture_json("error_401.json")))
    report = provider.preflight()
    assert report.reachable is True
    assert report.authenticated is False
    assert report.credit_balance is None
    assert any("status=401" in note for note in report.notes)


def test_preflight_with_no_key_refuses_before_any_socket(api):
    provider = MeshyProvider(env={})
    report = provider.preflight()
    assert report.reachable is False
    assert report.authenticated is False
    assert report.api_key_fingerprint is None
    assert api.requests == []


def test_preflight_reports_an_egress_refusal_instead_of_exploding():
    """Preflight is the diagnostic. It must say what stopped it."""
    provider = MeshyProvider(env={"MESHY_API_KEY": FAKE_KEY})
    report = provider.preflight()
    assert report.reachable is False
    assert report.notes, "preflight must say what stopped it"
    # NOT asserted after integration: which of the independent
    # refusals fired. The worker-lane refusal is true in a lane and
    # false in the main repo -- an environment fact, not a property.
    # The property (refused, with reasons) is asserted above.
    assert report.to_dict()["credits_spent"] == 0


# ---------------------------------------------------------------------
# submit — the only method that spends
# ---------------------------------------------------------------------


def test_a_successful_create_persists_the_task_id_in_the_receipt(api,
                                                                provider):
    api.on("POST", CREATE_PATH, MockResponse(body=fixture_json(
        "create_success.json")))
    receipt = provider.submit(make_plan())
    assert receipt.remote_task_id == TASK_ID
    assert receipt.http_status == 200
    assert receipt.endpoint_key == "multi-image-to-3d"
    assert receipt.check() == []
    assert receipt.to_dict()["remote_task_id"] == TASK_ID
    assert api.count("POST", CREATE_PATH) == 1


def test_the_submitted_body_is_exactly_what_the_policy_declares(api,
                                                               provider):
    api.on("POST", CREATE_PATH, MockResponse(body=fixture_json(
        "create_success.json")))
    provider.submit(make_plan())
    sent = api.requests[0].json()
    assert sent["ai_model"] == "meshy-7"
    assert sent["should_remesh"] is False
    assert sent["pose_mode"] == "a-pose"
    assert "ultra_mode" not in sent
    assert len(sent["image_urls"]) == 4


def test_multi_image_ordering_survives_the_whole_round_trip(api, provider):
    """Index 0 is the front, from the caller's bytes to the wire."""
    import base64

    api.on("POST", CREATE_PATH, MockResponse(body=fixture_json(
        "create_success.json")))
    views = four_views()
    plan = make_plan(views)
    provider.submit(plan)
    on_the_wire = [base64.b64decode(uri.split(",", 1)[1])
                   for uri in api.requests[0].json()["image_urls"]]
    assert on_the_wire == list(views)
    assert list(plan.slot.ordered_view_digests) == [_sha(v) for v in views]
    assert plan.slot.ordered_view_digests[0] == _sha(views[0])


def test_reordering_the_views_is_a_different_slot_fingerprint():
    views = four_views()
    forward = make_plan(views).slot.fingerprint()
    backward = make_plan(tuple(reversed(views))).slot.fingerprint()
    assert forward != backward


def test_a_truncated_create_response_is_submission_outcome_unknown(api,
                                                                  provider):
    partial = fixture_bytes("create_truncated.partial")
    api.on("POST", CREATE_PATH, MockResponse(
        body=partial, declared_length=len(partial) + 200))
    with pytest.raises(SubmissionOutcomeUnknown) as excinfo:
        provider.submit(make_plan())
    assert "WE MAY HAVE BEEN CHARGED" in str(excinfo.value)
    assert api.count("POST", CREATE_PATH) == 1


def test_a_200_with_no_readable_task_id_is_also_outcome_unknown(api,
                                                               provider):
    api.on("POST", CREATE_PATH, MockResponse(body={"ok": True}))
    with pytest.raises(SubmissionOutcomeUnknown) as excinfo:
        provider.submit(make_plan())
    assert "may still have been charged" in str(excinfo.value)


def test_a_500_on_submit_is_outcome_unknown_and_never_retried(api, provider):
    api.on("POST", CREATE_PATH,
           MockResponse(status=500, body=fixture_json("error_500.json")),
           MockResponse(status=200, body=fixture_json("create_success.json")))
    with pytest.raises(SubmissionOutcomeUnknown):
        provider.submit(make_plan())
    assert api.count("POST", CREATE_PATH) == 1


def test_a_401_on_submit_is_a_rejection_with_the_key_redacted(api, provider):
    api.on("POST", CREATE_PATH, MockResponse(
        status=401, body={"message": f"bad key: {ECHO_AUTH}"}))
    with pytest.raises(SubmitRejected) as excinfo:
        provider.submit(make_plan())
    assert excinfo.value.reading.disposition is Disposition.NON_RETRYABLE
    assert FAKE_KEY not in str(excinfo.value)
    assert FAKE_KEY not in json.dumps(excinfo.value.reading.to_dict())


def test_a_402_on_submit_is_resource_unavailable_and_never_retried(api,
                                                                  provider):
    from factory.generation.contracts import RefusalCode

    api.on("POST", CREATE_PATH, MockResponse(
        status=402, body=fixture_json("error_402.json")))
    with pytest.raises(SubmitRejected) as excinfo:
        provider.submit(make_plan())
    assert excinfo.value.reading.refusal_code is \
        RefusalCode.RESOURCE_UNAVAILABLE
    assert excinfo.value.reading.disposition is Disposition.NON_RETRYABLE
    assert api.count("POST", CREATE_PATH) == 1


def test_rate_limit_exceeded_on_submit_created_no_task(api, provider):
    api.on("POST", CREATE_PATH, MockResponse(
        status=429, body=fixture_json("error_429_rate_limit.json")))
    with pytest.raises(SubmitRejected) as excinfo:
        provider.submit(make_plan())
    assert excinfo.value.queue_full is False
    assert excinfo.value.reading.disposition is \
        Disposition.RETRYABLE_NO_TASK_CREATED


def test_no_more_concurrent_tasks_surfaces_as_a_queue_signal(api, provider):
    """The campaign holds the slot; a full queue is not a failure."""
    api.on("POST", CREATE_PATH, MockResponse(
        status=429,
        body=fixture_json("error_429_no_more_concurrent_tasks.json")))
    with pytest.raises(SubmitRejected) as excinfo:
        provider.submit(make_plan())
    assert excinfo.value.queue_full is True
    assert "queue_full=True" in str(excinfo.value)


def test_submit_refuses_a_payload_that_omits_should_remesh(api, provider):
    plan = make_plan()
    body = {k: v for k, v in plan.payload.items() if k != "should_remesh"}
    hostile = SubmissionPlan(slot=plan.slot, endpoint_key=plan.endpoint_key,
                             payload=body)
    with pytest.raises(policies.PolicyViolation) as excinfo:
        provider.submit(hostile)
    assert any("should_remesh" in r for r in excinfo.value.reasons)
    assert api.requests == []


def test_submit_refuses_ultra_mode_on_a_multi_image_plan(api, provider):
    plan = make_plan()
    hostile = SubmissionPlan(slot=plan.slot, endpoint_key=plan.endpoint_key,
                             payload={**plan.payload, "ultra_mode": True})
    with pytest.raises(policies.PolicyViolation):
        provider.submit(hostile)
    assert api.requests == []


def test_submit_refuses_an_unknown_endpoint_before_any_socket(api, provider):
    plan = make_plan()
    hostile = SubmissionPlan(slot=plan.slot, endpoint_key="text-to-3d",
                             payload=plan.payload)
    with pytest.raises(GenerationRefusal):
        provider.submit(hostile)
    assert api.requests == []


def test_the_plans_record_carries_digests_and_never_an_image():
    record = make_plan().to_record()
    blob = json.dumps(record)
    assert "data:image" not in blob
    assert record["image_count"] == 4
    assert record["image_bytes_total"] > 0
    assert len(record["payload_digest"]) == 64


# ---------------------------------------------------------------------
# The spend gate agrees with this provider
# ---------------------------------------------------------------------


def test_the_frozen_spend_gate_permits_exactly_one_submission():
    from factory.generation.remote_contract import SpendAuthorization

    plan = make_plan()
    grant = SpendAuthorization(
        campaign_id="afgen-c1-live1", granted_by="gary",
        granted_utc="2026-08-29T00:00:00Z", max_tasks=4, max_credits=120,
        confirm_token_supplied="yes-spend")
    common = dict(
        slot=plan.slot, fingerprint_on_record=plan.slot.fingerprint(),
        remote_task_id=None, authorization=grant,
        expected_confirm_token="yes-spend", api_key_present=True,
        slots_already_submitted=0, batch_limit=4, projected_credits=30,
        campaign_credit_ceiling=120)
    assert submit_refusals(state=RemoteState.AUTHORIZED, submit_attempts=0,
                           **common) == []
    # ...and never a second one.
    again = submit_refusals(state=RemoteState.AUTHORIZED, submit_attempts=1,
                            **common)
    assert any("MUST NEVER EXCEED 1" in reason for reason in again)


# ---------------------------------------------------------------------
# retrieve / stream / follow
# ---------------------------------------------------------------------


def test_polling_only_reaches_a_terminal_snapshot(api, provider):
    api.on("GET", TASK_PATH,
           MockResponse(body=fixture_json("task_pending.json")),
           MockResponse(body=fixture_json("task_in_progress.json")),
           MockResponse(body=fixture_json("task_succeeded.json")))
    states = [provider.retrieve(TASK_ID).state for _ in range(3)]
    assert states == [RemoteState.PENDING, RemoteState.IN_PROGRESS,
                      RemoteState.SUCCEEDED_REMOTE]


def test_a_failed_task_carries_the_vendors_words_verbatim(api, provider):
    payload = fixture_json("task_failed_image_too_complex.json")
    api.on("GET",
           f"/openapi/v1/multi-image-to-3d/{payload['id']}",
           MockResponse(body=payload))
    snapshot = provider.retrieve(payload["id"])
    assert snapshot.state is RemoteState.FAILED_REMOTE
    record = provider.failure_record(snapshot, payload["task_error"])
    assert record["task_error"]["verbatim"] == payload["task_error"]
    assert record["task_error"]["our_reading"] == "invalid_request"
    assert record["consumed_credits"] == 0


def test_an_sse_disconnect_hands_off_to_polling_and_finishes(api, provider):
    """The whole documented shape: stream primary, polling authoritative."""
    from .conftest import fixture_text

    body = fixture_text("stream_disconnect.sse").encode("utf-8")
    api.on("GET", STREAM_PATH, MockResponse(
        content_type="text/event-stream", chunks=((body, 0.0),)))
    api.on("GET", TASK_PATH, MockResponse(body=fixture_json(
        "task_succeeded.json")))
    seen = []
    snapshot, outcome = provider.follow(TASK_ID, on_update=seen.append,
                                        silence_timeout=1.0)
    assert snapshot.state is RemoteState.SUCCEEDED_REMOTE
    assert outcome.terminal is False
    assert outcome.ended_because == "eof"
    assert [s.progress for s in seen] == [10, 55, 100]
    assert api.count("GET", TASK_PATH) == 1


def test_a_stream_that_finishes_never_needs_a_poll(api, provider):
    from .conftest import fixture_text

    body = fixture_text("stream_progress.sse").encode("utf-8")
    api.on("GET", STREAM_PATH, MockResponse(
        content_type="text/event-stream", chunks=((body, 0.0),)))
    snapshot, outcome = provider.follow(TASK_ID, silence_timeout=1.0)
    assert snapshot.state is RemoteState.SUCCEEDED_REMOTE
    assert outcome.terminal is True
    assert api.count("GET", TASK_PATH) == 0


def test_retrieve_raises_on_a_404_rather_than_inventing_a_state(api,
                                                               provider):
    api.on("GET", TASK_PATH, MockResponse(
        status=404, body=fixture_json("error_404.json")))
    with pytest.raises(MeshyProtocolError):
        provider.retrieve(TASK_ID)


def test_a_submitted_task_remembers_which_endpoint_created_it(api, provider):
    api.on("POST", CREATE_PATH, MockResponse(body=fixture_json(
        "create_success.json")))
    provider.submit(make_plan())
    assert provider.endpoint_for(TASK_ID) == \
        (Endpoint.MULTI_IMAGE_TO_3D, False)
    assert provider.endpoint_for("unknown-id")[1] is True


# ---------------------------------------------------------------------
# list_recent
# ---------------------------------------------------------------------


def test_list_recent_raises_when_listing_is_unsupported(api, transport):
    """() would be indistinguishable from 'you have no tasks'."""
    provider = MeshyProvider(transport=transport, listing_supported=False)
    with pytest.raises(ListingUnavailable) as excinfo:
        provider.list_recent(limit=5)
    assert "license a duplicate paid submission" in str(excinfo.value)


def test_list_recent_raises_on_a_failed_list_call(api, provider):
    api.on("GET", CREATE_PATH, MockResponse(
        status=500, body=fixture_json("error_500.json")))
    with pytest.raises(ListingUnavailable) as excinfo:
        provider.list_recent(limit=5)
    assert "Raising rather than returning ()" in str(excinfo.value)


def test_list_recent_raises_on_a_half_readable_page(api, provider):
    entries = list(fixture_json("task_list.json"))
    entries[1] = {"id": "x", "status": "SOMETHING_NEW"}
    api.on("GET", CREATE_PATH, MockResponse(body=entries))
    with pytest.raises(ListingUnavailable):
        provider.list_recent(limit=5)


@pytest.mark.parametrize("bad", [0, -1, "5", True, None])
def test_list_recent_raises_on_a_nonsense_limit(api, provider, bad):
    with pytest.raises(ListingUnavailable):
        provider.list_recent(limit=bad)


def test_list_recent_returns_tasks_newest_first(api, provider):
    api.on("GET", CREATE_PATH, MockResponse(body=fixture_json(
        "task_list.json")))
    tasks = provider.list_recent(limit=5)
    assert [t.remote_task_id for t in tasks] == [
        TASK_ID, "0193f2c4-51a7-7b3e-9d20-6c1a4f8e0002"]
    assert tasks[0].state is RemoteState.SUCCEEDED_REMOTE


def test_an_empty_list_is_only_believable_with_its_evidence(api, provider):
    api.on("GET", CREATE_PATH, MockResponse(body=[]))
    tasks, meta = provider.list_recent_detail(limit=5)
    assert tasks == ()
    assert meta["complete"] is True
    assert meta["authoritative"] is True
    assert meta["http_status"] == 200
    assert "ONLY case" in meta["empty_means"]


def test_reconciliation_can_recognise_our_task_after_an_unknown_submit(
        api, provider):
    """The one documented way out of SUBMISSION_OUTCOME_UNKNOWN."""
    from factory.generation.remote_contract import check_transition

    partial = fixture_bytes("create_truncated.partial")
    api.on("POST", CREATE_PATH, MockResponse(
        body=partial, declared_length=len(partial) + 200))
    with pytest.raises(SubmissionOutcomeUnknown):
        provider.submit(make_plan())

    api.on("GET", CREATE_PATH, MockResponse(body=fixture_json(
        "task_list.json")))
    found = [t for t in provider.list_recent(limit=10)
             if t.remote_task_id == TASK_ID]
    assert found
    check_transition(RemoteState.SUBMISSION_OUTCOME_UNKNOWN,
                     RemoteState.SUBMITTED, reconciled=True)


# ---------------------------------------------------------------------
# download_plan
# ---------------------------------------------------------------------


def test_the_download_plan_enumerates_every_artifact_with_redacted_urls(
        api, provider):
    api.on("GET", TASK_PATH, MockResponse(body=fixture_json(
        "task_succeeded.json")))
    items = provider.download_plan(provider.retrieve(TASK_ID))
    names = [item.name for item in items]
    assert "model.glb" in names
    assert "texture.0.base_color" in names
    assert "thumbnail.front" in names
    assert "alpha_thumbnail_url" in names
    assert len(names) == len(set(names))
    blob = json.dumps([item.to_dict() for item in items])
    assert "sig=" not in blob
    assert "assets.example.invalid" in blob      # host is recorded
    assert all(item.expected_sha256 is None for item in items)


def test_a_snapshot_with_no_assets_offers_nothing_rather_than_guessing(
        api, provider):
    api.on("GET", TASK_PATH, MockResponse(body=fixture_json(
        "task_pending.json")))
    assert provider.download_plan(provider.retrieve(TASK_ID)) == ()


def test_expiry_is_unknown_when_the_vendor_reported_none(api, provider):
    api.on("GET", TASK_PATH, MockResponse(body=fixture_json(
        "task_pending.json")))
    snapshot = provider.retrieve(TASK_ID)
    assert MeshyProvider.assets_expired(snapshot, now_ms=99999999999999) \
        is None


def test_expiry_is_decided_against_the_reported_deadline(api, provider):
    api.on("GET", TASK_PATH, MockResponse(body=fixture_json(
        "task_succeeded.json")))
    snapshot = provider.retrieve(TASK_ID)
    assert MeshyProvider.assets_expired(snapshot, 1788221039999) is False
    assert MeshyProvider.assets_expired(snapshot, 1788221040000) is True
