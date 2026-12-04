"""The error table, and the 429 that is not an error."""

from __future__ import annotations

import pytest

from factory.generation.contracts import RefusalCode
from factory.generation.providers.meshy import errors
from factory.generation.providers.meshy.errors import (
    RateLimitKind,
    read_error,
)
from factory.generation.remote_contract import Disposition, RequestPhase

from .conftest import fixture_json


def test_402_is_resource_unavailable_and_never_retried():
    reading = read_error(status=402, phase=RequestPhase.SUBMIT,
                         response_complete=True,
                         vendor_message=fixture_json(
                             "error_402.json")["message"])
    assert reading.refusal_code is RefusalCode.RESOURCE_UNAVAILABLE
    assert reading.disposition is Disposition.NON_RETRYABLE
    assert reading.retryable is False


@pytest.mark.parametrize("status", [401, 403])
def test_401_and_403_are_refusals_and_never_retried(status):
    reading = read_error(status=status, phase=RequestPhase.SUBMIT,
                         response_complete=True)
    assert reading.refusal_code is RefusalCode.PROVIDER_UNAVAILABLE
    assert reading.disposition is Disposition.NON_RETRYABLE


def test_400_404_409_422_are_definitive_client_errors():
    for status in (400, 404, 409, 422):
        reading = read_error(status=status, phase=RequestPhase.SUBMIT,
                             response_complete=True)
        assert reading.disposition is Disposition.NON_RETRYABLE
        assert reading.refusal_code is RefusalCode.INVALID_REQUEST


def test_409_and_422_are_marked_undocumented_rather_than_invented():
    table = errors.error_map()["http"]
    assert table["409"]["documented_by_vendor"] is False
    assert table["422"]["documented_by_vendor"] is False
    assert table["402"]["documented_by_vendor"] is True


def test_rate_limit_exceeded_is_an_error_that_backs_off():
    message = fixture_json("error_429_rate_limit.json")["message"]
    reading = read_error(status=429, phase=RequestPhase.RETRIEVE,
                         response_complete=True, vendor_message=message)
    assert reading.rate_limit is RateLimitKind.RATE_LIMIT_EXCEEDED
    assert reading.queue_full is False
    assert reading.disposition is Disposition.RETRYABLE_SAME_TASK


def test_no_more_concurrent_tasks_is_not_an_error():
    """The account's queue is full. Hold the slot; nothing is wrong."""
    message = fixture_json(
        "error_429_no_more_concurrent_tasks.json")["message"]
    reading = read_error(status=429, phase=RequestPhase.SUBMIT,
                         response_complete=True, vendor_message=message)
    assert reading.rate_limit is RateLimitKind.NO_MORE_CONCURRENT_TASKS
    assert reading.queue_full is True
    # A complete response saying "I did not take this" - so no task was
    # created and the slot may be submitted again.
    assert reading.disposition is Disposition.RETRYABLE_NO_TASK_CREATED
    assert errors.error_map()["rate_limit_429"][
        "NoMoreConcurrentTasks"]["is_an_error"] is False


def test_the_two_429s_are_distinguished_and_a_third_is_not_assumed_harmless():
    assert errors.classify_rate_limit(429, "RateLimitExceeded") is \
        RateLimitKind.RATE_LIMIT_EXCEEDED
    assert errors.classify_rate_limit(429, "NoMoreConcurrentTasks") is \
        RateLimitKind.NO_MORE_CONCURRENT_TASKS
    assert errors.classify_rate_limit(429, "something else entirely") is \
        RateLimitKind.UNRECOGNISED_429
    assert errors.classify_rate_limit(500, "NoMoreConcurrentTasks") is \
        RateLimitKind.NOT_RATE_LIMITED
    # An unrecognised 429 must NOT be read as queue_full.
    reading = read_error(status=429, phase=RequestPhase.SUBMIT,
                         response_complete=True, vendor_message="?")
    assert reading.queue_full is False


def test_a_complete_500_on_a_submit_fails_closed():
    reading = read_error(status=500, phase=RequestPhase.SUBMIT,
                         response_complete=True)
    assert reading.disposition is Disposition.SUBMISSION_OUTCOME_UNKNOWN
    assert reading.refusal_code is None


def test_a_500_on_a_free_call_is_just_a_wait():
    reading = read_error(status=500, phase=RequestPhase.RETRIEVE,
                         response_complete=True)
    assert reading.disposition is Disposition.RETRYABLE_SAME_TASK


def test_an_incomplete_submit_outranks_every_status_code():
    for status in (200, 400, 402, 429, 500, None):
        reading = read_error(status=status, phase=RequestPhase.SUBMIT,
                             response_complete=False)
        assert reading.disposition is \
            Disposition.SUBMISSION_OUTCOME_UNKNOWN, status


def test_no_retry_after_is_documented_so_none_is_unknown():
    assert errors.retry_after_seconds(None) is None
    assert errors.retry_after_seconds({}) is None
    assert errors.retry_after_seconds({"Retry-After": "not a number"}) is None
    assert errors.retry_after_seconds({"retry-after": "2.5"}) == 2.5


@pytest.mark.parametrize("name,code,expected", [
    ("task_failed_image_too_complex.json", "image_too_complex",
     RefusalCode.INVALID_REQUEST),
    ("task_failed_model_missing_uv.json", "model_missing_uv",
     RefusalCode.INVALID_REQUEST),
    ("task_failed_model_insufficient_uv.json", "model_insufficient_uv",
     RefusalCode.INVALID_REQUEST),
    ("task_failed_invalid_input.json", "invalid_input",
     RefusalCode.INVALID_REQUEST),
    ("task_failed_moderation_blocked.json", "moderation_blocked",
     RefusalCode.RIGHTS_NOT_CLEARED),
    ("task_failed_timeout.json", "timeout",
     RefusalCode.RESOURCE_UNAVAILABLE),
    ("task_failed_format_conversion_failed.json", "format_conversion_failed",
     RefusalCode.INVALID_REQUEST),
])
def test_every_documented_task_error_code_has_a_recorded_reading(
        name, code, expected):
    payload = fixture_json(name)
    record = errors.task_error_record(payload["task_error"])
    assert record["verbatim"]["code"] == code
    assert record["verbatim"]["message"] == payload["task_error"]["message"]
    assert record["verbatim"]["doc_url"] == payload["task_error"]["doc_url"]
    assert record["verbatim"]["type"] == payload["task_error"]["type"]
    assert record["documented_code"] is True
    assert record["documented_type"] is True
    assert record["our_reading"] == expected.value
    assert record["reading_is_an_interpretation"] is True


def test_a_fixture_exists_for_every_documented_task_error_code():
    """A code with no fixture is a code nobody proved we can read."""
    from .conftest import FIXTURES

    for code in errors.TASK_ERROR_CODES:
        assert (FIXTURES / f"task_failed_{code}.json").is_file(), code


def test_an_undocumented_task_error_code_is_not_silently_mapped():
    record = errors.task_error_record(
        {"type": "who_knows", "message": "m", "code": "brand_new_code"})
    assert record["documented_code"] is False
    assert record["documented_type"] is False
    assert record["our_reading"] is None


def test_an_undocumented_code_still_falls_through_to_a_documented_type():
    record = errors.task_error_record(
        {"type": "server_error", "message": "m", "code": "brand_new_code"})
    assert record["our_reading"] == RefusalCode.PROVIDER_UNAVAILABLE.value


def test_the_error_map_is_generated_from_the_tables_it_describes():
    generated = errors.error_map()
    assert generated["http"]["402"]["refusal_code"] == \
        RefusalCode.RESOURCE_UNAVAILABLE.value
    assert generated["http"]["500"]["disposition_by_phase"]["submit"] == \
        Disposition.SUBMISSION_OUTCOME_UNKNOWN.value
    assert generated["http"]["500"]["disposition_by_phase"]["retrieve"] == \
        Disposition.RETRYABLE_SAME_TASK.value
    assert generated["task_error"]["documented_codes"] == \
        list(errors.TASK_ERROR_CODES)
    assert generated["approves"] == "NOTHING."
