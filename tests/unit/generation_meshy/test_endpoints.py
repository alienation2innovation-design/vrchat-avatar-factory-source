"""URLs and parsers: strict, and fail-closed on anything unrecognised."""

from __future__ import annotations

import json

import pytest

from factory.generation.providers.meshy import endpoints
from factory.generation.providers.meshy.endpoints import (
    Endpoint,
    MeshyProtocolError,
)
from factory.generation.remote_contract import RedactedUrl, RemoteState

from .conftest import fixture_json

BASE = "https://api.meshy.ai/openapi/v1"


def test_url_builders():
    assert endpoints.create_url(BASE, Endpoint.MULTI_IMAGE_TO_3D) == \
        f"{BASE}/multi-image-to-3d"
    assert endpoints.retrieve_url(BASE, Endpoint.IMAGE_TO_3D, "abc") == \
        f"{BASE}/image-to-3d/abc"
    assert endpoints.stream_url(BASE, Endpoint.IMAGE_TO_3D, "abc") == \
        f"{BASE}/image-to-3d/abc/stream"
    assert endpoints.balance_url(BASE) == f"{BASE}/balance"
    assert endpoints.balance_url(BASE + "/") == f"{BASE}/balance"


def test_a_task_id_is_percent_encoded_into_the_path():
    """We do not parse the id. That is not the same as pasting it."""
    url = endpoints.retrieve_url(BASE, Endpoint.IMAGE_TO_3D, "a/b?c=d")
    assert url == f"{BASE}/image-to-3d/a%2Fb%3Fc%3Dd"


@pytest.mark.parametrize("bad", ["", "   ", None, 7])
def test_an_unusable_task_id_raises(bad):
    with pytest.raises(MeshyProtocolError):
        endpoints.retrieve_url(BASE, Endpoint.IMAGE_TO_3D, bad)


def test_list_url_rejects_nonsense_paging():
    with pytest.raises(MeshyProtocolError):
        endpoints.list_url(BASE, Endpoint.IMAGE_TO_3D, page_num=0)
    with pytest.raises(MeshyProtocolError):
        endpoints.list_url(BASE, Endpoint.IMAGE_TO_3D, page_size=0)


def test_an_alias_resolves_and_says_it_was_an_alias():
    assert endpoints.resolve_model("latest") == ("meshy-7", True)
    assert endpoints.resolve_model("meshy-7") == ("meshy-7", False)


def test_parse_create_reads_the_documented_shape():
    assert endpoints.parse_create({"result": "abc"}) == "abc"
    assert endpoints.parse_create({"id": "abc"}) == "abc"
    assert endpoints.parse_create(fixture_json("create_success.json")) == \
        "0193f2c4-51a7-7b3e-9d20-6c1a4f8e0001"


@pytest.mark.parametrize("payload", [{}, {"result": ""}, {"result": 7},
                                     [], "abc", None])
def test_parse_create_raises_rather_than_inventing_a_task_id(payload):
    """A task id we could not read is one we may still have paid for."""
    with pytest.raises(MeshyProtocolError):
        endpoints.parse_create(payload)


def test_succeeded_maps_to_succeeded_remote_not_vaulted():
    snapshot = endpoints.parse_task(fixture_json("task_succeeded.json"))
    assert snapshot.state is RemoteState.SUCCEEDED_REMOTE
    assert snapshot.state is not RemoteState.VAULTED
    assert snapshot.raw_status == "SUCCEEDED"
    assert snapshot.consumed_credits == 30
    assert snapshot.expires_ms == 1788221040000


def test_a_zero_epoch_is_unknown_not_nineteen_seventy():
    snapshot = endpoints.parse_task(fixture_json("task_pending.json"))
    assert snapshot.started_ms is None
    assert snapshot.finished_ms is None
    assert snapshot.expires_ms is None
    assert snapshot.created_ms == 1787961600000


def test_queue_depth_is_read_only_while_pending():
    pending = endpoints.parse_task(fixture_json("task_pending.json"))
    running = endpoints.parse_task(fixture_json("task_in_progress.json"))
    assert pending.queue_depth == 3
    assert running.queue_depth is None


def test_unknown_credits_stay_none_and_never_become_zero():
    snapshot = endpoints.parse_task(fixture_json("task_in_progress.json"))
    assert snapshot.consumed_credits is None
    assert snapshot.to_dict()["consumed_credits"] is None


def test_a_refunded_failure_reports_a_real_zero():
    snapshot = endpoints.parse_task(
        fixture_json("task_failed_timeout.json"))
    assert snapshot.consumed_credits == 0
    assert snapshot.state is RemoteState.FAILED_REMOTE
    assert snapshot.error_type == "timeout"
    assert snapshot.error_code == "timeout"
    assert snapshot.error_message


def test_an_unknown_status_raises_rather_than_guessing():
    payload = dict(fixture_json("task_in_progress.json"))
    payload["status"] = "SOMETHING_NEW"
    with pytest.raises(MeshyProtocolError) as excinfo:
        endpoints.parse_task(payload)
    assert "SOMETHING_NEW" in str(excinfo.value)


def test_a_task_without_an_id_raises():
    payload = dict(fixture_json("task_in_progress.json"))
    del payload["id"]
    with pytest.raises(MeshyProtocolError):
        endpoints.parse_task(payload)


def test_every_asset_url_is_wrapped_and_cannot_be_json_dumped():
    snapshot = endpoints.parse_task(fixture_json("task_succeeded.json"))
    glb = snapshot.assets["model_urls"]["glb"]
    assert isinstance(glb, RedactedUrl)
    assert "sig=" not in str(glb)
    assert glb.to_dict()["query_present"] is True
    assert "sig" not in json.dumps(glb.to_dict())
    with pytest.raises(TypeError):
        json.dumps(snapshot.assets)


def test_snapshot_to_dict_never_carries_an_asset_url():
    snapshot = endpoints.parse_task(fixture_json("task_succeeded.json"))
    blob = json.dumps(snapshot.to_dict())
    assert "assets.example.invalid" not in blob
    assert "sig=" not in blob


def test_parse_task_list_reads_a_bare_array_and_a_wrapped_one():
    entries = fixture_json("task_list.json")
    assert len(endpoints.parse_task_list(entries)) == 2
    assert len(endpoints.parse_task_list({"result": entries})) == 2


def test_parse_task_list_refuses_a_half_readable_page():
    entries = list(fixture_json("task_list.json"))
    entries[1] = {"id": "x", "status": "WAT"}
    with pytest.raises(MeshyProtocolError):
        endpoints.parse_task_list(entries)


def test_parse_balance_is_an_integer_or_a_refusal():
    assert endpoints.parse_balance(fixture_json("balance.json")) == 1200
    for bad in ({}, {"balance": "1200"}, {"balance": True}, None):
        with pytest.raises(MeshyProtocolError):
            endpoints.parse_balance(bad)


def test_the_error_body_shape_is_read():
    assert endpoints.parse_error_message(
        fixture_json("error_402.json")).startswith("Insufficient funds")
    assert endpoints.parse_error_message({}) is None
    assert endpoints.parse_error_message("nope") is None
