"""The EXACT production chain, end to end, against a local server.

WHY THIS FILE EXISTS
--------------------
The first real paid attempt failed, and every test in the repository was
green at the time. It failed because the campaign invented an endpoint
key (``meshy:multi_view``) and a payload shape that the real provider
does not know -- and the local stand-in driver every test used ignores
both fields, so nothing ever validated the request that would actually
be sent.

A unit test against a different path is worth exactly what that one was.

So this drives the real chain:

    campaign.build_plan
        -> MeshyProvider.build_request   (endpoint + body, by their owner)
        -> MeshyProvider.validate_plan   (the pre-network checks)
        -> MeshyProvider.submit
        -> Transport                     (real, over a socket)
        -> a local server speaking the DOCUMENTED create response
        -> parse_create
        -> CampaignLedger                (task id persisted, fsynced)

and asserts the thing whose absence cost a slot: **a successful create
persists the task id before anything else may proceed.**

Loopback only. ``netguard`` exempts 127.0.0.1 from all three refusals
and the root conftest leaves it alone, specifically so a lane can point
its PRODUCTION fetcher at a real ``http.server`` instead of a stub that
proves less. No credit can be spent here: the server is ours.
"""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from factory.generation.ledger import CampaignLedger          # noqa: E402
from factory.generation.providers.meshy.endpoints import (    # noqa: E402
    Endpoint,
    create_url,
)
from factory.generation.providers.meshy.provider import (     # noqa: E402
    MeshyProvider,
)
from factory.generation.providers.meshy.transport import (    # noqa: E402
    TransportConfig,
)
from factory.generation.remote_contract import (              # noqa: E402
    CandidateSlot,
    RemoteState,
    SpendAuthorization,
    SpendRefused,
    SubmissionPlan,
)

FIXTURES = REPO_ROOT / "tests" / "fixtures" / "meshy"
#: The documented create response, byte for byte from the fixture the
#: transport lane wrote from the API docs.
CREATE_RESPONSE = json.loads(
    (FIXTURES / "create_success.json").read_text(encoding="utf-8"))
EXPECTED_TASK_ID = CREATE_RESPONSE["result"]

FAKE_KEY = "msy_notarealkey_notarealkey_notarealkey_0000"
POLICY_ID = "MESHY_MULTI_IMAGE_HIGH_QUALITY_FULL_FIGURE"
CAMPAIGN_ID = "prodpath-campaign"
SLOT_ID = "prodpath-a"
TOKEN = "PRODPATH-TOKEN"

#: Four tiny but REAL PNGs, so the data-URI encoder and the mime sniffer
#: run for real rather than being handed bytes they would reject.
_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4"
    "890000000a49444154789c6360000002000100ffff03000006000557bfabd400"
    "00000049454e44ae426082")
IMAGES = (_PNG + b"\x00", _PNG + b"\x01", _PNG + b"\x02", _PNG + b"\x03")


class _Recorder(BaseHTTPRequestHandler):
    """Answers a create with the documented body and records the request."""

    seen: list = []

    def do_POST(self):                                # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length)
        type(self).seen.append({
            "path": self.path,
            "bytes": length,
            "authorization": self.headers.get("Authorization"),
            "content_type": self.headers.get("Content-Type"),
            "payload": json.loads(body.decode("utf-8")),
        })
        blob = json.dumps(CREATE_RESPONSE).encode("utf-8")
        self.send_response(202)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(blob)))
        self.end_headers()
        self.wfile.write(blob)

    def log_message(self, *args):                     # pragma: no cover
        pass


@pytest.fixture
def server():
    _Recorder.seen = []
    httpd = HTTPServer(("127.0.0.1", 0), _Recorder)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd, f"http://127.0.0.1:{httpd.server_address[1]}/openapi/v1"
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.fixture
def provider(server):
    _, base_url = server
    return MeshyProvider(env={"MESHY_API_KEY": FAKE_KEY},
                         config=TransportConfig(base_url=base_url))


def make_slot(**over) -> CandidateSlot:
    kwargs = dict(
        campaign_id=CAMPAIGN_ID, slot_id=SLOT_ID, provider="meshy",
        policy_id=POLICY_ID.lower(), policy_version="1.0.0",
        policy_digest="a" * 64, reference_pack_digest="b" * 64,
        ordered_view_digests=("c" * 64, "d" * 64, "e" * 64, "f" * 64),
        subject="full_figure", mode="multi_view", seed=20260830)
    kwargs.update(over)
    return CandidateSlot(**kwargs)


def build_plan(provider) -> SubmissionPlan:
    """Exactly what the campaign now does: ask the provider."""
    built = provider.build_request(POLICY_ID, IMAGES)
    return SubmissionPlan(slot=make_slot(),
                          endpoint_key=str(built["endpoint_key"]),
                          payload=built["payload"], images=IMAGES,
                          idempotency_key=make_slot().fingerprint())


# ---------------------------------------------------------------------
# The regression itself
# ---------------------------------------------------------------------


def test_the_endpoint_key_the_campaign_used_is_still_rejected(provider):
    """The LIVE-1 value, pinned so it can never quietly come back."""
    bad = SubmissionPlan(slot=make_slot(), endpoint_key="meshy:multi_view",
                         payload={}, images=IMAGES)
    problems = provider.validate_plan(bad)
    assert problems, "the bad endpoint key must still be refused"
    assert "names no endpoint" in problems[0]
    assert "multi-image-to-3d" in problems[0], "say what the valid ones are"


def test_the_provider_builds_the_endpoint_the_campaign_used_to_invent(
        provider):
    built = provider.build_request(POLICY_ID, IMAGES)
    assert built["endpoint_key"] == Endpoint.MULTI_IMAGE_TO_3D.value
    assert built["endpoint_key"] == "multi-image-to-3d"


def test_a_well_formed_plan_validates_without_touching_the_network(
        provider, server):
    _, _base = server
    assert provider.validate_plan(build_plan(provider)) == []
    assert _Recorder.seen == [], "validate_plan must not send anything"


def test_a_malformed_plan_never_reaches_the_socket(provider):
    bad = SubmissionPlan(slot=make_slot(), endpoint_key="meshy:multi_view",
                         payload={}, images=IMAGES)
    with pytest.raises(Exception):
        provider.submit(bad)
    assert _Recorder.seen == [], (
        "the LIVE-1 failure never left the machine, and must still not")


# ---------------------------------------------------------------------
# The whole chain, to a persisted task id
# ---------------------------------------------------------------------


def _authorized_ledger(root: Path) -> tuple[CampaignLedger, CandidateSlot]:
    ledger = CampaignLedger(CAMPAIGN_ID, root=root)
    slot = make_slot()
    grant = SpendAuthorization(
        campaign_id=CAMPAIGN_ID, granted_by="prodpath", max_tasks=1,
        granted_utc="2026-08-30T00:00:00Z", confirm_token_supplied=TOKEN)
    with ledger.lock(timeout=30.0, owner="setup"):
        ledger.prepare(slot, ordered_view_ids=[
            "figure_front", "figure_profile",
            "figure_three_quarter", "figure_back"])
        ledger.grant_spend(grant, expected_confirm_token=TOKEN, batch_limit=1)
        ledger.authorize(SLOT_ID, authorization=grant,
                         expected_confirm_token=TOKEN, batch_limit=1)
    return ledger, slot


def test_a_successful_create_persists_the_task_id(provider, tmp_path):
    """THE assertion whose absence cost a slot."""
    ledger, slot = _authorized_ledger(tmp_path / "ledger")
    plan = build_plan(provider)

    with ledger.lock(timeout=30.0, owner="run"):
        record = ledger.submit(
            slot=slot, plan=plan, driver=provider,
            expected_confirm_token=TOKEN, api_key_present=True,
            batch_limit=1, projected_credits_per_task=30,
            campaign_credit_ceiling=30)

    assert record.state is RemoteState.SUBMITTED
    assert record.remote_task_id == EXPECTED_TASK_ID
    assert record.submit_attempts == 1

    # ...and it is on DISK, not merely in the returned object.
    reread = CampaignLedger(CAMPAIGN_ID, root=tmp_path / "ledger").read(SLOT_ID)
    assert reread.remote_task_id == EXPECTED_TASK_ID
    assert reread.state is RemoteState.SUBMITTED

    assert len(_Recorder.seen) == 1, "exactly one POST"


def test_the_request_that_goes_on_the_wire_is_the_documented_one(provider,
                                                                 tmp_path):
    ledger, slot = _authorized_ledger(tmp_path / "ledger")
    with ledger.lock(timeout=30.0, owner="run"):
        ledger.submit(slot=slot, plan=build_plan(provider), driver=provider,
                      expected_confirm_token=TOKEN, api_key_present=True,
                      batch_limit=1, projected_credits_per_task=30,
                      campaign_credit_ceiling=30)

    sent = _Recorder.seen[0]
    assert sent["path"].endswith("/multi-image-to-3d")
    body = sent["payload"]
    assert body["ai_model"] == "meshy-7"
    assert body["should_remesh"] is False, "explicit, always"
    assert "ultra_mode" not in body
    assert "model_type" not in body
    assert body["texture_resolution"] == "4k"
    assert body["enable_pbr"] is True
    assert body["should_texture"] is True
    assert body["pose_mode"] == "a-pose"
    assert body["target_formats"] == ["glb"]
    assert len(body["image_urls"]) == 4
    assert body["image_urls"][0].startswith("data:image/png;base64,")


def test_the_authorization_header_is_sent_and_is_not_the_bare_key(provider,
                                                                  tmp_path):
    ledger, slot = _authorized_ledger(tmp_path / "ledger")
    with ledger.lock(timeout=30.0, owner="run"):
        ledger.submit(slot=slot, plan=build_plan(provider), driver=provider,
                      expected_confirm_token=TOKEN, api_key_present=True,
                      batch_limit=1, projected_credits_per_task=30,
                      campaign_credit_ceiling=30)
    header = _Recorder.seen[0]["authorization"]
    assert header == f"Bearer {FAKE_KEY}", "the vendor needs the real header"
    # and the ledger record must not carry it
    raw = (tmp_path / "ledger" / CAMPAIGN_ID / f"{SLOT_ID}.json").read_bytes()
    assert FAKE_KEY.encode() not in raw
    assert b"Bearer" not in raw


def test_a_malformed_plan_refuses_WITHOUT_burning_the_slot(provider,
                                                           tmp_path):
    """The defence that would have prevented the LIVE-1 loss entirely.

    Same bad endpoint key, driven through the real ledger: it must come
    back as a spend refusal with the slot still AUTHORIZED and
    submit_attempts still 0 -- not as a permanently fail-closed
    SUBMISSION_OUTCOME_UNKNOWN.
    """
    ledger, slot = _authorized_ledger(tmp_path / "ledger")
    bad = SubmissionPlan(slot=slot, endpoint_key="meshy:multi_view",
                         payload={}, images=IMAGES,
                         idempotency_key=slot.fingerprint())

    with ledger.lock(timeout=30.0, owner="run"):
        with pytest.raises(SpendRefused) as excinfo:
            ledger.submit(slot=slot, plan=bad, driver=provider,
                          expected_confirm_token=TOKEN, api_key_present=True,
                          batch_limit=1, projected_credits_per_task=30,
                          campaign_credit_ceiling=30)

    assert any("will not send this request" in r for r in excinfo.value.reasons)
    after = CampaignLedger(CAMPAIGN_ID, root=tmp_path / "ledger").read(SLOT_ID)
    assert after.state is RemoteState.AUTHORIZED, (
        "a request that never left the machine must not burn the slot")
    assert after.submit_attempts == 0
    assert after.remote_task_id is None
    assert _Recorder.seen == []
