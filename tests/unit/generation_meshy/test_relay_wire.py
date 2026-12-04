"""Real campaign/provider wire contract; every HTTP request stays on loopback."""
from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import replace

import pytest

from factory.generation.campaign_refs import ResolvedReferences, ResolvedView
from factory.generation.contracts import (
    Budget, GenerationMode, GenerationRequest, ReferencePackRef, Subject,
)
from factory.generation.providers.meshy import policies
from tools.af import campaign as CLI

from .conftest import PNG_1X1, fixture_json
from .mockserver import MockResponse


def context(tmp_path, provider, policy_id, count=1):
    images = tuple(PNG_1X1 + bytes([i]) for i in range(count))
    views = []
    for i, blob in enumerate(images):
        path = tmp_path / f"view-{i}.png"
        path.write_bytes(blob)
        views.append(ResolvedView(
            index=i, view_id=f"view-{i}", family="figure", path=path,
            sha256=hashlib.sha256(blob).hexdigest(), file_bytes=len(blob),
            base64_bytes=len(base64.b64encode(blob)), width=1, height=1,
            channels=4, alpha_cut=False, alpha_cut_reason="fixture",
            alpha_coverage=1.0, crop={"x0": 0, "y0": 0, "x1": 1, "y1": 1},
            is_front=i == 0))
    refs = ResolvedReferences(
        campaign_id="relay-wire", pack_dir=tmp_path, pack_content_digest="1" * 64,
        sheet_sha256="2" * 64, variant="fixture", views=tuple(views),
        registration={}, caps={}, excluded_proof={}, pinned=True)
    chosen = policies.policy(policy_id)
    campaign = {"campaign_id": "relay-wire", "policy_id": policy_id,
                "subject": chosen.subject.value, "mode": "multi_view"}
    resolved = CLI.resolve_policy(provider, campaign, {})
    ctx = CLI.RunContext(
        campaign=campaign, root=tmp_path, state_root=tmp_path,
        store=CLI.SlotStore(tmp_path / "ledger", "relay-wire"), driver=provider,
        policy=resolved, references=refs, allow_submit=False, dry_run=True,
        confirm_token=None, granted_by="test", commit="test", quiet=True)
    slot = CLI.build_slot(campaign, {"slot_id": "one", "seed": 7},
                          provider="meshy", policy=resolved, references=refs)
    return ctx, CLI.build_plan(slot, ctx, {})


@pytest.mark.parametrize("policy_id,count,pose", [
    ("MESHY_71_PRESERVE_FULL_FIGURE", 1, "a-pose"),
    ("MESHY_71_PRESERVE_HAND", 2, ""),
])
def test_campaign_preserves_approved_inputs_and_sends_pinned_71_wire(
        tmp_path, provider, api, policy_id, count, pose):
    ctx, plan = context(tmp_path, provider, policy_id, count)
    assert provider.validate_plan(plan) == []
    api.on("POST", "/openapi/v1/multi-image-to-3d",
           MockResponse(body=fixture_json("create_success.json")))
    provider.submit(plan)
    sent = api.requests[0].json()
    images = sent.pop("image_urls")
    assert [base64.b64decode(uri.split(",", 1)[1]) for uri in images] == list(plan.images)
    assert sent == {
        "ai_model": "meshy-7.1", "geometry_resolution": "standard",
        "should_texture": True, "enable_pbr": True, "texture_resolution": "4k",
        "image_enhancement": False, "remove_lighting": True,
        "should_remesh": False, "pose_mode": pose, "target_formats": ["glb"],
        "alpha_thumbnail": True, "multi_view_thumbnails": True,
        "moderation": True, "auto_size": False,
    }
    assert ctx.policy["body"]["fields_sent"] == sent
    assert ctx.policy["body"]["docs_version"] == "meshy-docs-2026-10-03"
    assert policies.policy(policy_id).projected_credits == 30


@pytest.mark.parametrize("override", [{"image_enhancement": False},
                                       {"ai_model": "latest"},
                                       {"invented_field": True}])
def test_campaign_refuses_overrides_that_previously_changed_record_not_wire(provider, override):
    with pytest.raises(CLI.DriverRefused, match="overrides"):
        CLI.resolve_policy(provider, {"policy_id": policies.LIVE1_POLICY_ID}, override)


@pytest.mark.parametrize("subject,policy_id", [
    (Subject.HAND, "MESHY_71_PRESERVE_HAND"),
    (Subject.ARM, "MESHY_ARM_HIGH_QUALITY"),
])
def test_declared_part_capabilities_allow_the_policies_the_provider_can_send(provider, subject, policy_id):
    request = GenerationRequest(
        request_id="relay-check", reference_pack=ReferencePackRef(
            pack_id="relay", pack_digest="1" * 64, view_ids=("front", "back"),
            view_digests={"front": "2" * 64, "back": "3" * 64}),
        mode=GenerationMode.MULTI_VIEW, subject=subject, seed=7,
        params={"meshy": {"policy_id": policy_id}},
        budget=Budget(max_seconds=600, max_vram_gb=0, max_candidates=1))
    assert provider.validate(request) == []
    assert "meshy-7.1" in provider.describe()["model_ids"]


@pytest.mark.parametrize("fields", [
    {"ai_model": "latest"}, {"ai_model": "unknown"}, {"geometry_resolution": "2k"},
    {"should_remesh": True}, {"invented_field": True}, {"moderation": 1},
])
def test_preserve_policy_cannot_be_mutated_into_an_unpriced_request(fields):
    chosen = policies.policy("MESHY_71_PRESERVE_HAND").with_fields(**fields)
    with pytest.raises(policies.PolicyViolation):
        policies.build_payload(chosen, [PNG_1X1])


@pytest.mark.parametrize("fields", [
    {"ai_model": "latest"}, {"ai_model": "unknown"},
    {"geometry_resolution": "2k"}, {"invented_field": True},
    {"image_url": "data:image/png;base64,ignored-but-undocumented"},
])
def test_preserve_submit_refuses_body_tampering_before_any_socket(tmp_path, provider, api, fields):
    _, plan = context(tmp_path, provider, "MESHY_71_PRESERVE_HAND")
    poisoned = replace(plan, payload={**plan.payload, **fields})
    with pytest.raises(policies.PolicyViolation):
        provider.submit(poisoned)
    assert api.requests == []


def test_preserve_validator_reports_non_mapping_body(tmp_path, provider):
    _, plan = context(tmp_path, provider, "MESHY_71_PRESERVE_HAND")
    assert provider.validate_plan(replace(plan, payload=[]))


def test_legacy_policy_fingerprints_stay_bound_to_existing_paid_slots():
    # These were captured before the 7.1 addition. Changing a legacy digest
    # would make an already-paid campaign appear to be a new intended request.
    expected = {
        "MESHY_MULTI_IMAGE_HIGH_QUALITY_FULL_FIGURE": "8acfd601f095ba67599c636621f96d5a5e86debd0c1150a5812f7a8133ab1da7",
        "MESHY_HEAD_HIGH_QUALITY": "6495460893da84e1551f7c901c756f78a64e7c1597d40123c6877bf241befc48",
        "MESHY_HAND_HIGH_QUALITY": "b227066a189f5153ac229c7082cc33ff82865829d98a442882b5ffeb645298e6",
        "MESHY_ARM_HIGH_QUALITY": "f30220b2944c87f1fc7cf64b755628dfb0459dc6adcde5c1ddc1d2a7959fc9cb",
        "MESHY_SINGLE_IMAGE_HIGH_QUALITY": "26f65731c0e4e8841e9a329f1829f064ea433bf3efd8ebe1ea4dd7073d8c8390",
        "MESHY_REMESH": "8cdce31971ae92a1d94fdaf6f243705e74e6b3c4d7fb17f0661cca057ed74182",
        "MESHY_SMART_TOPOLOGY": "55dd723787ae7de68f8e78de316d29ce94d236189570b297b01bdddffba8b488",
    }
    assert {name: policies.policy(name).digest() for name in expected} == expected


def test_dry_run_cannot_persist_image_data_or_signed_urls(tmp_path, provider):
    ctx, plan = context(tmp_path, provider, policies.LIVE1_POLICY_ID)
    sensitive = "https://assets.example/model.glb?secret=private-token"
    plan = replace(plan, payload={**plan.payload, "nested": [{"url": sensitive}]})
    view = CLI.dry_run_view(plan, ctx, [f"refused input {sensitive}"])
    recorded = json.dumps(view)
    assert "data:image" not in recorded
    assert base64.b64encode(plan.images[0]).decode() not in recorded
    assert "private-token" not in recorded
    assert "https://assets.example" not in recorded
    assert view["payload"]["ai_model"] == "meshy-7"
    assert view["image_count"] == 1
    assert view["payload_digest"] == plan.payload_digest()
    assert plan.payload["image_urls"][0].startswith("data:image/png;base64,")
    assert plan.payload["nested"][0]["url"] == sensitive
