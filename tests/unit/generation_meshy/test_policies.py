"""The five policies, and the three refusals that cannot be switched off."""

from __future__ import annotations

import base64
import hashlib

import pytest

from factory.generation.contracts import GenerationMode, Subject
from factory.generation.providers.meshy import policies
from factory.generation.providers.meshy.endpoints import Endpoint
from factory.generation.providers.meshy.policies import (
    MAX_IMAGE_BYTES,
    MAX_REQUEST_BYTES,
    PolicyViolation,
    build_payload,
    policy,
)

from .conftest import JPEG_STUB, PNG_1X1, four_views

LIVE1 = policies.LIVE1_POLICY_ID


# ---------------------------------------------------------------------
# The six, and what they declare
# ---------------------------------------------------------------------


def test_exactly_the_ten_named_policies_exist():
    """A closed list, on purpose. Adding one is a deliberate edit.

    MESHY_HAND_HIGH_QUALITY joined on 2026-09-08 for the Zyvrax hand
    rebuild. It is field-for-field the head policy with subject HAND:
    the head is the only PART this factory has generated successfully,
    so the hand copies its request rather than inventing one.

    MESHY_ARM_HIGH_QUALITY joined on 2026-09-15 for the Lord Z arm
    source reset, after candidate 4.11 was worn in VRChat and rejected
    on sight. It continues the same chain -- field-for-field the HAND
    policy with subject ARM -- because by then the hand had joined the
    head as a PART this factory generated successfully, and the arm
    never had an authoritative sculpt at all.
    """
    assert sorted(policies.POLICIES) == [
        "MESHY_71_PRESERVE_FULL_FIGURE",
        "MESHY_71_PRESERVE_HAND",
        "MESHY_ARM_HIGH_QUALITY",
        "MESHY_CUFF_HIGH_QUALITY",
        "MESHY_HAND_HIGH_QUALITY",
        "MESHY_HEAD_HIGH_QUALITY",
        "MESHY_MULTI_IMAGE_HIGH_QUALITY_FULL_FIGURE",
        "MESHY_REMESH",
        "MESHY_SINGLE_IMAGE_HIGH_QUALITY",
        "MESHY_SMART_TOPOLOGY",
    ]


def test_the_arm_policy_is_the_hand_policy_with_another_subject():
    """One side per call, and the sides are never mirrored.

    The request body is identical to the hand's. What changes is what
    the ledger says the sample IS. An arm generated from arm views must
    never be comparable with a hand sample or with an arm that arrived
    on a full figure -- and because the left and right arms are
    separate campaigns, the subject is what stops a later reader
    treating one side as evidence about the other.
    """
    arm = policies.policy("MESHY_ARM_HIGH_QUALITY")
    hand = policies.policy("MESHY_HAND_HIGH_QUALITY")
    assert arm.fields == hand.fields
    assert arm.endpoint is hand.endpoint
    assert arm.mode is hand.mode
    assert arm.subject is not hand.subject
    assert arm.subject.value == "arm"
    assert arm.projected_credits == 30
    # Defining a policy authorises nothing. It is not LIVE-1 and it
    # inherits no spend authorisation from it.
    assert arm.is_live1 is False
    assert arm.digest() != hand.digest()


def test_the_hand_policy_is_the_head_policy_with_another_subject():
    """Identical request body, different LEDGER subject.

    The vendor is sent the same fields either way. What changes is what
    the ledger and the provenance record say the sample IS -- and a
    hand generated from hand views must never be comparable with a head
    sample, or with a hand that arrived on a full figure.
    """
    hand = policies.policy("MESHY_HAND_HIGH_QUALITY")
    head = policies.policy("MESHY_HEAD_HIGH_QUALITY")

    assert dict(hand.fields) == dict(head.fields)
    assert hand.endpoint == head.endpoint
    assert hand.mode == head.mode
    assert (hand.min_images, hand.max_images) == (head.min_images,
                                                  head.max_images)
    assert hand.projected_credits == head.projected_credits == 30

    assert hand.subject is not head.subject
    assert hand.subject.value == "hand"
    # Different subject, therefore a different digest: the two records
    # can never be mistaken for each other.
    assert hand.digest() != head.digest()

    # And it carries no spend authority of its own.
    assert hand.is_live1 is False
    assert policies.LIVE1_POLICY_ID != hand.policy_id


def test_the_live1_policy_sends_exactly_the_frozen_field_set():
    """The brief froze this list. It is asserted, not paraphrased."""
    assert policy(LIVE1).fields == {
        "ai_model": "meshy-7",
        "should_texture": True,
        "enable_pbr": True,
        "texture_resolution": "4k",
        "image_enhancement": True,
        "remove_lighting": True,
        "should_remesh": False,
        "pose_mode": "a-pose",
        "target_formats": ["glb"],
        "alpha_thumbnail": True,
        "multi_view_thumbnails": True,
        "moderation": False,
        "auto_size": False,
    }
    assert policy(LIVE1).is_live1 is True
    assert policy(LIVE1).endpoint is Endpoint.MULTI_IMAGE_TO_3D
    assert policy(LIVE1).subject is Subject.FULL_FIGURE
    assert policy(LIVE1).mode is GenerationMode.MULTI_VIEW


def test_every_omission_carries_a_reason():
    for name, chosen in policies.POLICIES.items():
        for field_name, reason in chosen.omitted.items():
            assert isinstance(reason, str) and len(reason) > 10, \
                (name, field_name)


@pytest.mark.parametrize("field_name", [
    "ultra_mode", "topology", "target_polycount", "decimation_mode",
    "texture_prompt", "texture_image_url", "texture_image_urls",
    "model_type", "input_task_id", "origin_at", "save_pre_remeshed_model",
])
def test_the_live1_policy_omits_each_named_field_on_purpose(field_name):
    chosen = policy(LIVE1)
    assert field_name not in chosen.fields
    assert field_name in chosen.omitted


def test_the_head_policy_is_diagnostic_and_sends_an_empty_pose_mode():
    head = policy("MESHY_HEAD_HIGH_QUALITY")
    assert head.subject is Subject.HEAD
    assert head.fields["pose_mode"] == ""
    assert head.is_live1 is False


def test_the_two_uncalled_policies_are_defined_but_not_callable():
    assert policy("MESHY_REMESH").callable_this_wave is False
    assert policy("MESHY_SMART_TOPOLOGY").callable_this_wave is False
    assert policy(LIVE1).callable_this_wave is True


def test_smart_topology_credits_are_unknown_not_zero():
    assert policy("MESHY_SMART_TOPOLOGY").projected_credits is None
    assert policy(LIVE1).projected_credits == 30


def test_a_policy_digest_changes_when_a_field_changes():
    before = policy(LIVE1).digest()
    after = policy(LIVE1).with_fields(texture_resolution="2k").digest()
    assert before != after
    assert len(before) == 64


def test_slot_policy_ids_bridge_to_the_frozen_lowercase_id_pattern():
    from factory.generation.remote_contract import _ID_RE

    for policy_id, slug in policies.POLICY_SLOT_IDS.items():
        assert _ID_RE.match(slug), (policy_id, slug)
        assert policies.slot_policy_id(policy(policy_id)) == slug


# ---------------------------------------------------------------------
# Refusal 1 — should_remesh is structural
# ---------------------------------------------------------------------


def test_a_generation_payload_that_omits_should_remesh_cannot_be_built():
    broken = policy(LIVE1).with_fields()
    broken = policies.RequestPolicy(
        policy_id=broken.policy_id, version=broken.version,
        endpoint=broken.endpoint, mode=broken.mode, subject=broken.subject,
        fields={k: v for k, v in broken.fields.items()
                if k != "should_remesh"},
        omitted=broken.omitted, min_images=broken.min_images,
        max_images=broken.max_images, callable_this_wave=True,
        projected_credits=broken.projected_credits)
    with pytest.raises(PolicyViolation) as excinfo:
        build_payload(broken, four_views())
    assert any("should_remesh" in reason for reason in excinfo.value.reasons)


def test_should_remesh_true_is_refused_on_every_endpoint():
    for policy_id in (LIVE1, "MESHY_SINGLE_IMAGE_HIGH_QUALITY"):
        chosen = policy(policy_id).with_fields(should_remesh=True)
        with pytest.raises(PolicyViolation):
            build_payload(chosen, four_views()[:chosen.max_images])


def test_payload_refusals_catches_a_missing_should_remesh_independently():
    """The last line of defence is not the code that built the payload."""
    body = {"ai_model": "meshy-7",
            "image_urls": [policies.build_data_uri(PNG_1X1)]}
    reasons = policies.payload_refusals(Endpoint.MULTI_IMAGE_TO_3D, body)
    assert any("should_remesh" in reason for reason in reasons)


# ---------------------------------------------------------------------
# Refusal 2 — ultra_mode is single-image only
# ---------------------------------------------------------------------


def test_ultra_mode_cannot_be_attached_to_a_multi_image_policy():
    hostile = policy(LIVE1).with_fields(ultra_mode=True)
    with pytest.raises(PolicyViolation) as excinfo:
        build_payload(hostile, four_views())
    assert any("ultra_mode" in reason for reason in excinfo.value.reasons)


def test_ultra_mode_cannot_be_smuggled_in_per_request():
    with pytest.raises(PolicyViolation) as excinfo:
        build_payload(policy(LIVE1), four_views(),
                      extra={"ultra_mode": True})
    assert any("ultra_mode" in reason for reason in excinfo.value.reasons)


def test_payload_refusals_catches_ultra_mode_on_multi_image():
    body = dict(policy(LIVE1).fields)
    body["ultra_mode"] = True
    body["image_urls"] = [policies.build_data_uri(PNG_1X1)]
    reasons = policies.payload_refusals(Endpoint.MULTI_IMAGE_TO_3D, body)
    assert any("ultra_mode" in reason for reason in reasons)


def test_ultra_mode_is_legal_and_documented_on_the_single_image_policy():
    built = build_payload(
        policy("MESHY_SINGLE_IMAGE_HIGH_QUALITY").with_fields(
            ultra_mode=True),
        [PNG_1X1])
    assert built.payload["ultra_mode"] is True
    assert built.fields_sent["ultra_mode"] is True


def test_the_ultra_mode_probe_is_blocked_by_policy_not_merely_unknown():
    probe = policies.probe("ultra_mode_on_multi_image")
    assert probe.status == "BLOCKED_BY_POLICY"
    with pytest.raises(PolicyViolation):
        probe.observe(True, source="a live call")


# ---------------------------------------------------------------------
# Refusal 3 — no alias on the wire
# ---------------------------------------------------------------------


def test_an_alias_is_resolved_and_both_values_are_recorded():
    built = build_payload(policy(LIVE1).with_fields(ai_model="latest"),
                          four_views())
    assert built.payload["ai_model"] == "meshy-7"
    assert built.ai_model_requested == "latest"
    assert built.ai_model_sent == "meshy-7"
    assert built.ai_model_was_alias is True
    assert built.record()["ai_model_was_alias"] is True


def test_the_exact_model_is_recorded_as_not_an_alias():
    built = build_payload(policy(LIVE1), four_views())
    assert built.ai_model_was_alias is False
    assert built.payload["ai_model"] == "meshy-7"


def test_payload_refusals_catches_an_alias_that_reached_the_body():
    body = dict(policy(LIVE1).fields)
    body["ai_model"] = "latest"
    body["image_urls"] = [policies.build_data_uri(PNG_1X1)]
    reasons = policies.payload_refusals(Endpoint.MULTI_IMAGE_TO_3D, body)
    assert any("alias" in reason for reason in reasons)


# ---------------------------------------------------------------------
# Images: count, order, format, size
# ---------------------------------------------------------------------


def test_zero_images_are_refused():
    with pytest.raises(PolicyViolation) as excinfo:
        build_payload(policy(LIVE1), [])
    assert any("image(s)" in reason for reason in excinfo.value.reasons)


def test_five_images_are_refused():
    with pytest.raises(PolicyViolation) as excinfo:
        build_payload(policy(LIVE1), four_views() + (PNG_1X1,))
    assert any("1-4 image(s); 5 were supplied" in reason
               for reason in excinfo.value.reasons)


def test_the_single_image_policy_refuses_two_images():
    with pytest.raises(PolicyViolation):
        build_payload(policy("MESHY_SINGLE_IMAGE_HIGH_QUALITY"),
                      four_views()[:2])


def test_send_order_is_preserved_and_index_zero_is_the_front():
    views = four_views()
    built = build_payload(policy(LIVE1), views)
    expected = [hashlib.sha256(v).hexdigest() for v in views]
    assert list(built.image_digests) == expected
    assert built.front_view_digest == expected[0]
    assert policies.FRONT_VIEW_INDEX == 0
    # And the wire order matches the digest order, decoded back.
    sent = [base64.b64decode(uri.split(",", 1)[1])
            for uri in built.payload["image_urls"]]
    assert sent == list(views)


def test_reordering_the_views_changes_the_recorded_order():
    views = four_views()
    forward = build_payload(policy(LIVE1), views).image_digests
    reversed_ = build_payload(policy(LIVE1), tuple(reversed(views))
                              ).image_digests
    assert forward != reversed_
    assert set(forward) == set(reversed_)


def test_images_travel_as_data_uris_only():
    built = build_payload(policy(LIVE1), four_views())
    for uri in built.payload["image_urls"]:
        assert uri.startswith("data:image/png;base64,")
    assert "http" not in "".join(built.payload["image_urls"])


def test_a_public_url_in_the_body_is_refused():
    body = dict(policy(LIVE1).fields)
    body["image_urls"] = ["https://example.invalid/beeruz-front.png"]
    reasons = policies.payload_refusals(Endpoint.MULTI_IMAGE_TO_3D, body)
    assert any("NEVER published to a public URL" in reason
               for reason in reasons)


def test_jpeg_is_accepted_and_anything_else_is_not():
    assert policies.sniff_mime(PNG_1X1) == "image/png"
    assert policies.sniff_mime(JPEG_STUB) == "image/jpeg"
    assert policies.sniff_mime(b"RIFF....WEBPVP8 ") is None
    with pytest.raises(PolicyViolation):
        build_payload(policy(LIVE1), [b"RIFF....WEBPVP8 "])


def test_the_per_image_size_cap_is_ours_and_says_so():
    huge = PNG_1X1 + b"\x00" * (MAX_IMAGE_BYTES + 16)
    with pytest.raises(PolicyViolation) as excinfo:
        build_payload(policy(LIVE1), [huge])
    blob = " ".join(excinfo.value.reasons)
    assert "per-image limit" in blob
    assert "vendor documents NO size limit" in blob


def test_the_per_request_size_cap_is_ours_and_says_so():
    """Four images each under the per-image cap, over the request cap."""
    each = PNG_1X1 + b"\x00" * (5 * 1024 * 1024)
    with pytest.raises(PolicyViolation) as excinfo:
        build_payload(policy(LIVE1), [each] * 4)
    blob = " ".join(excinfo.value.reasons)
    assert "per-request limit" in blob
    assert str(MAX_REQUEST_BYTES) in blob


def test_the_live1_payload_size_is_comfortably_inside_our_caps():
    """The real payload is ~2 MB, so this is a check that happens to pass."""
    built = build_payload(policy(LIVE1), four_views())
    assert built.payload_bytes < MAX_REQUEST_BYTES
    assert max(built.image_data_uri_bytes) < MAX_IMAGE_BYTES


# ---------------------------------------------------------------------
# Defined-but-uncalled, and per-request fields
# ---------------------------------------------------------------------


def test_an_uncalled_policy_refuses_to_build_without_the_explicit_flag():
    with pytest.raises(PolicyViolation) as excinfo:
        build_payload(policy("MESHY_REMESH"), extra={"input_task_id": "x"})
    assert any("NOT CALLABLE" in reason for reason in excinfo.value.reasons)


def test_an_uncalled_policys_shape_can_still_be_proved():
    built = build_payload(policy("MESHY_REMESH"),
                          extra={"input_task_id": "abc"},
                          allow_defined_but_uncalled=True)
    assert built.payload == {"target_formats": ["glb"],
                             "input_task_id": "abc"}
    assert built.image_digests == ()


def test_an_undeclared_per_request_field_is_refused():
    with pytest.raises(PolicyViolation) as excinfo:
        build_payload(policy(LIVE1), four_views(),
                      extra={"texture_prompt": "make it shiny"})
    assert any("per_request_fields" in reason
               for reason in excinfo.value.reasons)


def test_the_smart_topology_policy_is_image_to_3d_not_remesh():
    chosen = policy("MESHY_SMART_TOPOLOGY")
    assert chosen.endpoint is Endpoint.IMAGE_TO_3D
    assert chosen.fields["model_type"] == "smart-topology"
    assert chosen.fields["should_remesh"] is False


def test_every_reason_is_reported_at_once_not_first_error_wins():
    hostile = policy(LIVE1).with_fields(ultra_mode=True, should_remesh=True)
    with pytest.raises(PolicyViolation) as excinfo:
        build_payload(hostile, [b"not an image"] * 9)
    reasons = excinfo.value.reasons
    assert any("ultra_mode" in r for r in reasons)
    assert any("should_remesh" in r for r in reasons)
    assert any("image(s)" in r for r in reasons)
    assert len(reasons) >= 4


# ---------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------


def test_a_built_payloads_record_never_carries_an_image():
    import json

    built = build_payload(policy(LIVE1), four_views())
    blob = json.dumps(built.record())
    assert "data:image" not in blob
    assert "image_urls" not in blob
    for uri in built.payload["image_urls"]:
        assert uri not in blob
    assert built.record()["image_count"] == 4


def test_the_policy_record_publishes_every_field_sent_and_omitted():
    record = policies.policy_records()
    live1 = record["policies"][LIVE1]
    assert live1["fields_sent"]["should_remesh"] is False
    assert "ultra_mode" in live1["fields_omitted_on_purpose"]
    assert live1["policy_digest"] == policy(LIVE1).digest()
    assert record["live1_policy_id"] == LIVE1


def test_no_probe_is_observed_by_this_lane():
    record = policies.probe_records()
    assert record["counts"]["OBSERVED"] == 0
    assert record["observed_by_this_lane"] == 0
    assert record["counts"]["UNKNOWN"] >= 5
    assert record["counts"]["BLOCKED_BY_POLICY"] == 1
    for entry in record["probes"]:
        assert entry["observed"] is None
