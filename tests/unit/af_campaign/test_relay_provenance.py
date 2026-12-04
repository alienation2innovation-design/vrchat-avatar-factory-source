"""Exercise actual policy -> reference resolver -> vault receipt, without HTTP."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pytest

from factory.generation.campaign_refs import load_campaign, resolve_references
from factory.generation.providers.meshy.provider import MeshyProvider
from factory.generation.provenance import validate_provenance
from factory.generation.remote_contract import RemoteState
from factory.generation import vault
from tools.af import campaign as CLI


ROOT = Path(__file__).resolve().parents[3]
REFERENCE_DIR = Path("assets/reference/relay/20261003")


@pytest.fixture(params=["relay-figure-1", "relay-hand-right-1"])
def prepared(request, tmp_path):
    campaign = load_campaign(request.param)
    refs = resolve_references(campaign, tmp_path / "pack", repo_root=ROOT)
    provider = MeshyProvider()
    policy = CLI.resolve_policy(provider, campaign, {})
    ctx = CLI.RunContext(
        campaign=campaign, root=ROOT, state_root=tmp_path,
        store=CLI.SlotStore(tmp_path / "ledger", request.param), driver=provider,
        policy=policy, references=refs, allow_submit=False, dry_run=True,
        confirm_token=None, granted_by="test", commit="a" * 40, quiet=True)
    slot = CLI.build_slot(campaign, campaign["candidates"][0],
                          provider="meshy", policy=policy, references=refs)
    plan = CLI.build_plan(slot, ctx, {})
    record = {**slot.to_dict(), "policy_id": policy["policy_id"],
              "remote_task_id": "fixture-task", "endpoint_key": plan.endpoint_key,
              "payload_digest": plan.payload_digest(),
              "request_fingerprint": slot.fingerprint(),
              "ordered_view_ids": list(refs.ordered_view_ids),
              "projected_credits": 30, "consumed_credits": 30}
    # The real artifact serializer consumes this measured local checksum.
    data = b"fixture artifact; geometry validation is outside this receipt test"
    (tmp_path / "model.glb").write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    outcome = vault.VaultOutcome(
        state=RemoteState.VAULTED, entry_state=RemoteState.SUCCEEDED_REMOTE,
        layout=vault.VaultLayout(tmp_path / "vault", "meshy", "fixture-task"),
        downloads=(vault.DownloadOutcome(
            name="model.glb", kind="mesh", relative_path="model.glb", ok=True,
            promoted=True, sha256=sha, bytes_written=len(data),
            content_length=len(data), expected_sha256=None, expected_bytes=None,
            source_url={}),),
        checksums={"files": {"model.glb": {"sha256": sha, "bytes": len(data)}}})
    return ctx, record, plan, outcome


def receipt(prepared):
    ctx, record, _, outcome = prepared
    payload = CLI._provenance_factory(ctx, record, vault)(outcome).payload
    assert validate_provenance(payload) == []
    return payload


def test_receipt_records_exact_requested_model_not_provider_catalogue(prepared):
    assert receipt(prepared)["model_ids"] == ["meshy-7.1"]


def test_receipt_parameters_equal_actual_non_image_wire_fields(prepared):
    _, _, plan, _ = prepared
    expected = {k: v for k, v in plan.payload.items() if k != "image_urls"}
    assert receipt(prepared)["policy"]["parameters"] == expected
    assert "data:image" not in json.dumps(receipt(prepared))


def test_receipt_records_original_sources_separately_from_payload_copies(prepared):
    ctx, _, _, _ = prepared
    expected = {}
    for view in ctx.references.views:
        source = REFERENCE_DIR / (view.view_id + ".png")
        expected[source.as_posix()] = hashlib.sha256((ROOT / source).read_bytes()).hexdigest()
        assert view.path.parent != (ROOT / source).parent
    assert receipt(prepared)["reference"]["source_hashes"] == expected


def test_legacy_crop_does_not_invent_original_source_from_payload(prepared):
    ctx, _, plan, _ = prepared
    # Remove original-source declarations, as historical crop packs do.
    fields = ctx.references.views[0].__dataclass_fields__
    if "source_path" in fields:
        views = tuple(replace(v, source_path="", source_sha256="")
                      for v in ctx.references.views)
    else:
        views = ctx.references.views
    ctx.references = replace(ctx.references, views=views, sheet_sha256="b" * 64)
    assert receipt(prepared)["reference"]["source_hashes"] == {"concept_sheet": "b" * 64}
    assert plan.payload_digest() == prepared[1]["payload_digest"]


def test_source_metadata_does_not_change_existing_paid_fingerprint(prepared):
    ctx, record, _, _ = prepared
    expected = {"relay-figure-1": "c0a97b49d7f12bb264ca4785bd5bfec5d352da09198633d18a277bc7cf03b088",
                "relay-hand-right-1": "0ce81babf69766fba7610bb4f67a2eb1c3b8ef5ae0efb1bae1a72fee3d4d0577"}
    assert ctx.references.reference_digest() == expected[ctx.campaign["campaign_id"]]
    assert receipt(prepared)["policy"]["request_fingerprint"] == record["request_fingerprint"]
    fingerprints = {
        "relay-figure-1": "6f4ac374d430c1d58d27940ece091b2872fa82d764e04831c2642a8c64c2eaf1",
        "relay-hand-right-1": "5de402caa9ebbb6a441adf5797d9e323a0883f70fff9cde1a1f62c3b620cbe95"}
    assert record["request_fingerprint"] == fingerprints[ctx.campaign["campaign_id"]]


def test_legacy_direct_policy_record_remains_supported(prepared):
    ctx, _, _, _ = prepared
    ctx.policy = {"model_ids": ["legacy-exact-model"], "parameters": {"quality": "high"}}
    got = receipt(prepared)
    assert got["model_ids"] == ["legacy-exact-model"]
    assert got["policy"]["parameters"] == {"quality": "high"}
