"""The campaign file itself: does it validate, and does it refuse?

A campaign is the ONE place a provider, a policy and a spend ceiling
are chosen together. If it can be wrong and still load, every guard
downstream is defending a request nobody reviewed.
"""

from __future__ import annotations

import pytest

from factory.generation import campaign_refs as REFS


def test_the_committed_live1_campaign_validates(live1_campaign):
    assert live1_campaign["campaign_id"] == "beeruz-meshy-7-live1"
    assert live1_campaign["schema_version"] == "af-campaign-0.1.0"
    assert live1_campaign["limits"]["batch_limit"] == 1
    assert live1_campaign["rights"]["commercial_use_cleared"] is False
    assert live1_campaign["rights"]["exact_reproduction"] is False


def test_the_validator_actually_reads_the_schema(repo_root, campaign):
    """A validator that silently validates nothing passes everything."""
    campaign["schema_version"] = "af-campaign-9.9.9"
    errors = REFS.campaign_refusals(campaign, root=repo_root)
    assert any("schema_version" in e for e in errors), errors


def test_every_error_is_reported_at_once(repo_root, campaign):
    """An operator who has to run a command four times to find four
    problems starts disabling checks."""
    del campaign["provider"]
    del campaign["policy_id"]
    campaign["subject"] = "a-torso"
    errors = REFS.campaign_refusals(campaign, root=repo_root)
    assert len(errors) >= 3, errors
    joined = " ".join(errors)
    assert "provider" in joined and "policy_id" in joined
    assert "subject" in joined


def test_duplicate_slot_ids_are_refused(repo_root, campaign):
    campaign["candidates"] = [
        {"slot_id": "live1-a", "seed": 1},
        {"slot_id": "live1-a", "seed": 2},
    ]
    campaign["limits"]["batch_limit"] = 2
    errors = REFS.campaign_refusals(campaign, root=repo_root)
    assert any("already used by candidates[0]" in e for e in errors), errors


def test_a_batch_limit_smaller_than_the_slot_count_is_refused(repo_root,
                                                              campaign):
    campaign["candidates"] = [{"slot_id": "a", "seed": 1},
                              {"slot_id": "b", "seed": 2}]
    campaign["limits"]["batch_limit"] = 1
    errors = REFS.campaign_refusals(campaign, root=repo_root)
    assert any("could never run to completion" in e for e in errors), errors


@pytest.mark.parametrize("count", [0, 5])
def test_zero_and_five_views_are_refused(repo_root, campaign, count):
    campaign["reference"]["ordered_view_ids"] = ["figure_front"] * count \
        if count else []
    campaign["reference"]["expected_view_digests"] = {}
    errors = REFS.campaign_refusals(campaign, root=repo_root)
    assert errors, f"{count} views must be refused"


def test_a_repeated_view_id_is_refused(repo_root, campaign):
    campaign["reference"]["ordered_view_ids"] = [
        "figure_front", "figure_front", "figure_back"]
    campaign["reference"]["expected_view_digests"] = {}
    errors = REFS.campaign_refusals(campaign, root=repo_root)
    assert any("appears more than once" in e for e in errors), errors


def test_a_missing_campaign_names_the_directory_it_searched(repo_root):
    with pytest.raises(REFS.CampaignRefused) as excinfo:
        REFS.load_campaign("no-such-campaign", root=repo_root)
    assert "agents" in str(excinfo.value)


def test_a_campaign_id_and_a_path_both_resolve(repo_root, live1_campaign):
    by_path = REFS.load_campaign(
        "agents/campaigns/beeruz-meshy-7-live1.json", root=repo_root)
    assert by_path["campaign_id"] == live1_campaign["campaign_id"]


def test_the_pack_builder_is_resolved_by_name_and_never_defaulted():
    builder = REFS.resolve_pack_builder(
        "factory.generation.reference:build_pack")
    assert callable(builder)
    with pytest.raises(REFS.CampaignRefused):
        REFS.resolve_pack_builder("factory.generation.reference:no_such_door")
    with pytest.raises(REFS.CampaignRefused):
        REFS.resolve_pack_builder("not_a_module_spec")


def test_the_committed_campaign_keeps_both_rights_gates_separate(
        live1_campaign):
    """A paid plan authorises RUNNING a generator over our own art. It
    says nothing about selling the character."""
    rights = live1_campaign["rights"]
    assert rights["reconstruction_authorized"] is True
    assert rights["commercial_use_cleared"] is False
    assert rights["plan_context_source"] == "user_declaration"


def test_the_excluded_image_is_declared_by_the_campaign(live1_campaign):
    from factory.generation.reference import EXCLUDED_SHA256

    assert EXCLUDED_SHA256 in live1_campaign["rights"][
        "excluded_view_digests"]
