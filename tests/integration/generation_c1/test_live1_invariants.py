"""The LIVE-1 campaign's spending limits, pinned as tests.

Gary asked for these to be PROVEN after integration, not checked once
and reported. A number in a JSON file that nothing asserts is a number
somebody can edit on a tired evening; these are the assertions that
would go red if they did.

Everything here is read from the committed campaign file and the
committed reference pack. Nothing contacts a provider and nothing here
can spend.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import jsonschema
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

CAMPAIGN_PATH = REPO_ROOT / "agents" / "campaigns" / "beeruz-meshy-7-live1.json"
SCHEMA_PATH = REPO_ROOT / "schema" / "af-campaign-0.1.0.schema.json"

#: Measured 2026-08-29 from the committed pack and pinned in the
#: campaign. RGBA variants: the alpha-cut crops, so the concept-sheet
#: backdrop never reaches the generator.
EXPECTED_VIEWS = [
    ("figure_front",
     "98010477f2033eb6937aa670e0ca87381cfff276173bcaf33a3aeb57f59fd0d1"),
    ("figure_profile",
     "841f29b03dfa072b74270bc57f67881ccce6b4e6e54853364530f1e0ccebc483"),
    ("figure_three_quarter",
     "9ae19bbc091ff456a0f9d63c995e86a9a547ec4f89a4589d3780185999a81b6f"),
    ("figure_back",
     "a4b4a76e4bbcf77da3acf9db38f79e8e8d7bc4a856cdf7149485422b0b3f284f"),
]


@pytest.fixture(scope="module")
def campaign() -> dict:
    return json.loads(CAMPAIGN_PATH.read_text(encoding="utf-8"))


def test_the_campaign_validates_against_the_frozen_schema(campaign):
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    errors = sorted(jsonschema.Draft202012Validator(schema)
                    .iter_errors(campaign), key=lambda e: list(e.path))
    assert errors == [], [e.message for e in errors]


def test_live1_is_exactly_one_paid_generation(campaign):
    """batch_limit 1, one slot. Both, because either alone is escapable:
    a second candidate with batch_limit 1 would refuse at the gate, and
    batch_limit 2 with one candidate is one edit from spending twice."""
    assert campaign["limits"]["batch_limit"] == 1
    assert len(campaign["candidates"]) == 1
    assert campaign["limits"]["max_concurrent"] == 1


def test_live1_credit_ceiling_is_thirty(campaign):
    assert campaign["limits"]["credit_ceiling"] == 30
    assert campaign["limits"]["projected_credits_per_task"] == 30


def test_live1_requires_the_confirmation_token(campaign):
    assert campaign["spend"]["require_confirm_token"] == "MESHY-LIVE-1"


def test_live1_is_the_full_figure_and_not_a_head(campaign):
    assert campaign["subject"] == "full_figure"
    assert campaign["mode"] == "multi_view"
    assert campaign["policy_id"] == \
        "MESHY_MULTI_IMAGE_HIGH_QUALITY_FULL_FIGURE"


def test_the_four_views_are_pinned_in_order_with_front_first(campaign):
    ordered = campaign["reference"]["ordered_view_ids"]
    pinned = campaign["reference"]["expected_view_digests"]
    assert ordered == [name for name, _ in EXPECTED_VIEWS]
    assert ordered[0] == "figure_front", "index 0 IS the front view"
    for name, digest in EXPECTED_VIEWS:
        assert pinned[name] == digest, name
    assert campaign["reference"]["require_alpha_cut"] is True


def test_the_excluded_reference_is_named_by_hash(campaign):
    """The graffiti image may never be an input, proven by hash."""
    assert ("9eac8bfff422355f8a9bb8c599680ac5e9b60a18632679d"
            "4142985cf732cdf2c") in campaign["rights"]["excluded_view_digests"]


def test_the_commercial_gate_stays_closed(campaign):
    """A paid subscription authorises RUNNING the generator. It says
    nothing about whether the produced character may be sold."""
    assert campaign["rights"]["commercial_use_cleared"] is False
    assert campaign["rights"]["exact_reproduction"] is False
    assert campaign["rights"]["plan_context_source"] == "user_declaration"


def test_the_vault_root_matches_the_layout_the_vault_builds(campaign):
    """`VaultLayout` appends `generation/` itself. A campaign that also
    supplied it produced builds/_vault/generation/generation/..., which
    integration caught and this pins."""
    assert campaign["vault_root"] == "builds/_vault"


def test_no_downstream_optimisation_is_configured(campaign):
    """LIVE-1 sees the RAW model. No remesh, no smart topology, no
    rigging is reachable from this campaign file.

    The prose fields are stripped before scanning. Lane E measured this
    exact trap: a substring scan cannot audit a document that DOCUMENTS
    what it did not do, and this campaign's own description says "no
    remesh, no smart topology, no rigging". Scanning the narration
    instead of the configuration fails on the promise rather than on
    the setting.
    """
    prose = {"description", "title", "notes", "note"}

    def strip(node):
        if isinstance(node, dict):
            return {k: strip(v) for k, v in node.items() if k not in prose}
        if isinstance(node, list):
            return [strip(v) for v in node]
        return node

    blob = json.dumps(strip(campaign)).lower()
    for forbidden in ("remesh", "smart_topology", "smart-topology",
                      "rigging", "target_polycount", "decimation"):
        assert forbidden not in blob, forbidden
    # And the stripping must not have removed everything worth scanning.
    assert "policy_id" in blob and "batch_limit" in blob
