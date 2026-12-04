import hashlib
import json

import pytest

from factory.ops import claude_session as CS


ACCOUNT = hashlib.sha256(b"org-secret").hexdigest()


def observation(path, **changes):
    doc = {"schema": "af-billing-observation/1", "organization_sha256": ACCOUNT,
           "usage_credits_enabled": False, "observed_at": 1000, "expires_at": 4600,
           "source_url": "https://claude.ai/new#settings/usage", "verified_by": "fixture observer"}
    doc.update(changes)
    path.write_text(json.dumps(doc))


def test_only_fresh_matching_account_observation_establishes_off(tmp_path):
    path = tmp_path / "billing.json"
    observation(path)
    result = CS.extra_usage_state(path, ACCOUNT, now=1001)
    assert result["state"] == CS.VERIFIED_OFF
    assert result["verification"] == "browser_observation"
    assert result["expires_at"] == 4600
    assert CS.extra_usage_state(path, "another-account", now=1001)["state"] == CS.UNVERIFIED
    assert CS.extra_usage_state(path, None, now=1001)["state"] == CS.UNVERIFIED
    assert CS.extra_usage_state(path, ACCOUNT, now=4600)["state"] == CS.UNVERIFIED


@pytest.mark.parametrize("changes", [
    {"usage_credits_enabled": True}, {"usage_credits_enabled": "false"},
    {"observed_at": 2000}, {"expires_at": 99999999}, {"expires_at": 999},
    {"schema": "invented"}, {"verified_by": ""}, {"source_url": "https://example.com"},
    {"observed_at": None}, {"expires_at": "tomorrow"},
])
def test_unusable_billing_observations_fail_closed(tmp_path, changes):
    path = tmp_path / "billing.json"
    observation(path, **changes)
    assert CS.extra_usage_state(path, ACCOUNT, now=1001)["state"] == CS.UNVERIFIED


def test_missing_and_corrupt_billing_observation_are_unknown(tmp_path):
    path = tmp_path / "billing.json"
    assert CS.extra_usage_state(path, ACCOUNT)["state"] == CS.UNVERIFIED
    path.write_text("not json")
    assert CS.extra_usage_state(path, ACCOUNT)["state"] == CS.UNVERIFIED
