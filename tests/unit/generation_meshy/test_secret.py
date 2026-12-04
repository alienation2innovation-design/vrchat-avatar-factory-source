"""The key: missing, malformed, and never renderable."""

from __future__ import annotations

import json
import traceback

import pytest

from factory.generation.providers.meshy import secret
from factory.generation.remote_contract import Secret

from .conftest import FAKE_KEY


def test_a_missing_key_refuses_before_anything_happens():
    with pytest.raises(secret.MissingApiKey) as excinfo:
        secret.load_api_key({})
    assert any("is not set" in reason for reason in excinfo.value.reasons)


def test_an_empty_key_refuses():
    with pytest.raises(secret.MissingApiKey) as excinfo:
        secret.load_api_key({secret.API_KEY_ENV: "   "})
    assert excinfo.value.reasons


@pytest.mark.parametrize("bad,expected", [
    ("wrongprefix_aaaaaaaaaaaaaaaaaaaa", "key prefix"),
    ("msy_short", "characters"),
    ("msy_" + "a" * 20 + "\n", "whitespace"),
    ("msy_" + "a" * 10 + " " + "b" * 10, "whitespace inside"),
])
def test_a_malformed_key_refuses_with_a_reason(bad, expected):
    reasons = secret.api_key_refusals(bad)
    assert reasons
    assert any(expected in reason for reason in reasons), reasons


def test_every_malformed_key_refusal_carries_all_reasons_at_once():
    reasons = secret.api_key_refusals("nope ")
    # wrong prefix, too short, trailing whitespace, inner whitespace.
    assert len(reasons) >= 3, reasons


@pytest.mark.parametrize("bad", [
    "wrongprefix_supersecretvalue_do_not_leak",
    "msy_tooshort",
    "msy_" + "s" * 30 + "\n",
])
def test_a_refusal_never_quotes_the_value(bad):
    """Echoing the bad value tells every later log reader what it was."""
    blob = " ".join(secret.api_key_refusals(bad))
    assert bad.strip() not in blob
    assert "supersecret" not in blob


def test_api_key_present_answers_rather_than_raising():
    assert secret.api_key_present({secret.API_KEY_ENV: FAKE_KEY}) is True
    assert secret.api_key_present({}) is False
    assert secret.api_key_present({secret.API_KEY_ENV: "bad"}) is False


def test_a_loaded_key_is_a_secret_that_will_not_render():
    key = secret.load_api_key({secret.API_KEY_ENV: FAKE_KEY})
    assert isinstance(key, Secret)
    rendered = [str(key), repr(key), f"{key}", f"{key!r}", format(key),
                json.dumps(key.to_dict())]
    for text in rendered:
        assert FAKE_KEY not in text, text
    assert len(key) == len(FAKE_KEY)


def test_the_authorization_header_is_the_only_thing_that_reveals():
    key = secret.load_api_key({secret.API_KEY_ENV: FAKE_KEY})
    header, redact = secret.authorization_header(key)
    assert header == f"Bearer {FAKE_KEY}"
    assert redact(f"boom: {header}") == f"boom: {secret.MASK}"
    assert redact(f"key was {FAKE_KEY}") == f"key was {secret.MASK}"
    assert redact("nothing secret here") == "nothing secret here"


def test_the_redactor_survives_a_server_echoing_the_header():
    key = secret.load_api_key({secret.API_KEY_ENV: FAKE_KEY})
    header, redact = secret.authorization_header(key)
    hostile = json.dumps({"message": f"bad auth header: {header}"})
    assert FAKE_KEY not in redact(hostile)


def test_a_raw_string_cannot_be_used_as_a_key():
    with pytest.raises(TypeError):
        secret.authorization_header(FAKE_KEY)


def test_a_secret_in_a_traceback_does_not_render_the_key():
    key = secret.load_api_key({secret.API_KEY_ENV: FAKE_KEY})
    try:
        raise RuntimeError(f"failed with {key!r} and {key}")
    except RuntimeError:
        text = traceback.format_exc()
    assert FAKE_KEY not in text
    assert Secret.MASK in text


def test_two_different_keys_have_different_fingerprints():
    a = Secret(FAKE_KEY)
    b = Secret(FAKE_KEY + "x")
    assert a.fingerprint() != b.fingerprint()
    assert FAKE_KEY not in a.fingerprint()
