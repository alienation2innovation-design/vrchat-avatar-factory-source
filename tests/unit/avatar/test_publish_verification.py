"""PASS means VRChat says so, and a foreign flow is named.

Both rules exist because this avatar produced the counterexample.

An upload fired `OnSdkUploadSuccess` with progress stuck at 0.53 and
left `has_android: false`. A later one reached 1.00 and genuinely
published. The callback is identical in both. Only the package list on
the server tells them apart.

And "Failed to find the built avatar bundle" was never a factory
defect: the stack ended at `OnMainActionClicked` -> `BuildAndUpload` ->
`ReserveAvatarId`, logging "Avatar ID is empty, while blueprint ID is
not" -- the SDK panel's own Build & Publish button, pressed by a human
while the factory was mid-run.
"""
from pathlib import Path

import cshelpers

REPO = Path(__file__).resolve().parents[3]
BRIDGE = REPO / "unity" / "bridge"


def upload_code() -> str:
    return cshelpers.code_only(BRIDGE / "Upload.cs")


# --- an upload callback is not publication ---------------------------

def test_the_upload_asks_the_server_before_reporting():
    code = upload_code()
    assert "PublishVerification" in code
    assert "BeginPublishCheck" in code
    assert "VRCApi.GetAvatar" in code


def test_an_unconfirmed_publish_is_an_error_not_a_pass():
    """The rule that survives both of this session's mistakes: a
    false negative (recovered errors failing a good run) and a false
    positive (a demoted fatal error passing a bad one)."""
    code = upload_code()
    assert "UNVERIFIED" in code
    assert "platform_present" in code
    # The message is built by concatenation, so assert the fragment
    # that actually exists in one string literal.
    assert "not publication" in code


def test_the_server_check_is_polled_never_waited_on():
    """VRCApi tasks complete FROM the editor loop, so blocking that
    loop deadlocks them -- already learned twice in this repo."""
    code = upload_code()
    assert ".Wait(" not in code
    assert "_publishCheckDeadline" in code


def test_the_expected_platform_reaches_the_editor():
    source = (REPO / "factory" / "avatar" / "bridge.py").read_text(
        encoding="utf-8")
    assert '"-afVrchatPlatform"' in source
    assert "VRCHAT_PLATFORM_NAMES[platform]" in source


# --- nobody else's upload --------------------------------------------

def test_a_busy_builder_is_refused_before_starting():
    """Starting on top of the panel's own flow produces errors that
    belong to the other flow -- which is how a human's failed click
    was read as a factory build failure."""
    code = upload_code()
    assert "SdkUploadState.Idle" in code
    assert "SdkBuildState.Idle" in code
    assert "builder_state_before" in code
    assert "already busy" in code


def test_fatal_errors_are_never_demoted_to_recovered():
    """A missing bundle, an ownership refusal or a permission failure
    means something failed loudly in this editor, possibly another flow
    entirely. The last run reported PASS with `errors: []` while
    'Failed to find the built avatar bundle' sat in recovered_errors."""
    code = upload_code()
    assert "FATAL (not recoverable)" in code
    for token in ('"bundle"', '"ownership"', '"permission"'):
        assert token in code, token


def test_the_operator_is_told_not_to_press_build_and_publish():
    """The factory opens the SDK panel for consent and then asks a
    person to interact with it. The button is right there."""
    source = (REPO / "factory" / "avatar" / "cli.py").read_text(
        encoding="utf-8")
    assert "Do NOT press" in source
    assert "Build & " in source
