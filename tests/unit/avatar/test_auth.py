"""Authentication: restored properly, or not claimed at all.

Gary signed in successfully and the next headless run reported
`authentication_required`. His login had persisted perfectly; the check
was wrong in two ways, and both are pinned here.
"""
from pathlib import Path

import cshelpers

from factory.avatar import bridge as bridge_mod
from factory.avatar import publish as publish_mod

REPO = Path(__file__).resolve().parents[3]
AUTH = REPO / "unity" / "bridge" / "Auth.cs"


# --- the two defects -------------------------------------------------

def test_the_restore_performs_the_async_user_fetch():
    """`ApiCredentials.Load()` loads a cookie; it signs nobody in.

    The SDK's own panel follows it with `InitialFetchCurrentUser`, and
    its comment says the code "proceeds without waiting" -- so reading
    `IsLoggedIn` on the next line is false every time.
    """
    code = cshelpers.code_only(AUTH)
    assert "ApiCredentials.Load()" in code
    assert "APIUser.InitialFetchCurrentUser" in code


def test_the_api_layer_is_put_online_first():
    """Measured: without this the request is accepted and never
    answers. The first probe waited the full 120s for nothing."""
    code = cshelpers.code_only(AUTH)
    assert "API.SetOnlineMode(true)" in code
    assert "ConfigManager.RemoteConfig" in code


def test_the_wait_is_event_driven_and_bounded():
    """Terminal states come from callbacks; the clock only bounds."""
    code = cshelpers.code_only(AUTH)
    assert "EditorApplication.update" in code
    for state in ("no_credentials", "loading", "authenticated",
                  "failed", "timed_out"):
        assert state in code, state
    # No sleeping our way to an answer.
    for forbidden in ("Thread.Sleep", "Task.Delay"):
        assert forbidden not in code, forbidden


def test_no_credentials_is_a_state_not_a_failure():
    code = cshelpers.code_only(AUTH)
    assert "AuthNoCredentials" in code
    assert "_authState = AuthNoCredentials" in code


# --- what may be recorded --------------------------------------------

def test_the_probe_never_reads_a_credential():
    """`Load()` returns a bool; the cookie itself is never touched."""
    code = cshelpers.code_only(AUTH)
    for forbidden in ("GetAuthTokenCookie",
                      "GetTwoFactorAuthTokenCookie",
                      "ApiCredentials.Set", "APIUser.Login",
                      "PasswordField"):
        assert forbidden not in code, forbidden


def test_a_display_name_is_only_recorded_once_signed_in():
    code = cshelpers.code_only(AUTH)
    assert "displayName" in code
    # Guarded by the SDK's own verdict, not by our optimism.
    assert "if (loggedIn && user != null)" in code


def test_an_auth_report_is_redacted_like_any_other(tmp_path):
    record = {"authentication": {
        "state": "authenticated",
        "display_name": "Someone",
        "auth_cookie": "should-never-exist",
        "twofactor_token": "nor-this"}}

    safe = publish_mod.redact(record)

    assert safe["authentication"]["auth_cookie"] == "[redacted]"
    assert safe["authentication"]["twofactor_token"] == "[redacted]"
    assert safe["authentication"]["state"] == "authenticated"
    assert safe["authentication"]["display_name"] == "Someone"


# --- the gate instructions must be runnable --------------------------

def test_every_gate_action_includes_private():
    """AUTO4 printed `publish <id> --login`, which the CLI refused.

    A gate that names a command the CLI rejects is worse than silence.
    """
    for state, approvals in (
            ({"state": "authentication_required",
              "can_publish_avatars": False}, (False, False)),
            ({"state": "authenticated",
              "can_publish_avatars": True}, (False, False)),
            ({"state": "authenticated",
              "can_publish_avatars": True}, (True, False)),
    ):
        decision = publish_mod.evaluate(
            {"authentication": state,
             "visibility": {"allowed": True,
                            "release_status": "private"},
             "thumbnail": {"rendered": True}},
            {"rights_confirmed": approvals[0],
             "upload_approved": approvals[1]},
            {"assembled": True, "build_tested": True,
             "licensing_ok": True,
             "source_parity": {"local_chain_current": True,
                               "links_not_current": []},
             "motion_certificate": {"satisfied": True,
                                    "required_failed": [],
                                    "required_unmeasured": []}})
        gate = decision["gate"]
        assert gate is not None
        action = gate["one_action"]
        assert action.startswith("af-avatar.cmd publish "), action
        assert "--private" in action, action


def test_login_implies_private_so_it_cannot_be_refused():
    source = (REPO / "factory" / "avatar" / "cli.py").read_text(
        encoding="utf-8")
    assert "if args.login and not args.private:" in source
    assert "args.private = True" in source


# --- the verbs -------------------------------------------------------

def test_the_auth_verbs_are_registered_and_self_exiting():
    for verb, entry in (
            ("auth-probe", "AvatarFactory.Bridge.AuthProbe"),
            ("auth-login", "AvatarFactory.Bridge.AuthLoginGate")):
        assert bridge_mod.ENTRY_POINTS[verb] == entry
        assert verb in bridge_mod.SELF_EXITING, verb

    # The preflight waits for the restore now, so it is self-exiting.
    assert "publish-preflight" in bridge_mod.SELF_EXITING


def test_the_login_gate_proves_completion_rather_than_assuming_it():
    code = cshelpers.code_only(AUTH)
    assert "AuthLoginGate" in code
    assert "canPublishAvatars" in code
    # It closes Unity itself instead of leaving a person guessing.
    assert "EditorApplication.Exit(ok ? 0 : 1)" in code


def test_the_login_gate_types_nothing():
    """VRChat's panel collects the password and the MFA code."""
    code = cshelpers.code_only(AUTH)
    for forbidden in ("SendEvent", "keyDown", "Event.KeyboardEvent",
                      "SimulateClick"):
        assert forbidden not in code, forbidden


# --- unauthenticated still blocks ------------------------------------

def test_unauthenticated_still_blocks_transmission():
    decision = publish_mod.evaluate(
        {"authentication": {"state": "authentication_required",
                            "can_publish_avatars": False},
         "visibility": {"allowed": True, "release_status": "private"},
         "thumbnail": {"rendered": True}},
        {"rights_confirmed": True, "upload_approved": True},
        {"assembled": True, "build_tested": True,
         "licensing_ok": True,
         "source_parity": {"local_chain_current": True,
                           "links_not_current": []},
         "motion_certificate": {"satisfied": True,
                                "required_failed": [],
                                "required_unmeasured": []}})

    assert decision["may_upload"] is False
    assert decision["gate"]["gate"] == publish_mod.GATE_AUTH


def test_the_upload_waits_for_the_restore_before_asking():
    upload = cshelpers.code_only(
        REPO / "unity" / "bridge" / "Upload.cs")
    assert "BeginAuthRestore()" in upload
    assert "PollUploadAuth" in upload
    assert 'Errors.Add("REFUSED: not authenticated with VRChat")' \
        in upload
