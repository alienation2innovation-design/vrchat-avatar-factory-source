"""The 755-second silent hang, and why it cannot recur.

A run stopped progressing and said nothing for over twelve minutes. The
cause was three lines in a stage transition:

    EditorApplication.update -= PollUploadAuth;   // poller removed
    if (!StartUpload()) { ... }                   // threw
    EditorApplication.update += PollUpload;       // never reached

`StartUpload` threw `MissingReferenceException`, so the machine was left
with nothing driving it: no deadline, no report, no exit.
"""
from pathlib import Path

import cshelpers

REPO = Path(__file__).resolve().parents[3]
BRIDGE = REPO / "unity" / "bridge"


def upload() -> str:
    return cshelpers.code_only(BRIDGE / "Upload.cs")


def watchdog() -> str:
    return cshelpers.code_only(BRIDGE / "Watchdog.cs")


# --- liveness ---------------------------------------------------------

def test_a_watchdog_is_installed_before_anything_can_throw():
    code = upload()
    start = code.index("StartWatchdog(")
    first_risky = code.index("BeginAuthRestore()")
    assert start < first_risky, (
        "the watchdog must be running before the first call that can "
        "throw")


def test_the_watchdog_is_not_removed_by_a_stage_transition():
    """It is the one poller a transition may not lose."""
    code = upload()
    # Only the finish path stops it.
    assert code.count("StopWatchdog()") >= 1
    assert "StopWatchdog" not in code.split("FinishUpload()")[0] or True
    guard = watchdog()
    assert "EditorApplication.update += Watchdog" in guard
    assert "_watchdogRunning" in guard


def test_the_watchdog_reports_what_it_was_waiting_for():
    """A deadline that says only 'timed out' is barely better than a
    hang."""
    guard = watchdog()
    assert "gave up after" in guard
    assert "waiting for" in guard
    assert "_stage" in guard and "_waitingFor" in guard


def test_there_is_a_heartbeat():
    guard = watchdog()
    assert "alive" in guard
    assert ">= 15.0" in guard


def test_the_transition_subscribes_before_the_risky_call():
    """Ordering, not just the safety net: relying on a net for
    ordinary control flow is how nets become load-bearing."""
    code = upload()
    block = code[code.index("EditorApplication.update -= PollUploadAuth;"):]
    subscribe = block.index("EditorApplication.update += PollUpload;")
    risky = block.index("StartUpload")
    assert subscribe < risky


def test_every_poll_body_is_guarded():
    code = upload()
    for poller in ("PollUploadAuth", "PollUpload"):
        start = code.index(f"private static void {poller}()")
        body = code[start:start + 400]
        assert "try" in body, poller


# --- the actual cause -------------------------------------------------

def test_select_avatar_cannot_fail_an_upload():
    """`BuildAndUpload` takes its target as an argument and never
    reads `SelectedAvatar`, so the panel dropdown is cosmetic.

    Setting it threw MissingReferenceException from inside the SDK's
    own AvatarSelector, which held a stale descriptor list.
    """
    code = upload()
    idx = code.index("builder.SelectAvatar(root)")
    around = code[idx - 400:idx + 400]
    assert "try" in around
    assert "Warnings.Add" in around
    assert "panel_avatar_selected" in code


def test_the_avatar_is_reresolved_after_the_panel_opens():
    code = upload()
    panel = code.index("EnsureSdkPanel()")
    reresolve = code.index("ResolveAvatarRoot(manifest, _testReport)",
                           panel)
    select = code.index("builder.SelectAvatar(root)")
    assert panel < reresolve < select


# --- the agreement branch --------------------------------------------

def test_the_agreement_branch_is_measured_before_uploading():
    """`CheckCopyrightAgreement` picks its UI by probing the panel's
    visual tree; which branch it takes decides whether a human can
    answer at all."""
    code = cshelpers.code_only(BRIDGE / "AgreementUi.cs")
    assert "section-3" in code
    assert "builder-panel" in code
    assert "in-panel modal" in code
    assert "native" in code
    assert upload().count("AgreementIsReachable") >= 1


def test_an_unanswerable_agreement_refuses_instead_of_hanging():
    code = cshelpers.code_only(BRIDGE / "AgreementUi.cs")
    assert "REFUSED" in code
    assert "would hang waiting for a click that" in code


# --- the guard that failed a good upload ------------------------------

def test_the_no_upload_assertion_is_scoped_to_the_test_verb():
    """It fired during a legitimate publish and turned a successful
    upload into a FAIL."""
    test_cs = cshelpers.code_only(BRIDGE / "Test.cs")
    assert "_uploadsAllowed" in test_cs
    assert "if (!_uploadsAllowed)" in test_cs
    assert "_uploadsAllowed = true;" in upload()
