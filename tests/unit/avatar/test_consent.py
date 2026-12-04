"""VRChat's ownership agreement: surfaced on purpose, and observed.

The failure this pins is not a crash. It is the factory telling Gary to
click a dialog that was never requested, and then reporting a *guess*
about which dialog it would have been as though that were evidence.

So these tests are mostly about the difference between doing something
and being able to prove it happened.
"""
import json
from pathlib import Path

import cshelpers

from factory.avatar import bridge as bridge_mod

REPO = Path(__file__).resolve().parents[3]
BRIDGE = REPO / "unity" / "bridge"
EVIDENCE = REPO / "builds" / "_avatar" / "lord-zyvrax"


# --- the verb --------------------------------------------------------

def test_consent_probe_is_registered_and_self_exiting():
    assert (bridge_mod.ENTRY_POINTS["consent-probe"]
            == "AvatarFactory.Bridge.ConsentProbe")
    # It waits for a human, so the Editor method returns long before
    # the work is done.
    assert "consent-probe" in bridge_mod.SELF_EXITING


def test_consent_probe_always_runs_visible():
    """Unity AUTO-CANCELS dialogs in batch mode, which answers for the
    person instead of asking them. A consent verb that can run headless
    is a consent verb that can fabricate a decline."""
    assert "consent-probe" in bridge_mod.NEEDS_A_HUMAN
    source = (REPO / "factory" / "avatar" / "bridge.py").read_text(
        encoding="utf-8")
    assert "if verb in NEEDS_A_HUMAN:\n        batch = False" in source


def test_the_probe_transmits_nothing():
    """It has no builder and never calls BuildAndUpload."""
    code = cshelpers.code_only(BRIDGE / "Consent.cs")
    assert "BuildAndUpload" not in code
    assert "TryGetBuilder" in code, (
        "it may ASK whether a builder is registered, as evidence")


# --- what counts as proof --------------------------------------------

def test_visibility_is_observed_from_the_modals_own_state():
    """`Modal` is a public VisualElement with a public `IsOpen`, so an
    in-panel agreement can be watched rather than assumed. A modal that
    exists but is collapsed, hidden or zero-sized must NOT count --
    those are exactly the states where a human sees nothing and the
    await never returns."""
    code = cshelpers.code_only(BRIDGE / "Consent.cs")
    assert "modal.IsOpen" in code
    assert "worldBound" in code
    assert "resolvedStyle.display" in code
    assert "modal.visible" in code


def test_the_native_branch_admits_it_cannot_be_observed():
    """`EditorUtility.DisplayDialog` BLOCKS the main thread, so nothing
    can poll while it is up. Claiming otherwise would be the exact
    error this mission exists to correct."""
    code = cshelpers.code_only(BRIDGE / "Consent.cs")
    assert '"inferred' in code or "inferred:" in code
    assert '"observed"' in code


def test_a_non_displayed_panel_is_refused_not_attempted():
    """The documented hang: a modal attached to a subtree nobody is
    looking at is awaited forever."""
    code = cshelpers.code_only(BRIDGE / "Consent.cs")
    assert "wait forever" in code
    assert "REFUSED" in code


def test_the_panel_is_given_time_to_construct():
    """`EditorWindow.GetWindow` returns before the UI Toolkit tree is
    built, so asking for `section-3` immediately is asking too early --
    and that answer picks between two different interactions."""
    code = cshelpers.code_only(BRIDGE / "Consent.cs")
    assert "_consentSurfaceReady" in code
    assert "section-3" in code


def test_acceptance_is_confirmed_against_the_server():
    """A returned bool says what a widget reported. The consent record
    is written by VRCApi.ContentUploadConsent and read back by the
    public CheckContentUploadConsent."""
    code = cshelpers.code_only(BRIDGE / "Consent.cs")
    assert "CheckContentUploadConsent" in code
    assert "content.copyright.owned" in code
    # The factory reads consent; it must never write it.
    assert "ContentUploadConsent(new VRCAgreement\n" not in code


def test_the_factory_never_agrees_on_garys_behalf():
    """No fabricated acceptance, no auto-click, no factory checkbox
    standing in for VRChat's recorded consent."""
    code = cshelpers.code_only(BRIDGE / "Consent.cs")
    assert "VRCCopyrightAgreement.Agree(" not in code
    assert "SetResult(true)" not in code


def test_a_decline_is_an_answer_not_a_malfunction():
    code = cshelpers.code_only(BRIDGE / "Consent.cs")
    assert "IsOwnershipRefusal" in code
    assert "cancelled" in code


def test_the_lifecycle_is_reported():
    """Each step carries the moment it was reached, so 'the dialog was
    requested' and 'a human could see it' stay separate facts."""
    code = cshelpers.code_only(BRIDGE / "Consent.cs")
    assert '.Set("lifecycle", _consentLifecycle)' in code
    for step in ("editor_opened", "sdk_panel_enabled",
                 "builder_registered", "builder_ui_constructed",
                 "avatar_selected", "consent_ui_requested",
                 "consent_ui_visible", "human_answered",
                 "server_consent_observed"):
        assert step in code, step


# --- the operator instruction ----------------------------------------

def test_click_ok_is_never_promised_in_advance():
    """THE ORIGINAL SYMPTOM. This line was printed before the run,
    unconditionally; the runs it introduced then aborted at the identity
    check before BuildAndUpload, so no dialog was ever requested."""
    source = (REPO / "factory" / "avatar" / "cli.py").read_text(
        encoding="utf-8")
    body = source[source.index("def _publish("):
                  source.index("def _prior_evidence(")]
    assert "Click OK in that dialog" not in body


def test_visibility_is_only_claimed_from_the_reports_own_evidence():
    source = (REPO / "factory" / "avatar" / "cli.py").read_text(
        encoding="utf-8")
    assert 'consent.get("consent_ui_visible")' in source
    assert "CONSENT UI = VISIBLE" in source


# --- the live probe, when one has been run ---------------------------

def test_the_live_probe_agrees_with_itself():
    """If a probe has run on this machine, its claims must be
    internally consistent: visible implies requested, accepted implies
    answered, and a server-confirmed consent implies acceptance."""
    report = EVIDENCE / "consent-probe-android-report.json"
    if not report.is_file():
        import pytest
        pytest.skip("no live consent probe on this machine yet")
    data = json.loads(report.read_text(encoding="utf-8"))

    if data.get("consent_ui_visible"):
        assert data.get("consent_ui_requested"), (
            "a modal cannot be visible if it was never requested")
        assert data.get("consent_ui_evidence"), (
            "visibility must carry the evidence that established it")
    if data.get("accepted"):
        assert data.get("answered")
    if (data.get("server_consent") or {}).get("agreed"):
        assert data.get("accepted") or data.get("answered"), (
            "the server cannot hold consent nobody gave")
    assert data.get("transmits") is False
