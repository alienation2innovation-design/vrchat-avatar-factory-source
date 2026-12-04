"""Publishing: every way it must refuse.

The point of this file is that NO UPLOAD happens by accident. Each test
removes exactly one condition and proves the run stops.
"""
import json
from pathlib import Path

import pytest

from factory.avatar import bridge as bridge_mod
from factory.avatar import publish as publish_mod
import cshelpers

REPO = Path(__file__).resolve().parents[3]


def preflight(**over):
    base = {
        "authentication": {"state": "authenticated",
                           "logged_in": True,
                           "can_publish_avatars": True},
        "visibility": {"allowed": True, "release_status": "private"},
        "thumbnail": {"rendered": True, "sha256": "a" * 64,
                      "path": "t.png"},
        "identity": {"operation": "create", "blueprint_id": None},
        "performance": {"performance_rank": "Medium"},
    }
    base.update(over)
    return base


def evidence(**over):
    #  is links 1-4 for this platform, measured by the
    # CLI before it calls evaluate(). These tests are about the human
    # gates, so the chain is stated as current; the parity gate has
    # its own tests below.
    base = {"assembled": True, "build_tested": True,
            "licensing_ok": True,
            "source_parity": {"local_chain_current": True,
                              "links_not_current": []},
            "motion_certificate": {"satisfied": True,
                                   "certificate_id": "cert-x",
                                   "required_failed": [],
                                   "required_unmeasured": []}}
    base.update(over)
    return base


def approvals(rights=True, upload=True):
    return {"rights_confirmed": rights, "upload_approved": upload}


# --- the refusals ----------------------------------------------------

def test_unauthenticated_means_no_upload():
    decision = publish_mod.evaluate(
        preflight(authentication={"state": "authentication_required",
                                  "can_publish_avatars": False}),
        approvals(), evidence())

    assert decision["may_upload"] is False
    assert decision["gate"]["gate"] == publish_mod.GATE_AUTH
    assert "authenticated" in decision["missing"]


def test_an_account_that_cannot_publish_is_not_authenticated_enough():
    """Measured: the SDK throws BuildBlockedException for this."""
    decision = publish_mod.evaluate(
        preflight(authentication={"state": "authenticated",
                                  "logged_in": True,
                                  "can_publish_avatars": False}),
        approvals(), evidence())
    assert decision["may_upload"] is False


def test_rights_not_confirmed_means_no_upload():
    decision = publish_mod.evaluate(
        preflight(), approvals(rights=False), evidence())

    assert decision["may_upload"] is False
    assert decision["gate"]["gate"] == publish_mod.GATE_RIGHTS


def test_final_approval_absent_means_no_upload():
    decision = publish_mod.evaluate(
        preflight(), approvals(upload=False), evidence())

    assert decision["may_upload"] is False
    assert decision["gate"]["gate"] == publish_mod.GATE_APPROVAL


def test_public_visibility_is_rejected():
    """AUTO4 is private only. Public is a later milestone."""
    decision = publish_mod.evaluate(
        preflight(visibility={"allowed": False,
                              "release_status": "public"}),
        approvals(), evidence())

    assert decision["may_upload"] is False
    assert "visibility_private" in decision["missing"]


def test_a_missing_thumbnail_means_no_upload():
    decision = publish_mod.evaluate(
        preflight(thumbnail={"rendered": False}), approvals(),
        evidence())

    assert decision["may_upload"] is False
    assert "thumbnail" in decision["missing"]


def test_an_unassembled_or_untested_avatar_means_no_upload():
    for missing in ("assembled", "build_tested"):
        decision = publish_mod.evaluate(
            preflight(), approvals(), evidence(**{missing: False}))
        assert decision["may_upload"] is False, missing
        assert missing in decision["missing"]


def test_licensing_refusal_means_no_upload():
    decision = publish_mod.evaluate(
        preflight(), approvals(), evidence(licensing_ok=False))
    assert decision["may_upload"] is False
    assert "licensing_ok" in decision["missing"]


def test_everything_present_permits_exactly_one_upload():
    decision = publish_mod.evaluate(preflight(), approvals(),
                                    evidence())
    assert decision["may_upload"] is True
    assert decision["gate"] is None
    assert decision["missing"] == []


# --- approvals are per run, never configuration ----------------------

def test_approval_tokens_are_arguments_not_settings(tmp_path):
    argv = bridge_mod.argv(
        "u.exe", tmp_path, "AvatarFactory.Bridge.PublishUpload",
        report_path=tmp_path / "r.json", log_path=tmp_path / "u.log",
        approvals={"rights_confirmed": True, "upload_approved": True})

    assert "-afRightsApproved" in argv
    assert "-afUploadApproved" in argv


def test_no_approval_means_no_token(tmp_path):
    argv = bridge_mod.argv(
        "u.exe", tmp_path, "E",
        report_path=tmp_path / "r.json", log_path=tmp_path / "u.log",
        approvals={"rights_confirmed": False,
                   "upload_approved": False})

    assert "-afRightsApproved" not in argv
    assert "-afUploadApproved" not in argv


def test_the_manifest_has_no_permanent_approval_switch():
    """A setting that can be left on is not a gate."""
    schema = json.loads(
        (REPO / "schema"
         / "avatar-build-manifest-0.1.0.schema.json").read_text(
            encoding="utf-8"))
    text = json.dumps(schema).lower()
    for forbidden in ("approve", "auto_upload", "always_upload",
                      "consent"):
        assert forbidden not in text, forbidden


# --- secrets never reach a report ------------------------------------

def test_credential_shaped_fields_are_redacted():
    record = {
        "authentication": {"state": "authenticated",
                           "display_name": "Someone",
                           "password": "hunter2",
                           "auth_cookie": "abc",
                           "session_token": "xyz"},
        "nested": [{"mfa_code": "123456", "safe": "kept"}],
    }
    safe = publish_mod.redact(record)

    assert safe["authentication"]["password"] == "[redacted]"
    assert safe["authentication"]["auth_cookie"] == "[redacted]"
    assert safe["authentication"]["session_token"] == "[redacted]"
    assert safe["nested"][0]["mfa_code"] == "[redacted]"
    # State and display name are not secrets and stay readable.
    assert safe["authentication"]["state"] == "authenticated"
    assert safe["nested"][0]["safe"] == "kept"


def test_the_written_record_is_redacted(tmp_path):
    written = publish_mod.write_record(
        tmp_path / "r.json",
        {"authentication": {"password": "hunter2"}})
    on_disk = (tmp_path / "r.json").read_text(encoding="utf-8")

    assert "hunter2" not in on_disk
    assert written["authentication"]["password"] == "[redacted]"


def test_the_bridge_never_collects_a_credential():
    """VRChat's own login is the only thing that may.

    Comments are stripped first: these files necessarily DISCUSS
    passwords, to say they never ask for one.
    """
    for name in ("Publish.cs", "Upload.cs"):
        code = cshelpers.code_only(REPO / "unity" / "bridge" / name)
        for forbidden in ("APIUser.Login", "ApiCredentials.Set",
                          "EditorGUILayout.PasswordField",
                          "PasswordField"):
            assert forbidden not in code, f"{name}: {forbidden}"


# --- identity --------------------------------------------------------

def test_identity_is_never_fabricated():
    source = (REPO / "unity" / "bridge" / "Publish.cs").read_text(
        encoding="utf-8")
    assert "first_time_creation" in source
    assert "the factory never invents" in source


def test_a_successful_upload_persists_its_vrchat_id():
    """Otherwise the next publish creates a duplicate avatar."""
    source = (REPO / "unity" / "bridge" / "Upload.cs").read_text(
        encoding="utf-8")
    assert "PersistIdentity" in source
    assert "SaveAsPrefabAssetAndConnect" in source
    assert "would create a duplicate" in source


def test_an_existing_id_is_reused_rather_than_recreated():
    source = (REPO / "unity" / "bridge" / "Upload.cs").read_text(
        encoding="utf-8")
    assert "avatar.ID = existing;" in source


# --- the SDK's own failure taxonomy ----------------------------------

def test_upload_exception_classes_survive_into_the_report():
    source = (REPO / "unity" / "bridge" / "Test.cs").read_text(
        encoding="utf-8")
    for name in ("ValidationException", "OwnershipException",
                 "UploadException", "BuildBlockedException",
                 "BundleExistsException", "BuilderException"):
        assert name in source, name


def test_success_requires_an_observed_upload_success():
    """Process rc=0 proves nothing about a transmission."""
    source = (REPO / "unity" / "bridge" / "Upload.cs").read_text(
        encoding="utf-8")
    assert "_sawUploadSuccess" in source
    assert "upload_success_observed" in source
    assert 'Errors.Add("the SDK never reported an upload ' in source


def test_the_upload_rechecks_its_gates_at_transmission():
    source = (REPO / "unity" / "bridge" / "Upload.cs").read_text(
        encoding="utf-8")
    assert '-afRightsApproved' in source
    assert '-afUploadApproved' in source
    assert "REFUSED: not authenticated with VRChat" in source


def test_no_marketplace_or_creator_economy_in_this_milestone():
    """Asserted on CALLS, not on words.

    `Publish.cs` names the marketplace in its refusal message, which is
    the opposite of doing it. What must be absent is any API that
    lists, sells or promotes content.
    """
    for name in ("Publish.cs", "Upload.cs"):
        code = cshelpers.code_only(
            REPO / "unity" / "bridge" / name).lower()
        for forbidden in ("setavatarasfallback", "createlisting",
                          "vrcapi.setlisting", "marketplace(",
                          "creatoreconomy"):
            assert forbidden not in code, f"{name}: {forbidden}"

    # And the only release status ever transmitted is private.
    upload = cshelpers.code_only(REPO / "unity" / "bridge"
                                 / "Upload.cs")
    assert 'ReleaseStatus = "private"' in upload
    assert 'ReleaseStatus = "public"' not in upload


# --- frozen assets ---------------------------------------------------

def test_all_eight_frozen_beeruz_hashes_are_unchanged():
    from factory.vrchat.bootstrap import _guard_frozen

    frozen = _guard_frozen(REPO)
    if not frozen.get("files"):
        pytest.skip("no frozen work directory on this machine")
    assert frozen["checked"] == 8
    assert frozen["unchanged"] is True


def test_the_outcome_reports_an_observed_upload_not_the_verdict():
    """TWO WRONG TURNS, in opposite directions, both recorded here.

    1. It read `result == "PASS"`. A --dry-run legitimately passes
       while transmitting nothing, so the outcome printed
       `uploaded: true` over a report saying `uploaded: false`,
       `bundle.path: null`. A FALSE POSITIVE about sending data.
    2. So it read `report["uploaded"]`. But the bridge only sets that
       on the paths that REFUSE; on a real upload it is null, and a
       genuine Android publish (2,888,338 bytes, version 17,
       server-confirmed) printed `uploaded: false`. A FALSE NEGATIVE,
       which invites re-uploading something already sent.

    Neither field alone. The answer comes from what was observed.
    """
    source = (REPO / "factory" / "avatar" / "cli.py").read_text(
        encoding="utf-8")
    assert 'outcome["uploaded"] = report.get("result") == "PASS"' \
        not in source, "the verdict is not the upload"
    assert 'outcome["uploaded"] = bool(report.get("uploaded"))' \
        not in source, "that field is null on a successful upload"
    assert 'outcome["uploaded"] = uploaded' in source
    assert 'observed = bool(report.get("upload_success_observed"))' \
        in source


def test_an_upload_needs_the_server_to_confirm_the_platform():
    """The standing rule: OnSdkUploadSuccess is not proof on its own.
    Where the server was consulted, it decides; where it was not, the
    outcome says the callback is all there is instead of quietly
    upgrading it."""
    source = (REPO / "factory" / "avatar" / "cli.py").read_text(
        encoding="utf-8")
    assert 'verification.get("platform_present")' in source
    assert 'outcome["server_confirmed_platform"]' in source
    assert 'outcome["upload_success_observed"] = observed' in source


def test_a_dry_run_is_not_judged_on_having_uploaded():
    """It succeeds by NOT uploading, so the exit code cannot come from
    `uploaded` -- that would report a working dry run as a failure."""
    source = (REPO / "factory" / "avatar" / "cli.py").read_text(
        encoding="utf-8")
    assert 'if report.get("dry_run"):' in source
    assert 'return 0 if outcome["result"] == "PASS" else 1' in source
