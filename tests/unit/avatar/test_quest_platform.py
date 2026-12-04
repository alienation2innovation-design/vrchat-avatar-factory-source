"""LB-QUEST1 -- the Android build path.

Each of these pins something that would otherwise fail QUIETLY. A
cross-platform avatar is unusually good at looking correct while being
wrong: a build target that falls back produces a Windows bundle from an
Android run, a manifest override that misses a renamed mesh produces a
face that never moves, and a blueprint id that drifts produces a second
avatar instead of a second platform.
"""
import json
from pathlib import Path

import cshelpers
import pytest

from factory.avatar import bridge as bridge_mod
from factory.avatar import manifest as manifest_mod

REPO = Path(__file__).resolve().parents[3]

# The Android source assets live under builds/_work, which is gitignored
# and absent from every worktree git creates. See the note in
# tests/unit/motion/test_certify_verbs.py.
_live_only = pytest.mark.skipif(
    not (REPO / "builds" / "_work").is_dir(),
    reason="builds/_work is gitignored and absent from this checkout; "
           "asserting the Android FBX is on disk is a live integration "
           "check, not a unit test")
MANIFEST = REPO / "manifests" / "lord-zyvrax.json"
BRIDGE = REPO / "unity" / "bridge"
QUEST_DIR = REPO / "builds" / "_work" / "lord-beeruz" / "0.6.0-quest"


def manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


# --- the platform map ------------------------------------------------

def test_android_maps_to_unitys_own_build_target():
    assert bridge_mod.PLATFORMS["android"] == "Android"
    assert bridge_mod.PLATFORMS["pc"] == "StandaloneWindows64"
    assert bridge_mod.DEFAULT_PLATFORM == "pc"


def test_the_build_target_reaches_unitys_command_line():
    """The SDK decides which platform it publishes for from the ACTIVE
    build target, so this one argument is the whole mechanism."""
    command = bridge_mod.argv(
        "unity.exe", Path("proj"), "Entry",
        report_path=Path("r.json"), log_path=Path("l.log"),
        build_target="Android")
    assert "-buildTarget" in command
    assert command[command.index("-buildTarget") + 1] == "Android"


def test_pc_runs_are_unchanged_by_default():
    command = bridge_mod.argv(
        "unity.exe", Path("proj"), "Entry",
        report_path=Path("r.json"), log_path=Path("l.log"))
    assert "-buildTarget" not in command


# --- the manifest override ------------------------------------------

def test_android_inherits_everything_it_does_not_override():
    """The two bundles are one product. Anything the override does not
    mention must be identical, or they are two avatars."""
    base = manifest()
    android = manifest_mod.for_platform(base, "android")

    assert (android["publish"]["blueprint_id"]
            == base["publish"]["blueprint_id"])
    assert android["rig"]["human_bones"] == base["rig"]["human_bones"]
    assert (android["descriptor"]["lip_sync"]["viseme_blend_shapes"]
            == base["descriptor"]["lip_sync"]["viseme_blend_shapes"])
    assert android["avatar"]["id"] == base["avatar"]["id"]


def test_android_overrides_every_renamed_mesh():
    """q2 merges six meshes into two and renames them. Anything that
    NAMES a mesh has to follow, and missing one does not fail loudly --
    it ships an avatar whose mouth never moves."""
    android = manifest_mod.for_platform(manifest(), "android")
    # Asserted as an INVARIANT, not a literal: the merge target has
    # changed once already (Zyvrax_Body -> Zyvrax_Avatar when Good
    # collapsed two meshes into one), and pinning the name would make
    # this test fail for the right reason but the wrong cause.
    lip = android["descriptor"]["lip_sync"]["mesh"]
    lids = android["descriptor"]["eye_look"]["eyelids_mesh"]
    assert lip.startswith("Zyvrax_"), lip
    assert lids == lip, "both must name the SAME merged mesh"

    blob = json.dumps(android)
    assert "Beeruz_Body" not in blob, (
        "an Android field still names the PC mesh")


def test_android_drops_the_eye_disambiguation():
    """The eye MESHES were folded into the body, so there is nothing
    left to disambiguate and renaming an absent path would fail the
    import."""
    android = manifest_mod.for_platform(manifest(), "android")
    assert android["rig"]["disambiguate"] == []
    assert manifest()["rig"]["disambiguate"], "the PC build still needs it"


def test_a_list_override_replaces_rather_than_extends():
    merged = manifest_mod.for_platform(
        {"rig": {"disambiguate": [{"path": "a"}]},
         "platform_builds": {"android": {"rig": {"disambiguate": []}}}},
        "android")
    assert merged["rig"]["disambiguate"] == []


def test_pc_is_the_manifest_as_written():
    base = manifest()
    assert manifest_mod.for_platform(base, "pc") is base


def test_an_undeclared_platform_is_refused():
    with pytest.raises(manifest_mod.ManifestError):
        manifest_mod.for_platform({"platform_builds": {}}, "android")


def test_the_mobile_shader_is_a_vrchat_mobile_shader():
    """VRChat's Android whitelist contains only `VRChat/Mobile/*`."""
    android = manifest_mod.for_platform(manifest(), "android")
    assert android["mobile"]["shader"].startswith("VRChat/Mobile/")


@pytest.mark.live_evidence
@_live_only
def test_the_android_sources_are_the_quest_artefacts():
    """The Android sources come from A Quest build, not a NAMED one.

    This asserted `"0.6.0-quest" in fbx` and failed the moment the
    corrected master was rebuilt into `0.6.2-quest-repaired`. The
    version directory is exactly what succession is supposed to
    change: pinning it here would mean every source repair breaks a
    test that was never about versions. What must hold is that the
    Android FBX is a Quest-tier artefact of this avatar and that
    everything the manifest names is actually on disk.
    """
    android = manifest_mod.for_platform(manifest(), "android")
    fbx = android["source_assets"]["fbx"]
    assert "quest" in fbx.lower(), fbx
    assert fbx.endswith(".fbx"), fbx
    assert (REPO / fbx).is_file(), "the Quest FBX has not been built"
    for texture in android["source_assets"]["textures"]:
        assert "quest" in texture.lower() or "good" in texture.lower()
        assert (REPO / texture).is_file(), texture


# --- what the Quest build actually measured --------------------------

def _q4() -> dict:
    report = QUEST_DIR / "q4_export.json"
    if not report.is_file():
        pytest.skip("the Quest export has not been run")
    return json.loads(report.read_text(encoding="utf-8"))


def test_the_quest_export_is_inside_its_tier():
    verdict = _q4()["verdict"]
    assert verdict["within_budget"], verdict["fields"]
    assert verdict["scored_fields"] >= 4


def test_an_unmeasured_field_is_surfaced_not_scored():
    """Texture MB is a runtime figure only the SDK can measure. It
    must read as unmeasured rather than as a pass OR a failure --
    scoring it as a failure once made a conforming export report
    itself as over budget."""
    verdict = _q4()["verdict"]
    assert "texture_mb" in verdict["unmeasured"]
    assert verdict["fields"]["texture_mb"]["within"] is None


def test_the_quest_armature_is_identical_to_the_pc_armature():
    """This is what makes the two bundles cross-platform compatible
    rather than two unrelated avatars."""
    check = _q4()["armature_cross_platform"]
    assert check.get("identical") is True
    assert check["only_in_pc"] == []
    assert check["only_in_quest"] == []
    assert check["quest_bone_count"] == check["pc_bone_count"]


def test_every_viseme_survived_the_reduction():
    """Decimation cannot be applied to a mesh with shape keys, so they
    are rebuilt. If that ever silently drops one, the avatar's mouth
    stops working and nothing else complains."""
    meshes = _q4()["after_round_trip"]["meshes"]
    body = meshes["Zyvrax_Body"]
    visemes = [k for k in body["shape_keys"] if k.startswith("vrc.v_")]
    assert len(visemes) == 15, visemes


def test_the_round_trip_through_the_fbx_is_clean():
    report = _q4()
    assert report["round_trip_clean"], report["round_trip_differences"]


# --- the Editor bridge -----------------------------------------------

def test_the_mobile_step_fails_closed_on_a_missing_shader():
    """Carrying on would leave `Standard` in place and the SDK would
    refuse the build later, blaming a shader nobody chose."""
    code = cshelpers.code_only(BRIDGE / "Mobile.cs")
    assert "Shader.Find" in code
    assert "Errors.Add" in code


def test_the_mobile_step_is_a_no_op_without_a_mobile_block():
    code = cshelpers.code_only(BRIDGE / "Mobile.cs")
    assert "manifest.mobile" in code
    assert "IsNullOrWhiteSpace" in code


def test_the_bridge_model_carries_the_mobile_block():
    code = cshelpers.code_only(BRIDGE / "Manifest.cs")
    assert "public MMobile mobile;" in code


def test_mobile_materials_are_applied_before_the_prefab_is_saved():
    """A prefab saved before the conversion is a prefab that still
    references `Standard`."""
    code = cshelpers.code_only(BRIDGE / "Assemble.cs")
    applied = code.index("ApplyMobileMaterials")
    saved = code.index("SaveEverything")
    assert applied < saved


def test_verify_reports_platform_coverage_from_the_sdks_own_map():
    code = cshelpers.code_only(BRIDGE / "Verify.cs")
    assert "CONTENT_PLATFORMS_MAP" in code, (
        "platform names should come from the SDK, not string literals")
    assert "standalone_quest_playable" in code


# --- the Android texture format --------------------------------------

def test_android_requires_astc_and_the_bridge_enforces_it():
    """The SDK treats a non-ASTC Android project as an ERROR, not a
    warning, and `Build(GameObject)` never runs the panel validation
    that would say so -- which is why this went unnoticed until the
    upload was the next step."""
    code = cshelpers.code_only(BRIDGE / "PlatformSettings.cs")
    assert "MobileTextureSubtarget.ASTC" in code
    assert "androidBuildSubtarget" in code
    assert "Errors.Add" in code, "a wrong format must fail closed"


def test_the_texture_format_is_set_before_textures_are_imported():
    """Setting it afterwards imports the whole texture set twice, or
    builds from the wrong one."""
    code = cshelpers.code_only(BRIDGE / "Assemble.cs")
    settings = code.index("EnsurePlatformBuildSettings")
    textures = code.index("ImportedTextures")
    assert settings < textures


def test_the_build_verb_re_asserts_the_format():
    """A build can run against a project somebody else switched."""
    code = cshelpers.code_only(BRIDGE / "Test.cs")
    assert "EnsurePlatformBuildSettings" in code


def test_a_non_android_target_is_left_alone():
    """The ASTC rule is Android's. Applying it to a PC build would be
    changing a setting nothing asked for."""
    code = cshelpers.code_only(BRIDGE / "PlatformSettings.cs")
    assert "target != BuildTarget.Android" in code


# --- the publish path carries the platform ---------------------------

def test_every_publish_path_run_passes_the_platform():
    """THE DEFECT THIS PINS. `--platform` was threaded into the generic
    dispatch, but `publish` takes its own path through `_publish()`.
    Its four bridge runs -- login, identity-reset, preflight and the
    UPLOAD -- all defaulted to pc, so `publish --platform android`
    built and would have transmitted the WINDOWS bundle as the Android
    update. Every run on that path must carry the platform."""
    source = (REPO / "factory" / "avatar" / "cli.py").read_text(
        encoding="utf-8")
    body = source[source.index("def _publish("):source.index(
        "def _prior_evidence(")]
    runs = body.count("bridge_mod.run(")
    carried = body.count("platform=platform")
    assert runs > 0
    assert carried == runs, (
        f"{runs} bridge runs on the publish path but only {carried} "
        f"pass the platform")


def test_the_publish_summary_reads_the_platform_it_ran_on():
    """The line was hardcoded to "PC (StandaloneWindows64)", so an
    Android run that had silently built for PC printed a true-looking
    sentence that was itself the bug."""
    source = (REPO / "factory" / "avatar" / "publish.py").read_text(
        encoding="utf-8")
    # The comment EXPLAINING the old hardcoded string still contains
    # it, so scan the emitted line rather than the whole file -- the
    # same trap `cshelpers` exists to avoid on the C# side.
    line = next(ln for ln in source.splitlines()
                if "platform  " in ln and "out.append" in ln)
    assert "StandaloneWindows64" not in line
    assert "{built_for}" in line
    assert '(preflight.get("unity") or {}).get("platform")' in source


def test_identity_lookup_reports_why_it_failed():
    """`catch (Exception) { return null; }` made a thrown lookup
    indistinguishable from "there is no id", and the caller then said
    the avatar had never been uploaded -- false, about a live one."""
    code = cshelpers.code_only(BRIDGE / "Publish.cs")
    assert "_identitySource" in code
    assert "scene_error" in code
    assert "manifest_error" in code


def test_identity_prefers_the_manifest_over_the_open_scene():
    """The manifest records what VRChat returned. The scene is derived
    and depends on which platform was assembled last."""
    code = cshelpers.code_only(BRIDGE / "Publish.cs")
    manifest_first = code.index('Set("source", "manifest")')
    scene_later = code.index('Set("source", "scene")')
    assert manifest_first < scene_later


def test_verify_no_longer_claims_a_live_avatar_was_never_uploaded():
    code = cshelpers.code_only(BRIDGE / "Verify.cs")
    assert "it has never been uploaded" not in code
    assert "identity_source" in code


# --- the gate and the evidence behind it -----------------------------

def _authenticated_preflight():
    return {"authentication": {"state": "authenticated",
                               "can_publish_avatars": True},
            "visibility": {"allowed": True,
                           "release_status": "private"},
            "thumbnail": {"rendered": True}}


def test_the_gate_instruction_continues_this_platforms_run():
    """The Android preflight told the operator to run a command with
    no `--platform`, which -- obeyed exactly -- publishes PC. An
    instruction that can be followed perfectly and still be wrong is
    worse than none."""
    from factory.avatar.publish import evaluate

    evidence = {"assembled": True, "build_tested": True,
                "licensing_ok": True, "platform": "android"}
    action = evaluate(_authenticated_preflight(), {},
                      evidence)["gate"]["one_action"]
    assert "--platform android" in action

    evidence["platform"] = "pc"
    pc_action = evaluate(_authenticated_preflight(), {},
                         evidence)["gate"]["one_action"]
    assert "--platform" not in pc_action, "pc stays the bare command"


def test_the_upload_gate_reads_this_platforms_evidence():
    """`_prior_evidence` read `assemble-report.json` and
    `test-report.json` unconditionally -- the PC files -- so an Android
    upload could be approved on a different build's verdict, size and
    digest."""
    source = (REPO / "factory" / "avatar" / "cli.py").read_text(
        encoding="utf-8")
    body = source[source.index("def _prior_evidence("):
                  source.index("def main(")]
    assert 'f"assemble{suffix}-report.json"' in body
    assert 'f"test{suffix}-report.json"' in body
    # Build & Test needs a headset on Android, so `build` is the
    # fallback evidence for the same fact.
    assert 'f"build{suffix}-report.json"' in body


def test_prior_evidence_is_platform_scoped_in_practice(tmp_path):
    from factory.avatar import cli as cli_mod

    (tmp_path / "assemble-report.json").write_text(
        '{"result": "PASS"}', encoding="utf-8")
    (tmp_path / "test-report.json").write_text(
        '{"result": "PASS", "bundle": {"bytes": 7283759}}',
        encoding="utf-8")
    (tmp_path / "assemble-android-report.json").write_text(
        '{"result": "PASS"}', encoding="utf-8")
    (tmp_path / "build-android-report.json").write_text(
        '{"result": "PASS", "bundle": {"bytes": 3141607}}',
        encoding="utf-8")

    pc = cli_mod._prior_evidence(tmp_path, tmp_path / "t.png", "pc")
    android = cli_mod._prior_evidence(tmp_path, tmp_path / "t.png",
                                      "android")
    assert pc["bundle_bytes"] == 7283759
    assert android["bundle_bytes"] == 3141607, (
        "the Android gate must not be shown the PC bundle")
    assert android["bundle_evidence"] == "build-android-report.json"


def test_a_failed_device_test_falls_back_to_the_build(tmp_path):
    """THE CASE THE FIRST FIX MISSED. On a machine with no headset the
    Android `test` report does not go missing -- it exists and FAILS,
    permanently, because Build & Test deploys over ADB. Falling back
    only on absence meant `build_tested` stayed false forever even
    though a valid bundle had been built."""
    from factory.avatar import cli as cli_mod

    (tmp_path / "assemble-android-report.json").write_text(
        '{"result": "PASS"}', encoding="utf-8")
    (tmp_path / "test-android-report.json").write_text(
        '{"result": "FAIL", "bundle": {}}', encoding="utf-8")
    (tmp_path / "build-android-report.json").write_text(
        '{"result": "PASS", "bundle": {"bytes": 3141607}}',
        encoding="utf-8")

    evidence = cli_mod._prior_evidence(
        tmp_path, tmp_path / "t.png", "android")
    assert evidence["build_tested"] is True
    assert evidence["bundle_bytes"] == 3141607
    assert evidence["bundle_evidence"] == "build-android-report.json"
    # The device test is recorded, never required.
    assert evidence["device_test_result"] == "FAIL"


def test_a_passing_device_test_is_preferred_over_the_build(tmp_path):
    """When a headset IS attached, Build & Test is the stronger
    evidence and should be the one reported."""
    from factory.avatar import cli as cli_mod

    (tmp_path / "test-android-report.json").write_text(
        '{"result": "PASS", "bundle": {"bytes": 111}}',
        encoding="utf-8")
    (tmp_path / "build-android-report.json").write_text(
        '{"result": "PASS", "bundle": {"bytes": 222}}',
        encoding="utf-8")

    evidence = cli_mod._prior_evidence(
        tmp_path, tmp_path / "t.png", "android")
    assert evidence["bundle_evidence"] == "test-android-report.json"
    assert evidence["bundle_bytes"] == 111


# --- identity reconciliation -----------------------------------------

def test_the_upload_path_verifies_identity_before_transmitting():
    """THE ROOT CAUSE. `PollUploadAuthBody` waited for auth and the
    style list and then built, never asking VRChat about the blueprint
    id. `IdentityFacts` read the field initialisers -- settled false,
    exists false -- so the same authenticated process reported `update`
    in preflight and `create` in upload about one server record."""
    code = cshelpers.code_only(BRIDGE / "Upload.cs")
    assert "BeginIdentityCheck" in code, (
        "the upload path must ask, not assume")
    started = code.index("_identityStarted")
    upload = code.index("StartUpload")
    assert started < upload, "it must ask BEFORE it builds"
    assert "_identitySettled" in code, "and it must WAIT for the answer"


def test_the_upload_path_resets_identity_state():
    """A previous verb's verdict about who owns the avatar must never
    be inherited."""
    code = cshelpers.code_only(BRIDGE / "Upload.cs")
    assert "_identityState = IdentityNotChecked;" in code


def test_identity_distinguishes_never_asked_from_confirmed_absent():
    """`!exists` used to mean four things at once: nobody asked, the
    request failed, VRChat said absent, VRChat said present. Only the
    third may claim the avatar is missing."""
    code = cshelpers.code_only(BRIDGE / "Publish.cs")
    for state in ("IdentityNotChecked", "IdentityPresent",
                  "IdentityAbsent", "IdentityLookupFailed"):
        assert state in code, state


def test_an_unverified_identity_refuses_rather_than_creating():
    """An identity VRChat was never able to confirm must not silently
    become a NEW avatar, and the id must not be cleared."""
    code = cshelpers.code_only(BRIDGE / "Publish.cs")
    assert '"refused"' in code, (
        "an unverified lookup is neither update nor create")
    # `create` is only reachable with no id, or a CONFIRMED absence.
    assert "mayCreate" in code
    assert "_identityState == IdentityAbsent" in code


def test_a_failed_lookup_is_not_reported_as_a_missing_avatar():
    """The old message asserted 'VRChat has no such avatar' on a
    request that never completed -- a claim the factory had not
    earned."""
    code = cshelpers.code_only(BRIDGE / "Publish.cs")
    absent_claim = code.index("has no such avatar")
    guard = code.index("if (!answered)")
    assert guard < absent_claim, (
        "the unverified branch must be taken before the absence claim")


def test_a_faulted_request_is_not_called_not_found():
    """Collapsing a fault into the words 'not found' is what made a
    network failure and a 404 indistinguishable."""
    code = cshelpers.code_only(BRIDGE / "Publish.cs")
    assert '"not found"' not in code
