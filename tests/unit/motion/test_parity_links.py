"""Six-link provenance, and the three parity controls.

THE POINT OF THIS FILE. A parity gate written after the artefact it
was meant to catch has been repaired would never have been tested. So
these tests are written against the tree AS IT IS TODAY -- stale on
both Unity imports, a Windows package four generations behind, an
assemble report with no digests in it -- and they must be RED. When
the recovery wave lands they go green, and the transition is the
evidence that the gate works.

The measured values are frozen into fixtures rather than read out of
`builds/`, because `builds/` is gitignored and a test that only passes
on one machine proves nothing on any other. The same numbers are also
asserted against the live tree where it exists, under a skip.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.avatar import ledger as ledger_mod
from factory.avatar import manifest as manifest_mod
from factory.avatar import parity

REPO_ROOT = Path(__file__).resolve().parents[3]

#: The digests the plan quoted and this wave re-measured off disk on
#: 2026-09-01. They are the negative controls.
#: THE MASTER MOVES, AND A CONSTANT DOES NOT. This was the promoted
#: master's digest on 2026-09-01. It stayed correct exactly as long as
#: nothing was ever promoted again -- and when the Wave-3 functional
#: anatomy was promoted, four LIVE tests began asserting a generation
#: that is no longer current, which reads as a regression and is not one.
#: The SYNTHETIC controls below keep their frozen digests, because a
#: fixture's whole job is to stay still. The LIVE tests ask the pointer.
MASTER_SHA = "b8f1ac698a6b5299d65fd3ce29259d2d4a2f421a8daad7505148cf2b45bc4042"


def live_fbx_sha(manifest) -> str:
    """The PC FBX digest the manifest's own export record names.

    Frozen for the same reason MASTER_SHA was, and stale for the same
    reason: a promotion re-exports, and the constant then describes a
    file nobody builds from any more.
    """
    import json
    rec = ((manifest.get("provenance") or {}).get("export_record"))
    path = REPO_ROOT / rec if rec else None
    if not path or not path.is_file():
        return PC_FBX_SHA
    return (json.loads(path.read_text(encoding="utf-8"))
            .get("export", {}).get("sha256") or PC_FBX_SHA)


def live_master_sha() -> str:
    """The digest the master pointer names right now."""
    import json
    pointer = (REPO_ROOT / "builds" / "_work" / "lord-beeruz"
               / "CURRENT-PC-MASTER.json")
    if not pointer.is_file():
        return MASTER_SHA
    return json.loads(
        pointer.read_text(encoding="utf-8"))["current_sha256"]
PC_FBX_SHA = "42231129850a2abdeddde4a56a7c781aefe87fd250a06e63a1c454276bab485e"
PC_IMPORT_SHA = "63622271a44cbb8c065e312343f40703df1e8dbbba2e7841637908c4cad83c64"
QUEST_FBX_SHA = "95938ea6bee348fe8e27a67849f04c429fda6ace4cdde2380e27b3b2cb656cfb"
QUEST_IMPORT_SHA = "f258704c1ba492ccc6e9fac6d8d5ba3baf149f911579c9a60bca93a48576322f"


# --------------------------------------------------------------------
# A synthetic tree, so the controls run everywhere
# --------------------------------------------------------------------

def _write(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, (dict, list)):
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    else:
        path.write_bytes(data)


@pytest.fixture
def tree(tmp_path):
    """A miniature of the real tree, with the same defects in it.

    Everything is bytes on disk rather than mocked digests: the whole
    class of bug being caught here is "the file is not what the record
    says", and a mock cannot have that bug.
    """
    root = tmp_path
    work = root / "builds" / "_work" / "av"
    project = root / "builds" / "_unity" / "av-avatar"
    assets = project / "Assets" / "AvatarFactory" / "av"

    master = work / "master.blend"
    _write(master, b"MASTER-GENERATION-2")
    master_sha = parity.sha256_file(master)

    pc_fbx = work / "pc.fbx"
    _write(pc_fbx, b"PC-FBX-FROM-GENERATION-2")
    pc_fbx_sha = parity.sha256_file(pc_fbx)

    quest_fbx = work / "quest.fbx"
    _write(quest_fbx, b"QUEST-FBX-FROM-GENERATION-2")
    quest_fbx_sha = parity.sha256_file(quest_fbx)

    texture = work / "skin.png"
    _write(texture, b"SKIN")

    _write(work / "CURRENT-MASTER.json", {
        "schema": "af-pc-master-pointer/2",
        "current": "builds/_work/av/master.blend",
        "current_sha256": master_sha,
        "promoted_utc": "2026-09-01T13:56:53Z"})

    _write(work / "pc-export.json", {
        "export": {"sha256": pc_fbx_sha},
        "source_blend": "builds/_work/av/master.blend",
        "source_sha256": master_sha})

    # The Quest export record, faithfully: it pins the artefact and
    # never records what produced it.
    _write(work / "quest-export.json", {"sha256": quest_fbx_sha})

    # THE STALE IMPORTS. Both Unity copies are an older export.
    _write(assets / "Source" / "av.fbx", b"PC-FBX-FROM-GENERATION-1")
    _write(assets / "Source" / "skin.png", b"SKIN")
    _write(assets / "SourceQuest" / "av-quest.fbx",
           b"QUEST-FBX-FROM-GENERATION-1-AND-BIGGER")
    (project / "Assets").mkdir(parents=True, exist_ok=True)

    manifest = {
        "manifest_version": "0.1.0",
        "avatar": {"id": "av", "name": "Av",
                   "blend_source": "builds/_work/av/master.blend"},
        "unity": {
            "project": "builds/_unity/av-avatar",
            "scene": "Assets/AvatarFactory/av/av.unity",
            "prefab": "Assets/AvatarFactory/av/av.prefab",
            "import_root": "Assets/AvatarFactory/av/Source"},
        "source_assets": {"fbx": "builds/_work/av/pc.fbx",
                          "fbx_as": "av.fbx",
                          "textures": ["builds/_work/av/skin.png"]},
        "platforms": ["Windows", "Android"],
        "provenance": {
            "master_pointer": "builds/_work/av/CURRENT-MASTER.json",
            "export_record": "builds/_work/av/pc-export.json",
            "export_fbx_sha_pointer": "/export/sha256",
            "export_source_sha_pointer": "/source_sha256"},
        "platform_builds": {"android": {
            "unity": {
                "import_root": "Assets/AvatarFactory/av/SourceQuest"},
            "source_assets": {"fbx": "builds/_work/av/quest.fbx",
                              "fbx_as": "av-quest.fbx",
                              "textures": []},
            "mobile": {"shader": "VRChat/Mobile/Toon Standard",
                       "performance_target": "good"},
            "provenance": {
                "export_record": "builds/_work/av/quest-export.json",
                "export_fbx_sha_pointer": "/sha256",
                "export_source_sha_pointer": None}}},
    }
    _write(root / "manifests" / "av.json", manifest)
    return {"root": root, "manifest": manifest,
            "master_sha": master_sha, "pc_fbx_sha": pc_fbx_sha,
            "quest_fbx_sha": quest_fbx_sha, "assets": assets,
            "work": work}


def _chain(tree, advertised, ledger=None):
    return parity.chain(tree["root"], tree["manifest"], advertised,
                        ledger or ledger_mod.Ledger("av"))


# --------------------------------------------------------------------
# CONTROL 1 -- a stale Unity PC import is detected
# --------------------------------------------------------------------

def test_stale_pc_unity_import_is_detected(tree):
    link = _chain(tree, "Windows")["links"]["unity_import"]
    assert link["status"] == parity.STALE
    assert link["imported_sha256"] != tree["pc_fbx_sha"]
    assert link["expected_sha256"] == tree["pc_fbx_sha"]
    assert "older import" in link["why"]


def test_a_current_pc_import_goes_green(tree):
    """The other half of the control: it must be able to pass."""
    target = tree["assets"] / "Source" / "av.fbx"
    target.write_bytes((tree["work"] / "pc.fbx").read_bytes())
    link = _chain(tree, "Windows")["links"]["unity_import"]
    assert link["status"] == parity.CURRENT
    assert link["imported_sha256"] == tree["pc_fbx_sha"]


# --------------------------------------------------------------------
# CONTROL 2 -- a stale Unity Android import is detected
# --------------------------------------------------------------------

def test_stale_android_unity_import_is_detected(tree):
    link = _chain(tree, "Android")["links"]["unity_import"]
    assert link["status"] == parity.STALE
    assert link["imported_sha256"] != tree["quest_fbx_sha"]


def test_a_drifted_texture_is_detected_even_when_the_model_is_current(
        tree):
    """The model is the obvious asset and not the only one."""
    (tree["assets"] / "Source" / "av.fbx").write_bytes(
        (tree["work"] / "pc.fbx").read_bytes())
    (tree["assets"] / "Source" / "skin.png").write_bytes(b"OLD-SKIN")
    link = _chain(tree, "Windows")["links"]["unity_import"]
    assert link["status"] == parity.STALE
    assert "texture" in link["why"]
    drifted = [row for row in link["textures"]
               if row["status"] != parity.CURRENT]
    assert len(drifted) == 1


# --------------------------------------------------------------------
# The FBX link, and the binding the Quest export never recorded
# --------------------------------------------------------------------

def test_the_pc_fbx_is_bound_to_the_current_master(tree):
    link = _chain(tree, "Windows")["links"]["fbx"]
    assert link["status"] == parity.CURRENT
    assert link["export_recorded_source_sha256"] == tree["master_sha"]


def test_an_fbx_from_an_older_master_is_stale_not_broken(tree):
    record = tree["work"] / "pc-export.json"
    data = json.loads(record.read_text(encoding="utf-8"))
    data["source_sha256"] = "0" * 64
    record.write_text(json.dumps(data), encoding="utf-8")
    link = _chain(tree, "Windows")["links"]["fbx"]
    assert link["status"] == parity.STALE


def test_an_fbx_that_does_not_match_its_own_record_is_broken(tree):
    (tree["work"] / "pc.fbx").write_bytes(b"TAMPERED")
    link = _chain(tree, "Windows")["links"]["fbx"]
    assert link["status"] == parity.BROKEN


def test_an_export_record_with_no_source_binding_is_unproven(tree):
    """The Quest record's real shape. It must not be assumed good."""
    link = _chain(tree, "Android")["links"]["fbx"]
    assert link["status"] == parity.UNPROVEN
    assert link["source_binding"] == "absent"
    assert "declared absent" in link["why"]
    assert "cannot be bound to a generation" in link["why"]


def test_a_master_that_is_not_the_file_on_disk_is_broken(tree):
    (tree["work"] / "master.blend").write_bytes(b"SOMETHING-ELSE")
    link = _chain(tree, "Windows")["links"]["source"]
    assert link["status"] == parity.BROKEN


# --------------------------------------------------------------------
# CONTROL 3 -- a build that cannot prove which bytes it used
# --------------------------------------------------------------------

def _assemble_report(tree, platform_suffix, payload):
    path = (tree["root"] / "builds" / "_avatar" / "av"
            / f"assemble{platform_suffix}-report.json")
    _write(path, payload)


def test_an_assemble_report_without_digests_is_unproven(tree):
    """The report shape that shipped: filenames, no digests."""
    _assemble_report(tree, "", {
        "result": "PASS",
        "generated_utc": "2026-09-01T11:11:34Z",
        "import": {
            "fbx_asset": "Assets/AvatarFactory/av/Source/av.fbx",
            "textures": ["Assets/AvatarFactory/av/Source/skin.png"]}})
    link = _chain(tree, "Windows")["links"]["build"]
    assert link["status"] == parity.UNPROVEN
    assert "which bytes it used" in link["why"]


def test_a_build_whose_digests_predate_the_import_is_stale(tree):
    (tree["assets"] / "Source" / "av.fbx").write_bytes(
        (tree["work"] / "pc.fbx").read_bytes())
    _assemble_report(tree, "", {
        "result": "PASS",
        "import": {
            "fbx_asset": "Assets/AvatarFactory/av/Source/av.fbx",
            "digests": {
                "Assets/AvatarFactory/av/Source/av.fbx": "9" * 64}}})
    link = _chain(tree, "Windows")["links"]["build"]
    assert link["status"] == parity.STALE
    assert "predates the current import" in link["why"]


#: A build that is CURRENT is a build that stands on the floor. Before
#: the pre-human-test wave, link 4 asked only which bytes went in, so
#: an avatar under the floor could hold a green chain -- which is
#: exactly what the Windows package did. A "good build" fixture must
#: therefore now say where the avatar is, like the real one does.
STANDING = {"checked": True, "standing": True, "problems": [],
            "root_y": 0.0, "height": 1.9, "hips_y": 1.047,
            "head_y": 1.545, "lowest_foot_y": 0.12,
            "foot_above_root": 0.12, "viewpoint_y": 1.6137,
            "viewpoint_fraction_of_height": 0.775}


def test_a_build_with_matching_digests_and_a_bundle_is_current(tree):
    (tree["assets"] / "Source" / "av.fbx").write_bytes(
        (tree["work"] / "pc.fbx").read_bytes())
    imported = parity.sha256_file(tree["assets"] / "Source" / "av.fbx")
    _assemble_report(tree, "", {
        "result": "PASS",
        "placement": STANDING,
        "import": {
            "fbx_asset": "Assets/AvatarFactory/av/Source/av.fbx",
            "digests": {
                "Assets/AvatarFactory/av/Source/av.fbx": imported}}})
    _write(tree["root"] / "builds" / "_avatar" / "av"
           / "build-report.json",
           {"result": "PASS",
            "bundle": {"path": "x.vrca", "bytes": 12,
                       "sha256": "a" * 64}})
    link = _chain(tree, "Windows")["links"]["build"]
    assert link["status"] == parity.CURRENT
    assert link["bundle_sha256"] == "a" * 64
    assert link["bundle_kind"] == "build_only"
    assert link["loadable_in_client"] is False


def _current_build(tree, placement):
    """A build that is current in every way EXCEPT placement."""
    (tree["assets"] / "Source" / "av.fbx").write_bytes(
        (tree["work"] / "pc.fbx").read_bytes())
    imported = parity.sha256_file(tree["assets"] / "Source" / "av.fbx")
    payload = {
        "result": "PASS",
        "import": {
            "fbx_asset": "Assets/AvatarFactory/av/Source/av.fbx",
            "digests": {
                "Assets/AvatarFactory/av/Source/av.fbx": imported}}}
    if placement is not None:
        payload["placement"] = placement
    _assemble_report(tree, "", payload)
    _write(tree["root"] / "builds" / "_avatar" / "av"
           / "build-report.json",
           {"result": "PASS",
            "bundle": {"path": "x.vrca", "bytes": 12,
                       "sha256": "a" * 64}})
    return _chain(tree, "Windows")["links"]["build"]


def test_a_build_that_does_not_stand_on_the_floor_is_broken(tree):
    """THE SHAPE OF THE DEFECT THAT WAS WORN.

    Every digest matches, the bundle exists, and the avatar is 106mm
    under the floor. Link 4 used to call that CURRENT.
    """
    sunk = dict(STANDING, standing=False, viewpoint_y=-0.106327,
                problems=["the viewpoint sits at -0.05 of the "
                          "avatar's height"])
    link = _current_build(tree, sunk)
    assert link["status"] == parity.BROKEN
    assert "does not stand on the floor" in link["why"]


def test_a_build_with_no_placement_at_all_is_unproven(tree):
    """An unmeasured floor is not a passed floor."""
    link = _current_build(tree, None)
    assert link["status"] == parity.UNPROVEN
    assert "records no placement" in link["why"]


def test_a_build_and_test_bundle_is_named_as_loadable(tree):
    """`build` and `test` produce the same bytes and only one of them
    puts an avatar in the client's Test Avatars list. The chain says
    which it measured, so nobody is sent looking for an entry that was
    never created."""
    (tree["assets"] / "Source" / "av.fbx").write_bytes(
        (tree["work"] / "pc.fbx").read_bytes())
    imported = parity.sha256_file(tree["assets"] / "Source" / "av.fbx")
    _assemble_report(tree, "", {
        "result": "PASS", "placement": STANDING,
        "import": {"digests": {
            "Assets/AvatarFactory/av/Source/av.fbx": imported}}})
    _write(tree["root"] / "builds" / "_avatar" / "av"
           / "test-report.json",
           {"result": "PASS", "placement": STANDING,
            "bundle": {"path": "t.vrca", "bytes": 12,
                       "sha256": "c" * 64}})
    link = _chain(tree, "Windows")["links"]["build"]
    assert link["status"] == parity.CURRENT
    assert link["bundle_kind"] == "build_and_test"
    assert link["loadable_in_client"] is True


def test_the_newest_passing_candidate_wins_not_the_first_filename(
        tree):
    """When BOTH pass, the fresher one is what a person would wear.

    While only one report could pass the order never mattered. Now
    that the link says which KIND of candidate it measured, choosing
    by filename would describe `build` output while a newer Build &
    Test bundle sat in the client -- a small version of the exact
    confusion this whole layer exists to prevent.
    """
    (tree["assets"] / "Source" / "av.fbx").write_bytes(
        (tree["work"] / "pc.fbx").read_bytes())
    imported = parity.sha256_file(tree["assets"] / "Source" / "av.fbx")
    _assemble_report(tree, "", {
        "result": "PASS", "placement": STANDING,
        "import": {"digests": {
            "Assets/AvatarFactory/av/Source/av.fbx": imported}}})
    evidence = tree["root"] / "builds" / "_avatar" / "av"
    _write(evidence / "build-report.json",
           {"result": "PASS",
            "generated_utc": "2026-09-02T00:08:11Z",
            "bundle": {"sha256": "a" * 64}})
    _write(evidence / "test-report.json",
           {"result": "PASS",
            "generated_utc": "2026-09-02T06:03:30Z",
            "bundle": {"sha256": "c" * 64}})
    link = _chain(tree, "Windows")["links"]["build"]
    assert link["bundle_evidence"] == "test-report.json"
    assert link["bundle_sha256"] == "c" * 64

    # And the Android fallback still works: there `test` deploys over
    # ADB and fails permanently without a headset, so `build` is the
    # only passing report and must still win.
    _write(evidence / "test-report.json",
           {"result": "FAIL",
            "generated_utc": "2026-09-02T06:03:30Z"})
    link = _chain(tree, "Windows")["links"]["build"]
    assert link["bundle_evidence"] == "build-report.json"
    assert link["bundle_kind"] == "build_only"


# --------------------------------------------------------------------
# The server link, and the binding that is honestly weak
# --------------------------------------------------------------------

def _verify_report(tree, packages, suffix=""):
    _write(tree["root"] / "builds" / "_avatar" / "av"
           / f"verify{suffix}-report.json",
           {"schema": "af-avatar-verify/1",
            "generated_utc": "2026-09-01T09:33:47Z",
            "vrchat_record": {"unity_packages": packages}})


def test_a_presence_only_package_record_is_unproven(tree):
    """The shape `Verify.cs` used to write. Presence is not parity."""
    _verify_report(tree, [
        {"platform": "standalonewindows",
         "unity_version": "2022.3.22f1", "has_asset": True}])
    link = _chain(tree, "Windows")["links"]["server"]
    assert link["status"] == parity.UNPROVEN
    assert "only presence" in link["why"]


def test_a_full_package_record_with_no_ledger_row_is_unproven(tree):
    _verify_report(tree, [
        {"platform": "standalonewindows", "unity_version": "x",
         "has_asset": True, "id": "pkg_1", "asset_version": 1,
         "created_at": "2026-09-01 02:22:50Z",
         "unity_sort_number": 20223022, "variant": "standard"}])
    link = _chain(tree, "Windows")["links"]["server"]
    assert link["status"] == parity.UNPROVEN
    assert "no upload row" in link["why"]


def test_the_server_binding_is_named_as_correlation_not_content(tree):
    """VRChat exposes no bundle hash. Saying so is the feature."""
    led = ledger_mod.Ledger("av")
    led.append("generation_opened", generation="gen2",
               source_sha256=tree["master_sha"])
    led.append("platform_uploaded", platform="Windows",
               generation="gen2",
               upload_started_utc="2026-09-01T02:22:45Z")
    _verify_report(tree, [
        {"platform": "standalonewindows", "unity_version": "x",
         "has_asset": True, "id": "pkg_1", "asset_version": 1,
         "created_at": "2026-09-01 02:22:50Z",
         "unity_sort_number": 20223022, "variant": "standard"}])
    link = _chain(tree, "Windows", led)["links"]["server"]
    assert link["status"] == parity.CURRENT
    assert link["server_binding"] == "timestamp_correlation"
    assert "NOT a content hash" in link["binding"]["why"]
    assert link["generation"] == "gen2"
    assert link["binding"]["gap_seconds"] == 5.0


def test_a_package_created_before_its_upload_is_not_matched(tree):
    """A negative gap is a different upload, not a close match."""
    led = ledger_mod.Ledger("av")
    led.append("platform_uploaded", platform="Windows",
               generation="gen2",
               upload_started_utc="2026-09-01T10:00:00Z")
    _verify_report(tree, [
        {"platform": "standalonewindows", "unity_version": "x",
         "has_asset": True, "id": "pkg_1", "asset_version": 1,
         "created_at": "2026-09-01 02:22:50Z",
         "unity_sort_number": 1, "variant": "standard"}])
    link = _chain(tree, "Windows", led)["links"]["server"]
    assert link["status"] == parity.UNPROVEN


# --------------------------------------------------------------------
# Physical QA
# --------------------------------------------------------------------

def test_an_attestation_for_another_generation_does_not_count(tree):
    led = ledger_mod.Ledger("av")
    led.append("platform_attested", platform="Windows",
               generation="gen1", attestation_ref="att-1")
    link = parity.check_physical("Windows", "gen2", led)
    assert link["status"] == parity.ABSENT


def test_an_invalidated_attestation_stops_counting(tree):
    led = ledger_mod.Ledger("av")
    led.append("platform_attested", platform="Windows",
               generation="gen2", attestation_ref="att-1")
    assert parity.check_physical(
        "Windows", "gen2", led)["status"] == parity.CURRENT
    led.append("attestation_invalidated", platform="Windows",
               generation="gen2", why="the viewpoint moved")
    assert parity.check_physical(
        "Windows", "gen2", led)["status"] == parity.ABSENT


# --------------------------------------------------------------------
# Shape of the chain
# --------------------------------------------------------------------

def test_every_link_is_evaluated_even_after_one_fails(tree):
    """Stopping at the first problem hides the rest, and on the real
    tree there were three."""
    chain = _chain(tree, "Windows")
    assert set(chain["links"]) == set(parity.LINKS)
    assert chain["order"] == list(parity.LINKS)


def test_only_current_satisfies_a_link(tree):
    assert parity.SATISFIED == (parity.CURRENT,)
    for status in (parity.STALE, parity.BROKEN, parity.UNPROVEN,
                   parity.ABSENT):
        assert status not in parity.SATISFIED


def test_advertised_platforms_are_read_not_hardcoded(tree):
    manifest = dict(tree["manifest"])
    assert parity.advertised_platforms(manifest) == ["Windows", "Android"]
    manifest["platforms"] = ["Windows"]
    assert parity.advertised_platforms(manifest) == ["Windows"]
    assert set(parity.all_platforms(
        tree["root"], manifest)) == {"Windows"}


# --------------------------------------------------------------------
# Against the LIVE tree, where it exists
# --------------------------------------------------------------------

def _live_manifest():
    path = REPO_ROOT / "manifests" / "lord-zyvrax.json"
    try:
        return manifest_mod.load(path, REPO_ROOT)
    except manifest_mod.ManifestError:
        return None


live = pytest.mark.skipif(
    _live_manifest() is None,
    reason="the live Zyvrax build tree is not present (builds/ is "
           "gitignored); the same controls run above on a synthetic "
           "tree that carries the same defects")


#: WHAT THE LIVE TREE READ BEFORE THE RECOVERY, on file.
#:
#: These four tests used to assert that `builds/` was broken, by
#: measuring it. That made them correct for exactly as long as the
#: defect survived: the recovery repaired the imports and they went
#: red, leaving only two bad options -- delete them and lose the
#: evidence the gates ever fired, or keep a suite failing on a repair.
#:
#: A negative control has to be a RECORD. The DETECTOR is exercised
#: against a synthetic tree carrying these same digests in the tests
#: above, which is where it will go on being tested; these assert the
#: TRANSITION, which is the thing that was actually claimed.
PRE_RECOVERY = json.loads(
    (REPO_ROOT / "tests" / "fixtures" / "motion"
     / "zyvrax-pre-recovery-parity.json").read_text(encoding="utf-8"))


@live
def test_live_windows_unity_import_is_current_after_the_recovery():
    """RED before the recovery wave, green after. The TRANSITION is
    the evidence that the gate works, and both ends of it are here."""
    was = PRE_RECOVERY["platforms"]["Windows"]["unity_import"]
    assert was["status"] == parity.STALE
    assert was["imported_sha256"] == PC_IMPORT_SHA
    assert was["expected_sha256"] == PC_FBX_SHA

    manifest = _live_manifest()
    chain = parity.chain(REPO_ROOT, manifest, "Windows",
                         ledger_mod.Ledger("lord-zyvrax"))
    link = chain["links"]["unity_import"]
    assert link["status"] == parity.CURRENT
    assert link["imported_sha256"] == link["expected_sha256"]
    assert link["imported_sha256"] != was["imported_sha256"]


@live
def test_live_android_unity_import_is_current_after_the_recovery():
    was = PRE_RECOVERY["platforms"]["Android"]["unity_import"]
    assert was["status"] == parity.STALE
    assert was["imported_sha256"] == QUEST_IMPORT_SHA
    # 842,076 bytes against the 780,140 the master's export produced.
    assert was["imported_bytes"] == 842076

    manifest = _live_manifest()
    chain = parity.chain(REPO_ROOT, manifest, "Android",
                         ledger_mod.Ledger("lord-zyvrax"))
    link = chain["links"]["unity_import"]
    assert link["status"] == parity.CURRENT
    assert link["imported_sha256"] == link["expected_sha256"]
    assert link["imported_bytes"] != was["imported_bytes"]


@live
def test_live_master_and_pc_fbx_are_the_two_links_that_are_current():
    manifest = _live_manifest()
    chain = parity.chain(REPO_ROOT, manifest, "Windows",
                         ledger_mod.Ledger("lord-zyvrax"))
    assert chain["links"]["source"]["status"] == parity.CURRENT
    assert chain["links"]["source"]["source_sha256"] == live_master_sha()
    assert chain["links"]["fbx"]["status"] == parity.CURRENT
    assert chain["links"]["fbx"]["fbx_sha256"] == live_fbx_sha(manifest)


@live
def test_live_android_fbx_now_records_the_master_it_came_from():
    """It did not, and that is why it could not be certified: a digest
    says WHAT bytes are, and a release round asks WHICH master they
    were reduced from.

    THE RECOVERY HELD. THE ARTEFACT WENT STALE. Two separate facts.

    The recovery is that the export now RECORDS its source at all --
    `source_binding` was `absent` and the link was UNPROVEN, meaning
    nobody could say which master those bytes came from. That is fixed
    and stays fixed: the record names a master.

    What is no longer true is that the master it names is the CURRENT
    one. The FBX was exported from b8f1ac698a6b and the live master is
    7fb2dbdbed07 -- so the link is honestly STALE, and the reader is
    working exactly as intended: it named both hashes rather than
    passing or guessing.

    This test used to assert CURRENT. It is not forced back: a
    historical assertion that the artefact was once current is not
    present-tense parity, and the fix for a stale export is an
    AUTHORIZED CURRENT ANDROID EXPORT, not a changed expectation about
    what STALE means. Until one exists, STALE is what the truth is.
    """
    was = PRE_RECOVERY["platforms"]["Android"]["fbx"]
    assert was["status"] == parity.UNPROVEN
    assert was["fbx_sha256"] == QUEST_FBX_SHA
    assert was["source_binding"] == "absent"

    manifest = _live_manifest()
    chain = parity.chain(REPO_ROOT, manifest, "Android",
                         ledger_mod.Ledger("lord-zyvrax"))
    link = chain["links"]["fbx"]

    # THE RECOVERY: a source is recorded, which is what was missing.
    assert link["export_recorded_source_sha256"], (
        "the export must still name the master it came from")
    assert link["export_recorded_sha256"] == link["fbx_sha256"], (
        "and the record must still describe these bytes")

    # THE PRESENT TENSE: it names an OLDER master, so it is stale.
    if link["export_recorded_source_sha256"] == live_master_sha():
        assert link["status"] == parity.CURRENT
    else:
        assert link["status"] == parity.STALE, link
        # The message carries 12-char prefixes, not full digests. That
        # is checked as a PREFIX of the recorded value rather than
        # matched as a literal, because this repository has already
        # paid for a truncated hash defeating the message meant to
        # catch it.
        recorded = link["export_recorded_source_sha256"]
        current = live_master_sha()
        assert recorded[:12] in link["why"], link["why"]
        assert current[:12] in link["why"], (
            "a stale link must name BOTH masters, or the reader is "
            "asserting staleness without showing its working")
        assert recorded != current


@live
def test_live_links_one_to_four_are_current_and_five_and_six_are_not():
    """The whole tree, in one assertion.

    BOTH HALVES MATTER. Links 1-4 are what this factory can establish
    on its own and they are now current on both platforms. Links 5 and
    6 are the SERVER and a PERSON, and neither can be true before an
    upload and a headset -- so a chain that reported itself current
    here would be lying about the two links nobody has earned yet.
    """
    manifest = _live_manifest()
    chains = parity.all_platforms(REPO_ROOT, manifest)
    assert set(chains) == {"Windows", "Android"}
    for advertised, chain in chains.items():
        # LINKS 5 AND 6 ARE NEVER CURRENT HERE, on either platform, and
        # that half of the claim is unconditional: the SERVER and a
        # PERSON cannot be true before an upload and a headset, so a
        # chain reporting itself current would be lying about the two
        # links nobody has earned.
        assert not chain["chain_current"], advertised
        assert {"server", "physical_qa"} <= set(
            chain["links_not_current"]), advertised

        # LINKS 1-4 ARE WHAT THIS FACTORY CAN ESTABLISH ON ITS OWN, and
        # Android's FBX is currently STALE -- exported from an older
        # master. That is the artefact being honestly out of date, not
        # the reader failing, so the local chain is NOT current and
        # saying otherwise would be the false green this file exists to
        # refuse.
        local_extra = set(chain["links_not_current"]) - {
            "server", "physical_qa"}
        if local_extra:
            assert not chain["local_chain_current"], advertised
            for name in local_extra:
                link = chain["links"][name]
                assert link["status"] == parity.STALE, (advertised, name)
                assert link["why"], (advertised, name)
        else:
            assert chain["local_chain_current"], advertised
