"""Staged recovery, end to end, through the real modules.

THE SHAPE-OF-THE-BUG TEST, run through the actual ledger, the actual
provenance checker and the actual release evaluator rather than
through stated chains:

    Windows at generation N-1, Android at N
      -> RELEASE_INCOMPLETE
      -> Windows named as the stale platform
      -> Windows still publishable

All three at once. Any two can be got by accident; the third is what
stops the safety system from becoming the thing that prevents the
repair.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.avatar import certify as certify_mod
from factory.avatar import ledger as ledger_mod
from factory.avatar import parity as parity_mod
from factory.avatar import release as release_mod
from factory.motion import store as store_mod


def _write(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, (dict, list)):
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    else:
        path.write_bytes(data)


@pytest.fixture
def staged(tmp_path):
    """An avatar mid-recovery: Android has migrated, Windows has not.

    Everything is real bytes and real records. The whole point is that
    the state machine reads the same evidence a live run would.
    """
    root = tmp_path
    work = root / "builds" / "_work" / "av"
    project = root / "builds" / "_unity" / "av-avatar"
    assets = project / "Assets" / "AvatarFactory" / "av"
    (project / "Assets").mkdir(parents=True)

    # GENERATION N-1, then N. Both masters exist; the pointer names N.
    old_master = work / "master-n1.blend"
    _write(old_master, b"MASTER-GENERATION-1")
    old_sha = parity_mod.sha256_file(old_master)

    master = work / "master.blend"
    _write(master, b"MASTER-GENERATION-2")
    sha = parity_mod.sha256_file(master)
    _write(work / "CURRENT-MASTER.json", {
        "current": "builds/_work/av/master.blend",
        "current_sha256": sha,
        "supersedes": "builds/_work/av/master-n1.blend",
        "supersedes_sha256": old_sha,
        "promoted_utc": "2026-09-01T13:56:53Z"})

    for name, body in (("pc.fbx", b"PC-FBX-FROM-N2"),
                       ("quest.fbx", b"QUEST-FBX-FROM-N2")):
        _write(work / name, body)
    _write(work / "pc-export.json", {
        "export": {"sha256": parity_mod.sha256_file(work / "pc.fbx")},
        "source_sha256": sha})
    _write(work / "quest-export.json", {
        "export": {"sha256":
                   parity_mod.sha256_file(work / "quest.fbx")},
        "source_sha256": sha})

    # BOTH platforms have imported the current FBX and been built. The
    # difference between them is entirely on the SERVER.
    _write(assets / "Source" / "av.fbx",
           (work / "pc.fbx").read_bytes())
    _write(assets / "SourceQuest" / "av-quest.fbx",
           (work / "quest.fbx").read_bytes())

    evidence = root / "builds" / "_avatar" / "av"
    for suffix, import_root, name in (
            ("", "Assets/AvatarFactory/av/Source", "av.fbx"),
            ("-android", "Assets/AvatarFactory/av/SourceQuest",
             "av-quest.fbx")):
        asset = f"{import_root}/{name}"
        digest = parity_mod.sha256_file(
            project / import_root / name)
        _write(evidence / f"assemble{suffix}-report.json", {
            "result": "PASS",
            "generated_utc": "2026-09-01T14:00:00Z",
            # A build that is CURRENT is a build that stands on the
            # floor. Link 4 asks this since the pre-human-test wave,
            # because a green chain over a sunk avatar is what shipped.
            "placement": {"checked": True, "standing": True,
                          "problems": [], "root_y": 0.0,
                          "height": 1.9, "hips_y": 1.047,
                          "head_y": 1.545, "lowest_foot_y": 0.12,
                          "foot_above_root": 0.12,
                          "viewpoint_y": 1.6137,
                          "viewpoint_fraction_of_height": 0.775},
            "import": {"fbx_asset": asset,
                       "digests": {asset: digest}}})
        _write(evidence / f"build{suffix}-report.json", {
            "result": "PASS",
            "bundle": {"path": f"x{suffix}.vrca", "bytes": 12,
                       "sha256": ("a" if not suffix else "b") * 64}})

    manifest = {
        "avatar": {"id": "av"},
        "unity": {"project": "builds/_unity/av-avatar",
                  "import_root": "Assets/AvatarFactory/av/Source"},
        "source_assets": {"fbx": "builds/_work/av/pc.fbx",
                          "fbx_as": "av.fbx", "textures": []},
        "platforms": ["Windows", "Android"],
        "provenance": {
            "master_pointer": "builds/_work/av/CURRENT-MASTER.json",
            "export_record": "builds/_work/av/pc-export.json",
            "export_fbx_sha_pointer": "/export/sha256",
            "export_source_sha_pointer": "/source_sha256"},
        "platform_builds": {"android": {
            "unity": {"import_root":
                      "Assets/AvatarFactory/av/SourceQuest"},
            "source_assets": {"fbx": "builds/_work/av/quest.fbx",
                              "fbx_as": "av-quest.fbx",
                              "textures": []},
            "mobile": {"shader": "VRChat/Mobile/Toon Standard",
                       "performance_target": "good"},
            "provenance": {
                "export_record": "builds/_work/av/quest-export.json"}}},
    }

    old_generation = ledger_mod.generation_id(old_sha)
    generation = ledger_mod.generation_id(sha)

    # THE LEDGER, as a staged recovery actually writes it.
    led = ledger_mod.Ledger("av")
    led.append("generation_opened", generation=old_generation,
               source_sha256=old_sha)
    led.append("platform_uploaded", platform="Windows",
               generation=old_generation,
               upload_started_utc="2026-09-01T02:22:45Z")
    led.append("platform_server_confirmed", platform="Windows",
               generation=old_generation,
               server_binding=ledger_mod.TIMESTAMP_CORRELATION)
    led.append("generation_opened", generation=generation,
               source_sha256=sha)
    led.append("platform_uploaded", platform="Android",
               generation=generation,
               upload_started_utc="2026-09-01T08:55:00Z")
    led.append("platform_server_confirmed", platform="Android",
               generation=generation,
               server_binding=ledger_mod.TIMESTAMP_CORRELATION)
    led.write(root)

    # VRChat's own record: one package per platform, created at the
    # times the two uploads were started.
    _write(evidence / "verify-report.json", {
        "schema": "af-avatar-verify/1",
        "generated_utc": "2026-09-01T09:33:47Z",
        "vrchat_record": {"unity_packages": [
            {"platform": "standalonewindows", "unity_version": "x",
             "has_asset": True, "id": "pkg_w", "asset_version": 1,
             "created_at": "2026-09-01 02:22:50Z",
             "unity_sort_number": 1, "variant": "standard"},
            {"platform": "android", "unity_version": "x",
             "has_asset": True, "id": "pkg_a", "asset_version": 14,
             "created_at": "2026-09-01 08:55:04Z",
             "unity_sort_number": 1, "variant": "standard"}]}})

    # A green Motion Certificate for the master and for each platform.
    for artifact in ("master", "Windows", "Android"):
        store_mod.write(root, {
            "avatar_id": "av", "artifact": artifact,
            "generation": generation,
            "certificate_sha256": f"{artifact[:1].lower()}" * 64,
            "certificate_id": f"av:{artifact}:{generation}",
            "motion_fingerprint": "f" * 64,
            "result": "MOTION_CERTIFIED", "satisfied": True,
            "required_failed": [], "required_unmeasured": [],
            "at_utc": "2026-09-01T14:30:00Z"})

    return {"root": root, "manifest": manifest,
            "generation": generation,
            "old_generation": old_generation}


def _verdict(staged):
    return certify_mod.certify_release(staged["root"],
                                       staged["manifest"])


def test_the_two_platforms_are_at_different_generations(staged):
    """The premise, measured rather than assumed."""
    chains = parity_mod.all_platforms(
        staged["root"], staged["manifest"],
        ledger_mod.Ledger.load(staged["root"], "av"))
    assert chains["Windows"]["generation"] == staged["old_generation"]
    assert chains["Android"]["generation"] == staged["generation"]
    # Both LOCAL chains are current: the difference is on the server.
    assert chains["Windows"]["local_chain_current"] is True
    assert chains["Android"]["local_chain_current"] is True


def test_leg_one_mixed_generations_fail_release_certification(staged):
    verdict = _verdict(staged)
    assert verdict["result"] == release_mod.RELEASE_INCOMPLETE


def test_leg_two_the_stale_platform_is_named(staged):
    verdict = _verdict(staged)
    assert verdict["stale_platforms"] == ["Windows"]
    assert verdict["platforms"]["Windows"]["state"] == \
        release_mod.PLATFORM_STALE
    assert verdict["intended_generation"] == staged["generation"]
    assert any("stale platform" in line
               for line in verdict["refusals"])


def test_leg_three_the_stale_platform_may_still_be_recovered(staged):
    """THE ONE THAT MATTERS MOST. A stale platform is a platform that
    needs republishing, so being stale must never be a reason to
    refuse the republish."""
    verdict = _verdict(staged)
    assert "Windows" in verdict["recovery"]["may_publish"]
    assert verdict["recovery"]["may_not_publish"] == {}


def test_the_advanced_platform_is_not_invalidated_by_the_stale_one(
        staged):
    """A staged wave advances one platform at a time. The one that
    just advanced must not be dragged back by the one that has not."""
    verdict = _verdict(staged)
    android = verdict["platforms"]["Android"]
    assert android["stale"] is False
    assert android["blocked"] is False
    assert android["at_intended_generation"] is True


def test_the_server_binding_is_timestamp_correlation_throughout(
        staged):
    """VRChat exposes no bundle hash. The whole staged-recovery
    verdict rests on time correlation against this factory's own
    append-only ledger, and it says so rather than implying more."""
    verdict = _verdict(staged)
    assert "timestamp correlation" in verdict["server_binding_note"]
    assert "NOT a content hash" in verdict["server_binding_note"]

    chains = parity_mod.all_platforms(
        staged["root"], staged["manifest"],
        ledger_mod.Ledger.load(staged["root"], "av"))
    for chain in chains.values():
        assert chain["server_binding"] == \
            ledger_mod.TIMESTAMP_CORRELATION


def test_recovering_windows_makes_the_release_certifiable(staged):
    """The other half of every control: it must be able to go green.

    A gate that can only ever be red is indistinguishable from a gate
    that is broken.
    """
    led = ledger_mod.Ledger.load(staged["root"], "av")
    led.append("platform_uploaded", platform="Windows",
               generation=staged["generation"],
               upload_started_utc="2026-09-01T15:00:00Z")
    led.append("platform_server_confirmed", platform="Windows",
               generation=staged["generation"],
               server_binding=ledger_mod.TIMESTAMP_CORRELATION)
    led.write(staged["root"])

    evidence = (staged["root"] / "builds" / "_avatar" / "av")
    report = json.loads(
        (evidence / "verify-report.json").read_text(encoding="utf-8"))
    for package in report["vrchat_record"]["unity_packages"]:
        if package["platform"] == "standalonewindows":
            package["created_at"] = "2026-09-01 15:00:03Z"
            package["asset_version"] = 15
    _write(evidence / "verify-report.json", report)

    outcomes = {"arm.lateral": {"reach_over_eye_height": 0.42}}
    for artifact in ("master", "Windows", "Android"):
        _write(certify_mod.motion_evidence_dir(
            staged["root"], "av", artifact) / "outcomes.json",
            outcomes)

    for advertised in ("Windows", "Android"):
        record = certify_mod.attest(
            staged["root"], staged["manifest"], advertised,
            worn=True, recorded_by="Gary",
            notes="worn; arms tracked, floor correct")
        assert record["recorded"] is True, record["refusals"]

    verdict = _verdict(staged)
    assert verdict["result"] == release_mod.RELEASE_CERTIFIED, \
        verdict["refusals"]
    assert verdict["stale_platforms"] == []
