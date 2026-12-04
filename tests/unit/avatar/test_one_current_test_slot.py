"""ONE AVATAR, ONE CURRENT TEST SLOT -- and every way it must refuse.

Gary must never be asked to choose, wearing a headset, between two
things that both look like the avatar he asked for. The gate therefore
counts the Factory-owned local test artifacts that bind to the
requested avatar, and refuses `HUMAN_TEST_REFUSED` /
`AMBIGUOUS_TEST_AVATARS` when there is more than one.

WHY THIS FILE IS ADVERSARIAL. The invariant currently HOLDS on the real
machine -- one `lord-zyvrax.vrca`, 7,450,104 bytes, sha 293bcf8c...,
and Build & Test overwrites it in place. A check that has only ever
been seen to pass is indistinguishable from a check that does nothing,
so every refusal below is driven by a directory built to break exactly
one thing.

The tree fixture here is DELIBERATELY its own. `tests/unit/avatar` is
not an importable package, and a lane whose suite depends on another
file's private fixture is a lane that passes alone and fails in the
full tree.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from factory.avatar import humantest
from factory.avatar import ledger as ledger_mod
from factory.avatar import parity
from factory.gitenv import git_env

STANDING = {"checked": True, "standing": True, "problems": [],
            "root_y": 0.0, "height": 1.9, "mesh_min_y": -0.13,
            "mesh_max_y": 1.77, "hips_y": 1.047, "head_y": 1.545,
            "lowest_foot_y": 0.12, "foot_above_root": 0.12,
            "viewpoint_y": 1.6137,
            "viewpoint_fraction_of_height": 0.775}

BUNDLE_SHA = "c" * 64
BUNDLE_BYTES = 12
BUNDLE_BODY = b"TEST-BUNDLE\n"


def _write(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, (dict, list)):
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    else:
        path.write_bytes(data)


def _git_init(root: Path):
    subprocess.run(["git", "init", "-q", str(root)], capture_output=True,
                   timeout=60, check=True, env=git_env())
    done = subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=af-test",
         "-c", "user.email=af-test@localhost",
         "-c", "commit.gpgsign=false",
         "commit", "-q", "--allow-empty", "-m", "base"],
        capture_output=True, timeout=60, env=git_env())
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")


def _bind_reports(root, manifest, evidence):
    """Stamp every build/test report with the binding the current bridge
    writes (`bridge.record_binding`), so a fixture models a build run
    by today's factory rather than a legacy one."""
    from factory.avatar import manifest as manifest_mod
    for suffix, platform in (("", "pc"), ("-android", "android")):
        try:
            resolved = manifest_mod.for_platform(manifest, platform)
        except manifest_mod.ManifestError:
            continue
        for kind in ("build", "test"):
            path = Path(evidence) / f"{kind}{suffix}-report.json"
            if not path.is_file():
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            data["provenance_binding"] = parity.bind_candidate(
                root, resolved, manifest["avatar"]["id"], platform,
                bundle=data.get("bundle"))
            path.write_text(json.dumps(data, indent=2), encoding="utf-8")


@pytest.fixture
def slot(tmp_path):
    """The client's watched directory, holding exactly the one file
    Build & Test would have written."""
    directory = tmp_path / "Avatars"
    directory.mkdir(parents=True)
    (directory / "av.vrca").write_bytes(BUNDLE_BODY)
    return directory


@pytest.fixture
def tree(tmp_path, slot):
    """A complete, correct Windows-only avatar tree whose candidate
    bundle really is the file in the watched directory."""
    root = tmp_path / "repo"
    root.mkdir()
    _git_init(root)
    work = root / "builds" / "_work" / "av"
    project = root / "builds" / "_unity" / "av-avatar"
    assets = project / "Assets" / "AvatarFactory" / "av"
    evidence = root / "builds" / "_avatar" / "av"

    _write(work / "master.blend", b"MASTER-GENERATION-2")
    master_sha = parity.sha256_file(work / "master.blend")
    _write(work / "pc.fbx", b"PC-FBX-FROM-GENERATION-2")
    pc_fbx_sha = parity.sha256_file(work / "pc.fbx")

    _write(work / "CURRENT-MASTER.json", {
        "schema": "af-pc-master-pointer/2",
        "current": "builds/_work/av/master.blend",
        "current_sha256": master_sha,
        "promoted_utc": "2026-09-01T13:56:53Z"})
    _write(work / "pc-export.json", {
        "export": {"sha256": pc_fbx_sha},
        "source_blend": "builds/_work/av/master.blend",
        "source_sha256": master_sha})
    _write(assets / "Source" / "av.fbx", (work / "pc.fbx").read_bytes())

    asset = "Assets/AvatarFactory/av/Source/av.fbx"
    digest = parity.sha256_file(project / asset)
    _write(evidence / "assemble-report.json", {
        "result": "PASS",
        "generated_utc": "2026-09-01T23:27:04Z",
        "placement": STANDING,
        "pipeline_manager": {
            "present": True,
            "blueprint_id": "avtr_5f47e819-0000-0000-0000-0000"},
        "humanoid": {"animation_type": "Humanoid",
                     "skeleton_bones": 67, "mapped_count": 49,
                     "avatar_is_valid": True, "avatar_is_human": True,
                     "animator_is_human": True,
                     "built_from": "AvatarBuilder"},
        "sdk_alerts": {"platform": "StandaloneWindows64", "count": 1,
                       "blocking": 0, "alerts": []},
        "validation": {"performance": {"overall_rating": "Good",
                                       "performance_rank": "Good"}},
        "errors": [], "warnings": [],
        "import": {"digests": {asset: digest}}})

    # The candidate's bundle_path is the REAL file in the watched
    # directory, which is what anchors the slot measurement.
    for kind in ("build", "test"):
        _write(evidence / f"{kind}-report.json", {
            "result": "PASS",
            "generated_utc": "2026-09-02T00:08:11Z",
            "placement": STANDING,
            "scene": "Assets/AvatarFactory/av/av.unity",
            "bundle": {"path": str(slot / "av.vrca"),
                       "bytes": BUNDLE_BYTES,
                       "sha256": parity.sha256_file(slot / "av.vrca")}})

    manifest = {
        "manifest_version": "0.1.0",
        "avatar": {"id": "av", "name": "Av"},
        "unity": {"project": "builds/_unity/av-avatar",
                  "scene": "Assets/AvatarFactory/av/av.unity",
                  "prefab": "Assets/AvatarFactory/av/av.prefab",
                  "import_root": "Assets/AvatarFactory/av/Source"},
        "source_assets": {"fbx": "builds/_work/av/pc.fbx",
                          "fbx_as": "av.fbx", "textures": []},
        "platforms": ["Windows"],
        "publish": {"blueprint_id": "avtr_5f47e819-0000-0000-0000-0000"},
        "provenance": {
            "master_pointer": "builds/_work/av/CURRENT-MASTER.json",
            "export_record": "builds/_work/av/pc-export.json",
            "export_fbx_sha_pointer": "/export/sha256",
            "export_source_sha_pointer": "/source_sha256"},
    }
    _write(root / "manifests" / "av.json", manifest)

    led = ledger_mod.Ledger("av",
                            path=ledger_mod.ledger_path(root, "av"))
    led.append("generation_opened", generation=master_sha[:12],
               source_sha256=master_sha,
               intended_generation=master_sha[:12])
    led.write(root)
    _bind_reports(root, manifest, root / "builds" / "_avatar" / "av")
    return {"root": root, "manifest": manifest, "slot": slot,
            "generation": master_sha[:12]}


def _certify(tree, environment=humantest.LOCAL_BUILD_TEST, **kw):
    return humantest.certify(tree["root"], tree["manifest"], "Windows",
                             environment, "floor", **kw)


def _slot_of(tree, **kw):
    return _certify(tree, **kw)["test_slot"]


# --------------------------------------------------------------------
# The invariant holds today. Without this the refusals prove nothing.
# --------------------------------------------------------------------

def test_one_artifact_is_ready_and_the_slot_says_so(tree):
    verdict = _certify(tree)
    assert verdict["result"] == humantest.READY, verdict["refusals"]
    assert verdict["test_slot"]["verdict"] == humantest.ONE_CURRENT
    assert verdict["test_slot"]["count"] == 1


def test_the_survivor_is_bound_and_not_merely_counted(tree):
    """A count with nothing attached proves a file exists, which was
    never the question. The one survivor has to bind to the intended
    avatar, its generation, its sha, its build timestamp and the source
    it descends from."""
    block = _slot_of(tree)
    assert block["avatar_id"] == "av"
    assert block["artifact"]["name"] == "av.vrca"
    assert block["artifact"]["sha256"] == \
        parity.sha256_file(tree["slot"] / "av.vrca")
    assert block["generation"] == tree["generation"]
    assert block["built_utc"] == "2026-09-02T00:08:11Z"
    assert block["master"] == "builds/_work/av/master.blend"
    assert block["source_sha256"]


def test_the_receipt_carries_the_slot_so_a_result_can_bind_to_it(tree):
    receipt = _certify(tree)["receipt"]
    assert receipt["test_slot"]["verdict"] == humantest.ONE_CURRENT
    assert receipt["test_slot"]["schema"] == humantest.SLOT_SCHEMA


# --------------------------------------------------------------------
# Two of them. This is the whole point.
# --------------------------------------------------------------------

def test_a_second_artifact_for_the_same_avatar_refuses(tree):
    (tree["slot"] / "av-old.vrca").write_bytes(b"THE-STALE-ONE\n")
    verdict = _certify(tree)
    assert verdict["result"] == humantest.REFUSED
    block = verdict["test_slot"]
    assert block["verdict"] == humantest.AMBIGUOUS_TEST_AVATARS
    assert block["count"] == 2
    assert "av-old.vrca" in block["why"]


def test_the_refusal_is_not_spelled_not_ready(tree):
    """"Fix the chain" and "there are two of them" are different
    instructions. A refusal that arrives as NOT_READY sends somebody to
    rebuild an avatar that is already correct."""
    (tree["slot"] / "av_2.vrca").write_bytes(b"SECOND\n")
    verdict = _certify(tree)
    assert verdict["result"] == humantest.REFUSED
    assert verdict["result"] != humantest.NOT_READY


def test_an_ambiguous_slot_yields_no_test_instruction(tree):
    (tree["slot"] / "av-old.vrca").write_bytes(b"THE-STALE-ONE\n")
    assert _certify(tree)["test_instruction"] is None


def test_the_slot_refusal_is_listed_first_among_refusals(tree):
    """A person reading the top of the report has to see the reason
    they must not act, not the fourth bullet of a chain complaint."""
    (tree["slot"] / "av-old.vrca").write_bytes(b"THE-STALE-ONE\n")
    (tree["root"] / "builds" / "_work" / "av" / "master.blend").write_bytes(
        b"SOMETHING-ELSE-ENTIRELY")
    verdict = _certify(tree)
    assert verdict["result"] == humantest.REFUSED
    assert len(verdict["refusals"]) > 1
    assert verdict["refusals"][0].startswith(
        humantest.AMBIGUOUS_TEST_AVATARS)


# --------------------------------------------------------------------
# Whose file is it. Refusing on somebody else's is a gate that can
# never be satisfied, and it invites deleting their file to pass.
# --------------------------------------------------------------------

def test_a_third_party_test_avatar_is_never_counted(tree):
    (tree["slot"] / "somebody-elses-avatar.vrca").write_bytes(b"NOT OURS")
    verdict = _certify(tree)
    assert verdict["result"] == humantest.READY, verdict["refusals"]
    block = verdict["test_slot"]
    assert block["count"] == 1
    assert [row["name"] for row in block["foreign"]] == \
        ["somebody-elses-avatar.vrca"]


def test_another_factory_avatars_own_slot_is_a_neighbour(tree):
    """Two Factory avatars each holding ONE current test generation is
    the invariant satisfied twice, not violated once."""
    _write(tree["root"] / "manifests" / "other.json",
           {"avatar": {"id": "other"}})
    (tree["slot"] / "other.vrca").write_bytes(b"THE OTHER AVATAR")
    verdict = _certify(tree)
    assert verdict["result"] == humantest.READY, verdict["refusals"]
    block = verdict["test_slot"]
    assert block["count"] == 1
    assert [row["name"] for row in block["other_factory_avatars"]] == \
        ["other.vrca"]


def test_a_declared_avatar_that_starts_with_our_id_is_not_our_variant():
    """`kairo-quest` as a declared avatar is not `kairo`'s problem.
    Otherwise growing a second avatar makes the first permanently
    untestable."""
    assert humantest.belongs_to("kairo", "kairo", {"kairo"})
    assert not humantest.belongs_to("kairo-quest", "kairo",
                                    {"kairo", "kairo-quest"})
    assert humantest.belongs_to("kairo-quest", "kairo", {"kairo"})
    assert not humantest.belongs_to("kairos", "kairo", set())


# --------------------------------------------------------------------
# Zero, and the difference between "empty" and "not measured"
# --------------------------------------------------------------------

def test_an_anchored_empty_slot_refuses_a_local_test(tree):
    """A green build report and an absent bundle is exactly the pairing
    that sends a person to wear something else."""
    (tree["slot"] / "av.vrca").unlink()
    verdict = _certify(tree)
    assert verdict["result"] == humantest.REFUSED
    assert verdict["test_slot"]["verdict"] == \
        humantest.NO_LOCAL_TEST_ARTIFACT


def test_an_unanchored_empty_slot_never_manufactures_a_refusal(tmp_path,
                                                               tree):
    """When the directory was resolved by falling back to the machine
    default rather than from this candidate, an empty result says
    nothing about this candidate's slot.

    THIS IS THE REGRESSION GUARD for every other gate test in this
    repository: their fixtures record a RELATIVE bundle_path, so the
    slot is unanchored, and a gate that refused on that would turn a
    machine-independent unit suite into a test of whose laptop it ran
    on."""
    empty = tmp_path / "empty"
    empty.mkdir()
    block = humantest.local_test_slot(
        tree["root"], "av",
        {"bundle_path": "test.vrca", "bundle_sha256": BUNDLE_SHA},
        humantest.LOCAL_BUILD_TEST, avatars_dir=None,
        known_ids={"av"})
    assert block["anchor"] == "default"
    assert block["anchored"] is False
    assert block["verdict"] in (humantest.SLOT_NOT_ANCHORED,
                                humantest.SLOT_UNMEASURED,
                                humantest.ONE_CURRENT)
    assert block["verdict"] not in humantest.SLOT_REFUSALS


def test_a_live_server_test_does_not_require_a_local_artifact(tree):
    """The package VRChat serves is not on this disk. Demanding a local
    bundle to certify a server test is the local/server confusion this
    module exists to prevent."""
    (tree["slot"] / "av.vrca").unlink()
    block = humantest.local_test_slot(
        tree["root"], "av",
        {"bundle_path": str(tree["slot"] / "av.vrca")},
        humantest.LIVE_SERVER, known_ids={"av"})
    assert block["verdict"] not in humantest.SLOT_REFUSALS


def test_a_missing_directory_is_unmeasured_and_not_a_count_of_zero(
        tmp_path, tree):
    block = humantest.local_test_slot(
        tree["root"], "av", {"bundle_path": "x.vrca"},
        humantest.LOCAL_BUILD_TEST,
        avatars_dir=tmp_path / "does-not-exist", known_ids={"av"})
    assert block["verdict"] == humantest.SLOT_UNMEASURED
    assert block["verdict"] not in humantest.SLOT_REFUSALS
    assert block["limits"]


# --------------------------------------------------------------------
# One file, wrong bytes
# --------------------------------------------------------------------

def test_the_single_survivor_must_be_the_candidate_being_certified(tree):
    """Count one, and it is the wrong build. Counting would have passed
    it; binding does not."""
    (tree["slot"] / "av.vrca").write_bytes(b"A DIFFERENT BUILD ENTIRELY")
    verdict = _certify(tree)
    assert verdict["result"] == humantest.REFUSED
    assert verdict["test_slot"]["verdict"] == \
        humantest.STALE_TEST_ARTIFACT


def test_a_candidate_with_no_sha_is_bound_by_name_and_says_so(tree):
    block = humantest.local_test_slot(
        tree["root"], "av",
        {"bundle_path": str(tree["slot"] / "av.vrca")},
        humantest.LOCAL_BUILD_TEST, known_ids={"av"})
    assert block["verdict"] == humantest.ONE_CURRENT
    assert any("not by bytes" in limit for limit in block["limits"])


# --------------------------------------------------------------------
# The boundaries this check must never cross
# --------------------------------------------------------------------

def test_the_slot_check_reads_and_never_writes(tree):
    before = sorted(p.name for p in tree["slot"].iterdir())
    (tree["slot"] / "av-old.vrca").write_bytes(b"STALE")
    (tree["slot"] / "somebody-elses-avatar.vrca").write_bytes(b"NOT OURS")
    _certify(tree)
    after = sorted(p.name for p in tree["slot"].iterdir())
    assert after == sorted(before + ["av-old.vrca",
                                     "somebody-elses-avatar.vrca"])


def test_unmeasured_and_unanchored_are_not_refusals():
    """Stated as a property of the constants, so widening the refusal
    set to include "we could not tell" is a visible diff."""
    assert humantest.SLOT_UNMEASURED not in humantest.SLOT_REFUSALS
    assert humantest.SLOT_NOT_ANCHORED not in humantest.SLOT_REFUSALS
    assert set(humantest.SLOT_REFUSALS) == {
        humantest.AMBIGUOUS_TEST_AVATARS,
        humantest.STALE_TEST_ARTIFACT,
        humantest.NO_LOCAL_TEST_ARTIFACT}
