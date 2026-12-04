"""The PRE-HUMAN-TEST CERTIFICATION GATE, and every way it must refuse.

WHY THIS FILE IS ADVERSARIAL RATHER THAN CONFIRMATORY. A gate that has
only ever been seen to pass is indistinguishable from a gate that does
nothing. So every test here builds a tree with exactly one thing wrong
with it and asserts `HUMAN_TEST_NOT_READY` for that reason -- and the
tree is otherwise good, so a gate that refused everything would fail
`test_a_complete_tree_is_ready` and be caught too.

The defect this encodes: Gary put on a headset and wore a Windows
package that was the FIRST upload ever made, seven hours older than
the viewpoint fix, while every local report was green. Nothing
compared the thing under test with the thing being certified. These
are the comparisons.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from factory.avatar import humantest
from factory.gitenv import git_env
from factory.avatar import ledger as ledger_mod
from factory.avatar import localtest
from factory.avatar import parity

REPO_ROOT = Path(__file__).resolve().parents[3]


def _write(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, (dict, list)):
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    else:
        path.write_bytes(data)


STANDING = {"checked": True, "standing": True, "problems": [],
            "root_y": 0.0, "height": 1.9, "mesh_min_y": -0.13,
            "mesh_max_y": 1.77, "hips_y": 1.047, "head_y": 1.545,
            "lowest_foot_y": 0.12, "foot_above_root": 0.12,
            "viewpoint_y": 1.6137,
            "viewpoint_fraction_of_height": 0.775}

#: The real viewpoint that put a real person under a real floor.
SUNK = dict(STANDING, standing=False, viewpoint_y=-0.106327,
            viewpoint_fraction_of_height=-0.056,
            problems=["the viewpoint sits at -0.056 of the avatar's "
                      "height"])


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


def _git_init(root: Path):
    """A repository with one commit, so HEAD resolves.

    Identity is passed with `-c` rather than written to a config,
    because a test must not depend on -- or alter -- whoever is
    running it.
    """
    def run(*args):
        done = subprocess.run(
            ["git", "-C", str(root),
             "-c", "user.name=af-test",
             "-c", "user.email=af-test@localhost",
             "-c", "commit.gpgsign=false", *args],
            capture_output=True, timeout=60, env=git_env())
        assert done.returncode == 0, done.stderr.decode(
            "utf-8", "replace")

    subprocess.run(["git", "init", "-q", str(root)],
                   capture_output=True, timeout=60, check=True,
                   env=git_env())
    run("commit", "-q", "--allow-empty", "-m", "base")


@pytest.fixture
def tree(tmp_path):
    """A miniature avatar tree that is COMPLETE and correct.

    Each test then breaks exactly one thing.
    """
    root = tmp_path
    # A REAL REPOSITORY, because a candidate that cannot be tied to a
    # SHA is exactly the ambiguous candidate this gate rejects. Testing
    # against a non-repo would exercise the refusal path and never the
    # real one.
    _git_init(root)
    work = root / "builds" / "_work" / "av"
    project = root / "builds" / "_unity" / "av-avatar"
    assets = project / "Assets" / "AvatarFactory" / "av"
    evidence = root / "builds" / "_avatar" / "av"

    _write(work / "master.blend", b"MASTER-GENERATION-2")
    master_sha = parity.sha256_file(work / "master.blend")
    _write(work / "pc.fbx", b"PC-FBX-FROM-GENERATION-2")
    pc_fbx_sha = parity.sha256_file(work / "pc.fbx")
    _write(work / "quest.fbx", b"QUEST-FBX-FROM-GENERATION-2")
    quest_fbx_sha = parity.sha256_file(work / "quest.fbx")

    _write(work / "CURRENT-MASTER.json", {
        "schema": "af-pc-master-pointer/2",
        "current": "builds/_work/av/master.blend",
        "current_sha256": master_sha,
        "promoted_utc": "2026-09-01T13:56:53Z",
        "still_open": {"min_reach": "the arms are short; a later wave"}})
    _write(work / "pc-export.json", {
        "export": {"sha256": pc_fbx_sha},
        "source_blend": "builds/_work/av/master.blend",
        "source_sha256": master_sha})
    _write(work / "quest-export.json", {
        "sha256": quest_fbx_sha,
        "source_sha256": master_sha})

    # Imports match their exports exactly.
    _write(assets / "Source" / "av.fbx",
           (work / "pc.fbx").read_bytes())
    _write(assets / "SourceQuest" / "av-quest.fbx",
           (work / "quest.fbx").read_bytes())
    # Each import carries its Humanoid reference pose (the importer .meta): the gate reads the hands' side and palm direction from it for the hands and motion scopes.
    from tests.unit.limbs.test_reference_pose_audit import _meta as _reference_meta, _world as _reference_world
    for folder, name in (("Source", "av.fbx"), ("SourceQuest", "av-quest.fbx")):
        _write(assets / folder / (name + ".meta"), _reference_meta(_reference_world()).encode("utf-8"))

    for suffix, import_root, name in (
            ("", "Assets/AvatarFactory/av/Source", "av.fbx"),
            ("-android", "Assets/AvatarFactory/av/SourceQuest",
             "av-quest.fbx")):
        asset = f"{import_root}/{name}"
        digest = parity.sha256_file(project / import_root / name)
        _write(evidence / f"assemble{suffix}-report.json", {
            "result": "PASS",
            "generated_utc": "2026-09-01T23:27:04Z",
            "placement": STANDING,
            "pipeline_manager": {
                "present": True,
                "blueprint_id": "avtr_5f47e819-0000-0000-0000-0000"},
            "humanoid": {"animation_type": "Humanoid",
                         "skeleton_bones": 67, "mapped_count": 49,
                         "avatar_is_valid": True,
                         "avatar_is_human": True,
                         "animator_is_human": True,
                         "built_from": "AvatarBuilder"},
            "sdk_alerts": {"platform": "StandaloneWindows64",
                           "count": 1, "blocking": 0, "alerts": []},
            "validation": {"performance": {
                "overall_rating": "Good",
                "performance_rank": "Good",
                "scored_against": "Windows thresholds",
                "measured": {"polyCount": 58514, "boneCount": 59}}},
            "errors": [], "warnings": [],
            "import": {"digests": {asset: digest}}})
        # BOTH kinds of candidate. `build` produces bytes that load
        # nowhere; `test` is what reaches the client.
        for kind, sha in (("build", "a"), ("test", "c")):
            _write(evidence / f"{kind}{suffix}-report.json", {
                "result": "PASS",
                "generated_utc": "2026-09-02T00:08:11Z",
                "placement": STANDING,
                "scene": f"Assets/AvatarFactory/av/av{suffix}.unity",
                "bundle": {"path": f"{kind}{suffix}.vrca",
                           "bytes": 12,
                           "sha256": sha * 64}})

    manifest = {
        "manifest_version": "0.1.0",
        "avatar": {"id": "av", "name": "Av"},
        "unity": {"project": "builds/_unity/av-avatar",
                  "scene": "Assets/AvatarFactory/av/av.unity",
                  "prefab": "Assets/AvatarFactory/av/av.prefab",
                  "import_root": "Assets/AvatarFactory/av/Source"},
        "source_assets": {"fbx": "builds/_work/av/pc.fbx",
                          "fbx_as": "av.fbx", "textures": []},
        "platforms": ["Windows", "Android"],
        "publish": {
            "blueprint_id": "avtr_5f47e819-0000-0000-0000-0000"},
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
            "provenance": {
                "export_record": "builds/_work/av/quest-export.json",
                "export_fbx_sha_pointer": "/sha256",
                "export_source_sha_pointer": "/source_sha256"}}},
    }
    _write(root / "manifests" / "av.json", manifest)

    led = ledger_mod.Ledger("av",
                            path=ledger_mod.ledger_path(root, "av"))
    led.append("generation_opened", generation=master_sha[:12],
               source_sha256=master_sha,
               intended_generation=master_sha[:12])
    led.write(root)
    _bind_reports(root, manifest, evidence)
    return {"root": root, "manifest": manifest, "evidence": evidence,
            "assets": assets, "work": work, "project": project,
            "generation": master_sha[:12]}


def _certify(tree, platform="Windows",
             environment=humantest.LOCAL_BUILD_TEST,
             feature="floor"):
    return humantest.certify(tree["root"], tree["manifest"], platform,
                             environment, feature)


def _refusal_text(verdict):
    return " | ".join(verdict["refusals"])


# --------------------------------------------------------------------
# The gate can pass. Without this the rest proves nothing.
# --------------------------------------------------------------------

def test_a_complete_tree_is_ready(tree):
    verdict = _certify(tree)
    assert verdict["result"] == humantest.READY, verdict["refusals"]
    assert verdict["candidate_id"].startswith("av:Windows:"
                                              "LOCAL_BUILD_TEST:")


def test_ready_carries_an_exact_test_instruction(tree):
    """"Try the avatar" is the instruction that cannot be checked
    afterwards."""
    instruction = _certify(tree)["test_instruction"]
    assert instruction["wear"] == "LOCAL SDK TEST AVATAR"
    where = instruction["where_to_find_it"]
    assert "test avatars" in where.lower()
    # The wrong entry was picked four times because a PUBLISHED avatar of
    # the same name sits in the ordinary list. The instruction must warn.
    assert "published" in where.lower()
    assert "not the ordinary avatar list" in where.lower()
    # Hot-swap state is reported, and is never a prerequisite.
    live = instruction.get("live_update")
    assert live is not None
    assert live["is_certification_prerequisite"] is False
    assert instruction["platform"] == "Windows"
    assert instruction["pass_is"] and instruction["fail_is"]
    assert instruction["bundle_sha256"] == "c" * 64
    assert any("QUIT VRChat" in step for step in instruction["collect"])


# --------------------------------------------------------------------
# 1. source / export generations mismatch
# --------------------------------------------------------------------

def test_refuses_when_the_export_came_from_another_master(tree):
    record = tree["work"] / "pc-export.json"
    data = json.loads(record.read_text(encoding="utf-8"))
    data["source_sha256"] = "9" * 64
    _write(record, data)
    verdict = _certify(tree)
    assert verdict["result"] == humantest.NOT_READY
    assert "link fbx is STALE" in _refusal_text(verdict)


# --------------------------------------------------------------------
# 2. a stale Unity import
# --------------------------------------------------------------------

def test_refuses_on_a_stale_unity_import(tree):
    _write(tree["assets"] / "Source" / "av.fbx", b"AN-OLDER-EXPORT")
    verdict = _certify(tree)
    assert verdict["result"] == humantest.NOT_READY
    assert "link unity_import is STALE" in _refusal_text(verdict)


# --------------------------------------------------------------------
# 3. a build that predates the source it claims
# --------------------------------------------------------------------

def test_refuses_when_the_candidate_predates_the_master(tree):
    """THE EXACT SHAPE OF THE DEFECT. The Windows package was built at
    02:22 and the master it was supposed to carry was promoted at
    13:56. A build cannot carry a generation that did not yet exist.
    """
    report = tree["evidence"] / "test-report.json"
    data = json.loads(report.read_text(encoding="utf-8"))
    data["generated_utc"] = "2026-09-01T02:22:51Z"
    _write(report, data)
    verdict = _certify(tree)
    assert verdict["result"] == humantest.NOT_READY
    assert "did not yet exist" in _refusal_text(verdict)


# --------------------------------------------------------------------
# 4. an ambiguous platform
# --------------------------------------------------------------------

def test_refuses_a_platform_this_avatar_does_not_advertise(tree):
    with pytest.raises(humantest.HumanTestError) as exc:
        _certify(tree, platform="iOS")
    assert "not an advertised platform" in str(exc.value)


def test_refuses_an_unnamed_environment(tree):
    with pytest.raises(humantest.HumanTestError) as exc:
        humantest.certify(tree["root"], tree["manifest"], "Windows",
                          "whatever", "floor")
    assert "not an environment" in str(exc.value)


def test_every_receipt_names_exactly_one_platform(tree):
    """Windows and Android are never pooled. The receipt names one,
    and reports the other's state without borrowing it."""
    verdict = _certify(tree, platform="Windows")
    receipt = verdict["receipt"]
    assert receipt["platform"]["advertised"] == "Windows"
    assert receipt["platform"]["vrchat_platform"] == "standalonewindows"
    parity_block = receipt["platform_parity"]["platforms"]
    assert set(parity_block) == {"Windows", "Android"}


# --------------------------------------------------------------------
# 5. the wrong avatar id
# --------------------------------------------------------------------

def test_the_receipt_carries_the_blueprint_id_being_tested(tree):
    receipt = _certify(tree)["receipt"]
    assert receipt["identity"]["blueprint_id"] == \
        "avtr_5f47e819-0000-0000-0000-0000"
    assert receipt["identity"]["environment"] == \
        humantest.LOCAL_BUILD_TEST


# --------------------------------------------------------------------
# 6. floor placement failed or unmeasured
# --------------------------------------------------------------------

def test_refuses_when_the_candidate_is_under_the_floor(tree):
    report = tree["evidence"] / "test-report.json"
    data = json.loads(report.read_text(encoding="utf-8"))
    data["placement"] = SUNK
    _write(report, data)
    verdict = _certify(tree)
    assert verdict["result"] == humantest.NOT_READY
    assert "placement FAILED for the built candidate" in \
        _refusal_text(verdict)


def test_refuses_when_placement_was_never_measured(tree):
    report = tree["evidence"] / "test-report.json"
    data = json.loads(report.read_text(encoding="utf-8"))
    del data["placement"]
    _write(report, data)
    verdict = _certify(tree)
    assert verdict["result"] == humantest.NOT_READY
    assert "UNMEASURED" in _refusal_text(verdict)


def test_the_scene_and_the_candidate_are_measured_separately(tree):
    """They are different artefacts. A candidate built before the
    scene was corrected passes one and fails the other, and that is
    the whole reason both are read."""
    report = tree["evidence"] / "assemble-report.json"
    data = json.loads(report.read_text(encoding="utf-8"))
    data["placement"] = SUNK
    _write(report, data)
    verdict = _certify(tree)
    assert verdict["result"] == humantest.NOT_READY
    assert "the assembled scene" in _refusal_text(verdict)


# --------------------------------------------------------------------
# 7. blocking SDK failures
# --------------------------------------------------------------------

def test_refuses_on_a_blocking_sdk_finding(tree):
    report = tree["evidence"] / "assemble-report.json"
    data = json.loads(report.read_text(encoding="utf-8"))
    data["sdk_alerts"]["blocking"] = 2
    _write(report, data)
    verdict = _certify(tree)
    assert verdict["result"] == humantest.NOT_READY
    assert "BLOCKING" in _refusal_text(verdict)


def test_refuses_when_the_humanoid_avatar_is_not_valid(tree):
    report = tree["evidence"] / "assemble-report.json"
    data = json.loads(report.read_text(encoding="utf-8"))
    data["humanoid"]["avatar_is_valid"] = False
    _write(report, data)
    verdict = _certify(tree)
    assert verdict["result"] == humantest.NOT_READY
    assert "humanoid Avatar is not valid" in _refusal_text(verdict)


# --------------------------------------------------------------------
# 8. a stale server, when the LIVE avatar is what would be worn
# --------------------------------------------------------------------

def test_refuses_a_live_server_test_when_link_5_is_not_current(tree):
    """THE ONE THAT WOULD HAVE STOPPED THE WHOLE DEFECT.

    Nothing binds the live package to a generation, so nobody may be
    sent to wear it.
    """
    verdict = _certify(tree, environment=humantest.LIVE_SERVER)
    assert verdict["result"] == humantest.NOT_READY
    text = _refusal_text(verdict)
    assert "link server is" in text
    assert "LOCAL_BUILD_TEST" in text, (
        "the refusal must name the path that IS available, or it is "
        "just a dead end")


def test_a_local_test_is_ready_while_the_server_is_unproven(tree):
    """The anti-deadlock line. A stale server is the reason to test
    locally, so it must never block the local test."""
    local = _certify(tree, environment=humantest.LOCAL_BUILD_TEST)
    assert local["result"] == humantest.READY
    # Reported as it is, and never borrowed. ABSENT here because this
    # tree has never asked VRChat anything; UNPROVEN on the live tree,
    # where a presence-only report exists. Both are "not current", and
    # neither may block the local path.
    assert local["receipt"]["server"]["status"] not in parity.SATISFIED
    assert local["receipt"]["physical_qa"]["status"] == parity.ABSENT


# --------------------------------------------------------------------
# 9. `build` is not `Build & Test`
# --------------------------------------------------------------------

def test_refuses_a_local_test_when_only_build_ran(tree):
    """`build` produces the same bytes and loads them nowhere. Sending
    a person to look for a Test Avatars entry that was never created
    wastes a physical test."""
    (tree["evidence"] / "test-report.json").unlink()
    verdict = _certify(tree)
    assert verdict["result"] == humantest.NOT_READY
    assert "loads it nowhere" in _refusal_text(verdict)


# --------------------------------------------------------------------
# 10. the candidate receipt
# --------------------------------------------------------------------

#: A LOCAL physical result now requires proof of which avatar was worn.
#: These fixtures supply that proof explicitly, because the point of the
#: check is that ABSENCE of proof refuses -- see
#: test_a_local_result_without_client_evidence_is_refused below, which
#: is the same call with this omitted.
def _worn_locally():
    return {"verdict": localtest.LOCAL_TEST_CURRENT,
            "why": "fixture: the local candidate was observed loaded"}


def test_a_result_without_a_receipt_is_refused(tree):
    record = humantest.record_result(
        tree["root"], tree["manifest"], "av:Windows:LOCAL:nope",
        passed=True)
    assert record["recorded"] is False
    assert "no candidate receipt" in record["refusals"][0]


def test_a_result_binds_to_the_exact_candidate(tree):
    verdict = _certify(tree)
    humantest.write_receipt(tree["root"], verdict["receipt"])
    record = humantest.record_result(
        tree["root"], tree["manifest"], verdict["candidate_id"],
        passed=True, recorded_by="Gary", local_test=_worn_locally())
    assert record["recorded"] is True
    assert record["candidate_sha256"] == verdict["candidate_sha256"]
    assert record["environment"] == humantest.LOCAL_BUILD_TEST


def test_the_receipt_hash_changes_when_the_candidate_changes(tree):
    """This is what makes a physical result unable to drift onto a
    newer build: the newer build has a different receipt."""
    first = _certify(tree)["candidate_sha256"]
    report = tree["evidence"] / "test-report.json"
    data = json.loads(report.read_text(encoding="utf-8"))
    data["bundle"]["sha256"] = "d" * 64
    _write(report, data)
    assert _certify(tree)["candidate_sha256"] != first


# --------------------------------------------------------------------
# 11. a local result is NOT link 6
# --------------------------------------------------------------------

def test_a_local_physical_pass_does_not_satisfy_link_6(tree):
    """PHYSICAL QA certifies what VRChat serves. A person wearing a
    bundle on their own machine has certified that bundle, and the
    factory must not launder it into a claim about the server."""
    verdict = _certify(tree)
    humantest.write_receipt(tree["root"], verdict["receipt"])
    record = humantest.record_result(
        tree["root"], tree["manifest"], verdict["candidate_id"],
        passed=True, recorded_by="Gary", local_test=_worn_locally())
    assert record["satisfies_link_6"] is False

    chain = parity.chain(tree["root"], tree["manifest"], "Windows",
                         ledger_mod.Ledger.load(tree["root"], "av"))
    assert chain["links"]["physical_qa"]["status"] == parity.ABSENT


def test_an_attestation_of_the_live_avatar_is_environment_stamped(
        tree):
    """`attest` has always required link 5, so what it records is by
    construction the LIVE package. Stamping it is what stops a local
    row ever being counted as one."""
    led = ledger_mod.Ledger.load(tree["root"], "av")
    led.append("platform_attested", platform="Windows",
               generation=tree["generation"],
               environment="LIVE_SERVER")
    assert led.attestation("Windows", tree["generation"],
                           environment="LIVE_SERVER") is not None
    assert led.attestation("Windows", tree["generation"],
                           environment="LOCAL_BUILD_TEST") is None


# --------------------------------------------------------------------
# 12. physical QA belonging to an older candidate
# --------------------------------------------------------------------

def test_an_older_generations_attestation_is_reported_as_superseded(
        tree):
    """A successful human test of one generation must NEVER apply to a
    newer one."""
    led = ledger_mod.Ledger.load(tree["root"], "av")
    led.append("platform_attested", platform="Windows",
               generation="000000000000",
               environment=humantest.LOCAL_BUILD_TEST)
    led.write(tree["root"])
    physical = _certify(tree)["receipt"]["physical_qa"]
    assert physical["status"] == parity.ABSENT
    assert len(physical["superseded_attestations"]) == 1


# --------------------------------------------------------------------
# 13. feature scope: known defects are listed, never hidden, and a
#     motion gate that is red does not block an unrelated test
# --------------------------------------------------------------------

def test_known_defects_are_always_printed(tree):
    """So a known open defect is never mistaken for a regression in
    the thing being tested."""
    defects = _certify(tree)["known_defects"]
    assert any(row["defect"] == "source:min_reach" for row in defects)
    assert _certify(tree)["test_instruction"]["ignore"]


def test_a_release_scope_requires_the_whole_chain(tree):
    """A floor diagnostic is not a release, and the difference is
    enforced rather than described."""
    verdict = _certify(tree, feature="release")
    assert verdict["result"] == humantest.NOT_READY
    assert "release scope requires link server" in _refusal_text(
        verdict)


def test_a_red_motion_gate_blocks_motion_but_not_floor(tree):
    """Zyvrax has five RED arm-reach gates that are known, open and
    deliberately out of scope for a floor test. Blocking the floor on
    them would be a gate satisfiable only by fixing something else."""
    assert humantest.FEATURES["floor"]["requires_motion_green"] is False
    assert humantest.FEATURES["motion"]["requires_motion_green"] is True
    assert humantest.FEATURES["release"]["requires_motion_green"] is True
    motion = _certify(tree, feature="motion")
    assert motion["result"] == humantest.NOT_READY
    assert "Motion Certificate" in _refusal_text(motion)
    assert _certify(tree, feature="floor")["result"] == humantest.READY


# --------------------------------------------------------------------
# 14. the repository state travels with the candidate
# --------------------------------------------------------------------

def test_the_receipt_records_the_repository_state(tree):
    repo = _certify(tree)["receipt"]["repo"]
    assert repo["head_sha"] and len(repo["head_sha"]) == 40
    assert repo["branch"]
    assert isinstance(repo["clean"], bool)
    assert isinstance(repo["uncommitted"], list)


# --------------------------------------------------------------------
# 15. the CLI reaches all of it
# --------------------------------------------------------------------

def test_the_policy_is_written_where_the_next_session_will_read_it():
    """PERSISTENCE. This gate must not depend on anyone remembering
    to paste an instruction. CLAUDE.md is loaded into every session in
    this repository, so the rule lives there and points at the policy
    and the module that enforces it."""
    claude = (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    assert "human-test" in claude
    assert "HUMAN_TEST_READY" in claude
    assert "docs/PRE-HUMAN-TEST-GATE.md" in claude
    assert (REPO_ROOT / "docs"
            / "PRE-HUMAN-TEST-GATE.md").is_file()

    command = (REPO_ROOT / "af-avatar.cmd").read_text(encoding="utf-8")
    assert "PRE-HUMAN-TEST CERTIFICATION GATE" in command
    assert "human-test-result" in command


def test_the_cli_exposes_the_gate_and_the_verify_verb():
    """`verify` existed in the bridge's verb map for the whole life of
    the defect and no subcommand ever called it, so the one question
    that decides link 5 could not be asked."""
    from factory.avatar import cli as cli_mod

    with pytest.raises(SystemExit):
        cli_mod.main(["--repo-root", str(REPO_ROOT), "nonsense"])
    parser_help = _subcommands()
    for name in ("verify", "human-test", "human-test-result"):
        assert name in parser_help


def _subcommands():
    import argparse
    import contextlib
    import io

    from factory.avatar import cli as cli_mod

    buffer = io.StringIO()
    with contextlib.redirect_stderr(buffer), \
            contextlib.suppress(SystemExit):
        cli_mod.main(["--repo-root", str(REPO_ROOT), "__no_such__"])
    del argparse
    return buffer.getvalue()


# --------------------------------------------------------------------
# 12. a local result must prove WHICH avatar was worn
# --------------------------------------------------------------------

def test_a_local_result_without_client_evidence_is_refused(tree):
    """The state that produced three false reports: a perfect receipt,
    a current bundle, and nobody checked what was actually worn."""
    verdict = _certify(tree)
    humantest.write_receipt(tree["root"], verdict["receipt"])
    record = humantest.record_result(
        tree["root"], tree["manifest"], verdict["candidate_id"],
        passed=True, recorded_by="Gary")
    assert record["recorded"] is False
    assert record["result"] == "TEST_INVALID_WRONG_AVATAR"


def test_a_result_gathered_wearing_a_published_avatar_is_refused(tree):
    """THE INCIDENT. Gary wore avtr_5f47e819 three times while the
    factory reported READY. His observations were about a different
    generation and must not attach to this candidate."""
    verdict = _certify(tree)
    humantest.write_receipt(tree["root"], verdict["receipt"])
    record = humantest.record_result(
        tree["root"], tree["manifest"], verdict["candidate_id"],
        passed=False, recorded_by="Gary",
        local_test={"verdict": localtest.PUBLISHED_AVATAR_WORN,
                    "why": "the client fetched and wore a published "
                           "avatar in the observed session"})
    assert record["recorded"] is False
    assert record["result"] == "TEST_INVALID_WRONG_AVATAR"
    assert any("different avatar" in r or "not bound" in r
               for r in record["refusals"])


def test_an_ambiguous_session_cannot_record_a_local_result(tree):
    verdict = _certify(tree)
    humantest.write_receipt(tree["root"], verdict["receipt"])
    record = humantest.record_result(
        tree["root"], tree["manifest"], verdict["candidate_id"],
        passed=True, local_test={"verdict": localtest.AMBIGUOUS,
                                 "why": "both fetch and local markers"})
    assert record["recorded"] is False
    assert record["result"] == "TEST_INVALID_WRONG_AVATAR"


# --------------------------------------------------------------------
# 13. the gate above is only real if something calls it
# --------------------------------------------------------------------
#
# `record_result` has enforced `local_test` since it was written. The
# CLI never passed one, so the enforcement ran on `None` every single
# time and every LOCAL result the factory has ever produced came back
# TEST_INVALID_WRONG_AVATAR. A refusal that fires unconditionally is
# not a gate; it is an outage wearing the costume of rigour. These
# tests are about the WIRE -- that a real receipt, a real bundle and a
# real session log reach `localtest.certify`, and that its verdict
# reaches `record_result` as the thing it was already asking for.

#: A LOCAL Build & Test session, in the shape the client actually
#: logs one. THE DISCRIMINATOR IS THE AVATAR ID SHAPE AT THE LAST
#: SWITCH, and it is NOT the fetch. An earlier version of this comment
#: said the opposite -- "a published avatar is downloaded before it can
#: be worn, and a local one never is" -- and that sentence cost Gary a
#: headset session on 2026-09-13: VRChat routes a local bundle through
#: the same AssetBundleDownloadManager, so the download and unpack
#: lines appear in BOTH fixtures below and decide nothing. What
#: separates them is that a published avatar is `avtr_<uuid>` and a
#: local Build & Test avatar is `local:sdk_<slug>`. The 404 is normal:
#: the client asks the API about a local id, is told no such avatar
#: exists, and falls back to the file already on this disk.
LOCAL_SESSION = (
    "2026.09.02 00:09:50 Log        -  [Behaviour] Initialized "
    "PlayerAPI \"Lord Beeruz\" is local\n"
    "2026.09.02 00:10:01 Debug      -  [AssetBundleDownloadManager] "
    "Starting download of Avatar @ unknown MB, 0 still queued.\n"
    "2026.09.02 00:10:01 Log        -  [API] [162, 404, Get, -1 "
    "https://api.vrchat.cloud/api/1/avatars/local:sdk_av]\n"
    "2026.09.02 00:10:02 Log        -  [AssetBundleDownloadManager] "
    "[103] Unpacking Avatar (SDK: av by )\n"
    "2026.09.02 00:10:02 Log        -  [Behaviour] Switching Lord "
    "Beeruz to avatar SDK: av\n"
    "2026.09.02 00:10:02 Log        -  Found SDK3 avatar descriptor.\n"
    "2026.09.02 00:10:02 Log        -  [Behaviour] Avatar is Ready, "
    "Initializing\n"
    "2026.09.02 00:10:02 Log        -  [Behaviour] Initialize Limb "
    "Avatar VRCPlayer[Local] 1 True 1\n"
    "2026.09.02 00:10:03 Log        -  Loading Avatar "
    "Data:local:sdk_av\n")

#: THE INCIDENT, in the same shape. The lifecycle lines are the same
#: ones; the only difference that can be trusted is what the wearer was
#: switched INTO.
PUBLISHED_SESSION = (
    "2026.09.02 00:09:50 Log        -  [Behaviour] Initialized "
    "PlayerAPI \"Lord Beeruz\" is local\n"
    "2026.09.02 00:10:01 Debug      -  [AssetBundleDownloadManager] "
    "Starting download of Avatar @ 6 MB, 0 still queued.\n"
    "2026.09.02 00:10:02 Log        -  [AssetBundleDownloadManager] "
    "[103] Unpacking Avatar (Some Published Avatar by someone)\n"
    "2026.09.02 00:10:02 Log        -  [Behaviour] Switching Lord "
    "Beeruz to avatar Some Published Avatar\n"
    "2026.09.02 00:10:02 Log        -  [Behaviour] Initialize Limb "
    "Avatar VRCPlayer[Local] 1 True 1\n"
    "2026.09.02 00:10:03 Log        -  Loading Avatar "
    "Data:avtr_00000000-0000-4000-8000-000000000002\n")


def _cli():
    from factory.avatar import cli as cli_mod
    return cli_mod


def _watched(tree, body=b"the-bundle-the-factory-actually-built",
             started="2026-09-01T00:00:00Z",
             written="2026-09-01T00:30:00Z"):
    """Point the Windows candidate at a REAL .vrca in a real directory,
    and give its report a run start.

    The fixture's report names `test.vrca` with no directory and no
    `build_started_utc`, which is enough for the provenance gate and
    deliberately not enough for this one: the local proof needs a file
    it can re-hash and a window it can place the write inside.
    """
    import hashlib
    import os

    directory = tree["root"] / "watched"
    directory.mkdir(exist_ok=True)
    bundle = directory / "av.vrca"
    bundle.write_bytes(body)
    stamp = _cli()._epoch(written)
    os.utime(bundle, (stamp, stamp))

    report = tree["evidence"] / "test-report.json"
    data = json.loads(report.read_text(encoding="utf-8"))
    data["build_started_utc"] = started
    data["bundle"] = {"path": str(bundle), "bytes": len(body),
                      "sha256": hashlib.sha256(body).hexdigest()}
    _write(report, data)
    _bind_reports(tree["root"], tree["manifest"], tree["evidence"])
    return bundle


def _log(tree, text, name="output_log_2026-09-02_00-10-00.txt"):
    import os
    import time
    path = tree["root"] / "clientlogs" / name
    _write(path, text.encode("utf-8"))
    # a finished session: a log modified in the last two minutes is still being written and is refused
    old = time.time() - 3600
    os.utime(path, (old, old))
    return path


def _receipt(tree):
    verdict = _certify(tree)
    assert verdict["result"] == humantest.READY, verdict["refusals"]
    humantest.write_receipt(tree["root"], verdict["receipt"])
    return verdict


def _args(candidate_id, passed=True, log=None):
    import argparse
    return argparse.Namespace(
        candidate_id=candidate_id, passed=passed, notes=None,
        recorded_by="Gary", json=True, log=str(log) if log else None)


def test_the_bundle_on_disk_must_be_the_bundle_that_was_built(tree):
    """THE LIVE STATE OF THIS MACHINE, in miniature. The receipt names
    one sha and the watched directory holds another, which is what a
    rebuild between the certification and the wearing looks like."""
    _watched(tree)
    verdict = _receipt(tree)
    (tree["root"] / "watched" / "av.vrca").write_bytes(b"a-later-build")

    local = _cli().local_test_evidence(
        tree["root"], verdict["receipt"], _log(tree, LOCAL_SESSION))
    assert local["verdict"] == localtest.WRONG_GENERATION

    record = humantest.record_result(
        tree["root"], tree["manifest"], verdict["candidate_id"],
        passed=True, recorded_by="Gary", local_test=local)
    assert record["recorded"] is False
    assert record["result"] == "TEST_INVALID_WRONG_AVATAR"


def test_a_matching_bundle_and_an_observed_local_load_records(tree):
    """The one state that may be recorded, so the refusals around it
    are known to be discriminating rather than universal."""
    _watched(tree)
    verdict = _receipt(tree)

    local = _cli().local_test_evidence(
        tree["root"], verdict["receipt"], _log(tree, LOCAL_SESSION))
    assert local["verdict"] == localtest.LOCAL_TEST_CURRENT
    assert "session: local actor proven" in local["binding_strength"]

    record = humantest.record_result(
        tree["root"], tree["manifest"], verdict["candidate_id"],
        passed=True, recorded_by="Gary", local_test=local)
    assert record["recorded"] is True
    assert record["result"] == "PASS"


def test_a_named_log_that_is_not_there_still_refuses(tree):
    """A path that names nothing is not a session that showed nothing.
    Both are unexamined, and unexamined never records."""
    _watched(tree)
    verdict = _receipt(tree)
    local = _cli().local_test_evidence(
        tree["root"], verdict["receipt"],
        tree["root"] / "clientlogs" / "no_such_log.txt")
    assert local["verdict"] == localtest.LOCAL_TEST_NOT_OBSERVED

    record = humantest.record_result(
        tree["root"], tree["manifest"], verdict["candidate_id"],
        passed=True, local_test=local)
    assert record["recorded"] is False
    assert record["result"] == "TEST_INVALID_WRONG_AVATAR"


def test_no_log_at_all_refuses_and_never_defaults_to_a_pass(
        tree, monkeypatch):
    """The default path with nothing to read. Patched rather than
    pointed at the real client directory, because a unit test must not
    consult the wearer's own session log to decide anything."""
    cli_mod = _cli()
    monkeypatch.setattr(cli_mod, "newest_client_log",
                        lambda vrclog, directory=None: None)
    _watched(tree)
    verdict = _receipt(tree)
    local = cli_mod.local_test_evidence(tree["root"],
                                        verdict["receipt"])
    assert local["verdict"] == localtest.LOCAL_TEST_NOT_OBSERVED
    assert local["client_log"] is None
    assert local["verdict"] not in localtest.PASSING


def test_a_published_session_refuses_even_with_perfect_bytes(tree):
    """EXACTLY THE INCIDENT. The file on disk is the file that was
    built, re-hashed and matched -- and the client fetched and wore a
    published avatar anyway. Every byte-level check passes here."""
    _watched(tree)
    verdict = _receipt(tree)
    local = _cli().local_test_evidence(
        tree["root"], verdict["receipt"], _log(tree, PUBLISHED_SESSION))
    assert local["verdict"] == localtest.PUBLISHED_AVATAR_WORN
    # The bytes were fine. That was always the point.
    assert local["artifact"]["sha256"] == local["expected_sha256"]

    record = humantest.record_result(
        tree["root"], tree["manifest"], verdict["candidate_id"],
        passed=True, local_test=local)
    assert record["recorded"] is False
    assert record["result"] == "TEST_INVALID_WRONG_AVATAR"


def test_a_live_server_result_asks_no_local_question(tree):
    """A bundle on this machine cannot speak for the package VRChat
    serves, so the local proof does not apply to a LIVE_SERVER result
    and must not be invented for one."""
    verdict = _certify(tree, environment=humantest.LIVE_SERVER)
    assert _cli().local_test_evidence(
        tree["root"], verdict["receipt"]) is None


# -- the wire itself -------------------------------------------------

def test_the_result_subcommand_actually_passes_the_local_proof(tree):
    """THE DEFECT, pinned. `_human_test_result` called `record_result`
    without `local_test`, so the gate ran on None forever."""
    _watched(tree)
    verdict = _receipt(tree)
    code = _cli()._human_test_result(
        tree["root"], tree["manifest"],
        _args(verdict["candidate_id"], log=_log(tree, LOCAL_SESSION)))
    assert code == 0

    led = ledger_mod.Ledger.load(tree["root"], "av")
    row = led.last("human_test_result")
    assert row["human_test_result"] == "PASS"
    # The row says WHICH AVATAR was on screen while the person said it.
    assert row["local_test_verdict"] == localtest.LOCAL_TEST_CURRENT
    assert "local actor proven" in row["local_test_binding"]


def test_the_subcommand_refuses_a_published_session_end_to_end(tree):
    _watched(tree)
    verdict = _receipt(tree)
    code = _cli()._human_test_result(
        tree["root"], tree["manifest"],
        _args(verdict["candidate_id"],
              log=_log(tree, PUBLISHED_SESSION)))
    assert code == 1
    led = ledger_mod.Ledger.load(tree["root"], "av")
    assert led.last("human_test_result") is None


def test_the_recorded_row_still_validates_against_the_schema(tree):
    """A row is `additionalProperties: false`, so carrying the verdict
    into the ledger is a schema change or it is a corrupt file."""
    import jsonschema

    _watched(tree)
    verdict = _receipt(tree)
    _cli()._human_test_result(
        tree["root"], tree["manifest"],
        _args(verdict["candidate_id"], log=_log(tree, LOCAL_SESSION)))
    schema = json.loads(
        (REPO_ROOT / "schema" / ledger_mod.SCHEMA_FILE)
        .read_text(encoding="utf-8"))
    led = ledger_mod.Ledger.load(tree["root"], "av")
    # Asserted before validating, because an EMPTY ledger validates
    # perfectly and would make this test pass by recording nothing.
    assert led.last("human_test_result")["local_test_verdict"]
    jsonschema.Draft202012Validator(schema).validate(led.as_dict())


def test_the_schema_knows_every_verdict_the_gate_can_produce():
    """A verdict the schema has never heard of writes a ledger nobody
    can validate, and it would be introduced at exactly the moment
    somebody is inventing a new way for the answer to be unclear."""
    schema = json.loads(
        (REPO_ROOT / "schema" / ledger_mod.SCHEMA_FILE)
        .read_text(encoding="utf-8"))
    allowed = set(schema["$defs"]["row"]["properties"]
                  ["local_test_verdict"]["enum"])
    produced = {value for name, value in vars(localtest).items()
                if name.isupper() and isinstance(value, str)
                and value == name}
    assert produced
    assert produced <= allowed


# -- the two small things that are easy to get quietly wrong ---------

def test_the_newest_client_log_is_the_newest_by_mtime(tree):
    """`logs()` sorts ASCENDING, so the newest session is `[-1]`. An
    older log classifies perfectly well; it just answers about an
    avatar nobody asked about."""
    import os

    cli_mod = _cli()
    vrclog = cli_mod._vrclog()
    directory = tree["root"] / "clientlogs"
    older = _log(tree, LOCAL_SESSION,
                 "output_log_2026-09-02_09-00-00.txt")
    newer = _log(tree, PUBLISHED_SESSION,
                 "output_log_2026-01-01_00-00-00.txt")
    os.utime(older, (1000.0, 1000.0))
    os.utime(newer, (2000.0, 2000.0))
    # The newest file's NAME sorts first, so a `[0]` would survive a
    # sorted-by-name test and fail this one.
    assert cli_mod.newest_client_log(vrclog, directory) == newer
    assert cli_mod.newest_client_log(
        vrclog, tree["root"] / "no-such-directory") is None


def test_the_run_start_is_converted_to_the_epoch_certify_compares(tree):
    """`certify` compares `run_started_utc` against `st_mtime`. Handing
    it the ISO string the factory writes would raise -- or worse, be
    caught somewhere and turned into a check that no longer runs."""
    cli_mod = _cli()
    assert cli_mod._epoch("1970-01-01T00:00:01Z") == 1.0
    assert cli_mod._epoch(None) is None
    assert cli_mod._epoch("not a timestamp") is None

    _watched(tree, started="2026-09-02T00:08:11Z")
    verdict = _receipt(tree)
    started = cli_mod._run_started(tree["root"], verdict["receipt"])
    assert started == cli_mod._epoch("2026-09-02T00:08:11Z")


def test_a_bundle_written_before_the_run_began_is_stale(tree):
    """The window is load-bearing, not decorative: a file that predates
    the run belongs to an earlier build even when its bytes match."""
    _watched(tree, started="2026-09-02T00:08:11Z",
             written="2026-09-01T23:00:00Z")
    verdict = _receipt(tree)
    local = _cli().local_test_evidence(
        tree["root"], verdict["receipt"], _log(tree, LOCAL_SESSION))
    assert local["verdict"] == localtest.LOCAL_TEST_STALE
