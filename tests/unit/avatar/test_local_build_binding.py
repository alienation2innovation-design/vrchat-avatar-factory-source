"""EXACT CANDIDATE PROVENANCE through export, certification and local build.

The provenance audit of candidate 28fc7569 found the local build chain
named the bundle sha and nothing else: not the candidate blend, not the
FBX, not the assemble report. An old passing build report could sit beside
a fresh assemble report and the gate still said READY. These are the
negative fixtures for each hole (G1-G5) and one positive one, so a gate
that refused everything would fail `test_a_bound_candidate_is_ready`.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from factory.avatar import bridge as bridge_mod
from factory.avatar import humantest
from factory.avatar import ledger as ledger_mod
from factory.avatar import manifest as manifest_mod
from factory.avatar import parity
from factory.avatar import testmaster
from factory.gitenv import git_env

BUNDLE_BODY = b"THE-BUNDLE-GENERATION-2"
STANDING = {"checked": True, "standing": True, "problems": [],
            "viewpoint_y": 1.6}


def _write(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, (dict, list)):
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    else:
        path.write_bytes(data)


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _git_init(root: Path):
    subprocess.run(["git", "init", "-q", str(root)], capture_output=True,
                   timeout=60, check=True, env=git_env())
    done = subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=af-test",
         "-c", "user.email=af-test@localhost", "-c",
         "commit.gpgsign=false", "commit", "-q", "--allow-empty", "-m",
         "base"], capture_output=True, timeout=60, env=git_env())
    assert done.returncode == 0


def _stamp(tree, report_name="test-report.json"):
    """What the current bridge writes into a build/test report."""
    resolved = manifest_mod.for_platform(tree["manifest"], "pc")
    path = tree["evidence"] / report_name
    data = _read(path)
    data["provenance_binding"] = parity.bind_candidate(
        tree["root"], resolved, "av", "pc", bundle=data.get("bundle"))
    _write(path, data)
    return data


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    _git_init(root)
    slot = tmp_path / "Avatars"
    slot.mkdir()
    (slot / "av.vrca").write_bytes(BUNDLE_BODY)

    work = root / "builds" / "_work" / "av"
    project = root / "builds" / "_unity" / "av-avatar"
    assets = project / "Assets" / "AvatarFactory" / "av"
    evidence = root / "builds" / "_avatar" / "av"

    _write(work / "cand.blend", b"CANDIDATE-BLEND-28FC")
    blend_sha = parity.sha256_file(work / "cand.blend")
    _write(work / "pc.fbx", b"PC-FBX-FROM-CAND")
    fbx_sha = parity.sha256_file(work / "pc.fbx")
    _write(work / "CURRENT-TEST-MASTER.json", {
        "schema": "af-pc-master-pointer/2",
        "current": "builds/_work/av/cand.blend",
        "current_sha256": blend_sha, "promoted_utc": None})
    _write(work / "export.json", {
        "export": {"sha256": fbx_sha},
        "source_blend": "builds/_work/av/cand.blend",
        "source_sha256": blend_sha})
    _write(assets / "Source" / "av.fbx", (work / "pc.fbx").read_bytes())

    asset = "Assets/AvatarFactory/av/Source/av.fbx"
    _write(evidence / "assemble-report.json", {
        "result": "PASS", "generated_utc": "2026-09-01T23:27:04Z",
        "placement": STANDING,
        "pipeline_manager": {"present": True, "blueprint_id": "avtr_x"},
        "humanoid": {"animation_type": "Humanoid", "skeleton_bones": 67,
                     "mapped_count": 49, "avatar_is_valid": True,
                     "avatar_is_human": True, "animator_is_human": True,
                     "built_from": "AvatarBuilder"},
        "sdk_alerts": {"platform": "StandaloneWindows64", "count": 0,
                       "blocking": 0, "alerts": []},
        "validation": {"performance": {"overall_rating": "Good"}},
        "errors": [], "warnings": [],
        "import": {"digests": {
            asset: parity.sha256_file(project / asset)}}})
    for kind in ("build", "test"):
        _write(evidence / f"{kind}-report.json", {
            "result": "PASS", "generated_utc": "2026-09-02T00:08:11Z",
            "placement": STANDING,
            "scene": "Assets/AvatarFactory/av/av.unity",
            "bundle": {"path": str(slot / "av.vrca"),
                       "bytes": len(BUNDLE_BODY),
                       "sha256": parity.sha256_file(slot / "av.vrca")}})

    manifest = {
        "manifest_version": "0.1.0",
        "avatar": {"id": "av", "name": "Av",
                   "blend_source": "builds/_work/av/cand.blend"},
        "unity": {"project": "builds/_unity/av-avatar",
                  "scene": "Assets/AvatarFactory/av/av.unity",
                  "prefab": "Assets/AvatarFactory/av/av.prefab",
                  "import_root": "Assets/AvatarFactory/av/Source"},
        "source_assets": {"fbx": "builds/_work/av/pc.fbx",
                          "fbx_as": "av.fbx", "textures": []},
        "platforms": ["Windows"],
        "publish": {"blueprint_id": "avtr_x"},
        "provenance": {
            "master_pointer": "builds/_work/av/CURRENT-TEST-MASTER.json",
            "export_record": "builds/_work/av/export.json",
            "export_fbx_sha_pointer": "/export/sha256",
            "export_source_sha_pointer": "/source_sha256"},
    }
    _write(root / "manifests" / "av.json", manifest)
    led = ledger_mod.Ledger("av", path=ledger_mod.ledger_path(root, "av"))
    led.append("generation_opened", generation=blend_sha[:12],
               source_sha256=blend_sha,
               intended_generation=blend_sha[:12])
    led.write(root)
    t = {"root": root, "manifest": manifest, "evidence": evidence,
         "work": work, "slot": slot, "blend_sha": blend_sha,
         "project": project, "asset": asset}
    _stamp(t, "build-report.json")
    _stamp(t, "test-report.json")
    return t


def _certify(tree, environment=humantest.LOCAL_BUILD_TEST):
    return humantest.certify(tree["root"], tree["manifest"], "Windows",
                             environment, "floor",
                             avatars_dir=tree["slot"])


def _text(verdict):
    return " | ".join(verdict["refusals"])


# --------------------------------------------------------------------
# positive
# --------------------------------------------------------------------

def test_a_bound_candidate_is_ready(tree):
    verdict = _certify(tree)
    assert verdict["result"] == humantest.READY, verdict["refusals"]
    cand = verdict["receipt"]["candidate"]
    assert cand["binding"]["status"] == parity.BOUND_CURRENT
    assert cand["bundle_rehash"]["status"] == "MATCH"
    bound = verdict["test_instruction"]["bound_to"]
    assert bound["candidate_blend"]["sha256"] == tree["blend_sha"]
    assert bound["fbx"]["sha256"] == parity.sha256_file(
        tree["work"] / "pc.fbx")
    assert bound["assemble_report"]["assembled_utc"] \
        == "2026-09-01T23:27:04Z"


# --------------------------------------------------------------------
# G1: an old report beside a fresh assemble
# --------------------------------------------------------------------

def test_a_stale_build_report_beside_a_fresh_assemble_is_refused(tree):
    path = tree["evidence"] / "assemble-report.json"
    data = _read(path)
    data["generated_utc"] = "2026-09-02T09:00:00Z"   # re-assembled after
    _write(path, data)
    verdict = _certify(tree)
    assert verdict["result"] == humantest.NOT_READY
    text = _text(verdict)
    assert parity.BINDING_MISMATCH in text
    assert "assemble report sha256" in text
    assert "older than the assemble" in text


def test_an_unbound_report_older_than_the_assemble_is_refused_even_live(
        tree):
    for name in ("build-report.json", "test-report.json"):
        data = _read(tree["evidence"] / name)
        del data["provenance_binding"]
        _write(tree["evidence"] / name, data)
    path = tree["evidence"] / "assemble-report.json"
    data = _read(path)
    data["generated_utc"] = "2026-09-03T00:00:00Z"
    _write(path, data)
    for environment in (humantest.LOCAL_BUILD_TEST,
                        humantest.LIVE_SERVER):
        verdict = _certify(tree, environment)
        assert "predates the assemble" in _text(verdict), environment


def test_a_report_bound_to_another_candidate_is_refused(tree):
    _write(tree["work"] / "cand.blend", b"A-DIFFERENT-CANDIDATE")
    new = parity.sha256_file(tree["work"] / "cand.blend")
    pointer = tree["work"] / "CURRENT-TEST-MASTER.json"
    data = _read(pointer)
    data["current_sha256"] = new
    _write(pointer, data)
    verdict = _certify(tree)
    assert verdict["result"] == humantest.NOT_READY
    assert parity.BINDING_MISMATCH in _text(verdict)
    assert "candidate blend sha256" in _text(verdict)


def test_a_report_bound_to_another_fbx_is_refused(tree):
    data = _read(tree["evidence"] / "test-report.json")
    data["provenance_binding"]["fbx"]["sha256"] = "f" * 64
    _write(tree["evidence"] / "test-report.json", data)
    verdict = _certify(tree)
    assert "imported FBX sha256" in _text(verdict)


def test_a_report_with_missing_bindings_is_incomplete(tree):
    data = _read(tree["evidence"] / "test-report.json")
    del data["provenance_binding"]["fbx"]
    del data["provenance_binding"]["assemble_report"]
    _write(tree["evidence"] / "test-report.json", data)
    verdict = _certify(tree)
    assert verdict["result"] == humantest.NOT_READY
    text = _text(verdict)
    assert parity.BINDING_INCOMPLETE in text
    assert "imported FBX sha256 is not recorded" in text


def test_a_legacy_report_is_flagged_and_refused_for_a_local_test(tree):
    for name in ("build-report.json", "test-report.json"):
        data = _read(tree["evidence"] / name)
        del data["provenance_binding"]
        _write(tree["evidence"] / name, data)
    local = _certify(tree)
    assert local["result"] == humantest.NOT_READY
    assert "legacy_unbound" in _text(local)
    assert local["receipt"]["candidate"]["binding"]["status"] \
        == parity.LEGACY_UNBOUND
    live = _certify(tree, humantest.LIVE_SERVER)
    assert "legacy_unbound" not in _text(live)   # flagged, not the gate


# --------------------------------------------------------------------
# G2: pointer vs blend_source, compared directly
# --------------------------------------------------------------------

def test_pointer_and_blend_source_must_agree(tree):
    _write(tree["work"] / "other.blend", b"ANOTHER-BLEND")
    tree["manifest"]["avatar"]["blend_source"] = "builds/_work/av/other.blend"
    verdict = _certify(tree)
    assert verdict["result"] == humantest.NOT_READY
    assert "pointer_vs_blend_source" in _text(verdict)
    assert "two records of the candidate that disagree" in _text(verdict)


# --------------------------------------------------------------------
# G3: the bundle is re-hashed at gate time
# --------------------------------------------------------------------

def test_a_bundle_changed_after_the_report_is_refused(tree):
    (tree["slot"] / "av.vrca").write_bytes(b"REBUILT-LATER")
    verdict = _certify(tree)
    assert verdict["result"] != humantest.READY
    text = _text(verdict)
    assert "not the bytes that were built" in text          # rehash
    assert humantest.STALE_TEST_ARTIFACT in text            # slot check


def test_a_build_only_bundle_must_be_rehashable(tree):
    (tree["evidence"] / "test-report.json").unlink()
    data = _read(tree["evidence"] / "build-report.json")
    data["bundle"]["path"] = "gone/build.vrca"
    _write(tree["evidence"] / "build-report.json", data)
    _stamp(tree, "build-report.json")
    verdict = _certify(tree, humantest.LIVE_SERVER)
    assert "cannot be re-hashed at gate time" in _text(verdict)


# --------------------------------------------------------------------
# G4: reports are found by their binding
# --------------------------------------------------------------------

def test_the_bound_report_wins_over_a_newer_unbound_one(tree):
    newer = _read(tree["evidence"] / "test-report.json")
    del newer["provenance_binding"]
    newer["generated_utc"] = "2026-09-05T00:00:00Z"
    _write(tree["evidence"] / "test-report.20260905.json", newer)
    verdict = _certify(tree)
    assert verdict["result"] == humantest.READY, verdict["refusals"]
    cand = verdict["receipt"]["candidate"]
    assert cand["evidence"] == "test-report.json"
    assert {c["evidence"] for c in cand["considered"]} >= {
        "test-report.json", "test-report.20260905.json"}


def test_when_no_report_binds_the_candidate_the_gate_refuses(tree):
    for name in ("test-report.json", "test-report.20260905.json"):
        path = tree["evidence"] / name
        if not path.exists():
            continue
        data = _read(path)
        data["provenance_binding"]["candidate_blend"]["sha256"] = "0" * 64
        _write(path, data)
    verdict = _certify(tree)
    assert verdict["result"] == humantest.NOT_READY
    assert "no build/test report binds to the current candidate" \
        in _text(verdict)


def test_the_parity_build_link_goes_stale_on_a_mismatched_binding(tree):
    from factory.avatar import ledger as ledger_mod2
    led = ledger_mod2.Ledger.load(tree["root"], "av")
    chain = parity.chain(tree["root"], tree["manifest"], "Windows", led,
                         led.intended_generation())
    assert chain["links"]["build"]["status"] == parity.CURRENT
    path = tree["evidence"] / "assemble-report.json"
    data = _read(path)
    data["generated_utc"] = "2026-09-04T00:00:00Z"
    _write(path, data)
    chain = parity.chain(tree["root"], tree["manifest"], "Windows", led,
                         led.intended_generation())
    assert chain["links"]["build"]["status"] == parity.STALE


# --------------------------------------------------------------------
# the verbs record the binding
# --------------------------------------------------------------------

class _Ran:
    def __init__(self, returncode=0):
        self.returncode = returncode
        self.stdout = self.stderr = ""


@pytest.mark.parametrize("verb", ["build", "test"])
def test_the_bridge_verb_records_the_binding_in_its_report(
        tree, monkeypatch, verb):
    report_name = f"{verb}-report.json"
    (tree["evidence"] / report_name).unlink()
    (tree["evidence"] / "build-report.json").unlink(missing_ok=True)
    (tree["evidence"] / "test-report.json").unlink(missing_ok=True)
    monkeypatch.setattr(bridge_mod, "find_editor",
                        lambda r, pins_path=None: {"version": "v",
                                                   "path": "u.exe"})
    monkeypatch.setattr(bridge_mod, "sync_bridge",
                        lambda r, p: {"files": []})

    def runner(argv, **kwargs):
        out = Path(argv[argv.index("-afOut") + 1])
        out.write_text(json.dumps({
            "result": "PASS", "generated_utc": "2026-09-02T00:08:11Z",
            "bundle": {"path": str(tree["slot"] / "av.vrca"),
                       "bytes": len(BUNDLE_BODY),
                       "sha256": parity.sha256_file(
                           tree["slot"] / "av.vrca")}}), encoding="utf-8")
        return _Ran(0)

    record = bridge_mod.run(tree["root"], tree["manifest"], verb=verb,
                            runner=runner)
    assert record["result"] == "PASS"
    written = tree["evidence"] / report_name
    raw = written.read_bytes()
    assert b"\r\n" not in raw                      # LF endings
    block = json.loads(raw)["provenance_binding"]
    assert block["candidate_blend"]["sha256"] == tree["blend_sha"]
    assert block["master_pointer"]["current_sha256"] == tree["blend_sha"]
    assert block["fbx"]["sha256"] == parity.sha256_file(
        tree["work"] / "pc.fbx")
    assert block["assemble_report"]["sha256"] == parity.sha256_file(
        tree["evidence"] / "assemble-report.json")
    assert block["assemble_report"]["assembled_utc"] \
        == "2026-09-01T23:27:04Z"
    assert block["bundle"]["sha256"] == parity.sha256_file(
        tree["slot"] / "av.vrca")
    assert block["bundle"]["measured"] is True
    assert record["report"]["provenance_binding"] == block
    resolved = manifest_mod.for_platform(tree["manifest"], "pc")
    cur = parity.current_bindings(tree["root"], resolved, "av", "pc")
    assert parity.evaluate_binding(json.loads(raw), cur)["status"] \
        == parity.BOUND_CURRENT


def test_a_verb_that_is_not_a_candidate_writes_no_binding(tree,
                                                          monkeypatch):
    monkeypatch.setattr(bridge_mod, "find_editor",
                        lambda r, pins_path=None: {"version": "v",
                                                   "path": "u.exe"})
    monkeypatch.setattr(bridge_mod, "sync_bridge",
                        lambda r, p: {"files": []})

    def runner(argv, **kwargs):
        Path(argv[argv.index("-afOut") + 1]).write_text(
            json.dumps({"result": "PASS"}), encoding="utf-8")
        return _Ran(0)

    bridge_mod.run(tree["root"], tree["manifest"], verb="inspect",
                   runner=runner)
    assert "provenance_binding" not in _read(
        tree["evidence"] / "inspect-report.json")


# --------------------------------------------------------------------
# G5: the pointer is written from a verified state
# --------------------------------------------------------------------

def test_testmaster_refuses_without_arm_process_evidence(tree):
    with pytest.raises(testmaster.TestMasterRefused) as exc:
        testmaster.write(tree["root"], tree["manifest"],
                         out="builds/_work/av/NEW-POINTER.json")
    assert "no arm-process evidence" in str(exc.value)
    assert not (tree["work"] / "NEW-POINTER.json").exists()


def test_testmaster_writes_from_a_verified_state_and_never_overwrites(
        tree, monkeypatch):
    import factory.limbs.armprocess as armprocess
    sha = tree["blend_sha"]
    monkeypatch.setattr(
        armprocess, "require_arm_process",
        lambda repo, manifest, verb: {
            "status": "ARM_PROCESS_VERIFIED", "candidate_sha256": "a" * 64,
            "export_source_sha256": sha, "process_sha256": "b" * 64})
    out = "builds/_work/av/NEW-POINTER.json"
    done = testmaster.write(tree["root"], tree["manifest"], out=out)
    assert done["written"] is True
    raw = (tree["work"] / "NEW-POINTER.json").read_bytes()
    assert b"\r\n" not in raw
    doc = json.loads(raw)
    assert doc["current"] == "builds/_work/av/cand.blend"
    assert doc["current_sha256"] == sha
    assert doc["promoted_utc"] is None
    again = testmaster.write(tree["root"], tree["manifest"], out=out)
    assert again["unchanged"] is True
    # the existing pointer is never touched
    before = (tree["work"] / "CURRENT-TEST-MASTER.json").read_bytes()
    assert testmaster.write(tree["root"], tree["manifest"])["unchanged"]
    assert (tree["work"] / "CURRENT-TEST-MASTER.json").read_bytes() \
        == before
    # a different candidate never replaces an existing pointer
    monkeypatch.setattr(
        armprocess, "require_arm_process",
        lambda repo, manifest, verb: {
            "status": "ARM_PROCESS_VERIFIED", "candidate_sha256": "a" * 64,
            "export_source_sha256": sha, "process_sha256": "b" * 64})
    _write(tree["work"] / "NEW-POINTER.json", {"current": "x",
                                               "current_sha256": "1" * 64})
    with pytest.raises(testmaster.TestMasterRefused):
        testmaster.write(tree["root"], tree["manifest"], out=out)


def test_testmaster_refuses_a_blend_the_process_did_not_verify(
        tree, monkeypatch):
    import factory.limbs.armprocess as armprocess
    monkeypatch.setattr(
        armprocess, "require_arm_process",
        lambda repo, manifest, verb: {
            "status": "ARM_PROCESS_VERIFIED", "candidate_sha256": "a" * 64,
            "export_source_sha256": "9" * 64, "process_sha256": "b" * 64})
    with pytest.raises(testmaster.TestMasterRefused) as exc:
        testmaster.write(tree["root"], tree["manifest"],
                         out="builds/_work/av/NEW-POINTER.json")
    assert "process names" in str(exc.value)
