"""The candidate-bound DIAGNOSTIC local-test exception (factory/avatar/local_test_exception.py): what it admits and, above all, what it refuses.

Synthetic project, so these run on any host: a Unity project with a runtime prefab VARIANT over an authored prefab, an FX controller, a parameters asset and a staged FBX."""
import copy
import json
import types
from pathlib import Path

import pytest

from factory.avatar import local_test_exception as L
from factory.limbs.armprocess import ArmProcessError, DELIVERY_VERBS, require_arm_process

AVATAR = "synthetic-ship"
GUIDS = {"base": "a" * 32, "fx": "b" * 32, "params": "c" * 32}


def _meta(path, guid):
    Path(str(path) + ".meta").write_text(f"fileFormatVersion: 2\nguid: {guid}\n", encoding="utf-8")


@pytest.fixture()
def repo(tmp_path):
    root = tmp_path / "repo"
    project = tmp_path / "unity"
    (root / "manifests").mkdir(parents=True)
    (root / L.EXCEPTION_DIR).mkdir(parents=True)
    prefabs, fx, model = project / "Assets/P/Prefabs", project / "Assets/P/Fx", project / "Assets/P/Model"
    for d in (prefabs, fx, model):
        d.mkdir(parents=True)
    fbx = tmp_path / "ship.fbx"
    fbx.write_bytes(b"FBX-BYTES")
    (model / "ship.fbx").write_bytes(b"FBX-BYTES")
    (fx / "FX.controller").write_text("controller", encoding="utf-8"); _meta(fx / "FX.controller", GUIDS["fx"])
    (prefabs / "Rt_Parameters.asset").write_text("params", encoding="utf-8"); _meta(prefabs / "Rt_Parameters.asset", GUIDS["params"])
    (prefabs / "Base.prefab").write_text(f"animatorController: {{fileID: 1, guid: {GUIDS['fx']}, type: 2}}\n", encoding="utf-8"); _meta(prefabs / "Base.prefab", GUIDS["base"])
    (prefabs / "Rt.prefab").write_text(f"m_SourcePrefab: {{fileID: 100100000, guid: {GUIDS['base']}, type: 3}}\nexpressionParameters: {{guid: {GUIDS['params']}}}\n", encoding="utf-8")
    _meta(prefabs / "Rt.prefab", "d" * 32)
    manifest = {"avatar": {"id": AVATAR}, "rig": {"animation_type": "Humanoid"}, "platforms": ["Windows"],
                "unity": {"project": str(project), "prefab": "Assets/P/Prefabs/Rt.prefab", "import_root": "Assets/P/Model"},
                "source_assets": {"fbx": str(fbx), "fbx_as": "ship.fbx"}}
    (root / "manifests" / f"{AVATAR}.json").write_text(json.dumps(manifest), encoding="utf-8")
    now = L.measure(root, manifest)
    doc = {"schema": L.SCHEMA, "id": "synthetic-exception", "scope": {"verbs": ["test"], "platform": "pc", "environment": "LOCAL_BUILD_TEST"},
           "authority": {"by": "Gary", "recorded": "2026-10-27", "words": "exact words"}, "arm_visual_approval": "UNAPPROVED", "arm_process_evidence": "MISSING_UNRESOLVED",
           "forbids": ["publish", "upload", "promotion", "release_acceptance"], "successors_inherit": False,
           "bound": {k: now[k] for k in ("avatar_id", "manifest_sha256", "fbx_sha256", "staged_fbx_sha256", "prefab", "prefab_sha256", "base_prefabs", "referenced_controllers_and_assets")}}
    (root / L.EXCEPTION_DIR / "x.json").write_text(json.dumps(doc), encoding="utf-8")
    return types.SimpleNamespace(root=root, project=project, manifest=manifest, fbx=fbx, doc=doc, path=root / L.EXCEPTION_DIR / "x.json")


def _manifest(repo):
    return json.loads((repo.root / "manifests" / f"{AVATAR}.json").read_text(encoding="utf-8"))


def test_a_bound_candidate_gets_a_receipt_that_approves_nothing(repo):
    r = require_arm_process(repo.root, repo.manifest, verb="test")
    assert r["status"] == "DIAGNOSTIC_EXCEPTION" and r["arm_visual_approval"] == "UNAPPROVED" and r["arm_process_evidence"] == "MISSING_UNRESOLVED"
    assert r["successors_inherit"] is False and set(r["restrictions"]) == {"publish", "upload", "promotion", "release_acceptance"}
    assert r["verified_bindings"]["referenced_controllers_and_assets"]            # the FX controller and parameters asset are part of the binding


@pytest.mark.parametrize("verb", sorted(DELIVERY_VERBS - {"test"}))
def test_every_other_delivery_verb_still_refuses(repo, verb):
    with pytest.raises(ArmProcessError):
        require_arm_process(repo.root, repo.manifest, verb=verb)


@pytest.mark.parametrize("what", ["fbx", "staged", "prefab", "base_prefab", "fx", "params", "manifest"])
def test_a_changed_candidate_is_refused(repo, what):
    target = {"fbx": repo.fbx, "staged": repo.project / "Assets/P/Model/ship.fbx", "prefab": repo.project / "Assets/P/Prefabs/Rt.prefab",
              "base_prefab": repo.project / "Assets/P/Prefabs/Base.prefab", "fx": repo.project / "Assets/P/Fx/FX.controller",
              "params": repo.project / "Assets/P/Prefabs/Rt_Parameters.asset", "manifest": repo.root / "manifests" / f"{AVATAR}.json"}[what]
    if what in ("fbx", "staged"):
        target.write_bytes(b"OTHER")
    else:
        suffix = "\n" if what == "manifest" else " changed"                     # a manifest stays valid JSON; only its bytes change
        target.write_text(target.read_text(encoding="utf-8", errors="replace") + suffix, encoding="utf-8")
    with pytest.raises(ArmProcessError, match="does not bind this candidate"):
        require_arm_process(repo.root, _manifest(repo), verb="test")


def test_a_new_asset_referenced_by_the_prefab_is_refused(repo):
    extra = repo.project / "Assets/P/Fx/New.controller"
    extra.write_text("x", encoding="utf-8"); _meta(extra, "e" * 32)
    (repo.project / "Assets/P/Prefabs/Base.prefab").write_text((repo.project / "Assets/P/Prefabs/Base.prefab").read_text() + f"more: {{guid: {'e' * 32}}}\n", encoding="utf-8")
    with pytest.raises(ArmProcessError):
        require_arm_process(repo.root, repo.manifest, verb="test")


def test_a_successor_avatar_does_not_inherit_the_exception(repo):
    successor = copy.deepcopy(repo.manifest)
    successor["avatar"]["id"] = AVATAR + "-successor"
    (repo.root / "manifests" / f"{AVATAR}-successor.json").write_text(json.dumps(successor), encoding="utf-8")
    with pytest.raises(ArmProcessError, match="arm mechanics"):                 # the ordinary refusal: no process evidence
        require_arm_process(repo.root, successor, verb="test")


@pytest.mark.parametrize("edit", [lambda d: d.update(successors_inherit=True), lambda d: d["scope"].update(verbs=["test", "build"]), lambda d: d["scope"].update(platform="android"),
                                  lambda d: d["scope"].update(environment="LIVE_SERVER"), lambda d: d.update(arm_visual_approval="APPROVED"), lambda d: d.update(arm_process_evidence="RESOLVED"),
                                  lambda d: d.update(forbids=["publish"]), lambda d: d.update(authority={})])
def test_a_malformed_or_widened_record_is_refused(repo, edit):
    edit(repo.doc)
    repo.path.write_text(json.dumps(repo.doc), encoding="utf-8")
    with pytest.raises(ArmProcessError):
        require_arm_process(repo.root, repo.manifest, verb="test")


def test_publishing_uploading_and_promotion_paths_refuse_while_the_exception_exists(repo):
    for what in ("publish/upload", "promotion", "release acceptance"):
        with pytest.raises(L.ExceptionError, match="never covers"):
            L.refuse_if_active(repo.root, AVATAR, what=what)
    L.refuse_if_active(repo.root, "some-other-avatar", what="publish/upload")   # another avatar is not affected


def test_the_publish_command_refuses_a_candidate_under_the_exception(repo, capsys):
    from factory.avatar import cli
    args = types.SimpleNamespace(login=False, private=True, platform="pc")
    assert cli._publish(repo.root, repo.manifest, args, lambda *_: None) == 1
    assert "DIAGNOSTIC local-test exception" in capsys.readouterr().out


def test_the_gate_refuses_release_motion_and_the_live_server_and_rechecks_the_binding():
    """On the real z2g candidate when this host has it: a release or LIVE_SERVER question is refused with the exception named, whatever else is true."""
    from factory.avatar import humantest, manifest as M
    root = Path(__file__).resolve().parents[3]
    mp = root / "manifests" / "lord-z-ship-z2g.json"
    if not mp.exists() or not (root / L.EXCEPTION_DIR).glob("*.json"):
        pytest.skip("z2g manifest not present")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if not Path(manifest["unity"]["project"]).is_dir():
        pytest.skip("z2g Unity project not present on this host")
    for feature, environment in (("release", "LOCAL_BUILD_TEST"), ("motion", "LOCAL_BUILD_TEST"), ("speech", "LIVE_SERVER")):
        out = humantest.certify(root, manifest, "Windows", environment, feature)
        assert out["result"] == "HUMAN_TEST_NOT_READY"
        assert any("DIAGNOSTIC local-test exception" in r for r in out["refusals"]), out["refusals"]
