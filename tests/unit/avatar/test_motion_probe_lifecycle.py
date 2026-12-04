"""The motion probe measures a DISPOSABLE copy of the prefab and the host proves the persistent source did not move.

`record_not_live` instance. On 2026-10-01 `motion-probe` returned PASS and the persistent face-finish prefab nevertheless changed on
disk (sha256 1996a378... -> 7a66b986...). `MotionProbe.cs` loaded the prefab ASSET with `AssetDatabase.LoadAssetAtPath` and posed the
returned object (a HumanPoseHandler, transform writes, `SetBlendShapeWeight`), then wrote a report that bound only the BEFORE hash.
Numerical restoration of poses and weights is not byte preservation, and nothing compared the file after Unity exited.

The C# cannot be compiled here (Unity is root's), so the source half is asserted structurally on `MotionProbe.cs`; the host half is
behavioural. Neither claims the exact mutated field: that is unknown and is deliberately not asserted.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

from factory.avatar import bridge

pytestmark = pytest.mark.record_not_live

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = (REPO_ROOT / "unity" / "bridge" / "MotionProbe.cs").read_text(encoding="utf-8")


def method(name):
    start = SRC.index(name)
    depth, i = 0, SRC.index("{", start)
    first = i
    while True:
        c = SRC[i]
        depth += (c == "{") - (c == "}")
        if depth == 0:
            return SRC[first:i + 1]
        i += 1


# ------------------------------------------------------------------ the C# lifecycle (structural)
def test_the_edit_mode_probe_poses_a_disposable_copy_and_never_the_persistent_asset():
    body = method("public static void MotionProbe()")
    assert "PrefabUtility.LoadPrefabContents(prefabPath)" in body
    assert "AssetDatabase.LoadAssetAtPath" not in body and "ResolveAvatarRootForProbe" not in body, "the asset is never the object that gets posed"
    assert "root = _probeContents;" in body


def test_the_copy_is_unloaded_without_saving_on_both_the_success_and_the_exception_path():
    dispose = method("private static void DisposeProbeContents()")
    assert "PrefabUtility.UnloadPrefabContents(contents)" in dispose and "_poseRoot = null;" in dispose and "_rtRoot = null;" in dispose
    body = method("public static void MotionProbe()")
    ok_path, catch_path = body[:body.index("catch (Exception exc)\n            {\n                DisposeProbeContents();")], body[body.index("catch (Exception exc)\n            {\n                DisposeProbeContents();"):]
    assert "DisposeProbeContents();" in ok_path and "DisposeProbeContents();" in catch_path
    assert ok_path.index("DisposeProbeContents();") < ok_path.index("SourceIntegrity(sourceBefore)") < ok_path.index("Write(_testOut, report.ToString())") < ok_path.index("EditorApplication.Exit(ok ? 0 : 1)")
    assert catch_path.index("DisposeProbeContents();") < catch_path.index("Write(_testOut")


def test_nothing_in_the_probe_saves_an_asset():
    for forbidden in ("SaveAssets", "SaveAssetIfDirty", "SavePrefab", "SaveAsPrefabAsset", "ApplyPrefabInstance", "EditorUtility.SetDirty", "AssetDatabase.WriteImportSettings"):
        assert forbidden not in SRC, forbidden


def test_the_persistent_source_is_hashed_before_the_first_pose_and_again_after_the_copy_is_gone():
    body = method("public static void MotionProbe()")
    assert body.index("SourceDigests(root, prefabPath)") < body.index("BeginPoseTransforms(root, plan)")
    assert "BindingFacts(root, planPath, planSha, prefabPath)" in body
    integrity = method("private static JsonObj SourceIntegrity(")
    assert "FileSha(pair.Key)" in integrity and "Errors.Add(" in integrity and '"sha256_before"' in integrity and '"sha256_after"' in integrity
    digests = method("private static Dictionary<string, string> SourceDigests(")
    assert "digests[prefabPath] = FileSha(prefabPath)" in digests and "AssetDatabase.GetAssetPath(smr.sharedMesh)" in digests


def test_the_play_probe_keeps_its_own_compatible_entry_points():
    play = (REPO_ROOT / "unity" / "bridge" / "PlayProbe.cs").read_text(encoding="utf-8")
    assert "ResolveAvatarRootForProbe()" in play and "BindingFacts(root, planPath, planSha)" in play
    assert re.search(r"private static GameObject ResolveAvatarRootForProbe\(\)", SRC) and re.search(r"BindingFacts\(GameObject root, string planPath,\s+string planSha\)\s*\n", SRC)


# ------------------------------------------------------------------ the host guard (behavioural)
def _project(tmp_path, prefab=b"prefab-v1", model=b"fbx-v1"):
    (tmp_path / "Assets").mkdir(parents=True, exist_ok=True)
    (tmp_path / "Assets" / "a.prefab").write_bytes(prefab)
    (tmp_path / "Assets" / "a.fbx").write_bytes(model)
    sha = bridge._file_sha256
    return {"binding": {"prefab": {"path": "Assets/a.prefab", "sha256": sha(tmp_path / "Assets" / "a.prefab")},
                        "model_assets": [{"path": "Assets/a.fbx", "sha256": sha(tmp_path / "Assets" / "a.fbx")}]},
            "result": "PASS", "errors": []}


def test_an_unchanged_persistent_source_is_confirmed_after_exit(tmp_path):
    report = _project(tmp_path)
    got = bridge.source_integrity(tmp_path, report)
    assert got["unchanged"] is True and not got["problems"] and len(got["assets"]) == 2
    assert all(row["sha256_recorded"] == row["sha256_after_exit"] for row in got["assets"])


def test_a_prefab_that_changed_after_the_pass_report_was_written_is_detected(tmp_path):
    """THE INCIDENT, as a fixture: the report binds the BEFORE hash and the file is re-serialised afterwards."""
    report = _project(tmp_path)
    (tmp_path / "Assets" / "a.prefab").write_bytes(b"prefab-v1 re-serialised at shutdown")
    got = bridge.source_integrity(tmp_path, report)
    assert got["unchanged"] is False
    assert any("a.prefab" in p and "changed after the probe bound it" in p for p in got["problems"])
    row = next(r for r in got["assets"] if r["kind"] == "prefab")
    assert row["sha256_recorded"] != row["sha256_after_exit"] and row["unchanged"] is False, "both hashes are retained as evidence"


def test_a_changed_model_asset_a_missing_file_and_a_missing_recorded_hash_are_each_refused(tmp_path):
    report = _project(tmp_path)
    (tmp_path / "Assets" / "a.fbx").write_bytes(b"other model")
    assert bridge.source_integrity(tmp_path, report)["unchanged"] is False
    report = _project(tmp_path)
    (tmp_path / "Assets" / "a.prefab").unlink()
    assert any("missing after the probe" in p for p in bridge.source_integrity(tmp_path, report)["problems"])
    report = _project(tmp_path)
    report["binding"]["prefab"]["sha256"] = None
    assert any("no recorded sha256" in p for p in bridge.source_integrity(tmp_path, report)["problems"])
    assert bridge.source_integrity(tmp_path, {"binding": {}})["unchanged"] is False, "a report that binds nothing cannot be re-checked"


def test_the_probe_reporting_its_own_source_change_is_refused_even_if_the_files_now_match(tmp_path):
    report = _project(tmp_path)
    report["source_integrity"] = {"unchanged": False, "changed": ["Assets/a.prefab"]}
    got = bridge.source_integrity(tmp_path, report)
    assert got["unchanged"] is False and got["probe_reported"] is False




# ------------------------------------------------------------------ the run and the CLI boundary: a mutated source is never filed or certified
class _Ran:
    def __init__(self, argv, returncode=0):
        self.argv, self.returncode, self.stdout, self.stderr = tuple(argv), returncode, "", ""


@pytest.fixture
def probe_world(tmp_path, monkeypatch):
    """A repo with a Unity project holding a prefab and a model; a runner that plays Unity: it writes a valid PASS report that binds the
    BEFORE hashes, then (optionally) re-serialises the prefab afterwards."""
    from factory.motion import handprobe
    project = tmp_path / "builds" / "_unity" / "p"
    (project / "Assets").mkdir(parents=True)
    (tmp_path / "manifests").mkdir()
    prefab, model = project / "Assets" / "a.prefab", project / "Assets" / "a.fbx"
    prefab.write_bytes(b"prefab as measured")
    model.write_bytes(b"fbx as measured")
    manifest = {"avatar": {"id": "an-avatar"}, "unity": {"project": "builds/_unity/p", "prefab": "Assets/a.prefab"}, "_path": str(tmp_path / "manifests" / "an-avatar.json")}
    monkeypatch.setattr(bridge, "find_editor", lambda r, pins_path=None: {"version": "v", "path": "u.exe"})
    monkeypatch.setattr(bridge, "sync_bridge", lambda r, p: {"files": []})
    monkeypatch.setattr(handprobe, "write_plan", lambda *a, **k: {"plan": {"hands": []}, "path": "hand-plan.json", "sha256": "p" * 64})
    monkeypatch.setattr(handprobe, "evaluate", lambda report, *a, **k: {"schema": "af-hand-acceptance/1", "execution": "COMPLETED" if report else "NOT_RUN", "acceptance": "ACCEPTED" if report else "UNMEASURED", "failures": [], "checked": []})
    world = {"root": tmp_path, "project": project, "manifest": manifest, "mutate_after": False, "mutate_before": False}

    def runner(argv, **kwargs):
        out = Path(argv[argv.index("-afOut") + 1])
        if world["mutate_before"]:
            prefab.write_bytes(b"prefab changed by an earlier launch, BEFORE the probe hashed it")
        report = {"schema": "af-unity-motion/1", "result": "PASS", "errors": [],
                  "binding": {"prefab": {"path": "Assets/a.prefab", "sha256": bridge._file_sha256(prefab)},
                              "model_assets": [{"path": "Assets/a.fbx", "sha256": bridge._file_sha256(model)}]}}
        if world.get("failed_no_binding"):
            # the C# exception path of the 836c2b49 probe: schema, FAILED, errors, and NO binding
            report = {"schema": "af-unity-motion/1", "result": "FAILED", "errors": ["System.Exception: a probe step threw"]}
        out.write_text(json.dumps(report), encoding="utf-8")
        if world["mutate_after"]:
            prefab.write_bytes(b"prefab re-serialised by Unity at shutdown, AFTER the PASS report was written")
        return _Ran(argv, 0)

    world["runner"] = runner
    world["prefab"] = prefab
    return world


def test_run_raises_and_keeps_the_raw_report_when_the_prefab_changes_after_the_pass_report(probe_world):
    probe_world["mutate_after"] = True
    with pytest.raises(bridge.BridgeError) as why:
        bridge.run(probe_world["root"], probe_world["manifest"], verb="motion-probe", runner=probe_world["runner"])
    assert "persistent Unity source could not be shown unchanged" in str(why.value) and "a.prefab" in str(why.value) and "NOT filed or certified" in str(why.value)
    evidence = probe_world["root"] / "builds" / "_avatar" / "an-avatar"
    raw = json.loads((evidence / "motion-probe-report.json").read_text(encoding="utf-8"))
    assert raw["result"] == "PASS", "the C# report is incident evidence: it is never edited into a failure, a PASS or deleted"
    kept = list(evidence.glob("motion-probe-report.SOURCE-CHANGED-*.json"))
    assert len(kept) == 1 and json.loads(kept[0].read_text(encoding="utf-8")) == raw
    sidecar = json.loads((evidence / "motion-probe-source-integrity.json").read_text(encoding="utf-8"))
    row = next(r for r in sidecar["assets"] if r["kind"] == "prefab")
    assert sidecar["unchanged"] is False and row["sha256_recorded"] != row["sha256_after_exit"] and sidecar["report"]["sha256"]
    assert not (evidence / "motion-probe-acceptance.json").exists(), "the judge never ran, so nothing can turn this back into PASS"


def test_through_the_real_cli_a_mutated_source_has_no_successful_verdict_and_files_nothing(probe_world, monkeypatch, capsys):
    from factory.avatar import cli
    filed = []
    monkeypatch.setattr(cli, "_load", lambda repo_root, avatar_id: probe_world["manifest"])
    monkeypatch.setattr(cli, "_record_unity_sweep", lambda *a, **k: filed.append(a))
    monkeypatch.setattr(bridge, "run", (lambda real: lambda *a, **k: real(*a, runner=probe_world["runner"], **{x: y for x, y in k.items() if x != "runner"}))(bridge.run))
    probe_world["mutate_after"] = True
    code = cli.main(["--repo-root", str(probe_world["root"]), "motion-probe", "an-avatar", "--json"])
    out = capsys.readouterr().out
    assert code == 1 and '"result": "BLOCKED"' in out and "persistent Unity source could not be shown unchanged" in out
    assert filed == [], "no unity.humanoid_sweep evidence may be filed from a probe whose source moved"
    assert not list((probe_world["root"] / "builds").rglob("*humanoid_sweep*"))


def test_the_same_run_with_an_unchanged_source_is_filed_so_the_veto_is_known_to_discriminate(probe_world, monkeypatch, capsys):
    from factory.avatar import cli
    filed = []
    monkeypatch.setattr(cli, "_load", lambda repo_root, avatar_id: probe_world["manifest"])
    monkeypatch.setattr(cli, "_record_unity_sweep", lambda *a, **k: filed.append(a))
    monkeypatch.setattr(bridge, "run", (lambda real: lambda *a, **k: real(*a, runner=probe_world["runner"], **{x: y for x, y in k.items() if x != "runner"}))(bridge.run))
    code = cli.main(["--repo-root", str(probe_world["root"]), "motion-probe", "an-avatar", "--json"])
    out = capsys.readouterr().out
    assert code == 0 and len(filed) == 1 and '"result": "PASS"' in out
    sidecar = json.loads((probe_world["root"] / "builds" / "_avatar" / "an-avatar" / "motion-probe-source-integrity.json").read_text(encoding="utf-8"))
    assert sidecar["unchanged"] is True and not list((probe_world["root"] / "builds" / "_avatar" / "an-avatar").glob("*SOURCE-CHANGED*"))


def test_a_changed_model_asset_blocks_the_run_too(probe_world):
    runner = probe_world["runner"]

    def mutate_model(argv, **kw):
        ran = runner(argv, **kw)
        (probe_world["project"] / "Assets" / "a.fbx").write_bytes(b"model changed after")
        return ran
    with pytest.raises(bridge.BridgeError, match="a.fbx"):
        bridge.run(probe_world["root"], probe_world["manifest"], verb="motion-probe", runner=mutate_model)


def test_a_change_made_before_the_probe_hashed_is_caught_by_the_hosts_own_prelaunch_baseline(probe_world):
    """The report binds whatever the probe saw first; only a hash taken by the host BEFORE the launch can reveal an earlier change."""
    probe_world["mutate_before"] = True
    with pytest.raises(bridge.BridgeError, match="pre-launch"):
        bridge.run(probe_world["root"], probe_world["manifest"], verb="motion-probe", runner=probe_world["runner"])
    sidecar = json.loads((probe_world["root"] / "builds" / "_avatar" / "an-avatar" / "motion-probe-source-integrity.json").read_text(encoding="utf-8"))
    host = next(r for r in sidecar["assets"] if r["kind"] == "host_baseline")
    assert host["unchanged"] is False and host["sha256_recorded"] != host["sha256_after_exit"]


def test_the_host_baseline_is_taken_once_before_the_first_launch_and_never_refreshed():
    import inspect
    src = inspect.getsource(bridge.run)
    assert src.count("host_baseline = {") == 1 and src.index("host_baseline = {") < src.index("ran = runner(list(command)")
    assert src.count("host_baseline = ") == 2, "assigned (None, then the dict) once each; the handoff retry reuses it"


def test_unreadable_baselines_never_compare_equal_as_none(tmp_path):
    report = _project(tmp_path)
    got = bridge.source_integrity(tmp_path, report, baseline={"Assets/missing.prefab": None})
    assert got["unchanged"] is False and any("could not be read before the launch" in p for p in got["problems"])
    gone = bridge.source_integrity(tmp_path, {"binding": {"prefab": {"path": "Assets/none.prefab", "sha256": None}}})
    assert gone["unchanged"] is False


def test_a_failed_unload_of_the_copy_fails_the_probe_rather_than_warning():
    dispose = method("private static void DisposeProbeContents()")
    assert 'Errors.Add("unloading the disposable prefab copy' in dispose and "Warnings.Add" not in dispose


# ------------------------------------------------------------------ the exception path: a FAILED report with no binding must not reach filing
def _cli_main(world, monkeypatch):
    from factory.avatar import cli
    filed = []
    monkeypatch.setattr(cli, "_load", lambda repo_root, avatar_id: world["manifest"])
    monkeypatch.setattr(cli, "_record_unity_sweep", lambda *a, **k: filed.append(a))
    monkeypatch.setattr(bridge, "run", (lambda real: lambda *a, **k: real(*a, runner=world["runner"], **{x: y for x, y in k.items() if x != "runner"}))(bridge.run))
    return cli, filed


def test_a_failed_no_binding_report_plus_a_prefab_mutation_is_blocked_and_never_filed(probe_world, monkeypatch, capsys):
    """Reviewer repro on 836c2b49: the exception-path report discards the binding, the guard used to skip, and the mutated evidence
    still reached `_record_unity_sweep`. The host baseline is now checked unconditionally."""
    cli, filed = _cli_main(probe_world, monkeypatch)
    probe_world["failed_no_binding"] = True
    probe_world["mutate_after"] = True
    code = cli.main(["--repo-root", str(probe_world["root"]), "motion-probe", "an-avatar", "--json"])
    out = capsys.readouterr().out
    assert code == 1 and '"result": "BLOCKED"' in out and "pre-launch" in out
    assert filed == [], "mutated evidence must not reach the normal filing path"
    evidence = probe_world["root"] / "builds" / "_avatar" / "an-avatar"
    raw = json.loads((evidence / "motion-probe-report.json").read_text(encoding="utf-8"))
    assert raw["result"] == "FAILED" and "binding" not in raw, "the raw diagnostic report is preserved exactly as the probe wrote it"
    assert len(list(evidence.glob("motion-probe-report.SOURCE-CHANGED-*.json"))) == 1
    sidecar = json.loads((evidence / "motion-probe-source-integrity.json").read_text(encoding="utf-8"))
    assert sidecar["unchanged"] is False and any(r["kind"] == "host_baseline" and not r["unchanged"] for r in sidecar["assets"])


def test_policy_a_filable_report_with_no_binding_fails_closed_even_when_the_asset_is_unchanged(probe_world, monkeypatch, capsys):
    """EXPLICIT POLICY: a report that carries a schema (so it would be filed) but binds no persistent source cannot be shown to describe an
    untouched source, so the run is blocked rather than filed. The raw report is preserved and nothing is hand-edited."""
    cli, filed = _cli_main(probe_world, monkeypatch)
    probe_world["failed_no_binding"] = True
    code = cli.main(["--repo-root", str(probe_world["root"]), "motion-probe", "an-avatar", "--json"])
    out = capsys.readouterr().out
    assert code == 1 and '"result": "BLOCKED"' in out and "binds nothing" in out
    assert filed == []
    evidence = probe_world["root"] / "builds" / "_avatar" / "an-avatar"
    assert json.loads((evidence / "motion-probe-report.json").read_text(encoding="utf-8"))["result"] == "FAILED"


def test_no_report_at_all_is_still_no_report_when_the_source_is_unchanged_and_blocked_when_it_moved(probe_world):
    def no_report(argv, **kw):
        if probe_world["mutate_after"]:
            probe_world["prefab"].write_bytes(b"changed with no report written")
        return _Ran(argv, 1)
    record = bridge.run(probe_world["root"], probe_world["manifest"], verb="motion-probe", runner=no_report)
    assert record["result"] == "NO_REPORT" and record["source_integrity"]["unchanged"] is True
    probe_world["mutate_after"] = True
    with pytest.raises(bridge.BridgeError, match="pre-launch"):
        bridge.run(probe_world["root"], probe_world["manifest"], verb="motion-probe", runner=no_report)


def test_the_normal_success_still_passes_after_the_unconditional_guard(probe_world, monkeypatch, capsys):
    cli, filed = _cli_main(probe_world, monkeypatch)
    assert cli.main(["--repo-root", str(probe_world["root"]), "motion-probe", "an-avatar", "--json"]) == 0
    assert len(filed) == 1 and '"result": "PASS"' in capsys.readouterr().out


def test_the_csharp_exception_path_keeps_the_binding_it_had_but_the_host_does_not_rely_on_it():
    body = method("public static void MotionProbe()")
    catch_path = body[body.index("catch (Exception exc)\n            {\n                DisposeProbeContents();"):]
    assert 'failed.Set("binding", _probeBinding)' in catch_path and "_probeBinding = null;" in body and "_probeBinding =\n" in body
