"""AF Review lifecycle: static source guarantees + the pure parts of the recompile-during-playback procedure."""
import importlib.util
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
AF = REPO / "unity/review/AFReview"
TOOLS = REPO / "tools/af/unity_review"
RUNTIME = sorted((AF / "Runtime").glob("*.cs")) + [AF / "Editor/AFReviewEditor.cs"]

# the Unity-side sources (unity/review/AFReview) and the tooling (tools/af/unity_review) are TRACKED: a clean checkout runs these


def src(name):
    return (AF / name).read_text(encoding="utf-8")


def load(name):
    sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location(name, TOOLS / (name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- static: the lifecycle object exists and `ready` cannot outlive state

def test_lifecycle_object_owns_initialize_teardown_and_validity():
    lc = src("Runtime/AFReviewLifecycle.cs")
    for needle in ("public class AFReviewLifecycle", "public void Initialize()", "public void Teardown(string why)", "public bool IsValid",
                   "AssemblyReloadEvents.beforeAssemblyReload +=", "AssemblyReloadEvents.afterAssemblyReload +=", "public string ValidateState()",
                   "public void NormalizeSelections()", "RecoverInterruptedCommands", "SessionState.SetString(AFReviewLifecycle.SnapKey"):
        assert needle in lc, needle
    for dep in ("avatar == null", "cam == null", "gest == null", "mIdx.Count == 0", "insts.Count == 0", "cams.Count == 0", "poses.Count == 0",
                "tour.Count == 0", "handler == null", "curM == null", "restM == null"):
        assert dep in lc, dep


def test_ready_is_derived_never_stored():
    rig = src("Runtime/AFReviewRig.cs")
    assert re.search(r"public bool ready \{ get \{ return lc != null && lc\.IsValid; \} \}", rig)
    for f in RUNTIME:
        text = "\n".join(ln.split("//")[0] for ln in f.read_text(encoding="utf-8").splitlines())   # comments may describe the old bug
        assert not re.search(r"\bready\s*=\s*(true|false)\b", text), f.name
        assert not re.search(r"public bool ready\s*;", text), f.name
    assert "void OnEnable() { lc = new AFReviewLifecycle(this); lc.Register();" in rig and "lc.Initialize()" in rig


def test_dependents_are_guarded_before_indexing():
    cams = src("Runtime/AFReviewCameras.cs")
    assert re.search(r"if \(cams\.Count == 0 \|\| insts\.Count == 0 \|\| camIndex < 0 \|\| camIndex >= cams\.Count\) return;", cams)
    rig = src("Runtime/AFReviewRig.cs")
    assert rig.count("AF Review is reinitialising") >= 2
    assert "NormalizeSelections();" in rig and "lc.EnsureValid()" in rig


def test_no_catch_all_suppression_was_added():
    """Every catch names the exception AND logs or reports it. No empty, bare or unnamed catch-all."""
    offenders = []
    for f in RUNTIME + [AF / "Editor/AFReviewDiagnostic.cs"]:
        lines = f.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            if re.search(r"\bcatch\s*(\(\s*Exception\s*\)|\{|\(\s*\))", line):
                offenders.append("%s:%d %s" % (f.name, i + 1, line.strip()))
            m = re.search(r"catch\s*\(\s*Exception\s+(\w+)\s*\)", line)
            if m:
                window = " ".join(lines[i:i + 5])
                if not re.search(r"Debug\.Log(Warning|Error)?\(|res\.error\s*=|sb\.Append\(|throw", window):
                    offenders.append("%s:%d catch (Exception %s) neither logs nor reports: %s" % (f.name, i + 1, m.group(1), line.strip()))
    assert not offenders, "\n".join(offenders)


def test_initialize_failure_leaves_state_failed_and_logged():
    lc = src("Runtime/AFReviewLifecycle.cs")
    body = lc[lc.index("public void Initialize()"):lc.index("// called every frame while not valid")]
    assert "catch (Exception e)" in body and "State = LcState.Failed" in body and "Debug.LogError" in body


def test_selection_validation_lives_in_one_place():
    lc = src("Runtime/AFReviewLifecycle.cs")
    assert lc.count("falling back to") >= 2
    assert "camIndex = f;" in lc
    for f in RUNTIME:
        if f.name == "AFReviewLifecycle.cs":
            continue
        t = f.read_text(encoding="utf-8").replace("camIndex = Mathf.Clamp(i, 0, cams.Count - 1)", "")
        assert "camIndex = Mathf.Clamp" not in t, f.name


def test_editor_window_shows_reinitialising_not_a_stack_trace():
    ed = src("Editor/AFReviewEditor.cs")
    assert "AF Review is reinitialising" in ed and "rig.fatal" not in ed


# ---------------------------------------------------------------- pure: the recompile procedure's helpers

def test_touch_is_whitespace_only_and_restore_is_byte_identical(tmp_path, monkeypatch):
    rt = load("recompile_test")
    script = tmp_path / "AFReviewLayers.cs"
    original = b"// header comment line\nusing System;\nclass X { }\n"
    script.write_bytes(original)
    monkeypatch.setattr(rt, "SCRIPT", script)
    monkeypatch.setattr(rt, "ORIG", tmp_path / "orig.cs")
    rt.touch(3)
    touched = script.read_bytes()
    assert touched != original and touched.replace(b" ", b"") == original.replace(b" ", b"")
    assert touched.split(b"\n", 1)[1] == original.split(b"\n", 1)[1]
    rt.touch(7)
    rt.restore()
    assert script.read_bytes() == original


def test_wait_idle_records_and_drains_foreign_commands(tmp_path, monkeypatch):
    rt = load("recompile_test")
    monkeypatch.setattr(rt, "CMD", tmp_path)
    (tmp_path / "codex-1.json").write_text("{}", encoding="utf-8")
    threading.Timer(0.6, lambda: (tmp_path / "codex-1.json").unlink()).start()
    assert rt.wait_idle(timeout=10) == ["codex-1.json"]


def test_wait_idle_refuses_to_recompile_under_a_running_foreign_command(tmp_path, monkeypatch):
    rt = load("recompile_test")
    monkeypatch.setattr(rt, "CMD", tmp_path)
    (tmp_path / "codex-2.json.running").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="not recompiling under someone else"):
        rt.wait_idle(timeout=1.5)


def test_a_running_command_is_never_called_abandoned_because_of_its_age(tmp_path, monkeypatch):
    """Real inspect commands take >2 minutes on a cold cache. A .running file with no result is RUNNING however old it is."""
    rt = load("recompile_test")
    monkeypatch.setattr(rt, "CMD", tmp_path)
    old = tmp_path / "old.json.running"
    old.write_text("{}", encoding="utf-8")
    os.utime(old, (time.time() - 3600, time.time() - 3600))
    assert rt.queue_state() == ([], ["old.json.running"])
    with pytest.raises(SystemExit, match="not recompiling under someone else") as e:
        rt.wait_idle(timeout=1.5)
    assert "Nothing was cancelled or requeued" in str(e.value) and "--wait-id" in str(e.value)
    assert old.exists()                                                     # the running command was left untouched


def test_a_running_file_with_a_result_is_settled_by_the_lifecycle_receipt_or_completion(tmp_path, monkeypatch):
    rt = load("recompile_test")
    monkeypatch.setattr(rt, "CMD", tmp_path)
    (tmp_path / "x.json.running").write_text("{}", encoding="utf-8")
    (tmp_path / "x.result.json").write_text(json.dumps({"id": "x", "status": "error", "error": "INTERRUPTED: AF Review reloaded its scripts"}), encoding="utf-8")
    assert rt.wait_idle(timeout=2) == []
    (tmp_path / "y.json.running").write_text("{}", encoding="utf-8")            # the result of y arrives while we wait: drained, not abandoned
    threading.Timer(0.6, lambda: (tmp_path / "y.result.json").write_text("{}", encoding="utf-8")).start()
    assert rt.wait_idle(timeout=10) == ["y.json.running"]


def test_log_scan_flags_only_afreview_exceptions():
    rt = load("recompile_test")
    seg = ("ArgumentOutOfRangeException: Index was out of range\n  at System.Collections.Generic.List`1[T].get_Item\n"
           "  at AFReview.AFReviewRig.UpdateClearance (System.Boolean force) in AFReviewCameras.cs:96\n\n"
           "NullReferenceException: x\n  at UnityEngine.UIElements.Something\n")
    hits = [m.group(0) for m in rt.BAD.finditer(seg) if "AFReview" in m.group(0)]
    assert len(hits) == 1 and "UpdateClearance" in hits[0]


def test_interrupted_command_result_is_an_error_the_client_reports(tmp_path):
    rc = load("review_cmd")
    (tmp_path / "x-1.result.json").write_text(json.dumps({"id": "x-1", "status": "error", "error": "INTERRUPTED: AF Review reloaded its scripts"}), encoding="utf-8")
    assert rc.traces(tmp_path, "x-1")
    out = json.loads((tmp_path / "x-1.result.json").read_text(encoding="utf-8"))
    assert out["status"] == "error" and "INTERRUPTED" in out["error"]


def test_asset_hash_compare_detects_a_changed_file(tmp_path, monkeypatch):
    ah = load("asset_hashes")
    (tmp_path / "Assets/AvatarFactory/lord-z-arm-v4").mkdir(parents=True)
    (tmp_path / "Assets/AFReview/Variants/v").mkdir(parents=True)
    a = tmp_path / "Assets/AvatarFactory/lord-z-arm-v4/a.prefab"
    b = tmp_path / "Assets/AFReview/Variants/v/b.fbx"
    a.write_bytes(b"1")
    b.write_bytes(b"2")
    monkeypatch.setattr(ah, "P", tmp_path)
    before = ah.snapshot()
    assert set(before) == {"Assets/AvatarFactory/lord-z-arm-v4/a.prefab", "Assets/AFReview/Variants/v/b.fbx"}
    a.write_bytes(b"changed")
    now = ah.snapshot()
    assert [k for k in before if before[k] != now[k]] == ["Assets/AvatarFactory/lord-z-arm-v4/a.prefab"]
