"""PhysBoneGrabHelper.SetMouseDown NullReferenceException after a script reload: cause, fix (source-level) and the pure parts of the click test."""
import importlib.util
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "unity/review/AFReview/Runtime/AFReviewSdkDynamics.cs"
LIFE = REPO / "unity/review/AFReview/Runtime/AFReviewLifecycle.cs"
SDK_GRAB = REPO / "builds/_unity/lord-z-replay-r1/Packages/com.vrchat.avatars/Runtime/VRCSDK/SDK3A/PhysBoneGrabHelper.cs"


def code(text):
    return "\n".join(line.split("//")[0] for line in text.splitlines())


def test_the_sdk_click_path_dereferences_the_static_manager():
    """The documented cause, checked against the SDK source when the project is present."""
    if not SDK_GRAB.is_file():
        pytest.skip("VRChat SDK package not present (untracked, machine-local)")
    text = SDK_GRAB.read_text(encoding="utf-8-sig")
    assert "PhysBoneManager.Inst.AttemptGrab(" in text and "SetMouseDown(Input.GetMouseButton(0))" in text


def test_repair_acts_only_on_a_stale_singleton_and_uses_the_sdks_own_entry_points():
    t = SRC.read_text(encoding="utf-8")
    c = code(t)
    assert "SDK dynamics singletons healthy" in c and "if (!stale)" in c                      # never acts on a healthy (first-Play) singleton
    assert "SelfStaticIsNull(t)" in c and 'GetMethod("Awake"' in c                            # Awake re-delivery only for a stale manager
    for entry in ('"DynamicsSetup", "RuntimeInit"', '"AvatarDynamicsSetup", "RuntimeInitInitializeEvents"', '"AvatarDynamicsSetup", "RuntimeInitPhysBoneGrabHelper"'):
        assert entry in c, entry
    assert "RuntimeInitializeLoadType.BeforeSceneLoad" in c and "RuntimeInitializeLoadType.AfterSceneLoad" in c       # Unity's order
    assert c.index("Invoke(o, null)") < c.index("DestroyImmediate(go)") < c.index("e.Value.Invoke(null, null)")       # awake -> destroy orphans -> SDK init
    assert "PhysBoneManager" in t and "ContactManager" in t and "OnDestroy" in t                                  # the reason is documented


def test_repair_suppresses_nothing_and_disables_nothing():
    c = code(SRC.read_text(encoding="utf-8"))
    assert not re.search(r"\bcatch\b", c.replace("catch (ReflectionTypeLoadException ex)", ""))                  # no catch-all; the one typed catch logs
    assert "catch (ReflectionTypeLoadException ex) { Debug.LogWarning(" in c
    assert ".enabled = false" not in c and "SetActive(false)" not in c                                           # PhysBones / managers are never disabled
    assert "throw new InvalidOperationException" in c                                                            # failure is loud, not hidden (Initialize logs the exception and fails the lifecycle)


def test_a_failed_singleton_postcondition_throws_instead_of_reporting_valid():
    """Audit finding: `STILL NULL` used to be logged and returned, so the lifecycle marked itself valid while the first click threw."""
    c = code(SRC.read_text(encoding="utf-8"))
    assert re.search(r"static void RequireSingletonsRestored\(bool restored, string description\)\s*\{\s*if \(!restored\) throw new InvalidOperationException\(", c)
    body = c[c.index("internal string RepairSdkDynamics()"):]
    assert "RequireSingletonsRestored(ok, msg);" in body
    assert body.index("RequireSingletonsRestored(ok, msg);") < body.index("return msg;")                           # the check comes BEFORE any successful return
    assert "STILL NULL" in SRC.read_text(encoding="utf-8")                                                       # the failing description still names the state
    life = code(LIFE.read_text(encoding="utf-8"))
    body = life[life.index("public void Initialize()"):life.index("public bool EnsureValid()")]
    assert body.index("rig.RepairSdkDynamics()") < body.index("catch (Exception e)") and "State = LcState.Failed" in body   # an exception fails the lifecycle


def test_repair_runs_inside_the_lifecycle_after_initialisation_and_its_test_hook_defaults_off():
    life = code(LIFE.read_text(encoding="utf-8"))
    assert "SdkNote = rig.RepairSdkDynamics();" in life and life.index("rig.Init();") < life.index("RepairSdkDynamics")
    sdk = SRC.read_text(encoding="utf-8")
    assert 'SessionState.GetBool("AFReview.sdkRepairOff", false)' in sdk                                          # default: repair ON
    cmds = (REPO / "unity/review/AFReview/Runtime/AFReviewCommands.cs").read_text(encoding="utf-8")
    assert '"sdk-repair-off"' in cmds and '"physbones"' in cmds


def load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "tools/af/unity_review" / (name + ".py"))
    sys.path.insert(0, str(REPO))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_click_test_scan_flags_physbone_and_afreview_exceptions_only(tmp_path):
    ct = load("click_test")
    log = tmp_path / "log.txt"
    log.write_bytes(b"before\n")
    off = log.stat().st_size
    with open(log, "ab") as f:
        f.write(b"NullReferenceException: Object reference not set\n  at VRC.SDK3.Dynamics.PhysBone.PhysBoneGrabHelper.SetMouseDown (System.Boolean state) in PhysBoneGrabHelper.cs:70\n\n"
                + b"filler\n" * 16 + b"NullReferenceException: x\n  at UnityEngine.UIElements.Something\n\n"
                + b"filler\n" * 16 + b"ArgumentOutOfRangeException: y\n  at AFReview.AFReviewRig.UpdateClearance in AFReviewCameras.cs:96\n")
    seg, hits = ct.scan(log, off)
    assert len(hits) == 2 and "SetMouseDown" in hits[0] and "UpdateClearance" in hits[1]
    assert "before" not in seg


def test_click_test_reports_a_missing_editor_window_cleanly(monkeypatch, capsys):
    ct = load("click_test")
    monkeypatch.setattr(ct, "find_window", lambda fragment: None)
    assert ct.main(["--clicks", "1", "--log", "nowhere"]) == 2
    assert "no editor window found" in capsys.readouterr().out


def test_recompile_touch_resnapshots_the_current_script_never_a_stale_copy(tmp_path, monkeypatch):
    rt = load("recompile_test")
    script = tmp_path / "s.cs"
    stale = tmp_path / "orig.cs"
    stale.write_bytes(b"// OLD VERSION\nold code\n")                       # a leftover snapshot of an older script
    script.write_bytes(b"// header\nnew code\n")
    monkeypatch.setattr(rt, "SCRIPT", script)
    monkeypatch.setattr(rt, "ORIG", stale)
    rt.touch(2)
    rt.restore()
    assert script.read_bytes() == b"// header\nnew code\n"                  # restored to the CURRENT content, not the stale snapshot
