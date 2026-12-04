"""AF Review integrity repair: pose normalisation, reload-safe neutral, selection cap, the `inspect` op, and the NEGATIVE cases of the live validators.

Host only: static assertions on the C# source and pure-Python checks of the validators. Nothing here starts Unity. The live procedure is in
tools/af/unity_review/recompile_test.py (numeric checks) and click_test.py (delivered-click evidence).
"""
import copy
import importlib.util
import json
import math
import re
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
RT = REPO / "unity/review/AFReview/Runtime"
TOOLS = REPO / "tools/af/unity_review"


def code(name):
    return "\n".join(line.split("//")[0] for line in (RT / name).read_text(encoding="utf-8").splitlines())


def load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / (name + ".py"))
    sys.path.insert(0, str(REPO))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- 1. pose normalisation (static)

def test_the_captured_pose_is_made_root_relative_once_before_it_is_stored():
    v = code("AFReviewViews.cs")
    make = v[v.index("Inst MakeInst("):v.index("void CaptureBindPose")]
    assert "n.handler.GetHumanPose(ref n.restPose);" in make
    assert make.index("GetHumanPose(ref n.restPose)") < make.index("WorldToRootRelative(n.animator, root, ref n.restPose)") < make.index("n.restM = (float[])n.restPose.muscles.Clone()")
    helper = v[v.index("public static void WorldToRootRelative"):]
    helper = helper[:helper.index("}")]
    assert "Quaternion.Inverse(root.rotation)" in helper
    assert "p.bodyPosition = inv * (p.bodyPosition - root.position / an.humanScale);" in helper
    assert "p.bodyRotation = inv * p.bodyRotation;" in helper


def test_the_round_trip_and_the_transform_assumptions_are_verified_not_assumed():
    v = code("AFReviewViews.cs")
    make = v[v.index("Inst MakeInst("):v.index("public static void WorldToRootRelative")]
    assert "non-uniform root scale" in make and "throw new Exception" in make            # nonuniform scale is refused, never silently assumed
    assert "n.handler.SetHumanPose(ref n.restPose);" in make and "n.roundTripDelta" in make
    assert re.search(r"if \(n\.roundTripDelta > 0\.01f \|\| rtAng > 1f\) throw new Exception", make)   # a wrong normalisation fails loudly at load


def test_no_raw_handler_pose_reaches_set_human_pose_without_conversion():
    """Every GetHumanPose in the runtime is followed by the world->root conversion (or is the read-only inspect, which converts too)."""
    for f in RT.glob("*.cs"):
        t = code(f.name)
        for m in re.finditer(r"GetHumanPose\(ref (\w+(?:\.\w+)*)\)", t):
            if m.group(1) == "ap":      # AFReviewLayers: reads the Animator-driven MUSCLES only (finger values); the body pose is neither read nor written back
                assert "ap.bodyPosition" not in t and "ap.bodyRotation" not in t and "SetHumanPose(ref ap)" not in t
                continue
            assert ("WorldToRootRelative(" in t[m.end():m.end() + 160]) or "WorldToRootRelative(n.animator, root, ref hp)" in t[m.start() - 200:m.end() + 120], "%s: %s" % (f.name, m.group(0))


# ---------------------------------------------------------------- 2. reload restores the authored neutral (static)

def test_the_neutral_local_transforms_are_captured_before_the_handler_touches_the_body():
    v = code("AFReviewViews.cs")
    make = v[v.index("Inst MakeInst("):v.index("public static void WorldToRootRelative")]
    assert make.index("n.nTr = trs;") < make.index("new HumanPoseHandler(") < make.index("GetHumanPose(ref n.restPose)")
    assert "t != root" in make                                                          # only descendants: the scene placement of the root is not rewritten
    assert "localScale" in make and "localRotation" in make and "localPosition" in make


def test_teardown_restores_neutral_and_authored_blendshapes_before_disposing_the_handler():
    lc = code("AFReviewLifecycle.cs")
    td = lc[lc.index("internal void LifecycleTeardown()"):lc.index("void RestoreNeutral(Inst n)")]
    assert td.index("RestoreNeutral(n)") < td.index("n.handler.Dispose()")
    assert "n.go == avatar" in td[:td.index("RestoreNeutral(n)") + 40]                # the surviving SCENE avatar; variants are destroyed anyway
    rn = lc[lc.index("void RestoreNeutral(Inst n)"):lc.index("static void DestroyNow")]
    assert "n.nPos[i]" in rn and "n.nRot[i]" in rn and "n.nScl[i]" in rn and "ResetBlendshapes(n);" in rn
    assert "restPose" not in rn and "SetHumanPose" not in rn                            # never restores a posed/round-tripped matrix as neutral
    assert "AssetDatabase" not in rn and "SaveAssets" not in rn                          # scene instance only: no source asset is written


def test_rest_arrays_are_not_aliased():
    r = code("AFReviewRig.cs")
    assert "restPose.muscles = (float[])prim.restM.Clone();" in r
    assert "restM = (float[])prim.restM.Clone()" in r and "curM = (float[])restM.Clone()" in r
    v = code("AFReviewViews.cs")
    assert "n.restPose.muscles = (float[])n.restM.Clone();" in v
    assert "float[] a; if (s == null || !n.authoredBs.TryGetValue(s, out a)) continue;" in r      # ResetBlendshapes tolerates a torn-down renderer


# ---------------------------------------------------------------- 3. selection cap, defaults, focus (static)

def test_new_variants_are_hidden_by_default_and_only_the_explicit_baseline_set_starts_shown():
    r = code("AFReviewRig.cs")
    assert re.search(r"public int layer; public Camera cam; public bool visible;", r)       # no `= true`
    v = code("AFReviewViews.cs")
    assert 'BaselineSet = { "current", "baseline-nm", "gesture", "canda" }' in v       # normalmap is redundant; gesture (controller-driven) and canda are the other two
    assert "if (applyDefaults && BaselineSet.Contains(name) && SelectedCount < MaxVisible) n.visible = true;" in v
    assert "public string ScanVariants(bool applyDefaults = false)" in v
    assert "ScanVariants(true);" in r and r.count("ScanVariants(true)") == 1                # only Init, never a later arrival
    assert "ScanVariants(true)" not in v and "ScanVariants(true)" not in code("AFReviewCommands.cs")
    assert "prim.visible = true;" in r


def test_selection_is_capped_atomically_and_never_silently_truncated():
    v = code("AFReviewViews.cs")
    assert "public const int MaxVisible = 4;" in v
    assert "vis.Take(12)" not in v and "vis.Count > 12" not in v and "only the first 12" not in v
    sv = v[v.index("public string SetVisible("):v.index("public string FocusCandidate")]
    assert sv.index("unknown candidate(s)") < sv.index("nothing changed") and "want.Count > MaxVisible" in sv
    assert sv.index("want.Count > MaxVisible") < sv.index("n.visible = want.Contains(n.id)")   # validation precedes the only mutation
    assert sv.count("n.visible =") == 1
    cmds = code("AFReviewCommands.cs")
    show = cmds[cmds.index('case "show":'):cmds.index('case "focus":')]
    assert "SetVisible(op.ids)" in show and "throw new Exception(" in show and "n.visible = op.ids.Contains" not in show
    assert "selected=" in show and "drawn=" in show and "SelectedCount != tiles.Count" in show
    en = v[v.index("void EnforceSelectionCap()"):v.index("public Inst Focus")]
    assert "Warn(" in en                                                                      # a path that bypasses SetVisible is loud, not silent
    life = code("AFReviewLifecycle.cs")
    assert "EnforceSelectionCap();" in life[life.index("public void NormalizeSelections()"):]
    assert "EnforceSelectionCap();" in v[v.index("void ComputeTiles()"):v.index("void EnsureCam")]


def test_any_candidate_can_be_focused_and_drawn_including_the_last():
    v = code("AFReviewViews.cs")
    fc = v[v.index("public string FocusCandidate"):v.index("void TryToggleVisible")]
    assert "insts.FindIndex(n => n.id == id)" in fc and "focusIdx = i;" in fc
    assert "SelectedCount >= MaxVisible" in fc and "ev.visible = false;" in fc and "hid " in fc    # the evicted candidate is named in the note
    assert "n != insts[0]" in fc                                                              # the primary is never the one swapped out
    cmds = code("AFReviewCommands.cs")
    assert "FocusCandidate(op.name" in cmds[cmds.index('case "focus":'):cmds.index('case "repro":')]
    assert "FocusCandidate(n.id)" in v


def test_panel_toggle_refuses_visibly_instead_of_exceeding_the_cap():
    v = code("AFReviewViews.cs")
    tg = v[v.index("void TryToggleVisible"):v.index("void EnforceSelectionCap")]
    assert "SelectedCount >= MaxVisible" in tg and "statusMsg" in tg and "SelectedCount <= 1" in tg


# ---------------------------------------------------------------- 4. the inspect op (static)

def test_the_inspect_op_reports_root_relative_numbers_and_the_bind_baseline():
    c = code("AFReviewCommands.cs")
    assert 'schema = "af-review-inspect/1"' in c and 'case "inspect":' in c
    bi = c[c.index("InspectFile BuildInspect"):c.index("string ShotInfo")]
    for needle in ("WorldToRootRelative(n.animator, root, ref hp)", "root.InverseTransformPoint(t.position)", "inv * t.rotation", "restMuscles = (float[])n.restM.Clone()",
                   "GetBlendShapeWeight", "authoredBs", "n.bind.TryGetValue", "strainMaxDev", "centroid", "roundTripDelta", "restDeltaVsPrimary", "sameFbxAsPrimary", "musclesVsRestMax"):
        assert needle in bi, needle
    assert "SetHumanPose" not in bi and "SetBlendShapeWeight" not in bi and "Apply(" not in bi       # read-only
    for note in ("selection=selected:", "editor=playing:"):
        assert note in c
    # drive metadata + Humanoid signature + stable renderer paths + settling (a controller-driven neutral is the controller's Idle, not the authored bind)
    for needle in ("r.humanSig = HumanSig(n)", 'r.driveKind = r.viaLayer ? "gesture-layer" : "muscle"', "r.animatorController =", "r.inTransition = InTransition(n)", "r.layerNote =",
                   "RelPath(root, s.transform)", "GetSiblingIndex()", "r.absentBones = absent.ToArray()", "muscleCount = HumanTrait.MuscleCount"):
        assert needle in c, needle
    op = c[c.index('case "inspect":'):c.index('case "shot":')]
    assert "InTransition(x)" in op and op.index("InTransition(x)") < op.index("BuildInspect(")          # settle BEFORE reading
    assert "smr = s.name" not in c                                                                      # never the bare display name


# ---------------------------------------------------------------- 6. record: the full target list is independent of the interactive cap (static)

def test_record_binds_its_targets_independently_of_interactive_visibility():
    lay = code("AFReviewLayers.cs")
    rec = lay[lay.index("IEnumerator DoRecord("):]
    assert "var roster = insts.ToList();" in rec and "CompareTargets(c)" in rec
    assert "x.visible)" not in rec and "insts.Where(x => x.visible)" not in rec                        # never re-derived from visibility (which is capped)
    assert "Take(MaxVisible)" not in rec and "Take(4)" not in rec
    assert "foreach (var n in targets)" in rec                                                          # EVERY target, including the last of 17
    tg = lay[lay.index("public List<Inst> CompareTargets"):lay.index("public void HoldCompare")]
    assert "insts.ToList()" in tg and "Take(" not in tg                                                 # no show list = every loaded candidate
    hc = lay[lay.index("public void HoldCompare"):lay.index("public bool InTransition")]
    assert "Take(MaxVisible)" in hc and "record op captures all" in hc                                  # only the DISPLAY is bounded, and it says so


def test_record_activates_settles_and_restores():
    lay = code("AFReviewLayers.cs")
    rec = lay[lay.index("IEnumerator DoRecord("):]
    assert rec.index("x.visible = batch.Contains(x)") < rec.index("InTransition(n)") < rec.index("RenderInsts(")      # activate, settle the real controller, then render
    assert "tiles.Any(t => t.inst == n)" in rec and "was not drawn" in rec                               # a capture that did not happen is refused, not reported
    assert "try" in rec and "finally" in rec
    fin = rec[rec.index("finally"):rec.index("record.json")]
    for needle in ("kv.Key.visible = kv.Value.visible", "kv.Key.mode = kv.Value.mode", "cur = sCur", "camIndex = sCam", "focusIdx = sFocus"):
        assert needle in fin, needle                                                                    # caller's selection, views, held pose and camera come back
    assert "doc.rows.Count != expected" in rec and "throw new Exception(" in rec[rec.index("doc.rows.Count != expected"):]
    assert "expected += CompareTargets(c).Count * views.Length" in rec
    assert "names candidate" in rec                                                                     # an entry that names an unloaded candidate is reported


def test_the_compare_data_has_entries_without_a_show_list_so_the_full_roster_matters():
    data = json.loads((REPO / "unity/review/AFReview/Data/compare.json").read_text(encoding="utf-8"))
    entries = data["compare"]
    assert sum(1 for c in entries if not c.get("show")) >= 10                                          # these are recorded for EVERY loaded candidate (17 today), not the first four


# ---------------------------------------------------------------- pure validators: snapshot factory

MC = 6
BONES = ["Hips", "Spine", "Chest", "UpperChest", "Neck", "Head", "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand", "LeftIndexProximal", "LeftThumbProximal", "LeftLittleProximal",
         "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand", "RightIndexProximal", "RightThumbProximal", "RightLittleProximal",
         "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "RightUpperLeg", "RightLowerLeg", "RightFoot"]
QI = [0.0, 0.0, 0.0, 1.0]
PATH = "Armature[0]/Body[1]"


def inst(cid, *, hips=(0.0, 1.0, 0.0), posed=0.0, rest_delta=0.0, strain=0.0, rt=0.0, centroid=(0.0, 1.0, 0.0), rest_shift=0.0, via=False, sig="sigA", fbx="f1",
         controller=None, transition=False, note="", visible=True, active=True, skipped=None, mvr=None, mvb=None, finger=0.0, readback_offset=0.03):
    bones = [{"bone": b, "p": [hips[0] + 0.1 * i, hips[1] + 0.1 * i + posed + (finger if "Index" in b else 0.0), hips[2]], "q": QI} for i, b in enumerate(BONES)]
    bones[0]["p"] = list(hips)
    return {"id": cid, "visible": visible, "active": active, "sameFbxAsPrimary": cid != "current" and fbx == "f1", "viaLayer": via, "inTransition": transition,
            "driveKind": "gesture-layer" if via else "muscle", "humanSig": sig, "animatorController": (controller or "Ctl") if via else "", "layerNote": note, "fbxSha": fbx,
            "humanScale": 1.0, "roundTripDelta": rt, "restDeltaVsPrimary": rest_delta, "musclesVsRestMax": (posed + readback_offset) if mvr is None else mvr, "musclesVsReadbackMax": posed if mvb is None else mvb, "smrTotal": 1, "absentBones": [],
            "controllerAsset": "Assets/Ctl.controller" if via else "", "controllerSha": "csha" if via else "", "avatarAsset": "Assets/%s.fbx" % fbx, "restSha": "rest%s" % rest_shift, "restImmutable": True,
            "restReadback": [rest_shift + readback_offset] * MC,
            "rootPos": [0.0, 0.0, 0.0], "rootRot": QI, "rootScale": [1.0, 1.0, 1.0], "bodyPos": [hips[0], 1.0, hips[2]], "bodyRot": QI,
            "muscles": [0.1 * posed] * MC, "restMuscles": [rest_shift] * MC, "bones": bones,
            "blendshapes": [{"smr": PATH, "name": "Body", "w": [0.0, 0.0], "authored": [0.0, 0.0]}],
            "bind": [{"smr": PATH, "verts": 10, "edges": 20, "centroid": list(centroid), "size": [0.5, 1.7, 0.3], "edgeMean": 0.01, "strainMaxDev": strain, "strainMeanDev": 0.0, "skipped": skipped}]}


def snap(*insts_, tile=400.0, **over):
    vis = sum(1 for i in insts_ if i["visible"])
    d = {"schema": "af-review-inspect/1", "muscleCount": MC, "selected": vis, "drawn": vis, "cap": 4, "minTileContentPx": tile, "insts": list(insts_)}
    d.update(over)
    return d


def healthy(posed=0.0, gesture_note="L:state Idle", **kw):
    """current + plain baseline-nm + the controller-driven gesture variant (its Idle fingers legitimately differ from bind) + canda (different rig)."""
    return snap(inst("current", posed=posed, **kw), inst("baseline-nm", posed=posed, **kw),
                inst("gesture", via=True, note=gesture_note, posed=posed, mvr=posed + 0.3, mvb=posed + 0.3, finger=0.05, strain=0.2, rest_delta=0.5),
                inst("canda", sig="sigB", fbx="f2", posed=posed, mvr=posed + 0.4, mvb=posed + 0.4, strain=0.1, rest_delta=0.7))


@pytest.fixture(scope="module")
def rt():
    return load("recompile_test")


@pytest.fixture(scope="module")
def ct():
    return load("click_test")


def sub(snapshot, cid):
    return next(i for i in snapshot["insts"] if i["id"] == cid)


# ---------------------------------------------------------------- pure validators: positive and controller-driven cases

def test_a_healthy_reload_passes_every_numeric_check(rt):
    n_pre, h_pre = healthy(), healthy(posed=0.6)
    res = rt.evaluate_numeric(n_pre, h_pre, copy.deepcopy(h_pre), copy.deepcopy(n_pre), 1, ["baseline-nm"])
    assert all(r["ok"] for r in res.values()), {k: v["problems"] for k, v in res.items() if not v["ok"]}
    pre = rt.preflight_before(n_pre, h_pre, ["baseline-nm"])
    assert all(r["ok"] for r in pre.values()), {k: v["problems"] for k, v in pre.items() if not v["ok"]}


def test_a_controller_driven_idle_neutral_is_accepted_for_its_own_unchanged_before_after(rt):
    n = healthy()
    g = sub(n, "gesture")
    assert g["musclesVsReadbackMax"] > 0.2 and g["bind"][0]["strainMaxDev"] > 0.1 and g["restDeltaVsPrimary"] > 0.2      # the real Idle fingers differ from bind
    assert rt.neutral_health(n, "n", ["baseline-nm"])["ok"]                                                          # ... and that is NOT held against it
    assert rt.compare_snapshots(n, copy.deepcopy(n), "x")["ok"]
    moved = copy.deepcopy(n)
    sub(moved, "gesture")["bones"][10]["p"][1] += 0.05                                                               # its fingers changed across the reload
    assert not rt.compare_snapshots(n, moved, "x")["ok"]


def test_an_unsettled_or_changed_controller_state_fails(rt):
    n = healthy()
    mid = copy.deepcopy(n)
    sub(mid, "gesture")["inTransition"] = True
    r = rt.compare_snapshots(n, mid, "x")
    assert not r["ok"] and any("not settled" in p for p in r["problems"])
    other = copy.deepcopy(n)
    sub(other, "gesture")["layerNote"] = "L:state Fist"
    assert not rt.compare_snapshots(n, other, "x")["ok"]
    dropped = copy.deepcopy(n)
    g = sub(dropped, "gesture")
    g.update(viaLayer=False, driveKind="muscle", animatorController="")                                               # the real controller silently stopped driving
    assert not rt.compare_snapshots(n, dropped, "x")["ok"]


def test_only_a_plain_same_signature_baseline_qualifies(rt):
    n = healthy()
    # gesture shares the FBX but is controller-driven: designating it is refused, and it cannot stand in for the required baseline
    r = rt.neutral_health(n, "n", ["gesture"])
    assert not r["ok"] and any("does not qualify" in p and "Animator controller" in p for p in r["problems"])
    sig = copy.deepcopy(n)
    sub(sig, "baseline-nm")["humanSig"] = "sigOTHER"                                                                   # same FBX, different Humanoid limits
    r = rt.neutral_health(sig, "n", ["baseline-nm"])
    assert not r["ok"] and any("Humanoid signature" in p for p in r["problems"])
    other_fbx = copy.deepcopy(n)
    sub(other_fbx, "baseline-nm")["fbxSha"] = "zzz"
    assert not rt.neutral_health(other_fbx, "n", ["baseline-nm"])["ok"]
    missing = snap(*[i for i in n["insts"] if i["id"] != "baseline-nm"])
    r = rt.neutral_health(missing, "n", ["baseline-nm"])
    assert not r["ok"] and any("required baseline 'baseline-nm' is not loaded" in p for p in r["problems"])            # the unrelated same-FBX gesture does not satisfy it
    assert not rt.neutral_health(n, "n", [])["ok"]


def test_the_plain_baseline_must_be_drawn_with_measured_strain(rt):
    n = healthy()
    hidden = copy.deepcopy(n)
    b = sub(hidden, "baseline-nm")
    b.update(visible=False, active=False)
    b["bind"][0]["skipped"] = "candidate hidden (inactive)"
    hidden.update(selected=3, drawn=3)
    r = rt.neutral_health(hidden, "n", ["baseline-nm"])
    assert not r["ok"] and any("UNMEASURED" in p for p in r["problems"])
    skipped = copy.deepcopy(n)
    sub(skipped, "current")["bind"][0]["skipped"] = "x"
    r = rt.neutral_health(skipped, "n", ["baseline-nm"])
    assert not r["ok"] and any("current/" in p and "UNMEASURED" in p for p in r["problems"])            # an entirely skipped primary is not a measured pass


# ---------------------------------------------------------------- pure validators: NEGATIVE cases (defects)

def test_the_recorded_rest_delta_1_9527_fails(rt):
    bad = healthy()
    sub(bad, "baseline-nm")["restDeltaVsPrimary"] = 1.9527
    r = rt.neutral_health(bad, "after reload", ["baseline-nm"])
    assert not r["ok"] and any("restDelta 1.9527" in p for p in r["problems"])
    sub(bad, "baseline-nm")["restDeltaVsPrimary"] = 1.4578                                                          # the earlier inflight/removed figure
    assert not rt.neutral_health(bad, "after reload", ["baseline-nm"])["ok"]


def test_a_held_pose_recaptured_as_neutral_fails_the_neutral_return_and_the_baseline(rt):
    n_pre, h_pre = healthy(), healthy(posed=0.6)
    contaminated = healthy(rest_shift=0.6)
    res = rt.evaluate_numeric(n_pre, h_pre, copy.deepcopy(h_pre), contaminated, 1, ["baseline-nm"])
    assert not res["neutral_return_cycle1"]["ok"] and any("restMuscles" in p for p in res["neutral_return_cycle1"]["problems"])
    held_after = healthy(posed=0.0, rest_shift=0.6)
    res = rt.evaluate_numeric(n_pre, h_pre, held_after, contaminated, 1, ["baseline-nm"])
    assert not res["held_pose_was_applied_cycle1"]["ok"] and not res["held_pose_geometry_cycle1"]["ok"]


def test_a_doubled_root_translation_fails(rt):
    bad = healthy()
    sub(bad, "baseline-nm")["bones"][0]["p"] = [2.0, 1.0, 0.0]
    r = rt.neutral_health(bad, "neutral", ["baseline-nm"])
    assert not r["ok"] and any("root translation applied twice" in p for p in r["problems"]) and any("differs from current" in p for p in r["problems"])
    far = healthy()
    sub(far, "canda")["bones"][0]["p"] = [30.0, 1.0, 0.0]                                                            # a different-rig candidate is still checked for placement
    assert not rt.neutral_health(far, "neutral", ["baseline-nm"])["ok"]


def test_a_held_pose_that_changed_across_the_reload_fails(rt):
    h_pre = healthy(posed=0.6)
    drift = copy.deepcopy(h_pre)
    sub(drift, "current")["bones"][8]["p"][1] += 0.05
    r = rt.compare_snapshots(h_pre, drift, "held")
    assert not r["ok"] and any("bonePos" in p and "LeftLowerArm" in p for p in r["problems"])
    angle = copy.deepcopy(h_pre)
    sub(angle, "current")["bones"][9]["q"] = [0.0, 0.0, math.sin(math.radians(5)), math.cos(math.radians(5))]
    assert not rt.compare_snapshots(h_pre, angle, "held")["ok"]
    blend = copy.deepcopy(h_pre)
    sub(blend, "current")["blendshapes"][0]["w"][1] = 40.0
    assert not rt.compare_snapshots(h_pre, blend, "held")["ok"]
    bind = copy.deepcopy(h_pre)
    sub(bind, "current")["bind"][0]["centroid"][0] += 0.02
    assert not rt.compare_snapshots(h_pre, bind, "held")["ok"]
    one_sided = copy.deepcopy(h_pre)
    sub(one_sided, "current")["bind"][0]["skipped"] = "hidden"
    assert not rt.compare_snapshots(h_pre, one_sided, "held")["ok"]                                                  # strain measured on one side only


def test_a_strained_neutral_fails_but_an_unmeasured_one_is_not_a_pass(rt):
    bad = healthy()
    sub(bad, "current")["bind"][0]["strainMaxDev"] = 0.3
    r = rt.neutral_health(bad, "neutral", ["baseline-nm"])
    assert not r["ok"] and any("neutral strain" in p for p in r["problems"])
    skipped = healthy()
    sub(skipped, "current")["bind"][0].update(strainMaxDev=9.0, skipped="hidden")
    r = rt.neutral_health(skipped, "neutral", ["baseline-nm"])
    assert not r["ok"]                                                                                               # skipped strain is UNMEASURED, not silently fine


def test_drift_accumulating_over_repeated_reloads_fails_the_second_cycle_only(rt):
    n_pre, h_pre = healthy(), healthy(posed=0.6)
    c1 = rt.evaluate_numeric(n_pre, h_pre, copy.deepcopy(h_pre), copy.deepcopy(n_pre), 1, ["baseline-nm"])
    worse = copy.deepcopy(h_pre)
    sub(worse, "current")["bones"][7]["p"][0] += 0.01
    c2 = rt.evaluate_numeric(n_pre, h_pre, worse, copy.deepcopy(n_pre), 2, ["baseline-nm"])
    assert all(r["ok"] for r in c1.values())
    assert not c2["held_pose_geometry_cycle2"]["ok"]


def test_missing_candidates_are_failures(rt):
    only_current = snap(sub(healthy(), "current"))
    r = rt.compare_snapshots(healthy(), only_current, "x")
    assert not r["ok"] and any("disappeared" in p for p in r["problems"])
    assert rt.compare_snapshots(healthy(), only_current, "x", allow_missing=("baseline-nm", "gesture", "canda"))["ok"]


def test_a_held_reading_must_actually_be_posed(rt):
    assert not rt.held_applied(healthy(posed=0.0), "held")["ok"]
    assert rt.held_applied(healthy(posed=0.6), "held")["ok"]


# ---------------------------------------------------------------- pure validators: EMPTY / NON-FINITE / MALFORMED evidence must never pass

def empty_evidence():
    """The independent probe: current + baseline with empty muscle vectors, no body pose, only a Hips bone, no blendshape or bind inventory."""
    a, b = inst("current"), inst("baseline-nm")
    for i in (a, b):
        i.update(muscles=[], restMuscles=[], bodyPos=[], bones=[i["bones"][0]], blendshapes=[], bind=[], smrTotal=0)
    return snap(a, b)


def test_the_empty_evidence_probe_fails_every_evaluator(rt):
    s = empty_evidence()
    assert rt.validate_snapshot(s)
    assert not rt.compare_snapshots(s, copy.deepcopy(s), "x")["ok"]
    assert not rt.neutral_health(s, "x", ["baseline-nm"])["ok"]
    assert not rt.held_applied(s, "x")["ok"]
    assert not rt.selection_health(s, "x")["ok"]
    assert not any(r["ok"] for r in rt.evaluate_numeric(s, s, s, s, 1, ["baseline-nm"]).values())


def test_zero_selected_or_drawn_fails(rt):
    z = healthy()
    z.update(selected=0, drawn=0)
    assert not rt.selection_health(z, "s")["ok"]
    mismatch = healthy()
    mismatch["drawn"] = 2
    assert not rt.selection_health(mismatch, "s")["ok"]
    flags = healthy()
    sub(flags, "canda")["visible"] = False                                                                           # selected=4 but only 3 flagged visible
    assert not rt.selection_health(flags, "s")["ok"]
    big = snap(*[inst("c%d" % i) if i else inst("current") for i in range(17)], selected=17, drawn=12)                 # the audit's 17 selected / 12 drawn screenshot
    assert not rt.selection_health(big, "s")["ok"]
    over = snap(*[inst("c%d" % i) if i else inst("current") for i in range(5)])
    assert not rt.selection_health(over, "s")["ok"]                                                                  # 5 > cap 4
    inactive = healthy()
    sub(inactive, "canda")["active"] = False
    assert not rt.selection_health(inactive, "s")["ok"]
    assert not rt.selection_health(snap(*healthy()["insts"], tile=120.0), "s")["ok"]                                   # unreadable tiles
    assert rt.selection_health(healthy(), "s")["ok"]


def test_non_finite_numbers_are_rejected_wherever_they_sit(rt):
    assert rt.vmax([0.0, float("nan")], [0.0, 0.0]) == math.inf                                                      # late-index NaN used to be hidden by max()
    assert rt.vmax([float("nan"), 0.0], [0.0, 0.0]) == math.inf
    assert rt.vmax([0.0, float("inf")], [0.0, float("inf")]) == math.inf
    assert rt.vmax([], []) == math.inf and rt.vmax(None, [1.0]) == math.inf
    assert rt.qang([float("nan"), 0.0, 0.0, 1.0], QI) == math.inf
    assert rt.qang([0.0, 0.0, 0.0, 2.0], QI) == math.inf                                                             # not a unit quaternion
    assert rt.qang([0.0, 0.0, 0.0, 0.0], QI) == math.inf
    assert rt.vdist([0.0, 0.0, float("nan")], [0.0, 0.0, 0.0]) == math.inf
    assert rt.qang(QI, QI) == 0.0 and rt.vmax([0.0, 1.0], [0.0, 1.0]) == 0.0
    for mutate in (lambda i: i["muscles"].__setitem__(3, float("nan")), lambda i: i["restMuscles"].__setitem__(5, float("inf")), lambda i: i["bodyPos"].__setitem__(2, float("nan")),
                   lambda i: i["bones"][4]["p"].__setitem__(1, float("nan")), lambda i: i["bones"][4].__setitem__("q", [0.0, 0.0, 0.0, 2.0]), lambda i: i.__setitem__("bodyRot", [0, 0, 0, 0]),
                   lambda i: i["blendshapes"][0]["w"].__setitem__(1, float("nan")), lambda i: i["bind"][0]["centroid"].__setitem__(2, float("inf")),
                   lambda i: i.__setitem__("roundTripDelta", float("nan")), lambda i: i["bind"][0].__setitem__("strainMaxDev", float("nan"))):
        s = healthy()
        mutate(sub(s, "current"))
        assert rt.validate_snapshot(s)
        assert not rt.compare_snapshots(s, healthy(), "x")["ok"] and not rt.compare_snapshots(healthy(), s, "x")["ok"]
        assert not rt.neutral_health(s, "x", ["baseline-nm"])["ok"]


def test_malformed_inventories_are_rejected(rt):
    def broken(mutate):
        s = healthy()
        mutate(sub(s, "current"), s)
        assert rt.validate_snapshot(s)
        assert not rt.neutral_health(s, "x", ["baseline-nm"])["ok"] and not rt.compare_snapshots(s, s, "x")["ok"]
    broken(lambda i, s: i.__setitem__("muscles", [0.0] * (MC - 1)))                                                   # wrong muscle count
    broken(lambda i, s: i.__setitem__("bodyPos", [0.0, 0.0]))
    broken(lambda i, s: i.__setitem__("rootRot", [0.0, 0.0, 1.0]))
    broken(lambda i, s: i["bones"].append(dict(i["bones"][3])))                                                       # duplicate bone
    broken(lambda i, s: i["bones"].pop(9))                                                                            # LeftHand missing but not declared absent
    broken(lambda i, s: (i["bones"].pop(9), i.__setitem__("absentBones", ["LeftHand"])))                              # a REQUIRED bone cannot be declared absent
    broken(lambda i, s: i.__setitem__("absentBones", ["Hips"]))                                                       # both present and absent
    broken(lambda i, s: i["blendshapes"].append(dict(i["blendshapes"][0])))                                           # duplicate renderer path
    broken(lambda i, s: i["blendshapes"][0].__setitem__("authored", [0.0]))                                           # authored array length mismatch
    broken(lambda i, s: i["blendshapes"][0].pop("authored"))                                                          # authored array not explicit
    broken(lambda i, s: i["bind"].append(dict(i["bind"][0])))                                                         # duplicate bind path
    broken(lambda i, s: i["bind"][0].__setitem__("smr", "Armature[0]/Other[2]"))                                      # bind for a renderer that is not in the inventory
    broken(lambda i, s: i["bind"][0].__setitem__("verts", 0))
    broken(lambda i, s: i.__setitem__("humanSig", ""))
    broken(lambda i, s: i.__setitem__("driveKind", "gesture-layer"))                                                  # disagrees with viaLayer
    broken(lambda i, s: i.__setitem__("smrTotal", 3))
    dup = healthy()
    dup["insts"].append(inst("canda", visible=False, active=False))
    assert any("duplicate candidate id" in p for p in rt.validate_snapshot(dup))
    noprimary = snap(inst("baseline-nm"))
    assert any("'current'" in p for p in rt.validate_snapshot(noprimary))
    assert rt.validate_snapshot({"schema": "af-review-inspect/1", "insts": []})
    assert rt.validate_snapshot({"schema": "other", "insts": [1]})
    assert not rt.neutral_health(snap(muscleCount=0), "x", ["baseline-nm"])["ok"]


def test_a_mesh_with_zero_blendshapes_is_legitimate_but_an_undeclared_absent_optional_bone_is_not(rt):
    s = healthy()
    for i in s["insts"]:
        i["blendshapes"][0].update(w=[], authored=[])
    assert rt.validate_snapshot(s) == []
    assert rt.compare_snapshots(s, copy.deepcopy(s), "x")["ok"]
    t = healthy()
    i = sub(t, "current")
    i["bones"] = [b for b in i["bones"] if b["bone"] != "UpperChest"]
    assert rt.validate_snapshot(t)                                                                                     # not declared absent
    i["absentBones"] = ["UpperChest"]
    assert rt.validate_snapshot(t) == []                                                                               # declared absent: an optional bone may legitimately not exist
    assert not rt.compare_snapshots(healthy(), t, "x")["ok"]                                                           # bone sets differ between the two readings


def test_load_inspect_refuses_a_missing_ambiguous_or_foreign_file(rt, tmp_path):
    d = tmp_path / "inspect"
    d.mkdir()
    good = d / "a.json"
    good.write_text(json.dumps(healthy()), encoding="utf-8")
    assert rt.load_inspect({"files": [str(good), str(tmp_path / "shot.png")]})["insts"]
    with pytest.raises(ValueError, match="exactly one"):
        rt.load_inspect({"files": []})
    other = d / "b.json"
    other.write_text(json.dumps(healthy()), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one"):
        rt.load_inspect({"files": [str(good), str(other)]})
    wrong = d / "c.json"
    wrong.write_text(json.dumps({"schema": "other/9", "insts": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        rt.load_inspect({"files": [str(wrong)]})
    lst = d / "e.json"
    lst.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        rt.load_inspect({"files": [str(lst)]})


# ---------------------------------------------------------------- live procedure preconditions

def test_cycles_are_validated_before_any_live_mutation(rt, monkeypatch):
    assert rt.validate_cycles("held", None) == 2 and rt.validate_cycles("tour", None) == 1 and rt.validate_cycles("held", 3) == 3 and rt.validate_cycles("held", rt.MAX_CYCLES) == rt.MAX_CYCLES
    for bad in (0, -1, rt.MAX_CYCLES + 1, True, 2.5):
        with pytest.raises(SystemExit, match="not supported"):
            rt.validate_cycles("held", bad)
    with pytest.raises(SystemExit, match="only supported for the held"):
        rt.validate_cycles("tour", 2)
    sizes = [rt.touch_size("held", c) for c in range(1, rt.MAX_CYCLES + 1)]
    assert len(set(sizes)) == len(sizes)                                                                              # any supported cycle count really changes the script

    def boom(*a, **k):
        raise AssertionError("the editor must not be touched")
    monkeypatch.setattr(rt, "wait_idle", boom)
    monkeypatch.setattr(rt, "cmd", boom)
    monkeypatch.setattr(rt, "touch", boom)
    for args in (("held", 0), ("held", 3 + rt.MAX_CYCLES), ("tour", 2), ("held", -1)):
        with pytest.raises(SystemExit):
            rt.run(*args)
    with pytest.raises(SystemExit, match="--baseline"):
        rt.run("held", 2, [])


def test_an_unusable_before_state_stops_the_run_before_the_script_is_touched(rt, monkeypatch, tmp_path, capsys):
    bad = healthy()
    sub(bad, "baseline-nm")["restDeltaVsPrimary"] = 1.9527                                                            # already contaminated before the first reload
    good_held = healthy(posed=0.6)
    queue = [bad, good_held]
    calls = []

    def fake_cmd(ops, label, timeout=120):
        calls.append(label)
        return {"status": "ok", "notes": [], "files": []}

    def boom(*a, **k):
        raise AssertionError("the script must not be touched")
    monkeypatch.setattr(rt, "HERE", tmp_path)
    monkeypatch.setattr(rt, "wait_idle", lambda *a, **k: [])
    monkeypatch.setattr(rt, "cmd", fake_cmd)
    monkeypatch.setattr(rt, "load_inspect", lambda res: dict(queue.pop(0), _path=str(tmp_path / "none.json")))
    monkeypatch.setattr(rt, "touch", boom)
    assert rt.run("held", 2, ["baseline-nm"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["aborted_before_reload"] is True and "restDelta 1.9527" in json.dumps(out["numeric_problems"])
    assert calls == ["lc-neutral-pre", "lc-held-pre"]                                                                  # nothing after the two readings: no reload was requested


def test_the_live_procedure_uses_the_numeric_checks_not_labels_alone(rt):
    src = (TOOLS / "recompile_test.py").read_text(encoding="utf-8")
    for needle in ('"op": "inspect"', "evaluate_numeric(", "preflight_before(", "validate_cycles(", "validate_snapshot(", "neutral_op()", "held_op()", "--cycles", "--baseline", "numeric_"):
        assert needle in src, needle
    assert rt.FOUR == ["current", "baseline-nm", "gesture", "canda"] and "normalmap" not in rt.FOUR
    assert rt.DEFAULT_BASELINES == ["baseline-nm"]


# ---------------------------------------------------------------- 5. click evidence

def lc(valid=True, playing=True, paused=False):
    notes = ["state=%s valid=%s generation=3 reason=valid" % ("Valid" if valid else "Failed", valid)]
    notes.append("editor=playing:%s paused:%s" % (playing, paused))
    return {"status": "ok", "notes": notes}


def pb(n):
    return {"status": "ok", "notes": ["types: manager=x", "left clicks delivered to the Game view so far: %d" % n]}


def test_click_counter_parsing_is_exact_not_fuzzy(ct):
    assert ct.parse_clicks({"notes": ["x", "left clicks delivered to the Game view so far: 175", "y"]}) == 175
    assert ct.parse_clicks({"notes": ["left clicks delivered to the Game view so far: 7", "left clicks delivered to the Game view so far: 9"]}) is None    # ambiguous
    assert ct.parse_clicks({"notes": ["prefix left clicks delivered to the Game view so far: 7"]}) is None
    assert ct.parse_clicks({"notes": ["left clicks delivered to the Game view so far: abc"]}) is None
    assert ct.parse_clicks({}) is None


def test_editor_state_must_be_valid_and_playing(ct):
    assert ct.editor_state_problems(lc()) == []
    assert ct.editor_state_problems(lc(valid=False))
    assert ct.editor_state_problems(lc(playing=False))
    assert ct.editor_state_problems(lc(paused=True))
    assert ct.editor_state_problems({"notes": ["state=Valid valid=True"]})       # an old editor that does not report play state is UNMEASURED, not passed


def test_no_exception_in_the_log_is_not_enough_to_pass(ct):
    ok = ct.verdict(25, 10, 35, [], [], True, [])
    assert ok["passed"] and ok["delivered"] == 25
    none_delivered = ct.verdict(25, 10, 10, [], [], True, [])             # the log is clean because nothing reached Input
    assert not none_delivered["passed"] and any("only 0 of 25" in p for p in none_delivered["problems"])
    assert not ct.verdict(25, 10, 3, [], [], True, [])["passed"]           # the counter went DOWN: a reload reset it mid-run
    assert not ct.verdict(25, None, 40, [], [], True, [])["passed"]        # unmeasured
    assert not ct.verdict(25, 10, None, [], [], True, [])["passed"]
    assert not ct.verdict(25, 10, 35, [], [], False, [])["passed"]         # editor not foreground
    assert not ct.verdict(25, 10, 35, ["not playing"], [], True, [])["passed"]
    assert not ct.verdict(25, 10, 35, [], ["lifecycle not valid"], True, [])["passed"]
    assert not ct.verdict(25, 10, 35, [], [], True, ["NullReferenceException ... PhysBone"])["passed"]
    assert not ct.verdict(25, 10, 12, [], [], True, [], min_delivered=5)["passed"]


def test_assess_click_evidence_is_callable_for_clicks_made_by_any_means(ct):
    good = ct.assess_click_evidence(5, pb(10), pb(15), lc(), lc())
    assert good["passed"] and good["delivered"] == 5 and good["foreground_not_assessed"] is True
    assert not ct.assess_click_evidence(5, pb(10), pb(10), lc(), lc())["passed"]                   # no click reached Input, log clean or not
    assert not ct.assess_click_evidence(5, pb(10), pb(15), lc(), lc(paused=True))["passed"]
    assert not ct.assess_click_evidence(5, {"notes": []}, pb(15), lc(), lc())["passed"]
    assert not ct.assess_click_evidence(5, pb(10), pb(15), lc(), lc(), foreground=False)["passed"]
    assert ct.assess_click_evidence(5, pb(10), pb(15), lc(), lc(), foreground=True)["foreground_not_assessed"] is False
    assert not ct.assess_click_evidence(5, pb(10), pb(15), lc(), lc(), log_hits=["NullReferenceException PhysBone"])["passed"]


def test_click_test_main_fails_when_no_click_is_delivered(ct, monkeypatch, tmp_path, capsys):
    """End to end with the OS calls stubbed: a clean log plus an unchanged delivered counter must FAIL (exit 1)."""
    log = tmp_path / "log.txt"
    log.write_bytes(b"clean\n")
    calls = []

    def send(ops, label):
        calls.append(ops[0]["op"])
        if ops[0]["op"] == "lifecycle":
            return lc()
        return pb(50)

    class U:
        def __getattr__(self, name):
            return lambda *a, **k: 1 if name == "GetForegroundWindow" else 0

    monkeypatch.setattr(ct, "find_window", lambda fragment: 1)
    monkeypatch.setattr(ct, "u", U())
    monkeypatch.setattr(ct.time, "sleep", lambda s: None)
    monkeypatch.setattr(ct.wt, "RECT", lambda: type("R", (), {"left": 0, "top": 0, "right": 1000, "bottom": 800})())
    monkeypatch.setattr(ct.ctypes, "byref", lambda x: x)
    assert ct.main(["--clicks", "3", "--log", str(log)], send=send) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is False and out["delivered_to_game_view"] == 0 and calls == ["lifecycle", "physbones", "lifecycle", "physbones"]


# ================================================================ FOLLOW-UP ROUND: inventory, identity, readback, idle/reattach, timing

def test_renderer_and_bind_inventories_must_correspond_exactly(rt):
    s = healthy()
    cur = sub(s, "current")
    second = "Armature[0]/Hair[2]"
    cur["blendshapes"].append({"smr": second, "name": "Hair", "w": [], "authored": []})
    cur["smrTotal"] = 2                                                                                # two renderers, but only ONE bind record
    problems = rt.validate_snapshot(s)
    assert any("NO bind record" in p and "Hair[2]" in p for p in problems)
    assert not rt.neutral_health(s, "x", ["baseline-nm"])["ok"] and not rt.compare_snapshots(s, copy.deepcopy(s), "x")["ok"]
    assert not rt.held_applied(s, "x")["ok"] and not rt.selection_health(s, "x")["ok"]
    extra_bind = healthy()
    sub(extra_bind, "current")["bind"].append(dict(sub(extra_bind, "current")["bind"][0], smr="Armature[0]/Ghost[3]"))
    assert any("no renderer record" in p for p in rt.validate_snapshot(extra_bind))
    # a candidate that loses a renderer between two readings also fails the comparison, not only validation
    both = healthy()
    cur2 = sub(both, "current")
    cur2["blendshapes"].append({"smr": second, "name": "Hair", "w": [], "authored": []})
    cur2["bind"].append(dict(cur2["bind"][0], smr=second))
    cur2["smrTotal"] = 2
    assert rt.validate_snapshot(both) == []
    assert not rt.compare_snapshots(both, healthy(), "x")["ok"]


def test_an_inactive_candidate_may_not_claim_a_measured_strain(rt):
    s = healthy()
    g = sub(s, "canda")
    g.update(visible=False, active=False)
    s.update(selected=3, drawn=3)
    assert any("INACTIVE" in p for p in rt.validate_snapshot(s))          # strainMaxDev 0.1 with no skipped note: unmeasured data posing as a measurement
    g["bind"][0]["skipped"] = "candidate hidden (inactive): current strain not baked"
    assert rt.validate_snapshot(s) == []


@pytest.mark.parametrize("field,value", [("controllerAsset", "Assets/Other.controller"), ("controllerSha", "othersha"), ("animatorController", "OtherCtl"), ("avatarAsset", "Assets/Other.fbx"),
                                         ("humanSig", "sigOTHER"), ("fbxSha", "f9"), ("driveKind", "muscle")])
def test_controller_and_humanoid_identity_must_survive_even_when_every_pose_value_matches(rt, field, value):
    a = healthy(posed=0.6)
    b = copy.deepcopy(a)
    i = sub(b, "gesture")
    if field == "driveKind":
        i.update(viaLayer=False, animatorController="", controllerAsset="", controllerSha="")
    i[field] = value
    r = rt.compare_snapshots(a, b, "x")
    assert not r["ok"] and any(field in p for p in r["problems"]), r["problems"]
    assert all(v["muscles"] == 0 and v["bonePos"] == 0 for v in r["metrics"].values())                    # the numbers are identical: only identity differs


def test_a_controller_variant_without_a_controller_asset_identity_is_invalid(rt):
    s = healthy()
    sub(s, "gesture")["controllerAsset"] = ""
    assert any("controller asset identity" in p for p in rt.validate_snapshot(s))


def test_the_desired_neutral_command_is_not_the_solved_readback_and_is_not_rewritten(rt):
    """Live evidence: applied muscles differ from the desired rest command by ~0.0314 for every candidate although everything is healthy: the solver's
    readback is not the command. Health is judged against the readback (tolerance UNCHANGED at 2e-3); the command is compared across reloads."""
    n = healthy()
    assert rt.TOL["muscle"] == 2e-3
    for i in n["insts"]:
        i["musclesVsRestMax"] = max(i["musclesVsRestMax"], 0.0314)
    assert sub(n, "current")["musclesVsRestMax"] > 10 * rt.TOL["muscle"]
    assert rt.neutral_health(n, "n", ["baseline-nm"])["ok"]                                                # desired-vs-applied 0.0314 is NOT held against a healthy neutral
    off = healthy()
    sub(off, "current")["musclesVsReadbackMax"] = 0.0314                                                    # applied pose differs from the fresh-neutral readback: a real defect
    r = rt.neutral_health(off, "n", ["baseline-nm"])
    assert not r["ok"] and any("solved readback" in p for p in r["problems"])
    rewritten = healthy()
    sub(rewritten, "current")["restImmutable"] = False
    assert any("rewritten" in p for p in rt.validate_snapshot(rewritten))
    assert not rt.neutral_health(rewritten, "n", ["baseline-nm"])["ok"]


def test_a_held_pose_recaptured_as_neutral_cannot_hide_behind_a_fresh_readback(rt):
    n_pre, h_pre = healthy(), healthy(posed=0.6)
    # after the defective reload the desired command AND its readback were taken from the held pose; the applied pose then matches that readback perfectly
    contaminated = healthy(rest_shift=0.6)
    for i in contaminated["insts"]:
        i["musclesVsReadbackMax"] = 0.0
        i["restSha"] = "rest-held"
    assert rt.neutral_health(contaminated, "n", ["baseline-nm"])["ok"]                                      # self-consistent on its own ...
    res = rt.evaluate_numeric(n_pre, h_pre, copy.deepcopy(h_pre), contaminated, 1, ["baseline-nm"])
    r = res["neutral_return_cycle1"]
    assert not r["ok"]                                                                                     # ... but the before/after proof catches it (desired, readback, muscles)
    text = " ".join(r["problems"])
    assert "restMuscles" in text and "restReadback" in text
    # the readback alone drifting (desired unchanged) is caught too
    only_readback = copy.deepcopy(n_pre)
    for i in only_readback["insts"]:
        i["restReadback"] = [x + 0.5 for x in i["restReadback"]]
    assert not rt.compare_snapshots(n_pre, only_readback, "x")["ok"]


def test_the_runtime_keeps_the_desired_command_immutable_and_reads_the_readback_once(rt):
    v = code("AFReviewViews.cs")
    make = v[v.index("Inst MakeInst("):v.index("public static string MusclesSha")]
    assert make.index("n.handler.SetHumanPose(ref n.restPose);") < make.index("GetHumanPose(ref hp2)") < make.index("n.restReadback =") < make.index("n.restSha = MusclesSha(n.restM)")
    inst_writes, rig_writes = [], []
    for f in RT.glob("*.cs"):
        t = code(f.name)
        inst_writes += [(f.name, m.group(0)) for m in re.finditer(r"\b\w+\.restM\s*=(?!=)[^;]*;", t)]
        rig_writes += [(f.name, m.group(0)) for m in re.finditer(r"(?<![\w.])restM\s*=(?!=)[^;]*;", t)]
    assert inst_writes == [("AFReviewViews.cs", "n.restM = (float[])n.restPose.muscles.Clone();")]          # the Inst's desired command is written exactly once, at construction
    assert sorted(w[1] for w in rig_writes) == ["restM = (float[])prim.restM.Clone();", "restM = null;"]      # the rig's copy: cloned at Init, nulled at lifecycle reset; never re-read from a pose
    assert "restReadback =" not in code("AFReviewRig.cs") and "restReadback =" not in code("AFReviewLifecycle.cs")
    c = code("AFReviewCommands.cs")
    assert "restImmutable = MusclesSha(n.restM) == n.restSha" in c and "musclesVsReadbackMax = mr" in c


# ---------------------------------------------------------------- idle / reattach (no cancel, no blind requeue)

def _answer_later(cmd_dir, delay):
    def run():
        t0 = time.time()
        while time.time() - t0 < 20:
            for f in sorted(Path(cmd_dir).glob("*.json")):
                if f.name.endswith(".result.json"):
                    continue
                time.sleep(delay)
                doc = json.loads(f.read_text(encoding="utf-8"))
                out = {"id": f.stem, "status": "ok", "notes": ["late"]}
                (Path(cmd_dir) / (f.stem + ".result.json")).write_text(json.dumps(out), encoding="utf-8")
                f.replace(Path(cmd_dir) / (f.stem + ".json.done"))
                return
            time.sleep(0.02)
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


def test_a_slow_command_is_reattached_not_resubmitted(rt, monkeypatch, tmp_path):
    monkeypatch.setattr(rt, "CMD", tmp_path)
    t = _answer_later(tmp_path, 1.2)                                                                        # slower than several wait slices
    r, cid = rt.submit_and_wait([{"op": "inspect"}], "slow", 20, slice_timeout=0.3)
    t.join(5)
    assert r["notes"] == ["late"] and r["id"] == cid
    files = {p.name.split(".")[0] for p in list(tmp_path.glob("*.json*")) + list((tmp_path / "consumed").glob("*.json*"))}
    assert files == {cid}                                                                                   # exactly ONE command id ever existed


def test_an_exhausted_wait_refuses_names_the_id_and_leaves_the_command_alone(rt, monkeypatch, tmp_path):
    monkeypatch.setattr(rt, "CMD", tmp_path)
    with pytest.raises(SystemExit, match="NOT cancelled and NOT resubmitted") as e:
        rt.submit_and_wait([{"op": "inspect"}], "stuck", 0.5, slice_timeout=0.2)
    pending = list(tmp_path.glob("*.json"))
    assert len(pending) == 1 and pending[0].stem in str(e.value) and "--wait-id" in str(e.value)           # still queued, untouched, reattachable


def test_timeout_carries_the_id_and_wait_result_reattaches(tmp_path):
    rc = load("review_cmd")
    cid = rc.submit([{"op": "info"}], cmd_dir=tmp_path, label="t")
    with pytest.raises(rc.CommandTimeout) as e:
        rc.wait_result(cid, cmd_dir=tmp_path, timeout=0.2, poll=0.02)
    assert e.value.cid == cid and isinstance(e.value, TimeoutError) and "NOT cancelled" in str(e.value) and "Play Mode" in str(e.value)
    assert (tmp_path / (cid + ".json")).exists()                                                            # the command was not withdrawn
    (tmp_path / (cid + ".result.json")).write_text(json.dumps({"id": cid, "status": "ok", "notes": ["x"]}), encoding="utf-8")
    assert rc.wait_result(cid, cmd_dir=tmp_path, timeout=2, poll=0.02)["notes"] == ["x"]
    assert rc.wait_result(cid, cmd_dir=tmp_path, timeout=2, poll=0.02)["notes"] == ["x"]                    # reattaching again finds the archived result
    with pytest.raises(rc.IdCollision):
        rc.submit([{"op": "info"}], cmd_dir=tmp_path, cid=cid)                                              # a used id is never reused


def test_the_reload_wait_never_resubmits_a_pending_command():
    src = (TOOLS / "recompile_test.py").read_text(encoding="utf-8")
    assert "except (rc.CommandError, TimeoutError)" not in src                                              # the old blind-resubmit loop
    body = src[src.index("def reload_once("):src.index("def run(")]
    assert 'submit_and_wait(ops, "lc-after", INSPECT_TIMEOUT)' in body and '"INTERRUPTED" not in str(r.get("error"))' in body
    assert "--idle-timeout" in src and "EditorBusy" in src


# ---------------------------------------------------------------- inspect timing + edge hashing

def test_timing_fields_are_bounded_optional_and_validated(rt):
    s = healthy()
    for k, i in enumerate(s["insts"]):
        i["msTotal"] = 100.0 * (k + 1)
        i["bind"][0].update(msEdges=5.0, msBake=2.0, msStrain=3.0)
    s.update(msBuild=1000.0, msSettle=50.0)
    assert rt.validate_snapshot(s) == []
    rep = rt.timing_report(s, top=2)
    assert [r["id"] for r in rep["slowest"]] == ["canda", "gesture"] and rep["msBuild"] == 1000.0 and rep["slowest"][0]["slowest_renderers"][0][0] == 10.0
    bad = copy.deepcopy(s)
    sub(bad, "current")["msTotal"] = float("nan")
    assert rt.validate_snapshot(bad)
    bad2 = copy.deepcopy(s)
    bad2["msBuild"] = -1.0
    assert rt.validate_snapshot(bad2)
    assert rt.validate_snapshot(healthy()) == []                                                            # older snapshots without timing still validate


def test_the_runtime_reports_bounded_per_candidate_timings():
    c = code("AFReviewCommands.cs")
    for needle in ("r.msTotal = (float)swInst.Elapsed.TotalMilliseconds", "b.msEdges =", "b.msBake =", "b.msStrain =", "f.msBuild =", "f.msSettle ="):
        assert needle in c, needle
    assert c.count("System.Diagnostics.Stopwatch") >= 4                                                     # fixed number of stopwatches per renderer/candidate, never per edge


M64 = (1 << 64) - 1
C1, C2 = 0xFF51AFD7ED558CCD, 0xC4CEB9FE1A85EC53


def default_long_hash(k):
    return (k & 0xFFFFFFFF) ^ ((k >> 32) & 0xFFFFFFFF)                # .NET long.GetHashCode: (int)k ^ (int)(k >> 32)


def fmix64_hash(k):
    x = k & M64
    x ^= x >> 33
    x = (x * C1) & M64
    x ^= x >> 33
    x = (x * C2) & M64
    x ^= x >> 33
    return x & 0xFFFFFFFF


def grid_edge_keys(n):
    """Edge keys (lo<<32)|hi of a row-major n x n vertex grid with both diagonals of each quad's triangulation (the adjacent-index pattern of a real mesh)."""
    keys = set()
    for r in range(n):
        for c in range(n):
            v = r * n + c
            for w in ((v + 1) if c + 1 < n else None, (v + n) if r + 1 < n else None, (v + n + 1) if r + 1 < n and c + 1 < n else None):
                if w is not None:
                    keys.add((min(v, w) << 32) | max(v, w))
    return keys


def chain_cost(keys, hfn, buckets):
    """Expected comparisons of a chained hash table: sum(chain^2)/n, plus the longest chain."""
    counts = {}
    for k in keys:
        b = hfn(k) % buckets
        counts[b] = counts.get(b, 0) + 1
    return sum(c * c for c in counts.values()) / len(keys), max(counts.values()), len({hfn(k) for k in keys})


def test_the_edge_hash_mirror_matches_the_csharp_constants():
    v = code("AFReviewViews.cs")
    cls = v[v.index("sealed class EdgeKeyComparer"):v.index("void BuildEdges")]
    assert "0xff51afd7ed558ccdUL" in cls and "0xc4ceb9fe1a85ec53UL" in cls and cls.count("x ^= x >> 33") == 3 and "return (int)x;" in cls
    assert "public bool Equals(long x, long y) { return x == y; }" in cls                                   # equality unchanged: same edge set, same first-seen order
    assert "new HashSet<long>(EdgeKeyComparer.Instance)" in v
    assert C1 == 0xff51afd7ed558ccd and C2 == 0xc4ceb9fe1a85ec53


def test_the_default_long_hash_collides_heavily_on_adjacent_vertex_edges_and_the_mixer_does_not():
    keys = grid_edge_keys(120)                                                                              # 14,400 vertices, ~42k edges (a real review mesh has 10x more)
    buckets = 104729                                                                                        # a prime > 2n, like the framework's table sizes
    d_cost, d_max, d_distinct = chain_cost(keys, default_long_hash, buckets)
    m_cost, m_max, m_distinct = chain_cost(keys, fmix64_hash, buckets)
    assert d_distinct < len(keys) / 20                                                                      # the default hash folds >20 edges onto every hash code
    assert m_distinct > 0.99 * len(keys)
    assert d_cost > 25 * m_cost and d_max > 10 * m_max                                                      # deterministic, machine-independent (counts, not seconds)
    assert m_cost < 2.0


def test_the_mixer_keeps_the_edge_set_and_order_of_a_plain_set():
    keys = sorted(grid_edge_keys(40))
    order = []
    seen = set()
    for k in keys + keys[::-1]:                                                                             # every edge is visited twice, as by the two triangles that share it
        if k not in seen:
            seen.add(k)
            order.append(k)
    assert order == keys and len(seen) == len(keys)
    assert all(fmix64_hash(k) == fmix64_hash(k) for k in keys)                                              # pure function of the key


def test_neutral_fingerprint_is_instance_local_while_reload_uses_numeric_tolerance(rt):
    # Measured in two live reloads: two desired-command floats differ by 3.58e-7,
    # while solved muscles, body pose, bone positions and blendshapes are identical.
    a = healthy()
    b = copy.deepcopy(a)
    cur = sub(b, "current")
    cur["restMuscles"][0] += 3.5762786865234375e-7
    cur["restSha"] = "new-instance-fingerprint"
    assert rt.TOL["muscle"] == 2e-3
    assert rt.compare_snapshots(a, b, "reconstructed neutral")["ok"]
    cur["restMuscles"][0] += 0.01
    r = rt.compare_snapshots(a, b, "real drift")
    assert not r["ok"] and any("restMuscles" in p for p in r["problems"])
    cur["restMuscles"] = list(sub(a, "current")["restMuscles"])
    cur["restImmutable"] = False
    assert not rt.compare_snapshots(a, b, "mutated in same instance")["ok"]
