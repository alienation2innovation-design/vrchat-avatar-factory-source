"""The tracked successor chain with fake Blender/Unity runners: export is bound to the blend, the project holds exactly the exported FBX, nothing is overwritten, a failed job stops the chain."""
import hashlib
import json
from pathlib import Path

import pytest

from tools.phase import ship_finish_chain as SC


@pytest.fixture(autouse=True)
def _chain_tests_do_not_read_this_machines_memory(request, monkeypatch):
    if "capacity_preflight" not in request.node.name:
        monkeypatch.setattr("factory.storage.ram_admission", lambda *a, **k: {"ok": True, "why": "fixture", "numbers": {}})


def _world(tmp):
    repo = tmp / "repo"
    (repo / "avatar-projects" / "p" / "ship").mkdir(parents=True)
    # preflight_ram_gb / disk_floor_gb / preflight_disk_gb: 0 decouple these file-behavior tests from the live machine's RAM and free disk at test
    # time (12 failures appeared the day the host dropped under the 20 GB floor; capacity_preflight's own logic is tested directly, with explicit
    # numbers, in test_capacity_preflight_pure_numbers).
    (repo / "avatar-projects" / "p" / "ship" / "chain.json").write_text(json.dumps({"fx_spec": "x.json", "textures": {"albedo": ["Assets/LordZ/Textures/a.png"], "normal": ["Assets/LordZ/Textures/n.png"]}, "osc_params": [], "preflight_ram_gb": 0, "disk_floor_gb": 0, "preflight_disk_gb": 0}), encoding="utf-8")
    can = tmp / "canonical"
    parent = can / "builds" / "_unity" / "p-ship-t0"
    for d in ("Packages", "ProjectSettings", "Library", "Assets/XR", "Assets/AvatarFactory", "Assets/Editor", "Assets/AFCapture", "Assets/LordZ/Textures", "Assets/LordZ/Model", "Assets/LordZ/Shaders"):
        (parent / d).mkdir(parents=True)
        (parent / d / "f.txt").write_text("x", encoding="utf-8")
    for m in ("Assets/LordZ.meta", "Assets/LordZ/Textures.meta", "Assets/LordZ/Model.meta"):
        (parent / m).write_text("m", encoding="utf-8")
    (parent / "Assets/LordZ/Model/lord-z.fbx.meta").write_text("old", encoding="utf-8")
    (can / "builds" / "_work" / "base-v1" / "clothing-ready" / "ship").mkdir(parents=True)
    blend = tmp / "succ.blend"
    blend.write_bytes(b"blend bytes")
    return repo, can, blend


def _blender_ok(blend, script, args, label):
    spec = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    Path(spec["out_fbx"]).write_bytes(b"fbx from " + Path(blend).read_bytes())
    Path(spec["report"]).write_text(json.dumps({"sha256": hashlib.sha256(Path(spec["out_fbx"]).read_bytes()).hexdigest()}), encoding="utf-8")
    return {"ok": True, "returncode": 0, "tail": ""}


def test_export_then_project_binds_the_exact_export_and_never_overwrites(tmp_path):
    repo, can, blend = _world(tmp_path)
    calls = []
    ch = SC.Chain(repo, "p", "t1", "t0", blend, canonical=can, unity_runner=lambda *a: calls.append(a) or {"ok": True}, blender_runner=_blender_ok, log=lambda *_: None)
    ch.run(["export", "project"])
    proj_fbx = ch.proj / "Assets" / "LordZ" / "Model" / "lord-z.fbx"
    assert proj_fbx.read_bytes() == ch.fbx.read_bytes() == b"fbx from blend bytes"
    assert not (ch.proj / "Assets/LordZ/Model/lord-z.fbx.meta").exists()          # a fresh import, not the parent's
    assert (can / "builds/_unity/p-ship-t0/Assets/LordZ/Model/lord-z.fbx.meta").read_text(encoding="utf-8") == "old"      # the parent is untouched
    ch.run(["export", "project"])                                                    # idempotent: the same export is recognised
    ch.fbx.write_bytes(b"a different export")
    with pytest.raises(SC.ChainError, match="refusing to overwrite"):
        ch.run(["project"])


def test_a_failed_blender_export_stops_the_chain(tmp_path):
    repo, can, blend = _world(tmp_path)
    ch = SC.Chain(repo, "p", "t2", "t0", blend, canonical=can, unity_runner=lambda *a: {"ok": True}, blender_runner=lambda *a: {"ok": False, "returncode": 1, "tail": "boom"}, log=lambda *_: None)
    with pytest.raises(SC.ChainError, match="Blender export failed"):
        ch.run(["export", "project"])
    assert not ch.proj.exists()


def test_a_unity_job_that_does_not_complete_raises(tmp_path):
    repo, can, blend = _world(tmp_path)
    ch = SC.Chain(repo, "p", "t3", "t0", blend, canonical=can, unity_runner=lambda *a: {"ok": False, "tail": "COMPILE_ERROR"}, blender_runner=_blender_ok, log=lambda *_: None)
    ch.run(["export", "project"])
    with pytest.raises(SC.ChainError, match="did not|failed"):
        ch.unity("AFFace.Run", "face", [])


def test_copy_library_false_skips_the_parent_cache_and_true_copies_it(tmp_path):
    repo, can, blend = _world(tmp_path)
    cfgp = repo / "avatar-projects" / "p" / "ship" / "chain.json"
    cfg = json.loads(cfgp.read_text(encoding="utf-8"))
    cfgp.write_text(json.dumps({**cfg, "copy_library": False}), encoding="utf-8")
    ch = SC.Chain(repo, "p", "t9", "t0", blend, canonical=can, unity_runner=lambda *a: {"ok": True}, blender_runner=_blender_ok, log=lambda *_: None)
    ch.run(["export", "project"])
    assert not (ch.proj / "Library").exists()                                             # the cache is regenerable; the successor does not pay for it
    cfgp.write_text(json.dumps({**cfg, "copy_library": True}), encoding="utf-8")
    ch2 = SC.Chain(repo, "p", "t8", "t0", blend, canonical=can, unity_runner=lambda *a: {"ok": True}, blender_runner=_blender_ok, log=lambda *_: None)
    ch2.run(["export", "project"])
    assert (ch2.proj / "Library").is_dir()


ARM_CAL = {"roll_left_deg": 18.7, "roll_right_deg": -17.1, "tolerance_deg": 3.0}
ARM_BONES = ["LeftUpperArm", "RightUpperArm", "LeftLowerArm", "RightLowerArm", "LeftHand", "RightHand"]
HUMAN_MAPPING = [{"human": "LeftEye", "bone": "LeftEye"}, {"human": "RightEye", "bone": "RightEye"}, {"human": "LeftUpperArm", "bone": "LeftUpperArm"}]


def _write_armref_fixtures(repo):
    """The C# scripts recover_arm_reference() copies into the project; content is irrelevant, only presence/path matters in these tests."""
    (repo / "tools" / "phase").mkdir(parents=True, exist_ok=True)
    (repo / "tools" / "phase" / "LordZShip.cs.txt").write_text("// fake", encoding="utf-8")
    (repo / "tools" / "phase" / "TPoseSkeleton.cs.txt").write_text("// fake", encoding="utf-8")
    (repo / "tools" / "phase" / "PoseDump.cs.txt").write_text("// fake", encoding="utf-8")
    (repo / "x.json").write_text("{}", encoding="utf-8")


def _fake_unity_with_armref(calls, *, tpose_ok=True, roll=None, roundtrip_bones=None):
    """A fake unity_runner that creates every file `build()` expects, and for TPoseSkeleton.Run/PoseDump.Run writes
    real JSON a real `recover_arm_reference()` can read back and verify -- not placeholder bytes."""
    roll = roll if roll is not None else {"Left": ARM_CAL["roll_left_deg"], "Right": ARM_CAL["roll_right_deg"]}

    def fake_unity(project, method, log, args, env, candidate=None, outputs=()):
        calls.append((method, dict(env)))
        proj = Path(project)
        tag = proj.name.rsplit("-ship-", 1)[-1]
        for e in ("Assets/LordZ/Prefabs/LordZ_Ship.prefab", "Assets/LordZ/Prefabs/LordZ_Ship_Toggles.prefab", "Assets/LordZ/Prefabs/LordZ_Ship_%s.prefab" % tag,
                  "Assets/LordZ/Prefabs/LordZ_Ship_%s_rt.prefab" % tag, "Assets/LordZ/Fx/FX_Combined.controller"):
            p = proj / e
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x", encoding="utf-8")                                    # a job that completes writes its assets (again, on a rerun)
        for o in outputs:                                                           # ...and every output it declared (reports); the specific files below overwrite these with real content
            Path(o).parent.mkdir(parents=True, exist_ok=True)
            Path(o).write_text("{}", encoding="utf-8")
        if method == "LordZShip.Build":
            (proj / "human-mapping-post-build.json").write_text(json.dumps(HUMAN_MAPPING), encoding="utf-8")
        elif method == "TPoseSkeleton.Run":
            (proj / "tpose-skeleton.json").write_text(json.dumps({"tpose": tpose_ok, "stale": False, "bones": 67, "applied_roll_deg": roll, "human": HUMAN_MAPPING, "human_after_reimport": HUMAN_MAPPING}), encoding="utf-8")
            (proj / "imported-arm-frames.json").write_text(json.dumps([{"bone": b, "world_rot": [0.0, 0.0, 0.0, 1.0]} for b in ARM_BONES]), encoding="utf-8")
            (proj / "applied-arm-frames.json").write_text(json.dumps([{"bone": b, "world_rot": [0.02, 0.3, 0.0, 0.95]} for b in ARM_BONES]), encoding="utf-8")
            (proj / "reimported-arm-frames.json").write_text(json.dumps([{"bone": b, "world_rot": [0.02, 0.3, 0.0, 0.95]} for b in ARM_BONES]), encoding="utf-8")
        elif method == "PoseDump.Run":
            quat = [0.0, 0.0, 0.0, 1.0]
            from tools.phase import roundtrip_gate as _RG
            limb = sorted(_RG.REQUIRED_BONES | {"Hips"}) if roundtrip_bones is None else roundtrip_bones       # the gate needs the whole bilateral limb set and the hips
            bind = {b: {"rot": quat, "pos": [0.0, 0.0, 0.0]} for b in limb}
            rest = {"name": "rest", "rot": {b: quat for b in limb}, "bones": {b: [0.0, 0.0, 0.0] for b in limb}}
            out = Path(env["AF_POSE_OUT"])
            out.mkdir(parents=True, exist_ok=True)
            (out / "meta.json").write_text(json.dumps({"bind": bind, "poses": [rest]}), encoding="utf-8")
        return {"ok": True}

    return fake_unity


def test_build_reapplies_the_ship_r6_arm_reference_roll_after_the_clean_reimport(tmp_path):
    """z2qe-clean..z3z regression: `LordZShip.Build`'s CreateFromThisModel reimport discards the SHIP-R6 upper-arm
    reference roll and nothing downstream ever reapplied it (arm-import-review-20261101.json measured
    LeftUpperArm/RightUpperArm ~18.9/17.3 degrees off z2g on the exact z3z candidate). `build()` must run
    TPoseSkeleton.Run with the established roll, after LordZShip.Build and before anything else reads the Avatar,
    and the read-back verification (not just the file's presence) must actually pass."""
    repo, can, blend = _world(tmp_path)
    _write_armref_fixtures(repo)
    cfgp = repo / "avatar-projects" / "p" / "ship" / "chain.json"
    cfgp.write_text(json.dumps({**json.loads(cfgp.read_text(encoding="utf-8")), "arm_reference": ARM_CAL}), encoding="utf-8")
    calls = []

    ch = SC.Chain(repo, "p", "t4", "t0", blend, canonical=can, unity_runner=_fake_unity_with_armref(calls), blender_runner=_blender_ok, log=lambda *_: None)
    ch.run(["export", "project"])
    ch.adopt = lambda: calls.append(("adopt", {}))                      # adopt/bridge.sync_bridge needs a real Unity project; the ordering claim stops at adopt()
    ch.build()
    methods = [m for m, _ in calls]
    assert methods.index("LordZShip.Build") < methods.index("TPoseSkeleton.Run") < methods.index("PoseDump.Run") < methods.index("adopt")
    armref_env = dict(calls[methods.index("TPoseSkeleton.Run")][1])
    # explicit production values on every call -- never left to an inherited/ambient env var
    assert armref_env["AF_TPOSE"] == "1"
    assert armref_env["AF_STALE"] == "0"
    assert armref_env["AF_ROLL_L"] == str(ARM_CAL["roll_left_deg"])
    assert armref_env["AF_ROLL_R"] == str(ARM_CAL["roll_right_deg"])
    assert (ch.proj / "Assets" / "Editor" / "TPoseSkeleton.cs").is_file()
    report = json.loads((ch.work / "armref-verify.json").read_text(encoding="utf-8"))
    assert report["ok"], report["problems"]


def test_an_avatar_with_no_arm_reference_record_never_gets_one_applied(tmp_path):
    """Isolation: a product that declares no `arm_reference` (any avatar other than lord-z, today) must not have
    the 18.7/-17.1 figures -- or any default -- silently applied. `build()` must not even call TPoseSkeleton.Run."""
    repo, can, blend = _world(tmp_path)                                 # _world's chain.json has no arm_reference key
    _write_armref_fixtures(repo)
    calls = []
    ch = SC.Chain(repo, "p", "t5", "t0", blend, canonical=can, unity_runner=_fake_unity_with_armref(calls), blender_runner=_blender_ok, log=lambda *_: None)
    ch.run(["export", "project"])
    ch.adopt = lambda: calls.append(("adopt", {}))
    assert ch.recover_arm_reference() is None
    ch.build()
    methods = [m for m, _ in calls]
    assert "TPoseSkeleton.Run" not in methods
    assert "PoseDump.Run" not in methods
    assert not (ch.proj / "Assets" / "Editor" / "TPoseSkeleton.cs").exists()


def test_a_calibration_that_fails_readback_verification_stops_the_build(tmp_path):
    """Proving a mocked TPoseSkeleton.Run was CALLED is not proving the calibration took: if the read-back shows
    AF_TPOSE never actually applied (tpose: false), `build()` must raise, not continue to toggles/FX/adopt."""
    repo, can, blend = _world(tmp_path)
    _write_armref_fixtures(repo)
    cfgp = repo / "avatar-projects" / "p" / "ship" / "chain.json"
    cfgp.write_text(json.dumps({**json.loads(cfgp.read_text(encoding="utf-8")), "arm_reference": ARM_CAL}), encoding="utf-8")
    calls = []
    ch = SC.Chain(repo, "p", "t6", "t0", blend, canonical=can, unity_runner=_fake_unity_with_armref(calls, tpose_ok=False), blender_runner=_blender_ok, log=lambda *_: None)
    ch.run(["export", "project"])
    with pytest.raises(SC.ChainError, match="did not verify"):
        ch.build()
    methods = [m for m, _ in calls]
    assert "AFToggles.Build" not in methods                              # stopped before anything downstream read the unverified Avatar


@pytest.mark.parametrize("dumped", [ARM_BONES + ["Hips"], ["Hips"], ARM_BONES + ["Hips", "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "RightUpperLeg", "RightFoot"]],
                         ids=["no leg rows", "no limb rows", "one shin missing"])
def test_a_pose_dump_without_every_limb_measurement_stops_the_build(tmp_path, dumped):
    """Codex review R1 (2026-11-20): the real chain path.  A dump that lacks limb rows used to come back PASS from the round-trip check and the build went on."""
    repo, can, blend = _world(tmp_path)
    _write_armref_fixtures(repo)
    cfgp = repo / "avatar-projects" / "p" / "ship" / "chain.json"
    cfgp.write_text(json.dumps({**json.loads(cfgp.read_text(encoding="utf-8")), "arm_reference": ARM_CAL}), encoding="utf-8")
    calls = []
    ch = SC.Chain(repo, "p", "t6", "t0", blend, canonical=can, unity_runner=_fake_unity_with_armref(calls, roundtrip_bones=dumped), blender_runner=_blender_ok, log=lambda *_: None)
    ch.run(["export", "project"])
    with pytest.raises(SC.ChainError, match="did not verify"):
        ch.build()
    assert "AFToggles.Build" not in [m for m, _ in calls]
    rep = json.loads((ch.work / "armref-verify.json").read_text(encoding="utf-8"))
    assert not rep["ok"] and any("nothing was judged" in p for p in rep["problems"])


def test_capacity_preflight_pure_numbers():
    from tools.phase.ship_finish_chain import capacity_preflight
    ok = capacity_preflight(cfg={}, free_gb=31.0, avail_ram_gb=8.0)
    assert ok["ok"] and "31.0" in ok["why"]
    low = capacity_preflight(cfg={}, free_gb=21.0, avail_ram_gb=8.0)
    assert not low["ok"] and "reclaim" in low["why"]                      # 21 < 20 floor + 2.5 run peak
    ram = capacity_preflight(cfg={}, free_gb=31.0, avail_ram_gb=2.0)
    assert not ram["ok"] and "RAM" in ram["why"]
    cfgd = capacity_preflight(cfg={"preflight_disk_gb": 0.5, "disk_floor_gb": 20.0}, free_gb=21.0, avail_ram_gb=8.0)
    assert cfgd["ok"]                                                     # the estimate is config, not a constant


# =========================================================================== resume and identity (audit 2026-11-05 findings 4 and 5): an existing file is not a bound result
def _chain(tmp_path, tag, unity=None, **kw):
    repo, can, blend = _world(tmp_path)
    cfgp = repo / "avatar-projects" / "p" / "ship" / "chain.json"
    cfgp.write_text(json.dumps({**json.loads(cfgp.read_text(encoding="utf-8")), "stills_poses": "rest", "seq_keys": "rest"}), encoding="utf-8")
    ch = SC.Chain(repo, "p", tag, "t0", blend, canonical=can, unity_runner=unity or (lambda *a: {"ok": True}), blender_runner=_blender_ok, log=lambda *_: None, **kw)
    return ch, repo, can, blend


def test_a_changed_blend_is_never_served_by_the_old_fbx(tmp_path):
    ch, repo, can, blend = _chain(tmp_path, "r1")
    ch.run(["export"])
    rc = json.loads((ch.cdir / "export-receipt.json").read_text(encoding="utf-8"))
    assert rc["source_blend"]["sha256"] == SC.sha(blend) and rc["fbx"]["sha256"] == SC.sha(ch.fbx)
    rec = json.loads((repo / "avatar-projects/p/ship/export-r1.json").read_text(encoding="utf-8"))          # the tracked record is written by the chain, bound the same way
    assert rec["source_sha256"] == SC.sha(blend) and rec["export"]["sha256"] == SC.sha(ch.fbx)
    ch.run(["export"])                                                                                         # the same blend: reused by its receipt
    blend.write_bytes(b"a repaired blend")
    with pytest.raises(SC.ChainError, match="no receipt binds it to this blend"):
        ch.run(["export"])
    assert ch.fbx.read_bytes() == b"fbx from blend bytes"                                                     # and never overwritten


def test_an_fbx_with_no_receipt_at_all_is_not_reused(tmp_path):
    ch, repo, can, blend = _chain(tmp_path, "r2")
    ch.fbx.write_bytes(b"left by something else")
    with pytest.raises(SC.ChainError, match="no receipt binds it"):
        ch.run(["export"])


def test_a_project_cloned_with_other_textures_is_not_reused_for_this_run(tmp_path):
    ch, repo, can, blend = _chain(tmp_path, "r3")
    ch.run(["export", "project"])
    tex = tmp_path / "new_albedo.png"
    tex.write_bytes(b"a replacement texture")
    ch2 = SC.Chain(repo, "p", "r3", "t0", blend, albedo=tex, canonical=can, unity_runner=lambda *a: {"ok": True}, blender_runner=_blender_ok, log=lambda *_: None)
    with pytest.raises(SC.ChainError, match="cloned with other inputs \\(albedo_sha256\\)"):
        ch2.run(["project"])                                                                                   # same FBX, other texture: the old skip took this
    (ch.proj / "chain-project-receipt.json").unlink()                                                         # a project from before receipts: the texture files themselves are compared
    with pytest.raises(SC.ChainError, match="is not the replacement texture given to this run"):
        ch2.run(["project"])
    ch.run(["project"])                                                                                        # the run that asks for no replacement still recognises its project


def _tools_ran(project, stamp=None):
    """the tool identity a real job echoes into DONE.json: the scripts it loaded and the stamp its code was compiled with (here: what is installed, unless `stamp` forges another)"""
    from tools.phase import capture_tools as CT
    now = CT.installed(project); dig = CT.stamp_digest(now)
    return {"capture_tools_loaded": now, "compiled_tools": {"stamp_compiled": stamp or dig, "stamp_disk": dig, "script_compilation_failed": False}}


def _capturing_unity(calls, marker=None, write=True):
    def fake(project, method, log, args, env, candidate=None, outputs=()):
        calls.append(method)
        args = [str(a) for a in args]
        if write and "-afCaptureOut" in args:
            out = Path(args[args.index("-afCaptureOut") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "DONE.json").write_text(json.dumps(marker or {"status": "COMPLETED", "avatar_id": env["AF_AVATAR_ID"], "project": str(project), "operation": env["AF_OPERATION"], **_tools_ran(project)}), encoding="utf-8")
        return {"ok": True}
    return fake


def test_a_capture_group_is_reused_only_for_this_candidate_project_and_assembly(tmp_path):
    calls = []
    ch, repo, can, blend = _chain(tmp_path, "r4", unity=_capturing_unity(calls))
    ch.run(["export", "project"])
    for rel in ("Assets/LordZ/Prefabs/LordZ_Ship_r4_rt.prefab", "Assets/LordZ/Fx/FX_Combined.controller", "Assets/LordZ/Materials/Body.mat", "Assets/LordZ/Model/lord-z.fbx.meta"):
        (ch.proj / rel).parent.mkdir(parents=True, exist_ok=True)
        (ch.proj / rel).write_text("v1 " + rel, encoding="utf-8")
    ch.captures()
    assert calls == ["AFFace.Run", "AFGarment.Run", "AFGarment.Run"]
    ch.captures()                                                                                              # unchanged: nothing is captured again
    assert len(calls) == 3
    caps = ch.work / "captures"
    for rel in ("Assets/LordZ/Prefabs/LordZ_Ship_r4_rt.prefab", "Assets/LordZ/Fx/FX_Combined.controller", "Assets/LordZ/Materials/Body.mat", "Assets/LordZ/Model/lord-z.fbx.meta"):
        before = len(calls)
        (ch.proj / rel).write_text("v2 " + rel, encoding="utf-8")                                              # a changed prefab / controller / material / importer setting: the old captures are of another assembly
        assert any("assembly changed" in p for p in ch.capture_group_problems(caps / "face")), rel
        ch.captures()
        assert len(calls) == before + 3, rel
    assert len(list(caps.glob("face.stale-*"))) == 4 and (caps / "face" / "DONE.json").is_file()              # set aside, never deleted


def test_a_foreign_or_bare_completed_marker_is_not_a_capture_of_this_candidate(tmp_path):
    calls = []
    ch, repo, can, blend = _chain(tmp_path, "r5", unity=_capturing_unity(calls))
    ch.run(["export", "project"])
    caps = ch.work / "captures"
    for grp, marker in (("face", {"status": "COMPLETED"}), ("stills", {"status": "COMPLETED", "avatar_id": "p-ship-other", "project": str(ch.proj)}),
                        ("hires", {"status": "COMPLETED", "avatar_id": ch.avatar_id, "project": str(tmp_path / "another-project")})):
        (caps / grp).mkdir(parents=True)
        (caps / grp / "DONE.json").write_text(json.dumps(marker), encoding="utf-8")
        assert ch.capture_group_problems(caps / grp)
    ch.captures()
    assert len(calls) == 3                                                                                     # all three were made again; the old code skipped every one of them
    assert ch.capture_group_problems(caps / "face") == []


def test_a_missing_capture_is_made_and_an_unfinished_one_is_not_reused(tmp_path):
    calls = []
    ch, repo, can, blend = _chain(tmp_path, "r6", unity=_capturing_unity(calls, marker={"status": "RUNNING"}))
    ch.run(["export", "project"])
    ch.captures()
    assert len(calls) == 3 and ch.capture_group_problems(ch.work / "captures" / "face")


def test_a_clean_no_op_that_leaves_an_older_output_is_a_failure(tmp_path):
    import os
    import time
    ch, repo, can, blend = _chain(tmp_path, "r7", unity=lambda *a, **k: {"ok": True})
    ch.run(["export", "project"])
    prefab = ch.proj / "Assets/LordZ/Prefabs/LordZ_Ship.prefab"
    prefab.parent.mkdir(parents=True)
    prefab.write_text("from an earlier run", encoding="utf-8")
    os.utime(prefab, (time.time() - 3600, time.time() - 3600))
    with pytest.raises(SC.ChainError, match="STALE"):
        ch.unity("LordZShip.Build", "build", [], expect=["Assets/LordZ/Prefabs/LordZ_Ship.prefab"])
    report = ch.work / "fx.txt"
    with pytest.raises(SC.ChainError, match="left no"):
        ch.unity("AFFx.Build", "fx", [], outputs=[report])                                                     # a declared report the job never wrote


def test_exited_clean_unbound_is_never_a_success(tmp_path, monkeypatch):
    ch, repo, can, blend = _chain(tmp_path, "r8", unity=lambda *a, **k: {"ok": True, "unbound": True})
    ch.run(["export", "project"])
    with pytest.raises(SC.ChainError, match="EXITED_CLEAN_UNBOUND is not a success"):
        ch.unity("LordZShip.Build", "build", [])

    class Done:
        returncode = 1
        stdout = "\n" + json.dumps({"status": "EXITED_CLEAN_UNBOUND", "exit_status": 0})
        stderr = ""
    seen = {}

    def run(cmd, **kw):
        seen["env"] = kw["env"]
        return Done()
    monkeypatch.setattr(SC.subprocess, "run", run)
    log = tmp_path / "clean.log"
    log.write_text("no errors here", encoding="utf-8")                                                         # the old rule: exit 0 and no 'error CS' in the log was enough
    res = SC.default_unity_runner(ch.proj, "LordZShip.Build", log, [], {}, candidate=ch.model(), outputs=[tmp_path / "ship-report.json"])
    assert res["ok"] is False and res["unbound"] is True
    assert seen["env"]["AF_CANDIDATE_PATH"] == str(ch.model()) and json.loads(seen["env"]["AF_OUTPUTS"]) == [str(tmp_path / "ship-report.json")]


def test_the_material_readback_is_a_standard_stage_between_build_and_captures():
    assert SC.STAGES.index("build") < SC.STAGES.index("readback") < SC.STAGES.index("captures")
    src = (Path(SC.__file__).parent / "lord_z_mission_handlers.py").read_text(encoding="utf-8")
    assert 'for stage in ("project", "build", "readback", "captures")' in src


def test_the_assembly_identity_names_what_changed_and_keeps_unrelated_dependencies_apart(tmp_path):
    from factory.avatar import capture_chain as CC
    proj = tmp_path / "proj"
    files = {"Assets/LordZ/Model/lord-z.fbx": "fbx", "Assets/LordZ/Model/lord-z.fbx.meta": "guid: ffffffffffffffffffffffffffffffff\nimporter v1", "Assets/LordZ/Materials/LordZ_Body.mat": "m_Shader: {guid: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa}\n tex {guid: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb}",
             "Assets/LordZ/Materials/LordZ_Gold.mat": "m_Shader: {guid: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa}\n _Glossiness: 0.5", "Assets/LordZ/Shaders/S.shader": "shader", "Assets/LordZ/Shaders/S.shader.meta": "guid: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
             "Assets/LordZ/Textures/body.png": "pixels", "Assets/LordZ/Textures/body.png.meta": "guid: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", "Assets/LordZ/Fx/FX.controller": "layers",
             "Assets/LordZ/Prefabs/A_rt.prefab": "--- !u!1001 &10\nPrefabInstance:\n  m_AddedComponents:\n  - addedObject: {fileID: 3}\n  - addedObject: {fileID: 4}\n  m_SourcePrefab: {fileID: 100100000, guid: ffffffffffffffffffffffffffffffff, type: 3}\n"
             "--- !u!1 &1 stripped\nGameObject:\n  m_CorrespondingSourceObject: {fileID: 6, guid: ffffffffffffffffffffffffffffffff, type: 3}\n"
             "--- !u!137 &2 stripped\nSkinnedMeshRenderer:\n  m_CorrespondingSourceObject: {fileID: 5, guid: ffffffffffffffffffffffffffffffff, type: 3}\n m: 1\n"
             "--- !u!114 &3\nMonoBehaviour:\n  m_GameObject: {fileID: 1}\n baseAnimationLayers: []\n--- !u!114 &4\nMonoBehaviour:\n  m_GameObject: {fileID: 1}\n allowGrabbing: 1\n",
             "tpose-skeleton.json": "{}"}
    for rel, text in files.items():
        (proj / rel).parent.mkdir(parents=True, exist_ok=True)
        (proj / rel).write_text(text, encoding="utf-8")
    base = CC.assembly_identity(proj)
    assert CC.assembly_identity(proj) == base and CC.assembly_identity(tmp_path / "nowhere") is None

    def after(rel, text):
        (proj / rel).write_text(text, encoding="utf-8")
        now = CC.assembly_identity(proj)
        (proj / rel).write_text(files[rel], encoding="utf-8")
        assert now["assembly_sha256"] != base["assembly_sha256"] and CC.assembly_diff(base, now) == [rel]      # the full identity always changes, and says which file
        return sorted(k for k in base["classes"] if base["classes"][k] != now["classes"].get(k))
    assert after("Assets/LordZ/Materials/LordZ_Gold.mat", "m_Shader: {guid: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa}\n _Glossiness: 0.9") == ["material:lordzgold"]     # same texture images, other material values
    assert after("Assets/LordZ/Textures/body.png", "other pixels") == ["material:lordzbody"]                                                                  # a texture belongs to the material that references it
    assert after("Assets/LordZ/Shaders/S.shader", "another shader") == ["material:lordzbody", "material:lordzgold"]
    assert after("Assets/LordZ/Model/lord-z.fbx.meta", "guid: ffffffffffffffffffffffffffffffff\nimporter v2") == ["model"]
    assert after("tpose-skeleton.json", '{"roll": 1}') == ["model"]
    assert after("Assets/LordZ/Fx/FX.controller", "other layers") == ["fx_controller"]
    assert after("Assets/LordZ/Prefabs/A_rt.prefab", files["Assets/LordZ/Prefabs/A_rt.prefab"].replace("allowGrabbing: 1", "allowGrabbing: 0")) == ["physbones"]
    assert after("Assets/LordZ/Prefabs/A_rt.prefab", files["Assets/LordZ/Prefabs/A_rt.prefab"].replace("m: 1", "m: 2")) == ["renderers"]
    assert after("Assets/LordZ/Model/lord-z.fbx", "another fbx") == []                                         # the model bytes are the candidate's identity (compared part by part in Blender), not a dependency class


def test_capacity_preflight_refuses_an_unknown_ram_reading(monkeypatch):
    from factory import storage as ST
    monkeypatch.setattr(ST, "available_ram_gb", lambda: None)
    got = SC.capacity_preflight(cfg={}, free_gb=500.0)
    assert got["ok"] is False and "cannot be read" in got["why"]


def test_capacity_preflight_live_uses_the_measured_admission(monkeypatch):
    from factory import storage as ST
    monkeypatch.setattr(ST, "available_ram_gb", lambda: 8.0)
    monkeypatch.setattr(ST, "ram_admission", lambda *a, **k: {"ok": False, "why": "8.0 GB < 11 GB required", "numbers": {"required_gb": 11}})
    got = SC.capacity_preflight(cfg={}, free_gb=500.0)
    assert got["ok"] is False and "11 GB required" in got["why"]                                      # 8 GB clears the old fixed 4 GB; it does not clear what was measured


def test_every_unity_call_of_a_keyed_job_is_a_phase_of_its_lifecycle_and_refused_by_the_budget(tmp_path, monkeypatch):
    """The mid-raise run is made outside Chain.run: it is still a phase of the job's one reservation, and a disk that no longer has the space refuses it before the Editor."""
    from factory import storage as ST
    repo, can, blend = _world(tmp_path)
    monkeypatch.setattr(ST, "root", lambda _r: tmp_path / "_locks" / "storage")
    bud = {"schema": "af-storage-budget/1", "volume": "C:/", "floor_gb": 20.0, "critical_gb": 5.0, "external": []}
    monkeypatch.setattr(ST, "budget", lambda r: bud)
    roomy = {"free_bytes": int(100 * ST.GB), "items": {}}
    monkeypatch.setattr(ST, "measure", lambda r, b=None, **k: dict(roomy))
    alive = ST.open_lifecycle(repo, "op-x", "job", 2.5, phase="outer", bud=bud, measured=roomy, sample_s=0)
    seen = []

    def runner(*a, **k):
        seen.append([h["phase"] for h in ST.reservations(repo)["live"][0]["holders"]])
        return {"ok": True}
    ch = SC.Chain(repo, "p", "t7", "t0", blend, canonical=can, unity_runner=runner, blender_runner=_blender_ok, log=lambda *_: None)
    ch.cfg.update(storage_key="op-x", disk_floor_gb=20.0, preflight_disk_gb=2.5)
    ch.work.mkdir(parents=True, exist_ok=True)
    ch.unity("AFGarment.Run", "midraise", ["-afPoses", "rest"])
    assert seen == [["outer", "unity:midraise"]] and sum(r["need_gb"] for r in ST.reservations(repo)["live"]) == 2.5
    monkeypatch.setattr(ST, "measure", lambda r, b=None, **k: {"free_bytes": int(21 * ST.GB), "items": {}})
    with pytest.raises(SC.ChainError, match="refused by the disk budget"):
        ch.unity("AFGarment.Run", "midraise2", ["-afPoses", "rest"])
    assert len(seen) == 1                                                                              # the Editor was never started
    alive.release(measured=roomy)


def test_object_names_reach_the_exporter_and_the_receipt_and_are_absent_by_default(tmp_path):
    """A candidate saved under its own object names is exported under the route's names: the mapping is passed to the exporter (which renames in memory only) and
    recorded in the receipt; without it the export spec is exactly what it was."""
    repo, can, blend = _world(tmp_path)
    seen = []

    def _b(blend_, script, args, label):
        seen.append(json.loads(Path(args[0]).read_text(encoding="utf-8")))
        return _blender_ok(blend_, script, args, label)
    names = {"Armature": "ARM_A_Armature", "Lord_Z_Base_Body": "ARM_A_Body", "Lord_Z_Garments": "ARM_A_Garments"}
    ch = SC.Chain(repo, "p", "t1", "t0", blend, canonical=can, unity_runner=lambda *a: {"ok": True}, blender_runner=_b, log=lambda *_: None, object_names=names)
    ch.run(["export"])
    assert seen[0]["object_names"] == names
    assert json.loads((ch.cdir / "export-receipt.json").read_text(encoding="utf-8"))["object_names"] == names
    ch2 = SC.Chain(repo, "p", "t2", "t0", blend, canonical=can, unity_runner=lambda *a: {"ok": True}, blender_runner=_b, log=lambda *_: None)
    ch2.run(["export"])
    assert "object_names" not in seen[1] and "object_names" not in json.loads((ch2.cdir / "export-receipt.json").read_text(encoding="utf-8"))


def test_a_candidates_declared_editor_flags_reach_every_unity_launch_and_only_allowed_ones(tmp_path):
    """2026-11-19: a candidate whose Editor runs must not use Burst declares the switch; the chain passes it to every Unity job of that candidate, and nothing but the
    closed list is accepted (the variable is not a way to pass arbitrary Editor arguments)."""
    from tools.runtime_probe import unity_run as UR
    repo, can, blend = _world(tmp_path)
    seen = []

    def _unity(project, method, log, args, env, **kw):
        seen.append(dict(env))
        return {"ok": True}
    ship = repo / "avatar-projects" / "p" / "ship"
    (ship / "editor-flags-t1.json").write_text(json.dumps({"flags": ["--burst-disable-compilation"], "why": "test"}), encoding="utf-8")
    ch = SC.Chain(repo, "p", "t1", "t0", blend, canonical=can, unity_runner=_unity, blender_runner=_blender_ok, log=lambda *_: None)
    assert ch.editor_flags() == ["--burst-disable-compilation"]
    other = SC.Chain(repo, "p", "t2", "t0", blend, canonical=can, unity_runner=_unity, blender_runner=_blender_ok, log=lambda *_: None)
    assert other.editor_flags() == []                                                  # another candidate inherits nothing
    (ship / "editor-flags-t3.json").write_text(json.dumps({"flags": ["-executeMethod", "Evil.Run"]}), encoding="utf-8")
    bad = SC.Chain(repo, "p", "t3", "t0", blend, canonical=can, unity_runner=_unity, blender_runner=_blender_ok, log=lambda *_: None)
    with pytest.raises(SC.ChainError, match="not allowed"):
        bad.editor_flags()
    assert UR.editor_flags({UR.EDITOR_FLAGS_ENV: "--burst-disable-compilation"}) == ["--burst-disable-compilation"]
    assert UR.editor_flags({}) == [] or UR.EDITOR_FLAGS_ENV in __import__("os").environ
    with pytest.raises(ValueError):
        UR.editor_flags({UR.EDITOR_FLAGS_ENV: "--burst-disable-compilation -quit"})


def test_a_candidate_with_its_own_arm_reference_record_uses_it_and_others_keep_the_products(tmp_path):
    """2026-11-19: a candidate whose arm joints were moved failed the roundtrip with the product's reference roll (solved for the product's skeleton).  It declares its own
    measured record; no other candidate inherits it, and an incomplete record is refused."""
    repo, can, blend = _world(tmp_path)
    ship = repo / "avatar-projects" / "p" / "ship"
    cfg = json.loads((ship / "chain.json").read_text(encoding="utf-8"))
    cfg["arm_reference"] = {"roll_left_deg": 18.7, "roll_right_deg": -17.1, "tolerance_deg": 3.0, "roundtrip_max_deg": 5.0, "source": "product"}
    (ship / "chain.json").write_text(json.dumps(cfg), encoding="utf-8")
    (ship / "arm-reference-t1.json").write_text(json.dumps({"roll_left_deg": -2.4, "roll_right_deg": 4.1, "tolerance_deg": 3.0, "roundtrip_max_deg": 5.0, "source": "measured on t1"}), encoding="utf-8")
    mk = lambda tag: SC.Chain(repo, "p", tag, "t0", blend, canonical=can, unity_runner=lambda *a, **k: {"ok": True}, blender_runner=_blender_ok, log=lambda *_: None)
    assert mk("t1").arm_reference()["roll_left_deg"] == -2.4 and mk("t2").arm_reference()["roll_left_deg"] == 18.7
    (ship / "arm-reference-t3.json").write_text(json.dumps({"roll_left_deg": 1.0}), encoding="utf-8")
    with pytest.raises(SC.ChainError, match="lacks"):
        mk("t3").arm_reference()


def _tool_world(tmp_path, tag):
    from tools.phase import capture_tools as CT
    repo, can, blend = _world(tmp_path)
    src = repo / "unity" / "review" / "AFCapture"; src.mkdir(parents=True)
    (src / "AFFx.cs").write_text("// v1\n", encoding="utf-8"); (src / "AFCapture.cs").write_text("// c\n", encoding="utf-8")
    calls = []
    ch = SC.Chain(repo, "p", tag, "t0", blend, canonical=can, unity_runner=_capturing_unity(calls), blender_runner=_blender_ok, log=lambda *_: None)
    return ch, src, calls, CT


def test_syncing_capture_scripts_installs_them_with_a_stamp_and_replaces_an_inherited_one(tmp_path):
    """2026-11-19 (lord-z-ship-z4o, review R1): the cloned project carried its parent's stamp; a changed script was copied over it.  The sync now goes through
    capture_tools.install, so the stamp always names what is installed; an unchanged project is left alone (control)."""
    ch, src, calls, CT = _tool_world(tmp_path, "t1")
    ed = CT.editor_dir(ch.proj)
    ch.sync_capture_tools()
    assert ch.capture_tool_problems() == [] and (ed / "AFFx.cs").read_text(encoding="utf-8") == "// v1\n"
    first = (ed / CT.STAMP).read_text(encoding="utf-8"); mtime = (ed / "AFFx.cs").stat().st_mtime_ns
    ch.sync_capture_tools()                                                                                    # control: nothing changed, nothing rewritten
    assert (ed / CT.STAMP).read_text(encoding="utf-8") == first and (ed / "AFFx.cs").stat().st_mtime_ns == mtime
    (src / "AFFx.cs").write_text("// v2\n", encoding="utf-8")
    shutil_copy = (ed / "AFFx.cs"); shutil_copy.write_text("// v2\n", encoding="utf-8")                        # the old behaviour: the script copied, the inherited stamp left
    assert ch.capture_tool_problems()                                                                          # ... is recognised as inconsistent
    ch.sync_capture_tools()
    assert ch.capture_tool_problems() == [] and (ed / CT.STAMP).read_text(encoding="utf-8") != first


def test_a_completed_capture_made_with_other_tools_is_refused_at_execution_and_never_reused(tmp_path):
    """Review R2: the face job reported COMPLETED while its own marker recorded a compiled stamp other than the installed scripts' digest, and the reuse check accepted
    the group.  Both now refuse; the same marker with the installed identity is accepted (control)."""
    ch, src, calls, CT = _tool_world(tmp_path, "t2")
    ch.sync_capture_tools()
    grp = ch.work / "captures" / "face"; grp.mkdir(parents=True)
    base = {"status": "COMPLETED", "avatar_id": ch.avatar_id, "project": str(ch.proj)}
    good = {**base, **_tools_ran(ch.proj)}
    assert ch.capture_identity_problems(good) == []
    for bad in ({**base}, {**base, **_tools_ran(ch.proj, stamp="0" * 64)}, {**good, "capture_tools_loaded": {"AFFx.cs": "0" * 64}},
                {**good, "compiled_tools": {**good["compiled_tools"], "script_compilation_failed": True}}):
        assert ch.capture_identity_problems(bad)
        (grp / "DONE.json").write_text(json.dumps(bad), encoding="utf-8")
        assert any("compiled" in p or "loaded" in p or "compilation" in p for p in ch.capture_group_problems(grp))
    # execution: a job that writes COMPLETED with a forged stamp stops the chain; its folder stays for the next run to set aside
    forged = SC.Chain(ch.repo, "p", "t2", "t0", ch.blend, canonical=ch.canonical, blender_runner=_blender_ok, log=lambda *_: None,
                      unity_runner=_capturing_unity([], marker={**base, **_tools_ran(ch.proj, stamp="0" * 64)}))
    with pytest.raises(SC.ChainError, match="unverified tools"):
        forged.captures()
    assert (forged.work / "captures" / "face" / "DONE.json").is_file()
    # the installed script changes after a good capture: that capture is of other tools and is not reused
    (grp / "DONE.json").write_text(json.dumps(good), encoding="utf-8")
    (src / "AFFx.cs").write_text("// v3\n", encoding="utf-8")
    ch.sync_capture_tools()
    assert ch.capture_identity_problems(good)


def test_hand_and_leg_reference_options_are_off_unless_declared_and_a_declared_one_must_be_reported_applied(tmp_path):
    """2026-11-20: the hand's own reference (knuckle-line elevation) and the legs' reference are candidate-declared options.  An undeclared option is sent EMPTY on every
    run (a value left in the shell cannot reach a build), and a declared one that the import does not report having applied stops the chain: no silent no-op."""
    repo, can, blend = _world(tmp_path)
    _write_armref_fixtures(repo)
    cfgp = repo / "avatar-projects" / "p" / "ship" / "chain.json"
    cfgp.write_text(json.dumps({**json.loads(cfgp.read_text(encoding="utf-8")), "arm_reference": ARM_CAL}), encoding="utf-8")
    calls = []
    ch = SC.Chain(repo, "p", "t4", "t0", blend, canonical=can, unity_runner=_fake_unity_with_armref(calls), blender_runner=_blender_ok, log=lambda *_: None)
    ch.run(["export", "project"])
    ch.adopt = lambda: None
    ch.build()
    env = dict(next(e for m, e in calls if m == "TPoseSkeleton.Run"))
    assert env["AF_HAND_KNUCKLE_ELEV_L"] == "" and env["AF_HAND_KNUCKLE_ELEV_R"] == "" and env["AF_LEGS_REFERENCE"] == "" and env["AF_HANDS_REFERENCE"] == ""
    # 2026-11-21: the flat-hand reference is the same kind of option (sent empty unless declared; a declared one the import does not report stops the chain)
    for extra, words in (({"hand_knuckle_elev_left_deg": 18.3}, "Left hand reference"), ({"legs_reference": "vertical_feet_forward"}, "legs reference"), ({"hands_reference": "flat_along_forearm"}, "hands reference")):
        cfgp.write_text(json.dumps({**json.loads(cfgp.read_text(encoding="utf-8")), "arm_reference": {**ARM_CAL, **extra}}), encoding="utf-8")
        calls.clear()
        ch2 = SC.Chain(repo, "p", "t4", "t0", blend, canonical=can, unity_runner=_fake_unity_with_armref(calls), blender_runner=_blender_ok, log=lambda *_: None)
        with pytest.raises(SC.ChainError, match=words):                 # the fixture import reports neither option applied
            ch2.adopt = lambda: None
            ch2.build()
        sent = dict(next(e for m, e in calls if m == "TPoseSkeleton.Run"))
        assert (sent["AF_HAND_KNUCKLE_ELEV_L"], sent["AF_LEGS_REFERENCE"], sent["AF_HANDS_REFERENCE"]) == (
            ("18.3", "", "") if "hand_knuckle_elev_left_deg" in extra else ("", "vertical_feet_forward", "") if "legs_reference" in extra else ("", "", "flat_along_forearm"))


def test_a_declared_normals_source_must_be_the_recorded_bytes_and_must_be_reported_used(tmp_path):
    """2026-11-21: a candidate re-rested from an earlier version may carry that version's body normals at export (lord-z v014's stored normals decoded differently on the
    collapsed eyelid faces).  Undeclared: the exporter is given no source.  Declared: the file must be the recorded bytes, the exporter is given it, and an export whose
    report does not say the source was used stops the chain (a declared option that silently did nothing is not a pass)."""
    repo, can, blend = _world(tmp_path)
    seen = []

    def blender(blend_, script, args, label, used=False):
        spec = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        seen.append(spec.get("normals_from"))
        Path(spec["out_fbx"]).write_bytes(b"fbx from " + Path(blend_).read_bytes())
        rep = {"sha256": hashlib.sha256(Path(spec["out_fbx"]).read_bytes()).hexdigest()}
        if used and spec.get("normals_from"):
            rep["normals_from"] = {"source_sha256": spec["normals_from"]["sha256"], "source_body": spec["normals_from"]["body"], "source_armature": spec["normals_from"]["armature"], "corners": 3}
        Path(spec["report"]).write_text(json.dumps(rep), encoding="utf-8")
        return {"ok": True, "returncode": 0, "tail": ""}

    SC.Chain(repo, "p", "n1", "t0", blend, canonical=can, unity_runner=lambda *a: {"ok": True}, blender_runner=blender, log=lambda *_: None).run(["export"])
    assert seen == [None]
    src = tmp_path / "older.blend"
    src.write_bytes(b"older version")
    rec = repo / "avatar-projects" / "p" / "ship" / "export-normals-n2.json"
    decl = {"blend": str(src), "sha256": hashlib.sha256(b"older version").hexdigest(), "body": "B", "armature": "A", "why": "re-rested from it"}
    rec.write_text(json.dumps(decl), encoding="utf-8")
    with pytest.raises(SC.ChainError, match="does not say it was used"):
        SC.Chain(repo, "p", "n2", "t0", blend, canonical=can, unity_runner=lambda *a: {"ok": True}, blender_runner=blender, log=lambda *_: None).run(["export"])
    assert seen[-1] == {k: decl[k] for k in ("blend", "sha256", "body", "armature")}
    (repo / "avatar-projects" / "p" / "ship" / "export-normals-n3.json").write_text(json.dumps(decl), encoding="utf-8")
    ch = SC.Chain(repo, "p", "n3", "t0", blend, canonical=can, unity_runner=lambda *a: {"ok": True}, blender_runner=lambda *a: blender(*a, used=True), log=lambda *_: None)
    ch.run(["export"])
    assert json.loads((ch.cdir / "export-receipt.json").read_text(encoding="utf-8"))["normals_from"]["source_sha256"] == decl["sha256"]
    src.write_bytes(b"changed afterwards")
    (repo / "avatar-projects" / "p" / "ship" / "export-normals-n4.json").write_text(json.dumps(decl), encoding="utf-8")
    with pytest.raises(SC.ChainError, match="not the recorded bytes"):
        SC.Chain(repo, "p", "n4", "t0", blend, canonical=can, unity_runner=lambda *a: {"ok": True}, blender_runner=blender, log=lambda *_: None).run(["export"])


def _reuse_world(tmp_path, use_normals=True, tracked_only=False, tag="n1"):
    """one fresh export of a toy candidate (optionally with a declared normals source), ready for a second export() call (review R1 at 898658d3)"""
    repo, can, blend = _world(tmp_path)
    src = tmp_path / "older.blend"
    src.write_bytes(b"old normals source")
    decl_path = repo / "avatar-projects" / "p" / "ship" / ("export-normals-%s.json" % tag)
    dec = {"blend": str(src), "sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "body": "B", "armature": "A", "why": "toy re-rest"}
    if use_normals:
        decl_path.write_text(json.dumps(dec), encoding="utf-8")
    calls = []

    def exporter(blend_, script, args, label):
        spec = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        nf = spec.get("normals_from")
        calls.append(nf)
        data = b"toy fbx " + json.dumps(nf, sort_keys=True).encode()
        Path(spec["out_fbx"]).write_bytes(data)
        rep = {"sha256": hashlib.sha256(data).hexdigest(), "source_blend": {"sha256": hashlib.sha256(Path(blend).read_bytes()).hexdigest()}}
        if nf:
            rep["normals_from"] = {"source_sha256": nf["sha256"], "source_body": nf["body"], "source_armature": nf["armature"], "corners": 3}
        Path(spec["report"]).write_text(json.dumps(rep), encoding="utf-8")
        return {"ok": True, "returncode": 0, "tail": ""}

    ch = SC.Chain(repo, "p", tag, "t0", blend, canonical=can, unity_runner=lambda *a: {"ok": True}, blender_runner=exporter, log=lambda *_: None)
    ch.export()
    if tracked_only:
        (ch.cdir / "export-receipt.json").rename(ch.cdir / "export-receipt.saved.json")
    return ch, src, dec, decl_path, calls


@pytest.mark.parametrize("case, use_normals, tracked_only, refused_with", [
    ("unchanged_normals", True, False, None),
    ("unchanged_plain", False, False, None),
    ("unchanged_normals_tracked_record_only", True, True, None),
    ("unchanged_plain_tracked_record_only", False, True, None),
    ("fbx_changed", True, False, "no receipt binds it"),
    ("add_normals_to_a_plain_export", False, False, "exported with no normals source"),
    ("source_bytes_changed", True, False, "not the recorded bytes"),
    ("new_source_declared", True, False, "now declares normals from"),
    ("source_body_changed", True, False, "OtherBody"),
    ("source_armature_changed", True, False, "OtherArmature"),
    ("normals_requirement_removed", True, False, "now declares no normals source"),
    ("tracked_record_add_normals", False, True, "exported with no normals source"),
    ("tracked_record_normals_removed", True, True, "now declares no normals source"),
    ("tracked_record_source_body_changed", True, True, "OtherBody"),
])
def test_an_existing_export_is_reused_only_for_the_same_normals_dependency(tmp_path, case, use_normals, tracked_only, refused_with):
    """Review R1 at 898658d3: export() returned for an existing FBX before it looked at the candidate's normals source, and both receipts bound the blend and the FBX only.
    Adding a normals source to an old export, changing its bytes, its declared hash or its source objects, or removing it, left the old FBX accepted (six reproduced
    cases).  Now the declaration is validated first and each receipt must carry the same dependency; the unchanged controls are still reused; nothing is ever overwritten
    and the exporter is not run again."""
    ch, src, dec, decl_path, calls = _reuse_world(tmp_path, use_normals, tracked_only)
    if "add_normals" in case:
        decl_path.write_text(json.dumps(dec), encoding="utf-8")
    elif case == "source_bytes_changed":
        src.write_bytes(b"changed normals source")
    elif case == "new_source_declared":
        src.write_bytes(b"new normals source")
        decl_path.write_text(json.dumps({**dec, "sha256": hashlib.sha256(src.read_bytes()).hexdigest()}), encoding="utf-8")
    elif "source_body_changed" in case:
        decl_path.write_text(json.dumps({**dec, "body": "OtherBody"}), encoding="utf-8")
    elif case == "source_armature_changed":
        decl_path.write_text(json.dumps({**dec, "armature": "OtherArmature"}), encoding="utf-8")
    elif "removed" in case:
        decl_path.rename(decl_path.with_suffix(".saved-json"))
    elif case == "fbx_changed":
        ch.fbx.write_bytes(b"changed fbx")
    before = ch.fbx.read_bytes()
    if refused_with is None:
        ch.export()
    else:
        with pytest.raises(SC.ChainError, match=refused_with):
            ch.export()
    assert ch.fbx.read_bytes() == before and len(calls) == 1          # never overwritten, never re-exported


def test_a_tracked_record_that_does_not_say_which_normals_cannot_vouch_for_a_declared_source(tmp_path):
    """Records written before the dependency was recorded carry no `normals_from` key.  Such a record still binds an ordinary export (no declaration), and it never
    vouches for an export that declares a source, even the same one: what it was exported with is not on record."""
    ch, src, dec, decl_path, calls = _reuse_world(tmp_path, use_normals=True, tracked_only=True)
    rec = ch.export_record_path()
    d = json.loads(rec.read_text(encoding="utf-8"))
    assert d["normals_from"] == {"sha256": dec["sha256"], "body": "B", "armature": "A"}       # a fresh export records it
    d.pop("normals_from")
    rec.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(SC.ChainError, match="cannot vouch"):
        ch.export()
    ch2, _, _, _, calls2 = _reuse_world(tmp_path / "plain", use_normals=False, tracked_only=True, tag="n2")
    rec2 = ch2.export_record_path()
    d2 = json.loads(rec2.read_text(encoding="utf-8"))
    assert d2["normals_from"] is None
    d2.pop("normals_from")
    rec2.write_text(json.dumps(d2), encoding="utf-8")
    ch2.export()                                                      # an older ordinary export is still usable
    assert len(calls) == 1 and len(calls2) == 1



CONCEAL = {"toggle": "trousers", "shape": "Under_trousers_on", "reach_m": 0.15, "hem_inner_m": 0.03, "hem_outer_m": 0.08, "max_depth_m": 0.04, "thickness_fraction": 0.45}


def _conceal_world(tmp_path, declared=True, tracked_only=False, tag="c1"):
    """one fresh export of a toy candidate, optionally declaring a concealed-skin shape, ready for a second export() call"""
    repo, can, blend = _world(tmp_path)
    decl_path = repo / "avatar-projects" / "p" / "ship" / ("export-conceal-%s.json" % tag)
    if declared:
        decl_path.write_text(json.dumps({"conceal_under": [CONCEAL], "why": "toy"}), encoding="utf-8")
    calls = []

    def exporter(blend_, script, args, label):
        spec = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        cu = spec.get("conceal_under")
        calls.append(cu)
        data = b"toy fbx " + json.dumps(cu, sort_keys=True).encode()
        Path(spec["out_fbx"]).write_bytes(data)
        rep = {"sha256": hashlib.sha256(data).hexdigest(), "source_blend": {"sha256": hashlib.sha256(Path(blend).read_bytes()).hexdigest()}}
        if cu:
            rep["conceal_under"] = [dict(c, body_vertices_moved=10) for c in cu]
        Path(spec["report"]).write_text(json.dumps(rep), encoding="utf-8")
        return {"ok": True, "returncode": 0, "tail": ""}

    ch = SC.Chain(repo, "p", tag, "t0", blend, canonical=can, unity_runner=lambda *a: {"ok": True}, blender_runner=exporter, log=lambda *_: None)
    ch.export()
    if tracked_only:
        (ch.cdir / "export-receipt.json").rename(ch.cdir / "export-receipt.saved.json")
    return ch, decl_path, calls


@pytest.mark.parametrize("case, declared, tracked_only, refused_with", [
    ("unchanged_concealed", True, False, None),
    ("unchanged_plain", False, False, None),
    ("unchanged_concealed_tracked_record_only", True, True, None),
    ("add_to_a_plain_export", False, False, "exported with no concealed-skin shape"),
    ("setting_changed", True, False, "now declares"),
    ("removed", True, False, "now declares none"),
    ("add_to_a_plain_export_tracked_record_only", False, True, "exported with no concealed-skin shape"),
    ("setting_changed_tracked_record_only", True, True, "now declares"),
])
def test_an_existing_export_is_reused_only_for_the_same_concealed_skin_settings(tmp_path, case, declared, tracked_only, refused_with):
    """The concealed-skin shape key is made at export, so its settings are part of what the FBX is: the same reuse rule as the normals source (review R1 at 898658d3).
    An old export is never accepted for a declaration it was not made with, and never overwritten."""
    ch, decl_path, calls = _conceal_world(tmp_path, declared, tracked_only)
    if "add_to" in case:
        decl_path.write_text(json.dumps({"conceal_under": [CONCEAL], "why": "toy"}), encoding="utf-8")
    elif "setting_changed" in case:
        decl_path.write_text(json.dumps({"conceal_under": [dict(CONCEAL, max_depth_m=0.08)], "why": "toy"}), encoding="utf-8")
    elif case == "removed":
        decl_path.rename(decl_path.with_suffix(".saved-json"))
    before = ch.fbx.read_bytes()
    if refused_with is None:
        ch.export()
    else:
        with pytest.raises(SC.ChainError, match=refused_with):
            ch.export()
    assert ch.fbx.read_bytes() == before and len(calls) == 1


def test_a_concealment_declaration_must_be_complete_and_the_export_report_must_confirm_it(tmp_path):
    repo, can, blend = _world(tmp_path)
    decl = repo / "avatar-projects" / "p" / "ship" / "export-conceal-c2.json"
    decl.write_text(json.dumps({"conceal_under": [{k: v for k, v in CONCEAL.items() if k != "max_depth_m"}], "why": "toy"}), encoding="utf-8")
    ch = SC.Chain(repo, "p", "c2", "t0", blend, canonical=can, unity_runner=lambda *a: {"ok": True}, blender_runner=lambda *a: {"ok": True, "tail": ""}, log=lambda *_: None)
    with pytest.raises(SC.ChainError, match="lacks max_depth_m"):
        ch.export()
    decl.write_text(json.dumps({"conceal_under": [CONCEAL], "why": "toy"}), encoding="utf-8")

    def silent_exporter(blend_, script, args, label):                 # writes an FBX and a report that does NOT say the shape was made
        spec = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        Path(spec["out_fbx"]).write_bytes(b"toy")
        Path(spec["report"]).write_text(json.dumps({"sha256": hashlib.sha256(b"toy").hexdigest(), "source_blend": {"sha256": hashlib.sha256(Path(blend).read_bytes()).hexdigest()}}), encoding="utf-8")
        return {"ok": True, "returncode": 0, "tail": ""}
    ch2 = SC.Chain(repo, "p", "c2", "t0", blend, canonical=can, unity_runner=lambda *a: {"ok": True}, blender_runner=silent_exporter, log=lambda *_: None)
    with pytest.raises(SC.ChainError, match="does not say they were made"):
        ch2.export()


def test_a_concealment_declaration_may_name_hem_zones_and_several_pieces_but_not_one_piece_twice(tmp_path):
    """2026-11-22 (z4x): the sash over the trousers' waist is its own entry (its own toggle), and the trousers' ankle hems take their own taper."""
    repo = tmp_path; d = repo / "avatar-projects" / "p" / "ship"; d.mkdir(parents=True)
    ch = SC.Chain.__new__(SC.Chain); ch.repo, ch.avatar, ch.tag, ch.log = repo, "p", "t", lambda *_a: None
    base = dict(CONCEAL)
    zones = [{"below_height_m": 0.4, "hem_inner_m": 0.005, "hem_outer_m": 0.02}]
    second = dict(base, toggle="sash", shape="Under_sash_on")
    (d / "export-conceal-t.json").write_text(json.dumps({"conceal_under": [dict(base, hem_zones=zones), second], "why": "toy"}), encoding="utf-8")
    got = ch.conceal_source()
    assert [g["toggle"] for g in got] == [base["toggle"], "sash"] and got[0]["hem_zones"] == zones and "hem_zones" not in got[1]
    ident = SC.Chain._conceal_identity(got)
    assert ident[0]["hem_zones"] == zones and ident != SC.Chain._conceal_identity([base, second])          # the zones are part of what the bytes are
    for bad in ([{"below_height_m": 0.4, "hem_inner_m": 0.03, "hem_outer_m": 0.02}], [{"below_height_m": 0.4}], []):
        (d / "export-conceal-t.json").write_text(json.dumps({"conceal_under": [dict(base, hem_zones=bad)], "why": "toy"}), encoding="utf-8")
        with pytest.raises(SC.ChainError):
            ch.conceal_source()
    (d / "export-conceal-t.json").write_text(json.dumps({"conceal_under": [base, dict(base)], "why": "toy"}), encoding="utf-8")
    with pytest.raises(SC.ChainError):
        ch.conceal_source()


def test_a_closed_shell_piece_is_declared_explicitly_and_is_part_of_the_export_identity(tmp_path):
    """2026-11-22 (z4x): the sash is a closed band; the export refused it under the open-cloth rule (343 rays 'from outside')."""
    repo = tmp_path; d = repo / "avatar-projects" / "p" / "ship"; d.mkdir(parents=True)
    ch = SC.Chain.__new__(SC.Chain); ch.repo, ch.avatar, ch.tag, ch.log = repo, "p", "t", lambda *_a: None
    sash = dict(CONCEAL, toggle="sash", shape="Under_sash_on", closed_shell=True)
    (d / "export-conceal-t.json").write_text(json.dumps({"conceal_under": [dict(CONCEAL), sash], "why": "toy"}), encoding="utf-8")
    got = ch.conceal_source()
    assert got[1]["closed_shell"] is True and "closed_shell" not in got[0]
    assert SC.Chain._conceal_identity(got) != SC.Chain._conceal_identity([dict(CONCEAL), dict(sash, closed_shell=None)])
    for bad in (dict(sash, closed_shell=False), dict(sash, fill_passes=3)):
        (d / "export-conceal-t.json").write_text(json.dumps({"conceal_under": [dict(CONCEAL), bad], "why": "toy"}), encoding="utf-8")
        with pytest.raises(SC.ChainError):
            ch.conceal_source()


def test_a_neutral_driver_key_keeps_its_threshold_and_is_declared_only_where_measured():
    """2026-11-22 (z4z): the trousers' hip-90 corrective put skin through the cloth in a turned-out raise; it is declared neutral, its 90 degree threshold kept so
    the hip-110 corrective still begins where it did.  The builder must default to applying a key and switch only its OWN shape off."""
    repo = Path(SC.__file__).resolve().parents[2]
    src = (repo / "unity" / "review" / "AFCapture" / "AFFx.cs").read_text(encoding="utf-8")
    assert "public class FxKey { public int angle; public string shape; public string[] also; public bool neutral; }" in src        # a bool: absent in a spec = false = applied
    assert "(kk.shape == onKey && !gated(kk.shape) && !kk.neutral) ? 100f : 0f" in src                                                  # only the key's own shape
    also = [ln for ln in src.splitlines() if "foreach (var al in kk.also)" in ln]
    assert also and all("neutral" not in ln for ln in also)                                                                             # its `also` rows are not switched off
    ship = repo / "avatar-projects" / "lord-z" / "ship"
    z, y = (json.loads((ship / ("fx-spec-%s.json" % t)).read_text(encoding="utf-8")) for t in ("z4z", "z4y"))
    for jz, jy in zip(z["joints"], y["joints"]):
        assert [(k["angle"], k["shape"], k.get("also")) for k in jz["keys"]] == [(k["angle"], k["shape"], k.get("also")) for k in jy["keys"]]   # thresholds, shapes, also rows equal
        for k in jz["keys"]:
            assert bool(k.get("neutral")) == (k["shape"] in ("Corr_Hip90_L", "Corr_Hip90_R"))
    assert not any(k.get("neutral") for j in y["joints"] for k in j["keys"])                                                            # control: z4y declares none
    assert z["pairs"] == y["pairs"]                                                                                                     # the banner rows are untouched


# ---- seam twins closed at export (2026-11-26): part of what the exported bytes are, like the normals source and the concealment ----
SEAM = {"toggle": "trousers", "uv_jump": 2.0}


def _seam_world(tmp_path, declared, tag="s1"):
    repo, can, blend = _world(tmp_path)
    decl = repo / "avatar-projects" / "p" / "ship" / ("export-seams-%s.json" % tag)
    if declared:
        decl.write_text(json.dumps({"seam_twins": [SEAM], "why": "toy"}), encoding="utf-8")
    calls = []

    def exporter(blend_, script, args, label, confirm=True):
        spec = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        st = spec.get("seam_twins")
        calls.append(st)
        data = b"toy fbx " + json.dumps(st, sort_keys=True).encode()
        Path(spec["out_fbx"]).write_bytes(data)
        rep = {"sha256": hashlib.sha256(data).hexdigest(), "source_blend": {"sha256": hashlib.sha256(Path(blend).read_bytes()).hexdigest()}}
        if st and exporter.confirm:
            rep["seam_twins"] = [dict(x, twin_pairs=75) for x in st]
        Path(spec["report"]).write_text(json.dumps(rep), encoding="utf-8")
        return {"ok": True, "returncode": 0, "tail": ""}

    exporter.confirm = True
    ch = SC.Chain(repo, "p", tag, "t0", blend, canonical=can, unity_runner=lambda *a: {"ok": True}, blender_runner=exporter, log=lambda *_: None)
    return ch, decl, calls, exporter


@pytest.mark.parametrize("case, declared, refused_with", [
    ("unchanged_repaired", True, None),
    ("unchanged_plain", False, None),
    ("add_to_a_plain_export", False, "exported with no seam repair"),
    ("setting_changed", True, "now declares"),
    ("removed", True, "now declares none"),
])
def test_an_existing_export_is_reused_only_for_the_same_seam_repair(tmp_path, case, declared, refused_with):
    ch, decl, calls, _ = _seam_world(tmp_path, declared)
    ch.export()
    assert calls == [[SEAM] if declared else None]
    rec = json.loads(ch.export_record_path().read_text(encoding="utf-8"))
    assert rec["seam_twins"] == ([SEAM] if declared else None)           # the tracked record always says which, so "none" differs from "not recorded"
    if case == "add_to_a_plain_export":
        decl.write_text(json.dumps({"seam_twins": [SEAM], "why": "toy"}), encoding="utf-8")
    elif case == "setting_changed":
        decl.write_text(json.dumps({"seam_twins": [dict(SEAM, uv_jump=3.0)], "why": "toy"}), encoding="utf-8")
    elif case == "removed":
        decl.unlink()
    before = ch.fbx.read_bytes()
    if refused_with is None:
        ch.export()
    else:
        with pytest.raises(SC.ChainError, match=refused_with):
            ch.export()
    assert ch.fbx.read_bytes() == before and len(calls) == 1


def test_a_seam_declaration_must_be_well_formed_and_the_export_report_must_confirm_it(tmp_path):
    ch, decl, calls, exporter = _seam_world(tmp_path, True, tag="s2")
    for bad in ({"seam_twins": [SEAM]}, {"seam_twins": [], "why": "x"}, {"seam_twins": [{"uv_jump": 2.0}], "why": "x"}, {"seam_twins": [dict(SEAM, extra=1)], "why": "x"},
                {"seam_twins": [dict(SEAM, uv_jump=1.0)], "why": "x"}, {"seam_twins": [SEAM, dict(SEAM)], "why": "x"}):
        decl.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(SC.ChainError):
            ch.seam_source()
    decl.write_text(json.dumps({"seam_twins": [SEAM], "why": "toy"}), encoding="utf-8")
    exporter.confirm = False                                              # an exporter that ignored the declaration
    with pytest.raises(SC.ChainError, match="does not say it was made"):
        ch.export()
    assert not (ch.cdir / "export-receipt.json").exists()


def test_a_hide_slot_declaration_is_read_per_candidate_and_must_be_well_formed(tmp_path):
    repo, can, blend = _world(tmp_path)
    ch = SC.Chain(repo, "p", "h1", "t0", blend, canonical=can, unity_runner=lambda *a: {"ok": True}, blender_runner=lambda *a: {"ok": True}, log=lambda *_: None)
    assert ch.hide_slots() == []                                          # absent: the toggle tool is called exactly as before
    f = repo / "avatar-projects" / "p" / "ship" / "toggle-hide-h1.json"
    f.write_text(json.dumps({"hide_slot": ["trousers"], "why": "toy"}), encoding="utf-8")
    assert ch.hide_slots() == ["trousers"]
    for bad in ({"hide_slot": ["trousers"]}, {"hide_slot": [], "why": "x"}, {"hide_slot": ["a,b"], "why": "x"}, {"hide_slot": ["a", "a"], "why": "x"}, {"hide_slot": "trousers", "why": "x"}):
        f.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(SC.ChainError):
            ch.hide_slots()


def test_a_shader_declaration_names_a_repository_source_by_hash_or_is_refused(tmp_path):
    repo, can, blend = _world(tmp_path)
    ch = SC.Chain(repo, "p", "sh1", "t0", blend, canonical=can, unity_runner=lambda *a: {"ok": True}, blender_runner=lambda *a: {"ok": True}, log=lambda *_: None)
    assert ch.shader_sources() == {}
    src = repo / "unity" / "x.shader.txt"; src.parent.mkdir(parents=True, exist_ok=True); src.write_bytes(b"Shader \"A\" {}")
    f = repo / "avatar-projects" / "p" / "ship" / "shaders-sh1.json"
    good = {"shaders": {"A.shader": {"source": "unity/x.shader.txt", "sha256": hashlib.sha256(src.read_bytes()).hexdigest()}}, "why": "toy"}
    f.write_text(json.dumps(good), encoding="utf-8")
    assert ch.shader_sources() == {"A.shader": b"Shader \"A\" {}"}
    for bad in ({"shaders": good["shaders"]}, {"shaders": {}, "why": "x"}, {"shaders": {"A.txt": good["shaders"]["A.shader"]}, "why": "x"},
                {"shaders": {"A.shader": {"source": "unity/x.shader.txt", "sha256": "0" * 64}}, "why": "x"}, {"shaders": {"A.shader": {"source": "unity/missing.txt", "sha256": "0" * 64}}, "why": "x"}):
        f.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(SC.ChainError):
            ch.shader_sources()


BACKCULL = {"attribute": "AFBackCull", "bones_containing": ["Hand", "Thumb"], "min_weight": 0.5}


@pytest.mark.parametrize("case, declared, refused_with", [("unchanged", True, None), ("unchanged_plain", False, None), ("added", False, "exported with no back-face mask"), ("changed", True, "now declares"), ("removed", True, "now declares none")])
def test_an_existing_export_is_reused_only_for_the_same_back_face_mask(tmp_path, case, declared, refused_with):
    repo, can, blend = _world(tmp_path)
    decl = repo / "avatar-projects" / "p" / "ship" / "export-backcull-b1.json"
    if declared:
        decl.write_text(json.dumps({"back_cull_mask": BACKCULL, "why": "toy"}), encoding="utf-8")
    calls = []

    def exporter(blend_, script, args, label):
        spec = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        bc = spec.get("back_cull_mask"); calls.append(bc)
        data = b"toy fbx " + json.dumps(bc, sort_keys=True).encode()
        Path(spec["out_fbx"]).write_bytes(data)
        rep = {"sha256": hashlib.sha256(data).hexdigest(), "source_blend": {"sha256": hashlib.sha256(Path(blend).read_bytes()).hexdigest()}}
        if bc:
            rep["back_cull_mask"] = dict(bc, faces_marked=10)
        Path(spec["report"]).write_text(json.dumps(rep), encoding="utf-8")
        return {"ok": True, "returncode": 0, "tail": ""}

    ch = SC.Chain(repo, "p", "b1", "t0", blend, canonical=can, unity_runner=lambda *a: {"ok": True}, blender_runner=exporter, log=lambda *_: None)
    ch.export()
    assert json.loads(ch.export_record_path().read_text(encoding="utf-8"))["back_cull_mask"] == (BACKCULL if declared else None)
    if case == "added":
        decl.write_text(json.dumps({"back_cull_mask": BACKCULL, "why": "toy"}), encoding="utf-8")
    elif case == "changed":
        decl.write_text(json.dumps({"back_cull_mask": dict(BACKCULL, min_weight=0.8), "why": "toy"}), encoding="utf-8")
    elif case == "removed":
        decl.unlink()
    before = ch.fbx.read_bytes()
    if refused_with is None:
        ch.export()
    else:
        with pytest.raises(SC.ChainError, match=refused_with):
            ch.export()
    assert ch.fbx.read_bytes() == before and len(calls) == 1


NORMALFIX = {"bones_containing": ["Hand"], "min_weight": 0.5, "min_dot": 0.0}


@pytest.mark.parametrize("case, declared, refused_with", [("unchanged", True, None), ("unchanged_plain", False, None), ("added", False, "exported with no normal repair"), ("changed", True, "now declares"), ("removed", True, "now declares none")])
def test_an_existing_export_is_reused_only_for_the_same_normal_repair(tmp_path, case, declared, refused_with):
    repo, can, blend = _world(tmp_path)
    decl = repo / "avatar-projects" / "p" / "ship" / "export-normalfix-n1.json"
    if declared:
        decl.write_text(json.dumps({"normal_repair": NORMALFIX, "why": "toy"}), encoding="utf-8")
    calls = []

    def exporter(blend_, script, args, label):
        spec = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        nr = spec.get("normal_repair"); calls.append(nr)
        data = b"toy fbx " + json.dumps(nr, sort_keys=True).encode()
        Path(spec["out_fbx"]).write_bytes(data)
        rep = {"sha256": hashlib.sha256(data).hexdigest(), "source_blend": {"sha256": hashlib.sha256(Path(blend).read_bytes()).hexdigest()}}
        if nr:
            rep["normal_repair"] = dict(nr, corners_repaired=30)
        Path(spec["report"]).write_text(json.dumps(rep), encoding="utf-8")
        return {"ok": True, "returncode": 0, "tail": ""}

    ch = SC.Chain(repo, "p", "n1", "t0", blend, canonical=can, unity_runner=lambda *a: {"ok": True}, blender_runner=exporter, log=lambda *_: None)
    ch.export()
    assert json.loads(ch.export_record_path().read_text(encoding="utf-8"))["normal_repair"] == (NORMALFIX if declared else None)
    if case == "added":
        decl.write_text(json.dumps({"normal_repair": NORMALFIX, "why": "toy"}), encoding="utf-8")
    elif case == "changed":
        decl.write_text(json.dumps({"normal_repair": dict(NORMALFIX, min_dot=0.2), "why": "toy"}), encoding="utf-8")
    elif case == "removed":
        decl.unlink()
    before = ch.fbx.read_bytes()
    if refused_with is None:
        ch.export()
    else:
        with pytest.raises(SC.ChainError, match=refused_with):
            ch.export()
    assert ch.fbx.read_bytes() == before and len(calls) == 1


RIGID = [{"toggle": "ear_hoops"}]


@pytest.mark.parametrize("case, declared, refused_with", [("unchanged", True, None), ("unchanged_plain", False, None), ("added", False, "exported with no rigid attachment"), ("changed", True, "now declares"), ("removed", True, "now declares none")])
def test_an_existing_export_is_reused_only_for_the_same_rigid_attachment(tmp_path, case, declared, refused_with):
    repo, can, blend = _world(tmp_path)
    decl = repo / "avatar-projects" / "p" / "ship" / "export-rigid-r1.json"
    if declared:
        decl.write_text(json.dumps({"rigid_attach": RIGID, "why": "toy"}), encoding="utf-8")
    calls = []

    def exporter(blend_, script, args, label):
        spec = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        ra = spec.get("rigid_attach"); calls.append(ra)
        data = b"toy fbx " + json.dumps(ra, sort_keys=True).encode()
        Path(spec["out_fbx"]).write_bytes(data)
        rep = {"sha256": hashlib.sha256(data).hexdigest(), "source_blend": {"sha256": hashlib.sha256(Path(blend).read_bytes()).hexdigest()}}
        if ra:
            rep["rigid_attach"] = [dict(i, piece_vertices=1152, parts=[]) for i in ra]
        Path(spec["report"]).write_text(json.dumps(rep), encoding="utf-8")
        return {"ok": True, "returncode": 0, "tail": ""}

    ch = SC.Chain(repo, "p", "r1", "t0", blend, canonical=can, unity_runner=lambda *a: {"ok": True}, blender_runner=exporter, log=lambda *_: None)
    ch.export()
    assert json.loads(ch.export_record_path().read_text(encoding="utf-8"))["rigid_attach"] == (RIGID if declared else None)
    if case == "added":
        decl.write_text(json.dumps({"rigid_attach": RIGID, "why": "toy"}), encoding="utf-8")
    elif case == "changed":
        decl.write_text(json.dumps({"rigid_attach": [{"toggle": "cuffs"}], "why": "toy"}), encoding="utf-8")
    elif case == "removed":
        decl.unlink()
    before = ch.fbx.read_bytes()
    if refused_with is None:
        ch.export()
    else:
        with pytest.raises(SC.ChainError, match=refused_with):
            ch.export()
    assert ch.fbx.read_bytes() == before and len(calls) == 1
    for bad in ({"rigid_attach": RIGID}, {"rigid_attach": [], "why": "x"}, {"rigid_attach": [{"toggle": "a", "x": 1}], "why": "x"}, {"rigid_attach": RIGID + RIGID, "why": "x"}):
        decl.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(SC.ChainError):
            ch.rigid_attach_source()


def test_a_hang_from_is_part_of_the_rigid_attachment_identity_and_must_be_well_formed(tmp_path):
    repo, can, blend = _world(tmp_path)
    ch = SC.Chain(repo, "p", "r2", "t0", blend, canonical=can, unity_runner=lambda *a: {"ok": True}, blender_runner=lambda *a: {"ok": True}, log=lambda *_: None)
    decl = repo / "avatar-projects" / "p" / "ship" / "export-rigid-r2.json"
    hang = {"toggle": "ear_hoops", "hang_from": {"bones_containing": ["Ear"], "through_mm": 3}}
    decl.write_text(json.dumps({"rigid_attach": [hang], "why": "toy"}), encoding="utf-8")
    got = ch.rigid_attach_source()
    assert got == [{"toggle": "ear_hoops", "hang_from": {"bones_containing": ["Ear"], "min_weight": 0.5, "through_mm": 3.0}}]
    assert SC.Chain._rigid_identity(got) != SC.Chain._rigid_identity(RIGID)                 # the same piece hung from the ear is another export than the piece left where it was
    assert SC.Chain._rigid_identity([dict(hang, hang_from=dict(hang["hang_from"], through_mm=5))]) != SC.Chain._rigid_identity(got)
    for bad in ({"toggle": "a", "hang_from": {}}, {"toggle": "a", "hang_from": {"bones_containing": []}}, {"toggle": "a", "hang_from": {"bones_containing": ["Ear"], "min_weight": 0}},
                {"toggle": "a", "hang_from": {"bones_containing": ["Ear"], "through_mm": 50}}, {"toggle": "a", "hang_from": {"bones_containing": ["Ear"], "rotate": 1}}):
        decl.write_text(json.dumps({"rigid_attach": [bad], "why": "x"}), encoding="utf-8")
        with pytest.raises(SC.ChainError):
            ch.rigid_attach_source()


def test_a_declared_move_is_part_of_the_rigid_attachment_identity_is_small_and_excludes_hang_from(tmp_path):
    repo, can, blend = _world(tmp_path)
    ch = SC.Chain(repo, "p", "r3", "t0", blend, canonical=can, unity_runner=lambda *a: {"ok": True}, blender_runner=lambda *a: {"ok": True}, log=lambda *_: None)
    decl = repo / "avatar-projects" / "p" / "ship" / "export-rigid-r3.json"
    mv = {"toggle": "ear_hoops", "move_mm": {"out": 14, "up": 26, "back": 16}}
    decl.write_text(json.dumps({"rigid_attach": [mv], "why": "toy"}), encoding="utf-8")
    got = ch.rigid_attach_source()
    assert got == [{"toggle": "ear_hoops", "move_mm": {"out": 14.0, "up": 26.0, "back": 16.0}}]
    assert SC.Chain._rigid_identity(got) != SC.Chain._rigid_identity(RIGID)
    assert SC.Chain._rigid_identity([dict(mv, move_mm={"out": 14, "up": 27, "back": 16})]) != SC.Chain._rigid_identity(got)
    for bad in ({"toggle": "a", "move_mm": {}}, {"toggle": "a", "move_mm": {"up": 73}}, {"toggle": "a", "move_mm": {"sideways": 1}}, {"toggle": "a", "move_mm": {"up": True}},
                {"toggle": "a", "move_mm": {"up": 5}, "hang_from": {"bones_containing": ["Ear"]}}):
        decl.write_text(json.dumps({"rigid_attach": [bad], "why": "x"}), encoding="utf-8")
        with pytest.raises(SC.ChainError):
            ch.rigid_attach_source()


def test_a_declared_placement_names_both_sides_in_full_and_is_part_of_the_identity(tmp_path):
    repo, can, blend = _world(tmp_path)
    ch = SC.Chain(repo, "p", "r4", "t0", blend, canonical=can, unity_runner=lambda *a: {"ok": True}, blender_runner=lambda *a: {"ok": True}, log=lambda *_: None)
    decl = repo / "avatar-projects" / "p" / "ship" / "export-rigid-r4.json"
    pl = {"toggle": "ear_hoops", "place": {"left": {"centre_m": [-0.18, 1.73, -0.01], "normal": [-0.7, 0, 0.7]}, "right": {"centre_m": [0.18, 1.73, -0.01], "normal": [0.7, 0, 0.7]}}}
    decl.write_text(json.dumps({"rigid_attach": [pl], "why": "toy"}), encoding="utf-8")
    got = ch.rigid_attach_source()
    assert got[0]["place"]["right"]["centre_m"] == [0.18, 1.73, -0.01]
    other = json.loads(json.dumps(pl)); other["place"]["right"]["centre_m"][1] = 1.75
    assert SC.Chain._rigid_identity([other]) != SC.Chain._rigid_identity(got)
    bads = []
    b = json.loads(json.dumps(pl)); del b["place"]["left"]; bads.append(b)
    b = json.loads(json.dumps(pl)); b["place"]["left"]["centre_m"][0] = 0.18; bads.append(b)                 # the left part declared on the right side
    b = json.loads(json.dumps(pl)); b["place"]["right"]["normal"] = [0, 0, 0]; bads.append(b)
    b = json.loads(json.dumps(pl)); b["move_mm"] = {"up": 5}; bads.append(b)
    b = json.loads(json.dumps(pl)); b["place"]["right"]["scale"] = 0.8; bads.append(b)
    for bad in bads:
        decl.write_text(json.dumps({"rigid_attach": [bad], "why": "x"}), encoding="utf-8")
        with pytest.raises(SC.ChainError):
            ch.rigid_attach_source()


def test_double_sided_cloth_is_declared_bound_to_the_shader_bytes_and_checked_against_the_builds_own_report(tmp_path):
    import hashlib
    repo, can, blend = _world(tmp_path)
    ch = SC.Chain(repo, "p", "r5", "t0", blend, canonical=can, unity_runner=lambda *a: {"ok": True}, blender_runner=lambda *a: {"ok": True}, log=lambda *_: None)
    assert ch.double_sided_source() == []
    decl = repo / "avatar-projects" / "p" / "ship" / "material-shaders-r5.json"
    text = b"Shader \"AF/StandardDoubleSided\" {}"; digest = hashlib.sha256(text).hexdigest()
    good = {"double_sided": ["LordZ_ClothPanel", "LordZ_ClothGreen"], "shader": {"name": "AFStandardDoubleSided.shader", "sha256": digest}, "why": "toy"}
    for bad in (dict(good, why=""), dict(good, double_sided=[]), dict(good, double_sided=["LordZ_Body"]), dict(good, double_sided=["LordZ_Gold"]), dict(good, double_sided=["LordZ_ClothGreen", "LordZ_ClothGreen"]),
                dict(good, shader={"name": "Other.shader", "sha256": digest}), dict(good, shader={"name": "AFStandardDoubleSided.shader"}), dict(good, cull="off")):
        decl.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(SC.ChainError):
            ch.double_sided_source()
    decl.write_text(json.dumps(good), encoding="utf-8")
    ds = ch.double_sided_source()
    assert ds == ["LordZ_ClothGreen", "LordZ_ClothPanel"]
    shp = ch.proj / "Assets" / "LordZ" / "Shaders" / "AFStandardDoubleSided.shader"
    shp.parent.mkdir(parents=True); rp = ch.proj / "ship-report.json"
    with pytest.raises(SC.ChainError, match="no such file"):                       # declared, but the project holds no such shader text
        ch.check_double_sided(ds)
    shp.write_bytes(b"other bytes")
    with pytest.raises(SC.ChainError, match="binds the double-sided shader text"):  # a stale or different shader text
        ch.check_double_sided(ds)
    shp.write_bytes(text)
    with pytest.raises(SC.ChainError, match="build reports none"):                  # the build said nothing
        ch.check_double_sided(ds)
    rp.write_text(json.dumps({"double_sided_cloth_materials": "LordZ_ClothGreen"}), encoding="utf-8")
    with pytest.raises(SC.ChainError, match="build reports LordZ_ClothGreen"):      # the build did less than declared
        ch.check_double_sided(ds)
    rp.write_text(json.dumps({"double_sided_cloth_materials": "LordZ_ClothGreen,LordZ_ClothPanel"}), encoding="utf-8")
    ch.check_double_sided(ds)
    with pytest.raises(SC.ChainError, match="declares none"):                       # an undeclared candidate whose build drew cloth from both sides
        ch.check_double_sided([])
    rp.write_text(json.dumps({"double_sided_cloth_materials": ""}), encoding="utf-8")
    ch.check_double_sided([])


def test_a_stale_double_sided_shader_refuses_the_build_before_unity_is_launched(tmp_path):
    import hashlib
    repo, can, blend = _world(tmp_path)
    calls = []
    ch = SC.Chain(repo, "p", "r6", "t0", blend, canonical=can, unity_runner=lambda proj, method, *a, **k: calls.append(method) or {"ok": True}, blender_runner=_blender_ok, log=lambda *_: None)
    ch.run(["export", "project"])
    (repo / "tools" / "phase").mkdir(parents=True, exist_ok=True)
    text = b"declared shader bytes"
    (repo / "avatar-projects" / "p" / "ship" / "material-shaders-r6.json").write_text(json.dumps({"double_sided": ["LordZ_ClothGreen"], "shader": {"name": "AFStandardDoubleSided.shader", "sha256": hashlib.sha256(text).hexdigest()}, "why": "toy"}), encoding="utf-8")
    ch.proj.joinpath("chain-project-receipt.json").unlink()            # this test is about the build: the clone's own receipt check is covered elsewhere
    (ch.proj / "Assets" / "LordZ" / "Shaders" / "AFStandardDoubleSided.shader").write_bytes(b"what the parent had")
    before = len(calls)
    with pytest.raises(SC.ChainError, match="nothing was built"):
        ch.build()
    assert len(calls) == before                                         # Unity was never launched


def test_the_material_expectation_follows_the_declaration_for_the_shader_only(tmp_path):
    import hashlib
    repo, can, blend = _world(tmp_path)
    cfgp = repo / "avatar-projects" / "p" / "ship" / "chain.json"
    expect = {"renderers": {"G": {"0": {"material": "LordZ_ClothGreen", "shader": "Standard", "floats": {"_Glossiness": 0.15}}, "1": {"material": "LordZ_Gold", "shader": "Standard"}}}}
    cfgp.write_text(json.dumps({**json.loads(cfgp.read_text(encoding="utf-8")), "material_expect": expect}), encoding="utf-8")
    ch = SC.Chain(repo, "p", "r7", "t0", blend, canonical=can, unity_runner=lambda *a, **k: {"ok": True}, blender_runner=_blender_ok, log=lambda *_: None)
    assert ch.material_expectation() == expect                                       # no declaration: cloth is expected single-sided, so undeclared double-sided cloth fails parity
    (repo / "avatar-projects" / "p" / "ship" / "material-shaders-r7.json").write_text(json.dumps({"double_sided": ["LordZ_ClothGreen"], "shader": {"name": "AFStandardDoubleSided.shader", "sha256": hashlib.sha256(b"x").hexdigest()}, "why": "toy"}), encoding="utf-8")
    got = ch.material_expectation()["renderers"]["G"]
    assert got["0"] == {"material": "LordZ_ClothGreen", "shader": "AF/StandardDoubleSided", "floats": {"_Glossiness": 0.15}} and got["1"] == expect["renderers"]["G"]["1"]
