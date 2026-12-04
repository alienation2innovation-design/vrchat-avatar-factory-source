"""Run a versioned diagnostic motion suite (avatar-projects/<avatar>/motion/motion-suite-v*.json) on a candidate's own Unity project, through the factory's Unity runner.

    python -m tools.phase.motion_suite --suite avatar-projects/lord-z/motion/motion-suite-v1.json --project lord-z-ship-z4m --prefab Assets/LordZ/Prefabs/LordZ_Ship_z4m_rt.prefab [--trace]
        [--thigh-roll DEG --roll-mode rig_and_bind|reference] [--views front,side,back]

--thigh-roll runs the same suite on an IN-MEMORY Avatar with the thighs rolled (AFGarment.ThighRoll): a diagnostic, written to <suite out>-diag-thigh-roll-<mode><deg>, never a candidate.

Outputs go to builds/_avatar/<project>/<suite out>/<view>/, a new folder per suite version, so earlier captures stay as they are.  Only Editor tooling is copied into the project; the run fails if the avatar's assembly identity changes.
A suite is diagnostic evidence about Editor poses: it never establishes VRChat behaviour.  Read-only for the avatar."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
PROXY_DIR = "Packages/com.vrchat.avatars/Samples/AV3 Demo Assets/Animation/ProxyAnim"
TOOLS = ("AFCapture.cs", "AFAngleSolver.cs", "AFLegs.cs", "AFGarment.cs", "AFLegAxis.cs", "AFLegTrace.cs")


def run(suite_path, project, prefab, *, builds=None, trace=False, thigh_roll=0.0, roll_mode="rig_and_bind", views=None, log=print, runner=None, repo=None, leg_twist=None, proxy_clips=None):
    from factory.avatar import capture_chain as CC
    from tools.phase import ship_finish_chain as SC
    from tools.phase import capture_tools as CT
    runner = runner or SC.default_unity_runner
    repo = Path(repo) if repo else REPO
    suite_path = Path(suite_path); suite_bytes = suite_path.read_bytes(); suite = json.loads(suite_bytes.decode("utf-8"))   # hashed as read (review 2026-11-08: it was hashed at the end)
    if suite.get("schema") != "af-motion-suite/1":
        raise ValueError("not an af-motion-suite/1 document")
    B = Path(builds) if builds else Path(SC.CANONICAL) / "builds"
    proj, work = B / "_unity" / project, B / "_avatar" / project
    before = CC.assembly_identity(proj)
    tools = CT.install(repo, proj, TOOLS)          # the bytes are read once; the identity is the hash of what was written (review 2026-11-07)
    out_name = suite["out"] + ("-diag-thigh-roll-%s%+g" % (roll_mode, thigh_roll) if thigh_roll else "") + ("-diag-leg-twist-u%g-l%g" % tuple(leg_twist) if leg_twist else "") + ("-proxy" if proxy_clips else "")
    out_root = work / out_name
    fbx = proj / "Assets/LordZ/Model/lord-z.fbx"
    results, compiled = {}, {}

    def job(name, method, args, output):
        d = out_root / name; d.mkdir(parents=True, exist_ok=True)
        bad = CT.verify(proj, tools)
        if bad:
            raise SystemExit("capture tools changed before job %s: %s" % (name, bad))
        res = runner(proj, method, work / "chain-logs" / ("%s-%s.log" % (out_name, name)), ["-afCaptureOut", d, *args], {"UNITY_BATCH": "0", "AF_AVATAR_ID": project, "AF_OPERATION": "%s-%s" % (out_name, name)}, candidate=fbx, outputs=[str(d / output)])
        log(name, res.get("ok"), json.dumps(res.get("status"))[:300], str(res.get("tail") or "")[-400:] if not res.get("ok") else "")
        if not res.get("ok"):
            raise SystemExit(1)
        bad = CT.verify(proj, tools)
        if bad:
            raise SystemExit("capture tools changed during job %s: %s" % (name, bad))
        done = json.loads((d / "DONE.json").read_text(encoding="utf-8"))
        bad = CT.loaded_problems(done.get("capture_tools_loaded"), tools) + CT.compiled_problems(done.get("compiled_tools"), tools)
        doc_out = json.loads((d / output).read_text(encoding="utf-8"))
        if "capture_tools_loaded" in doc_out or output == "garment.json":
            bad += CT.loaded_problems(doc_out.get("capture_tools_loaded"), tools)
        if bad:
            raise SystemExit("job %s: %s" % (name, bad))
        results[name] = hashlib.sha256((d / output).read_bytes()).hexdigest()
        compiled[name] = done["compiled_tools"]

    if trace:
        job("rest-twist-trace", "AFLegTrace.Run", ["-afPrefab", prefab], "trace.json")
    solve = suite["solve"]
    common = ["-afPrefab", prefab, "-afFxController", "Assets/LordZ/Fx/FX_Combined.controller", "-afPieceToggle", "Toggle_banner_off", "-afPieceMaterial", "panel", "-afHostToggle", "Toggle_trousers_off",
              "-afZeroLegTwist", "1" if solve["zero_leg_twist"] else "0", "-afSignedKnee", "1" if solve["signed_knee"] else "0", "-afKneeFloor", str(solve["knee_floor_deg"]),
              "-afKneeMeasure", solve.get("knee_measure", "signed_hinge" if solve["signed_knee"] else "unsigned_three_point"),
              "-afFrames", str(suite["frames_per_segment"]), "-afSeqKeys", ",".join(suite["transition_keys"])]
    if thigh_roll:
        common += ["-afThighRoll", str(thigh_roll), "-afRollMode", roll_mode]
    if leg_twist:
        common += ["-afLegTwistDist", "%g,%g" % tuple(leg_twist)]
    poses = list(suite["poses"])
    inputs = {"driver": {f: hashlib.sha256((REPO / f).read_bytes()).hexdigest() for f in ("tools/phase/motion_suite.py", "tools/phase/capture_tools.py")}}
    if proxy_clips:     # the clip bytes the job reads, hashed before it runs and re-checked after
        inputs["proxy_clips"] = {c: hashlib.sha256((proj / PROXY_DIR / ("proxy_%s.anim" % c)).read_bytes()).hexdigest() for c in proxy_clips}
    if proxy_clips:     # VRChat's own locomotion proxy clips, leg muscles at t=0 INCLUDING their twist (the suite's own poses set leg twist to zero)
        common += ["-afProxyDir", PROXY_DIR, "-afProxyClips", ",".join(proxy_clips)]
        poses += ["proxy_" + c for c in proxy_clips]
    for n, view in enumerate(views or suite["views"]):
        args = [*common, "-afSeqView", view, "-afPoses", ",".join(poses) if n == 0 else "stand", "-afNoClose", "0" if n == 0 else "1"]
        if n == 0:
            args += ["-afDump", out_root / view / "dump"]
        job(view, "AFGarment.Run", args, "garment.json")
    if proxy_clips and any(hashlib.sha256((proj / PROXY_DIR / ("proxy_%s.anim" % c)).read_bytes()).hexdigest() != h for c, h in inputs["proxy_clips"].items()):
        raise SystemExit("a proxy clip changed during the run")
    after = CC.assembly_identity(proj)
    if before["classes"] != after["classes"] or before["assembly_sha256"] != after["assembly_sha256"]:
        raise SystemExit("the suite changed the avatar's assembly: %s" % CC.assembly_diff(before, after)[:8])
    doc = {"suite": {"path": str(suite_path).replace("\\", "/"), "sha256": hashlib.sha256(suite_bytes).hexdigest()}, "project": project, "prefab": prefab, "thigh_roll": {"degrees_outward": thigh_roll, "mode": roll_mode, "in_memory_only": True} if thigh_roll else None, "proxy_clips": proxy_clips, "leg_twist_distribution": {"upper": leg_twist[0], "lower": leg_twist[1], "in_memory_only": True} if leg_twist else None, "views": list(views or suite["views"]), "fbx_sha256": hashlib.sha256(fbx.read_bytes()).hexdigest(), "assembly_sha256": after["assembly_sha256"], "outputs": results,
           "capture_tools": tools, "compiled_tools": compiled, "inputs": inputs}   # the installed bytes, verified unchanged around every job and equal to what each job read at its start (review 2026-11-07)
    (out_root / "run.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    log("assembly unchanged; outputs in", out_root)
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True); ap.add_argument("--project", required=True); ap.add_argument("--prefab", required=True); ap.add_argument("--trace", action="store_true")
    ap.add_argument("--thigh-roll", type=float, default=0.0); ap.add_argument("--roll-mode", default="rig_and_bind", choices=("rig_and_bind", "reference")); ap.add_argument("--views"); ap.add_argument("--leg-twist", help="u,l: in-memory upperLegTwist,lowerLegTwist (diagnostic)"); ap.add_argument("--proxy-clips", help="stand_still,walk_forward,...: VRChat proxy clips at t=0")
    a = ap.parse_args(argv)
    run(a.suite, a.project, a.prefab, trace=a.trace, thigh_roll=a.thigh_roll, roll_mode=a.roll_mode, views=a.views.split(",") if a.views else None, leg_twist=[float(x) for x in a.leg_twist.split(",")] if a.leg_twist else None, proxy_clips=a.proxy_clips.split(",") if a.proxy_clips else None, log=lambda *x: print(*x, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
