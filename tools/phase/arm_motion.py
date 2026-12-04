"""Run AFArmMotion (whole-arm poses solved to body-frame targets, the shoulder factor bracketed, Unity BakeMesh + independent LBS dumps, full bone weights, shoulder close-ups) on a candidate's own Unity
project, with the capture tools bound to the exact bytes installed and compiled.  Then re-check every pose from its captured bones (factory.motion.arm_pose_check) and write pose_check.json beside it.

    python -m tools.phase.arm_motion --project lord-z-ship-z4m --prefab Assets/LordZ/Prefabs/LordZ_Ship_z4m_rt.prefab --set shoulder [--out arm-motion-v1]

Read-only for the avatar: the job loads the prefab into a new scene and saves nothing; the run fails if the assembly identity changes, a proxy clip changes, or the code that ran was not compiled from the
installed tool bytes.  Diagnostic evidence about Editor poses with a fixed pelvis, never VRChat behaviour."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.phase.motion_suite import TOOLS as SUITE_TOOLS  # noqa: E402

TOOLS = SUITE_TOOLS + ("AFArmProbe.cs", "AFArmMotion.cs")
SAMPLE_DIR = "Packages/com.vrchat.avatars/Samples/AV3 Demo Assets/Animation"
SAMPLES = ("Controllers/vrc_AvatarV3UtilityTPose.controller", "Controllers/vrc_AvatarV3UtilityIKPose.controller", "ProxyAnim/proxy_tpose.anim", "ProxyAnim/proxy_ikpose.anim")


def run(project, prefab, *, out="arm-motion-v1", arm_set="shoulder", builds=None, runner=None, repo=None, images=True, log=print):
    from factory.avatar import capture_chain as CC
    from tools.phase import capture_tools as CT
    from tools.phase import ship_finish_chain as SC
    runner = runner or SC.default_unity_runner
    B = Path(builds) if builds else Path(SC.CANONICAL) / "builds"
    proj, work = B / "_unity" / project, B / "_avatar" / project
    fbx = proj / "Assets/LordZ/Model/lord-z.fbx"
    clips = {c: hashlib.sha256((proj / SAMPLE_DIR / c).read_bytes()).hexdigest() for c in SAMPLES}
    before = CC.assembly_identity(proj)
    tools = CT.install(repo or REPO, proj, TOOLS)
    d = work / out; d.mkdir(parents=True, exist_ok=True)
    res = runner(proj, "AFArmMotion.Run", work / "chain-logs" / (out + ".log"),
                 ["-afCaptureOut", d, "-afPrefab", prefab, "-afSampleDir", SAMPLE_DIR, "-afArmSet", arm_set, "-afNoImages", "0" if images else "1"],
                 {"UNITY_BATCH": "0", "AF_AVATAR_ID": project, "AF_OPERATION": out}, candidate=fbx, outputs=[str(d / "meta.json")])
    log("AFArmMotion", res.get("ok"), json.dumps(res.get("status"))[:300], "" if res.get("ok") else str(res.get("tail") or "")[-600:])
    if not res.get("ok"):
        raise SystemExit(1)
    done = json.loads((d / "DONE.json").read_text(encoding="utf-8"))
    doc = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    bad = CT.verify(proj, tools) + CT.loaded_problems(done.get("capture_tools_loaded"), tools) + CT.loaded_problems(doc.get("capture_tools_loaded"), tools) + CT.compiled_problems(done.get("compiled_tools"), tools)
    if any(hashlib.sha256((proj / SAMPLE_DIR / c).read_bytes()).hexdigest() != h for c, h in clips.items()):
        bad.append("an SDK sample file changed during the run")
    if bad:
        raise SystemExit("capture tool binding: %s" % bad)
    after = CC.assembly_identity(proj)
    if before["classes"] != after["classes"] or before["assembly_sha256"] != after["assembly_sha256"]:
        raise SystemExit("the diagnostic changed the avatar's assembly: %s" % CC.assembly_diff(before, after)[:8])
    run_doc = {"project": project, "prefab": prefab, "arm_set": arm_set, "fbx_sha256": hashlib.sha256(fbx.read_bytes()).hexdigest(), "assembly_sha256": after["assembly_sha256"],
               "output_sha256": hashlib.sha256((d / "meta.json").read_bytes()).hexdigest(), "capture_tools": tools, "compiled_tools": done["compiled_tools"],
               "inputs": {"sdk_samples": clips, "driver": {f: hashlib.sha256((REPO / f).read_bytes()).hexdigest() for f in ("tools/phase/arm_motion.py", "tools/phase/capture_tools.py")}},
               "scope": "DIAGNOSTIC: in-memory Editor evaluation with a fixed pelvis; nothing saved; not VRChat"}
    (d / "run.json").write_text(json.dumps(run_doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    from factory.motion import arm_pose_check as APC
    chk = APC.check_capture(d / "meta.json")
    (d / "pose_check.json").write_text(json.dumps(chk, indent=1) + chr(10), encoding="utf-8", newline=chr(10))
    log("pose check:", json.dumps(chk["summary"]))
    log("outputs in", d)
    return run_doc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True); ap.add_argument("--prefab", required=True)
    ap.add_argument("--out", default="arm-motion-v1"); ap.add_argument("--set", default="shoulder", choices=("shoulder", "whole", "targeted")); ap.add_argument("--no-images", action="store_true")
    a = ap.parse_args(argv)
    run(a.project, a.prefab, out=a.out, arm_set=a.set, images=not a.no_images, log=lambda *x: print(*x, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
