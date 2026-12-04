"""Install the reviewed capture tooling in z4m's project (Editor code only; the Assets/LordZ assembly is proved unchanged) and run the leg capture and the axis diagnostic on the exact imported candidate."""
import json, shutil, sys
from pathlib import Path
from factory.avatar import capture_chain as CC
from tools.phase.ship_finish_chain import default_unity_runner
repo = Path(".").resolve(); B = Path(r"C:/Projects/vrchat-avatar-factory/builds")
av = "lord-z-ship-z4m"; proj = B / "_unity" / av; work = B / "_avatar" / av; ed = proj / "Assets/AFCapture/Editor"
before = CC.assembly_identity(proj)
for f in ("AFLegs.cs", "AFGarment.cs", "AFLegAxis.cs"):
    shutil.copy(repo / "unity/review/AFCapture" / f, ed / f)
env = lambda n: {"UNITY_BATCH": "0", "AF_AVATAR_ID": av, "AF_OPERATION": n}
fbx = proj / "Assets/LordZ/Model/lord-z.fbx"
def run(name, method, args, out):
    d = work / "leg-qualification" / name; d.mkdir(parents=True, exist_ok=True)
    res = default_unity_runner(proj, method, work / "chain-logs" / ("leg-" + name + ".log"), ["-afCaptureOut", d, *args], env("leg-" + name), candidate=fbx, outputs=[str(d / out)])
    print(name, res.get("ok"), res.get("reason") or "", (res.get("status") or {}).get("run_id") if isinstance(res.get("status"), dict) else res.get("status"), flush=True)
    if not res.get("ok"):
        print(res.get("tail", "")[-800:]); sys.exit(1)
    return res
prefab = "Assets/LordZ/Prefabs/LordZ_Ship_z4m_rt.prefab"
run("axis", "AFLegAxis.Run", ["-afPrefab", prefab], "axis.json")
keys = "rest,w0,w1,w2,w3,w4,w5,w0,rest,lsit,rest,rsit,rest,sit,rest,crouch,rest,lknee90,rest,rknee90,rest,lhip60,rest,rhip60,rest"
poses = "rest,zero,w0,w1,w2,w3,w4,w5,lknee90,rknee90,lknee135,rknee135,lsit,rsit,sit,crouch,lhip30,lhip60,lhip90,rhip30,rhip60,rhip90"
run("capture", "AFGarment.Run", ["-afPrefab", prefab, "-afFxController", "Assets/LordZ/Fx/FX_Combined.controller", "-afPieceToggle", "Toggle_banner_off", "-afPieceMaterial", "panel", "-afHostToggle", "Toggle_trousers_off", "-afPoses", poses, "-afFrames", "8", "-afSeqKeys", keys, "-afSeqView", "front"], "garment.json")
after = CC.assembly_identity(proj)
print("avatar assembly classes unchanged", before["classes"] == after["classes"], "raw", before["assembly_sha256"] == after["assembly_sha256"], CC.assembly_diff(before, after)[:5], flush=True)
