"""The same poses solved from the SDK's standing leg muscles, plus the SDK proxy poses, on z4m and on z4i's rig (via the diagnostic copy), real renderers and FX controller."""
import shutil, sys
from pathlib import Path
from factory.avatar import capture_chain as CC
from tools.phase.ship_finish_chain import default_unity_runner
repo = Path(".").resolve(); B = Path(r"C:/Projects/vrchat-avatar-factory/builds")
DIR = "Packages/com.vrchat.avatars/Samples/AV3 Demo Assets/Animation/ProxyAnim"
av = "lord-z-ship-z4m"; proj = B / "_unity" / av; work = B / "_avatar" / av; ed = proj / "Assets/AFCapture/Editor"
before = CC.assembly_identity(proj)
shutil.copy(repo / "unity/review/AFCapture/AFGarment.cs", ed / "AFGarment.cs")
prefab = "Assets/LordZ/Prefabs/LordZ_Ship_z4m_rt.prefab"
d = work / "leg-qualification" / "sdk-base"; d.mkdir(parents=True, exist_ok=True)
clips = "stand_still,stand_still2,walk_forward,run_forward,crouch_still,crouch_walk_forward,sit,sit2,afk"
poses = "rest,w0,w1,w2,w3,w4,w5,lknee90,rknee90,lknee135,rknee135,lsit,rsit,sit,crouch,lhip30,lhip60,lhip90,rhip30,rhip60,rhip90," + ",".join("proxy_" + c for c in clips.split(","))
keys = "rest,proxy_stand_still,w0,w1,w2,w3,w4,w5,w0,proxy_stand_still,lsit,proxy_stand_still,rsit,proxy_stand_still,sit,proxy_stand_still,crouch,proxy_stand_still,rest"
args = ["-afCaptureOut", d, "-afPrefab", prefab, "-afFxController", "Assets/LordZ/Fx/FX_Combined.controller", "-afPieceToggle", "Toggle_banner_off", "-afPieceMaterial", "panel", "-afHostToggle", "Toggle_trousers_off",
        "-afSolveBase", DIR + "/proxy_stand_still.anim", "-afProxyDir", DIR, "-afProxyClips", clips, "-afPoses", poses, "-afFrames", "8", "-afSeqKeys", keys, "-afSeqView", "front", "-afDump", d / "dump"]
res = default_unity_runner(proj, "AFGarment.Run", work / "chain-logs/leg-sdk-base.log", args, {"UNITY_BATCH": "0", "AF_AVATAR_ID": av, "AF_OPERATION": "leg-sdk-base"}, candidate=proj / "Assets/LordZ/Model/lord-z.fbx", outputs=[str(d / "garment.json")])
print("sdk-base", res.get("ok"), res.get("reason") or "", str(res.get("message") or "")[:400], flush=True)
after = CC.assembly_identity(proj)
print("assembly unchanged", before["classes"] == after["classes"], before["assembly_sha256"] == after["assembly_sha256"])
