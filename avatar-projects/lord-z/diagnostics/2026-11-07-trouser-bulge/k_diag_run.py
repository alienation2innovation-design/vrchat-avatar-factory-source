"""Isolation in Unity on the DIAGNOSTIC copy (never a candidate): the same poses with the FX correctives as driven, and by skinning alone."""
import json, sys
from pathlib import Path
from factory.avatar import capture_chain as CC
from tools.phase.ship_finish_chain import default_unity_runner

B = Path(r"C:/Projects/vrchat-avatar-factory/builds")
avatar = "lord-z-ship-z4i-fxdiag"; proj = B / "_unity" / avatar; base = B / "_avatar" / avatar / "trouser-isolation"
before = CC.assembly_identity(proj)
POSES = "rest,w0,w1,w2,w3,w5,lhip45,lhip60"
for mode in ("driven", "none"):
    out = base / mode; out.mkdir(parents=True, exist_ok=True)
    args = ["-afCaptureOut", out, "-afPrefab", "Assets/LordZ/Prefabs/LordZ_Ship_z4i-fxdiag_rt.prefab", "-afFxController", "Assets/LordZ/Fx/FX_Combined.controller", "-afPieceToggle", "Toggle_banner_off", "-afPieceMaterial", "panel", "-afHostToggle", "Toggle_trousers_off",
            "-afPoses", POSES, "-afCorrMode", mode, "-afDump", out / "dump"]
    res = default_unity_runner(proj, "AFGarment.Run", B / "_avatar" / avatar / "chain-logs" / ("trouser-isolation-%s.log" % mode), args, {"UNITY_BATCH": "0", "AF_AVATAR_ID": avatar, "AF_OPERATION": "trouser-isolation-%s" % mode},
                               candidate=proj / "Assets/LordZ/Model/lord-z.fbx", outputs=[str(out / "garment.json")])
    print(mode, res.get("ok"), res.get("reason") or res.get("message") or "", flush=True)
    if not res.get("ok"):
        sys.exit(1)
after = CC.assembly_identity(proj)
print("project classes unchanged", before["classes"] == after["classes"], "raw unchanged", before["assembly_sha256"] == after["assembly_sha256"], CC.assembly_diff(before, after)[:5])
