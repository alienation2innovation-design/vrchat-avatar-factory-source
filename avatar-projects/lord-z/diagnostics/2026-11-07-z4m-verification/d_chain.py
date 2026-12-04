"""The one successor z4m (attempt-12) through the existing chain, then the matched measurement and motion runs on its own project.  z4i is not touched."""
import json, subprocess, sys, time
from pathlib import Path

repo = Path(".").resolve(); B = Path(r"C:/Projects/vrchat-avatar-factory/builds"); R = B / "_missions/lord-z/repairs/lz-trouser-silhouette"
BLEND = str(R / "attempt-12.blend").replace("\\", "/")
TITLE = json.load(open(repo / "manifests/lord-z-ship-z4i.json")).get("avatar", {}).get("title") if False else None


def run(*args):
    print(">>", " ".join(args)[:220], flush=True)
    t = time.time(); r = subprocess.run([sys.executable, *args], cwd=repo, text=True, capture_output=True)
    print((r.stdout or "")[-1800:], (r.stderr or "")[-1200:], "exit", r.returncode, "seconds", round(time.time() - t), flush=True)
    if r.returncode:
        sys.exit(r.returncode)


m = json.load(open(repo / "manifests/lord-z-ship-z4i.json")); title = m.get("title") or (m.get("avatar") or {}).get("title") or "Lord Z ship"
print("title", title)
run("-m", "tools.phase.ship_finish_chain", "--tag", "z4m", "--parent", "z4i", "--blend", BLEND, "--stages", "export")
run("-m", "tools.phase.successor_records", "--from", "z4i", "--to", "z4m", "--avatar", "lord-z", "--blend", BLEND, "--title", str(title),
    "--note", "Lane 3, the one additional sub-candidate Gary authorized on 2026-11-07 (Chronicle seq 1104): the forward depth of the trouser rest shape straightened toward a line with 25 mm of fullness, a hypothesis; imported for verification against its exact parent z4i; not judged, not the candidate under test, z4i stays the rollback and test bundle",
    "--authority-words", "Authorize exactly one additional trouser-silhouette sub-candidate on a copy of z4i.")
run("-m", "tools.phase.ship_finish_chain", "--tag", "z4m", "--parent", "z4i", "--blend", BLEND, "--stages", "project,build,readback,captures,regression")

from factory.avatar import capture_chain as CC
from tools.phase.ship_finish_chain import default_unity_runner
KEYS = "w0,w1,w2,w3,w4,w5,w0,rest,lhip60,rest,rhip60,rest"
POSES = "rest,lhip20,lhip30,lhip45,lhip60,rhip30,rhip45,rhip60,lhip45k90,rhip45k90,w0,w1,w2,w3,w4,w5,crouch,sit,lsit,rsit,lhip90,rhip90,lcrouch"
av = "lord-z-ship-z4m"; proj = B / "_unity" / av; work = B / "_avatar" / av
common = ["-afPrefab", "Assets/LordZ/Prefabs/LordZ_Ship_z4m_rt.prefab", "-afFxController", "Assets/LordZ/Fx/FX_Combined.controller", "-afPieceToggle", "Toggle_banner_off", "-afPieceMaterial", "panel", "-afHostToggle", "Toggle_trousers_off"]
before = CC.assembly_identity(proj)
jobs = [("verification", ["-afCaptureOut", work / "verification", *common, "-afPoses", POSES, "-afDump", work / "verification" / "dump"])]
for view in ("side", "front", "threeq"):
    jobs.append(("motion-review/" + view, ["-afCaptureOut", work / "motion-review" / view, *common, "-afPoses", "rest", "-afNoClose", "1", "-afFrames", "10", "-afSeqKeys", KEYS, "-afSeqView", view]))
for name, args in jobs:
    out = work / name; out.mkdir(parents=True, exist_ok=True)
    res = default_unity_runner(proj, "AFGarment.Run", work / "chain-logs" / (name.replace("/", "-") + ".log"), args, {"UNITY_BATCH": "0", "AF_AVATAR_ID": av, "AF_OPERATION": name.replace("/", "-")}, candidate=proj / "Assets/LordZ/Model/lord-z.fbx", outputs=[str(out / "garment.json")])
    print(name, res.get("ok"), res.get("reason") or "", flush=True)
    if not res.get("ok"):
        sys.exit(1)
after = CC.assembly_identity(proj)
print("project identity unchanged by the measuring runs", before["classes"] == after["classes"], before["assembly_sha256"] == after["assembly_sha256"], flush=True)
print("DONE", flush=True)
