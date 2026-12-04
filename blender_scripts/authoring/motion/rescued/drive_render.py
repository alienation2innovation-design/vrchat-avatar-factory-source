"""Host-side driver: render a set of (tag, blend, pose) with true exit codes."""
import json
import os
import subprocess
import sys

BLENDER = r"C:\Tools\Blender\4.5.12\blender.exe"
AG = r"C:\Projects\vrchat-avatar-factory\builds\_agents\z-blender-1"
REV = r"C:\Projects\vrchat-avatar-factory\builds\_review\z-blender"
SCRIPT = os.path.join(AG, "scripts", "r_render.py")

jobs = json.loads(open(sys.argv[1], encoding="utf-8").read())
rcs = {}
for tag, src, pose in jobs:
    outdir = os.path.join(REV, tag)
    r = subprocess.run(
        [BLENDER, "--background", "--factory-startup", "--python-exit-code", "1", "--python", SCRIPT,
         "--", "--src", src, "--outdir", outdir, "--tag", tag,
         "--pose", pose],
        capture_output=True, text=True, errors="replace")
    rcs[f"{tag}/{pose}"] = r.returncode
    print(f"=== {tag} [{pose}] RC {r.returncode}")
    if r.returncode != 0:
        print(r.stdout[-2500:])
        print(r.stderr[-2500:])
print("ALL_RCS", json.dumps(rcs))
