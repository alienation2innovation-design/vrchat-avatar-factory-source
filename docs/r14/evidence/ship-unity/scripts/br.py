import sys, os
sys.path.insert(0, r"C:\Projects\vrchat-avatar-factory\worktrees\relay-producer-integration")
os.chdir(r"C:\Projects\vrchat-avatar-factory\worktrees\relay-producer-integration")
from factory.avatar import blender_lock as BL
B = r"C:\Tools\Blender\4.5.12\blender.exe"
M = r"C:\Users\developer\AppData\Local\Temp\claude\mission"
S = r"C:\Projects\vrchat-avatar-factory\builds\_work\base-v1\clothing-ready"
def run(blend, script, args, label, factory=False):
    cmd = [B, "-b"] + (["--factory-startup", "--python-exit-code", "1"] if factory else []) + ([blend] if blend else []) + ["--python", script, "--"] + [str(a) for a in args]
    r = BL.run_registered(cmd, label, wait=True, capture_output=True, text=True)
    if r.returncode: print("FAILED", label, (r.stdout or "")[-800:], (r.stderr or "")[-800:])
    return r
