"""Lead-side control of the visible E3 diagnostic Blender session.
    python e3_pose_test_ctl.py launch                 (waits for the Blender queue, opens the GUI detached, registers the holder)
    python e3_pose_test_ctl.py send '<json>' ['<json>' ...]   (commands run in order; waits for each)
"""
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from factory.avatar import blender_lock as BL  # noqa: E402

D = Path("C:/Projects/vrchat-avatar-factory/builds/_avatar/lord-z-ship-z4m/arm-e3/pose-test-L-lat60")
LABEL = "E3 DIAGNOSTIC pose test lord-z-ship-z4m L_lat_e60 (visible GUI, Lead)"


def launch():
    hold = [h for h in BL.holders(REPO)]
    if hold:
        raise SystemExit("Blender is held: %s" % hold)
    (D / "READY").unlink(missing_ok=True)
    cmd = [BL.BLENDER, "--factory-startup", "--window-geometry", "30", "40", "1860", "1000", "--python", str(Path(__file__).with_name("e3_pose_test_blender.py")), "--", str(D)]
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    p = subprocess.Popen(cmd, creationflags=flags, close_fds=True)
    f = BL.register(p.pid, LABEL, cmd, REPO)
    for _ in range(120):
        if (D / "READY").exists():
            break
        time.sleep(0.5)
    print("pid", p.pid, "holder", f, "READY:", (D / "READY").read_text(encoding="utf-8")[:2000] if (D / "READY").exists() else "NOT READY")


def send(cmds):
    cd = D / "cmd"; cd.mkdir(exist_ok=True)
    for c in cmds:
        n = "%d" % int(time.time() * 1000)
        p = cd / (n + ".json"); p.write_text(c, encoding="utf-8")
        for _ in range(150):
            if p.with_suffix(".done").exists():
                break
            time.sleep(0.2)
        print(json.loads(c).get("op"), "->", p.with_suffix(".done").read_text(encoding="utf-8")[:1500] if p.with_suffix(".done").exists() else "TIMEOUT")
        time.sleep(1.0)


if __name__ == "__main__":
    launch() if sys.argv[1] == "launch" else send(sys.argv[2:])
