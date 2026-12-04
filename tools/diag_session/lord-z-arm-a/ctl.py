"""Lead control for the visible whole-arm candidate session (lineage arm-a).
    python ctl.py launch                                                      admitted by factory.avatar.diagnostic_envelope.launch_session, or refused (nothing starts)
    python ctl.py launch-empty                                                the same admission, but the application opens NO file (bounded application test)
    python ctl.py view <actions.json | '[{"area":0,"shading":"SOLID",...}]'>   viewing controls as data; allowed any time, no envelope
    python ctl.py shot <shots/new-name.png>                                   a NEW .png under shots/; never overwrites
    python ctl.py selftest <json>                                             a fixed test on synthetic objects (empty-scene session only); data, no caller code
    python ctl.py exec <step.py> [k=v ...] --envelope <envelope.json>         a step file is ALWAYS mutating: refused without a complete envelope
"""
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("C:/Projects/vrchat-avatar-factory/worktrees/relay-producer-integration")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from factory.avatar import blender_lock as BL  # noqa: E402

D = Path(__file__).resolve().parent
BLEND = D / "z4m_COPY_DIAGNOSTIC.blend"
ALIAS = "C:/Users/developer/AppData/Local/Microsoft/WindowsApps/blender-launcher.exe"
LABEL = "Lord Z whole-arm separate candidate lineage arm-a (NOT APPLIED), working from a byte copy of z4m, Store 4.5.16 (NOT production pin), Lead"


CANDIDATE_ID = "lord-z-ship-z4m"                                                             # <product>-ship-<tag>: the ship pointer avatar-projects/lord-z/ship/SHIP-CANDIDATE-z4m.json binds it to lord-z
CANDIDATE_SHA256 = "2039ce4ac232e1edf621383945b31dd11b3e87a1b8f34220eb3e5b9cc6f435b8"   # the candidate this session is a byte copy of; never taken from the copy itself
REGIONS = ["arm-left", "arm-right"]                                                                 # what the session is for; a launch needs ACTIVE authority and no hold on each


def _spawn(args):
    """the only process creation in this file; reached only through diagnostic_envelope.launch_session after its admission returned nothing"""
    return subprocess.Popen(args, creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP, close_fds=True)


def launch(scene="copy"):
    """start the session ONLY through the factory's launch admission (authority, pause / hold, product-bound candidate identity, the exclusive Blender lease, capacity one,
    disk and memory floors, then a verified startup handshake).  A refusal starts nothing, is printed, written to LAUNCH-REFUSED.json and exits non-zero.
    THIS COMMAND STAYS RUNNING for the whole session: it holds the Blender lease until the session's process has ended.  Run it in its own terminal (or in the background)
    and send commands from another."""
    from factory.avatar import diagnostic_envelope as DQ
    req = {"schema": DQ.LAUNCH_SCHEMA, "product_id": "lord-z", "candidate_id": CANDIDATE_ID, "candidate_sha256": CANDIDATE_SHA256, "copy": str(BLEND),
           "driver": str(D / "session_driver.py"), "executable": ALIAS, "regions": REGIONS, "operation": "target_development",
           "label": LABEL if scene == "copy" else "EMPTY-SCENE application test (no file opened), Store 4.5.16, Lead"}
    if scene != "copy":
        req["scene"] = scene                                               # "empty": the same admission, the factory startup scene only, no mutating step possible
    code, rec = DQ.launch_session(REPO, D, req, _spawn, register=lambda pid, label, args: BL.register(pid, label, args, REPO), unregister=BL.unregister)
    print(json.dumps(rec, indent=1))
    if code != DQ.OK:
        raise SystemExit(code)


def send(c, timeout=300):
    from factory.avatar import diagnostic_envelope as DQ
    code, msg = DQ.send(D, c, timeout, repo=REPO)                       # authorized before queueing; the driver authorizes again before running
    print(msg)
    if code != DQ.OK:
        raise SystemExit(code)                                             # a refusal, timeout, interruption, error or unverified capture is a failure, never "ok"


def write_subject(product="lord-z"):
    """what this session works on: the working copy and the candidate it is a byte copy of.  Mutating steps are refused without it."""
    import hashlib
    sha = hashlib.sha256(BLEND.read_bytes()).hexdigest()
    (D / "SUBJECT.json").write_text(json.dumps({"schema": "af-diagnostic-subject/1", "product_id": product, "candidate_sha256": sha, "candidate_id": CANDIDATE_ID,
                                                "copy": {"path": str(BLEND), "sha256": sha}, "note": "the working copy is byte-identical to the candidate; it is never saved over"}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "launch":
        launch()
    elif a[1] == "launch-empty":
        launch("empty")
    elif a[1] == "exec":
        # python ctl.py exec <step.py> [k=v ...] --envelope <envelope.json>   Every step file is MUTATING and needs an envelope (there is no inspect-only step file).
        rest, env = list(a[3:]), None
        if "--envelope" in rest:
            i = rest.index("--envelope"); env = json.loads(Path(rest[i + 1]).read_text(encoding="utf-8")); del rest[i:i + 2]
        c = {"op": "exec", "file": str(Path(a[2]).resolve()), "args": {k: (float(v) if v.replace(".", "", 1).replace("-", "", 1).isdigit() else v) for k, v in (x.split("=", 1) for x in rest)}}
        if env is not None:
            c["envelope"] = env
        send(c)
        time.sleep(1.0)
    elif a[1] == "view":
        raw = a[2]
        acts = json.loads(Path(raw).read_text(encoding="utf-8") if not raw.lstrip().startswith("[") else raw)
        send({"op": "view", "actions": acts})
    elif a[1] == "selftest":
        # python ctl.py selftest '{"test": "pose_snapshot", "vertices": 25000, "garment_vertices": 15000, "out": "selftest/name.npz"}'   data only; empty-scene sessions only
        req = json.loads(a[2])
        req["out"] = str((D / req["out"]).resolve())
        (D / "selftest").mkdir(exist_ok=True)
        send(dict(req, op="selftest"))
    elif a[1] == "subject":
        write_subject(); print((D / "SUBJECT.json").read_text())
    elif a[1] == "shot":
        time.sleep(1.0); send({"op": "shot", "path": str(Path(a[2]).resolve())})
