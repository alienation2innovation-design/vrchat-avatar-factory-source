"""Z4 one-action ship rebuild: chain -> Unity eval -> Unity prefab -> master pointer -> manifest -> motion measure -> certify-motion, every step through the existing tool, stopping on the first failure.

    python -m tools.phase.z4_ship <tag> --lod <re-proportioned lod .blend> --joints <joints json> --pieces <assemble template> [--manifest manifests/lord-z-ship-r8.json] [--project <unity project>] [--from eval]

Each step prints its tool and exit code; the certify-motion output is saved next to the evidence (`--evidence-dir`).  Nothing here approves, promotes or publishes anything.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SHIP = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship")
UNITY = r"C:\Program Files\Unity\Hub\Editor\2022.3.22f1-x86_64\Editor\Unity.exe"


def run(cmd, label, log=None, check=True):
    print("STEP", label, flush=True)
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    if log:
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        Path(log).write_text(r.stdout + r.stderr, encoding="utf-8")
    print("  exit", r.returncode, flush=True)
    if check and r.returncode != 0:
        raise SystemExit("%s failed: %s" % (label, (r.stdout + r.stderr)[-1500:]))
    return r


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--lod", required=True)
    ap.add_argument("--joints", required=True)
    ap.add_argument("--pieces", required=True)
    ap.add_argument("--manifest", default="manifests/lord-z-ship-r8.json")
    ap.add_argument("--project", default="C:/Projects/vrchat-avatar-factory/builds/_unity/lord-z-ship-r8")
    ap.add_argument("--evidence-dir", default="docs/r14/evidence/ship-r8")
    ap.add_argument("--from", dest="start", default="chain", choices=["chain", "eval", "prefab", "records", "certify"])
    a = ap.parse_args(argv)
    t = a.tag
    order = ["chain", "eval", "prefab", "records", "certify"]
    go = lambda step: order.index(step) >= order.index(a.start)
    fbx = SHIP / ("lord-z-asm-v5i-ship-%s.fbx" % t)
    out = {"tag": t}
    if go("chain"):
        run([sys.executable, "-m", "tools.phase.ship_chain", t, "--lod", a.lod, "--joints", a.joints, "--arm-v2", "{}", "--hand-v2", "{}", "--pieces", a.pieces], "ship_chain", "C:/s/z2/chain-%s.log" % t)
    if go("eval"):
        r = run([sys.executable, "-m", "tools.phase.unity_eval", t, str(fbx), "--project", a.project], "unity_eval", "C:/s/z2/eval-%s.log" % t)
        out["eval"] = r.stdout.strip().splitlines()[-1]
    if go("prefab"):
        proj = Path(a.project)
        (proj / "Assets/Editor/LordZShip.cs").write_text((REPO / "tools/phase/LordZShip.cs.txt").read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
        from tools.runtime_probe import unity_run                  # the shared runner: lock + Unity lease + compile preflight + watchdog + evidence-based outcome
        r = unity_run.run_project_job(proj, "LordZShip.Build", "C:/s/z2/unity-build-%s.log" % t, batch=True, quit_after=True, editor_path=UNITY,
                                      candidate=proj / "Assets" / "LordZ" / "Model" / "lord-z.fbx", outputs=[proj / "ship-report.json"],
                                      identity={"operation": "LordZShip.Build"})
        if r.get("status") != "COMPLETED":
            raise SystemExit("unity_prefab did not complete: %s %s %s" % (r.get("status"), r.get("cause") or "", "; ".join(r.get("errors") or r.get("evidence") or [])[:300]))
    exp = json.loads((REPO / ("avatar-projects/lord-z/ship/export-%s.json" % t)).read_text(encoding="utf-8"))
    if go("records"):
        old = json.loads((REPO / "avatar-projects/lord-z/ship/CURRENT-SHIP-MASTER.json").read_text(encoding="utf-8"))
        links = ["%s|%s|%s|%s" % (l["label"], l["path"], l["sha256"], l["record"]) for l in old["chain"][:2]]
        lod = Path(a.lod)
        links.append("re-proportioned LOD body (Z2 warp of lod-r4)|%s|%s|docs/r14/evidence/ship-r8/z2/z2_apply.json" % (str(lod).replace("\\", "/"), sha(lod)))
        rec = "avatar-projects/lord-z/ship/export-%s.json" % t
        links.append("rig+visemes %s (arm_v2 + hand_v2 weights, finger rolls)|%s|%s|%s" % (t, str(SHIP / ("lord-z-asm-v5i-lod-rig-vis-%s.blend" % t)).replace("\\", "/"), exp["chain"]["vis"]["sha256"], rec))
        links.append("ship blend %s|%s|%s|%s" % (t, exp["source_blend"], exp["source_sha256"], rec))
        links.append("ship FBX %s|%s|%s|%s" % (t, exp["export"]["path"], exp["export"]["sha256"], rec))
        cp = REPO / "avatar-projects/lord-z/ship/CURRENT-SHIP-MASTER.json"
        sup = old.get("supersedes")
        cmd = [sys.executable, "-m", "tools.phase.master_pointer", "write", str(cp), "--current", exp["source_blend"], "--reason", old["reason"]]
        if sup:
            cmd += ["--supersedes", sup]
        for l in links:
            cmd += ["--link", l]
        run(cmd, "master_pointer")
        mp = REPO / a.manifest
        text = mp.read_text(encoding="utf-8")
        m = re.search(r"ship-([A-Za-z0-9]+)\.blend", text)
        text = re.sub(r"ship-%s\b" % re.escape(m.group(1)), "ship-" + t, text).replace("export-%s.json" % m.group(1), "export-%s.json" % t)
        mp.write_text(text, encoding="utf-8", newline="\n")
    if go("certify"):
        av = Path(a.manifest).stem
        run([sys.executable, "tools/lb_motion.py", "measure", av], "lb_motion measure", "C:/s/z2/measure-%s.log" % t)
        r = run([str(REPO / "af-avatar.cmd"), "certify-motion", av], "certify-motion", "%s/certify-motion-%s.txt" % (a.evidence_dir, av), check=False)
        out["certify_exit"] = r.returncode
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
