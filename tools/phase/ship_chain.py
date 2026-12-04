"""Ship chain driver: lod body -> rig (heat baseline + arm_v2 weights) -> visemes -> assemble (garments) -> FBX, as one replayable command, every Blender job through `blender_lock.run_registered`.

    python -m tools.phase.ship_chain <tag> [--arm-v2 '{"elbow_half":0.03}' | --port-npz <npz>] [--pieces <assemble template json>] [--from-stage rig|vis|assemble|export]

Names: lord-z-asm-v5i-lod-rig-<tag>.blend, ...-lod-rig-vis-<tag>.blend, lord-z-asm-v5i-ship-<tag>.blend, ...-ship-<tag>.fbx under the canonical `ship/` folder; specs and reports under
builds/_work/base-v1/clothing-ready/ship/chain-<tag>/.  Outputs are NEW files; an existing output refuses (the writers refuse it).  Prints a JSON summary with every sha256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import blender_lock as BL  # noqa: E402

BLENDER = r"C:\Tools\Blender\4.5.12\blender.exe"
SHIP = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship")
LOD = SHIP / "lord-z-asm-v5i-lod-r4.blend"
JOINTS = REPO / "tools" / "phase" / "ship_chain" / "joints-g1.json"
TEMPLATE = REPO / "tools" / "phase" / "ship_chain" / "assemble-r5.template.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(script, spec_path, log_path, label):
    cmd = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(REPO / "tools" / "phase" / script), "--", str(spec_path)]
    assert ".claude/worktrees" not in str(cmd[6]).replace("\\", "/") and Path(cmd[6]).resolve().is_relative_to(REPO / "tools" / "phase"), "STOP S1b: the chain runs only the production worktree's scripts"
    with open(log_path, "w") as f:
        r = BL.run_registered(cmd, label, wait=True, stdout=f, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0:
        raise SystemExit("%s failed (exit %s), see %s" % (script, r.returncode, log_path))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--arm-v2", default=None)
    ap.add_argument("--port-npz", default=None)
    ap.add_argument("--hand-v2", default=None, help="JSON params for tools/phase/hand_weights.py ({} = defaults)")
    ap.add_argument("--pieces", default=str(TEMPLATE))
    ap.add_argument("--from-stage", default="rig", choices=["rig", "vis", "assemble", "export"])
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--lod", default=str(LOD), help="the body .blend the rig stage opens")
    ap.add_argument("--joints", default=str(JOINTS))
    a = ap.parse_args(argv)
    t = a.tag
    work = SHIP / ("chain-" + t)
    work.mkdir(parents=True, exist_ok=True)
    rig = SHIP / ("lord-z-asm-v5i-lod-rig-%s.blend" % t)
    vis = SHIP / ("lord-z-asm-v5i-lod-rig-vis-%s.blend" % t)
    ship = SHIP / ("lord-z-asm-v5i-ship-%s.blend" % t)
    fbx = SHIP / ("lord-z-asm-v5i-ship-%s.fbx" % t)
    out = {"tag": t}
    stages = ["rig", "vis", "assemble", "export"]
    start = stages.index(a.from_stage)
    if start <= 0:
        spec = {"blend": str(a.lod), "joints": str(a.joints), "out_blend": str(rig), "report": str(work / "rig.json"), "weights": "heat_gated"}
        if a.arm_v2 is not None:
            spec["arm_v2"] = json.loads(a.arm_v2)
        elif a.port_npz:
            spec["port_npz"] = a.port_npz
        if a.hand_v2 is not None:
            spec["hand_v2"] = json.loads(a.hand_v2)
        spec["gated_npz"] = str(work / "gated.npz")
        (work / "rig.spec.json").write_text(json.dumps(spec, indent=1), "utf-8")
        run("s4_rig.py", work / "rig.spec.json", work / "rig.log", "ship-chain-rig-" + t)
    out["rig"] = {"path": str(rig), "sha256": sha(rig)}
    if start <= 1:
        spec = {"blend": str(rig), "out_blend": str(vis), "out_npz": str(work / "visemes.npz"), "report": str(work / "visemes.json")}
        (work / "vis.spec.json").write_text(json.dumps(spec, indent=1), "utf-8")
        run("s5_visemes_blender.py", work / "vis.spec.json", work / "vis.log", "ship-chain-vis-" + t)
    out["vis"] = {"path": str(vis), "sha256": sha(vis)}
    if start <= 2:
        spec = json.loads(Path(a.pieces).read_text("utf-8"))
        spec.update({"blend": str(vis), "out_blend": str(ship), "report": str(work / "assemble.json")})
        (work / "assemble.spec.json").write_text(json.dumps(spec, indent=1), "utf-8")
        run("s8_assemble.py", work / "assemble.spec.json", work / "assemble.log", "ship-chain-assemble-" + t)
    out["ship"] = {"path": str(ship), "sha256": sha(ship)}
    if not a.no_export and start <= 3:
        spec = {"blend": str(ship), "out_fbx": str(fbx), "report": str(work / "export.json")}
        (work / "export.spec.json").write_text(json.dumps(spec, indent=1), "utf-8")
        run("s8_export.py", work / "export.spec.json", work / "export.log", "ship-chain-export-" + t)
        out["fbx"] = {"path": str(fbx), "sha256": sha(fbx)}
        rec = {"schema": "af-ship-export-record/1", "avatar_id": "lord-z", "tag": t, "export": {"path": str(fbx).replace("\\", "/"), "sha256": out["fbx"]["sha256"], "bytes": fbx.stat().st_size},
               "source_blend": str(ship).replace("\\", "/"), "source_sha256": out["ship"]["sha256"], "tool": "tools/phase/s8_export.py", "report": str(work / "export.json").replace("\\", "/"),
               "chain": {"rig": out["rig"], "vis": out["vis"], "ship": out["ship"]}, "note": "written by tools/phase/ship_chain.py in the same run that produced both files; the sha256 values are measured, not copied"}
        rdir = REPO / "avatar-projects" / "lord-z" / "ship"
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / ("export-%s.json" % t)).write_text(json.dumps(rec, indent=1), encoding="utf-8", newline="\n")
        out["export_record"] = str(rdir / ("export-%s.json" % t))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
