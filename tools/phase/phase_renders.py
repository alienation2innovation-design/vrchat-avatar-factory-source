"""Stage the on-body renders of every phase of the clothing-ready order under docs/handoffs/renders/<phase>/ (clay, one Blender Workbench process per phase, nothing saved to a .blend).

    python -m tools.phase.phase_renders --geom <geom dir> --out docs/handoffs/renders
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
B = Path(r"C:\Projects\vrchat-avatar-factory\builds\_work\base-v1")
FACE = B / "clothing-ready" / "face"
CLAY = [0.80, 0.78, 0.74]
LILAC = [0.80, 0.62, 0.78]
EYE, TEETH, TONGUE = [0.10, 0.30, 0.80], [1.0, 1.0, 1.0], [0.9, 0.3, 0.4]
BODY_VIEWS = [{"name": "full_front", "target": [0, 0, 0.95], "dir": [0, -1, 0], "dist": 3, "ortho_scale": 2.15}, {"name": "full_back", "target": [0, 0, 0.95], "dir": [0, 1, 0], "dist": 3, "ortho_scale": 2.15},
              {"name": "left_side", "target": [0, 0, 0.95], "dir": [1, 0, 0], "dist": 3, "ortho_scale": 2.15}]



def _run_blender(cmd, **kw):
    """Every Blender job registers itself in the capacity-one lock (factory/avatar/blender_lock.py) so a writer that has to wait knows what it is waiting for."""
    from factory.avatar import blender_lock as _BL
    return _BL.run_registered(cmd, label=f"{Path(__file__).stem}", **kw)

def split_objects(npz, tmp: Path, tag, hands_color=LILAC):
    z = np.load(npz)
    V, F, fp, names = z["V"], z["F"], z["face_part"], [str(n) for n in z["part_names"]]
    objs = []
    for label, sel_names, color in (("body", [n for n in names if not n.startswith("hand")], CLAY), ("hands", [n for n in names if n.startswith("hand")], hands_color)):
        m = np.isin(fp, [names.index(n) for n in sel_names])
        if not m.any():
            continue
        used = np.unique(F[m])
        rm = -np.ones(len(V), np.int64)
        rm[used] = np.arange(len(used))
        p = tmp / f"{tag}-{label}.npz"
        np.savez(p, V=V[used], F=rm[F[m]])
        objs.append({"npz": str(p), "name": label, "color": color})
    return objs


def face_objs():
    out = []
    for nm, col in (("LeftEye", EYE), ("RightEye", EYE), ("Beeruz_TeethUpper", TEETH), ("Beeruz_TeethLower", TEETH), ("Beeruz_Tongue", TONGUE)):
        out.append({"npz": str(FACE / f"{nm}.npz"), "name": nm, "color": col})
    return out


def run(spec, tmp: Path, name):
    p = tmp / f"spec-{name}.json"
    p.write_text(json.dumps(spec))
    Path(spec["out"]).mkdir(parents=True, exist_ok=True)
    r = _run_blender([r"C:\Tools\Blender\4.5.12\blender.exe", "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(REPO / "tools/phase/render_npz.py"), "--", str(p)], capture_output=True, text=True)
    if "RENDERED" not in r.stdout:
        raise RuntimeError(f"render {name} failed: {r.stdout[-400:]} {r.stderr[-400:]}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--geom", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bodyonly-final", default=None)
    a = ap.parse_args(argv)
    geom, out = Path(a.geom), Path(a.out).resolve()
    tmp = B / "clothing-ready" / "render-tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    rep = json.loads((geom / "asm-v5-geometry.json").read_text("utf-8"))
    # phase 1: hands (raw weld, before smoothing)
    objs = split_objects(geom / "asm-v5-raw.npz", tmp, "raw")
    hand_views = BODY_VIEWS + [{"name": "left_hand_outer", "target": [0.6, -0.05, 0.85], "dir": [1, 0, 0], "dist": 1, "ortho_scale": 0.5}, {"name": "left_hand_front", "target": [0.6, -0.05, 0.85], "dir": [0.2, -1, 0.1], "dist": 1, "ortho_scale": 0.5},
                               {"name": "right_hand_outer", "target": [-0.6, -0.05, 0.85], "dir": [-1, 0, 0], "dist": 1, "ortho_scale": 0.5}, {"name": "right_hand_front", "target": [-0.6, -0.05, 0.85], "dir": [-0.2, -1, 0.1], "dist": 1, "ortho_scale": 0.5},
                               {"name": "left_wrist_join", "target": [0.54, -0.01, 0.97], "dir": [1, -0.4, 0.3], "dist": 1, "ortho_scale": 0.14}, {"name": "right_wrist_join", "target": [-0.54, -0.01, 0.97], "dir": [-1, -0.4, 0.3], "dist": 1, "ortho_scale": 0.14}]
    run({"out": str(out / "1-hands"), "res": [900, 900], "objects": objs, "views": hand_views}, tmp, "hands")
    # phase 2: face (final body + face objects, plus x-ray)
    fin = split_objects(geom / "asm-v5.npz", tmp, "final")
    face_views = [{"name": "face_front", "target": [0, -0.10, 1.60], "dir": [0, -1, 0], "dist": 0.6, "ortho_scale": 0.28}, {"name": "face_three_quarter", "target": [0, -0.10, 1.58], "dir": [-0.7, -1, 0.1], "dist": 0.6, "ortho_scale": 0.28},
                  {"name": "face_xray_front", "target": [0, -0.10, 1.58], "dir": [0, -1, 0], "dist": 0.6, "ortho_scale": 0.28, "xray": 0.30}, {"name": "mouth_xray", "target": [0, -0.11, 1.51], "dir": [0, -1, 0.15], "dist": 0.6, "ortho_scale": 0.12, "xray": 0.30}] + BODY_VIEWS
    run({"out": str(out / "2-face"), "res": [900, 900], "objects": fin + face_objs(), "views": face_views}, tmp, "face")
    # phase 3: joins before / after the smoothing pass (same cameras)
    sm = split_objects(geom / "asm-v5-smoothed.npz", tmp, "smoothed")
    centres = {k: v["centre"] for k, v in rep["joins_final"].items()}
    jviews = []
    for k, c in centres.items():
        back = "tail" in k
        jviews.append({"name": "join_" + k.replace("|", "__"), "target": c, "dir": [0, 1 if back else -1, 0.1], "dist": 1, "ortho_scale": 0.42})
    run({"out": str(out / "3-joins" / "before"), "res": [700, 700], "objects": objs, "views": jviews + BODY_VIEWS}, tmp, "joins-before")
    run({"out": str(out / "3-joins" / "after"), "res": [700, 700], "objects": sm, "views": jviews + BODY_VIEWS}, tmp, "joins-after")
    # phase 4: the two one-attempt fixes: tail root and right wrist/forearm ring (asm-v4 body vs final)
    v4 = split_objects(geom / "asm-v5-raw.npz", tmp, "raw2")
    fix_views = [{"name": "tail_root_back", "target": [0, 0.17, 0.87], "dir": [0, 1, 0.3], "dist": 1, "ortho_scale": 0.3}, {"name": "tail_root_side", "target": [0, 0.17, 0.87], "dir": [1, 0.3, 0.2], "dist": 1, "ortho_scale": 0.3},
                 {"name": "right_wrist_ring", "target": [-0.54, -0.01, 0.97], "dir": [-1, -0.4, 0.3], "dist": 1, "ortho_scale": 0.14}] + BODY_VIEWS
    run({"out": str(out / "4-fixes" / "before"), "res": [800, 800], "objects": v4, "views": fix_views}, tmp, "fixes-before")
    run({"out": str(out / "4-fixes" / "after"), "res": [800, 800], "objects": fin, "views": fix_views}, tmp, "fixes-after")
    # phase 6: the clothing-ready set
    final_views = BODY_VIEWS + [{"name": "right_side", "target": [0, 0, 0.95], "dir": [-1, 0, 0], "dist": 3, "ortho_scale": 2.15}] + face_views[:3] + [
        {"name": "hands_closeup_front", "target": [0, -0.1, 0.8], "dir": [0, -1, 0], "dist": 2, "ortho_scale": 1.5}]
    run({"out": str(out / "6-clothing-ready"), "res": [1000, 1000], "objects": fin + face_objs(), "views": final_views}, tmp, "final")
    print("RENDERS_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
