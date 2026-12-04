"""Judge-in-the-loop correction of one confirmed source_defect group on the candidate head: each treatment (in rule order) is applied to the candidate, the same reference window is rendered and paired with the
Meshy design image, and judge-a is asked the source_defect question again.  The first treatment whose panel PASSES is the correction; if none passes the best-ranked one is NOT applied and the failure is reported.

    python -m tools.phase.defect_correct_loop --geom <geom dir with asm-v5.npz> --centre x,y,z --out <dir>
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import prescreen_rule as PR, reference_images as RI, reference_panel as RP, source_defect as SD  # noqa: E402
from tools.phase import source_defect_run as SR  # noqa: E402

B = SR.B



def _run_blender(cmd, **kw):
    """Every Blender job registers itself in the capacity-one lock (factory/avatar/blender_lock.py) so a writer that has to wait knows what it is waiting for."""
    from factory.avatar import blender_lock as _BL
    return _BL.run_registered(cmd, label=f"{Path(__file__).stem}", **kw)

def treatments(HV, HF, SV, SF, c):
    yield "membrane r=9 mm", lambda: SD.fair_patch(HV, HF, c, 0.009, boundary_rings=3)[0]
    yield "membrane r=11 mm", lambda: SD.fair_patch(HV, HF, c, 0.011, boundary_rings=3)[0]
    yield "relaxed-source projection 250", lambda: SD.smooth_patch_projection(HV, HF, SV, SF, c, iterations=250)[0]
    yield "relaxed-source projection 500", lambda: SD.smooth_patch_projection(HV, HF, SV, SF, c, iterations=500, blend_m=0.012)[0]
    yield "membrane r=9 then relaxed projection 250", lambda: SD.smooth_patch_projection(SD.fair_patch(HV, HF, c, 0.009, boundary_rings=3)[0], HF, SV, SF, c, iterations=250)[0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--geom", required=True)
    ap.add_argument("--centre", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    c = np.array([float(x) for x in a.centre.split(",")])
    z = np.load(Path(a.geom) / "asm-v5.npz")
    V, F, fp = z["V"], z["F"], z["face_part"]
    names = [str(n) for n in z["part_names"]]
    m = fp == names.index("head")
    u = np.unique(F[m])
    rm = -np.ones(len(V), np.int64)
    rm[u] = np.arange(len(u))
    HV, HF = V[u], rm[F[m]]
    s = np.load(B / "head-face-ears/jobs/v1-head-face-ears5/build/source-region-v1-head-face-ears5.npz")
    SV, SF = s["V"].astype(float), s["F"].reshape(-1, 3).astype(np.int64)
    bind = RI.binding()
    plate = Image.open(bind["plates"]["front"]["path"]).convert("RGB")
    design = RI.window("front", c, SR.WINDOW_M, 420, bind["cameras"], plate)
    results, panels, meshes = [], {}, {}
    names_t = []
    for k, (label, fn) in enumerate(treatments(HV, HF, SV, SF, c)):
        out_v = fn()
        key = f"t{k}"
        names_t.append((key, label))
        np.savez(out / f"{key}.npz", V=out_v, F=HF)
        meshes[key] = out_v
        spec = {"out": str(out), "res": [420, 420], "objects": [{"npz": str(out / f"{key}.npz"), "name": "h", "color": [0.82, 0.8, 0.78]}], "views": [{"name": f"{key}_r", "target": c.tolist(), "dir": [0, -1, 0], "dist": 1, "ortho_scale": SR.WINDOW_M}]}
        (out / f"{key}.json").write_text(json.dumps(spec))
        r = _run_blender([r"C:\Tools\Blender\4.5.12\blender.exe", "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(REPO / "tools/phase/render_npz.py"), "--", str(out / f"{key}.json")], capture_output=True, text=True)
        assert "RENDERED" in r.stdout, r.stdout[-300:]
        pair = RP.pair_image(design, Image.open(out / f"{key}_r.png"), f"{key} {label}", height=420)
        p = out / f"pair_{key}.png"
        pair.save(p)
        panels[key] = {"image": p, "render": p}
    store_p = REPO / "docs/r14/evidence/base-v1/candidate5/source-defect-panels.json"
    store = PR.load_store(store_p)
    rule = PR.apply_rule(panels, store, PR.claude_panel_judge(SR.HEADER, {k: str(v["image"]) for k, v in panels.items()}, cwd=out, add_dir=out), candidate="source_defect:correction-loop")
    PR.save_store(store_p, store)
    chosen = None
    for key, label in names_t:
        r = rule["panels"][key]
        results.append({"treatment": label, "key": key, "judge_a": r["verdict"], "says": str((r.get("judgements") or [{}])[0].get("reason"))[:200]})
        if chosen is None and r["verdict"] == "PASS":
            chosen = {"treatment": label, "key": key}
    (out / "loop.json").write_text(json.dumps({"centre": c.tolist(), "results": results, "chosen": chosen}, indent=1))
    print(json.dumps({"results": results, "chosen": chosen}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
