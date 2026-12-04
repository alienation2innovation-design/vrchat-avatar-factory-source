"""Render the nose steps for a geometry dir: python -m tools.phase.i0_render <geom_dir> <out_dir>"""
import json, subprocess, sys
from pathlib import Path
import numpy as np


def _run_blender(cmd, **kw):
    """Every Blender job registers itself in the capacity-one lock (factory/avatar/blender_lock.py) so a writer that has to wait knows what it is waiting for."""
    from factory.avatar import blender_lock as _BL
    return _BL.run_registered(cmd, label=f"{Path(__file__).stem}", **kw)
geom, out = Path(sys.argv[1]), Path(sys.argv[2])
z = np.load(geom / "asm-v5.npz")
V, F, fp = z["V"], z["F"].reshape(-1, 3), z["face_part"]
names = [str(n) for n in z["part_names"]]
hp = out.parent / (out.name + "_head.npz")
np.savez(hp, V=V, F=F[fp == names.index("head")])
tgt = [0.0, -0.15, 1.535]
views = [{"name": "nose_side", "target": tgt, "dir": [-1, 0, 0], "dist": 3, "ortho_scale": 0.09}, {"name": "nose_front", "target": tgt, "dir": [0, -1, 0], "dist": 3, "ortho_scale": 0.09},
         {"name": "nose_below", "target": tgt, "dir": [0, -0.5, -1], "dist": 3, "ortho_scale": 0.09}, {"name": "head_front", "target": [0, 0, 1.62], "dir": [0, -1, 0], "dist": 3, "ortho_scale": 0.5},
         {"name": "head_side", "target": [0, 0, 1.62], "dir": [-1, 0, 0], "dist": 3, "ortho_scale": 0.5}]
sp = out.parent / (out.name + "_spec.json")
sp.write_text(json.dumps({"out": str(out), "res": [800, 800], "objects": [{"npz": str(hp), "name": "head", "color": [0.82, 0.82, 0.84]}], "views": views}))
r = _run_blender([r"C:\Tools\Blender\4.5.12\blender.exe", "-b", "--factory-startup", "--python-exit-code", "1", "--python", "tools/phase/render_npz.py", "--", str(sp)], capture_output=True, text=True)
print("RENDERED" in r.stdout, r.stdout[-100:])
