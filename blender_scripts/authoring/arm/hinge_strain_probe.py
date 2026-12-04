"""Read-only: where is the neutral-surface strain of a hinge candidate vs its base? --base A --cand B --out json"""
import json, sys
from pathlib import Path
import numpy as np
import bpy
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hinge_common as C
argv = sys.argv[sys.argv.index("--") + 1:]
A = {argv[i][2:]: argv[i + 1] for i in range(0, len(argv) - 1, 2)}
def load(p, names=("Beeruz_Body",)):
    bpy.ops.wm.open_mainfile(filepath=p, load_ui=False)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    body = bpy.data.objects["Beeruz_Body"]
    e = np.array([x.vertices[:] for x in body.data.edges])
    tri = body.data; tri.calc_loop_triangles(); t = np.array([x.vertices[:] for x in tri.loop_triangles])
    bones = {b.name: (np.array(b.head_local), np.array(b.tail_local)) for b in arm.data.bones}
    return C.mesh_co(body.data), e, t, bones
cb, e, t, bb = load(A["base"]); ca, e2, t2, ba = load(A["cand"])
assert (e == e2).all()
out = {}
for side in ("Left", "Right"):
    E = bb[side + "LowerArm"][0]; W = bb[side + "Hand"][0]; fd = C.unit(W - E)
    mid = (cb[e[:, 0]] + cb[e[:, 1]]) / 2
    st = (mid - E) @ fd * 1000
    lb = np.linalg.norm(cb[e[:, 0]] - cb[e[:, 1]], axis=1); la = np.linalg.norm(ca[e[:, 0]] - ca[e[:, 1]], axis=1)
    r = la / np.maximum(lb, 1e-9)
    rad = np.linalg.norm((mid - E) - np.outer((mid - E) @ fd, fd), axis=1)
    sel = ((mid[:, 0] > 0) == (side == "Left")) & (np.abs(r - 1) > 1e-6) & (rad < 0.2)
    bins = {}
    for s0 in range(-80, 160, 20):
        m = sel & (st >= s0) & (st < s0 + 20)
        if m.any():
            bins[str(s0)] = {"n": int(m.sum()), "min": round(float(r[m].min()), 3), "max": round(float(r[m].max()), 3), "p05": round(float(np.percentile(r[m], 5)), 3), "p95": round(float(np.percentile(r[m], 95)), 3)}
    worst = np.argsort(np.abs(r - 1) * sel)[-5:]
    out[side] = {"by_station_mm_from_elbow": bins, "worst_edges": [{"ratio": round(float(r[i]), 3), "station": round(float(st[i]), 1), "radius_mm": round(float(rad[i] * 1000), 1), "len_before_mm": round(float(lb[i] * 1000), 3)} for i in worst]}
Path(A["out"]).write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
