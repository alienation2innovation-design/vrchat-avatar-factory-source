"""Which operation inside the tail-rim stage moves the T5-worst rim vertices of m14 away from the fitted source (diagnostic, local, no replay).  Starts from m14's own retopologised shell after the clearance field (exactly the input of the tail_rim stage)
and measures, for the rim vertices, each operation's contribution: band hold only, + rolled edge (1.8 mm bead), + curve smoothing, + harmonic spread/guard (the stage as run).  Reports displacement from the pre-stage shell, its components along the body
normal (clearance) and in the surface plane, and the distance to the fitted source after each variant (the T5 quantity).
python -B m14_tail_rim_decompose.py M14.pkl OUT.json"""
import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import intent_plan as IP, s6t_run as T, s2_garment_derive as D, surface_distance as SD, clearance as CL    # noqa: E402

rep = json.loads((REPO / "docs/r14/evidence/f4/support-trace/full-replay-m14.json").read_text())
P = rep["parameters"]
arts = pickle.loads(Path(sys.argv[1]).read_bytes())
b = np.load("C:/s/z1/lod-z2.npz", allow_pickle=True)
BV, BF = b["V"].astype(float), b["F"].astype(np.int64)
D.install_robust_sign()
parts = T.body_parts()


def load(name):
    a = np.load(io.BytesIO(arts[name]))
    return a["V"].astype(float), a["F"].astype(np.int64)


loV, loF = load("trousers.prefit.npz")
fV, fF = load("trousers.fitted_source.npz")
law = dict(P["hybrid"]["post_fit_law"])
V1, _ = T.clearance_repair_field(loV, np.arange(len(loV)), BV, BF, law, clear_target_mm=float(law["target_mm"]))
mdb = SD.MeshDistance(BV, BF)
mdf = SD.MeshDistance(fV, fF)
band = (float(law["band_mm"][0]), float(law["band_mm"][1]), float(law["band_margin_mm"]))
within = 0.12
nrm = CL.vertex_normals(BV, BF, smooth=1)
smp = D.surface_samples(BV, BF, per_face=4)
from scipy.spatial import cKDTree
tree = cKDTree(smp)
X_full, rim_full = T.tail_rim_smooth(V1, loF, BV, BF, parts, law, within_m=within)
loop = np.asarray(rim_full["loop_index_vertices"], np.int64)
notch = np.asarray(rim_full["notch_index_vertices"], np.int64)
variants = {}
variants["hold_only(no roll,no smooth)"] = T.tail_rim(V1, loF, BV, BF, parts, roll_mm=0.0, within_m=within, band=band)[0]
variants["hold+roll(1.8mm bead)"] = T.tail_rim(V1, loF, BV, BF, parts, within_m=within, band=band)[0]
variants["stage as run (hold+roll+smooth+spread+guard)"] = X_full


def comp(X, idx):
    d = X[idx] - V1[idx]
    _, j = tree.query(V1[idx])
    n = V1[idx] - smp[j]
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
    dn = (d * n).sum(1)
    dt = np.linalg.norm(d - dn[:, None] * n, axis=1)
    return dn * 1000, dt * 1000, np.linalg.norm(d, axis=1) * 1000


out = {"rim_loop_vertices": int(len(loop)), "notch_vertices": int(len(notch))}
dv_full = mdf.distance(X_full[loop]) * 1000
worst = loop[np.argsort(-dv_full)[:8]]
out["worst_rim_vertices_by_distance_to_fitted_after_stage"] = [int(v) for v in worst]
for tag, X in variants.items():
    dn, dt, dm = comp(X, loop)
    df = mdf.distance(X[loop]) * 1000
    cl = mdb.distance(X[loop]) * 1000
    pos = {int(v): k for k, v in enumerate(loop)}
    out[tag] = {"rim_move_mm": {"max": round(float(dm.max()), 2), "p95": round(float(np.percentile(dm, 95)), 2)}, "rim_normal_move_mm_absmax": round(float(np.abs(dn).max()), 2), "rim_in_plane_move_mm_max": round(float(dt.max()), 2),
                "rim_dist_to_fitted_mm": {"max": round(float(df.max()), 2), "over_4mm": int((df > 4).sum()), "over_3mm": int((df > 3).sum())}, "rim_clearance_mm": [round(float(cl.min()), 2), round(float(cl.max()), 2)],
                "worst": {str(int(v)): {"move": round(float(dm[pos[int(v)]]), 2), "normal": round(float(dn[pos[int(v)]]), 2), "in_plane": round(float(dt[pos[int(v)]]), 2), "dist_fitted": round(float(df[pos[int(v)]]), 2)} for v in worst[:5]}}
    sm = np.linalg.norm(X - V1, axis=1) * 1000
    out[tag]["surface_move_over_3mm_vertices"] = int((sm > 3).sum())
    out[tag]["surface_dist_to_fitted_over_4mm_all_vertices"] = int((mdf.distance(X) * 1000 > 4).sum())
# what the clearance requirement alone demands of the rim vertices (distance to reach the band from the clearance-field shell)
c0 = mdb.distance(V1[loop]) * 1000
out["clearance_field_shell_rim_clearance_mm"] = [round(float(c0.min()), 2), round(float(c0.max()), 2)]
out["rim_out_of_band_before_stage"] = int(((c0 < 2.0) | (c0 > 3.5)).sum())
out["required_normal_move_mm_max"] = round(float(np.maximum(0, np.maximum(2.2 - c0, c0 - 3.3)).max()), 2)
Path(sys.argv[2]).write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
print(json.dumps(out, indent=1, default=float))
