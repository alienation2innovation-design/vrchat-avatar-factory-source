"""geom3 A sweep (READ ONLY): smoothing strength vs displacement/volume/dihedral.
Stage args (after --): <blend> <regions.json> <out.json>"""
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
import numpy as np  # noqa: E402

from blender_scripts.authoring.hand import geom3_lib as G  # noqa: E402

blend, regions_p, out = sys.argv[sys.argv.index("--") + 1:][:3]
c = G.Ctx(blend, regions_p)
nbr = G.hand_adjacency(c)
w, why = G.smoothing_weights(c, nbr)
mv = [v for v in w if w[v] > 0]
res = {"hand_vertices": len(c.hv), "movable": len(mv),
       "pinned_reasons": {k: len(v) for k, v in why.items()},
       "full_weight": sum(1 for v in w if w[v] >= 1.0)}
res["base"] = c.dihedral_stats(c.co)
V0 = G.signed_volume(c, c.co)
vn0 = G.vertex_normals(c, c.co)
rows = []
def rec(label, co, params):
    d = np.linalg.norm(co - c.co, axis=1) * 1000
    st = c.dihedral_stats(co)
    dev = G.surface_deviation(c, co, mv)
    q = G.tri_quality(c, co)
    sd = ((co - c.co) * vn0).sum(axis=1) * 1000
    rows.append(dict(params, label=label, max_disp_mm=round(float(d.max()), 3),
                     p95_disp_mm=round(float(np.percentile(d[mv], 95)), 3),
                     hausdorff_mm=dev["hausdorff_mm"], dev_p95_mm=dev["p95_mm"],
                     mean_signed_normal_mm=round(float(sd[mv].mean()), 4),
                     dV_mm3=round((G.signed_volume(c, co) - V0) * 1e9, 1),
                     frac_gt25=st["frac_gt25"], frac_gt45=st["frac_gt45"], p95=st["pcts"]["95"], p90=st["pcts"]["90"],
                     mean_deg=st["mean_deg"], **q))
rec("taubin-full-2", G.taubin_normal(c, nbr, w, 0.5, -0.53, 2, "full"), {"mode": "taubin-full", "iters": 2})
rec("hc-0.7-0.5-2", G.hc_smooth(c, nbr, w, 2, 0.7, 0.5), {"mode": "hc", "iters": 2})
for fi, sg, cap in ((2, 45.0, 1.0), (2, 45.0, 1.5), (2, 45.0, 2.0), (2, 60.0, 1.5), (3, 45.0, 1.5), (4, 45.0, 1.5), (1, 45.0, 1.5)):
    co = G.normal_filter_update(c, w, fi, sg, 25, cap)
    co, t = G.restore_volume(c, co, w)
    co, t2 = G.restore_volume(c, co, w)
    rec(f"nf-f{fi}-s{int(sg)}-u25-c{cap}", co, {"mode": "normal-filter", "filt": fi, "sigma": sg, "upd": 25, "cap": cap, "vol_offset_mm": round((t + t2) * 1000, 4)})
res["base_quality"] = G.tri_quality(c, c.co)
res["rows"] = rows
G.write_lf_json(out, res)
for r in rows:
    print("ROW", json.dumps(r))
print("HEAD", json.dumps({k: res[k] for k in ("hand_vertices", "movable", "pinned_reasons",
                                              "full_weight", "base", "base_quality")}))
