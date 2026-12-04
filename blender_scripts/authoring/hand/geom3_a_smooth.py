"""geom3 candidate A: HAND CONTOUR SMOOTHING (writes a candidate blend COPY).

Stage args (after --): --blend <src.blend> --regions <regions-v2.json> --out-blend <new.blend>
    --report <json> [--filt 2 --sigma 45 --upd 25 --cap 1.5]

WHAT CHANGES. Only the surface positions of HAND SKIN vertices (every mesh polygon
labelled to one side by regions-v2 within 0.26 m of that Hand head: fingers, webs, palm,
back of hand) by feature-preserving normal filtering + vertex update (Sun et al. 2007),
volume restored to zero net change, per-vertex displacement soft-clamped to --cap mm.

PINNED (never move): the hand-skin boundary (the wrist seam to the frozen forearm/cuff), the WEB
regions between the fingers (deformation crotches; a first run moved them and their rest edges
collapsed to 0.8 mm, blowing the posed stretch ratio up to 6.7),
fingertip caps and nails (Distal bone parameter >= 0.55), and joint bands (within 3.5 mm
of any digit joint plane); the boundary ramps in over 3 graph rings.

NOT CHANGED: topology, UVs, weights, materials, vertex groups, every bone, every vertex
outside the touched set (proved per vertex in the report; nothing is saved if the proof
fails).  A per-vertex line search keeps every incident hand edge within 0.85..1.15 of its length, and a
crossing guard halves the displacement of any vertex that would create a triangle crossing (rest,
custom Fist, each finger alone) that the source does not already have.  Every shape key moves with its vertex (delta to Basis unchanged).
"""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
import numpy as np  # noqa: E402

from blender_scripts.authoring.hand import geom3_lib as G  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--blend", required=True)
ap.add_argument("--regions", required=True)
ap.add_argument("--out-blend", required=True)
ap.add_argument("--report", required=True)
ap.add_argument("--filt", type=int, default=2)
ap.add_argument("--sigma", type=float, default=45.0)
ap.add_argument("--upd", type=int, default=25)
ap.add_argument("--cap", type=float, default=1.5)
a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])

c = G.Ctx(a.blend, a.regions)
nbr = G.hand_adjacency(c)
w, why = G.smoothing_weights(c, nbr)
old = c.co.copy()
before = G.measure_summary(c)
V0 = G.signed_volume(c, old)
co = G.normal_filter_update(c, w, a.filt, a.sigma, a.upd, a.cap)
for _ in range(3):
    co, t = G.restore_volume(c, co, w)
co = G.limit_edge_change(c, nbr, old, co, w)
co, guard_hist = G.crossing_guard(c, nbr, old, co, w)
co = G.limit_edge_change(c, nbr, old, co, w)
touched = [v for v in w if w[v] > 0 and np.abs(co[v] - old[v]).max() > 0]
new_co = old.copy()
new_co[touched] = co[touched]
dev = G.surface_deviation(c, new_co, touched)
vn0 = G.vertex_normals(c, old)
sd = ((new_co - old) * vn0).sum(axis=1) * 1000
rest_dih_before = before["rest_dihedral"]
params = {"algorithm": "normal-filter+vertex-update (Sun 2007) + volume restore", "filt_iters": a.filt,
          "sigma_deg": a.sigma, "update_iters": a.upd, "cap_mm": a.cap,
          "pinned": {k: len(v) for k, v in why.items()}, "movable_vertices": sum(1 for v in w if w[v] > 0),
          "hand_skin_vertices": int(len(c.hv)), "hand_skin_triangles": int(len(c.tris)),
          "crossing_guard_history": guard_hist, "surface_deviation_mm": dev,
          "mean_signed_normal_shift_mm": round(float(sd[touched].mean()), 4),
          "enclosed_volume_change_mm3": round((G.signed_volume(c, new_co) - V0) * 1e9, 1)}


def after(cc):
    m = G.measure_summary(cc)
    m["triangle_quality"] = G.tri_quality(cc, cc.co)
    m["battery"] = G.battery(cc)
    return m


before["triangle_quality"] = G.tri_quality(c, old)
before["battery"] = G.battery(c)
rep, bad = G.commit_candidate(
    c, new_co, touched, a.out_blend, a.report, "hand geom3_a_smooth", params, before, after,
    a.blend, "blender_scripts/authoring/hand/geom3_a_smooth.py",
    "hand contour smoothing; freeze proof = per-vertex diff outside the touched set", c.regions["content_sha256"])
print("G3A " + str({"violations": bad, "touched": len(touched), "max_disp_mm": rep["max_vertex_displacement_mm"],
                    "haus": dev["hausdorff_mm"],
                    "frac25": [before["rest_dihedral"]["frac_gt25"], rep["after"]["rest_dihedral"]["frac_gt25"]]}))
if bad:
    sys.exit(3)
