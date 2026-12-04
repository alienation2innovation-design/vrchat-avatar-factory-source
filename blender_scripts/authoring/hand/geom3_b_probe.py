"""geom3 B probe (READ ONLY): where the Little pad lands on the palm and what palm
vertices are there.  Stage args (after --): <blend> <regions.json> <out.json>"""
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402

from blender_scripts.authoring.hand import geom3_lib as G  # noqa: E402
from blender_scripts.authoring.hand.hr_thumb_probe import records  # noqa: E402
from factory.motion import hand as hand_mod  # noqa: E402

blend, regions_p, out = sys.argv[sys.argv.index("--") + 1:][:3]
c = G.Ctx(blend, regions_p)
res = {}
for side in G.SIDES:
    fr = hand_mod.palm_frame(records(c.arm, side))
    F, S, N = (np.array(fr[k], float) for k in ("F", "S", "N"))
    wrist = np.array(fr["wrist"], float)

    def fsn(p):
        d = (np.asarray(p) - wrist) * 1000
        return [round(float(d @ F), 1), round(float(d @ S), 1), round(float(d @ N), 1)]
    lk = c.bone[f"{side}LittleProximal"][0]
    res[f"{side}:frame_origin_wrist_mm"] = (wrist * 1000).round(1).tolist()
    res[f"{side}:little_knuckle_FSN"] = fsn(lk)
    res[f"{side}:index_knuckle_FSN"] = fsn(c.bone[f"{side}IndexProximal"][0])
    res[f"{side}:S_sign_toward_little"] = 1 if fsn(lk)[1] > fsn(c.bone[f'{side}IndexProximal'][0])[1] else -1
    palm = [v for v in c.hv if c.labels[int(v)] == f"PALM:{side}"]
    res[f"{side}:palm_verts_FSN"] = {int(v): fsn(c.co[int(v)]) for v in palm}
    # contact map at Little 105
    c.pose(G.CUSTOM_FIST, overrides={(side, "Little"): (105, 75, 45)})
    P = c.posed()
    m = c.target_tris(side, "Little")
    tri = c.tris[m]
    bvh = BVHTree.FromPolygons([tuple(p) for p in P.tolist()], [tuple(t) for t in tri.tolist()], all_triangles=True, epsilon=0.0)
    rows = []
    for v in c.pad_vertices(side, "Little"):
        loc, nrm, idx, dist = bvh.find_nearest(Vector(P[v]))
        t = tri[idx]
        A, B, C_ = P[t[0]], P[t[1]], P[t[2]]
        # barycentric of loc on the posed tri, applied to the rest tri
        M = np.array([B - A, C_ - A]).T
        uv, *_ = np.linalg.lstsq(M, np.array(loc) - A, rcond=None)
        rest = c.co[t[0]] + uv[0] * (c.co[t[1]] - c.co[t[0]]) + uv[1] * (c.co[t[2]] - c.co[t[0]])
        rows.append({"pad_v": int(v), "gap_mm": round(dist * 1000, 2), "rest_FSN": fsn(rest), "pad_rest_FSN": fsn(c.co[v]),
                     "tri_verts": [int(x) for x in t]})
    rows.sort(key=lambda r: r["gap_mm"])
    res[f"{side}:contact_closest"] = rows[:12]
    res[f"{side}:posed_Little_tip_FSN"] = fsn(np.array(c.arm.pose.bones[f"{side}LittleDistal"].tail))
G.write_lf_json(out, res)
for side in G.SIDES:
    print("P2", side, "little knuckle FSN", res[f"{side}:little_knuckle_FSN"], "index knuckle", res[f"{side}:index_knuckle_FSN"])
    print("P2", side, "closest", [(r["gap_mm"], r["rest_FSN"]) for r in res[f"{side}:contact_closest"][:6]])
    print("P2", side, "palm verts", len(res[f"{side}:palm_verts_FSN"]))
