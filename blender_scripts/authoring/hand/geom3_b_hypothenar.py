"""geom3 candidate B: HYPOTHENAR / LITTLE-FINGER REACH (writes a candidate blend COPY).

Stage args (after --): --blend <src.blend> --regions <regions-v2.json> --out-blend <new.blend>
    --report <json> --height <mm> [--radii 24,30] [--centre-f 95] [--nmin 0.15 --nfull 0.6] [--weights 1.0] [--web-rings 2]

WHAT CHANGES. The palmar skin of the hypothenar (the ulnar edge of the palm below the Little
knuckle, where the Little pad lands when the finger closes) is raised by up to --height mm
along the palm normal with a raised-cosine elliptical falloff (radii --radii, F x U, mm) centred
on the MEASURED contact patch (where the Little pad's nearest palm points are at proximal 105 deg
in the custom Fist recipe, mapped back to rest).  Only PALM-labelled hand-skin vertices whose rest
normal faces the palm side move (smoothstep gate nmin..nfull); the wrist seam (hand-skin boundary),
fingers, webs and the back of the hand are untouched.  Weights stay as authored (palm-owned).

WEIGHTS (--weights > 0).  MEASURED on 28fc7569: the hypothenar palm skin 45-60 mm proximal of the
Little MCP carries 27-47 % LeftLittleProximal / 6-8 % RingProximal weight, so when the Little
proximal joint flexes the skin under the pad is DRAGGED AWAY from the finger (the palm recoils by
~30 mm at 105 deg) and no amount of rest-space raise reaches it.  Inside the same elliptical support
and with the same falloff*gate t, the weight held by the four fingers' bones on those PALM-labelled
vertices is moved to the Hand bone (the palm owns its own skin): raw row sums are preserved exactly,
the Hand weight only rises, thumb bones are not touched, no other vertex's weights change.

NOT CHANGED: bones (head/tail/roll/matrix), UVs, topology, materials, every vertex outside the
touched set (proved per vertex; nothing saved if the proof fails).  Every shape key moves with its
vertex.
"""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402

from blender_scripts.authoring.hand import geom3_lib as G  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--blend", required=True)
ap.add_argument("--regions", required=True)
ap.add_argument("--out-blend", required=True)
ap.add_argument("--report", required=True)
ap.add_argument("--height", type=float, required=True)
ap.add_argument("--radii", default="24,30")
ap.add_argument("--weights", type=float, default=1.0, help="palm-owned weight strength 0..1 (0 = weights untouched)")
ap.add_argument("--centre-f", type=float, default=None, help="override the support centre along F (mm from the wrist); U comes from the measured contact")
ap.add_argument("--web-rings", type=int, default=2, help="taper: a palm vertex k graph rings from the webs/finger skin keeps smoothstep(k/web_rings) of the change")
ap.add_argument("--lo", type=float, default=0.0)
ap.add_argument("--hi", type=float, default=99.0)
ap.add_argument("--nmin", type=float, default=0.15)
ap.add_argument("--nfull", type=float, default=0.6)
a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
RF, RU = (float(x) for x in a.radii.split(","))

c = G.Ctx(a.blend, a.regions)
old = c.co.copy()


def contact_centre(side, angle=105):
    """Rest-space (F,U,N) mm of the mean of the 6 closest pad->palm points at Little `angle`."""
    F, U, N, wrist = G.palm_frame_np(c, side)
    c.pose(G.CUSTOM_FIST, overrides={(side, "Little"): (angle, 75, 45)})
    P = c.posed()
    tri = c.tris[c.target_tris(side, "Little")]
    bvh = BVHTree.FromPolygons([tuple(p) for p in P.tolist()], [tuple(t) for t in tri.tolist()],
                               all_triangles=True, epsilon=0.0)
    rows = []
    for v in c.pad_vertices(side, "Little"):
        loc, nrm, idx, dist = bvh.find_nearest(Vector(P[v]))
        t = tri[idx]
        A_, B_, C_ = P[t[0]], P[t[1]], P[t[2]]
        M = np.array([B_ - A_, C_ - A_]).T
        uv, *_ = np.linalg.lstsq(M, np.array(loc) - A_, rcond=None)
        rest = old[t[0]] + uv[0] * (old[t[1]] - old[t[0]]) + uv[1] * (old[t[2]] - old[t[0]])
        rows.append((dist, rest))
    rows.sort(key=lambda r: r[0])
    mean = np.mean([r[1] for r in rows[:6]], axis=0)
    d = (mean - wrist) * 1000
    c.pose()
    return (float(d @ F), float(d @ U), float(d @ N)), [round(r[0] * 1000, 2) for r in rows[:6]]


before = G.measure_summary(c)
new_co = old.copy()
touched, centres = set(), {}
weight_rows = {}
for side in G.SIDES:
    cen, gaps6 = contact_centre(side)
    if a.centre_f is not None:
        cen = (a.centre_f, cen[1], cen[2])
    centres[side] = {"centre_FUN_mm": [round(x, 2) for x in cen], "closest_gaps_mm": gaps6}
    co_s, info = G.hypothenar_bump(c, side, a.height, cen, (RF, RU), nmin=a.nmin, nfull=a.nfull, web_rings=a.web_rings)
    for v in info["ids"]:
        new_co[v] = co_s[v]
    touched.update(info["ids"])
    if a.weights > 0:
        field = G.hypothenar_field(c, side, cen, (RF, RU), nmin=a.nmin, nfull=a.nfull, web_rings=a.web_rings)
        rows = G.palm_owned_weights(c, side, field, a.weights)
        weight_rows.update(rows)
        touched.update(rows)
        centres[side]["weight_rows"] = len(rows)
        centres[side]["little_weight_before_after_max"] = [
            round(max([G.raw_row(c, v).get(f"{side}LittleProximal", 0.0) for v in rows] or [0.0]), 3),
            round(max([rows[v].get(f"{side}LittleProximal", 0.0) for v in rows] or [0.0]), 3)]
    centres[side]["moved_vertices"] = info["moved"]
    centres[side]["max_raise_mm"] = round(info["max_mm"], 3)
c.co = old.copy()
touched_l = sorted(touched)
nbr = G.hand_adjacency(c)
if a.lo > 0:
    new_co = G.limit_edge_change(c, nbr, old, new_co, {v: 1.0 for v in touched_l}, a.lo, a.hi)
edge_range = G.edge_ratio_range(c, nbr, old, new_co, touched_l)
vol_change = round((G.signed_volume(c, new_co) - G.signed_volume(c, old)) * 1e9, 1)
dev = G.surface_deviation(c, new_co, touched_l) if touched_l else {}


def recipe_report(cc):
    """Per side: Little gap/pen curve over proximal angle, first-contact angle, and the whole-hand
    crossings at the custom recipe (Little 130) and at the re-solved recipe (Little at first contact)."""
    out = {}
    for side in G.SIDES:
        curve = {}
        for ang in (90, 95, 100, 105, 110, 115, 120, 125, 130):
            cc.pose(G.CUSTOM_FIST, overrides={(side, "Little"): (ang, 75, 45)})
            P = cc.posed()
            g = cc.gaps(P, side, "Little")
            cx = cc.crossings(P, side=side)
            lit = {k: v for k, v in cx["max_pen_mm"].items() if "Little" in k}
            curve[ang] = {"gap_mm": g["min_gap_mm"], "tip_to_palm_mm": g["tip_point_to_palm_mm"],
                          "little_pairs": sum(v for k, v in cx["by_owner_pair"].items() if "Little" in k),
                          "little_pen_mm": lit, "all_pairs_side": cx["pairs"]}
        first = next((ang for ang in sorted(curve)
                      if curve[ang]["gap_mm"] <= 2.0 and max(curve[ang]["little_pen_mm"].values() or [0]) <= 1.0), None)
        out[side] = {"curve": curve, "first_contact_deg": first}
    return out


before_curve = recipe_report(c)
params = {"edge_bound": [a.lo, a.hi], "edge_ratio_range_touched": edge_range, "enclosed_volume_change_mm3": vol_change, "web_rings": a.web_rings, "weights_strength": a.weights, "height_mm": a.height, "radii_F_U_mm": [RF, RU], "gate_nmin_nfull": [a.nmin, a.nfull],
          "centres": centres, "surface_deviation_mm": dev, "before_little_curve": before_curve}


def after(cc):
    m = G.measure_summary(cc)
    m["little_curve"] = recipe_report(cc)
    # whole-hand crossings at the re-solved recipe (Little proximal at first contact, else 105)
    solved = {}
    for side in G.SIDES:
        ang = m["little_curve"][side]["first_contact_deg"] or 105
        cc.pose(G.CUSTOM_FIST, overrides={(side, "Little"): (ang, 75, 45)})
        P = cc.posed()
        cx = cc.crossings(P, side=side)
        solved[side] = {"little_proximal_deg": ang, "pairs": cx["pairs"], "by": cx["by_owner_pair"],
                        "max_pen_mm": cx["max_pen_mm"], "gaps": {f: cc.gaps(P, side, f) for f in G.FINGERS}}
    m["resolved_recipe"] = solved
    m["triangle_quality"] = G.tri_quality(cc, cc.co)
    m["battery"] = G.battery(cc)
    return m


before["triangle_quality"] = G.tri_quality(c, old)
before["battery"] = G.battery(c)
# base at its OWN contact recipe for the like-for-like crossing comparison
base_solved = {}
for side in G.SIDES:
    ang = before_curve[side]["first_contact_deg"] or 130
    c.pose(G.CUSTOM_FIST, overrides={(side, "Little"): (ang, 75, 45)})
    P = c.posed()
    cx = c.crossings(P, side=side)
    base_solved[side] = {"little_proximal_deg": ang, "pairs": cx["pairs"], "by": cx["by_owner_pair"], "max_pen_mm": cx["max_pen_mm"]}
before["resolved_recipe"] = base_solved
rep, bad = G.commit_candidate(
    c, new_co, touched_l, a.out_blend, a.report, "hand geom3_b_hypothenar", params, before, after,
    a.blend, "blender_scripts/authoring/hand/geom3_b_hypothenar.py",
    "hypothenar raise so the Little pad meets the palm; freeze proof = per-vertex diff outside the touched set",
    c.regions["content_sha256"], weight_rows=weight_rows or None)
print("G3B " + str({"violations": bad, "touched": len(touched_l), "max_disp_mm": rep["max_vertex_displacement_mm"],
                    "contact_deg": {s: rep["after"]["little_curve"][s]["first_contact_deg"] for s in G.SIDES},
                    "base_contact_deg": {s: before_curve[s]["first_contact_deg"] for s in G.SIDES}}))
if bad:
    sys.exit(3)
