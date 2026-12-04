"""SINGLE BLENDER WRITER: clear the RESIDUAL penetration of a torso garment's inner wall into the approved body after the declared body region has been applied.

    blender -b <blend> --python blender_scripts/authoring/lordz_garment_residual_fit.py -- <spec.json> <out.blend>

spec: {"garments": [...], "centre": [x,y,z], "clearance_m": 0.0004, "radius_m": 0.014, "max_push_m": 0.012, "passes": 4}

Where the approved body is simply bulkier than the Meshy body the cloth was authored on (a few lateral / shoulder spots), the faithful garment sits a few millimetres inside the skin even after the old clothing volume was removed.  The garment is lifted there, and only there:
every inner-wall vertex that is inside the body (signed distance along the nearest outward-facing body face, limbs excluded as in the census) defines a need; the need is spread over the garment's own vertices with a smooth kernel of `radius_m` (so the lift is a soft swelling, never a dimple per vertex) and applied
radially away from the torso centre (a monotone map: the solid cannot fold).  Repeated until nothing penetrates or `passes` is reached.  Body, hands, armature and other objects are untouched; the source blend is never written."""
import json
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
OUT = sys.argv[sys.argv.index("--") + 2]
C = Vector(SPEC["centre"])
CLR = SPEC.get("clearance_m", 0.0004)
RAD = SPEC.get("radius_m", 0.014)
MAXP = SPEC.get("max_push_m", 0.012)
PASSES = SPEC.get("passes", 4)
LIMB_KEYS = ("Arm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little")

body = bpy.data.objects["Beeruz_Body"]
me_b = body.data
me_b.calc_loop_triangles()
bv = [body.matrix_world @ v.co for v in me_b.vertices]
limb_idx = {g.index for g in body.vertex_groups if any(k in g.name for k in LIMB_KEYS)}
vlimb = np.array([sum(gg.weight for gg in v.groups if gg.group in limb_idx) for v in me_b.vertices])
bvh_full = BVHTree.FromPolygons(bv, [tuple(t.vertices) for t in me_b.loop_triangles])


def body_bvh_for(Cg_, Ag_):
    """the approved body's outward-facing triangles for one garment: faces looking away from its reference (the torso centre point, or a ring garment's vertical axis line); limbs excluded.  The census measures penetration against the same set."""
    keep_ = []
    for t in me_b.loop_triangles:
        c3 = sum((bv[i] for i in t.vertices), Vector()) / 3
        ref = Cg_ + Ag_.normalized() * (c3 - Cg_).dot(Ag_.normalized()) if Ag_.length > 0 else Cg_
        if (c3 - ref).dot(body.matrix_world.to_3x3() @ t.normal) > 0.0 and vlimb[list(t.vertices)].mean() < 0.5:
            keep_.append(t)
    return BVHTree.FromPolygons(bv, [tuple(t.vertices) for t in keep_])


report = {}
for name in SPEC["garments"]:
    o = bpy.data.objects[name]
    me = o.data
    n = len(me.vertices)
    P = np.empty(n * 3)
    me.vertices.foreach_get("co", P)
    P = P.reshape(-1, 3)
    me.calc_loop_triangles()
    # inner-wall vertices: faces looking at the garment's reference (the torso centre point, or a vertical axis line for ring garments such as a belt)
    inner = set()
    Cg = Vector(SPEC.get("centres", {}).get(name, SPEC["centre"]))
    Ag = Vector(SPEC.get("axes", {}).get(name, (0, 0, 0)))
    bvh = body_bvh_for(Cg, Ag)
    polys = [tuple(p.vertices) for p in me.polygons]

    def classify_inner(Pc):
        """the inner wall for the CURRENT positions: faces looking at the reference (axis), or toward the nearest body surface (the census's own definition; rim faces of a bevelled edge).  Re-evaluated every pass: a lift changes which faces stand behind a body surface."""
        inner_ = set()
        for vs in polys:
            pts = [Vector(Pc[i]) for i in vs]
            c_ = sum(pts, Vector()) / len(pts)
            nrm = Vector()
            for k in range(len(pts)):
                a_, b_ = pts[k], pts[(k + 1) % len(pts)]
                nrm += Vector(((a_.y - b_.y) * (a_.z + b_.z), (a_.z - b_.z) * (a_.x + b_.x), (a_.x - b_.x) * (a_.y + b_.y)))
            if nrm.length < 1e-18:
                continue
            nrm.normalize()
            ref = Cg + Ag.normalized() * (c_ - Cg).dot(Ag.normalized()) if Ag.length > 0 else Cg
            if (c_ - ref).dot(nrm) < 0:
                inner_.update(vs)
            else:
                loc_, bn_, idx_, dist_ = bvh_full.find_nearest(c_)
                if loc_ is not None and (c_ - loc_).dot(nrm) < 0:
                    inner_.update(vs)
        return sorted(inner_)
    total = np.zeros(n)
    log = []
    RADG = SPEC.get("radii", {}).get(name, RAD)
    for _ in range(PASSES):
        inner = classify_inner(P)
        need = np.zeros(n)
        for vi in inner:
            p = Vector(P[vi])
            loc, nor, idx, dist = bvh.find_nearest(p)
            if loc is None:
                continue
            s = (p - loc).dot(nor)
            if s < CLR:
                need[vi] = min(MAXP, CLR - s)
        pen = need[inner]
        log.append({"inner_vertices_needing_lift": int((pen > 1e-6).sum()), "max_need_mm": float(pen.max() * 1000) if len(pen) else 0.0})
        if not (need > 1e-6).any():
            break
        if name in SPEC.get("cylindrical", []):
            # ring garment: the need is a FIELD over (azimuth, height): per-cell maximum, widened and smoothed (never a per-vertex dimple), then every vertex of that cell (inner and outer wall alike) moves radially by the same amount, so the wall thickness and the band's cross-section survive
            ax_ = np.array(Cg)
            ph = np.degrees(np.arctan2(P[:, 0] - ax_[0], -(P[:, 1] - ax_[1])))
            nphi_, dz_ = 240, 0.002
            z0_ = P[:, 2].min()
            nz_ = int((P[:, 2].max() - z0_) / dz_) + 1
            pi_ = np.mod(np.floor((ph + 180.0) / (360.0 / nphi_)).astype(int), nphi_)
            zi_ = np.clip(((P[:, 2] - z0_) / dz_).astype(int), 0, nz_ - 1)
            G = np.zeros((nphi_, nz_))
            np.maximum.at(G, (pi_, zi_), need)
            mcc = int(SPEC.get("min_cell_count", 1))
            if mcc > 1:
                # a cell is lifted only when several of its vertices need it: a lone vertex that meets a body triangle edge is not a reason to bulge the cloth over a whole neighbourhood
                cnt_ = np.zeros((nphi_, nz_))
                np.add.at(cnt_, (pi_, zi_), (need > 1e-6).astype(float))
                G[cnt_ < mcc] = 0.0
            w_ = int(SPEC.get("field_window", 4))
            # periodic in azimuth: pad by wrapping explicitly
            Gp = np.concatenate([G[-w_ * 2:], G, G[:w_ * 2]], axis=0)
            Gp = np.pad(Gp, ((0, 0), (w_ * 2, w_ * 2)), mode="edge")
            def maxf(A, k):
                B = A.copy()
                for dx in range(-k, k + 1):
                    for dy in range(-k, k + 1):
                        B = np.maximum(B, np.roll(np.roll(A, dx, 0), dy, 1))
                return B
            Gp = maxf(Gp, w_)
            kx = np.exp(-0.5 * (np.arange(-3 * w_, 3 * w_ + 1) / (w_ / 1.5)) ** 2)
            kx /= kx.sum()
            for ax_i in (0, 1):
                Gp = np.apply_along_axis(lambda v: np.convolve(np.pad(v, (3 * w_, 3 * w_), mode="edge"), kx, mode="valid"), ax_i, Gp)
            Gp = Gp[:, w_ * 2:-w_ * 2]
            G = Gp[w_ * 2:-w_ * 2] * float(SPEC.get("field_gain", 1.15))
            # sampled BILINEARLY (continuous in azimuth and height): a stepped field would lift neighbouring rows of the bevelled rim by different amounts and crease it
            fa = (ph + 180.0) / (360.0 / nphi_) - 0.5
            fz = (P[:, 2] - z0_) / dz_ - 0.5
            ia = np.floor(fa).astype(int)
            ta = fa - ia
            iz = np.clip(np.floor(fz).astype(int), 0, nz_ - 2)
            tz = np.clip(fz - iz, 0.0, 1.0)
            ia0, ia1 = np.mod(ia, nphi_), np.mod(ia + 1, nphi_)
            d = (G[ia0, iz] * (1 - ta) * (1 - tz) + G[ia1, iz] * ta * (1 - tz) + G[ia0, iz + 1] * (1 - ta) * tz + G[ia1, iz + 1] * ta * tz)
        else:
            kd = KDTree(n)
            for i in range(n):
                kd.insert(Vector(P[i]), i)
            kd.balance()
            d = np.zeros(n)
            for i in range(n):
                for (co, j, dist) in kd.find_range(Vector(P[i]), RADG):
                    if need[j] > 0:
                        w = 1.0 - (dist / RADG) ** 2
                        d[i] = max(d[i], need[j] * w)
            d = np.maximum(d, need)
        ref_pts = np.array(Cg) + (np.outer((P - np.array(Cg)) @ np.array(Ag.normalized()), np.array(Ag.normalized())) if Ag.length > 0 else 0.0)
        dirs = P - ref_pts
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-9)
        capm = SPEC.get("max_total_lift_m", {}).get(name)
        if capm is not None:
            d = np.minimum(d, np.maximum(capm - total, 0.0))              # the total lift of any vertex is bounded: what the lift cannot clear stays measured penetration (never an ever-growing bulge)
        P = P + dirs * d[:, None]
        total += d
    me.vertices.foreach_set("co", P.ravel())
    me.update()
    report[name] = {"passes": log, "lifted_vertices": int((total > 1e-6).sum()), "max_lift_mm": float(total.max() * 1000), "p99_lift_mm_over_lifted": float(np.percentile(total[total > 1e-6] * 1000, 99)) if (total > 1e-6).any() else 0.0}
bpy.ops.wm.save_as_mainfile(filepath=OUT, copy=True, relative_remap=False)
_sr_stage_report.write_stage_report(_SRPath(OUT), stage='lordz_garment_residual_fit')
json.dump(report, open(OUT + ".residual-fit.json", "w"), indent=1)
print("RESIDUAL FIT WRITTEN", OUT, json.dumps(report)[:500])
