"""Shared machinery for the elbow-fix lane (optimiser / build / verify). Import from a Blender stage script.

  init(blend)            opens the blend, builds Rig + per-side ROI + neutral crossing sets
  rig.pose_authored / rig.pose_unity     -> bone skinning matrices for a posed armature
  rig.skin(W, mats, idx) numpy LBS (Blender-normalised); validated to <0.001 mm against the evaluated mesh
  metrics(side, P, Pbase)                new crossings vs neutral, length, folds, strain, deviation, cone volume
  ramp_weights(side, params)             the spatial-support elbow weight law (see there)
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import bpy
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

REPO = Path(r"C:\Projects\vrchat-avatar-factory")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from blender_scripts.qa import arm_deformation_board as B
from blender_scripts.qa import unity_pose_replay as R
from blender_scripts.qa import elbow_cause_probe as ECP

ROI_MM = 140.0
MIN_LEN_MM = 0.01
BAND_MM = 125.0
UNITY_TRANSFORMS = REPO / "builds/_avatar/lord-z-arm-v4/motion-probe-report-pose-transforms.json"
ANGLES = (30, 45, 60, 75, 90, 105, 120)
NBIN = 8                        # angular bins around the limb for the spatial-support fields

rig = None
ROI = {}
POSES = []                      # (family, label, subject side or None, mats)


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


class Rig:
    def __init__(self, blend):
        bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
        self.arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
        self.body = bpy.data.objects["Beeruz_Body"]
        self.Aw = np.array(self.arm.matrix_world)
        self.Ainv = np.linalg.inv(self.Aw)
        me = self.body.data
        Mw = np.array(self.body.matrix_world)
        n = len(me.vertices)
        co = np.empty(n * 3); me.vertices.foreach_get("co", co)
        self.rest = co.reshape(-1, 3) @ Mw[:3, :3].T + Mw[:3, 3]
        self.gnames = [g.name for g in self.body.vertex_groups]
        self.gidx = {g.name: g.index for g in self.body.vertex_groups}
        W = np.zeros((n, len(self.gnames)))
        for v in me.vertices:
            for g in v.groups:
                W[v.index, g.group] = g.weight
        self.W0 = W
        me.calc_loop_triangles()
        self.tri = np.array([t.vertices[:] for t in me.loop_triangles])
        self.tri_poly = np.array([t.polygon_index for t in me.loop_triangles])
        self.polys = [tuple(p.vertices) for p in me.polygons]
        self.nv = n
        self.shape_keys = [k.name for k in me.shape_keys.key_blocks] if me.shape_keys else []
        self.sides = {}
        for side in ("Left", "Right"):
            names = B._bone_names(self.arm, side)
            axes = B._derive_axes(self.arm, side, names)
            sh, el, wr = self.bw(names["upper"]), self.bw(names["lower"]), self.bw(names["hand"])
            chord = wr - sh; L = float(np.linalg.norm(chord)); d = chord / L
            flex_w = self.Aw[:3, :3] @ np.array(axes["flex_axis"])
            m = np.cross(flex_w, wr - el); m -= d * (m @ d); m /= np.linalg.norm(m)
            self.sides[side] = dict(names=names, axes=axes, sh=sh, el=el, wr=wr, d=d, m=m, l=np.cross(d, m), L=L,
                                    s_el=float((el - sh) @ d) * 1000)

    def bw(self, name, tail=False):
        b = self.arm.data.bones[name]
        return (self.Aw @ np.append(np.array(b.tail_local if tail else b.head_local), 1.0))[:3]

    def clear_pose(self):
        for pb in self.arm.pose.bones:
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Quaternion((1, 0, 0, 0)); pb.location = (0, 0, 0); pb.scale = (1, 1, 1)
        bpy.context.view_layer.update()

    def bone_mats(self):
        out = {}
        for pb in self.arm.pose.bones:
            out[pb.name] = self.Aw @ np.array(pb.matrix) @ np.linalg.inv(np.array(pb.bone.matrix_local)) @ self.Ainv
        return out

    def pose_authored(self, side, deg):
        self.clear_pose()
        S = self.sides[side]
        bn = S["names"]["lower"]
        rest_m = self.arm.data.bones[bn].matrix_local.to_3x3()
        local = rest_m.inverted() @ Vector(S["axes"]["flex_axis"])
        pb = self.arm.pose.bones[bn]
        pb.rotation_quaternion = pb.rotation_quaternion @ Quaternion(local.normalized(), math.radians(deg))
        bpy.context.view_layer.update()
        return self.bone_mats()

    def setup_unity(self):
        doc = json.loads(UNITY_TRANSFORMS.read_text(encoding="utf-8"))
        names = [b["name"] for b in doc["bones"]]
        rows_by = {}
        for p in doc["poses"]:
            rows_by[p.get("sweep") or p.get("source")] = np.asarray(p["transforms"], dtype=np.float64)
        present = [i for i, n in enumerate(names) if n in self.arm.data.bones]
        b_rest = np.array([self.bw(names[i]) for i in present])
        P, scl, t, res = R.fit_mapping(rows_by["rest"][present, :3], b_rest)
        self.u = dict(names=names, rows_by=rows_by, present=present, P=P, scl=scl, t=t, residual_max_mm=float(res.max()),
                      rest_rot={names[i]: R.quat_to_mat(rows_by["rest"][i, 3:]) for i in present},
                      b_rest_rot={names[i]: self.Aw[:3, :3] @ np.array(self.arm.data.bones[names[i]].matrix_local)[:3, :3] for i in present},
                      idx={n: i for i, n in enumerate(names)}, order=[])

        def visit(b):
            self.u["order"].append(b.name)
            for c in b.children:
                visit(c)
        for b in self.arm.data.bones:
            if b.parent is None:
                visit(b)

    def pose_unity(self, label):
        u = self.u; rows = u["rows_by"][label]
        for pb in self.arm.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        bpy.context.view_layer.update()
        for name in u["order"]:
            i = u["idx"].get(name)
            if i is None or name not in self.arm.pose.bones:
                continue
            D = u["P"] @ (R.quat_to_mat(rows[i, 3:]) @ u["rest_rot"][name].T) @ u["P"].T
            Rw = D @ u["b_rest_rot"][name]; Rw = Rw / np.linalg.norm(Rw, axis=0)
            Wm = np.eye(4); Wm[:3, :3] = Rw; Wm[:3, 3] = u["scl"] * (u["P"] @ rows[i, :3]) + u["t"]
            self.arm.pose.bones[name].matrix = Matrix((self.Ainv @ Wm).tolist())
            bpy.context.view_layer.update()
        return self.bone_mats()

    def skin(self, W, mats, idx, extra=None):
        cols = [c for c in range(W.shape[1]) if W[idx, c].any()]
        acc = np.zeros((len(idx), 3)); tot = np.zeros(len(idx))
        ph = np.append(self.rest[idx], np.ones((len(idx), 1)), 1)
        for c in cols:
            nm = self.gnames[c] if c < len(self.gnames) else "__H__"
            M = (extra or {}).get(nm)
            if M is None:
                M = mats.get(nm)
            if M is None:
                continue
            w = W[idx, c]
            acc += w[:, None] * (ph @ M.T)[:, :3]; tot += w
        return np.where(tot[:, None] > 1e-9, acc / np.maximum(tot, 1e-12)[:, None], self.rest[idx])


def init(blend, extra_unity=()):
    global rig
    rig = Rig(blend)
    rig.setup_unity()
    POSES.clear()
    for side in ("Left", "Right"):
        for deg in ANGLES:
            POSES.append(("authored", "flex%d.%s" % (deg, side), side, rig.pose_authored(side, deg)))
    for lab in ("angle.elbow_30", "angle.elbow_60", "angle.elbow_90", "angle.elbow_120") + tuple(extra_unity):
        POSES.append(("unity", lab, None, rig.pose_unity(lab)))
    rig.clear_pose()
    build_roi()
    return rig


def build_roi():
    ROI.clear()
    for side, S in rig.sides.items():
        dist = np.linalg.norm(rig.rest - S["el"], axis=1) * 1000
        vset = np.where(dist < ROI_MM)[0]
        inroi = np.zeros(rig.nv, bool); inroi[vset] = True
        tri_keep = inroi[rig.tri].all(1)
        tri = rig.tri[tri_keep]; trp = rig.tri_poly[tri_keep]
        pl = sorted(set(trp.tolist()))
        along = (rig.rest - S["sh"]) @ S["d"]
        station = along * 1000 - S["s_el"]
        rel = rig.rest - S["sh"] - np.outer(along, S["d"])
        h = (rel @ S["m"]) * 1000
        lat = (rel @ S["l"]) * 1000
        c = np.clip((h + 30.0) / 60.0, -1.0, 1.0)
        phi = np.arctan2(lat, h + 30.0)
        r = dict(vset=vset, tri=tri, trp=trp, polys=pl, station=station, c=c, phi=phi, h=h, dist=dist)
        pos = {p: k for k, p in enumerate(pl)}
        ef = {}
        for p in pl:
            vs = rig.polys[p]
            for e in zip(vs, vs[1:] + vs[:1]):
                ef.setdefault(tuple(sorted(e)), []).append(pos[p])
        adj = {}
        for lst in ef.values():
            for a in lst:
                for b in lst:
                    if a != b:
                        adj.setdefault(a, set()).add(b)
        r["adj"] = {k: sorted(v) for k, v in adj.items()}
        r["pl_polys"] = [rig.polys[p] for p in pl]
        ROI[side] = r
        r["neutral_pairs"] = set(crossing_pairs(side, rig.rest))
        r["neutral_normals"] = face_normals(rig.rest, r["pl_polys"])
        r["neutral_fold"] = set(k for k in range(len(pl)) if k in r["adj"] and
                                r["neutral_normals"][k] @ sum(r["neutral_normals"][j] for j in r["adj"][k]) < 0)
        r["rest_area"] = face_areas(rig.rest, r["pl_polys"])
        r["cone_rest"] = patch_cone_volume(side, rig.rest)


def face_areas(P, polys):
    return np.array([0.5 * np.linalg.norm(np.cross(P[p[1]] - P[p[0]], P[p[2]] - P[p[0]])) +
                     (0.5 * np.linalg.norm(np.cross(P[p[2]] - P[p[0]], P[p[3]] - P[p[0]])) if len(p) == 4 else 0.0)
                     for p in polys])


def face_normals(P, polys):
    N = np.zeros((len(polys), 3))
    for k, p in enumerate(polys):
        n = np.cross(P[p[1]] - P[p[0]], P[p[2]] - P[p[0]])
        ln = np.linalg.norm(n); N[k] = n / ln if ln > 1e-15 else 0
    return N


def crossing_pairs(side, P):
    r = ROI[side]
    tri, trp = r["tri"], r["trp"]
    tree = BVHTree.FromPolygons([tuple(p) for p in P.tolist()], [tuple(t) for t in tri.tolist()], all_triangles=True)
    acc = {}
    for x, y in tree.overlap(tree):
        if x >= y:
            continue
        fa, fb = int(trp[x]), int(trp[y])
        if fa == fb or set(rig.polys[fa]) & set(rig.polys[fb]):
            continue
        L = ECP.tri_tri_segment(P[tri[x]], P[tri[y]]) * 1000.0
        if L < MIN_LEN_MM:
            continue
        k = (fa, fb) if fa < fb else (fb, fa)
        acc[k] = acc.get(k, 0.0) + L
    return acc


def patch_cone_volume(side, P):
    r = ROI[side]; el = rig.sides[side]["el"]
    tot = 0.0
    for p in r["pl_polys"]:
        a, b, c_ = P[p[0]] - el, P[p[1]] - el, P[p[2]] - el
        tot += np.dot(a, np.cross(b, c_)) / 6.0
        if len(p) == 4:
            tot += np.dot(a, np.cross(c_, P[p[3]] - el)) / 6.0
    return tot


def metrics(side, P, Pbase, want_pairs=False):
    r = ROI[side]
    pairs = crossing_pairs(side, P)
    new = {k: v for k, v in pairs.items() if k not in r["neutral_pairs"]}
    N = face_normals(P, r["pl_polys"])
    fold = [k for k in range(len(N)) if k in r["adj"] and N[k] @ sum(N[j] for j in r["adj"][k]) < 0 and k not in r["neutral_fold"]]
    ratio = face_areas(P, r["pl_polys"]) / np.maximum(r["rest_area"], 1e-12)
    vs = r["vset"]
    dv = np.linalg.norm(P[vs] - Pbase[vs], axis=1) * 1000
    outer = r["c"][vs] < -0.2
    st = r["station"]
    fst = {}
    def fs(f):
        if f not in fst:
            fst[f] = float(np.mean(st[list(rig.polys[f])]))
        return fst[f]
    seam = contact = mixed = 0
    for (fa, fb) in new:
        a, b = fs(fa), fs(fb)
        if max(abs(a), abs(b)) <= 60.0:
            seam += 1
        elif a * b < 0 and min(abs(a), abs(b)) > 60.0:
            contact += 1
        else:
            mixed += 1
    out = dict(seam=seam, mixed=mixed, contact=contact, new_pairs=len(new), length_mm=round(sum(new.values()), 2), folded=len(fold),
               min_area_ratio=round(float(ratio.min()), 3), max_area_ratio=round(float(ratio.max()), 3),
               dev_all_mm=round(float(dv.max()), 2), dev_outer_mm=round(float(dv[outer].max()) if outer.any() else 0.0, 2),
               cone_vol_ratio=round(patch_cone_volume(side, P) / r["cone_rest"], 3))
    if want_pairs:
        out["_pairs"] = new
    return out


def band_mask(side):
    r = ROI[side]; S = rig.sides[side]
    ui, li = rig.gidx[S["names"]["upper"]], rig.gidx[S["names"]["lower"]]
    pair = rig.W0[:, ui] + rig.W0[:, li]
    return (pair > 0.05) & (np.abs(r["station"]) <= BAND_MM) & (r["dist"] <= BAND_MM), ui, li, pair


def field(params, phi):
    """periodic piecewise-linear interpolation over NBIN angular knots (bin centres at k*2pi/NBIN)."""
    x = (phi % (2 * math.pi)) / (2 * math.pi) * NBIN
    k0 = np.floor(x).astype(int) % NBIN; k1 = (k0 + 1) % NBIN
    f = x - np.floor(x)
    p = np.asarray(params)
    return p[k0] * (1 - f) + p[k1] * f


def ramp_weights(side, hw_knots, sh_knots, base=None):
    """SPATIAL-SUPPORT ELBOW WEIGHT LAW. Inside the elbow band (|station| <= BAND_MM of the bone elbow, within BAND_MM
    of it) the pair mass P = UpperArm + LowerArm is re-split by t = smoothstep((station - sh(phi) + hw(phi)) /
    (2 hw(phi))): hw and sh are periodic fields over NBIN angular knots around the limb (phi = 0 inner/anterior).
    The change is faded to zero at the band edge (beta) and for vertices that are mostly not arm (gamma, from P), so
    the weights stay continuous with the untouched mesh:
        lower' = lower + beta*gamma*(P t - lower);   upper' = P - lower'   (pair mass and all other bones unchanged)."""
    r = ROI[side]
    mask, ui, li, pair = band_mask(side)
    W = (rig.W0 if base is None else base).copy()
    hw = field(hw_knots, r["phi"]); sh = field(sh_knots, r["phi"])
    t = smoothstep((r["station"] - sh + hw) / (2.0 * hw))
    beta = 1.0 - smoothstep((np.abs(r["station"]) - 0.6 * BAND_MM) / (0.4 * BAND_MM))
    gamma = smoothstep((pair - 0.15) / 0.5)
    lower0 = W[:, li]
    lower_new = lower0 + beta * gamma * (pair * t - lower0)
    W[mask, li] = lower_new[mask]
    W[mask, ui] = (pair - lower_new)[mask]
    return W, mask


def base_positions(mats, idx):
    return rig.skin(rig.W0, mats, idx)
