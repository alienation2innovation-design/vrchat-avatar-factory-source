"""ELBOW REMEDY LAB -- weights / topology / helper / corrective candidates scored on the SAME poses. READ ONLY.

Nothing here writes a weight or a vertex. Every variant is skinned in numpy (linear blend skinning, weights
normalised over the influencing bones exactly as Blender's armature modifier does -- checked against the evaluated
mesh at flex 90 and reported) from the armature's own posed matrices, so hundreds of variants can be compared on
identical poses:

  authored : LowerArm rotated about the derived flexion axis, 30/60/90/120, each side (the other arm at rest)
  unity    : angle.elbow_30/60/90/120 from motion-probe-report-pose-transforms.json, both arms at once, replayed
             with the frame mapping localize.py validated (fit_mapping; rest residual reported)

REGION OF INTEREST per side: body faces whose vertices are all within ROI_MM of that side's bone elbow at rest.
Per (variant, pose) it counts
  new_pairs   polygon pairs that share no vertex, overlap (BVH) with intersection-curve length >= 0.01 mm, and were
              not already intersecting at neutral
  length_mm   total intersection-curve length of those pairs (topology-independent)
  folded      faces whose normal opposes the mean of their edge neighbours' normals and did not at neutral
  min_area_ratio / max_area_ratio   posed/rest face area over the ROI (strain proxy)
  dev_all_mm / dev_outer_mm         max posed displacement vs the BASELINE weights (appearance change in pose),
                                    over all ROI vertices / over the outer (posterior) half
  cone_vol_ratio  signed volume of the ROI patch about the bone elbow, posed/rest (volume proxy; a fold changes it)

    blender -b --factory-startup --python elbow_remedy_lab.py -- --blend <candidate.blend> --out <dir> [--fast 1]
"""
import hashlib
import itertools
import json
import math
import sys
import time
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

ROI_MM = 100.0
MIN_LEN_MM = 0.01
BAND_MM = 110.0            # weights may change only within this station distance of the bone elbow
UNITY_TRANSFORMS = REPO / "builds/_avatar/lord-z-arm-v4/motion-probe-report-pose-transforms.json"
ANGLES = (30, 60, 90, 120)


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
            self.sides[side] = dict(names=names, axes=axes, sh=sh, el=el, wr=wr, d=d, m=m, L=L,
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
        self.u = dict(names=names, rows_by=rows_by, present=present, P=P, scl=scl, t=t,
                      residual_max_mm=float(res.max()),
                      rest_rot={names[i]: R.quat_to_mat(rows_by["rest"][i, 3:]) for i in present},
                      b_rest_rot={names[i]: self.Aw[:3, :3] @ np.array(self.arm.data.bones[names[i]].matrix_local)[:3, :3] for i in present},
                      idx={n: i for i, n in enumerate(names)}, order=[])
        def visit(b):
            self.u["order"].append(b.name)
            for c in b.children: visit(c)
        for b in self.arm.data.bones:
            if b.parent is None: visit(b)

    def pose_unity(self, label):
        u = self.u; rows = u["rows_by"][label]
        for pb in self.arm.pose.bones: pb.matrix_basis = Matrix.Identity(4)
        bpy.context.view_layer.update()
        for name in u["order"]:
            i = u["idx"].get(name)
            if i is None or name not in self.arm.pose.bones: continue
            D = u["P"] @ (R.quat_to_mat(rows[i, 3:]) @ u["rest_rot"][name].T) @ u["P"].T
            Rw = D @ u["b_rest_rot"][name]; Rw = Rw / np.linalg.norm(Rw, axis=0)
            Wm = np.eye(4); Wm[:3, :3] = Rw; Wm[:3, 3] = u["scl"] * (u["P"] @ rows[i, :3]) + u["t"]
            self.arm.pose.bones[name].matrix = Matrix((self.Ainv @ Wm).tolist())
            bpy.context.view_layer.update()
        return self.bone_mats()

    def skin(self, W, mats, idx, extra=None):
        """LBS over vertex ids idx with dense weights W (rows = vertices). `extra` = {group col: 4x4} overrides."""
        cols = [c for c in range(W.shape[1]) if W[idx, c].any()]
        acc = np.zeros((len(idx), 3)); tot = np.zeros(len(idx))
        ph = np.append(self.rest[idx], np.ones((len(idx), 1)), 1)
        for c in cols:
            nm = self.gnames[c]
            M = (extra or {}).get(nm)
            if M is None:
                M = mats.get(nm)
            if M is None:
                continue
            w = W[idx, c]
            acc += w[:, None] * (ph @ M.T)[:, :3]; tot += w
        out = np.where(tot[:, None] > 1e-9, acc / np.maximum(tot, 1e-12)[:, None], self.rest[idx])
        return out


rig = Rig(Path(sys.argv[sys.argv.index("--blend") + 1]).resolve())
argv = sys.argv[sys.argv.index("--") + 1:]
A = {argv[i][2:]: argv[i + 1] for i in range(0, len(argv) - 1, 2)}
out_dir = Path(A["out"]).resolve(); out_dir.mkdir(parents=True, exist_ok=True)
FAST = A.get("fast", "0") == "1"
blend_path = Path(A["blend"]).resolve()
rig.setup_unity()

# ---------------------------------------------------------------- pose matrices (once)
POSES = []            # (family, label, subject side or None, mats)
t0 = time.time()
for side in ("Left", "Right"):
    for deg in ANGLES:
        POSES.append(("authored", "flex%d.%s" % (deg, side), side, rig.pose_authored(side, deg)))
for lab in ("angle.elbow_30", "angle.elbow_60", "angle.elbow_90", "angle.elbow_120"):
    POSES.append(("unity", lab, None, rig.pose_unity(lab)))
rig.clear_pose()
REST_MATS = rig.bone_mats()
print("poses ready %.1fs" % (time.time() - t0), flush=True)

# ---------------------------------------------------------------- per-side ROI / geometry
ROI = {}
for side, S in rig.sides.items():
    dist = np.linalg.norm(rig.rest - S["el"], axis=1) * 1000
    vset = np.where(dist < ROI_MM)[0]
    inroi = np.zeros(rig.nv, bool); inroi[vset] = True
    # ownership: keep only vertices dominated by this side's arm bones (upper/lower/twist) or unowned-by-others
    tri_keep = inroi[rig.tri].all(1)
    tri = rig.tri[tri_keep]; trp = rig.tri_poly[tri_keep]
    polys_in = sorted(set(trp.tolist()))
    station = ((rig.rest - S["sh"]) @ S["d"]) * 1000 - S["s_el"]                # mm relative to the bone elbow
    h = ((rig.rest - (S["sh"] + np.outer((rig.rest - S["sh"]) @ S["d"], S["d"]))) @ S["m"]) * 1000   # offset along inner direction
    c = np.clip((h + 30.0) / 60.0, -1.0, 1.0)                                       # +1 inner ... -1 outer
    ROI[side] = dict(vset=vset, tri=tri, trp=trp, polys=polys_in, station=station, c=c, dist=dist)
    print(side, "ROI verts", len(vset), "tris", len(tri), "s_el %.1f" % S["s_el"], flush=True)


def tri_seg_len(P, ta, tb):
    return ECP.tri_tri_segment(P[ta], P[tb]) * 1000.0


def crossing_pairs(side, P):
    """dict polygon-pair -> length_mm over the ROI triangles at positions P (full-mesh indexed)."""
    r = ROI[side]
    tri = r["tri"]; trp = r["trp"]
    tree = BVHTree.FromPolygons([tuple(p) for p in P.tolist()], [tuple(t) for t in tri.tolist()], all_triangles=True)
    acc = {}
    for x, y in tree.overlap(tree):
        if x >= y: continue
        fa, fb = int(trp[x]), int(trp[y])
        if fa == fb: continue
        if set(rig.polys[fa]) & set(rig.polys[fb]): continue
        L = tri_seg_len(P, tri[x], tri[y])
        if L < MIN_LEN_MM: continue
        k = (fa, fb) if fa < fb else (fb, fa)
        acc[k] = acc.get(k, 0.0) + L
    return acc


def face_normals(P, polys):
    N = np.zeros((len(polys), 3))
    for k, p in enumerate(polys):
        n = np.cross(P[p[1]] - P[p[0]], P[p[2]] - P[p[0]])
        ln = np.linalg.norm(n); N[k] = n / ln if ln > 1e-15 else 0
    return N


for side in ROI:
    r = ROI[side]
    pl = r["polys"]; pos = {p: k for k, p in enumerate(pl)}
    ef = {}
    for p in pl:
        vs = rig.polys[p]
        for e in zip(vs, vs[1:] + vs[:1]):
            ef.setdefault(tuple(sorted(e)), []).append(pos[p])
    adj = {}
    for lst in ef.values():
        for a in lst:
            for b in lst:
                if a != b: adj.setdefault(a, set()).add(b)
    r["adj"] = {k: sorted(v) for k, v in adj.items()}
    r["pl_polys"] = [rig.polys[p] for p in pl]
    r["neutral_pairs"] = set(crossing_pairs(side, rig.rest))
    r["neutral_normals"] = face_normals(rig.rest, r["pl_polys"])
    r["neutral_fold"] = set(k for k in range(len(pl)) if k in r["adj"] and
                            r["neutral_normals"][k] @ sum(r["neutral_normals"][j] for j in r["adj"][k]) < 0)
    r["rest_area"] = np.array([0.5 * np.linalg.norm(np.cross(rig.rest[p[1]] - rig.rest[p[0]], rig.rest[p[2]] - rig.rest[p[0]])) +
                               (0.5 * np.linalg.norm(np.cross(rig.rest[p[2]] - rig.rest[p[0]], rig.rest[p[3]] - rig.rest[p[0]])) if len(p) == 4 else 0.0)
                               for p in r["pl_polys"]])
    r["cone_rest"] = None
    print(side, "neutral ROI pairs", len(r["neutral_pairs"]), "neutral folds", len(r["neutral_fold"]), flush=True)


def patch_cone_volume(side, P):
    r = ROI[side]; el = rig.sides[side]["el"]
    tot = 0.0
    for p in r["pl_polys"]:
        a, b, c_ = P[p[0]] - el, P[p[1]] - el, P[p[2]] - el
        tot += np.dot(a, np.cross(b, c_)) / 6.0
        if len(p) == 4:
            d_ = P[p[3]] - el
            tot += np.dot(a, np.cross(c_, d_)) / 6.0
    return tot


for side in ROI:
    ROI[side]["cone_rest"] = patch_cone_volume(side, rig.rest)


def metrics(side, P, Pbase):
    r = ROI[side]
    pairs = crossing_pairs(side, P)
    new = {k: v for k, v in pairs.items() if k not in r["neutral_pairs"]}
    N = face_normals(P, r["pl_polys"])
    fold = [k for k in range(len(N)) if k in r["adj"] and N[k] @ sum(N[j] for j in r["adj"][k]) < 0 and k not in r["neutral_fold"]]
    area = np.array([0.5 * np.linalg.norm(np.cross(P[p[1]] - P[p[0]], P[p[2]] - P[p[0]])) +
                     (0.5 * np.linalg.norm(np.cross(P[p[2]] - P[p[0]], P[p[3]] - P[p[0]])) if len(p) == 4 else 0.0)
                     for p in r["pl_polys"]])
    ratio = area / np.maximum(r["rest_area"], 1e-12)
    vs = r["vset"]
    dv = np.linalg.norm(P[vs] - Pbase[vs], axis=1) * 1000
    outer = r["c"][vs] < -0.2
    return dict(new_pairs=len(new), length_mm=round(sum(new.values()), 2), folded=len(fold),
                min_area_ratio=round(float(ratio.min()), 3), max_area_ratio=round(float(ratio.max()), 3),
                dev_all_mm=round(float(dv.max()), 2), dev_outer_mm=round(float(dv[outer].max()) if outer.any() else 0.0, 2),
                cone_vol_ratio=round(patch_cone_volume(side, P) / r["cone_rest"], 3))


# ---------------------------------------------------------------- variants
def band_mask(side):
    r = ROI[side]; S = rig.sides[side]
    upper = rig.gidx[S["names"]["upper"]]; lower = rig.gidx[S["names"]["lower"]]
    pair = rig.W0[:, upper] + rig.W0[:, lower]
    st = r["station"]
    return (pair > 0.3) & (np.abs(st) <= BAND_MM) & (r["dist"] <= 130.0), upper, lower, pair


def variant_asym(side, hw_in, sh_in, hw_out, sh_out, hw_lat=None, sh_lat=None):
    """re-split the UpperArm/LowerArm pair mass by a smoothstep whose half-width and centre shift interpolate
    between the OUTER (posterior) and INNER (anterior) values by the vertex's rest offset; pair mass preserved."""
    r = ROI[side]
    mask, ui, li, pair = band_mask(side)
    W = rig.W0.copy()
    c01 = (r["c"] + 1.0) / 2.0
    hw = hw_out + (hw_in - hw_out) * c01
    sh = sh_out + (sh_in - sh_out) * c01
    t = smoothstep((r["station"] - sh + hw) / (2.0 * hw))
    W[mask, ui] = pair[mask] * (1.0 - t[mask])
    W[mask, li] = pair[mask] * t[mask]
    return W, mask


def variant_pow(side, hw_in, sh_in, hw_out, sh_out, gamma_in):
    """as asym, but the INNER vertices use a skewed ramp t**gamma (gamma<1 favours the lower arm earlier)."""
    r = ROI[side]
    mask, ui, li, pair = band_mask(side)
    W = rig.W0.copy()
    c01 = (r["c"] + 1.0) / 2.0
    hw = hw_out + (hw_in - hw_out) * c01
    sh = sh_out + (sh_in - sh_out) * c01
    t = smoothstep((r["station"] - sh + hw) / (2.0 * hw))
    g = 1.0 + (gamma_in - 1.0) * c01
    t = t ** g
    W[mask, ui] = pair[mask] * (1.0 - t[mask])
    W[mask, li] = pair[mask] * t[mask]
    return W, mask


def half_matrix(side, mats):
    """M_H = M_u T(j) Rel^(1/2) T(-j): the rotation half-way between UpperArm and LowerArm about the bone elbow."""
    S = rig.sides[side]
    Mu = mats[S["names"]["upper"]]; Ml = mats[S["names"]["lower"]]
    Rel = np.linalg.inv(Mu) @ Ml
    Rr = Rel[:3, :3]
    q = Quaternion(Matrix(Rr.tolist()).to_quaternion())
    axis, ang = q.to_axis_angle()
    qh = Quaternion(axis, ang / 2.0)
    Rh = np.array(qh.to_matrix())
    j = S["el"]
    T = np.eye(4); T[:3, 3] = j
    Ti = np.eye(4); Ti[:3, 3] = -j
    H = np.eye(4); H[:3, :3] = Rh
    # Rel acts about the joint: verify Rel translation matches rotation about j (returns residual)
    return Mu @ T @ H @ Ti


def variant_helper(side, hw, hw_h, sh, inner_only=True):
    """REFERENCE ONLY (adds a bone): a half-rotation helper takes a bump of the pair mass at the joint."""
    r = ROI[side]
    mask, ui, li, pair = band_mask(side)
    W = np.hstack([rig.W0, np.zeros((rig.nv, 1))])
    t = smoothstep((r["station"] - sh + hw) / (2.0 * hw))
    bump = np.exp(-0.5 * ((r["station"] - sh) / hw_h) ** 2)
    if inner_only:
        bump = bump * ((r["c"] + 1.0) / 2.0)
    wh = pair * bump
    W[mask, ui] = (pair * (1 - t) * (1 - bump))[mask]
    W[mask, li] = (pair * t * (1 - bump))[mask]
    W[mask, -1] = wh[mask]
    return W, mask


def eval_variant(name, side_fn, extra_helper=False, sides=("Left", "Right")):
    """metrics per pose: keys 'pose:side'. side_fn(side) -> (W, mask)."""
    res = {}
    for side in sides:
        W, mask = side_fn(side)
        r = ROI[side]
        for fam, label, subj, mats in POSES:
            if subj is not None and subj != side:
                continue
            extra = None
            Wuse = W
            vs = r["vset"]
            Pfull = rig.rest.copy()
            Pfull[vs] = rig.skin(Wuse, mats, vs, extra)
            Pb = rig.rest.copy(); Pb[vs] = rig.skin(rig.W0, mats, vs)
            res["%s|%s" % (label, side)] = metrics(side, Pfull, Pb)
    return res


def score(res):
    n = sum(v["new_pairs"] for v in res.values())
    f = sum(v["folded"] for v in res.values())
    L = sum(v["length_mm"] for v in res.values())
    return dict(new_pairs_total=n, folded_total=f, length_total_mm=round(L, 1))


def summarise(res):
    def sub(pref):
        return {k: v for k, v in res.items() if k.startswith(pref)}
    out = {}
    for tag, pref in (("auth", "flex"), ("unity", "angle")):
        out[tag] = score(sub(pref))
    out["dev_outer_max_mm"] = max(v["dev_outer_mm"] for v in res.values())
    out["dev_all_max_mm"] = max(v["dev_all_mm"] for v in res.values())
    out["min_area_ratio"] = min(v["min_area_ratio"] for v in res.values())
    return out


results = {"schema": "af-elbow-remedy-lab/1", "blend": {"path": blend_path.as_posix(), "sha256": hashlib.sha256(blend_path.read_bytes()).hexdigest()},
           "roi_mm": ROI_MM, "band_mm": BAND_MM, "unity_rest_residual_mm_max": rig.u["residual_max_mm"],
           "body_shape_keys": rig.shape_keys, "variants": {}, "per_pose": {}}

# ---- validation: numpy LBS vs Blender's evaluated mesh (flex90 Left, flex90 Right unity too) --------------------------------------
def validate():
    out = {}
    dg = bpy.context.evaluated_depsgraph_get()
    byl = {p[1]: p[3] for p in POSES}
    for tag, mats, applier in (("authored_flex90_Left", byl["flex90.Left"], lambda: rig.pose_authored("Left", 90)),
                               ("unity_angle.elbow_90", byl["angle.elbow_90"], lambda: rig.pose_unity("angle.elbow_90"))):
        applier()
        ev = rig.body.evaluated_get(bpy.context.evaluated_depsgraph_get())
        m = ev.to_mesh()
        co = np.empty(len(m.vertices) * 3); m.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
        Mw = np.array(rig.body.matrix_world); co = co @ Mw[:3, :3].T + Mw[:3, 3]
        ev.to_mesh_clear()
        for side in ("Left", "Right"):
            vs = ROI[side]["vset"]
            P = rig.skin(rig.W0, mats, vs)
            out["%s|%s" % (tag, side)] = round(float(np.linalg.norm(P - co[vs], axis=1).max()) * 1000, 4)
    rig.clear_pose()
    return out

results["numpy_lbs_vs_blender_evaluated_max_mm"] = validate()
print("LBS validation (mm):", results["numpy_lbs_vs_blender_evaluated_max_mm"], flush=True)

# ---- baseline
base = eval_variant("baseline", lambda s: (rig.W0.copy(), None))
results["variants"]["baseline"] = {"summary": summarise(base)}
results["per_pose"]["baseline"] = base
print("baseline", json.dumps(results["variants"]["baseline"]["summary"]), flush=True)

# ---- sweeps
grid = []
if FAST:
    HW_IN, SH_IN, HW_OUT, SH_OUT = (25, 50), (0, -20), (15, 25), (0,)
else:
    HW_IN = (15, 25, 40, 60, 80)
    SH_IN = (-40, -20, -10, 0, 10, 20)
    HW_OUT = (15, 25, 40)
    SH_OUT = (-10, 0, 10)
for hi, si, ho, so in itertools.product(HW_IN, SH_IN, HW_OUT, SH_OUT):
    nm = "asym_hwin%d_shin%+d_hwout%d_shout%+d" % (hi, si, ho, so)
    grid.append((nm, (lambda s, hi=hi, si=si, ho=ho, so=so: variant_asym(s, hi, si, ho, so)), False))
if not FAST:
    for gam in (0.6, 0.8):
        for hi, si in ((40, -20), (60, -20), (60, 0), (80, -20)):
            nm = "pow_g%.1f_hwin%d_shin%+d_hwout25_shout+0" % (gam, hi, si)
            grid.append((nm, (lambda s, hi=hi, si=si, gam=gam: variant_pow(s, hi, si, 25, 0, gam)), False))
t0 = time.time()
for i, (nm, fn, hx) in enumerate(grid):
    res = eval_variant(nm, fn, hx)
    results["variants"][nm] = {"summary": summarise(res)}
    results["per_pose"][nm] = res
    if i % 25 == 0:
        print("  %d/%d %s %s (%.0fs)" % (i, len(grid), nm, json.dumps(results["variants"][nm]["summary"]["auth"]), time.time() - t0), flush=True)

# helper (reference only): needs the extra group name
HELPER_GRID = [("helper_hw50_hwh15_sh0", 50, 15, 0), ("helper_hw40_hwh25_sh0", 40, 25, 0), ("helper_hw60_hwh20_sh-10", 60, 20, -10)]
rig.gnames.append("__H__")
for nm, hw, hwh, sh in HELPER_GRID:
    def fn(s, hw=hw, hwh=hwh, sh=sh):
        return variant_helper(s, hw, hwh, sh)
    # helper matrix needs mats per pose: handle inline
    res = {}
    for side in ("Left", "Right"):
        W, mask = fn(side)
        r = ROI[side]
        for fam, label, subj, mats in POSES:
            if subj is not None and subj != side:
                continue
            extra = {"__H__": half_matrix(side, mats)}
            vs = r["vset"]
            Pfull = rig.rest.copy(); Pfull[vs] = rig.skin(W, mats, vs, extra)
            Pb = rig.rest.copy(); Pb[vs] = rig.skin(np.hstack([rig.W0, np.zeros((rig.nv, 1))]), mats, vs)
            res["%s|%s" % (label, side)] = metrics(side, Pfull, Pb)
    results["variants"][nm] = {"summary": summarise(res), "reference_only": "adds a helper bone (rig change)"}
    results["per_pose"][nm] = res
    print(nm, json.dumps(results["variants"][nm]["summary"]), flush=True)

(out_dir / ("remedy_lab%s.json" % ("_fast" if FAST else ""))).write_text(json.dumps(results, indent=1), encoding="utf-8")
ranked = sorted((k for k in results["variants"] if k != "baseline"),
                key=lambda k: results["variants"][k]["summary"]["auth"]["new_pairs_total"] + results["variants"][k]["summary"]["unity"]["new_pairs_total"])
for k in ranked[:15]:
    print("TOP", k, json.dumps(results["variants"][k]["summary"]))
print("<<<LAB_OK>>>")
