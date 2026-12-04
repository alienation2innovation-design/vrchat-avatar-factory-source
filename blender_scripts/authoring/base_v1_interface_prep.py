"""SINGLE BLENDER WRITER: INTERFACE PREPARATION for one explicit region retopology.  Runs BEFORE the region's loft.

    blender -b <checkpoint.blend (read only)> --python base_v1_interface_prep.py -- <spec.json>

Why it exists (Codex ruling d5ce#4): the head-side cut of the neck region runs through a skewed 6-8 mm chin-underside grid and through survivors that are already folded (rb23's own head opening loop has edges of
0.35-34 mm and 29 acute plus 29 reflex corners); every loft that meets such a loop folds over its survivors.  Parameter sweeps cannot fix a defective interface, so the interface is built first:

  1. The region is selected by the mask (`retopo_select.select_region`); the head-side boundary loop of that selection is only the STARTING GUESS (a staircase through the quad grid).
  2. A smooth closed curve S is made from it: arc-length resampling, Gaussian smoothing, projection onto the checkpoint's own surface, a small outward margin along the in-surface conormal, projection again.
  3. KNIFE CUT: every survivor vertex near S gets phi = signed in-surface distance to S (head side positive).  Each edge whose ends differ in sign gets a new vertex at the zero crossing (ON the existing edge,
     hence exactly on the surface, deviation 0) and each face crossed twice is split between them.  The cut loop therefore has survivor-side angles of ~180 degrees by construction: no acute or reflex corner.
     Survivor ngons the cut creates are triangulated; nothing outside the declared patch is touched.
  4. The region is then the flood from the clean lower loop, bounded by the lower loop and the cut loop (closed barriers), never by the mask.
  5. VALIDATION before saving: one closed simple loop, bounded edge-length and turning variation, survivor-side angle sums, zero movement of any pre-existing vertex, every new vertex on the surface, manifold.
     A failure saves an inspection-only diagnostic and exits non-zero.
  6. Writes <out>.interface.json: the selection face indices IN THE OUTPUT MESH (the retopology writer consumes them, so both stages agree), the loop coordinates, metrics, limits and hashes.
New vertices carry interpolated weights/UVs/shape-key data: declared TEMPORARY.  Refuses an existing output.
"""
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import bmesh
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from retopo_select import select_region  # noqa: E402
from factory.avatar import region_retopo as RR  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(SPEC["out"]):
    raise SystemExit("REFUSED: output exists; builds are immutable")


def _die(t, v, tb):
    import traceback
    traceback.print_exception(t, v, tb)
    sys.stdout.flush()
    os._exit(1)


sys.excepthook = _die


def log(*a):
    print("[ifc]", *a, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


body = bpy.data.objects["Beeruz_Body"]
me = body.data
n0 = len(me.vertices)
co0 = np.empty(n0 * 3, np.float32)
me.vertices.foreach_get("co", co0)
BASE = co0.reshape(-1, 3).astype(np.float64)
ref = np.load(SPEC["geometry_reference_npz"])["co"].astype(np.float64)
assert len(ref) == n0 and np.abs(ref - BASE).max() == 0, "the checkpoint is not the declared geometry reference"

R = SPEC["region"]
origin = np.array(R["origin"], float)
axis = np.array(R["axis"], float)
axis /= np.linalg.norm(axis)
refv = np.array([0, 0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0, 0])
u = np.cross(axis, refv)
u /= np.linalg.norm(u)
w = np.cross(axis, u)

bm = bmesh.new()
bm.from_mesh(me)
bm.verts.ensure_lookup_table()
bm.faces.ensure_lookup_table()
bm.edges.ensure_lookup_table()
info = {"box": R["box"]}
sel, protected = select_region(bm, R, info, origin, axis, u, w, log)
log("selection", len(sel), info)

# ---- the starting-guess loop: head-side boundary of the mask selection minus the clean lower loop
sel_set = set(sel)
bnd_edges = [e for e in bm.edges if len(e.link_faces) == 2 and (e.link_faces[0] in sel_set) != (e.link_faces[1] in sel_set)]
bnd_v = {v for e in bnd_edges for v in e.verts}
head_v = bnd_v - set(protected)
nbr = {}
for e in bnd_edges:
    a, b = e.verts
    if a in head_v and b in head_v:
        nbr.setdefault(a, []).append(b)
        nbr.setdefault(b, []).append(a)
if any(len(v) != 2 for v in nbr.values()):
    raise SystemExit("REFUSED: the starting loop is not a simple closed loop")
start = next(iter(nbr))
order, prev, cur = [start], None, start
while True:
    nx = [x for x in nbr[cur] if x is not prev]
    nx = nx[0] if nx else None
    if nx is None or nx is start or len(order) > len(nbr):
        break
    order.append(nx)
    prev, cur = cur, nx
if len(order) != len(nbr):
    raise SystemExit("REFUSED: the starting loop has several components")
L0 = np.array([v.co[:] for v in order])
log("starting loop", len(order), "vertices")
orig_n = len(bm.verts)
orig_co = np.array([v.co[:] for v in bm.verts])
orig_faces_n = len(bm.faces)
bvh = BVHTree.FromBMesh(bm, epsilon=0.0)                          # the checkpoint's own surface: nothing is projected onto anything else


def project(p):
    hit = bvh.find_nearest(Vector(p))
    return np.array(hit[0][:]), np.array(hit[1][:]), float(hit[3])


def gsmooth(A, ker, half):
    return np.stack([np.convolve(np.r_[A[-half:, i], A[:, i], A[:half, i]], ker, mode="valid") for i in range(3)], 1)


# ---- the smooth interface curve S
step = float(SPEC["curve_step_mm"]) / 1000.0
seg = np.linalg.norm(np.roll(L0, -1, 0) - L0, axis=1)
cum = np.r_[0.0, np.cumsum(seg)]
per = cum[-1]
Msamp = int(round(per / step))
tt = np.linspace(0, per, Msamp, endpoint=False)
Sres = np.stack([np.interp(tt, cum, np.r_[L0[:, i], L0[0, i]]) for i in range(3)], 1)
sig = float(SPEC["curve_sigma_mm"]) / 1000.0 / step                  # in samples
half = int(math.ceil(4 * sig))
ker = np.exp(-0.5 * (np.arange(-half, half + 1) / sig) ** 2)
ker /= ker.sum()
Ssm = np.array([project(p)[0] for p in gsmooth(Sres, ker, half)])
lowc = np.array([v.co[:] for v in protected])
lk = KDTree(len(lowc))
for i, p in enumerate(lowc):
    lk.insert(Vector(p), i)
lk.balance()


def frame(Sx, smooth_m):
    """tangent, in-surface conormal (head-ward: away from the lower loop) of the closed curve Sx"""
    St_ = np.roll(Sx, -1, 0) - np.roll(Sx, 1, 0)
    St_ /= np.linalg.norm(St_, axis=1)[:, None]
    Sn_ = np.array([project(p)[1] for p in Sx])
    Sm_ = np.cross(Sn_, St_)
    Sm_ /= np.linalg.norm(Sm_, axis=1)[:, None]
    for j in range(len(Sx)):
        c = lowc[lk.find(Vector(Sx[j]))[1]]
        if Sm_[j] @ (Sx[j] - c) < 0:
            Sm_[j] = -Sm_[j]
    if smooth_m:
        Sm_ = gsmooth(Sm_, ker, half)
        Sm_ /= np.linalg.norm(Sm_, axis=1)[:, None]
    return St_, Sm_


_, Sm0 = frame(Ssm, True)
marg = float(SPEC["margin_mm"]) / 1000.0
Sp = np.array([project(p + marg * m)[0] for p, m in zip(Ssm, Sm0)])
St, Sm = frame(Sp, False)
shift = np.array([np.min(np.linalg.norm(L0 - p, axis=1)) for p in Sp]) * 1000
log("curve S", Msamp, "samples; distance from the starting loop vertices: p50/max mm", round(float(np.percentile(shift, 50)), 2), round(float(shift.max()), 2))
sk = KDTree(len(Sp))
for i, p in enumerate(Sp):
    sk.insert(Vector(p), i)
sk.balance()
band = float(SPEC["band_mm"]) / 1000.0
snap = float(SPEC.get("snap_mm", 0.0)) / 1000.0
# the HEAD SIDE, topologically: survivors reachable from the faces that touch the starting loop's head side, never entering the selection.  Far from S the sign comes from this flood (a tight bend of S can
# never flip it, and the clean lower loop - which is NOT head side - can never be mistaken for one).
head_faces, stack = set(), [f for v in head_v for f in v.link_faces if f not in sel_set]
while stack:
    f = stack.pop()
    if f in head_faces or f in sel_set:
        continue
    head_faces.add(f)
    for e in f.edges:
        for g in e.link_faces:
            if g is not f and g not in head_faces and g not in sel_set:
                stack.append(g)
log("head-side survivor faces", len(head_faces), "of", len(bm.faces), "; selection", len(sel_set))
PHI = {}
for v in bm.verts:
    p = np.array(v.co[:])
    j = sk.find(Vector(p))
    if j[2] <= band:
        PHI[v] = float((p - Sp[j[1]]) @ Sm[j[1]])                 # geometric: signed in-surface distance to S (head side positive)
    else:
        PHI[v] = j[2] if any(f in head_faces for f in v.link_faces) else -j[2]
# vertices within `snap` of the curve BECOME loop vertices (phi := 0): no micro-edge, and the loop moves at most `snap` from S.  Only the remaining sign changes get a new vertex.
snapped = {v for v, ph in PHI.items() if abs(ph) < snap}
for v in snapped:
    PHI[v] = 0.0
cut_edges = [e for e in bm.edges if e.verts[0] in PHI and e.verts[1] in PHI and PHI[e.verts[0]] != 0.0 and PHI[e.verts[1]] != 0.0 and (PHI[e.verts[0]] > 0) != (PHI[e.verts[1]] > 0)]
log("snapped vertices", len(snapped), "edges crossed by S", len(cut_edges))
newv = []
ends = {}
for e in cut_edges:
    a, b = e.verts
    pa, pb = PHI[a], PHI[b]
    e2, v2 = bmesh.utils.edge_split(e, a, pa / (pa - pb))
    PHI[v2] = 0.0
    newv.append(v2)
    ends[v2] = (np.array(a.co[:]), np.array(b.co[:]))
zero_set = snapped | set(newv)
bm.verts.ensure_lookup_table()
bm.edges.ensure_lookup_table()
bm.faces.ensure_lookup_table()


def fsign(f):
    ph = [PHI.get(v) for v in f.verts]
    pos = any(p is not None and p > 0 for p in ph)
    neg = any(p is not None and p < 0 for p in ph)
    return pos, neg


nsplit = 0
pieces = []
for f in list(bm.faces):
    pos, neg = fsign(f)
    if not (pos and neg):
        continue
    zs = [v for v in f.verts if v in zero_set]
    vl = list(f.verts)
    n_ = len(vl)
    cands = []
    for ia in range(len(zs)):
        for ib in range(ia + 1, len(zs)):
            i, j = vl.index(zs[ia]), vl.index(zs[ib])
            if abs(i - j) in (1, n_ - 1):
                continue
            lo_, hi_ = min(i, j), max(i, j)
            side1 = [vl[k] for k in range(lo_ + 1, hi_)]
            side2 = [vl[k] for k in list(range(hi_ + 1, n_)) + list(range(0, lo_))]
            sg = lambda vs, sign: any((PHI.get(v, 0.0) * sign) > 0 for v in vs if v not in zero_set)  # noqa: E731
            if (not sg(side1, -1) and not sg(side2, +1)) or (not sg(side1, +1) and not sg(side2, -1)):
                cands.append((float(np.linalg.norm(np.array(zs[ia].co[:]) - np.array(zs[ib].co[:]))), zs[ia], zs[ib]))
    if not cands:
        log("offending face", [round(float(c), 4) for c in f.calc_center_median()], "phi", [round(PHI.get(v, 9.9) * 1000, 2) for v in vl], "zero", [v in zero_set for v in vl])
        raise SystemExit(f"REFUSED: a face straddling the curve has {len(zs)} zero vertices and no chord separates its two sides (the curve is too tight for the local grid)")
    cands.sort(key=lambda t: t[0])
    res_ = bmesh.utils.face_split(f, cands[0][1], cands[0][2])
    pieces += [f, res_[0]]
    nsplit += 1
log("faces split", nsplit)
bm.normal_update()
bm.faces.ensure_lookup_table()


lower_edges = {e for e in bm.edges if e.verts[0] in protected and e.verts[1] in protected and len(e.link_faces) == 2}
head_side = lambda f: any(PHI.get(v, 0.0) > 0.0 for v in f.verts)      # noqa: E731  strictly positive somewhere = head side; zero-only faces stay with the neck (snapped vertices are loop vertices)
cen_ax = lambda f: float((np.array(f.calc_center_median()[:]) - origin) @ axis)  # noqa: E731
seeds = [max(e.link_faces, key=cen_ax) for e in lower_edges]
region, stack = set(), list(seeds)
while stack:
    f = stack.pop()
    if f in region or head_side(f):
        continue
    region.add(f)
    if len(region) > 40000:
        raise SystemExit("REFUSED: the region flood leaked past the cut")
    for e in f.edges:
        if e in lower_edges:
            continue
        for g in e.link_faces:
            if g is not f and g not in region:
                stack.append(g)
# POCKETS: a small head-side island enclosed by the region (the curve meanders around a ripple) would leave a second boundary loop.  Absorb every enclosed non-region component smaller than `pocket_faces`.
absorbed, seen_nr = [], set()
for f0 in list(region):
    for e in f0.edges:
        for g in e.link_faces:
            if g in region or g in seen_nr:
                continue
            comp, st = set(), [g]
            while st:
                x = st.pop()
                if x in comp or x in region:
                    continue
                comp.add(x)
                if len(comp) > int(SPEC.get("pocket_faces", 400)) + 1:
                    break
                for e2 in x.edges:
                    for h in e2.link_faces:
                        if h is not x and h not in comp and h not in region:
                            st.append(h)
            seen_nr |= comp
            if len(comp) <= int(SPEC.get("pocket_faces", 400)):
                absorbed.append(len(comp))
                region |= comp
if absorbed:
    log("absorbed enclosed pockets (faces each)", absorbed)
cut_set = {e for e in bm.edges if len(e.link_faces) == 2 and ((e.link_faces[0] in region) != (e.link_faces[1] in region)) and e not in lower_edges}
cadj = {}
for e in cut_set:
    a, b = e.verts
    cadj.setdefault(a, []).append(b)
    cadj.setdefault(b, []).append(a)
if any(len(v) != 2 for v in cadj.values()):
    raise SystemExit(f"REFUSED: the region boundary is not one simple loop (valences {sorted(set(len(v) for v in cadj.values()))}: a pinch where the cut touches a vertex)")
st0 = next(iter(cadj))
loop, pv2, cu = [st0], None, st0
while True:
    nx = [x for x in cadj[cu] if x is not pv2]
    nx = nx[0] if nx else None
    if nx is None or nx is st0 or len(loop) > len(cadj):
        break
    loop.append(nx)
    pv2, cu = cu, nx
if len(loop) != len(cadj):
    rest = [v for v in cadj if v not in set(loop)]
    log("second boundary component: vertices", len(rest), "centroid", [round(float(c), 4) for c in np.mean([np.array(v.co[:]) for v in rest], axis=0)],
        "phi of its vertices (mm)", sorted(round(PHI.get(v, 9.9) * 1000, 2) for v in rest)[:6])
    raise SystemExit(f"REFUSED: the region boundary has {len(cadj) - len(loop)} vertices outside its main loop")
loop_set = set(loop)
log("interface loop", len(loop), "vertices;", len(newv), "new,", len(loop) - len(newv), "pre-existing")
if set(loop) & set(protected):
    raise SystemExit("REFUSED: the interface loop shares vertices with the clean lower loop (the cut collapsed onto the wrong boundary)")
if len(region) < 0.6 * len(sel_set):
    raise SystemExit(f"REFUSED: the cut region has {len(region)} faces against {len(sel_set)} in the mask selection (the flood did not reach the head-side cut)")
Lchk = np.array([v.co[:] for v in loop])
dchk = np.array([np.min(np.linalg.norm(L0 - p, axis=1)) for p in Lchk]) * 1000
if dchk.max() > float(SPEC.get("max_loop_shift_mm", 25.0)):
    raise SystemExit(f"REFUSED: the cut loop is {dchk.max():.1f} mm from the starting loop (limit {SPEC.get('max_loop_shift_mm', 25.0)})")
# FAIR the loop by SLIDING each new vertex along the edge it was split from: toward the midpoint of its two loop neighbours, kept inside [tmin, 1-tmin] of its edge.  The vertex stays ON the original edge
# (so exactly on the surface); only spacing and kinks change.  Pre-existing (snapped) loop vertices never move.
tmin = float(SPEC.get("slide_tmin", 0.12))
lam = float(SPEC.get("slide_lambda", 0.5))
for _ in range(int(SPEC.get("slide_iters", 0))):
    pos = {v: np.array(v.co[:]) for v in loop}
    for k, v in enumerate(loop):
        if v not in ends:
            continue
        a_, b_ = ends[v]
        tgt = (pos[loop[(k - 1) % len(loop)]] + pos[loop[(k + 1) % len(loop)]]) / 2
        ab = b_ - a_
        t_ = float(np.clip(((tgt - a_) @ ab) / (ab @ ab), tmin, 1 - tmin))
        cur_t = float((pos[v] - a_) @ ab / (ab @ ab))
        v.co = Vector(a_ + (cur_t + lam * (t_ - cur_t)) * ab)
log("region faces", len(region))
box_lo, box_hi = np.array(R["box"][0]), np.array(R["box"][1])
over = max([float(np.max(np.r_[box_lo - np.array(v.co[:]), np.array(v.co[:]) - box_hi])) for f in region for v in f.verts] + [0.0])
if over > 1e-9:
    raise SystemExit(f"REFUSED: the flooded region leaves the declared box by {over * 1000:.2f} mm")
# triangulate the survivor-side ngons the cut created (never the region and never a pre-existing face)
fresh_ngons = [f for f in pieces if f.is_valid and f not in region and len(f.verts) > 4]
if fresh_ngons:
    bmesh.ops.triangulate(bm, faces=fresh_ngons, quad_method="BEAUTY", ngon_method="BEAUTY")
bm.verts.ensure_lookup_table()
bm.edges.ensure_lookup_table()
bm.faces.ensure_lookup_table()
bm.verts.index_update()
bm.faces.index_update()
region_idx = sorted(f.index for f in region if f.is_valid)

# ---- validation
P = np.array([v.co[:] for v in bm.verts])
loop_idx = [v.index for v in loop]
survivor = lambda f: f not in region  # noqa: E731


def metrics(loopv):
    L = np.array([v.co[:] for v in loopv])
    e = np.roll(L, -1, 0) - L
    el = np.linalg.norm(e, axis=1)
    t = e / np.maximum(el, 1e-12)[:, None]
    turn = np.degrees(np.arccos(np.clip(np.sum(t * np.roll(t, 1, 0), 1), -1, 1)))
    sums, mins = [], []
    for v in loopv:
        s_, m_ = 0.0, 1e9
        for lp in v.link_loops:
            if survivor(lp.face):
                a0 = np.array(lp.link_loop_next.vert.co[:]) - np.array(v.co[:])
                a1 = np.array(lp.link_loop_prev.vert.co[:]) - np.array(v.co[:])
                ang = math.degrees(math.acos(float(np.clip(a0 @ a1 / max(np.linalg.norm(a0) * np.linalg.norm(a1), 1e-18), -1, 1))))
                s_ += ang
                m_ = min(m_, ang)
        sums.append(s_)
        mins.append(m_ if m_ < 1e8 else 0.0)
    nr = np.maximum(el / np.roll(el, -1), np.roll(el, -1) / el)
    lt = KDTree(len(loopv))
    for i_, v_ in enumerate(loopv):
        lt.insert(v_.co, i_)
    lt.balance()
    rad = float(SPEC.get("near_radius_mm", 10.0)) / 1000.0
    def near_defects(tree):
        nr_ = [f for f in bm.faces if f not in region and tree.find(f.calc_center_median())[2] < rad]
        ns_ = set(nr_)
        fo = sl = 0
        seen_ = set()
        for f in nr_:
            for e in f.edges:
                if e in seen_ or len(e.link_faces) != 2:
                    continue
                seen_.add(e)
                g = e.link_faces[0] if e.link_faces[1] is f else e.link_faces[1]
                if g in ns_ and math.degrees(math.acos(float(np.clip(f.normal.dot(g.normal), -1, 1)))) > float(SPEC.get("fold_deg", 60.0)):
                    fo += 1
            if min(lp.calc_angle() for lp in f.loops) < math.radians(5.0):
                sl += 1
        return fo, sl, len(nr_)
    folds, slivers, near_n = near_defects(lt)
    lfolds, lslivers, lnear_n = near_defects(lk)
    near = [None] * near_n
    return {"lower_survivor_fold_edges_near": lfolds, "lower_survivor_sliver_faces_near": lslivers, "lower_survivor_faces_near": lnear_n,
            "survivor_fold_edges_near": folds, "survivor_sliver_faces_near": slivers, "survivor_faces_near": len(near), "edge_neighbor_ratio_p95": round(float(np.percentile(nr, 95)), 3), "edge_neighbor_ratio_max": round(float(nr.max()), 3),
            "loop_vertices": len(loopv), "edge_mm_min": round(float(el.min() * 1000), 3), "edge_mm_max": round(float(el.max() * 1000), 3), "edge_mm_mean": round(float(el.mean() * 1000), 3),
            "edge_cv": round(float(el.std() / el.mean()), 4), "edge_max_over_min": round(float(el.max() / max(el.min(), 1e-12)), 3),
            "turn_deg_p95": round(float(np.percentile(turn, 95)), 2), "turn_deg_max": round(float(turn.max()), 2),
            "survivor_angle_sum_min": round(float(min(sums)), 2), "survivor_angle_sum_max": round(float(max(sums)), 2), "survivor_corner_min_deg": round(float(min(mins)), 2)}


bm.normal_update()
after = metrics(loop)
log("LOOP", after)
eb = np.linalg.norm(np.roll(L0, -1, 0) - L0, axis=1)
tb = (np.roll(L0, -1, 0) - L0) / eb[:, None]
before = {"note": "starting loop = staircase of the mask selection", "loop_vertices": len(L0), "edge_mm_min": round(float(eb.min() * 1000), 3), "edge_mm_max": round(float(eb.max() * 1000), 3),
          "edge_cv": round(float(eb.std() / eb.mean()), 4), "turn_deg_max": round(float(np.degrees(np.arccos(np.clip(np.sum(tb * np.roll(tb, 1, 0), 1), -1, 1))).max()), 2)}
prob = []
moved_pre = int(np.sum(np.abs(P[:orig_n] - orig_co).max(axis=1) > 0)) if len(P) >= orig_n else -1
if moved_pre:
    prob.append(f"{moved_pre} pre-existing vertices moved")
dev = [project(np.array(v.co[:]))[2] for v in loop]
if max(dev) > 1e-5:
    prob.append(f"cut vertices deviate {max(dev) * 1000:.4f} mm from the checkpoint surface")
# the limits are FROZEN in factory/avatar/region_retopo.INTERFACE_LIMITS (calibrated on measured loops); the spec cannot loosen them
Lc = np.array([P[i] for i in loop_idx])
pts2 = np.stack([(Lc - origin) @ u, (Lc - origin) @ w], 1)


def seg_x(p1, p2, p3, p4):
    def o(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return o(p1, p2, p3) * o(p1, p2, p4) < 0 and o(p3, p4, p1) * o(p3, p4, p2) < 0


nL = len(pts2)
selfx = sum(1 for i in range(nL) for j in range(i + 2, nL) if not (i == 0 and j == nL - 1) and seg_x(pts2[i], pts2[(i + 1) % nL], pts2[j], pts2[(j + 1) % nL]))
if selfx:
    prob.append(f"interface loop self-intersects ({selfx} crossings in the axial projection)")
nb_ = sum(1 for e in bm.edges if len(e.link_faces) == 1)
nm_ = sum(1 for e in bm.edges if len(e.link_faces) > 2)
if nb_ or nm_:
    prob.append(f"not a closed manifold (boundary {nb_}, non-manifold {nm_})")
gate_metrics = dict(after, self_intersections=selfx, pre_existing_vertices_moved=moved_pre, cut_vertex_surface_deviation_mm_max=round(max(dev) * 1000, 6))
prob += RR.interface_problems(gate_metrics)
REC = {"schema": "af-interface-prep/2", "region": R["name"], "spec": SPEC, "input_blend": SPEC.get("input_blend"), "input_blend_sha256": sha(SPEC["input_blend"]) if SPEC.get("input_blend") else None,
       "geometry_reference_sha256": sha(SPEC["geometry_reference_npz"]), "head_source": SPEC.get("head_source"), "selection_faces": region_idx, "selection_info": info,
       "interface_loop_vertex_ids": loop_idx, "interface_loop_coordinates": [list(map(float, P[i])) for i in loop_idx],
       "starting_loop_metrics": before, "metrics": after, "limits": {k: list(v) for k, v in RR.INTERFACE_LIMITS.items()}, "self_intersections": selfx, "pre_existing_vertices_moved": moved_pre,
       "new_vertices": len(P) - orig_n, "faces_before": orig_faces_n, "faces_after": len(bm.faces), "faces_split": nsplit, "ngons_triangulated": len(fresh_ngons),
       "cut_vertex_surface_deviation_mm_max": round(max(dev) * 1000, 6), "problems": prob, "topology_changed": True,
       "temporary_data": [f"{len(P) - orig_n} cut vertices carry interpolated weights, UVs and shape-key data (temporary until weight transfer / shape-key propagation)"]}
bm.to_mesh(me)
bm.free()
me.update()
if prob:
    REC["diagnostic_only"] = "REFUSED by the interface validation: inspection only, not a candidate"
    json.dump(REC, open(SPEC["out"] + ".interface_refused.json", "w"), indent=1)
    bpy.ops.wm.save_as_mainfile(filepath=SPEC["out"].replace(".blend", "_REFUSED_DIAGNOSTIC.blend"))
    _sr_stage_report.write_stage_report(_SRPath(SPEC["out"].replace(".blend", "_REFUSED_DIAGNOSTIC.blend")), stage='base_v1_interface_prep')
    raise SystemExit("REFUSED interface: " + "; ".join(prob))
n1 = len(me.vertices)
co1 = np.empty(n1 * 3, np.float32)
me.vertices.foreach_get("co", co1)
co1 = co1.reshape(-1, 3)
np.savez(SPEC["out"] + ".mesh.npz", co=co1, poly_verts=np.array([v for p in me.polygons for v in p.vertices], np.int32), poly_sizes=np.array([p.loop_total for p in me.polygons], np.int32),
         poly_mat=np.array([p.material_index for p in me.polygons], np.int32), template_slots=np.array([i for i, m in enumerate(me.materials) if m and m.name == SPEC["template_material"]], np.int32))
json.dump({"interface_cut": R["box"]}, open(SPEC["out"] + ".repair_boxes.json", "w"), indent=1)
bpy.ops.wm.save_as_mainfile(filepath=SPEC["out"])
_sr_stage_report.write_stage_report(_SRPath(SPEC["out"]), stage='base_v1_interface_prep')
json.dump(REC, open(SPEC["out"] + ".interface.json", "w"), indent=1)
log("saved", SPEC["out"], "new vertices", len(P) - orig_n)
