"""SINGLE BLENDER WRITER: explicit region retopology of bounded anatomical transitions (neck/head, wrist, upper-arm weld, knee, ankle ...), one declared region per run.

    blender -b <checkpoint.blend (read only)> --python base_v1_region_retopo.py -- <spec.json>

Method (factory/avatar/region_retopo.py is the tested core; this file only turns its numbers into geometry):
  1. Delete the faces of ONE declared band (a slab along an axis, optionally one side).  Exactly two clean boundary loops are REQUIRED; the DENSER loop is ring 0 of the chain, the sparser loop is the last ring.
  2. MATCHED RINGS FIRST: `count_schedule` gives ring counts whose consecutive ratio is <= 1.10 with holds between reductions; reduction triangles are isolated and placed by farthest-point sampling so they never
     stack into a zipper; equal-count strips are pure quads.  Every ring is placed on a C1 (Hermite) curve between the two loops whose end tangents come from the SURVIVING neighbours.
  3. The factory guard `repair_topology_problems` is run on the measured ring pairs BEFORE any face is created and again after the surface is built; a refusal aborts without saving.
  4. Faces are created explicitly from `strip_faces`; no bridge operator, no smoothing of surviving vertices (survivor displacement is measured and must be 0), no projection.
New vertices carry nearest-vertex weights, UVs and shape-key positions: declared TEMPORARY in the report.  Writes <out>.retopo.json (and <out>.repair.json in the schema the clean-base gate reads), <out>.mesh.npz.
Refuses an existing output.
"""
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))              # the repository root, so `factory` imports inside Blender
sys.path.insert(0, str(Path(__file__).resolve().parent))
from retopo_select import select_region  # noqa: E402
from factory.avatar import region_retopo as RR  # noqa: E402
from factory.avatar.repair_quality import repair_topology_problems  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(SPEC["out"]):
    raise SystemExit("REFUSED: output exists; builds are immutable")


def _die(t, v, tb):
    import traceback
    traceback.print_exception(t, v, tb)
    sys.stdout.flush()
    os._exit(1)


sys.excepthook = _die
body = bpy.data.objects["Beeruz_Body"]
me = body.data
REP = {"schema": "af-base-v1-region-retopo/1", "spec": SPEC, "bands": {}, "regions": {}, "temporary_data": []}
STEPS = {"schema": "af-region-retopo/1", "bands": {}}


def log(*a):
    print("[retopo]", *a, flush=True)


def progress(tag, centre=None, scale=None):
    """One progress line on the writer's stdout (the progress window tails it).  Headless Blender has no viewport, so nothing is rendered or saved here."""
    print(f"PROGRESS {tag}", flush=True)


n0 = len(me.vertices)
co0 = np.empty(n0 * 3, np.float32)
me.vertices.foreach_get("co", co0)
BASE = co0.reshape(-1, 3).astype(np.float64)
ref = np.load(SPEC["geometry_reference_npz"])["co"].astype(np.float64)
assert len(ref) == n0 and np.abs(ref - BASE).max() == 0, "the checkpoint is not the declared geometry reference"
centre0 = SPEC["regions"][0].get("view_centre", [0, 0.02, 1.0])
progress("00_start", centre0, SPEC["regions"][0].get("view_scale", 0.4))


def smooth01(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def retopo_region(bm, R):
    name = R["name"]
    origin = np.array(R["origin"], float)
    axis = np.array(R["axis"], float)
    axis /= np.linalg.norm(axis)
    refv = np.array(R.get("ref", [0, 0, 1.0]), float)
    if abs(np.dot(refv, axis)) > 0.9:
        refv = np.array([1.0, 0, 0])
    u = np.cross(axis, refv)
    u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    lo, hi = np.array(R["box"][0]), np.array(R["box"][1])
    info = {"box": R["box"]}

    def inbox(p):
        return bool(np.all(p >= lo - 1e-9) and np.all(p <= hi + 1e-9))

    verts = list(bm.verts)
    vco = np.array([v.co[:] for v in verts])
    dl = bm.verts.layers.deform.active
    wts = [dict(v[dl].items()) if dl is not None else {} for v in verts]
    uvl = bm.loops.layers.uv.active
    uvs = []
    for v in verts:
        got = None
        for l2 in v.link_loops:
            got = tuple(l2[uvl].uv)
            break
        uvs.append(got)
    kd = KDTree(len(verts))
    for i, p in enumerate(vco):
        kd.insert(Vector(p), i)
    kd.balance()
    vid = {v: i for i, v in enumerate(verts)}
    pre_faces = set(bm.faces)

    bm.normal_update()
    sel, protected_verts = select_region(bm, R, info, origin, axis, u, w, log)
    if R.get("selection_faces"):                              # the face set recorded by the interface-preparation stage (face indices are stable: that stage changes no topology)
        rec = json.load(open(R["selection_faces"]))
        bm.faces.ensure_lookup_table()
        sel = [bm.faces[i] for i in rec["selection_faces"]]
        info["selection_from"] = R["selection_faces"]
    proj_bvh = None
    if R.get("project_band_mm"):
        # PROJECTION SURFACE (Codex d5ce#4): the approved head surface that the replacement band covers = the replaced faces made only of head-owned vertices (index < head_surface_vertex_max), minus
        # faces next to a fold or a sliver (their own shape is the defect being repaired).  New rows near the head loop are blended onto it, so the underside changes topology and continuity, not form.
        vmax = int(R["head_surface_vertex_max"])
        bm.verts.index_update()
        fold_deg = float(R.get("project_exclude_fold_deg", 45.0))
        okf, nbad = [], 0
        for f in sel:
            if not all(v.index < vmax for v in f.verts):
                continue
            bad = min(lp.calc_angle() for lp in f.loops) < math.radians(10.0)
            for e in f.edges:
                for g in e.link_faces:
                    if g is not f and math.degrees(math.acos(max(-1.0, min(1.0, f.normal.dot(g.normal))))) > fold_deg:
                        bad = True
            if bad:
                nbad += 1
            else:
                okf.append(f)
        pmap, pverts, ppolys = {}, [], []
        for f in okf:
            ids = []
            for v in f.verts:
                if v not in pmap:
                    pmap[v] = len(pverts)
                    pverts.append(Vector(v.co))
                ids.append(pmap[v])
            ppolys.append(ids)
        proj_bvh = BVHTree.FromPolygons(pverts, ppolys)
        info["projection_surface"] = {"faces": len(okf), "excluded_fold_or_sliver_faces": nbad, "head_surface_vertex_max": vmax}
        log("projection surface", info["projection_surface"])
    info["faces_deleted"] = len(sel)
    bmesh.ops.delete(bm, geom=sel, context="FACES_ONLY")
    bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces], context="EDGES")
    loose = [v for v in bm.verts if not v.link_edges]
    info["vertices_removed"] = len(loose)
    bmesh.ops.delete(bm, geom=loose, context="VERTS")
    adj = {}
    for e in bm.edges:
        if len(e.link_faces) == 1:
            adj.setdefault(e.verts[0], []).append(e.verts[1])
            adj.setdefault(e.verts[1], []).append(e.verts[0])
    seen, comps = set(), []
    for v0 in list(adj):
        if v0 in seen:
            continue
        st, comp = [v0], []
        while st:
            x = st.pop()
            if x in seen:
                continue
            seen.add(x)
            comp.append(x)
            st += adj[x]
        comps.append(comp)
    if len(comps) != 2 or any(len(adj[v]) != 2 for v in adj):
        raise SystemExit(f"REFUSED region {name}: need exactly two clean boundary loops, got {[len(c) for c in comps]}")

    def walk(comp):
        start = comp[0]
        order, prev, cur = [start], None, start
        while True:
            nx = [x for x in adj[cur] if x is not prev]
            nx = nx[0] if nx else None
            if nx is None or nx is start or len(order) > len(comp):
                break
            order.append(nx)
            prev, cur = cur, nx
        return order

    def axial(vs):
        return float(np.mean([(np.array(v.co[:]) - origin) @ axis for v in vs]))

    def ang_of(p):
        d = np.array(p) - origin
        return math.atan2(d @ w, d @ u)

    def ccw(order):
        pts = np.array([[(np.array(v.co[:]) - origin) @ u, (np.array(v.co[:]) - origin) @ w] for v in order])
        area = 0.5 * np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
        return order if area > 0 else order[::-1]

    comps.sort(key=axial)
    LO, UP = ccw(walk(comps[0])), ccw(walk(comps[1]))
    # the DENSER loop is ring 0 of the chain: if it is the upper one, work with the axis reversed
    flipped = len(UP) > len(LO)
    if flipped:
        axis = -axis
        u = np.cross(axis, refv if abs(np.dot(refv, axis)) < 0.9 else np.array([1.0, 0, 0]))
        u /= np.linalg.norm(u)
        w = np.cross(axis, u)
        LO, UP = ccw(UP), ccw(LO)
    info["flipped_axis"] = bool(flipped)
    bd = np.array(R.get("back_dir", [0, 1, 0]), float)

    def start_index(order):                                   # anatomical landmark: the loop vertex farthest toward `back_dir` (the back midline)
        return int(np.argmax([(np.array(v.co[:]) - origin) @ bd for v in order]))
    iA, iB = start_index(LO), start_index(UP)
    LO, UP = LO[iA:] + LO[:iA], UP[iB:] + UP[:iB]
    nA, nB = len(LO), len(UP)
    LC = np.array([v.co[:] for v in LO])
    UC = np.array([v.co[:] for v in UP])

    def smooth_loop(C):
        S = C.copy()
        for _ in range(R.get("loop_smooth_passes", 4)):
            k = R.get("loop_smooth_window", 5)
            ker = np.ones(k) / k
            S = np.stack([np.convolve(np.r_[S[-(k // 2):, i], S[:, i], S[:(k // 2), i]], ker, mode="valid") for i in range(3)], 1)
        return S

    def arcfun(C):
        """closed polyline of the SMOOTHED loop parametrised by normalised arc length u in [0,1); returns (F(u), u_of_each_vertex, perimeter)"""
        S = smooth_loop(C)
        seg = np.linalg.norm(np.roll(S, -1, 0) - S, axis=1)
        cum = np.r_[0.0, np.cumsum(seg)]
        uk = cum[:-1] / cum[-1]
        ux = np.r_[uk, 1.0]
        return (lambda u: np.stack([np.interp(np.asarray(u) % 1.0, ux, np.r_[S[:, i], S[0, i]]) for i in range(3)], 1)), uk, float(cum[-1])
    Af, uA, perA = arcfun(LC)
    Bf, uB, perB = arcfun(UC)

    def tangents(order, sign, C):
        """cross-boundary loft direction at each interface vertex, from the SURVIVING adjacent surface (the edges leaving the loop into it), with the component along the boundary circumference removed"""
        out = []
        for v in order:
            nb = [e.other_vert(v).co - v.co for e in v.link_edges if len(e.link_faces) == 2]
            t = np.array((sum(nb, Vector()) / len(nb))[:]) if nb else np.zeros(3)
            out.append(t)
        T_ = np.array(out)
        circ = smooth_loop(C)
        circ = np.roll(circ, -1, 0) - np.roll(circ, 1, 0)                       # circumference direction of the smoothed loop
        T_ = RR.project_off_circumference(T_, circ)
        for _ in range(3):
            T_ = (np.roll(T_, 1, 0) + 2 * T_ + np.roll(T_, -1, 0)) / 4.0
        T_ = RR.project_off_circumference(T_, circ)
        return sign * T_

    def tanfun(uk, T_):
        ux = np.r_[uk, 1.0]
        return lambda u: np.stack([np.interp(np.asarray(u) % 1.0, ux, np.r_[T_[:, i], T_[0, i]]) for i in range(3)], 1)
    Atf, Btf = tanfun(uA, tangents(LO, -1.0, LC)), tanfun(uB, tangents(UP, +1.0, UC))
    # the smoothed loops only parametrise and inform tangents: the replacement must meet the ACTUAL interface vertices exactly, so the residual (actual - smoothed) is carried into the first/last rows and fades inward
    resA, resB = tanfun(uA, LC - smooth_loop(LC)), tanfun(uB, UC - smooth_loop(UC))
    tscale = R.get("tangent_scale", 0.8)
    RP = R.get("residual_power", 3)

    def hermite(us, s_):
        P0, P1 = Af(us), Bf(us)
        D = np.linalg.norm(P1 - P0, axis=1)[:, None]
        m0, m1 = Atf(us) * D * tscale, Btf(us) * D * tscale
        h00, h10, h01, h11 = 2 * s_ ** 3 - 3 * s_ ** 2 + 1, s_ ** 3 - 2 * s_ ** 2 + s_, -2 * s_ ** 3 + 3 * s_ ** 2, s_ ** 3 - s_ ** 2
        return h00 * P0 + h10 * m0 + h01 * P1 + h11 * m1 + (1 - s_) ** RP * resA(us) + s_ ** RP * resB(us)

    # --- 1. matched rings first: counts, angles, heights, then the guard
    # a ROUGH interface loop (stair-stepped cut: its true edge length exceeds perimeter-of-smoothed-ring / count) cannot be met by a ring of the same count without a spacing jump, so the last
    # interior ring carries FEWER vertices (spacing matched, count ratio capped) and one explicit strip with isolated triangles takes it up to the loop's own vertex count.
    perB_actual = float(np.linalg.norm(np.roll(UC, -1, 0) - UC, axis=1).sum())
    rough = perB_actual / perB
    nB_row = nB
    if rough > R.get("rough_loop_ratio", 1.10):
        nB_row = max(int(round(nB / R.get("rough_count_ratio", 1.12))), int(round(nB * perB / perB_actual)))
    info["interface_roughness"] = round(rough, 3)
    counts = RR.count_schedule(nA, nB_row, R.get("max_step_ratio", 1.10), R.get("hold", 1))
    if nB_row != nB:
        counts = counts + [nB]
    info["rough_last_ring"] = nB_row
    Rn = len(counts) - 1
    H = max(float(np.mean((UC - origin) @ axis) - np.mean((LC - origin) @ axis)), 1e-6)
    s_pos = [0.0]
    for k in range(Rn):
        pk = perA + s_pos[-1] * (perB - perA)                  # ring spacing ~ perimeter / count: row heights follow the local edge size
        grade = 1.0 + (R.get("head_row_gain", 1.0) - 1.0) * (k / max(Rn - 1, 1))            # row height grows toward the head loop so the last rows are taller than its stair amplitude
        s_pos.append(s_pos[-1] + (pk / counts[k]) / H * grade)
    s_pos = np.array(s_pos) / s_pos[-1]
    # ring vertices live in an INDEX-FRACTION coordinate v (vertex i of n sits at i/n, so the last ring pairs one-to-one with the sparse loop's vertices and the slant of a reduction strip is bounded and measured).  The arc-length parameter of ring k is the warp
    # u = (1-s_k)*PhiA(v) + s_k*PhiB(v), where PhiA / PhiB map index fraction -> arc position of the dense / sparse loop's own vertices: the first ring lands on the dense loop's vertices and the last on
    # the sparse loop's vertices, however unevenly each loop's vertices are spaced, and the distribution blends smoothly in between (no sheared end strips).
    PhiA = lambda v: np.interp(np.asarray(v) % 1.0, np.r_[np.arange(nA) / nA, 1.0], np.r_[uA, 1.0])
    PhiB = lambda v: np.interp(np.asarray(v) % 1.0, np.r_[np.arange(nB) / nB, 1.0], np.r_[uB, 1.0])
    v_chain = [np.arange(nA) / nA]
    plan, history, slants = [], [], []
    for k in range(Rn):
        a_, b_ = counts[k], counts[k + 1]
        if b_ == a_:
            v_chain.append(v_chain[-1].copy())
            plan.append(None)
        elif b_ > a_:                                          # the strip that takes the last ring up to the rough loop's own count: built from the denser (loop) side
            sites = RR.reduction_sites(b_, b_ - a_, k, avoid=history)
            faces_k, merged = RR.strip_faces(b_, a_, k, 0, avoid=history)
            history.append([x / b_ for x in sites])
            plan.append((faces_k, merged, True))
            v_chain.append(np.arange(b_) / b_)
            slants.append(RR.strip_slant(merged, b_, a_))
        else:
            sites = RR.reduction_sites(a_, a_ - b_, k, avoid=history)
            faces_k, merged = RR.strip_faces(a_, b_, k, 0, avoid=history)
            history.append([x / a_ for x in sites])
            plan.append((faces_k, merged, False))
            v_chain.append(np.arange(b_) / b_)
            slants.append(RR.strip_slant(merged, a_, b_))
    ring_positions = []
    proj_moves = []
    for k in range(Rn + 1):
        if k == 0:
            ring_positions.append(LC.copy())
        elif k == Rn:
            ring_positions.append(UC.copy())
        else:
            sk_ = float(s_pos[k])
            u_k = (1 - sk_) * PhiA(v_chain[k]) + sk_ * PhiB(v_chain[k])
            P_k = hermite(u_k, sk_)
            if proj_bvh is not None:
                Wb = float(R["project_band_mm"]) / 1000.0
                Dk = np.linalg.norm(Bf(u_k) - Af(u_k), axis=1)
                dist_head = (1 - sk_) * Dk                                   # approximate surface distance of this row from the head loop
                for i_ in range(len(P_k)):
                    wgt = float(smooth01(1.0 - dist_head[i_] / Wb))
                    if wgt <= 0.0:
                        continue
                    hit = proj_bvh.find_nearest(Vector(P_k[i_]))
                    if hit[0] is None or hit[3] > Wb:
                        continue
                    q = np.array(hit[0][:])
                    mv = wgt * (q - P_k[i_])
                    P_k[i_] = P_k[i_] + mv
                    proj_moves.append(float(np.linalg.norm(mv)))
            ring_positions.append(P_k)
    if proj_bvh is not None:
        info["projection"] = {"band_mm": R["project_band_mm"], "vertices_projected": len(proj_moves), "max_move_mm": round(max(proj_moves, default=0.0) * 1000, 3),
                              "p95_move_mm": round(float(np.percentile(proj_moves, 95)) * 1000, 3) if proj_moves else 0.0}
        log("projection", info["projection"])
    steps = RR.step_report(ring_positions, name, 0.0)
    info["ring_counts"] = counts
    info["strips"] = Rn
    info["interface_loops"] = [nA, nB]
    fails = repair_topology_problems(steps)
    info["guard_before_build"] = fails
    log("guard before build", name, "counts", counts, "failures", len(fails))
    if fails:
        raise SystemExit("REFUSED by the factory transition guard before any face was created: " + "; ".join(fails[:4]))

    # --- 2. build vertices and explicit faces
    rows = [LO]
    new_verts = set()
    for k in range(1, Rn):
        row = [bm.verts.new(Vector(p)) for p in ring_positions[k]]
        rows.append(row)
        new_verts.update(row)
    # last ring = the sparse loop's vertices, rotated to the best cyclic alignment with the chain's last interior ring
    shift_end = 0                                              # ring Rn-1 vertex j <-> sparse loop vertex j (both start at the landmark, both uniform in index)
    info["max_strip_slant_vertices"] = round(max(slants), 3) if slants else 0.0
    if slants and max(slants) > 1.6:
        raise SystemExit(f"REFUSED region {name}: a reduction strip slants by {max(slants):.2f} vertices (limit 1.6)")
    UPr = UP[shift_end:] + UP[:shift_end]
    rows.append(UPr)
    new_faces = []
    for k in range(Rn):
        A, B = rows[k], rows[k + 1]
        if plan[k] is None:
            if len(A) != len(B):
                raise SystemExit("internal: hold strip with unequal counts")
            for i in range(len(A)):
                j = (i + 1) % len(A)
                new_faces.append(bm.faces.new((A[i], A[j], B[j], B[i])))
        else:
            faces_k, merged, swapped = plan[k]
            dense, sparse = (B, A) if swapped else (A, B)
            for f in faces_k:
                new_faces.append(bm.faces.new(tuple((dense if r == 'a' else sparse)[i] for r, i in f)))
    info["faces_created"] = len(new_faces)
    info["vertices_created"] = len(new_verts)
    info["triangles_created"] = sum(1 for f in new_faces if len(f.verts) == 3)
    info["shift_end"] = shift_end

    # --- 3. temporary data on the new vertices (declared)
    sk = [bm.verts.layers.shape[kk] for kk in bm.verts.layers.shape.keys()]
    for v in new_verts:
        _, idx, _ = kd.find(v.co)
        if dl is not None:
            v[dl].clear()
            for g, wgt in wts[idx].items():
                v[dl][g] = wgt
        for lay in sk:
            v[lay] = v.co.copy()
    for f in new_faces:
        f.material_index = R.get("material_index", 0)
        f.smooth = True
        for l in f.loops:
            _, idx, _ = kd.find(l.vert.co)
            if uvs[idx] is not None:
                l[uvl].uv = uvs[idx]

    # --- 4. accounting: no survivor may move, nothing may leave the box
    moved, maxd = 0, 0.0
    for v, i in vid.items():
        if v.is_valid:
            d = float(np.linalg.norm(np.array(v.co[:]) - vco[i]))
            if d > 1e-9:
                moved += 1
                maxd = max(maxd, d)
    for v in new_verts:
        if not inbox(np.array(v.co[:])):
            raise SystemExit(f"REFUSED region {name}: a new vertex lies outside the declared box")
    info.update({"surviving_vertices_moved": moved, "max_displacement_of_survivors_mm": round(maxd * 1000, 3)})
    written = [np.array([v.co[:] for v in r]) for r in rows]                     # the rows Blender WROTE, interface rows included; never the planned rows
    ep = [RR.endpoint_plan_error_mm(ring_positions[0], written[0]), RR.endpoint_plan_error_mm(ring_positions[Rn], written[Rn])]
    info["endpoint_plan_error_mm"] = ep
    if max(ep) > RR.ENDPOINT_EPS_MM:
        raise SystemExit(f"REFUSED region {name}: the written interface rows differ from the planned rows by {ep} mm (shared interface vertices must match exactly)")
    final_steps = RR.step_report(written, name, maxd * 1000)
    ff = repair_topology_problems(final_steps)
    info["guard_after_build"] = ff
    if ff:
        raise SystemExit("REFUSED by the factory transition guard after the surface was built: " + "; ".join(ff[:4]))
    STEPS["bands"].update(final_steps["bands"])
    REP["temporary_data"].append(f"{name}: {len(new_verts)} new vertices carry nearest-vertex weights, UVs and shape-key copies")
    REP["regions"][name] = info
    REP["bands"].update(final_steps["bands"])
    bm.normal_update()
    log("region", name, {k: v for k, v in info.items() if k not in ("box", "ring_counts")})
    return new_faces


bm = bmesh.new()
bm.from_mesh(me)
bm.verts.ensure_lookup_table()
bm.faces.ensure_lookup_table()
all_new = []
for R_ in SPEC["regions"]:
    all_new += retopo_region(bm, R_)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    progress("step_" + R_["name"], R_.get("view_centre", [0, 0.02, 1.0]), R_.get("view_scale", 0.4))
old_normals = {f: f.normal.copy() for f in bm.faces if f not in set(all_new)}
bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
bm.normal_update()
flipped_old = sum(1 for f, nrm in old_normals.items() if f.is_valid and f.normal.dot(nrm) < 0)
REP["orientation"] = {"old_faces_flipped_by_recalc": flipped_old}
if flipped_old:
    raise SystemExit(f"REFUSED: recalculating normals flipped {flipped_old} preserved faces")
bm.faces.ensure_lookup_table()
bm.verts.index_update()
new_set = set(all_new)
seam_co = np.array([v.co[:] for v in bm.verts])
seam_faces = [[v.index for v in f.verts] for f in bm.faces]
seam = RR.seam_measures(seam_co, seam_faces, [f in new_set for f in bm.faces])
REP["seam"] = seam
REP["seam_outliers"] = RR.seam_outliers(seam_co, seam_faces, [f in new_set for f in bm.faces])
log("seam outliers", len(REP["seam_outliers"]), [(o["mid_m"], o["dihedral_deg"]) for o in REP["seam_outliers"][:12]])
seam_fail = RR.seam_problems(seam)
REP["seam_problems"] = seam_fail
log("seam", seam, "problems", seam_fail)
interior = RR.interior_measures(seam_co, seam_faces, [f in new_set for f in bm.faces])
REP["interior"] = interior
REP["interior_outliers"] = RR.interior_outliers(seam_co, seam_faces, [f in new_set for f in bm.faces])
interior_fail = RR.interior_problems(interior)
REP["interior_problems"] = interior_fail
log("interior", interior, "problems", interior_fail, [(o["mid_m"], o["dihedral_deg"]) for o in REP["interior_outliers"][:8]])
seam_fail = seam_fail + interior_fail
if seam_fail:
    REP["diagnostic_only"] = "REFUSED by the seam guard: this file exists for inspection only, is not a candidate and must never be registered, previewed as one or used as an input"
    json.dump(REP, open(SPEC["out"] + ".seam_refused.json", "w"), indent=1, default=str)
    np.savez(SPEC["out"].replace(".blend", "_REFUSED_DIAGNOSTIC.blend") + ".mesh.npz", co=seam_co.astype(np.float32), poly_verts=np.array([i for f in seam_faces for i in f], np.int32), poly_sizes=np.array([len(f) for f in seam_faces], np.int32),
             new_face=np.array([f in new_set for f in bm.faces], bool))
    bm.to_mesh(me)
    bpy.ops.wm.save_as_mainfile(filepath=SPEC["out"].replace(".blend", "_REFUSED_DIAGNOSTIC.blend"))
    _sr_stage_report.write_stage_report(_SRPath(SPEC["out"].replace(".blend", "_REFUSED_DIAGNOSTIC.blend")), stage='base_v1_region_retopo')
    raise SystemExit("REFUSED by the seam guard (written surface vs surviving surface): " + "; ".join(seam_fail[:4]))
new_face_mask = np.array([f in new_set for f in bm.faces], bool)
nb_ = sum(1 for e in bm.edges if len(e.link_faces) == 1)
nm_ = sum(1 for e in bm.edges if len(e.link_faces) > 2)
REP["topology"] = {"boundary_edges": nb_, "non_manifold_edges": nm_, "vertices": len(bm.verts), "faces": len(bm.faces)}
if nb_ or nm_:
    raise SystemExit(f"REFUSED: result is not a closed manifold (boundary {nb_}, non-manifold {nm_})")
bm.to_mesh(me)
bm.free()
me.update()

nf = len(me.vertices)
co = np.empty(nf * 3, np.float32)
me.vertices.foreach_get("co", co)
co = co.reshape(-1, 3)
boxes = {R_["name"]: R_["box"] for R_ in SPEC["regions"]}
np.savez(SPEC["out"] + ".mesh.npz", co=co, poly_verts=np.array([v for p in me.polygons for v in p.vertices], np.int32), poly_sizes=np.array([p.loop_total for p in me.polygons], np.int32),
         poly_mat=np.array([p.material_index for p in me.polygons], np.int32), template_slots=np.array([i for i, m in enumerate(me.materials) if m and m.name == SPEC["template_material"]], np.int32), new_face=new_face_mask)
json.dump(boxes, open(SPEC["out"] + ".repair_boxes.json", "w"), indent=1)
progress("99_done", centre0, SPEC["regions"][0].get("view_scale", 0.4))
bpy.ops.wm.save_as_mainfile(filepath=SPEC["out"])
_sr_stage_report.write_stage_report(_SRPath(SPEC["out"]), stage='base_v1_region_retopo')
json.dump(REP, open(SPEC["out"] + ".repair.json", "w"), indent=1, default=str)
json.dump(REP, open(SPEC["out"] + ".retopo.json", "w"), indent=1, default=str)
log("saved", SPEC["out"])
