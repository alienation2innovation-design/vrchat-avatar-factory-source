"""One fresh forearm-garment REPLACE candidate, from foundation B.

Gary's ruling of 2026-09-17: rebuild to the binding Meshy-master
placement. The 4.11-lineage exposed-wrist placement and the v1/v2 cuff
masks are SUPERSEDED_FOR_SHOWCASE and preserved unchanged.

What this writer does, per side:

1. deletes the COMPLETE old fused forearm garment through the v3 mask,
   which spans the garment's own measured extent -- no station cut
   through either end;
2. reconstructs the underlying arm skin across the whole replaced
   region as an ORDERLY RING SURFACE. Rings every ~3.5 mm, quads from
   one ring to the next, and a zipper band at each end that merges the
   ring into the body's own boundary loop. The loft is built vertex by
   vertex, so the widest thing it can make is one rim edge -- there is
   no step at which a giant facet could appear;
3. installs exactly ONE continuous garment shell per side, extracted
   from the Meshy master's own connected component, so the ornamented
   distal region and the proximal raised trim arrive together on one
   object and the trim is never split out;
4. keeps the garment at the master's placement and proportion. Where
   the reconstructed skin would reach it, the SKIN is drawn in.

    blender --background --python \\
        blender_scripts/qa/forearm_garment_build.py -- \\
        --b <B.blend> --master <master.blend> --mask <v3.json> \\
        --offset "[x,y,z]" --out <dir>
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "authoring"))

from stage_report import write_stage_report  # noqa

RING_PITCH_MM = 3.5
SECTORS = 64
CLEARANCE_MM = 1.2
#: B's rims are not smooth rings: adjacent rim vertices sit 46 mm and
#: 60 mm from the axis, because the robe sleeve is fused to the arm
#: there. A loft that meets such a rim in one row of triangles shows
#: that step as spikes. Relaxing the reconstructed vertices -- and only
#: those -- lets the surface flare into the rim instead.
#: relaxed in the MIDDLE and left alone at the rims. Smoothing the rim
#: rows flattens the very step the loft has to follow, which turns the
#: robe sleeve's edge into tabs standing over a trough.
SMOOTH_ROUNDS = 14
SMOOTH_RIM = 0.0
SMOOTH_MID = 0.30
MASTER_COMPONENT = {"Left": 8, "Right": 9}


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def face_digest(idx):
    return hashlib.sha256(
        ",".join(str(int(i)) for i in sorted(idx)).encode()).hexdigest()


def limb_frame(arm, M, side):
    hh = np.array(arm.data.bones["%sHand" % side].head_local) \
        @ M[:3, :3].T + M[:3, 3]
    lh = np.array(arm.data.bones["%sLowerArm" % side].head_local) \
        @ M[:3, :3].T + M[:3, 3]
    ax = (hh - lh) / np.linalg.norm(hh - lh)
    prox = -ax
    ref = np.array([0.0, 0.0, 1.0])
    e1 = ref - prox * float(ref @ prox)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(prox, e1)
    return hh, prox, e1, e2


def cyl(p, hh, prox, e1, e2):
    d = np.atleast_2d(p) - hh
    s = d @ prox
    r = d - np.outer(s, prox)
    x = r @ e1
    y = r @ e2
    return s * 1000.0, np.hypot(x, y) * 1000.0, np.arctan2(y, x)


def split_loops(edges):
    nxt = {}
    for a, b in edges:
        nxt.setdefault(a, set()).add(b)
        nxt.setdefault(b, set()).add(a)
    seen = set()
    groups = []
    for v in list(nxt):
        if v in seen:
            continue
        comp = set()
        stack = [v]
        while stack:
            c = stack.pop()
            if c in comp:
                continue
            comp.add(c)
            stack.extend(w for w in nxt[c] if w not in comp)
        seen |= comp
        groups.append([e for e in edges if e[0] in comp])
    return groups


def order_loop(edges):
    nxt = {}
    for a, b in edges:
        nxt.setdefault(a, []).append(b)
        nxt.setdefault(b, []).append(a)
    if any(len(v) != 2 for v in nxt.values()):
        return None
    start = min(nxt)
    cyc = [start]
    prev, cur = None, start
    while True:
        a, b = nxt[cur]
        nx = a if a != prev else b
        if nx == start:
            break
        cyc.append(nx)
        prev, cur = cur, nx
        if len(cyc) > len(nxt):
            return None
    return cyc if len(cyc) == len(nxt) else None


def unwrapped(th):
    """Cumulative angle travelled around a cycle, starting at 0."""
    n = len(th)
    cum = np.zeros(n + 1)
    for i in range(n):
        d = (th[(i + 1) % n] - th[i]) % (2 * np.pi)
        cum[i + 1] = cum[i] + d
    return cum


def zipper(a_ids, a_par, b_ids, b_par):
    """Triangles merging two cycles walked in their OWN edge order.

    Sorting a jagged rim by angle does not give its edges -- it gives
    chords between vertices that may not be joined at all, and every
    real edge it skips stays a hole. So both cycles are walked in their
    true order and merged on a normalised parameter: each rim edge and
    each ring edge is consumed exactly once, and the band closes.
    """
    n, m = len(a_ids), len(b_ids)
    i = j = 0
    tris = []
    while i < n or j < m:
        pa = a_par[i + 1] if i < n else 2.0
        pb = b_par[j + 1] if j < m else 2.0
        if pa <= pb:
            tris.append((a_ids[i % n], a_ids[(i + 1) % n], b_ids[j % m]))
            i += 1
        else:
            tris.append((a_ids[i % n], b_ids[(j + 1) % m], b_ids[j % m]))
            j += 1
    return tris


def arc_param(pts):
    """Cumulative chord length around a cycle, normalised to [0, 1]."""
    d = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    c = np.concatenate([[0.0], np.cumsum(d)])
    return c / c[-1]


def ring_profile(th, cyc_th, values):
    """Interpolate a per-rim quantity onto the ring's sector angles."""
    o = np.argsort(cyc_th)
    tt = np.concatenate([cyc_th[o] - 2 * np.pi, cyc_th[o],
                         cyc_th[o] + 2 * np.pi])
    vv = np.concatenate([values[o], values[o], values[o]])
    if vv.ndim == 1:
        return np.interp(th, tt, vv)
    return np.stack([np.interp(th, tt, vv[:, k])
                     for k in range(vv.shape[1])], axis=1)


def main() -> int:  # noqa: C901
    import bpy
    import bmesh
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree

    args = _args()
    out_dir = Path(args["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    b_src = Path(args["b"]).resolve()
    master = Path(args["master"]).resolve()
    mask = json.loads(Path(args["mask"]).read_text(encoding="utf-8"))
    off = np.array(json.loads(args["offset"]), dtype=np.float64)

    cand = out_dir / "forearm-garment-replaced.blend"
    if cand.exists():
        raise SystemExit("REFUSED: %s exists; builds are immutable" % cand)
    shutil.copy2(b_src, cand)

    rep = {"schema": "af-forearm-garment-build/1",
           "operation": "REPLACE",
           "foundation_b": {"blend": b_src.name, "sha256": sha_file(b_src)},
           "master": {"blend": master.name, "sha256": sha_file(master)},
           "mask_record": Path(args["mask"]).name,
           "sides": {}, "refusals": []}

    bpy.ops.wm.open_mainfile(filepath=str(cand), load_ui=False)
    bpy.context.view_layer.update()
    body = max((o for o in bpy.data.objects if o.type == "MESH"),
               key=lambda o: len(o.data.polygons))
    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    M = np.array(arm.matrix_world, dtype=np.float64)
    me = body.data
    mw = np.array(body.matrix_world, dtype=np.float64)
    mwi = np.linalg.inv(mw)

    # ---- pre-state -----------------------------------------------------
    kbs = me.shape_keys.key_blocks
    key_names = [kb.name for kb in kbs]
    pre_n = len(me.vertices)
    pre_f = len(me.polygons)
    pre_keys = np.empty((len(kbs), pre_n, 3), dtype=np.float64)
    for i, kb in enumerate(kbs):
        buf = np.empty(pre_n * 3, dtype=np.float64)
        kb.data.foreach_get("co", buf)
        pre_keys[i] = buf.reshape(pre_n, 3)
    pre_basis_w = pre_keys[0] @ mw[:3, :3].T + mw[:3, 3]
    pre_pv = [list(p.vertices) for p in me.polygons]
    pre_mi = np.empty(pre_f, dtype=np.int32)
    me.polygons.foreach_get("material_index", pre_mi)
    vg_names = [g.name for g in body.vertex_groups]
    pre_w = {}
    for v in me.vertices:
        pre_w[v.index] = {vg_names[g.group]: g.weight for g in v.groups
                          if g.weight > 0.0}
    pre_verts = np.empty(pre_n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", pre_verts)
    pre_verts = pre_verts.reshape(pre_n, 3)
    rep["pre"] = {
        "vertices": pre_n, "faces": pre_f, "shape_keys": len(key_names),
        "basis_vs_vertices_max_mm": round(float(np.linalg.norm(
            pre_keys[0] - pre_verts, axis=1).max()) * 1000.0, 6)}
    # The Basis key is authoritative on this body and diverges from
    # mesh.vertices by millimetres. bmesh reads mesh.vertices, so the
    # loft is built in Basis space and mesh.vertices is put back
    # afterwards -- otherwise to_mesh writes the divergence into Basis.
    me.vertices.foreach_set("co", pre_keys[0].reshape(-1))
    me.update()

    uvl = me.uv_layers.active
    nl = len(me.loops)
    uvb = np.empty(nl * 2, dtype=np.float64)
    uvl.data.foreach_get("uv", uvb)
    uvb = uvb.reshape(nl, 2)
    ls = np.empty(pre_f, dtype=np.int32)
    lt = np.empty(pre_f, dtype=np.int32)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)

    masked = set()
    for side in ("Left", "Right"):
        ent = mask["sides"][side]
        ids = [int(i) for i in ent["face_ids"]]
        if face_digest(ids) != ent["digest_sha256"]:
            raise SystemExit("REFUSED: %s mask digest mismatch" % side)
        masked.update(ids)
        rep["sides"][side] = {"mask_faces": len(ids),
                              "mask_digest": ent["digest_sha256"],
                              "mask_station_mm": ent["station_mm"]}

    # per-vertex uv and material from the faces that SURVIVE, so the rim
    # carries skin, never the garment texels being removed
    vuv = np.zeros((pre_n, 2), dtype=np.float64)
    vuvn = np.zeros(pre_n, dtype=np.int32)
    vmat = {}
    for fi in range(pre_f):
        if fi in masked:
            continue
        s0, t0 = int(ls[fi]), int(lt[fi])
        for k in range(t0):
            v = pre_pv[fi][k]
            vuv[v] += uvb[s0 + k]
            vuvn[v] += 1
            vmat.setdefault(v, []).append(int(pre_mi[fi]))
    ok = vuvn > 0
    vuv[ok] /= vuvn[ok][:, None]

    kd = KDTree(pre_n)
    for i, p in enumerate(pre_basis_w):
        kd.insert(Vector(p), i)
    kd.balance()

    # ---- the master's garment component, per side ----------------------
    with bpy.data.libraries.load(str(master), link=False) as (sa, da):
        da.meshes = list(sa.meshes)
        da.objects = list(sa.objects)
    mob = None
    for o in da.objects:
        if o and o.type == "MESH" and len(o.data.polygons):
            if mob is None or len(o.data.polygons) > len(mob.data.polygons):
                mob = o
    bpy.context.collection.objects.link(mob)
    bpy.context.view_layer.update()
    mme = mob.data
    mmw = np.array(mob.matrix_world, dtype=np.float64)
    mn = len(mme.vertices)
    mvb = np.empty(mn * 3, dtype=np.float64)
    mme.vertices.foreach_get("co", mvb)
    mv = mvb.reshape(mn, 3) @ mmw[:3, :3].T + mmw[:3, 3] + off
    mpv = [list(p.vertices) for p in mme.polygons]
    par = list(range(mn))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for q in mpv:
        r0 = find(q[0])
        for v in q[1:]:
            s0 = find(v)
            if s0 != r0:
                par[s0] = r0
    mc = np.array([find(q[0]) for q in mpv], dtype=np.int64)
    roots, inv = np.unique(mc, return_inverse=True)
    sz = np.bincount(inv)
    order = np.argsort(-sz)
    rank = {int(roots[o]): i for i, o in enumerate(order)}
    mcomp = np.array([rank[int(c)] for c in mc], dtype=np.int32)
    muv = mme.uv_layers.active
    mnl = len(mme.loops)
    muvb = np.empty(mnl * 2, dtype=np.float64)
    muv.data.foreach_get("uv", muvb)
    muvb = muvb.reshape(mnl, 2)
    mls = np.empty(len(mpv), dtype=np.int32)
    mlt = np.empty(len(mpv), dtype=np.int32)
    mme.polygons.foreach_get("loop_start", mls)
    mme.polygons.foreach_get("loop_total", mlt)
    mmi = np.empty(len(mpv), dtype=np.int32)
    mme.polygons.foreach_get("material_index", mmi)

    garments = {}
    for side in ("Left", "Right"):
        sel = np.where(mcomp == MASTER_COMPONENT[side])[0]
        vmap = {}
        verts = []
        for f in sel:
            for v in mpv[f]:
                if v not in vmap:
                    vmap[v] = len(verts)
                    verts.append(v)
        co = [tuple(mv[v]) for v in verts]
        faces = [tuple(vmap[v] for v in mpv[f]) for f in sel]
        nm = bpy.data.meshes.new("ForearmGarment_%s" % side[0])
        nm.from_pydata(co, [], faces)
        nm.update()
        slots = sorted({int(mmi[f]) for f in sel})
        remap = {s: i for i, s in enumerate(slots)}
        for s in slots:
            nm.materials.append(mme.materials[s])
        nm.polygons.foreach_set(
            "material_index",
            np.array([remap[int(mmi[f])] for f in sel], dtype=np.int32))
        lay = nm.uv_layers.new(name="UVMap")
        buf = []
        for f in sel:
            s0, t0 = int(mls[f]), int(mlt[f])
            for k in range(t0):
                buf.extend(muvb[s0 + k])
        lay.data.foreach_set("uv", buf)
        att = nm.attributes.new("af_master_face", "INT", "FACE")
        att.data.foreach_set(
            "value", np.array([int(f) + 1 for f in sel], dtype=np.int32))
        nm.update()
        gob = bpy.data.objects.new("ForearmGarment_%s" % side[0], nm)
        bpy.context.collection.objects.link(gob)
        gob.parent = arm
        mod = gob.modifiers.new("Armature", "ARMATURE")
        mod.object = arm
        for g in arm.pose.bones:
            gob.vertex_groups.new(name=g.name)
        gw = np.array([v.co for v in nm.vertices], dtype=np.float64)
        for vi, p in enumerate(gw):
            acc, tot = {}, 0.0
            for _co, idx, dist in kd.find_n(Vector(p), 4):
                wt = 1.0 / max(dist, 1e-5)
                tot += wt
                for nm2, val in pre_w.get(idx, {}).items():
                    acc[nm2] = acc.get(nm2, 0.0) + val * wt
            for nm2, val in acc.items():
                vgp = gob.vertex_groups.get(nm2)
                if vgp is not None and val / tot > 1e-4:
                    vgp.add([vi], min(1.0, val / tot), "REPLACE")
        tri = []
        for p in nm.polygons:
            vs = list(p.vertices)
            for k in range(1, len(vs) - 1):
                tri.append((vs[0], vs[k], vs[k + 1]))
        hh0, prox0, e10, e20 = limb_frame(arm, M, side)
        gs, _gr, _gt = cyl(gw, hh0, prox0, e10, e20)
        garments[side] = {
            "object": gob, "faces": int(len(sel)),
            "vertices": int(len(verts)),
            "station_mm": [float(gs.min()), float(gs.max())],
            "bvh": BVHTree.FromPolygons([tuple(x) for x in gw], tri,
                                        all_triangles=True)}
    bpy.data.objects.remove(mob, do_unlink=True)

    # ---- delete, then loft ---------------------------------------------
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    oi = bm.verts.layers.int.new("af_orig_index")
    for v in bm.verts:
        v[oi] = v.index + 1
    src = (bm.faces.layers.int.get("af_source_face")
           or bm.faces.layers.int.new("af_source_face"))
    for f in bm.faces:
        f[src] = f.index + 1
    bmesh.ops.delete(bm, geom=[bm.faces[i] for i in sorted(masked)],
                     context="FACES")
    # ensure_lookup_table makes bm.verts[i] work; it does NOT renumber
    # v.index. Everything below keys on v.index, so renumber explicitly.
    for seq in (bm.verts, bm.edges, bm.faces):
        seq.ensure_lookup_table()
        seq.index_update()

    new_faces = []
    plan = {}
    for side in ("Left", "Right"):
        hh, prox, e1, e2 = limb_frame(arm, M, side)
        lo, hi = mask["sides"][side]["station_mm"]
        bedges = []
        for e in bm.edges:
            if len(e.link_faces) != 1:
                continue
            mid = (np.array(e.verts[0].co) + np.array(e.verts[1].co)) * 0.5
            midw = mid @ mw[:3, :3].T + mw[:3, 3]
            s, r, _t = cyl(midw, hh, prox, e1, e2)
            if lo - 15.0 <= s[0] <= hi + 15.0 and r[0] <= 90.0:
                bedges.append((e.verts[0].index, e.verts[1].index))
        groups = split_loops(bedges)
        if len(groups) != 2:
            rep["refusals"].append(
                "%s: %d boundary loops after deletion, expected 2"
                % (side, len(groups)))
            continue
        cycles = [order_loop(g) for g in groups]
        if any(c is None for c in cycles):
            rep["refusals"].append("%s: a boundary loop is not simple" % side)
            continue
        vobj = {v.index: v for v in bm.verts}
        info = []
        for c in cycles:
            pts = np.array([vobj[i].co for i in c], dtype=np.float64)
            s, r, t = cyl(pts @ mw[:3, :3].T + mw[:3, 3],
                          hh, prox, e1, e2)
            info.append({"cycle": c, "s": s, "r": r, "t": t,
                         "mid": float(np.median(s))})
        info.sort(key=lambda d: d["mid"])
        print("LOOPS %s %s" % (side, [(len(d["cycle"]), round(d["mid"], 2),
                                      round(float(d["s"].min()), 1),
                                      round(float(d["s"].max()), 1))
                                     for d in info]))
        dist, prx = info[0], info[1]
        length = prx["mid"] - dist["mid"]
        rings = max(4, int(round(length / RING_PITCH_MM)))
        th = np.linspace(-np.pi, np.pi, SECTORS, endpoint=False)
        gs_lo, gs_hi = garments[side]["station_mm"]

        uv_d = ring_profile(th, dist["t"],
                            np.array([vuv[v] for v in dist["cycle"]]))
        uv_p = ring_profile(th, prx["t"],
                            np.array([vuv[v] for v in prx["cycle"]]))
        r_d = ring_profile(th, dist["t"], dist["r"])
        r_p = ring_profile(th, prx["t"], prx["r"])
        s_d = ring_profile(th, dist["t"], dist["s"])
        s_p = ring_profile(th, prx["t"], prx["s"])

        failed = []
        ring_ids, ring_uv = [], []
        clamped = 0
        us = ([0.22 / rings] + [i / float(rings) for i in range(1, rings)]
              + [1.0 - 0.22 / rings])
        for u in us:
            st_i = s_d * (1 - u) + s_p * u
            r_i = r_d * (1 - u) + r_p * u
            uv_i = uv_d * (1 - u) + uv_p * u
            ids = []
            for j in range(SECTORS):
                axis_p = hh + prox * (st_i[j] / 1000.0)
                rad = (e1 * np.cos(th[j]) + e2 * np.sin(th[j]))
                p = axis_p + rad * (r_i[j] / 1000.0)
                # Only where the garment actually covers this station.
                # Past its rim the nearest point IS the rim, and pushing
                # the skin behind that plane pulls the whole arm in --
                # which is what left the surrounding faces standing out
                # as spikes above the garment.
                if gs_lo - 1.5 <= st_i[j] <= gs_hi + 1.5:
                    loc, nrm, _fi, dsq = garments[side]["bvh"].find_nearest(
                        Vector(p), 0.30)
                    if loc is not None:
                        loc = np.array(loc)
                        nrm = np.array(nrm)
                        signed = float((p - loc) @ nrm)
                        want = -CLEARANCE_MM / 1000.0
                        if signed > want:
                            p = p - nrm * (signed - want)
                            clamped += 1
                v = bm.verts.new(
                    Vector((p @ mwi[:3, :3].T + mwi[:3, 3]).tolist()))
                v[oi] = 0
                ids.append(v)
            ring_ids.append(ids)
            ring_uv.append(uv_i)
        bm.verts.ensure_lookup_table()
        bm.verts.index_update()

        def mk(vs, uvs):
            if len({id(v) for v in vs}) != len(vs):
                failed.append("degenerate")
                return
            try:
                f = bm.faces.new(vs)
            except ValueError:
                failed.append("duplicate")
                return
            f[src] = 0
            new_faces.append((f, uvs))

        for i in range(len(ring_ids) - 1):
            a, b2 = ring_ids[i], ring_ids[i + 1]
            ua, ub = ring_uv[i], ring_uv[i + 1]
            for j in range(SECTORS):
                k = (j + 1) % SECTORS
                mk((a[j], a[k], b2[k], b2[j]),
                   (ua[j], ua[k], ub[k], ub[j]))
        for d, ring, uvr in ((dist, ring_ids[0], ring_uv[0]),
                             (prx, ring_ids[-1], ring_uv[-1])):
            cyc = list(d["cycle"])
            pts = np.array([vobj[i].co for i in cyc], dtype=np.float64)
            tt = d["t"]
            # walk the rim the way the limb turns
            step = ((np.roll(tt, -1) - tt + np.pi) % (2 * np.pi)) - np.pi
            if step.sum() < 0:
                cyc = cyc[::-1]
                pts = pts[::-1]
                tt = tt[::-1]
            # start where the ring starts, so the band is not sheared
            k0 = int(np.argmin(np.abs(((tt - th[0] + np.pi)
                                       % (2 * np.pi)) - np.pi)))
            cyc = cyc[k0:] + cyc[:k0]
            pts = np.roll(pts, -k0, axis=0)
            rim = [vobj[i] for i in cyc]
            rim_uv = [vuv[i] for i in cyc]
            a_par = arc_param(pts)
            b_par = np.linspace(0.0, 1.0, len(ring) + 1)
            uvof = {id(v): uvv for v, uvv in zip(rim, rim_uv)}
            uvof.update({id(v): uvv for v, uvv in zip(ring, uvr)})
            for tri in zipper(rim, a_par, ring, b_par):
                mk(tri, tuple(uvof[id(v)] for v in tri))
        # relax the loft into the rim, moving reconstructed vertices only
        allring = [v for r_ in ring_ids for v in r_]
        weight = {}
        nr = len(ring_ids)
        for ri, r_ in enumerate(ring_ids):
            near = min(ri, nr - 1 - ri) / max(1.0, (nr - 1) / 2.0)
            wgt = SMOOTH_RIM + (SMOOTH_MID - SMOOTH_RIM) * min(1.0, near * 3)
            for v in r_:
                weight[id(v)] = wgt
        for _ in range(SMOOTH_ROUNDS):
            upd = []
            for v in allring:
                nb = [e.other_vert(v) for e in v.link_edges]
                if not nb:
                    continue
                avg = np.mean([np.array(n.co) for n in nb], axis=0)
                k = weight[id(v)]
                upd.append((v, np.array(v.co) * (1 - k) + avg * k))
            for v, p2 in upd:
                v.co = Vector(p2.tolist())
        # and hold the relaxed skin inside the garment again
        reclamped = 0
        for v in allring:
            pw = np.array(v.co) @ mw[:3, :3].T + mw[:3, 3]
            svv, _rr, _tt = cyl(pw, hh, prox, e1, e2)
            if not (gs_lo - 1.5 <= svv[0] <= gs_hi + 1.5):
                continue
            loc, nrm, _fi, _d = garments[side]["bvh"].find_nearest(
                Vector(pw), 0.30)
            if loc is None:
                continue
            signed = float((pw - np.array(loc)) @ np.array(nrm))
            want = -CLEARANCE_MM / 1000.0
            if signed > want:
                pw = pw - np.array(nrm) * (signed - want)
                v.co = Vector((pw @ mwi[:3, :3].T + mwi[:3, 3]).tolist())
                reclamped += 1
        plan[side] = {
            "uv_distal": uv_d, "th": th,
            "smoothing_rounds": SMOOTH_ROUNDS,
            "reclamped_after_smoothing": reclamped,
            "rings": rings, "sectors": SECTORS,
            "length_mm": round(float(length), 2),
            "ring_pitch_mm": round(float(length / rings), 2),
            "clamped_for_clearance": clamped,
            "faces_the_loft_could_not_create": len(failed),
            "rim_vertices": {"distal": len(dist["cycle"]),
                             "proximal": len(prx["cycle"])}}
        rep["sides"][side]["reconstruction"] = {
            k: v for k, v in plan[side].items()
            if k not in ("uv_distal", "th")}

    # outward winding, then record the uvs against stable face indices
    uv_plan = {}
    bm.faces.index_update()
    bm.verts.index_update()
    for f, uvs in new_faces:
        c = np.array(f.calc_center_median())
        cw = c @ mw[:3, :3].T + mw[:3, 3]
        n = np.array(f.normal) @ mw[:3, :3].T
        near = min(("Left", "Right"),
                   key=lambda s: abs(cyl(cw, *limb_frame(arm, M, s))[1][0]))
        hh, prox, e1, e2 = limb_frame(arm, M, near)
        d = cw - hh
        radial = d - (d @ prox) * prox
        if np.linalg.norm(radial) > 1e-9 and n @ radial < 0:
            f.normal_flip()
            uvs = tuple(reversed(uvs))
        uv_plan[f.index] = uvs
    bm.normal_update()
    new_face_ids = sorted(uv_plan)
    new_vert_ids = [v.index for v in bm.verts if v[oi] == 0]
    orig_of = np.array([v[oi] - 1 for v in bm.verts], dtype=np.int64)
    bm.to_mesh(me)
    bm.free()
    me.update()

    # ---- the post pass: keys, weights, uvs, materials ------------------
    post_n = len(me.vertices)
    post_f = len(me.polygons)
    post_co = np.empty(post_n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", post_co)
    post_co = post_co.reshape(post_n, 3)

    # every key block restored from the pre-state; a reconstructed vertex
    # takes its delta from the rim it was lofted between, so the skin
    # still moves with all 62 blocks
    post_w = post_co @ mw[:3, :3].T + mw[:3, 3]
    newset = set(new_vert_ids)
    nbrs = {}
    for vi in new_vert_ids:
        hits = kd.find_n(Vector(post_w[vi]), 4)
        tot = sum(1.0 / max(d, 1e-5) for _c, _i, d in hits)
        nbrs[vi] = [(i, (1.0 / max(d, 1e-5)) / tot) for _c, i, d in hits]
    # mesh.vertices goes back exactly as B had it; the reconstruction
    # keeps the Basis-space coordinates it was lofted in
    final = post_co.copy()
    basis = post_co.copy()
    for vi in range(post_n):
        o = orig_of[vi]
        if o >= 0:
            final[vi] = pre_verts[o]
            basis[vi] = pre_keys[0][o]
    me.vertices.foreach_set("co", final.reshape(-1))
    me.shape_keys.key_blocks[0].data.foreach_set("co", basis.reshape(-1))
    for ki, name in enumerate(key_names):
        if ki == 0:
            continue
        kb = me.shape_keys.key_blocks.get(name)
        if kb is None:
            kb = body.shape_key_add(name=name, from_mix=False)
        arr = basis.copy()
        for vi in range(post_n):
            o = orig_of[vi]
            if o >= 0:
                arr[vi] = pre_keys[ki][o]
        for vi in new_vert_ids:
            delta = np.zeros(3)
            for oidx, wt in nbrs[vi]:
                delta += (pre_keys[ki][oidx] - pre_keys[0][oidx]) * wt
            arr[vi] = basis[vi] + delta
        kb.data.foreach_set("co", arr.reshape(-1))
    me.update()

    for vi in new_vert_ids:
        acc = {}
        for oidx, wt in nbrs[vi]:
            for nm2, val in pre_w.get(int(oidx), {}).items():
                acc[nm2] = acc.get(nm2, 0.0) + val * wt
        for nm2, val in acc.items():
            vgp = body.vertex_groups.get(nm2)
            if vgp is not None and val > 1e-4:
                vgp.add([vi], min(1.0, val), "REPLACE")

    uvl = me.uv_layers.active
    pls = np.empty(post_f, dtype=np.int32)
    plt = np.empty(post_f, dtype=np.int32)
    me.polygons.foreach_get("loop_start", pls)
    me.polygons.foreach_get("loop_total", plt)
    flat = np.empty(len(me.loops) * 2, dtype=np.float64)
    uvl.data.foreach_get("uv", flat)
    flat = flat.reshape(-1, 2)
    post_mi = np.empty(post_f, dtype=np.int32)
    me.polygons.foreach_get("material_index", post_mi)
    skin_slot = {}
    for side in ("Left", "Right"):
        c = [vmat[v][0] for v in vmat
             if len(vmat[v]) and v < pre_n]
        skin_slot[side] = int(np.bincount(np.array(c)).argmax()) if c else 0
    for fi in new_face_ids:
        uvs = uv_plan[fi]
        s0, t0 = int(pls[fi]), int(plt[fi])
        for k in range(min(t0, len(uvs))):
            flat[s0 + k] = uvs[k]
        post_mi[fi] = skin_slot["Left"]
    uvl.data.foreach_set("uv", flat.reshape(-1))
    me.polygons.foreach_set("material_index", post_mi)
    me.update()

    # The straight line between the two rims crosses the atlas region the
    # old garment owned, so some reconstructed faces would sample garment
    # texels. Identity is lineage, but APPEARANCE is what Gary judges: a
    # face of reconstructed skin that reads as garment is re-pointed at
    # the skin its own rim uses, at its own angle.
    from matclass import classes_per_material, GARMENT_CLASSES
    from ornament_recover import mesh_arrays
    A2 = mesh_arrays(body)
    cls2 = classes_per_material(bpy, body, A2, 2)
    fixed = {"Left": 0, "Right": 0}
    cen_buf = np.empty(post_f * 3, dtype=np.float64)
    me.polygons.foreach_get("center", cen_buf)
    cen2 = cen_buf.reshape(post_f, 3) @ mw[:3, :3].T + mw[:3, 3]
    frames = {s2: limb_frame(arm, M, s2) for s2 in ("Left", "Right")}
    # The source is the wrist skin the master itself leaves bare --
    # stations 30-58 mm, where B carries no garment face at all -- and
    # never the rim, whose own texels are partly the garment being
    # removed.
    skin_prof = {}
    for s2 in ("Left", "Right"):
        hh2, prox2, e12, e22 = frames[s2]
        sc, rc, tc = cyl(cen2, hh2, prox2, e12, e22)
        pick = np.where((rc <= 75.0) & (sc >= 30.0) & (sc <= 58.0)
                        & ~np.isin(cls2, list(GARMENT_CLASSES)))[0]
        if not len(pick):
            continue
        prof = np.zeros((len(plan.get(s2, {"th": np.zeros(1)})["th"]), 2))
        for j, ang in enumerate(plan[s2]["th"]):
            k = pick[np.argmin(np.abs(
                ((tc[pick] - ang + np.pi) % (2 * np.pi)) - np.pi))]
            s0, t0 = int(pls[k]), int(plt[k])
            prof[j] = flat[s0:s0 + t0].mean(axis=0)
        skin_prof[s2] = prof
    # EVERY reconstructed face, not only the ones that read garment. A
    # rim-to-rim blend walks straight across the atlas region the old
    # garment owned, and even where it lands on skin it smears the
    # texture into long streaks along the arm. One coherent skin texel
    # per face, taken at that face's own angle, is what reads as skin.
    for fi in new_face_ids:
        near = min(("Left", "Right"),
                   key=lambda s2: abs(cyl(cen2[fi], *frames[s2])[1][0]))
        if near not in skin_prof:
            continue
        _s3, _r3, t3 = cyl(cen2[fi], *frames[near])
        th3 = plan[near]["th"]
        j = int(np.argmin(np.abs(((th3 - t3[0] + np.pi) % (2 * np.pi))
                                 - np.pi)))
        s0, t0 = int(pls[fi]), int(plt[fi])
        for k in range(t0):
            flat[s0 + k] = skin_prof[near][j]
        fixed[near] += 1
    uvl.data.foreach_set("uv", flat.reshape(-1))
    me.update()
    A3 = mesh_arrays(body)
    cls3 = classes_per_material(bpy, body, A3, 2)
    rep["reconstruction_texels"] = {
        "faces_repointed_at_skin": fixed,
        "reconstructed_faces_reading_garment_before":
            int(sum(1 for fi in new_face_ids
                    if cls2[fi] in GARMENT_CLASSES)),
        "reconstructed_faces_reading_garment_after":
            int(sum(1 for fi in new_face_ids
                    if cls3[fi] in GARMENT_CLASSES))}

    rep["post"] = {"vertices": post_n, "faces": post_f,
                   "reconstructed_faces": len(new_face_ids),
                   "reconstructed_vertices": len(new_vert_ids),
                   "shape_keys": len(me.shape_keys.key_blocks)}
    rep["garments"] = {s: {"object": g["object"].name,
                           "faces": g["faces"], "vertices": g["vertices"]}
                       for s, g in garments.items()}
    del newset

    (out_dir / "build-report.json").write_text(
        json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
    bpy.ops.wm.save_as_mainfile(filepath=str(cand))
    rep["stage_report"] = str(write_stage_report(cand, stage="forearm_garment_build"))
    print(json.dumps({k: rep[k] for k in
                      ("pre", "post", "garments", "sides", "refusals")},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
