"""Patch only the exact failing neighbourhoods. Everything else frozen.

m6 is REJECTED_VISUAL_WITH_PROGRESS and preserved. What is left in the
geometry is four named defects, not a surface: a 156 deg rim fold, a
141 deg interior fold, an aspect outlier, and the interior p99 sitting
at 30.93 against a limit of 30.

Each is located, a minimal ONE-RING neighbourhood is bound around it by
face id, and only that neighbourhood is rebuilt. Its outer boundary --
position and tangent both -- is the surrounding surface and never
moves, so every face that already passed comes through untouched. The
collar is not extended and the garment is not touched.

    blender --background --python \\
        blender_scripts/qa/forearm_skin_micropatch.py -- \\
        --candidate <m6.blend> --frozen <diagnose.json> --out <dir>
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

from forearm_garment_build import limb_frame, cyl  # noqa
from forearm_skin_diagnose import object_digest, face_metrics  # noqa
from stage_report import write_stage_report  # noqa

FOLD_DEG = 90.0
INTERIOR_P99_DEG = 30.0
ASPECT_LIMIT = 6.0
COLLAPSE_MM = 0.8
#: flip a shared edge whose two triangles fold past this
FLIP_TRIGGER_DEG = 55.0
#: MEASURED AND DISABLED: collapsing needles by area fixed p90 (29 -> 24)
#: and made both maxima worse (rim 156 -> 162, interior 150 -> 176). The
#: collapse creates new degenerate configurations faster than it removes
#: them. Left at 0 so the pass is off and the finding stays recorded.
NEEDLE_AREA_MM2 = 0.0
SMOOTH_ROUNDS = 16
SMOOTH_LAMBDA = 0.45
ENV_R_MM = 90.0
ENV_S_MM = (20.0, 250.0)


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def face_digest(idx):
    return hashlib.sha256(
        ",".join(str(int(i)) for i in sorted(idx)).encode()).hexdigest()


def main() -> int:  # noqa: C901
    import bpy
    import bmesh
    from mathutils import Vector

    args = _args()
    out_dir = Path(args["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    srcb = Path(args["candidate"]).resolve()
    frozen = json.loads(
        Path(args["frozen"]).read_text(encoding="utf-8"))["frozen"]

    cand = out_dir / "forearm-micropatched.blend"
    if cand.exists():
        raise SystemExit("REFUSED: %s exists; builds are immutable" % cand)
    shutil.copy2(srcb, cand)

    rep = {"schema": "af-forearm-skin-micropatch/1",
           "source_candidate": srcb.parent.name,
           "scope": "the exact failing neighbourhoods only",
           "garment": {"rule": "FROZEN", "before": {}, "after": {}},
           "defects": {}, "masks": {}, "refusals": []}

    bpy.ops.wm.open_mainfile(filepath=str(cand), load_ui=False)
    bpy.context.view_layer.update()
    meshes = [o for o in bpy.data.objects
              if o.type == "MESH" and len(o.data.polygons)]
    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    M = np.array(arm.matrix_world, dtype=np.float64)
    body = max(meshes, key=lambda o: len(o.data.polygons))
    me = body.data
    mw = np.array(body.matrix_world, dtype=np.float64)
    mwi = np.linalg.inv(mw)

    for o in meshes:
        if o.name.startswith("ForearmGarment_"):
            d = object_digest(o)
            rep["garment"]["before"][o.name] = d
            if frozen.get(o.name, {}).get("digest_sha256") != d:
                raise SystemExit("REFUSED: %s is not the frozen garment"
                                 % o.name)

    kbs = me.shape_keys.key_blocks
    key_names = [kb.name for kb in kbs]
    pre_n = len(me.vertices)
    pre_f = len(me.polygons)
    pre_keys = np.empty((len(kbs), pre_n, 3), dtype=np.float64)
    for i, kb in enumerate(kbs):
        buf = np.empty(pre_n * 3, dtype=np.float64)
        kb.data.foreach_get("co", buf)
        pre_keys[i] = buf.reshape(pre_n, 3)
    pre_verts = np.empty(pre_n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", pre_verts)
    pre_verts = pre_verts.reshape(pre_n, 3)
    vg_names = [g.name for g in body.vertex_groups]
    pre_w = {}
    for v in me.vertices:
        pre_w[v.index] = {vg_names[g.group]: g.weight for g in v.groups
                          if g.weight > 0.0}
    w0 = pre_keys[0] @ mw[:3, :3].T + mw[:3, 3]
    pv = [list(p.vertices) for p in me.polygons]
    cen = np.array([w0[q].mean(axis=0) for q in pv])
    src = np.array([int(d.value) - 1
                    for d in me.attributes["af_source_face"].data],
                   dtype=np.int64)
    orig = np.array([int(d.value) - 1
                     for d in me.attributes["af_orig_index"].data],
                    dtype=np.int64)
    newv = set(int(i) for i in np.where(orig < 0)[0])
    isnew = src == -1

    env = np.zeros(pre_f, dtype=bool)
    for side in ("Left", "Right"):
        hh, prox, e1, e2 = limb_frame(arm, M, side)
        s, r, _t = cyl(cen, hh, prox, e1, e2)
        env |= ((r <= ENV_R_MM) & (s >= ENV_S_MM[0]) & (s <= ENV_S_MM[1]))

    fn = np.empty(pre_f * 3, dtype=np.float64)
    me.polygons.foreach_get("normal", fn)
    fn = fn.reshape(pre_f, 3) @ mw[:3, :3].T
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    ef = {}
    for fi, q in enumerate(pv):
        for k in range(len(q)):
            a, b = q[k], q[(k + 1) % len(q)]
            e = (a, b) if a < b else (b, a)
            ef.setdefault(e, []).append(fi)

    # ---- 1. locate every defect -----------------------------------------
    want = set((args.get("seeds") or
                "folds,p99,aspect,chord,edges").split(","))
    seeds = {"rim_fold_over_90": set(), "interior_fold_over_90": set(),
             "interior_over_p99_limit": set(), "aspect_outlier": set(),
             "exceptional_chord": set(), "long_edge": set()}
    detail = {k: [] for k in seeds}
    for e, fs in ef.items():
        if len(fs) != 2:
            continue
        a_new, b_new = isnew[fs[0]], isnew[fs[1]]
        if not (a_new or b_new):
            continue
        ang = float(np.degrees(np.arccos(
            np.clip(float(fn[fs[0]] @ fn[fs[1]]), -1.0, 1.0))))
        rim = a_new != b_new
        key = None
        if ang > FOLD_DEG and "folds" in want:
            key = "rim_fold_over_90" if rim else "interior_fold_over_90"
        elif not rim and ang > INTERIOR_P99_DEG and "p99" in want:
            key = "interior_over_p99_limit"
        if key is None:
            continue
        for f in fs:
            if isnew[f]:
                seeds[key].add(f)
        c = cen[fs[0]]
        side = min(("Left", "Right"),
                   key=lambda s2: abs(cyl(c, *limb_frame(arm, M, s2))[1][0]))
        st, rr, _tt = cyl(c, *limb_frame(arm, M, side))
        detail[key].append({"deg": round(ang, 2), "faces": [int(x) for x in fs],
                            "side": side, "station_mm": round(float(st[0]), 2)})
    mk = face_metrics(w0, pv, np.where(isnew)[0])
    newf = np.where(isnew)[0]
    # the chord and edge outliers the gate names, found the same way
    from mathutils.kdtree import KDTree as _KD
    kdc = _KD(len(newf))
    for i, fi in enumerate(newf):
        kdc.insert(Vector(cen[fi]), i)
    kdc.balance()
    med_edge = float(np.median(mk["max_edge_mm"]))
    for i, fi in enumerate(newf):
        if "edges" in want and mk["max_edge_mm"][i] > 4.0 * med_edge:
            seeds["long_edge"].add(int(fi))
            detail["long_edge"].append(
                {"edge_mm": round(float(mk["max_edge_mm"][i]), 2),
                 "face": int(fi)})
        if "chord" in want:
            near = [j for _c, j, _d in kdc.find_range(
                Vector(cen[fi]), 0.020)]
            if len(near) >= 6:
                loc = float(np.median(mk["chord_mm"][near]))
                if mk["chord_mm"][i] > 4.0 * loc:
                    seeds["exceptional_chord"].add(int(fi))
                    detail["exceptional_chord"].append(
                        {"chord_mm": round(float(mk["chord_mm"][i]), 2),
                         "local_median_mm": round(loc, 2),
                         "face": int(fi)})
    for i, fi in enumerate(newf):
        if "aspect" in want and mk["aspect"][i] > ASPECT_LIMIT:
            seeds["aspect_outlier"].add(int(fi))
            c = cen[fi]
            side = min(("Left", "Right"),
                       key=lambda s2: abs(
                           cyl(c, *limb_frame(arm, M, s2))[1][0]))
            st, _r, _t = cyl(c, *limb_frame(arm, M, side))
            detail["aspect_outlier"].append(
                {"aspect": round(float(mk["aspect"][i]), 2),
                 "face": int(fi), "side": side,
                 "station_mm": round(float(st[0]), 2)})
    for k in detail:
        detail[k].sort(key=lambda r: -(r.get("deg") or r.get("aspect") or 0))
        rep["defects"][k] = {"count": len(detail[k]),
                             "worst": detail[k][:6],
                             "seed_faces": len(seeds[k])}

    # ---- 2. bind a minimal one-ring neighbourhood ------------------------
    vert_faces = {}
    for fi, q in enumerate(pv):
        for v in q:
            vert_faces.setdefault(v, []).append(fi)
    seed_all = set().union(*seeds.values())
    patch = set(seed_all)
    for fi in seed_all:
        for v in pv[fi]:
            for g in vert_faces.get(v, ()):
                if isnew[g] and env[g]:
                    patch.add(g)
    rep["masks"]["GEOMETRY_MICROPATCH"] = {
        "rule": ("the defect faces plus ONE ring, reconstruction faces "
                 "only. Intact skin and the garment are never in it."),
        "seed_faces": len(seed_all), "faces": len(patch),
        "face_ids": sorted(int(x) for x in patch),
        "digest_sha256": face_digest(patch)}

    movable = set()
    patch_verts = {v for fi in patch for v in pv[fi]}
    for v in patch_verts:
        if v not in newv:
            continue
        if all(g in patch for g in vert_faces.get(v, ())):
            movable.add(v)
    rep["masks"]["GEOMETRY_MICROPATCH"]["movable_vertices"] = len(movable)
    rep["masks"]["GEOMETRY_MICROPATCH"]["fixed_boundary_vertices"] = \
        len(patch_verts) - len(movable)

    # ---- 3. rebuild only that neighbourhood ------------------------------
    me.vertices.foreach_set("co", pre_keys[0].reshape(-1))
    me.update()
    bm = bmesh.new()
    bm.from_mesh(me)
    for seq in (bm.verts, bm.edges, bm.faces):
        seq.ensure_lookup_table()
        seq.index_update()
    vid = bm.verts.layers.int.get("af_vid") or bm.verts.layers.int.new("af_vid")
    for v in bm.verts:
        v[vid] = v.index + 1
    oi = bm.verts.layers.int["af_orig_index"]
    # bmesh.ops.collapse renumbers the faces, so a set of face INDICES
    # taken before it is stale afterwards -- the flip pass was silently
    # skipping every face it was built to reach. Tag them instead.
    patchl = (bm.faces.layers.int.get("af_patch")
              or bm.faces.layers.int.new("af_patch"))
    for f in bm.faces:
        f[patchl] = 1 if f.index in patch else 0

    collapsed = 0
    todo = []
    for e in bm.edges:
        a, b = e.verts[0].index, e.verts[1].index
        if a not in movable or b not in movable:
            continue
        if e.calc_length() * 1000.0 < COLLAPSE_MM:
            todo.append(e)
    # A needle is not caught by an edge-length test: 0.099 mm2 of area
    # on edges of 2.3 to 5.9 mm. Collapse its SHORTEST edge when both
    # ends are ours to move.
    needles = 0
    for f in bm.faces:
        if len(f.verts) != 3 or f.index not in patch:
            continue
        if f.calc_area() * 1e6 > NEEDLE_AREA_MM2:
            continue
        es = sorted(f.edges, key=lambda x: x.calc_length())
        for e in es:
            a, b = e.verts[0].index, e.verts[1].index
            if a in movable and b in movable and e not in todo:
                todo.append(e)
                needles += 1
                break
    if todo:
        bmesh.ops.collapse(bm, edges=todo, uvs=True)
        collapsed = len(todo)
        rep.setdefault("patch_pre", {})["needles_collapsed"] = needles
        for seq in (bm.verts, bm.edges, bm.faces):
            seq.ensure_lookup_table()
            seq.index_update()
    bmesh.ops.dissolve_degenerate(bm, dist=1e-6, edges=bm.edges[:])
    for seq in (bm.verts, bm.edges, bm.faces):
        seq.ensure_lookup_table()
        seq.index_update()

    # Relax the RADIUS, not the position. A uniform Laplacian in 3D
    # pulls the tube inward and folds it -- measured: rim p90 21 -> 104
    # deg, interior p99 31 -> 146. A fold is a radial spike, so smooth
    # the radius and leave station and angle exactly where they are.
    # A needle triangle -- 0.099 mm2 on 3-6 mm edges -- folds against
    # its neighbours no matter where its vertices sit, and its edges are
    # too long to collapse. Flipping the shared edge fixes it and moves
    # NO vertex at all, so nothing outside the patch can be disturbed.
    def local_worst(faces):
        worst = 0.0
        for f in faces:
            if not f.is_valid:
                continue
            for e2 in f.edges:
                if len(e2.link_faces) != 2:
                    continue
                a2, b2 = e2.link_faces
                n1 = np.array(a2.normal)
                n2 = np.array(b2.normal)
                d1 = np.linalg.norm(n1) * np.linalg.norm(n2)
                if d1 < 1e-12:
                    continue
                worst = max(worst, float(np.degrees(np.arccos(
                    np.clip(float(n1 @ n2) / d1, -1.0, 1.0)))))
        return worst

    flipped = 0
    for _ in range(3):
        bm.normal_update()
        cands = []
        for e2 in bm.edges:
            if len(e2.link_faces) != 2:
                continue
            f1, f2 = e2.link_faces
            if len(f1.verts) != 3 or len(f2.verts) != 3:
                continue
            if not (f1[patchl] and f2[patchl]):
                continue
            n1 = np.array(f1.normal)
            n2 = np.array(f2.normal)
            d1 = np.linalg.norm(n1) * np.linalg.norm(n2)
            if d1 < 1e-12:
                continue
            ang = float(np.degrees(np.arccos(
                np.clip(float(n1 @ n2) / d1, -1.0, 1.0))))
            if ang > FLIP_TRIGGER_DEG:
                cands.append((ang, e2))
        cands.sort(key=lambda r: -r[0])
        did = 0
        for ang, e2 in cands:
            if not e2.is_valid or len(e2.link_faces) != 2:
                continue
            before = local_worst(list(e2.link_faces))
            res = bmesh.ops.rotate_edges(bm, edges=[e2], use_ccw=False)
            new_e = [x for x in res.get("edges", []) if x.is_valid]
            if not new_e:
                continue
            bm.normal_update()
            after = local_worst(list(new_e[0].link_faces))
            if after >= before - 1e-6:
                bmesh.ops.rotate_edges(bm, edges=new_e, use_ccw=True)
                bm.normal_update()
            else:
                did += 1
        flipped += did
        for seq in (bm.verts, bm.edges, bm.faces):
            seq.ensure_lookup_table()
            seq.index_update()
        if not did:
            break

    mv = [v for v in bm.verts if (v[vid] - 1) in movable]
    frames = {s2: limb_frame(arm, M, s2) for s2 in ("Left", "Right")}
    side_of, cylof = {}, {}
    for v in bm.verts:
        pw = np.array(v.co) @ mw[:3, :3].T + mw[:3, 3]
        sd = min(("Left", "Right"),
                 key=lambda s2: abs(cyl(pw, *frames[s2])[1][0]))
        st2, r2, t2 = cyl(pw, *frames[sd])
        side_of[v.index] = sd
        cylof[v.index] = [float(st2[0]), float(r2[0]), float(t2[0])]
    for _ in range(SMOOTH_ROUNDS):
        upd = []
        for v in mv:
            nb = [e.other_vert(v) for e in v.link_edges]
            nb = [x for x in nb if side_of[x.index] == side_of[v.index]]
            if not nb:
                continue
            avg = float(np.mean([cylof[x.index][1] for x in nb]))
            upd.append((v, cylof[v.index][1] * (1 - SMOOTH_LAMBDA)
                        + avg * SMOOTH_LAMBDA))
        for v, r_new in upd:
            cylof[v.index][1] = r_new
        for v, _r in upd:
            sd = side_of[v.index]
            hh2, prox2, e12, e22 = frames[sd]
            st2, r2, t2 = cylof[v.index]
            pw = (hh2 + prox2 * (st2 / 1000.0)
                  + (e12 * np.cos(t2) + e22 * np.sin(t2)) * (r2 / 1000.0))
            v.co = Vector((pw @ mwi[:3, :3].T + mwi[:3, 3]).tolist())
    rep["patch"] = {"edges_collapsed": collapsed,
                    "edges_flipped": flipped,
                    "vertices_relaxed": len(mv),
                    "smoothing_rounds": SMOOTH_ROUNDS}

    bm.normal_update()
    bm.verts.index_update()
    vid_of = np.array([v[vid] - 1 for v in bm.verts], dtype=np.int64)
    bm.to_mesh(me)
    bm.free()
    me.update()

    # ---- keys, weights ---------------------------------------------------
    post_n = len(me.vertices)
    post_co = np.empty(post_n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", post_co)
    post_co = post_co.reshape(post_n, 3)
    basis = post_co.copy()
    final = post_co.copy()
    for i in range(post_n):
        o = vid_of[i]
        if 0 <= o < pre_n and o not in movable:
            basis[i] = pre_keys[0][o]
            final[i] = pre_verts[o]
    me.vertices.foreach_set("co", final.reshape(-1))
    me.shape_keys.key_blocks[0].data.foreach_set("co", basis.reshape(-1))
    for ki, name in enumerate(key_names):
        if ki == 0:
            continue
        kb = me.shape_keys.key_blocks.get(name)
        a = basis.copy()
        for i in range(post_n):
            o = vid_of[i]
            if 0 <= o < pre_n:
                if o in movable:
                    a[i] = basis[i] + (pre_keys[ki][o] - pre_keys[0][o])
                else:
                    a[i] = pre_keys[ki][o]
        kb.data.foreach_set("co", a.reshape(-1))
    me.update()
    for i in range(post_n):
        o = vid_of[i]
        if 0 <= o < pre_n:
            for nm2, val in pre_w.get(int(o), {}).items():
                vgp = body.vertex_groups.get(nm2)
                if vgp is not None:
                    vgp.add([i], val, "REPLACE")

    # ---- 4. proof that nothing outside the patch moved -------------------
    outside = 0
    worst = 0.0
    w1 = basis @ mw[:3, :3].T + mw[:3, 3]
    for i in range(post_n):
        o = vid_of[i]
        if 0 <= o < pre_n and o not in movable:
            d = float(np.linalg.norm(w1[i] - w0[o])) * 1000.0
            worst = max(worst, d)
            outside += 1
    rep["preservation"] = {
        "vertices_outside_the_patch": outside,
        "max_move_outside_the_patch_mm": round(worst, 6),
        "shape_keys": len(me.shape_keys.key_blocks),
        "faces_before": pre_f, "faces_after": len(me.polygons)}
    if worst > 1e-4:
        rep["refusals"].append(
            "%.6f mm of movement outside the bound neighbourhood" % worst)
    for o in meshes:
        if o.name.startswith("ForearmGarment_"):
            rep["garment"]["after"][o.name] = object_digest(o)
    for k, v in rep["garment"]["before"].items():
        if rep["garment"]["after"].get(k) != v:
            rep["refusals"].append("%s changed" % k)

    (out_dir / "micropatch.json").write_text(
        json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
    if rep["refusals"]:
        cand.unlink(missing_ok=True)
        print(json.dumps(rep, indent=2))
        print("REFUSED -- the candidate was not written")
        return 1
    bpy.ops.wm.save_as_mainfile(filepath=str(cand))
    rep["stage_report"] = str(write_stage_report(cand, stage="forearm_skin_micropatch"))
    print(json.dumps({k: v for k, v in rep.items()
                      if k != "masks"}, indent=2))
    print("MICROPATCH %d faces digest %s"
          % (rep["masks"]["GEOMETRY_MICROPATCH"]["faces"],
             rep["masks"]["GEOMETRY_MICROPATCH"]["digest_sha256"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
