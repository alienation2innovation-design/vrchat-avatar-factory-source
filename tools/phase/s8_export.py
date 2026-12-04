"""S8: export the ship candidate to FBX for Unity (Blender writer; reads the .blend, writes only the FBX).

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/s8_export.py -- spec.json      spec = {blend, out_fbx, report, [object_names]}

Armature + the two skinned meshes (Lord_Z_Base_Body with its 15 viseme shape keys, Lord_Z_Garments), Unity axes, no leaf bones, no animation, tangents, no modifier application (the armature modifier stays a deformer).
Textures are NOT embedded: they are copied next to the project and bound by the Unity build script.
"""
import hashlib
import json
import os
import sys

import bpy

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_fbx"]):
    raise SystemExit("REFUSED: output exists")
SOURCE_SHA = hashlib.sha256(open(spec["blend"], "rb").read()).hexdigest()      # the bytes this export read, hashed before the file is opened (the report binds blend -> FBX)
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
for o in bpy.context.selected_objects:
    o.select_set(False)
# A candidate saved under other object names (a separate candidate lineage keeps its own prefix in its blend) is exported under the names the Unity route binds by:
# spec["object_names"] = {route name: name in this blend}.  The rename happens in memory only (this script never saves the blend) and is recorded in the report.
RENAMED = {}
for route_name, own in (spec.get("object_names") or {}).items():
    if route_name not in ("Armature", "Lord_Z_Base_Body", "Lord_Z_Garments"):
        raise SystemExit("REFUSED: object_names may only map the three exported objects, not %r" % route_name)
    if own == route_name:
        continue
    if route_name in bpy.data.objects:
        raise SystemExit("REFUSED: the blend holds both %r and %r: which one is the candidate is ambiguous" % (route_name, own))
    if own not in bpy.data.objects:
        raise SystemExit("REFUSED: the blend has no object %r" % own)
    bpy.data.objects[own].name = route_name
    RENAMED[route_name] = own
objs = [bpy.data.objects[n] for n in ("Armature", "Lord_Z_Base_Body", "Lord_Z_Garments")]
# spec["normals_from"] = {blend, sha256, body, armature} (2026-11-21): the body's shading normals are taken from the version this candidate was RE-RESTED from, IN MEMORY
# (this script never saves the blend).  Blender stores custom normals relative to each face corner; on the collapsed faces a blend shape opens (closed eyelids) a
# re-rest that only translates them changes those corner frames in the last float bit and the stored normals decode differently (lord-z v014: 3,215 head corners, up
# to 172 degrees; the closed lids rendered speckled).  Each corner gets the SOURCE corner's normal turned by the rotation its vertex's bones made between the two
# rest poses (the same linear blend the surface was carried by): a vertex whose bones did not turn gets the source normal exactly.
NORMALS = None
if spec.get("normals_from"):
    import numpy as np
    nf = spec["normals_from"]
    got = hashlib.sha256(open(nf["blend"], "rb").read()).hexdigest()
    if got != nf["sha256"]:
        raise SystemExit("REFUSED: the normals source %s is not the recorded file (%s, recorded %s)" % (nf["blend"], got[:12], str(nf["sha256"])[:12]))
    if nf["body"] in bpy.data.objects or nf["armature"] in bpy.data.objects:
        raise SystemExit("REFUSED: the open blend already holds an object named like the normals source's (%s / %s)" % (nf["body"], nf["armature"]))
    with bpy.data.libraries.load(nf["blend"], link=False) as (s_, d_):
        d_.objects = [nf["body"], nf["armature"]]
    sb, sa = d_.objects
    tb, ta = objs[1], objs[0]
    sm, tm = sb.data, tb.data
    nl = len(tm.loops)
    lv_s = np.empty(len(sm.loops), np.int32); sm.loops.foreach_get("vertex_index", lv_s)
    lv_t = np.empty(nl, np.int32); tm.loops.foreach_get("vertex_index", lv_t)
    if len(sm.loops) != nl or not (lv_s == lv_t).all() or len(sm.vertices) != len(tm.vertices):
        raise SystemExit("REFUSED: the normals source does not have the candidate body's topology")
    src_n = np.empty(nl * 3, np.float32); sm.corner_normals.foreach_get("vector", src_n); src_n = src_n.reshape(-1, 3).astype(np.float64)
    was_n = np.empty(nl * 3, np.float32); tm.corner_normals.foreach_get("vector", was_n); was_n = was_n.reshape(-1, 3).astype(np.float64)
    R = {}
    for b in ta.data.bones:
        ob_ = sa.data.bones.get(b.name)
        if ob_ is None:
            raise SystemExit("REFUSED: the normals source has no bone %r" % b.name)
        R[b.name] = np.array(b.matrix_local.to_3x3()) @ np.linalg.inv(np.array(ob_.matrix_local.to_3x3()))
    turned = sorted(n for n, m in R.items() if not np.allclose(m, np.eye(3), atol=1e-5))
    nv = len(tm.vertices)
    acc, tot, any_turn = np.zeros((nv, 3, 3)), np.zeros(nv), np.zeros(nv, bool)
    gname = {g.index: g.name for g in tb.vertex_groups}
    for v in tm.vertices:
        for e in v.groups:
            m = R.get(gname.get(e.group))
            if m is not None and e.weight > 0.0:
                acc[v.index] += m * e.weight; tot[v.index] += e.weight
                if gname[e.group] in turned:
                    any_turn[v.index] = True
    acc[tot > 0] /= tot[tot > 0][:, None, None]
    acc[tot <= 0] = np.eye(3)
    new_n = np.einsum("nij,nj->ni", acc[lv_t], src_n)
    new_n[~any_turn[lv_t]] = src_n[~any_turn[lv_t]]                  # bones that did not turn: the source normal itself, not a product with a near-identity matrix
    new_n /= np.maximum(np.linalg.norm(new_n, axis=1, keepdims=True), 1e-12)
    tm.normals_split_custom_set([tuple(x) for x in new_n])
    tm.update()
    chk = np.empty(nl * 3, np.float32); tm.corner_normals.foreach_get("vector", chk); chk = chk.reshape(-1, 3).astype(np.float64)
    ang = lambda a, b: np.degrees(np.arccos(np.clip((a * b).sum(1), -1.0, 1.0)))
    d_was, d_set = ang(was_n, new_n), ang(chk, new_n)
    NORMALS = {"source_blend": nf["blend"].replace("\\", "/"), "source_sha256": got, "source_body": nf["body"], "source_armature": nf["armature"], "corners": int(nl), "bones_turned_between_the_rest_poses": turned,
               "corners_on_vertices_whose_bones_did_not_turn": int((~any_turn[lv_t]).sum()),
               "stored_normals_of_this_blend_differed_from_the_carried_source_by_more_than_1_deg": {"corners": int((d_was > 1.0).sum()), "of_them_on_vertices_whose_bones_did_not_turn": int(((d_was > 1.0) & ~any_turn[lv_t]).sum()), "max_deg": round(float(d_was.max()), 2)},
               "read_back_after_setting": {"corners_more_than_0.5_deg_off": int((d_set > 0.5).sum()), "max_deg": round(float(d_set.max()), 3), "p999_deg": round(float(np.percentile(d_set, 99.9)), 4)}}
    for o_ in (sb, sa):
        dat = o_.data
        bpy.data.objects.remove(o_, do_unlink=True)
        if dat.users == 0:
            (bpy.data.armatures if isinstance(dat, bpy.types.Armature) else bpy.data.meshes).remove(dat)
    if NORMALS["read_back_after_setting"]["corners_more_than_0.5_deg_off"] > nl // 1000:
        raise SystemExit("REFUSED: the normals did not take (%s); nothing was written" % json.dumps(NORMALS["read_back_after_setting"]))
# A candidate file written as a data library holds its objects without a scene.  They are linked into the open scene IN MEMORY so they can be exported (nothing is saved);
# such an armature must sit at the origin unrotated and unscaled, or the export would carry a display offset.
LINKED = []
for o in objs:
    if o.name not in bpy.context.view_layer.objects:
        bpy.context.scene.collection.objects.link(o)
        LINKED.append(o.name)
if LINKED:
    bpy.context.view_layer.update()
    arm_ = objs[0]
    if max(abs(x) for x in arm_.location) > 1e-7 or max(abs(a - b) for a, b in zip(arm_.rotation_euler, (0, 0, 0))) > 1e-7 or max(abs(s - 1.0) for s in arm_.scale) > 1e-7:
        raise SystemExit("REFUSED: the candidate's armature is not at the origin (location %s, rotation %s, scale %s)" % (tuple(arm_.location), tuple(arm_.rotation_euler), tuple(arm_.scale)))
# An object saved hidden cannot be selected, and only the selection is exported: the first export of a candidate saved from a viewing session held no skeleton
# (2026-11-19).  The three objects are shown IN MEMORY (nothing is saved) and the selection is verified before anything is written.
SHOWN = []
for o in objs:
    if o.hide_viewport or o.hide_get():
        o.hide_viewport = False
        o.hide_set(False)
        SHOWN.append(o.name)
# spec["conceal_under"] = [{toggle, shape, reach_m, hem_inner_m, hem_outer_m, max_depth_m, thickness_fraction}] (2026-11-21): a body shape key, made IN MEMORY (the blend
# is never saved), that pulls skin a garment piece CONCEALS inward while that piece is worn.  Why: a worn candidate showed skin through its trousers; cloth that is
# skinned and corrected by drivers cannot be guaranteed to stay outside the body in every tracked pose, and skin that is hidden anyway need not be there to poke through.
#   piece       = garment vertices the piece's own `Toggle_<toggle>_off` key moves (the piece defines itself; no vertex list is typed in)
#   concealed   = body vertices whose outward ray meets that piece from its INNER side within reach_m (a hand beside the hip meets it from outside and is left alone)
#   taper       = 0 within hem_inner_m of any open edge of the piece (waist, cuffs, openings), 1 beyond hem_outer_m: hems and openings keep their skin
#   depth       = min(max_depth_m, thickness_fraction x the body's own thickness there) x taper, along the inward normal: it can never pass the far side
# The Unity toggle tool drives a key named Under_<toggle>_on with the same parameter as the piece (100 while worn, 0 when the piece is off), so the skin returns with
# the piece off.  It hides concealed skin only: it does not correct how the leg or the cloth deforms.
#   hem_zones   (optional, 2026-11-22) = [{below_height_m, hem_inner_m, hem_outer_m}]: open edges of the piece BELOW that height use their own taper (a gathered
#                 ankle hem that sits tight on the leg needs less kept skin than a waist); the first zone that matches the nearest open-edge point applies
#   several entries (one per piece, e.g. the sash over the trousers' waist): each makes its own key, driven by ITS piece's toggle, so skin returns with that piece
#                 off.  Their depths ADD when both are worn, so every later entry is limited to what is left of the same thickness cap at that vertex.
#   closed_shell (optional, 2026-11-22) = true for a piece that is a closed solid band (a sash): its inner wall faces the body, so "met from the inner side" cannot be
#                 read from the face normal (the first export refused: 343 rays met the sash "from outside", 10 from inside).  Any hit within reach then counts,
#                 EXCEPT skin skinned mainly to an arm or hand bone (a hand resting beside the hip is not under the sash), and the kept margin is measured on the
#                 body itself: 0 within hem_inner_m of the edge of the covered skin, full beyond hem_outer_m (a closed band has no open edge to measure from).
CONCEAL = []
CONCEAL_TOTAL = {}                                                       # body vertex -> depth already taken by earlier entries (m)
for cu in spec.get("conceal_under") or []:
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree
    body, gar = objs[1], objs[2]
    if cu.get("shape") != "Under_%s_on" % cu.get("toggle"):
        raise SystemExit("REFUSED: conceal_under shape must be named Under_<toggle>_on (the toggle tool binds it by that name), got %r for toggle %r" % (cu.get("shape"), cu.get("toggle")))
    gk = gar.data.shape_keys.key_blocks if gar.data.shape_keys else None
    off = gk.get("Toggle_%s_off" % cu["toggle"]) if gk else None
    if off is None:
        raise SystemExit("REFUSED: the garment object has no shape key Toggle_%s_off: the piece to conceal under cannot be identified" % cu["toggle"])
    if body.data.shape_keys and cu["shape"] in body.data.shape_keys.key_blocks:
        raise SystemExit("REFUSED: the body already has a shape key %s" % cu["shape"])
    gbasis = gk[0]
    piece = {i for i in range(len(gar.data.vertices)) if (off.data[i].co - gbasis.data[i].co).length > 1e-6}
    Mg, Mb = gar.matrix_world, body.matrix_world
    gco = [Mg @ gbasis.data[i].co for i in range(len(gar.data.vertices))]
    polys = [tuple(p.vertices) for p in gar.data.polygons if all(v in piece for v in p.vertices)]
    if not polys:
        raise SystemExit("REFUSED: the piece %s has no faces" % cu["toggle"])
    bvh_g = BVHTree.FromPolygons(gco, polys)
    pkey = lambda c: (round(c.x, 5), round(c.y, 5), round(c.z, 5))  # noqa: E731
    cnt = {}
    for p in polys:
        for a, b in zip(p, p[1:] + p[:1]):
            e = tuple(sorted((pkey(gco[a]), pkey(gco[b]))))
            cnt[e] = cnt.get(e, 0) + 1
    hem = sorted({k for e, c in cnt.items() if c == 1 for k in e})
    # an OPEN cloth needs its open edges (the kept margin is measured from them); a closed_shell piece measures its margin on the body and may be watertight
    if not hem and not cu.get("closed_shell"):
        raise SystemExit("REFUSED: the piece %s has no open edge: hems cannot be protected" % cu["toggle"])
    kd = KDTree(max(1, len(hem)))
    for i, k in enumerate(hem):
        kd.insert(Vector(k), i)
    kd.balance()
    if not body.data.shape_keys:
        body.shape_key_add(name="Basis", from_mix=False)
    bbasis = body.data.shape_keys.key_blocks[0]
    bco = [Mb @ bbasis.data[i].co for i in range(len(body.data.vertices))]
    Nm = Mb.to_3x3().inverted().transposed()
    bn = [(Nm @ v.normal).normalized() for v in body.data.vertices]
    bvh_b = BVHTree.FromPolygons(bco, [tuple(p.vertices) for p in body.data.polygons])
    new = body.shape_key_add(name=cu["shape"], from_mix=False)
    new.value = 0.0
    Minv = Mb.inverted()
    moved, outside, max_depth, sum_depth = 0, 0, 0.0, 0.0
    DEPTH = {}

    ZONE_HITS = {}

    def taper(c):
        hp, _hi, hd = kd.find(c)
        inner, outer = float(cu["hem_inner_m"]), float(cu["hem_outer_m"])
        for zi, z in enumerate(cu.get("hem_zones") or []):
            if hp.z < float(z["below_height_m"]):
                inner, outer = float(z["hem_inner_m"]), float(z["hem_outer_m"])
                ZONE_HITS[zi] = ZONE_HITS.get(zi, 0) + 1
                break
        x = (hd - inner) / max(1e-9, outer - inner)
        x = 0.0 if x < 0 else 1.0 if x > 1 else x
        return x * x * (3 - 2 * x)

    def cap(c, n):
        _l, _n, _i, thick = bvh_b.ray_cast(c - n * 1e-3, -n, 2.0)
        return None if thick is None else min(float(cu["max_depth_m"]), float(cu["thickness_fraction"]) * thick)
    limited_by_earlier = 0
    WHY = {"met_from_inside": 0, "inside_the_hem_taper": 0, "no_thickness": 0, "nothing_left_of_the_cap": 0}
    CLOSED = bool(cu.get("closed_shell"))
    closed_w = {}
    if CLOSED:
        import heapq
        import re
        arm = re.compile(r"(shoulder|arm|hand|thumb|index|middle|ring|little|finger)", re.I)
        gname = {g.index: g.name for g in body.vertex_groups}
        on_arm = set()
        for v in body.data.vertices:
            best = max(v.groups, key=lambda g: g.weight, default=None)
            if best is not None and arm.search(gname.get(best.group, "")):
                on_arm.add(v.index)
        under = set()
        for i, (c, n) in enumerate(zip(bco, bn)):
            if i in on_arm:
                continue
            if bvh_g.ray_cast(c + n * 1e-4, n, float(cu["reach_m"]))[0] is not None:
                under.add(i)
        WHY["closed_shell_under"] = len(under); WHY["closed_shell_arm_skin_left_alone"] = len(on_arm)
        adjw = {}
        for e in body.data.edges:
            a, b = e.vertices
            L = (bco[a] - bco[b]).length
            adjw.setdefault(a, []).append((b, L)); adjw.setdefault(b, []).append((a, L))
        dist = {i: 0.0 for i in under if any(j not in under for j, _L in adjw.get(i, []))}        # the edge of the covered skin
        heap = [(0.0, i) for i in dist]
        heapq.heapify(heap)
        while heap:
            d0, i = heapq.heappop(heap)
            if d0 > dist.get(i, 1e9) or d0 > float(cu["hem_outer_m"]):
                continue
            for j, L in adjw.get(i, []):
                if j in under and d0 + L < dist.get(j, 1e9):
                    dist[j] = d0 + L; heapq.heappush(heap, (d0 + L, j))
        inner_, outer_ = float(cu["hem_inner_m"]), float(cu["hem_outer_m"])
        for i in under:
            x = (dist.get(i, outer_) - inner_) / max(1e-9, outer_ - inner_)
            x = 0.0 if x < 0 else 1.0 if x > 1 else x
            closed_w[i] = x * x * (3 - 2 * x)
    for i, (c, n) in enumerate(zip(bco, bn)):
        loc, hn, _idx, dist = bvh_g.ray_cast(c + n * 1e-4, n, float(cu["reach_m"]))
        if loc is None:
            continue
        if CLOSED:
            if i not in closed_w:
                continue
        elif hn.dot(n) <= 0.0:
            outside += 1                                             # the ray met the cloth's outer side: this skin is beside the piece, not under it
            continue
        WHY["met_from_inside"] += 1
        w = closed_w[i] if CLOSED else taper(c)
        if w <= 0.0:
            WHY["inside_the_hem_taper"] += 1
            continue
        lim = cap(c, n)
        if lim is None:
            WHY["no_thickness"] += 1
            continue
        depth = lim * w
        left = lim - CONCEAL_TOTAL.get(i, 0.0)                         # what earlier keys left of the same cap: the keys add when both pieces are worn
        if depth > left:
            depth = left; limited_by_earlier += 1
        if depth < 1e-4:
            WHY["nothing_left_of_the_cap"] += 1
            continue
        new.data[i].co = Minv @ (c - n * depth)
        DEPTH[i] = depth
        moved += 1; max_depth = max(max_depth, depth); sum_depth += depth
    # fill_passes (optional, default 0): skin in a crease (the groin, between the legs) whose own outward ray misses the piece or meets it from outside, but which lies
    # within reach of the piece and is mostly SURROUNDED by concealed skin, is concealed too, to the depth of its concealed neighbours (same taper, same thickness cap)
    filled = 0
    if CLOSED and int(cu.get("fill_passes", 0)) > 0:
        raise SystemExit("REFUSED: fill_passes is not defined for a closed_shell piece (%s)" % cu["toggle"])
    if int(cu.get("fill_passes", 0)) > 0:
        adj = {}
        for e in body.data.edges:
            a, b = e.vertices
            adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
        for _pass in range(int(cu["fill_passes"])):
            add = {}
            for i, nbrs in adj.items():
                if i in DEPTH:
                    continue
                got = [DEPTH[j] for j in nbrs if j in DEPTH]
                if len(got) < 2 or len(got) * 2 < len(nbrs):
                    continue
                c, n = bco[i], bn[i]
                near = bvh_g.find_nearest(c)
                if near[0] is None or near[3] > float(cu["reach_m"]):
                    continue
                w, lim = taper(c), cap(c, n)
                if w <= 0.0 or lim is None:
                    continue
                d_ = min(min(sum(got) / len(got), lim) * w, lim - CONCEAL_TOTAL.get(i, 0.0))
                if d_ >= 1e-4:
                    add[i] = d_
            if not add:
                break
            for i, d_ in add.items():
                new.data[i].co = Minv @ (bco[i] - bn[i] * d_)
                DEPTH[i] = d_
                filled += 1; moved += 1; max_depth = max(max_depth, d_); sum_depth += d_
    if moved == 0:
        raise SystemExit("REFUSED: no body vertex is concealed under %s with these settings: the shape would do nothing (piece %d vertices, %d faces, %d open-edge points; body rays: %d met it from outside, %s)"
                         % (cu["toggle"], len(piece), len(polys), len(hem), outside, json.dumps(WHY)))
    for i_, d_ in DEPTH.items():
        CONCEAL_TOTAL[i_] = CONCEAL_TOTAL.get(i_, 0.0) + d_
    cu = dict(cu, counts=dict(WHY), limited_by_earlier_entries=limited_by_earlier, hem_zone_vertex_lookups={str(k): v for k, v in sorted(ZONE_HITS.items())},
              max_total_depth_mm=round(max(CONCEAL_TOTAL[i_] for i_ in DEPTH) * 1000, 2))
    CONCEAL.append(dict(cu, piece_vertices=len(piece), piece_faces=len(polys), open_edge_points=len(hem), body_vertices_moved=moved, filled_in_creases=filled, body_vertices=len(bco), met_from_outside_left_alone=outside,
                        max_depth_mm=round(max_depth * 1000, 2), mean_depth_mm=round(sum_depth / moved * 1000, 2)))
    print("CONCEAL", json.dumps(CONCEAL[-1]), flush=True)
# spec["seam_twins"] = [{toggle, uv_jump}] (2026-11-26): IN MEMORY (the blend is never saved), on the garment piece its own Toggle_<toggle>_off key moves: the two
# copies of each seam point (same place at rest, same weights) take the mean of their two deltas in every non-toggle key, and the copy made for the far side of a
# texture wrap is shifted by whole tiles to sit beside its neighbours (tools/phase/seam_twins.py says why).  No rest position, weight or other face is touched.
SEAMS = []
for st_ in spec.get("seam_twins") or []:
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    from tools.phase import seam_twins as _ST
    gar = objs[2]
    me_ = gar.data
    kb_ = me_.shape_keys.key_blocks if me_.shape_keys else None
    off_ = kb_.get("Toggle_%s_off" % st_["toggle"]) if kb_ else None
    if off_ is None:
        raise SystemExit("REFUSED: the garment object has no shape key Toggle_%s_off: the piece whose seams to close cannot be identified" % st_["toggle"])
    n_ = len(me_.vertices)

    def _co(block):
        a_ = np.zeros(n_ * 3, np.float32)
        block.data.foreach_get("co", a_)
        return a_.reshape(-1, 3).astype(np.float64)

    basis_ = _co(kb_[0])
    mask_ = np.linalg.norm(_co(off_) - basis_, axis=1) > 1e-7
    W_ = np.zeros((n_, len(gar.vertex_groups)))
    for v_ in me_.vertices:
        for g_ in v_.groups:
            W_[v_.index, g_.group] = g_.weight
    pairs_, skipped_ = _ST.twins(basis_, W_, mask_)
    if not pairs_:
        raise SystemExit("REFUSED: seam_twins is declared for %r but the piece has no pair of coincident, equally weighted vertices: the declaration would do nothing" % st_["toggle"])
    blocks_ = [k_ for k_ in kb_[1:] if not k_.name.startswith("Toggle_")]
    new_, krep_ = _ST.close_keys(pairs_, {k_.name: _co(k_) - basis_ for k_ in blocks_})
    for k_ in blocks_:
        if k_.name in new_:
            k_.data.foreach_set("co", (basis_ + new_[k_.name]).astype(np.float32).ravel())
    uvl_ = me_.uv_layers.active
    lv_ = np.zeros(len(me_.loops), np.int64)
    me_.loops.foreach_get("vertex_index", lv_)
    uv_ = np.zeros(len(me_.loops) * 2, np.float32)
    uvl_.data.foreach_get("uv", uv_)
    polys_ = [(p_.loop_start, p_.loop_total) for p_ in me_.polygons]
    uv2_, urep_ = _ST.unwrap(pairs_, lv_, uv_.reshape(-1, 2), polys_, jump=float(st_.get("uv_jump", 2.0)))
    uvl_.data.foreach_set("uv", uv2_.astype(np.float32).ravel())
    me_.update()
    SEAMS.append({"toggle": st_["toggle"], "uv_jump": float(st_.get("uv_jump", 2.0)), "piece_vertices": int(mask_.sum()), "twin_pairs": len(pairs_), "not_taken": skipped_, "keys_closed": krep_, "texture": urep_,
                  "rest_positions_changed": 0, "weights_changed": 0})
    print("SEAM_TWINS", json.dumps(SEAMS[-1]), flush=True)
# spec["rigid_attach"] = [{toggle}] (2026-11-26): IN MEMORY, on the garment piece its own Toggle_<toggle>_off key moves (small hard ornaments that hang from the skin:
# ear hoops).  Each connected part of the piece takes, on EVERY vertex, the skin weights of the ONE body vertex nearest to it at rest, so the part moves as one ring
# with that point of skin.  Found on worn z5i: each ear hoop carried about 100 different mixes of ear and head weights, touched the ear at rest and left it as soon
# as the ear moved ("earrings ... just hovering").  No position, shape key, face, UV or other piece changes, unless the item also declares hang_from (withdrawn after
# z5l) or move_mm (a plain declared translation of each part), which move the part as a whole first.
RIGID = []
for ra_ in spec.get("rigid_attach") or []:
    import numpy as np
    from mathutils.kdtree import KDTree as _KD
    body_, gar_ = objs[1], objs[2]
    gme_ = gar_.data
    gk_ = gme_.shape_keys.key_blocks if gme_.shape_keys else None
    off_ = gk_.get("Toggle_%s_off" % ra_["toggle"]) if gk_ else None
    if off_ is None:
        raise SystemExit("REFUSED: the garment object has no shape key Toggle_%s_off: the piece to attach cannot be identified" % ra_["toggle"])
    piece_ = [i_ for i_ in range(len(gme_.vertices)) if (off_.data[i_].co - gk_[0].data[i_].co).length > 1e-7]
    if not piece_ or len(piece_) > 5000:
        raise SystemExit("REFUSED: rigid_attach %r names a piece of %d vertices: not a small ornament" % (ra_["toggle"], len(piece_)))
    pset_ = set(piece_); par_ = {i_: i_ for i_ in piece_}

    def _find(a_):
        while par_[a_] != a_:
            par_[a_] = par_[par_[a_]]; a_ = par_[a_]
        return a_

    for e_ in gme_.edges:
        a_, b_ = e_.vertices
        if a_ in pset_ and b_ in pset_:
            par_[_find(a_)] = _find(b_)
    comps_ = {}
    for i_ in piece_:
        comps_.setdefault(_find(i_), []).append(i_)
    bbasis_ = body_.data.shape_keys.key_blocks[0] if body_.data.shape_keys else None
    kd_ = _KD(len(body_.data.vertices))
    for v_ in body_.data.vertices:
        kd_.insert(body_.matrix_world @ (bbasis_.data[v_.index].co if bbasis_ else v_.co), v_.index)
    kd_.balance()
    bnames_ = {g_.index: g_.name for g_ in body_.vertex_groups}
    parts_ = []
    hang_ = ra_.get("hang_from")
    move_ = ra_.get("move_mm")
    place_ = ra_.get("place")
    if sum(1 for x_ in (hang_, move_, place_) if x_) > 1:
        raise SystemExit("REFUSED: rigid_attach %r declares more than one of hang_from, move_mm and place" % ra_["toggle"])

    def _translate(vs_, shift_w_):
        # one translation of a whole part: every key but the part's own hide key, and the mesh's OWN vertices (the exporter reads the base from them; z5k moved only the keys)
        shift_l_ = gar_.matrix_world.inverted().to_3x3() @ shift_w_
        own_ = "Toggle_%s_off" % ra_["toggle"]
        for kb2_ in gk_:
            if kb2_.name == own_:
                continue                                                    # the hide key keeps its own targets
            for i_ in vs_:
                kb2_.data[i_].co = kb2_.data[i_].co + shift_l_
        for i_ in vs_:
            gme_.vertices[i_].co = gme_.vertices[i_].co + shift_l_
        gme_.update()
        off_base_ = max((gme_.vertices[i_].co - gk_[0].data[i_].co).length for i_ in vs_)
        other_ = max((kb2_.data[i_].co - gk_[0].data[i_].co).length for kb2_ in gk_[1:] if kb2_.name != own_ for i_ in vs_)
        if off_base_ > 1e-6 or other_ > 1e-6:
            raise SystemExit("REFUSED: after the move the part's mesh vertices, Basis and other keys disagree (%.6f / %.6f m)" % (off_base_, other_))

    for vs_ in comps_.values():
        best_ = None
        moved_ = None
        if move_:
            # move_mm = {out, up, back}: a plain DECLARED translation of each part as a whole, mirrored left/right (out = away from the body's middle on the part's own
            # side, up = +Z, back = +Y: the avatar faces -Y).  No anatomical rule chooses it: the numbers come from a placement that was first shown in pictures
            # (z5l's computed 73 mm move buried the hoops).  The part is then attached to the skin vertex nearest to it where it now is.
            from mathutils import Vector as _V
            pw_ = [gar_.matrix_world @ gk_[0].data[i_].co for i_ in vs_]
            cen_ = sum(pw_, _V((0, 0, 0))) / len(pw_)
            if abs(cen_.x) < 0.01:
                raise SystemExit("REFUSED: move_mm on a part at the body's middle has no side to mirror on")
            shift_w_ = _V(((1.0 if cen_.x > 0 else -1.0) * float(move_.get("out", 0.0)), float(move_.get("back", 0.0)), float(move_.get("up", 0.0)))) / 1000.0
            _translate(vs_, shift_w_)
            moved_ = {"translation_mm": [round(x_ * 1000, 2) for x_ in shift_w_], "distance_mm": round(shift_w_.length * 1000, 2), "declared": True}
        if place_:
            # place = {"left": {centre_m: [x, y, z], normal: [x, y, z]}, "right": {...}} in AVATAR coordinates (x to the avatar's +x side, y up, z forward): each part is
            # TURNED as a whole (the smallest rotation that brings its ring plane's normal onto the declared one) and MOVED so its centre is the declared point.  A rigid
            # motion: no scaling, the ring's own shape is unchanged.  The numbers are DECLARED from a placement first shown in pictures; nothing anatomical is computed here.
            import numpy as _np
            from mathutils import Vector as _V, Matrix as _M
            mw_ = gar_.matrix_world; mwi_ = mw_.inverted()
            pw_ = _np.array([tuple(mw_ @ gk_[0].data[i_].co) for i_ in vs_])
            cen_ = pw_.mean(0)
            sd_ = place_["right" if cen_[0] > 0 else "left"]                    # the part on the +x side is declared under "right" (avatar coordinates: +x)
            a2b_ = lambda v_: _np.array([v_[0], -v_[2], v_[1]])                  # avatar (x, up, forward) to Blender world (x, -forward, up): the avatar faces -Y
            cn_ = a2b_(sd_["centre_m"]); nt_ = a2b_(sd_["normal"]); nt_ = nt_ / _np.linalg.norm(nt_)
            q_ = pw_ - cen_
            n0_ = _np.linalg.svd(q_, full_matrices=False)[2][2]
            flat_ = float(_np.abs(q_ @ n0_).max())
            if flat_ > 0.004:
                raise SystemExit("REFUSED: place on a part that is not a flat ring (%.1f mm out of its plane)" % (flat_ * 1000))
            if n0_ @ nt_ < 0:
                n0_ = -n0_
            ax_ = _np.cross(n0_, nt_); s_ = float(_np.linalg.norm(ax_)); c_ = float(n0_ @ nt_)
            rot_ = _M.Rotation(float(_np.arctan2(s_, c_)), 3, _V(tuple(ax_ / s_))) if s_ > 1e-9 else _M.Identity(3)
            r_ = _np.array(rot_)
            new_w_ = q_ @ r_.T + cn_
            own_ = "Toggle_%s_off" % ra_["toggle"]
            moved_any_ = max((kb2_.data[i_].co - gk_[0].data[i_].co).length for kb2_ in gk_[1:] if kb2_.name != own_ for i_ in vs_) if len(gk_) > 1 else 0.0
            if moved_any_ > 1e-6:
                raise SystemExit("REFUSED: another shape key moves this part (%.6f m): a turned part cannot carry it" % moved_any_)
            for k_, i_ in enumerate(vs_):
                co_ = mwi_ @ _V(tuple(new_w_[k_]))
                for kb2_ in gk_:
                    if kb2_.name != own_:
                        kb2_.data[i_].co = co_                              # the hide key keeps its own targets
                gme_.vertices[i_].co = co_
            vset_ = set(vs_)
            nl_ = len(gme_.loops)
            cnv_ = _np.zeros(nl_ * 3); gme_.corner_normals.foreach_get("vector", cnv_); cnv_ = cnv_.reshape(-1, 3)
            lv_ = _np.zeros(nl_, _np.int64); gme_.loops.foreach_get("vertex_index", lv_)
            lm_ = _np.array([int(v_) in vset_ for v_ in lv_])
            rl_ = _np.array(mwi_.to_3x3().normalized()) @ r_ @ _np.array(mw_.to_3x3().normalized())      # the same turn in the object's own axes, for its stored shading normals
            cnv_[lm_] = cnv_[lm_] @ rl_.T
            gme_.normals_split_custom_set([tuple(x_) for x_ in cnv_])
            gme_.update()
            chk_ = _np.array([tuple(mw_ @ gk_[0].data[i_].co) for i_ in vs_])
            d0_ = _np.linalg.norm(pw_[:, None] - pw_[None], axis=2) if len(vs_) <= 700 else None
            d1_ = _np.linalg.norm(chk_[:, None] - chk_[None], axis=2) if d0_ is not None else None
            shape_err_ = float(_np.abs(d1_ - d0_).max()) if d0_ is not None else -1.0
            if shape_err_ > 1e-5:
                raise SystemExit("REFUSED: the placed part changed shape by %.4f mm" % (shape_err_ * 1000))
            moved_ = {"declared": True, "side": "right" if cen_[0] > 0 else "left", "moved_mm": round(float(_np.linalg.norm(cn_ - cen_)) * 1000, 2), "turned_deg": round(float(_np.degrees(_np.arctan2(s_, c_))), 2),
                      "shape_change_mm": round(shape_err_ * 1000, 5), "corner_normals_turned": int(lm_.sum())}
        if hang_:
            # hang_from = {bones_containing, min_weight, through_mm}: the part is first MOVED as a whole (one translation, no rotation, no scaling) so that its top
            # passes `through_mm` into the lower back edge of the flesh carried by the named bones on its own side (an ear hoop through the ear base), then attached
            # to that skin point.  Found on z5i/z5j: each hoop sat about 2 cm BELOW the ear base on the side of the head (70 mm from the hoop centre to the ear flesh).
            from mathutils import Vector as _V
            hw_ = [str(w_) for w_ in hang_["bones_containing"]]
            hg_ = {g_.index for g_ in body_.vertex_groups if any(w_ in g_.name for w_ in hw_)}
            if not hg_:
                raise SystemExit("REFUSED: hang_from matches no body vertex group (%r)" % hw_)
            pw_ = [gar_.matrix_world @ gk_[0].data[i_].co for i_ in vs_]
            cen_ = sum(pw_, _V((0, 0, 0))) / len(pw_)
            flesh_ = []
            for v_ in body_.data.vertices:
                tot_ = sum(g_.weight for g_ in v_.groups) or 1.0
                if sum(g_.weight for g_ in v_.groups if g_.group in hg_) / tot_ >= float(hang_.get("min_weight", 0.5)):
                    wco_ = body_.matrix_world @ (bbasis_.data[v_.index].co if bbasis_ else v_.co)
                    if wco_.x * cen_.x > 0:                                 # the same side of the body as the part
                        flesh_.append((wco_, v_.index))
            if len(flesh_) < 10:
                raise SystemExit("REFUSED: hang_from finds only %d skin vertices on the part's side" % len(flesh_))
            zs_ = sorted(f_[0].z for f_ in flesh_)
            low_ = [f_ for f_ in flesh_ if f_[0].z <= zs_[max(0, len(zs_) // 8)]]          # the lowest eighth of that flesh: its base
            tgt_ = max(low_, key=lambda f_: f_[0].y)                                       # of the base, the point furthest BACK (Blender: the avatar faces -Y)
            top_ = max(pw_, key=lambda c_: c_.z)                                           # the top of the hanging part
            shift_w_ = (tgt_[0] + _V((0, 0, float(hang_.get("through_mm", 3.0)) / 1000.0))) - top_
            _translate(vs_, shift_w_)
            moved_ = {"translation_mm": [round(x_ * 1000, 2) for x_ in shift_w_], "distance_mm": round(shift_w_.length * 1000, 2), "target_skin_vertex": int(tgt_[1]), "flesh_vertices": len(flesh_)}
            best_ = (0.0, tgt_[1], vs_[0])
        for i_ in ([] if hang_ else vs_):
            co_, j_, d_ = kd_.find(gar_.matrix_world @ gk_[0].data[i_].co)
            if best_ is None or d_ < best_[0]:
                best_ = (d_, j_, i_)
        w_ = {bnames_[g_.group]: g_.weight for g_ in body_.data.vertices[best_[1]].groups if g_.weight > 1e-5}
        tot_ = sum(w_.values())
        if not w_ or tot_ <= 0:
            raise SystemExit("REFUSED: the skin vertex nearest to a part of %r carries no weights" % ra_["toggle"])
        w_ = {k_: v_ / tot_ for k_, v_ in w_.items()}
        for name_ in w_:
            if gar_.vertex_groups.get(name_) is None:
                gar_.vertex_groups.new(name=name_)
        for g_ in gar_.vertex_groups:
            g_.remove(vs_)
        for name_, val_ in w_.items():
            gar_.vertex_groups[name_].add(vs_, val_, "REPLACE")
        parts_.append(dict({"vertices": len(vs_), "gap_to_skin_mm": round(best_[0] * 1000, 2), "skin_vertex": int(best_[1]), "weights": {k_: round(v_, 4) for k_, v_ in sorted(w_.items(), key=lambda kv: -kv[1])}},
                           **({"moved": moved_} if moved_ else {})))
    RIGID.append(dict({"toggle": ra_["toggle"], "piece_vertices": len(piece_), "parts": parts_}, **({"hang_from": hang_} if hang_ else {}), **({"move_mm": move_} if move_ else {}), **({"place": place_} if place_ else {})))
    print("RIGID_ATTACH", json.dumps(RIGID[-1]), flush=True)
# spec["normal_repair"] = {bones_containing: [...], min_weight, min_dot} (2026-11-26): IN MEMORY, on body faces whose vertices ALL carry at least min_weight on the named
# bones (the hands): a face corner whose stored shading normal points BEHIND its own face (dot with the face normal below min_dot) is given the smooth normal of the
# faces around that vertex instead.  Found on worn z5c: 21 hand faces at the finger bases had corner normals up to 150 degrees off; they shade dark from outside in any
# light.  Every other corner keeps its stored normal exactly; no vertex, face, weight or UV changes.  Runs after normals_from (it repairs what will be exported).
NORMALFIX = None
if spec.get("normal_repair"):
    import numpy as np
    nr_ = spec["normal_repair"]
    body_ = objs[1]
    nme_ = body_.data
    words_ = [str(w_) for w_ in nr_["bones_containing"]]
    grp_ = {g_.index for g_ in body_.vertex_groups if any(w_ in g_.name for w_ in words_)}
    if not grp_:
        raise SystemExit("REFUSED: no body vertex group matches %r: nothing to repair on" % words_)
    nv_ = len(nme_.vertices)
    share_ = np.zeros(nv_)
    for v_ in nme_.vertices:
        tot_ = sum(g_.weight for g_ in v_.groups) or 1.0
        share_[v_.index] = sum(g_.weight for g_ in v_.groups if g_.group in grp_) / tot_
    thr_, mind_ = float(nr_.get("min_weight", 0.5)), float(nr_.get("min_dot", 0.0))
    co_ = np.zeros(nv_ * 3); nme_.vertices.foreach_get("co", co_); co_ = co_.reshape(-1, 3)
    nl_ = len(nme_.loops)
    cn_ = np.zeros(nl_ * 3); nme_.corner_normals.foreach_get("vector", cn_); cn_ = cn_.reshape(-1, 3)
    lv_ = np.zeros(nl_, np.int64); nme_.loops.foreach_get("vertex_index", lv_)
    smooth_ = np.zeros((nv_, 3)); fnorm_ = {}
    for p_ in nme_.polygons:
        vs_ = list(p_.vertices)
        if not all(share_[v_] >= thr_ for v_ in vs_):
            continue
        fn_ = np.array(p_.normal[:]) * p_.area
        fnorm_[p_.index] = np.array(p_.normal[:])
        for v_ in vs_:
            smooth_[v_] += fn_
    new_ = cn_.copy(); fixed_ = 0; faces_ = 0; worst_ = 1.0
    for p_ in nme_.polygons:
        fn_ = fnorm_.get(p_.index)
        if fn_ is None:
            continue
        hit_ = False
        for l_ in range(p_.loop_start, p_.loop_start + p_.loop_total):
            d_ = float(cn_[l_] @ fn_)
            if d_ < mind_:
                s_ = smooth_[lv_[l_]]; n_ = np.linalg.norm(s_)
                rep_ = s_ / n_ if n_ > 1e-12 else fn_
                if float(rep_ @ fn_) < mind_:
                    rep_ = fn_                                           # a folded neighbourhood: the face's own normal is the one that cannot point behind it
                new_[l_] = rep_; fixed_ += 1; hit_ = True; worst_ = min(worst_, d_)
        faces_ += hit_
    if not fixed_:
        raise SystemExit("REFUSED: normal_repair is declared but no corner normal on the named region points behind its face: the declaration would do nothing")
    nme_.normals_split_custom_set([tuple(x_) for x_ in new_])
    nme_.update()
    chk_ = np.zeros(nl_ * 3); nme_.corner_normals.foreach_get("vector", chk_); chk_ = chk_.reshape(-1, 3)
    moved_ = int((np.abs(chk_ - cn_).max(1) > 1e-3).sum())
    NORMALFIX = {"bones_containing": words_, "min_weight": thr_, "min_dot": mind_, "region_faces": len(fnorm_), "faces_repaired": faces_, "corners_repaired": fixed_, "worst_dot_before": round(worst_, 3),
                 "corners_whose_normal_changed_after_reapplying": moved_}
    if moved_ > fixed_ * 3 + 50:
        raise SystemExit("REFUSED: re-applying the stored normals changed %d corners where %d were repaired: the other normals were not preserved" % (moved_, fixed_))
    print("NORMAL_REPAIR", json.dumps(NORMALFIX), flush=True)
# spec["back_cull_mask"] = {attribute, bones_containing: [...], min_weight} (2026-11-26): IN MEMORY, a vertex colour on the BODY: black on every corner of a face whose
# vertices ALL carry at least min_weight of their skin weight on bones whose name contains one of the given words (the hands and fingers), white everywhere else.
# The body shader (AF/StandardDoubleSided v3) does not draw a back face where it is black.  No vertex, weight, UV, normal or face is changed.
BACKCULL = None
if spec.get("back_cull_mask"):
    bc_ = spec["back_cull_mask"]
    body_ = objs[1]
    bme_ = body_.data
    if len(bme_.color_attributes):
        raise SystemExit("REFUSED: the body already carries colour attributes (%s): which one the shader would read is ambiguous" % ", ".join(a_.name for a_ in bme_.color_attributes))
    words_ = [str(w_) for w_ in bc_["bones_containing"]]
    hand_groups_ = {g_.index for g_ in body_.vertex_groups if any(w_ in g_.name for w_ in words_)}
    if not hand_groups_:
        raise SystemExit("REFUSED: no body vertex group matches %r: the mask would mark nothing" % words_)
    share_ = [0.0] * len(bme_.vertices)
    for v_ in bme_.vertices:
        tot_ = sum(g_.weight for g_ in v_.groups) or 1.0
        share_[v_.index] = sum(g_.weight for g_ in v_.groups if g_.group in hand_groups_) / tot_
    thr_ = float(bc_.get("min_weight", 0.5))
    attr_ = bme_.color_attributes.new(name=str(bc_["attribute"]), type="BYTE_COLOR", domain="CORNER")
    cols_ = [1.0] * (len(bme_.loops) * 4)
    marked_ = 0
    for p_ in bme_.polygons:
        if all(share_[v_] >= thr_ for v_ in p_.vertices):
            marked_ += 1
            for l_ in range(p_.loop_start, p_.loop_start + p_.loop_total):
                cols_[l_ * 4] = cols_[l_ * 4 + 1] = cols_[l_ * 4 + 2] = 0.0
    if not marked_ or marked_ > len(bme_.polygons) // 3:
        raise SystemExit("REFUSED: the mask would mark %d of %d body faces: not a hands-only mask" % (marked_, len(bme_.polygons)))
    attr_.data.foreach_set("color", cols_)
    bme_.color_attributes.active_color = attr_
    bme_.color_attributes.render_color_index = list(bme_.color_attributes).index(attr_)
    bme_.update()
    BACKCULL = {"attribute": str(bc_["attribute"]), "bones_containing": words_, "min_weight": thr_, "bone_groups_matched": len(hand_groups_), "faces_marked": marked_, "faces_total": len(bme_.polygons)}
    print("BACK_CULL_MASK", json.dumps(BACKCULL), flush=True)
for o in objs:
    o.select_set(True)
not_selected = [o.name for o in objs if not o.select_get()]
if not_selected:
    raise SystemExit("REFUSED: %s cannot be selected for export (hidden, or not in the view layer); nothing was written" % ", ".join(not_selected))
bpy.context.view_layer.objects.active = objs[0]
bpy.ops.export_scene.fbx(filepath=spec["out_fbx"], use_selection=True, object_types={"ARMATURE", "MESH"}, global_scale=1.0, apply_unit_scale=True, apply_scale_options="FBX_SCALE_ALL",
                         axis_forward="-Z", axis_up="Y", bake_space_transform=True, use_mesh_modifiers=False, add_leaf_bones=False, primary_bone_axis="Y", secondary_bone_axis="X",
                         use_armature_deform_only=False, bake_anim=False, use_tspace=True, mesh_smooth_type="FACE", path_mode="STRIP", embed_textures=False)
# the file must name the skeleton, the two meshes and every blend shape: an export that lacks one of them is not this candidate
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fbx_names  # noqa: E402
BONES = [b.name for b in objs[0].data.bones]
KEYS = [k.name for k in objs[1].data.shape_keys.key_blocks[1:]] if objs[1].data.shape_keys else []
lacking = fbx_names.missing_names(spec["out_fbx"], [o.name for o in objs] + BONES + KEYS)
if lacking:
    bad = spec["out_fbx"] + ".INCOMPLETE"
    os.replace(spec["out_fbx"], bad)                                    # this run's own output: kept under a name no importer reads
    raise SystemExit("REFUSED: the exported file lacks %d name(s) the candidate has (%s ...); it was kept as %s and is not an export" % (len(lacking), ", ".join(lacking[:6]), os.path.basename(bad)))
h = hashlib.sha256(open(spec["out_fbx"], "rb").read()).hexdigest()
def _facts(o):
    """What the exporter hands to Unity for one mesh object: material slot names in slot order, triangles per slot, UV layers and custom normals (compared with the Unity readback by tools/phase/material_parity.py)."""
    if o.type != "MESH":
        return None
    me = o.data
    me.calc_loop_triangles()
    per = [0] * max(1, len(o.material_slots))
    for t in me.loop_triangles:
        per[min(t.material_index, len(per) - 1)] += 1
    return {"material_slots": [sl.material.name if sl.material else None for sl in o.material_slots], "triangles_per_slot": per, "triangles": sum(per), "uv_layers": [u.name for u in me.uv_layers], "custom_normals": bool(me.has_custom_normals), "vertices": len(me.vertices)}


rep = {"fbx": spec["out_fbx"], "sha256": h, "bytes": os.path.getsize(spec["out_fbx"]), "source_blend": {"path": spec["blend"].replace("\\", "/"), "sha256": SOURCE_SHA}, "normals_from": NORMALS, "conceal_under": CONCEAL, "seam_twins": SEAMS, "back_cull_mask": BACKCULL, "normal_repair": NORMALFIX, "rigid_attach": RIGID, "objects": [o.name for o in objs], "objects_renamed_in_memory_for_export (route name: name in the blend)": RENAMED, "objects_linked_into_the_scene_in_memory_for_export": LINKED, "objects_shown_in_memory_for_export": SHOWN, "bones_in_the_file": len(BONES), "shape_keys": [k.name for k in bpy.data.objects["Lord_Z_Base_Body"].data.shape_keys.key_blocks],
       "object_facts": {o.name: _facts(o) for o in objs}}
json.dump(rep, open(spec["report"], "w"), indent=1)
print("EXPORTED", json.dumps(rep)[:300], flush=True)
