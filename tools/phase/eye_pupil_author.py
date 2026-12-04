"""Blender writer: give PAINTED eyes a moving pupil (avatar-agnostic) and save a NEW .blend.  A successor tool: the neutral face must stay exactly as it is.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/eye_pupil_author.py -- spec.json
spec = {blend, out_blend, report, object (default Lord_Z_Base_Body), armature (default Armature), head_bone (default Head),
        eyes: {BoneName: {contour_world: [[x,y,z]...] (the painted pupil's outline as 3D surface points), pupil_centre_world, normal, sphere_centre_world (the eye bone's head: the centre of the sphere the surface follows)}}  (from tools/phase/eye_texture.py),
        block_texel_xy: [x, y] (the atlas texel of the pupil colour), atlas: [W, H], offset_m (0.0005: the patch stands this far off the surface), tail_m (0.01),
        zero_keys: [names] (optional: shape keys added with ZERO deltas, e.g. LookUp / LookDown so the descriptor's three eyelid slots all exist),
        hide_keys: {KeyName: [BoneNames]} (optional: while the key is on, that eye's patch SINKS by hide_depth_m below the surface, so the eyelids that close over the eye cover the pupil: Blink: both, Blink_L: LeftEye, Blink_R: RightEye), hide_depth_m (0.0025),
        smooth_rounds (2: Chaikin rounds on the pupil outline, in the tangent plane),
        lift_keys: {KeyName: {BoneName: lift_m}} (optional: a key that raises that eye's PATCH vertices along their surface normal by lift_m; the descriptor's looking-up / looking-down eyelid slots drive such keys with the gaze, so the pupil clears the rising surface above and below the eye)}

WHAT IT DOES.  For each eye a thin pupil patch with the painted pupil's own outline is built on the head surface (offset along the surface normal), UV-mapped to the pupil-colour texel, weighted 100% to a new eye bone (parent Head, HEAD AT
THE CENTRE OF THE FITTED SURFACE SPHERE so the patch slides along the surface when the bone turns, tail forward).  Existing vertices, shape key rows and weights are compared bit for bit before and after and the script refuses if one
changed: only vertices, bones, vertex groups and (optionally) zero-delta keys are ADDED, so with the texture step (the pupil lifted out of the atlas) the neutral face is the painted one.  The patch has zero rows in every key (it does not
follow Blink or the visemes)."""
import json
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
ob = bpy.data.objects[spec.get("object", "Lord_Z_Base_Body")]
arm = bpy.data.objects[spec.get("armature", "Armature")]
me = ob.data
mwi = ob.matrix_world.inverted()
n0 = len(me.vertices)
base0 = np.array([v.co[:] for v in me.vertices], np.float64)
keys0 = {k.name: np.array([q.co[:] for q in k.data], np.float64) for k in me.shape_keys.key_blocks}
groups0 = {v.index: sorted((ob.vertex_groups[g.group].name, round(g.weight, 6)) for g in v.groups) for v in me.vertices}
off, tail = float(spec.get("offset_m", 0.0005)), float(spec.get("tail_m", 0.01))
W, Hh = spec["atlas"]
bm = bmesh.new()
bm.from_mesh(me)
uvl = bm.loops.layers.uv.active
new = {}
for bone, e in spec["eyes"].items():
    ordered = "outline_world" in e                                            # the pupil's true (possibly concave) outline, already in order: no angular sort, ear-clipping triangulation
    pts = np.array(e["outline_world"] if ordered else e["contour_world"], float)
    cen = np.array(e["pupil_centre_world"], float)
    nrm = np.array(e["normal"], float)
    nrm /= np.linalg.norm(nrm)
    e1 = np.cross(nrm, [0, 0, 1.0])
    e1 /= max(np.linalg.norm(e1), 1e-9)
    e2 = np.cross(nrm, e1)
    if not ordered:
        pts = pts[np.argsort(np.arctan2((pts - cen) @ e2, (pts - cen) @ e1))]
    sph = np.array(e["sphere_centre_world"], float)
    R = float(np.linalg.norm(cen - sph))
    xy = np.c_[(pts - cen) @ e1, (pts - cen) @ e2]
    for _ in range(int(spec.get("smooth_rounds", 2))):                       # Chaikin corner cutting: a rounded pupil outline instead of the texel hull's polygon
        nxt = np.roll(xy, -1, axis=0)
        xy = np.vstack([0.75 * xy + 0.25 * nxt, 0.25 * xy + 0.75 * nxt]).reshape(2, -1, 2).transpose(1, 0, 2).reshape(-1, 2)
    pts = cen + np.outer(xy[:, 0], e1) + np.outer(xy[:, 1], e2)
    nrms = np.tile(nrm, (len(pts), 1))                                           # (a projection onto the fitted sphere was tried: it put the rim 0.5-1.5 mm under the real surface, which is flatter; the patch stays on the tangent plane, proud by offset_m)
    loc = lambda p: Vector(mwi @ Vector(p))
    verts = [bm.verts.new(loc(cen + nrm * off))] + [bm.verts.new(loc(p + n_ * off)) for p, n_ in zip(pts, nrms)]
    if ordered:                                                                   # ear clipping on the tangent-plane outline (the centre vertex stays, unused by a face, so the vertex count and ranges are unchanged)
        poly = [(float(x), float(y)) for x, y in zip((pts - cen) @ e1, (pts - cen) @ e2)]
        if sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1] for i in range(len(poly))) < 0:
            idx = list(range(len(poly) - 1, -1, -1))
        else:
            idx = list(range(len(poly)))
        cross = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        def in_tri(p_, a, b, c):
            return cross(a, b, p_) >= 0 and cross(b, c, p_) >= 0 and cross(c, a, p_) >= 0
        tris = []
        guard = 0
        while len(idx) > 3 and guard < 10000:
            guard += 1
            for j in range(len(idx)):
                i0, i1, i2 = idx[j - 1], idx[j], idx[(j + 1) % len(idx)]
                a, b, c = poly[i0], poly[i1], poly[i2]
                if cross(a, b, c) <= 1e-14:
                    continue
                if any(in_tri(poly[q], a, b, c) for q in idx if q not in (i0, i1, i2)):
                    continue
                tris.append((i0, i1, i2)); del idx[j]; break
            else:
                raise SystemExit("REFUSED: the pupil outline could not be triangulated")
        tris.append((idx[0], idx[1], idx[2]))
        tri_list = [(1 + a_, 1 + b_, 1 + c_) for a_, b_, c_ in tris]
    else:
        tri_list = [(0, 1 + k, 1 + (k + 1) % len(pts)) for k in range(len(pts))]
    for t3 in tri_list:
        f = bm.faces.new((verts[t3[0]], verts[t3[1]], verts[t3[2]]))
        f.material_index = 0
        for l in f.loops:
            l[uvl].uv = ((spec["block_texel_xy"][0] + 2) / W, 1.0 - (spec["block_texel_xy"][1] + 2) / Hh)
    new[bone] = {"count": len(verts), "centre": cen, "normal": nrm, "sphere": np.array(e["sphere_centre_world"], float)}
bm.to_mesh(me)
bm.free()
me.update()
n1 = len(me.vertices)
for z in list(spec.get("zero_keys", [])) + list(spec.get("lift_keys", {})):
    if z not in me.shape_keys.key_blocks:
        ob.shape_key_add(name=z, from_mix=False)
now = np.array([v.co[:] for v in me.vertices], np.float64)
for k in me.shape_keys.key_blocks:
    arr = np.array([q.co[:] for q in k.data], np.float64)
    if len(arr) != n1:
        raise SystemExit("REFUSED: key %s has %d rows for %d vertices" % (k.name, len(arr), n1))
    if k.name in keys0:
        arr[:n0] = keys0[k.name]
        arr[n0:] = now[n0:]
    else:
        arr[:] = now                       # a new zero-delta key: the Basis as it is
    k.data.foreach_set("co", arr.ravel().astype(np.float32))
lift_report = {}
hide_depth = float(spec.get("hide_depth_m", 0.0025))
for kname in spec.get("hide_keys", {}):
    if kname not in me.shape_keys.key_blocks:
        raise SystemExit("REFUSED: hide key %s does not exist" % kname)
cursor0 = n0
for bone, d in new.items():
    cnt = d["count"]
    nloc = np.array(mwi.to_3x3() @ Vector(d["normal"]))
    nloc /= np.linalg.norm(nloc)
    for kname, per in spec.get("lift_keys", {}).items():
        lift = float(per.get(bone, 0.0))
        k = me.shape_keys.key_blocks[kname]
        arr = np.array([q.co[:] for q in k.data], np.float64)
        arr[cursor0:cursor0 + cnt] += nloc * lift
        k.data.foreach_set("co", arr.ravel().astype(np.float32))
        lift_report.setdefault(kname, {})[bone] = lift * 1000
    for kname, bones_ in spec.get("hide_keys", {}).items():
        if bone in bones_:
            k = me.shape_keys.key_blocks[kname]
            arr = np.array([q.co[:] for q in k.data], np.float64)
            arr[cursor0:cursor0 + cnt] -= nloc * (off + hide_depth)
            k.data.foreach_set("co", arr.ravel().astype(np.float32))
            lift_report.setdefault(kname, {})[bone] = -(off + hide_depth) * 1000
    cursor0 += cnt
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
eb = arm.data.edit_bones
head = eb[spec.get("head_bone", "Head")]
inv = arm.matrix_world.inverted()
for bone, d in new.items():
    b = eb.new(bone)
    b.parent = head
    fwd = d["centre"] - d["sphere"]
    dist = float(np.linalg.norm(fwd))
    fwd /= dist
    b.head = inv @ Vector(d["sphere"])
    b.tail = inv @ Vector(d["sphere"] + fwd * (dist + tail))
    b.use_connect = False
bpy.ops.object.mode_set(mode="OBJECT")
for bone in new:
    ob.vertex_groups.new(name=bone)
cursor = n0
report = {"eyes": {}}
for bone, d in new.items():
    ob.vertex_groups[bone].add(list(range(cursor, cursor + d["count"])), 1.0, "REPLACE")
    report["eyes"][bone] = {"patch_vertices": d["count"], "vertex_range": [cursor, cursor + d["count"]], "pivot_world": [round(float(x), 5) for x in d["sphere"]], "pivot_to_pupil_mm": round(float(np.linalg.norm(d["centre"] - d["sphere"])) * 1000, 2)}
    cursor += d["count"]
me.update()
after = np.array([v.co[:] for v in me.vertices], np.float64)
if not np.array_equal(after[:n0].astype(np.float32), base0.astype(np.float32)):
    raise SystemExit("REFUSED: an existing vertex moved")
for name, a0 in keys0.items():
    a = np.array([q.co[:] for q in me.shape_keys.key_blocks[name].data], np.float64)[:n0]
    if not np.array_equal(a.astype(np.float32), a0.astype(np.float32)):
        raise SystemExit("REFUSED: shape key %s changed on an existing vertex" % name)
for i in range(n0):
    g = sorted((ob.vertex_groups[x.group].name, round(x.weight, 6)) for x in me.vertices[i].groups)
    if g != groups0[i]:
        raise SystemExit("REFUSED: the weights of vertex %d changed" % i)
report["added_zero_keys"] = list(spec.get("zero_keys", []))
report["patch_lift_keys_mm"] = lift_report
report["existing_vertices_keys_weights_bit_identical"] = True
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
json.dump(report, open(spec["report"], "w"), indent=1)
print("EYE PUPIL AUTHOR OK", json.dumps(report))
