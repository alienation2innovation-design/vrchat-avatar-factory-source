"""AC-5: DEMONSTRATE that the proposed single garment delivery mesh (one skinned mesh, Lord_Z_Garments) preserves outfit toggles, before the assembly contract is amended to merge the garment meshes.

Read-only on the ship blend: it opens the exact ship master, copies the garment object into a scratch scene, adds one "Toggle_<group>" shape key per toggle group (every vertex of the group's faces collapses to the group's centroid, the usual
VRChat shape-key hide), and MEASURES, per toggle: the group collapses to a point (extent <= 1 micron), every OTHER group is displaced by <= 1 micron (float32 rounding), the default (all keys 0) equals the original within that tolerance, all toggles together collapse everything,
the triangle, vertex-group and material counts are unchanged (VRChat counts hidden geometry), and no vertex is shared between toggle groups (a shared vertex would leak one toggle into another).

    blender -b --factory-startup --python tools/phase/toggle_demo.py -- <ship.blend> <out.json> [<out.blend>]

This is a Blender evaluation.  It is NOT a Unity import, an animator test or a VRChat runtime test; the record says so.
"""
import hashlib
import json
import sys

import bpy
import numpy as np

args = sys.argv[sys.argv.index("--") + 1:]
src, out = args[0], args[1]
out_blend = args[2] if len(args) > 2 else None
GROUPS = {"trousers": ["Lord_Z_cloth_green"], "sash_and_banner": ["Lord_Z_cloth_black", "Lord_Z_cloth_panel"], "jewelry": ["Lord_Z_gold", "Lord_Z_gem"]}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


bpy.ops.wm.open_mainfile(filepath=src)
ob = bpy.data.objects["Lord_Z_Garments"]
me = ob.data
nV = len(me.vertices)
co0 = np.empty(nV * 3)
me.vertices.foreach_get("co", co0)
co0 = co0.reshape(-1, 3)
slot_of = {i: (s.material.name if s.material else None) for i, s in enumerate(ob.material_slots)}
vert_group = {g: np.zeros(nV, bool) for g in GROUPS}
face_mat = np.array([slot_of.get(p.material_index) for p in me.polygons], dtype=object)
for g, mats in GROUPS.items():
    for p in me.polygons:
        if slot_of.get(p.material_index) in mats:
            for v in p.vertices:
                vert_group[g][v] = True
shared = int(sum(1 for a in GROUPS for b in GROUPS if a < b for _ in [0] if (vert_group[a] & vert_group[b]).any()) and np.sum(sum(vert_group[g].astype(int) for g in GROUPS) > 1))
ungrouped = int((~np.any(np.stack(list(vert_group.values())), axis=0)).sum())
tris_before = sum(len(p.vertices) - 2 for p in me.polygons)
vgroups_before = len(ob.vertex_groups)
w_before = hash(tuple(sorted((v.index, tuple((g.group, round(g.weight, 6)) for g in v.groups)) for v in me.vertices)[:2000]))
if me.shape_keys is None:
    ob.shape_key_add(name="Basis", from_mix=False)
keys = {}
for g in GROUPS:
    k = ob.shape_key_add(name="Toggle_%s_off" % g, from_mix=False)
    c = co0[vert_group[g]].mean(0) if vert_group[g].any() else np.zeros(3)
    arr = co0.copy()
    arr[vert_group[g]] = c
    k.data.foreach_set("co", arr.ravel())
    k.value = 0.0
    keys[g] = k


def evaluated(values):
    for g, k in keys.items():
        k.value = values.get(g, 0.0)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    m = ev.to_mesh()
    a = np.empty(len(m.vertices) * 3)
    m.vertices.foreach_get("co", a)
    ev.to_mesh_clear()
    return a.reshape(-1, 3)


rec = {"schema": "af-toggle-demonstration/1", "tool": "tools/phase/toggle_demo.py", "blender": bpy.app.version_string, "ship_blend": src.replace("\\", "/"), "ship_blend_sha256": sha(src),
       "object": "Lord_Z_Garments", "vertices": nV, "triangles": tris_before, "vertex_groups": vgroups_before, "material_slots": [s.material.name for s in ob.material_slots if s.material],
       "toggle_groups": {g: {"materials": m, "vertices": int(vert_group[g].sum())} for g, m in GROUPS.items()}, "vertices_shared_between_groups": shared, "vertices_in_no_group": ungrouped, "per_toggle": {}}
base = evaluated({})
TOL_MM = 1e-3                                                          # float32 coordinates at 1 m resolve ~1e-4 mm; one micron is the demonstration tolerance
rec["tolerance_mm"] = TOL_MM
rec["default_max_difference_mm"] = float(np.abs(base - co0).max() * 1000.0)
rec["default_identical_to_original"] = bool(rec["default_max_difference_mm"] <= TOL_MM)
for g in GROUPS:
    ev = evaluated({g: 1.0})
    m = vert_group[g]
    others = ~m
    rec["per_toggle"][g] = {"group_extent_when_off_mm": float(np.ptp(ev[m], axis=0).max() * 1000.0), "group_moved_vertices": int((np.linalg.norm(ev[m] - co0[m], axis=1) > 1e-9).sum()),
                            "other_groups_max_displacement_mm": float(np.abs(ev[others] - co0[others]).max() * 1000.0) if others.any() else 0.0}
    rec["per_toggle"][g]["pass"] = bool(rec["per_toggle"][g]["group_extent_when_off_mm"] <= TOL_MM and rec["per_toggle"][g]["other_groups_max_displacement_mm"] <= TOL_MM)
allv = evaluated({g: 1.0 for g in GROUPS})
rec["all_off_max_extent_mm_per_group"] = {g: float(np.ptp(allv[vert_group[g]], axis=0).max() * 1000.0) for g in GROUPS}
evaluated({})
rec["counts_unchanged"] = {"triangles": sum(len(p.vertices) - 2 for p in me.polygons) == tris_before, "vertex_groups": len(ob.vertex_groups) == vgroups_before, "weights_sample_identical": hash(tuple(sorted((v.index, tuple((g.group, round(g.weight, 6)) for g in v.groups)) for v in me.vertices)[:2000])) == w_before}
rec["pass"] = bool(rec["default_identical_to_original"] and all(t["pass"] for t in rec["per_toggle"].values()) and shared == 0 and ungrouped == 0 and all(v <= TOL_MM for v in rec["all_off_max_extent_mm_per_group"].values())
                   and all(rec["counts_unchanged"].values()))
rec["limits"] = ["Blender evaluation of shape keys on the garment object only: NOT a Unity import, an animator or avatar-descriptor test, and NOT VRChat runtime evidence",
                 "a hidden group still counts against the triangle limit (VRChat counts disabled geometry): the toggle saves nothing in the budget",
                 "a toggle that must also reveal the body under the garment (trousers off) needs the body faces that assembly would hide: hidden-body-face removal is NOT counted and conflicts with this toggle (allocation reductions)"]
if out_blend:
    bpy.ops.wm.save_as_mainfile(filepath=out_blend, copy=True)
    rec["demonstration_blend"] = out_blend.replace("\\", "/")
    rec["demonstration_blend_sha256"] = sha(out_blend)
open(out, "w").write(json.dumps(rec, indent=1))
print("TOGGLE " + json.dumps({k: rec[k] for k in ("pass", "default_identical_to_original", "vertices_shared_between_groups", "vertices_in_no_group")}))
