"""SINGLE BLENDER WRITER: rebuild each fitted garment's solid from its FITTED OUTER WALL, so the wall thickness is exact everywhere.

    blender -b <blend after the residual fit> --python blender_scripts/authoring/lordz_resolidify.py -- <spec.json> <out.blend>

spec: {"garments": [{"name": ..., "wall_m": 0.003, "centre": [x,y,z], "axis": [0,0,1], "parts": [...optional...], "bevel_m": 0.0006, "bevel_segments": 3}]}

Why: the residual fit lifts both walls of the solid by the same radial amount per cell; where the lift changes quickly across the cell grid the two walls shear against each other and the cloth is locally thinner than its wall (the instrument reads 1.2-1.3 mm for a 2.5-3 mm wall).  The outer wall is what the fit
decided; the thickness is a property the builder owes.  The outer wall (faces looking away from the garment's axis, the bevelled rim removed) is taken as the sheet, Solidify FIXED builds the inner wall exactly `wall_m` behind it, and the rim is bevelled again.  UVs and weights do not exist yet at this stage (they come after), so nothing is lost.
Every other object is untouched; the garment keeps its object name."""
import json
import math
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
OUT = sys.argv[sys.argv.index("--") + 2]
report = {}


def select_only(obj):
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)


for g in SPEC["garments"]:
    obj = bpy.data.objects[g["name"]]
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    n_before = len(bm.faces)
    cen = [f.calc_center_median() for f in bm.faces]
    nor = [f.normal.copy() for f in bm.faces]
    parts = g.get("parts") or []
    sign = np.zeros(n_before)
    for i, (c, n) in enumerate(zip(cen, nor)):
        if parts:
            pt = next((q for q in parts if q["select"].get("zmin", -9) <= c.z <= q["select"].get("zmax", 9) and q["select"].get("xmin", -9) <= c.x <= q["select"].get("xmax", 9)), parts[0])
            cc, a_ = Vector(pt["centre"]), Vector(pt["axis"]).normalized()
        else:
            cc, a_ = Vector(g["centre"]), Vector(g["axis"]).normalized()
        ref = cc + a_ * (c - cc).dot(a_)
        sign[i] = 1.0 if (c - ref).dot(n) >= 0 else -1.0
    for _ in range(3):                                      # the majority of a face and its edge neighbours
        new = sign.copy()
        for f in bm.faces:
            nb = [sign[o.index] for e in f.edges for o in e.link_faces if o.index != f.index]
            new[f.index] = 1.0 if (sum(nb) + 2 * sign[f.index]) >= 0 else -1.0
        sign = new
    outer = sign > 0
    rim = np.array([any(len(e.link_faces) == 2 and math.degrees(e.calc_face_angle(0.0)) > g.get("rim_crease_deg", 20.0) for e in f.edges) for f in bm.faces], bool)
    keep = outer & ~rim
    # the visible outer wall only: its connected pieces of a few hundred faces or more (slivers beside the rim are dropped)
    comp = -np.ones(n_before, int)
    nc = 0
    for f0 in range(n_before):
        if not keep[f0] or comp[f0] >= 0:
            continue
        st = [f0]
        comp[f0] = nc
        while st:
            x = st.pop()
            for e in bm.faces[x].edges:
                for o in e.link_faces:
                    if keep[o.index] and comp[o.index] < 0:
                        comp[o.index] = nc
                        st.append(o.index)
        nc += 1
    sizes = np.bincount(comp[comp >= 0], minlength=nc)
    keep = np.isin(comp, np.nonzero(sizes >= g.get("min_piece_faces", 200))[0])
    drop = [bm.faces[i] for i in range(n_before) if not keep[i]]
    bmesh.ops.delete(bm, geom=drop, context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    # the bevel of the previous solid left rows of faces a fifth of a millimetre wide along the boundary; they collapse into the boundary line (a solidify of 3 mm over them would fold)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=g.get("weld_m", 0.0006))
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges[:], dist=1e-5)
    tiny = [f for f in bm.faces if f.calc_area() < 1e-8]
    if tiny:
        bmesh.ops.delete(bm, geom=tiny, context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.to_mesh(me)
    bm.free()
    me.update()
    for p in me.polygons:
        p.use_smooth = True
    select_only(obj)
    sol = obj.modifiers.new("solid", "SOLIDIFY")
    sol.thickness, sol.offset, sol.use_even_offset, sol.use_rim, sol.nonmanifold_thickness_mode = g["wall_m"], -1.0, False, True, "FIXED"
    bpy.ops.object.modifier_apply(modifier=sol.name)
    bev = obj.modifiers.new("bevel", "BEVEL")
    bev.limit_method, bev.angle_limit, bev.width, bev.segments, bev.offset_type = "ANGLE", math.radians(g.get("bevel_angle_deg", 80.0)), g.get("bevel_m", 0.0006), g.get("bevel_segments", 3), "OFFSET"
    bpy.ops.object.modifier_apply(modifier=bev.name)
    report[g["name"]] = {"faces_before": n_before, "outer_wall_faces": int(keep.sum()), "faces_after": len(obj.data.polygons), "wall_m": g["wall_m"]}
bpy.ops.wm.save_as_mainfile(filepath=OUT, copy=True, relative_remap=False)
_sr_stage_report.write_stage_report(_SRPath(OUT), stage='lordz_resolidify')
json.dump(report, open(OUT + ".resolidify.json", "w"), indent=1)
print("RESOLIDIFIED", OUT, json.dumps(report))
