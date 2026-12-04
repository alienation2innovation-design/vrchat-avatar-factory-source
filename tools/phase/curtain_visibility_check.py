"""Blender check (read-only): prove the mouth curtain panels are NEVER visible outside the mouth aperture.
Renders the complete face and neck at neutral + every viseme key from front, both three-quarters and side,
twice - panels present and panels removed in-memory - and compares pixels.  REFUSES (exit 1) if a closed key
shows a difference outside the MOUTH REGION (the union of the open keys' moved-region boxes) or larger than
a slit (closed_slit_px, default 24: a dark panel seen through an existing shard gap at the lip line darkens
the gap - the intended function - and measures a handful of pixels; the regression's neck blocks measured
thousands, far below the mouth), or an open key shows a difference outside its own aperture region.  KNOWN LIMIT (measured on z3x,
2026-10-31): the open-state aperture is the key's whole moved-region box, which includes the dropped jaw -
panels protruding UNDER the jaw at open visemes pass this check and were caught by the adversarial face
inspection instead.  With every panel permanently collapsed (the final z3x state) the open-state rule is
moot; a future keyed curtain needs the aperture tightened to the lip-ring projection before trust.  This is the targeted regression check for the
2026-10-31 neutral-neck block regression: a panel that protrudes past the chin at neutral differs on the
neck pixels and fails here BEFORE any integration.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/curtain_visibility_check.py -- spec.json
spec = {blend, object, panel_vertices [[lo, hi], ...], out_dir (diff evidence pngs), report,
        open_keys (default: aa, E, ih, oh, ou), res (480), margin_px (8)}"""
import json
import math
import os
import sys

import bpy
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
res = int(spec.get("res", 480))
margin = int(spec.get("margin_px", 8))
out_dir = spec["out_dir"]
os.makedirs(out_dir, exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
ob = bpy.data.objects[spec.get("object", "Lord_Z_Base_Body")]
me = ob.data
KB = me.shape_keys.key_blocks
panel_idx = []
for lo, hi in spec["panel_vertices"]:
    panel_idx.extend(range(int(lo), int(hi) + 1))
panel_set = set(panel_idx)
VISEMES = [k.name for k in KB if k.name.startswith("vrc.v_") and k.name != "vrc.v_sil"]
open_keys = set(spec.get("open_keys") or ["vrc.v_" + s for s in ("aa", "E", "ih", "oh", "ou")])
states = [("neutral", None)] + [(k.split(".")[-1], k) for k in VISEMES]

sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.display.shading.light = "STUDIO"
sc.display.shading.color_type = "MATERIAL"
sc.render.resolution_x = sc.render.resolution_y = res
sc.render.film_transparent = False
cam = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.lens = 60
import mathutils
centre = mathutils.Vector((0.0, -0.06, 1.47))                  # face + neck + chin
ANGLES = {"front": 0.0, "threeq": 35.0, "threeq2": -35.0, "side": 85.0}

def render(path):
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    px = bpy.data.images.load(path)
    a = np.array(px.pixels[:], dtype=np.float32).reshape(res, res, 4)[:, :, :3]
    bpy.data.images.remove(px)
    return a

def set_state(key):
    for k in KB:
        k.value = 0.0
    if key:
        KB[key].value = 1.0

def shoot(prefix):
    out = {}
    for aname, yaw in ANGLES.items():
        a = math.radians(yaw)
        d = mathutils.Vector((math.sin(a) * -1.0, -math.cos(a), 0.05)).normalized()
        cam.location = centre + d * 0.75
        cam.rotation_euler = (d * -1).to_track_quat("-Z", "Y").to_euler()
        for sname, key in states:
            set_state(key)
            out[(aname, sname)] = render(os.path.join(out_dir, "%s_%s_%s.png" % (prefix, aname, sname)))
    return out

with_p = shoot("withP")
# remove the panel faces in-memory (nothing is saved; this file never writes the blend)
import bmesh
bm = bmesh.new()
bm.from_mesh(me)
bm.verts.ensure_lookup_table()
doomed = [f for f in bm.faces if all(v.index in panel_set for v in f.verts)]
bmesh.ops.delete(bm, geom=doomed, context="FACES")
bm.to_mesh(me)
bm.free()
me.update()
without_p = shoot("withoutP")

# aperture region per (angle, open state): projected bbox of the vertices the key moves, from the diff itself
# of the WITH renders... simpler and stricter: use the diff mask's allowed zone = the mouth bbox computed from
# the WITHOUT renders' key-vs-neutral difference (where the face itself moves = the mouth region), + margin.
problems = []
rows = []
slit_px = int(spec.get("closed_slit_px", 24))
# mouth region per angle: union of the OPEN keys' moved-region boxes (vs neutral, panels removed)
mouth_box = {}
for aname in ANGLES:
    base_wo = without_p[(aname, "neutral")]
    x0 = y0 = 10 ** 9
    x1 = y1 = -1
    for sname, key in states:
        if key is None:
            continue
        mv = (np.abs(without_p[(aname, sname)] - base_wo).max(axis=2) > 0.02)
        ys2, xs2 = np.nonzero(mv)
        if len(ys2):
            x0, y0 = min(x0, int(xs2.min())), min(y0, int(ys2.min()))
            x1, y1 = max(x1, int(xs2.max())), max(y1, int(ys2.max()))
    mouth_box[aname] = (max(x0 - margin, 0), max(y0 - margin, 0), x1 + margin, y1 + margin)
for aname in ANGLES:
    base_wo = without_p[(aname, "neutral")]
    for sname, key in states:
        d = (np.abs(with_p[(aname, sname)] - without_p[(aname, sname)]).max(axis=2) > 0.02)
        ndiff = int(d.sum())
        row = {"angle": aname, "state": sname, "diff_px": ndiff}
        if ndiff:
            ys, xs = np.nonzero(d)
            row["bbox"] = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
            if key is None or key.split(".")[-1] not in {k.split("_")[-1] for k in open_keys} and key not in open_keys:
                mx0, my0, mx1, my1 = mouth_box[aname]
                outside = d.copy()
                outside[my0:my1 + 1, mx0:mx1 + 1] = False
                n_out = int(outside.sum())
                row["outside_mouth_region_px"] = n_out
                if n_out or ndiff > slit_px:
                    problems.append("%s/%s: %d px differ on a CLOSED state (%d outside the mouth region; slit allowance %d)" % (aname, sname, ndiff, n_out, slit_px))
                    row["verdict"] = "FAIL_CLOSED_STATE"
                else:
                    row["verdict"] = "OK_THROUGH_GAP_SLIT"
            else:
                move = (np.abs(without_p[(aname, sname)] - base_wo).max(axis=2) > 0.02)
                ys2, xs2 = np.nonzero(move)
                if len(ys2) == 0:
                    problems.append("%s/%s: differs but the state moves nothing (no aperture)" % (aname, sname))
                    row["verdict"] = "FAIL_NO_APERTURE"
                else:
                    x0, y0, x1, y1 = xs2.min() - margin, ys2.min() - margin, xs2.max() + margin, ys2.max() + margin
                    outside = d.copy()
                    outside[max(y0, 0):y1 + 1, max(x0, 0):x1 + 1] = False
                    n_out = int(outside.sum())
                    row["outside_aperture_px"] = n_out
                    if n_out:
                        problems.append("%s/%s: %d pixels differ OUTSIDE the aperture" % (aname, sname, n_out))
                        row["verdict"] = "FAIL_OUTSIDE_APERTURE"
                    else:
                        row["verdict"] = "OK_INSIDE_APERTURE"
        else:
            row["verdict"] = "OK_NO_DIFF"
        rows.append(row)
rep = {"res": res, "margin_px": margin, "states": len(states), "angles": list(ANGLES), "rows": rows, "ok": not problems, "problems": problems}
json.dump(rep, open(spec["report"], "w"), indent=1)
print("CURTAIN VISIBILITY", "OK" if not problems else "FAIL", json.dumps(problems[:6]))
if problems:
    raise SystemExit(1)
