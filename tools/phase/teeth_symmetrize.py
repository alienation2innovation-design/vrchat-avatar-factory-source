"""Blender writer: make an uneven row of pointed teeth symmetric by keeping the symmetric pair of long teeth and shortening the others toward the stub height, and save a NEW .blend.  A successor tool.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/teeth_symmetrize.py -- spec.json
spec = {blend, out_blend, report, object (default Lord_Z_Base_Body), atlas (PNG: white faces = teeth), driver_key (default vrc.v_aa: only faces the open mouth touches are examined),
        spike_min_mm (2.0: a tooth whose height exceeds this is a long tooth), centre_x_mm (0.0: the face's midline the kept pair must mirror about), unify_height_mm (optional: EVERY tooth is rescaled about its gum line to this height, giving an even row; replaces the pair logic), shorten_fraction (0.7: how much of an unpaired long tooth's height is removed), max_asym_mm (1.0: the kept pair must be this symmetric about it)}

WHAT IT DOES.  Teeth are the closed loops where white faces (the albedo at the face's UV) meet the rest of the mesh.  A loop taller than spike_min_mm is a long tooth.  The long teeth are paired by mirroring about the face's midline; the best-matching
pair stays, every other long tooth is SHORTENED by shorten_fraction (0.7) of its height, toward the stub height, so the row stays continuous (a fully collapsed tooth leaves a dark notch).  The same displacement is added to the Basis and every key row (a key that moves a tooth vertex keeps its motion and the report names it); the script refuses if no symmetric pair exists, or if any vertex outside the flattened teeth changed.  This is an APPEARANCE change to reused geometry: it is reported as such and judged by Gary; the predecessor keeps the old teeth."""
import json
import os
import sys

import bmesh
import bpy
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
ob = bpy.data.objects[spec.get("object", "Lord_Z_Base_Body")]
me = ob.data
KB = me.shape_keys.key_blocks
orig = {k.name: np.array([q.co[:] for q in k.data], np.float64) for k in KB}
basis = orig[KB[0].name]
drv = orig[spec.get("driver_key", "vrc.v_aa")]
mag = np.linalg.norm(drv - basis, axis=1)
img = bpy.data.images.load(spec["atlas"])
AW, AH = img.size
apx = np.array(img.pixels[:], dtype=np.float32).reshape(AH, AW, 4)
uvl = me.uv_layers.active.data
white = set()
for pg in me.polygons:
    if not any(mag[v] > 0.0005 for v in pg.vertices):
        continue
    uv = np.mean([uvl[l].uv[:] for l in pg.loop_indices], axis=0)
    c = apx[int(np.clip(uv[1] * AH, 0, AH - 1)), int(np.clip(uv[0] * AW, 0, AW - 1)), :3] * 255
    if c.mean() > 190 and (c.max() - c.min()) < 60:
        white.add(pg.index)
bm = bmesh.new()
bm.from_mesh(me)
bm.edges.ensure_lookup_table()
adj = {}
for e in bm.edges:
    if (len(e.link_faces) == 2 and ((e.link_faces[0].index in white) != (e.link_faces[1].index in white))) or (len(e.link_faces) == 1 and e.link_faces[0].index in white):
        a, b = e.verts[0].index, e.verts[1].index
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
bm.free()
teeth, seen = [], set()
for s0 in adj:
    if s0 in seen:
        continue
    comp, st = [], [s0]
    while st:
        v = st.pop()
        if v in seen:
            continue
        seen.add(v)
        comp.append(v)
        st.extend(adj[v])
    teeth.append(comp)
rows = []
for comp in teeth:
    P = basis[comp] * 1000
    rows.append({"verts": comp, "x": float(P[:, 0].mean()), "zmin": float(P[:, 2].min()), "zmax": float(P[:, 2].max()), "h": float(np.ptp(P[:, 2]))})
uniform = spec.get("unify_height_mm")
long_ = [r for r in rows if r["h"] > float(spec.get("spike_min_mm", 2.0))]
if uniform:
    long_ = rows       # every tooth is rescaled; no pair is chosen

if not uniform and len(long_) < 3:
    raise SystemExit("REFUSED: %d long teeth found; nothing uneven to regularize" % len(long_))
if not uniform:
    mid = float(spec.get("centre_x_mm", 0.0))        # the face's own midline (the avatar is built symmetric about x = 0); NOT the row's median, which sits off the midline when the row itself is uneven
    best = None
    for i in range(len(long_)):
        for j in range(i + 1, len(long_)):
            asym = abs((long_[i]["x"] - mid) + (long_[j]["x"] - mid))
            if best is None or asym < best[0]:
                best = (asym, i, j)
    if best[0] > float(spec.get("max_asym_mm", 1.0)):
        raise SystemExit("REFUSED: the best mirror pair of long teeth is %.2f mm off symmetric (limit %s)" % (best[0], spec.get("max_asym_mm", 1.0)))
else:
    best = (0.0, 0, 0)
keep = set() if uniform else {best[1], best[2]}
delta = np.zeros((len(me.vertices), 3))
flat = []
for i, r in enumerate(long_):
    if i in keep:
        continue
    for v in r["verts"]:
        z = basis[v][2] * 1000
        if uniform:      # the tooth's height is rescaled about its gum line (its top) to the common height
            hh = max(r["h"], 1e-6)
            delta[v][2] = ((r["zmax"] - (r["zmax"] - z) / hh * float(uniform)) - z) / 1000.0
            continue
        if z < r["zmax"] - 0.5:
            delta[v][2] = (r["zmax"] - z) * float(spec.get("shorten_fraction", 0.7)) / 1000.0       # shortened, not collapsed: a collapsed tooth leaves a dark notch in the row
    flat.append({"x_mm": round(r["x"], 2), "height_mm": round(r["h"], 2), "to_mm": float(uniform) if uniform else None})
moved = np.where(np.linalg.norm(delta, axis=1) > 0)[0]
moving_keys = [k.name for k in KB if not np.allclose(orig[k.name][moved], basis[moved], atol=1e-6)]     # keys that move a flattened tooth vertex keep their motion: the same displacement is added to their rows
new = {k.name: orig[k.name] + delta for k in KB}
for k in KB:
    k.data.foreach_set("co", new[k.name].ravel().astype(np.float32))
me.vertices.foreach_set("co", new[KB[0].name].ravel().astype(np.float32))
me.update()
still = np.setdiff1d(np.arange(len(me.vertices)), moved)
for k in KB:
    now = np.array([q.co[:] for q in k.data], np.float32)
    if not np.array_equal(now[still], orig[k.name][still].astype(np.float32)):
        raise SystemExit("REFUSED: key %s changed outside the flattened teeth" % k.name)
rep = {"teeth_loops": len(rows), "long_teeth_before": [{"x_mm": round(r["x"], 2), "height_mm": round(r["h"], 2)} for r in long_], "kept_pair_x_mm": [round(long_[i]["x"], 2) for i in sorted(keep)], "unify_height_mm": uniform, "flattened": flat,
       "moved_vertices": int(len(moved)), "max_move_mm": round(float(np.abs(delta).max()) * 1000, 2), "keys_shifted": [k.name for k in KB], "keys_that_move_the_flattened_vertices": moving_keys,
       "appearance_change": "REUSED TEETH GEOMETRY RESHAPED: judged by Gary; the predecessor keeps the old teeth"}
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
json.dump(rep, open(spec["report"], "w"), indent=1)
print("TEETH SYMMETRIZE OK", json.dumps(rep)[:600])
