"""Blender writer: FLATTEN a tangent-space normal map inside the UV footprint of a chosen set of mesh polygons (the localized face), feathered at its border, and save a NEW PNG.  Avatar-agnostic; a successor tool.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/normal_flatten_region.py -- spec.json
spec = {blend, object (Lord_Z_Base_Body), normal_png (the source map), out_png, report, box: {x_abs_max (0.17), y_max (-0.055), z_min (1.43), z_max (1.72)} (centres of the polygons to treat, mesh/world metres),
        dilate_px (3), feather_px (6), strength (1.0: 1 = fully flat), derivation}

WHY.  The localized patchwork on Lord Z's face (blotchy nose and muzzle, dark specks at the nostrils, torn-looking lids) comes from the body normal map disagreeing with the face surface that the mouth and eye repairs reshaped: the map was baked against the source surface, so where the
repaired surface differs, the map adds shading that belongs to geometry that is no longer there (found by the hands-on repair r07 and confirmed on the Unity capture of z2u).  Flattening the normal map inside the face's own UV footprint keeps every vertex, UV, material slot and shape key (nothing about the mesh, the
toggles or the controllers changes) and leaves the albedo and the rest of the body's normal detail untouched; only the face loses the stale relief.  The PNG is written in Non-Color so no value is re-encoded outside the mask."""
import json
import os
import sys

import bpy
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_png"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
ob = bpy.data.objects[spec.get("object", "Lord_Z_Base_Body")]
me = ob.data
uvl = me.uv_layers.active.data
box = {"x_abs_max": 0.17, "y_max": -0.055, "z_min": 1.43, "z_max": 1.72}
box.update(spec.get("box", {}))
img = bpy.data.images.load(spec["normal_png"])
img.colorspace_settings.name = "Non-Color"
W, H = img.size
px = np.array(img.pixels[:], dtype=np.float32).reshape(H, W, 4)
mask = np.zeros((H, W), np.float32)
ntri = 0
for p in me.polygons:
    c = p.center
    if not (abs(c.x) <= box["x_abs_max"] and c.y <= box["y_max"] and box["z_min"] <= c.z <= box["z_max"]):
        continue
    uv = [np.array(uvl[l].uv[:]) for l in p.loop_indices]
    for k in range(1, len(uv) - 1):
        tri = np.array([uv[0], uv[k], uv[k + 1]])
        X, Y = tri[:, 0] * (W - 1), tri[:, 1] * (H - 1)
        x0, x1, y0, y1 = int(np.floor(X.min())), int(np.ceil(X.max())), int(np.floor(Y.min())), int(np.ceil(Y.max()))
        if x1 < 0 or y1 < 0 or x0 >= W or y0 >= H:
            continue
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        d = (Y[1] - Y[2]) * (X[0] - X[2]) + (X[2] - X[1]) * (Y[0] - Y[2])
        if abs(d) < 1e-9:
            continue
        a = ((Y[1] - Y[2]) * (gx - X[2]) + (X[2] - X[1]) * (gy - Y[2])) / d
        b = ((Y[2] - Y[0]) * (gx - X[2]) + (X[0] - X[2]) * (gy - Y[2])) / d
        c_ = 1 - a - b
        ins = (a >= -0.02) & (b >= -0.02) & (c_ >= -0.02)
        mask[y0:y1 + 1, x0:x1 + 1][ins] = 1.0
        ntri += 1


def box_blur(m, r):
    k = 2 * r + 1
    pad = np.pad(m, r, mode="edge")
    c = np.cumsum(np.cumsum(pad, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


r_d = int(spec.get("dilate_px", 3))
if r_d:
    mask = (box_blur(mask, r_d) > 0.0).astype(np.float32)
r_f = int(spec.get("feather_px", 6))
soft = box_blur(mask, r_f) if r_f else mask
soft = np.maximum(soft, 0)
soft = np.where(mask > 0, np.maximum(soft, 1.0 - 1e-6) if False else 1.0, soft) * float(spec.get("strength", 1.0))
flat = np.array([0.5, 0.5, 1.0], np.float32)
out = px.copy()
out[:, :, :3] = px[:, :, :3] * (1 - soft[:, :, None]) + flat * soft[:, :, None]
changed = float((np.abs(out[:, :, :3] - px[:, :, :3]).max(axis=2) > 1e-6).mean())
img2 = bpy.data.images.new("flat", W, H, alpha=True)
img2.colorspace_settings.name = "Non-Color"
img2.pixels.foreach_set(out.ravel())
img2.filepath_raw = spec["out_png"]
img2.file_format = "PNG"
img2.save()
rep = {"triangles_rasterised": ntri, "image": [W, H], "mask_fraction": round(float((mask > 0).mean()), 5), "changed_pixel_fraction": round(changed, 5), "feather_px": r_f, "dilate_px": r_d, "box": box, "source": spec["normal_png"], "out": spec["out_png"]}
json.dump(rep, open(spec["report"], "w"), indent=1)
print("NORMAL FLATTEN OK", json.dumps(rep))
