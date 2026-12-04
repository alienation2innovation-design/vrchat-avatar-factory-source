"""Blender writer (texture only): remove high-frequency speckle from the albedo texels that a declared mesh region samples, writing a NEW PNG.  Avatar-agnostic.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/albedo_despeckle.py -- spec.json
spec = {blend, report, object, atlas (the albedo the mesh samples), out_atlas (new PNG), centre_world [x,y,z], radius_m (faces with any vertex this close to the centre are the region),
        sigma_px (5: the scale of the smooth shading that is kept), hue_rule {order [B,R,G], min_step [15, 8]} (a texel breaking the product's skin hue is speckle), threshold (14; 0 disables the brightness test: a texel whose colour differs from the smooth estimate by more than this on any channel is speckle), rounds (3), grow_px (1), derivation}

WHY.  A generated texture can carry ragged dark marks (here: red-brown specks along a nostril's rim, seen in the closed-up Blender and Unity captures) that the soft shading around them does not explain.  The repair is texture-only and local: the region's UV footprint is
rasterised at the atlas size, a masked Gaussian estimate of the smooth colour is computed from the footprint's own texels excluding outliers (so the soft shading survives and no colour from another island leaks in), and a texel that departs from that estimate by more than the
threshold is replaced by the estimate.  Texels outside the footprint, all geometry, UVs, weights, keys and materials are bit-identical (profile texture_only, checked against the saved PNG)."""
import json
import os
import sys

import bpy
import numpy as np

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, _REPO)
from tools.phase import uv_raster as UR  # noqa: E402
from tools.phase import writer_invariants as WI  # noqa: E402

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_atlas"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
ob = bpy.data.objects[spec.get("object", "Lord_Z_Base_Body")]
me = ob.data
mw = np.array(ob.matrix_world)
V = np.array([v.co[:] for v in me.vertices], np.float64)
Vw = (np.c_[V, np.ones(len(V))] @ mw.T)[:, :3]
centre = np.array(spec["centre_world"], float)
near = np.linalg.norm(Vw - centre, axis=1) < float(spec["radius_m"])
img = bpy.data.images.load(spec["atlas"])
W, H = img.size
raw = np.array(img.pixels[:], dtype=np.float32).reshape(H, W, 4)
px = raw[:, :, :3] * 255.0
uvd = me.uv_layers.active.data
faces = [p for p in me.polygons if any(near[v] for v in p.vertices)]
if not faces:
    raise SystemExit("REFUSED: no faces within radius_m of centre_world")
mask = UR.footprint([[uvd[l].uv[:] for l in p.loop_indices] for p in faces], W, H)
sigma = float(spec.get("sigma_px", 5))
thr = float(spec.get("threshold", 14))
rounds = int(spec.get("rounds", 3))
grow = int(spec.get("grow_px", 2))
fill_it = int(spec.get("fill_iterations", 400))
hue = spec.get("hue_rule", {"order": ["B", "R", "G"], "min_step": [15, 8]})
rad = int(np.ceil(sigma * 3))
kern = np.exp(-0.5 * (np.arange(-rad, rad + 1) / sigma) ** 2)
kern /= kern.sum()


def blur(a):
    out = np.apply_along_axis(lambda v: np.convolve(v, kern, mode="same"), 1, a)
    return np.apply_along_axis(lambda v: np.convolve(v, kern, mode="same"), 0, out)


# connected components of the footprint (4-connectivity): each UV island is repaired from ITS OWN texels, so the colour of a neighbouring island (a different part of the face) never leaks across a seam
comps = UR.components(mask)
new_px = px.copy()
gut_mask = mask.copy()
rep_total = out_total = 0
dev_b, dev_a, dev_n = 0.0, 0.0, 0
hue_before = int(UR.off_hue(px, hue)[UR.dilate(mask, int(spec.get("gutter_px", 2)))].sum())
for members in comps:
    if len(members) < 4:
        continue
    my, mx = np.array([t[0] for t in members]), np.array([t[1] for t in members])
    y0, y1, x0, x1 = max(my.min() - rad - 2, 0), min(my.max() + rad + 3, H), max(mx.min() - rad - 2, 0), min(mx.max() + rad + 3, W)
    m = np.zeros((y1 - y0, x1 - x0))
    m[my - y0, mx - x0] = 1.0
    for _ in range(int(spec.get("gutter_px", 2))):   # the island's own gutter texels (bilinear sampling at a seam reads them)
        g = m.copy()
        g[1:, :] = np.maximum(g[1:, :], m[:-1, :]); g[:-1, :] = np.maximum(g[:-1, :], m[1:, :]); g[:, 1:] = np.maximum(g[:, 1:], m[:, :-1]); g[:, :-1] = np.maximum(g[:, :-1], m[:, 1:])
        m = g
    P = px[y0:y1, x0:x1].copy()

    def smooth_estimate(good):
        w = blur(good)
        return np.stack([blur(P[:, :, c] * good) for c in range(3)], axis=2) / np.maximum(w, 1e-6)[:, :, None], w

    # the product's skin hue (order of channels and minimum steps): a texel that breaks it is not skin shading whatever its brightness (the nostril rim marks are red-brown on purple skin)
    ob_, ob2 = [{"R": 0, "G": 1, "B": 2}[c] for c in hue["order"][:2]], [{"R": 0, "G": 1, "B": 2}[c] for c in hue["order"][1:3]]
    off_hue = ~((P[:, :, ob_[0]] - P[:, :, ob_[1]] >= hue["min_step"][0]) & (P[:, :, ob2[0]] - P[:, :, ob2[1]] >= hue["min_step"][1]))
    good = m.copy()
    out = np.zeros(m.shape, bool)
    for _ in range(rounds):
        est, w = smooth_estimate(good)
        out = (m > 0) & off_hue
        if thr > 0:
            out |= (np.abs(P - est).max(axis=2) > thr) & (m > 0) & (w > 1e-3)
        good = m * (~out)
    if not out.any():
        continue
    est, w = smooth_estimate(good)
    unk = out.copy()
    for _ in range(grow):
        g = unk.copy()
        g[1:, :] |= unk[:-1, :]; g[:-1, :] |= unk[1:, :]; g[:, 1:] |= unk[:, :-1]; g[:, :-1] |= unk[:, 1:]
        unk = g & (m > 0)
    known = (m > 0) & ~unk
    if known.sum() < 8:
        continue
    fill = np.where(known[:, :, None], P, est)
    inside = (m > 0).astype(float)
    for _ in range(fill_it):
        nb = np.zeros_like(fill)
        cnt = np.zeros(m.shape)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb += np.roll(fill, (dy, dx), axis=(0, 1)) * np.roll(inside, (dy, dx), axis=(0, 1))[:, :, None]
            cnt += np.roll(inside, (dy, dx), axis=(0, 1))
        fill = np.where(unk[:, :, None], nb / np.maximum(cnt, 1)[:, :, None], fill)
    sub = new_px[y0:y1, x0:x1]
    sub[unk] = fill[unk]
    rep_total += int(unk.sum())
    gut_mask[y0:y1, x0:x1] |= unk
    out_total += int(out.sum())
    dev_b += float(np.abs(P - est).max(axis=2)[m > 0].sum())
    dev_a += float(np.abs(sub - est).max(axis=2)[m > 0].sum())
    dev_n += int((m > 0).sum())
changed = (np.abs(new_px - px).max(axis=2) > 0)
out_raw = raw.copy()
out_raw[:, :, :3] = np.clip(new_px / 255.0, 0, 1).astype(np.float32)
a_img = bpy.data.images.new("despeckle", W, H, alpha=True)
a_img.pixels.foreach_set(out_raw.ravel())
a_img.filepath_raw = spec["out_atlas"]
a_img.file_format = "PNG"
a_img.save()
# read the SAVED file back: the invariant is about the PNG that ships
chk = bpy.data.images.load(spec["out_atlas"], check_existing=False)
saved = np.array(chk.pixels[:], dtype=np.float32).reshape(H, W, 4)[:, :, :3] * 255.0
q = lambda a: np.rint(a).astype(np.int32)
diff = (q(saved) != q(px)).any(axis=2)
whole = gut_mask
snap = WI.extract_from_bpy(*([ob.name] + [o.name for o in bpy.data.objects if o.type == "MESH" and o.name != ob.name]))
before = dict(snap, image=q(px))
after = dict(snap, image=q(saved))
res_inv = WI.verify("texture_only", before, after, texel_mask=whole)
WI.require(res_inv)
hue_after = int(UR.off_hue(saved, hue)[UR.dilate(mask, int(spec.get("gutter_px", 2)))].sum())
rep = {"off_hue_texels_before": hue_before, "off_hue_texels_after": hue_after, "region_faces": len(faces), "footprint_texels": int(mask.sum()), "islands": len(comps), "speckle_texels": out_total, "replaced_texels": rep_total, "texels_changed_in_png": int(diff.sum()),
       "mean_abs_dev_from_smooth_before": round(dev_b / max(dev_n, 1), 3), "mean_abs_dev_from_smooth_after": round(dev_a / max(dev_n, 1), 3), "sigma_px": sigma, "threshold": thr, "invariants": WI.report_block(res_inv)}
json.dump(rep, open(spec["report"], "w"), indent=1)
print("DESPECKLE OK", json.dumps({k: v for k, v in rep.items() if k != "invariants"}))
