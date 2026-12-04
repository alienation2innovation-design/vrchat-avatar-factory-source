"""Blender writer (UV edit + a texture patch, topology-preserving profile): give the closed-lid sheet and the ring around each eye their OWN patch of skin texture instead of a flat swatch texel, and save a NEW .blend plus new albedo / normal PNGs.  Avatar-agnostic; product values come from the spec.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/lid_sheet_texel.py -- spec.json
spec = {blend, out_blend, report, object, atlas (the albedo the mesh samples), out_atlas (new PNG), normal (optional: the normal map), out_normal, keys ["Blink_L","Blink_R"], move_mm (3), ring_steps (3), swatch_v_max (0.1),
        donor_window_uv: [u, v] (lower-left of a skin window), donor_px (256), patch_origin_uv: [[u,v], [u,v]] (one per key; lower-left of an EMPTY rectangle), patch_size_px: [w, h] (512, 256), margin_px (6), dark_luma (40),
        skin_rule {"min_luma","max_luma","order","min_step"} (the product's skin hue), min_donor_skin_fraction (0.98), max_colour_delta (25), derivation}

WHY.  The lid sheet (the faces the Blink keys move) and the ring of faces around each eye sample one or two texels of the atlas's bottom swatch strip: a flat colour (RGB 112,89,140, std 0) darker than the textured skin around it, with collapsed UVs, so a closed lid reads as a flat sheet with a visible edge.  A first method (continue the
face chart with an affine fit) was REFUSED by its own check: the chart near the eye is not affine (fit error over 1,000 texels).  This writer instead (1) finds the lid/ring faces on the swatch strip, (2) verifies that the chosen patch rectangles are EMPTY in the atlas's UV coverage and that the donor window is skin (the product's hue rule), (3) fills each patch with the donor skin
window, mirror-tiled so its seams do not show, (4) flattens the same rectangle in the normal map, and (5) projects each eye's lid/ring loops planarly (their own PCA plane) onto the patch.  Geometry, shape keys, weights and every UV outside the target loops are bit-identical; every atlas / normal texel outside the patches is bit-identical; dark lash/outline faces are left alone."""
import json
import os
import sys

import bmesh
import bpy
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]) or os.path.exists(spec["out_atlas"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
ob = bpy.data.objects[spec.get("object", "Lord_Z_Base_Body")]
me = ob.data
KB = me.shape_keys.key_blocks
basis = np.array([v.co[:] for v in KB[0].data], np.float64)
keys_before = {k.name: np.array([q.co[:] for q in k.data], np.float32) for k in KB}
w_before = [[(g.group, round(g.weight, 6)) for g in v.groups] for v in me.vertices]
uvd = me.uv_layers.active.data
uv0 = np.array([l.uv[:] for l in uvd], np.float64)
img = bpy.data.images.load(spec["atlas"])
W, H = img.size
px_raw = np.array(img.pixels[:], dtype=np.float32).reshape(H, W, 4)
px = px_raw[:, :, :3] * 255.0
rule = spec.get("skin_rule", {"min_luma": 70, "max_luma": 235, "order": ["B", "R", "G"], "min_step": 10})
ch = {"R": 0, "G": 1, "B": 2}
o = [ch[x] for x in rule["order"]]
step = float(rule.get("min_step", 10))


def is_skin(col):
    col = np.atleast_2d(col)
    return (col[:, o[0]] >= col[:, o[1]] + step) & (col[:, o[1]] >= col[:, o[2]] + step) & (col.mean(axis=1) >= rule["min_luma"]) & (col.mean(axis=1) <= rule["max_luma"])


def sample(uv):
    x = np.clip((uv[:, 0] * (W - 1)).round().astype(int), 0, W - 1)
    y = np.clip((uv[:, 1] * (H - 1)).round().astype(int), 0, H - 1)
    return px[y, x]


# ---- UV coverage of every face (to prove the patches are empty) at 1024
RC = 1024
cov = np.zeros((RC, RC), np.uint8)
for p in me.polygons:
    uv = np.array([uvd[l].uv[:] for l in p.loop_indices])
    for k in range(1, len(uv) - 1):
        t = np.array([uv[0], uv[k], uv[k + 1]]) * (RC - 1)
        x0, x1, y0, y1 = int(np.floor(t[:, 0].min())), int(np.ceil(t[:, 0].max())), int(np.floor(t[:, 1].min())), int(np.ceil(t[:, 1].max()))
        if x1 < 0 or y1 < 0 or x0 >= RC or y0 >= RC:
            continue
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, RC - 1), min(y1, RC - 1)
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        d = (t[1, 1] - t[2, 1]) * (t[0, 0] - t[2, 0]) + (t[2, 0] - t[1, 0]) * (t[0, 1] - t[2, 1])
        if abs(d) < 1e-9:
            continue
        a = ((t[1, 1] - t[2, 1]) * (gx - t[2, 0]) + (t[2, 0] - t[1, 0]) * (gy - t[2, 1])) / d
        b = ((t[2, 1] - t[0, 1]) * (gx - t[2, 0]) + (t[0, 0] - t[2, 0]) * (gy - t[2, 1])) / d
        cov[y0:y1 + 1, x0:x1 + 1][(a >= -0.01) & (b >= -0.01) & (1 - a - b >= -0.01)] = 1

swatch_v = float(spec.get("swatch_v_max", 0.1))
dark_luma = float(spec.get("dark_luma", 40))
face_loops = [list(p.loop_indices) for p in me.polygons]
face_uv_c = np.array([uv0[ls].mean(axis=0) for ls in face_loops])
face_col = sample(face_uv_c)
bm = bmesh.new()
bm.from_mesh(me)
bm.faces.ensure_lookup_table()
adj = {}
for f in bm.faces:
    for e in f.edges:
        for g in e.link_faces:
            if g.index != f.index:
                adj.setdefault(f.index, set()).add(g.index)
bm.free()

# ---- donor window: must be skin
dpx = int(spec.get("donor_px", 256))
du, dv = spec["donor_window_uv"]
dx0, dy0 = int(round(du * (W - 1))), int(round(dv * (H - 1)))
donor = px_raw[dy0:dy0 + dpx, dx0:dx0 + dpx, :].copy()
donor_skin_fraction = float(is_skin(donor[:, :, :3].reshape(-1, 3) * 255.0).mean())
if donor_skin_fraction < float(spec.get("min_donor_skin_fraction", 0.98)):
    raise SystemExit("REFUSED: the donor window is only %.2f skin (rule %s)" % (donor_skin_fraction, rule))
donor_mean = (donor[:, :, :3] * 255.0).reshape(-1, 3).mean(axis=0)
donor_std = (donor[:, :, :3] * 255.0).reshape(-1, 3).std(axis=0)
pw, ph = [int(v) for v in spec.get("patch_size_px", [512, 256])]
margin = int(spec.get("margin_px", 6))
out_px = px_raw.copy()
nrm_img = None
if spec.get("normal"):
    nrm_img = bpy.data.images.load(spec["normal"])
    nrm_img.colorspace_settings.name = "Non-Color"
    nrm_px = np.array(nrm_img.pixels[:], dtype=np.float32).reshape(nrm_img.size[1], nrm_img.size[0], 4)
    out_nrm = nrm_px.copy()
new_uv = uv0.copy()
sides = {}
patches = []
for ki, key in enumerate(spec.get("keys", ["Blink_L", "Blink_R"])):
    d = np.linalg.norm(keys_before[key].astype(np.float64) - basis, axis=1)
    moved = {p.index for p in me.polygons if all(d[v] > float(spec.get("move_mm", 3)) / 1000.0 for v in p.vertices)}
    ring, fr = set(), set(moved)
    for _ in range(int(spec.get("ring_steps", 3))):
        nxt = set()
        for fi in fr:
            for g in adj.get(fi, ()):
                if g not in moved and g not in ring:
                    nxt.add(g)
        ring |= nxt
        fr = nxt
    luma = face_col.mean(axis=1)
    targets = sorted(i for i in (moved | ring) if face_uv_c[i, 1] <= swatch_v and luma[i] >= dark_luma)
    if not targets:
        raise SystemExit("REFUSED: %s: no swatch-textured lid/ring faces found" % key)
    # the patch rectangle (atlas pixels) must be EMPTY in the UV coverage (with margin), and clear of the swatch strip
    ou, ov = spec["patch_origin_uv"][ki]
    ax0, ay0 = int(round(ou * (W - 1))), int(round(ov * (H - 1)))
    if ov <= swatch_v + 0.02:
        raise SystemExit("REFUSED: the patch for %s lies in or beside the swatch strip" % key)
    cx0, cx1 = max(0, (ax0 - margin) * RC // W), min(RC, (ax0 + pw + margin) * RC // W + 1)
    cy0, cy1 = max(0, (ay0 - margin) * RC // H), min(RC, (ay0 + ph + margin) * RC // H + 1)
    if cov[cy0:cy1, cx0:cx1].any():
        raise SystemExit("REFUSED: the patch for %s is not empty in the atlas UV coverage" % key)
    for p2 in patches:
        if not (ax0 + pw + margin <= p2[0] or p2[0] + p2[2] + margin <= ax0 or ay0 + ph + margin <= p2[1] or p2[1] + p2[3] + margin <= ay0):
            raise SystemExit("REFUSED: the patches overlap")
    patches.append((ax0, ay0, pw, ph))
    # fill: the donor window, mirror-tiled
    ys, xs = np.mgrid[0:ph, 0:pw]
    def mirror(i, n):
        m = i % (2 * n)
        return np.where(m < n, m, 2 * n - 1 - m)
    out_px[ay0:ay0 + ph, ax0:ax0 + pw, :] = donor[mirror(ys, dpx), mirror(xs, dpx), :]
    if nrm_img is not None:
        out_nrm[ay0:ay0 + ph, ax0:ax0 + pw, :3] = np.array([0.5, 0.5, 1.0], np.float32)
    # planar projection of the target loops onto the patch (their own PCA plane)
    verts = sorted({me.loops[li].vertex_index for i in targets for li in face_loops[i]})
    P = basis[verts]
    c0 = P.mean(axis=0)
    _w, _V = np.linalg.eigh(np.cov((P - c0).T))
    e1, e2 = _V[:, 2], _V[:, 1]
    a, b = (P - c0) @ e1, (P - c0) @ e2
    inner_w, inner_h = pw - 2 * margin, ph - 2 * margin
    if (a.max() - a.min()) < (b.max() - b.min()):
        a, b = b, a
    ua = (a - a.min()) / max(a.max() - a.min(), 1e-9)
    vb = (b - b.min()) / max(b.max() - b.min(), 1e-9)
    vmap = {v: ((ax0 + margin + ua[n] * inner_w) / (W - 1), (ay0 + margin + vb[n] * inner_h) / (H - 1)) for n, v in enumerate(verts)}
    for i in targets:
        for li in face_loops[i]:
            new_uv[li] = vmap[me.loops[li].vertex_index]
    tl = np.array([li for i in targets for li in face_loops[i]])
    smp = sample_new = out_px[np.clip((new_uv[tl, 1] * (H - 1)).round().astype(int), 0, H - 1), np.clip((new_uv[tl, 0] * (W - 1)).round().astype(int), 0, W - 1), :3] * 255.0
    sides[key] = {"target_faces": len(targets), "moved_ring": [len(moved), len(ring)], "patch_px": [ax0, ay0, pw, ph], "patch_origin_uv": [ou, ov], "new_samples_mean_rgb": np.round(smp.mean(axis=0), 1).tolist(), "new_samples_std_rgb": np.round(smp.std(axis=0), 1).tolist(),
                  "skin_fraction_of_samples": round(float(is_skin(smp).mean()), 3), "colour_delta_to_donor": round(float(np.linalg.norm(smp.mean(axis=0) - donor_mean)), 1), "grain_std_ratio_to_donor": round(float(smp.std(axis=0).mean() / max(donor_std.mean(), 1e-6)), 2),
                  "flat_swatch_rgb_before": np.round(face_col[targets].mean(axis=0), 1).tolist()}
    sides[key]["_targets"] = targets
ok = all(v["skin_fraction_of_samples"] >= 0.95 and v["colour_delta_to_donor"] <= float(spec.get("max_colour_delta", 25)) for v in sides.values())
target_all = {i for v in sides.values() for i in v["_targets"]}
for v in sides.values():
    del v["_targets"]
rep = {"sides": sides, "donor": {"window_uv": [du, dv], "skin_fraction": round(donor_skin_fraction, 3), "mean_rgb": np.round(donor_mean, 1).tolist(), "std_rgb": np.round(donor_std, 1).tolist()}, "target_faces_total": len(target_all), "invariants": {"profile": "topology_preserving", "ok": False, "checks": {}}}
if ok:
    for li in range(len(uvd)):
        uvd[li].uv = (float(new_uv[li][0]), float(new_uv[li][1]))
    me.update()
    tl_all = {li for i in target_all for li in face_loops[i]}
    after_uv = np.array([l.uv[:] for l in me.uv_layers.active.data], np.float64)
    other = np.array([i for i in range(len(after_uv)) if i not in tl_all])
    mask = np.ones((H, W), bool)
    for (x0, y0, w_, h_) in patches:
        mask[y0:y0 + h_, x0:x0 + w_] = False
    chk = {"uv_outside_targets_bit_identical": bool(np.array_equal(after_uv[other], uv0[other])),
           "vertices_and_keys_unchanged": bool(all(np.array_equal(np.array([q.co[:] for q in k.data], np.float32), keys_before[k.name]) for k in me.shape_keys.key_blocks)),
           "weights_unchanged": bool(w_before == [[(g.group, round(g.weight, 6)) for g in v.groups] for v in me.vertices]),
           "mesh_equals_basis": bool(np.array_equal(np.array([v.co[:] for v in me.vertices], np.float32), np.array([q.co[:] for q in KB[0].data], np.float32))),
           "atlas_outside_patches_bit_identical": bool(np.array_equal(out_px[mask], px_raw[mask])),
           "patches_empty_in_uv_coverage": True}
    rep["invariants"] = {"profile": "topology_preserving", "ok": all(chk.values()), "checks": chk}
json.dump(rep, open(spec["report"], "w"), indent=1)
if not ok:
    raise SystemExit("REFUSED: the patch texels are not skin / not colour-matched (see report): %s" % {k: (v["skin_fraction_of_samples"], v["colour_delta_to_donor"]) for k, v in sides.items()})
if not rep["invariants"]["ok"]:
    raise SystemExit("REFUSED: invariants %s" % rep["invariants"]["checks"])
a_img = bpy.data.images.new("lid_atlas", W, H, alpha=True)
a_img.pixels.foreach_set(out_px.ravel())
a_img.filepath_raw = spec["out_atlas"]
a_img.file_format = "PNG"
a_img.save()
if nrm_img is not None:
    n_img = bpy.data.images.new("lid_normal", nrm_img.size[0], nrm_img.size[1], alpha=True)
    n_img.colorspace_settings.name = "Non-Color"
    n_img.pixels.foreach_set(out_nrm.ravel())
    n_img.filepath_raw = spec["out_normal"]
    n_img.file_format = "PNG"
    n_img.save()
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
print("LID OK", json.dumps(sides)[:1500])
