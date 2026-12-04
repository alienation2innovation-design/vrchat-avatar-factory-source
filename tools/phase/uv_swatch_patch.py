"""Blender writer (UV edit, topology-preserving profile): re-map DECLARED faces off a shared swatch texel so
they stop rendering as one flat colour, and save a NEW .blend.  Two modes; avatar-agnostic.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/uv_swatch_patch.py -- spec.json
spec = {blend, out_blend, report, object,
        faces: [[v0, v1, ...], ...] (vertex-set identified, each found exactly once), and ONE of:
        (a) target_window_uv [u, v] + target_window_px (24): project the faces into an EXISTING quiet texel
            window (real painted texels; NO atlas writes - the safe mode when no truly-empty rectangle
            exists, e.g. when degenerate sliver-UV faces fan across the free areas and sample anything
            written there), or
        (b) atlas, out_atlas, normal (optional), out_normal, patch_origin_uv [u, v] + patch_size_px +
            tone_rgb + tone_noise (4) + margin_px (6): write a new flat-tone patch into a rectangle verified
            EMPTY against BOTH the rasterized triangle coverage and every loop point (the 2026-10-31 lesson:
            a large or sliver UV triangle can span a rectangle without placing any vertex inside it - the
            first patch rect landed inside the nostril shading's sliver fan and changed the REST face).
        Plus derivation.

WHY (Gary's mouth-shape rejection, 2026-10-31).  The traced inner lip band (ring + first row, 221 faces) has
DEGENERATE UVs: every loop collapses to ONE texel (uv 0.0664, 0.0947 - rgb 38,10,14), shared with 507 other
faces including the whole cavity interior and the nostril-crease slivers, so the band renders as a flat
near-black frame that appears around the mouth the moment it opens - alien to a face whose rest muzzle shows
almost no lip colouring.  The cavity must STAY dark, so the texel cannot be recoloured; the band is re-mapped
instead.  Geometry, every shape key, weights, every UV outside the declared faces and (in window mode) every
atlas texel are bit-identical.  The geometric roll alternative was REFUTED in scratch first (d2: rolling the
rim visibly swallowed the lower teeth)."""
import json
import os
import sys

import bpy
import numpy as np

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, _REPO)
from tools.phase import writer_invariants as WI  # noqa: E402

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
window_mode = spec.get("target_window_uv") is not None
outputs = ("out_blend",) if window_mode else ("out_blend", "out_atlas")
for k in outputs:
    if os.path.exists(spec[k]):
        raise SystemExit("REFUSED: output exists: %s" % spec[k])
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
ob = bpy.data.objects[spec.get("object", "Lord_Z_Base_Body")]
me = ob.data
KB = me.shape_keys.key_blocks
uvd = me.uv_layers.active.data

wanted = [frozenset(int(v) for v in f) for f in spec["faces"]]
wset = set(wanted)
hits = {}
for p in me.polygons:
    key = frozenset(p.vertices)
    if key in wset:
        hits.setdefault(key, []).append(p.index)
targets = []
for w in wanted:
    got = hits.get(w, [])
    if len(got) != 1:
        raise SystemExit("REFUSED: face %s found %d times" % (sorted(w)[:4], len(got)))
    targets.append(got[0])
tset = set(targets)

order_names = [ob.name] + [o.name for o in bpy.data.objects if o.type == "MESH" and o.name != ob.name]
before = WI.extract_from_bpy(*order_names)

if window_mode:
    wu, wv = [float(x) for x in spec["target_window_uv"]]
    half_u = float(spec.get("target_window_px", 24)) / 2.0 / 4096.0
    iu0, iv0, iu1, iv1 = wu - half_u, wv - half_u, wu + half_u, wv + half_u
    rep_target = {"mode": "window", "window_uv": [wu, wv], "window_px": spec.get("target_window_px", 24)}
else:
    img = bpy.data.images.load(spec["atlas"])
    W, H = img.size
    raw = np.array(img.pixels[:], dtype=np.float32).reshape(H, W, 4)
    pw, ph = [int(x) for x in spec.get("patch_size_px", [128, 128])]
    ou, ov = [float(x) for x in spec["patch_origin_uv"]]
    ax0, ay0 = int(ou * W), int(ov * H)
    margin = int(spec.get("margin_px", 6))
    from tools.phase import uv_raster as UR
    every_face = [[uvd[l].uv[:] for l in pl.loop_indices] for pl in me.polygons if pl.index not in tset]
    GR = 1024
    cover = UR.footprint(every_face, GR, GR)
    gx0, gy0 = int((ax0 - margin) / W * GR), int((ay0 - margin) / H * GR)
    gx1, gy1 = int(np.ceil((ax0 + pw + margin) / W * GR)), int(np.ceil((ay0 + ph + margin) / H * GR))
    if cover[max(gy0, 0):gy1 + 1, max(gx0, 0):gx1 + 1].any():
        raise SystemExit("REFUSED: patch rectangle is not empty in the rasterized UV coverage")
    u_lo, u_hi = (ax0 - margin) / W, (ax0 + pw + margin) / W
    v_lo, v_hi = (ay0 - margin) / H, (ay0 + ph + margin) / H
    for pl in me.polygons:
        if pl.index in tset:
            continue
        for l in pl.loop_indices:
            u, v = uvd[l].uv
            if u_lo <= u <= u_hi and v_lo <= v <= v_hi:
                raise SystemExit("REFUSED: patch rectangle contains a loop point of face %d (degenerate-UV faces escape the rasterizer)" % pl.index)
    rng = np.random.default_rng(7)
    tone = np.array(spec["tone_rgb"], np.float32)
    noise = float(spec.get("tone_noise", 4.0))
    patch = np.clip(tone[None, None, :] + rng.normal(0, noise, (ph, pw, 3)), 0, 255) / 255.0
    raw[ay0:ay0 + ph, ax0:ax0 + pw, :3] = patch
    raw[ay0:ay0 + ph, ax0:ax0 + pw, 3] = 1.0
    a_img = bpy.data.images.new("patched", W, H, alpha=True)
    a_img.pixels.foreach_set(raw.ravel())
    a_img.filepath_raw = spec["out_atlas"]
    a_img.file_format = "PNG"
    a_img.save()
    if spec.get("normal"):
        n_img0 = bpy.data.images.load(spec["normal"])
        nraw = np.array(n_img0.pixels[:], dtype=np.float32).reshape(H, W, 4)
        nraw[ay0:ay0 + ph, ax0:ax0 + pw, :3] = np.array([0.5, 0.5, 1.0], np.float32)[None, None, :]
        nraw[ay0:ay0 + ph, ax0:ax0 + pw, 3] = 1.0
        n_img = bpy.data.images.new("patched_n", W, H, alpha=True)
        n_img.pixels.foreach_set(nraw.ravel())
        n_img.filepath_raw = spec["out_normal"]
        n_img.file_format = "PNG"
        n_img.save()
    iu0, iv0 = (ax0 + margin) / W, (ay0 + margin) / H
    iu1, iv1 = (ax0 + pw - margin) / W, (ay0 + ph - margin) / H
    rep_target = {"mode": "patch", "patch_px": [ax0, ay0, pw, ph], "tone_rgb": [float(x) for x in tone]}

# planar-project the target loops into the target range (the tone there is near-uniform, so projection
# distortion is irrelevant - the mapping just has to stay INSIDE the range)
verts = sorted({v for i in targets for v in me.polygons[i].vertices})
basis = np.array([q.co[:] for q in KB[0].data], np.float64)
P = basis[verts]
c = P.mean(axis=0)
X = P - c
u_, s_, vt = np.linalg.svd(X, full_matrices=False)
a = X @ vt[0]
b = X @ vt[1]
a = (a - a.min()) / max(a.max() - a.min(), 1e-9)
b = (b - b.min()) / max(b.max() - b.min(), 1e-9)
vmap = {v: (float(a[i]), float(b[i])) for i, v in enumerate(verts)}
changed = 0
for p in me.polygons:
    if p.index not in tset:
        continue
    for li, vi in zip(p.loop_indices, p.vertices):
        ua, vb = vmap[vi]
        uvd[li].uv = (iu0 + ua * (iu1 - iu0), iv0 + vb * (iv1 - iv0))
        changed += 1
me.update()

after = WI.extract_from_bpy(*order_names)
res = WI.verify("topology_preserving", before, after, region=verts, expected_blocks=len(KB))
WI.require(res)
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"], compress=False)
rep = dict(rep_target, faces=len(targets), verts=len(verts), loops_remapped=changed, invariants=WI.report_block(res))
json.dump(rep, open(spec["report"], "w"), indent=1)
print("UV SWATCH PATCH OK", json.dumps({k: v for k, v in rep.items() if k != "invariants"}))
