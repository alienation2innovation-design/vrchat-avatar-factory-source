"""Arm candidate lineage A, OFFLINE: CANDIDATE-OWNED texture copies for the two forearms.  The shared originals are only read.
The body's normal map and albedo carry the source's diagonal strands on the forearms (they survive any geometry change).  Inside a soft mask over each forearm's skin
(from just below the elbow to just short of the wrist hinge), on COPIES written to the candidate folder:
  normal map: blended toward the flat normal by `normal_amount` (the geometry now carries the broad forms; the map keeps a little skin texture);
  albedo:     blended toward its own broad colour (a wide blur taken inside the forearm's UV island only) by `albedo_amount`, which removes the painted strand lines and
              keeps the skin's colour and its slow gradients.
Nothing outside the two masks changes by a single value.  Usage: python -B a08_textures.py <design tag> [params.json]"""
import hashlib
import json
import sys

import numpy as np
from PIL import Image

import arm_common as C

Image.MAX_IMAGE_PIXELS = None
TAG = sys.argv[1]
PRM = {"normal_amount": 0.75, "albedo_amount": 0.8, "albedo_blur_px": 36, "in_mm": [5.0, 35.0], "out_before_hinge_mm": [30.0, 8.0], "feather_px": 6}
if len(sys.argv) > 2:
    PRM.update(json.loads(open(sys.argv[2]).read()))
CD = C.OUT.parent / "session" / "candidate"
U = np.load(CD / "candidate_uv.npz", allow_pickle=True)
Z = np.load(C.OUT / ("design_%s.npz" % TAG), allow_pickle=True)
mat = json.loads((CD / "body_material.json").read_text())
src = {n["name"]: n["filepath"] for n in mat["nodes"] if n["type"] == "TEX_IMAGE"}
smooth = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
co = U["co"].astype(float)
m_v = np.zeros(len(co))
for side, sg in (("Left", 1.0), ("Right", -1.0)):
    centre, fd = Z["%s_zone_centre" % side], Z["%s_zone_fd" % side]
    s_h = float((Z["%s_new_Hand" % side] - centre) @ fd)
    s = (co - centre) @ fd
    r = np.linalg.norm((co - centre) - np.outer(s, fd), axis=1)
    w = smooth((s * 1000 - PRM["in_mm"][0]) / (PRM["in_mm"][1] - PRM["in_mm"][0])) * (1 - smooth((s * 1000 - (s_h * 1000 - PRM["out_before_hinge_mm"][0])) / (PRM["out_before_hinge_mm"][0] - PRM["out_before_hinge_mm"][1])))
    m_v = np.maximum(m_v, np.where((r < 0.12) & (sg * co[:, 0] > 0.2), w, 0.0))
N = 4096
mask = np.zeros((N, N), np.float32)
tv, tl, uv = U["tri_vertices"], U["tri_loops"], U["uv"].astype(float)
sel = np.where(m_v[tv].max(1) > 1e-4)[0]
for t in sel:
    p = uv[tl[t]] * N
    x, y = p[:, 0], (1.0 - uv[tl[t]][:, 1]) * N                       # image row 0 is the top of the picture (v = 1)
    x0, x1 = int(max(np.floor(x.min()) - 1, 0)), int(min(np.ceil(x.max()) + 1, N - 1))
    y0, y1 = int(max(np.floor(y.min()) - 1, 0)), int(min(np.ceil(y.max()) + 1, N - 1))
    den = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
    if abs(den) < 1e-12 or x1 < x0 or y1 < y0:
        continue
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
    l0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / den
    l1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / den
    l2 = 1 - l0 - l1
    ins = (l0 >= -0.02) & (l1 >= -0.02) & (l2 >= -0.02)
    val = np.clip(l0, 0, 1) * m_v[tv[t, 0]] + np.clip(l1, 0, 1) * m_v[tv[t, 1]] + np.clip(l2, 0, 1) * m_v[tv[t, 2]]
    sub = mask[y0:y1 + 1, x0:x1 + 1]
    sub[ins] = np.maximum(sub[ins], val[ins].astype(np.float32))
ys, xs = np.where(mask > 0)
pad = int(PRM["albedo_blur_px"] * 3 + 16)
by0, by1, bx0, bx1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, N), max(xs.min() - pad, 0), min(xs.max() + pad + 1, N)


def box(a, r):
    c = np.cumsum(np.pad(a, ((r + 1, r), (0, 0)), mode="edge"), axis=0, dtype=np.float64)
    a = (c[2 * r + 1:] - c[:-2 * r - 1]) / (2 * r + 1)
    c = np.cumsum(np.pad(a, ((0, 0), (r + 1, r)), mode="edge"), axis=1, dtype=np.float64)
    return ((c[:, 2 * r + 1:] - c[:, :-2 * r - 1]) / (2 * r + 1)).astype(np.float32)


def gauss(a, r):
    for _ in range(3):
        a = box(a, max(1, r // 2))
    return a


M = mask[by0:by1, bx0:bx1]
cover = (M > 0).astype(np.float32)
Mf = np.clip(gauss(M, PRM["feather_px"]) * (gauss(cover, PRM["feather_px"]) > 0.02), 0, 1)
Mf = np.maximum(Mf * cover, 0)                                        # the feather softens the mask's own edge; it never reaches outside the forearm's skin
out_dir = CD / "textures"
out_dir.mkdir(exist_ok=True)
rep = {"schema": "lead-arm-candidate-textures/1", "design": TAG, "parameters": PRM, "mask": {"pixels_covered": int((mask > 0).sum()), "bbox_px": [int(bx0), int(by0), int(bx1), int(by1)], "triangles": int(len(sel))}, "images": {}}
for key, amount in (("Normal", PRM["normal_amount"]), ("Albedo", PRM["albedo_amount"])):
    im = Image.open(src[key])
    assert im.size == (N, N), im.size
    mode = im.mode
    a = np.asarray(im).copy()
    crop = a[by0:by1, bx0:bx1].astype(np.float32)
    k = crop.shape[2] if crop.ndim == 3 else 1
    if crop.ndim == 2:
        crop = crop[:, :, None]
    w = (Mf * amount)[:, :, None]
    new = crop.copy()
    if key == "Normal":
        flat = np.array([127.5, 127.5, 255.0], np.float32)
        new[:, :, :3] = crop[:, :, :3] * (1 - w) + flat[None, None, :min(3, k)] * w
    else:
        den = np.maximum(gauss(cover, PRM["albedo_blur_px"]), 1e-4)
        for c in range(min(3, k)):
            broad = gauss(crop[:, :, c] * cover, PRM["albedo_blur_px"]) / den
            new[:, :, c] = crop[:, :, c] * (1 - w[:, :, 0]) + broad * w[:, :, 0]
    res = a.copy()
    res[by0:by1, bx0:bx1] = np.clip(np.rint(new), 0, 255).astype(a.dtype).reshape(a[by0:by1, bx0:bx1].shape)
    changed = np.any(res != a, axis=2) if res.ndim == 3 else (res != a)
    outside = changed & ~(mask > 0)
    dst = out_dir / ("arm_a_%s_%s.png" % (key.lower(), TAG))
    Image.fromarray(res, mode).save(dst, optimize=False, compress_level=6)
    rep["images"][key] = {"source": src[key], "source_sha256": hashlib.sha256(open(src[key], "rb").read()).hexdigest(), "copy": str(dst), "copy_sha256": hashlib.sha256(dst.read_bytes()).hexdigest(), "mode": mode,
                          "pixels_changed": int(changed.sum()), "pixels_changed_outside_the_mask": int(outside.sum()), "max_channel_change": int(np.abs(res.astype(int) - a.astype(int)).max())}
    Image.fromarray(np.concatenate([a[by0:by1, bx0:bx1, :3], res[by0:by1, bx0:bx1, :3]], 1)).resize(((bx1 - bx0) // 2 * 2 // 2, (by1 - by0) // 2)).save(C.OUT / ("texture_%s_%s_before_after.png" % (TAG, key.lower())))
(C.OUT / ("textures_%s.json" % TAG)).write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1))
