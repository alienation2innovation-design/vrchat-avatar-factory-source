"""Arm candidate lineage A, OFFLINE: VERSION-SPECIFIC candidate-owned texture copies for the authored forearms.  The shared originals are only read.
Replaces a08 (which wrote one fixed file name that two versions then shared).  Every output goes through factory.avatar.candidate_dependencies.write_once into
session/candidate/deps/<version>/ under a name that carries the version; an existing file with other bytes is REFUSED, never replaced.
Inside the authored span of each forearm (the same weight the shape uses, from author_<tag>.npz), on COPIES:
  normal map: the generated strands are removed (blend to the flat normal by `normal_amount`), then the map's own FINE grain (detail finer than `fine_px`) is put back
              at `normal_fine`, so the skin keeps its texture and loses the cords;
  albedo:     blend toward its own broad colour (blur inside the forearm's island only) by `albedo_amount`, then its fine grain is put back at `albedo_fine`.
Nothing outside the masks changes by a single value.  Usage: python -B a10_textures.py <author npz> <version> <uv npz> [params.json]"""
import hashlib
import io
import json
import sys

import numpy as np
from PIL import Image

import arm_common as C
from factory.avatar import candidate_dependencies as CDEP

Image.MAX_IMAGE_PIXELS = None
smooth = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
AUTHOR, VERSION, UVFILE = sys.argv[1], sys.argv[2], sys.argv[3]
PRM = {"normal_amount": 1.0, "normal_fine": 0.6, "albedo_amount": 0.92, "albedo_fine": 0.7, "albedo_blur_px": 40, "fine_px": 3, "feather_px": 6, "texture_in_mm": None}
if len(sys.argv) > 4:
    PRM.update(json.loads(open(sys.argv[4]).read()))
CD = C.OUT.parent / "session" / "candidate"
U = np.load(UVFILE, allow_pickle=True)
A = np.load(C.OUT / AUTHOR, allow_pickle=True)
mat = json.loads((CD / "body_material.json").read_text())
src = {n["name"]: n["filepath"] for n in mat["nodes"] if n["type"] == "TEX_IMAGE"}
co = U["co"].astype(float)
m_v = np.zeros(len(co))
for side, sg in (("Left", 1.0), ("Right", -1.0)):
    c, fd, cfit, ST, w = A["%s_centre" % side], A["%s_fd" % side], A["%s_cfit" % side], A["%s_ST" % side], A["%s_w" % side]
    s = (co - c) @ fd
    cl = np.stack([np.polyval(cfit[k], s) for k in range(3)], -1)
    q = co - cl; r = np.linalg.norm(q - np.outer(q @ fd, fd), axis=1)
    ok = (s > ST[0]) & (s < float(A["%s_s_end" % side])) & (r < 0.12) & (sg * co[:, 0] > 0.15)
    wv = np.interp(s, ST, w)
    if PRM.get("texture_in_mm"):                                      # the texture treatment may start nearer the elbow than the shape does: it changes no form, and
        t0, t1 = PRM["texture_in_mm"]                                 # the strand lines that remained with the material sat in the shape's own fade-in (a11 diagnosis)
        s_mid = float(ST[len(ST) // 2])
        wv = np.where(s < s_mid, smooth((s * 1000 - t0) / (t1 - t0)), wv)
    m_v = np.maximum(m_v, np.where(ok, wv, 0.0))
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
out_dir = CDEP.version_dir(CD / "deps", VERSION)
rep = {"schema": "lead-arm-candidate-textures/2", "author": AUTHOR, "version": VERSION, "uv": str(UVFILE), "uv_sha256": CDEP.sha256_file(UVFILE), "parameters": PRM,
       "mask": {"pixels_covered": int((mask > 0).sum()), "bbox_px": [int(bx0), int(by0), int(bx1), int(by1)], "triangles": int(len(sel))}, "images": {}}
fine = lambda x: x - gauss(x, max(2, int(PRM["fine_px"]) * 2))
for key in ("Normal", "Albedo"):
    im = Image.open(src[key])
    assert im.size == (N, N), im.size
    mode = im.mode
    a = np.asarray(im).copy()
    crop = a[by0:by1, bx0:bx1].astype(np.float32)
    if crop.ndim == 2:
        crop = crop[:, :, None]
    k = crop.shape[2]
    new = crop.copy()
    if key == "Normal":
        w = Mf * PRM["normal_amount"]
        flat = (127.5, 127.5, 255.0)
        for c in range(min(3, k)):
            new[:, :, c] = crop[:, :, c] * (1 - w) + (flat[c] + PRM["normal_fine"] * fine(crop[:, :, c])) * w
    else:
        w = Mf * PRM["albedo_amount"]
        den = np.maximum(gauss(cover, PRM["albedo_blur_px"]), 1e-4)
        for c in range(min(3, k)):
            broad = gauss(crop[:, :, c] * cover, PRM["albedo_blur_px"]) / den
            new[:, :, c] = crop[:, :, c] * (1 - w) + (broad + PRM["albedo_fine"] * fine(crop[:, :, c])) * w
    res = a.copy()
    res[by0:by1, bx0:bx1] = np.clip(np.rint(new), 0, 255).astype(a.dtype).reshape(a[by0:by1, bx0:bx1].shape)
    changed = np.any(res != a, axis=2) if res.ndim == 3 else (res != a)
    buf = io.BytesIO(); Image.fromarray(res, mode).save(buf, format="PNG", optimize=False, compress_level=6)
    w1 = CDEP.write_once(CDEP.versioned_path(CD / "deps", VERSION, "arm_a_%s_%s.png" % (key.lower(), VERSION)), buf.getvalue())
    rep["images"][key] = {"source": src[key], "source_sha256": CDEP.sha256_file(src[key]), "copy": w1["path"], "copy_sha256": w1["sha256"], "bytes": w1["bytes"], "written_now": w1["written"], "mode": mode,
                          "pixels_changed": int(changed.sum()), "pixels_changed_outside_the_mask": int((changed & ~(mask > 0)).sum()), "max_channel_change": int(np.abs(res.astype(int) - a.astype(int)).max())}
    Image.fromarray(np.concatenate([a[by0:by1, bx0:bx1, :3], res[by0:by1, bx0:bx1, :3]], 1)).resize(((bx1 - bx0) // 2, (by1 - by0) // 4)).save(out_dir / ("preview_%s_before_after.jpg" % key.lower()), quality=80)
CDEP.write_once(out_dir / "textures.json", json.dumps(rep, indent=1).encode())
print(json.dumps(rep, indent=1))
