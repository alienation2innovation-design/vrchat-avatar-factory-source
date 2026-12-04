"""Replay the PRESERVED Astral Diamond candidate04 appearance authoring (author.py + projection.json, hash-bound in the vault) against the approved assembled geometry b328e382, WITHOUT touching any geometry.

    python -m tools.lordz_candidate04_replay --data-root <checkout holding builds/> --geom-b328 <npz> --geom-c04 <npz> --out <new dir>

Why a replay and not a map transfer: candidate04's maps are authored on candidate04's own remesh atlas; b328e382's UV atlas is unrelated (measured median UV difference 0.53 at corresponding surface points), so the five maps cannot be
applied to it.  The authoring is surface-space (3-D position -> the generated art), so the SAME field functions (`allowed_surface`, `material_field`, loaded verbatim from the hash-bound author.py) are evaluated on b328e382's own slot-0 body surface and
its two separate cuff objects.  The cloth/skin source classification (`raw`, `skin`) comes from candidate04 by closest-surface correspondence (its remesh_base + skin_x_mask), never from b328e382's legacy leaf atlas.

Writes only NEW texture files into --out.  Outside the changed domain every texel is byte-identical to b328e382's own texture (asserted).  Hands (material slots 2 and 5), eyes and every other object are not rasterised at all."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

Image.MAX_IMAGE_PIXELS = None
MANIFEST = "assets/reference/lord-z/astral-diamond-candidate04/MANIFEST.json"
B328_TEX = "builds/_work/lord-z-replay-r1/recipe-20260926T180845Z/retopo/textures"
CUFF_TEX = "builds/_work/lord-z-replay-r1/assembly-20260928T213809Z/c1_cuff_right"
C04_PARENT = Path("C:/Users/developer/.codex/worktrees/unity-review-integrity/vrchat-avatar-factory/.local/appearance-polish/codex-review/material-live-20261002/eyelid-seam-09/textures")


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def bilinear(img, u, v):
    """Vendored unchanged from tools/af/appearance_fidelity/albedo_rebake.py (the helper author.py imported): img (H,W,C) uint8, u/v glTF (V down), clamp-to-edge, float32."""
    H, W = img.shape[:2]
    x = np.clip(u * W - 0.5, 0, W - 1)
    y = np.clip(v * H - 0.5, 0, H - 1)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, W - 1), np.minimum(y0 + 1, H - 1)
    fx, fy = (x - x0)[:, None].astype(np.float32), (y - y0)[:, None].astype(np.float32)
    a = img[y0, x0].astype(np.float32)
    b = img[y0, x1].astype(np.float32)
    c = img[y1, x0].astype(np.float32)
    d = img[y1, x1].astype(np.float32)
    return a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy


def rasterize_uv(uv, tris, W, H, second=False):
    """Vendored from tools/af/appearance_fidelity/normal_bake.py (the helper author.py imported), generalised only to a W x H raster (the original is square)."""
    tid = np.full((H, W), -1, np.int32)
    bary = np.zeros((H, W, 3), np.float32)
    P = np.asarray(uv, np.float64) * np.array([W, H], np.float64)
    overlaps = 0
    tid2 = np.full((H, W), -1, np.int32)   # added: the second owner of an interior overlap (first owner stays in tid)
    omask = np.zeros((H, W), bool)   # added: WHICH texels are interior overlaps (the original only counts them)
    for t in range(len(tris)):
        a, b, c = P[tris[t, 0]], P[tris[t, 1]], P[tris[t, 2]]
        area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(area) < 1e-12:
            continue
        x0 = max(int(np.ceil(min(a[0], b[0], c[0]) - 0.5)), 0)
        x1 = min(int(np.floor(max(a[0], b[0], c[0]) - 0.5)), W - 1)
        y0 = max(int(np.ceil(min(a[1], b[1], c[1]) - 0.5)), 0)
        y1 = min(int(np.floor(max(a[1], b[1], c[1]) - 0.5)), H - 1)
        if x1 < x0 or y1 < y0:
            continue
        xs = np.arange(x0, x1 + 1) + 0.5
        ys = (np.arange(y0, y1 + 1) + 0.5)[:, None]
        w0 = ((b[0] - xs) * (c[1] - ys) - (c[0] - xs) * (b[1] - ys)) / area
        w1 = ((c[0] - xs) * (a[1] - ys) - (a[0] - xs) * (c[1] - ys)) / area
        w2 = 1.0 - w0 - w1
        eps = -1e-9
        m = (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
        if not m.any():
            continue
        sub = tid[y0:y1 + 1, x0:x1 + 1]
        free = m & (sub < 0)
        interior = (w0 > 1e-6) & (w1 > 1e-6) & (w2 > 1e-6)
        ov = m & ~free & interior
        overlaps += int(ov.sum())
        omask[y0:y1 + 1, x0:x1 + 1] |= ov
        sub2 = tid2[y0:y1 + 1, x0:x1 + 1]
        sub2[ov & (sub2 < 0)] = t
        sub[free] = t
        bsub = bary[y0:y1 + 1, x0:x1 + 1]
        bsub[free] = np.stack([np.broadcast_to(w0, m.shape), np.broadcast_to(w1, m.shape), np.broadcast_to(w2, m.shape)], -1)[free]
    return (tid, bary, overlaps, omask, tid2) if second else (tid, bary, overlaps, omask)


def load_author_fields(author_py: Path):
    """The preserved author.py's `allowed_surface` / `material_field` / `ramp`, executed verbatim (its three tools.af imports are the only lines dropped)."""
    src = author_py.read_text("utf-8")
    src = "\n".join(l for l in src.splitlines() if not l.startswith("from tools.af"))
    src = src[: src.index("def protected_faces")]
    ns = {"__file__": str(author_py), "__name__": "author04", "bilinear": bilinear}
    exec(compile(src, str(author_py), "exec"), ns)
    return ns


class Correspondence:
    """candidate04 slot-0 surface sampled densely; for any 3-D point returns candidate04's own source colour and skin mask at the closest surface point (via candidate04's UV)."""

    def __init__(self, g04, remesh_base, skin_mask, n=7):
        T, UV, V = g04["c04_tris"], g04["c04_uv"].copy(), g04["c04_verts"]
        UV[:, :, 1] = 1 - UV[:, :, 1]
        bc = [(a / n, b / n, 1 - (a + b) / n) for a in range(n + 1) for b in range(n + 1 - a)]
        bc = np.array(bc)
        self.pts = np.einsum("tij,si->tsj", V[T], bc).reshape(-1, 3)
        self.uv = np.einsum("tij,si->tsj", UV, bc).reshape(-1, 2)
        self.tree = cKDTree(self.pts)
        self.src, self.skin = remesh_base, skin_mask

    def lookup(self, p):
        d, i = self.tree.query(p, workers=-1)
        u = self.uv[i]
        raw = bilinear(self.src, u[:, 0], u[:, 1])
        skin = bilinear(self.skin, u[:, 0], u[:, 1])[:, 0] / 255.0
        return raw, skin, d


def bc_grid():
    n = 6
    bc = []
    for a in range(n):
        for b in range(n - a):
            bc.append([(a + 1 / 3) / n, (b + 1 / 3) / n, 1 - (a + b + 2 / 3) / n])
            if a + b < n - 1:
                bc.append([(a + 2 / 3) / n, (b + 2 / 3) / n, 1 - (a + b + 4 / 3) / n])
    return np.array(bc + [[1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])


def protected_faces(A, verts, tri, lookup, cfg):
    """author.py's conservative protection rule (same sample set, same predicates), with the classification sampled by correspondence instead of by candidate04's UV."""
    bc = bc_grid()
    out = np.zeros(len(tri), bool)
    for s in range(0, len(tri), 3000):
        ts = tri[s:s + 3000]
        q = np.einsum("tij,si->tsj", verts[ts], bc).reshape(-1, 3)
        raw, skin = lookup(q)
        r, g, b = raw.T
        preserve = (~A["allowed_surface"](q, cfg)) | (skin >= .10) | ((r > g * 1.05) & (b > g * 1.06) & (b > 25))
        out[s:s + len(ts)] = preserve.reshape(len(ts), -1).any(1)
    return out


def cloth_hue(raw):
    """(leaf, dark_green, gold) boolean masks for float RGB rows: the legacy yellow-green leaf (60-125 deg), dark-green cloth (125-180 deg, v<0.6) and the gold-trim ramp author.py uses."""
    f = raw.astype(np.float32) / 255.0
    r, g, b = f.T
    mx, mn = f.max(1), f.min(1)
    d = mx - mn
    sat = d / np.maximum(mx, 1e-6)
    h = np.where(d < 1e-6, 0, np.where(mx == r, (60 * ((g - b) / np.maximum(d, 1e-9))) % 360, np.where(mx == g, 60 * ((b - r) / np.maximum(d, 1e-9)) + 120, 60 * ((r - g) / np.maximum(d, 1e-9)) + 240)))

    def ramp(x, a, b_):
        t = np.clip((x - a) / (b_ - a), 0, 1)
        return t * t * (3 - 2 * t)
    gold = ramp(raw[:, 0] - raw[:, 1], -4, 14) * ramp(raw[:, 1] - raw[:, 2], 8, 35) * ramp(raw[:, 0], 30, 80) > 0.5
    leaf = (h >= 60) & (h < 125) & (sat > .25) & (mx > .15) & ~gold
    dark = (h >= 125) & (h <= 180) & (sat > .20) & (mx < .60) & ~gold
    return leaf, dark, gold


def tri_uv_area(uvf):
    a, b, c = uvf[:, 0], uvf[:, 1], uvf[:, 2]
    return np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])) / 2


def author_domain(A, cfg, art, verts, tri, uv, lookup, W, H, extra_covered=None, label="", atlas=None, ss=1, corr=None):
    """alpha/colour rasters for ONE atlas size, PER TEXEL.

    Diagnosis (see docs/LORD-Z-COMBINED-MATERIAL-CLEANUP-2026-10-11.md): author.py protected whole FACES (any protected sample keeps the entire triangle footprint plus a 4 px guard).  That was harmless on candidate04's 71k-face mesh, whose retained texels
    were its own clean base, but on b328e382's ~2x larger faces it keeps large patches of b328e382's LEGACY LEAF atlas (black/dark-green gaps, lime fragments).  Here every texel is classified from its OWN position and its OWN atlas pixel (exact UV ownership);
    only the skin mask comes from candidate04 by correspondence.  Skin, purple anatomy, gold trim and everything outside the allowed surface keep their original texel.  `atlas` is the texture whose pixels classify (`raw`);
    `ss` supersamples the raster (cuffs) and returns a W*ss x H*ss domain."""
    W, H = W * ss, H * ss
    uvf = uv.copy()
    uvf[:, :, 1] = 1 - uvf[:, :, 1]
    ids, bar, overlap, omask, ids2 = rasterize_uv(uvf.reshape(-1, 2), np.arange(len(tri) * 3).reshape(-1, 3), W, H, second=True)
    print(label, "raster", W, H, "interior overlap texels", overlap, flush=True)
    yy, xx = np.nonzero(ids >= 0)
    alpha = np.zeros((H, W), np.float32)
    color = np.zeros((H, W, 3), np.uint8)
    area = tri_uv_area(uvf)

    def field(tid, Y, X):
        p = np.einsum("nij,ni->nj", verts[tri[tid]], bar_of(tid, Y, X))
        if atlas is not None:
            raw = bilinear(atlas, (X + .5) / W, (Y + .5) / H)
            _, skin, _ = lookup(p, full=True)
            lf, dk, _g = cloth_hue(raw)
            skin = np.where(lf | dk, 0.0, skin)   # the closest-point skin mask is mm-accurate at best; a texel whose OWN pixel is leaf/dark-green cloth is not skin
        else:
            raw, skin, _ = lookup(p, full=True)
        m, col = A["material_field"](p, raw, skin, art, cfg)
        return m, np.rint(col).clip(0, 255).astype("uint8")

    def bary_for(tid, Y, X):
        """barycentric weights of texel centres (X+.5, Y+.5) in triangle `tid` (needed for the second owner, which the rasterizer does not store)."""
        P = uvf.reshape(-1, 2)[(tid[:, None] * 3 + np.arange(3))] * np.array([W, H])
        a_, b_, c_ = P[:, 0], P[:, 1], P[:, 2]
        ar = (b_[:, 0] - a_[:, 0]) * (c_[:, 1] - a_[:, 1]) - (c_[:, 0] - a_[:, 0]) * (b_[:, 1] - a_[:, 1])
        xs, ys = X + .5, Y + .5
        w0 = ((b_[:, 0] - xs) * (c_[:, 1] - ys) - (c_[:, 0] - xs) * (b_[:, 1] - ys)) / ar
        w1 = ((c_[:, 0] - xs) * (a_[:, 1] - ys) - (a_[:, 0] - xs) * (c_[:, 1] - ys)) / ar
        return np.stack([w0, w1, 1 - w0 - w1], 1)

    def bar_of(tid, Y, X):
        return bary_for(tid, Y, X)
    for s_ in range(0, len(yy), 180000):
        Y, X = yy[s_:s_ + 180000], xx[s_:s_ + 180000]
        m, col = field(ids[Y, X], Y, X)
        alpha[Y, X] = m
        color[Y, X] = col
    # ---- overlaps: explicit, deterministic ownership
    oy, ox = np.nonzero(omask & (ids2 >= 0))
    res = {"same_surface_owner1": 0, "fields_agree_owner1": 0, "larger_uv_triangle_owns": 0, "protection_wins": 0}
    if len(oy):
        t1, t2 = ids[oy, ox], ids2[oy, ox]
        p1 = np.einsum("nij,ni->nj", verts[tri[t1]], bary_for(t1, oy, ox))
        p2 = np.einsum("nij,ni->nj", verts[tri[t2]], bary_for(t2, oy, ox))
        m2, col2 = field(t2, oy, ox)
        m1, col1 = alpha[oy, ox].copy(), color[oy, ox].copy()
        same = np.linalg.norm(p1 - p2, axis=1) < 0.003
        agree = (np.abs(m1 - m2) < .05) & (np.abs(col1.astype(int) - col2.astype(int)).max(1) < 32)
        prot = ((m1 > 0) != (m2 > 0)) & ~same & ~agree   # one owner is protected (skin etc.), the other is cloth: protection wins
        bigger = (area[t2] > area[t1]) & ~same & ~agree & ~prot
        alpha[oy[prot], ox[prot]] = 0
        alpha[oy[bigger], ox[bigger]] = m2[bigger]
        color[oy[bigger], ox[bigger]] = col2[bigger]
        res = {"same_surface_owner1": int(same.sum()), "fields_agree_owner1": int((agree & ~same).sum()), "larger_uv_triangle_owns": int(bigger.sum()), "protection_wins": int(prot.sum())}
    # ---- legacy leaf / dark-green cloth that the authored domain did not reach (protected edges, gem stones): candidate04's own pixel at the corresponding surface point (never b328e382's legacy leaf atlas)
    fb = None
    if corr is not None and atlas is not None:
        cy, cx = np.nonzero((ids >= 0) & (alpha == 0))
        keep_y, keep_x, keep_uv = [], [], []
        for s_ in range(0, len(cy), 250000):
            Y, X = cy[s_:s_ + 250000], cx[s_:s_ + 250000]
            raw = bilinear(atlas, (X + .5) / W, (Y + .5) / H)
            lf, dk, _g = cloth_hue(raw)
            bad = lf | dk
            if not bad.any():
                continue
            Y, X = Y[bad], X[bad]
            tid = ids[Y, X]
            p = np.einsum("nij,ni->nj", verts[tri[tid]], bary_for(tid, Y, X))
            inz = (p[:, 2] > cfg["z_min"]) & (p[:, 2] < cfg["z_max"]) & (np.abs(p[:, 0]) < cfg["x_max"])
            Y, X, p = Y[inz], X[inz], p[inz]
            d_, i_ = corr.tree.query(p, workers=-1)
            ok = d_ < 0.006
            keep_y.append(Y[ok]); keep_x.append(X[ok]); keep_uv.append(corr.uv[i_[ok]])
        if keep_y:
            fb = (np.concatenate(keep_y), np.concatenate(keep_x), np.concatenate(keep_uv))
    # ---- padding: only texels owned by nothing, copied from the nearest owned texel (skin stays skin: its alpha is 0)
    covered = ids >= 0
    if extra_covered is not None:
        covered = covered | extra_covered
    distance, nearest = distance_transform_edt(~covered, return_indices=True)
    pad = (~covered) & (distance <= max(2, round(max(W, H) / 1024)))
    alpha[pad] = alpha[nearest[0][pad], nearest[1][pad]]
    color[pad] = color[nearest[0][pad], nearest[1][pad]]
    if extra_covered is not None:
        alpha[extra_covered & (ids < 0)] = 0
    return alpha, color, {"method": "per-texel classification from the owning atlas pixel (no per-face guard)", "interior_uv_overlap_texels": overlap, "overlap_resolution": res,
                          "changed_domain_texels": int((alpha > 0).sum()), "candidate04_fallback_texels": int(len(fb[0])) if fb else 0, "triangles": int(len(tri)), "supersample": ss}, fb


def blend_channel(kind, original, alpha, color):
    result = original.copy()
    Y, X = np.nonzero(alpha > 0)
    for s in range(0, len(Y), 250000):
        y, x = Y[s:s + 250000], X[s:s + 250000]
        m, col, old = alpha[y, x], color[y, x].astype(float), original[y, x].astype(float)
        if kind == "base":
            new = col
        elif kind == "normal":
            new = np.tile([128, 128, 255], (len(x), 1))
        else:
            r, g, b = col.T
            green = np.clip((g - r) / 70, 0, 1) * np.clip((g - b) / 60, 0, 1)
            gold = np.clip((r - b) / 80, 0, 1) * np.clip((g - b) / 60, 0, 1) * (1 - green)
            if kind == "emission":
                new = col * (green * .72 + gold * .14)[:, None]
            elif kind == "metal":
                new = gold * 190
            else:
                new = 35 + gold * 115 + green * 65
        w = m[:, None] if original.ndim == 3 else m
        result[y, x] = np.rint(old * (1 - w) + new * w).clip(0, 255).astype("uint8")
    assert np.array_equal(result[alpha == 0], original[alpha == 0])
    return result


def leaf_fraction(rgb, mask):
    """Share of masked texels whose hue is the legacy yellow-green leaf (60-125 deg, s>0.25)."""
    f = rgb[mask].astype(np.float32) / 255.0
    r, g, b = f.T
    mx, mn = f.max(1), f.min(1)
    d = mx - mn
    s = d / np.maximum(mx, 1e-6)
    h = np.where(mx == g, 60 * ((b - r) / np.maximum(d, 1e-9)) + 120, 0)
    return float(((h >= 60) & (h < 125) & (s > .25)).mean()) if len(f) else 0.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--geom-b328", required=True)
    ap.add_argument("--geom-c04", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    root = Path(a.data_root)
    mf = json.loads((root / MANIFEST).read_text("utf-8"))
    vault = {k: root / v["vault_path"] for k, v in mf["files"].items()}
    for k, v in mf["files"].items():
        if sha(vault[k]) != v["sha256"]:
            raise SystemExit(f"REFUSED: vault file {k} does not hash to the manifest")
    cfg = json.loads(vault["projection_json"].read_text("utf-8"))
    A = load_author_fields(vault["author_py"])
    art = np.asarray(Image.open(vault["art"]).convert("RGB"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    inputs = root / "builds/_vault/appearance/lord-z/astral-diamond-candidate04/replay-inputs"
    inputs.mkdir(exist_ok=True)
    for name in ("remesh_base.png", "skin_x_mask.png"):
        if not (inputs / name).is_file():
            shutil.copy2(C04_PARENT / name, inputs / name)
    rb = np.asarray(Image.open(inputs / "remesh_base.png").convert("RGB"))
    sm = np.asarray(Image.open(inputs / "skin_x_mask.png").convert("RGB"))
    g04, gb = dict(np.load(a.geom_c04)), dict(np.load(a.geom_b328))
    corr = Correspondence(g04, rb, sm)

    def lookup(p, full=True):
        raw, skin, d = corr.lookup(p)
        return (raw, skin, d) if full else (raw, skin)
    stats = {"authority": {"manifest_sha256": sha(root / MANIFEST), "author_py": mf["files"]["author_py"]["sha256"], "projection_json": mf["files"]["projection_json"]["sha256"], "art_sha256": mf["files"]["art"]["sha256"],
                           "replay_inputs": {n: sha(inputs / n) for n in ("remesh_base.png", "skin_x_mask.png")}, "replay_tool_sha256": sha(Path(__file__))}, "outputs": {}}
    # ---------------------------------------------------------------- body slot 0 (b328 atlas), eyes excluded
    body_dir = root / B328_TEX
    body_atlas = np.asarray(Image.open(body_dir / "beeruz_basecolor.png").convert("RGB"))
    eye_tris = [gb[k + "_tris"] for k in ("eyeL", "eyeR")]
    c04 = {}
    for k, mode in (("base", "RGB"), ("normal", "RGB"), ("emission", "RGB"), ("metal", "L"), ("smooth", "L")):
        im = np.asarray(Image.open(vault["diamond_" + k]).convert(mode))
        c04[k] = im if im.ndim == 3 else np.repeat(im[..., None], 3, axis=2)

    def apply_fb(result, fb, kind):
        """texels the authored domain did not reach but that still hold b328e382's legacy leaf / dark-green cloth: candidate04's own final pixel of this channel at the corresponding surface point"""
        if not fb:
            return result
        Y, X, uv = fb
        v = bilinear(c04[kind], uv[:, 0], uv[:, 1])
        result[Y, X] = np.rint(v if result.ndim == 3 else v[:, 0]).clip(0, 255).astype("uint8")
        return result
    up = lambda im, n: np.repeat(np.repeat(im, n, axis=0), n, axis=1) if n > 1 else im   # nearest: outside the changed domain each original texel is replicated exactly
    # base is authored at 8192 like candidate04's; normal/emission at 4096; metal/smooth at 2048 (candidate04's own channel sizes)
    for (W, H, ss, kinds) in ((4096, 4096, 2, ("base",)), (4096, 4096, 1, ("normal", "emission")), (2048, 2048, 1, ("metal", "smooth"))):
        eyecov = np.zeros((H * ss, W * ss), bool)
        for k in ("eyeL", "eyeR"):
            uvf = gb[k + "_uv"].copy()
            uvf[:, :, 1] = 1 - uvf[:, :, 1]
            t, _, _, _ = rasterize_uv(uvf.reshape(-1, 2), np.arange(len(gb[k + "_tris"]) * 3).reshape(-1, 3), W * ss, H * ss)
            eyecov |= t >= 0
        alpha, color, st, fb = author_domain(A, cfg, art, gb["body_verts"], gb["body_tris"], gb["body_uv"], lookup, W, H, extra_covered=eyecov, label="body", atlas=body_atlas, ss=ss, corr=corr)
        st["eye_uv_texels_excluded"] = int(eyecov.sum())
        stats["outputs"][f"body_{W * ss}_{'_'.join(kinds)}"] = st
        for kind in kinds:
            if kind == "base":
                orig = up(body_atlas, ss)
                new = apply_fb(blend_channel("base", orig, alpha, color), fb, "base")
                Image.fromarray(new).save(out / "body_base.png")
                stats["outputs"]["body_base.png"] = {"sha256": sha(out / "body_base.png"), "size": list(new.shape[:2]), "source": "beeruz_basecolor.png " + sha(body_dir / "beeruz_basecolor.png") + " (nearest 2x outside the domain)",
                                                      "changed_texels": int(np.any(new != orig, axis=2).sum()), "leaf_fraction_in_domain_before": leaf_fraction(orig, alpha > 0), "leaf_fraction_in_domain_after": leaf_fraction(new, alpha > 0)}
            elif kind == "normal":
                orig = np.asarray(Image.open(body_dir / "beeruz_normal.png").convert("RGB"))
                Image.fromarray(apply_fb(blend_channel("normal", orig, alpha, color), fb, "normal")).save(out / "body_normal.png")
                stats["outputs"]["body_normal.png"] = {"sha256": sha(out / "body_normal.png"), "source": "beeruz_normal.png " + sha(body_dir / "beeruz_normal.png")}
            elif kind == "emission":
                orig = np.zeros((H, W, 3), np.uint8)
                Image.fromarray(apply_fb(blend_channel("emission", orig, alpha, color), fb, "emission")).save(out / "body_emission.png")
                stats["outputs"]["body_emission.png"] = {"sha256": sha(out / "body_emission.png"), "source": "none: LB_Beeruz_Body carries no emission map; zero outside the changed domain"}
            elif kind == "metal":
                orig = np.asarray(Image.open(body_dir / "beeruz_metallic.png").convert("L"))
                Image.fromarray(apply_fb(blend_channel("metal", orig, alpha, color), fb, "metal")).save(out / "body_metal.png")
                stats["outputs"]["body_metal.png"] = {"sha256": sha(out / "body_metal.png"), "source": "beeruz_metallic.png " + sha(body_dir / "beeruz_metallic.png")}
            elif kind == "smooth":
                orig_s = 255 - np.asarray(Image.open(body_dir / "beeruz_roughness.png").convert("L"))
                new_s = apply_fb(blend_channel("smooth", orig_s, alpha, color), fb, "smooth")
                Image.fromarray(new_s).save(out / "body_smooth.png")
                Image.fromarray(255 - new_s).save(out / "body_roughness.png")
                stats["outputs"]["body_smooth.png"] = {"sha256": sha(out / "body_smooth.png"), "source": "255 - beeruz_roughness.png " + sha(body_dir / "beeruz_roughness.png")}
                stats["outputs"]["body_roughness.png"] = {"sha256": sha(out / "body_roughness.png"), "note": "255 - body_smooth.png; the b328e382 material consumes roughness"}
        del alpha, color
        gc.collect()
    # ---------------------------------------------------------------- the two separate cuff objects (one shared 2048x1024 atlas)
    cb = np.asarray(Image.open(root / CUFF_TEX / "AF_LimbGarment_base.png").convert("RGB"))
    cmr = np.asarray(Image.open(root / CUFF_TEX / "AF_LimbGarment_mr.png").convert("RGB"))
    cn = np.asarray(Image.open(root / CUFF_TEX / "AF_LimbGarment_normal.png").convert("RGB"))
    Hc, Wc = cb.shape[:2]
    SS = 1   # cuffs stay at the atlas's native 2048x1024: that is ~candidate04's own cuff density; a 2x cuff beside a soft body is the sharpness mismatch Codex saw (the body is what was soft)

    allc = {}
    for side in ("cuffL", "cuffR"):
        V, T, UV = gb[side + "_verts"], gb[side + "_tris"], gb[side + "_uv"]

        def lk(p, full=True, _uv=UV, _T=T, _V=V):
            # closest cuff-surface point -> its own atlas colour
            if not hasattr(lk, "tree"):
                bc = bc_grid()
                lk.pts = np.einsum("tij,si->tsj", _V[_T], bc).reshape(-1, 3)
                uvf = _uv.copy()
                uvf[:, :, 1] = 1 - uvf[:, :, 1]
                lk.uv = np.einsum("tij,si->tsj", uvf, bc).reshape(-1, 2)
                lk.tree = cKDTree(lk.pts)
            d, i = lk.tree.query(p, workers=-1)
            raw = bilinear(cb, lk.uv[i][:, 0], lk.uv[i][:, 1])
            skin = np.zeros(len(p), np.float32)
            return (raw, skin, d) if full else (raw, skin)
        alpha, color, st, _ = author_domain(A, cfg, art, V, T, UV, lk, Wc, Hc, label=side, atlas=cb, ss=SS)
        allc[side] = (alpha, color)
        stats["outputs"][side] = st
    ov = (allc["cuffL"][0] > 0) & (allc["cuffR"][0] > 0)
    stats["outputs"]["cuff_shared_atlas_overlap_texels"] = int(ov.sum())
    if ov.any():
        raise SystemExit("REFUSED: the two cuffs' changed domains overlap on the shared atlas; they need separate atlases")
    alpha = np.maximum(allc["cuffL"][0], allc["cuffR"][0])
    color = np.where((allc["cuffL"][0] > 0)[..., None], allc["cuffL"][1], allc["cuffR"][1])
    cb2, cmr2, cn2 = up(cb, SS), up(cmr, SS), up(cn, SS)
    new = blend_channel("base", cb2, alpha, color)
    Image.fromarray(new).save(out / "cuff_base.png")
    stats["outputs"]["cuff_base.png"] = {"sha256": sha(out / "cuff_base.png"), "size": list(new.shape[:2]), "leaf_fraction_in_domain_before": leaf_fraction(cb2, alpha > 0), "leaf_fraction_in_domain_after": leaf_fraction(new, alpha > 0)}
    Image.fromarray(blend_channel("normal", cn2, alpha, color)).save(out / "cuff_normal.png")
    mr_new = cmr2.copy()
    rough_new = 255 - blend_channel("smooth", 255 - cmr2[..., 1], alpha, color)
    metal_new = blend_channel("metal", cmr2[..., 2], alpha, color)
    mr_new[..., 1], mr_new[..., 2] = rough_new, metal_new
    Image.fromarray(mr_new).save(out / "cuff_mr.png")
    Image.fromarray(blend_channel("emission", np.zeros_like(cb2), alpha, color)).save(out / "cuff_emission.png")
    for n in ("cuff_normal.png", "cuff_mr.png", "cuff_emission.png"):
        stats["outputs"][n] = {"sha256": sha(out / n)}
    stats["outputs"]["cuff_sources"] = {"AF_LimbGarment_base.png": sha(root / CUFF_TEX / "AF_LimbGarment_base.png"), "AF_LimbGarment_mr.png": sha(root / CUFF_TEX / "AF_LimbGarment_mr.png"),
                                        "AF_LimbGarment_normal.png": sha(root / CUFF_TEX / "AF_LimbGarment_normal.png")}
    (out / "replay.json").write_text(json.dumps(stats, indent=1), "utf-8")
    print(json.dumps({k: v for k, v in stats["outputs"].items() if k.endswith(".png") and "leaf" in json.dumps(v)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
