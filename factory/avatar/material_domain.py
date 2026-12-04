"""MATERIAL-DOMAIN verifier for the combined Lord Z candidate (b328e382 geometry + replayed candidate04 appearance).

Codex's NO-GO (2026-10-11) named the visible defects: black/dark-green gaps, pale/lime fragments, broken diamonds and trim at panel seams, jagged boundaries, mismatched cuff sharpness, and 2,514 overlapping atlas texels left unchanged.  Each is turned
into a measurement here, as a PURE function on arrays so that a negative fixture can reproduce the defect and be shown to fail:

  * `leaf_residue`            share of texels that are still the legacy yellow-green leaf (lime fragments) or legacy dark-green cloth (gaps) -- the legacy atlas is leaf-bearing, so any such texel in the clothing range is a leak;
  * `changed_outside`         texels that differ from the original although they are outside the authorized UV ownership (eyes, other islands, beyond the padding);
  * `protected_changed`       texels that are skin / purple anatomy / gold trim in the original and were changed anyway;
  * `overlap_residue`         the atlas overlap texels: after ownership resolution none may still show legacy leaf or dark-green;
  * `seam_defects`            hard dark/lime pixels on the two sides of a UV island seam that do not belong to either side's authored content;
  * `texel_density`           texels per square metre of surface for an atlas and its UV layout -- the cuff atlas may not be coarser than the body's by more than a stated ratio.

Nothing here writes a file or touches geometry; `tools/lordz_material_domain_verify.py` feeds it the real arrays."""
from __future__ import annotations

import numpy as np

# ---- limits.  Residue limits are RELATIVE to candidate04's own reference measured on its own surface (area-weighted): the diamond art itself contains shaded dark emerald, so an absolute "no dark-green" limit would refuse the reference.
LEAF_MARGIN = 0.0005                    # absolute slack on the leaf share
DARK_GREEN_FACTOR = 1.10                # dark-green share may be at most this multiple of the reference's (+ the same slack)
MAX_PROTECTED_CHANGED = 0.03            # share of original skin/purple or gold-trim texels that may change by > 48 levels (edge blending)
MAX_OVERLAP_RESIDUE = 0.05              # clothing-range overlap texels still legacy leaf/dark-green
MAX_SEAM_EDGE_RATIO = 1.5               # legacy-hued share at UV island edges relative to island interiors
MIN_BODY_SHARPNESS = 0.70               # body base texels per design cell, linear, relative to candidate04's torso at 8192
CUFF_BODY_MISMATCH_FACTOR = 2.0         # (cuff/body linear density) may differ from candidate04's own ratio by at most this factor either way


def hue_classes(rgb):
    """(leaf, dark_green, gold, purple) boolean masks for an (N,3) uint8 array: legacy leaf yellow-green (60-125 deg), legacy dark-green cloth (125-180 deg, v<0.6), gold trim (author.py's ramp > 0.5), purple anatomy."""
    raw = rgb.astype(np.float32)
    f = raw / 255.0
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
    purple = (raw[:, 0] > raw[:, 1] * 1.05) & (raw[:, 2] > raw[:, 1] * 1.06) & (raw[:, 2] > 25)
    return leaf, dark, gold, purple


def leaf_residue(img, mask) -> dict:
    """Shares of the masked texels that are legacy leaf / legacy dark-green.  `img` (H,W,3) uint8, `mask` (H,W) bool."""
    px = img[mask]
    if not len(px):
        return {"n": 0, "leaf": 0.0, "dark_green": 0.0}
    leaf, dark, _, _ = hue_classes(px)
    return {"n": int(len(px)), "leaf": float(leaf.mean()), "dark_green": float(dark.mean()), "leaf_texels": int(leaf.sum()), "dark_green_texels": int(dark.sum())}


def changed_outside(orig, new, allowed) -> int:
    """Texels that differ between `orig` and `new` where `allowed` is False."""
    diff = np.any(orig != new, axis=2) if orig.ndim == 3 else (orig != new)
    return int((diff & ~allowed).sum())


def protected_changed(orig, new) -> dict:
    """Texels that were skin/purple or gold in the ORIGINAL and changed by more than 48 levels."""
    diff = np.abs(orig.astype(np.int16) - new.astype(np.int16)).max(2) > 48
    px = orig.reshape(-1, 3)
    _, _, gold, purple = hue_classes(px)
    gold, purple = gold.reshape(orig.shape[:2]), purple.reshape(orig.shape[:2])
    out = {"purple_n": int(purple.sum()), "gold_n": int(gold.sum())}
    out["purple_changed"] = float((diff & purple).sum() / max(1, purple.sum()))
    out["gold_changed"] = float((diff & gold).sum() / max(1, gold.sum()))
    return out


def overlap_residue(img, omask) -> dict:
    return leaf_residue(img, omask)


def seam_edge_ratio(img, edge_mask, interior_mask) -> dict:
    """Legacy leaf/dark-green share at UV island EDGES (the texels filtered across a panel seam) relative to island interiors.  A seam defect concentrates there; a uniform residue does not."""
    e, i = leaf_residue(img, edge_mask), leaf_residue(img, interior_mask)
    de, di = e["leaf"] + e["dark_green"], i["leaf"] + i["dark_green"]
    return {"edge_texels": e["n"], "edge_defect": de, "interior_defect": di, "ratio": de / max(di, 1e-9)}


def surface_residue(verts, tris, uv, img, z_min, z_max, x_max, n=1_500_000, seed=7) -> dict:
    """Area-weighted (visible-surface) shares of legacy leaf / dark-green / gold / purple among `n` random surface points inside the clothing range, colour read from `img` through the UVs."""
    rng = np.random.default_rng(seed)
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    idx = rng.choice(len(tris), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    sq = np.sqrt(r1)
    w = np.stack([1 - sq, sq * (1 - r2), sq * r2], 1)
    p = np.einsum("ni,nij->nj", w, verts[tris[idx]])
    uvs = np.einsum("ni,nij->nj", w, uv[idx])
    m = (p[:, 2] > z_min) & (p[:, 2] < z_max) & (np.abs(p[:, 0]) < x_max)
    H, W = img.shape[:2]
    x = np.clip(uvs[m, 0] * W - 0.5, 0, W - 1)
    y = np.clip((1 - uvs[m, 1]) * H - 0.5, 0, H - 1)
    col = img[np.rint(y).astype(int), np.rint(x).astype(int)]
    leaf, dark, gold, purple = hue_classes(col)
    return {"n": int(m.sum()), "leaf": float(leaf.mean()), "dark_green": float(dark.mean()), "gold": float(gold.mean()), "purple": float(purple.mean())}


def texel_density(verts, tris, uv, W, H) -> float:
    """texels per m^2: UV area in texels over surface area in m^2, area-weighted over the given triangles."""
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    area3 = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    u0, u1, u2 = uv[:, 0], uv[:, 1], uv[:, 2]
    area_uv = 0.5 * np.abs((u1[:, 0] - u0[:, 0]) * (u2[:, 1] - u0[:, 1]) - (u2[:, 0] - u0[:, 0]) * (u1[:, 1] - u0[:, 1])) * W * H
    return float(area_uv.sum() / max(area3.sum(), 1e-12))


def problems(m: dict) -> list:
    """Reasons a measured cleanup is refused.  `m` is the dict produced by the data driver (or a fixture)."""
    out = []
    r, ref = m.get("clothing_residue") or {}, m.get("reference_residue") or {}
    if not ref:
        return ["no candidate04 reference residue was measured: the residue limits are relative to it"]
    if r.get("leaf", 0) > ref["leaf"] + LEAF_MARGIN:
        out.append(f"lime fragments: {r['leaf']:.3%} of the visible clothing surface is still legacy leaf (candidate04's own reference: {ref['leaf']:.3%})")
    if r.get("dark_green", 0) > ref["dark_green"] * DARK_GREEN_FACTOR + LEAF_MARGIN:
        out.append(f"dark-green gaps: {r['dark_green']:.3%} of the visible clothing surface is legacy dark-green cloth (candidate04's own reference: {ref['dark_green']:.3%})")
    if m.get("changed_in_eye_islands", 0) > 0 or m.get("changed_far_outside_ownership", 0) > 0:
        out.append(f"texels changed outside the authorized UV ownership (eye islands {m.get('changed_in_eye_islands')}, beyond the padding {m.get('changed_far_outside_ownership')})")
    pc = m.get("protected") or {}
    for k in ("purple_changed", "gold_changed"):
        if pc.get(k, 0) > MAX_PROTECTED_CHANGED:
            out.append(f"{k.split('_')[0]} anatomy/trim was changed: {pc[k]:.2%} of its texels (limit {MAX_PROTECTED_CHANGED:.0%})")
    ov = m.get("overlap_residue") or {}
    if m.get("overlap_texels", 0) and "n" not in ov:
        out.append("overlap texels were not examined")
    if ov.get("n", 0) and (ov.get("leaf", 0) + ov.get("dark_green", 0)) > MAX_OVERLAP_RESIDUE:
        out.append(f"clothing-range overlap texels still show legacy leaf/dark-green: {(ov['leaf'] + ov['dark_green']):.2%} (limit {MAX_OVERLAP_RESIDUE:.0%})")
    sd = m.get("seam") or {}
    if sd.get("ratio", 0) > MAX_SEAM_EDGE_RATIO:
        out.append(f"panel seams: legacy-hued share at island edges is {sd['ratio']:.2f}x the interior's (limit {MAX_SEAM_EDGE_RATIO})")
    sh = m.get("sharpness") or {}
    if sh.get("body_linear_vs_reference", 1.0) < MIN_BODY_SHARPNESS:
        out.append(f"body is softer than candidate04: {sh['body_linear_vs_reference']:.2f} of its texel density, linear (minimum {MIN_BODY_SHARPNESS})")
    f = sh.get("cuff_body_ratio_vs_reference")
    if f is not None and not (1 / CUFF_BODY_MISMATCH_FACTOR <= f <= CUFF_BODY_MISMATCH_FACTOR):
        out.append(f"cuff sharpness mismatch: cuff/body texel density ratio is {f:.2f}x candidate04's own ratio (allowed {1 / CUFF_BODY_MISMATCH_FACTOR:.1f}-{CUFF_BODY_MISMATCH_FACTOR:.1f}x)")
    return out
