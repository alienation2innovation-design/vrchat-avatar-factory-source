"""S1: the authored albedo.  The bake of the generation's textured output (`albedo-raw.png`) carries the shading and the painted features (eyes, mouth, nostrils, claws); the SKIN base colour is a swatch, so the owner's pick is
a base-colour swap + re-render (minutes), not a rebuild.

    tint(raw, skin_mask, swatch_rgb)  skin texels = swatch x (texel luminance / median skin luminance), clipped; non-skin (painted features) texels keep their baked colour
    skin_mask(raw, valid)             texels whose chroma is within `tol` of the dominant (median) colour of the valid texels
    coverage(valid_mask, uv_mask)     baked-texel coverage of the UV area, and the invalid fraction

    python -m tools.phase.s1_albedo_tint <s1_dir>   -> albedo-<swatch>.png for every swatch + swatches.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SWATCHES = {   # id: (name, hex).  SW2 is FINAL (Gary, 2026-10-21, chronicle lord-z seq 450).
    "SW1": ("design orchid (sampled from the final-target image chest/face)", "#D9B3E8"),
    "SW2": ("mid violet (FINAL)", "#8B6FAE"),
    "SW3": ("deep violet", "#5F4486"),
    "SW4": ("rose lilac", "#C48FC8"),
    "SW5": ("cool lavender-grey", "#9A94BD"),
}
SW2_SHADE = "#75599A"     # the second value given with SW2 (its shade tone); recorded, not used by the tint


def hex_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float) / 255.0


def luminance(a):
    return a @ np.array([0.2126, 0.7152, 0.0722])


def chroma(a):
    return a - luminance(a)[..., None]


def skin_mask(raw, valid, tol=0.25):
    c = chroma(raw) / np.maximum(luminance(raw), 1e-3)[..., None]       # chromaticity: shading (a luminance change) does not move it
    dom = np.median(c[valid], axis=0)
    d = np.linalg.norm(c - dom, axis=-1)
    return valid & (d < tol)


def tint(raw, skin, swatch_rgb, gain=(0.55, 1.6), denoise_sigma=2.5):
    lum = luminance(raw)
    med = np.median(lum[skin])
    k = np.clip(lum / max(med, 1e-6), *gain)
    k = np.where(lum < 0.4 * med, 1.0, k)                              # a near-black texel in a skin island is the vault's painted shorts (under-garment skin): plain skin, not a deep shadow
    if denoise_sigma:                                                  # the source texture carries a woven dither (2-3 px period) that reads as knit fabric on skin: low-pass the SKIN shading only, normalised so island edges and features do not bleed
        from scipy.ndimage import gaussian_filter
        w = gaussian_filter(skin.astype(np.float32), denoise_sigma)
        ks = gaussian_filter((k * skin).astype(np.float32), denoise_sigma)
        k = np.where(skin & (w > 1e-3), ks / np.maximum(w, 1e-3), k)
    out = raw.copy()
    out[skin] = np.clip(swatch_rgb[None, :] * k[skin][:, None], 0, 1)
    return out


def coverage(valid, uv_mask):
    """Baked-texel coverage of the UV area and the invalid fraction (UV texels no ray reached)."""
    uv = uv_mask.sum()
    return {"uv_texels": int(uv), "baked_texels": int((valid & uv_mask).sum()), "coverage": float((valid & uv_mask).sum() / max(uv, 1)), "invalid_fraction": float((uv_mask & ~valid).sum() / max(uv, 1))}


FORCE_SKIN_PARTS = ("torso", "thighs", "lower-legs", "upper-arms", "forearms", "tail", "hand-left", "hand-right")


def part_mask(uv, face_part, part_ids, res):
    """`uv` is (corners,2) with 3 corners per face; `face_part` one id per corner-triple (or per corner repeated 3x)."""
    from PIL import Image, ImageDraw
    img = Image.new("L", (res, res), 0)
    d = ImageDraw.Draw(img)
    tri = uv.reshape(-1, 3, 2) * res
    fp = np.asarray(face_part)
    fp = fp[::3] if len(fp) == len(uv) else fp
    for t in tri[np.isin(fp, part_ids)]:
        d.polygon([(float(p[0]), float(res - p[1])) for p in t], fill=255)
    return np.asarray(img) > 127


def main(s1, uv_npz=None, part_names=None):
    """With `uv_npz` (+ `part_names`), texels of the FORCE_SKIN_PARTS islands are skin unless they are near-white (claws): the vault generation wore black shorts over the pelvis/thighs, and under a garment the body is skin."""
    from PIL import Image
    s1 = Path(s1)
    raw = np.asarray(Image.open(s1 / "albedo-raw.png").convert("RGB")).astype(float) / 255.0
    hit = np.asarray(Image.open(s1 / "albedo-hitmask.png").convert("L")) > 127
    res = raw.shape[0]
    f = res // hit.shape[0]
    valid = np.repeat(np.repeat(hit, f, 0), f, 1)
    # texels the margin pass filled lie outside `valid` but inside the dilated island; the skin statistic uses valid texels only
    skin = skin_mask(raw, valid)
    if uv_npz is not None:
        z = np.load(uv_npz)
        if "FUV" in z.files:                                         # an s7_dump of the decimated body: per-corner UV and per-vertex part mask
            names = [str(n) for n in z["parts"]]
            fpart = z["part_mask"][z["F"]].sum(axis=1).argmax(axis=1)
            ids = [i for i, n in enumerate(names) if n in FORCE_SKIN_PARTS]
            force = part_mask(z["FUV"].reshape(-1, 2), np.repeat(fpart, 3), ids, res)
        else:
            ids = [i for i, n in enumerate(part_names) if n in FORCE_SKIN_PARTS]
            force = part_mask(z["UV"], z["face_part"], ids, res)
        skin |= force & valid & (luminance(raw) < 0.85)
    meta = {"skin_texels": int(skin.sum()), "valid_texels": int(valid.sum()), "feature_texels_kept": int((valid & ~skin).sum()), "swatches": {}}
    for sid, (name, hx) in SWATCHES.items():
        out = tint(raw, skin, hex_rgb(hx))
        Image.fromarray((out * 255 + 0.5).astype(np.uint8)).save(s1 / f"albedo-{sid}.png")
        meta["swatches"][sid] = {"name": name, "hex": hx}
    meta["SW2_shade_hex"] = SW2_SHADE
    meta["provisional"] = "SW2 is FINAL: the colour authority (Gary, 2026-10-21, seq 450); he may still override before listing"
    (s1 / "swatches.json").write_text(json.dumps(meta, indent=1), "utf-8")
    print(json.dumps(meta)[:600])


def uv_raster(uv, f_len, res):
    """Conservative raster of the UV triangles at `res` (the area the bake must cover): texels whose centre lies in a triangle, plus the triangle's own pixel outline."""
    from PIL import Image, ImageDraw
    img = Image.new("L", (res, res), 0)
    d = ImageDraw.Draw(img)
    tri = uv.reshape(-1, 3, 2) * res
    for t in tri:
        pts = [(float(p[0]), float(res - p[1])) for p in t]
        d.polygon(pts, fill=255)
    return np.asarray(img) > 127


if __name__ == "__main__":
    _g = np.load(sys.argv[3]) if len(sys.argv) > 3 else None
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None, [str(n) for n in _g["part_names"]] if _g is not None else None)
