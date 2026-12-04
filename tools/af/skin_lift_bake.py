"""Bake a linear-light skin lift into NEW albedo textures and pack metallic/roughness into a Standard smoothness map.

Reproduces, with a factory-compatible material (no custom shader), the look Codex proposed in commit 17299da2
(`tools/af/skin_review/SkinMatch.shader`): in LINEAR light the albedo is multiplied by exp2(EV) through a soft
purple chroma selector

    mask = smoothstep(0.012, 0.05, b - g) * smoothstep(0.006, 0.035, r - g)

so black cloth, green artwork and gold stay outside it. Here the lift is written into a new PNG instead of being done per
pixel by a shader. Source textures are never modified: every output goes into a fresh run directory, every input and
output is hashed, and pixels the selector does not touch are copied byte for byte.

    python -m tools.af.skin_lift_bake --src <fbm dir> --out <run dir>

No Blender, no Unity. Numbers only; whether it looks right is Gary's call.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

EV = 0.75
# (lo, hi) smoothstep edges, exactly as in SkinMatch.shader (evaluated on LINEAR colour).
BG_EDGES = (0.012, 0.05)   # blue - green
RG_EDGES = (0.006, 0.035)  # red  - green

# albedo -> (materials that bind it). Names are the FBX material names; the eyes share LB_Beeruz_Body but keep the
# ORIGINAL texture because the material override excludes the eye renderers.
ALBEDOS = ("beeruz_basecolor.png", "Image_0_armskin.png", "Image_0.002_armskin.png")
# packed smoothness map -> (metallic file, roughness file)
PACKS = {
    "beeruz_metalgloss.png": ("beeruz_metallic.png", "beeruz_roughness.png"),
    "Image_1_metalgloss.png": ("Image_1_metallic.png", "Image_1_roughness.png"),
}
SUFFIX = "_skinlift"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    """x in 0..1 (float). Exact sRGB EOTF, the decode Unity applies to an sRGB-imported texture."""
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def smoothstep(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def selector(lin_rgb: np.ndarray) -> np.ndarray:
    """The soft purple chroma selector on linear RGB (H, W, 3) float32 -> mask (H, W) in 0..1."""
    r, g, b = lin_rgb[..., 0], lin_rgb[..., 1], lin_rgb[..., 2]
    return smoothstep(*BG_EDGES, b - g) * smoothstep(*RG_EDGES, r - g)


def luminance(rgb: np.ndarray) -> np.ndarray:
    """Rec.709 luma weights; applied to linear values it is relative luminance, applied to encoded values it is luma."""
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def lift_albedo(rgba: np.ndarray, ev: float = EV):
    """uint8 (H, W, 4|3) -> (lifted uint8 same shape, mask float32). Only pixels with mask > 0 are rewritten."""
    rgb = rgba[..., :3].astype(np.float32) / 255.0
    lin = srgb_to_linear(rgb).astype(np.float32)
    mask = selector(lin).astype(np.float32)
    gain = 1.0 + mask * (np.float32(2.0 ** ev) - 1.0)          # lerp(1, exp2(ev), mask)
    out_lin = np.clip(lin * gain[..., None], 0.0, 1.0)          # saturate
    out = np.rint(linear_to_srgb(out_lin) * 255.0).astype(np.uint8)
    result = rgba.copy()
    touched = mask > 0
    result[..., :3][touched] = out[touched]
    return result, mask


def pack_metal_smoothness(metallic: np.ndarray, roughness: np.ndarray) -> np.ndarray:
    """Standard shader metallic (R) + smoothness (A). smoothness = 1 - roughness, both linear data (never sRGB)."""
    m = metallic[..., 0] if metallic.ndim == 3 else metallic
    r = roughness[..., 0] if roughness.ndim == 3 else roughness
    out = np.zeros(m.shape + (4,), np.uint8)
    out[..., 0] = out[..., 1] = out[..., 2] = m           # RGB shows metallic; Standard reads R
    out[..., 3] = 255 - r                                # A = smoothness
    return out


def _pcts(v: np.ndarray) -> dict:
    if v.size == 0:
        return {"n": 0}
    q = np.percentile(v, [5, 25, 50, 75, 95])
    return {"n": int(v.size), "mean": float(v.mean()), "p5": float(q[0]), "p25": float(q[1]), "p50": float(q[2]),
            "p75": float(q[3]), "p95": float(q[4])}


def measure(before: np.ndarray, after: np.ndarray, mask: np.ndarray) -> dict:
    """Brightness before/after over the selected region, and how much of the rest moved."""
    b8, a8 = before[..., :3], after[..., :3]
    b_lin = srgb_to_linear(b8.astype(np.float32) / 255.0)
    a_lin = srgb_to_linear(a8.astype(np.float32) / 255.0)
    b_y_lin, a_y_lin = luminance(b_lin), luminance(a_lin)
    b_y_enc, a_y_enc = luminance(b8.astype(np.float32) / 255.0), luminance(a8.astype(np.float32) / 255.0)
    sel = mask >= 0.5
    weighted = mask > 0
    changed = np.any(before != after, axis=-1)
    unsel = ~weighted
    diff = np.abs(before.astype(np.int16) - after.astype(np.int16))
    return {
        "pixels": int(mask.size),
        "selected_ge_half": int(sel.sum()), "selected_any": int(weighted.sum()),
        "selected_fraction_ge_half": float(sel.mean()), "selected_fraction_any": float(weighted.mean()),
        "changed_pixels": int(changed.sum()), "changed_fraction": float(changed.mean()),
        "linear_luminance_selected": {"before": _pcts(b_y_lin[sel]), "after": _pcts(a_y_lin[sel])},
        "srgb_luma_selected": {"before": _pcts(b_y_enc[sel]), "after": _pcts(a_y_enc[sel])},
        "linear_luminance_selected_ratio_of_means": float(a_y_lin[sel].mean() / b_y_lin[sel].mean()) if sel.any() else None,
        "linear_luminance_whole_texture_mean": {"before": float(b_y_lin.mean()), "after": float(a_y_lin.mean())},
        "unselected_mask_zero": {
            "pixels": int(unsel.sum()), "max_abs_diff_levels": int(diff[unsel].max()) if unsel.any() else 0,
            "changed_pixels": int(changed[unsel].sum())},
        "weak_selection_0_to_half": {
            "pixels": int((weighted & ~sel).sum()),
            "max_abs_diff_levels": int(diff[weighted & ~sel].max()) if (weighted & ~sel).any() else 0},
    }


def region_census(before: np.ndarray, mask: np.ndarray) -> dict:
    """Coarse partition of the texture by colour so 'black cloth / green / gold unchanged' is a number, not a claim."""
    rgb = before[..., :3].astype(np.float32) / 255.0
    lin = srgb_to_linear(rgb)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    y = luminance(lin)
    dark = y < 0.01
    green = (g > r * 1.15) & (g > b * 1.15) & ~dark
    gold = (r > g * 1.1) & (g > b * 1.25) & ~dark & ~green
    return {"dark_cloth_y_lt_0.01": dark, "green_artwork": green, "gold_trim": gold}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, help="directory holding the source textures (read only)")
    ap.add_argument("--out", required=True, help="a NEW run directory; refused if it exists")
    ap.add_argument("--ev", type=float, default=EV)
    a = ap.parse_args(argv)
    src, out = Path(a.src), Path(a.out)
    if out.exists():
        print("refusing: run directory exists (use a fresh one):", out, file=sys.stderr)
        return 2
    tex = out / "textures"
    evid = out / "evidence"
    tex.mkdir(parents=True)
    evid.mkdir()
    record = {"schema": "af-skin-lift-bake/1", "purpose": "DIAGNOSTIC CANDIDATE; not approved",
              "reference": "Codex commit 17299da2 tools/af/skin_review/SkinMatch.shader",
              "params": {"ev": a.ev, "gain": 2.0 ** a.ev, "blue_minus_green_smoothstep": BG_EDGES,
                         "red_minus_green_smoothstep": RG_EDGES, "space": "linear light, sRGB EOTF/OETF, saturate, 8-bit round"},
              "inputs": {}, "outputs": {}, "albedo": {}, "packed": {}}

    for name in ALBEDOS:
        p = src / name
        record["inputs"][name] = sha256_file(p)
        im = Image.open(p)
        mode = im.mode
        arr = np.asarray(im.convert("RGBA" if "A" in mode else "RGB"))
        lifted, mask = lift_albedo(arr, a.ev)
        stem = Path(name).stem
        out_name = stem + SUFFIX + ".png"
        Image.fromarray(lifted).save(tex / out_name, optimize=False)
        mask_name = stem + "_skinmask.png"
        Image.fromarray(np.rint(mask * 255).astype(np.uint8), "L").save(evid / mask_name)
        stats = measure(arr, lifted, mask)
        cen = region_census(arr, mask)
        stats["other_regions"] = {}
        for k, sel in cen.items():
            d = np.abs(arr[..., :3].astype(np.int16) - lifted[..., :3].astype(np.int16))
            stats["other_regions"][k] = {"pixels": int(sel.sum()),
                                         "max_abs_diff_levels": int(d[sel].max()) if sel.any() else 0,
                                         "changed_pixels": int(np.any(d[sel] > 0, axis=-1).sum()) if sel.any() else 0,
                                         "selected_by_mask_pixels": int((mask[sel] > 0).sum())}
        record["albedo"][name] = {"output": out_name, "mask": mask_name, "mode": mode, "size": list(im.size), "stats": stats}

    for out_name, (mfile, rfile) in PACKS.items():
        m, r = src / mfile, src / rfile
        record["inputs"][mfile], record["inputs"][rfile] = sha256_file(m), sha256_file(r)
        ma, ra = np.asarray(Image.open(m).convert("RGB")), np.asarray(Image.open(r).convert("RGB"))
        if ma.shape != ra.shape:
            raise SystemExit(f"{mfile}/{rfile} differ in size: {ma.shape} vs {ra.shape}")
        packed = pack_metal_smoothness(ma, ra)
        Image.fromarray(packed, "RGBA").save(tex / out_name)
        record["packed"][out_name] = {
            "metallic": mfile, "roughness": rfile, "size": [ma.shape[1], ma.shape[0]],
            "metallic_channels_equal": bool((ma[..., 0] == ma[..., 1]).all() and (ma[..., 0] == ma[..., 2]).all()),
            "roughness_channels_equal": bool((ra[..., 0] == ra[..., 1]).all() and (ra[..., 0] == ra[..., 2]).all()),
            "metallic_mean_255": float(ma[..., 0].mean()), "roughness_mean_255": float(ra[..., 0].mean()),
            "smoothness_mean_255": float(packed[..., 3].mean()),
            "layout": "R=G=B=metallic, A=255-roughness (smoothness = 1 - roughness, linear data, sRGB off)"}

    for p in sorted(tex.iterdir()):
        record["outputs"][p.name] = sha256_file(p)
    for p in sorted(evid.iterdir()):
        record["outputs"]["evidence/" + p.name] = sha256_file(p)
    (out / "bake-record.json").write_text(json.dumps(record, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps({"out": str(out), "outputs": record["outputs"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
