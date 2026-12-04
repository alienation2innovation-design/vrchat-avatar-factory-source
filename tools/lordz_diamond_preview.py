"""First concrete DIAMOND-CLOTHING PREVIEW of Lord Z for Gary's placement and scale verdict (read-only, DIAGNOSTIC, never authoring).

    python -m tools.lordz_diamond_preview --repo <coordinating checkout> --candidate <59bfdd5f .blend> --sha256 <hash> [--periods 0.12,0.20]

What it does: classifies the exact candidate's body base-colour atlas into GARMENT (leaf-green and near-black cloth pixels) and KEEP (skin, gold trim, bright gem greens, the eye band), writes that mask next to the preview evidence, and
opens the existing live-preview system with a tour in which the Blender viewer composites the Astral Diamond tile (the project's ingested, re-hashed motif authority) over the GARMENT pixels in memory, by object-space box projection.
Legacy leaf views are shown only as a clearly labelled NEGATIVE COMPARISON at matched cameras.  Nothing is saved to any avatar file; no candidate is created; cuffs, pendant and jewellery are NOT changed (placement is the open question).

The tile mapping is a PREVIEW of placement and scale (object-space period in metres), not authored clothing; Gary's verdict decides where the motif goes and how large it is."""
import argparse
import colorsys  # noqa: F401  (documentation of the HSV convention used below)
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from factory.avatar import livepreview as lp  # noqa: E402
from factory.chronicle import lessons as LL  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
ATLAS = "builds/_work/lord-z-replay-r1/recipe-20260926T180845Z/retopo/textures/beeruz_basecolor.png"
EYE_BAND = 0.15                                   # the top rows of the atlas hold the eyes; never touched
CUFF_ATLAS_NAME = "AF_LimbGarment_base"
RULES = {"gold_keep": "hue 30-65 deg, s>0.30, v>0.30", "skin_keep": "hue 240-330 deg, s>0.12, v>0.20", "emerald_gem_keep": "hue 125-180 deg, s>0.50, v>=0.60",
         "leaf_replaced_at_any_brightness": "hue 60-125 deg, s>0.25 (the yellow-green of the leaf artwork)", "garment": "leaf, or dark green (hue 125-180, v<0.60, s>0.20), or v<0.20, outside the keep classes",
         "eye_band_rows_excluded": EYE_BAND, "cuff_mask": "leaf-hue pixels only; replaced by near-black, NO diamond (whether cuffs carry the motif is Gary's decision)"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def garment_mask(rgb, leaf_only=False, eye_band=True) -> np.ndarray:
    """uint8 mask (255 = replace) for an (H, W, 3) uint8 atlas.  leaf_only: just the leaf-hue pixels (cuffs)."""
    H = rgb.shape[0]
    out = np.zeros(rgb.shape[:2], np.uint8)
    for y0 in range(0, H, 256):
        blk = rgb[y0:y0 + 256].astype(np.float32) / 255.0
        r, g, b = blk[..., 0], blk[..., 1], blk[..., 2]
        mx, mn = blk.max(-1), blk.min(-1)
        d = mx - mn
        s = d / np.maximum(mx, 1e-6)
        h = np.zeros_like(mx)
        nz = d > 1e-6
        rr = nz & (mx == r)
        gg = nz & (mx == g) & ~rr
        bb = nz & ~rr & ~gg
        h[rr] = (60 * ((g[rr] - b[rr]) / d[rr])) % 360
        h[gg] = 60 * ((b[gg] - r[gg]) / d[gg]) + 120
        h[bb] = 60 * ((r[bb] - g[bb]) / d[bb]) + 240
        v = mx
        gold = (h >= 30) & (h <= 65) & (s > 0.30) & (v > 0.30)
        skin = (h >= 240) & (h <= 330) & (s > 0.12) & (v > 0.20)
        gem = (h >= 125) & (h <= 180) & (s > 0.50) & (v >= 0.60)
        leaf = (h >= 60) & (h < 125) & (s > 0.25)
        cloth = (leaf | ((h >= 125) & (h <= 180) & (s > 0.20) & (v < 0.60)) | (v < 0.20)) & ~gold & ~skin & ~gem
        if leaf_only:
            cloth = leaf & ~gold & ~skin
        out[y0:y0 + 256] = np.where(cloth, 255, 0).astype(np.uint8)
    if eye_band:
        out[: int(H * EYE_BAND)] = 0
    return out


def main(argv=None) -> int:
    raise SystemExit("REFUSED: REJECTED APPROACH (Gary, 2026-10-11): a hue-mask / tiled approximation is not the reviewed Astral Diamond candidate. See docs/LORD-Z-REJECTED-APPROACHES-2026-10-11.md; use tools/lordz_candidate04_preview.py.")
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--periods", default="0.12,0.20")
    ap.add_argument("--cuff-atlas", default="")
    a = ap.parse_args(argv)
    repo = Path(a.repo)
    scope = LL.product_scope(repo, "lord-z")
    proj = json.loads((repo / "avatar-projects/lord-z/PROJECT.json").read_text("utf-8"))
    motif = proj["appearance_policy"]["current_motif_authority"]
    tile = repo / motif["path"]
    if sha(tile) != motif["sha256"]:
        raise SystemExit("REFUSED: the ingested Astral Diamond source does not hash to the project's motif authority")
    atlas = repo / ATLAS
    if not atlas.is_file():
        raise SystemExit(f"REFUSED: the candidate's base-colour atlas is missing at {ATLAS}")
    out_dir = repo / "builds/_preview/lord-z/diamond-preview-inputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    rgb = np.array(Image.open(atlas).convert("RGB"))
    mask = garment_mask(rgb)
    mask_png = out_dir / f"garment-mask-{sha(atlas)[:12]}.png"
    Image.fromarray(mask, "L").save(mask_png)
    rec = {"schema": "af-diamond-preview-inputs/1", "atlas": {"path": ATLAS, "sha256": sha(atlas), "size": list(rgb.shape[:2])}, "mask": {"path": mask_png.as_posix(), "sha256": sha(mask_png),
           "garment_fraction": round(float((mask > 0).mean()), 4), "rules": RULES}, "motif": {"path": motif["path"], "sha256": motif["sha256"]},
           "periods_m": [float(x) for x in a.periods.split(",")],
           "not_authored": "an in-memory preview composite only; no avatar file is written; cuffs, pendant and jewellery are unchanged; the leaf pixels remain in those untouched regions of the legacy candidate"}
    cuff = next((Path(x) for x in a.cuff_atlas.split(",") if Path(x).is_file()), None) if a.cuff_atlas else None
    if cuff is not None:
        crgb = np.array(Image.open(cuff).convert("RGB"))
        cmask = garment_mask(crgb, leaf_only=True, eye_band=False)
        cpng = out_dir / f"cuff-leaf-mask-{sha(cuff)[:12]}.png"
        Image.fromarray(cmask, "L").save(cpng)
        rec["cuff"] = {"atlas": str(cuff), "atlas_sha256": sha(cuff), "mask": str(cpng), "mask_sha256": sha(cpng), "leaf_fraction": round(float((cmask > 0).mean()), 4), "image_name": CUFF_ATLAS_NAME}
    (out_dir / "inputs.json").write_text(json.dumps(rec, indent=1), "utf-8")
    src = next(s for s in proj["sources"] if s["id"] == "meshy-master-glb")
    ident = lp.identity(product="lord-z", lineage=scope["current_lineage_id"], app="BLENDER", kind="DIAGNOSTIC", candidate_path=str(Path(a.candidate)), candidate_sha256=a.sha256,
                        source_path=str(repo / src["path"]), source_sha256=src["sha256"], stage="lordz_diagnostic_view", operation_id=f"lordz-diamond-preview-{a.sha256[:12]}", app_project_path=str(repo))
    ident["tour_mode"] = "diamond"
    ident["diamond"] = {"tile": {"path": str(tile), "sha256": motif["sha256"]}, "mask": {"path": str(mask_png), "sha256": rec["mask"]["sha256"]}, "periods_m": rec["periods_m"], "atlas_image_name": "LB_beeruz_basecolor", "cuff": rec.get("cuff")}
    r = lp.publish(repo, ident, view_script=HERE / "blender_scripts/qa/lordz_diagnostic_view.py")
    print(json.dumps({k: r.get(k) for k in ("preview_id", "state", "pid", "queued", "opened", "message")}, indent=1))
    print(json.dumps({"garment_fraction": rec["mask"]["garment_fraction"], "mask": rec["mask"]["path"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
