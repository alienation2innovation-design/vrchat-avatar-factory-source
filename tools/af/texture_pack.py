"""Pack the scalar maps into channels and measure the result against the
VRChat PC bundle limits.

The authored set is seven maps per item -- base colour, normal, AO,
roughness, metallic and two lilToon masks -- each at the item's full
atlas. That is 184.4 million texels across fifteen items, which is 938 MB
as RGBA32 with mipmaps and about 234 MB even if every map compressed to
one byte per texel. VRChat's PC ceilings are 200 MB compressed download
and 500 MB uncompressed, so the authored set does not ship as authored.

Five of the seven maps are single-channel data, so they pack:

* ``<item>_orm.png``   -- R = occlusion, G = roughness, B = metallic, the
  glTF convention the master itself uses;
* ``<item>_masks.png`` -- R = lilToon gold, G = lilToon green.

Base colour and normal keep the full atlas because they carry the detail
that was baked from the master. The two packed maps are written at half
resolution: they describe material zones, not pattern, and the masks are
re-thresholded after the box filter so a class boundary stays a class
boundary rather than becoming a gradient.

Every number below is an ESTIMATE from texel counts and standard block
sizes. The real figures come from the VRChat SDK build report, and this
refuses to present an estimate as a measurement.

    python -m tools.af.texture_pack --textures <dir> --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

#: VRChat PC limits, in bytes.
LIMIT_COMPRESSED = 200 * 1024 * 1024
LIMIT_UNCOMPRESSED = 500 * 1024 * 1024

#: Mipmaps add a third again on top of the base level.
MIP_FACTOR = 4.0 / 3.0

#: Bytes per texel for the formats Unity would pick for each map.
BYTES_PER_TEXEL = {"basecolor": 1.0,   # BC7
                   "normal": 1.0,      # BC5
                   "orm": 1.0,         # BC7
                   "masks": 1.0}       # BC7


def load(fp):
    return np.asarray(Image.open(fp).convert("RGB")).astype(np.float32) / 255.0


def half(a):
    h, w = a.shape[:2]
    im = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))
    return (np.asarray(im.resize((max(w // 2, 4), max(h // 2, 4)),
                                 Image.BOX)).astype(np.float32) / 255.0)


def save(a, fp):
    Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)).save(fp)
    return hashlib.sha256(fp.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--textures", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src, dst = Path(a.textures).resolve(), Path(a.out).resolve()
    dst.mkdir(parents=True, exist_ok=True)

    items = sorted({fp.stem[:-len("_basecolor")]
                    for fp in src.glob("*_basecolor.png")})
    if not items:
        raise SystemExit("REFUSED: no *_basecolor.png at %s" % src)

    rep = {"schema": "af-texture-pack/1",
           "limits": {"compressed_download_bytes": LIMIT_COMPRESSED,
                      "uncompressed_bytes": LIMIT_UNCOMPRESSED},
           "estimate_only": ("texel counts x standard block sizes. The "
                             "authoritative figures are the VRChat SDK "
                             "build report's, and this is not one."),
           "items": {}}
    authored_texels = 0
    packed_texels = {"basecolor": 0, "normal": 0, "orm": 0, "masks": 0}

    for it in items:
        ent = {"maps": {}}
        base = load(src / ("%s_basecolor.png" % it))
        size = base.shape[0]
        authored_texels += 7 * size * size
        for tag in ("basecolor", "normal"):
            fp = src / ("%s_%s.png" % (it, tag))
            out = dst / fp.name
            out.write_bytes(fp.read_bytes())
            packed_texels[tag] += size * size
            ent["maps"][tag] = {"size": size,
                                "sha256": hashlib.sha256(
                                    out.read_bytes()).hexdigest()}

        ao = load(src / ("%s_ao.png" % it))[:, :, 0]
        ro = load(src / ("%s_roughness.png" % it))[:, :, 0]
        me = load(src / ("%s_metallic.png" % it))[:, :, 0]
        orm = half(np.dstack([ao, ro, me]))
        h = orm.shape[0]
        packed_texels["orm"] += h * h
        ent["maps"]["orm"] = {
            "size": h, "channels": "R=occlusion G=roughness B=metallic",
            "sha256": save(orm, dst / ("%s_orm.png" % it))}

        gd = load(src / ("%s_mask_gold.png" % it))[:, :, 0]
        gr = load(src / ("%s_mask_green.png" % it))[:, :, 0]
        mk = half(np.dstack([gd, gr, np.zeros_like(gd)]))
        # a class boundary must stay a boundary, not become a ramp
        mk[:, :, :2] = (mk[:, :, :2] >= 0.5).astype(np.float32)
        packed_texels["masks"] += mk.shape[0] * mk.shape[0]
        ent["maps"]["masks"] = {
            "size": mk.shape[0], "channels": "R=gold G=green",
            "rethresholded_at": 0.5,
            "sha256": save(mk, dst / ("%s_masks.png" % it))}
        rep["items"][it] = ent

    def est(texels_by_tag):
        base = sum(texels_by_tag[t] * BYTES_PER_TEXEL[t]
                   for t in texels_by_tag)
        return base * MIP_FACTOR

    packed_bytes = est(packed_texels)
    authored_bc7 = authored_texels * 1.0 * MIP_FACTOR
    authored_rgba32 = authored_texels * 4.0 * MIP_FACTOR
    on_disk = sum(fp.stat().st_size for fp in dst.glob("*.png"))

    rep["authored_set"] = {
        "texels": authored_texels,
        "estimated_gpu_bytes_bc7_with_mips": int(authored_bc7),
        "estimated_gpu_bytes_rgba32_with_mips": int(authored_rgba32),
        "within_compressed_limit": bool(authored_bc7 <= LIMIT_COMPRESSED),
        "within_uncompressed_limit": bool(
            authored_rgba32 <= LIMIT_UNCOMPRESSED)}
    rep["packed_set"] = {
        "texels_by_map": packed_texels,
        "texels": int(sum(packed_texels.values())),
        "estimated_gpu_bytes_with_mips": int(packed_bytes),
        "png_bytes_on_disk": int(on_disk),
        "within_compressed_limit": bool(packed_bytes <= LIMIT_COMPRESSED),
        "reduction_vs_authored_bc7": round(
            1.0 - packed_bytes / max(authored_bc7, 1.0), 4)}
    rep["verdict"] = ("PASS_ESTIMATE" if rep["packed_set"]
                      ["within_compressed_limit"] else "FAIL_ESTIMATE")
    rep["unity_measurement"] = "NOT AVAILABLE in this stage; not claimed."
    rep["approves"] = "NOTHING."
    (dst.parent / "texture-pack.json").write_text(
        json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"verdict": rep["verdict"],
                      "items": len(rep["items"]),
                      "authored_bc7_MB": round(authored_bc7 / 1048576, 1),
                      "packed_MB": round(packed_bytes / 1048576, 1),
                      "png_on_disk_MB": round(on_disk / 1048576, 1)},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
