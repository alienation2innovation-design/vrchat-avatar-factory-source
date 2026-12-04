"""RE-AUTHOR the approved Astral Diamond appearance on a rebuilt garment's OWN UV layout (host side; read-only on every avatar file).

    python -m tools.lordz_garment_author --data-root <checkout> --arrays <arrays.npz> --out <new dir> --garments Garment_Vest [--sizes Garment_Vest=4096]

Why re-author instead of project: candidate04's maps live on the fragmented legacy atlas of the OLD geometry (a mosaic of purple skin and old clothing patches); a new, faithful garment has no honest correspondence to those texels, and a nearest-point fallback would copy the wrong ones.
A projection that cannot be proven is therefore never attempted.  The approved appearance is a field with a definition: the art tile (hash-bound, vault asset), the repeat of one emblem cell (`projection.json`: repeat_x 0.065 m, repeat_z 0.09 m), the world-space placement
and the channel rules of candidate04's own `author.py` (gold -> metallic, green -> emission, flat tangent normal, black cloth).  Every texel is computed from its own surface point:

    garment texel -> world position (the garment's own triangle, barycentric) -> emblem-cell coordinates (the garment's mapping below) -> art tile sample -> five channels

Mappings (continuous over the garment, upright emblems, periodic around the torso so there is no seam at the centre back):
  vest   spherical about the torso centre: u = Rc * phi (arc length around the vertical axis, 15 repeats per turn), v = -(z0 + Rs * elevation) / repeat_z

Texels no triangle owns are edge-padded (8 px) so filtering cannot pull in a neighbour; faces mapped to the flat swatch (hidden inner wall, bevelled rim) get the plain cloth values.  No leaf pixels exist in the art tile or in any rule here; nothing is copied from
the legacy atlas.  Writes PNGs and bake.json (authoring report: authority hashes, mapping, coverage, density) into a NEW directory."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from tools import lordz_candidate04_replay as RP

Image.MAX_IMAGE_PIXELS = None
CLOTH = np.array([6, 6, 7], np.uint8)          # the black cloth between the emblems (art tile margin colour family)
TORSO_CENTRE_Z = 1.2
VEST_REPEATS_AROUND = 15


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def field_vest(p, cfg):
    """Emblem-cell coordinates (u, v in [0, 1)) for torso-wrapping cloth."""
    rx, rz = cfg["repeat_x"], cfg["repeat_z"]
    rc = VEST_REPEATS_AROUND * rx / (2 * np.pi)
    phi = np.arctan2(p[:, 0], -p[:, 1])
    d = p - np.array([0.0, 0.0, TORSO_CENTRE_Z])
    r = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
    e = np.arcsin(np.clip(d[:, 2] / r, -1, 1))
    u = np.mod(rc * phi / rx + 0.5, 1.0)
    v = np.mod(-(TORSO_CENTRE_Z + 0.19 * e) / rz + 0.5, 1.0)
    return u, v


def field_belt(p, cfg):
    """belt: emblems around the waist axis (12 per turn; 0.82 m of waist over the 0.065 m repeat), one upright row of the approved 0.09 m cell centred on the band (v from the top down), plain cloth above and below it, periodic around the body so there is no seam at the centre back"""
    phi = np.arctan2(p[:, 0], -(p[:, 1] + 0.012))
    u = np.mod(12 * phi / (2 * np.pi) + 0.5, 1.0)
    v = np.clip((1.068 - p[:, 2]) / 0.09, 0.0, 1.0)
    outside = (p[:, 2] > 1.068) | (p[:, 2] < 0.978)          # beyond the single emblem row the cloth is plain (never the clamped edge row of the art tile)
    return u, v, outside


def field_trousers(p, cfg):
    """trousers: emblem cells in rows around each part's vertical axis (skirt: 17 per turn about the waist axis; each leg: 19 per turn about its own axis), upright, one row every 0.09 m counted down from the part's top edge; periodic around every part so there is no seam"""
    rx, rz = cfg["repeat_x"], cfg["repeat_z"]
    skirt = p[:, 2] > 0.72
    left = p[:, 0] >= 0
    ax = np.where(skirt, 0.0, np.where(left, 0.156, -0.1565))
    ay = np.where(skirt, -0.012, np.where(left, 0.0066, 0.0062))
    rep = np.where(skirt, 17.0, 19.0)
    ztop = np.where(skirt, 0.972, 0.72)
    phi = np.arctan2(p[:, 0] - ax, -(p[:, 1] - ay))
    u = np.mod(rep * phi / (2 * np.pi) + 0.5, 1.0)
    v = np.mod((ztop - p[:, 2]) / rz, 1.0)
    return u, v


def field_stole(facing):
    def f(p, cfg):
        """stole panel: emblem cells in a grid across the panel (one cell every 0.065 m across, one row every 0.09 m down from the belt edge), upright; the back panel runs the other way so its artwork is not mirrored"""
        sg = 1.0 if facing == "front" else -1.0
        u = np.mod(sg * p[:, 0] / cfg["repeat_x"] + 0.5, 1.0)
        v = np.mod((0.968 - p[:, 2]) / cfg["repeat_z"], 1.0)
        return u, v
    return f


def _tube(p, c, around, ring_limits=True, flip_v=True):
    """cuff / band field: emblems around the arm axis (`around` repeats per turn), upright along it; the band interior is the span between the proximal and distal limits (per angle when the approved authoring measured them)."""
    origin = np.array(c["origin"])
    axis = np.array(c["axis"])
    axis = axis / np.linalg.norm(axis)
    q = p - origin
    t = q @ axis
    tangent = np.cross(axis, [0, 1, 0])
    tangent /= np.linalg.norm(tangent)
    circ = np.arctan2(q @ tangent, -q[:, 1])
    lo = np.full(len(t), c["t0"])
    hi = np.full(len(t), c["t1"])
    if ring_limits and "ring_limits" in c:
        ang = np.array(c["ring_limits"]["angles_rad"])
        lo = np.interp(circ, ang, np.array(c["ring_limits"]["proximal_m"]), period=2 * np.pi)
        hi = np.interp(circ, ang, np.array(c["ring_limits"]["distal_m"]), period=2 * np.pi)
    u = np.mod(circ / (2 * np.pi) * around + 0.5, 1.0)
    f = np.clip((t - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
    v = (1 - f) if flip_v else f
    return u, v


def field_cuff(side):
    def f(p, cfg):
        """cuff: emblems around the forearm axis (3 per turn as the approved authoring), upright along it within the measured proximal / distal limits"""
        return _tube(p, cfg["cuffs"][0 if side == "Left" else 1], cfg["cuffs"][0]["around"])
    return f


def field_band(side):
    def f(p, cfg):
        """upper-arm band: emblems around the upper-arm axis (4 per turn: one emblem width of the approved repeat), upright along it across the band span"""
        return _tube(p, cfg["upperarm_allow"][0 if side == "Left" else 1], 4, ring_limits=False)
    return f


MAPPINGS = {"Garment_Vest": field_vest, "Garment_Trousers": field_trousers, "Garment_Stole_Front": field_stole("front"), "Garment_Stole_Back": field_stole("back"), "Garment_Belt": field_belt, "Garment_Cuff_Left": field_cuff("Left"), "Garment_Cuff_Right": field_cuff("Right"), "Garment_Armband_Left": field_band("Left"), "Garment_Armband_Right": field_band("Right")}


def channels(col):
    """candidate04's own channel rules (author.py)."""
    c = col.astype(float)
    r, g, b = c.T
    green = np.clip((g - r) / 70, 0, 1) * np.clip((g - b) / 60, 0, 1)
    gold = np.clip((r - b) / 80, 0, 1) * np.clip((g - b) / 60, 0, 1) * (1 - green)
    emission = c * (green * 0.72 + gold * 0.14)[:, None]
    metal = gold * 190
    smooth = 35 + gold * 115 + green * 65
    return emission, metal, smooth


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--arrays", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--garments", required=True)
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--sizes", default="")
    ap.add_argument("--cuff-frames", default="", help="json {Left|Right: {origin, axis, t0, t1}}: the candidate04 emblem frame MOVED RIGIDLY with a relocated cuff (art, repeat, around and per-angle limits stay candidate04's)")
    a = ap.parse_args(argv)
    root, out = Path(a.data_root), Path(a.out)
    sizes = {k: int(v) for k, v in (x.split("=") for x in a.sizes.split(",") if x)}
    out.mkdir(parents=True, exist_ok=False)
    mf = json.loads((root / RP.MANIFEST).read_text("utf-8"))
    vault = {k: root / v["vault_path"] for k, v in mf["files"].items()}
    for k in ("art", "projection_json", "author_py"):
        if sha(vault[k]) != mf["files"][k]["sha256"]:
            raise SystemExit(f"REFUSED: vault file {k} does not hash to the manifest")
    cfg = json.loads(vault["projection_json"].read_text("utf-8"))
    if a.cuff_frames:
        for side_, over in json.loads(Path(a.cuff_frames).read_text("utf-8")).items():
            i_ = 0 if side_ == "Left" else 1
            cfg["cuffs"][i_] = {**cfg["cuffs"][i_], **over}
    art = np.asarray(Image.open(vault["art"]).convert("RGB"))
    arr = dict(np.load(a.arrays))
    report = {"authority": {"manifest_sha256": sha(root / RP.MANIFEST), "art_sha256": mf["files"]["art"]["sha256"], "projection_json_sha256": mf["files"]["projection_json"]["sha256"], "author_py_sha256": mf["files"]["author_py"]["sha256"],
                            "tool_sha256": sha(Path(__file__)), "method": "RE-AUTHORED from the approved art tile and projection (candidate04 author.py channel rules) on the garment's own UVs; no projection from the legacy atlas, no nearest-point fallback"}, "garments": {}}
    for g in a.garments.split(","):
        if g not in MAPPINGS:
            raise SystemExit(f"REFUSED: no emblem mapping is defined for {g}; define it (and review it) before authoring")
        N = sizes.get(g, a.size)
        V, T, UV = arr[g + "__verts"], arr[g + "__tris"], arr[g + "__uv"].copy()
        swatch = UV.min(axis=(1, 2)) >= 0.99
        UV[:, :, 1] = 1 - UV[:, :, 1]
        keep = np.nonzero(~swatch)[0]
        ids, bar, overlap, omask = RP.rasterize_uv(UV[keep].reshape(-1, 2), np.arange(len(keep) * 3).reshape(-1, 3), N, N)
        covered = ids >= 0
        yy, xx = np.nonzero(covered)
        tid = keep[ids[yy, xx]]
        w = bar[yy, xx]
        p = np.einsum("nij,ni->nj", V[T[tid]], w)
        fld = MAPPINGS[g](p, cfg)
        u, v = fld[0], fld[1]
        col = np.rint(RP.bilinear(art, np.clip(u, 0, 1) * 0.25, np.clip(v, 0, 1) * 0.25)).clip(0, 255).astype("uint8")
        if len(fld) > 2:
            col[fld[2]] = CLOTH
        em, me, sm = channels(col)
        planes = {"basecolor": col, "emission": np.rint(em).clip(0, 255).astype("uint8"), "metallic": np.repeat(np.rint(me).clip(0, 255).astype("uint8")[:, None], 3, 1), "smoothness": np.repeat(np.rint(sm).clip(0, 255).astype("uint8")[:, None], 3, 1)}
        cloth_vals = {"basecolor": CLOTH, "emission": np.zeros(3, np.uint8), "metallic": np.zeros(3, np.uint8), "smoothness": np.full(3, 35, np.uint8)}
        dist, nearest = distance_transform_edt(~covered, return_indices=True)
        pad = (~covered) & (dist <= 8)
        res = {}
        for ch, vals in planes.items():
            img = np.zeros((N, N, 3), np.uint8)
            img[:] = cloth_vals[ch]
            img[yy, xx] = vals
            img[pad] = img[nearest[0][pad], nearest[1][pad]]
            img[: max(16, N // 256), -max(16, N // 256):] = cloth_vals[ch]       # the flat swatch corner (hidden inner wall and rim)
            f = out / f"{g}_{ch}.png"
            (Image.fromarray(img[..., 0], "L") if ch in ("metallic", "smoothness") else Image.fromarray(img)).save(f)
            res[ch] = {"path": f.name, "sha256": sha(f), "size": [N, N]}
        nf = out / f"{g}_normal.png"
        Image.fromarray(np.tile(np.array([128, 128, 255], np.uint8), (N, N, 1))).save(nf)
        res["normal"] = {"path": nf.name, "sha256": sha(nf), "size": [N, N], "note": "flat tangent-space normal (candidate04's own cloth fields are flat); the modeled form and rims carry the relief"}
        area = (0.5 * np.linalg.norm(np.cross(V[T[keep, 1]] - V[T[keep, 0]], V[T[keep, 2]] - V[T[keep, 0]]), axis=1)).sum()
        report["garments"][g] = {"textures": res, "interior_uv_overlap_texels": int(overlap), "covered_texels": int(covered.sum()), "swatch_faces": int(swatch.sum()), "projection_misses": 0, "mapping": MAPPINGS[g].__doc__.strip(),
                                 "texel_density_texels_per_m2": float(covered.sum() / max(area, 1e-9)), "padding_px": 8}
        print(g, json.dumps({k: report["garments"][g][k] for k in ("covered_texels", "interior_uv_overlap_texels", "texel_density_texels_per_m2")}), flush=True)
    (out / "bake.json").write_text(json.dumps(report, indent=1), "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
