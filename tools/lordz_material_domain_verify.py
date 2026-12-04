"""Measure a replay output directory against the material-domain verifier (factory.avatar.material_domain) using the REAL arrays: b328e382's slot-0 UV ownership, overlap texels, the eye islands that share the atlas, the allowed surface range, and
the cuff objects' atlas density.  Read-only; writes <replay-dir>/material-domain-verdict.json.

    python -m tools.lordz_material_domain_verify --data-root <checkout> --geom-b328 <npz> --replay-dir <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt

from factory.avatar import material_domain as MD
from tools import lordz_candidate04_replay as RP

Image.MAX_IMAGE_PIXELS = None


def measure(root: Path, gb: dict, g04: dict, rd: Path) -> dict:
    mf = json.loads((root / RP.MANIFEST).read_text("utf-8"))
    cfg = json.loads((root / mf["files"]["projection_json"]["vault_path"]).read_text("utf-8"))
    N = 4096
    orig = np.asarray(Image.open(root / RP.B328_TEX / "beeruz_basecolor.png").convert("RGB"))
    new_full = np.asarray(Image.open(rd / "body_base.png").convert("RGB"))
    ss = new_full.shape[0] // N
    new4 = new_full[ss // 2::ss, ss // 2::ss]
    uvf = gb["body_uv"].copy()
    uvf[:, :, 1] = 1 - uvf[:, :, 1]
    ids, bar, overlap, omask = RP.rasterize_uv(uvf.reshape(-1, 2), np.arange(len(gb["body_tris"]) * 3).reshape(-1, 3), N, N)
    covered = ids >= 0
    yy, xx = np.nonzero(covered)
    rng = np.zeros((N, N), bool)
    for s in range(0, len(yy), 300000):
        Y, X = yy[s:s + 300000], xx[s:s + 300000]
        tid = ids[Y, X]
        p = np.einsum("nij,ni->nj", gb["body_verts"][gb["body_tris"][tid]], bar[Y, X])
        rng[Y, X] = (p[:, 2] > cfg["z_min"]) & (p[:, 2] < cfg["z_max"]) & (np.abs(p[:, 0]) < cfg["x_max"])
    pad = max(2, round(N / 1024))
    dist = distance_transform_edt(~covered)
    eyecov = np.zeros((N, N), bool)
    for k in ("eyeL", "eyeR"):
        u = gb[k + "_uv"].copy()
        u[:, :, 1] = 1 - u[:, :, 1]
        t_, _, _, _ = RP.rasterize_uv(u.reshape(-1, 2), np.arange(len(gb[k + "_tris"]) * 3).reshape(-1, 3), N, N)
        eyecov |= t_ >= 0
    rep = (lambda a: np.repeat(np.repeat(a, ss, axis=0), ss, axis=1)) if ss > 1 else (lambda a: a)
    orig_full = rep(orig)
    diff = np.any(orig_full != new_full, axis=2)
    M = N * ss
    if ss > 1:   # ownership is judged at the OUTPUT resolution: sliver triangles only rasterize there
        idsM, _, _, _ = RP.rasterize_uv(uvf.reshape(-1, 2), np.arange(len(gb["body_tris"]) * 3).reshape(-1, 3), M, M)
        coveredM = idsM >= 0
        del idsM
        eyeM = np.zeros((M, M), bool)
        for k in ("eyeL", "eyeR"):
            u = gb[k + "_uv"].copy()
            u[:, :, 1] = 1 - u[:, :, 1]
            t_, _, _, _ = RP.rasterize_uv(u.reshape(-1, 2), np.arange(len(gb[k + "_tris"]) * 3).reshape(-1, 3), M, M)
            eyeM |= t_ >= 0
    else:
        coveredM, eyeM = covered, eyecov
    far = ~binary_dilation(coveredM, structure=np.ones((3, 3), bool), iterations=pad * ss + 1)   # Chebyshev >= Euclidean, so no padded texel is called 'far'
    eye_only = eyeM & ~coveredM
    edge = covered & binary_dilation(~covered, iterations=2) & rng
    interior = covered & ~binary_dilation(~covered, iterations=2) & rng
    # reference: candidate04's own diamond_base on its own surface, and its own sharpness
    ref_img = np.asarray(Image.open(root / mf["files"]["diamond_base"]["vault_path"]).convert("RGB"))
    ref = MD.surface_residue(g04["c04_verts"], g04["c04_tris"], g04["c04_uv"], ref_img, cfg["z_min"], cfg["z_max"], cfg["x_max"])
    ours = MD.surface_residue(gb["body_verts"], gb["body_tris"], gb["body_uv"], new_full, cfg["z_min"], cfg["z_max"], cfg["x_max"])
    cc = g04["c04_verts"][g04["c04_tris"]].mean(1)
    torso = (cc[:, 2] > 0.97) & (cc[:, 2] < 1.5) & (np.abs(cc[:, 0]) < .3)
    ref_body_d = MD.texel_density(g04["c04_verts"], g04["c04_tris"][torso], g04["c04_uv"][torso], ref_img.shape[1], ref_img.shape[0])
    c0 = cfg["cuffs"][0]
    o_, ax = np.array(c0["origin"]), np.array(c0["axis"])
    ax = ax / np.linalg.norm(ax)
    q_ = cc - o_
    tt = q_ @ ax
    rad = np.linalg.norm(q_ - tt[:, None] * ax, axis=1)
    cuffsel = (np.abs(tt) < 0.065) & (rad < c0["radius"])
    ref_cuff_d = MD.texel_density(g04["c04_verts"], g04["c04_tris"][cuffsel], g04["c04_uv"][cuffsel], ref_img.shape[1], ref_img.shape[0])
    cuff_png = np.asarray(Image.open(rd / "cuff_base.png"))
    ch, cw = cuff_png.shape[:2]
    body_t = gb["body_verts"][gb["body_tris"]].mean(1)
    body_torso = (body_t[:, 2] > 0.97) & (body_t[:, 2] < 1.5) & (np.abs(body_t[:, 0]) < .3)
    body_d = MD.texel_density(gb["body_verts"], gb["body_tris"][body_torso], gb["body_uv"][body_torso], new_full.shape[1], new_full.shape[0])
    cuff_d = (MD.texel_density(gb["cuffL_verts"], gb["cuffL_tris"], gb["cuffL_uv"], cw, ch) + MD.texel_density(gb["cuffR_verts"], gb["cuffR_tris"], gb["cuffR_uv"], cw, ch)) / 2
    m = {"clothing_residue": ours, "reference_residue": ref, "legacy_atlas_residue": MD.surface_residue(gb["body_verts"], gb["body_tris"], gb["body_uv"], orig, cfg["z_min"], cfg["z_max"], cfg["x_max"]),
         "changed_in_eye_islands": int((diff & eye_only).sum()), "changed_far_outside_ownership": int((diff & far).sum()), "protected": MD.protected_changed(orig, new4),
         "overlap_texels": int(omask.sum()), "overlap_residue": MD.overlap_residue(new4, omask & rng), "seam": MD.seam_edge_ratio(new4, edge, interior),
         "sharpness": {"body_density_texels_per_m2": body_d, "reference_body_density": ref_body_d, "body_linear_vs_reference": (body_d / ref_body_d) ** 0.5, "cuff_density_texels_per_m2": cuff_d, "reference_cuff_density": ref_cuff_d,
                       "cuff_body_ratio_vs_reference": ((cuff_d / body_d) ** 0.5) / ((ref_cuff_d / ref_body_d) ** 0.5)},
         "body_base_size": list(new_full.shape[:2]), "cuff_base_size": [ch, cw]}
    m["problems"] = MD.problems(m)
    m["verdict"] = "PASS" if not m["problems"] else "FAIL"
    return m


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--geom-b328", required=True)
    ap.add_argument("--geom-c04", required=True)
    ap.add_argument("--replay-dir", required=True)
    a = ap.parse_args(argv)
    rd = Path(a.replay_dir)
    m = measure(Path(a.data_root), dict(np.load(a.geom_b328)), dict(np.load(a.geom_c04)), rd)
    (rd / "material-domain-verdict.json").write_text(json.dumps(m, indent=1), "utf-8")
    print(json.dumps(m, indent=1))
    return 0 if m["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
