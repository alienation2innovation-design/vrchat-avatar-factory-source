"""Read-only DIAGNOSIS of the candidate04 replay on b328e382: for every covered body-atlas texel, candidate04's own changed/unchanged decision (its final domain mask, via closest-surface correspondence) against the replay's, with each
disagreement attributed to a cause (UV overlap, protected-face guard, outside the allowed surface, skin/purple protection, gold preservation, correspondence disagreement).  Writes PNG masks and a JSON of counts next to the replay.

    python -m tools.lordz_replay_diagnose --data-root <checkout> --geom-b328 <npz> --geom-c04 <npz> --replay-dir <dir> --c04-domain <domain-8192.png> [--size 4096]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from tools import lordz_candidate04_replay as RP

Image.MAX_IMAGE_PIXELS = None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--geom-b328", required=True)
    ap.add_argument("--geom-c04", required=True)
    ap.add_argument("--replay-dir", required=True)
    ap.add_argument("--c04-domain", required=True)
    ap.add_argument("--size", type=int, default=4096)
    a = ap.parse_args(argv)
    root, rd, N = Path(a.data_root), Path(a.replay_dir), a.size
    mf = json.loads((root / RP.MANIFEST).read_text("utf-8"))
    vault = {k: root / v["vault_path"] for k, v in mf["files"].items()}
    cfg = json.loads(vault["projection_json"].read_text("utf-8"))
    A = RP.load_author_fields(vault["author_py"])
    inputs = root / "builds/_vault/appearance/lord-z/astral-diamond-candidate04/replay-inputs"
    rb = np.asarray(Image.open(inputs / "remesh_base.png").convert("RGB"))
    sm = np.asarray(Image.open(inputs / "skin_x_mask.png").convert("RGB"))
    truth = np.asarray(Image.open(a.c04_domain).convert("L"))
    g04, gb = dict(np.load(a.geom_c04)), dict(np.load(a.geom_b328))
    corr = RP.Correspondence(g04, rb, sm)
    # candidate04's own domain value at the corresponding c04 surface point
    orig = np.asarray(Image.open(root / RP.B328_TEX / "beeruz_basecolor.png").convert("RGB"))
    new = np.asarray(Image.open(rd / "body_base.png").convert("RGB"))
    ours = np.any(new != orig, axis=2)
    uvf = gb["body_uv"].copy()
    uvf[:, :, 1] = 1 - uvf[:, :, 1]
    ids, bar, overlap, omask = RP.rasterize_uv(uvf.reshape(-1, 2), np.arange(len(gb["body_tris"]) * 3).reshape(-1, 3), N, N)
    yy, xx = np.nonzero(ids >= 0)
    cat = np.zeros((N, N), np.uint8)   # 0 uncovered, 1 agree-unchanged, 2 agree-changed, 3 GAP (c04 changed, ours not), 4 EXCESS (ours changed, c04 not)
    cause = {}
    gap_cause = np.zeros((N, N), np.uint8)
    names = ["other", "uv_overlap", "outside_allowed_surface", "skin_or_purple", "gold_preserved", "guard_or_protected_face", "correspondence_far(>3mm)"]
    protected = RP.protected_faces(A, gb["body_verts"], gb["body_tris"], lambda q: corr.lookup(q)[:2], cfg)
    stats = {"texels_covered": int(len(yy)), "uv_overlap_texels": int(omask.sum())}
    for s in range(0, len(yy), 200000):
        Y, X = yy[s:s + 200000], xx[s:s + 200000]
        tid = ids[Y, X]
        p = np.einsum("nij,ni->nj", gb["body_verts"][gb["body_tris"][tid]], bar[Y, X])
        raw, skin, d = corr.lookup(p)
        d_idx = corr.tree.query(p, workers=-1)[1]
        u = corr.uv[d_idx]
        T = bilinear_gray(truth, u) > 127
        O = ours[Y, X]
        c = np.where(T & O, 2, np.where(T & ~O, 3, np.where(~T & O, 4, 1))).astype(np.uint8)
        cat[Y, X] = c
        r, g, b = raw.T
        purple = (r > g * 1.05) & (b > g * 1.06) & (b > 25)
        gold = RP_gold(r, g, b)
        why = np.zeros(len(Y), np.uint8)
        why[:] = 0
        why[protected[tid]] = 5
        why[(gold > 0.5)] = 4
        why[(skin >= .10) | purple] = 3
        why[~A["allowed_surface"](p, cfg)] = 2
        why[omask[Y, X]] = 1
        why[d > 0.003] = 6
        gap_cause[Y, X] = np.where(c == 3, why, 0)
    for k, n in ((1, "agree_unchanged"), (2, "agree_changed"), (3, "GAP_c04_changed_ours_not"), (4, "EXCESS_ours_changed_c04_not")):
        stats[n] = int((cat == k).sum())
    gc_ = gap_cause[cat == 3]
    stats["gap_causes"] = {names[i]: int((gc_ == i).sum()) for i in range(len(names))}
    pal = np.array([[0, 0, 0], [60, 60, 60], [40, 160, 70], [255, 40, 40], [40, 120, 255]], np.uint8)
    Image.fromarray(pal[cat]).save(rd / "diag-agreement.png")
    cpal = np.array([[0, 0, 0], [255, 0, 255], [255, 128, 0], [0, 200, 255], [255, 255, 0], [160, 160, 255], [255, 255, 255]], np.uint8)
    Image.fromarray(cpal[gap_cause]).save(rd / "diag-gap-cause.png")
    (rd / "diagnosis.json").write_text(json.dumps(stats, indent=1), "utf-8")
    print(json.dumps(stats, indent=1))
    return 0


def bilinear_gray(img, uv):
    return RP.bilinear(np.repeat(img[..., None], 3, axis=2), uv[:, 0], uv[:, 1])[:, 0]


def RP_gold(r, g, b):
    def ramp(x, a, b_):
        t = np.clip((x - a) / (b_ - a), 0, 1)
        return t * t * (3 - 2 * t)
    return ramp(r - g, -4, 14) * ramp(g - b, 8, 35) * ramp(r, 30, 80)


if __name__ == "__main__":
    sys.exit(main())
