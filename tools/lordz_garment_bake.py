"""Bake dedicated PBR textures for rebuilt Lord Z garments from candidate04's own final maps (the approved appearance), onto each garment's OWN UV layout.

    python -m tools.lordz_garment_bake --data-root <checkout> --arrays <garments.npz> --geom-c04 <npz> --out <dir> --garments Garment_Cuff_Left,... [--size 2048]

Per garment and texel: the texel's surface point and normal (from the garment's own triangles) are matched to the closest candidate04 surface point FACING THE SAME WAY (k nearest, normal-gated); base colour, metallic, smoothness and emission are read at that point's
candidate04 UV from the hash-bound vault maps (base 8192, emission/normal 4096, metal/smooth 2048); nothing is synthesized, tiled or hue-replaced.  Normals are written flat (candidate04's cloth fields are flat by its own receipt) until a tangent-space rebase is added.
Outside the UV islands every map is edge-padded (nearest owned texel, 8 px) so filtering cannot pull in other islands.  The base colour is an albedo map: it carries no baked directional lighting.  Writes PNGs and bake.json into a NEW directory."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from tools import lordz_candidate04_replay as RP

Image.MAX_IMAGE_PIXELS = None
CHANNELS = (("basecolor", "diamond_base", "RGB"), ("emission", "diamond_emission", "RGB"), ("metallic", "diamond_metal", "L"), ("smoothness", "diamond_smooth", "L"))


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Facing:
    """candidate04 slot-0 surface sampled densely, each sample carrying its triangle normal and its UV."""

    def __init__(self, g04, n=7):
        T, UV, V = g04["c04_tris"], g04["c04_uv"].copy(), g04["c04_verts"]
        UV[:, :, 1] = 1 - UV[:, :, 1]
        bc = np.array([(a / n, b / n, 1 - (a + b) / n) for a in range(n + 1) for b in range(n + 1 - a)])
        tn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        tn /= np.maximum(np.linalg.norm(tn, axis=1, keepdims=True), 1e-12)
        self.pts = np.einsum("tij,si->tsj", V[T], bc).reshape(-1, 3)
        self.tri = np.repeat(np.arange(len(T)), len(bc))
        self.tv, self.tuv = V[T], UV                       # triangle corners and per-corner UVs: the match interpolates on the REAL triangle, not on the sample lattice
        self.nrm = np.repeat(tn, len(bc), axis=0)
        self.tree = cKDTree(self.pts)

    def match_ray(self, p, n, k=14, gate=0.2, chunk=120000):
        """CONTINUOUS correspondence: intersect the line through each texel along its garment normal with the candidate04 triangles nearest to it (two-sided, facing-gated) and take the hit with the smallest |t|; texels with no hit fall back to the nearest facing sample.
        Nearest-point matching jumps across candidate04's surface relief when the smooth garment sits a few millimetres off it (broken gold lines); a ray along the garment normal does not."""
        N = len(p)
        uv_out = np.zeros((N, 2))
        dist = np.zeros(N)
        dots = np.zeros(N)
        hit_frac = 0
        for s0 in range(0, N, chunk):
            P, Nn = p[s0:s0 + chunk], n[s0:s0 + chunk]
            d, i = self.tree.query(P, k=k, workers=-1)
            t = self.tri[i]
            a, b, c = self.tv[t, 0], self.tv[t, 1], self.tv[t, 2]
            e1, e2 = b - a, c - a
            D = Nn[:, None, :]
            h = np.cross(D, e2)
            det = (e1 * h).sum(-1)
            ok = np.abs(det) > 1e-14
            inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
            sv = P[:, None, :] - a
            u = (sv * h).sum(-1) * inv
            q = np.cross(sv, e1)
            v = (D * q).sum(-1) * inv
            tt = (e2 * q).sum(-1) * inv
            eps = 1e-3
            valid = ok & (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps)
            facing = np.einsum("nkj,nj->nk", self.nrm[i], Nn)
            valid &= facing >= gate
            score = np.where(valid, np.abs(tt), np.inf)
            best = np.argmin(score, axis=1)
            has = np.isfinite(score[np.arange(len(P)), best])
            ar = np.arange(len(P))
            uu, vv = np.clip(u[ar, best], 0, 1), np.clip(v[ar, best], 0, 1)
            ww = np.clip(1 - uu - vv, 0, 1)
            tri = t[ar, best]
            bar = np.stack([ww, uu, vv], 1)
            bar /= np.maximum(bar.sum(1, keepdims=True), 1e-12)
            uv_ray = np.einsum("nk,nkj->nj", bar, self.tuv[tri])
            uv_near, dn, dtn = self.match(P, Nn)
            uv_out[s0:s0 + chunk] = np.where(has[:, None], uv_ray, uv_near)
            dist[s0:s0 + chunk] = np.where(has, np.abs(tt[ar, best]), dn)
            dots[s0:s0 + chunk] = np.where(has, facing[ar, best], dtn)
            hit_frac += int(has.sum())
        self.last_hit_fraction = hit_frac / max(N, 1)
        return uv_out, dist, dots

    def match(self, p, n, k=8, gate=0.3):
        d, i = self.tree.query(p, k=k, workers=-1)
        dots = np.einsum("nkj,nj->nk", self.nrm[i], n)
        score = np.where(dots >= gate, d, d + 1.0)       # an opposite-facing sample is only a last resort
        best = np.argmin(score, axis=1)
        sel = i[np.arange(len(p)), best]
        t = self.tri[sel]
        a, b, c = self.tv[t, 0], self.tv[t, 1], self.tv[t, 2]
        v0, v1, v2 = b - a, c - a, p - a
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = np.maximum(d00 * d11 - d01 * d01, 1e-18)
        v = (d11 * d20 - d01 * d21) / den
        w = (d00 * d21 - d01 * d20) / den
        bar = np.clip(np.stack([1 - v - w, v, w], 1), 0.0, None)
        bar /= np.maximum(bar.sum(1, keepdims=True), 1e-12)
        uv = np.einsum("nk,nkj->nj", bar, self.tuv[t])
        return uv, d[np.arange(len(p)), best], dots[np.arange(len(p)), best]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--arrays", required=True)
    ap.add_argument("--geom-c04", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--garments", required=True)
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--sizes", default="", help="per-garment atlas size overrides: name=4096,name2=2048")
    a = ap.parse_args(argv)
    root, out = Path(a.data_root), Path(a.out)
    sizes = {k: int(v) for k, v in (x.split("=") for x in a.sizes.split(",") if x)}
    out.mkdir(parents=True, exist_ok=False)
    mf = json.loads((root / RP.MANIFEST).read_text("utf-8"))
    vault = {k: root / v["vault_path"] for k, v in mf["files"].items()}
    for k, v in mf["files"].items():
        if sha(vault[k]) != v["sha256"]:
            raise SystemExit(f"REFUSED: vault file {k} does not hash to the manifest")
    maps = {}
    for ch, key, mode in CHANNELS:
        im = np.asarray(Image.open(vault[key]).convert(mode))
        maps[ch] = im if im.ndim == 3 else np.repeat(im[..., None], 3, axis=2)
    facing = Facing(dict(np.load(a.geom_c04)))
    arr = dict(np.load(a.arrays))
    report = {"authority": {"manifest_sha256": sha(root / RP.MANIFEST), "diamond_maps": {k: mf["files"][k]["sha256"] for k in ("diamond_base", "diamond_normal", "diamond_emission", "diamond_metal", "diamond_smooth")}, "tool_sha256": sha(Path(__file__))}, "garments": {}}
    for g in a.garments.split(","):
        N = sizes.get(g, a.size)
        V, T, UV, VN = arr[g + "__verts"], arr[g + "__tris"], arr[g + "__uv"].copy(), arr[g + "__normals"]
        UV[:, :, 1] = 1 - UV[:, :, 1]
        ids, bar, overlap, omask = RP.rasterize_uv(UV.reshape(-1, 2), np.arange(len(T) * 3).reshape(-1, 3), N, N)
        covered = ids >= 0
        yy, xx = np.nonzero(covered)
        tid = ids[yy, xx]
        w = bar[yy, xx]
        p = np.einsum("nij,ni->nj", V[T[tid]], w)
        n = np.einsum("nij,ni->nj", VN[T[tid]], w)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        uvc, dist, dots = facing.match_ray(p, n)
        res = {}
        for ch, key, mode in CHANNELS:
            col = np.rint(RP.bilinear(maps[ch], uvc[:, 0], uvc[:, 1])).clip(0, 255).astype("uint8")
            img = np.zeros((N, N, 3), np.uint8)
            img[yy, xx] = col
            _, nearest = distance_transform_edt(~covered, return_indices=True)
            pad = (~covered) & (distance_transform_edt(~covered) <= 8)
            img[pad] = img[nearest[0][pad], nearest[1][pad]]
            f = out / f"{g}_{ch}.png"
            (Image.fromarray(img[..., 0], "L") if mode == "L" else Image.fromarray(img)).save(f)
            res[ch] = {"path": f.name, "sha256": sha(f), "size": [N, N]}
        nf = out / f"{g}_normal.png"
        Image.fromarray(np.tile(np.array([128, 128, 255], np.uint8), (N, N, 1))).save(nf)
        res["normal"] = {"path": nf.name, "sha256": sha(nf), "size": [N, N], "note": "flat tangent-space normal (candidate04's own cloth fields are flat); the modeled rims and form carry the relief"}
        report["garments"][g] = {"textures": res, "interior_uv_overlap_texels": int(overlap), "covered_texels": int(covered.sum()), "match_distance_mm": {"p50": float(np.percentile(dist, 50) * 1000), "p99": float(np.percentile(dist, 99) * 1000), "max": float(dist.max() * 1000)},
                                 "match_facing_dot_p1": float(np.percentile(dots, 1)), "ray_hit_fraction": float(facing.last_hit_fraction), "match_method": "garment-normal ray vs candidate04 triangles (continuous), nearest facing sample as fallback", "texel_density_texels_per_m2": float(covered.sum() / max(1e-9, (0.5 * np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)).sum()))}
        print(g, json.dumps({k: report["garments"][g][k] for k in ("match_distance_mm", "match_facing_dot_p1", "texel_density_texels_per_m2", "interior_uv_overlap_texels")}), flush=True)
    (out / "bake.json").write_text(json.dumps(report, indent=1), "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
