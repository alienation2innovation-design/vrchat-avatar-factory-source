"""v5i J5 (continued): ring jewelry on the ring anchors: armbands, wrist cuffs, anklets, neck collar.  Each is ONE object <= 3k tris: a band with a rolled edge on both sides and a raised centre ridge, its inner surface `gap_mm`
clear of the limb section measured at the anchor (a ring fitted to the limb's own cross-section, not a circle), in the anchor's frame.  Reports the clearance to the body and the crossings.
python -m tools.phase.j5_bands <geom_dir> <anchors_v2.json> <out_dir>"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import self_intersection as SI  # noqa: E402
from tools.phase import clearance as CL  # noqa: E402

SPEC = {  # name -> (height mm, thickness mm, gap mm)
    "armband_left": (30, 4.0, 3.0), "armband_right": (30, 4.0, 3.0), "wrist_left": (26, 3.5, 2.5), "wrist_right": (26, 3.5, 2.5),
    "ankle_left": (14, 2.5, 2.5), "ankle_right": (14, 2.5, 2.5), "neck": (12, 2.5, 3.0)}


def band(sections, c, ax, e1, e2, height, thick, gap, segs=72):
    """sections: radius of the limb surface (m) per azimuth sample (segs).  Profile (z along the axis, r offset outward from the limb surface): rolled edges and a centre ridge."""
    prof = [(-0.5, 0.0), (-0.5, 0.55), (-0.42, 1.0), (-0.3, 0.8), (-0.12, 0.85), (0.0, 1.0), (0.12, 0.85), (0.3, 0.8), (0.42, 1.0), (0.5, 0.55), (0.5, 0.0)]
    V, F = [], []
    for k, (zf, rf) in enumerate(prof):
        for i in range(segs):
            a = 2 * np.pi * i / segs
            r = sections[i] + gap + rf * thick
            V.append(c + ax * zf * height + (e1 * np.cos(a) + e2 * np.sin(a)) * r)
    n = len(prof)
    for k in range(n - 1):
        for i in range(segs):
            j = (i + 1) % segs
            a, b, c2, d = k * segs + i, k * segs + j, (k + 1) * segs + j, (k + 1) * segs + i
            F += [(a, b, c2), (a, c2, d)]
    return np.asarray(V, float), np.asarray(F, np.int64)


def main(geom, anchors, out):
    from tools.phase import writer_gate
    writer_gate.begin(__file__)            # STOP S1: retired shell writer; refuses unless AF_PROXY_TOOL=1
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(Path(geom) / "asm-v5.npz")
    V, F = z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)
    tree = cKDTree(V)
    A = {a["name"]: a for a in json.loads(Path(anchors).read_text("utf-8"))["anchors"]}
    rep = {}
    for name, (h, t, g) in SPEC.items():
        a = A[name]
        c = np.array(a["origin_m"])
        if name.startswith("ankle"):
            c = np.array([c[0], c[1], 0.135])            # anklets sit below the trouser cuff (cuff z 0.19), above the foot: z 0.135 m
        if name == "neck":
            c = c + np.array([0.0, 0.0, -0.014])       # the collar sits just below the jaw: z 1.476 m (below that the section is the trapezius slope)
        ax = np.array(a["normal"])
        e1 = np.array(a["tangent"])
        e1 = e1 - ax * (e1 @ ax)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(ax, e1)
        segs = 72
        # the limb radius at each azimuth: the farthest body point inside a thin slab along the ray
        sec = np.zeros(segs)
        if name == "neck":
            pass
        fnear = np.flatnonzero(np.linalg.norm(V[F].mean(axis=1) - c, axis=1) < 0.14)
        bary = np.random.default_rng(3).dirichlet([1, 1, 1], size=(len(fnear), 8))
        dense = np.einsum("nkj,njd->nkd", bary, V[F[fnear]]).reshape(-1, 3)          # a dense surface sampling: sparse vertices must not hide a bulge between them
        rel = dense - c
        h_ax = rel @ ax
        slab = np.abs(h_ax) < (h / 2000.0 + 0.008)
        pts = rel[slab]
        pa = np.arctan2(pts @ e2, pts @ e1)
        pr = np.linalg.norm(pts - np.outer(pts @ ax, ax), axis=1)
        if name == "neck":
            keep = pr < 0.085                                           # the neck only: the trapezius slope beyond 85 mm is not the neck
            pts, pa, pr = pts[keep], np.arctan2(pts[keep] @ e2, pts[keep] @ e1), pr[keep]
        for i in range(segs):
            a0 = 2 * np.pi * i / segs
            d = np.abs(np.angle(np.exp(1j * (pa - a0))))
            sel = d < np.pi / segs * 1.5
            lim = pr[sel]
            sec[i] = lim.max() if len(lim) else np.nan
        sec = np.where(np.isnan(sec), np.nanmean(sec), sec)
        # smooth the section a little so a muscle crease does not become a dent in the band
        sec = np.convolve(np.r_[sec[-3:], sec, sec[:3]], np.ones(5) / 5, mode="same")[3:-3]
        Vb, Fb = band(sec, c, ax, e1, e2, h / 1000.0, t / 1000.0, g / 1000.0, segs)
        cl = CL.signed_clearance(Vb, V, F) * 1000.0
        both = SI.census(np.vstack([V, Vb]), np.vstack([F, Fb + len(V)]))["crossing_pairs"] - SI.census(V, F)["crossing_pairs"]
        np.savez(out / f"{name}-band-v1.npz", V=Vb, F=Fb)
        rep[name] = {"triangles": int(len(Fb)), "height_mm": h, "thickness_mm": t, "gap_mm": g, "min_clearance_mm": round(float(cl.min()), 2), "crossings_with_body": int(both)}
        print(name, rep[name])
    (out / "bands.json").write_text(json.dumps(rep, indent=1), "utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:4])
