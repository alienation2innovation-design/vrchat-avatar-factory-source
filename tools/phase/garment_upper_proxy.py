"""H2: the smoothed tailoring proxy of the torso and arms (no upper garment exists in the Meshy design).  python -m tools.phase.garment_upper_proxy <geom_dir> <out_dir>"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.phase import garment_shell as GS  # noqa: E402
from tools.phase import clearance as CL  # noqa: E402


def loops(F):
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    key = np.sort(e, axis=1)
    u, inv, c = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    bnd = [tuple(e[i]) for i in range(len(e)) if c[inv[i]] == 1]
    nxt = dict(bnd)
    seen, out = set(), []
    for a in list(nxt):
        if a in seen:
            continue
        lp, x = [], a
        while x not in seen:
            seen.add(x)
            lp.append(x)
            x = nxt[x]
        out.append(lp)
    return out


def cap(S, F):
    S = [list(p) for p in S]
    Fn = [list(f) for f in F]
    for lp in loops(np.asarray(F)):
        c = np.mean([S[i] for i in lp], axis=0)
        S.append(list(c))
        ci = len(S) - 1
        for k in range(len(lp)):
            Fn.append([lp[k], lp[(k + 1) % len(lp)], ci])        # boundary edge (a->b) belongs to a face a,b,...; the cap uses the opposite direction below
    return np.asarray(S), np.asarray(Fn)


def main(geom, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(Path(geom) / "asm-v5.npz")
    V, F = z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)
    names = list(z["part_names"])
    fp = z["face_part"]
    cz = V[F][:, :, 2].mean(axis=1)
    sel = (np.isin(fp, [names.index(n) for n in ("neck-shoulders", "upper-arms", "forearms")])) | ((fp == names.index("torso")) & (cz > 1.04))
    P, Fs, used = GS.submesh(V, F, sel)
    Pd, Fd = GS.decimate(P, Fs, 18000)
    bm = GS.boundary_mask(Fd, len(Pd))
    Ps = GS.taubin(Pd, Fd, 60, hold=bm)
    S, d = GS.offset_shell(Ps, Fd, V, F, base_mm=3.0, min_clearance_mm=2.0, max_offset_mm=8.0)
    S, hist = GS.repair(S, Fd, V, F, min_clearance_mm=2.4)
    # cap the neck, waist and wrist openings so the proxy is watertight (cap triangles reversed so they face outward like the skin)
    S2, F2 = cap(S, Fd[:, ::-1] if False else Fd)
    # orientation: flip the caps if they duplicate a directed boundary edge
    nbody = len(Fd)
    dirs = {(int(a), int(b)) for f in Fd for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))}
    caps = F2[nbody:]
    if any((int(f[0]), int(f[1])) in dirs for f in caps):
        caps = caps[:, ::-1]
    F2 = np.vstack([Fd, caps])
    e = np.sort(np.vstack([F2[:, [0, 1]], F2[:, [1, 2]], F2[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    rep = GS.verify(S, Fd, V, F)                                  # the garment surface itself (the caps lie INSIDE the body volume, closing the openings for watertightness)
    from factory.avatar import self_intersection as SI
    rep['capped_self_crossings'] = int(SI.census(S2, F2)['crossing_pairs'])
    rep.update({"repair_rounds": hist, "triangles": int(len(F2)), "open_edges": int((c == 1).sum()), "non_manifold_edges": int((c > 2).sum()), "offset_mm": {"min": float(d.min() * 1000), "median": float(np.median(d) * 1000), "max": float(d.max() * 1000)},
                "smoothing": "Taubin 60 iterations, boundary held (navel creases, spine groove and armpit folds removed)", "source_parts": ["torso(z>1.04)", "neck-shoulders", "upper-arms", "forearms"],
                "design_note": "no upper garment exists in the Meshy design plates (bare torso); this is a tailoring proxy for later use"})
    np.savez(out / "upper-proxy-v1.npz", V=S2, F=F2)
    (out / "upper-proxy-v1.json").write_text(json.dumps(rep, indent=1), "utf-8")
    print(json.dumps(rep))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
