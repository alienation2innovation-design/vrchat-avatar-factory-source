"""H1: trousers (the plates' black shorts) as a shell over the body of record.  python -m tools.phase.garment_trousers <geom_dir> <out_dir>"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.phase import garment_shell as GS  # noqa: E402

WAIST_Z, HEM_Z = 1.045, 0.728            # measured on the four Meshy plates (dark pixels): waist 1.037-1.055 m, hem 0.722-0.750 m; see manifest


def main(geom, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(Path(geom) / "asm-v5.npz")
    V, F = z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)
    names = list(z["part_names"])
    fp = z["face_part"]
    cz = V[F][:, :, 2].mean(axis=1)
    want = [names.index(n) for n in ("torso", "thighs")]
    sel = np.isin(fp, want) & (cz > HEM_Z) & (cz < WAIST_Z)
    # the tail passes through the garment: cut a clean round hole 12 mm clear of the tail surface around its axis
    tv = np.unique(F[fp == names.index("tail")])
    A, Bp = np.array([-0.0016, 0.181, 0.863]), np.array([-0.0010, 0.216, 0.801])
    ax = (Bp - A) / np.linalg.norm(Bp - A)
    cen = V[F].mean(axis=1)
    t = np.clip((cen - A) @ ax, -0.2, 0.4)
    dist = np.linalg.norm(cen - (A + t[:, None] * ax), axis=1)
    sel &= ~((dist < 0.044) & (cen[:, 1] > 0.1))
    P, Fs, used = GS.submesh(V, F, sel)
    tri0 = len(Fs)
    Pd, Fd = GS.decimate(P, Fs, 11000)
    bmd = GS.boundary_mask(Fd, len(Pd))
    Pd[bmd & (Pd[:, 2] > WAIST_Z - 0.006), 2] = WAIST_Z
    Pd[bmd & (Pd[:, 2] < HEM_Z + 0.006), 2] = HEM_Z
    plane = bmd & ((Pd[:, 2] > WAIST_Z - 1e-4) | (Pd[:, 2] < HEM_Z + 1e-4))
    Pd = GS.fair_boundary(Pd, Fd, bmd & ~plane, 25) if hasattr(GS, 'fair_boundary') else Pd
    Ps = GS.taubin(Pd, Fd, 20, hold=plane)         # the tail-hole rim is free to relax into a smooth round edge
    S, d = GS.offset_shell(Ps, Fd, V, F, base_mm=4.0, min_clearance_mm=2.0, max_offset_mm=8.0)
    rep = GS.verify(S, Fd, V, F)
    rep.update({"proxy_triangles_before": int(tri0), "triangles": int(len(Fd)), "offset_mm": {"min": float(d.min() * 1000), "median": float(np.median(d) * 1000), "max": float(d.max() * 1000)},
                "waist_z_m": WAIST_Z, "hem_z_m": HEM_Z, "source_parts": ["torso", "thighs"]})
    np.savez(out / "trousers-v1.npz", V=S, F=Fd)
    (out / "trousers-v1.json").write_text(json.dumps(rep, indent=1), "utf-8")
    print(json.dumps(rep))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
