"""Ship fix: the waistband as a ROLLED RING BAND (the j5_bands profile) lofted over the harem shell's own waist section, replacing the decimation-edged plate (ragged top and bottom edge in the renders).  The band's inner surface sits `gap_mm`
outside the shell section measured per azimuth; checked against the shell and the body (hard: 0 crossings, clearance >= 2 mm to the body).
    python -m tools.phase.waist_band <geom_dir> <harem-k1.npz> <out.npz>"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import self_intersection as SI  # noqa: E402
from tools.phase import clearance as CL  # noqa: E402
from tools.phase.j5_bands import band  # noqa: E402


def main(geom, shell, out, z0=1.022, height_mm=42.0, thick_mm=4.0, gap_mm=3.0, segs=72):
    z = np.load(Path(geom) / "asm-v5.npz")
    V, F = z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)
    t = np.load(shell)
    S, Fs = t["V"], t["F"]
    b = np.random.default_rng(0).dirichlet([1, 1, 1], size=(len(Fs), 6))
    D = np.einsum("nkj,njd->nkd", b, S[Fs]).reshape(-1, 3)          # dense surface sampling: face centres bulge past the vertices
    m = np.abs(D[:, 2] - z0) < (height_mm / 2000.0 + 0.008)
    c = np.array([0.0, D[m][:, 1].mean(), z0])
    ax, e1, e2 = np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    P = D[m] - c
    ang = np.arctan2(P[:, 1], P[:, 0])
    rad = np.linalg.norm(P[:, :2], axis=1)
    sec = np.zeros(segs)
    for i in range(segs):
        a0 = 2 * np.pi * i / segs
        d = np.abs(np.angle(np.exp(1j * (ang - a0))))
        sel = d < np.pi / segs * 1.6
        sec[i] = rad[sel].max() if sel.any() else np.nan
    sec = np.where(np.isnan(sec), np.nanmean(sec), sec)
    sec = np.convolve(np.r_[sec[-4:], sec, sec[:4]], np.ones(7) / 7, mode="same")[4:-4]
    Vb, Fb = band(sec, c, ax, e1, e2, height_mm / 1000.0, thick_mm / 1000.0, gap_mm / 1000.0, segs)
    cl = CL.signed_clearance(Vb, V, F) * 1000.0
    base = SI.census(V, F)["crossing_pairs"]
    vs_body = SI.census(np.vstack([V, Vb]), np.vstack([F, Fb + len(V)]))["crossing_pairs"] - base - SI.census(Vb, Fb)["crossing_pairs"]
    vs_shell = SI.census(np.vstack([S, Vb]), np.vstack([Fs, Fb + len(S)]))["crossing_pairs"] - SI.census(S, Fs)["crossing_pairs"] - SI.census(Vb, Fb)["crossing_pairs"]
    r = {"triangles": int(len(Fb)), "clearance_min_mm": round(float(cl.min()), 2), "self_crossings": int(SI.census(Vb, Fb)["crossing_pairs"]), "crossings_with_body": int(vs_body), "crossings_with_shell": int(vs_shell)}
    r["hard_ok"] = bool(r["clearance_min_mm"] >= 2.0 and r["self_crossings"] == 0 and r["crossings_with_body"] == 0 and r["crossings_with_shell"] == 0)
    np.savez(out, V=Vb, F=Fb)
    print(json.dumps(r))
    return r


if __name__ == "__main__":
    main(*sys.argv[1:4])
