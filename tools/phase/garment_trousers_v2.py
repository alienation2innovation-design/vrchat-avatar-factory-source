"""v5h I2: finish the shorts the judge asked for: proud waistband (25 mm, +2 mm), 1 mm grooves on the side seams and the inseams, a 3 mm hem roll.  Reads trousers-v1.npz, writes trousers-v2.npz + report.
python -m tools.phase.garment_trousers_v2 <geom_dir> <h1_dir> <out_dir>"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.phase import garment_shell as GS, clearance as CL  # noqa: E402
from tools.phase.garment_trousers import WAIST_Z, HEM_Z  # noqa: E402

BAND_H = 0.025
PROUD = 0.002
ROLL = 0.003
GROOVE_D = 0.001
GROOVE_W = 0.0022


def seam_polylines(S, F):
    """Side seams (extreme |x| per row, per side) and inseams (the vertices facing the other leg) as polylines of 3D points."""
    cen = S.mean(axis=0)
    nrm = CL.vertex_normals(S, F, smooth=2)
    lines = {}
    zs = np.arange(HEM_Z + 0.01, WAIST_Z - 0.03, 0.01)
    for side, sg in (("left", 1.0), ("right", -1.0)):
        side_pts, in_pts = [], []
        for z in zs:
            sel = np.flatnonzero((np.abs(S[:, 2] - z) < 0.006) & (sg * S[:, 0] > 0.0))
            if len(sel) < 4:
                continue
            i = sel[np.argmax(sg * S[sel, 0])]
            side_pts.append(S[i])
            if z < 0.93:                                                   # below the crotch the legs are separate: the inseam is the vertex facing the other leg
                j = sel[np.argmin(sg * S[sel, 0] + 0.0 * S[sel, 1])]
                in_pts.append(S[j])
        lines[f"side_{side}"] = np.array(side_pts)
        lines[f"inseam_{side}"] = np.array(in_pts)
    return lines


def dist_to_polyline(P, line):
    d = np.full(len(P), np.inf)
    for a, b in zip(line[:-1], line[1:]):
        ab = b - a
        t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        d = np.minimum(d, np.linalg.norm(P - (a + t[:, None] * ab), axis=1))
    return d


def main(geom, h1, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(Path(geom) / "asm-v5.npz")
    V, F = z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)
    t = np.load(Path(h1) / "trousers-v1.npz")
    S, Ft = t["V"].astype(float), t["F"].astype(np.int64)
    n = CL.vertex_normals(S, Ft, smooth=2)
    P = S.copy()
    # waistband: +2 mm over the top 25 mm, a 4 mm C1 ramp below it
    zt = S[:, 2] - (WAIST_Z - BAND_H)
    ramp = np.clip(zt / 0.004 + 1.0, 0.0, 1.0)
    ramp = ramp * ramp * (3 - 2 * ramp)
    P += (PROUD * ramp)[:, None] * n
    # a 1 mm groove where the band ends
    gd = np.abs(S[:, 2] - (WAIST_Z - BAND_H - 0.002))
    P -= (GROOVE_D * np.clip(1 - (gd / 0.0015) ** 2, 0, 1))[:, None] * n
    # hem roll: 3 mm bump over the last 8 mm
    th = np.clip((S[:, 2] - HEM_Z) / 0.008, 0, 1)
    P += (ROLL * np.sin(np.pi * np.clip(th, 0, 1)) * (th < 1.0))[:, None] * n
    # seams
    lines = seam_polylines(S, Ft)
    gcount = {}
    for name, ln in lines.items():
        if len(ln) < 2:
            continue
        d = dist_to_polyline(S, ln)
        w = np.clip(1 - (d / GROOVE_W) ** 2, 0, 1)
        P -= (GROOVE_D * w)[:, None] * n
        gcount[name] = int((w > 0).sum())
    bnd = GS.boundary_mask(Ft, len(P))
    rim = bnd & ((S[:, 2] < HEM_Z + 1e-4) | (S[:, 2] > WAIST_Z - 1e-4))
    P = GS.fair_boundary(P, Ft, rim, 30)                                 # a clean waist and hem edge
    P[rim & (S[:, 2] < HEM_Z + 1e-4), 2] = HEM_Z
    P[rim & (S[:, 2] > WAIST_Z - 1e-4), 2] = WAIST_Z
    P += 0.0003 * n                                                   # the grooves and the groove at the band edge cost up to 0.2 mm of clearance: lift the whole shell 0.3 mm
    P, hist = GS.repair(P, Ft, V, F, min_clearance_mm=2.3, rounds=15)
    rep = GS.verify(P, Ft, V, F)
    rep['repair_rounds'] = hist
    rep.update({"waistband": {"height_mm": BAND_H * 1000, "proud_mm": PROUD * 1000, "construction": "offset region of the shell with a C1 ramp and a 1 mm groove at its lower edge (not a separate loft)"}, "hem_roll_mm": ROLL * 1000,
                "seam_groove_mm": GROOVE_D * 1000, "seam_groove_vertices": gcount, "triangles": int(len(Ft)),
                "normal_bake": "NOT DONE: no garment bake path exists yet (BACKLOG); stitching is geometry only (1 mm grooves)"})
    np.savez(out / "trousers-v2.npz", V=P, F=Ft)
    (out / "trousers-v2.json").write_text(json.dumps(rep, indent=1), "utf-8")
    print(json.dumps(rep))


if __name__ == "__main__":
    main(*sys.argv[1:4])
