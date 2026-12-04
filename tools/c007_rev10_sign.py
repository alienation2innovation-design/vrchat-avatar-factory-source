"""c007 rev 10 Z2 (read-only): is the nearest-face-normal sign of the sheet's field RIGHT?  Ground truth = the generalized winding
number of the sheet capped with a fan on every boundary loop (a closed surface), evaluated on grid nodes around the -t isosurface."""
from __future__ import annotations

import json
import pickle
import sys

import numpy as np

from factory.avatar import c007_seamless as C, c5_derive as D
from tools import c007_rev4c_plan as R
from tools.c007_rev7_orientation import jwrite

OUT = R.ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev10"


def capped(v, f):
    directed = {(int(a), int(b)) for a, b in np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])}
    boundary = [(a, b) for a, b in directed if (b, a) not in directed]
    loops = D.boundary_loops_tri(f)
    pts, faces = [v], [f]
    base = len(v)
    for lp in loops:
        c = v[np.asarray(lp)].mean(axis=0)
        pts.append(c[None, :])
        ids = set(lp)
        for a, b in boundary:
            if a in ids:
                faces.append(np.asarray([[b, a, base]], np.int64))
        base += 1
    return np.vstack(pts), np.vstack(faces)


def winding(points, v, f, chunk=150):
    tri = v[f]
    out = np.zeros(len(points))
    for s in range(0, len(points), chunk):
        p = points[s:s + chunk]
        a = tri[None, :, 0, :] - p[:, None, :]
        b = tri[None, :, 1, :] - p[:, None, :]
        c = tri[None, :, 2, :] - p[:, None, :]
        la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))
        num = np.einsum("ijk,ijk->ij", a, np.cross(b, c))
        den = la * lb * lc + np.einsum("ijk,ijk->ij", a, b) * lc + np.einsum("ijk,ijk->ij", b, c) * la + np.einsum("ijk,ijk->ij", c, a) * lb
        out[s:s + chunk] = 2.0 * np.arctan2(num, den).sum(axis=1) / (4.0 * np.pi)
    return out


def main() -> int:
    field = pickle.load(open(sys.argv[1], "rb"))
    ext, grid, t = field["extended"], field["grid"], field["t_m"]
    nf = int((~ext["extension_mask"]).sum())
    v, f = ext["vertices"], ext["faces"][:nf]
    cv, cf = capped(v[: int(f.max()) + 1], f)
    vals = grid["values"]
    sel = np.argwhere((vals < -t + 0.004) & (vals > -t - 0.004))
    rng = np.random.default_rng(10)
    sel = sel[rng.choice(len(sel), size=min(6000, len(sel)), replace=False)]
    pts = np.asarray(grid["origin"]) + sel * grid["spacing"]
    w = winding(pts, cv, cf)
    surface = D.SourceSurface(ext["vertices"], ext["faces"])
    _q, _d, nearest = surface.closest(pts, k=48)
    interior = ~ext["extension_mask"][np.asarray(nearest)]          # nodes whose nearest face is the sheet itself, not its extension
    truly_inside = w > 0.5
    ambiguous = (w > 0.2) & (w < 0.8)
    field_inside = vals[tuple(sel.T)] < 0
    agree = truly_inside == field_inside
    interior_agree = agree[interior]
    z = pts[:, 2]
    doc = {"schema": "af-c007-rev10-sign/1", "nodes": int(len(pts)), "winding_ambiguous": int(ambiguous.sum()),
           "field_inside_and_truly_inside": int((field_inside & truly_inside).sum()),
           "field_inside_but_outside": int((field_inside & ~truly_inside).sum()),
           "field_outside_but_inside": int((~field_inside & truly_inside).sum()),
           "agreement_fraction_all_nodes": float(agree.mean()),
           "interior_nodes_nearest_face_is_the_sheet": int(interior.sum()),
           "interior_sign_fraction": float(interior_agree.mean()),
           "interior_disagreeing_nodes": int((~interior_agree).sum()),
           "extension_nodes": int((~interior).sum()),
           "extension_nodes_reading_inside_beyond_the_cap": int((field_inside & ~truly_inside & ~interior).sum()),
           "interior_disagree_z_m": [round(float(x), 3) for x in np.percentile(z[interior & ~agree], [0, 50, 100])] if (interior & ~agree).any() else None,
           "all_z_percentiles_m": [round(float(x), 3) for x in np.percentile(z, [0, 25, 50, 75, 100])],
           "note": "nodes within 4 mm of the -t isosurface of the unblurred field; ground truth = winding number of the capped sheet"}
    jwrite(OUT / "Z2-sign-vs-winding-number.json", doc)
    print(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
