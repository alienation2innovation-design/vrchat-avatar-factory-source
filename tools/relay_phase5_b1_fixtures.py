"""Cut the REAL SUCC2 build-1 defects (an immutable must-fail fixture) into one small npz, with the local approved-source patches the preflight needs to replay them.

    python -m tools.relay_phase5_b1_fixtures --succ2 <succ2-carrier.glb> --out tests/fixtures/phase5_succ2_b1_defects.npz

Categories (each: the candidate faces as per-corner arrays, plus the source faces around their sample points):
  origin   the faces with a corner at (0,0,0)                              (the unresolved cluster position)
  web      the origin faces whose far corner lies at an arm / hip (|x| > 0.15): the 'arm to torso / hip web'
  band     the chest region around the horizontal seam at y 0.50            (the horizontal shard band)
  neck     the right neck / collar region with its open edges               (the torn boundary)
  seam     the non-origin faces over the 1.0 mm bound                       (the 91 over-limit seam faces)
  seamtwin a UV-seam vertex of the source with its duplicate wedges          (the nearest-vertex verifier artifact)"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory.qa import face_carrier_defects as D  # noqa: E402
from factory.qa import face_graft_checks as G  # noqa: E402
from factory.qa import face_preflight as PF  # noqa: E402
from tools import relay_fidelity_calibrate as C  # noqa: E402
from tools import relay_fidelity_successor as SU  # noqa: E402


def pack(d, name, P, F, uv, n, fm, ids):
    d[f"{name}_pos"] = P[F[ids]].astype(np.float64)              # (k,3,3) per-corner positions
    d[f"{name}_uv"] = uv[F[ids]].astype(np.float64)
    d[f"{name}_n"] = n[F[ids]].astype(np.float64)
    d[f"{name}_fm"] = fm[ids].astype(np.int32)


def source_patch(d, name, S, pos3, radius):
    """Source faces with a vertex within `radius` of any sample point of the given per-corner positions."""
    from scipy.spatial import cKDTree
    pts, _ = PF.sample_points(pos3.reshape(-1, 3), np.arange(len(pos3) * 3).reshape(-1, 3))
    cen = S.P[S.F_oriented].mean(axis=1)
    t = cKDTree(cen)
    near = set()
    for lst in t.query_ball_point(pts, radius):
        near.update(lst)
    sel = np.array(sorted(near), np.int64)
    keep = np.unique(S.F_oriented[sel]) if len(sel) else np.zeros(0, np.int64)
    remap = np.full(len(S.P), -1, np.int64)
    remap[keep] = np.arange(len(keep))
    d[f"{name}_srcP"], d[f"{name}_srcF"] = S.P[keep], remap[S.F_oriented[sel]] if len(sel) else np.zeros((0, 3), np.int64)
    d[f"{name}_srcN"], d[f"{name}_srcUV"] = S.N[keep], S.UV[keep]
    return int(len(sel))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--succ2", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    S = SU.load_surface()
    m = C.Model.load(a.succ2)
    P, F, uv, n, fm = m.P.astype(np.float64), m.F.astype(np.int64), m.U.astype(np.float64), m.Nn.astype(np.float64), m.FM
    corner = P[F]
    cen = corner.mean(axis=1)
    origin = (np.linalg.norm(corner, axis=2) < 1e-6).any(axis=1)
    d, meta = {}, {}
    ids = np.nonzero(origin)[0]
    pack(d, "origin", P, F, uv, n, fm, ids)
    meta["origin"] = {"faces": int(len(ids)), "source_faces": source_patch(d, "origin", S, d["origin_pos"], 0.004)}
    far_x = np.abs(corner[ids]).max(axis=1)[:, 0]
    web = ids[far_x > 0.15]
    pack(d, "web", P, F, uv, n, fm, web)
    meta["web"] = {"faces": int(len(web)), "source_faces": source_patch(d, "web", S, d["web_pos"], 0.004)}
    box = (np.array([-0.22, 0.47, 0.0]), np.array([0.22, 0.53, 0.18]))
    band = np.nonzero(D.in_box(cen, *box) & ~origin)[0]
    pack(d, "band", P, F, uv, n, fm, band)
    d["band_box"] = np.stack(box)
    meta["band"] = {"faces": int(len(band)), "source_faces": source_patch(d, "band", S, d["band_pos"], 0.004)}
    nbox = (np.array([-0.12, 0.64, -0.08]), np.array([-0.01, 0.74, 0.06]))
    neck = np.nonzero(D.in_box(cen, *nbox) & ~origin)[0]
    pack(d, "neck", P, F, uv, n, fm, neck)
    d["neck_box"] = np.stack(nbox)
    meta["neck"] = {"faces": int(len(neck)), "source_faces": source_patch(d, "neck", S, d["neck_pos"], 0.004)}
    srcm = (m.FM == int(m.FM.max())) & ~origin
    ids2 = np.nonzero(srcm)[0]
    dev = PF.sampled_deviation_mm(S, P, F, ids2)
    seam = ids2[dev > 1.0]
    pack(d, "seam", P, F, uv, n, fm, seam)
    meta["seam"] = {"faces": int(len(seam)), "max_dev_mm": float(dev.max()), "source_faces": source_patch(d, "seam", S, d["seam_pos"], 0.004)}
    wid = G.weld_ids(S.P)
    first = {}
    twin = None
    for v in range(len(S.P)):
        w = int(wid[v])
        if w in first and np.abs(S.UV[v] - S.UV[first[w]]).max() > 1e-4:
            twin = w
            break
        first.setdefault(w, v)
    verts = np.nonzero(wid == twin)[0]
    sf = np.nonzero(np.isin(S.F_oriented, verts).any(axis=1))[0]
    keep = np.unique(S.F_oriented[sf])
    remap = np.full(len(S.P), -1, np.int64)
    remap[keep] = np.arange(len(keep))
    d["seamtwin_P"], d["seamtwin_F"], d["seamtwin_UV"], d["seamtwin_N"] = S.P[keep], remap[S.F_oriented[sf]], S.UV[keep], S.N[keep]
    meta["seamtwin"] = {"duplicate_vertices_at_one_position": int(len(verts)), "faces": int(len(sf))}
    d["meta_json"] = np.array(json.dumps(meta, sort_keys=True))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **d)
    print(json.dumps({"fixtures": meta, "bytes": Path(a.out).stat().st_size}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
