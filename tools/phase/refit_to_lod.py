"""Re-fit garment and jewelry pieces to the DECIMATED body: pieces were built against the 133k body, the ship body is the 35k decimation (up to ~3.7 mm off), so any piece nearer than the floor is pushed out until it clears
(relaxation repair for the shell, then the straight outward floor).  Writes refit npz files and a report.
    python -m tools.phase.refit_to_lod <lod_body.npz> <out_dir> piece.npz=name[:shell] ..."""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.phase import clearance as CL, garment_billow as GB, garment_shell as GS  # noqa: E402


def exact_floor(v, f, V, F, min_mm=2.4, rounds=60):
    """Exact-surface floor: the vertex / edge-midpoint / face-centre samples of the piece are measured point-to-triangle against the body (MeshDistance); every face whose sample is under `min_mm` pushes its three vertices
    outward along the piece's own normals by the deficit.  (The vertex-and-centroid `signed_clearance` the K1 stage used read 2.60 mm where the exact distance of a rolled hem to the ankle was 0.23 mm.)"""
    from tools.phase.surface_distance import MeshDistance
    md = MeshDistance(V, F, per_face=8)
    v = v.copy()
    for r in range(rounds):
        tri = v[f]
        samples = np.vstack([v, tri.mean(axis=1), (tri[:, 0] + tri[:, 1]) / 2, (tri[:, 1] + tri[:, 2]) / 2, (tri[:, 2] + tri[:, 0]) / 2])
        d = md.distance(samples) * 1000.0
        nf, nv = len(f), len(v)
        dv = d[:nv].copy()
        for k, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
            pass
        face_d = np.minimum.reduce([d[nv:nv + nf], d[nv + nf:nv + 2 * nf], d[nv + 2 * nf:nv + 3 * nf], d[nv + 3 * nf:]])
        low_f = np.flatnonzero(face_d < min_mm - 0.2)
        low_v = np.flatnonzero(dv < min_mm - 0.2)
        if not len(low_f) and not len(low_v):
            break
        n = CL.vertex_normals(v, f, smooth=2)
        push = np.zeros(nv)
        np.maximum.at(push, f[low_f].ravel(), np.repeat(min_mm + 0.4 - face_d[low_f], 3))
        push[low_v] = np.maximum(push[low_v], min_mm + 0.4 - dv[low_v])
        v += n * (push / 1000.0)[:, None]
    return v


def main(body, out, specs, floor_mm=2.4):
    z = np.load(body)
    V, F = z["V"].astype(float), z["F"].astype(np.int64)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rep = {}
    for sp in specs:
        path, name = sp.split("=")
        shell = name.endswith(":shell")
        rigid = name.endswith(":rigid")
        name = name.replace(":shell", "").replace(":rigid", "")
        p = np.load(path)
        v, f = p["V"].astype(float), p["F"].reshape(-1, 3).astype(np.int64)
        before = float((CL.signed_clearance(v, V, F) * 1000).min())
        if rigid:                                                  # a tiny piece (the forehead gem): slide it along the direction away from the nearest body point
            from scipy.spatial import cKDTree
            from tools.phase.surface_distance import MeshDistance
            md = MeshDistance(V, F, per_face=12)
            c = v.mean(axis=0)
            _, i = md.tree.query(c)
            away = c - md.S[i]
            away /= np.linalg.norm(away)
            for _ in range(20):
                dmin = float(md.distance(v).min() * 1000)
                if dmin >= floor_mm:
                    break
                v = v + away * ((floor_mm + 0.3 - dmin) / 1000.0)
        elif shell:
            v, _ = GS.repair(v, f, V, F, min_clearance_mm=floor_mm, rounds=30)
        if not rigid:
            v = exact_floor(v, f, V, F, min_mm=floor_mm)
        after = float((CL.signed_clearance(v, V, F) * 1000).min())
        np.savez(out / f"{name}.npz", V=v, F=f)
        rep[name] = {"min_clearance_before_mm": round(before, 2), "min_clearance_after_mm": round(after, 2)}
        print(name, rep[name], flush=True)
    (out / "refit.json").write_text(json.dumps(rep, indent=1), "utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
