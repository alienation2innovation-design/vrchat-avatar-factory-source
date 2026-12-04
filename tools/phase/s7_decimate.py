"""S7: feature-protected decimation of the body in UV-split space.  The body is split along its UV seams (a vertex is one (position, uv) pair), so every UV island is its own mesh whose boundary IS the seam; the quadric edge
collapse runs with the boundary preserved (seam and part-ring vertices never move, so the two sides of a seam keep identical positions: no cracks, no UV smear) and with collapses onto existing vertices (optimalplacement off, so
every surviving vertex keeps its original UV).  The result is welded back along identical (position) pairs.

    python -m tools.phase.s7_decimate <body-full.npz> <target_faces> <out.npz>
"""
from __future__ import annotations

import sys

import numpy as np


def split_by_uv(V, F, FUV, tol=1e-6):
    key = np.concatenate([np.repeat(F.reshape(-1, 1), 1, 1), np.round(FUV.reshape(-1, 2) / tol).astype(np.int64)], axis=1) if False else None
    vi = F.reshape(-1)
    uvq = np.round(FUV.reshape(-1, 2) / tol).astype(np.int64)
    k = np.concatenate([vi[:, None], uvq], axis=1)
    uk, first, inv = np.unique(k, axis=0, return_index=True, return_inverse=True)
    Vs = V[uk[:, 0]]
    UVs = FUV.reshape(-1, 2)[first]
    Fs = inv.reshape(-1, 3)
    return Vs, Fs, UVs, uk[:, 0]


REGION_FACES = {"head": 7500, "hand-left": 2000, "hand-right": 2000, "lower-legs": 10200, "neck-shoulders": 8300, "torso": 6800, "thighs": 3200, "upper-arms": 1600, "forearms": 2600, "tail": 2600}


def _one(Vs, Fs, UVs, target, boundary_weight):
    import pymeshlab
    used = np.unique(Fs)
    mp = -np.ones(len(Vs), np.int64)
    mp[used] = np.arange(len(used))
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=Vs[used].astype(float), face_matrix=mp[Fs].astype(np.int32), v_scalar_array=used.astype(float)))
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(target), preserveboundary=True, boundaryweight=boundary_weight, preservenormal=True, optimalplacement=False, planarquadric=True, qualitythr=0.5)
    m = ms.current_mesh()
    Vd, Fd = m.vertex_matrix(), m.face_matrix()
    ident = np.rint(m.vertex_scalar_array()).astype(np.int64)         # the surviving vertex's own split-space id (collapses onto existing vertices keep the attribute): identity, not nearest position (seam duplicates share positions)
    assert np.abs(Vd - Vs[ident]).max() < 1e-7, "decimation moved a vertex"
    return Fd, ident


def decimate(V, F, FUV, target=None, budget=None, face_part=None, boundary_weight=100.0):
    """Per-part decimation (budget = {part: faces}).  Part boundaries (the ring seams) and UV seams are boundaries of the split submeshes and stay fixed; returns split-space vertices/faces/uvs."""
    Vs, Fs, UVs, src = split_by_uv(V, F, FUV)
    # a split-space face keeps its part from the original face order (np.unique preserved the corner order, so face i of F is face i of Fs)
    out_F, out_src_split = [], []
    parts = sorted(set(face_part))
    keep_F = []
    for p in parts:
        sel = np.flatnonzero(face_part == p)
        tgt = (budget or {}).get(p, max(200, int(len(sel) * target / len(F)))) if budget else max(200, int(len(sel) * target / len(F)))
        tgt = min(tgt, len(sel))
        Fd, srcs = _one(Vs, Fs[sel], UVs, tgt, boundary_weight)
        keep_F.append(srcs[Fd])
    Fsplit = np.vstack(keep_F)
    used = np.unique(Fsplit)
    mp = -np.ones(len(Vs), np.int64)
    mp[used] = np.arange(len(used))
    return Vs[used], mp[Fsplit], UVs[used], src[used], used


def weld(Vd, Fd, UVd, src_vertex):
    """Vertices of the split mesh that share a SOURCE vertex are one vertex again (UV stays per corner)."""
    uniq, inv = np.unique(src_vertex, return_inverse=True)
    return Vd[np.unique(inv, return_index=True)[1]], inv[Fd], UVd[Fd], uniq


def decimate3d(V, F, face_part, budget, boundary_weight=100.0, optimal=True):
    """Per-part quadric decimation on the WELDED mesh (the body is re-unwrapped afterwards, so the old UVs are not constraints).  Part boundaries are preserved; collapses use optimal placement.  Returns V, F, part per face."""
    import pymeshlab
    outV, outF, outP = [], [], []
    base = 0
    for p in sorted(set(face_part)):
        sel = np.flatnonzero(face_part == p)
        used = np.unique(F[sel])
        mp = -np.ones(len(V), np.int64)
        mp[used] = np.arange(len(used))
        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(vertex_matrix=V[used].astype(float), face_matrix=mp[F[sel]].astype(np.int32)))
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(min(budget.get(p, 400), len(sel))), preserveboundary=True, boundaryweight=boundary_weight, preservenormal=True, optimalplacement=optimal, planarquadric=True, qualitythr=0.5)
        m = ms.current_mesh()
        outV.append(m.vertex_matrix())
        outF.append(m.face_matrix() + base)
        outP += [p] * m.face_number()
        base += m.vertex_number()
    Vc, Fc = np.vstack(outV), np.vstack(outF)
    # weld the shared part-boundary vertices (preserved boundaries keep identical positions)
    key = np.round(Vc * 1e7).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    Fw, Pw = inv.ravel()[Fc], np.array(outP)
    # coincident duplicate triangles (same vertex set twice: a zero-thickness double face where two preserved part boundaries meet) are removed; they are the non-manifold edges
    key = np.sort(Fw, axis=1)
    _, ginv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    dup = cnt[ginv.ravel()] > 1
    return Vc[first], Fw[~dup], Pw[~dup]


BUDGET_SCALE = 0.75     # measured: chamfer p90 0.230 / 0.488 mm at this scale (frozen limit 0.55), 35,086 faces


def main3d(full, out):
    z = np.load(full)
    V, F = z["V"].astype(float), z["F"].astype(np.int64)
    parts = list(z["parts"])
    pmask = z["part_mask"]
    fpart = np.array([parts[i] for i in pmask[F].sum(axis=1).argmax(axis=1)])
    Vd, Fd, Pd = decimate3d(V, F, fpart, {k: int(v * BUDGET_SCALE) for k, v in REGION_FACES.items()})
    # vertex part mask from the faces that use each vertex (a ring vertex belongs to both parts)
    pm = np.zeros((len(Vd), len(parts)), bool)
    for pi, name in enumerate(parts):
        pm[np.unique(Fd[Pd == name]), pi] = True
    np.savez(out, V=Vd, F=Fd, parts=z["parts"], part_mask=pm, face_part=Pd)
    print("faces", len(Fd), "verts", len(Vd))
    return Vd, Fd


def main(full, target, out):
    z = np.load(full)
    V, F, FUV = z["V"].astype(float), z["F"].astype(np.int64), z["FUV"]
    pm = z["part_mask"]
    parts = list(z["parts"])
    fpart = np.array([parts[i] for i in pm[F].sum(axis=1).argmax(axis=1)])
    Vd, Fd, UVd, src, nn = decimate(V, F, FUV, target=target, budget=REGION_FACES, face_part=fpart)
    Vw, Fw, FUVw, orig = weld(Vd, Fd, UVd, src)
    np.savez(out, V=Vw, F=Fw, FUV=FUVw, source_vertex=orig, parts=z["parts"], part_mask=z["part_mask"][orig])
    print("faces", len(Fw), "verts", len(Vw), "split-space faces", len(Fd))
    return Vw, Fw


if __name__ == "__main__":
    if sys.argv[1] == "3d":
        main3d(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
