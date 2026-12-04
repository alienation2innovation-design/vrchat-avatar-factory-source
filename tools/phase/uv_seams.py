"""Phase 5 seams, computed on the host.  The writer already seams every edge between two parts (the declared rings).  What a part with more than one ring or no ring structure needs on top of that
is a set of connecting cuts so each part unwraps as a disk:

* a part whose own boundary has k >= 2 rings gets k - 1 connecting paths (minimum spanning tree over the rings, shortest-path costs);
* the head and the hands (one ring each) get one relief cut from the ring to their far end;
* path cost = edge length x (1 + 6 x penalty^2); the penalty prefers the BACK midline (torso, neck, head, tail) or the INNER side (arms, forearms, thighs, lower legs, hands), so the seams sit where they are hidden.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as cg

BACK = ("torso", "neck-shoulders", "head", "tail")


def _loops_of_part(F, face_part, pi):
    from factory.avatar import neck_region as N
    sub = F[face_part == pi]
    used = np.unique(sub)
    remap = -np.ones(F.max() + 1, np.int64)
    remap[used] = np.arange(len(used))
    loops = N.boundary_loops(remap[sub])
    return used, [used[np.asarray(lp, np.int64)] for lp in loops]


def _vertex_normals(V, F):
    cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, F[:, k], cr)
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]


def part_seams(V, F, face_part, part_names):
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    fp = np.asarray(face_part)
    VN = _vertex_normals(V, F)
    edges = set()
    report = {}
    for pi, name in enumerate(part_names):
        sub = F[fp == pi]
        used, loops_all = _loops_of_part(F, fp, pi)
        e = np.vstack([sub[:, [0, 1]], sub[:, [1, 2]], sub[:, [2, 0]]])
        A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V),) * 2).tocsr()
        ncomp, lab = cg.connected_components(A + A.T, directed=False)
        comps = sorted({int(lab[v]) for v in used})
        report[name] = {"components": len(comps), "rings": len(loops_all), "paths": []}
        for c in comps:
            cv = used[lab[used] == c]
            loops = [lp for lp in loops_all if lab[lp[0]] == c]
            if name in BACK:
                pref = np.array([0.0, 1.0, 0.0])
            else:
                sgn = np.sign(V[cv][:, 0].mean()) or 1.0
                pref = np.array([-sgn, 0.0, -0.4])
                pref /= np.linalg.norm(pref)
            pen = np.zeros(len(V))
            pen[cv] = (1.0 - VN[cv] @ pref) / 2.0
            ce = e[lab[e[:, 0]] == c]
            ln = np.linalg.norm(V[ce[:, 0]] - V[ce[:, 1]], axis=1)
            w = ln * (1.0 + 6.0 * ((pen[ce[:, 0]] + pen[ce[:, 1]]) / 2.0) ** 2)
            G = sp.coo_matrix((w, (ce[:, 0], ce[:, 1])), shape=(len(V),) * 2).tocsr()
            G = G.maximum(G.T)

            def add_path(a_set, b_set):
                d, pred, _src = cg.dijkstra(G, indices=np.asarray(a_set, np.int64), min_only=True, return_predecessors=True)
                tgt = np.asarray(b_set, np.int64)
                j = int(tgt[np.argmin(d[tgt])])
                chain = [j]
                while pred[chain[-1]] >= 0:
                    chain.append(int(pred[chain[-1]]))
                for a, b in zip(chain[:-1], chain[1:]):
                    edges.add((min(a, b), max(a, b)))
                return float(d[j]), len(chain)
            if len(loops) >= 2:
                connected = [loops[0]]
                rest = list(range(1, len(loops)))
                while rest:
                    union = np.unique(np.concatenate(connected))
                    d, _p, _s = cg.dijkstra(G, indices=union, min_only=True, return_predecessors=True)
                    k = min(rest, key=lambda r: float(d[loops[r]].min()))
                    length, nv = add_path(union, loops[k])
                    report[name]["paths"].append({"component": c, "cost": round(length, 4), "vertices": nv})
                    connected.append(loops[k])
                    rest.remove(k)
            elif len(loops) == 1:
                far = cv[np.argmax(np.linalg.norm(V[cv] - V[loops[0]].mean(axis=0), axis=1))]
                length, nv = add_path(loops[0], [far])
                report[name]["paths"].append({"component": c, "relief_to_far_vertex": int(far), "cost": round(length, 4), "vertices": nv})
    arr = np.array(sorted(edges), np.int64).reshape(-1, 2)
    return arr, report
