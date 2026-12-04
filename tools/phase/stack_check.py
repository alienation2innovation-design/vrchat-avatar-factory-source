"""Whole-stack hard check of the ship assembly: the DECIMATED body against every garment/jewelry piece.  A piece built against the full-resolution body can meet the decimated surface where the decimation moved it (up to
the measured max deviation), so the pair is re-checked: crossings between pieces and the LOD body (hard: 0), the nearest distance from each piece to the LOD body (clearance), and piece-vs-piece crossings.
    python -m tools.phase.stack_check <lod_body.npz> <out.json> piece.npz=name ..."""
import json
import sys

import numpy as np

from factory.avatar import self_intersection as SI
from tools.phase.surface_distance import MeshDistance


def main(body, out, pieces):
    z = np.load(body)
    V, F = z["V"].astype(float), z["F"].astype(np.int64)
    md = MeshDistance(V, F, per_face=8)
    base = SI.census(V, F)["crossing_pairs"]
    rep = {"body_self_crossings": int(base), "pieces": {}}
    allV, allF = [V], [F]
    off = len(V)
    for spec in pieces:
        path, name = spec.split("=")
        p = np.load(path)
        v, f = p["V"].astype(float), p["F"].reshape(-1, 3).astype(np.int64)
        rng = np.random.default_rng(0)
        b = rng.dirichlet([1, 1, 1], size=(len(f), 2))
        samples = np.vstack([v, np.einsum("nkj,njd->nkd", b, v[f]).reshape(-1, 3)])
        d = md.distance(samples) * 1000.0
        own = SI.census(v, f)["crossing_pairs"]
        both = SI.census(np.vstack([V, v]), np.vstack([F, f + len(V)]))["crossing_pairs"] - base - own
        rep["pieces"][name] = {"triangles": int(len(f)), "min_distance_to_body_mm": round(float(d.min()), 2), "self_crossings": int(own), "crossings_with_body": int(both)}
        allV.append(v)
        allF.append(f + off)
        off += len(v)
    GV, GF = np.vstack(allV[1:]), np.vstack(allF[1:]) - len(V)
    own_sum = sum(p["self_crossings"] for p in rep["pieces"].values())
    rep["piece_vs_piece_crossings"] = int(SI.census(GV, GF)["crossing_pairs"] - own_sum)
    ok = all(p["crossings_with_body"] == 0 and p["self_crossings"] == 0 for p in rep["pieces"].values()) and rep["piece_vs_piece_crossings"] == 0
    rep["hard_ok"] = bool(ok)
    rep["min_distance_overall_mm"] = min(p["min_distance_to_body_mm"] for p in rep["pieces"].values())
    json.dump(rep, open(out, "w"), indent=1)
    print(json.dumps({"hard_ok": ok, "piece_vs_piece": rep["piece_vs_piece_crossings"], "min_distance_overall_mm": rep["min_distance_overall_mm"], "pieces": {k: (v["min_distance_to_body_mm"], v["crossings_with_body"]) for k, v in rep["pieces"].items()}}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
