"""H3 (second attempt, kept): the torso|thighs and torso|tail bands relaxed tangentially over 30 rows x 150 iterations (the blend-band recipe does not apply on the welded assembly: it lands rings on the master and moved vertices 61-89 mm).
A join is kept only if its dihedral p95 drops, its max does not rise, no other join's p95 rises by > 0.5 deg and the body has no self-crossing (crossings are relaxed away with `resolve_crossings`).
python -m tools.phase.h3_relax <geom_dir> <out_dir>"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import assembly_join as AJ, c5_derive as D, self_intersection as SI  # noqa: E402
from factory.avatar.eye_aperture import resolve_crossings  # noqa: E402
from tools.c007_rev7_gates import master_source  # noqa: E402
from tools.phase import smooth_joins as SJ  # noqa: E402

N = AJ.N


def main(geom, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(Path(geom) / "asm-v5.npz")
    names = [str(n) for n in z["part_names"]]
    F = z["F"].reshape(-1, 3).astype(np.int64)
    V = z["V"].astype(float)
    vp = [set() for _ in range(len(V))]
    for f, k in zip(F, z["face_part"]):
        for v in f:
            vp[int(v)].add(int(k))
    asm = {"vertices": V, "faces": F, "face_part": z["face_part"], "part_names": names, "vertex_parts": vp}
    rows = AJ.join_rows(asm, declared_open={})
    nb = SJ._adjacency(F, len(V))
    fixed = np.zeros(len(V), bool)
    for lp in N.boundary_loops(F):
        fixed[np.asarray(lp, np.int64)] = True
    mv, mf = master_source()
    ss = D.SourceSurface(np.asarray(mv, float), np.asarray(mf, np.int64).reshape(-1, 3))
    log = {}
    cur = V
    for key in ("torso|thighs", "torso|tail"):
        jn = next(k for k in rows["joins"] if set(k.split("|")) == set(key.split("|")))
        b = {x: rows["joins"][jn][x] for x in ("dihedral_p95_deg", "dihedral_max_deg", "ring_face_ratio_max")}
        band = SJ.band_vertices(F, nb, rows["joins"][jn]["vertex_ids"], 30)
        Vt = SJ.relax(cur, F, nb, band, fixed, None, iterations=150, lam=0.5)
        cr0 = int(SI.census(Vt, F)["crossing_pairs"])
        protect = np.zeros(len(Vt), bool)
        Vt, rem, rounds = resolve_crossings(Vt, F, protect, rounds=60) if cr0 else (Vt, 0, 0)
        cand = {**asm, "vertices": Vt}
        rr = AJ.join_rows(cand, declared_open={})
        a = {x: rr["joins"][jn][x] for x in b}
        worse = [k for k, v in rows["joins"].items() if k != jn and rr["joins"][k]["dihedral_p95_deg"] > v["dihedral_p95_deg"] + 0.5]
        move = np.linalg.norm(Vt - cur, axis=1)
        mi = np.flatnonzero(move > 1e-6)
        dist = ss.closest(Vt[mi], k=32)[1] if len(mi) else np.zeros(1)
        keep = a["dihedral_p95_deg"] < b["dihedral_p95_deg"] and a["dihedral_max_deg"] <= b["dihedral_max_deg"] and not worse and rem == 0
        log[key] = {"before": b, "after": a, "others_worse": worse, "crossings_before_relax": cr0, "crossings_after": int(rem), "max_move_mm": float(move.max() * 1000), "median_move_mm": float(np.median(move[move > 1e-6]) * 1000) if (move > 1e-6).any() else 0.0,
                    "moved_vertices_distance_to_master_mm_p95": float(np.percentile(np.asarray(dist, float), 95) * 1000), "kept": bool(keep)}
        if keep:
            cur = Vt
            asm = cand
            rows = rr
    Vf = cur
    np.savez(out / "asm-v5.npz", V=Vf, F=F, face_part=z["face_part"], part_names=np.asarray(names))
    log["final_joins"] = {k: {x: v[x] for x in ("dihedral_p95_deg", "dihedral_max_deg", "ring_face_ratio_max")} for k, v in rows["joins"].items()}
    log["final_self_crossings"] = int(SI.census(Vf, F)["crossing_pairs"])
    (out / "h3.json").write_text(json.dumps(log, indent=1, default=float), "utf-8")
    print(json.dumps({k: v for k, v in log.items() if k != "final_joins"}, default=float))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
