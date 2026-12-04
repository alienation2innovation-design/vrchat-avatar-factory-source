"""H3: one blend-band attempt per remaining join on the body of record (torso|thighs, torso|tail): 30 mm C1 blend of the vertices before the ring out to the master surface.  Keep only if the join's dihedral p95 drops
and its max does not rise, no other join gets worse and nothing self-crosses; else revert and log the numbers.   python -m tools.phase.h3_joins <geom_dir> <out_npz> <out_json>"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import assembly_join as AJ, blend_band as BB, c5_derive as D, self_intersection as SI  # noqa: E402
from tools.c007_rev7_gates import master_source  # noqa: E402


def main(geom, out_npz, out_json):
    z = np.load(Path(geom) / "asm-v5.npz")
    names = [str(n) for n in z["part_names"]]
    Fz = z["F"].reshape(-1, 3).astype(np.int64)
    vp = [set() for _ in range(len(z["V"]))]
    for f, k in zip(Fz, z["face_part"]):
        for v in f:
            vp[int(v)].add(int(k))
    asm = {"vertices": z["V"].astype(float), "faces": Fz, "face_part": z["face_part"], "part_names": names, "vertex_parts": vp}
    mv, mf = master_source()
    ss = D.SourceSurface(np.asarray(mv, float), np.asarray(mf, np.int64).reshape(-1, 3))
    rows = AJ.join_rows(asm, declared_open={})
    log = {}
    for key in ("torso|thighs", "torso|tail"):
        jn = next(k for k in rows["joins"] if set(k.split("|")) == set(key.split("|")))
        before = {x: rows["joins"][jn][x] for x in ("dihedral_p95_deg", "dihedral_max_deg", "ring_face_ratio_max")}
        others_b = {k: (v["dihedral_p95_deg"], v["dihedral_max_deg"]) for k, v in rows["joins"].items() if k != jn}
        ring = np.asarray(rows["joins"][jn]["vertex_ids"], np.int64)
        best = None
        for band in (0.030, 0.020):
            r = BB.apply_blend_band(asm["vertices"], asm["faces"], {"ring": ring}, ss, ["ring"], band_m=band, nonplanar=("ring",))
            cand = {**asm, "vertices": r["vertices"]}
            rr = AJ.join_rows(cand, declared_open={})
            after = {x: rr["joins"][jn][x] for x in ("dihedral_p95_deg", "dihedral_max_deg", "ring_face_ratio_max")}
            others_a = {k: (v["dihedral_p95_deg"], v["dihedral_max_deg"]) for k, v in rr["joins"].items() if k != jn}
            worse = [k for k in others_b if others_a[k][0] > others_b[k][0] + 0.5]
            crossings = SI.census(cand["vertices"], cand["faces"])["crossing_pairs"]
            keep = after["dihedral_p95_deg"] < before["dihedral_p95_deg"] and after["dihedral_max_deg"] <= before["dihedral_max_deg"] and not worse and crossings == 0
            log.setdefault(key, []).append({"band_mm": band * 1000, "before": before, "after": after, "others_worse": worse, "self_crossings": int(crossings), "max_move_mm": r["report"]["max_move_mm"], "kept": bool(keep)})
            if keep:
                best = (cand, rr)
                break
        if best:
            asm, rows = best
    np.savez(out_npz, V=asm["vertices"], F=asm["faces"], face_part=asm["face_part"], part_names=np.asarray(names))
    log["final_joins"] = {k: {x: v[x] for x in ("dihedral_p95_deg", "dihedral_max_deg", "ring_face_ratio_max")} for k, v in rows["joins"].items()}
    Path(out_json).write_text(json.dumps(log, indent=1, default=float), "utf-8")
    print(json.dumps({k: v for k, v in log.items() if k != "final_joins"}, default=float)[:2500])


if __name__ == "__main__":
    main(*sys.argv[1:4])
