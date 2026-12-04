"""v5h I3: one rule for the backlog defects.  source_defect nomination on the body of record, windowed to the three defects the judge keeps naming (ear-base lumps, tail-root flange, thigh ledge); for each nominated cluster the pinned-edge
removal is applied ONCE and kept only if the positive protrusion within 15 mm of the cluster drops by >= 50 % and the pinned vertices move 0.000 mm; otherwise reverted and the numbers logged.
python -m tools.phase.i3_defects <geom_dir> <out_dir>"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import source_defect as SD, self_intersection as SI  # noqa: E402

WINDOWS = {"ear-base lumps": lambda c: abs(c[0]) > 0.085 and 1.56 < c[2] < 1.72,
           "tail-root flange": lambda c: abs(c[0]) < 0.07 and c[1] > 0.10 and 0.80 < c[2] < 1.08,
           "thigh ledge": lambda c: abs(c[0]) < 0.30 and -0.15 < c[1] < 0.15 and 0.90 < c[2] < 1.06}


def local_metric(V, F, centre, radius=0.06):
    idx = np.flatnonzero(np.linalg.norm(V - centre, axis=1) < radius)
    mp = -np.ones(len(V), np.int64)
    mp[idx] = np.arange(len(idx))
    Fl = F[(mp[F] >= 0).all(axis=1)]
    Fl = mp[Fl]
    h = SD.protrusion_height_mm(V[idx], Fl)
    near = np.linalg.norm(V[idx] - centre, axis=1) < 0.015
    return float(max(h[near].max(), 0.0)) if near.any() else 0.0


def main(geom, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(Path(geom) / "asm-v5.npz")
    V, F = z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)
    cl = SD.detect(V, F, height_mm=1.5)
    rows = []
    W = V.copy()
    for name, win in WINDOWS.items():
        cands = sorted([c for c in cl if win(np.asarray(c["centre"]))], key=lambda c: -c["height_mm"])[:4]
        if not cands:
            rows.append({"defect": name, "nominated": 0})
            continue
        for c in cands:
            ctr = np.asarray(c["centre"])
            before = local_metric(W, F, ctr)
            Vn, free, pin, rep = SD.remove_bulb(W, F, [ctr.tolist()], patch_m=0.010)
            after = local_metric(Vn, F, ctr)
            cross = int(SI.census(Vn, F)["crossing_pairs"]) if after < before else -1
            keep = before > 0 and after <= 0.5 * before and rep["pinned_max_displacement_mm"] == 0.0 and cross == 0
            rows.append({"defect": name, "centre_m": [round(float(x), 4) for x in ctr], "nominated_height_mm": round(c["height_mm"], 2), "positive_before_mm": round(before, 2), "positive_after_mm": round(after, 2),
                         "pinned_vertices": rep["pinned_vertices"], "pinned_move_mm": rep["pinned_max_displacement_mm"], "self_crossings": cross, "kept": bool(keep)})
            if keep:
                W = Vn
    np.savez(out / "asm-v5.npz", V=W, F=F, face_part=z["face_part"], part_names=z["part_names"])
    (out / "i3.json").write_text(json.dumps({"rows": rows, "final_self_crossings": int(SI.census(W, F)["crossing_pairs"])}, indent=1), "utf-8")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
