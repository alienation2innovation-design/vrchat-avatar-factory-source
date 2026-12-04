"""Cut the REAL SUCC1 wrist and pants defects (Gary and Codex whole-avatar inspection) into one small npz, with the local approved-source patches and the foreign-colour samples that decided them.

    python -m tools.relay_phase5_succ1_fixtures --succ1 <glb> --out tests/fixtures/phase5_succ1_wrist_pants_defects.npz

Categories: wrist_left, wrist_right (a 12 cm cube around each cuff landmark, complete adjacency), pants_left, pants_right and crotch (the 6 cm cube with the most defects among the thigh / knee / lower-leg / crotch faces).
Every category stores the candidate faces as per-corner arrays, the source faces around their samples and the per-sample colour errors (primary + neighbourhood) of the foreign-colour rule."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory.qa import face_carrier_defects as D  # noqa: E402
from factory.qa import face_preflight as PF  # noqa: E402
from tools import relay_fidelity_graft as GR  # noqa: E402
from tools import relay_fidelity_successor as SU  # noqa: E402
from tools import relay_phase5_b1_fixtures as B1  # noqa: E402
from tools import relay_whole_avatar_census as CEN  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--succ1", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    S = SU.load_surface()
    car = GR.Carrier(a.succ1)
    P, F = car.P.astype(np.float64), car.F.astype(np.int64)
    uv, n, fm = car.UV.astype(np.float64), car.N.astype(np.float64), car.group.astype(np.int32)
    cen = P[F].mean(axis=1)
    reg = np.array(CEN.region_of(cen), object)
    d, meta = {}, {}
    boxes = {}
    for side, sx in (("left", 1.0), ("right", -1.0)):
        c = np.array([sx * 0.42, 0.155, 0.0])
        boxes[f"wrist_{side}"] = (c - 0.06, c + 0.06)
    pants_reg = np.isin(reg, [r for r in set(reg) if r.split("_")[0] in ("thigh", "knee", "lower") or r == "crotch"])
    ids = np.nonzero(pants_reg)[0]
    dev = PF.sampled_deviation_mm(S, P, F, ids)
    col = GR.bake_corruption(S, car, ids)
    score = np.zeros(len(F))
    score[ids] = (dev > PF.DEV_MM).astype(float) + col["face_flags"].astype(float)
    for name, (lo_x, hi_x) in (("pants_left", (0.02, 0.25)), ("pants_right", (-0.25, -0.02)), ("crotch", (-0.09, 0.09))):
        sel = ids[(cen[ids, 0] >= lo_x) & (cen[ids, 0] <= hi_x) & (score[ids] > 0)]
        if not len(sel):
            continue
        cell = np.floor(cen[sel] / 0.06).astype(np.int64)
        keys, inv = np.unique(cell, axis=0, return_inverse=True)
        best = keys[np.argmax(np.bincount(inv.reshape(-1)))]
        lo = best * 0.06
        boxes[name] = (lo, lo + 0.06)
    for name, (lo, hi) in boxes.items():
        fid = np.nonzero(D.in_box(cen, lo, hi))[0]
        d[f"{name}_pos"], d[f"{name}_uv"], d[f"{name}_n"], d[f"{name}_fm"] = P[F[fid]], uv[F[fid]], n[F[fid]], fm[fid]
        d[f"{name}_box"] = np.stack([lo, hi])
        nsrc = B1.source_patch(d, name, S, d[f"{name}_pos"], 0.004)
        r = GR.bake_corruption(S, car, fid)
        d[f"{name}_err_primary"], d[f"{name}_err_neighbours"], d[f"{name}_bad_err"] = r["err_primary_over"], r["err_neighbours_over"], np.array(r["bad_err"])
        d[f"{name}_expected_corrupt_samples"] = np.array(r["corrupt_samples"])
        dv = PF.sampled_deviation_mm(S, P, F, fid)
        meta[name] = {"box_lo": np.round(lo, 4).tolist(), "box_hi": np.round(hi, 4).tolist(), "faces": int(len(fid)), "source_faces": nsrc, "faces_over_1mm": int((dv > 1.0).sum()), "corrupt_faces": int(r["face_flags"].sum()),
                      "corrupt_samples": r["corrupt_samples"]}
    d["meta_json"] = np.array(json.dumps(meta, sort_keys=True))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **d)
    print(json.dumps({"fixtures": meta, "bytes": Path(a.out).stat().st_size}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
