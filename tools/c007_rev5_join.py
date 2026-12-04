"""c007 rev 5 D1 follow-up (host-side, read-only): WHY does the join fold under M2 but not in the raw path?

Per cloth join row j (0 = B, the loft end), compare the M2 sheet with the raw offset sheet, and measure the fold
angle at B between the loft's arriving direction and the cloth's leaving direction in each pipeline.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from factory.avatar import c007_seamless as C
from factory.avatar import c5_derive as D
from tools import c007_rev4c_plan as R
from tools.c007_rev5_diagnose import OUT, jwrite


def stats(x):
    x = np.asarray(x, float)
    return {"mean": round(float(x.mean()), 3), "p95": round(float(np.percentile(x, 95)), 3), "max": round(float(x.max()), 3)}


def main() -> int:
    prepared = R._prepare_loops()
    cloth_v = np.asarray(prepared["cut"]["cloth"]["vertices"], float)
    cloth_f = np.asarray(prepared["cut"]["cloth"]["faces"], np.int64)
    loop = prepared["cut"]["cloth"]["hem_loop"]
    remaining = [lp for lp in D.boundary_loops_tri(cloth_f) if set(lp) != set(loop)]
    hip_loops = sorted(remaining, key=lambda lp: float(cloth_v[np.asarray(lp), 2].mean()))[:2]
    t = float(prepared["gap"]["signed_mean_mm"])
    m8 = C.smooth_then_offset_cloth_sheet(cloth_v, cloth_f, hem_loop=loop, hip_loops=hip_loops, t_mean_mm=t,
                                          iterations=200, allow_irregular_taubin=True, feather_rings=3, radial_only=True)
    raw = np.asarray(prepared["offset"]["vertices"], float)
    sm = np.asarray(m8["vertices"], float)
    out = {"t_mean_mm_used_by_M2": t, "raw_offset_t_mm": prepared["offset"].get("report", {}).get("t_mm") or prepared["offset"].get("t_mm"),
           "offset_keys": [k for k in prepared["offset"] if k != "vertices"]}

    # join rows come from the cut's own retopology of the cloth sheet (same call the assembly makes)
    skin = prepared["cut"]["skin"]
    asm_m2 = C.assemble_ruled_pocket_surface(prepared["cut"], sm, target_edge_length_m=prepared["target_edge"])
    asm_raw = C.assemble_ruled_pocket_surface(prepared["cut"], raw, target_edge_length_m=prepared["target_edge"])
    rows_m2 = asm_m2["join_relaxation_contract"]["join_rows"]
    rows_raw = asm_raw["join_relaxation_contract"]["join_rows"]
    above_m2 = np.asarray(asm_m2["join_relaxation_contract"]["above_row"], np.int64)
    above_raw = np.asarray(asm_raw["join_relaxation_contract"]["above_row"], np.int64)
    P2, P0 = np.asarray(asm_m2["vertices"], float), np.asarray(asm_raw["vertices"], float)

    per_row = {}
    for j in range(min(len(rows_m2), len(rows_raw))):
        a, b = np.asarray(rows_m2[j], np.int64), np.asarray(rows_raw[j], np.int64)
        if len(a) != len(b):
            per_row[f"row_{j}"] = {"note": "row length differs", "m2": len(a), "raw": len(b)}
            continue
        d = np.linalg.norm(P2[a] - P0[b], axis=1) * 1000.0
        dz = (P2[a][:, 2] - P0[b][:, 2]) * 1000.0
        per_row[f"row_{j}" + ("_B_loft_end" if j == 0 else "")] = {"M2_minus_raw_distance_mm": stats(d), "M2_minus_raw_dz_mm": stats(np.abs(dz))}
    out["join_rows_M2_vs_raw"] = per_row

    def fold(P, above, rows):
        B, A, J1 = np.asarray(rows[0], np.int64), above, np.asarray(rows[1], np.int64)
        if not (len(B) == len(A) == len(J1)):
            return {"note": "row lengths differ"}
        u = P[B] - P[A]
        v = P[J1] - P[B]
        cos = np.einsum("ij,ij->i", u, v) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-18)
        turn = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        return {"turn_angle_at_B_deg": stats(turn), "arriving_edge_len_mm": stats(np.linalg.norm(u, axis=1) * 1000.0),
                "leaving_edge_len_mm": stats(np.linalg.norm(v, axis=1) * 1000.0)}
    out["fold_at_B_after_assembly_before_relax"] = {"M2": fold(P2, above_m2, rows_m2), "raw": fold(P0, above_raw, rows_raw)}
    relax = lambda asm, ref: C.relax_join_rows(asm["vertices"], zone=asm["join_relaxation_contract"]["zone"],
                                               above_row=asm["join_relaxation_contract"]["above_row"],
                                               join_rows=asm["join_relaxation_contract"]["join_rows"], reference_vertices=ref,
                                               reference_faces=prepared["cut"]["cloth"]["faces"], rows=2, iterations=10)
    r2, r0 = relax(asm_m2, sm), relax(asm_raw, raw)
    out["fold_at_B_after_relax"] = {"M2": fold(np.asarray(r2["vertices"], float), above_m2, rows_m2),
                                    "raw": fold(np.asarray(r0["vertices"], float), above_raw, rows_raw)}
    # how far did the smoother move the cloth rows near the hem relative to the raw offset?
    hem = np.asarray(loop, np.int64)
    out["hem_loop_M2_vs_raw_mm"] = stats(np.linalg.norm(sm[hem] - raw[hem], axis=1) * 1000.0)
    z_hem = float(cloth_v[hem, 2].mean())
    band = (cloth_v[:, 2] - z_hem) * 1000.0
    for lo, hi in ((0, 3), (3, 10), (10, 30), (30, 100)):
        mask = (band >= lo) & (band < hi)
        if mask.any():
            out.setdefault("cloth_sheet_M2_vs_raw_by_height_above_hem_mm", {})[f"{lo}-{hi}"] = {
                "vertices": int(mask.sum()), **stats(np.linalg.norm(sm[mask] - raw[mask], axis=1) * 1000.0)}
    jwrite(OUT / "D1-join.json", out)
    print(json.dumps(out, indent=2)[:7000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
