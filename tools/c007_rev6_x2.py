"""c007 rev 6 section 1: X2 v1 vs X2 v2 side by side (host-side, read-only).

On the c007 M2 plan and its raw-offset twin, and on every stored torso plan that carries an authored-face mask
(the v2-c001..c005 jobs and the c006 plans).  Spacing is the loft density rule's target_edge for every row, so the
columns are comparable.  Writes docs/.../c007-rev6/X2-v1-v2.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from factory.avatar import c007_seamless as C
from factory.avatar import c5_derive as D
from tools import c007_rev4c_plan as R
from tools.c007_rev5_diagnose import build, jwrite

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev6"
JOBS = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/torso-back-pelvis/jobs")
EVID = ROOT / "docs/r14/evidence/base-v1/candidate5/torso"


def both(points, faces, face_zones, spacing):
    old = C.garment_zone_smoothness_metrics_v1(points, faces, face_zones)
    new = C.garment_zone_smoothness_metrics(points, faces, face_zones, spacing_m=spacing)
    return {"v1_ratio": round(old["ratio"], 4), "v1_zone_mm": round(old["zone_highpass_rms_mm"], 4),
            "v1_skin_mm": round(old["hem_adjacent_exposed_rms_mm"], 4),
            "v2_ratio": round(new["ratio"], 4), "v2_zone_mm": round(new["zone_highpass_rms_mm"], 4),
            "v2_skin_mm": round(new["hem_adjacent_exposed_rms_mm"], 4),
            "v2_samples_zone_band": [new["zone_vertices"], new["hem_adjacent_exposed_vertices"]]}


def plan_rows(path: Path):
    z = np.load(path, allow_pickle=True)
    if not {"V", "F", "F_len", "authored_face"} <= set(z.files):
        return None
    V = np.asarray(z["V"], float)
    flat, lens = np.asarray(z["F"], np.int64), np.asarray(z["F_len"], np.int64)
    tris, owner, at = [], [], 0
    for k, n in enumerate(lens):
        poly = flat[at:at + n]
        at += n
        for i in range(1, int(n) - 1):
            tris.append((poly[0], poly[i], poly[i + 1]))
            owner.append(k)
    faces = np.asarray(tris, np.int64)
    authored = np.asarray(z["authored_face"], bool)[np.asarray(owner)]
    zones = np.where(authored, C.UNDER_GARMENT_ZONE, C.EXPOSED_ZONE).astype(object)
    return V, faces, zones


def main() -> int:
    prepared = R._prepare_loops()
    h = float(prepared["target_edge"])
    cloth_v = np.asarray(prepared["cut"]["cloth"]["vertices"], float)
    cloth_f = np.asarray(prepared["cut"]["cloth"]["faces"], np.int64)
    loop = prepared["cut"]["cloth"]["hem_loop"]
    remaining = [lp for lp in D.boundary_loops_tri(cloth_f) if set(lp) != set(loop)]
    hip = sorted(remaining, key=lambda lp: float(cloth_v[np.asarray(lp), 2].mean()))[:2]
    m8 = C.smooth_then_offset_cloth_sheet(cloth_v, cloth_f, hem_loop=loop, hip_loops=hip,
                                          t_mean_mm=float(prepared["gap"]["signed_mean_mm"]), iterations=200, allow_irregular_taubin=True,
                                          feather_rings=3, radial_only=True)
    rows = {"spacing_m_used_everywhere": h}
    for label, cloth in (("c007 M2 (smooth-then-offset, rev 5 fix)", m8["vertices"]), ("c007 RAW offset (same pipeline)", prepared["offset"]["vertices"])):
        run = build(prepared, cloth, cloth, label)
        pts = np.asarray(run["closed"]["vertices"], float)
        faces = np.asarray(run["closed"]["faces"], np.int64)
        # per-FACE zone: a face is garment when most of its vertices are garment (the plan's own rule)
        from tools.c007_morning_plan import majority_face_zones
        rows[label] = both(pts, faces, majority_face_zones(faces, np.asarray(run["vertex_zones"], object)), h)
    plans = {f"v2-c00{i} (job plan)": JOBS / f"v2-c00{i}" / "build" / f"plan-v2-c00{i}.npz" for i in range(1, 6)}
    for p in sorted(EVID.glob("c006-*/plan-c006-*.npz")) + sorted(EVID.glob("c006-experiments/*/plan-*.npz")):
        plans[f"{p.parent.name}/{p.name}"] = p
    for label, path in plans.items():
        if not path.is_file():
            rows[label] = {"missing": str(path)}
            continue
        got = plan_rows(path)
        if got is None:
            rows[label] = {"skipped": "no authored-face mask in this plan"}
            continue
        try:
            rows[label] = both(*got, h)
        except Exception as exc:
            rows[label] = {"error": f"{type(exc).__name__}: {exc}"}
    jwrite(OUT / "X2-v1-v2.json", rows)
    for k, v in rows.items():
        if isinstance(v, dict) and "v1_ratio" in v:
            print(f"{k:58s} v1 {v['v1_ratio']:7.3f}   v2 {v['v2_ratio']:7.3f}   (v2 zone {v['v2_zone_mm']:.3f} / skin {v['v2_skin_mm']:.3f} mm, n={v['v2_samples_zone_band']})")
        elif k != "spacing_m_used_everywhere":
            print(f"{k:58s} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
