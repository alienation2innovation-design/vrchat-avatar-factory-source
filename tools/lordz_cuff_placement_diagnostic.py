"""Diagnostic of a measured cuff placement: the collision/clearance overlay scene and the pose-swept mechanical interface (no network, no credits).

    python -m tools.lordz_cuff_placement_diagnostic --check <dir written by tools.lordz_cuff_hand_check> --blend <the blend that was measured> --out <new dir>

1. OVERLAY: recomputes the measurement for rest, wrist flexion 55 and ulnar deviation 20 collecting the covered samples, per-sector crease and rim points, and builds the overlay scene
   (`blender_scripts/qa/lordz_cuff_placement_overlay.py`): protected classes, the 72-sector boundary, the rim, red sectors below the minimum gap, orange sectors above the maximum, covered
   samples, and posed benches with the intersecting cuff faces.
2. SWEPT INTERFACE: the protected hand's pose-swept exclusion contour, per sector: the most proximal protected station over rest and every pose.  A distal rim that keeps clear in every pose
   must stay 0.5 mm proximal of it; the report states how far that retreats from the neutral boundary and where it conflicts with the frozen neutral window (the limits are NOT changed here).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from factory.avatar import cuff_hand_clearance as H  # noqa: E402

BLENDER = "C:/Tools/Blender/4.5.12/blender.exe"
OVERLAY_POSES = ("wrist_flexion_55", "wrist_deviation_ulnar_20")


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def kabsch(P, Q):
    """Rigid transform (R, t) with Q ~ P @ R.T + t: the motion of the forearm-rigid cuff between rest and a pose."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, qc - pc @ R.T


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", required=True)
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--crease-pts", default="", help="crease-visual-pts.json from tools.lordz_cuff_crease_compare (the visible-crease estimate, drawn beside the rig boundary)")
    ap.add_argument("--summary", default="", help="json list of summary lines shown as labels beside the benches")
    a = ap.parse_args(argv)
    chk, out = Path(a.check), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(chk / "placement.npz")
    tri, tcls, axis, origin = z["tri"], z["tri_class"], z["axis"], z["origin"]
    ov: dict = {}
    swept_pose: dict[str, list] = {}
    for name in H.POSES:
        col: dict = {}
        H.analyse(z[f"cuffV__{name}"].astype(float), z[f"cuffF__{name}"], z[f"V__{name}"].astype(float), tri, tcls, axis, origin, collect=col, trust_sign=False)
        if name == "rest" or name in OVERLAY_POSES:
            rec = {"covered_points": col["covered_points"].tolist(), "sector_crease_mm": col["sector_crease_mm"], "sector_rim_mm": col["sector_rim_mm"],
                   "sector_crease_pts": col["sector_crease_pts"], "sector_rim_pts": col["sector_rim_pts"]}
            if name == "rest":
                rest = json.loads((chk / "hand-clearance-report.json").read_text("utf-8"))["rest"]
                rec["sector_gap_mm"] = rest["sector_gap_mm"]
            ov[name] = rec
        # the swept contour is measured in the CUFF's frame: the hand's posed protected surface carried back by the forearm-rigid cuff's own motion
        R_, t_ = kabsch(z["cuffV__rest"].astype(float), z[f"cuffV__{name}"].astype(float))
        hand_in_cuff = (z[f"V__{name}"].astype(float) - t_) @ R_
        col2: dict = {}
        H.analyse(z["cuffV__rest"].astype(float), z["cuffF__rest"], hand_in_cuff, tri, tcls, axis, origin, collect=col2, trust_sign=False)
        swept_pose[name] = col2["sector_crease_mm"]
    if a.crease_pts:
        ov["crease_visual_pts"] = json.loads(Path(a.crease_pts).read_text("utf-8"))
    (out / "overlay-data.json").write_text(json.dumps(ov), "utf-8")
    spec = {"out": str(out / "placement-diagnostic.blend"), "npz": str(chk / "placement.npz"), "overlay": str(out / "overlay-data.json"), "poses": list(OVERLAY_POSES),
            "gap_min_mm": H.GAP_MIN_MM, "gap_max_mm": H.GAP_MAX_MM, "bench_dx_m": 0.28,
            "summary_lines": json.loads(a.summary) if a.summary else []}
    (out / "overlay-spec.json").write_text(json.dumps(spec, indent=1), "utf-8")
    r = subprocess.run([BLENDER, "-b", "--factory-startup", a.blend, "--python-exit-code", "1", "--python", str(HERE / "blender_scripts/qa/lordz_cuff_placement_overlay.py"), "--", str(out / "overlay-spec.json")],
                       capture_output=True, text=True, timeout=3600)
    (out / "overlay.log").write_text((r.stdout or "") + (r.stderr or ""), "utf-8")
    # ---- the pose-swept interface -----------------------------------------------------------------------------------------------------------
    rest_c = np.array([np.nan if v is None else v for v in swept_pose["rest"]])
    stack = np.array([[np.nan if v is None else v for v in swept_pose[n]] for n in H.POSES])
    swept = np.nanmin(stack, axis=0)
    limiting = [H.POSES[int(np.nanargmin(stack[:, j]))] if np.isfinite(stack[:, j]).any() else None for j in range(H.SECTORS)]
    retreat = rest_c - swept
    need_gap = retreat + H.GAP_MIN_MM
    conflict = [int(j) for j in range(H.SECTORS) if np.isfinite(need_gap[j]) and need_gap[j] > H.GAP_MAX_MM]
    per_pose = {n: {"max_retreat_mm": round(float(np.nanmax(rest_c - np.array([np.nan if v is None else v for v in swept_pose[n]]))), 2)} for n in H.POSES if n != "rest"}
    rep = {"schema": "af-cuff-swept-interface/1", "source_check": str(chk), "frozen_limits_sha256": H.limits_digest(),
           "swept_boundary_mm_by_sector": [None if not np.isfinite(x) else round(float(x), 2) for x in swept],
           "rest_boundary_mm_by_sector": [None if not np.isfinite(x) else round(float(x), 2) for x in rest_c],
           "retreat_mm_by_sector": [None if not np.isfinite(x) else round(float(x), 2) for x in retreat], "limiting_pose_by_sector": limiting,
           "retreat_mm": {"max": round(float(np.nanmax(retreat)), 2), "mean": round(float(np.nanmean(retreat)), 2), "p90": round(float(np.nanpercentile(retreat, 90)), 2)},
           "per_pose_max_retreat_mm": per_pose,
           "neutral_gap_if_the_rim_clears_every_pose_mm": {"max": round(float(np.nanmax(need_gap)), 2), "mean": round(float(np.nanmean(need_gap)), 2)},
           "sectors_where_clearing_every_pose_breaks_the_frozen_neutral_gap_max": conflict, "count_conflict": len(conflict), "frozen_neutral_gap_window_mm": [H.GAP_MIN_MM, H.GAP_MAX_MM],
           "finding": ("a rigid-on-forearm cuff cannot satisfy BOTH the frozen neutral window and zero collision in every pose in the sectors listed; the limits are not amended here. "
                       "Options for a declared decision: a scalloped distal rim in those sectors with the contract amended for them, or weights that carry the distal rim with the hand, "
                       "or a narrower pose suite - each needs a declared amendment and independent controls."),
           "blend": str(out / "placement-diagnostic.blend") if (out / "placement-diagnostic.blend").is_file() else None}
    (out / "swept-interface.json").write_text(json.dumps(rep, indent=1) + "\n", "utf-8")
    print(json.dumps({"overlay_blend": rep["blend"], "retreat_mm": rep["retreat_mm"], "per_pose_max_retreat_mm": per_pose, "neutral_gap_if_clear_every_pose": rep["neutral_gap_if_the_rim_clears_every_pose_mm"],
                      "sectors_in_conflict_with_the_frozen_neutral_max": len(conflict)}, indent=1))
    return 0 if rep["blend"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
