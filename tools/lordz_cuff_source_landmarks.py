"""Where does the exact Meshy cuff sit relative to the Meshy wrist and hand, and what is the same landmark on the approved hand?  (no network, no credits, no geometry authored)

    python -m tools.lordz_cuff_source_landmarks --source <dump npz of MeshyArm_Left/MeshyCuff_Left> --check <dir with placement.npz> --out <json>

Landmarks are CROSS-SECTION PERIMETERS along the forearm axis (never one sector, never a rig weight): the wrist waist is the perimeter minimum distal of the cuff, the hand-widening onset is where the
perimeter first exceeds the waist by WIDEN_RATIO.  Source: the axis is the exact Meshy cuff's own principal axis (distal toward the hand).  Approved hand: the placement frame axis.
The result is a MEASUREMENT for placing the Meshy cuff by landmark correspondence; it authorizes nothing by itself and is verified by the swept clearance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

WIDEN_RATIO = 1.12
STEP_MM = 1.0


def perimeter(V, T, origin, axis, s, radius):
    """Total length of the intersection polyline of the mesh with the plane at station s, restricted to segments within `radius` mm of the axis."""
    d = (V - origin) @ axis - s
    a, b, c = d[T[:, 0]], d[T[:, 1]], d[T[:, 2]]
    mn, mx = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
    sel = np.where((mn < 0) & (mx > 0))[0]
    total = 0.0
    for t in sel:
        pts = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            di, dj = d[T[t, i]], d[T[t, j]]
            if di * dj < 0:
                u = di / (di - dj)
                pts.append(V[T[t, i]] + u * (V[T[t, j]] - V[T[t, i]]))
        if len(pts) == 2:
            mid = (pts[0] + pts[1]) / 2 - origin
            r = np.linalg.norm(mid - (mid @ axis) * axis)
            if r < radius:
                total += float(np.linalg.norm(pts[0] - pts[1]))
    return total


def profile(V, T, origin, axis, lo, hi, radius):
    ss = np.arange(lo, hi + STEP_MM, STEP_MM)
    return ss, np.array([perimeter(V, T, origin, axis, s, radius) for s in ss])


def smooth(p, k=5):
    return np.convolve(np.pad(p, (k, k), mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")


def landmarks(ss, per, search_lo, search_hi):
    ps = smooth(per)
    m = (ss >= search_lo) & (ss <= search_hi)
    idx = np.where(m)[0]
    k = idx[int(np.argmin(ps[idx]))]
    waist = float(ss[k])
    onset = None
    for i in range(k, len(ss)):
        if ps[i] >= ps[k] * WIDEN_RATIO:
            onset = float(ss[i])
            break
    return {"wrist_waist_station_mm": waist, "waist_perimeter_mm": round(float(ps[k]), 2), "hand_widening_onset_station_mm": onset}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--check", required=True)
    ap.add_argument("--master-region", required=True, help="npz (V, T in MASTER mm) of the master around the cuff distal end; the arm-source extract stops at the cuff, so the source HAND comes from the master")
    ap.add_argument("--registration-offset", default="-0.0499,-131.0181,-952.9894", help="candidate frame = master minus this offset (docs/r14/evidence/z28-arm-divergence/source-arm-centreline.json)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    z = np.load(a.source)
    mr = np.load(a.master_region)
    off_reg = np.array([float(x) for x in a.registration_offset.split(",")])
    cuffV, arm = z["MeshyCuff_Left__V"], (mr["V"] - off_reg, mr["T"])                  # master carried into the candidate frame (the frame the cuff dump is in)
    seat = float(np.median(np.min(np.linalg.norm(cuffV[::50, None, :] - arm[0][None, ::10, :], axis=2), axis=1)))
    c0 = cuffV.mean(0)
    U, S, Vt = np.linalg.svd(cuffV - c0, full_matrices=False)
    ax = Vt[0] / np.linalg.norm(Vt[0])
    if ax[2] > 0:                                                   # distal = toward the hand = downward for this hanging arm
        ax = -ax
    st = (cuffV - c0) @ ax
    cuff = {"proximal_mm": float(st.min()), "distal_mm": float(st.max()), "length_mm": float(st.max() - st.min())}
    ss, per = profile(arm[0], arm[1], c0, ax, cuff["distal_mm"] - 40, cuff["distal_mm"] + 140, 90.0)
    lm = landmarks(ss, per, cuff["distal_mm"] + 2.0, cuff["distal_mm"] + 60.0)
    src = {"master_region_dump_sha256": hashlib.sha256(Path(a.master_region).read_bytes()).hexdigest(), "cuff_to_master_median_nearest_vertex_mm_check": round(seat, 3),
           "axis": ax.tolist(), "origin_mm": c0.tolist(), "cuff": cuff, "landmarks": lm,
           "cuff_distal_rim_minus_wrist_waist_mm": round(cuff["distal_mm"] - lm["wrist_waist_station_mm"], 2),
           "cuff_distal_rim_minus_hand_widening_onset_mm": None if lm["hand_widening_onset_station_mm"] is None else round(cuff["distal_mm"] - lm["hand_widening_onset_station_mm"], 2),
           "perimeter_profile_mm": {"stations": ss.tolist(), "perimeter": [round(float(x), 2) for x in per]}}
    chk = Path(a.check)
    p = np.load(chk / "placement.npz")
    V, T, axis, origin = p["rest_body_V"].astype(float), p["tri"], p["axis"].astype(float), p["origin"].astype(float)
    ss2, per2 = profile(V, T, origin, axis, -60.0, 70.0, 80.0)
    lm2 = landmarks(ss2, per2, -30.0, 40.0)
    appr = {"axis": axis.tolist(), "origin_mm": origin.tolist(), "landmarks": lm2, "perimeter_profile_mm": {"stations": ss2.tolist(), "perimeter": [round(float(x), 2) for x in per2]}}
    off = src["cuff_distal_rim_minus_wrist_waist_mm"]
    placed_rim = lm2["wrist_waist_station_mm"] + off
    rec = {"schema": "af-cuff-source-landmarks/1", "status": "MEASUREMENT_ONLY", "source": {"arm_source_blend_sha256": "3d54e77e0c440fd2cc39ea1fd2845cbb15cbd017b394f7165ea5ff49f5bb424c", "objects": ["MeshyCuff_Left", "MeshyArm_Left"], "dump_sha256": hashlib.sha256(Path(a.source).read_bytes()).hexdigest()},
           "meshy_source": src, "approved_hand": appr,
           "placement_by_landmark_correspondence": {"rule": "the cuff's distal rim sits the same distance from the wrist waist (cross-section perimeter minimum) as in the Meshy source",
                                                    "offset_mm": off, "approved_wrist_waist_mm": lm2["wrist_waist_station_mm"], "distal_rim_station_in_approved_frame_mm": round(placed_rim, 2),
                                                    "cuff_axial_length_mm": cuff["length_mm"], "proximal_rim_station_mm": round(placed_rim - cuff["length_mm"], 2)}}
    Path(a.out).write_bytes((json.dumps(rec, indent=1) + "\n").encode())
    print(json.dumps({k: rec[k] for k in ("meshy_source",)}["meshy_source"]["landmarks"], indent=1), json.dumps(rec["placement_by_landmark_correspondence"], indent=1), json.dumps(lm2), sep="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
