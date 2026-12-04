"""Compare the rig-derived protected boundary with the VISIBLE wrist crease of the exact approved hand (no network, no credits).

    python -m tools.lordz_cuff_crease_compare --check <dir of a hand-clearance measurement> --out <dir> 

The rig boundary (Hand-bone weight 0.25 per sector) is a MEASUREMENT SEED, not anatomy.  The visible crease is estimated purely from the skin's shape: per 5-degree sector, the first station
distal of -25 mm where the (median over +-4 mm and +-3 sectors) axial component of the outward skin normal has turned toward the forearm by 0.25 from that wedge's own forearm baseline
(median over -60..-30 mm): the surface stops tapering and starts to flare into the hand.  Per sector the two are compared; sectors where they disagree by more than 5 mm are recorded, with the protected classes involved.
The estimate carries its own limits (the body is a low-polygon retopology; sectors where no flare is found are reported, not filled): it is evidence for a visual review, never a replacement
for Gary's eye.  The production design boundary must account for the recorded disagreement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from factory.avatar import cuff_hand_clearance as H  # noqa: E402

FLARE_DELTA_NZ = -0.25
DISAGREE_MM = 5.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    chk, out = Path(a.check), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(chk / "placement.npz")
    cl = json.loads((chk / "classification.json").read_text("utf-8"))
    V, T, tcls, axis, origin = z["rest_body_V"].astype(float), z["tri"], z["tri_class"], z["axis"], z["origin"]
    ax, h, k = H._basis(axis)
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    n = np.cross(B - A, C - A)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    cen = (A + B + C) / 3
    q = cen - origin
    st = q @ ax
    radv = q - np.outer(st, ax)
    rad = np.linalg.norm(radv, axis=1)
    th = np.arctan2(q @ k, q @ h)
    sec = (((th + math.pi) / (2 * math.pi) * H.SECTORS).astype(int)) % H.SECTORS
    nz = n @ ax
    outward = np.einsum("ij,ij->i", n, radv) / np.maximum(rad, 1e-9) > 0.3
    base = outward & (rad < 100.0) & (st > -60) & (st < 40)
    rig = np.array(cl["wrist_profile"]["protected_boundary_mm_from_joint_by_sector"], float)
    stations = np.arange(-25.0, 40.0, 1.0)
    visible, vpts, found = np.full(H.SECTORS, np.nan), [None] * H.SECTORS, 0
    for j in range(H.SECTORS):
        wedge = base & (np.minimum((sec - j) % H.SECTORS, (j - sec) % H.SECTORS) <= 3)
        mb = wedge & (st >= -60) & (st <= -30)
        if mb.sum() < 3:
            continue
        baseline = float(np.median(nz[mb]))                                   # the forearm's own taper in this wedge
        for s0 in stations:
            m = wedge & (np.abs(st - s0) <= 4.0)
            if m.sum() >= 3 and float(np.median(nz[m])) - baseline <= FLARE_DELTA_NZ:
                visible[j] = s0
                vpts[j] = cen[m].mean(0).tolist()
                found += 1
                break
    delta = rig - visible
    dis = [int(j) for j in range(H.SECTORS) if np.isfinite(delta[j]) and abs(delta[j]) > DISAGREE_MM]
    classes_at = {}
    for j in dis:
        m = (sec == j) & (tcls > 0) & (np.abs(st - rig[j]) < 12)
        classes_at[j] = sorted({H.PROTECTED_CLASSES[int(c) - 1] for c in tcls[m]})
    rep = {"schema": "af-crease-compare/1", "method": "rig boundary (Hand-bone weight 0.25) vs skin-shape flare (n.u falls 0.25 below the wedge's forearm baseline), per 5-degree sector, medians over +-4 mm and +-3 sectors",
           "status": "SEED_VS_ESTIMATE: both are proxies; Gary's visual review decides the crease",
           "rig_boundary_mm_by_sector": [round(float(x), 2) for x in rig], "visible_flare_mm_by_sector": [None if not np.isfinite(x) else round(float(x), 2) for x in visible],
           "difference_rig_minus_flare_mm": [None if not np.isfinite(x) else round(float(x), 2) for x in delta], "sectors_with_a_flare_estimate": found,
           "sectors_without_a_flare_estimate": [int(j) for j in range(H.SECTORS) if not np.isfinite(visible[j])],
           "disagreement_threshold_mm": DISAGREE_MM, "disagreeing_sectors": dis, "classes_at_disagreement": classes_at,
           "stats_mm": {"median_diff": round(float(np.nanmedian(delta)), 2) if found else None, "max_abs_diff": round(float(np.nanmax(np.abs(delta))), 2) if found else None,
                        "rig_more_proximal_sectors": int((delta < -DISAGREE_MM).sum()), "rig_more_distal_sectors": int((delta > DISAGREE_MM).sum())},
           "consequence": "the production design boundary is not silently the rig weights: in the disagreeing sectors the proximal-most of the two is the exclusion until Gary's visual review of these views settles the crease"}
    (out / "crease-compare.json").write_text(json.dumps(rep, indent=1) + "\n", "utf-8")
    (out / "crease-visual-pts.json").write_text(json.dumps(vpts), "utf-8")
    print(json.dumps({"found": found, "disagree": len(dis), "stats": rep["stats_mm"], "classes_sample": {str(j): classes_at[j] for j in dis[:6]}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
