"""Wrist-boundary calibration checkpoint for the exact approved Lord Z hand (no network, no credits, no cuff).

    python -m tools.lordz_wrist_boundary_calibrate --check <dir with placement.npz + classification.json> --blend <scene blend> --out <new dir>

Runs `factory/avatar/wrist_boundary.py` (weight seed + radius-profile + flare evidence, neighbourhood continuity, UNRESOLVED where evidence is thin) on the approved hand's rest surface and builds a
Blender scene of the approved hand with ONLY measurement markers (no cuff, no envelope): seed, profile and flare candidates, the consensus boundary, the visible-crease estimate, the wrist joint plane,
the palm-heel and thumb-root proximal edges and the UNRESOLVED sectors.  It writes `wrist-boundary.json` (all candidates per sector, the consensus, the unresolved list, the seed disagreement).
The left hand only: the right is a separate measurement and is reported UNMEASURED.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from factory.avatar import cuff_hand_clearance as H  # noqa: E402
from factory.avatar import wrist_boundary as WB  # noqa: E402

BLENDER = "C:/Tools/Blender/4.5.12/blender.exe"
PALM_HEEL, THUMB_ROOT = 1, 3
RADIUS_CAP_MM = 55.0       # the wrist skin and the hand at its widest are inside this; fingers, the other limb and the garment remnants beyond it contaminate the radius profile


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def surface_arrays(z):
    """Samples = the VERTICES of the approved hand surface (the retopology is coarse: 6 mm median edge, so triangle centroids are too sparse); normals are area-weighted vertex normals."""
    V, T, axis, origin = z["rest_body_V"].astype(float), z["tri"], z["axis"], z["origin"]
    ax, h, k = H._basis(axis)
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    fn = np.cross(B - A, C - A)
    vn = np.zeros_like(V)
    for i in range(3):
        np.add.at(vn, T[:, i], fn)
    used = np.unique(T)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    q = V - origin
    st = q @ ax
    radv = q - np.outer(st, ax)
    rad = np.linalg.norm(radv, axis=1)
    th = np.arctan2(q @ k, q @ h)
    sec = WB.sector_of(th)
    outward = (np.einsum("ij,ij->i", vn, radv) / np.maximum(rad, 1e-9) > 0.3) & (rad < RADIUS_CAP_MM)
    keep = np.zeros(len(V), bool)
    keep[used] = True
    return dict(V=V, T=T, ax=ax, h=h, k=k, origin=origin, cen=V, st=st, rad=rad, th=th, sec=sec, nz=vn @ ax, outward=outward & keep)


def point_at(S, j, s):
    """A point of the surface in sector j at station s: the median centroid of the outward triangles of that sector within +-3 mm; the sector direction at the wedge's median radius if none."""
    m = S["outward"] & (S["sec"] == j) & (np.abs(S["st"] - s) <= 3.0)
    if m.sum() >= 1:
        return np.median(S["cen"][m], axis=0)
    w = S["outward"] & (np.minimum((S["sec"] - j) % WB.SECTORS, (j - S["sec"]) % WB.SECTORS) <= WB.WEDGE) & (np.abs(S["st"] - s) <= 8.0)
    r = float(np.median(S["rad"][w])) if w.any() else float(np.median(S["rad"][S["outward"]]))
    th = -math.pi + (j + 0.5) * 2 * math.pi / WB.SECTORS
    return S["origin"] + S["ax"] * s + r * (math.cos(th) * S["h"] + math.sin(th) * S["k"])


def class_edge(S, tcls, cls):
    """Per sector, the most proximal station of the triangles of one protected class (None where the class is absent in that sector); triangle centroids."""
    c = S["V"][S["T"]].mean(axis=1)
    q = c - S["origin"]
    st = q @ S["ax"]
    sec = WB.sector_of(np.arctan2(q @ S["k"], q @ S["h"]))
    out = []
    for j in range(WB.SECTORS):
        m = (tcls == cls) & (sec == j)
        out.append(float(st[m].min()) if m.any() else None)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", required=True)
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-blender", action="store_true")
    a = ap.parse_args(argv)
    chk, out = Path(a.check), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(chk / "placement.npz")
    cl = json.loads((chk / "classification.json").read_text("utf-8"))
    S = surface_arrays(z)
    seed = [None if v is None else float(v) for v in cl["wrist_profile"]["protected_boundary_mm_from_joint_by_sector"]]
    cal = WB.calibrate(S["st"], S["rad"], S["nz"], S["sec"], S["outward"], seed)
    tcls = z["tri_class"]
    palm, thumb = class_edge(S, tcls, PALM_HEEL), class_edge(S, tcls, THUMB_ROOT)
    res = [j for j in range(WB.SECTORS) if cal["boundary_mm"][j] is not None]
    diff = [seed[j] - cal["boundary_mm"][j] for j in res if seed[j] is not None]
    vis_res = [j for j in range(WB.SECTORS) if cal["visible_crease_mm"][j] is not None]
    rec = {"schema": "af-wrist-boundary-calibration/1", "status": "INCOMPLETE_DIAGNOSTIC", "hand": cl["side"], "right_hand": "UNMEASURED (a separate measurement; never mirrored)",
           "source_check": str(chk), "placement_npz_sha256": sha(chk / "placement.npz"), "estimator": "factory/avatar/wrist_boundary.py",
           "limits": {"AGREE_MM": WB.AGREE_MM, "SPIKE_MM": WB.SPIKE_MM, "WEDGE_SECTORS": WB.WEDGE, "BIN_MM": WB.BIN_MM, "FLARE_DELTA_NZ": WB.FLARE_DELTA_NZ, "NECK_MIN_RISE_MM": WB.NECK_MIN_RISE_MM, "CURVATURE_MIN": WB.CURVATURE_MIN},
           "not_fitted_to": "no cuff envelope, no smooth-1, no pose-swept requirement",
           "weight_seed_mm": seed, "candidates_by_sector": cal["candidates"], "boundary_mm_by_sector": cal["boundary_mm"], "agreeing_families_by_sector": cal["agreeing"],
           "visible_crease_mm_by_sector": cal["visible_crease_mm"], "spike_rejected_sectors": cal["spike_rejected"], "visible_spike_rejected_sectors": cal["visible_spike_rejected"],
           "palm_heel_proximal_edge_mm_by_sector": palm, "thumb_root_proximal_edge_mm_by_sector": thumb,
           "resolved_sectors": res, "unresolved_sectors": cal["unresolved"], "resolved_count": len(res), "unresolved_count": len(cal["unresolved"]),
           "visible_crease_resolved_count": len(vis_res),
           "seed_minus_consensus_mm": {"n": len(diff), "median": round(float(np.median(diff)), 2) if diff else None, "max_abs": round(float(np.max(np.abs(diff))), 2) if diff else None,
                                       "sectors_seed_more_proximal_than_5mm": [j for j in res if seed[j] is not None and seed[j] - cal["boundary_mm"][j] < -5.0],
                                       "sectors_seed_more_distal_than_5mm": [j for j in res if seed[j] is not None and seed[j] - cal["boundary_mm"][j] > 5.0]},
           "resolution_rule": "a sector resolves when two independent families agree, at least one geometric: in practice profile+weight or flare+weight. Agreement between BOTH geometric families (profile and flare) is counted separately as visible_crease_resolved_count; on the approved Left hand it is 0, so no sector is established by geometry alone",
           "note": "UNRESOLVED sectors are not interpolated, not defaulted to the rig seed and not filled from neighbours; the production design boundary must treat them as unknown"}
    (out / "wrist-boundary.json").write_text(json.dumps(rec, indent=1) + "\n", "utf-8")

    def pts(vals, dist=0.0):
        return [None if v is None else point_at(S, j, v + dist).tolist() for j, v in enumerate(vals)]
    cand = cal["candidates"]
    layers = {
        "seed": pts(seed),
        "profile": pts([WB.profile_candidate(c) for c in cand]),
        "flare": pts([c["flare"] for c in cand]),
        "consensus": pts(cal["boundary_mm"]),
        "visible": pts(cal["visible_crease_mm"]),
        "palm_heel_edge": pts(palm),
        "thumb_root_edge": pts(thumb),
        "joint_plane": pts([0.0] * WB.SECTORS),
        "unresolved": [point_at(S, j, 0.0).tolist() if j in cal["unresolved"] else None for j in range(WB.SECTORS)]}
    # radial (thumb) side: from the axis toward the centroid of the thumb-root class, perpendicular to the axis; palm = the measured palm normal made perpendicular to the axis
    tc = S["V"][S["T"]][tcls == THUMB_ROOT].mean(axis=(0, 1)) - S["origin"]
    tr = tc - (tc @ S["ax"]) * S["ax"]
    radial = (tr / np.linalg.norm(tr)).tolist()
    pn = np.array(cl["palm_normal"], float)
    pn = pn - (pn @ S["ax"]) * S["ax"]
    spec = {"out": str(out / "wrist-boundary.blend"), "radial_dir": radial, "palm_dir": (pn / np.linalg.norm(pn)).tolist(), "layers": layers, "center_mm": S["origin"].tolist(), "palm_normal": cl["palm_normal"], "side": cl["side"],
            "summary_lines": [f"WRIST BOUNDARY CALIBRATION (Left, exact approved hand) - {len(res)}/72 sectors RESOLVED, {len(cal['unresolved'])} UNRESOLVED (never interpolated)",
                              f"visible-crease estimate (profile+flare agree): {len(vis_res)}/72 | seed minus consensus: median {rec['seed_minus_consensus_mm']['median']} mm, max {rec['seed_minus_consensus_mm']['max_abs']} mm"]}
    (out / "wrist-boundary-spec.json").write_text(json.dumps(spec), "utf-8")
    if not a.no_blender:
        r = subprocess.run([BLENDER, "-b", "--factory-startup", a.blend, "--python-exit-code", "1", "--python", str(HERE / "blender_scripts/qa/lordz_wrist_boundary_overlay.py"), "--", str(out / "wrist-boundary-spec.json")],
                           capture_output=True, text=True, timeout=3600)
        (out / "overlay.log").write_text((r.stdout or "") + (r.stderr or ""), "utf-8")
        rec["blend"] = str(out / "wrist-boundary.blend") if (out / "wrist-boundary.blend").is_file() else None
        (out / "wrist-boundary.json").write_text(json.dumps(rec, indent=1) + "\n", "utf-8")
    print(json.dumps({"resolved": len(res), "unresolved": len(cal["unresolved"]), "visible_resolved": len(vis_res), "seed_minus_consensus": rec["seed_minus_consensus_mm"],
                      "spike_rejected": cal["spike_rejected"], "blend": rec.get("blend")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
