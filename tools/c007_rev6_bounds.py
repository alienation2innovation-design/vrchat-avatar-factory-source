"""c007 rev 6 section 2 (host-side, read-only): the under-garment bounds test, B1 + B2.

B1  Where are the points the envelope test calls "outside"?  How does it compute "outside"?
B2  Control: a point placed EXACTLY t inward along the cloth normal at a vertex must read inside.

HOW THE TEST COMPUTES "OUTSIDE" (read from tools/c007_morning_plan.py, the plan that feeds `under_garment_zone_bounds_problems`):
    cloth_surface = SourceSurface(<the P3 cloth sheet: the cut, UNSMOOTHED, UNOFFSET outer cloth>, its faces)
    q, _, f = cloth_surface.closest(delivered under-garment vertices, k=48)       # nearest point, nearest FACE
    signed  = dot(point - q, cloth_surface.N[f])                                   # sign by the stored face normal
    outside = max(signed) > 0
i.e. nearest-face signed distance to the OUTER cloth sheet, signed by whatever orientation that nearest face happens to have.
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.spatial import cKDTree

from factory.avatar import c007_seamless as C
from factory.avatar import c5_derive as D
from tools import c007_rev4c_plan as R
from tools.c007_rev5_diagnose import build, jwrite
from tools.c007_rev6_x2 import OUT


def pct(x, qs=(50, 90, 99, 100)):
    x = np.asarray(x, float)
    return {f"p{q}": round(float(np.percentile(x, q)), 3) for q in qs} if len(x) else {}


def main() -> int:
    prepared = R._prepare_loops()
    cloth_v = np.asarray(prepared["cut"]["cloth"]["vertices"], float)
    cloth_f = np.asarray(prepared["cut"]["cloth"]["faces"], np.int64)
    hem = np.asarray(prepared["cut"]["cloth"]["hem_loop"], np.int64)
    remaining = [lp for lp in D.boundary_loops_tri(cloth_f) if set(lp) != set(hem.tolist())]
    hips = sorted(remaining, key=lambda lp: float(cloth_v[np.asarray(lp), 2].mean()))[:2]
    t_mm = float(prepared["gap"]["signed_mean_mm"])
    m8 = C.smooth_then_offset_cloth_sheet(cloth_v, cloth_f, hem_loop=hem.tolist(), hip_loops=hips, t_mean_mm=t_mm,
                                          iterations=200, allow_irregular_taubin=True, feather_rings=3, radial_only=True)
    surface = D.SourceSurface(cloth_v, cloth_f)
    out = {"t_mm": t_mm, "how_outside_is_computed": __doc__.split("HOW THE TEST COMPUTES")[1].split('"""')[0].strip()}

    # ----- B1 on the delivered M2 surface (the plan's own number) and on the raw-offset twin
    for label, cloth in (("M2", m8["vertices"]), ("RAW", prepared["offset"]["vertices"])):
        run = build(prepared, cloth, cloth, label)
        pts = np.asarray(run["closed"]["vertices"], float)
        vz = np.asarray(run["vertex_zones"], object)
        zone = np.flatnonzero(vz == C.UNDER_GARMENT_ZONE)
        q, _d, f = surface.closest(pts[zone], k=48)
        n = surface.N[f]
        signed = np.einsum("ij,ij->i", pts[zone] - q, n) * 1000.0
        out_idx = np.flatnonzero(signed > 0.0)
        hem_tree, hip_tree = cKDTree(cloth_v[hem]), cKDTree(cloth_v[np.concatenate([np.asarray(l) for l in hips])])
        p_out = pts[zone][out_idx]
        d_hem = hem_tree.query(p_out)[0] * 1000.0
        d_hip = hip_tree.query(p_out)[0] * 1000.0
        z_hem = float(cloth_v[hem, 2].mean())
        where = np.where(d_hem < 25.0, "hem fold ring (<25 mm of the cut)", np.where(d_hip < 25.0, "hip (<25 mm of a leg cut)", "elsewhere"))
        # is the NEAREST FACE inward-facing (its normal points toward the body axis)?
        centre = cloth_v.mean(axis=0)
        face_c = cloth_v[cloth_f].mean(axis=1)
        radial = face_c[:, :2] - centre[:2]
        radial /= np.maximum(np.linalg.norm(radial, axis=1), 1e-12)[:, None]
        face_inward = (surface.N[:, :2] * radial).sum(axis=1) < -0.1
        out[f"B1_{label}"] = {
            "under_garment_vertices": int(len(zone)), "vertices_called_outside": int(len(out_idx)),
            "signed_distance_mm_all_vertices": pct(signed), "signed_distance_mm_outside_only": pct(signed[out_idx]),
            "location_of_outside_points": {k: int((where == k).sum()) for k in sorted(set(where.tolist()))},
            "distance_from_hem_cut_mm_of_outside_points": pct(d_hem), "height_above_cloth_hem_plane_mm": pct((p_out[:, 2] - z_hem) * 1000.0),
            "outside_points_whose_nearest_cloth_face_faces_INWARD": int(face_inward[f[out_idx]].sum()),
            "share_of_all_vertices_whose_nearest_face_faces_inward": round(float(face_inward[f].mean()), 4)}
        # PHYSICAL check, independent of face orientation: is an "outside" point actually farther from the body axis
        # than the cloth surface point under it?  (radial excess > 0 = physically outside the shell; < 0 = nearer the body)
        ax = cloth_v.mean(axis=0)[:2]
        excess = (np.linalg.norm(p_out[:, :2] - ax, axis=1) - np.linalg.norm(q[out_idx][:, :2] - ax, axis=1)) * 1000.0
        inw = face_inward[f[out_idx]]
        out[f"B1_{label}"]["physical_radial_excess_mm_of_outside_points"] = {
            "all": pct(excess), "physically_outside_gt_0.05mm": int((excess > 0.05).sum()),
            "nearer_the_body_than_the_cloth": int((excess < -0.05).sum()),
            "among_inward_facing_nearest_faces": {"n": int(inw.sum()), "physically_outside": int(((excess > 0.05) & inw).sum()), "nearer_the_body": int(((excess < -0.05) & inw).sum())},
            "among_outward_facing_nearest_faces": {"n": int((~inw).sum()), "physically_outside": int(((excess > 0.05) & ~inw).sum()), "nearer_the_body": int(((excess < -0.05) & ~inw).sum())}}
        order = out_idx[np.argsort(-signed[out_idx])][:8]
        out[f"B1_{label}"]["top8_by_signed_mm"] = [
            {"signed_mm": round(float(signed[i]), 3), "height_above_hem_plane_mm": round(float((pts[zone][i][2] - z_hem) * 1000), 1),
             "dist_hem_cut_mm": round(float(hem_tree.query(pts[zone][i])[0] * 1000), 1), "dist_hip_cut_mm": round(float(hip_tree.query(pts[zone][i])[0] * 1000), 1),
             "nearest_face_inward": bool(face_inward[f[i]]),
             "radial_excess_mm": round(float((np.linalg.norm(pts[zone][i][:2] - ax) - np.linalg.norm(q[i][:2] - ax)) * 1000), 3)} for i in order]

    # ----- B2: a point exactly t inward along the cloth normal must read inside
    from factory.avatar.c5_derive import tri_vertex_normals
    vn = tri_vertex_normals(cloth_v, cloth_f)
    centre = cloth_v.mean(axis=0)
    t = t_mm / 1000.0
    rows = {}
    classes = {"hem loop vertices": hem, "all cloth vertices": np.arange(len(cloth_v))}
    # hem-fold vertices = within 20 mm of the cut
    tree = cKDTree(cloth_v[hem])
    near = np.flatnonzero(tree.query(cloth_v)[0] < 0.02)
    classes["vertices within 20 mm of the hem cut (the fold ring)"] = near
    for name, idx in classes.items():
        probe = cloth_v[idx] - vn[idx] * t                         # exactly t inward along the cloth (vertex) normal
        q, _d, f = surface.closest(probe, k=48)
        signed = np.einsum("ij,ij->i", probe - q, surface.N[f]) * 1000.0
        rows[name] = {"probes": int(len(idx)), "read_outside": int((signed > 0.0).sum()),
                      "fraction_outside": round(float((signed > 0.0).mean()), 4), "signed_mm": pct(signed, (1, 50, 99)), "expected_signed_mm": -round(t_mm, 3)}
        # what a ray along the local cloth normal would say (the proposed fix): first hit distance sign along -n
    out["B2_exact_t_inward_probe"] = rows
    # inward-facing vertices: moving "inward along their own normal" moves OUTWARD from the body axis
    al = (cloth_v[:, :2] - centre[:2]) / np.maximum(np.linalg.norm(cloth_v[:, :2] - centre[:2], axis=1), 1e-12)[:, None]
    align = (vn[:, :2] * al).sum(axis=1)
    inward_facing = np.flatnonzero(align < -0.1)
    probe = cloth_v[inward_facing] - vn[inward_facing] * t
    q, _d, f = surface.closest(probe, k=48)
    signed = np.einsum("ij,ij->i", probe - q, surface.N[f]) * 1000.0
    out["B2_inward_facing_vertices_only"] = {"vertices": int(len(inward_facing)), "read_outside": int((signed > 0).sum()),
                                             "fraction_outside": round(float((signed > 0).mean()), 4), "signed_mm": pct(signed, (1, 50, 99))}
    # ----- B3: the one bounded construction attempt - clamp the RELIABLE outside points back inside, with a detector.
    # Reliable = the nearest cloth face faces outward (B1: 91 of 295 such points are physically outside; of the 209 with an
    # inward-facing nearest face only 1 is).  Moving a point against an inward-facing face's normal would push a skin vertex that
    # is physically NEARER the body outward through the cloth, so those are left alone and reported.
    from factory.avatar import c007_seamless as CS
    from tools import c007_rev4f_plan as EE
    from tools.c007_morning_plan import majority_face_zones
    run = build(prepared, m8["vertices"], m8["vertices"], "M2")
    pts = np.asarray(run["closed"]["vertices"], float)
    faces = np.asarray(run["closed"]["faces"], np.int64)
    vz = np.asarray(run["vertex_zones"], object)
    zone = np.flatnonzero(vz == C.UNDER_GARMENT_ZONE)
    centre = cloth_v.mean(axis=0)
    face_c = cloth_v[cloth_f].mean(axis=1)
    radial = face_c[:, :2] - centre[:2]
    radial /= np.maximum(np.linalg.norm(radial, axis=1), 1e-12)[:, None]
    face_outward = (surface.N[:, :2] * radial).sum(axis=1) > 0.1
    def gate_v1(P):
        q, _d, f = surface.closest(P[zone], k=48)
        s = np.einsum("ij,ij->i", P[zone] - q, surface.N[f]) * 1000.0
        return s, f
    def g2_x2(P):
        d = {"vertices": P, "faces": faces, "source_face_ids": run["derived"]["source_face_ids"]}
        lf = EE._delivered_zone_faces(d, run["assembled"]["face_zone"], (C.AUTHORED_UNDER_GARMENT_LOFT,))
        g = C.band_quality(P, faces, lf)
        x = C.garment_zone_smoothness_metrics(P, faces, majority_face_zones(faces, vz), spacing_m=float(prepared["target_edge"]))
        return {"G2_max_deg": round(g["dihedral_max_deg"], 2), "G2_p95_deg": round(g["dihedral_p95_deg"], 2), "G2_edge_ratio": round(g["vertex_edge_ratio_max"], 3), "X2_v2_ratio": round(x["ratio"], 3)}
    s0, f0 = gate_v1(pts)
    hit = np.flatnonzero((s0 > 0.0) & face_outward[f0])
    clamped = pts.copy()
    margin = 0.05
    clamped[zone[hit]] -= surface.N[f0[hit]] * ((s0[hit] + margin) / 1000.0)[:, None]
    s1, f1 = gate_v1(clamped)
    moved = np.linalg.norm(clamped[zone[hit]] - pts[zone[hit]], axis=1) * 1000.0
    still_reliable = int(((s1 > 0.0) & face_outward[f1]).sum())
    out["B3_clamp_attempt"] = {
        "clamped_vertices": int(len(hit)), "move_mm": pct(moved), "margin_mm": margin,
        "DETECTOR_no_reliable_outside_remains": still_reliable == 0, "reliable_outside_remaining": still_reliable,
        "gate_v1_outside_before": [int((s0 > 0).sum()), round(float(s0.max()), 3)], "gate_v1_outside_after": [int((s1 > 0).sum()), round(float(s1.max()), 3)],
        "left_alone_inward_facing_nearest_face": int(((s1 > 0.0) & ~face_outward[f1]).sum()),
        "before": g2_x2(pts), "after": g2_x2(clamped)}
    jwrite(OUT / "BOUNDS-B1-B2.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "how_outside_is_computed"}, indent=1)[:7000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
