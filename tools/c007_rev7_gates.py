"""c007 rev 7, O2 (real sheet) + O5 (host side, diagnostic): orient the cloth sheet, then the full gate table.

`orient_sheet` runs on the real cloth sheet BEFORE the offset, with the Meshy master as the c003 source.  The table adds the
`sheet_orientation` row (first) and an `offset_fold_back` row, replaces X2 v1 with X2 v2 (spacing = the loft density
`target_edge`) and keeps the bounds v1 measure.  Every gate is evaluated (`run_gates`), the verdict stops at the first red.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from factory.avatar import c007_seamless as C
from factory.avatar import c007_diagnose as DG
from factory.avatar import c5_compat, c5_derive as D, c5_torso
from tools import c007_morning_plan as M
from tools import c007_rev4c_plan as R
from tools import c007_rev4f_plan as E
from tools.c007_rev5_diagnose import build, jwrite
from tools.c007_rev7_orientation import OUT


def master_source():
    authority = R.source_authority.resolve("lord-z", repo_root=R.ROOT)
    contract = R.DC.load(repo_root=R.ROOT, authority=authority)
    V, F, col = R.c5_torso.load_master(authority["glb_path"])
    V, F, col, _ = R.DC.register_and_weld_master(V, F, col, repo_root=R.ROOT, authority=authority, contract=contract)
    return V, F


def table(prepared, run, m8, orientation_after, label):
    pts = np.asarray(run["closed"]["vertices"], float)
    faces = np.asarray(run["closed"]["faces"], np.int64)
    asm, relaxed, vz = run["assembled"], run["relaxed"], run["vertex_zones"]
    face_zones = M.majority_face_zones(faces, vz)
    delivered = {"vertices": pts, "faces": faces, "source_face_ids": run["derived"]["source_face_ids"]}
    loft = E._delivered_zone_faces(delivered, asm["face_zone"], (C.AUTHORED_UNDER_GARMENT_LOFT,))
    cache = {}
    spacing = float(prepared["target_edge"])

    def orientation(_):
        return {"measurements": {k: orientation_after[k] for k in (
            "faces", "components", "same_direction_edges", "faces_disagreeing", "disagreeing_patches", "outward_majority_fraction",
            "whole_mesh_axis_dot_mean", "whole_mesh_source_normal_dot_mean", "fold_back_edges")},
                "problems": C.sheet_orientation_problems(orientation_after)}

    def g4(_):
        faults = D.directed_edge_faults(faces)
        comps, _l = D.components(faces)
        p = ([f"{comps} components"] if comps != 1 else []) + (["same-direction edges"] if faults["same_direction_twice"] else []) \
            + (["non-manifold edges"] if faults["non_manifold_edges"] else [])
        return {"measurements": {"components": int(comps), **faults}, "problems": p}

    def g2(_):
        q = C.band_quality(pts, faces, loft)
        return {"measurements": q, "problems": C.source_band_row_problems("authored-under-garment-loft", q)}

    def g3(_):
        try:
            cache["rings"] = C.classify_boundary_rings(pts, faces)
            return {"measurements": {"classified_rings": cache["rings"]}, "problems": []}
        except (RuntimeError, ValueError) as exc:
            return {"measurements": {"loop_census": C._boundary_loop_census(pts, faces, vertex_zones=vz, declared_interface_count=4)},
                    "problems": [str(exc)]}

    def relief(_):
        rings = cache.get("rings")
        loops = ([rings[k] for k in rings] if rings else D.boundary_loops_tri(faces))
        open_edges = set()
        for value in loops:
            ls = value if value and isinstance(value[0], list) else [value]
            for loop in ls:
                open_edges.update((loop[i], loop[(i + 1) % len(loop)]) for i in range(len(loop)))
        exposed_faces = np.flatnonzero(np.asarray(asm["face_zone"], object) == C.EXPOSED_ZONE)
        exposed_vertices = np.unique(np.asarray(asm["faces"], np.int64)[exposed_faces].ravel())
        bands = {n: tuple(r["value"]) for n, r in prepared["parameters"]["parameters"]["relief_bands_3d"].items()}
        rel = c5_torso.relief_metrics(pts, faces, np.asarray(relaxed["vertices"], float),
                                      D.tri_vertex_normals(np.asarray(relaxed["vertices"], float), np.asarray(asm["faces"], np.int64)),
                                      exposed_vertices, authored_face=face_zones != C.EXPOSED_ZONE, declared_open_edges=open_edges,
                                      bands=bands, source_faces=np.asarray(asm["faces"], np.int64))
        return {"measurements": {"relief": rel}, "problems": c5_compat.relief_problems(rel),
                **({"substitute": "G3 produced no ring classification"} if not rings else {})}

    def x2(_):
        zm = C.garment_zone_smoothness_metrics(pts, faces, face_zones, spacing_m=spacing)
        return {"measurements": {"garment_zone_smoothness_v2": zm, "spacing_m": spacing},
                "problems": C.garment_zone_smoothness_problems({"garment_zone_smoothness": zm})}

    def bounds(_):
        dz = np.asarray([z == C.UNDER_GARMENT_ZONE for z in vz], bool)
        cloth_surface = D.SourceSurface(np.asarray(prepared["cut"]["cloth"]["vertices"], float), np.asarray(prepared["cut"]["cloth"]["faces"], np.int64))
        q, _, cf = cloth_surface.closest(pts[dz], k=48)
        n = cloth_surface.N[cf]
        signed = np.einsum("ij,ij->i", pts[dz] - q, n) * 1000.0
        rawv = np.asarray(prepared["offset"]["vertices"], float)
        rq, _, _ = D.SourceSurface(rawv, np.asarray(prepared["cut"]["cloth"]["faces"], np.int64)).closest(pts[dz], k=48)
        inward = np.einsum("ij,ij->i", rq - pts[dz], n) * 1000.0
        b = {"max_signed_outside_mm": float(signed.max(initial=-1e9)), "vertices_called_outside": int((signed > 0).sum()),
             "max_inward_deviation_from_raw_offset_mm": float(np.maximum(inward, 0).max(initial=0.0)),
             "measured_wrinkle_depth_mm": float(m8["report"]["raw_wrinkle_amplitude_p95_mm"]), "t_mean_mm": float(m8["report"]["t_mean_mm"]),
             "t_zone_mm": float(m8["report"]["t_zone_mm"])}
        return {"measurements": b, "problems": C.under_garment_zone_bounds_problems({"under_garment_zone_bounds": b})}

    def fold(_):
        r = m8["report"]
        return {"measurements": {"fold_back_edges_before_offset": r["fold_back_edges_before"], "fold_back_edges_after_offset": r["fold_back_edges_after"],
                                 "introduced": r["fold_back_edges_after"] - r["fold_back_edges_before"]},
                "problems": [], "substitute": "diagnostic only: no frozen limit exists for fold-back edges introduced by the offset"}

    def no_host(name):
        return lambda _: {"measurements": {"delivered_face_count": int(len(faces))} if name == "tris" else {}, "problems": [],
                          "substitute": f"{name} is evaluated on the BUILT mesh inside the torso job; the host plan has no evaluator for it"}

    order = ["sheet_orientation", "G4", "G2_POST_S2", "G3", "relief", "X2_zone_smoothness_v2", "under_garment_bounds", "offset_fold_back",
             "stretch", "tris", "correspondence"]
    t = DG.run_gates(order, {"sheet_orientation": orientation, "G4": g4, "G2_POST_S2": g2, "G3": g3, "relief": relief,
                             "X2_zone_smoothness_v2": x2, "under_garment_bounds": bounds, "offset_fold_back": fold,
                             "stretch": no_host("stretch"), "tris": no_host("tris"), "correspondence": no_host("correspondence")})
    t["label"] = label
    return t


def main() -> int:
    prepared = R._prepare_loops()
    cloth_v = np.asarray(prepared["cut"]["cloth"]["vertices"], float)
    cloth_f = np.asarray(prepared["cut"]["cloth"]["faces"], np.int64)
    source = master_source()
    oriented = C.orient_sheet(cloth_v, cloth_f, source=source)
    rep = oriented["report"]
    changed = int((oriented["faces"] != cloth_f).any(axis=1).sum())
    jwrite(OUT / "O2-orient-sheet-real.json", {"schema": "af-c007-rev7-o2/1", "source": "Meshy master after register+weld (c003 premise: wound outward)",
                                                "components": oriented["components"], "report": rep, "faces_whose_vertex_order_changed": changed,
                                                "tool": "tools/c007_rev7_gates.py"})
    print("orient_sheet on the real sheet:", {k: rep[k] for k in ("faces_reversed_for_consistent_winding", "components_reversed_for_global_sign", "faces_changed_total")},
          "problems_after", rep["problems_after"])
    prepared["cut"]["cloth"]["faces"] = oriented["faces"]
    loop = prepared["cut"]["cloth"]["hem_loop"]
    remaining = [lp for lp in D.boundary_loops_tri(oriented["faces"]) if set(lp) != set(loop)]
    hip = sorted(remaining, key=lambda lp: float(cloth_v[np.asarray(lp), 2].mean()))[:2]
    m8 = C.smooth_then_offset_cloth_sheet(cloth_v, oriented["faces"], hem_loop=loop, hip_loops=hip,
                                          t_mean_mm=float(prepared["gap"]["signed_mean_mm"]), iterations=200, allow_irregular_taubin=True, feather_rings=3, radial_only=True)
    run = build(prepared, m8["vertices"], m8["vertices"], "M2-oriented")
    doc = {"orient_step": {"faces_changed": changed, "identical_to_unoriented_input": changed == 0},
           "gates": table(prepared, run, m8, rep["after"], "M2 on the oriented sheet")}
    jwrite(OUT / "O5-gate-table.json", doc)

    def brief(t):
        return {n: {"status": t[n]["status"], "problems": t[n]["problems"][:2],
                    "key": (t[n].get("measurements") or {}).get("garment_zone_smoothness_v2") or
                           {k: v for k, v in (t[n].get("measurements") or {}).items()
                            if k in ("dihedral_max_deg", "vertex_edge_ratio_max", "components", "faces_disagreeing", "disagreeing_patches", "max_signed_outside_mm",
                                     "vertices_called_outside", "max_inward_deviation_from_raw_offset_mm", "fold_back_edges_before_offset", "fold_back_edges_after_offset", "introduced")}}
                for n in t["order"]} | {"verdict": t["verdict"], "first_red": t["first_red"]}
    print(json.dumps(brief(doc["gates"]), indent=1)[:6000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
