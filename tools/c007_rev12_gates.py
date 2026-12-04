"""c007 rev 12 C2: the full gate table with the rev 12 definitions.

Differences from tools.c007_rev7_gates.table: X2 v2 is measured on the DERIVED ZONE faces only (W5; the whole-zone ratio is reported
alongside, not gated, for one more rev); `under_garment_bounds` is bounds v2 (W4: inside the raw cloth, shallow floor wrinkle_p95 + 1 mm,
deep p95 <= t + 1 mm, measured against the raw cloth through the signed-distance field); a `S2_frozen_derived_faces` row proves S2 left
the derived faces alone (W3, tolerance 0) and stayed inside the 35,000 budget.
"""
from __future__ import annotations

import numpy as np

from factory.avatar import c007_seamless as C
from factory.avatar import c007_diagnose as DG
from factory.avatar import c5_compat, c5_derive as D, c5_torso
from tools import c007_morning_plan as M
from tools import c007_rev4f_plan as E


def table(prepared, run, field, wrinkle_p95_m, after_orientation, label, extra_gates=None):
    pts = np.asarray(run["closed"]["vertices"], float)
    faces = np.asarray(run["closed"]["faces"], np.int64)
    asm, relaxed, vz = run["assembled"], run["relaxed"], run["vertex_zones"]
    face_zones = M.majority_face_zones(faces, vz)
    delivered = {"vertices": pts, "faces": faces, "source_face_ids": run["derived"]["source_face_ids"]}
    loft = E._delivered_zone_faces(delivered, asm["face_zone"], (C.AUTHORED_UNDER_GARMENT_LOFT,))
    cache = {}
    spacing = float(prepared["target_edge"])

    def orientation(_):
        return {"measurements": {k: after_orientation[k] for k in (
            "faces", "components", "same_direction_edges", "faces_disagreeing", "disagreeing_patches", "outward_majority_fraction",
            "whole_mesh_axis_dot_mean", "whole_mesh_source_normal_dot_mean", "fold_back_edges")},
                "problems": C.sheet_orientation_problems(after_orientation)}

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
        zm = C.garment_zone_smoothness_metrics(pts, faces, face_zones, spacing_m=spacing, zone_names=(C.UNDER_GARMENT_ZONE,))
        whole = C.garment_zone_smoothness_metrics(pts, faces, face_zones, spacing_m=spacing)
        return {"measurements": {"garment_zone_smoothness_v2_derived_zone_only": zm, "whole_zone_reported_not_gated": whole, "spacing_m": spacing,
                                 "definition": "rev 12 W5: derived-zone faces only; loft and rim rows are transition rows governed by G2"},
                "problems": C.garment_zone_smoothness_problems({"garment_zone_smoothness": zm})}

    def bounds(_):
        dz = np.flatnonzero(np.asarray([z == C.UNDER_GARMENT_ZONE for z in vz], bool))
        ext = field["extended"]
        nf = int((~ext["extension_mask"]).sum())
        raw_f = ext["faces"][:nf]
        raw_v = ext["vertices"][: int(raw_f.max()) + 1]
        grid = field["grid"]
        depth = C.zone_raw_depth(pts[dz], raw_v, raw_f, grid["values"], grid)
        remap = np.full(len(pts), -1, np.int64)
        remap[dz] = np.arange(len(dz))
        sub = remap[faces]
        sub = sub[(sub >= 0).all(axis=1)]
        fixed = C.consistent_depth_sign(pts[dz], sub, depth)
        out = C.zone_bounds_v2(fixed["depth"], wrinkle_p95_m=wrinkle_p95_m, t_m=float(field["t_m"]))
        out["measurements"]["depth_sign_repair"] = fixed["report"]
        out["measurements"]["wrinkle_p95_mm"] = wrinkle_p95_m * 1000.0
        out["measurements"]["t_mm"] = float(field["t_m"]) * 1000.0
        return out

    def s2(_):
        rep = run["derived"]["report"].get("frozen_faces")
        total = int(len(faces))
        p = []
        if rep is None:
            p.append("S2 ran without a frozen-face mask")
        else:
            if not rep["ok"]:
                p.append(f"S2 touched {rep['frozen_faces_missing']} derived faces")
        if total > 35000:
            p.append(f"delivered {total} faces exceed the 35,000 budget")
        return {"measurements": {"frozen_faces": rep, "delivered_faces": total, "budget": 35000}, "problems": p}

    def no_host(name):
        return lambda _: {"measurements": {"delivered_face_count": int(len(faces))} if name == "tris" else {}, "problems": [],
                          "substitute": f"{name} is evaluated on the BUILT mesh inside the torso job; the host plan has no evaluator for it"}

    extra_gates = dict(extra_gates or {})
    order = ["sheet_orientation", "G4", "G2_POST_S2", "G3", "relief", "S2_frozen_derived_faces", "X2_zone_smoothness_v2", "under_garment_bounds_v2",
             *extra_gates, "stretch", "tris", "correspondence"]
    t = DG.run_gates(order, {**extra_gates, "sheet_orientation": orientation, "G4": g4, "G2_POST_S2": g2, "G3": g3, "relief": relief,
                             "S2_frozen_derived_faces": s2, "X2_zone_smoothness_v2": x2, "under_garment_bounds_v2": bounds,
                             "stretch": no_host("stretch"), "tris": no_host("tris"), "correspondence": no_host("correspondence")})
    t["label"] = label
    return t

