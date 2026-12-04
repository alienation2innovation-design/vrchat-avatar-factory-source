"""c007 rev 5, D2 + D3 (host-side, read-only): X2 zone membership and every frozen gate on the M2 plan.

D2  X2 samples every vertex whose incident faces are ALL non-exposed (`garment_zone_smoothness_metrics`).  Z1 is the
    set the sheet smoother can move (under-garment sheet interior).  Report |X2 ∩ Z1| / |X2| and the high-pass RMS of
    X2 \\ Z1 against X2 ∩ Z1, split by zone.
D3  Every gate, evaluated in diagnostic mode (`factory.avatar.c007_diagnose.run_gates`): the verdict still stops at
    the first red, but the value behind every gate is reported.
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
from tools.c007_rev5_diagnose import OUT, build, jwrite


def graph_of(faces, count):
    g = [set() for _ in range(count)]
    for f in np.asarray(faces, np.int64):
        for a, b in zip(f, np.roll(f, -1)):
            g[int(a)].add(int(b)); g[int(b)].add(int(a))
    return g


def highpass(points, faces):
    pts = np.asarray(points, float)
    normals = D.tri_vertex_normals(pts, np.asarray(faces, np.int64))
    g = graph_of(faces, len(pts))
    out = np.zeros(len(pts))
    for i, nb in enumerate(g):
        if nb:
            out[i] = abs(float(np.dot(pts[i] - pts[np.asarray(sorted(nb), np.int64)].mean(0), normals[i]))) * 1000.0
    return out, g


def rms(x):
    x = np.asarray(x, float)
    return round(float(np.sqrt(np.mean(np.square(x)))), 4) if len(x) else None


def rings_from(mask, g, n):
    out = np.zeros(len(mask), bool)
    frontier = set(map(int, np.flatnonzero(mask)))
    out[list(frontier)] = True
    for _ in range(n):
        frontier = {o for v in frontier for o in g[v] if not out[o]}
        if not frontier:
            break
        out[list(frontier)] = True
    return out


def d2(run, label):
    pts = np.asarray(run["closed"]["vertices"], float)
    faces = np.asarray(run["closed"]["faces"], np.int64)
    vz = np.asarray(run["vertex_zones"], object)
    face_zones = M.majority_face_zones(faces, vz)
    garment_face = face_zones != C.EXPOSED_ZONE
    incident = [[] for _ in pts]
    for fi, f in enumerate(faces):
        for v in f:
            incident[int(v)].append(fi)
    garment = np.asarray([bool(r) and all(garment_face[x] for x in r) for r in incident], bool)   # == X2's set
    hp, g = highpass(pts, faces)
    official = C.garment_zone_smoothness_metrics_v1(pts, faces, face_zones)
    under = np.asarray([z == C.UNDER_GARMENT_ZONE for z in vz], bool)
    non_under = ~under
    z1 = under & garment & ~rings_from(non_under & garment, g, 3)          # sheet interior the smoother is free to move
    x2 = garment
    inter, rest = x2 & z1, x2 & ~z1
    by_zone = {}
    for z in sorted(set(vz[rest].tolist())):
        m = rest & (vz == z)
        by_zone[z] = {"vertices": int(m.sum()), "highpass_rms_mm": rms(hp[m]), "max_mm": round(float(hp[m].max()), 3)}
    loft = np.asarray([z == C.AUTHORED_UNDER_GARMENT_LOFT for z in vz], bool)
    near_loft = rings_from(loft, g, 2)
    return {
        "label": label, "official_X2": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in official.items()},
        "X2_vertices": int(x2.sum()), "Z1_vertices": int(z1.sum()),
        "X2_cap_Z1": int(inter.sum()), "overlap_fraction_X2_cap_Z1_over_X2": round(float(inter.sum() / x2.sum()), 4),
        "highpass_rms_mm": {"X2_cap_Z1": rms(hp[inter]), "X2_minus_Z1": rms(hp[rest]),
                            "X2_minus_Z1_max": round(float(hp[rest].max()), 3), "X2_cap_Z1_max": round(float(hp[inter].max()), 3)},
        "X2_minus_Z1_by_zone": by_zone,
        "X2_with_loft_and_2_rings_removed": {"vertices": int((x2 & ~near_loft).sum()), "highpass_rms_mm": rms(hp[x2 & ~near_loft]),
                                             "ratio_against_skin_band": round(rms(hp[x2 & ~near_loft]) / official["hem_adjacent_exposed_rms_mm"], 4)},
    }


def d3(prepared, run, m8, label):
    pts = np.asarray(run["closed"]["vertices"], float)
    faces = np.asarray(run["closed"]["faces"], np.int64)
    asm, relaxed, vz = run["assembled"], run["relaxed"], run["vertex_zones"]
    face_zones = M.majority_face_zones(faces, vz)
    delivered = {"vertices": pts, "faces": faces, "source_face_ids": run["derived"]["source_face_ids"]}
    loft = E._delivered_zone_faces(delivered, asm["face_zone"], (C.AUTHORED_UNDER_GARMENT_LOFT,))
    cache = {}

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
        open_edges = set()
        sub = None
        rings = cache.get("rings")
        loops = ([rings[k] for k in rings] if rings else D.boundary_loops_tri(faces))
        if not rings:
            sub = "G3 produced no ring classification, so declared open edges were taken from ALL boundary loops"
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
        return {"measurements": {"relief": rel}, "problems": c5_compat.relief_problems(rel), **({"substitute": sub} if sub else {})}

    def x2(_):
        zm = C.garment_zone_smoothness_metrics_v1(pts, faces, face_zones)
        return {"measurements": {"garment_zone_smoothness": zm}, "problems": C.garment_zone_smoothness_problems({"garment_zone_smoothness": zm})}

    def bounds(_):
        raw_surface = D.SourceSurface(np.asarray(prepared["offset"]["vertices"], float), np.asarray(asm["faces"], np.int64)) \
            if False else None
        dz = np.asarray([z == C.UNDER_GARMENT_ZONE for z in vz], bool)
        cloth_surface = D.SourceSurface(np.asarray(prepared["cut"]["cloth"]["vertices"], float), np.asarray(prepared["cut"]["cloth"]["faces"], np.int64))
        q, _, cf = cloth_surface.closest(pts[dz], k=48)
        n = cloth_surface.N[cf]
        signed = np.einsum("ij,ij->i", pts[dz] - q, n) * 1000.0
        rawv = np.asarray(prepared["offset"]["vertices"], float)
        raw_cloth = D.SourceSurface(rawv, np.asarray(prepared["cut"]["cloth"]["faces"], np.int64))
        rq, _, _ = raw_cloth.closest(pts[dz], k=48)
        inward = np.einsum("ij,ij->i", rq - pts[dz], n) * 1000.0
        b = {"max_signed_outside_mm": float(signed.max(initial=-1e9)), "max_inward_deviation_from_raw_offset_mm": float(np.maximum(inward, 0).max(initial=0.0)),
             "measured_wrinkle_depth_mm": float(m8["report"]["raw_wrinkle_amplitude_p95_mm"]), "t_mean_mm": float(m8["report"]["t_mean_mm"]),
             "t_zone_mm": float(m8["report"]["t_zone_mm"])}
        return {"measurements": b, "problems": C.under_garment_zone_bounds_problems({"under_garment_zone_bounds": b})}

    def no_host(name):
        return lambda _: {"measurements": {"delivered_face_count": int(len(faces))} if name == "tris" else {}, "problems": [],
                          "substitute": f"{name} is evaluated on the BUILT mesh inside the torso job; the host plan has no evaluator for it"}

    order = ["G4", "G2_POST_S2", "G3", "relief", "X2_zone_smoothness", "under_garment_bounds", "stretch", "tris", "correspondence"]
    table = DG.run_gates(order, {"G4": g4, "G2_POST_S2": g2, "G3": g3, "relief": relief, "X2_zone_smoothness": x2,
                                 "under_garment_bounds": bounds, "stretch": no_host("stretch"), "tris": no_host("tris"),
                                 "correspondence": no_host("correspondence")})
    table["label"] = label
    return table


def main() -> int:
    prepared = R._prepare_loops()
    cloth_v = np.asarray(prepared["cut"]["cloth"]["vertices"], float)
    cloth_f = np.asarray(prepared["cut"]["cloth"]["faces"], np.int64)
    loop = prepared["cut"]["cloth"]["hem_loop"]
    remaining = [lp for lp in D.boundary_loops_tri(cloth_f) if set(lp) != set(loop)]
    hip_loops = sorted(remaining, key=lambda lp: float(cloth_v[np.asarray(lp), 2].mean()))[:2]
    m8 = C.smooth_then_offset_cloth_sheet(cloth_v, cloth_f, hem_loop=loop, hip_loops=hip_loops,
                                          t_mean_mm=float(prepared["gap"]["signed_mean_mm"]), iterations=200, allow_irregular_taubin=True,
                                          feather_rings=3, radial_only=True)
    runs = {"M2": build(prepared, m8["vertices"], m8["vertices"], "M2"),
            "RAW": build(prepared, prepared["offset"]["vertices"], prepared["offset"]["vertices"], "RAW")}
    doc = {"D2": {k: d2(r, k) for k, r in runs.items()}, "D3": {k: d3(prepared, r, m8, k) for k, r in runs.items()}}
    jwrite(OUT / "D2-D3.json", doc)

    def brief(t):
        return {n: {"status": t[n]["status"], "problems": t[n]["problems"][:2],
                    "key": (t[n].get("measurements") or {}).get("garment_zone_smoothness") or
                           {k: v for k, v in (t[n].get("measurements") or {}).items() if k in ("dihedral_max_deg", "dihedral_p95_deg", "vertex_edge_ratio_max", "components", "delivered_face_count", "max_signed_outside_mm", "max_inward_deviation_from_raw_offset_mm")}}
                for n in t["order"]} | {"verdict": t["verdict"], "first_red": t["first_red"]}
    print(json.dumps({"D2": doc["D2"], "D3": {k: brief(v) for k, v in doc["D3"].items()}}, indent=1)[:9000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
