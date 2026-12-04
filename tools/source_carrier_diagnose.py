"""Read-only diagnostic of the faces a generic derive could not explain.  Rebuilds the trial decimation the final measurement round used (source + the derive's own measured pins), runs the whole-avatar detectors and,
for every unexplained face, reports its source-connected component, UV island, material, geometric crease, which protection rules touched its vertices and their neighbourhood, candidate versus source normals at the
matched samples, the source triangle each sample matched (and whether it belongs to the face's own component/island), a local-thickness estimate and the distance to the nearest baseline-flagged centre.

    python -m tools.source_carrier_diagnose --product P --source S.glb --sha256 H --work-dir W --out report.json

Writes only the report.  Never changes a parameter, a threshold or a candidate."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import source_preserving_carrier as SC  # noqa: E402
from factory.carrier import source_geometry as WB  # noqa: E402


def diagnose(spec: SC.Spec, log=print) -> dict:
    from tools import relay_fidelity_graft as GR
    S = SC.load_surface(spec)
    prm, ids, _ = SC.load_parameters(spec)
    Pw, Fw, cuv, cn, kept, wid = WB.source_mesh(S)
    nv = len(Pw)
    detail = np.zeros(nv, bool)
    detail[ids] = True
    pl = SC.decimate(S, spec, prm, detail, log)
    det = SC.detectors(S, spec, pl["arr"])
    bad = np.nonzero(det["col_un"] | det["sh_un"])[0]
    F_out = pl["Fw"]
    face_island = np.load(spec.face_island_path)
    base = np.load(spec.baseline_path)
    r_c = np.concatenate([Fw[:, 0], Fw[:, 1], Fw[:, 2]])
    c_c = np.concatenate([Fw[:, 1], Fw[:, 2], Fw[:, 0]])
    _, comp = connected_components(coo_matrix((np.ones(len(r_c)), (r_c, c_c)), shape=(nv, nv)), directed=False)
    locks = SC.base_locks(S, Pw, Fw, cuv, cn, kept, face_island, prm)
    locks["measured_detail"] = detail
    tree = cKDTree(Pw)
    radius = prm["eps_mm"] * 1e-3 * SC.DETAIL_RADIUS_EPS_MULT
    nrm_all = np.cross(Pw[Fw[:, 1]] - Pw[Fw[:, 0]], Pw[Fw[:, 2]] - Pw[Fw[:, 0]])
    nrm_all /= np.maximum(np.linalg.norm(nrm_all, axis=1, keepdims=True), 1e-30)
    vert_faces = {}
    inc = np.argsort(Fw.reshape(-1), kind="stable")
    flat = Fw.reshape(-1)[inc]
    starts = np.searchsorted(flat, np.arange(nv + 1))
    out = {"faces": [], "trial": {"triangles": int(len(F_out)), "pins": pl["pins"], "unexplained_colour": int(det["col_un"].sum()), "unexplained_shading": int(det["sh_un"].sum())},
           "baseline_flagged": {"colour": int(len(base["colour_centres"])), "shading": int(len(base["shading_centres"]))}}
    btree = cKDTree(base["shading_centres"]) if len(base["shading_centres"]) else None
    for f in bad:
        v = F_out[f]
        p = Pw[v]
        centre = p.mean(axis=0)
        arr1 = {"P": p, "F": np.arange(3).reshape(1, 3), "UV": pl["arr"]["cuv"][f], "N": pl["arr"]["cn"][f], "FM": np.zeros(1, np.int32), "cuv": pl["arr"]["cuv"][f][None], "cn": pl["arr"]["cn"][f][None]}
        sh1 = WB.shading_check(S, arr1)
        col1 = WB.colour_check(S, arr1)
        pos = np.einsum("sk,kc->sc", GR.BARY, p)
        gn = np.cross(p[1] - p[0], p[2] - p[0])
        area = float(np.linalg.norm(gn) / 2)
        gn = gn / max(np.linalg.norm(gn), 1e-30)
        nrm = np.einsum("sk,kc->sc", GR.BARY, pl["arr"]["cn"][f])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        res = S.query(pos, nrm, max_distance=0.02, facing_min=0.0)
        hit = ~res["miss"]
        tri_src = res["tri"][hit]
        # source face ids are indices into S.F_oriented; map matched triangles to component / island
        wf = wid[S.F_oriented[tri_src]] if len(tri_src) else np.zeros((0, 3), int)
        matched_comp = sorted({int(comp[w[0]]) for w in wf})
        matched_island = sorted({int(face_island[t]) for t in tri_src})
        own_verts_faces = np.unique(np.concatenate([inc[starts[x]:starts[x + 1]] // 3 for x in v]))
        own_comp = sorted({int(comp[x]) for x in v})
        own_island = sorted({int(face_island[kept[i]]) for i in own_verts_faces})
        ring = np.array(tree.query_ball_point(centre, r=radius), int)
        n_inc = nrm_all[own_verts_faces]
        crease = float(np.degrees(np.arccos(np.clip(n_inc @ n_inc.T, -1, 1))).max()) if len(n_inc) > 1 else 0.0
        near = np.array(tree.query_ball_point(centre, r=0.02), int)
        # local thickness: nearest source vertex on a face whose normal opposes this face's, within 2 cm
        nf = np.unique(np.concatenate([inc[starts[x]:starts[x + 1]] // 3 for x in near])) if len(near) else np.array([], int)
        opp_f = nf[(nrm_all[nf] @ gn) < -0.3]
        thick = float(np.min(np.linalg.norm(Pw[Fw[opp_f]].mean(axis=1) - centre, axis=1)) * 1000) if len(opp_f) else None
        rec = {"candidate_face": int(f), "source_welded_vertices": [int(x) for x in v], "centre_m": [round(float(c), 5) for c in centre], "candidate_area_mm2": round(area * 1e6, 3),
               "edge_mm": [round(float(np.linalg.norm(p[a] - p[b])) * 1000, 3) for a, b in ((0, 1), (1, 2), (2, 0))],
               "own_components": own_comp, "own_uv_islands": own_island, "matched_source_components": matched_comp, "matched_source_islands": matched_island,
               "matched_samples": int(hit.sum()), "samples": int(len(hit)), "matched_distance_mm_max": round(float(res["dist"][hit].max()) * 1000, 3) if hit.any() else None,
               "ambiguous_matches": int(res["amb"][hit].sum()) if hit.any() else 0,
               "matches_other_component_or_island": bool(set(matched_comp) - set(own_comp) or set(matched_island) - set(own_island)),
               "material": "single (the generic tool refuses multi-material sources)",
               "source_geometric_crease_deg_among_incident": round(crease, 2),
               "locks_on_own_vertices": {k: int(m[v].sum()) for k, m in locks.items()},
               "locks_within_pin_radius": {"vertices": int(len(ring)), **{k: int(m[ring].sum()) for k, m in locks.items()}, "radius_mm": round(radius * 1000, 3)},
               "own_vertices_all_pinned": bool(np.all(np.any([m[v] for m in locks.values()], axis=0))),
               "shading_max_deg_isolated": round(sh1["max_deg"], 2), "shading_flagged_isolated": bool(sh1["count"]), "colour_flagged_isolated": bool(col1["count"]),
               "candidate_vertex_normal_vs_face_normal_deg": [round(float(np.degrees(np.arccos(np.clip(float(pl["arr"]["cn"][f][k] @ gn), -1, 1)))), 2) for k in range(3)],
               "nearest_opposing_surface_mm": None if thick is None else round(thick, 3),
               "nearest_baseline_flagged_centre_mm": None if btree is None else round(float(btree.query(centre)[0]) * 1000, 3), "match_gate_mm": SC.MATCH_M * 1000}
        out["faces"].append(rec)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--product", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    r = diagnose(SC.Spec(product=a.product, source_path=a.source, source_sha256=a.sha256, work_dir=a.work_dir), lambda *x: print(*x, flush=True))
    Path(a.out).write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")
    print(json.dumps(r["trial"], default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
