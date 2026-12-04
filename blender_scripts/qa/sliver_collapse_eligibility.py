# -*- coding: utf-8 -*-
"""SLIVER EDGE-COLLAPSE ELIGIBILITY (Gary's ruling, 2026-09-20). READ-ONLY.

Gary authorised ONE manual-retopology primitive at the pendant fold on
the panels1 repair candidate: collapse the measured shortest edge of
face 32186, and REFUSE WITHOUT MUTATION unless that edge

  * is an interior manifold edge;
  * is not a material, UV, sharp, ownership or declared-interface boundary;
  * has a disk-like local vertex star (the edge-collapse link condition:
    the two endpoints share EXACTLY the two apex vertices of the edge's
    two faces -- a third common neighbour turns the collapse into a
    non-manifold fin);
  * can be collapsed without reversing neighbouring faces.

This instrument answers those four questions on an in-memory copy and
then SIMULATES the collapse at each admissible position on a further
copy, so the refusal (or the go) is measured, not argued. It opens the
candidate .blend, never saves it, never writes a .blend, and prints one
JSON document between AF_SLIVER_BEGIN / AF_SLIVER_END markers for the
host to capture. It is not a writer and takes no lease.

    blender -b --python-exit-code 3 -P blender_scripts/qa/sliver_collapse_eligibility.py -- \
        --blend <candidate.blend> --face 32186 [--expected-sha <sha256>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

UV_CONTINUITY_TOL = 1e-4          # UV units; a real seam is orders of magnitude larger
INTERFACE_CLEARANCE_M = 0.020     # the declared 20 mm interface neighbourhoods


def _uv_spread_at(v, faces, uv):
    """Max UV distance between this vertex's loops on the given faces."""
    us = np.array([tuple(l[uv].uv) for f in faces for l in f.loops if l.vert is v], dtype=np.float64)
    return float(np.linalg.norm(us.max(axis=0) - us.min(axis=0))) if len(us) > 1 else 0.0


def inspect(blend: Path, face_index: int, expected_sha):
    import bmesh
    import bpy
    from blender_scripts.authoring.lord_z import hybrid_feature as hf
    from blender_scripts.authoring.lord_z import retopo_head

    sha = hashlib.sha256(blend.read_bytes()).hexdigest()
    if expected_sha and expected_sha != sha:
        raise SystemExit("input is not the ruled candidate: %s" % sha)
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    cand = bpy.data.objects["af_candidate"]
    master = bpy.data.objects["af_master"]
    master_tree = hf._tree(master)
    bm = hf._bm(cand)                                   # an in-memory copy of the mesh; the object is never written
    uv = bm.loops.layers.uv.active
    auth = bm.faces.layers.int.get("af_auth")
    face = bm.faces[face_index]
    contract = retopo_head.load_contract(str(REPO))
    offset = np.array(contract["interfaces"]["frame"]["candidate_to_master_offset_m"], dtype=np.float64)
    fc = np.array(face.calc_center_median())
    interfaces = {}
    for name, itf in contract["interfaces"].items():
        if not isinstance(itf, dict) or "loop" not in itf:
            continue                                    # only the declared rings (neck, wrist-left, wrist-right)
        pts = np.array(itf["loop"]["ordered_points_m"], dtype=np.float64) - offset
        interfaces[name] = round(float(np.linalg.norm(pts - fc, axis=1).min()) * 1000, 2)

    edges = []
    for e in sorted(face.edges, key=lambda e: e.calc_length()):
        a, b = e.verts
        link = list(e.link_faces)
        apexes = {v for f in link for v in f.verts} - {a, b}
        common = {e2.other_vert(a) for e2 in a.link_edges} & {e2.other_vert(b) for e2 in b.link_edges}
        extra_common = common - apexes
        uv_spread = {str(v.index): round(_uv_spread_at(v, link, uv), 6) for v in (a, b)} if uv else {}
        star_spread = {str(v.index): round(_uv_spread_at(v, list(v.link_faces), uv), 6) for v in (a, b)} if uv else {}
        rules = {
            "interior_manifold_edge": bool(e.is_manifold and not e.is_boundary and len(link) == 2),
            "not_material_boundary": len({f.material_index for f in link}) == 1,
            "not_uv_boundary": bool(uv is not None and all(s <= UV_CONTINUITY_TOL for s in uv_spread.values())),
            "not_sharp": bool(e.smooth and not e.seam),
            "not_ownership_boundary": (len({f[auth] for f in link}) == 1) if auth else True,
            "not_declared_interface_boundary": all(d > INTERFACE_CLEARANCE_M * 1000 for d in interfaces.values()),
            "endpoints_manifold_interior": bool(a.is_manifold and b.is_manifold and not a.is_boundary and not b.is_boundary),
            "disk_like_star_link_condition": len(extra_common) == 0 and len(apexes) == 2,
        }
        edges.append({
            "edge": [a.index, b.index], "length_mm": round(e.calc_length() * 1000, 4),
            "link_faces": [{"index": f.index, "verts": [v.index for v in f.verts], "material": f.material_index,
                            "af_auth": (f[auth] if auth else None), "smooth": f.smooth} for f in link],
            "seam": e.seam, "smooth": e.smooth,
            "endpoint_stars": {str(v.index): {"link_faces": len(v.link_faces), "link_edges": len(v.link_edges),
                                              "manifold": v.is_manifold, "boundary": v.is_boundary} for v in (a, b)},
            "apex_vertices": sorted(v.index for v in apexes),
            "common_neighbours": sorted(v.index for v in common),
            "extra_common_neighbours_beyond_apexes": sorted(v.index for v in extra_common),
            "uv_spread_across_link_faces": uv_spread, "uv_spread_across_whole_star": star_spread,
            "rules": rules, "eligible": all(rules.values()),
        })
    shortest = edges[0]

    # ---- simulate the collapse of the SHORTEST edge on a further copy ------------------
    a_i, b_i = shortest["edge"]
    a, b = bm.verts[a_i], bm.verts[b_i]
    positions = {"endpoint_a": a.co.copy(), "endpoint_b": b.co.copy(), "midpoint": (a.co + b.co) / 2}
    for k in list(positions):
        loc = master_tree.find_nearest(positions[k])[0]
        if loc is not None:
            positions[k + "_on_master"] = loc
    sims = {}
    for name, pos in positions.items():
        bm2 = bm.copy()
        bm2.verts.ensure_lookup_table(); bm2.faces.ensure_lookup_table()
        a2, b2 = bm2.verts[a_i], bm2.verts[b_i]
        star = [f for f in (set(a2.link_faces) | set(b2.link_faces)) if not (a2 in f.verts and b2 in f.verts)]
        # normals before, keyed by the face's vertex set with the edge's endpoints folded to one id
        fold = lambda vs: frozenset(a_i if i == b_i else i for i in vs)
        before_n = {fold(v.index for v in f.verts): f.normal.copy() for f in star}
        bmesh.ops.pointmerge(bm2, verts=[a2, b2], merge_co=pos)
        bm2.verts.ensure_lookup_table(); bm2.edges.ensure_lookup_table(); bm2.faces.ensure_lookup_table()
        survivor = next(v for v in (a2, b2) if v.is_valid)
        flipped, degenerate, dev = 0, 0, []
        for f in survivor.link_faces:
            key = fold(a_i if v is survivor else v.index for v in f.verts)
            old = before_n.get(key)
            if f.calc_area() < 1e-12:
                degenerate += 1
            elif old is not None and f.normal.dot(old) < 0:
                flipped += 1
            dev.append(float(master_tree.find_nearest(f.calc_center_median())[3] or 0.0) * 1000)
        nonman = [[v.index for v in ed.verts] for ed in bm2.edges if len(ed.link_faces) > 2]
        seen, dup = set(), 0
        for f in bm2.faces:
            k = frozenset(v.index for v in f.verts)
            dup += k in seen; seen.add(k)
        sims[name] = {"position_m": [round(float(x), 6) for x in pos], "faces_after": len(bm2.faces),
                      "non_manifold_edges": nonman, "boundary_edges": sum(1 for ed in bm2.edges if len(ed.link_faces) == 1),
                      "duplicate_faces": dup, "degenerate_star_faces": degenerate, "reversed_star_faces": flipped,
                      "star_faces_matched_to_before": sum(1 for f in survivor.link_faces
                                                          if fold(a_i if v is survivor else v.index for v in f.verts) in before_n),
                      "star_deviation_to_master_mm": {"max": round(max(dev), 3), "mean": round(float(np.mean(dev)), 3)},
                      "would_pass_topology": not nonman and not dup and not degenerate and not flipped}
        bm2.free()
    bm.free()
    verdict = "ELIGIBLE" if shortest["eligible"] else "INELIGIBLE"
    failed = [k for k, v in shortest["rules"].items() if not v]
    return {
        "schema": "af-sliver-collapse-eligibility/1", "read_only": True, "wrote_blend": False, "mutated_candidate": False,
        "input": {"blend": str(blend), "sha256": sha}, "target_face": face_index,
        "interfaces_distance_mm": interfaces, "uv_continuity_tolerance": UV_CONTINUITY_TOL,
        "edges_shortest_first": edges, "shortest_edge": shortest["edge"], "shortest_edge_mm": shortest["length_mm"],
        "failed_rules": failed, "simulated_collapse_of_shortest_edge": sims,
        "any_position_passes_topology": any(s["would_pass_topology"] for s in sims.values()),
        "verdict": verdict,
    }


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--face", type=int, required=True)
    ap.add_argument("--expected-sha", default=None)
    args = ap.parse_args(argv)
    doc = inspect(Path(args.blend), args.face, args.expected_sha)
    print("AF_SLIVER_BEGIN")
    print(json.dumps(doc, indent=2))
    print("AF_SLIVER_END")


if __name__ == "__main__":
    main()
