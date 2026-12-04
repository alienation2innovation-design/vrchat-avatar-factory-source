"""c007 build order R1: apply the rev 4g H1 sliver merge to the join rows of the rev 12 plan and re-evaluate the gate table.
argv: 1 = zone pickle (tools.c007_rev12_zone), 2 = field cache, 3 = output pickle for the merged plan.
The 0.4 x target edge threshold is the build order's; no frozen limit is touched."""
from __future__ import annotations

import copy
import json
import pickle
import sys

import numpy as np

from factory.avatar import c007_seamless as C
from factory.avatar import c5_derive as D
from tools import c007_rev4c_plan as R
from tools.c007_rev7_gates import master_source
from tools.c007_rev7_orientation import jwrite
from tools.c007_rev12_gates import table
from tools.c007_rev12_join import build_zone, OUT

SLIVER_FRACTION = 0.4


def derived_zone_unchanged(before_v, before_f, before_vz, after_v, after_f, after_vz):
    sel = lambda v, f, z: {tuple(np.round(v[tri], 9).ravel().tolist()) for tri, zz in zip(f, z) if (np.asarray(zz) == C.UNDER_GARMENT_ZONE).all()}
    fz = lambda f, vz: np.asarray(vz, object)[f]
    a = {frozenset(map(tuple, np.round(before_v[t], 9).tolist())) for t, z in zip(before_f, fz(before_f, before_vz)) if (z == C.UNDER_GARMENT_ZONE).all()}
    b = {frozenset(map(tuple, np.round(after_v[t], 9).tolist())) for t, z in zip(after_f, fz(after_f, after_vz)) if (z == C.UNDER_GARMENT_ZONE).all()}
    return {"derived_faces_before": len(a), "derived_faces_after": len(b), "missing": len(a - b), "added": len(b - a)}


def main() -> int:
    prepared = R._prepare_loops(wall_cut=True)
    z = pickle.load(open(sys.argv[1], "rb"))
    field = pickle.load(open(sys.argv[2], "rb"))
    zv, zf, plane_z = np.asarray(z["vertices"], float), np.asarray(z["faces"], np.int64), float(z["plane_z"])
    loops = D.boundary_loops_tri(zf)
    on_plane = [int((np.abs(zv[np.asarray(lp), 2] - plane_z) < 1e-6).sum()) for lp in loops]
    hem = [loops[int(np.argmax(on_plane))]]
    prepared2 = copy.copy(prepared)
    prepared2["cut"] = {**prepared["cut"], "cloth": {**prepared["cut"]["cloth"], "vertices": zv, "faces": zf, "hem_loop": list(map(int, hem[0]))}}
    cv = np.asarray(prepared["cut"]["cloth"]["vertices"], float)
    cf = np.asarray(prepared["cut"]["cloth"]["faces"], np.int64)
    movable = np.ones(len(cv), bool)
    movable[list({x for lp in D.boundary_loops_tri(cf) for x in lp})] = False
    wrinkle_p95 = float(np.percentile(C._normal_highpass_mm(cv, cf)[movable], 95)) / 1000.0
    run = build_zone(prepared2, zv, "rev 12 plan + R1 join sliver merge")
    bv, bf, bvz = np.asarray(run["closed"]["vertices"], float), np.asarray(run["closed"]["faces"], np.int64), np.asarray(run["vertex_zones"], object)
    min_edge = SLIVER_FRACTION * float(prepared["target_edge"])
    m = C.merge_join_slivers(bv, bf, bvz, min_edge_m=min_edge)
    unchanged = derived_zone_unchanged(bv, bf, bvz, m["vertices"], m["faces"], m["vertex_zones"])
    run["closed"] = {**run["closed"], "vertices": m["vertices"], "faces": m["faces"]}
    run["vertex_zones"] = m["vertex_zones"]
    run["derived"] = {**run["derived"], "source_face_ids": np.asarray(run["derived"]["source_face_ids"], np.int64)[m["kept_vertex_ids"]]}
    after = C.sheet_orientation_report(zv, zf, source=master_source())
    gates = table(prepared, run, field, wrinkle_p95, after, "rev 12 plan + R1 join sliver merge")
    rep = {"schema": "af-c007-buildorder-r1/1", "threshold_mm": min_edge * 1000, "merge": m["report"], "derived_zone_faces": unchanged, "gates": gates}
    jwrite(OUT.parent / "c007-diagnostic" / "R1-sliver-merge.json", rep)
    pickle.dump({"closed": run["closed"], "vertex_zones": run["vertex_zones"]}, open(sys.argv[3], "wb"))
    brief = {n: {"status": gates[n]["status"], "problems": gates[n]["problems"][:3]} for n in gates["order"]}
    print(json.dumps({"merge": m["report"], "derived_zone": unchanged, "gates": brief, "G2": gates["G2_POST_S2"]["measurements"], "verdict": gates["verdict"]}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
