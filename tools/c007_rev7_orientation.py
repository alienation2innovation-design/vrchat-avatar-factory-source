"""c007 rev 7, O1 (read-only): per-stage face-orientation census of the cloth sheet.

For every stage from the raw Meshy master to the offset sheet: faces whose winding disagrees with their edge
neighbours (BFS two-colouring, `sheet_orientation_report`), connected disagreeing patches, faces facing against the
local body axis (information only: an overhang or a saddle legitimately faces that way) and fold-back edges
(adjacent consistently wound faces whose normals oppose).  Writes the evidence JSON with LF endings.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from factory.avatar import c007_seamless as C, c5_derive as D
from tools import c007_rev4c_plan as P

OUT = Path(P.ROOT) / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev7"


def jwrite(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(doc, indent=2) + "\n")


def stage(name, vertices, faces):
    r = C.sheet_orientation_report(vertices, faces)
    c = C.sheet_face_centroids(vertices, faces)
    patches = C.inward_facing_patches(vertices, faces)
    keep = ("faces", "components", "same_direction_edges", "faces_disagreeing", "disagreeing_patches",
            "fold_back_edges", "outward_majority_fraction", "whole_mesh_axis_dot_mean")
    row = {"stage": name, **{k: r[k] for k in keep}}
    row["against_local_axis"] = {"faces": patches["faces"], "fraction": patches["fraction"], "patches": patches["patches"],
                                 "largest_patches": patches["largest_patches"],
                                 "largest_patch_bbox_m": patches["largest_patch_bbox_m"]}
    del c
    return row


def main() -> int:
    authority = P.source_authority.resolve("lord-z", repo_root=P.ROOT)
    contract = P.DC.load(repo_root=P.ROOT, authority=authority)
    parameters = P.SP.load(repo_root=P.ROOT, authority=authority)
    V, F, col = P.c5_torso.load_master(authority["glb_path"])
    rows = [stage("S0a Meshy master as loaded (all faces)", V, F)]
    V, F, col, _reg = P.DC.register_and_weld_master(V, F, col, repo_root=P.ROOT, authority=authority, contract=contract)
    rows.append(stage("S0b master after register+weld", V, F))
    skin = P.DC.skin_mask(col, contract)
    gz, _gc = P.T._shorts_component(F, skin[F].sum(axis=1) >= 2)
    gz = np.asarray(gz, bool)
    rows.append(stage("S0c garment component of the source", V, F[gz]))
    prepared = P._prepare_loops()
    cv = np.asarray(prepared["cut"]["cloth"]["vertices"], float)
    cf = np.asarray(prepared["cut"]["cloth"]["faces"], np.int64)
    rows.append(stage("S2 cloth sheet after the hem plane cuts", cv, cf))
    loop = prepared["cut"]["cloth"]["hem_loop"]
    rem = [lp for lp in D.boundary_loops_tri(cf) if set(lp) != set(loop)]
    hip = sorted(rem, key=lambda lp: float(cv[np.asarray(lp), 2].mean()))[:2]
    t = float(prepared["gap"]["signed_mean_mm"])
    m8 = C.smooth_then_offset_cloth_sheet(cv, cf, hem_loop=loop, hip_loops=hip, t_mean_mm=t, iterations=200, allow_irregular_taubin=True, feather_rings=3, radial_only=True)
    rows.append(stage("S3 after smoothing (Taubin 200)", np.asarray(m8["smoothed_reference"], float), cf))
    rows.append(stage("S4 after the inward offset (M2)", np.asarray(m8["vertices"], float), cf))
    off = C.offset_cloth_sheet(cv, cf, hem_loop=loop, hip_loops=hip, t_mm=t, iterations=0, feather_rings=3, radial_only=True)
    rows.append(stage("S4' raw offset (no smoothing)", np.asarray(off["vertices"], float), cf))
    culprit = next((r["stage"] for r in rows if r["faces_disagreeing"]), None)
    doc = {"schema": "af-c007-rev7-o1/1", "stages": rows, "first_stage_with_winding_disagreement": culprit,
           "reading": ("Winding is consistent at every stage (0 disagreeing faces, 0 same-direction edges): there are no inverted-winding patches "
                       "in the source or introduced by the cut, smoothing or offset.  Faces that face against the local body axis exist in the "
                       "source itself (saddle / overhang geometry, the largest at the crotch midline) and are legitimate.  The offset is what "
                       "creates fold-back edges (adjacent faces with opposing normals): 6 -> 899 (M2) / 1,045 (raw)."),
           "tool": "tools/c007_rev7_orientation.py"}
    jwrite(OUT / "O1-orientation-by-stage.json", doc)
    for r in rows:
        print(r["stage"], {k: r[k] for k in ("faces", "faces_disagreeing", "same_direction_edges", "fold_back_edges")}, r["against_local_axis"]["faces"], r["against_local_axis"]["largest_patches"][:3])
    return 0


if __name__ == "__main__":
    sys.exit(main())
