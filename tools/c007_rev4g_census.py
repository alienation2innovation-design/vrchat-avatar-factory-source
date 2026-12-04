"""Reproduce and census the ten rev-4f holes before applying H1-H3."""
from __future__ import annotations

import json
import subprocess
import types
from pathlib import Path

import numpy as np

from factory.avatar import c007_seamless as C
from factory.avatar import c5_derive as CURRENT_D
from tools import c007_rev4c_plan as R
from tools import c007_rev4f_plan as E


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev4g"
PATH = OUT / "BASELINE-HOLE-CENSUS.json"
BASELINE_COMMIT = "ac78ae64"


def _legacy_module():
    source = subprocess.check_output(
        ["git", "show", f"{BASELINE_COMMIT}:factory/avatar/c5_derive.py"],
        cwd=ROOT, text=True)
    module = types.ModuleType("c5_derive_rev4f_baseline")
    exec(compile(source, "c5_derive_rev4f_baseline.py", "exec"),
         module.__dict__)
    return module


def main():
    prepared = R._prepare_loops()
    assembled = C.assemble_ruled_pocket_surface(
        prepared["cut"], prepared["offset"]["vertices"],
        target_edge_length_m=prepared["target_edge"])
    contract = assembled["join_relaxation_contract"]
    relaxed = C.relax_join_rows(
        assembled["vertices"], zone=contract["zone"],
        above_row=contract["above_row"], join_rows=contract["join_rows"],
        reference_vertices=prepared["offset"]["vertices"],
        reference_faces=prepared["cut"]["cloth"]["faces"],
        rows=2, iterations=10)

    legacy = _legacy_module()
    points = np.asarray(relaxed["vertices"], float)
    faces = np.asarray(assembled["faces"], np.int64)
    used = np.unique(faces.ravel())
    remap = np.full(len(points), -1, np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    source_points = points[used]
    source_faces = remap[faces]
    lock, raw_rim = legacy.rim_lock(source_points, source_faces, 0.0004)
    dec_v, dec_f, _lock, stats = legacy.collapse_decimate(
        source_points, source_faces, lock, E.TARGET_FACES)
    pinned, distance, source_face_ids = legacy.SourceSurface(
        source_points, source_faces).closest(dec_v, k=96)
    vertex_zones = np.asarray(assembled["face_zone"], object)[
        np.asarray(source_face_ids, np.int64)]
    census = C._boundary_loop_census(
        pinned, dec_f, vertex_zones=vertex_zones,
        declared_interface_count=4)
    holes = [row for row in census if not row["declared_interface"]]
    for row in holes:
        row["origin_step"] = (
            "S2 collapse_decimate.make_manifold after topology-conflicting "
            "batch edge collapse")
        row["excluded_origins"] = [
            "rim resample replaced-face set (assembled surface had 4 loops)",
            "pocket cut discard (assembled surface had 4 loops)",
        ]
    if len(census) != 14 or len(holes) != 10:
        raise RuntimeError(
            f"rev4f census changed: {len(census)} loops, {len(holes)} holes")
    document = {
        "schema": "af-c007-hole-census/1",
        "baseline_commit": BASELINE_COMMIT,
        "baseline_ledger": E.LEDGER.relative_to(ROOT).as_posix(),
        "source_sha256": prepared["authority"]["glb_sha256"],
        "assembled_boundary_loop_sizes": sorted(
            map(len, CURRENT_D.boundary_loops_tri(faces)), reverse=True),
        "delivered_boundary_loop_sizes": sorted(
            map(len, CURRENT_D.boundary_loops_tri(dec_f)), reverse=True),
        "hole_count": len(holes),
        "holes": holes,
        "legacy_s2": {
            **stats,
            "raw_rim_vertices": int(raw_rim),
            "exact_shrinkwrap_max_mm": float(
                distance.max(initial=0.0) * 1000.0),
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    PATH.write_text(json.dumps(document, indent=2) + "\n", "utf-8")
    print(json.dumps(document, indent=2))


if __name__ == "__main__":
    main()
