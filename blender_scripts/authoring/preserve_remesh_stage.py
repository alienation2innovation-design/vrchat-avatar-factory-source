# blender_scripts/authoring/preserve_remesh_stage.py
"""Stage: patch arrays in -> QuadriFlow arrays out. Saves nothing."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

assert_inherited_transaction("preserve_remesh_stage")

import bpy  # noqa: E402

from blender_scripts.authoring.preserve import job as J, remesh  # noqa: E402
from factory.preserve import formats  # noqa: E402


def main() -> None:
    job = J.load_job(J.job_path_from_argv())
    arrays, meta = formats.read_package(Path(job["inputs"]["patches"]))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    out_arrays, results = {}, []
    for k, patch in enumerate(meta["patches"]):
        Vq, Fq, quads, report = remesh.remesh_patch(
            arrays[f"V_{k}"], arrays[f"F_{k}"],
            target_faces=int(patch["target_faces"]),
            decimate_tris=int(patch["decimate_tris"]))
        out_arrays[f"Q_V_{k}"] = Vq; out_arrays[f"Q_F_{k}"] = Fq
        out_arrays[f"Q_QUADS_{k}"] = quads
        results.append({"name": patch["name"], "domain": patch["domain"], **report})
    formats.write_package(Path(job["outputs"]["package"]), out_arrays,
                          {"kind": "preserve-remesh", "source_sha256": job["source_sha256"],
                           "input_package_digest": meta["digest"], "results": results,
                           "use_mesh_symmetry": False, "blender_version": bpy.app.version_string,
                           "blender_build_hash": bpy.app.build_hash.decode() if isinstance(bpy.app.build_hash, bytes) else str(bpy.app.build_hash)})


main()
