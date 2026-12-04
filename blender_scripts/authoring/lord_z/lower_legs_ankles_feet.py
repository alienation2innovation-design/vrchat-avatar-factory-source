"""The `lower-legs-ankles-feet` author: the registered `("author-component",
"lower-legs-ankles-feet")` action.

Everything except the operators lives in `body_core.author_candidate`
(the region rule from the foundation's stations, the cut, the
decimation with the interface rings pinned, the baseline bones and
weights, the sampled motion, the boards, the technical report). This
module lends the core its operators, saves the candidate inside the
inherited transaction, and files the stage report beside it.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

from blender_scripts.authoring import stage_report
from blender_scripts.authoring.lord_z import body_core, common
# THIS MODULE'S OWN LEASE ASSERTION. The writer census reads this import
# as the module taking the inherited transaction itself.
from factory.supervisor.lease import assert_inherited_transaction

COMPONENT_ID = "lower-legs-ankles-feet"
RECEIPT_SCHEMA = "af-lord-z-body-author-receipt/1"


def _ops():
    import bpy

    def open_blend(path):
        bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)

    def with_edit_bones(armature, fn):
        bpy.context.view_layer.objects.active = armature
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            fn(armature.data.edit_bones)
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")

    def render():
        bpy.ops.render.render(write_still=True)

    def update_view_layer():
        bpy.context.view_layer.update()

    return body_core.Ops(open_blend, with_edit_bones, render, update_view_layer)


def run(job: dict) -> dict:
    import bpy
    owner = assert_inherited_transaction(f"lord_z {COMPONENT_ID} author")
    if job.get("component") != COMPONENT_ID:
        raise common.JobError(f"job component {job.get('component')!r} is not {COMPONENT_ID}")
    staging = Path(job["staging"])
    staging.mkdir(parents=True, exist_ok=True)
    started = time.time()
    result = body_core.run_component(job, COMPONENT_ID, ops=_ops(), staging=staging)
    common.write_json_lf(staging / "technical.json", result["technical"])
    blend = staging / "candidate.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False, compress=True)
    report_path = stage_report.write_stage_report(
        blend, f"lord_z {COMPONENT_ID}", extra={"component": COMPONENT_ID,
                                                 "iteration": job.get("iteration")})
    sha, size = common.sha256_file(blend)
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "avatar_id": job["avatar_id"], "lineage_id": job["lineage_id"],
        "action": job["action"], "component": COMPONENT_ID,
        "iteration": job.get("iteration"),
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": hashlib.sha256(owner.encode("utf-8")).hexdigest(),
        "foundation_sha256": job.get("foundation_sha256"),
        "source_scene_sha256": result.get("source_scene_sha256"),
        "parent_candidate_sha256": result.get("parent_candidate_sha256"),
        "correction_module": result.get("correction_module"),
        "candidate": {"path": blend.name, "sha256": sha, "bytes": size,
                      "stage_report": report_path.name,
                      "object": result["object"], "armature": result["armature"],
                      "vertices": result["candidate_vertices"]},
        "region": result.get("region"),
        "built": result.get("built"),
        "bones": result.get("bones"),
        "motion": result.get("motion"),
        "boards": result.get("boards"),
        "changed": result.get("changed"),
        "seconds": round(time.time() - started, 3),
        "mutated_sources": False,
        "wrote_blend": True,
    }
    # the HOST writes the iteration receipt at job["receipt"] after the
    # producer returns; the author's own receipt lives in the staging
    common.write_json_lf(staging / "author-receipt.json", receipt, exclusive=True)
    return receipt
