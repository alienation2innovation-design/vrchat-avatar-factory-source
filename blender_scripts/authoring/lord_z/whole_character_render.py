"""Diagnostic and checkpoint boards for the whole character.

Two entry points on one module, both delegating to `_render`, so the
registry key and the board kind cannot disagree.

Every row names the APPROVED VISUAL AUTHORITY -- the GLB, sha256
54cde75e28d6 -- and, when the derived .blend is the working proxy, names
it and its hash too. Gary's ruling: the proxy is
DERIVED_WORKING_PROXY_FOR_APPROVED_GLB and never APPROVED_VISUAL, and
every board must say which is which.

The manifest this writes is the one `factory/qa/boardevidence.py` reads,
and that module recomputes every digest from the bytes rather than
trusting a field here. A row is a claim; the evidence is the file.
"""
from __future__ import annotations

import time
from pathlib import Path

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import whole_character_boards as boards

RECEIPT_SCHEMA = "af-lord-z-whole-character-board/1"
MANIFEST_SCHEMA = "af-whole-character-board-manifest/1"
INSTRUMENT = "whole_character_render"
INSTRUMENT_VERSION = "2"


def _authority(job) -> dict:
    """Who the target is, and what the proxy is if one is in use."""
    row = {"approved_visual_authority": job["approved_visual_authority"]}
    proxy = job.get("derived_working_proxy")
    if proxy:
        row["derived_working_proxy"] = dict(proxy)
        row["derived_working_proxy"]["classification"] = (
            "DERIVED_WORKING_PROXY_FOR_APPROVED_GLB")
        row["derived_working_proxy"]["is_not"] = "APPROVED_VISUAL"
    return row


def _luminance(path) -> dict:
    """`factory.qa.luminance.measure` on the PNG just written.

    Read back through `bpy.data.images` because Blender's Python has no
    Pillow. `Image.pixels` on an 8-bit PNG returns the STORED (sRGB-
    encoded) bytes as floats, rows bottom-up; the measurement is
    order-invariant and takes encoded values, so both are fine. The
    receipt names the source so a host re-measurement can check it.
    """
    import bpy
    import numpy as np
    from factory.qa import luminance

    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        px = np.empty(len(image.pixels), dtype=np.float32)
        image.pixels.foreach_get(px)
        arr = px.reshape(image.size[1], image.size[0], image.channels)[::-1, :, :3]
        colourspace = str(image.colorspace_settings.name)
    finally:
        bpy.data.images.remove(image)
    row = luminance.measure(arr)
    row["pixel_source"] = f"bpy.data.images.load().pixels (colorspace {colourspace}); encoded values"
    return row


def _diagnostic_only_specs(job: dict, views, shown) -> tuple:
    """Camera specs for the labelled diagnostic-only close-ups.

    THE FRAME. The rig stands floor-at-zero; the candidate and the master
    are centred. The contract's `candidate_to_master_offset_m` moves the
    rig's BONE POSITIONS into the master frame to aim the camera. No
    object is transformed and nothing is saved.
    """
    import bpy

    from blender_scripts.authoring.lord_z import fast_preview
    from blender_scripts.authoring.lord_z import retopo_head
    from blender_scripts.authoring.lord_z import t4_donor

    rigs = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if not rigs:
        raise common.JobError(
            "the candidate file has no armature; a close-up aims at bones "
            "and cannot be framed without them")
    rig = max(rigs, key=lambda a: len(a.data.bones))
    segments = t4_donor.bone_segments(rig)
    contract = retopo_head.load_contract(job["repo_root"])
    offset = [float(v) for v in
              contract["interfaces"]["frame"]["candidate_to_master_offset_m"]]
    contract_path = (Path(job["repo_root"]) / "contracts" / "components"
                     / "lord-z" / "pre-authoring-geometry.json")
    specs = {name: fast_preview.close_up_spec(name, segments, offset)
             for name in views}
    frame = {
        "contract": {"path": str(contract_path.relative_to(job["repo_root"])),
                     "sha256": common.sha256_file(contract_path)[0]},
        "candidate_to_master_offset_m": offset,
        "applied_to": "rig bone positions only, to aim the close-up camera "
                      "in the master frame the subject sits in",
        "objects_transformed": [],
        "geometry_modified": False,
        "rig": {"object": rig.name, "bones": len(rig.data.bones),
                "matrix_world": [list(map(float, r)) for r in rig.matrix_world]},
        "subject_matrix_world": {
            name: [list(map(float, r)) for r in bpy.data.objects[name].matrix_world]
            for name in shown},
    }
    return frame, specs


def _render(job: dict, kind: str) -> dict:
    import bpy

    owner = common.transaction_owner(f"lord_z whole_character_render {kind}")
    cameras = job["review_cameras"]
    out_dir = Path(job["staging"]) / "boards"
    candidate_sha = job["candidate_sha256"]
    candidate_id = job.get("candidate_id") or candidate_sha[:12]
    started = time.time()

    wanted = (boards.diagnostic_boards(candidate_id,
                                       cameras=tuple(job["cameras"]),
                                       treatments=tuple(job["treatments"]))
              if kind == "diagnostic"
              else boards.checkpoint_boards(candidate_id))
    selected = sorted({r["camera_id"] for r in wanted})
    treatments = sorted({r["treatment"] for r in wanted})
    subset = {name: cameras[name] for name in selected if name in cameras}
    missing = [name for name in selected if name not in cameras]
    if missing:
        raise common.JobError(
            f"the foundation declares no camera for {missing}; a board "
            f"cannot invent a view")

    # DIAGNOSTIC-ONLY VIEWS. Close-ups aimed at bones (`fast_preview.
    # CLOSE_UPS`), rendered beside the canonical rows and NEVER among
    # them: the packet's cameras stay Gary's eight, and these rows are
    # labelled so nothing downstream can mistake one for a checkpoint view.
    diagnostic_only = [str(v) for v in (job.get("diagnostic_only_views") or [])]
    if diagnostic_only and kind != "diagnostic":
        raise common.JobError("a checkpoint has no diagnostic-only views")
    canonical_clash = [v for v in diagnostic_only if v in boards.CANONICAL_CAMERAS]
    if canonical_clash:
        raise common.JobError(
            f"{canonical_clash} are canonical cameras, not diagnostic-only "
            f"views; select them with `cameras` instead")
    candidate_objects = job.get("candidate_objects")

    rendered, extra_rendered, selection = {}, {}, {}
    frame, extra_specs, lighting = None, {}, None

    def _row(row, shown):
        path = Path(row["path"])
        digest, size = common.sha256_file(path)
        return {"path": str(path.relative_to(Path(job["repo_root"]))),
                "camera": row["camera"], "sha256": digest, "bytes": size,
                "visible_objects": shown, "luminance": _luminance(path)}

    # CANDIDATE FIRST: its rig and the contract frame define the
    # diagnostic-only specs, which the target then re-places from the
    # same numbers so the two camera blocks match.
    for subject, source in (("candidate", job["candidate_source"]),
                            ("meshy-target", job["target_source"])):
        if str(source["path"]).lower().endswith(".glb"):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.import_scene.gltf(filepath=str(source["path"]))
            report = render_common.scene_subject_report(subject)
        else:
            bpy.ops.wm.open_mainfile(filepath=str(source["path"]),
                                     load_ui=False)
            report = render_common.scene_subject_report(
                subject, candidate_objects if subject == "candidate" else None)
        shown, subject_of = report["allow_list"], report["subject_of"]
        selection[subject] = dict(report, source=str(source["path"]))
        if subject == "candidate" and diagnostic_only:
            frame, extra_specs = _diagnostic_only_specs(job, diagnostic_only, shown)
        for treatment in treatments:
            rows = render_common.render_all(out_dir, subset,
                                            treatment=treatment,
                                            prefix=f"{subject}",
                                            allow_list=shown,
                                            subject=subject,
                                            tile="whole-character",
                                            subject_of=subject_of)
            for camera_id, row in rows.items():
                rendered.setdefault((camera_id, treatment), {})[subject] = _row(row, shown)
            if extra_specs:
                rows = render_common.render_all(out_dir, extra_specs,
                                                treatment=treatment,
                                                prefix=f"diagnostic-only-{subject}",
                                                allow_list=shown,
                                                subject=subject,
                                                tile="whole-character",
                                                subject_of=subject_of)
                for camera_id, row in rows.items():
                    extra_rendered.setdefault((camera_id, treatment), {})[subject] = _row(row, shown)
            if treatment == "textured":
                lighting = render_common.lighting_block(bpy.context.scene)

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "operation_id": job.get("operation_id"),
        "candidate_sha256": candidate_sha,
        "kind": kind,
        "rows": [{"camera_id": camera_id, "treatment": treatment,
                  "scope": "whole-character", "subjects": subjects}
                 for (camera_id, treatment), subjects
                 in sorted(rendered.items())],
        "subject_selection": selection,
        "lighting": lighting,
        "diagnostic_only_views": {
            "canonical": False,
            "why": "close-ups aimed at rig bones for THIS diagnostic; not one "
                   "of the foundation's eight, absent from the packet, and "
                   "never a checkpoint view",
            "specs": extra_specs,
            "rows": [{"camera_id": camera_id, "treatment": treatment,
                      "scope": "whole-character", "subjects": subjects}
                     for (camera_id, treatment), subjects
                     in sorted(extra_rendered.items())],
        },
        "frame": frame,
    }
    manifest.update(_authority(job))

    packet = boards.packet_spec(
        candidate_id=candidate_id, defect_id=job.get("defect_id"),
        changed=job.get("changed") or [], remains=job.get("remains") or [],
        boards=[r["path"] for row in manifest["rows"]
                for r in row["subjects"].values()],
        kind=kind)

    receipt = {
        "schema": RECEIPT_SCHEMA,
        "avatar_id": job["avatar_id"],
        "lineage_id": job["lineage_id"],
        "action": job["action"],
        "component": job["component"],
        "instrument": INSTRUMENT,
        "instrument_version": INSTRUMENT_VERSION,
        "operation_id": job.get("operation_id"),
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": common.hashlib.sha256(
            owner.encode("utf-8")).hexdigest(),
        "manifest": manifest,
        "packet": packet,
        "seconds": round(time.time() - started, 3),
        "mutated_sources": False,
        "wrote_blend": False,
        "approves": "NOTHING.",
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt


def diagnostic(job: dict) -> dict:
    """Images that materially explain a measurement. Binding: nothing."""
    return _render(job, "diagnostic")


def checkpoint(job: dict) -> dict:
    """All eight cameras, all three treatments. Binding on Gary's word."""
    return _render(job, "checkpoint")
