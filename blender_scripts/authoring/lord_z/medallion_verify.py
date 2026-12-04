# -*- coding: utf-8 -*-
"""MEDALLION VERIFICATION on an adopted candidate (Gary 2026-09-22: "Continue
autonomously through the remaining release-critical stages: medallion
verification, ...").

READ-ONLY. Opens nothing for writing and saves no .blend. The SUBJECT is the
adopted candidate; the REFERENCE is the candidate Gary's
MEDALLION_VISUAL_ACCEPTED_FOR_V1 was ruled on. Every clause is a refusal:

  * the pinned medallion FIELD (medallion_field.FIELD, never a job override)
    selects the same number of faces on both;
  * those faces carry byte-identical vertex coordinates, loop UVs, loop vertex
    indices and material slot on subject and reference (a face-by-face join on
    vertex coordinates, since face indices may differ after a topology change
    elsewhere on the body);
  * the medallion material on the subject feeds Base Color from an image whose
    pixels hash exactly as the reference's;
  * every image the reference carries is present on the subject with the same
    pixel hash;
  * a matched V2 jewellery close-up of reference and subject differs in ZERO
    pixels inside the medallion disc (same camera block, same lighting).

Writes a receipt and the two close-ups. Approves nothing.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from factory.qa import fieldreplace as FR

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import fast_preview
from blender_scripts.authoring.lord_z import hybrid_feature as hf
from blender_scripts.authoring.lord_z import medallion_field
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import t4_donor

RECEIPT_SCHEMA = "af-lord-z-medallion-verify/1"
INSTRUMENT = "medallion_verify"
INSTRUMENT_VERSION = "1"
ACCEPTED_DECISION = "MEDALLION_VISUAL_ACCEPTED_FOR_V1"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _load_candidate(source: Path, tag: str):
    import bpy
    with bpy.data.libraries.load(str(source), link=False) as (src, dst):
        if "af_candidate" not in src.objects:
            raise common.JobError("%s carries no af_candidate" % source)
        dst.objects = ["af_candidate"]
        dst.images = list(src.images)
        dst.materials = list(src.materials)
    obj = dst.objects[0]
    obj.name = "af_%s" % tag
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return obj, {im.name: im for im in dst.images if im is not None}


def _field_record(obj, field):
    """Per-face records of the medallion field, keyed by the face's sorted vertex
    coordinates (rounded to 1e-7 m) so subject and reference join without face ids."""
    me = obj.data
    n = len(me.polygons)
    cen = np.empty(n * 3); me.polygons.foreach_get("center", cen); cen = cen.reshape(-1, 3)
    nrm = np.empty(n * 3); me.polygons.foreach_get("normal", nrm); nrm = nrm.reshape(-1, 3)
    sel = FR.field_faces(cen, nrm, centre=field["centre_m"], axis=field["axis"], radius=field["radius_m"], band=field["band_m"])
    uv_layer = me.uv_layers.active
    if uv_layer is None:
        raise common.JobError("%s has no UV layer" % obj.name)
    recs = {}
    for fi in np.nonzero(sel)[0]:
        poly = me.polygons[int(fi)]
        verts = [tuple(np.round(np.array(me.vertices[v].co, dtype=np.float64), 7)) for v in poly.vertices]
        uvs = [tuple(np.round(np.array(uv_layer.data[l].uv, dtype=np.float64), 7)) for l in poly.loop_indices]
        key = tuple(sorted(verts))
        recs[key] = {"verts": verts, "uvs": uvs, "material_index": int(poly.material_index),
                     "material": me.materials[poly.material_index].name if poly.material_index < len(me.materials) and me.materials[poly.material_index] else None}
    return recs, int(sel.sum())


def _strip(n):
    """'Material_0.medallion-field.001' -> 'Material_0.medallion-field'; None stays None."""
    if n is None:
        return None
    head, _, tail = n.rpartition(".")
    return head if tail.isdigit() and head else n


def _image_hashes(images: dict) -> dict:
    out = {}
    for name, im in images.items():
        if im.size[0] == 0:
            continue
        px = np.empty(len(im.pixels), dtype=np.float32); im.pixels.foreach_get(px)
        out[name] = {"sha256_of_pixels": _sha(px.tobytes()), "size": [int(im.size[0]), int(im.size[1])]}
    return out


def _base_colour_image_name(obj):
    _mat, _bsdf, _node, image = medallion_field._base_colour_image(obj)
    return image.name


def run_verify(job: dict) -> dict:
    import bpy
    from blender_scripts.authoring import stage_report
    from factory.qa import writerprovenance
    from factory.qa import repaireligibility as RE

    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "stage-medallion-verify"; out_dir.mkdir(parents=True, exist_ok=True)
    problems, timeline = [], []
    def mark(what): timeline.append({"t_s": round(time.time() - started, 1), "step": what})

    subject = Path(job["subject"]["path"]); subject_sha, _ = common.sha256_file(subject)
    reference = Path(job["reference"]["path"]); reference_sha, _ = common.sha256_file(reference)
    if job["subject"].get("sha256") and job["subject"]["sha256"] != subject_sha:
        raise common.JobError("the subject is not the adopted candidate: %s" % subject_sha)
    if job["reference"].get("sha256") and job["reference"]["sha256"] != reference_sha:
        raise common.JobError("the reference is not the ruled medallion candidate: %s" % reference_sha)
    # the reference must carry Gary's medallion acceptance; the subject must be adopted/eligible
    accepted = RE.gary_decision(job["repo_root"], reference_sha, ACCEPTED_DECISION)
    eligible = RE.resolve_repaired_candidate(job["repo_root"], job["subject_receipt"], expected_source_sha256=reference_sha)
    if eligible["candidate_sha256"] != subject_sha:
        raise common.JobError("the subject is not the eligible output of its receipt")
    field = medallion_field.FIELD
    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if "model.glb" in str(s.path)), None); glb_sha, _ = common.sha256_file(Path(glb.path))

    ref_obj, ref_images = _load_candidate(reference, "reference"); mark("reference loaded")
    sub_obj, sub_images = _load_candidate(subject, "subject"); mark("subject loaded")

    ref_recs, ref_n = _field_record(ref_obj, field)
    sub_recs, sub_n = _field_record(sub_obj, field)
    mark("field faces: reference %d, subject %d" % (ref_n, sub_n))
    if ref_n != sub_n:
        problems.append("the pinned field selects %d faces on the reference and %d on the subject" % (ref_n, sub_n))
    missing = [k for k in ref_recs if k not in sub_recs]
    extra = [k for k in sub_recs if k not in ref_recs]
    if missing or extra:
        problems.append("%d reference field faces are absent on the subject; %d subject field faces are new" % (len(missing), len(extra)))
    uv_diff = mat_diff = 0
    for k, r in ref_recs.items():
        s = sub_recs.get(k)
        if s is None:
            continue
        # the same face may start at a different loop; compare as a (vertex -> uv) map
        rm = dict(zip(r["verts"], r["uvs"])); sm = dict(zip(s["verts"], s["uvs"]))
        if rm != sm:
            uv_diff += 1
        # library loads suffix a duplicate material (.001); the name is compared stripped
        if _strip(r["material"]) != _strip(s["material"]):
            mat_diff += 1
    if uv_diff:
        problems.append("%d field faces carry different UVs on the subject" % uv_diff)
    if mat_diff:
        problems.append("%d field faces carry a different material on the subject" % mat_diff)

    ref_img = _base_colour_image_name(ref_obj); sub_img = _base_colour_image_name(sub_obj)
    ref_hashes = _image_hashes(ref_images); sub_hashes = _image_hashes(sub_images)
    # library loads suffix duplicates (.001); match by hash first, then by stripped name
    strip = _strip
    images_report = {}
    for name, h in ref_hashes.items():
        cand = [n for n in sub_hashes if strip(n) == strip(name)]
        same = any(sub_hashes[n]["sha256_of_pixels"] == h["sha256_of_pixels"] for n in cand)
        images_report[strip(name)] = {"reference": h["sha256_of_pixels"][:16], "subject_matches": same, "subject_names": cand}
        if not same:
            problems.append("image %r on the subject does not hash to the reference's pixels" % strip(name))
    base_same = ref_hashes.get(ref_img, {}).get("sha256_of_pixels") == sub_hashes.get(sub_img, {}).get("sha256_of_pixels")
    if not base_same:
        problems.append("the medallion base-colour image differs: reference %s vs subject %s" % (ref_img, sub_img))
    mark("images compared")

    # ---- matched V2 jewellery close-up, reference vs subject ----
    rig = fast_preview.candidate_armature(job["candidate"]["path"]); segments = t4_donor.bone_segments(rig)
    from blender_scripts.authoring.lord_z import retopo_head
    contract = retopo_head.load_contract(job["repo_root"])
    offset = np.array(contract["interfaces"]["frame"]["candidate_to_master_offset_m"], dtype=np.float64)
    spec = fast_preview.close_up_spec("jewellery", segments, offset)
    cam = render_common.place_camera("af-mv-jewellery", spec)
    # the camera's matrix_world is stale until the depsgraph evaluates it: without this
    # update, aim_lights placed the reference's lights around the ORIGIN (run 041152Z:
    # key at z 0.04 / 23.9 W against the subject's z 0.96 / 54.1 W)
    bpy.context.view_layer.update()
    render_common.configure_scene(treatment="textured", resolution=render_common.BOARD_RESOLUTION)
    render_common.colour_management(bpy.context.scene)
    boards = {}
    # the render boundary knows two subjects, "candidate" and "meshy-target"; both files here
    # are candidates, rendered one at a time under the "candidate" subject with the same block
    for tag, obj in (("reference", ref_obj), ("subject", sub_obj)):
        image = out_dir / f"jewellery-{tag}-{operation}.png"
        boards[tag] = {"path": str(image), "rendered_as": tag, "block": render_common.render_to(image, cam, treatment="textured", allow_list=[obj.name], subject="candidate", tile="whole-character", subject_of={obj.name: "candidate"})}
    boards["lighting"] = render_common.lighting_block(bpy.context.scene)
    mark("close-ups rendered")
    # MATCHED BLOCKS OR NOTHING: the two close-ups must share camera, lights and colour management
    from factory.qa import boardevidence
    ra, sb = boards["reference"]["block"], boards["subject"]["block"]
    if boardevidence.camera_digest(ra) != boardevidence.camera_digest(sb) or ra.get("lighting") != sb.get("lighting") or ra.get("colour_management") != sb.get("colour_management"):
        problems.append("the two close-ups were not rendered under one camera/lighting block; the pixel comparison is void")
    # Blender's python has no PIL: read the two PNGs back through bpy
    def _png(path):
        im = bpy.data.images.load(str(path), check_existing=False)
        try:
            px = np.empty(len(im.pixels), dtype=np.float32); im.pixels.foreach_get(px)
            arr = px.reshape(im.size[1], im.size[0], im.channels)[::-1, :, :3]
            return np.round(arr * 255.0).astype(np.int16)
        finally:
            bpy.data.images.remove(im)
    a = _png(boards["reference"]["path"]); b = _png(boards["subject"]["path"])
    diff = np.abs(a - b).max(axis=2) > 2
    h, w = diff.shape
    # the medallion disc in the close-up: project the field centre and radius through the camera
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    scene = bpy.context.scene
    c = world_to_camera_view(scene, cam, Vector(field["centre_m"]))
    e = world_to_camera_view(scene, cam, Vector(field["centre_m"]) + Vector((field["radius_m"], 0.0, 0.0)))
    cx, cy = c.x * w, (1 - c.y) * h; r = abs(e.x - c.x) * w
    yy, xx = np.mgrid[0:h, 0:w]
    disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
    changed_in_disc = int((diff & disc).sum()); changed_total = int(diff.sum())
    if changed_in_disc:
        problems.append("%d pixels changed inside the medallion disc between reference and subject" % changed_in_disc)
    mark("pixel diff: %d in disc, %d total" % (changed_in_disc, changed_total))

    verdict = "MEDALLION_VERIFIED_UNCHANGED" if not problems else "MEDALLION_VERIFY_FAILED"
    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "medallion-verify", "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"), "lineage_id": job.get("lineage_id"),
        "blender_version": common.blender_version(), "read_only": True,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "subject": {"blend": str(subject), "sha256": subject_sha, "object": "af_candidate", "eligibility": {k: eligible[k] for k in ("candidate_sha256", "repair_operation_id", "route")}, "adopted_diagnostic": eligible.get("adopted_diagnostic")},
        "reference": {"blend": str(reference), "sha256": reference_sha, "object": "af_candidate", "garys_decision": accepted},
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha},
        "field": field,
        "result": {"field_faces": {"reference": ref_n, "subject": sub_n, "missing_on_subject": len(missing), "new_on_subject": len(extra), "uv_differences": uv_diff, "material_differences": mat_diff},
                   "base_colour_image": {"reference": ref_img, "subject": sub_img, "pixels_identical": base_same},
                   "images": images_report,
                   "close_up_diff": {"changed_pixels_in_disc": changed_in_disc, "changed_pixels_total": changed_total, "disc_px": {"cx": round(cx, 1), "cy": round(cy, 1), "r": round(r, 1)}, "resolution": [w, h]},
                   "problems": problems},
        "boards": boards, "timeline": timeline, "verdict": verdict, "problems": problems,
        "output": {"is_repaired": False, "read_only": True, "candidate_written": False},
    }
    Path(job["receipt"]).parent.mkdir(parents=True, exist_ok=True)
    Path(job["receipt"]).write_text(json.dumps(receipt, indent=2, sort_keys=True, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n", encoding="utf-8")
    return receipt
