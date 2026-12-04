# -*- coding: utf-8 -*-
"""UV / MATERIAL VERIFICATION of a bound candidate (Gary 2026-09-22: "complete
UV/material verification").

READ-ONLY. The SUBJECT is the rig-bound candidate; the REFERENCE is the accepted
candidate it was bound from. Every clause is a refusal, and the numbers are
read off the file Unity will read, not off a record:

  * every polygon has a material slot that resolves to a material;
  * every material feeds Principled Base Color from an image with pixels;
  * every image the reference carries is present on the subject with the same
    pixel hash (binding moved no texel);
  * the UV layer exists, the per-loop UVs are identical to the reference's and
    every loop's UV lies inside the atlas [0,1] (or the count outside is the
    reference's own, never larger);
  * zero-area UV triangles are no more than the reference's own count;
  * the per-material face census equals the reference's.

Writes a receipt and an atlas-usage board (the UV islands over the atlas).
Approves nothing.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import medallion_field

RECEIPT_SCHEMA = "af-lord-z-uv-material-verify/1"
INSTRUMENT = "uv_material_verify"
INSTRUMENT_VERSION = "1"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _load(source: Path, name: str, tag: str):
    import bpy
    with bpy.data.libraries.load(str(source), link=False) as (src, dst):
        if name not in src.objects:
            raise common.JobError("%s carries no %s" % (source, name))
        dst.objects = [name]; dst.images = list(src.images); dst.materials = list(src.materials)
    obj = dst.objects[0]; obj.name = "af_%s" % tag
    bpy.context.scene.collection.objects.link(obj); bpy.context.view_layer.update()
    return obj, {im.name: im for im in dst.images if im is not None}


def _strip(n):
    if n is None:
        return None
    head, _, tail = n.rpartition(".")
    return head if tail.isdigit() and head else n


def _image_hashes(images):
    out = {}
    for name, im in images.items():
        if im.size[0] == 0:
            continue
        px = np.empty(len(im.pixels), dtype=np.float32); im.pixels.foreach_get(px)
        out[_strip(name)] = {"sha256_of_pixels": _sha(px.tobytes()), "size": [int(im.size[0]), int(im.size[1])], "channels": int(im.channels)}
    return out


def _uv_census(obj):
    me = obj.data; me.calc_loop_triangles()
    uv_layer = me.uv_layers.active
    if uv_layer is None:
        raise common.JobError("%s has no UV layer" % obj.name)
    nl = len(me.loops); uv = np.empty(nl * 2); uv_layer.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
    tris = np.array([[l for l in t.loops] for t in me.loop_triangles], dtype=np.int64)
    t = uv[tris]
    area = 0.5 * np.abs((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1]))
    outside = int(((uv < 0.0) | (uv > 1.0)).any(axis=1).sum())
    slots = np.empty(len(me.polygons), dtype=np.int64); me.polygons.foreach_get("material_index", slots)
    mats = [m.name if m else None for m in me.materials]
    census = {}
    for i, m in enumerate(mats):
        census[_strip(m) if m else "<none>"] = int((slots == i).sum())
    null_slot = int(sum(1 for i in range(len(mats)) if mats[i] is None and (slots == i).any())) + int((slots >= len(mats)).sum())
    return {"uv": uv, "uv_sha256": _sha(np.round(uv, 7).tobytes()), "loops": nl, "zero_area_uv_tris": int((area <= 1e-12).sum()), "loops_outside_unit": outside,
            "material_census": census, "null_slot_faces": null_slot, "materials": [_strip(m) for m in mats]}


def _material_bindings(obj):
    out = {}
    for slot in obj.material_slots:
        m = slot.material
        if m is None:
            out["<none>"] = {"base_colour_image": None, "nodes": False}; continue
        img = None
        if m.use_nodes:
            for n in m.node_tree.nodes:
                if n.type == "BSDF_PRINCIPLED" and n.inputs.get("Base Color") and n.inputs["Base Color"].is_linked:
                    src = n.inputs["Base Color"].links[0].from_node
                    if src.type == "TEX_IMAGE" and src.image is not None:
                        img = src.image
        out[_strip(m.name)] = {"base_colour_image": _strip(img.name) if img else None, "has_pixels": bool(img is not None and img.size[0] > 0), "nodes": bool(m.use_nodes)}
    return out


def _atlas_board(obj, images, path, size=1024):
    """The UV islands drawn over the base-colour atlas, as bpy pixels (no PIL in Blender)."""
    import bpy
    me = obj.data
    uv_layer = me.uv_layers.active
    nl = len(me.loops); uv = np.empty(nl * 2); uv_layer.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
    canvas = np.zeros((size, size, 4), dtype=np.float32); canvas[..., 3] = 1.0
    try:
        _m, _b, _n, base = medallion_field._base_colour_image(obj)
        px = np.empty(len(base.pixels), dtype=np.float32); px.reshape(base.size[1], base.size[0], base.channels)
        arr = px.reshape(base.size[1], base.size[0], base.channels)
        step = max(1, base.size[0] // size)
        small = arr[::step, ::step, :3][:size, :size]
        canvas[:small.shape[0], :small.shape[1], :3] = small * 0.5
    except Exception:
        pass
    xs = np.clip((uv[:, 0] * (size - 1)).astype(int), 0, size - 1); ys = np.clip((uv[:, 1] * (size - 1)).astype(int), 0, size - 1)
    canvas[ys, xs, :3] = (1.0, 1.0, 0.2)
    im = bpy.data.images.new("af_uv_board", size, size, alpha=False); im.pixels.foreach_set(canvas.ravel())
    im.filepath_raw = str(path); im.file_format = "PNG"; im.save(); bpy.data.images.remove(im)


def run_verify(job: dict) -> dict:
    import bpy
    from factory.qa import writerprovenance

    started = time.time(); operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "stage-uv-material-verify"; out_dir.mkdir(parents=True, exist_ok=True)
    problems, timeline = [], []
    def mark(what): timeline.append({"t_s": round(time.time() - started, 1), "step": what})

    subject = Path(job["subject"]["path"]); subject_sha, _ = common.sha256_file(subject)
    reference = Path(job["reference"]["path"]); reference_sha, _ = common.sha256_file(reference)
    if job["subject"].get("sha256") and job["subject"]["sha256"] != subject_sha:
        raise common.JobError("the subject is not the named bound candidate")
    if job["reference"].get("sha256") and job["reference"]["sha256"] != reference_sha:
        raise common.JobError("the reference is not the accepted candidate")
    bpy.ops.wm.read_homefile(use_empty=True)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    ref_obj, ref_images = _load(reference, "af_candidate", "reference")
    sub_obj, sub_images = _load(subject, "af_candidate", "subject")
    mark("loaded")
    ref_c = _uv_census(ref_obj); sub_c = _uv_census(sub_obj)
    ref_h = _image_hashes(ref_images); sub_h = _image_hashes(sub_images)
    sub_b = _material_bindings(sub_obj); ref_b = _material_bindings(ref_obj)
    if sub_c["null_slot_faces"]:
        problems.append("%d faces have no material" % sub_c["null_slot_faces"])
    for m, b in sub_b.items():
        if not b.get("has_pixels"):
            problems.append("material %r feeds Base Color from no image with pixels" % m)
    for name, h in ref_h.items():
        if name not in sub_h:
            problems.append("image %r is missing on the subject" % name)
        elif sub_h[name]["sha256_of_pixels"] != h["sha256_of_pixels"]:
            problems.append("image %r changed pixels on the subject" % name)
    if sub_c["uv_sha256"] != ref_c["uv_sha256"] or sub_c["loops"] != ref_c["loops"]:
        problems.append("the per-loop UVs differ from the reference (%d vs %d loops)" % (sub_c["loops"], ref_c["loops"]))
    if sub_c["loops_outside_unit"] > ref_c["loops_outside_unit"]:
        problems.append("%d loops lie outside the atlas, more than the reference's %d" % (sub_c["loops_outside_unit"], ref_c["loops_outside_unit"]))
    if sub_c["zero_area_uv_tris"] > ref_c["zero_area_uv_tris"]:
        problems.append("%d zero-area UV triangles, more than the reference's %d" % (sub_c["zero_area_uv_tris"], ref_c["zero_area_uv_tris"]))
    if sub_c["material_census"] != ref_c["material_census"]:
        problems.append("the per-material face census differs from the reference")
    if {k: v["base_colour_image"] for k, v in sub_b.items()} != {k: v["base_colour_image"] for k, v in ref_b.items()}:
        problems.append("material -> base-colour image bindings differ from the reference")
    board = out_dir / f"atlas-usage-{operation}.png"
    _atlas_board(sub_obj, sub_images, board)
    mark("census and board")
    verdict = "UV_MATERIAL_VERIFIED" if not problems else "UV_MATERIAL_VERIFY_FAILED"
    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "uv-material-verify", "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"), "lineage_id": job.get("lineage_id"), "blender_version": common.blender_version(), "read_only": True,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "subject": {"blend": str(subject), "sha256": subject_sha}, "reference": {"blend": str(reference), "sha256": reference_sha},
        "result": {"subject": {k: v for k, v in sub_c.items() if k != "uv"}, "reference": {k: v for k, v in ref_c.items() if k != "uv"},
                   "images_subject": sub_h, "images_reference": ref_h, "bindings_subject": sub_b, "bindings_reference": ref_b, "problems": problems},
        "boards": {"atlas_usage": str(board)}, "timeline": timeline, "verdict": verdict, "problems": problems,
        "output": {"candidate_written": False, "read_only": True},
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
