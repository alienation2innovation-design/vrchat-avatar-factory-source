# -*- coding: utf-8 -*-
"""MEDALLION FIELD REPLACE: the exact approved artwork into the gem field.

Gary's rulings, 2026-09-21. The chest medallion's painted motif is WRONG
(a radial burst; the approved design is the cannabis leaf on the identity
sheet). We do not redraw it. The EXACT extracted artwork -- Source A, the
PRIMARY sheet's accessories-pendant field, sha256 c22a6dee.., 43x42 px --
replaces the medallion's inner green field on the REPAIRED candidate,
resampled with deterministic Lanczos. The gold rim and every texel outside
the field are preserved and that is PROVED (changed_outside_mask == 0),
geometry and UVs are proved frozen, and matched V2 before/after boards
are rendered from identical camera specs.

REFUSALS, before anything is touched (Gary's D13 ruling, 2026-09-21):
  * the candidate must be AUTOMATICALLY ELIGIBLE (`factory.qa.repaireligibility`):
    the output of an attested pendant-untangle run whose every technical gate
    passed, re-derived here from the receipt -- and Gary's visual acceptance of
    that exact repaired candidate must be on record; no ceremony, no discretion;
  * the artwork's sha256 must equal the ONE approved extraction;
  * the filter must be LANCZOS;
  * the field must be the pinned FIELD, byte for byte; no override;
  * the camera receipt must validate (`factory.qa.camerareceipt`): attested,
    made on THIS candidate, V2 lighting at +1.5 EV, the approved jewellery camera;
  * every texel that may change must be claimed ONLY by authorised field
    triangles (atlas-wide UV-alias containment) -- proved before writing;
  * before/after camera blocks must match, or nothing is written;
  * the receipt path must not exist.

WHAT THIS WRITES: one new PNG (the modified atlas), one new .blend (the
candidate with a COPIED material pointing at it), one PNG of the original
atlas as read back from the file, boards, and the receipt -- all inside its
own namespace. The candidate file it opened is never written. The vault
texture is never touched. No vertex, UV, normal, modifier, slot or
transform changes.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

# THIS MODULE'S OWN LEASE ASSERTION. The writer census reads this import
# as the module taking the inherited transaction itself; the dispatcher's
# assertion is defence in depth, not a substitute.
from factory.supervisor.lease import assert_inherited_transaction

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common

RECEIPT_SCHEMA = "af-lord-z-medallion-field-replace/1"
INSTRUMENT = "medallion_field"
INSTRUMENT_VERSION = "1"
ROUTE = "EXACT_ARTWORK_FIELD_REPLACE"

#: The field in the MASTER frame (Blender axes: x right, y depth (front = -y), z up).
#: Measured 2026-09-21 from the master's own texture projected through its UVs:
#: gem field radius 36.0 mm, rim 37-47 mm, centre (x 0.000, height 0.3826 m),
#: front surface at depth ~0.25 m. The disc plane band is generous because the
#: field is a dome (41.6 mm rim-to-apex).
FIELD = {"centre_m": [0.0, -0.25, 0.3826], "axis": [0.0, -1.0, 0.0], "up": [0.0, 0.0, 1.0],
         "radius_m": 0.036, "band_m": 0.03}


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _coord_hash(co) -> str:
    return hashlib.sha256(np.round(np.asarray(co, dtype=np.float64), 7).tobytes()).hexdigest()


def _mesh_arrays(me):
    n = len(me.vertices); co = np.empty(n * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    uv_layer = me.uv_layers.active
    if uv_layer is None:
        raise common.JobError("the candidate mesh has no UV layer; nothing could be written through it")
    nl = len(me.loops); uv = np.empty(nl * 2); uv_layer.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
    lv = np.empty(nl, dtype=np.int64); me.loops.foreach_get("vertex_index", lv)
    return co, uv, lv


def _freeze_snapshot(obj, skip_image=None) -> dict:
    import bpy
    me = obj.data
    co, uv, lv = _mesh_arrays(me)
    images = {}
    for im in bpy.data.images:
        if im.name == skip_image or im.size[0] == 0:
            continue
        px = np.empty(len(im.pixels), dtype=np.float32); im.pixels.foreach_get(px)
        images[im.name] = _sha_bytes(px.tobytes())
    return {"object": obj.name, "vertices": len(me.vertices), "polygons": len(me.polygons), "loops": len(me.loops),
            "coord_sha256": _coord_hash(co), "uv_sha256": _coord_hash(uv), "loop_vertex_sha256": _sha_bytes(lv.tobytes()),
            "material_slots": [m.name if m else None for m in me.materials],
            "modifiers": [m.name for m in obj.modifiers], "matrix_world": [list(map(float, r)) for r in obj.matrix_world],
            "images_sha256_of_pixels": images}


def _base_colour_image(obj):
    """The image feeding Principled Base Color on the object's first material."""
    for slot in obj.material_slots:
        mat = slot.material
        if mat is None or not mat.use_nodes:
            continue
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                inp = node.inputs.get("Base Color")
                if inp and inp.is_linked:
                    src = inp.links[0].from_node
                    if src.type == "TEX_IMAGE" and src.image is not None:
                        return mat, node, src, src.image
    raise common.JobError("no image feeds Principled Base Color on the candidate; the field cannot be located in an atlas")


def _pixels(im):
    px = np.empty(len(im.pixels), dtype=np.float32); im.pixels.foreach_get(px)
    return px.reshape(im.size[1], im.size[0], im.channels)[::-1].astype(np.float64)   # rows top-down


def _save_png(name, arr_topdown_rgb, path):
    """Write an 8-bit sRGB PNG from a top-down (H,W,3) 0..1 array and verify the round trip."""
    import bpy
    h, w = arr_topdown_rgb.shape[:2]
    im = bpy.data.images.new(name, w, h, alpha=False, float_buffer=False)
    im.colorspace_settings.name = "sRGB"
    rgba = np.concatenate([arr_topdown_rgb[::-1], np.ones((h, w, 1))], axis=2).astype(np.float32)
    im.pixels.foreach_set(rgba.ravel())
    im.filepath_raw = str(path); im.file_format = "PNG"; im.save()
    back = bpy.data.images.load(str(path), check_existing=False)
    try:
        arr = _pixels(back)[..., :3]
    finally:
        bpy.data.images.remove(back)
    return im, arr


def _shoot(out_dir, tag, cameras, obj, treatments=("textured",)):
    """Boards of ONE object under V2, from explicit camera specs (matched by construction)."""
    rows = {}
    for treatment in treatments:
        r = render_common.render_all(out_dir, cameras, treatment=treatment, prefix=f"{tag}-candidate",
                                     allow_list=[obj.name], subject="candidate", tile="whole-character",
                                     subject_of={obj.name: "candidate"})
        for cam, row in r.items():
            digest, size = common.sha256_file(row["path"])
            rows[f"{cam}|{treatment}"] = {"path": row["path"], "sha256": digest, "bytes": size, "camera": row["camera"]}
    return rows


def run_field_replace(job: dict) -> dict:
    import bpy
    from blender_scripts.authoring import stage_report
    from factory.qa import fieldreplace as FR
    from factory.qa import writerprovenance

    started = time.time(); timeline = []
    def mark(what): timeline.append({"t_s": round(time.time() - started, 1), "step": what})
    owner = assert_inherited_transaction("lord_z medallion_field replace")
    out_dir = Path(job["staging"]); boards_dir = out_dir / "boards"
    receipt_path = Path(job["receipt"])
    if receipt_path.exists():
        raise common.JobError(f"receipt already exists at {receipt_path}; a retry uses a fresh namespace")

    # ---- refusals ----
    from factory.qa import camerareceipt as CR
    from factory.qa import repaireligibility as RE
    cand = Path(job["candidate"]["path"]); cand_sha, cand_bytes = common.sha256_file(cand)
    # AUTOMATIC ELIGIBILITY, re-derived here from the attested repair receipt and Gary's
    # acceptance record; the launcher's record in the job is compared, never trusted instead.
    try:
        eligible = RE.resolve_repaired_candidate(job["repo_root"], job["repair_receipt"]["path"],
                                                 expected_source_sha256=job["expected_source_sha256"])
        acceptance = RE.gary_decision(job["repo_root"], eligible["candidate_sha256"], RE.MEDALLION_DECISION)
    except RE.EligibilityError as exc:
        raise common.JobError(f"candidate {cand_sha[:12]} is not eligible: {exc}")
    if eligible["candidate_sha256"] != cand_sha:
        raise common.JobError("the job's candidate is not the repair receipt's output")
    launcher_record = job.get("eligibility") or {}
    for key in ("candidate_sha256", "repair_receipt_sha256", "candidate_object", "source_sha256"):
        if launcher_record.get(key) != eligible.get(key):
            raise common.JobError(f"the job's eligibility record disagrees with the repair receipt on {key}; refusing")
    designation = eligible
    art = Path(job["artwork"]["path"]); art_sha, _ = common.sha256_file(art)
    FR.require_approved_artwork(art_sha, FR.APPROVED_ARTWORK_SHA256)
    if job["artwork"]["sha256"] != art_sha:
        raise common.JobError("artwork sha in the job does not match the file")
    if str(job.get("filter", "")).upper() != "LANCZOS":
        raise common.JobError(f"filter {job.get('filter')!r} is not LANCZOS; Gary chose LANCZOS")
    try:
        field = FR.require_pinned_field(job.get("field"), FIELD)
    except FR.FieldReplaceError as exc:
        raise common.JobError(str(exc))
    target_sha = (job.get("approved_visual_authority") or {}).get("sha256")
    try:
        cam = CR.validate_diagnostic_receipt(job["camera_specs_receipt"]["path"], candidate_sha256=cand_sha,
                                            target_sha256=target_sha, candidate_object=designation["candidate_object"])
    except CR.CameraReceiptError as exc:
        raise common.JobError(f"camera receipt refused: {exc}")
    if job["camera_specs_receipt"].get("sha256") != cam["receipt_sha256"]:
        raise common.JobError("the camera receipt changed since the launcher validated it")
    cameras = {n: job["review_cameras"][n] for n in job.get("cameras", ()) if n in job.get("review_cameras", {})}
    cameras.update(cam["specs"])
    if not cameras:
        raise common.JobError("no camera specs; matched boards need the same specs as the earlier diagnostic")

    # ---- open, isolate, freeze BEFORE ----
    bpy.ops.wm.open_mainfile(filepath=str(cand), load_ui=False)
    obj = bpy.data.objects.get(designation["candidate_object"])
    if obj is None or obj.type != "MESH":
        raise common.JobError(f"object {designation['candidate_object']!r} is not a mesh in the candidate")
    mat, bsdf, tex_node, image = _base_colour_image(obj)
    before = _freeze_snapshot(obj)
    atlas_before = _pixels(image)[..., :3]
    size = image.size[0]
    if image.size[0] != image.size[1]:
        raise common.JobError(f"the atlas is {image.size[0]}x{image.size[1]}; this instrument expects a square atlas")
    mark(f"opened {cand.name}; atlas {image.name} {size}x{size} colorspace {image.colorspace_settings.name}")
    boards_before = _shoot(boards_dir, "before", cameras, obj)
    mark("before boards")

    # ---- the field: faces in 3D, texels through UVs ----
    me = obj.data; me.calc_loop_triangles()
    co, uv, lv = _mesh_arrays(me)
    world = np.array(obj.matrix_world); co_w = co @ world[:3, :3].T + world[:3, 3]
    tris_loops = np.array([[l for l in t.loops] for t in me.loop_triangles], dtype=np.int64)
    tri_v = lv[tris_loops]                                     # (T,3) vertex ids
    P = co_w[tri_v]                                            # (T,3,3)
    cent = P.mean(axis=1)
    nrm = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    sel = FR.field_faces(cent, nrm, centre=field["centre_m"], axis=field["axis"], radius=field["radius_m"], band=field["band_m"])
    if sel.sum() == 0:
        raise common.JobError("the field selects no faces; the candidate is not where the master frame says the medallion is")
    uv_tris = uv[tris_loops[sel]]                              # (F,3,2)
    fidx, tx, ty, bary = FR.rasterise_uv_triangles(uv_tris, size)
    pts = (P[sel][fidx] * bary[:, :, None]).sum(axis=1)        # 3D point of each texel centre
    st = FR.project_to_field(pts, centre=field["centre_m"], axis=field["axis"], up=field["up"])
    # texel density: texels per metre along the field's UV edges -> the working raster size D
    e3 = np.linalg.norm(P[sel][:, 1] - P[sel][:, 0], axis=1); e2 = np.linalg.norm(uv_tris[:, 1] - uv_tris[:, 0], axis=1) * size
    dens = e2[e3 > 1e-6] / e3[e3 > 1e-6]
    D = int(np.ceil(np.percentile(dens, 95) * 2 * field["radius_m"]))
    D = max(D, 8)
    mark(f"field: {int(sel.sum())} faces, {len(tx)} texels, density p95 {float(np.percentile(dens, 95)):.0f} texel/m, working raster {D}")

    # ---- the artwork: exact pixels in, ONE deterministic Lanczos to D x D ----
    art_img = bpy.data.images.load(str(art), check_existing=False)
    try:
        art_px = _pixels(art_img)
        if art_img.channels != 4:
            raise common.JobError("the artwork must carry alpha (the ellipse mask)")
    finally:
        bpy.data.images.remove(art_img)
    art_res = FR.lanczos_resample_rgba(art_px, D, D)
    mark("artwork resampled")

    # ---- apply + proofs ----
    atlas_after, changed, counts = FR.apply_artwork(atlas_before, tx, ty, st, art_res, radius=field["radius_m"])
    mask = np.zeros((size, size), dtype=bool); mask[ty, tx] = True
    diff = FR.texel_diff(atlas_before, atlas_after, mask)
    if not diff["ok"]:
        raise common.JobError(f"changed_outside_mask = {diff['changed_outside_mask']}; refusing to write")
    # ATLAS-WIDE UV-ALIAS CONTAINMENT: every triangle of the object whose slot binds this
    # image, checked against every texel that would change. A texel also claimed by an
    # unauthorised triangle would be rewritten outside the field, so it refuses here.
    all_uv_tris = uv[tris_loops]
    tri_poly = np.array([t.polygon_index for t in me.loop_triangles], dtype=np.int64)
    poly_slot = np.empty(len(me.polygons), dtype=np.int64); me.polygons.foreach_get("material_index", poly_slot)
    slot_of_tri = poly_slot[tri_poly]
    def _slot_image(slot_index):
        m_ = me.materials[slot_index] if slot_index < len(me.materials) else None
        if m_ is None or not m_.use_nodes:
            return None
        for n_ in m_.node_tree.nodes:
            if n_.type == "BSDF_PRINCIPLED" and n_.inputs.get("Base Color") and n_.inputs["Base Color"].is_linked:
                src_ = n_.inputs["Base Color"].links[0].from_node
                return src_.image.name if src_.type == "TEX_IMAGE" and src_.image else None
        return None
    image_of_slot = {i: _slot_image(i) for i in range(len(me.materials))}
    containment = FR.alias_claimants(all_uv_tris, slot_of_tri, image_of_slot, size, changed,
                                     authorised_tris=np.nonzero(sel)[0], image=image.name)
    try:
        FR.require_contained(containment)
    except FR.FieldReplaceError as exc:
        raise common.JobError(str(exc))
    mark(f"alias containment: {containment['claims']} claims, {containment['foreign_claims']} foreign")
    out_dir.mkdir(parents=True, exist_ok=True)
    orig_png = out_dir / f"atlas-before-{image.name}.png"
    new_png = out_dir / f"atlas-after-{image.name}-medallion-field.png"
    mask_png = out_dir / "field-mask.png"
    _, orig_back = _save_png("af_atlas_before", atlas_before, orig_png)
    new_img, new_back = _save_png("af_atlas_after", atlas_after, new_png)
    _save_png("af_field_mask", np.repeat(mask[..., None], 3, axis=2).astype(np.float64), mask_png)
    roundtrip = {"before": FR.texel_diff(atlas_before, orig_back, np.zeros_like(mask))["changed_texels"],
                 "after": FR.texel_diff(atlas_after, new_back, np.zeros_like(mask))["changed_texels"]}
    if roundtrip["after"] != 0 or roundtrip["before"] != 0:
        raise common.JobError(f"PNG round trip altered texels {roundtrip}; a colour transform crept in")
    disk_diff = FR.texel_diff(orig_back, new_back, mask)         # the proof on the BYTES that were written
    mark("atlas written and proved")

    # ---- rebind on a COPY of the material; the original material and image are untouched ----
    mat_copy = mat.copy(); mat_copy.name = f"{mat.name}.medallion-field"
    for i, slot in enumerate(obj.material_slots):
        if slot.material is mat:
            obj.material_slots[i].material = mat_copy
    tex_copy = next(n for n in mat_copy.node_tree.nodes if n.type == "TEX_IMAGE" and n.image is image)
    tex_copy.image = new_img
    after = _freeze_snapshot(obj, skip_image=None)
    frozen = {k: before[k] == after[k] for k in ("vertices", "polygons", "loops", "coord_sha256", "uv_sha256", "loop_vertex_sha256", "modifiers", "matrix_world")}
    frozen["material_slot_count"] = len(before["material_slots"]) == len(after["material_slots"])
    frozen["original_images_unchanged"] = all(after["images_sha256_of_pixels"].get(k) == v for k, v in before["images_sha256_of_pixels"].items())
    if not all(frozen.values()):
        raise common.JobError(f"freeze proof failed: {frozen}")
    boards_after = _shoot(boards_dir, "after", cameras, obj)
    try:
        camera_digests = FR.require_matched_blocks(boards_before, boards_after)
    except (FR.FieldReplaceError, ValueError) as exc:
        raise common.JobError(f"before/after boards are not matched: {exc}")
    mark("after boards")

    blend = out_dir / "candidate.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False, compress=True)
    report_path = stage_report.write_stage_report(blend, "lord_z medallion_field replace", extra={"operation_id": job.get("operation_id")})
    blend_sha, blend_bytes = common.sha256_file(blend)
    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "medallion-field-replace", "route": ROUTE, "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": job.get("operation_id"), "avatar_id": job.get("avatar_id"), "blender_version": common.blender_version(),
        "transaction_owner_sha256": hashlib.sha256(owner.encode("utf-8")).hexdigest(), "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "input_candidate": {"path": str(cand), "sha256": cand_sha, "bytes": cand_bytes, "object": obj.name},
        "eligibility": eligible, "visual_acceptance": acceptance,
        "camera_receipt": {k: cam[k] for k in ("receipt_path", "receipt_sha256", "operation_id")},
        "alias_containment": containment,
        "artwork": {"path": str(art), "sha256": art_sha, "native_size_px": [int(art_px.shape[1]), int(art_px.shape[0])], "approved_by": "Gary Barrios, 2026-09-21 (Source A, LANCZOS)"},
        "filter": {"name": FR.FILTER, "a": 3, "working_raster_px": D, "sample": "bilinear lookup of the resampled raster at each texel's disc-plane position"},
        "field": field, "field_faces": int(sel.sum()), "texel_density_p95_per_m": float(np.percentile(dens, 95)),
        "atlas": {"name": image.name, "size": [size, size], "colorspace": str(image.colorspace_settings.name),
                  "before_png": {"path": str(orig_png), "sha256": common.sha256_file(orig_png)[0]}, "after_png": {"path": str(new_png), "sha256": common.sha256_file(new_png)[0]},
                  "mask_png": {"path": str(mask_png), "sha256": common.sha256_file(mask_png)[0]}, "png_roundtrip_changed_texels": roundtrip},
        "texel_counts": counts, "texel_diff_in_memory": diff, "texel_diff_on_disk": disk_diff,
        "freeze_proof": {"before": before, "after": after, "unchanged": frozen},
        "material": {"original": mat.name, "copy_bound": mat_copy.name, "original_image": image.name, "new_image": new_img.name},
        "boards": {"before": boards_before, "after": boards_after, "camera_digests": camera_digests, "lighting": render_common.lighting_block(bpy.context.scene)},
        "output": {"blend": str(blend), "sha256": blend_sha, "bytes": blend_bytes, "stage_report": str(report_path)},
        "timeline": timeline, "seconds": round(time.time() - started, 3),
        "wrote_blend": True, "mutated_sources": False,
        "approves": "NOTHING. Gary judges the boards; no promotion, Unity, publish or human test follows from this.",
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
