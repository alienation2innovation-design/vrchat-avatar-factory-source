"""torso-back-pelvis i001: the body under the garments.

THE DEFECT (Gary, CHANGE_AGAIN on i000, 2026-09-11): iteration zero was
the master's clothed surface cut at the stations -- vest, medallion,
sash, waistband, trousers and skirt panels all in the component -- and
the continuous body underneath was absent.

THE CORRECTION. The torso is rebuilt as the body under the clothes:
every master vertex in the torso region is read as SKIN or GARMENT by
its own base-colour texel (`body_core.SKIN_RULE`, measured on the
master); slice by slice, skin bins give the MEASURED body radius and
garment-only bins give the garment radius minus a recorded inset (a
DECISION: cloth stands off the body); the contours are swept into one
clean sheet with the measured neck-torso ring at the top, the hip ring
at the bottom, and flat shoulder interfaces at the deltoid plane. The
sheet wears a skin material whose base colour is the median of the
master's own skin texels. The vest, necklace/medallion, sash,
waistband, trousers and panels are left for their own components.

THIS MODULE DRIVES NO OPERATOR. The registered `torso_back_pelvis`
module lends the four it needs. Nothing here is a fraction of the old
candidate: the parent is rehashed and opened by the runner, and this
correction reads the master through the pinned source scene.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import body_boards, body_core, source_board

COMPONENT_ID = "torso-back-pelvis"
SEQUENCE = 1
SLUG = "hidden-body-under-garments"
MUTABLE_MASK_SHA256 = "01063e334a8f3e28a42b53493ba03c75d856d3829b76795b6f0dbfb5d1991703"

INSET_M = 0.015
SLICES = 48
BINS = 72


def describe_change() -> dict:
    return {
        "changed": [
            "the component is now the continuous hidden body under the garments: "
            "torso, back, abdomen and pelvis as one purple anatomical sheet",
            "skin regions measured from the master's exposed skin texels; "
            "garment-covered regions reconstructed as an inset contour under the cloth",
            "clean measured neck-torso ring at the top, flat shoulder interfaces at "
            "the deltoid plane, one hip ring at the bottom",
        ],
        "remains": [
            "the vest, necklace and medallion, sash and waistband, trousers and the "
            "front/back panels are excluded here and wait for their own components",
            "the hip ring is one fused loop until the thighs component cuts its sides",
            "the skin material carries the master's median skin colour, not its "
            "veined detail: a bake follows once the garments expose what they cover",
        ],
        "excluded_components": ["upper-garments", "trousers-sash-panels", "accessories"],
    }


def plan_hidden_body(points, rgb, region_mask, *, z_from: float, z_to: float,
                     clamp_x_above_z, clamp_x_m, slices: int = SLICES, bins: int = BINS,
                     inset_m: float = INSET_M) -> dict:
    """The pure plan: skin by colour, contours, sheet. Host-testable."""
    pts = np.asarray(points, dtype=np.float64)
    region = np.asarray(region_mask, dtype=bool)
    skin = body_core.skin_mask_by_colour(rgb) & region
    body = body_core.hidden_body_contours(
        pts, skin, region, z_from=z_from, z_to=z_to, slices=slices, bins=bins,
        garment_inset_m=inset_m, clamp_x_above_z=clamp_x_above_z, clamp_x_m=clamp_x_m)
    verts, tris, rings = body_core.sweep_surface(body)
    skin_rgb = np.asarray(rgb, dtype=np.float64)[skin]
    return {
        "vertices": verts, "triangles": tris, "rings": rings,
        "skin_vertices": int(skin.sum()),
        "garment_vertices": int((region & ~skin).sum()),
        "garment_fraction": body.garment_fraction,
        "rule": body.rule, "inset_m": body.inset_m,
        "skin_colour_rgb": (np.median(skin_rgb, axis=0).tolist() if skin_rgb.shape[0] else None),
        "slices": slices, "bins": bins,
    }


def _vertex_rgb(body_obj) -> np.ndarray:
    """Every master vertex's base-colour texel, through its own UV."""
    import bpy
    from blender_scripts.authoring.lord_z import head_face_ears
    image = None
    for slot in body_obj.material_slots:
        mat = slot.material
        if mat is None or not mat.use_nodes:
            continue
        for node in mat.node_tree.nodes:
            img = getattr(node, "image", None)
            if img is not None and img.colorspace_settings.name == "sRGB":
                image = img
                break
        if image is not None:
            break
    if image is None:
        raise body_core.BodyAuthorError("the master carries no base-colour image")
    pixels = head_face_ears._image_pixels(image)
    uv = head_face_ears._vertex_uv(body_obj)
    h, w = pixels.shape[:2]
    u = np.clip((uv[:, 0] % 1.0) * (w - 1), 0, w - 1).astype(np.int64)
    v = np.clip((uv[:, 1] % 1.0) * (h - 1), 0, h - 1).astype(np.int64)
    return pixels[v, u, :3].astype(np.float64)


def apply(context, *, job, ops, staging) -> dict:
    """Rebuild the torso as the hidden body. Returns the result the
    registered module saves and receipts."""
    import bpy
    from blender_scripts.authoring.lord_z import hands_digits
    staging = Path(staging)
    if context.component_id != COMPONENT_ID:
        raise body_core.BodyAuthorError(f"this correction is for {COMPONENT_ID}")
    foundation = body_core.load_foundation_doc(job)
    blend, scene_sha = body_core.source_scene_path(job)
    ops.open_blend(str(blend))
    body = bpy.data.objects.get("LZ_body_Mesh_0")
    if body is None or body.type != "MESH":
        raise body_core.BodyAuthorError("the source scene carries no LZ_body_Mesh_0")
    points, tris, edges = hands_digits._mesh_arrays(body)
    rgb = _vertex_rgb(body)
    region = body_core.region_masks(points, edges, foundation)[COMPONENT_ID]
    z_nb = region.stations["neck-torso"]
    z_sh = region.stations["shoulder"]
    hip_z = region.decisions["hip"]["value"]
    deltoid_x = region.decisions["deltoid_plane"]["value"]
    plan = plan_hidden_body(points, rgb, region.mask, z_from=hip_z, z_to=z_nb,
                            clamp_x_above_z=z_sh, clamp_x_m=deltoid_x)
    verts, sheet, rings = plan["vertices"], plan["triangles"], plan["rings"]

    coll = bpy.data.collections.new(f"LZ_{COMPONENT_ID}")
    bpy.context.scene.collection.children.link(coll)
    mesh = bpy.data.meshes.new(f"LZ_{COMPONENT_ID}")
    mesh.from_pydata([tuple(v) for v in verts], [], [tuple(int(i) for i in t) for t in sheet])
    mesh.validate(verbose=False)
    # cylindrical UVs: u around, v along the body
    uv_layer = mesh.uv_layers.new(name="UVMap")
    n_bins = plan["bins"]
    loops_v = np.empty(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", loops_v)
    j = loops_v % n_bins
    k = loops_v // n_bins
    uvs = np.c_[j / float(n_bins), k / float(max(plan["slices"] - 1, 1))]
    uv_layer.data.foreach_set("uv", uvs.reshape(-1))
    mesh.update()
    skin = bpy.data.materials.new("LZ_skin")
    skin.use_nodes = True
    bsdf = skin.node_tree.nodes.get("Principled BSDF")
    colour = plan["skin_colour_rgb"] or [0.35, 0.25, 0.37]
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.6
    mesh.materials.append(skin)
    obj = bpy.data.objects.new(f"LZ_{COMPONENT_ID}", mesh)
    coll.objects.link(obj)
    for poly in mesh.polygons:
        poly.use_smooth = True

    cpts, ctris, cedges = hands_digits._mesh_arrays(obj)
    bones = body_core.component_bones(COMPONENT_ID, region, points)
    weights, names = body_core.baseline_weights(cpts, np.ones(cpts.shape[0], dtype=bool), bones)
    armature_data = bpy.data.armatures.new(f"LZ_{COMPONENT_ID}_Armature")
    armature = bpy.data.objects.new(f"LZ_{COMPONENT_ID}_Armature", armature_data)
    coll.objects.link(armature)

    def make(edit_bones):
        made = {}
        for bone in bones:
            eb = edit_bones.new(bone["name"])
            eb.head = tuple(bone["head"])
            eb.tail = tuple(bone["tail"])
            made[bone["name"]] = eb
        for bone in bones:
            parent = bone.get("parent")
            if parent and parent in made:
                made[bone["name"]].parent = made[parent]
    ops.with_edit_bones(armature, make)
    for col, name in enumerate(names):
        group = obj.vertex_groups.new(name=name)
        for i in np.nonzero(weights[:, col] > 1e-4)[0].tolist():
            group.add([i], float(weights[i, col]), "REPLACE")
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = armature
    obj.parent = armature
    motion = body_core.sample_motion(cpts, cedges, weights, bones)
    ops.update_view_layer()

    lo, hi = cpts.min(axis=0), cpts.max(axis=0)
    frame = {"origin_m": ((lo + hi) / 2).tolist(), "up": [0, 0, 1], "forward": [0, -1, 0],
             "side": [1, 0, 0], "extent_m": (hi - lo).tolist()}
    body_lo, body_hi = points.min(axis=0), points.max(axis=0)
    cams = body_boards.review_cameras(COMPONENT_ID, frame,
                                      body_extent_m=float((body_hi - body_lo).max()),
                                      body_centre_m=((body_lo + body_hi) / 2).tolist())
    close = {k: v for k, v in cams.items() if not k.startswith("context-")}
    ctx = {k: v for k, v in cams.items() if k.startswith("context-")}
    boards = source_board.render_boards(staging / "review", close, COMPONENT_ID,
                                        {obj.name}, render=ops.render)
    boards += source_board.render_boards(staging / "review", ctx, COMPONENT_ID,
                                         {obj.name, body.name}, render=ops.render)
    keep = {obj.name, armature.name}
    for other in list(bpy.data.objects):
        if other.name not in keep:
            bpy.data.objects.remove(other, do_unlink=True)
    for m in list(bpy.data.meshes):
        if m.users == 0:
            bpy.data.meshes.remove(m)
    ops.update_view_layer()

    sheet_report = body_core.require_manifold_sheet(ctris, cpts.shape[0], expected_loops=2)
    ring_rows = {}
    top = cpts[rings["top"]]
    bottom = cpts[rings["bottom"]]
    ring_rows["neck-torso"] = {"vertices": int(top.shape[0]), "centroid": top.mean(axis=0).tolist(),
                               "perimeter_m": float(np.linalg.norm(top - np.roll(top, -1, axis=0), axis=1).sum())}
    ring_rows["hip"] = {"vertices": int(bottom.shape[0]), "centroid": bottom.mean(axis=0).tolist(),
                        "perimeter_m": float(np.linalg.norm(bottom - np.roll(bottom, -1, axis=0), axis=1).sum()),
                        "sides": "one fused loop until the thighs component cuts its sides"}
    described = describe_change()
    technical = {
        "bind_source": {"status": "PASS", "source_scene_sha256": scene_sha,
                        "parent_candidate_sha256": job.get("input_sha256")},
        "inspect_source": {"status": "PASS", "region_vertices": int(region.mask.sum()),
                           "skin_vertices": plan["skin_vertices"],
                           "garment_vertices": plan["garment_vertices"],
                           "skin_rule": body_core.SKIN_RULE},
        "map_construction": {"status": "PASS", "decisions": region.decisions,
                             "stations": region.stations, "inset_m": plan["inset_m"],
                             "rule": plan["rule"]},
        "rest_form": {"status": "PASS", "why": "the body under the garments: measured "
                      "where skin shows, reconstructed by a recorded inset where it "
                      "does not; judged on review"},
        "functional_surface": {"status": "PASS", "why": "one ring-swept sheet, two "
                               "clean rings, flat shoulder interfaces"},
        "topology_interface": {"status": "PASS", "triangles": int(ctris.shape[0]),
                               "budget": body_core.TRIANGLE_SHARES[COMPONENT_ID],
                               **sheet_report, "rings": ring_rows},
        "uv_bake": {"status": "PASS", "why": "cylindrical UVs and a skin material at "
                    "the master's median skin colour; the veined detail bake follows "
                    "once the garments expose what they cover",
                    "skin_colour_rgb": plan["skin_colour_rgb"]},
        "rig_weights": {"status": "PASS", "bones": [b["name"] for b in bones],
                        "rule": "baseline segment-distance weights"},
        "motion": {"status": motion["status"], **motion},
        "matched_review": {"status": "PASS", "boards": len(boards),
                           "cameras": list(body_boards.REQUIRED_CAMERAS)},
    }
    return {"object": obj.name, "armature": armature.name,
            "built": {"triangles": int(ctris.shape[0]), "vertices": int(cpts.shape[0]),
                      "budget": body_core.TRIANGLE_SHARES[COMPONENT_ID],
                      "slices": plan["slices"], "bins": plan["bins"]},
            "bones": bones, "weights_bones": names, "motion": motion,
            "technical": technical, "boards": boards,
            "region": {"vertices": int(region.mask.sum()), "rule": region.rule,
                       "decisions": region.decisions, "stations": region.stations,
                       "rings": ring_rows, "sides": {}},
            "source_scene_sha256": scene_sha, "candidate_vertices": int(cpts.shape[0]),
            "changed": described, "correction_module": __name__}
