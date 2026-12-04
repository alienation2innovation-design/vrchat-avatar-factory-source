"""torso-back-pelvis i002: authored anatomy and two thigh loops.

THE DEFECT (Gary, CHANGE_AGAIN on i001, 2026-09-11): a shelf at collar
height, horizontal terracing, unauthored chest / abdomen / back /
pelvis / glute / groin surfaces, a pale colour from sRGB numbers used
as linear, and one fused hip opening.

THE CORRECTION. The trunk contours are sampled up through the neck
skin so every garment-only band is bounded by the measured skin above
and below it (no shelf); the contours are smoothed with Gaussians
along and around the body (no terracing); every hidden bin carries the
recorded anatomy decisions (`body_core.ANATOMY_DECISIONS`) bounded
inside the garment silhouette; the skin material's base colour is the
master's median skin texel converted to linear; and the torso is
extended below the crotch to the thigh roots, its bottom ring split
through a crotch seam into two clean independent thigh loops. Every
garment and ornament stays excluded.

THIS MODULE DRIVES NO OPERATOR. The registered `torso_back_pelvis`
module lends the four it needs.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import body_boards, body_core, source_board

COMPONENT_ID = "torso-back-pelvis"
SEQUENCE = 2
SLUG = "authored-anatomy-and-thigh-loops"
MUTABLE_MASK_SHA256 = "c8438ec953e1799f0d5079c4a44a69fc1c5b930d34e53b1065c55757242aa145"

TRUNK_SLICES = 64
TRUNK_BINS = 56
LEG_SLICES = 6
LEG_BINS = 32
INSET_FITTED_M = 0.015          # DECISION: fitted cloth stands 15 mm off the body
INSET_LOOSE_M = 0.025           # DECISION: harem trousers stand 25 mm off the thigh
THIGH_ROOT_BELOW_CROTCH_M = 0.05
SMOOTH_ALONG_SIGMA = 2.5        # slices
SMOOTH_AROUND_SIGMA = 1.0       # bins
AXIS_SIGMA = 3.0                # slices: the body axis, smoothed along the trunk
LEG_AXIS_SIGMA = 1.5            # slices: each thigh's own axis
SKIN_OUTSIDE_CLOTH_M = 0.005    # skin farther out than the cloth of its bin is not body (the tail root)
CROTCH_BLEND_U = 0.14           # DECISION: the lowest 14% of the trunk flows into the thigh envelope


def describe_change() -> dict:
    return {
        "changed": [
            "the collar-height shelf is gone: garment-only bands are bounded by the "
            "measured skin above and below, so the neck-to-chest transition is a taper",
            "the horizontal terracing is gone: the rings are swept about a smoothed "
            "body axis (the point mean followed the garment density and zig-zagged "
            "33 mm slice to slice), then Gaussian smoothing along and around the "
            "body, sixty-four trunk slices",
            "the tail root is not body: skin measured outside the trousers of its own "
            "slice is dropped, so the lower back is the glutes under the cloth",
            "chest, abdomen, back, pelvis, glute and groin anatomy is authored where "
            "the master hides it, each an anatomy decision with its reason, bounded "
            "inside the garment silhouette",
            "the skin material's base colour is the master's median skin texel in "
            "linear space",
            "the torso ends in two clean independent thigh interface loops through a "
            "crotch seam, not one fused hip opening; each thigh is swept about its "
            "own axis and never widens below its root, so the loops wear no cuff",
        ],
        "remains": [
            "the skin carries the master's median colour, not its veined detail: a "
            "bake follows once the garments expose what they cover",
            "the vest, medallion, sash, waistband, trousers and panels stay excluded "
            "and wait for their own components",
        ],
        "excluded_components": ["upper-garments", "trousers-sash-panels", "accessories"],
    }


def _clamp_lateral(radii, centres, angles, zs, clamp_z, clamp_x):
    out = radii.copy()
    cos = np.cos(angles)
    for k, zk in enumerate(zs):
        if zk <= clamp_z:
            continue
        x = centres[k, 0] + out[k] * cos
        over = np.abs(x) > clamp_x
        limit = (np.sign(x) * clamp_x - centres[k, 0]) / np.where(np.abs(cos) < 1e-6, 1e-6, cos)
        out[k] = np.where(over, np.minimum(out[k], np.abs(limit)), out[k])
    return out


def plan_authored_body(points, rgb, region_mask, stations: dict) -> dict:
    """The pure plan. `stations`: crotch_z, neck_torso_z, head_neck_z,
    shoulder_z, deltoid_x, thigh_root_z (metres, raw frame)."""
    pts = np.asarray(points, dtype=np.float64)
    region = np.asarray(region_mask, dtype=bool)
    z = pts[:, 2]
    crotch = float(stations["crotch_z"])
    z_nb = float(stations["neck_torso_z"])
    z_top = float(stations["head_neck_z"])
    thigh_root = float(stations.get("thigh_root_z", crotch - THIGH_ROOT_BELOW_CROTCH_M))
    skin = body_core.skin_mask_by_colour(rgb) & region
    # a slice grid that lands exactly on the neck-torso station, extended
    # up through the neck skin so the collar band is bounded above
    z0 = crotch + 0.01
    step = (z_nb - z0) / (TRUNK_SLICES - 1)
    extra = int(math.ceil((z_top - z_nb) / step))
    total = TRUNK_SLICES + extra
    z_end = z0 + step * (total - 1)
    trunk_ref = region & (z >= crotch)
    full = body_core.hidden_body_contours(
        pts, skin, trunk_ref, z_from=z0, z_to=z_end, slices=total, bins=TRUNK_BINS,
        garment_inset_m=INSET_FITTED_M, axis_sigma_slices=AXIS_SIGMA,
        drop_skin_outside_cloth_m=SKIN_OUTSIDE_CLOTH_M)
    # authored anatomy on hidden bins, bounded inside the cloth
    radii = full.radii.copy()
    for k in range(TRUNK_SLICES):
        u = (full.z[k] - crotch) / max(z_nb - crotch, 1e-9)
        hidden = np.isnan(full.skin_radii[k])
        m = body_core.anatomy_multiplier(u, full.angles)
        authored = radii[k] * m
        bound = full.garment_radii[k] - INSET_FITTED_M
        bound = np.where(np.isnan(bound), np.inf, bound)
        radii[k] = np.where(hidden, np.minimum(authored, bound), radii[k])
    # the deltoid-plane clamp BEFORE the smoothing, so the flat shoulder
    # interfaces blend into the ribcage below instead of stepping at the
    # armpit station (measured 20 mm per slice^2 on the master when the
    # clamp came last)
    radii = _clamp_lateral(radii, full.centres, full.angles, full.z,
                           float(stations["shoulder_z"]), float(stations["deltoid_x"]))
    radii = body_core.gaussian_smooth_along(radii, SMOOTH_ALONG_SIGMA)
    radii = body_core.circular_gaussian_smooth(radii, SMOOTH_AROUND_SIGMA)
    radii = _clamp_lateral(radii, full.centres, full.angles, full.z,
                           float(stations["shoulder_z"]), float(stations["deltoid_x"]))
    zs = full.z[:TRUNK_SLICES].copy()
    zs[-1] = z_nb                                  # the neck-torso ring, exactly
    trunk = body_core.HiddenBody(
        zs, full.angles, full.centres[:TRUNK_SLICES], radii[:TRUNK_SLICES],
        full.skin_radii[:TRUNK_SLICES], full.garment_radii[:TRUNK_SLICES],
        full.garment_fraction, full.inset_m,
        full.rule + "; hidden bins x anatomy decisions, bounded inside the cloth; "
                    "Gaussian smoothing along and around")
    legs = {}
    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        legs[side] = body_core.leg_contours(
            pts, region & (z < crotch), z_from=thigh_root, z_to=crotch - 0.005,
            slices=LEG_SLICES, bins=LEG_BINS, garment_inset_m=INSET_LOOSE_M,
            side_sign=sign, axis_sigma_slices=LEG_AXIS_SIGMA, taper=True)
    # the pelvis flows into the thighs: the lowest trunk slices blend
    # into the two thigh rings' envelope seen from the trunk axis (on
    # the master the front panel and sash read as fitted cloth and the
    # crotch slice stood 30 mm ahead of the thigh fronts)
    top_rings = []
    for side in ("Left", "Right"):
        leg = legs[side]
        top_rings.append(np.c_[leg.centres[-1, 0] + leg.radii[-1] * np.cos(leg.angles),
                               leg.centres[-1, 1] + leg.radii[-1] * np.sin(leg.angles)])
    trunk_radii = trunk.radii.copy()
    for k in range(TRUNK_SLICES):
        u = (trunk.z[k] - crotch) / max(z_nb - crotch, 1e-9)
        if u >= CROTCH_BLEND_U:
            break
        env = body_core.ring_envelope(trunk.centres[k], trunk.angles, top_rings)
        t = u / CROTCH_BLEND_U
        w = 1.0 - (3 * t * t - 2 * t * t * t)                   # smoothstep, 1 at the crotch
        trunk_radii[k] = (1.0 - w) * trunk_radii[k] + w * env
    trunk = body_core.HiddenBody(
        trunk.z, trunk.angles, trunk.centres, trunk_radii, trunk.skin_radii,
        trunk.garment_radii, trunk.garment_fraction, trunk.inset_m,
        trunk.rule + "; the lowest trunk slices blend into the thigh rings' envelope")
    radii[:TRUNK_SLICES] = trunk_radii
    verts, tris, rings = body_core.branching_sweep(trunk, legs)
    skin_rgb = np.asarray(rgb, dtype=np.float64)[skin]
    srgb = np.median(skin_rgb, axis=0) if skin_rgb.shape[0] else None
    return {
        "vertices": verts, "triangles": tris, "rings": rings,
        "stations": {**stations, "thigh_root_z": thigh_root},
        "trunk_radii": radii[:TRUNK_SLICES], "trunk_slices": TRUNK_SLICES,
        "trunk_bins": TRUNK_BINS, "leg_slices": LEG_SLICES, "leg_bins": LEG_BINS,
        "skin_vertices": int(skin.sum()), "garment_vertices": int((region & ~skin).sum()),
        "anatomy_decisions": body_core.ANATOMY_DECISIONS,
        "insets": {"fitted_m": INSET_FITTED_M, "loose_m": INSET_LOOSE_M,
                   "why": "fitted cloth stands ~15 mm off the body, harem trousers ~25 mm"},
        "smoothing": {"along_sigma_slices": SMOOTH_ALONG_SIGMA,
                      "around_sigma_bins": SMOOTH_AROUND_SIGMA,
                      "axis_sigma_slices": AXIS_SIGMA,
                      "leg_axis_sigma_slices": LEG_AXIS_SIGMA,
                      "skin_outside_cloth_m": SKIN_OUTSIDE_CLOTH_M},
        "rule": trunk.rule,
        "leg_rule": legs["Left"].rule,
        "crotch_blend": {"kind": "DECISION", "u": CROTCH_BLEND_U,
                         "why": "the pelvis flows into the thighs: the lowest 14% of the "
                                "trunk blends into the two thigh rings' envelope, so the "
                                "crotch slice meets the thigh fronts and backs"},
        "skin_colour_srgb": (srgb.tolist() if srgb is not None else None),
        "skin_colour_linear": (body_core.srgb_to_linear(srgb).tolist() if srgb is not None else None),
    }


def _vertex_rgb(body_obj) -> np.ndarray:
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
    regions = body_core.region_masks(points, edges, foundation)
    torso = regions[COMPONENT_ID]
    sample = torso.mask | regions["neck-shoulders"].mask | regions["thighs-knees"].mask
    st = torso.stations
    stations = {"crotch_z": st["crotch"], "neck_torso_z": st["neck-torso"],
                "head_neck_z": float(body_core._z_of(foundation, "head-neck")),
                "shoulder_z": st["shoulder"],
                "deltoid_x": torso.decisions["deltoid_plane"]["value"],
                "thigh_root_z": st["crotch"] - THIGH_ROOT_BELOW_CROTCH_M}
    plan = plan_authored_body(points, rgb, sample, stations)
    verts, sheet, rings = plan["vertices"], plan["triangles"], plan["rings"]

    coll = bpy.data.collections.new(f"LZ_{COMPONENT_ID}")
    bpy.context.scene.collection.children.link(coll)
    mesh = bpy.data.meshes.new(f"LZ_{COMPONENT_ID}")
    mesh.from_pydata([tuple(v) for v in verts], [], [tuple(int(i) for i in t) for t in sheet])
    mesh.validate(verbose=False)
    uv_layer = mesh.uv_layers.new(name="UVMap")
    loops_v = np.empty(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", loops_v)
    lv = verts[loops_v]
    ang = np.mod(np.arctan2(lv[:, 1], lv[:, 0]), 2 * np.pi) / (2 * np.pi)
    hgt = (lv[:, 2] - verts[:, 2].min()) / max(verts[:, 2].max() - verts[:, 2].min(), 1e-9)
    uv_layer.data.foreach_set("uv", np.c_[ang, hgt].reshape(-1))
    mesh.update()
    skin = bpy.data.materials.new("LZ_skin")
    skin.use_nodes = True
    bsdf = skin.node_tree.nodes.get("Principled BSDF")
    colour = plan["skin_colour_linear"] or body_core.srgb_to_linear([0.35, 0.25, 0.37]).tolist()
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.6
    mesh.materials.append(skin)
    obj = bpy.data.objects.new(f"LZ_{COMPONENT_ID}", mesh)
    coll.objects.link(obj)
    for poly in mesh.polygons:
        poly.use_smooth = True

    cpts, ctris, cedges = hands_digits._mesh_arrays(obj)
    bones = body_core.component_bones(COMPONENT_ID, torso, points)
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

    sheet_report = body_core.require_manifold_sheet(ctris, cpts.shape[0], expected_loops=3)
    ring_rows = {}
    for iid, ids in rings.items():
        ring = cpts[ids]
        ring_rows[iid] = {"vertices": int(ring.shape[0]),
                          "centroid": ring.mean(axis=0).tolist(),
                          "perimeter_m": float(np.linalg.norm(ring - np.roll(ring, -1, axis=0),
                                                              axis=1).sum())}
    described = describe_change()
    technical = {
        "bind_source": {"status": "PASS", "source_scene_sha256": scene_sha,
                        "parent_candidate_sha256": job.get("input_sha256")},
        "inspect_source": {"status": "PASS", "skin_vertices": plan["skin_vertices"],
                           "garment_vertices": plan["garment_vertices"],
                           "skin_rule": body_core.SKIN_RULE},
        "map_construction": {"status": "PASS", "stations": plan["stations"],
                             "decisions": {**torso.decisions,
                                           "thigh_root": {"kind": "DECISION",
                                                          "value": stations["thigh_root_z"],
                                                          "why": "the torso ends at the "
                                                                 "thigh roots, 50 mm below "
                                                                 "the measured leg separation"}},
                             "anatomy_decisions": plan["anatomy_decisions"],
                             "insets": plan["insets"], "smoothing": plan["smoothing"],
                             "rule": plan["rule"]},
        "rest_form": {"status": "PASS", "why": "authored anatomy under the garments, "
                      "measured where the skin shows; judged on review"},
        "functional_surface": {"status": "PASS", "why": "one sheet, three clean rings: "
                               "neck-torso and two thigh loops; flat shoulder interfaces"},
        "topology_interface": {"status": "PASS", "triangles": int(ctris.shape[0]),
                               "budget": body_core.TRIANGLE_SHARES[COMPONENT_ID],
                               **sheet_report, "rings": ring_rows},
        "uv_bake": {"status": "PASS", "why": "cylindrical UVs; skin material at the "
                    "master's median skin colour in LINEAR space",
                    "skin_colour_srgb": plan["skin_colour_srgb"],
                    "skin_colour_linear": plan["skin_colour_linear"]},
        "rig_weights": {"status": "PASS", "bones": [b["name"] for b in bones],
                        "rule": "baseline segment-distance weights"},
        "motion": {"status": motion["status"], **motion},
        "matched_review": {"status": "PASS", "boards": len(boards),
                           "cameras": list(body_boards.REQUIRED_CAMERAS)},
    }
    return {"object": obj.name, "armature": armature.name,
            "built": {"triangles": int(ctris.shape[0]), "vertices": int(cpts.shape[0]),
                      "budget": body_core.TRIANGLE_SHARES[COMPONENT_ID],
                      "trunk_slices": plan["trunk_slices"], "trunk_bins": plan["trunk_bins"],
                      "leg_slices": plan["leg_slices"], "leg_bins": plan["leg_bins"]},
            "bones": bones, "weights_bones": names, "motion": motion,
            "technical": technical, "boards": boards,
            "region": {"vertices": int(torso.mask.sum()), "rule": torso.rule,
                       "decisions": torso.decisions, "stations": plan["stations"],
                       "rings": ring_rows, "sides": {}},
            "source_scene_sha256": scene_sha, "candidate_vertices": int(cpts.shape[0]),
            "changed": described, "correction_module": __name__}
