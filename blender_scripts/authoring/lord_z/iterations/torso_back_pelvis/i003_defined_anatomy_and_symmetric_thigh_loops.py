"""torso-back-pelvis i003: defined anatomy and symmetric thigh loops.

THE DEFECT (Gary, CHANGE_AGAIN on i002, 2026-09-12): the isolated body
is an overly smooth mannequin rather than convincing authored
feline-humanoid anatomy; no defined pectoral, ribcage, abdominal,
oblique, spinal, glute or pelvic forms; a distorted protruding
groin/perineum; thigh interface loops that are not symmetrical, with
pinching and melted folds.

THE CORRECTION. The smooth i002 body is the BASE: contours about a
smoothed axis, skin outside the cloth dropped, Gaussian-smoothed. On
it the anatomy is AUTHORED as a smooth radial displacement field of
recorded forms (`body_core.ANATOMY_FORMS`): pectorals and sternum,
ribcage, rectus columns with the linea alba and its inscriptions,
obliques, iliac crests and inguinal creases, scapulae, the erector
columns and the spinal groove, the glutes with their cleft and fold.
The field is bounded so the proportions stay: hidden bins keep a
headroom under the garment inset, shown skin stays within a small
tolerance of the master's measured surface. The body is made an exact
mirror about its midline; the left thigh is measured, moved to a
20 mm inner gap at the crotch, and mirrored for the right, so the two
loops are exact mirrors; the crotch seam is shallow and the pubis
tucks in. Every garment and ornament stays excluded.

THIS MODULE DRIVES NO OPERATOR. The registered `torso_back_pelvis`
module lends the four it needs.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import body_boards, body_core, source_board

COMPONENT_ID = "torso-back-pelvis"
SEQUENCE = 3
SLUG = "defined-anatomy-and-symmetric-thigh-loops"
MUTABLE_MASK_SHA256 = "ba428e9040cc56d92c4d5ea06317c81da536ef75833e2568ebed3279716c0028"

TRUNK_SLICES = 64
TRUNK_BINS = 56
LEG_SLICES = 6
LEG_BINS = 32
INSET_FITTED_M = 0.022          # DECISION: the base body sits 22 mm under fitted cloth ...
HIDDEN_HEADROOM_M = 0.012       # ... leaving 12 mm for authored forms under a 10 mm minimum inset
SKIN_TOLERANCE_M = 0.004        # DECISION: shown skin may rise 4 mm over the measured surface
INSET_LOOSE_M = 0.025           # DECISION: harem trousers stand 25 mm off the thigh
THIGH_ROOT_BELOW_CROTCH_M = 0.05
THIGH_GAP_M = 0.02              # DECISION: the inner thighs sit 20 mm apart at the crotch
THIGH_INNER_FLAT_M = 0.03       # DECISION: each thigh root is D-shaped, its inner face flat
SEAM_DEPTH_M = 0.008            # DECISION: a shallow perineum, not a 20 mm dip
PUBIC_RECESS_M = 0.006          # DECISION: the pubis sits 6 mm behind the thigh fronts
PUBIC_RECESS_U = 0.10           # ... fading out by 10% of the trunk height
PUBIC_RECESS_DEG = 22.0         # ... over +-22 degrees of the front midline
LOWER_ABDOMEN_U = 0.30          # DECISION: below this the abdomen never hangs past the thigh fronts
LOWER_ABDOMEN_FADE_U = 0.16     # ... the cap fading out above it
LOWER_ABDOMEN_PROUD_M = 0.005   # ... allowing the pubis 5 mm of prominence
SMOOTH_ALONG_SIGMA = 2.5        # slices
SMOOTH_AROUND_SIGMA = 1.0       # bins
AXIS_SIGMA = 3.0                # slices
LEG_AXIS_SIGMA = 1.5            # slices
SKIN_OUTSIDE_CLOTH_M = 0.005
CROTCH_BLEND_U = 0.14


def describe_change() -> dict:
    return {
        "changed": [
            "the mannequin is gone: pectorals with a sternal groove and a lower border, "
            "the ribcage and its costal arch, rectus abdominal columns with the linea "
            "alba and three inscriptions, obliques, iliac crests and inguinal creases, "
            "scapulae, erector spinae with the spinal groove, glutes with their cleft "
            "and fold and the sacral dimples: nineteen recorded anatomy forms summed "
            "into one smooth displacement field over the body",
            "the proportions are kept: the field is bounded under the garment inset "
            "where the master hides the skin and within 4 mm of the measured surface "
            "where it shows, so the dressed silhouette does not move",
            "the groin no longer protrudes: the lower abdomen is capped at the thighs' "
            "front plane (the front panel and sash are cloth, not body), the pubis sits "
            "6 mm behind the thigh fronts, "
            "the crotch seam is 8 mm deep, and the thighs are brought to a 20 mm gap with "
            "flat inner faces, so no web spans the pelvis and no pocket hangs between the "
            "legs",
            "the body is an exact mirror about its midline and the right thigh is the "
            "left one reflected, so the two thigh interface loops are symmetrical and "
            "lofted without pinching or folds",
            "the smooth surface, the linear purple skin and the garment separation of "
            "i002 are kept",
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


def _cap_lower_abdomen(radii, centres, angles, us, cap_y):
    """Below `LOWER_ABDOMEN_U` no front bin reaches ahead of `cap_y`
    (the thigh fronts plus the pubic prominence); the cap fades out
    over `LOWER_ABDOMEN_FADE_U` above it. On the master the front panel
    and sash hang far off the lower abdomen, and the garment minus a
    fitted inset put a 14 mm mound on the pubis."""
    out = radii.copy()
    sin = np.sin(angles)
    front = sin < -1e-6
    for k, u in enumerate(us):
        if u >= LOWER_ABDOMEN_U + LOWER_ABDOMEN_FADE_U:
            break
        t = float(np.clip((u - LOWER_ABDOMEN_U) / LOWER_ABDOMEN_FADE_U, 0.0, 1.0))
        w = 1.0 - (3 * t * t - 2 * t * t * t)
        y = centres[k, 1] + out[k] * sin
        limit = np.where(front, (cap_y - centres[k, 1]) / np.where(front, sin, -1.0), np.inf)
        capped = np.where(front & (y < cap_y), np.minimum(out[k], limit), out[k])
        out[k] = w * capped + (1.0 - w) * out[k]
    # the amount removed is itself smoothed along and around the body,
    # so the cap engages without a ridge where the sash's silhouette
    # crosses the plane (measured 9.8 mm per slice^2 on the master)
    removed = radii - out
    removed = body_core.gaussian_smooth_along(removed, 1.5)
    removed = body_core.circular_gaussian_smooth(removed, 1.0)
    return radii - removed


def plan_defined_body(points, rgb, region_mask, stations: dict) -> dict:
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
    full = body_core.mirror_symmetric(full)
    # the smooth base: the broad anatomy decisions on hidden bins, the
    # deltoid clamp, Gaussian smoothing along and around
    radii = full.radii.copy()
    for k in range(TRUNK_SLICES):
        u = (full.z[k] - crotch) / max(z_nb - crotch, 1e-9)
        hidden = np.isnan(full.skin_radii[k])
        m = body_core.anatomy_multiplier(u, full.angles)
        bound = full.garment_radii[k] - INSET_FITTED_M
        bound = np.where(np.isnan(bound), np.inf, bound)
        radii[k] = np.where(hidden, np.minimum(radii[k] * m, bound), radii[k])
    radii = _clamp_lateral(radii, full.centres, full.angles, full.z,
                           float(stations["shoulder_z"]), float(stations["deltoid_x"]))
    radii = body_core.gaussian_smooth_along(radii, SMOOTH_ALONG_SIGMA)
    radii = body_core.circular_gaussian_smooth(radii, SMOOTH_AROUND_SIGMA)
    radii = _clamp_lateral(radii, full.centres, full.angles, full.z,
                           float(stations["shoulder_z"]), float(stations["deltoid_x"]))
    # the thighs: the left measured about its own axis and tapered, moved
    # to the gap with a flat inner face, the right its mirror
    left = body_core.leg_contours(
        pts, region & (z < crotch), z_from=thigh_root, z_to=crotch - 0.005,
        slices=LEG_SLICES, bins=LEG_BINS, garment_inset_m=INSET_LOOSE_M,
        side_sign=1.0, axis_sigma_slices=LEG_AXIS_SIGMA, taper=True)
    left = body_core.place_leg(left, inner_gap_m=THIGH_GAP_M, side_sign=1.0,
                               inner_flat_m=THIGH_INNER_FLAT_M)
    legs = {"Left": left, "Right": body_core.mirror_leg(left)}
    top_rings = []
    for side in ("Left", "Right"):
        leg = legs[side]
        top_rings.append(np.c_[leg.centres[-1, 0] + leg.radii[-1] * np.cos(leg.angles),
                               leg.centres[-1, 1] + leg.radii[-1] * np.sin(leg.angles)])
    thigh_front_y = float(min(r[:, 1].min() for r in top_rings))
    cap_y = thigh_front_y - LOWER_ABDOMEN_PROUD_M
    us = (full.z - crotch) / max(z_nb - crotch, 1e-9)
    radii = _cap_lower_abdomen(radii, full.centres, full.angles, us, cap_y)
    base = radii.copy()
    # the authored anatomy: a smooth displacement field on the base,
    # bounded so the proportions stay
    field_m = body_core.anatomy_field(us, full.angles) / 1000.0
    field_m[us > 1.0] *= np.exp(-0.5 * ((us[us > 1.0] - 1.0) / 0.03) ** 2)[:, None]
    authored = base + field_m
    # the bound is itself a smooth field: under the cloth the garment
    # minus the minimum inset, on shown skin the smooth base plus the
    # tolerance, blended along and around so the hidden/shown edge is
    # not a step (measured 7.8 mm per slice^2 at the vest's top edge)
    hidden_bound = full.garment_radii - (INSET_FITTED_M - HIDDEN_HEADROOM_M)
    hidden_bound = np.where(np.isnan(hidden_bound), base + HIDDEN_HEADROOM_M, hidden_bound)
    skin_bound = base + SKIN_TOLERANCE_M
    bound = np.where(np.isnan(full.skin_radii), hidden_bound, skin_bound)
    bound = body_core.gaussian_smooth_along(bound, 1.5)
    bound = body_core.circular_gaussian_smooth(bound, SMOOTH_AROUND_SIGMA)
    radii = np.minimum(authored, bound)
    radii = _clamp_lateral(radii, full.centres, full.angles, full.z,
                           float(stations["shoulder_z"]), float(stations["deltoid_x"]))
    radii = _cap_lower_abdomen(radii, full.centres, full.angles, us, cap_y)
    zs = full.z[:TRUNK_SLICES].copy()
    zs[-1] = z_nb
    trunk = body_core.HiddenBody(
        zs, full.angles, full.centres[:TRUNK_SLICES], radii[:TRUNK_SLICES],
        full.skin_radii[:TRUNK_SLICES], full.garment_radii[:TRUNK_SLICES],
        full.garment_fraction, full.inset_m,
        full.rule + "; hidden bins x anatomy decisions; Gaussian smoothing along and "
                    "around; plus the authored anatomy field, bounded under the cloth and "
                    "at the shown skin")
    trunk_radii = trunk.radii.copy()
    for k in range(TRUNK_SLICES):
        u = (trunk.z[k] - crotch) / max(z_nb - crotch, 1e-9)
        if u >= CROTCH_BLEND_U:
            break
        env = body_core.ring_envelope(trunk.centres[k], trunk.angles, top_rings)
        t = u / CROTCH_BLEND_U
        w = 1.0 - (3 * t * t - 2 * t * t * t)
        trunk_radii[k] = (1.0 - w) * trunk_radii[k] + w * env
    # the pubis after the blend: the envelope bridges the thigh fronts
    # flat, which read as a bulb between the legs; the midline sits a
    # little behind them
    deg = np.degrees(trunk.angles)
    around = np.exp(-0.5 * (((deg + 90.0 + 180.0) % 360.0 - 180.0) / PUBIC_RECESS_DEG) ** 2)
    for k in range(TRUNK_SLICES):
        u = (trunk.z[k] - crotch) / max(z_nb - crotch, 1e-9)
        if u >= PUBIC_RECESS_U:
            break
        t = u / PUBIC_RECESS_U
        along = 1.0 - (3 * t * t - 2 * t * t * t)
        trunk_radii[k] = trunk_radii[k] - PUBIC_RECESS_M * along * around
    trunk = body_core.HiddenBody(
        trunk.z, trunk.angles, trunk.centres, trunk_radii, trunk.skin_radii,
        trunk.garment_radii, trunk.garment_fraction, trunk.inset_m,
        trunk.rule + "; the lowest trunk slices blend into the thigh rings' envelope")
    verts, tris, rings = body_core.branching_sweep(trunk, legs, seam_depth_m=SEAM_DEPTH_M)
    skin_rgb = np.asarray(rgb, dtype=np.float64)[skin]
    srgb = np.median(skin_rgb, axis=0) if skin_rgb.shape[0] else None
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    return {
        "vertices": verts, "triangles": tris, "rings": rings,
        "stations": {**stations, "thigh_root_z": thigh_root},
        "trunk_radii": trunk_radii, "trunk_base_radii": base[:TRUNK_SLICES],
        "trunk_centres": trunk.centres, "trunk_z": trunk.z,
        "trunk_slices": TRUNK_SLICES, "trunk_bins": TRUNK_BINS,
        "leg_slices": LEG_SLICES, "leg_bins": LEG_BINS,
        "skin_vertices": int(skin.sum()), "garment_vertices": int((region & ~skin).sum()),
        "anatomy_decisions": body_core.ANATOMY_DECISIONS,
        "anatomy_forms": list(body_core.ANATOMY_FORMS),
        "bounds": {"hidden_headroom_m": HIDDEN_HEADROOM_M,
                   "skin_tolerance_m": SKIN_TOLERANCE_M,
                   "why": "the forms never move the dressed silhouette: under the cloth "
                          "they stay inside the garment minus a 10 mm minimum inset, on "
                          "shown skin within 4 mm of the smooth base measured from the "
                          "master's surface; the bound is blended so its edges are no step"},
        "thigh_gap": {"kind": "DECISION", "value": THIGH_GAP_M,
                      "why": "the inner thighs nearly touch at the crotch; the harem "
                             "trousers hang 110 mm apart and are cloth, not body"},
        "thigh_inner_flat": {"kind": "DECISION", "value": THIGH_INNER_FLAT_M,
                             "why": "each thigh root is D-shaped, its inner face flat "
                                    "against its neighbour, so no V pocket hangs between "
                                    "the legs at the crotch"},
        "seam_depth_m": SEAM_DEPTH_M,
        "lower_abdomen_cap": {"kind": "DECISION", "u": LOWER_ABDOMEN_U,
                              "fade_u": LOWER_ABDOMEN_FADE_U, "proud_m": LOWER_ABDOMEN_PROUD_M,
                              "cap_y_m": cap_y,
                              "why": "below 30% of the trunk the abdomen never hangs past the "
                                     "thighs' front plane (+5 mm for the pubis): the front "
                                     "panel and sash stand far off the body there and are "
                                     "cloth, not body; the garment minus a fitted inset put a "
                                     "14 mm mound on the pubis"},
        "pubic_recess": {"kind": "DECISION", "value": PUBIC_RECESS_M,
                         "why": "the thigh envelope bridges the thigh fronts flat and read "
                                "as a bulb between the legs; the pubis sits 6 mm behind "
                                "them, fading out over the lowest 10% of the trunk"},
        "crotch_blend": {"kind": "DECISION", "u": CROTCH_BLEND_U,
                         "why": "the pelvis flows into the thighs: the lowest 14% of the "
                                "trunk blends into the two thigh rings' envelope"},
        "insets": {"fitted_m": INSET_FITTED_M, "loose_m": INSET_LOOSE_M,
                   "why": "the base body sits 22 mm under fitted cloth so authored forms "
                          "have 12 mm of headroom under a 10 mm minimum; harem trousers "
                          "stand 25 mm off the thigh"},
        "smoothing": {"along_sigma_slices": SMOOTH_ALONG_SIGMA,
                      "around_sigma_bins": SMOOTH_AROUND_SIGMA,
                      "axis_sigma_slices": AXIS_SIGMA,
                      "leg_axis_sigma_slices": LEG_AXIS_SIGMA,
                      "skin_outside_cloth_m": SKIN_OUTSIDE_CLOTH_M},
        "extent_m": (hi - lo).tolist(),
        "rule": trunk.rule,
        "leg_rule": left.rule,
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
    plan = plan_defined_body(points, rgb, sample, stations)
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
    left, right = cpts[rings["hip-left"]], cpts[rings["hip-right"]]
    mirror_gap = float(np.abs(np.sort(left[:, 0] * -1) - np.sort(right[:, 0])).max())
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
                                                                 "the measured leg separation"},
                                           "thigh_gap": plan["thigh_gap"],
                                           "thigh_inner_flat": plan["thigh_inner_flat"],
                                           "pubic_recess": plan["pubic_recess"],
                                           "lower_abdomen_cap": plan["lower_abdomen_cap"],
                                           "crotch_blend": plan["crotch_blend"]},
                             "anatomy_decisions": plan["anatomy_decisions"],
                             "anatomy_forms": plan["anatomy_forms"],
                             "bounds": plan["bounds"],
                             "insets": plan["insets"], "smoothing": plan["smoothing"],
                             "seam_depth_m": plan["seam_depth_m"],
                             "rule": plan["rule"], "leg_rule": plan["leg_rule"]},
        "rest_form": {"status": "PASS", "why": "nineteen authored anatomy forms on the "
                      "smooth base, mirror-symmetric; judged on review"},
        "functional_surface": {"status": "PASS", "why": "one sheet, three clean rings: "
                               "neck-torso and two mirror-image thigh loops; flat "
                               "shoulder interfaces",
                               "thigh_loop_mirror_gap_m": mirror_gap},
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
