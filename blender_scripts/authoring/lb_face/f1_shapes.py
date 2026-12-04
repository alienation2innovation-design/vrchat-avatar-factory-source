"""F1 -- build the atomic shapes, then bake the visemes and expressions.

The jaw is NOT re-invented here: it is driven by the rig's own ``Jaw``
vertex-group weights, rotated about the rig's own jaw hinge. A shape-key
jaw built from a fresh falloff would disagree with the bone-driven one,
and an avatar whose blendshape jaw and bone jaw open along different
arcs tears at the chin the first time both are active.

The teeth and the tongue are separate objects, so a shape key on the
body cannot move them. Every shape with jaw content therefore gets an
identically-named companion shape on ``Beeruz_TeethLower`` and
``Beeruz_Tongue`` carrying the same rigid jaw rotation. Identical names
are what let one FX layer drive all three meshes together later.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
import numpy as np  # noqa: E402

from blender_scripts.authoring.lb_face import (common, faceops,  # noqa: E402
                                               shapelib)

JAW_OPEN_DEGREES = 15.0


def group_weights(obj, name):
    group = obj.vertex_groups.get(name)
    weights = np.zeros(len(obj.data.vertices))
    if group is None:
        return weights
    for vertex in obj.data.vertices:
        for element in vertex.groups:
            if element.group == group.index:
                weights[vertex.index] = element.weight
    return weights


def side_split(points, table, primary, secondary, radius):
    """A falloff seeded on ``primary`` that cannot cross to ``secondary``.

    The two lip chains, and the two eyelid chains, are a couple of
    millimetres apart in space and joined only at their corners. Keeping
    a control on its own side is what stops the lower lip riding up when
    the upper lip is raised.
    """
    weight, near = faceops.falloff_from(points, table, primary, radius)
    _, far = faceops.falloff_from(points, table, secondary, radius)
    far = np.where(np.isfinite(far), far, np.inf)
    near = np.where(np.isfinite(near), near, np.inf)
    weight = np.where(near <= far, weight, 0.0)
    return weight


def build(points, table, land, region_mask):
    """Every atomic shape, as a (V,3) delta keyed by Unified name."""
    shapes = {}
    mouth = land["mouth"]
    upper_lip, lower_lip = land["upper_lip"], land["lower_lip"]
    corner_l, corner_r = land["corner_left"], land["corner_right"]
    hinge, jaw_axis = land["hinge"], land["jaw_axis"]
    jaw_weight = land["jaw_weight"]
    span = land["corner_span"]

    def guard(delta):
        return delta * region_mask[:, None]

    # --- jaw -------------------------------------------------------------
    # THE RIG'S Jaw GROUP CANNOT BE USED RAW. It weights the whole muzzle
    # to the jaw -- the upper lip included, at 1.000 -- which is right for
    # a bone that swings the snout and wrong for a mouth that has to
    # open. Driven raw it moved both lips together: the lip gap went from
    # 2.99 mm at rest to -0.76 mm at full JawOpen, so every viseme was a
    # jaw flap with the mouth sealed shut.
    #
    # The fix is a lip-line split. Geodesic distance to the upper lip
    # minus geodesic distance to the lower one is strongly negative above
    # the mouth, strongly positive below it, and passes through zero only
    # at the two corners and across the middle of the mouth bag -- which
    # is exactly where a mouth is allowed to hinge. Smoothstepping that
    # difference gives a mask that is 1 on the jaw side, 0 on the skull
    # side, and blends over the corners. The rig's own weights still
    # decide how far back the influence reaches; the mask only decides
    # which side of the lip line each vertex is on.
    reach = 0.35
    to_upper = faceops.geodesic(points, table, upper_lip, reach)
    to_lower = faceops.geodesic(points, table, lower_lip, reach)
    to_upper = np.where(np.isfinite(to_upper), to_upper, reach)
    to_lower = np.where(np.isfinite(to_lower), to_lower, reach)
    corner_blend = 0.012
    jaw_side = faceops.smoothstep(
        (to_upper - to_lower) / (2.0 * corner_blend) * 0.5 + 0.5)
    jaw_open_w = faceops.smooth_weight(table, jaw_weight * jaw_side, 2)
    land["jaw_open_weight"] = jaw_open_w

    shapes["JawOpen"] = guard(faceops.rotate_about(
        points, None, jaw_open_w, hinge, jaw_axis,
        math.radians(JAW_OPEN_DEGREES)))

    # --- lips ------------------------------------------------------------
    upper_w = side_split(points, table, upper_lip, lower_lip, 0.018)
    lower_w = side_split(points, table, lower_lip, upper_lip, 0.020)
    rim_w, _ = faceops.falloff_from(points, table, mouth, 0.022)

    shapes["MouthUpperUp"] = guard(faceops.translate(
        points, upper_w, (0, 0, 1), 0.0062))
    shapes["MouthLowerDown"] = guard(faceops.translate(
        points, lower_w, (0, 0, -1), 0.0070))
    shapes["MouthPress"] = guard(
        faceops.translate(points, upper_w, (0, 0, -1), 0.0016)
        + faceops.translate(points, lower_w, (0, 0, 1), 0.0016)
        + faceops.translate(points, rim_w, (0, 1, 0), 0.0012))
    shapes["LipBite"] = guard(
        faceops.translate(points, lower_w, (0, 1, 0), 0.0055)
        + faceops.translate(points, lower_w, (0, 0, 1), 0.0030)
        + faceops.translate(points, upper_w, (0, 0, -1), 0.0012))
    # A pucker narrows the mouth SIDEWAYS and pushes it forward. The
    # first version pulled the rim toward a fore-aft axis through the
    # mouth centre, which also drags the muzzle DOWNWARD by up to
    # 5.5 mm -- and the upper teeth, which are bone-bound to Head and
    # cannot follow, then stood up to 19.5 mm proud of the lip. Pulling
    # toward the vertical midline instead narrows without dropping.
    shapes["LipPucker"] = guard(
        faceops.toward_axis(points, rim_w, land["mouth_centre"],
                            (0, 0, 1), 0.0050)
        + faceops.translate(points, rim_w, (0, -1, 0), 0.0060))
    shapes["LipFunnel"] = guard(
        faceops.translate(points, rim_w, (0, -1, 0), 0.0042)
        + faceops.translate(points, upper_w, (0, 0, 1), 0.0022)
        + faceops.translate(points, lower_w, (0, 0, -1), 0.0022))
    # MouthClosed is a CORRECTIVE: it holds the lips sealed while the
    # jaw drops. It is built from JawOpen's own weight field, narrowed to
    # the lower-lip side, and rotated most of the way back -- so where
    # the band is at full strength the two shapes very nearly cancel and
    # the lips meet, while the chin keeps the drop the jaw gave it.
    #
    # Driven ALONE, with the jaw shut, it drives the lower lip up through
    # the upper one. That is inherent to a linear blendshape: the shape
    # cannot know whether its partner is active. It is why VRChat's
    # viseme set never drives it on its own, and the pose to judge it by
    # is jaw_plus_mouthclosed on the combination sheet.
    close_band = side_split(points, table, lower_lip, upper_lip, 0.040)
    # The corners are held back. They are the one place where the upper
    # and lower lip chains join, so lifting them is what tore the mouth
    # corner open when MouthClosed was driven on its own -- and they
    # contribute nothing to the seal, which is measured down the centre
    # line. Fading the band out over 14 mm around each corner keeps the
    # lips meeting and leaves the join alone.
    corner_hold = faceops.smoothstep(
        np.minimum(faceops.geodesic(points, table,
                                    list(corner_l) + list(corner_r),
                                    0.014), 0.014) / 0.014)
    close_band = close_band * corner_hold
    close_w = faceops.smooth_weight(table, jaw_open_w * close_band, 3)
    # 0.87 of the jaw angle, and the band stays NARROW -- both settled by
    # sweeping the combined pose rather than by eye. Widening the band
    # from 40 mm to 85 mm did not reduce the creasing at all (81 -> 85
    # reversed faces) and drove a rear lower molar 11.6 mm out through
    # the underside of the jaw, because a wide band lifts the whole floor
    # of the mouth over teeth that stay with the bone. At full strength
    # the same band sealed the lips 0.4 mm too far and breached by
    # 0.37 mm; at 0.87 the lips close to a 4 mm seam -- the rest seam is
    # 3 mm, so that reads shut -- the teeth clear, and the creasing drops
    # by half. A lip rising past open teeth also rolls OVER them, which
    # the 1.5 mm forward component is.
    shapes["MouthClosed"] = guard(
        faceops.rotate_about(points, None, close_w, hinge, jaw_axis,
                             -math.radians(JAW_OPEN_DEGREES) * 0.87)
        + faceops.translate(points, close_band * close_w, (0, -1, 0),
                            0.0015))

    for side, corner, sign in (("Left", corner_l, 1.0),
                               ("Right", corner_r, -1.0)):
        weight, _ = faceops.falloff_from(points, table, corner, 0.026)
        weight = weight * region_mask
        shapes[f"MouthSmile{side}"] = guard(
            faceops.translate(points, weight, (0, 0, 1), 0.0072)
            + faceops.translate(points, weight, (0, 1, 0), 0.0022)
            + faceops.translate(points, weight, (sign, 0, 0), 0.0020))
        shapes[f"MouthFrown{side}"] = guard(
            faceops.translate(points, weight, (0, 0, -1), 0.0060)
            + faceops.translate(points, weight, (-sign, 0, 0), 0.0012))
        shapes[f"MouthStretch{side}"] = guard(
            faceops.translate(points, weight, (sign, 0, 0), 0.0052)
            + faceops.translate(points, weight, (0, 1, 0), 0.0014))

    # --- cheeks and nose ---------------------------------------------------
    cheeks = []
    for corner in (corner_l, corner_r):
        cheeks.extend(corner)
    cheek_w, _ = faceops.falloff_from(points, table, cheeks, 0.040,
                                      plateau=0.018)
    shapes["CheekPuff"] = guard(faceops.toward_axis(
        points, cheek_w * region_mask, land["mouth_centre"], (0, 0, 1),
        -0.0048))

    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        seeds = [i for i in mouth
                 if 0.10 * span < points[i][0] * sign < 0.55 * span]
        if not seeds:
            seeds = corner_l if sign > 0 else corner_r
        weight, _ = faceops.falloff_from(points, table, seeds, 0.024)
        weight = weight * region_mask
        nose = weight * (points[:, 2] > land["mouth_centre"][2] + 0.010)
        shapes[f"NoseSneer{side}"] = guard(
            faceops.translate(points, nose, (0, 0, 1), 0.0034))

    # --- eyes ---------------------------------------------------------------
    for side in ("Left", "Right"):
        eye = land[f"eye_{side}"]
        upper, lower = eye["upper"], eye["lower"]
        upper_w = side_split(points, table, upper, lower, 0.013)
        lower_w = side_split(points, table, lower, upper, 0.011)

        delta, travel = faceops.lid_close(
            points, upper, lower, upper_w, eye["centre"], eye["side"],
            eye["forward"])
        shapes[f"EyeClosed{side}"] = guard(delta)
        land[f"eye_{side}"]["lid_travel_deg"] = round(travel, 3)

        # SIGN: a POSITIVE rotation about eye["side"] sweeps the lids
        # DOWNWARD, so it closes the upper lid and opens the lower one.
        # That is not the intuitive reading and the first version had
        # all four of these the other way round -- measured, EyeWide
        # NARROWED the aperture by 5.75 mm and EyeSquint WIDENED it by
        # 3.12 mm. The axis is cross(world up, gaze forward) and the
        # frame that lid_close builds on it has its "up" pointing at
        # world -Z; lid_close gets this right because it derives its own
        # travel from the two lids' measured polar angles instead of
        # being told a direction. f2_qa now asserts the direction of
        # every one of these against the rest aperture.
        shapes[f"EyeWide{side}"] = guard(
            faceops.rotate_about(points, None, upper_w, eye["centre"],
                                 eye["side"], math.radians(-9.0))
            + faceops.rotate_about(points, None, lower_w, eye["centre"],
                                   eye["side"], math.radians(4.0)))
        shapes[f"EyeSquint{side}"] = guard(
            faceops.rotate_about(points, None, lower_w, eye["centre"],
                                 eye["side"], math.radians(-7.5))
            + faceops.rotate_about(points, None, upper_w, eye["centre"],
                                   eye["side"], math.radians(2.5)))
        # Looking up, the upper lid retracts and the lower one rides up
        # a little behind it; looking down, the upper lid follows the
        # eye and the aperture closes. Net: up opens, down closes.
        shapes[f"EyeLidFollowUp{side}"] = guard(
            faceops.rotate_about(points, None, upper_w, eye["centre"],
                                 eye["side"], math.radians(-5.0))
            + faceops.rotate_about(points, None, lower_w, eye["centre"],
                                   eye["side"], math.radians(-1.5)))
        shapes[f"EyeLidFollowDown{side}"] = guard(
            faceops.rotate_about(points, None, upper_w, eye["centre"],
                                 eye["side"], math.radians(6.0))
            + faceops.rotate_about(points, None, lower_w, eye["centre"],
                                   eye["side"], math.radians(2.0)))

        brow_w, distance = faceops.falloff_from(points, table, upper,
                                                0.036, plateau=0.017)
        brow_w = faceops.smooth_weight(table, brow_w, 2)
        brow_w = brow_w * region_mask
        brow_w = brow_w * (points[:, 2] > float(eye["centre"][2]) + 0.008)
        # 4 mm over a wider plateau. At 5.2 mm the brow band creased
        # hard enough to flip thirty-odd faces above each eye.
        shapes[f"BrowDown{side}"] = guard(
            faceops.translate(points, brow_w, (0, 0, -1), 0.0040)
            + faceops.translate(points, brow_w, (0, -1, 0), 0.0010))
        inner = brow_w * (points[:, 0] * (1 if side == "Left" else -1)
                          < 0.6 * abs(float(eye["centre"][0])) + 0.02)
        shapes[f"BrowInnerUp{side}"] = guard(
            faceops.translate(points, inner, (0, 0, 1), 0.0056))
        del distance
    return shapes


def add_shape(obj, name, delta, basis):
    if obj.data.shape_keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)
    key = obj.shape_key_add(name=name, from_mix=False)
    key.slider_min = 0.0
    key.slider_max = 1.0
    coords = basis + delta
    key.data.foreach_set("co", coords.reshape(-1))
    return key


def main():
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    started = time.time()

    objects = common.open_rig()
    shell = objects[common.SHELL]
    rig = bpy.data.objects[common.ARMATURE]
    points = common.verts_array(shell)
    report = {"stage": "f1_shapes", "frozen": common.frozen_manifests()}

    groups, _ = faceops.interior_rims(shell, points)
    table = faceops.neighbour_table(shell.data)
    region = common.get_int_attribute(shell, "lb_region")
    region_mask = np.isin(region, [common.REGION_ID[r]
                                   for r in shapelib.FACE_REGIONS]
                          ).astype(np.float64)

    mouth = groups["mouth"]
    mouth_centre, _ = faceops.rim_frame(points, mouth)
    upper_lip, lower_lip = faceops.split_rim(points, mouth,
                                             float(mouth_centre[2]))
    corner_l, corner_r = faceops.corners(points, mouth)
    jaw = rig.data.bones["Jaw"]
    hinge = np.array(rig.matrix_world @ jaw.head_local)

    land = {
        "mouth": mouth, "upper_lip": upper_lip, "lower_lip": lower_lip,
        "corner_left": corner_l, "corner_right": corner_r,
        "mouth_centre": mouth_centre,
        "corner_span": float(np.abs(points[mouth][:, 0]).max()),
        "hinge": hinge, "jaw_axis": np.array([1.0, 0.0, 0.0]),
        "jaw_weight": group_weights(shell, "Jaw"),
    }
    for side, bone_name, key in (("Left", "LeftEye", "eye_left"),
                                 ("Right", "RightEye", "eye_right")):
        bone = rig.data.bones[bone_name]
        centre = np.array(rig.matrix_world @ bone.head_local)
        forward = np.array(rig.matrix_world @ bone.tail_local) - centre
        forward = forward / np.linalg.norm(forward)
        indices = groups[key]
        rim_centre, _ = faceops.rim_frame(points, indices)
        upper, lower = faceops.split_rim(points, indices,
                                         float(rim_centre[2]))
        side_axis = np.cross(np.array([0.0, 0.0, 1.0]), forward)
        side_axis = side_axis / np.linalg.norm(side_axis)
        land[f"eye_{side}"] = {"centre": centre, "forward": forward,
                               "side": side_axis, "upper": upper,
                               "lower": lower}

    atomics = build(points, table, land, region_mask)
    report["atomics"] = sorted(atomics)
    report["jaw"] = {"open_degrees": JAW_OPEN_DEGREES,
                     "hinge": [round(float(v), 6) for v in hinge],
                     "driver": "the rig's own Jaw vertex-group weights, "
                               "rotated about the rig's own hinge",
                     "weighted_vertices": int((land["jaw_weight"] > 0).sum())}
    report["lid_travel_deg"] = {
        side: land[f"eye_{side}"].get("lid_travel_deg")
        for side in ("Left", "Right")}

    basis = np.empty(len(shell.data.vertices) * 3, dtype=np.float64)
    shell.data.vertices.foreach_get("co", basis)
    basis = basis.reshape(-1, 3)

    def combine(recipe):
        total = np.zeros_like(basis)
        for name, weight in recipe.items():
            if name in atomics:
                total += atomics[name] * weight
        return total

    order = []
    for name in sorted(atomics):
        add_shape(shell, name, atomics[name], basis)
        order.append(name)
    for viseme in shapelib.VISEME_ORDER:
        add_shape(shell, f"vrc.v_{viseme}",
                  combine(shapelib.VISEMES[viseme]), basis)
        order.append(f"vrc.v_{viseme}")
    for name, recipe in shapelib.EYE_LOOK.items():
        add_shape(shell, name, combine(recipe), basis)
        order.append(name)
    for name, recipe in shapelib.EXPRESSIONS.items():
        add_shape(shell, name, combine(recipe), basis)
        order.append(name)
    report["shell_shape_keys"] = order

    # --- companion shapes on the parts the jaw carries ----------------------
    jaw_recipes = {}
    for viseme in shapelib.VISEME_ORDER:
        jaw_recipes[f"vrc.v_{viseme}"] = shapelib.VISEMES[viseme]
    jaw_recipes.update(shapelib.EXPRESSIONS)
    jaw_recipes["JawOpen"] = {"JawOpen": 1.0}
    jaw_recipes["MouthClosed"] = {"MouthClosed": 1.0}
    jaw_recipes["TongueOut"] = {"TongueOut": 1.0}
    jaw_recipes["TongueUp"] = {"TongueUp": 1.0}

    companions = {}
    for obj_name in (common.TEETH_LO, common.TONGUE):
        obj = objects[obj_name]
        part = common.verts_array(obj)
        local = np.empty(len(obj.data.vertices) * 3, dtype=np.float64)
        obj.data.vertices.foreach_get("co", local)
        local = local.reshape(-1, 3)
        made = []
        for name, recipe in jaw_recipes.items():
            amount = float(recipe.get("JawOpen", 0.0))
            tongue_out = float(recipe.get("TongueOut", 0.0))
            tongue_up = float(recipe.get("TongueUp", 0.0))
            delta = np.zeros_like(local)
            if amount:
                ones = np.ones(len(part))
                delta += faceops.rotate_about(
                    part, None, ones, hinge, land["jaw_axis"],
                    math.radians(JAW_OPEN_DEGREES) * amount)
            if obj_name == common.TONGUE:
                if tongue_out:
                    delta += faceops.translate(
                        part, np.ones(len(part)), (0, -1, 0),
                        0.0135 * tongue_out)
                if tongue_up:
                    delta += faceops.translate(
                        part, np.ones(len(part)), (0, -0.35, 1),
                        0.0060 * tongue_up)
            if not np.any(np.abs(delta) > 1e-9):
                continue
            add_shape(obj, name, delta, local)
            made.append(name)
        companions[obj_name] = made
    report["companion_shape_keys"] = companions
    report["companion_rule"] = (
        "teeth and tongue are separate objects, so a body shape key "
        "cannot move them; identically-named companion shapes carry the "
        "same rigid jaw rotation so one FX layer can drive all three")

    report["counts"] = {
        "atomics": len(atomics),
        "visemes": len(shapelib.VISEME_ORDER),
        "eye_look": len(shapelib.EYE_LOOK),
        "expressions": len(shapelib.EXPRESSIONS),
        "shell_total": len(order),
        "teeth_lower": len(companions.get(common.TEETH_LO, [])),
        "tongue": len(companions.get(common.TONGUE, [])),
    }

    blend = out_dir / "stages" / "f1_shapes.blend"
    common.save_as(blend)
    report["blend"] = blend.as_posix()
    report["wall_seconds"] = round(time.time() - started, 1)
    common.write_json(out_dir / "f1_shapes.json", report)
    common.announce({"stage": "f1_shapes", "ok": True,
                     "blend": blend.as_posix(),
                     "counts": report["counts"]})


if __name__ == "__main__":
    main()
