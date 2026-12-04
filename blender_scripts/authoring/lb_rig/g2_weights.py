"""G2 -- skin the meshes, then stop the weights leaking.

Bone-heat automatic weights are a good first pass and a poor last one.
On this character in particular they leak across air gaps: the tail
hangs 20 mm behind the trouser leg, the ears sit on the crown above the
skull, and heat diffusion does not know that a bone and a surface being
close in space does not make them the same body part.

So every automatic weight is then GATED by the anatomy regions the
retopology already carries: a tail bone may only influence tail and hip
vertices, an ear bone only ear and head, a finger bone only its own
hand. Whatever survives the gate is renormalised, and any vertex the
gate would have left with nothing is given wholly to its nearest
permitted bone rather than silently dropped.

The rigid parts skip automatic weights entirely. An eyeball weighted by
heat is an eyeball that squashes; each one is assigned whole to its own
eye bone so that it can only ever rotate.
"""
from __future__ import annotations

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

from blender_scripts.authoring.lb_rig import common  # noqa: E402

MAX_INFLUENCES = 4
CLEAN_LIMIT = 0.0015

#: Which anatomy regions each bone is allowed to influence.
#: A bone not listed here may influence anything -- that is the spine
#: and the torso, which legitimately reach everywhere they are near.
GATES = {
    "Tail": ("tail", "torso", "leg_left", "leg_right"),
    "Ear": ("ear_left", "ear_right", "head"),
    "Jaw": ("head", "neck"),
    "Eye": (),
    "Head": ("head", "neck", "ear_left", "ear_right"),
    "Neck": ("neck", "head", "torso"),
    "Foot": ("foot_left", "foot_right", "leg_left", "leg_right"),
    "Toes": ("foot_left", "foot_right"),
    "Hand": ("hand_left", "hand_right", "arm_left", "arm_right"),
    "Thumb": ("hand_left", "hand_right"),
    "Index": ("hand_left", "hand_right"),
    "Middle": ("hand_left", "hand_right"),
    "Little": ("hand_left", "hand_right"),
    "UpperArm": ("arm_left", "arm_right", "torso"),
    "LowerArm": ("arm_left", "arm_right", "hand_left", "hand_right"),
    "Shoulder": ("torso", "arm_left", "arm_right", "neck"),
    "UpperLeg": ("leg_left", "leg_right", "torso"),
    "LowerLeg": ("leg_left", "leg_right", "foot_left", "foot_right"),
}

#: Bones that may only touch one side, keyed by the side they belong to.
SIDE_REGIONS = {
    "Left": ("_left",),
    "Right": ("_right",),
}

RIGID = {
    common.EYE_L: "LeftEye",
    common.EYE_R: "RightEye",
    common.TEETH_UP: "Head",
    common.TEETH_LO: "Jaw",
    common.TONGUE: "Jaw",
}


def gate_for(bone_name):
    for key, regions in GATES.items():
        if key in bone_name:
            return regions
    return None


def side_of(bone_name):
    if bone_name.startswith("Left"):
        return "Left"
    if bone_name.startswith("Right"):
        return "Right"
    return None


def jaw_mask(points, hinge, chin, margin=0.030):
    """The lower jaw only: below the mouth line and in front of the hinge.

    A region gate is not enough for the Jaw, because the whole muzzle is
    one region. Left on region alone, bone heat gave the Jaw the UPPER
    lip as well, and opening it 22 degrees swung the upper muzzle down
    while the upper teeth -- weighted to Head -- stayed put and stood
    12 mm proud of the face.
    """
    limit = float(chin[2]) + margin
    return (points[:, 2] < limit) & (points[:, 1] < float(hinge[1]))


#: Bones whose influence is also capped by DISTANCE, not just region.
#: A digit is 12 mm across and its neighbour is 15 mm away, but the
#: whole hand is one region -- so region gating alone let bone heat give
#: every finger proximal influence over vertices 120 mm away, twelve
#: times its own half-length, which is the whole hand. Curling a thumb
#: would have dragged the little finger with it.
DISTANCE_GATED = ("Thumb", "Index", "Middle", "Little", "Toes")
DISTANCE_FLOOR = 0.014
DISTANCE_FACTOR = 1.0


def segment_distance(points, head, tail):
    axis = np.array(tail) - np.array(head)
    length = float(np.linalg.norm(axis))
    if length < 1e-9:
        return np.linalg.norm(points - np.array(head), axis=1), 0.0
    unit = axis / length
    offset = points - np.array(head)
    along = np.clip(offset @ unit, 0.0, length)
    closest = np.array(head) + np.outer(along, unit)
    return np.linalg.norm(points - closest, axis=1), length


def distance_mask(bone_name, points, rig):
    if not any(key in bone_name for key in DISTANCE_GATED):
        return None
    bone = rig.data.bones.get(bone_name)
    if bone is None:
        return None
    head = np.array(rig.matrix_world @ bone.head_local)
    tail = np.array(rig.matrix_world @ bone.tail_local)
    distance, length = segment_distance(points, head, tail)
    radius = max(DISTANCE_FLOOR, DISTANCE_FACTOR * length)
    return distance <= radius


def allowed_mask(bone_name, region, region_id, extra=None):
    """Boolean per vertex: may this bone influence it at all?"""
    regions = gate_for(bone_name)
    if regions is None:
        allowed = np.ones(len(region), dtype=bool)
    elif not regions:
        allowed = np.zeros(len(region), dtype=bool)
    else:
        allowed = np.zeros(len(region), dtype=bool)
        for name in regions:
            allowed |= region == region_id[name]

    side = side_of(bone_name)
    if side is not None:
        suffixes = SIDE_REGIONS[side]
        other = "Right" if side == "Left" else "Left"
        wrong = np.zeros(len(region), dtype=bool)
        for name, code in region_id.items():
            if any(name.endswith(s) for s in SIDE_REGIONS[other]):
                wrong |= region == code
        allowed &= ~wrong
        del suffixes
    if extra is not None and bone_name in extra:
        allowed &= extra[bone_name]
    return allowed


def read_weights(obj):
    """(vertices x groups) dense weight matrix, and the group names."""
    names = [group.name for group in obj.vertex_groups]
    index_of = {group.index: slot for slot, group in
                enumerate(obj.vertex_groups)}
    matrix = np.zeros((len(obj.data.vertices), len(names)),
                      dtype=np.float64)
    for vertex in obj.data.vertices:
        for element in vertex.groups:
            slot = index_of.get(element.group)
            if slot is not None:
                matrix[vertex.index, slot] = element.weight
    return matrix, names


def write_weights(obj, matrix, names):
    for group in list(obj.vertex_groups):
        obj.vertex_groups.remove(group)
    groups = [obj.vertex_groups.new(name=name) for name in names]
    for slot, group in enumerate(groups):
        column = matrix[:, slot]
        for index in np.nonzero(column > 0.0)[0]:
            group.add([int(index)], float(column[index]), "REPLACE")


def main():
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    started = time.time()

    common.open_stage(out_dir / "stages" / "g1_armature.blend")
    rig = bpy.data.objects[common.ARMATURE_OBJECT]
    shell = bpy.data.objects[common.SHELL]
    report = {"stage": "g2_weights"}

    region = common.get_int_attribute(shell, "lb_region")
    points = common.verts_array(shell)
    region_id = dict(common.REGION_ID)

    import json as _json
    measured = _json.loads(
        (out_dir / "g0_measure.json").read_text(encoding="utf-8"))
    hinge = np.array(measured["jaw"]["hinge"])
    chin = np.array(measured["jaw"]["chin"])
    extra = {"Jaw": jaw_mask(points, hinge, chin)}
    for bone in rig.data.bones:
        mask = distance_mask(bone.name, points, rig)
        if mask is not None:
            extra[bone.name] = (extra[bone.name] & mask
                                if bone.name in extra else mask)

    # --- automatic weights on the shell ---------------------------------
    for obj in bpy.context.view_layer.objects:
        obj.select_set(False)
    shell.select_set(True)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    method = "ARMATURE_AUTO"
    try:
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    except RuntimeError as error:
        method = "ARMATURE_ENVELOPE"
        report["auto_weight_error"] = str(error)
        bpy.ops.object.parent_set(type="ARMATURE_ENVELOPE")
    report["initial_method"] = method

    matrix, names = read_weights(shell)
    report["groups_created"] = len(names)
    before_total = float(matrix.sum())

    # --- the gate --------------------------------------------------------
    gated = matrix.copy()
    removed = {}
    for slot, name in enumerate(names):
        allowed = allowed_mask(name, region, region_id, extra)
        blocked = ~allowed
        lost = float(gated[blocked, slot].sum())
        if lost > 0:
            removed[name] = round(lost, 4)
        gated[blocked, slot] = 0.0

    totals = gated.sum(axis=1)
    orphans = np.nonzero(totals < 1e-9)[0]
    rescued = 0
    if len(orphans):
        heads = []
        for name in names:
            bone = rig.data.bones.get(name)
            heads.append(np.array(rig.matrix_world @ bone.head_local)
                         if bone else np.full(3, 1e6))
        heads = np.array(heads)
        for index in orphans:
            allowed = np.array([allowed_mask(name, region, region_id, extra)[index]
                                for name in names])
            candidates = np.nonzero(allowed)[0]
            if not len(candidates):
                candidates = np.arange(len(names))
            distance = np.linalg.norm(heads[candidates] - points[index],
                                      axis=1)
            gated[index, candidates[int(distance.argmin())]] = 1.0
            rescued += 1

    totals = gated.sum(axis=1)
    gated = gated / np.maximum(totals, 1e-12)[:, None]
    write_weights(shell, gated, names)

    report["gate"] = {
        "weight_removed_by_bone": dict(sorted(removed.items(),
                                              key=lambda kv: -kv[1])[:20]),
        "total_weight_before": round(before_total, 3),
        "total_weight_after_gate": round(float(gated.sum()), 3),
        "orphan_vertices_rescued": rescued,
        "rule": "a bone may only influence the anatomy regions it "
                "belongs to, and never the opposite side",
        "distance_gate": {
            "bones": [n for n in extra if n != "Jaw"],
            "floor_m": DISTANCE_FLOOR,
            "factor_of_bone_length": DISTANCE_FACTOR,
        },
        "jaw_extra_gate": {"below_z_m": round(float(chin[2]) + 0.030, 5),
                           "in_front_of_y_m": round(float(hinge[1]), 5),
                           "vertices_allowed": int(extra["Jaw"].sum())},
    }

    # --- influence limit and cleanup -------------------------------------
    common.activate(shell)
    bpy.ops.object.vertex_group_limit_total(limit=MAX_INFLUENCES)
    bpy.ops.object.vertex_group_clean(group_select_mode="ALL",
                                      limit=CLEAN_LIMIT, keep_single=True)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL",
                                              lock_active=False)

    final, names = read_weights(shell)
    influences = (final > 0).sum(axis=1)
    sums = final.sum(axis=1)
    report["shell_weights"] = {
        "vertices": int(final.shape[0]),
        "groups": len(names),
        "max_influences_per_vertex": int(influences.max()),
        "mean_influences_per_vertex": round(float(influences.mean()), 3),
        "vertices_with_zero_influence": int((influences == 0).sum()),
        "normalisation_min": round(float(sums.min()), 6),
        "normalisation_max": round(float(sums.max()), 6),
        "normalised": bool(np.allclose(sums, 1.0, atol=1e-4)),
        "limit": MAX_INFLUENCES,
        "clean_limit": CLEAN_LIMIT,
    }

    # --- rigid parts -------------------------------------------------------
    rigid_report = {}
    for name, bone in RIGID.items():
        obj = bpy.data.objects.get(name)
        if obj is None:
            continue
        for group in list(obj.vertex_groups):
            obj.vertex_groups.remove(group)
        for modifier in list(obj.modifiers):
            obj.modifiers.remove(modifier)
        obj.parent = rig
        obj.matrix_parent_inverse = rig.matrix_world.inverted()
        modifier = obj.modifiers.new("Armature", "ARMATURE")
        modifier.object = rig
        group = obj.vertex_groups.new(name=bone)
        group.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
        rigid_report[name] = {"bone": bone,
                              "vertices": len(obj.data.vertices),
                              "weight": 1.0,
                              "why": "rigid: assigned whole to one bone so "
                                     "it can only rotate, never deform"}
    report["rigid"] = rigid_report

    blend = out_dir / "stages" / "g2_weights.blend"
    common.save_as(blend)
    report["blend"] = blend.as_posix()
    report["wall_seconds"] = round(time.time() - started, 1)
    common.write_json(out_dir / "g2_weights.json", report)
    common.announce({"stage": "g2_weights", "ok": True,
                     "blend": blend.as_posix(),
                     "max_influences":
                         report["shell_weights"]["max_influences_per_vertex"],
                     "normalised": report["shell_weights"]["normalised"],
                     "zero_influence":
                         report["shell_weights"]["vertices_with_zero_influence"]})


if __name__ == "__main__":
    main()
