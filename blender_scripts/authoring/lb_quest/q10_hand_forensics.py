"""Q10 -- the arms, the four digits, and the two webs.

Worn on a standalone Quest, Lord Zyvrax's arms do not track, his hands
do not work, and two digits look webbed (Gary named the LEFT MIDDLE and
the RIGHT PINKY). The mapping checker that passed him compared NAMES,
and 49/49 slot parity is exactly what a correctly-named rig in the
wrong POSE would also report.

So this measures four things the factory has never measured:

  A. THE REST POSE. Every arm and finger bone's direction, and the
     angle each UpperArm makes with horizontal. `g1_armature.json`
     records "the modelled A-pose; the mesh was not moved", and
     `Assemble.cs` hands that pose to AvatarBuilder.BuildHumanAvatar as
     the muscle reference. If the arms are 40 degrees off horizontal,
     that is the number the retargeter is working from.

  B. THUMB OPPOSITION. Digit 1 is mapped to the Thumb slot, whose
     Unity muscles use a different rotation frame from the fingers.
     Recorded lengths are Thumb 49.34 / Index 42.70 / Middle 57.90 /
     Little 49.34 mm -- thumb and little EXACTLY equal, thumb not the
     shortest, which is the profile of a symmetric four-digit paw
     rather than a hand with an opposed thumb. So measure the angle
     between digit 1 and the other three instead of assuming.

  C. CROSS-DIGIT WEIGHTS. A vertex meaningfully weighted to two
     DIFFERENT digits drags one finger when its neighbour moves. That
     is a web with no weld in it, and no count of triangles will find
     it.

  D. BRIDGING FACES. A face whose corners belong to two different
     digits IS a weld. Palm vertices are dominated by the Hand bone
     and carry no digit label, so they cannot raise a false positive.

PC, Medium and Good are measured identically, because the question is
not "is Good bad" but "which stage made it bad". Decimation is the
suspect: `_decimate_to` sets neither `use_symmetry` nor a protective
`vertex_group`, so the two hands are free to collapse differently --
which is why one defect can surface on differently-named digits.

Everything is BLENDER space, Z up, metres (angles in degrees). No
conversion is applied: a forensic dump that silently converts is a
dump nobody can check.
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
from mathutils import Vector  # noqa: E402

from blender_scripts.authoring.lb_quest import common  # noqa: E402

SIDES = ("Left", "Right")

#: Zyvrax has FOUR digits. `Ring` is deliberately absent from the rig
#: and from this list; nothing here adds a fifth.
DIGITS = ("Thumb", "Index", "Middle", "Little")

JOINTS = ("Proximal", "Intermediate", "Distal")

ARM_CHAIN = ("Shoulder", "UpperArm", "LowerArm", "Hand")

#: Below this, a second digit's influence on a vertex is numerical
#: dust rather than something an animator would see move.
CROSS_WEIGHT_MIN = 0.05


def _round(values, places=6):
    return [round(float(v), places) for v in values]


def _digit_of(name: str):
    """('Left', 'Middle') for LeftMiddleProximal, else None.

    Joint is deliberately discarded: Middle and Little are different
    DIGITS, LeftMiddleProximal and LeftMiddleDistal are not.
    """
    for side in SIDES:
        if not name.startswith(side):
            continue
        rest = name[len(side):]
        for digit in DIGITS:
            if rest.startswith(digit) and rest[len(digit):] in JOINTS:
                return side, digit
    return None


# --- A: the rest pose -------------------------------------------------

def _bone_row(bone) -> dict:
    head = Vector(bone.head_local)
    tail = Vector(bone.tail_local)
    direction = (tail - head)
    length = direction.length
    if length > 0:
        direction = direction / length
    return {
        "parent": bone.parent.name if bone.parent else None,
        "head_local": _round(head),
        "tail_local": _round(tail),
        "length_mm": round(length * 1000.0, 3),
        "direction": _round(direction, 6),
        # y_axis runs along the bone; x/z fix the roll, which is what
        # decides a finger's bend PLANE.
        "x_axis": _round(bone.x_axis, 6),
        "z_axis": _round(bone.z_axis, 6),
    }


def _angle_from_horizontal(direction) -> float:
    """Signed degrees: 0 is a T-pose arm, negative points downward."""
    d = Vector(direction)
    if d.length == 0:
        return 0.0
    return round(math.degrees(math.asin(max(-1.0, min(1.0, d.z / d.length)))),
                 3)


def _angle_between(a, b) -> float:
    a, b = Vector(a), Vector(b)
    if a.length == 0 or b.length == 0:
        return 0.0
    dot = max(-1.0, min(1.0, a.normalized().dot(b.normalized())))
    return round(math.degrees(math.acos(dot)), 3)


def _arm_pose(bones: dict) -> dict:
    """The A-pose measurement, per side."""
    out = {}
    for side in SIDES:
        upper = bones.get(side + "UpperArm")
        lower = bones.get(side + "LowerArm")
        if not upper:
            continue
        row = {
            "upper_arm_from_horizontal_deg":
                _angle_from_horizontal(upper["direction"]),
            "upper_arm_direction": upper["direction"],
        }
        if lower:
            row["lower_arm_from_horizontal_deg"] = _angle_from_horizontal(
                lower["direction"])
            row["elbow_bend_deg"] = _angle_between(
                upper["direction"], lower["direction"])
        out[side] = row
    return out


def _mirror_residual(bones: dict) -> dict:
    """Left vs Right, mirrored in X. The rig was symmetrised to 0.0mm;
    if that still holds, an asymmetric DEFECT cannot be the skeleton."""
    rows = {}
    worst = 0.0
    for name, facts in bones.items():
        if not name.startswith("Left"):
            continue
        twin = "Right" + name[len("Left"):]
        other = bones.get(twin)
        if not other:
            continue
        a = Vector(facts["head_local"])
        b = Vector(other["head_local"])
        mirrored = Vector((-b.x, b.y, b.z))
        delta_mm = (a - mirrored).length * 1000.0
        rows[name] = round(delta_mm, 4)
        worst = max(worst, delta_mm)
    return {"per_bone_mm": rows, "worst_mm": round(worst, 4)}


# --- B: is digit 1 actually opposed? ---------------------------------

def _thumb_opposition(bones: dict) -> dict:
    """Angle between digit 1 and the other three.

    An opposed thumb points ACROSS the palm; a fourth parallel digit
    points the same way as its neighbours. This does not assume which
    is true -- it reports the angle and lets the number decide.
    """
    out = {}
    for side in SIDES:
        thumb = bones.get(side + "ThumbProximal")
        others = [bones.get(side + d + "Proximal")
                  for d in ("Index", "Middle", "Little")]
        others = [o for o in others if o]
        if not thumb or not others:
            continue
        mean = Vector((0.0, 0.0, 0.0))
        for o in others:
            mean += Vector(o["direction"])
        mean /= float(len(others))
        pairwise = {}
        for d in ("Index", "Middle", "Little"):
            other = bones.get(side + d + "Proximal")
            if other:
                pairwise[d] = _angle_between(thumb["direction"],
                                             other["direction"])
        # How much the NON-thumb digits differ from each other is the
        # control: if they are near-parallel and the thumb is not, the
        # thumb is genuinely opposed.
        spread = []
        for i in range(len(others)):
            for j in range(i + 1, len(others)):
                spread.append(_angle_between(others[i]["direction"],
                                             others[j]["direction"]))
        out[side] = {
            "thumb_vs_mean_finger_deg": _angle_between(
                thumb["direction"], mean),
            "thumb_vs_each_deg": pairwise,
            "finger_spread_deg": {
                "max": round(max(spread), 3) if spread else None,
                "mean": (round(sum(spread) / len(spread), 3)
                         if spread else None),
            },
        }
    return out


# --- C and D: weights and welds --------------------------------------

def _vertex_digits(obj):
    """Per vertex: total weight per (side, digit), and the dominant one.

    Returns (labels, cross_rows). `labels[i]` is the (side, digit) that
    owns vertex i, or None when a non-digit bone (the Hand, the palm)
    dominates -- which is what keeps the palm from reading as a web.
    """
    names = {g.index: g.name for g in obj.vertex_groups}
    labels = [None] * len(obj.data.vertices)
    cross_rows = {}
    for index, vertex in enumerate(obj.data.vertices):
        totals = {}
        best_any = (0.0, None)
        for element in vertex.groups:
            name = names.get(element.group)
            if name is None:
                continue
            weight = float(element.weight)
            if weight > best_any[0]:
                best_any = (weight, name)
            key = _digit_of(name)
            if key is not None:
                totals[key] = totals.get(key, 0.0) + weight
        if not totals:
            continue
        ranked = sorted(totals.items(), key=lambda kv: -kv[1])
        # A vertex belongs to a digit only if a digit -- not the Hand --
        # is its strongest influence.
        if best_any[1] is not None and _digit_of(best_any[1]) is not None:
            labels[index] = ranked[0][0]
        if len(ranked) < 2:
            continue
        (side_a, digit_a), weight_a = ranked[0]
        (side_b, digit_b), weight_b = ranked[1]
        if weight_b < CROSS_WEIGHT_MIN:
            continue
        pair = " + ".join(sorted(
            (f"{side_a}{digit_a}", f"{side_b}{digit_b}")))
        row = cross_rows.setdefault(pair, {
            "vertices": 0, "max_second_weight": 0.0})
        row["vertices"] += 1
        row["max_second_weight"] = round(
            max(row["max_second_weight"], weight_b), 4)
    return labels, cross_rows


def _digit_axis(bones: dict, side: str, digit: str):
    """(root, length, unit direction) of a whole digit.

    Proximal head to Distal tail. The DIRECTION is returned as well as
    the length because the fraction below has to be signed -- see
    `_bridging_faces`.
    """
    proximal = bones.get(side + digit + "Proximal")
    distal = bones.get(side + digit + "Distal")
    if not proximal or not distal:
        return None
    root = Vector(proximal["head_local"])
    span = Vector(distal["tail_local"]) - root
    length = span.length
    if length <= 0:
        return None
    return root, length, span / length


def _bridging_faces(obj, labels, bones) -> dict:
    """Faces whose corners belong to two different digits.

    HOW FAR UP THE DIGIT is what separates a defect from anatomy. Two
    adjacent fingers are legitimately continuous at the crotch, so a
    junction near 0.0 is a normal hand. A sheet running UP the digits
    is a web.

    THE FRACTION MUST BE SIGNED, AND IT WAS NOT. This first divided
    `(centre - root).length` by the digit length -- an unsigned
    distance, which cannot tell 0.28 of the way up the finger from
    0.28 of the way back into the palm. It reported this rig's
    junction as running "0.224 to 0.428 up both digits", and a whole
    repair was planned around removing a web at that height.

    Measured again with the sign, every one of the 21 faces sits
    between -0.37 and +0.07 -- behind the finger roots, in the palm,
    which is exactly where an interdigital crotch belongs. There is no
    sheet up the digits. `span_along_digit` is kept alongside so old
    reports stay comparable, and `signed_along_digit` is the one to
    read.
    """
    pairs = {}
    per_digit_faces = {}
    world = obj.matrix_world
    for polygon in obj.data.polygons:
        seen = set()
        for index in polygon.vertices:
            label = labels[index]
            if label is not None:
                seen.add(label)
        if len(seen) == 1:
            key = "".join(next(iter(seen)))
            per_digit_faces[key] = per_digit_faces.get(key, 0) + 1
        elif len(seen) > 1:
            names = sorted("".join(s) for s in seen)
            # Only a bridge between two DIGITS of the same hand is a
            # web; a face cannot legitimately span two digits.
            pair = " + ".join(names)
            row = pairs.setdefault(pair, {"faces": 0, "along_digit": [],
                                          "signed": []})
            row["faces"] += 1
            centre = Vector((0.0, 0.0, 0.0))
            for index in polygon.vertices:
                centre += world @ obj.data.vertices[index].co
            centre /= float(len(polygon.vertices))
            fractions = []
            signed = []
            for side, digit in seen:
                axis = _digit_axis(bones, side, digit)
                if axis:
                    root, length, direction = axis
                    fractions.append((centre - root).length / length)
                    signed.append((centre - root).dot(direction) / length)
            if fractions:
                # The CONSERVATIVE end: a face is only as far up the
                # hand as the nearer of the two digits makes it.
                row["along_digit"].append(min(fractions))
            if signed:
                row["signed"].append(min(signed))

    summary = {}
    for pair, row in pairs.items():
        along = row["along_digit"]
        signed = row["signed"]
        summary[pair] = {
            "faces": row["faces"],
            "span_along_digit": {
                "min": round(min(along), 4) if along else None,
                "max": round(max(along), 4) if along else None,
                "mean": (round(sum(along) / len(along), 4)
                         if along else None),
                "note": "UNSIGNED distance from the root; kept only so "
                        "earlier reports stay comparable. Read "
                        "signed_along_digit instead.",
            },
            "signed_along_digit": {
                "min": round(min(signed), 4) if signed else None,
                "max": round(max(signed), 4) if signed else None,
                "mean": (round(sum(signed) / len(signed), 4)
                         if signed else None),
                "note": "negative is behind the finger root, in the "
                        "palm -- where a crotch belongs. Positive is "
                        "up the digit, which is webbing.",
            },
        }
    return {"bridging_faces": summary,
            "faces_per_digit": per_digit_faces}


def _digit_gaps(obj, labels) -> dict:
    """Closest approach between each pair of digits on a hand.

    A real hand has a gap. A collapsed one does not, and the number
    says which.
    """
    world = obj.matrix_world
    buckets = {}
    for index, label in enumerate(labels):
        if label is None:
            continue
        buckets.setdefault(label, []).append(
            world @ obj.data.vertices[index].co)
    out = {}
    keys = sorted(buckets)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            side_a, digit_a = keys[i]
            side_b, digit_b = keys[j]
            if side_a != side_b:
                continue  # opposite hands; not a web candidate
            a, b = buckets[keys[i]], buckets[keys[j]]
            # Coarse but exact: these buckets are small (hundreds of
            # verts), and an approximate nearest here would be the
            # kind of "measured one thing, reported another" that put
            # this avatar under the floor in the first place.
            best = float("inf")
            for pa in a:
                for pb in b:
                    d = (pa - pb).length
                    if d < best:
                        best = d
            pair = f"{side_a}{digit_a} + {side_b}{digit_b}"
            out[pair] = round(best * 1000.0, 4)
    return out


def _hand_analysis(meshes, bones) -> dict:
    out = {}
    for obj in meshes:
        if obj.type != "MESH" or not obj.vertex_groups:
            continue
        labels, cross = _vertex_digits(obj)
        counts = {}
        for label in labels:
            if label is not None:
                key = "".join(label)
                counts[key] = counts.get(key, 0) + 1
        if not counts:
            continue
        faces = _bridging_faces(obj, labels, bones)
        out[obj.name] = {
            "vertices_per_digit": counts,
            "cross_digit_weights": cross,
            "cross_digit_vertices_total": sum(
                r["vertices"] for r in cross.values()),
            "bridging_faces": faces["bridging_faces"],
            "bridging_faces_total": sum(
                r["faces"] for r in faces["bridging_faces"].values()),
            "faces_per_digit": faces["faces_per_digit"],
            "closest_approach_mm": _digit_gaps(obj, labels),
        }
    return out


# --- the survey -------------------------------------------------------

def _armature_of(objects):
    for obj in objects:
        if obj.type == "ARMATURE":
            return obj
    raise SystemExit("no armature in this blend")


def survey(blend: Path, mesh_names) -> dict:
    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
    objects = list(bpy.data.objects)
    armature = _armature_of(objects)
    meshes = [bpy.data.objects[n] for n in mesh_names
              if n in bpy.data.objects]
    if not meshes:
        raise SystemExit(
            f"none of {list(mesh_names)} are in {blend.name}")

    wanted = set()
    for side in SIDES:
        for part in ARM_CHAIN:
            wanted.add(side + part)
        for digit in DIGITS:
            for joint in JOINTS:
                wanted.add(side + digit + joint)

    bones = {}
    for bone in armature.data.bones:
        if bone.name in wanted:
            bones[bone.name] = _bone_row(bone)

    missing = sorted(wanted - set(bones))

    return {
        "blend": str(blend),
        "armature": armature.name,
        "bone_count": len(armature.data.bones),
        "arm_and_finger_bones": bones,
        "missing_expected_bones": missing,
        "arm_pose": _arm_pose(bones),
        "mirror_residual": _mirror_residual(bones),
        "thumb_opposition": _thumb_opposition(bones),
        "hands": _hand_analysis(meshes, bones),
    }


def main() -> None:
    started = time.time()
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    common.guard_output(out_dir / "q10_hand_forensics.json")

    from blender_scripts.authoring.lb_quest.q6_good import GOOD_OBJECT

    from blender_scripts.authoring.lb_unity import common as unity

    # BOTH masters, always. `pc` follows the current-master pointer, so
    # once a correction is promoted it measures the corrected file --
    # and `pc_frozen` keeps measuring the original that was published
    # and worn. Without the second row, promoting a fix would erase the
    # evidence that the defect was ever there, and the gates below
    # would have nothing left to fail against.
    builds = {
        "pc_frozen": (unity.FROZEN_FACE_BLEND, common.MESH_ORDER),
        "pc": (common.FACE_BLEND, common.MESH_ORDER),
        "medium": (out_dir / "q3_textures.blend",
                   (common.BODY_OBJECT, common.MOUTH_OBJECT)),
        "good": (out_dir / "q6_good.blend", (GOOD_OBJECT,)),
    }

    surveys = {}
    for tag, (blend, names) in builds.items():
        if not Path(blend).is_file():
            surveys[tag] = {"missing": str(blend)}
            continue
        surveys[tag] = survey(Path(blend), names)

    # --- what changed between the builds ----------------------------
    verdict = {}
    for tag, s in surveys.items():
        if "hands" not in s:
            continue
        bridging = 0
        cross = 0
        for mesh in s["hands"].values():
            bridging += mesh["bridging_faces_total"]
            cross += mesh["cross_digit_vertices_total"]
        verdict[tag] = {
            "bridging_faces": bridging,
            "cross_digit_vertices": cross,
            "mirror_worst_mm": s["mirror_residual"]["worst_mm"],
            "upper_arm_from_horizontal_deg": {
                side: row["upper_arm_from_horizontal_deg"]
                for side, row in s["arm_pose"].items()},
        }

    payload = {
        "stage": "q10_hand_forensics",
        "frame": "BLENDER space, Z up, metres; angles in degrees",
        "cross_weight_min": CROSS_WEIGHT_MIN,
        "digits": list(DIGITS),
        "surveys": surveys,
        "verdict": verdict,
        "wall_seconds": round(time.time() - started, 3),
    }
    common.write_json(out_dir / "q10_hand_forensics.json", payload)
    common.announce({"stage": "q10_hand_forensics", "ok": True,
                     "verdict": verdict})


if __name__ == "__main__":
    main()
