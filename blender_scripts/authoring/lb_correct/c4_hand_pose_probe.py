"""C4 -- the hands, POSED. How much of the spike is which cause?

Everything measured so far was measured at rest. `q10` and `c0` proved
a band of quads bridges Middle and Little on both hands of the frozen
master, and `q11` proved the shipped Quest pipeline then thinned the
surface carrying that band to a sixth of its density while the gap it
spans widened. Neither says what happens when a finger MOVES, and a
spike is a thing that happens when a finger moves.

So this poses the hands and measures three quantities that only exist
under a pose:

  A. RADIAL EXCURSION. How far a vertex travels away from the axis of
     its OWN digit. A vertex weighted 0.43 to the neighbouring digit
     is dragged sideways when that neighbour curls, and this is that
     drag in millimetres.

  B. LBS-MINUS-RIGID. The same vertex skinned two ways: by the linear
     blend it actually has, and as if it were bound 1.0 to its
     dominant bone alone. The difference is exactly the contribution
     of every foreign influence, so it isolates the WEIGHT half of the
     defect from the TOPOLOGY half.

  C. TRIANGLE ASPECT. A spike seen in a headset is a long thin
     triangle. Worst offenders are reported with their vertex indices
     and with whether their corners span two digits, so the repair has
     a target list rather than an impression.

WHY THE SKINNING IS COMPUTED HERE RATHER THAN EVALUATED. Blender's
depsgraph would give the posed surface, but not the counterfactual --
there is no way to ask it "and where would this vertex be if it had
only its dominant influence". B needs both from the same arithmetic,
so linear blend skinning is done explicitly, the same way `c1_tpose`
carries the mesh through a rest change.

NO ASSUMED AXES. Which way a finger curls is not guessed: each digit's
bend axis and sign are found by trying all three local axes both ways
and keeping whichever moves the fingertip closest to the palm. The
choice is recorded in the report.

READ-ONLY. Opens six builds, poses copies in memory, writes one JSON.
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
from mathutils import Matrix, Vector  # noqa: E402

from blender_scripts.authoring.lb_correct import common  # noqa: E402
from blender_scripts.authoring.lb_quest import common as quest  # noqa: E402
from blender_scripts.authoring.lb_quest import (  # noqa: E402
    q10_hand_forensics as forensics,
)

SIDES = common.SIDES
DIGITS = common.DIGITS
JOINTS = common.JOINTS

#: Below this a second influence is numerical dust, not something an
#: animator would see move. Same threshold `q10` uses, deliberately.
CROSS_WEIGHT_MIN = forensics.CROSS_WEIGHT_MIN

#: Curl angles per joint, in degrees, for a fully closed digit.
FULL_CURL = {"Proximal": 60.0, "Intermediate": 80.0, "Distal": 55.0}

#: The gestures VRChat actually drives, expressed as which digits are
#: closed. A digit not named is left at rest.
#:
#: FOUR DIGITS. `Ring` is absent from this rig and from this table; no
#: pose here invents a fifth.
POSES = {
    "rest": (),
    "fist": ("Thumb", "Index", "Middle", "Little"),
    "point": ("Thumb", "Middle", "Little"),
    "peace": ("Thumb", "Little"),
    "gun": ("Middle", "Little"),
    "thumbs_up": ("Index", "Middle", "Little"),
    "rock": ("Thumb", "Middle"),
    "open": (),
}

#: How many worst triangles to name.
WORST_FACES = 20


# --- skinning ---------------------------------------------------------

def _skin_matrices(armature, mesh_obj) -> dict:
    """Per bone: the matrix that takes a rest vertex to its posed place.

    Object space in, object space out, so the caller never has to
    think about the two objects' world transforms separately.
    """
    to_world = mesh_obj.matrix_world
    from_world = mesh_obj.matrix_world.inverted()
    arm_world = armature.matrix_world
    matrices = {}
    for pose_bone in armature.pose.bones:
        rest = pose_bone.bone.matrix_local
        matrices[pose_bone.name] = (
            from_world @ arm_world @ pose_bone.matrix
            @ rest.inverted() @ to_world)
    return matrices


def _influences(obj):
    """Per vertex: [(bone name, weight)], normalised, dominant first."""
    names = {g.index: g.name for g in obj.vertex_groups}
    rows = []
    for vertex in obj.data.vertices:
        pairs = []
        for element in vertex.groups:
            name = names.get(element.group)
            weight = float(element.weight)
            if name is None or weight <= 0.0:
                continue
            pairs.append((name, weight))
        total = sum(w for _n, w in pairs)
        if total > 0:
            pairs = [(n, w / total) for n, w in pairs]
        pairs.sort(key=lambda pair: -pair[1])
        rows.append(pairs)
    return rows


def _blend(co, pairs, matrices, dominant_only=False):
    """Linear blend skinning, or the rigid counterfactual."""
    if not pairs:
        return co.copy()
    if dominant_only:
        matrix = matrices.get(pairs[0][0])
        return matrix @ co if matrix else co.copy()
    out = Vector((0.0, 0.0, 0.0))
    used = 0.0
    for name, weight in pairs:
        matrix = matrices.get(name)
        if matrix is None:
            continue
        out += (matrix @ co) * weight
        used += weight
    if used <= 0.0:
        return co.copy()
    return out / used


# --- the digits -------------------------------------------------------

def _digit_bones(armature, side, digit):
    return [armature.pose.bones.get(side + digit + joint)
            for joint in JOINTS]


def _digit_axis(armature, side, digit):
    """(root, tip, unit direction) of a whole digit at REST."""
    bones = armature.data.bones
    proximal = bones.get(side + digit + "Proximal")
    distal = bones.get(side + digit + "Distal")
    if proximal is None or distal is None:
        return None
    root = Vector(proximal.head_local)
    tip = Vector(distal.tail_local)
    direction = tip - root
    if direction.length == 0:
        return None
    return root, tip, direction.normalized()


def _segment_distance(co, segments) -> float:
    """Distance to the nearest of a digit's own bone SEGMENTS.

    NOT to the root-to-tip line. Measured the hard way: against the
    straight axis, every build reported the same 18.4mm worst growth
    in a fist, source and derivative alike, because a curled digit's
    root-to-tip line is a chord and every vertex on the outside of the
    bend legitimately moves away from it. The chord measured the pose,
    not the defect. Following the three segments bends with the finger,
    so what is left is excursion the finger did not ask for.
    """
    best = float("inf")
    for head, tail in segments:
        direction = tail - head
        length_squared = direction.dot(direction)
        if length_squared <= 0.0:
            best = min(best, (co - head).length)
            continue
        t = max(0.0, min(1.0, (co - head).dot(direction)
                         / length_squared))
        best = min(best, (co - (head + direction * t)).length)
    return best


def _find_bend(armature, side, digit) -> dict:
    """Which local axis, and which sign, actually curls this digit.

    Tried rather than assumed: all three axes, both signs, keeping
    whichever brings the fingertip closest to the wrist. A rotation is
    a pseudo-vector and a sign guessed from one side inverts on the
    other, which is how an earlier wave opened one eyelid while
    closing the other.
    """
    hand = armature.data.bones.get(side + "Hand")
    distal = armature.pose.bones.get(side + digit + "Distal")
    proximal = armature.pose.bones.get(side + digit + "Proximal")
    if hand is None or distal is None or proximal is None:
        return {"axis": None, "sign": 0.0, "note": "digit not in rig"}
    palm = Vector(hand.head_local)

    def tip_distance() -> float:
        bpy.context.view_layer.update()
        return (distal.tail - palm).length

    best = None
    baseline = tip_distance()
    for index, axis in enumerate("XYZ"):
        for sign in (1.0, -1.0):
            euler = [0.0, 0.0, 0.0]
            euler[index] = math.radians(45.0) * sign
            proximal.rotation_mode = "XYZ"
            proximal.rotation_euler = euler
            distance = tip_distance()
            proximal.rotation_euler = (0.0, 0.0, 0.0)
            if best is None or distance < best[0]:
                best = (distance, axis, sign)
    bpy.context.view_layer.update()
    return {"axis": best[1], "sign": best[2],
            "rest_tip_to_palm_mm": round(baseline * 1000.0, 3),
            "curled_tip_to_palm_mm": round(best[0] * 1000.0, 3)}


def _apply_pose(armature, closed, bends) -> None:
    for pose_bone in armature.pose.bones:
        pose_bone.rotation_mode = "XYZ"
        pose_bone.rotation_euler = (0.0, 0.0, 0.0)
    for side in SIDES:
        for digit in closed:
            bend = bends.get((side, digit))
            if not bend or not bend.get("axis"):
                continue
            index = "XYZ".index(bend["axis"])
            for joint in JOINTS:
                pose_bone = armature.pose.bones.get(side + digit + joint)
                if pose_bone is None:
                    continue
                euler = [0.0, 0.0, 0.0]
                euler[index] = (math.radians(FULL_CURL[joint])
                                * bend["sign"])
                pose_bone.rotation_euler = euler
    bpy.context.view_layer.update()


# --- measurement ------------------------------------------------------

def _aspect(a, b, c):
    """Longest edge over shortest altitude. 1.0 is equilateral-ish."""
    edges = [(b - a).length, (c - b).length, (a - c).length]
    longest = max(edges)
    area = ((b - a).cross(c - a)).length * 0.5
    if area <= 1e-12 or longest <= 0.0:
        return float("inf"), area
    altitude = 2.0 * area / longest
    if altitude <= 1e-12:
        return float("inf"), area
    return longest / altitude, area


def _bone_distance(armature, a: str, b: str):
    """How many joints apart two bones are in the armature tree."""
    bones = armature.data.bones
    if a not in bones or b not in bones:
        return None

    def chain(name):
        out, bone = [], bones[name]
        while bone is not None:
            out.append(bone.name)
            bone = bone.parent
        return out

    up_a, up_b = chain(a), chain(b)
    index_b = {name: i for i, name in enumerate(up_b)}
    for i, name in enumerate(up_a):
        if name in index_b:
            return i + index_b[name]
    return None


def _weight_outliers(obj, armature, influences, labels) -> dict:
    """Vertices influenced by a bone more than two joints from their own.

    THE SPIKE MECHANISM NOBODY HAS LOOKED FOR YET. A cross-DIGIT
    weight is one joint pair away and `q10` already counts those; a
    vertex on the hand holding a weight from the arm, or from the
    other hand, is a different defect and would produce a much longer
    spike. It must be ruled out before the web is blamed.

    SCOPED TO THE DIGITS. An unscoped scan of this body returns 4,276
    vertices on the frozen master, which is not a finding -- it is the
    torso and the legs blending across a long bone chain exactly as
    they should. The question is about hands.
    """
    worst = []
    count = 0
    for index, pairs in enumerate(influences):
        if labels[index] is None:
            continue
        if len(pairs) < 2:
            continue
        dominant = pairs[0][0]
        for name, weight in pairs[1:]:
            if weight < CROSS_WEIGHT_MIN:
                continue
            distance = _bone_distance(armature, dominant, name)
            if distance is None or distance <= 2:
                continue
            count += 1
            worst.append({"vertex": index, "dominant": dominant,
                          "foreign": name, "weight": round(weight, 4),
                          "bone_distance": distance})
    worst.sort(key=lambda row: (-row["bone_distance"], -row["weight"]))
    return {"vertices": count, "worst": worst[:WORST_FACES]}


def _stray_weights(obj, armature, influences) -> dict:
    """Vertices whose dominant bone is a stranger to their neighbours.

    THE DEFECT THIS FOUND. Vertex 19908 of the frozen master sits on
    the left middle FINGERTIP at (0.6835, -0.0382, 0.8125), ringed by
    vertices dominated by `LeftMiddleDistal` -- and its own dominant
    bone is `LeftUpperArm`. In an A-posed master that is invisible:
    the mesh was authored in the rest pose, nothing deforms, and the
    vertex sits exactly where it was modelled.

    `c1_tpose` then re-rested the rig and carried the mesh through
    linear blend skinning, vertex by vertex, by each vertex's own
    weights. Its neighbours travelled with the finger to z = 1.192.
    It travelled with the upper arm to z = 1.014, 178mm away, and the
    quads joining it to the fingertip became a 183mm sliver. Vertex
    462 does the same on the right thumb at 163mm.

    That sliver is at REST. It needs no gesture to appear, which is
    why Gary saw a spike simply wearing the avatar.

    THE TEST IS TOPOLOGICAL, NOT SPATIAL. "Far from its bone" would
    accuse every long-boned region on the body. A vertex is a stray
    when none of its EDGE NEIGHBOURS shares a bone within two joints
    of its own -- it is surrounded by relatives of a bone it does not
    belong to.
    """
    mesh = obj.data
    neighbours = {}
    for edge in mesh.edges:
        a, b = edge.vertices
        neighbours.setdefault(a, set()).add(b)
        neighbours.setdefault(b, set()).add(a)

    dominant = [pairs[0][0] if pairs else None for pairs in influences]
    cache = {}

    def distance(a, b):
        if a is None or b is None:
            return None
        key = (a, b) if a <= b else (b, a)
        if key not in cache:
            cache[key] = _bone_distance(armature, a, b)
        return cache[key]

    strays = []
    for index, own in enumerate(dominant):
        if own is None:
            continue
        near = neighbours.get(index)
        if not near:
            continue
        best = None
        for other in near:
            hops = distance(own, dominant[other])
            if hops is None:
                continue
            if best is None or hops < best:
                best = hops
        if best is None or best <= 2:
            continue
        longest = 0.0
        for other in near:
            longest = max(longest, (mesh.vertices[index].co
                                    - mesh.vertices[other].co).length)
        strays.append({
            "vertex": index,
            "dominant": own,
            "min_neighbour_bone_hops": best,
            "neighbour_dominants": sorted(
                {dominant[o] for o in near if dominant[o]}),
            "co": [round(float(c), 5) for c in mesh.vertices[index].co],
            "longest_incident_edge_mm": round(longest * 1000.0, 3),
            "weight": round(influences[index][0][1], 4),
        })
    strays.sort(key=lambda row: -row["longest_incident_edge_mm"])
    return {"vertices": len(strays),
            "worst_incident_edge_mm": (
                strays[0]["longest_incident_edge_mm"] if strays
                else 0.0),
            "strays": strays[:WORST_FACES]}


def _measure_pose(obj, armature, influences, labels, segments,
                  rest_radial) -> dict:
    matrices = _skin_matrices(armature, obj)
    posed = []
    rigid = []
    for vertex in obj.data.vertices:
        pairs = influences[vertex.index]
        posed.append(_blend(vertex.co, pairs, matrices))
        rigid.append(_blend(vertex.co, pairs, matrices,
                            dominant_only=True))

    excursions = []
    for index, label in enumerate(labels):
        if label is None:
            continue
        own = segments.get(label)
        if own is None:
            continue
        # The digit's segments move with the digit, so the posed
        # distance is taken to the POSED skeleton, not the rest one.
        radial = _segment_distance(posed[index], own)
        growth = radial - rest_radial[index]
        excursions.append({
            "vertex": index,
            "digit": "".join(label),
            "radial_growth_mm": round(growth * 1000.0, 4),
            "lbs_minus_rigid_mm": round(
                (posed[index] - rigid[index]).length * 1000.0, 4),
        })

    by_radial = sorted(excursions,
                       key=lambda row: -row["radial_growth_mm"])
    by_drag = sorted(excursions,
                     key=lambda row: -row["lbs_minus_rigid_mm"])

    mesh = obj.data
    mesh.calc_loop_triangles()
    faces = []
    for tri in mesh.loop_triangles:
        corners = [posed[i] for i in tri.vertices]
        ratio, area = _aspect(*corners)
        digits = {("".join(labels[i]) if labels[i] else None)
                  for i in tri.vertices}
        digits.discard(None)
        if not digits:
            continue
        faces.append({
            "verts": [int(i) for i in tri.vertices],
            "aspect": (round(ratio, 3) if ratio != float("inf")
                       else None),
            "area_mm2": round(area * 1e6, 6),
            "longest_edge_mm": round(max(
                (corners[1] - corners[0]).length,
                (corners[2] - corners[1]).length,
                (corners[0] - corners[2]).length) * 1000.0, 4),
            "digits": sorted(digits),
            "cross_digit": len(digits) > 1,
        })
    faces.sort(key=lambda row: -(row["aspect"] or 0.0))

    cross = [row for row in faces if row["cross_digit"]]
    return {
        "vertices_measured": len(excursions),
        "worst_radial_growth_mm": (by_radial[0]["radial_growth_mm"]
                                   if by_radial else None),
        "worst_radial": by_radial[:WORST_FACES],
        "worst_lbs_minus_rigid_mm": (by_drag[0]["lbs_minus_rigid_mm"]
                                     if by_drag else None),
        "worst_drag": by_drag[:WORST_FACES],
        "worst_aspect": faces[:WORST_FACES],
        "worst_aspect_value": faces[0]["aspect"] if faces else None,
        "cross_digit_faces": len(cross),
        "worst_cross_digit_aspect": (cross[0]["aspect"] if cross
                                     else None),
        "worst_cross_digit_faces": cross[:WORST_FACES],
    }


def survey(blend: Path, mesh_names) -> dict:
    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
    armature = common.armature_of(bpy.data.objects)
    meshes = [bpy.data.objects[n] for n in mesh_names
              if n in bpy.data.objects]
    if not meshes:
        raise SystemExit(
            f"none of {list(mesh_names)} are in {blend.name}")

    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="POSE")
    bends = {}
    for side in SIDES:
        for digit in DIGITS:
            bends[(side, digit)] = _find_bend(armature, side, digit)

    out = {"blend": str(blend),
           "bend_axes": {f"{s}{d}": v for (s, d), v in bends.items()},
           "meshes": {}}

    for obj in meshes:
        labels, _cross = forensics._vertex_digits(obj)
        if not any(labels):
            continue
        influences = _influences(obj)

        def digit_segments():
            """Each digit's three bone segments, in the current pose."""
            out = {}
            for side in SIDES:
                for digit in DIGITS:
                    parts = []
                    for joint in JOINTS:
                        pose_bone = armature.pose.bones.get(
                            side + digit + joint)
                        if pose_bone is None:
                            continue
                        parts.append((pose_bone.head.copy(),
                                      pose_bone.tail.copy()))
                    if parts:
                        out[(side, digit)] = parts
            return out

        _apply_pose(armature, (), bends)
        matrices = _skin_matrices(armature, obj)
        rest_segments = digit_segments()
        rest_positions = [_blend(v.co, influences[v.index], matrices)
                          for v in obj.data.vertices]
        rest_radial = [0.0] * len(obj.data.vertices)
        for index, label in enumerate(labels):
            if label is None or label not in rest_segments:
                continue
            rest_radial[index] = _segment_distance(
                rest_positions[index], rest_segments[label])

        rows = {}
        for pose_name, closed in POSES.items():
            _apply_pose(armature, closed, bends)
            rows[pose_name] = _measure_pose(
                obj, armature, influences, labels, digit_segments(),
                rest_radial)
        _apply_pose(armature, (), bends)

        out["meshes"][obj.name] = {
            "vertices": len(obj.data.vertices),
            "triangles": quest.triangle_count(obj),
            "vertices_per_digit": {
                "".join(label): sum(1 for x in labels if x == label)
                for label in sorted(set(x for x in labels if x))},
            "weight_outliers": _weight_outliers(obj, armature,
                                                influences, labels),
            "stray_weights": _stray_weights(obj, armature, influences),
            "poses": rows,
        }

    bpy.ops.object.mode_set(mode="OBJECT")
    return out


def main() -> None:
    started = time.time()
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    common.guard_output(out_dir / "c4_hand_pose_probe.json")

    from blender_scripts.authoring.lb_quest.q6_good import GOOD_OBJECT

    from blender_scripts.authoring.lb_unity import common as unity

    work = REPO_ROOT / "builds" / "_work" / "lord-beeruz"
    published = Path(job.get("published_quest",
                             work / "0.6.0-quest"))
    protected = Path(job.get("protected_quest",
                             work / "0.6.1-quest-protected"))

    # SIX BUILDS, because the question is not "is the spike there" but
    # "which of the two causes put it there". The published pair and
    # the protected pair differ ONLY in the decimation options; both
    # derive from the same corrected master.
    builds = {
        # `SOURCE_BLEND` is the frozen original by definition, and
        # `quest.FACE_BLEND` follows the current-master pointer -- so
        # these two rows are the negative control and the live master,
        # and they must both be here for either to mean anything.
        "pc_frozen": (unity.FROZEN_FACE_BLEND, quest.MESH_ORDER),
        "pc_corrected": (quest.FACE_BLEND, quest.MESH_ORDER),
        # The successor: hand weights repaired and eyes re-aimed
        # BEFORE the T-pose re-rest, which is the order that stops the
        # two stray vertices from being flung 183mm.
        "pc_repaired": (Path(job.get(
            "repaired_pc",
            out_dir / "lord-zyvrax-1.0.0-pc-repaired.blend")),
            quest.MESH_ORDER),
        "medium_published": (published / "q3_textures.blend",
                             (quest.BODY_OBJECT, quest.MOUTH_OBJECT)),
        "good_published": (published / "q6_good.blend",
                           (GOOD_OBJECT,)),
        "medium_protected": (protected / "q3_textures.blend",
                             (quest.BODY_OBJECT, quest.MOUTH_OBJECT)),
        "good_protected": (protected / "q6_good.blend",
                           (GOOD_OBJECT,)),
    }

    surveys = {}
    for tag, (blend, names) in builds.items():
        if not Path(blend).is_file():
            surveys[tag] = {"missing": str(blend)}
            continue
        surveys[tag] = survey(Path(blend), names)

    verdict = {}
    for tag, block in surveys.items():
        if "meshes" not in block:
            continue
        row = {}
        for mesh, facts in block["meshes"].items():
            fist = facts["poses"].get("fist", {})
            row[mesh] = {
                "fist_worst_radial_growth_mm":
                    fist.get("worst_radial_growth_mm"),
                "fist_worst_lbs_minus_rigid_mm":
                    fist.get("worst_lbs_minus_rigid_mm"),
                "fist_worst_aspect": fist.get("worst_aspect_value"),
                "fist_worst_cross_digit_aspect":
                    fist.get("worst_cross_digit_aspect"),
                "fist_cross_digit_faces":
                    fist.get("cross_digit_faces"),
                "weight_outlier_vertices":
                    facts["weight_outliers"]["vertices"],
                "stray_weight_vertices":
                    facts["stray_weights"]["vertices"],
                "stray_worst_incident_edge_mm":
                    facts["stray_weights"]["worst_incident_edge_mm"],
                "worst_pose_radial": max(
                    ((name, p.get("worst_radial_growth_mm") or 0.0)
                     for name, p in facts["poses"].items()),
                    key=lambda pair: pair[1]),
            }
        verdict[tag] = row

    payload = {
        "stage": "c4_hand_pose_probe",
        "read_only": True,
        "frame": "BLENDER space, Z up, metres unless a name says mm",
        "cross_weight_min": CROSS_WEIGHT_MIN,
        "full_curl_deg": FULL_CURL,
        "poses": {k: list(v) for k, v in POSES.items()},
        "builds": {k: str(v[0]) for k, v in builds.items()},
        "surveys": surveys,
        "verdict": verdict,
        "wall_seconds": round(time.time() - started, 3),
    }
    common.write_json(out_dir / "c4_hand_pose_probe.json", payload)
    common.announce({"stage": "c4_hand_pose_probe", "ok": True,
                     "verdict": verdict})


if __name__ == "__main__":
    main()
