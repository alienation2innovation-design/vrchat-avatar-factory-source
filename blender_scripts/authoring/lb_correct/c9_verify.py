"""C9 -- measure every build, apply every gate, to both ends.

`c2_verify` proved one thing well: that the T-pose correction moved
the mesh exactly as the rig moved, worst vertex 0.00036mm. It could
not have caught what this wave found, because nothing it measured
would change if two vertices were weighted to the wrong bone -- the
frozen master and the corrected one agree perfectly about where a
mis-weighted vertex should go.

So this measures the BODY rather than the transform, and it does it on
the negative control as well as on the successor. The rule from the
plan, kept literally: a gate that has never failed has never been
tested. Every gate is run against the frozen master, the published
corrected master, the repaired successor and both Quest tiers, and the
report says which builds each gate fails -- so a gate that passes
everywhere is visible as the useless thing it is.

The gates themselves are NOT here. They live in `factory.qa.
zyvrax_gates` as pure functions over a dict, so the unit suite can
exercise every branch of every threshold without launching Blender.
This stage's whole job is to fill that dict in honestly.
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
from mathutils import Vector  # noqa: E402

from blender_scripts.authoring.lb_correct import common  # noqa: E402
from blender_scripts.authoring.lb_correct import (  # noqa: E402
    c4_hand_pose_probe as hands,
)
from blender_scripts.authoring.lb_correct import (  # noqa: E402
    c5_hand_repair as repair,
)
from blender_scripts.authoring.lb_correct import (  # noqa: E402
    c6_eye_probe as eyes,
)
from blender_scripts.authoring.lb_quest import common as quest  # noqa: E402
from blender_scripts.authoring.lb_quest import (  # noqa: E402
    q10_hand_forensics as forensics,
)
from factory.qa import zyvrax_gates  # noqa: E402

#: Gary's five tape measurements, when he has supplied them. Until
#: then `reach_ratio` reports UNMEASURED rather than guessing: the two
#: standard anthropometric conventions disagree about this rig by 65mm
#: and 141mm, which is the whole reason the number has to come from
#: his body.
MEASUREMENTS = REPO_ROOT / "measurements" / "gary-body.json"


def _crown_z(shell, points):
    """The top of the head with the ornament taken off.

    ONE DEFINITION, shared with the probe that resolved the
    disagreement, so the stage and its forensic re-measurement cannot
    drift apart. Falls back to the mesh top when the rig has no such
    region, which is the honest answer for an avatar with nothing
    above its head.
    """
    from blender_scripts.authoring.motion import (
        shoulder_width_probe as probe,
    )

    excluded = probe.ornament_vertices(shell)
    if not excluded:
        return float(points[:, 2].max())
    return max(
        float((shell.matrix_world @ vertex.co).z)
        for index, vertex in enumerate(shell.data.vertices)
        if index not in excluded)


def _arm_facts(armature, shell) -> dict:
    bones = {b.name: b for b in armature.data.bones}

    def length(name):
        bone = bones.get(name)
        if bone is None:
            return None
        return (Vector(bone.tail_local)
                - Vector(bone.head_local)).length

    upper = length("LeftUpperArm")
    lower = length("LeftLowerArm")
    hand = length("LeftHand")
    if not upper or not lower:
        return {}
    chain = upper + lower

    left_head = Vector(bones["LeftUpperArm"].head_local)
    right_head = Vector(bones["RightUpperArm"].head_local)
    biacromial = (left_head - right_head).length

    wrist = Vector(bones["LeftHand"].head_local)
    shoulder_to_wrist = (wrist - left_head).length

    points = np.array([tuple(shell.matrix_world @ v.co)
                       for v in shell.data.vertices], dtype=np.float64)
    top = float(points[:, 2].max())

    # THE CROWN, WITH THE EARS TAKEN OFF.
    #
    # `top` above is the maximum Z of the body mesh, and on this
    # avatar that is an EAR TIP. 1328 of the shell's 28,353 vertices
    # are dominated by the four Ear bones, and they stand 158.9mm
    # above the crown -- so `biacromial_over_height` has always been
    # divided by a pair of ears. 513.621mm over the ear tips is
    # 0.27028; over the crown it is 0.29495, which is the 0.2947 the
    # gate recorded and could no longer reproduce. The ears carried
    # this build across the 0.28 limit, from FAIL to PASS.
    #
    # `skull_top_m` and `biacromial_over_height` are LEFT EXACTLY AS
    # THEY WERE. They are what was measured and what the frozen gate
    # verdicts were computed from, and rewriting them would rewrite
    # the record. The corrected reading is added beside them.
    crown = _crown_z(shell, points)

    eye = bones.get("LeftEye")
    eye_height = float(Vector(eye.head_local).z) if eye else None

    # SCOPED TO THE ARM CHAIN. An all-bones scan put the eye bones in
    # here, so seating each eye pivot on its own eyeball -- a change
    # to the FACE -- failed a gate called `arm_symmetry` by 1.052mm.
    # A gate named for the arms measures the arms; the eyes have
    # `eye_symmetry` of their own.
    chain_names = {"Shoulder", "UpperArm", "LowerArm", "Hand"}
    worst_mirror = 0.0
    for name, bone in bones.items():
        if not name.startswith("Left"):
            continue
        part = name[len("Left"):]
        if part not in chain_names and common.digit_of(name) is None:
            continue
        twin = bones.get("Right" + part)
        if twin is None:
            continue
        a = Vector(bone.head_local)
        b = Vector(twin.head_local)
        worst_mirror = max(worst_mirror,
                           (a - Vector((-b.x, b.y, b.z))).length)

    worst_rest = 0.0
    for name in ("LeftUpperArm", "RightUpperArm", "LeftLowerArm",
                 "RightLowerArm"):
        bone = bones.get(name)
        if bone is None:
            continue
        direction = (Vector(bone.tail_local) - Vector(bone.head_local))
        if direction.length == 0:
            continue
        direction = direction.normalized()
        worst_rest = max(worst_rest, abs(math.degrees(math.asin(
            max(-1.0, min(1.0, direction.z))))))

    # THE CLAVICLE, AND WHY ITS OWN LENGTH IS A SEPARATE QUESTION.
    #
    # `biacromial_over_crown` says how far apart the two shoulder
    # JOINTS are. It cannot say where the clavicle that reaches them
    # STARTS. Measured on this rig the Shoulder bone is 259.082mm --
    # 1.48x the humerus -- and its head sits at x = -1.91mm, on the
    # midline, so the bone spans the entire half width and the arm
    # root is parked 256.8mm out. Unity gives the Shoulder bone two
    # low-range muscles and VRChat solves reach through UpperArm and
    # LowerArm, so that span buys nothing forward, overhead or across
    # the body -- and swings the whole arm through a 259mm radius for
    # a small muscle value, which is what "the shoulders feel locked"
    # is made of. An avatar can have a correct biacromial width and
    # still have this defect, which is why it is measured separately.
    clavicle = length("LeftShoulder")
    half_span = biacromial / 2.0
    clavicle_span = (clavicle / half_span
                     if clavicle and half_span else None)

    # THE WRIST AT REST. `rest_worst_from_horizontal_deg` above covers
    # the upper and lower arm only, and it measures height above the
    # horizontal plane -- so a hand set at an angle to its own forearm
    # inside that plane is invisible to it. Measured here at 15.462
    # degrees, entirely ungated until now.
    wrist_deviation = None
    fore = bones.get("LeftLowerArm")
    palm = bones.get("LeftHand")
    if fore is not None and palm is not None:
        fore_dir = Vector(fore.tail_local) - Vector(fore.head_local)
        palm_dir = Vector(palm.tail_local) - Vector(palm.head_local)
        if fore_dir.length > 0 and palm_dir.length > 0:
            wrist_deviation = round(
                math.degrees(fore_dir.angle(palm_dir)), 4)

    return {
        "upper_arm_mm": round(upper * 1000.0, 3),
        "lower_arm_mm": round(lower * 1000.0, 3),
        "hand_mm": round(hand * 1000.0, 3) if hand else None,
        "chain_mm": round(chain * 1000.0, 3),
        "clavicle_mm": round(clavicle * 1000.0, 3) if clavicle else None,
        "clavicle_span_fraction": (round(clavicle_span, 5)
                                   if clavicle_span else None),
        "wrist_rest_deviation_deg": wrist_deviation,
        "elbow_fraction": round(upper / chain, 5),
        "segment_difference_fraction": round(
            abs(upper - lower) / chain, 5),
        "biacromial_mm": round(biacromial * 1000.0, 3),
        "skull_top_m": round(top, 5),
        "biacromial_over_height": round(biacromial / top, 5)
        if top else None,
        "crown_m": round(crown, 5) if crown else None,
        "biacromial_over_crown": round(biacromial / crown, 5)
        if crown else None,
        "shoulder_to_wrist_mm": round(shoulder_to_wrist * 1000.0, 3),
        "eye_height_m": round(eye_height, 5) if eye_height else None,
        "reach_over_eye_height": (
            round(shoulder_to_wrist / eye_height, 5)
            if eye_height else None),
        "mirror_worst_mm": round(worst_mirror * 1000.0, 5),
        "rest_worst_from_horizontal_deg": round(worst_rest, 4),
    }


def _hand_facts(armature, meshes) -> dict:
    out = {"stray_weight_vertices": 0,
           "stray_worst_incident_edge_mm": 0.0,
           "max_cross_digit_weight": 0.0,
           "worst_bridge_signed_fraction": None,
           "min_distal_gap_mm": None,
           "fist_worst_cross_digit_aspect": 0.0,
           "vertices_per_digit": {}}
    axes = repair._digit_axes(armature)
    for obj in meshes:
        if obj.type != "MESH" or not obj.vertex_groups:
            continue
        labels = common.vertex_digit_labels(obj)
        if not any(labels):
            continue
        rows = repair._influence_map(obj)
        neighbours = repair._neighbours(obj)

        strays = repair._find_strays(obj, armature, rows, neighbours)
        out["stray_weight_vertices"] += len(strays)
        for row in strays:
            out["stray_worst_incident_edge_mm"] = max(
                out["stray_worst_incident_edge_mm"],
                row["longest_incident_edge_mm"])

        cross = repair._cross_digit_weights(obj, labels, rows)
        for row in cross.values():
            out["max_cross_digit_weight"] = max(
                out["max_cross_digit_weight"], row["max_weight"])

        junction = repair._junction(obj, labels, axes)
        worst = junction["worst_signed_fraction"]
        if worst is not None:
            out["worst_bridge_signed_fraction"] = (
                worst if out["worst_bridge_signed_fraction"] is None
                else max(out["worst_bridge_signed_fraction"], worst))

        gaps = repair._distal_gaps(obj, labels, axes)
        for value in gaps.values():
            out["min_distal_gap_mm"] = (
                value if out["min_distal_gap_mm"] is None
                else min(out["min_distal_gap_mm"], value))

        for label in set(x for x in labels if x):
            key = "".join(label)
            out["vertices_per_digit"][key] = sum(
                1 for x in labels if x == label)
    return out


def _fist_aspect(blend: Path, mesh_names) -> float:
    """The posed half, from `c4`'s own machinery rather than a copy."""
    survey = hands.survey(blend, mesh_names)
    worst = 0.0
    for facts in survey.get("meshes", {}).values():
        value = facts["poses"]["fist"].get("worst_cross_digit_aspect")
        if value:
            worst = max(worst, value)
    return round(worst, 4)


def _eye_facts(blend: Path, shell_name: str, objects: bool) -> dict:
    survey = eyes.survey(blend, shell_name, objects)
    sides = survey.get("sides", {})
    rest = [row.get("rest_gaze", {}).get("outward_deg")
            for row in sides.values()]
    rest = [v for v in rest if v is not None]
    envelope = survey.get("gaze_envelope", {})
    worst_out = [row["outward_at_outer_limit_deg"]
                 for row in envelope.values()]
    inner = [row["outward_at_inner_limit_deg"]
             for row in envelope.values()]
    recession = [row.get("recession_mm") for row in sides.values()]
    recession = [v for v in recession if v is not None]
    # THE BALL'S CENTROID, NOT THE OBJECT'S ORIGIN. Skinning rotates
    # the vertices about the bone, and the object origin is only a
    # transform the exporter folds away -- reading it reported a
    # 0.526mm pivot error on a pair of eyeballs whose centres sit
    # exactly on their bones.
    pivot = [row.get("eyeball", {}).get("centre_off_pivot_mm")
             for row in sides.values()]
    pivot = [v for v in pivot if v is not None]

    follow = []
    for row in sides.values():
        for name, facts in (row.get("lid_follow") or {}).items():
            if facts.get("driven_by_descriptor") and facts.get("present"):
                value = facts.get("fraction_of_required")
                if value is not None:
                    follow.append(value)

    symmetry = survey.get("symmetry", {})
    out = {
        "max_rest_outward_deg": round(max(rest), 4) if rest else None,
        "worst_outward_deg": (round(max(worst_out), 4) if worst_out
                              else None),
        "inner_gaze_deg": round(max(inner), 4) if inner else None,
        "worst_recession_mm": (round(max(recession), 4) if recession
                               else None),
        "max_pivot_off_centre_mm": (round(max(pivot), 4) if pivot
                                    else None),
        "min_lid_follow_fraction": (round(min(follow), 4) if follow
                                    else None),
        "bone_head_mirror_mm": symmetry.get("bone_head_mirror_mm"),
        "rest_outward_delta_deg": (
            round(abs(rest[0] - rest[1]), 5) if len(rest) == 2
            else None),
        "eyeball_triangles": {
            side: row.get("eyeball", {}).get("triangles")
            for side, row in sides.items()},
    }
    return out


def _derivative_facts(blend: Path, mesh_names, master_digits) -> dict:
    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
    armature = common.armature_of(bpy.data.objects)
    meshes = [bpy.data.objects[n] for n in mesh_names
              if n in bpy.data.objects]
    renderers = [o for o in bpy.data.objects if o.type == "MESH"]
    facts = {
        "triangles": sum(quest.triangle_count(o) for o in renderers),
        "skinned_meshes": len(renderers),
        "materials": sum(len(o.material_slots) for o in renderers),
        "bones": len(armature.data.bones),
    }
    keys = set()
    for obj in renderers:
        if obj.data.shape_keys:
            keys.update(b.name for b in obj.data.shape_keys.key_blocks)
    facts["visemes"] = sum(1 for n in keys if n.startswith("vrc.v_"))

    hand = _hand_facts(armature, meshes)
    fractions = []
    for digit, count in master_digits.items():
        got = hand["vertices_per_digit"].get(digit, 0)
        if count:
            fractions.append(got / float(count))
    facts["min_digit_vertex_fraction"] = (round(min(fractions), 4)
                                          if fractions else None)
    facts["vertices_per_digit"] = hand["vertices_per_digit"]

    protect = quest.protect_bone_names()
    facts["protected_triangles"] = quest.measure_region(
        meshes[0], protect) if meshes else None
    return facts, hand


def main() -> None:
    started = time.time()
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    common.guard_output(out_dir / "c9_verify.json")

    from blender_scripts.authoring.lb_quest.q6_good import GOOD_OBJECT

    from blender_scripts.authoring.lb_unity import common as unity

    work = REPO_ROOT / "builds" / "_work" / "lord-beeruz"
    published = Path(job.get("published_quest", work / "0.6.0-quest"))
    protected = Path(job.get("protected_quest",
                             work / "0.6.1-quest-protected"))
    repaired = Path(job.get(
        "repaired_pc",
        out_dir / "lord-zyvrax-1.0.0-pc-repaired.blend"))

    gary = None
    if MEASUREMENTS.is_file():
        import json

        gary = json.loads(MEASUREMENTS.read_text(encoding="utf-8"))

    # NAMED BY PATH, NOT BY POINTER. `quest.FACE_BLEND` resolves the
    # current-master pointer, so the moment the successor is promoted
    # the row labelled "the published master" silently becomes the
    # successor -- and this report claimed the published build passed
    # sixteen gates it fails. The negative control has to be addressed
    # by name or it stops being a control.
    masters = {
        "pc_frozen": unity.FROZEN_FACE_BLEND,
        "pc_corrected_published": Path(job.get(
            "published_pc",
            out_dir / "lord-zyvrax-0.9.0-pc-corrected.blend")),
        "pc_repaired": repaired,
    }

    facts = {}
    master_digits = {}
    for tag, blend in masters.items():
        if not Path(blend).is_file():
            facts[tag] = {"missing": str(blend)}
            continue
        bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
        armature = common.armature_of(bpy.data.objects)
        shell = bpy.data.objects[common.SHELL]
        arm = _arm_facts(armature, shell)
        hand = _hand_facts(armature, [shell])
        hand["fist_worst_cross_digit_aspect"] = _fist_aspect(
            Path(blend), quest.MESH_ORDER)
        eye = _eye_facts(Path(blend), common.SHELL, True)
        if tag == "pc_repaired" or not master_digits:
            master_digits = dict(hand["vertices_per_digit"])
        if gary:
            arm["gary_reach_over_eye_height"] = gary.get(
                "reach_over_eye_height")
        facts[tag] = {"arms": arm, "hands": hand, "eyes": eye}

    derivatives = {
        "good_published": (published / "q6_good.blend", (GOOD_OBJECT,)),
        "good_protected": (protected / "q6_good.blend", (GOOD_OBJECT,)),
    }
    for tag, (blend, names) in derivatives.items():
        if not Path(blend).is_file():
            facts[tag] = {"missing": str(blend)}
            continue
        row, hand = _derivative_facts(Path(blend), names, master_digits)
        hand["fist_worst_cross_digit_aspect"] = _fist_aspect(
            Path(blend), names)
        facts[tag] = {"derivative": row, "hands": hand,
                      "eyes": _eye_facts(Path(blend), GOOD_OBJECT,
                                         False)}

    # The second-pass survival fraction needs BOTH tiers of the same
    # pipeline, so it is filled in after everything is measured.
    for tag, quest_dir in (("good_published", published),
                           ("good_protected", protected)):
        if "derivative" not in facts.get(tag, {}):
            continue
        import json

        medium = quest_dir / "q1_reduce.json"
        if not medium.is_file():
            continue
        before = json.loads(medium.read_text(encoding="utf-8"))
        region = (before.get("protect_region", {}) or {}).get(
            "triangles_after")
        after = facts[tag]["derivative"]["protected_triangles"]
        if region and after:
            facts[tag]["derivative"][
                "protected_triangles_kept_fraction"] = round(
                    after / float(region), 4)

    results = {}
    for tag, row in facts.items():
        if "missing" in row:
            results[tag] = {"missing": row["missing"]}
            continue
        evaluated = zyvrax_gates.evaluate(row)
        results[tag] = {"gates": evaluated,
                        "summary": zyvrax_gates.summarise(evaluated)}

    # A GATE THAT PASSES EVERYWHERE HAS NEVER BEEN TESTED. Named here
    # rather than left for a reader to work out.
    coverage = {}
    for gate in zyvrax_gates.GATES:
        failing = [tag for tag, row in results.items()
                   if "gates" in row
                   and row["gates"][gate.name]["status"] == "FAIL"]
        passing = [tag for tag, row in results.items()
                   if "gates" in row
                   and row["gates"][gate.name]["status"] == "PASS"]
        coverage[gate.name] = {
            "fails_on": failing, "passes_on": passing,
            "demonstrated": bool(failing and passing),
            "known_failures": gate.fails_on,
        }

    payload = {
        "stage": "c9_verify",
        "read_only": True,
        "gary_measurements": str(MEASUREMENTS) if gary else None,
        "builds": {k: str(v) for k, v in masters.items()},
        "facts": facts,
        "results": results,
        "gate_coverage": coverage,
        "wall_seconds": round(time.time() - started, 3),
    }
    common.write_json(out_dir / "c9_verify.json", payload)
    common.announce({
        "stage": "c9_verify", "ok": True,
        "summary": {tag: row.get("summary") for tag, row in
                    results.items()},
        "undemonstrated_gates": sorted(
            name for name, row in coverage.items()
            if not row["demonstrated"]),
    })


if __name__ == "__main__":
    main()
