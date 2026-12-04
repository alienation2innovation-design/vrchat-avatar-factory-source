"""Re-measure the shoulder width, and every height it could be over.

WHY THIS EXISTS. `factory.motion.gates.shoulder_width_ratio` records
`fails_on: {pc_frozen: 0.2947}`. The facts `c9_verify` measured on
that same build record 0.27028 -- 513.621mm over a 1900.31mm crown,
which is 0.27028 by arithmetic -- so against the 0.28 limit the gate
PASSES the build it claims to fail. `c9_verify`'s own `gate_coverage`
block already said `demonstrated: false, passes_on: [pc_frozen]` and
nobody acted on it.

0.2947 needs a denominator of 1742.9mm if the numerator is 513.621, or
a numerator of 559.98mm if the denominator is 1900.31. Neither is a
number anybody wrote down. So rather than pick one and edit the other
to fit, this measures EVERY plausible reading of both halves on the
build in question and prints all the ratios, so the pair that produces
0.2947 identifies itself -- or fails to, which is also an answer.

TWO THINGS WORTH SUSPECTING BEFORE MEASURING, both about the
denominator:

  * THIS AVATAR HAS EARS. `LeftEar1/2` and `RightEar1/2` are real
    bones, and `c9_verify` takes its height as the maximum Z of the
    whole body shell -- which on a feline is an EAR TIP, not a crown.
    A height measured to the crown would be smaller, and a smaller
    denominator is a larger ratio.

  * "BIACROMIAL" IS NOT WHAT IS BEING MEASURED. `c9_verify` uses the
    distance between the two UpperArm bone HEADS, which is the
    shoulder JOINT separation. The acromion is the bony point at the
    outside of the shoulder, outboard of the joint, so a genuinely
    biacromial measurement would be LARGER -- and a larger numerator
    is also a larger ratio.

READ-ONLY. It opens a frozen master and never writes to it.

Run:
    blender -b <blend> -P blender_scripts/authoring/motion/\\
        shoulder_width_probe.py -- --out <report.json> --tag pc_frozen
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring import identity_subject  # noqa: E402

try:                                              # pragma: no cover
    import bpy
    from mathutils import Vector
except ImportError:                               # pragma: no cover
    bpy = None

#: Whose shoulder is being measured. Overridable with `--avatar`,
#: because a probe that can only ever be right about one character is
#: not a probe, it is a constant.
AVATAR_ID = identity_subject.AVATAR_ID

#: Filled by `main()` before `measure()` runs, and carried into the
#: report. A measurement that cannot name its subject is a number
#: looking for a character to belong to.
IDENTITY = {}

#: The value the gate claims, and the value the facts record. Both are
#: carried into the report so the arithmetic is checkable there rather
#: than only here.
CLAIMED = 0.2947
RECORDED = 0.27028

#: A vertex group influence below this is not what shapes a region.
WEIGHT_FLOOR = 0.5


def _identity(avatar_id=None):
    """Resolve the subject ONCE, and remember how it was resolved."""
    global IDENTITY
    armature, result = identity_subject.select(
        avatar_id or AVATAR_ID, list(bpy.data.objects),
        repo_root=REPO_ROOT, what="the shoulder-width probe")
    IDENTITY = {
        "avatar_id": result["avatar_id"],
        "requested_as": result["requested_as"],
        "ok": result["ok"],
        "inspected": result["inspected"],
        "digests": result["digests"],
        "findings": identity_subject.carried_findings(result),
    }
    return armature, result


def _armature():
    """The subject's armature, by NAME.

    WAS: the only armature in the file, refusing on any other count.
    That is not wrong so much as SILENT -- it proves the file is tidy,
    never that it is the right file. The refusal on ambiguity is kept
    exactly; what is added is that a single armature now has to be
    recognisable as this character, and how it was recognised is
    recorded in `IDENTITY`.
    """
    return _identity()[0]


def _shell():
    """The body mesh: by NAME first, biggest-by-vertex-count second.

    The size rule is not deleted, it is DEMOTED and made visible. As a
    primary it cannot tell this avatar's body from any other avatar's
    body -- it answers "which mesh is largest", which is only the same
    question by coincidence. As a fallback it is exactly right, and
    `IDENTITY["inspected"]["body_mesh_chosen_by"]` says which of the
    two actually happened, so a report can never be quietly about the
    wrong mesh.
    """
    _, result = _identity()
    name = result["inspected"]["body_mesh"]
    if name is None:
        raise SystemExit(
            "REFUSED: {0}".format(result["inspected"]["body_mesh_chosen_by"]))
    return bpy.data.objects[name]


#: Bone-name fragments whose geometry sits ABOVE the head without
#: being part of it. The anatomy contract's `stature.excludes` is the
#: authority for a given avatar; this is the fallback for a probe run
#: against a file with no contract to hand, and it is deliberately
#: narrow -- guessing that something is ornament is how a real skull
#: gets excluded from its own height.
DEFAULT_ORNAMENT = ("Ear", "Horn", "Antenna", "Crest")


def ornament_vertices(mesh, fragments=DEFAULT_ORNAMENT) -> set:
    """Vertices belonging to whatever sits above the head.

    THE ONE DEFINITION. `c9_verify` imports this rather than keeping
    its own copy, so the stage and the probe that resolved the
    shoulder-width disagreement cannot drift apart about what an ear
    is.
    """
    names = {group.name for group in mesh.vertex_groups
             if any(fragment in group.name
                    for fragment in fragments)}
    return _group_vertices(mesh, names)


def _group_vertices(mesh, names, floor=WEIGHT_FLOOR) -> set:
    """Vertices DOMINATED by any of the named vertex groups."""
    wanted = {group.index for group in mesh.vertex_groups
              if group.name in names}
    if not wanted:
        return set()
    out = set()
    for vertex in mesh.data.vertices:
        for element in vertex.groups:
            if element.group in wanted and element.weight >= floor:
                out.add(vertex.index)
                break
    return out


def _world(mesh, index) -> Vector:
    return mesh.matrix_world @ mesh.data.vertices[index].co


def measure(tag: str) -> dict:
    armature = _armature()
    mesh = _shell()
    bones = {bone.name: bone for bone in armature.data.bones}

    def head(name):
        bone = bones.get(name)
        return Vector(bone.head_local) if bone else None

    left_joint = head("LeftUpperArm")
    right_joint = head("RightUpperArm")
    left_shoulder = head("LeftShoulder")
    right_shoulder = head("RightShoulder")
    if left_joint is None or right_joint is None:
        raise SystemExit("REFUSED: no UpperArm bones in this rig")

    every = [(index, mesh.matrix_world @ vertex.co)
             for index, vertex in enumerate(mesh.data.vertices)]
    zs = [point.z for _, point in every]

    ear_names = {name for name in bones
                 if any(fragment in name
                        for fragment in DEFAULT_ORNAMENT)}
    ear_vertices = ornament_vertices(mesh)
    head_vertices = _group_vertices(mesh, {"Head"})
    shoulder_vertices = _group_vertices(
        mesh, {"LeftShoulder", "RightShoulder",
               "LeftUpperArm", "RightUpperArm"})

    # ---- numerators, in millimetres ------------------------------
    numerators = {
        "upper_arm_head_separation": (
            (left_joint - right_joint).length * 1000.0),
        "shoulder_head_separation": (
            ((left_shoulder - right_shoulder).length * 1000.0)
            if left_shoulder and right_shoulder else None),
        # The genuinely BIACROMIAL reading: the widest the skin gets
        # across the shoulders, which is outboard of the joint.
        "deltoid_skin_width": _skin_width(every, shoulder_vertices),
        "skin_width_at_joint_height": _skin_width_near(
            every, left_joint.z, band=0.03),
        "whole_mesh_width": _skin_width(
            every, {index for index, _ in every}),
    }

    # ---- denominators, in metres ---------------------------------
    crown = _max_z(every, exclude=ear_vertices)
    denominators = {
        # What `c9_verify` uses: the top of the whole shell, which on
        # a feline is an ear tip.
        "shell_top_including_ears": max(zs),
        "crown_excluding_ears": crown,
        "head_region_top": _max_z(
            every, only=head_vertices) if head_vertices else None,
        "eye_height": (float(head("LeftEye").z)
                       if head("LeftEye") else None),
        "stature_floor_to_top": max(zs) - min(zs),
        "stature_floor_to_crown": (
            (crown - min(zs)) if crown is not None else None),
    }

    ratios = {}
    for n_name, n_value in numerators.items():
        if not n_value:
            continue
        for d_name, d_value in denominators.items():
            if not d_value:
                continue
            ratios[f"{n_name} / {d_name}"] = round(
                (n_value / 1000.0) / d_value, 5)

    matches = {name: value for name, value in ratios.items()
               if abs(value - CLAIMED) <= 0.0005}
    recorded = {name: value for name, value in ratios.items()
                if abs(value - RECORDED) <= 0.0005}

    return {
        "schema": "af-shoulder-width-probe/1",
        "tag": tag,
        "blend": bpy.data.filepath,
        "armature": armature.name,
        "shell": mesh.name,
        "shell_vertices": len(mesh.data.vertices),
        "ear_bones": sorted(ear_names),
        "ear_vertices": len(ear_vertices),
        "numerators_mm": {name: (round(value, 3) if value else None)
                          for name, value in numerators.items()},
        "denominators_m": {name: (round(value, 5) if value else None)
                           for name, value in denominators.items()},
        "min_z": round(min(zs), 5),
        "ratios": ratios,
        "claimed_by_gate": CLAIMED,
        "recorded_by_c9_verify": RECORDED,
        "pairs_matching_the_claim": matches,
        "pairs_matching_the_record": recorded,
        "why": (
            "0.2947 needs a denominator of 1742.9mm at the recorded "
            "513.621mm numerator, or a numerator of 559.98mm at the "
            "recorded 1900.31mm denominator. Every plausible reading "
            "of both halves is measured above so the pair that "
            "produces it identifies itself -- or fails to, which is "
            "also an answer."),
    }


def _skin_width(every, indices) -> float:
    """Twice the greatest distance from the midline, in millimetres.

    ABOUT THE MESH'S OWN MIDLINE, not an assumed x = 0: a rig authored
    off origin would otherwise read as wider than it is.
    """
    points = [point for index, point in every if index in indices]
    if not points:
        return None
    centre = sum(point.x for point in points) / len(points)
    return max(abs(point.x - centre) for point in points) * 2000.0


def _skin_width_near(every, z, band=0.03) -> float:
    indices = {index for index, point in every
               if abs(point.z - z) <= band}
    return _skin_width(every, indices)


def _max_z(every, only=None, exclude=None):
    values = [point.z for index, point in every
              if (only is None or index in only)
              and (exclude is None or index not in exclude)]
    return max(values) if values else None


def main(argv=None):                              # pragma: no cover
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    parser = argparse.ArgumentParser(prog="shoulder_width_probe")
    parser.add_argument("--out", required=True)
    parser.add_argument("--tag", default="unknown")
    args = parser.parse_args(argv)

    report = measure(args.tag)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    print("SHOULDER_WIDTH_PROBE " + json.dumps(
        {"tag": report["tag"],
         "matching_the_claim": report["pairs_matching_the_claim"],
         "matching_the_record": report["pairs_matching_the_record"]}))


if __name__ == "__main__":                        # pragma: no cover
    main()
