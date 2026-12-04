"""Q11 -- what the missing decimation options are actually worth.

`q1_reduce._decimate_to` shipped with neither a protective
`vertex_group` nor `use_symmetry`, and `q10` measured the consequence
on the delivered avatar: the digits kept 17-23% of their vertices
where the body as a whole kept 22.5%, the two hands kept DIFFERENT
fractions (LeftMiddle 30 verts against RightMiddle 24, LeftLittle 22
against RightLittle 30), and the Middle-Little gap the source authored
at 4.110mm opened to 7.397mm.

Both options now exist. Neither is switched on by taste, because a
decimation option is a claim about geometry. This stage runs the same
reduction many ways on THIS body and reports what each one did:

  * the shipped baseline, with nothing protected;
  * a sweep of REGION BUDGETS -- the hands and eyes held at a measured
    fraction of their source triangles rather than at all or nothing;
  * `use_symmetry` on and off against a geometry fingerprint, because
    "it made no difference" and "I forgot to set it" look identical in
    a summary table.

at BOTH tiers that matter -- the Medium body target `q1_reduce` aims
at, and the Good target `q6_good` aims at after the merge, which is
the second reduction landing on geometry the first one protected.

READ-ONLY. It opens the current master, decimates copies in memory,
and writes one JSON. Nothing it produces is an input to anything.
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
from mathutils.kdtree import KDTree  # noqa: E402

from blender_scripts.authoring.lb_quest import common  # noqa: E402
from blender_scripts.authoring.lb_quest import (  # noqa: E402
    q10_hand_forensics as forensics,
)
from blender_scripts.authoring.lb_quest.q1_reduce import (  # noqa: E402
    _decimate_region_to,
    _decimate_to,
)

#: The plans. `protect` names which region is held; `share` is the
#: fraction of that region's SOURCE triangles it is held at, or None
#: for no protection at all.
#:
#: Protection is a budget transfer and the transfer is priced here:
#: every row reports what the head region was left with, because
#: triangles moved into the hands come out of the face.
PLANS = (
    {"name": "baseline", "protect": None, "share": None},
    {"name": "digits", "protect": "digits", "share": 1.00},
    {"name": "digits_eyes", "protect": "digits_eyes", "share": 1.00},
    {"name": "hands", "protect": "hands_eyes", "share": 1.00},
    {"name": "hands_b60", "protect": "hands_eyes", "share": 0.60},
    {"name": "hands_b40", "protect": "hands_eyes", "share": 0.40},
)

#: Symmetry is tried against a geometry fingerprint rather than a
#: summary table, so a no-op is distinguishable from a mistake. It has
#: only ever been measured as a no-op on this mesh -- see the report's
#: `symmetry_control` block -- so it is not a dimension of the sweep.
SYMMETRY_CONTROL = ("baseline", "digits")


def _fingerprint(obj) -> str:
    """Geometry identity: rounded vertex coordinates, in order."""
    digest = hashlib.sha256()
    for vertex in obj.data.vertices:
        digest.update(("%.6f,%.6f,%.6f;" % tuple(vertex.co)).encode())
    return digest.hexdigest()[:16]


def _hand_mirror(obj, labels) -> dict:
    """Worst mirror residual between the two hands' digit vertices.

    The RIG mirrors to 0.00000mm; the two hands' SURFACES need not,
    and after an unsymmetrised collapse they do not. This is the
    number that says whether `use_symmetry` did anything.
    """
    left, right = [], []
    for index, label in enumerate(labels):
        if label is None:
            continue
        side, _digit = label
        co = obj.matrix_world @ obj.data.vertices[index].co
        (left if side == "Left" else right).append(co)
    if not left or not right:
        return {"left_vertices": len(left), "right_vertices": len(right),
                "worst_mm": None, "mean_mm": None}
    tree = KDTree(len(right))
    for i, co in enumerate(right):
        tree.insert(co, i)
    tree.balance()
    worst = 0.0
    total = 0.0
    for co in left:
        mirrored = co.copy()
        mirrored.x = -mirrored.x
        _, _, distance = tree.find(mirrored)
        worst = max(worst, distance)
        total += distance
    return {"left_vertices": len(left), "right_vertices": len(right),
            "worst_mm": round(worst * 1000.0, 4),
            "mean_mm": round(total / len(left) * 1000.0, 4)}


def _measure(obj, bones, regions) -> dict:
    """Everything `q10` measures, plus the region split.

    THE PROTECT GROUP MUST BE GONE BEFORE THIS RUNS. `_vertex_digits`
    picks each vertex's strongest influence out of ALL vertex groups,
    so a `quest_protect` weight of 1.0 outranks every finger bone and
    every digit label silently becomes None. Measured the hard way:
    the first run of this probe reported the source master as having
    25 LeftMiddle vertices and zero bridging faces, against `q10`'s
    175 and 21 on the identical file.
    """
    if obj.vertex_groups.get(common.PROTECT_GROUP) is not None:
        raise SystemExit(
            "the protect group is still on the mesh; it outranks the "
            "finger bones and would erase every digit label")
    labels, cross = forensics._vertex_digits(obj)
    per_digit = {}
    for label in labels:
        if label is not None:
            key = "".join(label)
            per_digit[key] = per_digit.get(key, 0) + 1
    faces = forensics._bridging_faces(obj, labels, bones)
    triangles = common.triangle_count(obj)
    region_rows = {name: common.measure_region(obj, names)
                   for name, names in regions.items()}
    return {
        "triangles": triangles,
        "vertices": len(obj.data.vertices),
        "region_triangles": region_rows,
        "triangles_outside_hands": triangles - region_rows["hands_eyes"],
        "vertices_per_digit": per_digit,
        "bridging_faces_total": sum(
            row["faces"] for row in faces["bridging_faces"].values()),
        "cross_digit_vertices_total": sum(
            row["vertices"] for row in cross.values()),
        "closest_approach_mm": forensics._digit_gaps(obj, labels),
        "hand_mirror": _hand_mirror(obj, labels),
        "fingerprint": _fingerprint(obj),
    }


def _bone_rows(armature) -> dict:
    wanted = set()
    for side in forensics.SIDES:
        for digit in forensics.DIGITS:
            for joint in forensics.JOINTS:
                wanted.add(side + digit + joint)
    return {bone.name: forensics._bone_row(bone)
            for bone in armature.data.bones if bone.name in wanted}


def _open_body(regions):
    objects = common.open_face()
    body = objects[common.SHELL]
    armature = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    return objects, body, _bone_rows(armature)


def _run(target: int, plan: dict, regions, source_regions: dict,
         symmetry: bool = False) -> dict:
    """One reduction, from a freshly opened master."""
    _objects, body, bones = _open_body(regions)

    bpy.ops.object.select_all(action="DESELECT")
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    # Shape keys block modifier_apply, and this stage only measures the
    # BASIS surface -- `q1_reduce` is where the keys are rebuilt.
    body.shape_key_clear()

    started = time.time()
    row = {"plan": plan["name"], "protect": plan["protect"],
           "share": plan["share"], "use_symmetry": symmetry}
    if plan["protect"] is None:
        row["region_budget"] = None
        row["decimation"] = _decimate_to(body, target,
                                         use_symmetry=symmetry)
    else:
        bone_names = regions[plan["protect"]]
        budget = int(round(source_regions[plan["protect"]]
                           * plan["share"]))
        row["region_budget"] = budget
        common.build_protect_group(body, bone_names, strength=1.0)
        row["region_pass"] = _decimate_region_to(
            body, common.PROTECT_GROUP, bone_names, budget)
        common.build_protect_group(body, bone_names, strength=1.0)
        row["decimation"] = _decimate_to(
            body, target, protect_group=common.PROTECT_GROUP,
            use_symmetry=symmetry)

    common.strip_protect_group(body)
    row.update(_measure(body, bones, regions))
    row["seconds"] = round(time.time() - started, 3)
    return row


def main() -> None:
    started = time.time()
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    common.guard_output(out_dir / "q11_protect_probe.json")

    digits = common.digit_bone_names()
    hands = common.hand_bone_names()
    eyes = common.eye_bone_names()
    regions = {"digits": digits, "hands": hands, "eyes": eyes,
               "head": common.head_bone_names(),
               "digits_eyes": digits | eyes,
               "hands_eyes": hands | eyes}

    # THE SOURCE, measured the same way, as the row every option is
    # judged against. A protection that does not move a number toward
    # this row has not protected anything.
    _objects, body, bones = _open_body(regions)
    source = _measure(body, bones, regions)

    tier = common.budget(common.TARGET_TIER)
    objects = {o.name: o for o in bpy.data.objects}
    separate = sum(common.triangle_count(objects[n]) for n in
                   (common.EYE_L, common.EYE_R, common.TEETH_UP,
                    common.TEETH_LO, common.TONGUE))
    medium_target = int(tier["triangles"] * common.TRIANGLE_SAFETY) \
        - separate
    # What `q6_good` asks of the merged mesh, expressed as a body-only
    # target so the same reduction runs here without the merge.
    good_target = int(common.budget("good")["triangles"]
                      * common.TRIANGLE_SAFETY) - 552
    source_regions = source["region_triangles"]

    results = {}
    for tier_name, target in (("medium_body", medium_target),
                              ("good_body", good_target)):
        results[tier_name] = {"target_triangles": target, "options": {}}
        for plan in PLANS:
            results[tier_name]["options"][plan["name"]] = _run(
                target, plan, regions, source_regions)

    # THE SYMMETRY CONTROL. Two plans re-run with `use_symmetry` on,
    # compared by geometry fingerprint rather than by summary, so the
    # option's worth is a fact rather than an impression.
    control = {}
    for plan in PLANS:
        if plan["name"] not in SYMMETRY_CONTROL:
            continue
        row = _run(good_target, plan, regions, source_regions,
                   symmetry=True)
        base = results["good_body"]["options"][plan["name"]]
        control[plan["name"]] = {
            "fingerprint_symmetry_off": base["fingerprint"],
            "fingerprint_symmetry_on": row["fingerprint"],
            "identical": base["fingerprint"] == row["fingerprint"],
            "hand_mirror_off": base["hand_mirror"],
            "hand_mirror_on": row["hand_mirror"],
        }

    payload = {
        "stage": "q11_protect_probe",
        "read_only": True,
        "source_blend": str(common.FACE_BLEND),
        "frame": "BLENDER space, Z up, metres; angles in degrees",
        "region_face_min_weight": common.REGION_FACE_MIN,
        "regions": {k: sorted(v) for k, v in regions.items()},
        "source": source,
        "results": results,
        "symmetry_control": control,
        "wall_seconds": round(time.time() - started, 3),
    }
    common.write_json(out_dir / "q11_protect_probe.json", payload)

    summary = {}
    for tier_name, block in results.items():
        summary[tier_name] = {
            name: {
                "triangles": row["triangles"],
                "regions": row["region_triangles"],
                "digits": row["vertices_per_digit"],
                "mirror_worst_mm": row["hand_mirror"]["worst_mm"],
                "fingerprint": row["fingerprint"],
            }
            for name, row in block["options"].items()}
    summary["symmetry_control"] = control
    common.announce({"stage": "q11_protect_probe", "ok": True,
                     "source_region_triangles":
                         source["region_triangles"],
                     "source_vertices_per_digit":
                         source["vertices_per_digit"],
                     "summary": summary})


if __name__ == "__main__":
    main()
