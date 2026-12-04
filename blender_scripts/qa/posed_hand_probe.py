"""Evaluate the SKINNED hand at a pose and export it. READ ONLY.

WHY THIS REPLACES THE DOMINANT-BONE EXPORT. `hand_surface_probe.py`
records a dominant bone per vertex, which is honest provenance and is
NOT authoritative deformation: a skinned vertex is a weighted blend of
several bones, and posing it rigidly by its heaviest one moves flesh the
armature would not move. Every final answer -- pad position, palm
penetration, inter-digit collision, trajectory collision, orientation
under pose -- must come from Blender's own evaluated mesh.

Gary, 2026-09-06: "use BLENDER'S ACTUAL EVALUATED SKINNED MESH
read-only... never save the .blend."

WHAT IT DOES, per trajectory sample:

  1. sets the thumb CMC/MCP/IP and the three finger chains from the
     SAME armature state -- one pose, never a posed thumb against rest
     fingers;
  2. updates the depsgraph;
  3. reads the mesh through `object.evaluated_get(depsgraph)`, so the
     armature modifier has actually run;
  4. transforms the deformed coordinates into the canonical palm frame,
     the frame `pad-coordinates.json` and the fixture already share;
  5. emits vertices, faces and the region map for
     `factory/motion/topology.py`.

IT NEVER SAVES. There is no `save_mainfile`, no export, no writeback;
the pose is set on an in-memory copy of a blend opened read-only and
discarded when the process exits.
`tests/unit/motion/test_posed_hand_probe.py` asserts that from the AST
rather than from this paragraph.

THE CONTROL THAT MAKES THE POSE TRUSTWORTHY. Converting a palm-frame
hinge into a Blender pose-bone rotation is exactly the kind of frame
conversion this campaign has already been burnt by, so the probe does
not ask to be believed: at every sample it also reports the evaluated
ThumbDistal tail, which the host-side model predicts independently. If
the two disagree beyond the model error the fixture documents, the pose
is wrong and the numbers must not be used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys

import bpy                                            # noqa: F401
from mathutils import Matrix, Quaternion, Vector      # noqa: F401

HERE = pathlib.Path(__file__).resolve()
REPO = HERE.parents[2]
for extra in (str(REPO), str(REPO / "blender_scripts" / "authoring" / "thumb")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import thumbprobe as tp                               # noqa: E402
from factory.motion import digit_axis as da           # noqa: E402
from factory.motion import hand as hand_mod           # noqa: E402
from factory.motion import probeconfig                # noqa: E402

SCHEMA = "af-posed-hand/2"
LEGACY_SCHEMA = "af-posed-hand/1"

REGIONS = {
    "thumb": ("ThumbProximal", "ThumbIntermediate", "ThumbDistal"),
    "index": ("IndexProximal", "IndexIntermediate", "IndexDistal"),
    "middle": ("MiddleProximal", "MiddleIntermediate", "MiddleDistal"),
    "little": ("LittleProximal", "LittleIntermediate", "LittleDistal"),
    "palm": ("Hand",),
}


def _canonical_frame(bones):
    def entry(name):
        b = bones[name]
        head = tuple(b.head_local)
        return {"head": list(head),
                "direction": list(da.sub(tuple(b.tail_local), head))}

    out = {}
    for side in ("Left", "Right"):
        spec = {f"{d}Proximal": entry(f"{side}{d}Proximal")
                for d in ("Index", "Middle", "Little")}
        spec["Hand"] = entry(f"{side}Hand")
        out[side] = hand_mod.palm_frame(spec)
    return out


def _to_palm(co, frame):
    rel = da.sub(tuple(co), tuple(frame["knuckle_centroid"]))
    return {"F": da.dot(rel, frame["F"]) * 1000.0,
            "S": da.dot(rel, frame["S"]) * 1000.0,
            "N": da.dot(rel, frame["N"]) * 1000.0}


def _palm_axis_to_armature(axis_palm, frame):
    """(F,S,N) components -> an armature-space direction."""
    f, s, n = frame["F"], frame["S"], frame["N"]
    return Vector((
        axis_palm[0] * f[0] + axis_palm[1] * s[0] + axis_palm[2] * n[0],
        axis_palm[0] * f[1] + axis_palm[1] * s[1] + axis_palm[2] * n[1],
        axis_palm[0] * f[2] + axis_palm[1] * s[2] + axis_palm[2] * n[2],
    )).normalized()


def _set_hinge(pose_bone, axis_armature, degrees):
    """Rotate a pose bone about an ARMATURE-space axis, in its own space.

    `matrix_basis` is relative to the bone's rest pose, so the axis has
    to arrive in the bone's rest basis. Composition down the chain is
    then Blender's, not ours -- which is the point of posing the rig
    instead of multiplying our own matrices.
    """
    rest = pose_bone.bone.matrix_local.to_3x3()
    axis_local = rest.inverted() @ axis_armature
    pose_bone.rotation_mode = "QUATERNION"
    pose_bone.rotation_quaternion = Quaternion(
        axis_local.normalized(), math.radians(degrees))


def _apply_pose(armature, side, cfg, frac, frame, finger_table):
    """ONE armature state: thumb and all three fingers together."""
    pb = armature.pose.bones
    for bone in pb:
        if bone.name.startswith(side):
            bone.rotation_mode = "QUATERNION"
            bone.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))

    cmc_axis = _palm_axis_to_armature(cfg["cmc_axis_palm"], frame)
    _set_hinge(pb[f"{side}ThumbProximal"], cmc_axis,
               cfg["cmc_deg"] * frac)
    mcp_axis = _palm_axis_to_armature(cfg["mcp_axis_palm"], frame)
    _set_hinge(pb[f"{side}ThumbIntermediate"], mcp_axis,
               cfg["mcp_deg"] * frac)
    ip_axis = _palm_axis_to_armature(cfg["ip_axis_palm"], frame)
    _set_hinge(pb[f"{side}ThumbDistal"], ip_axis, cfg["ip_deg"] * frac)

    # the fingers, from the fixture's own curl table, same frac
    finger_axis = _palm_axis_to_armature(finger_table["axis_palm"], frame)
    for digit in ("Index", "Middle", "Little"):
        for joint in ("Proximal", "Intermediate", "Distal"):
            _set_hinge(pb[f"{side}{digit}{joint}"], finger_axis,
                       finger_table[joint] * finger_table["sign"] * frac)


def _evaluated_positions(mesh_obj, keep, frame):
    deps = bpy.context.evaluated_depsgraph_get()
    evaluated = mesh_obj.evaluated_get(deps)
    mesh = evaluated.to_mesh()
    try:
        return [_to_palm(mesh.vertices[i].co, frame) for i in keep]
    finally:
        evaluated.to_mesh_clear()


def _distal_controls(armature, side, frame):
    """Bone endpoints that let a host falsify the requested pose."""
    thumb = armature.pose.bones[f"{side}ThumbDistal"]
    index = armature.pose.bones[f"{side}IndexDistal"]
    return {
        "thumb_distal_head_palm_mm": _to_palm(thumb.head, frame),
        "thumb_distal_tail_palm_mm": _to_palm(thumb.tail, frame),
        "index_distal_head_palm_mm": _to_palm(index.head, frame),
        "index_distal_tail_palm_mm": _to_palm(index.tail, frame),
    }


def _deform_bone_names(armature):
    """Bones that actually deform, by Blender's own flag."""
    return {bone.name for bone in armature.data.bones if bone.use_deform}


def _deform_weights(weights, deform_names, keep):
    """Normalized (bone, weight) pairs, deforming groups only.

    THE CERTIFICATE'S BOUND IS ONLY AS TIGHT AS THIS. Without it a
    vertex must be charged against every digit's chain, which on this
    hand made the travel bound 6.7-16.9 mm against a movement of 4.3 mm
    and certified nothing. Non-deforming groups are dropped rather than
    carried, because a group that drives nothing is not an influence,
    and the remainder is renormalized so the convex-combination premise
    the bound rests on is true of what is written down.
    """
    rows = []
    for vertex in keep:
        raw = {name: float(value)
               for name, value in (weights[vertex] or {}).items()
               if name in deform_names and float(value) > 0.0}
        total = sum(raw.values())
        rows.append({name: value / total for name, value in
                     sorted(raw.items())} if total > 0.0 else {})
    return rows


def _armature_modifier_facts(mesh_obj):
    """Whether a HOST re-skinner may reproduce this deformation.

    Linear blend skinning is a convex combination of rigid bone images.
    Dual quaternion (`use_deform_preserve_volume`), envelopes, a
    deforming modifier stacked AFTER the armature, or live shape keys
    each break that, and each would make a host re-skin a plausible
    wrong answer rather than a loud failure. So the facts are recorded
    and the host decides; the probe asserts nothing.
    """
    stack = []
    armature_at = None
    for position, modifier in enumerate(mesh_obj.modifiers):
        stack.append({"name": modifier.name, "type": modifier.type,
                      "show_viewport": bool(modifier.show_viewport),
                      "show_render": bool(modifier.show_render)})
        if modifier.type == "ARMATURE" and armature_at is None:
            armature_at = position
    facts = {
        "modifier_stack": stack,
        "armature_modifier_index": armature_at,
        "modifiers_after_armature": (
            [] if armature_at is None
            else [row["type"] for row in stack[armature_at + 1:]]),
        "shape_keys_present": bool(
            getattr(mesh_obj.data, "shape_keys", None)),
        "shape_key_count": (
            len(mesh_obj.data.shape_keys.key_blocks)
            if getattr(mesh_obj.data, "shape_keys", None) else 0),
    }
    if armature_at is not None:
        modifier = mesh_obj.modifiers[armature_at]
        facts.update({
            "use_deform_preserve_volume": bool(
                modifier.use_deform_preserve_volume),
            "use_vertex_groups": bool(modifier.use_vertex_groups),
            "use_bone_envelopes": bool(modifier.use_bone_envelopes),
        })
    return facts


def _deform_bone_rests(armature, deform_names, side, frame):
    """Every deforming bone's rest pose, in the SAME palm frame.

    Recorded in palm coordinates rather than armature coordinates so a
    host never has to guess the transform between them -- the frame that
    `co_palm_mm` is already written in is the one that travels.
    """
    rows = {}
    for bone in armature.data.bones:
        if bone.name not in deform_names or not bone.name.startswith(side):
            continue
        matrix = bone.matrix_local
        axes = tuple(tuple(matrix[r][c] for r in range(3))
                     for c in range(3))
        rows[bone.name] = {
            "head_palm_mm": _to_palm(bone.head_local, frame),
            "tail_palm_mm": _to_palm(bone.tail_local, frame),
            "parent": bone.parent.name if bone.parent else None,
            "rest_frame_palm": [
                {"F": da.dot(axis, frame["F"]),
                 "S": da.dot(axis, frame["S"]),
                 "N": da.dot(axis, frame["N"])} for axis in axes],
            "rest_frame_columns_are": (
                "matrix_local's upper-left 3x3 read COLUMN-wise, each "
                "projected onto the palm axes; column 1 runs head->tail"),
        }
    return rows


def _surface_index(mesh_obj, weights, side):
    """The stable evaluated subset and its original-vertex identity."""
    region_of = {}
    floor = tp.PAD_WEIGHT_FLOOR
    for region, suffixes in REGIONS.items():
        names = {f"{side}{suffix}" for suffix in suffixes}
        for index, weighted in enumerate(weights):
            if index not in region_of and any(
                    weighted.get(name, 0.0) >= floor for name in names):
                region_of[index] = region
    keep = sorted(region_of)
    local = {vertex: position for position, vertex in enumerate(keep)}
    faces = [[local[vertex] for vertex in polygon.vertices]
             for polygon in mesh_obj.data.polygons
             if all(vertex in local for vertex in polygon.vertices)]
    # THE CENSUS, AND IT IS PURELY ADDITIVE. `keep` above is
    # untouched, so no scored subject moves and no collision
    # count changes. What it adds is the number no document
    # could previously report: how many vertices were EXPECTED.
    #
    # `> 0.0` is a PRESENCE test, not a new tunable -- it asks
    # whether a region bone influences the vertex at all. `keep`
    # filters the same set by the dominant-influence floor, so
    # the difference is exactly what that floor discarded.
    # `keep` is a subset of `expected` by construction: clearing
    # the floor on a bone implies a non-zero weight on it.
    expected = {index for index, weighted in enumerate(weights)
                if any(weighted.get(f"{side}{suffix}", 0.0) > 0.0
                       for suffixes in REGIONS.values()
                       for suffix in suffixes)}
    kept = set(keep)
    dropped_faces = sorted(
        tuple(sorted(int(v) for v in polygon.vertices))
        for polygon in mesh_obj.data.polygons
        if set(polygon.vertices) <= expected
        and not set(polygon.vertices) <= kept)
    census = {
        "mesh_vertex_total": len(mesh_obj.data.vertices),
        "expected_vertex_ids": sorted(expected),
        "unlabelled_vertices": sorted(expected - kept),
        "faces_dropped_count": len(dropped_faces),
        # Face KEYS, in ORIGINAL vertex ids. The count alone
        # cannot establish face coverage, which is why the gate
        # refuses every real candidate without this.
        "faces_dropped_keys": [list(key) for key in dropped_faces],
    }
    return region_of, keep, faces, census


def _evaluate_candidate(mesh_obj, armature, side, candidate, frame,
                        finger_table, keep):
    frames = []
    for fraction in candidate["fractions"]:
        _apply_pose(armature, side, candidate["pose"], fraction, frame,
                    finger_table)
        bpy.context.view_layer.update()
        positions = _evaluated_positions(mesh_obj, keep, frame)
        controls = _distal_controls(armature, side, frame)
        frames.append({"frac": fraction, "co_palm_mm": positions,
                       **controls})
    pose_bytes = json.dumps(candidate["pose"], sort_keys=True,
                            separators=(",", ":")).encode("utf-8")
    return {
        "id": candidate["id"],
        "pose": candidate["pose"],
        "pose_sha256": hashlib.sha256(pose_bytes).hexdigest(),
        "fractions": list(candidate["fractions"]),
        "frames": frames,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="posed-hand-probe")
    ap.add_argument("--blend", required=True)
    ap.add_argument("--config", required=True,
                    help="JSON: per-side hinge axes and angles")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=33)
    rest = argv
    if rest is None:
        rest = (sys.argv[sys.argv.index("--") + 1:]
                if "--" in sys.argv else [])
    args = ap.parse_args(rest)

    config_path = pathlib.Path(args.config)
    config_bytes = config_path.read_bytes()
    raw_spec = json.loads(config_bytes)
    is_batch = raw_spec.get("schema") == probeconfig.BATCH_SCHEMA
    spec = probeconfig.normalise(
        raw_spec, legacy_samples=None if is_batch else args.samples)
    bpy.ops.wm.open_mainfile(filepath=args.blend, load_ui=False)
    mesh_obj = tp.resolve("MESH")
    armature = tp.resolve("ARMATURE")
    bones = {b.name: b for b in armature.data.bones}
    frames = _canonical_frame(bones)
    weights = tp.vertex_weights(mesh_obj)

    doc = {"schema": SCHEMA if is_batch else LEGACY_SCHEMA,
           "read_only": True,
           "producer": "blender_scripts/qa/posed_hand_probe.py",
           "what": ("the EVALUATED skinned hand at every trajectory "
                    "sample, in the canonical palm frame -- the surface "
                    "truth a dominant-bone rigid assignment cannot give"),
           "deformation_from": ("object.evaluated_get(depsgraph).to_mesh(), "
                                "so the armature modifier has run"),
           "subject": {"candidate": args.blend,
                       "candidate_sha256": hashlib.sha256(
                           pathlib.Path(args.blend).read_bytes()).hexdigest()},
           "config": {"path": str(config_path),
                      "config_sha256": hashlib.sha256(
                          config_bytes).hexdigest(),
                      "config_mode": spec["mode"]},
           "probe": {"path": HERE.as_posix(),
                     "probe_sha256": hashlib.sha256(
                         HERE.read_bytes()).hexdigest()},
           "bilateral_independence": spec["bilateral_independence"],
           "sides": {}}

    deform_names = _deform_bone_names(armature)
    modifier_facts = _armature_modifier_facts(mesh_obj)
    doc["deformation_facts"] = modifier_facts

    for side in ("Left", "Right"):
        frame = frames[side]
        region_of, keep, faces_out, census = _surface_index(
            mesh_obj, weights, side)
        candidates = [_evaluate_candidate(
            mesh_obj, armature, side, candidate, frame,
            spec["finger_table"], keep)
            for candidate in spec["sides"][side]]
        side_doc = {
            "vertex_ids": keep,
            **census,
            "vertex_region": [region_of[i] for i in keep],
            "faces": faces_out,
            "face_count": len(faces_out),
            "faces_index_into": "the per-side vertex_ids order",
            "deform_weights": _deform_weights(weights, deform_names, keep),
            "deform_weights_index_into": "the per-side vertex_ids order",
            "deform_bone_rest": _deform_bone_rests(
                armature, deform_names, side, frame),
        }
        if is_batch:
            side_doc["candidates"] = candidates
        else:
            # Preserve the v1 shape for the historical uniform command.
            side_doc["frames"] = candidates[0]["frames"]
        doc["sides"][side] = side_doc

    if not is_batch:
        doc["samples"] = args.samples

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(doc, sort_keys=True) + "\n").encode("utf-8"))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
