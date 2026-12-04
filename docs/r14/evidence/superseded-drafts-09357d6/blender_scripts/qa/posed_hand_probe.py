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

SCHEMA = "af-posed-hand/1"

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

    spec = json.loads(pathlib.Path(args.config).read_text(encoding="utf-8"))
    bpy.ops.wm.open_mainfile(filepath=args.blend, load_ui=False)
    mesh_obj = tp.resolve("MESH")
    armature = tp.resolve("ARMATURE")
    bones = {b.name: b for b in armature.data.bones}
    frames = _canonical_frame(bones)
    weights = tp.vertex_weights(mesh_obj)
    floor = tp.PAD_WEIGHT_FLOOR

    doc = {"schema": SCHEMA, "read_only": True,
           "producer": "blender_scripts/qa/posed_hand_probe.py",
           "what": ("the EVALUATED skinned hand at every trajectory "
                    "sample, in the canonical palm frame -- the surface "
                    "truth a dominant-bone rigid assignment cannot give"),
           "deformation_from": ("object.evaluated_get(depsgraph).to_mesh(), "
                                "so the armature modifier has run"),
           "subject": {"candidate": args.blend,
                       "candidate_sha256": hashlib.sha256(
                           pathlib.Path(args.blend).read_bytes()).hexdigest()},
           "samples": args.samples, "sides": {}}

    for side in ("Left", "Right"):
        if side not in spec:
            continue
        frame = frames[side]
        cfg = spec[side]
        region_of = {}
        for region, suffixes in REGIONS.items():
            names = {f"{side}{s}" for s in suffixes}
            for i, w in enumerate(weights):
                if i not in region_of and any(
                        w.get(n, 0.0) >= floor for n in names):
                    region_of[i] = region
        keep = sorted(region_of)
        index = {v: k for k, v in enumerate(keep)}
        faces = [[index[v] for v in poly.vertices]
                 for poly in mesh_obj.data.polygons
                 if all(v in index for v in poly.vertices)]

        frames_out = []
        for i in range(args.samples):
            frac = i / float(args.samples - 1)
            _apply_pose(armature, side, cfg, frac, frame,
                        spec["finger_table"])
            bpy.context.view_layer.update()
            pos = _evaluated_positions(mesh_obj, keep, frame)
            tail = armature.pose.bones[f"{side}ThumbDistal"].tail
            frames_out.append({
                "frac": round(frac, 6),
                "co_palm_mm": pos,
                "thumb_distal_tail_palm_mm": _to_palm(tail, frame)})

        doc["sides"][side] = {
            "vertex_ids": keep,
            "vertex_region": [region_of[i] for i in keep],
            "faces": faces,
            "face_count": len(faces),
            "frames": frames_out,
            "faces_index_into": "the per-side vertex_ids order",
        }

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(doc) + "\n").encode("utf-8"))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
