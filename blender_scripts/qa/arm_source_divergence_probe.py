"""Where does the arm stop being the Meshy arm?

    blender --background --python
        blender_scripts/qa/arm_source_divergence_probe.py --
        --rig <rigged.blend> --subject <file.blend|file.glb>
        --out <report.json> [--label <name>]

THE QUESTION. Gary wore `lord-z:Windows:LOCAL_BUILD_TEST:7f33522a3c39`
on Quest 3 through PCVR on 2026-09-13 and reported the hands correct and
the arms wrong: with the arms extended the elbow bends around the
BICEPS, the upper arm looks undersized, and the limb behaves like
rubber. The standing repository finding is that the visible elbow sits
near 0.43 of the arm while the armature elbow sits at 0.55. That finding
was measured on a DIFFERENT file, and a finding quoted is not a finding
verified.

WHAT THIS PROBE IS FOR, and what separates it from
`arm_proportion_probe.py` beside it. That probe measures ONE rigged
blend and partitions the arm by WEIGHT DOMINANCE, so it cannot be
pointed at the Meshy source at all -- the source has no armature and no
vertex groups. This one measures an UNRIGGED subject by following the
arm tube geometrically, so the same question can be asked of the source
GLB, of the working master, and of every candidate in between, and the
answers can be put in one column.

THE SAMPLING FRAME IS BORROWED; THE ANSWER IS NOT. The shoulder-to-wrist
axis comes from the rig, because an axis has to come from somewhere and
inventing one per subject would make the subjects incomparable. The
ELBOW is never read off the rig: it is the narrowest ring of the
SUBJECT'S OWN cross-sections, found by walking the tube. That is the
distinction Gary drew -- measurements verify the source, they do not
generate a replacement arm -- and it is why the frame is reported in
full beside every number, so a reader can see exactly what was assumed.

THE TUBE WALK, and why a plain radial cut is not enough. Slicing a slab
perpendicular to the arm axis and keeping everything within some radius
picks up the chest at the shoulder end and, on a relaxed pose, the hip
and the tail. So the walk starts at the WRIST, where the arm is
unambiguous, and steps proximally: each slab keeps only the vertices
near the PREVIOUS slab's centroid, with the gate derived from the ring
it just measured rather than typed in. The torso is excluded because it
is far from the arm's own centre line, not because a number was chosen
to exclude it. Where the deltoid genuinely merges into the torso the
count rises and the report says so, because that merge is anatomy and
hiding it would be a lie about the shoulder.

NOTHING IS AUTHORED. This opens files, measures them and writes one
JSON. It moves no vertex, no bone and no weight.
"""
import argparse
import hashlib
import json
import math
import pathlib
import sys

import bpy                                        # noqa: F401

HERE = pathlib.Path(__file__).resolve()
REPO = HERE.parents[2]
for extra in (str(REPO),
              str(REPO / "blender_scripts" / "authoring" / "motion")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

#: Stations along the shoulder->wrist axis. Dense, because the whole
#: question is WHERE a minimum falls and a coarse walk can only answer
#: it to its own step size.
STEPS = 80

#: Half-thickness of each slab as a fraction of the chain length. One
#: half-step, so the slabs tile the axis exactly once.
SLAB = 0.5 / STEPS

#: How far from the previous ring's centre a vertex may be and still
#: count as the same tube, as a multiple of that ring's p90 radius.
#: Derived per step from the ring just measured; the constant only says
#: "a limb does not double in radius over one eightieth of its length".
FOLLOW_GAIN = 2.25

#: The first gate, at the wrist, before any ring has been measured.
#: Expressed as a fraction of the chain length so it carries across
#: scales -- a source GLB in metres and a candidate in Blender units
#: both get a gate proportional to their own arm.
SEED_GATE = 0.18


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _length(a):
    return math.sqrt(_dot(a, a))


def _scaled(a, k):
    return (a[0] * k, a[1] * k, a[2] * k)


def _mm(value):
    return round(value * 1000.0, 4)


def _mm3(point):
    return [_mm(point[0]), _mm(point[1]), _mm(point[2])]


def _open(path):
    """Load a subject, whatever kind of file it is.

    A `.glb` is imported into an empty scene rather than opened, and the
    importer's own axis conversion is left alone and reported through
    `matrix_world` -- correcting it here would quietly move the subject
    and then measure the correction.
    """
    suffix = pathlib.Path(path).suffix.lower()
    if suffix == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
        return "blend"
    bpy.ops.wm.read_homefile(use_empty=True)
    if suffix in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(path))
        return "gltf"
    raise SystemExit("unsupported subject: {0}".format(path))


def _world_points():
    """Every mesh vertex in the file, in WORLD coordinates.

    `matrix_world` is applied rather than assumed to be the identity.
    On an imported GLB it never is, and a probe that read `v.co`
    directly would report a subject lying on its side and call the
    difference a divergence.
    """
    points, meshes = [], []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or not obj.data.vertices:
            continue
        matrix = obj.matrix_world
        meshes.append({"name": obj.name,
                       "vertices": len(obj.data.vertices)})
        for vert in obj.data.vertices:
            world = matrix @ vert.co
            points.append((world.x, world.y, world.z))
    return points, meshes


def _bbox(points):
    if not points:
        return None
    lo = [min(p[i] for p in points) for i in range(3)]
    hi = [max(p[i] for p in points) for i in range(3)]
    return {"min_mm": _mm3(lo), "max_mm": _mm3(hi),
            "size_mm": _mm3([hi[i] - lo[i] for i in range(3)])}


def _axis_frame(root, tip):
    direction = _sub(tip, root)
    span = _length(direction)
    if span <= 0.0:
        raise SystemExit("degenerate arm axis")
    return _scaled(direction, 1.0 / span), span


def _walk(points, root, tip):
    """Follow the arm tube from the wrist to the shoulder.

    Returns one row per station, ordered from the SHOULDER outward so a
    reader sees the limb the way the character does, even though the
    walk itself runs the other way.
    """
    axis, span = _axis_frame(root, tip)

    # ONE PASS, THEN BUCKETS. The Meshy source carries 1.93 million
    # triangles; rescanning every vertex once per station would be
    # eighty-one full passes over it. The slabs tile the axis exactly
    # once, so each vertex belongs to exactly one of them and the
    # bucket index is arithmetic rather than a search.
    buckets = [[] for _ in range(STEPS + 1)]
    for point in points:
        delta = _sub(point, root)
        along = _dot(delta, axis)
        index = int(round(along / span * STEPS))
        if index < 0 or index > STEPS:
            continue
        buckets[index].append(_sub(delta, _scaled(axis, along)))

    gate = SEED_GATE * span
    centre = None
    rows = []
    for i in range(STEPS, -1, -1):
        s = i / float(STEPS)
        at = s * span
        ring = []
        for radial in buckets[i]:
            if centre is None:
                if _length(radial) > gate:
                    continue
            elif _length(_sub(radial, centre)) > gate:
                continue
            ring.append(radial)
        if not ring:
            rows.append({"s": round(s, 5), "along_mm": _mm(at), "n": 0})
            continue
        count = float(len(ring))
        centre = (sum(r[0] for r in ring) / count,
                  sum(r[1] for r in ring) / count,
                  sum(r[2] for r in ring) / count)
        radii = sorted(_length(_sub(r, centre)) for r in ring)
        p50 = radii[len(radii) // 2]
        p90 = radii[min(len(radii) - 1, int(0.9 * len(radii)))]
        gate = max(FOLLOW_GAIN * p90, 0.02 * span)
        rows.append({
            "s": round(s, 5),
            "along_mm": _mm(at),
            "n": len(ring),
            "p50_radius_mm": _mm(p50),
            "p90_radius_mm": _mm(p90),
            "mean_radius_mm": _mm(sum(radii) / count),
            "offaxis_mm": _mm(_length(centre)),
        })
    rows.reverse()
    return rows


def _visible_elbow(rows, low=0.25, high=0.90):
    """The narrowest ring between the deltoid and the wrist.

    The window excludes the shoulder, where the deltoid merges into the
    torso and the tube stops being a tube, and the last tenth, where the
    wrist narrowing is a different joint's landmark.
    """
    window = [r for r in rows
              if r.get("n") and low <= r["s"] <= high]
    if not window:
        return None
    best = min(window, key=lambda r: r["p50_radius_mm"])
    return {"s": best["s"], "along_mm": best["along_mm"],
            "p50_radius_mm": best["p50_radius_mm"],
            "n": best["n"],
            "method": ("minimum p50 cross-section radius of the "
                       "SUBJECT's own rings, searched in s=[{0}, {1}]"
                       .format(low, high))}


def _rig_landmarks(path):
    """Bone heads for both arms, read from the rig and nothing else."""
    _open(path)
    armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if len(armatures) != 1:
        raise SystemExit("expected exactly one armature, found {0}"
                         .format([o.name for o in armatures]))
    arm = armatures[0]
    bones = arm.data.bones
    matrix = arm.matrix_world
    out = {"armature": arm.name, "sides": {}}
    for side in ("Left", "Right"):
        heads = {}
        for role, bone in (("shoulder", side + "UpperArm"),
                           ("elbow", side + "LowerArm"),
                           ("wrist", side + "Hand")):
            if bone not in bones:
                raise SystemExit("missing bone {0}".format(bone))
            world = matrix @ bones[bone].head_local
            heads[role] = (world.x, world.y, world.z)
        upper = _length(_sub(heads["elbow"], heads["shoulder"]))
        lower = _length(_sub(heads["wrist"], heads["elbow"]))
        out["sides"][side] = {
            "heads_mm": {k: _mm3(v) for k, v in heads.items()},
            "_heads": {k: list(v) for k, v in heads.items()},
            "upper_arm_mm": _mm(upper),
            "lower_arm_mm": _mm(lower),
            "shoulder_to_wrist_mm": _mm(_length(
                _sub(heads["wrist"], heads["shoulder"]))),
            "bone_elbow_fraction": round(upper / (upper + lower), 5),
            # WHERE THE ELBOW FALLS ON THE SAMPLING AXIS, which is not
            # the same number as the length of the bone above it. The
            # arm rests slightly bent, so the shoulder->elbow->wrist
            # chain (432.348 mm here) is longer than the straight
            # shoulder->wrist chord the rings are cut along (421.118).
            # Reporting the bone length as an axial distance placed the
            # skeletal elbow 6.7 mm too far down every profile in this
            # file's first run, and a gate built on that would have
            # measured the arm's bend and called it a divergence.
            "bone_elbow_along_axis_mm": _mm(_dot(
                _sub(heads["elbow"], heads["shoulder"]),
                _axis_frame(heads["shoulder"], heads["wrist"])[0])),
        }
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--rig", required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--label", default=None)
    rest = argv
    if rest is None:
        rest = (sys.argv[sys.argv.index("--") + 1:]
                if "--" in sys.argv else [])
    args = parser.parse_args(rest)

    rig = _rig_landmarks(args.rig)
    kind = _open(args.subject)
    points, meshes = _world_points()

    sides = {}
    for side in ("Left", "Right"):
        frame = rig["sides"][side]
        root = tuple(frame["_heads"]["shoulder"])
        tip = tuple(frame["_heads"]["wrist"])
        rows = _walk(points, root, tip)
        elbow = _visible_elbow(rows)
        entry = {
            "frame_from_rig": {
                "shoulder_mm": frame["heads_mm"]["shoulder"],
                "wrist_mm": frame["heads_mm"]["wrist"],
                "note": ("a SAMPLING axis only; the elbow below is the "
                         "subject's own minimum and reads nothing from "
                         "the rig"),
            },
            "bone_elbow_fraction": frame["bone_elbow_fraction"],
            "bone_elbow_mm_from_shoulder": frame[
                "bone_elbow_along_axis_mm"],
            "tube": rows,
            "visible_elbow": elbow,
        }
        if elbow:
            entry["divergence"] = {
                "visible_fraction": elbow["s"],
                "bone_fraction": round(
                    frame["bone_elbow_along_axis_mm"]
                    / frame["shoulder_to_wrist_mm"], 5),
                "visible_minus_bone": round(
                    elbow["s"] - frame["bone_elbow_along_axis_mm"]
                    / frame["shoulder_to_wrist_mm"], 5),
                "distal_offset_mm": round(
                    frame["bone_elbow_along_axis_mm"]
                    - elbow["along_mm"], 4),
                "reading": ("`distal_offset_mm` is how far the BONE "
                            "elbow sits BEYOND the visible one. A "
                            "positive value means the skeleton hinges "
                            "further down the arm than the surface "
                            "does, and every vertex between the two "
                            "swings about a pivot below itself."),
            }
        sides[side] = entry

    doc = {
        "schema": "af-arm-source-divergence/1",
        "producer": "blender_scripts/qa/arm_source_divergence_probe.py",
        "label": args.label or pathlib.Path(args.subject).stem,
        "rig": {
            "path": str(args.rig),
            "sha256": _sha256(args.rig),
            "armature": rig["armature"],
            "sides": {k: {x: y for x, y in v.items()
                          if not x.startswith("_")}
                      for k, v in rig["sides"].items()},
        },
        "subject": {
            "path": str(args.subject),
            "sha256": _sha256(args.subject),
            "kind": kind,
            "meshes": meshes,
            "vertices": len(points),
            "bbox": _bbox(points),
        },
        "walk": {"steps": STEPS, "slab_fraction": SLAB,
                 "follow_gain": FOLLOW_GAIN, "seed_gate": SEED_GATE},
        "sides": sides,
    }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, sort_keys=True),
                   encoding="utf-8", newline="")
    print(json.dumps({"wrote": str(out),
                      "label": doc["label"],
                      "sides": {k: v.get("divergence")
                                for k, v in sides.items()}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
