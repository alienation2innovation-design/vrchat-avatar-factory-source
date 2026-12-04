"""Does the arm LOOK like its bones say it does?

    blender --background --python blender_scripts/qa/arm_proportion_probe.py \
        -- --blend <in.blend> --out <arm.json>

Gary rejected the arm proportions on the SDK test avatar: forearms too
long, upper arms too short, elbow too high. The skeleton disagrees. On
the exact file he wore -- `5.0.0-pc-chainrepair/c15_solved.blend`,
sha `7fb2dbdbed07` -- the recorded bones are `upper_arm_mm` 314.663 and
`lower_arm_mm` 257.452, an `elbow_fraction` of **0.55**, which is the
contract target and a PASS. The upper arm is the LONGER bone.

Both cannot be right, so this measures the thing nothing in the repo has
measured: **where the arm's SURFACE actually begins and ends**, split at
the elbow, next to the bone lengths.

WHY THAT IS THE LIKELY GAP. `c13_arm_length` stretched the chain from
431.084 mm to 572.115 mm. `c16_silhouette` then restored only part of
the volume and said so in its own provenance -- `DEFAULT_DELTOID_GAIN =
(ARM_LENGTH_SCALE - 1) * 0.35`, "a deliberate under-correction", with a
forearm taper at 0.20. A 33 % longer arm carrying roughly 11 % more
deltoid is thin and stretched, and a deltoid that starts low puts the
VISIBLE shoulder below the joint -- which reads as a short upper arm and
a high elbow while the bone ratio sits happily at 0.55.

IT REUSES THE EXISTING INSTRUMENT. `limb_shell_probe.station_profile`
and `axis_frame` already sample cross-sections along a limb; they are
imported, not reimplemented, so the radii here are comparable with every
shell measurement already in the repo.

WHAT IT DOES NOT DO. It authors nothing, moves nothing and judges
nothing. It reports bone lengths, surface spans and radii, and leaves
the question of which is wrong to the reader. A probe that decided the
answer would be worth less than one that measured it.
"""
import argparse
import hashlib
import json
import pathlib
import sys

import bpy                                        # noqa: F401

HERE = pathlib.Path(__file__).resolve()
REPO = HERE.parents[2]
for extra in (str(REPO),
              str(REPO / "blender_scripts" / "authoring" / "motion")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import limb_shell_probe as shell                  # noqa: E402

#: Fractions along each SEGMENT at which to take a cross-section. Ends
#: are excluded: a station exactly at a joint samples the neighbouring
#: segment's shell as much as its own.
SEGMENT_STATIONS = (0.15, 0.3, 0.5, 0.7, 0.85)


def _mm(value):
    return round(value * 1000.0, 4)


def _segment_surface(points, root, tip):
    """Extent of a point set along the root->tip axis, in mm.

    `lo`/`hi` are how far the surface reaches BEFORE the root and BEYOND
    the tip. A deltoid that begins below the shoulder joint shows up
    here as a positive `lo`, and that is the number that decides whether
    the visible upper arm is shorter than its bone.
    """
    if not points:
        return None
    axis, _, _ = shell.axis_frame(root, tip)
    span = shell.length(shell.sub(tip, root))
    projections = [shell.dot(shell.sub(p, root), axis) for p in points]
    lo, hi = min(projections), max(projections)
    return {
        "bone_span_mm": _mm(span),
        "surface_min_along_axis_mm": _mm(lo),
        "surface_max_along_axis_mm": _mm(hi),
        "surface_span_mm": _mm(hi - lo),
        "starts_after_joint_mm": _mm(lo),
        "overruns_joint_mm": _mm(hi - span),
        "vertices": len(points),
    }


def _chain_profile(points, root, tip, steps=40):
    """Cross-section radius along the WHOLE shoulder->wrist axis.

    GEOMETRY ONLY: every arm vertex counts, with no reference to weight
    groups. That matters because Gary's complaint is about the NEUTRAL
    REST silhouette, and in rest pose weights do not change the shape at
    all -- so a weight-partitioned measurement cannot answer it.

    The visible elbow is where the limb is NARROWEST between the deltoid
    and the wrist. Comparing that station with the elbow BONE says
    whether the surface and the skeleton agree about where the joint is.
    """
    axis, _, _ = shell.axis_frame(root, tip)
    span = shell.length(shell.sub(tip, root))
    rows = []
    half = span / (2.0 * steps)
    for i in range(steps + 1):
        s = i / float(steps)
        at = s * span
        ring = []
        for pt in points:
            delta = shell.sub(pt, root)
            along = shell.dot(delta, axis)
            if abs(along - at) > half:
                continue
            radial = shell.sub(delta, shell.scale(axis, along))
            ring.append(shell.length(radial))
        if not ring:
            rows.append({"s": round(s, 4), "along_mm": _mm(at), "n": 0})
            continue
        ring.sort()
        rows.append({
            "s": round(s, 4),
            "along_mm": _mm(at),
            "n": len(ring),
            "mean_radius_mm": _mm(sum(ring) / len(ring)),
            "p50_radius_mm": _mm(ring[len(ring) // 2]),
        })
    return rows


def measure(mesh, armature):
    bones = armature.data.bones
    points = [tuple(v.co) for v in mesh.data.vertices]
    weights = shell._weights(mesh)

    def head(name):
        return tuple(bones[name].head_local)

    out = {"sides": {}}
    for side in ("Left", "Right"):
        shoulder = head(f"{side}UpperArm")
        elbow = head(f"{side}LowerArm")
        wrist = head(f"{side}Hand")

        upper_mm = shell.length(shell.sub(elbow, shoulder)) * 1000.0
        lower_mm = shell.length(shell.sub(wrist, elbow)) * 1000.0
        chain_mm = shell.length(shell.sub(wrist, shoulder)) * 1000.0

        segments = {}
        for label, group, root, tip in (
                ("upper_arm", f"{side}UpperArm", shoulder, elbow),
                ("forearm", f"{side}LowerArm", elbow, wrist)):
            idx = [i for i, w in enumerate(weights)
                   if shell.dominant_group(w) == group]
            pts = [points[i] for i in idx]
            entry = _segment_surface(pts, root, tip) or {"vertices": 0}
            if pts:
                entry["stations"] = shell.station_profile(
                    pts, root, tip, stations=SEGMENT_STATIONS)
            entry["weight_group"] = group
            segments[label] = entry

        torso = {}
        for name in ("Hips", "Spine", "Chest", "UpperChest", "Neck", "Head"):
            if name in bones:
                torso[name] = _mm(head(name)[2])

        arm_groups = {f"{side}UpperArm", f"{side}LowerArm"}
        arm_pts = [points[i] for i, w in enumerate(weights)
                   if shell.dominant_group(w) in arm_groups]
        chain = _chain_profile(arm_pts, shoulder, wrist)
        waisted = [r for r in chain
                   if r.get("n") and 0.2 <= r["s"] <= 0.9]
        narrowest = (min(waisted, key=lambda r: r["p50_radius_mm"])
                     if waisted else None)

        out["sides"][side] = {
            "geometry_only": {
                "chain_profile": chain,
                "narrowest_between_20_and_90_pct": narrowest,
                "bone_elbow_at_fraction": round(upper_mm / (upper_mm + lower_mm), 5),
                "reading": ("`narrowest` is the VISIBLE elbow: the "
                            "slimmest ring between deltoid and wrist, "
                            "measured from geometry with no weights "
                            "involved. If its `s` is well below "
                            "`bone_elbow_at_fraction`, the surface and "
                            "the skeleton disagree about where the "
                            "elbow is, and the rest silhouette is what "
                            "Gary is seeing."),
            },
            "bones": {
                "upper_arm_mm": round(upper_mm, 4),
                "lower_arm_mm": round(lower_mm, 4),
                "shoulder_to_wrist_mm": round(chain_mm, 4),
                "elbow_fraction": round(upper_mm / (upper_mm + lower_mm), 5),
                "hand_bone_mm": _mm(bones[f"{side}Hand"].length),
            },
            "heights_mm": {
                "shoulder_z": _mm(shoulder[2]),
                "elbow_z": _mm(elbow[2]),
                "wrist_z": _mm(wrist[2]),
                "torso": torso,
            },
            "surface": segments,
        }

    left = out["sides"]["Left"]["bones"]
    out["summary"] = {
        "elbow_fraction_bone": left["elbow_fraction"],
        "note": ("`elbow_fraction` here is the BONE ratio. Compare it "
                 "with surface.upper_arm.surface_span_mm over "
                 "(upper + forearm surface spans) to see whether the "
                 "visible proportion matches the skeletal one."),
    }
    for side in ("Left", "Right"):
        s = out["sides"][side]["surface"]
        u = s["upper_arm"].get("surface_span_mm")
        f = s["forearm"].get("surface_span_mm")
        if u and f:
            out["summary"][f"{side}_surface_elbow_fraction"] = round(
                u / (u + f), 5)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    rest = argv
    if rest is None:
        rest = (sys.argv[sys.argv.index("--") + 1:]
                if "--" in sys.argv else [])
    args = ap.parse_args(rest)

    bpy.ops.wm.open_mainfile(filepath=args.blend, load_ui=False)
    # Both resolvers return (object, how_it_was_chosen); the second
    # element is provenance, and unpacking it is not optional.
    mesh, mesh_choice = shell._resolve_mesh()
    armature, armature_choice = shell._resolve_armature()

    doc = {
        "schema": "af-arm-proportion/1",
        "what": ("bone segment lengths beside the arm's SURFACE extents, "
                 "split at the elbow, so a visible proportion can be "
                 "compared with the skeletal one"),
        "producer": "blender_scripts/qa/arm_proportion_probe.py",
        "reuses": ("limb_shell_probe.station_profile / axis_frame, "
                   "imported rather than reimplemented"),
        "subject": {
            "blend": args.blend,
            "sha256": hashlib.sha256(
                pathlib.Path(args.blend).read_bytes()).hexdigest(),
        },
        "segment_stations": list(SEGMENT_STATIONS),
        "resolved": {"mesh": mesh.name, "mesh_chosen_by": mesh_choice,
                     "armature": armature.name,
                     "armature_chosen_by": armature_choice},
    }
    doc.update(measure(mesh, armature))

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8", newline="\n")
    sys.stderr.write(f"arm proportions written to {out}\n")
    return 0


if __name__ == "__main__":
    main()
