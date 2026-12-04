"""Cross-sections of the MESHY SOURCE arm, taken on the candidate's own axis.

    blender --background --python \
        blender_scripts/qa/source_arm_section_probe.py -- \
        --registration docs/r14/evidence/z28-arm-divergence/registration-current.json \
        --out docs/r14/evidence/z28-arm-divergence/source-arm-sections.json

WHY THIS PROBE EXISTS, AND WHY THE EARLIER TWO COULD NOT DO IT.

`arm_source_divergence_probe` walks a subject along an axis BORROWED
from the rig. Run against the source it returned `visible_elbow: null`
on both sides, and it was right to: the source stands in a different
frame from the rig, so the borrowed axis landed in empty space. The
answer was not a better search, it was a registration.

`arm_self_frame_probe` needs no axis -- it walks outward from the
subject's own extreme vertex. Run against the 1.93M-triangle source it
produced a 2752 mm reach on a ~600 mm limb and 429 clamped stations,
because nothing told it to STOP at the shoulder. Its first 155 stations
are a genuine arm walk and the rest is the torso.

This probe closes the gap between them. The registration supplies the
translation that carries the candidate's frame onto the source, so the
axis is no longer borrowed -- it is transported, with a measured
residual behind it. The source then supplies the density: at roughly a
million vertices a 4 mm slab across the forearm holds hundreds of
points, where the 58k candidate holds six.

WHAT IS REPORTED, AND WHAT IS NOT.

Per station: the count, the radial distance quantiles from the axis,
and how far the section's centroid sits off the axis. No landmark is
named by this probe and no fraction is applied to anything. A minimum
in a radius profile is evidence about where a waist is; calling that
waist an elbow is a separate step, taken in the open, against a
declared rule, and not smuggled in as a default here.

THE MEDIAN RADIUS, NOT THE MEAN OR THE MAXIMUM. A limb section is not
a circle: the elbow is flatter across than through, so the maximum
tracks the wide axis and the mean is dragged by whichever side holds
more vertices. The median is the radius half the section's surface
lies inside, which is the quantity that falls at a waist regardless of
how the section is oriented.

THE RADIAL CAP IS A GUARD, NOT A FILTER. Extended proximally the arm
axis runs into the chest, and a slab there would collect torso surface
and report it as a very wide arm. The cap excludes points further from
the axis than any arm could be; every station also reports its own
count, so a station that lost its cap-excluded neighbours is visible as
a count that does not belong to its neighbours rather than as a clean
number.
"""

import argparse
import hashlib
import json
import math
import statistics
import sys
from array import array

import bpy

SCHEMA = "af-source-arm-sections/2"

#: Axial spacing of the stations, in millimetres.
STEP_MM = 2.0

#: Half-thickness of the slab each station collects, in millimetres.
#: Four millimetres of slab at a two millimetre step means neighbouring
#: stations share surface, which smooths the profile without a filter
#: -- a filter would have to be justified and this does not.
SLAB_MM = 4.0

#: No point further than this from the axis belongs to an arm. See the
#: module docstring: this is a guard against the torso, not a shape
#: assumption about the limb.
RADIUS_CAP_MM = 120.0

#: Width, in stations, of the running median used only for reporting a
#: smoothed column beside the raw one. Seven at a two millimetre step
#: is fourteen millimetres, which is shorter than any anatomical
#: feature being looked for and long enough to flatten a single-station
#: spike. The raw column is always present; nothing is measured from
#: the smoothed one that cannot be checked against it.
MEDIAN_WIDTH = 7


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _scale_to_mm(coords):
    """The factor that turns this file's units into millimetres.

    Derived from the subject's own height rather than declared. A
    humanoid is about 1.9 in metres and about 1900 in millimetres, and
    nothing plausible sits between those.
    """
    lows = [min(coords[i::3]) for i in range(3)]
    highs = [max(coords[i::3]) for i in range(3)]
    height = max(h - l for h, l in zip(highs, lows))
    return 1000.0 if height < 100.0 else 1.0


def _mesh_points(scale):
    out = array("d")
    for obj in bpy.data.objects:
        if obj.type != "MESH" or not obj.data.vertices:
            continue
        count = len(obj.data.vertices)
        flat = array("f", [0.0]) * (count * 3)
        obj.data.vertices.foreach_get("co", flat)
        matrix = obj.matrix_world
        for i in range(count):
            x, y, z = flat[3 * i], flat[3 * i + 1], flat[3 * i + 2]
            out.append((matrix[0][0] * x + matrix[0][1] * y
                        + matrix[0][2] * z + matrix[0][3]) * scale)
            out.append((matrix[1][0] * x + matrix[1][1] * y
                        + matrix[1][2] * z + matrix[1][3]) * scale)
            out.append((matrix[2][0] * x + matrix[2][1] * y
                        + matrix[2][2] * z + matrix[2][3]) * scale)
    return out


def _arm_axes(scale):
    """Per side, the shoulder->wrist axis read live from the armature.

    Read here rather than copied out of the registration report,
    because a vector transcribed between two files is a vector that can
    be transcribed wrongly. The registration supplies only the
    translation; the direction comes from the bones themselves, and the
    candidate digest is checked against the registration so the two
    cannot be talking about different files.
    """
    out = {}
    for obj in bpy.data.objects:
        if obj.type != "ARMATURE":
            continue
        bones = obj.data.bones
        matrix = obj.matrix_world
        for side in ("Left", "Right"):
            need = [side + "UpperArm", side + "LowerArm", side + "Hand"]
            if any(name not in bones for name in need):
                continue
            head = [matrix @ bones[name].head_local for name in need]
            shoulder, elbow, wrist = [
                (v.x * scale, v.y * scale, v.z * scale) for v in head]
            axis = [w - s for w, s in zip(wrist, shoulder)]
            length = math.sqrt(sum(v * v for v in axis))
            if length <= 0.0:
                continue
            unit = [v / length for v in axis]
            out[side] = {
                "armature": obj.name,
                "origin_mm": list(shoulder),
                "unit": unit,
                "chord_mm": length,
                "elbow_along_mm": sum((e - s) * u for e, s, u
                                      in zip(elbow, shoulder, unit)),
            }
    return out


def _sections(source, origin, unit, step, slab, cap, low, high):
    """Radial statistics of the source surface, station by station."""
    stations = {}
    last_index = int((high - low) / step)
    count = len(source) // 3
    for k in range(count):
        i = 3 * k
        dx = source[i] - origin[0]
        dy = source[i + 1] - origin[1]
        dz = source[i + 2] - origin[2]
        along = dx * unit[0] + dy * unit[1] + dz * unit[2]
        if along < low - slab or along > high + slab:
            continue
        px = dx - along * unit[0]
        py = dy - along * unit[1]
        pz = dz - along * unit[2]
        radius = math.sqrt(px * px + py * py + pz * pz)
        if radius > cap:
            continue
        first = int(math.ceil((along - slab - low) / step))
        last = int(math.floor((along + slab - low) / step))
        for index in range(max(0, first), min(last_index, last) + 1):
            stations.setdefault(index, []).append((radius, px, py, pz))

    rows = []
    for index in sorted(stations):
        entries = stations[index]
        radii = sorted(value for value, _, _, _ in entries)
        n = len(radii)

        def pick(fraction, ordered=radii, size=n):
            return ordered[min(size - 1,
                               max(0, int(round(fraction * (size - 1)))))]

        cx = statistics.fmean(e[1] for e in entries)
        cy = statistics.fmean(e[2] for e in entries)
        cz = statistics.fmean(e[3] for e in entries)
        rows.append({
            "along_mm": round(low + index * step, 3),
            "n": n,
            "p10_mm": round(pick(0.10), 4),
            "p50_mm": round(pick(0.50), 4),
            "p90_mm": round(pick(0.90), 4),
            "mean_mm": round(statistics.fmean(radii), 4),
            "centroid_off_axis_mm": round(
                math.sqrt(cx * cx + cy * cy + cz * cz), 4),
        })

    half = MEDIAN_WIDTH // 2
    values = [row["p50_mm"] for row in rows]
    for position, row in enumerate(rows):
        window = values[max(0, position - half):position + half + 1]
        row["p50_smoothed_mm"] = round(statistics.median(window), 4)
    return rows


def _interior_minima(rows, margin_mm, step_mm):
    """Interior minima, counting a PLATEAU as ONE minimum at its centre.

    TWO DEFECTS ARE CORRECTED HERE, and each of them returned a
    confident wrong answer instead of raising -- which is the pattern
    this whole campaign is written around.

    THE FIRST WAS THE COMPARATOR. It required the station to be
    strictly lower than every individual neighbour. A running median
    does not leave a single lowest station; it leaves a PLATEAU of
    equal values, and a strict `<` deletes every minimum that sits on
    one. That is how this probe reported an empty `interior_minima`
    for a profile that visibly has waists, and how the emptiness came
    to be read as an absence of waists rather than as a blind
    detector. A plateau is now walked as one run and reported at its
    centre, with `plateau_stations` beside it so the width is visible.

    THE SECOND WAS THE WINDOW. The margin was a COUNT OF STATIONS, so
    `--minimum-margin 10` meant 20 mm against this probe's 2 mm step
    and 40 mm against a 4 mm one, and the same flag silently asked a
    different anatomical question of each profile. A detector window
    is a physical length. It is declared in millimetres here and
    converted against this profile's own step, exactly as
    `factory.qa.armprofile` does.

    The margin still buys interiority and nothing else: `margin_mm` of
    profile is skipped at each end, because an endpoint is not an
    interior minimum and reporting one as if it were is how a wrist
    gets called an elbow.
    """
    if step_mm <= 0.0:
        raise SystemExit("a profile with no step has no window")
    width = int(round(margin_mm / step_mm))
    if width < 1:
        raise SystemExit(
            "a minimum window of %.3f mm is under one station at a "
            "%.3f mm step, so no station has a flank to be interior to"
            % (margin_mm, step_mm))
    values = [row["p50_smoothed_mm"] for row in rows]
    found = []
    index = width
    while index < len(values) - width:
        run = index
        while run + 1 < len(values) and values[run + 1] == values[index]:
            run += 1
        if run >= len(values) - width:
            break
        left = min(values[index - width:index])
        right = min(values[run + 1:run + 1 + width])
        if values[index] < left and values[index] < right:
            centre = (index + run) // 2
            found.append({"along_mm": rows[centre]["along_mm"],
                          "p50_smoothed_mm": values[index],
                          "plateau_stations": run - index + 1,
                          "n": rows[centre]["n"],
                          "prominence_mm": round(
                              min(left, right) - values[index], 4)})
        index = run + 1
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--registration", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--step-mm", type=float, default=STEP_MM)
    parser.add_argument("--slab-mm", type=float, default=SLAB_MM)
    parser.add_argument("--radius-cap-mm", type=float, default=RADIUS_CAP_MM)
    parser.add_argument("--minimum-margin-mm", type=float, default=20.0,
                        help="MILLIMETRES of clearance an interior minimum "
                             "must beat on both sides; converted against "
                             "this profile's own step")
    args = parser.parse_args(argv if argv is not None
                             else sys.argv[sys.argv.index("--") + 1:])

    with open(args.registration, encoding="utf-8") as handle:
        registration = json.load(handle)
    offset = registration["registration"]["offset_mm"]
    source_path = registration["source"]["path"]
    candidate_path = registration["candidate"]["path"]

    # The registration is only usable for the pair it was computed on.
    for role, path, declared in (
            ("source", source_path, registration["source"]["sha256"]),
            ("candidate", candidate_path,
             registration["candidate"]["sha256"])):
        actual = _sha256(path)
        if actual != declared:
            raise SystemExit(
                "the " + role + " on disk is not the one the registration "
                "was computed on: " + actual + " vs " + declared + ". The "
                "offset it carries does not describe these two files.")

    bpy.ops.wm.open_mainfile(filepath=candidate_path)
    cand_scale = _scale_to_mm(_mesh_points(1.0))
    axes = _arm_axes(cand_scale)
    if not axes:
        raise SystemExit("the candidate carries no Left/Right arm chain")

    bpy.ops.wm.open_mainfile(filepath=source_path)
    raw = _mesh_points(1.0)
    scale = _scale_to_mm(raw)
    source = array("d", (value * scale for value in raw)) if scale != 1.0 \
        else raw

    sides = {}
    for side, frame in sorted(axes.items()):
        # Candidate coordinates plus the fitted offset ARE source
        # coordinates; that is what the registration established.
        origin = [value + shift
                  for value, shift in zip(frame["origin_mm"], offset)]
        low = -60.0
        high = frame["chord_mm"] + 40.0
        rows = _sections(source, origin, frame["unit"], args.step_mm,
                         args.slab_mm, args.radius_cap_mm, low, high)
        sides[side] = {
            "axis": {
                "armature": frame["armature"],
                "origin_candidate_mm": [round(v, 4)
                                        for v in frame["origin_mm"]],
                "origin_source_mm": [round(v, 4) for v in origin],
                "unit": [round(v, 6) for v in frame["unit"]],
                "chord_mm": round(frame["chord_mm"], 4),
                "bone_elbow_along_mm": round(frame["elbow_along_mm"], 4),
                "bone_wrist_along_mm": round(frame["chord_mm"], 4),
            },
            "window_mm": [low, round(high, 4)],
            "stations": rows,
            "interior_minima": _interior_minima(
                rows, args.minimum_margin_mm, args.step_mm),
        }

    report = {
        "schema": SCHEMA,
        "producer": "blender_scripts/qa/source_arm_section_probe.py",
        "registration": {
            "path": args.registration,
            "offset_mm": offset,
            "fit_region": registration["registration"]["fit_region"],
            "source_median_pitch_mm":
                registration["source"]["median_pitch_mm"],
        },
        "source": {"path": source_path,
                   "sha256": registration["source"]["sha256"],
                   "vertices": len(source) // 3,
                   "units": {"factor": scale}},
        "candidate": {"path": candidate_path,
                      "sha256": registration["candidate"]["sha256"],
                      "units": {"factor": cand_scale}},
        "settings": {"step_mm": args.step_mm, "slab_mm": args.slab_mm,
                     "radius_cap_mm": args.radius_cap_mm,
                     "median_width": MEDIAN_WIDTH,
                     "minimum_margin_mm": args.minimum_margin_mm,
                     "minimum_margin_stations": int(round(
                         args.minimum_margin_mm / args.step_mm))},
        "sides": sides,
    }

    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=1, sort_keys=True)

    print(json.dumps({
        "wrote": args.out,
        "sides": {side: {
            "stations": len(data["stations"]),
            "bone_elbow_along_mm": data["axis"]["bone_elbow_along_mm"],
            "interior_minima": data["interior_minima"],
        } for side, data in sides.items()},
    }, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
