"""The Meshy arm measured on ITS OWN centreline, not on a borrowed chord.

    blender --background --python \
        blender_scripts/qa/source_arm_centreline_probe.py -- \
        --registration docs/r14/evidence/z28-arm-divergence/registration-current.json \
        --out docs/r14/evidence/z28-arm-divergence/source-arm-centreline.json

WHY THE FIRST SECTION PROBE COULD NOT ANSWER THIS.

`source_arm_section_probe` measured the radius of each section FROM
THE SHOULDER-TO-WRIST CHORD, transported onto the source by the
registration. Printed as an occupancy map, every one of those sections
turns out to be a single clean closed ring -- the arm, with nothing
else in it -- and the chord runs along the ring's lower inner WALL, not
through its middle. That is not a defect in the registration and it is
not contamination: a straight chord between two joint heads simply
does not follow a limb that bends.

The consequence is that its "median radius" was a mixture of the arm's
thickness and the chord's offset inside it, which is why the same
station could report a 4 mm minimum radius beside a 96 mm ninetieth
percentile with the section centroid 50 mm off axis. No minimum of
that quantity is a waist, and its empty `interior_minima` was never
evidence that the source arm has no elbow.

WHAT THIS PROBE DOES INSTEAD.

Pass one walks the transported chord only to find, at each station,
the centroid of the section there. Those centroids ARE the arm's own
centreline -- they come from the source surface and from nothing else.
Pass two re-slices perpendicular to the local tangent of that
centreline and measures each section about its own centre.

The quantity reported is the EQUIVALENT RADIUS: the radius of the
circle with the same area as the section, sqrt(area/pi). It is chosen
because it does not depend on where inside the section the centre sits
and it does not depend on the section's orientation, so a flat elbow
and a round forearm are compared on the same footing. The section area
comes from the median radius in each of 72 angular sectors about the
centroid, which is exact for a star-shaped section and is what a limb
section is.

Reported beside it: the perimeter of that polygon, the major and minor
extents of the point cloud, their ratio, how many sectors held no
points, and how many connected components the slab held. A section
that is not a clean single ring is visible as such rather than
averaged into one number.

NO LANDMARK IS NAMED HERE. Minima in the equivalent radius are
reported as minima, with their prominence and their width. Calling one
of them an elbow is a separate decision, taken in the open against a
declared rule.

AND THE MINIMUM DETECTOR IS PLATEAU-AWARE, deliberately. Its
predecessor required a station to be STRICTLY lower than every
neighbour; run against a median-smoothed profile, where every real
minimum is a plateau of two or more equal values, it found nothing on
either side and that nothing was read as an absence of waists. A
plateau is reported here as one minimum at its centre.

AND ITS WINDOW IS DECLARED IN MILLIMETRES, converted against this
profile's own step. A station count is not a window: the source is
walked at 2 mm and the coarser candidate at 4 mm, so one flag would
otherwise mean two different anatomical widths, and the wider one
loses a tapering limb's elbow waist entirely.
"""

import argparse
import hashlib
import json
import math
import statistics
import sys
from array import array

import bpy

SCHEMA = "af-source-arm-centreline/2"

STEP_MM = 2.0
SLAB_MM = 4.0
RADIUS_CAP_MM = 120.0

#: Angular sectors the section polygon is built from. Seventy-two is
#: five degrees each: at the source's 1.2 mm pitch even a 20 mm-radius
#: section puts a point in every sector.
SECTORS = 72

#: Cell size of the connectivity grid, about six times the source
#: pitch, so one surface never breaks in two.
CELL_MM = 7.0

#: Stations either side used to smooth the centreline before its
#: tangent is taken. A tangent from raw neighbouring centroids picks up
#: the centroid's own sampling noise and turns it into a wobbling
#: frame.
TANGENT_HALF = 6

#: Width, in stations, of the running median over the reported profile.
MEDIAN_WIDTH = 7


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _scale_to_mm(coords):
    lows = [min(coords[i::3]) for i in range(3)]
    highs = [max(coords[i::3]) for i in range(3)]
    height = max(h - l for h, l in zip(highs, lows))
    return 1000.0 if height < 100.0 else 1.0


def _vertex_materials():
    """Per vertex, the material index of a face that owns it.

    The source is one mesh carrying several material slots. A bump in
    the radius profile that coincides with a material change is a
    GARMENT; a bump inside one material is the character's own surface.
    Nothing here decides which -- it only makes the two separable.
    """
    out = []
    names = []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or not obj.data.vertices:
            continue
        if any(obj.name.startswith(prefix) for prefix in SKIP_PREFIXES):
            continue
        base = len(names)
        names.extend(slot.material.name if slot.material else "<none>"
                     for slot in obj.material_slots)
        owner = [-1] * len(obj.data.vertices)
        for poly in obj.data.polygons:
            index = base + poly.material_index
            for vertex in poly.vertices:
                owner[vertex] = index
        out.extend(owner)
    return out, names


#: objects the profile skips when `--skin-only` is given: the rebuilt arms'
#: garments are their own objects, and with them in the sections a cuff
#: moved 56 mm along the forearm (4.9) tilted the fitted centreline enough
#: to lose the Left elbow's 0.26 mm waist. The skin is the subject.
SKIP_PREFIXES = ()


def _mesh_points(scale):
    out = array("d")
    for obj in bpy.data.objects:
        if obj.type != "MESH" or not obj.data.vertices:
            continue
        if any(obj.name.startswith(prefix) for prefix in SKIP_PREFIXES):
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
                "elbow_head_mm": list(elbow),
                "wrist_head_mm": list(wrist),
            }
    return out


def _frame(unit):
    seed = (0.0, 0.0, 1.0) if abs(unit[2]) < 0.9 else (1.0, 0.0, 0.0)
    e1 = [seed[1] * unit[2] - seed[2] * unit[1],
          seed[2] * unit[0] - seed[0] * unit[2],
          seed[0] * unit[1] - seed[1] * unit[0]]
    norm = math.sqrt(sum(v * v for v in e1))
    e1 = [v / norm for v in e1]
    e2 = [unit[1] * e1[2] - unit[2] * e1[1],
          unit[2] * e1[0] - unit[0] * e1[2],
          unit[0] * e1[1] - unit[1] * e1[0]]
    return e1, e2


def _components(points, cell):
    """Flood-fill occupied cells of the section; largest blob first."""
    cells = {}
    for index, (u, v) in enumerate(points):
        cells.setdefault((int(math.floor(u / cell)),
                          int(math.floor(v / cell))), []).append(index)
    seen = set()
    out = []
    for start in cells:
        if start in seen:
            continue
        seen.add(start)
        stack = [start]
        members = []
        while stack:
            cx, cy = stack.pop()
            members.extend(cells[(cx, cy)])
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    nxt = (cx + ox, cy + oy)
                    if nxt in cells and nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
        out.append(members)
    out.sort(key=len, reverse=True)
    return out


def _section_shape(points, members, sectors=SECTORS):
    """Area, perimeter and extents of one section component."""
    cu = statistics.fmean(points[i][0] for i in members)
    cv = statistics.fmean(points[i][1] for i in members)
    buckets = [[] for _ in range(sectors)]
    for i in members:
        du = points[i][0] - cu
        dv = points[i][1] - cv
        angle = math.atan2(dv, du)
        index = int((angle + math.pi) / (2.0 * math.pi) * sectors) % sectors
        buckets[index].append(math.hypot(du, dv))
    radii = [statistics.median(values) if values else None
             for values in buckets]
    empty = sum(1 for value in radii if value is None)
    known = [value for value in radii if value is not None]
    if not known:
        return None
    filler = statistics.median(known)
    radii = [filler if value is None else value for value in radii]

    step = 2.0 * math.pi / sectors
    area = 0.0
    perimeter = 0.0
    for index in range(sectors):
        r0 = radii[index]
        r1 = radii[(index + 1) % sectors]
        area += 0.5 * r0 * r1 * math.sin(step)
        perimeter += math.sqrt(r0 * r0 + r1 * r1
                               - 2.0 * r0 * r1 * math.cos(step))

    suu = svv = suv = 0.0
    for i in members:
        du = points[i][0] - cu
        dv = points[i][1] - cv
        suu += du * du
        svv += dv * dv
        suv += du * dv
    count = len(members)
    suu /= count
    svv /= count
    suv /= count
    middle = 0.5 * (suu + svv)
    spread = math.sqrt(max(0.0, 0.25 * (suu - svv) ** 2 + suv * suv))
    major = 2.0 * math.sqrt(max(0.0, middle + spread))
    minor = 2.0 * math.sqrt(max(0.0, middle - spread))
    return {
        "n": count,
        "centre_uv_mm": [round(cu, 4), round(cv, 4)],
        "area_mm2": round(area, 3),
        "equivalent_radius_mm": round(math.sqrt(area / math.pi), 4),
        "perimeter_mm": round(perimeter, 3),
        "major_mm": round(major, 4),
        "minor_mm": round(minor, 4),
        "aspect": round(major / minor, 4) if minor > 0 else None,
        "major_axis_deg": round(math.degrees(
            0.5 * math.atan2(2.0 * suv, suu - svv)), 3),
        "empty_sectors": empty,
        "r_sector_min_mm": round(min(radii), 4),
        "r_sector_max_mm": round(max(radii), 4),
    }


def _bucket_on_axis(source, origin, unit, low, high, step, slab, cap):
    """One linear sweep: slab membership against a straight axis."""
    stations = {}
    last = int((high - low) / step)
    for k in range(len(source) // 3):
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
        if px * px + py * py + pz * pz > cap * cap:
            continue
        first = int(math.ceil((along - slab - low) / step))
        final = int(math.floor((along + slab - low) / step))
        for index in range(max(0, first), min(last, final) + 1):
            stations.setdefault(index, []).append(k)
    return stations


def _smooth_centreline(raw, half):
    """A running mean over the centroids, so the tangent is not noise."""
    out = []
    for index in range(len(raw)):
        lo = max(0, index - half)
        hi = min(len(raw), index + half + 1)
        window = raw[lo:hi]
        out.append([statistics.fmean(point[axis] for point in window)
                    for axis in range(3)])
    return out


def _tangents(points):
    out = []
    for index in range(len(points)):
        lo = max(0, index - 1)
        hi = min(len(points) - 1, index + 1)
        vector = [points[hi][axis] - points[lo][axis] for axis in range(3)]
        norm = math.sqrt(sum(v * v for v in vector))
        out.append([v / norm for v in vector] if norm > 0 else [0.0, 0.0, 1.0])
    return out


def _running_median(values, width):
    half = width // 2
    return [round(statistics.median(
        values[max(0, i - half):i + half + 1]), 4)
        for i in range(len(values))]


def _minima(rows, key, margin_mm, step_mm):
    """Interior minima, counting a plateau as ONE minimum at its centre.

    The predecessor required a strict inequality against every
    neighbour. On a median-smoothed profile every real minimum is a
    plateau of equal values, so it reported none at all and the
    emptiness was mistaken for an absence of waists.

    AND THE WINDOW IS MILLIMETRES. It was a station count, which is
    the same flag asking a different anatomical question of every
    profile: this probe runs the source at a 2 mm step and the
    coarser candidate at 4 mm, so one `margin = 10` meant +/-20 mm on
    one and +/-40 mm on the other, and an arm that tapers loses its
    elbow waist to the wider window. The margin is converted against
    this profile's own step, and a window under one station raises
    rather than silently reporting nothing.
    """
    if step_mm <= 0.0:
        raise SystemExit("a profile with no step has no window")
    margin = int(round(margin_mm / step_mm))
    if margin < 1:
        raise SystemExit(
            "a minimum window of %.3f mm is under one station at a "
            "%.3f mm step, so no station has a flank to be interior to"
            % (margin_mm, step_mm))
    values = [row[key] for row in rows]
    out = []
    index = margin
    while index < len(values) - margin:
        run = index
        while run + 1 < len(values) and values[run + 1] == values[index]:
            run += 1
        if run >= len(values) - margin:
            break
        left = min(values[max(0, index - margin):index])
        right = min(values[run + 1:run + 1 + margin])
        if values[index] < left and values[index] < right:
            centre = (index + run) // 2
            out.append({
                "along_mm": rows[centre]["along_mm"],
                key: values[index],
                "plateau_stations": run - index + 1,
                "prominence_mm": round(min(left, right) - values[index], 4),
                "n": rows[centre]["n"],
            })
        index = run + 1
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--registration", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--step-mm", type=float, default=STEP_MM)
    parser.add_argument("--slab-mm", type=float, default=SLAB_MM)
    parser.add_argument("--radius-cap-mm", type=float, default=RADIUS_CAP_MM)
    parser.add_argument("--cell-mm", type=float, default=CELL_MM)
    parser.add_argument("--minimum-margin-mm", type=float, default=20.0,
                        help="MILLIMETRES of clearance an interior minimum "
                             "must beat on both sides; converted against "
                             "this profile's own step, never a station "
                             "count")
    parser.add_argument(
        "--subject", choices=("source", "candidate"), default="source",
        help="which mesh to measure. The AXIS always comes from the "
             "candidate's armature, because the question is where that "
             "armature's elbow sits relative to a visible one. With "
             "`candidate` the registration offset is not applied, "
             "because the axis and the mesh are already in one frame.")
    parser.add_argument("--sectors", type=int, default=SECTORS)
    parser.add_argument("--skin-only", default="",
                        help="comma-separated object-name prefixes to leave out of the "
                             "sections (the arm garments: Beeruz_Arm); recorded in the report")
    args = parser.parse_args(argv if argv is not None
                             else sys.argv[sys.argv.index("--") + 1:])
    global SKIP_PREFIXES
    SKIP_PREFIXES = tuple(p for p in args.skin_only.split(",") if p)

    with open(args.registration, encoding="utf-8") as handle:
        registration = json.load(handle)
    offset = registration["registration"]["offset_mm"]
    source_path = registration["source"]["path"]
    candidate_path = registration["candidate"]["path"]
    for role, path, declared in (
            ("source", source_path, registration["source"]["sha256"]),
            ("candidate", candidate_path,
             registration["candidate"]["sha256"])):
        actual = _sha256(path)
        if actual != declared:
            raise SystemExit(
                "the " + role + " on disk is not the one the registration "
                "was computed on: " + actual + " vs " + declared)

    bpy.ops.wm.open_mainfile(filepath=candidate_path)
    cand_scale = _scale_to_mm(_mesh_points(1.0))
    axes = _arm_axes(cand_scale)
    if not axes:
        raise SystemExit("the candidate carries no Left/Right arm chain")

    if args.subject == "candidate":
        # already open, and already in the armature's own frame
        offset = [0.0, 0.0, 0.0]
        subject_path = candidate_path
    else:
        bpy.ops.wm.open_mainfile(filepath=source_path)
        subject_path = source_path
    raw = _mesh_points(1.0)
    scale = _scale_to_mm(raw)
    source = array("d", (v * scale for v in raw)) if scale != 1.0 else raw
    count = len(source) // 3
    materials, material_names = _vertex_materials()

    sides = {}
    for side, frame in sorted(axes.items()):
        origin = [v + s for v, s in zip(frame["origin_mm"], offset)]
        unit = frame["unit"]
        low = -60.0
        high = frame["chord_mm"] + 40.0
        step = args.step_mm

        # --- pass one: the section centroids, on the chord -----------
        buckets = _bucket_on_axis(source, origin, unit, low, high, step,
                                  args.slab_mm, args.radius_cap_mm)
        e1, e2 = _frame(unit)
        last = int((high - low) / step)
        seeds = []
        for index in range(last + 1):
            members = buckets.get(index)
            if not members:
                seeds.append(None)
                continue
            total = [0.0, 0.0, 0.0]
            for k in members:
                i = 3 * k
                total[0] += source[i]
                total[1] += source[i + 1]
                total[2] += source[i + 2]
            seeds.append([value / len(members) for value in total])
        # a station with no surface keeps the chord point, so the
        # centreline stays defined and the gap stays visible in `n`.
        for index, value in enumerate(seeds):
            if value is None:
                seeds[index] = [origin[axis] + (low + index * step)
                                * unit[axis] for axis in range(3)]
        centres = _smooth_centreline(seeds, TANGENT_HALF)
        tangents = _tangents(centres)
        # the section frame is a property of the station, not of the
        # point, and building it per point made the sweep quadratic.
        frames = [_frame(tangent) for tangent in tangents]

        # --- pass two: sections about the centreline's own frame -----
        along0 = []
        for k in range(count):
            i = 3 * k
            along0.append((source[i] - origin[0]) * unit[0]
                          + (source[i + 1] - origin[1]) * unit[1]
                          + (source[i + 2] - origin[2]) * unit[2])
        window = int(math.ceil(30.0 / step))
        planar = {}
        owners = {}
        for k in range(count):
            position = along0[k]
            if position < low - 40.0 or position > high + 40.0:
                continue
            guess = int(round((position - low) / step))
            for index in range(max(0, guess - window),
                               min(last, guess + window) + 1):
                centre = centres[index]
                tangent = tangents[index]
                i = 3 * k
                dx = source[i] - centre[0]
                dy = source[i + 1] - centre[1]
                dz = source[i + 2] - centre[2]
                depth = dx * tangent[0] + dy * tangent[1] + dz * tangent[2]
                if abs(depth) > args.slab_mm:
                    continue
                px = dx - depth * tangent[0]
                py = dy - depth * tangent[1]
                pz = dz - depth * tangent[2]
                if px * px + py * py + pz * pz > args.radius_cap_mm ** 2:
                    continue
                f1, f2 = frames[index]
                planar.setdefault(index, []).append(
                    (px * f1[0] + py * f1[1] + pz * f1[2],
                     px * f2[0] + py * f2[1] + pz * f2[2]))
                owners.setdefault(index, []).append(k)

        rows = []
        arc = 0.0
        for index in range(last + 1):
            if index:
                arc += math.dist(centres[index - 1], centres[index])
            points = planar.get(index, [])
            blobs = _components(points, args.cell_mm) if points else []
            shape = (_section_shape(points, blobs[0], args.sectors)
                     if blobs else None)
            row = {
                "along_mm": round(low + index * step, 3),
                "arc_mm": round(arc, 4),
                "centre_mm": [round(v, 4) for v in centres[index]],
                "tangent": [round(v, 6) for v in tangents[index]],
                "n": len(points),
                "components": len(blobs),
                "other_component_n": [len(b) for b in blobs[1:4]],
            }
            if shape:
                row.update(shape)
            tally = {}
            for k in owners.get(index, ()):
                slot = materials[k] if k < len(materials) else -1
                tally[slot] = tally.get(slot, 0) + 1
            row["materials"] = {str(slot): n for slot, n
                                in sorted(tally.items(),
                                          key=lambda kv: -kv[1])}
            rows.append(row)

        usable = [row for row in rows if "equivalent_radius_mm" in row]
        smoothed = _running_median(
            [row["equivalent_radius_mm"] for row in usable], MEDIAN_WIDTH)
        for row, value in zip(usable, smoothed):
            row["equivalent_radius_smoothed_mm"] = value

        sides[side] = {
            "axis": {
                "armature": frame["armature"],
                "origin_source_mm": [round(v, 4) for v in origin],
                "unit": [round(v, 6) for v in unit],
                "chord_mm": round(frame["chord_mm"], 4),
                "bone_elbow_along_mm": round(frame["elbow_along_mm"], 4),
            },
            "window_mm": [low, round(high, 4)],
            "stations": rows,
            "minima": _minima(usable, "equivalent_radius_smoothed_mm",
                              args.minimum_margin_mm, args.step_mm),
        }

    report = {
        "schema": SCHEMA,
        "producer": "blender_scripts/qa/source_arm_centreline_probe.py",
        "registration": {"path": args.registration, "offset_mm": offset,
                         "fit_region":
                             registration["registration"]["fit_region"]},
        "subject": {"role": args.subject, "path": subject_path},
        "source": {"path": source_path,
                   "sha256": registration["source"]["sha256"],
                   "vertices": count,
                   "median_pitch_mm":
                       registration["source"]["median_pitch_mm"]},
        "candidate": {"path": candidate_path,
                      "sha256": registration["candidate"]["sha256"]},
        "objects_skipped_by_prefix": list(SKIP_PREFIXES),
        "settings": {"step_mm": args.step_mm, "slab_mm": args.slab_mm,
                     "radius_cap_mm": args.radius_cap_mm,
                     "cell_mm": args.cell_mm, "sectors": args.sectors,
                     "tangent_half": TANGENT_HALF,
                     "median_width": MEDIAN_WIDTH,
                     "subject": args.subject,
                     "minimum_margin_mm": args.minimum_margin_mm,
                     "minimum_margin_stations": int(round(
                         args.minimum_margin_mm / args.step_mm))},
        "material_names": material_names,
        "sides": sides,
    }
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=1, sort_keys=True)

    print(json.dumps({"wrote": args.out, "sides": {
        side: {"stations": len(data["stations"]),
               "bone_elbow_along_mm": data["axis"]["bone_elbow_along_mm"],
               "minima": data["minima"]}
        for side, data in sides.items()}}, indent=1))


if __name__ == "__main__":
    main()
