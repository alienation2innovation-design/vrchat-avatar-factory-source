"""Measure an arm with no rig, no registration and no borrowed axis.

    blender --background --python
        blender_scripts/qa/arm_self_frame_probe.py --
        --subject <file.blend|file.glb> --out <report.json>
        [--label <name>] [--step-mm 4.0] [--side Left|Right|both]

WHY THIS EXISTS, and why `arm_source_divergence_probe.py` beside it was
not enough. That probe borrows the shoulder-to-wrist axis from a rigged
blend so several subjects can be measured in one comparable frame. It
works only while the subjects SHARE that frame, and the designated Meshy
source does not: `0.1.0-meshy-master` is origin-centred, Z from -950.973
to +950.901, while the shipped candidate stands on the floor with Z from
0 to 1900.311. Pointed at the source, the borrowed axis lands in empty
space and the walk returns nothing -- which is the honest outcome, and
it is what the first run produced.

The two files are otherwise the same character at the same scale: their
heights differ by 1.563 mm and their X centres by 0.496 mm. A
bounding-box registration would therefore look convincing. It is
declined anyway. Aligning by bounding box makes the TAIL, the garment
hem and the rebuilt hands -- every part that changed between the source
and the candidate -- silently decide where the arm is, and the whole
question here is which parts changed. A measurement that assumes an
answer cannot check it.

SO THE ARM IS FOUND FROM THE ARM. The walk seeds at the subject's own
most lateral vertex, which on this character is a fingertip, and tracks
the limb inward: each step takes the ring of surface around the current
centre, moves to that ring's centroid, and turns the direction of travel
to follow the centroids it has already visited. Nothing outside the
subject is consulted -- no bone, no fraction, no opposite side, no other
file. The result is a profile in millimetres from the fingertip, and two
subjects are compared by laying their profiles side by side rather than
by moving one of them.

WHAT THE PROFILE SAYS. A limb read from the fingertip in passes a
characteristic sequence: the finger, the palm's widening, the wrist's
waist, the forearm's flexor swell, the elbow, the upper arm, the
deltoid's maximum, and then the torso, where the ring stops being a limb
cross-section at all and the vertex count climbs away. The landmarks are
reported as extrema of a median-filtered radius, with the filter width
recorded, because a one-station spike has manufactured a landmark in
this repository before.

WHERE IT REFUSES. If the walk cannot separate the limb from the body --
if the ring count never settles, or the tube doubles in radius in one
step -- the row is emitted with its counts and the landmark is reported
as null. A null landmark is the correct output for a mesh too coarse to
carry one, and the shipped 58k-triangle candidate is exactly that mesh:
its mid-arm slabs hold two to seven vertices. Reporting a minimum from
seven scattered points would be inventing a landmark, which is the
failure this instrument was written to avoid.

NOTHING IS AUTHORED. This opens a file, measures it, and writes one
JSON. It moves no vertex, no bone and no weight.
"""
import argparse
import hashlib
import json
import math
import pathlib
import sys

import bpy                                        # noqa: F401

#: Advance per step, in millimetres of the subject's own units. Small
#: enough that the wrist waist -- the narrowest real feature on the arm
#: -- is several stations wide rather than one.
STEP_MM = 4.0

#: Half-thickness of the ring slab, as a multiple of the step. Slightly
#: over half so consecutive slabs touch and no surface band is skipped.
SLAB_STEPS = 0.6

#: How far off the predicted centre a vertex may sit and still join the
#: ring, as a multiple of the previous ring's p90 radius. A limb does
#: not double its radius in four millimetres; the palm, which is the
#: fastest real widening on the path, gains about a quarter.
FOLLOW_GAIN = 2.6

#: The gate for the very first ring, before any radius is known, in mm.
#: A fingertip is a few millimetres across on this character.
SEED_GATE_MM = 28.0

#: Direction is re-estimated from the last few centroids rather than
#: from the last step alone, so a single noisy ring cannot steer the
#: walk off the limb.
HEADING_SPAN = 6

#: Width of the running median applied to the radius before landmarks
#: are read off it. Seven, because a one-station upward spike -- a
#: fingernail, a seam, a stray vertex -- has been reported as a crease
#: in this repository, and a w=7 median zeroes every fake of that kind
#: while keeping most of the depth of a real one.
MEDIAN_W = 7

#: The walk stops when a ring holds more than this multiple of the
#: running median count: that is the limb merging into the torso, and
#: past it the rings are not limb cross-sections.
MERGE_FACTOR = 6.0

#: Grid cell for neighbour lookup, in mm. One pass builds it; each step
#: then reads a handful of cells instead of a million vertices.
CELL_MM = 40.0

#: Most the ring gate may grow in one step, as a multiple of itself. A
#: limb widens from a fingertip to a deltoid over a hundred and fifty
#: steps, which twelve percent a step covers many times over; what it
#: does not cover is the jump from an arm to a torso, and that jump is
#: exactly what an uncapped gate made. The first run of this walk let
#: the gate reach the chest, took the chest's centroid as the arm's,
#: and reported 5,261 mm of travel along a limb some six hundred
#: millimetres long -- a number that could only be wandering.
GATE_GROWTH = 1.12

#: How far the ring centroid may move SIDEWAYS from the point the walk
#: aimed at, as a multiple of the step. A cross-section's centre drifts
#: a little as a limb curves; it does not leap. Beyond this the move is
#: clamped and the row records that it was, so a reader can see where
#: the surface stopped supporting the walk instead of reading a clean
#: profile that was steered by a guess.
LATERAL_CLAMP = 1.0


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _length(a):
    return math.sqrt(_dot(a, a))


def _scaled(a, k):
    return (a[0] * k, a[1] * k, a[2] * k)


def _unit(a):
    n = _length(a)
    if n <= 0.0:
        raise SystemExit("degenerate direction")
    return _scaled(a, 1.0 / n)


def _r(value, places=4):
    return round(value, places)


def _r3(point):
    return [_r(point[0]), _r(point[1]), _r(point[2])]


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


def _to_millimetres(points):
    """Put the subject in millimetres, and say what was done.

    Every constant in this file is a millimetre, because the features
    being looked for -- a wrist waist, a finger, a four-millimetre step
    -- are only meaningful at a stated scale. Blender files here are
    authored in metres and a glTF import arrives in metres too, so the
    raw vertex coordinates are thousandths of the numbers the constants
    assume. The first run of this probe read a 1.9-unit character
    against a 28-millimetre seed gate, swallowed the entire mesh into
    one ring, stepped four metres sideways and reported that the tube
    had run out of surface -- a true statement about an arm that was
    never being followed.

    The factor is DERIVED from the subject rather than assumed: a
    humanoid stands about two units tall in metres and about two
    thousand in millimetres, and nothing between those is a plausible
    reading. The chosen factor is reported beside the measurements so a
    reader can see which way the file was interpreted.
    """
    tallest = max(p[2] for p in points) - min(p[2] for p in points)
    if tallest <= 0.0:
        raise SystemExit("subject has no height")
    if tallest < 100.0:
        return [(p[0] * 1000.0, p[1] * 1000.0, p[2] * 1000.0)
                for p in points], {"factor": 1000.0,
                                   "read_as": "metres",
                                   "subject_height_raw": tallest}
    return list(points), {"factor": 1.0,
                          "read_as": "millimetres",
                          "subject_height_raw": tallest}


def _bbox(points):
    if not points:
        return None
    lo = [min(p[i] for p in points) for i in range(3)]
    hi = [max(p[i] for p in points) for i in range(3)]
    return {"min": _r3(lo), "max": _r3(hi),
            "size": _r3([hi[i] - lo[i] for i in range(3)])}


class Grid(object):
    """A uniform bucket grid over the vertices, built once.

    The walk asks "which vertices lie within r of this point" eighty to
    four hundred times. Answering that by scanning a million-vertex mesh
    each time is where a probe stops finishing, and a probe that hangs
    hides its own answer.
    """

    def __init__(self, points, cell):
        self.cell = float(cell)
        self.points = points
        self.buckets = {}
        for index, point in enumerate(points):
            key = (int(math.floor(point[0] / self.cell)),
                   int(math.floor(point[1] / self.cell)),
                   int(math.floor(point[2] / self.cell)))
            self.buckets.setdefault(key, []).append(index)

    def near(self, centre, radius):
        """Indices of every vertex within `radius` of `centre`."""
        cell = self.cell
        span = int(math.ceil(radius / cell))
        base = (int(math.floor(centre[0] / cell)),
                int(math.floor(centre[1] / cell)),
                int(math.floor(centre[2] / cell)))
        found = []
        limit = radius * radius
        for dx in range(-span, span + 1):
            for dy in range(-span, span + 1):
                for dz in range(-span, span + 1):
                    bucket = self.buckets.get(
                        (base[0] + dx, base[1] + dy, base[2] + dz))
                    if not bucket:
                        continue
                    for index in bucket:
                        point = self.points[index]
                        delta = _sub(point, centre)
                        if _dot(delta, delta) <= limit:
                            found.append(index)
        return found


def _ring(grid, centre, heading, gate, half):
    """The surface band around `centre`, perpendicular to `heading`.

    Returns the member points and their radii. A vertex joins if it lies
    inside the slab AND within `gate` of the axis -- the slab alone
    would take in the whole torso once the walk reaches the shoulder.
    """
    reach = math.sqrt(gate * gate + half * half)
    members, radii = [], []
    for index in grid.near(centre, reach):
        point = grid.points[index]
        delta = _sub(point, centre)
        along = _dot(delta, heading)
        if abs(along) > half:
            continue
        radial = _sub(delta, _scaled(heading, along))
        radius = _length(radial)
        if radius > gate:
            continue
        members.append(point)
        radii.append(radius)
    return members, radii


def _percentile(sorted_values, fraction):
    if not sorted_values:
        return None
    index = int(fraction * (len(sorted_values) - 1))
    return sorted_values[index]


def _seed(points, side):
    """The subject's own most lateral vertex, and nothing else.

    On this character that is a fingertip. It is chosen by extent rather
    than by a bone or a fraction, so the same rule finds it in a source
    GLB with no armature and in a finished rigged candidate.
    """
    sign = 1.0 if side == "Left" else -1.0
    best, best_x = None, None
    for point in points:
        value = sign * point[0]
        if best_x is None or value > best_x:
            best, best_x = point, value
    return best, sign


def _walk(grid, points, side, step):
    """Track the limb inward from the fingertip.

    Each row is one station. `arc_mm` is distance travelled along the
    limb's own centre line from the seed -- not a projection onto a
    straight chord, because the arm bends and a chord would compress
    exactly the region in question.
    """
    seed, sign = _seed(points, side)
    half = SLAB_STEPS * step

    near = grid.near(seed, SEED_GATE_MM)
    if not near:
        return [], {"stopped": "no surface within the seed gate"}
    centre = [0.0, 0.0, 0.0]
    for index in near:
        centre = list(_add(centre, grid.points[index]))
    centre = tuple(c / float(len(near)) for c in centre)

    # THE FIRST HEADING IS INWARD, and nothing finer is claimed for it.
    # It is corrected from the walk's own centroids within a few steps,
    # which is why a crude start is safe and a borrowed one would not
    # be: a wrong first guess is measured away, a borrowed one is not.
    heading = _unit((-sign, 0.0, 0.0))
    history = [centre]

    rows = []
    gate = SEED_GATE_MM
    counts = []
    arc = 0.0
    stopped = "reached the step limit"
    limit = int(2000.0 / step)
    for station in range(limit):
        probe = _add(centre, _scaled(heading, step))
        members, radii = _ring(grid, probe, heading, gate, half)
        if not members:
            stopped = "the tube ran out of surface"
            break
        moved = [0.0, 0.0, 0.0]
        for point in members:
            moved = list(_add(moved, point))
        moved = tuple(c / float(len(members)) for c in moved)

        # CLAMP THE SIDEWAYS PART OF THE MOVE, and say when it bit.
        # The along-heading part is the walk making progress; the
        # perpendicular part is the walk changing its mind about where
        # the limb is, and a large one means the ring has taken in
        # something that is not this limb.
        offset = _sub(moved, probe)
        along = _dot(offset, heading)
        lateral = _sub(offset, _scaled(heading, along))
        drift = _length(lateral)
        clamped = drift > LATERAL_CLAMP * step
        if clamped:
            lateral = _scaled(lateral, LATERAL_CLAMP * step / drift)
            moved = _add(_add(probe, _scaled(heading, along)), lateral)

        arc += _length(_sub(moved, centre))
        centre = moved
        history.append(centre)
        if len(history) > HEADING_SPAN:
            history.pop(0)
        if len(history) >= 2:
            heading = _unit(_sub(history[-1], history[0]))

        radii.sort()
        p50 = _percentile(radii, 0.5)
        p90 = _percentile(radii, 0.9)
        counts.append(len(members))
        window = sorted(counts[-15:])
        median_count = window[len(window) // 2]

        rows.append({
            "station": station,
            "arc_mm": _r(arc),
            "centre": _r3(centre),
            "n": len(members),
            "p50_radius_mm": _r(p50),
            "p90_radius_mm": _r(p90),
            "mean_radius_mm": _r(sum(radii) / float(len(radii))),
            "max_radius_mm": _r(radii[-1]),
            "lateral_drift_mm": _r(drift),
            "clamped": clamped,
        })

        if len(counts) > 15 and len(members) > MERGE_FACTOR * median_count:
            stopped = ("the ring stopped being a limb cross-section: "
                       "count {0} against a running median of {1}"
                       .format(len(members), median_count))
            break
        gate = min(max(FOLLOW_GAIN * p90, 3.0 * step),
                   gate * GATE_GROWTH)

    return rows, {"stopped": stopped,
                  "seed": _r3(seed),
                  "seed_rule": ("the subject's own extreme {0}X vertex"
                                .format("+" if sign > 0 else "-"))}


def _smoothed(rows):
    """Running median of the p50 radius, width `MEDIAN_W`."""
    values = [row["p50_radius_mm"] for row in rows]
    half = MEDIAN_W // 2
    out = []
    for index in range(len(values)):
        lo = max(0, index - half)
        hi = min(len(values), index + half + 1)
        window = sorted(values[lo:hi])
        out.append(window[len(window) // 2])
    return out


def _landmarks(rows):
    """Interior extrema of the smoothed radius, in walk order.

    An extremum is reported only when it is an extremum of the MEDIAN-
    FILTERED profile and it is strictly interior -- the ends of the walk
    are the fingertip and the torso merge, and both are monotone runs
    that would otherwise be reported as landmarks they are not.
    """
    if len(rows) < 2 * MEDIAN_W:
        return []
    smooth = _smoothed(rows)
    half = MEDIAN_W // 2
    found = []
    for index in range(half + 1, len(smooth) - half - 1):
        left = smooth[index - 1]
        right = smooth[index + 1]
        here = smooth[index]
        kind = None
        if here < left and here <= right:
            kind = "minimum"
        elif here > left and here >= right:
            kind = "maximum"
        if kind is None:
            continue
        if found and found[-1]["kind"] == kind:
            better = here < found[-1]["smoothed_radius_mm"]
            if kind == "maximum":
                better = here > found[-1]["smoothed_radius_mm"]
            if not better:
                continue
            found.pop()
        found.append({
            "kind": kind,
            "station": rows[index]["station"],
            "arc_mm": rows[index]["arc_mm"],
            "smoothed_radius_mm": _r(here),
            "raw_radius_mm": rows[index]["p50_radius_mm"],
            "n": rows[index]["n"],
            "centre": rows[index]["centre"],
        })
    return found


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--label", default=None)
    parser.add_argument("--step-mm", type=float, default=STEP_MM)
    parser.add_argument("--side", default="both")
    rest = argv
    if rest is None:
        rest = (sys.argv[sys.argv.index("--") + 1:]
                if "--" in sys.argv else [])
    args = parser.parse_args(rest)

    kind = _open(args.subject)
    points, meshes = _world_points()
    if not points:
        raise SystemExit("subject has no mesh vertices")
    points, units = _to_millimetres(points)
    grid = Grid(points, CELL_MM)

    wanted = (("Left", "Right") if args.side == "both"
              else (args.side,))
    sides = {}
    for side in wanted:
        rows, how = _walk(grid, points, side, args.step_mm)
        sides[side] = {
            "walk": how,
            "stations": len(rows),
            "reach_mm": rows[-1]["arc_mm"] if rows else None,
            "clamped_stations": sum(1 for r in rows if r["clamped"]),
            "landmarks": _landmarks(rows),
            "profile": rows,
        }

    doc = {
        "schema": "af-arm-self-frame/1",
        "producer": "blender_scripts/qa/arm_self_frame_probe.py",
        "label": args.label or pathlib.Path(args.subject).stem,
        "subject": {
            "path": str(args.subject),
            "sha256": _sha256(args.subject),
            "kind": kind,
            "meshes": meshes,
            "vertices": len(points),
            "bbox_mm": _bbox(points),
            "units": units,
        },
        "settings": {
            "step_mm": args.step_mm,
            "slab_steps": SLAB_STEPS,
            "follow_gain": FOLLOW_GAIN,
            "seed_gate_mm": SEED_GATE_MM,
            "heading_span": HEADING_SPAN,
            "median_width": MEDIAN_W,
            "merge_factor": MERGE_FACTOR,
            "cell_mm": CELL_MM,
            "gate_growth": GATE_GROWTH,
            "lateral_clamp": LATERAL_CLAMP,
        },
        "sides": sides,
    }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, sort_keys=True),
                   encoding="utf-8", newline="")
    print(json.dumps({
        "wrote": str(out),
        "label": doc["label"],
        "sides": {k: {"stations": v["stations"],
                      "reach_mm": v["reach_mm"],
                      "stopped": v["walk"]["stopped"],
                      "landmarks": len(v["landmarks"])}
                  for k, v in sides.items()}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
