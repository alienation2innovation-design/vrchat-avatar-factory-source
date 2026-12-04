"""Locate where a candidate stops agreeing with its Meshy source.

THE QUESTION. "Where does the correct Meshy arm stop being
authoritative" is a question about two surfaces, and the only honest way
to answer it is to put them in the same frame and measure the distance
between them everywhere. Landmark hunting answers a narrower question
and answers it badly on a retopologised mesh, because a landmark that
survived the retopology is exactly the landmark that would not have
shown the divergence.

WHY THE REGISTRATION IS NOT A BOUNDING BOX. A bounding box is decided by
the extremes, and on this pair the extremes are the fingertips, the tail
and the garment hem -- every part that CHANGED. Registering on them lets
the changed parts choose the frame and then reports that everything else
moved. The fit here uses one declared region instead, and the regions it
reports were not used to compute it, so a good residual on them is
evidence rather than arithmetic.

WHY TRANSLATION ONLY. The two files were checked first for rotation and
scale: their bounding boxes agree to 6.0 mm in Y and 1.6 mm in Z on
extents of 663 mm and 1901 mm, and the axes are the same axes. A rigid
fit with rotation free would spend those degrees of freedom absorbing
the arm difference -- which is the thing being measured. If a future
subject pair is genuinely rotated, this probe should REFUSE rather than
grow a rotation term, and it says so in its output.

WHAT IT REPORTS. For every vertex of the candidate, the distance to the
nearest point of the source, bucketed by the candidate's own vertex
groups. A region whose distance collapses to the sampling noise is a
region the source still authorises. A region that does not is where the
authority stopped.

    blender --background --python source_candidate_registration.py -- \\
        --source <meshy.blend> --candidate <rigged.blend> \\
        --out <report.json> [--fit-group Head] [--cell-mm 12.0]

The distance is point-to-POINT, not point-to-surface. On a 1.93 million
vertex source the two differ by well under the sampling pitch, and a
point-to-surface figure would need the source's faces, a bigger
structure and a slower query for an answer this cannot change. The
median source pitch is measured and reported beside every distance so
the reader can see the floor the numbers are standing on.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from array import array

import bpy  # type: ignore

#: Schema of the JSON this probe emits.
SCHEMA = "af-source-candidate-registration/2"

#: Grid cell edge in millimetres. The nearest-neighbour search walks
#: shells of cells outward, so this trades memory against how many
#: shells a query visits. The lesson it encodes is that the cell must
#: come from the TARGET point set and the search radius from the
#: DISTANCE being reported -- sizing a cell to the query set once turned
#: a four-minute probe into a twelve-minute one that looked like a hang.
CELL_MM = 12.0

#: How many shells outward a query may walk before it gives up. At the
#: default cell that is 120 mm, far past any distance this probe is
#: meant to distinguish, and a vertex that finds nothing inside it is
#: reported as unmatched rather than as a large number.
MAX_SHELLS = 10

#: ICP iterations. Translation-only ICP on a rigid pair converges in a
#: handful; the cap exists so a pathological subject stops rather than
#: runs.
ICP_STEPS = 12

#: The translation step below which ICP is finished, in millimetres.
ICP_SETTLED_MM = 0.01

#: How many candidate vertices the fit may use. The fit needs a stable
#: centroid, not every vertex, and a capped fit keeps the run time of
#: the REGISTRATION independent of how dense the candidate is.
FIT_SAMPLE = 4000

#: Width of the axial bins in the arm profile, in millimetres. Ten is
#: chosen against the arm's own length -- a 421 mm chain gives about
#: forty bins -- and not against the source pitch, because the bin is
#: there to localise a residual along the limb, not to resolve one.
BIN_MM = 10.0

#: Vertex-group name fragments, in the order they are tested, and the
#: region each one names. Order matters: `Hand` must be tested before
#: `LowerArm` would otherwise claim a finger, and the arm entries must
#: be tested before the bare `Shoulder`.
REGIONS = (
    ("thumb", "hand"), ("index", "hand"), ("middle", "hand"),
    ("ring", "hand"), ("little", "hand"), ("pinky", "hand"),
    ("hand", "hand"),
    ("lowerarm", "lower_arm"), ("forearm", "lower_arm"),
    ("upperarm", "upper_arm"),
    ("shoulder", "shoulder"), ("clavicle", "shoulder"),
    ("head", "head"), ("neck", "head"), ("jaw", "head"),
    ("eye", "head"), ("tongue", "head"), ("teeth", "head"),
    ("tail", "tail"),
    ("upperleg", "leg"), ("lowerleg", "leg"), ("foot", "leg"),
    ("toe", "leg"), ("leg", "leg"),
    ("chest", "torso"), ("spine", "torso"), ("hips", "torso"),
)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _open(path):
    bpy.ops.wm.open_mainfile(filepath=path)


def _scale_to_mm(coords):
    """The factor that turns this file's units into millimetres.

    Derived from the subject's own height rather than declared, because
    the two files in this comparison are authored in different units and
    a constant would silently be right for one of them. A humanoid is
    about 1.9 in metres and about 1900 in millimetres, and nothing
    plausible sits between those.
    """
    lows = [min(coords[i::3]) for i in range(3)]
    highs = [max(coords[i::3]) for i in range(3)]
    height = max(h - l for h, l in zip(highs, lows))
    return 1000.0 if height < 100.0 else 1.0


def _mesh_points(scale):
    """Every evaluated-free vertex of every mesh, in millimetres."""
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
            wx = (matrix[0][0] * x + matrix[0][1] * y
                  + matrix[0][2] * z + matrix[0][3])
            wy = (matrix[1][0] * x + matrix[1][1] * y
                  + matrix[1][2] * z + matrix[1][3])
            wz = (matrix[2][0] * x + matrix[2][1] * y
                  + matrix[2][2] * z + matrix[2][3])
            out.append(wx * scale)
            out.append(wy * scale)
            out.append(wz * scale)
    return out


def _candidate_points(scale):
    """Candidate vertices in millimetres, each with region label and side.

    The side is carried separately from the region because a residual
    that is large on one arm and small on the other is a different
    finding from one that is large on both, and a label that has already
    thrown the side away cannot tell them apart.
    """
    coords = array("d")
    labels = []
    sides = []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or not obj.data.vertices:
            continue
        names = [g.name for g in obj.vertex_groups]
        region_of_group = []
        for name in names:
            lowered = name.lower()
            found = "other"
            for fragment, region in REGIONS:
                if fragment in lowered:
                    found = region
                    break
            region_of_group.append(found)

        side_of_group = []
        for name in names:
            lowered = name.lower()
            if lowered.startswith("left") or lowered.endswith(".l")                     or lowered.endswith("_l"):
                side_of_group.append("Left")
            elif lowered.startswith("right") or lowered.endswith(".r")                     or lowered.endswith("_r"):
                side_of_group.append("Right")
            else:
                side_of_group.append(None)

        matrix = obj.matrix_world
        for vertex in obj.data.vertices:
            best_weight, best_region, best_side = 0.0, "other", None
            for item in vertex.groups:
                if item.weight > best_weight:
                    best_weight = item.weight
                    if item.group < len(region_of_group):
                        best_region = region_of_group[item.group]
                        best_side = side_of_group[item.group]
            world = matrix @ vertex.co
            coords.append(world.x * scale)
            coords.append(world.y * scale)
            coords.append(world.z * scale)
            labels.append(best_region if best_weight > 0.0 else "other")
            sides.append(best_side if best_weight > 0.0 else None)
    return coords, labels, sides


def _arm_axes(scale):
    """Per side, the shoulder->wrist axis and the bone landmarks on it.

    Read from the candidate's own armature in its rest pose, so the
    axial coordinate every residual is reported against is the same
    coordinate the bones are placed in. The elbow is reported as a
    distance along that axis rather than as a fraction, because a
    fraction is the thing under suspicion.
    """
    out = {}
    for obj in bpy.data.objects:
        if obj.type != "ARMATURE":
            continue
        bones = obj.data.bones
        matrix = obj.matrix_world
        for side in ("Left", "Right"):
            need = [f"{side}UpperArm", f"{side}LowerArm", f"{side}Hand"]
            if any(name not in bones for name in need):
                continue
            head = [matrix @ bones[name].head_local for name in need]
            shoulder, elbow, wrist = [
                (v.x * scale, v.y * scale, v.z * scale) for v in head]
            axis = [w - s for w, s in zip(wrist, shoulder)]
            length = math.sqrt(sum(v * v for v in axis))
            if length <= 0.0:
                continue
            out[side] = {
                "armature": obj.name,
                "origin_mm": [round(v, 4) for v in shoulder],
                "unit": [v / length for v in axis],
                "chord_mm": round(length, 4),
                "elbow_along_mm": round(sum(
                    (e - s) * (a / length)
                    for e, s, a in zip(elbow, shoulder, axis)), 4),
                "wrist_along_mm": round(length, 4),
            }
    return out


def _axial_profile(coords, labels, sides, offset, grid, axes, bin_mm):
    """Residual against the source, binned by distance along the arm.

    A single number for a whole vertex group cannot separate "the
    forearm surface moved" from "the wrist end of the forearm moved",
    and those two have different causes and different owners: the
    second is the approved wrist widening and the first would be a
    divergence from the source. Binning along the chain separates them.
    """
    wanted = {"shoulder", "upper_arm", "lower_arm", "hand"}
    buckets = {}
    for k, name in enumerate(labels):
        side = sides[k]
        if name not in wanted or side not in axes:
            continue
        frame = axes[side]
        i = 3 * k
        point = (coords[i], coords[i + 1], coords[i + 2])
        along = sum((p - o) * u for p, o, u
                    in zip(point, frame["origin_mm"], frame["unit"]))
        d2 = grid.nearest(point[0] + offset[0], point[1] + offset[1],
                          point[2] + offset[2])
        if d2 is None:
            continue
        index = int(math.floor(along / bin_mm))
        buckets.setdefault(side, {}).setdefault(index, []).append(
            (math.sqrt(d2), name))

    profile = {}
    for side, rows in buckets.items():
        entries = []
        for index in sorted(rows):
            values = [value for value, _ in rows[index]]
            names = {}
            for _, name in rows[index]:
                names[name] = names.get(name, 0) + 1
            stats = _quantiles(values)
            stats["along_mm"] = round(index * bin_mm + bin_mm / 2.0, 2)
            stats["regions"] = dict(sorted(names.items(),
                                           key=lambda kv: -kv[1]))
            entries.append(stats)
        profile[side] = entries
    return profile


# ------------------------------------------------------------------- the grid


class Grid:
    """Uniform bucket grid over a point cloud, queried by shells."""

    def __init__(self, coords, cell):
        self.coords = coords
        self.cell = cell
        self.buckets = {}
        for i in range(0, len(coords), 3):
            key = (int(math.floor(coords[i] / cell)),
                   int(math.floor(coords[i + 1] / cell)),
                   int(math.floor(coords[i + 2] / cell)))
            self.buckets.setdefault(key, []).append(i)

    def nearest(self, x, y, z):
        """Squared distance to the closest point, or None past the cap.

        The shell walk stops one shell AFTER the first hit rather than
        at it: the closest point in shell k can be further away than a
        point in shell k+1, and stopping on the first hit is the classic
        way to report a near-neighbour as the nearest one.
        """
        cell = self.cell
        cx = int(math.floor(x / cell))
        cy = int(math.floor(y / cell))
        cz = int(math.floor(z / cell))
        best = None
        found_at = None
        for shell in range(MAX_SHELLS + 1):
            if found_at is not None and shell > found_at + 1:
                break
            for dx in range(-shell, shell + 1):
                for dy in range(-shell, shell + 1):
                    for dz in range(-shell, shell + 1):
                        if max(abs(dx), abs(dy), abs(dz)) != shell:
                            continue
                        bucket = self.buckets.get((cx + dx, cy + dy, cz + dz))
                        if not bucket:
                            continue
                        for i in bucket:
                            ex = self.coords[i] - x
                            ey = self.coords[i + 1] - y
                            ez = self.coords[i + 2] - z
                            d2 = ex * ex + ey * ey + ez * ez
                            if best is None or d2 < best:
                                best = d2
                                found_at = shell
        return best


def _pitch(coords, grid, sample=2000):
    """Median nearest-OTHER-point distance: the source's sampling floor.

    Every distance this probe reports is measured against a point set,
    so it cannot resolve anything finer than the spacing of that set.
    Reporting the floor beside the numbers is the difference between "the
    head matches" and "the head matches to within what we can see".
    """
    step = max(1, (len(coords) // 3) // sample)
    out = []
    for k in range(0, len(coords) // 3, step):
        i = 3 * k
        x, y, z = coords[i], coords[i + 1], coords[i + 2]
        cell = grid.cell
        cx = int(math.floor(x / cell))
        cy = int(math.floor(y / cell))
        cz = int(math.floor(z / cell))
        best = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for j in grid.buckets.get((cx + dx, cy + dy, cz + dz), ()):
                        if j == i:
                            continue
                        ex = grid.coords[j] - x
                        ey = grid.coords[j + 1] - y
                        ez = grid.coords[j + 2] - z
                        d2 = ex * ex + ey * ey + ez * ez
                        if best is None or d2 < best:
                            best = d2
        if best is not None:
            out.append(math.sqrt(best))
    return statistics.median(out) if out else None


# --------------------------------------------------------------------- fitting


def _centroid(coords, picks):
    sx = sy = sz = 0.0
    for i in picks:
        sx += coords[i]
        sy += coords[i + 1]
        sz += coords[i + 2]
    n = float(len(picks))
    return sx / n, sy / n, sz / n


def _extent(coords):
    lows = [min(coords[i::3]) for i in range(3)]
    highs = [max(coords[i::3]) for i in range(3)]
    return lows, highs


def _icp(grid, coords, picks, start):
    """Translation-only ICP. Returns the offset and its convergence trail."""
    ox, oy, oz = start
    trail = []
    for step in range(ICP_STEPS):
        sx = sy = sz = 0.0
        used = 0
        for i in picks:
            x = coords[i] + ox
            y = coords[i + 1] + oy
            z = coords[i + 2] + oz
            near = _nearest_point(grid, x, y, z)
            if near is None:
                continue
            sx += near[0] - x
            sy += near[1] - y
            sz += near[2] - z
            used += 1
        if not used:
            trail.append({"step": step, "matched": 0, "move_mm": None})
            break
        dx, dy, dz = sx / used, sy / used, sz / used
        ox, oy, oz = ox + dx, oy + dy, oz + dz
        move = math.sqrt(dx * dx + dy * dy + dz * dz)
        trail.append({"step": step, "matched": used, "move_mm": round(move, 5)})
        if move < ICP_SETTLED_MM:
            break
    return (ox, oy, oz), trail


def _nearest_point(grid, x, y, z):
    """The closest source point itself, not just its distance."""
    cell = grid.cell
    cx = int(math.floor(x / cell))
    cy = int(math.floor(y / cell))
    cz = int(math.floor(z / cell))
    best = None
    best_at = None
    found_at = None
    for shell in range(MAX_SHELLS + 1):
        if found_at is not None and shell > found_at + 1:
            break
        for dx in range(-shell, shell + 1):
            for dy in range(-shell, shell + 1):
                for dz in range(-shell, shell + 1):
                    if max(abs(dx), abs(dy), abs(dz)) != shell:
                        continue
                    for i in grid.buckets.get(
                            (cx + dx, cy + dy, cz + dz), ()):
                        ex = grid.coords[i] - x
                        ey = grid.coords[i + 1] - y
                        ez = grid.coords[i + 2] - z
                        d2 = ex * ex + ey * ey + ez * ez
                        if best is None or d2 < best:
                            best = d2
                            best_at = (grid.coords[i], grid.coords[i + 1],
                                       grid.coords[i + 2])
                            found_at = shell
    return best_at


def _quantiles(values):
    if not values:
        return None
    ordered = sorted(values)

    def pick(fraction):
        index = min(len(ordered) - 1,
                    max(0, int(round(fraction * (len(ordered) - 1)))))
        return round(ordered[index], 4)

    return {
        "count": len(ordered),
        "p05_mm": pick(0.05), "p50_mm": pick(0.50),
        "p90_mm": pick(0.90), "p99_mm": pick(0.99),
        "max_mm": round(ordered[-1], 4),
        "mean_mm": round(statistics.fmean(ordered), 4),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--fit-region", default="head",
                        help="the region whose vertices compute the fit. "
                             "Every OTHER region is then an independent "
                             "measurement rather than a restatement of it.")
    parser.add_argument("--cell-mm", type=float, default=CELL_MM)
    parser.add_argument("--bin-mm", type=float, default=BIN_MM,
                        help="width of the axial bins in the arm profile")
    args = parser.parse_args(argv if argv is not None
                             else sys.argv[sys.argv.index("--") + 1:])

    _open(args.source)
    raw = _mesh_points(1.0)
    scale = _scale_to_mm(raw)
    source = array("d", (value * scale for value in raw)) if scale != 1.0 \
        else raw
    source_units = {"factor": scale,
                    "read_as": "metres" if scale != 1.0 else "millimetres"}
    source_low, source_high = _extent(source)

    _open(args.candidate)
    raw_c = _mesh_points(1.0)
    cand_scale = _scale_to_mm(raw_c)
    coords, labels, sides = _candidate_points(cand_scale)
    arm_axes = _arm_axes(cand_scale)
    cand_units = {"factor": cand_scale,
                  "read_as": "metres" if cand_scale != 1.0 else "millimetres"}
    cand_low, cand_high = _extent(coords)

    size_source = [h - l for h, l in zip(source_high, source_low)]
    size_cand = [h - l for h, l in zip(cand_high, cand_low)]
    # REFUSE rather than absorb. A pair that differs in scale or is
    # rotated cannot be registered by a translation, and a translation
    # fitted to one anyway reports the misalignment as surface drift.
    ratios = [(a / b) if b else 0.0 for a, b in zip(size_cand, size_source)]
    if any(r < 0.94 or r > 1.06 for r in ratios):
        raise SystemExit(
            "the two subjects differ in extent by more than 6%: "
            f"{[round(r, 4) for r in ratios]}. A translation-only fit "
            "cannot register them, and this probe will not grow a "
            "rotation or scale term to hide that.")

    grid = Grid(source, args.cell_mm)
    pitch = _pitch(source, grid)

    fit_indices = [3 * k for k, name in enumerate(labels)
                   if name == args.fit_region]
    if not fit_indices:
        raise SystemExit(
            f"no candidate vertex carries region {args.fit_region!r}; "
            f"regions present: {sorted(set(labels))}")
    step = max(1, len(fit_indices) // FIT_SAMPLE)
    picks = fit_indices[::step]

    start = tuple(
        (sl + sh) / 2.0 - (cl + ch) / 2.0
        for sl, sh, cl, ch in zip(source_low, source_high,
                                  cand_low, cand_high))
    offset, trail = _icp(grid, coords, picks, start)

    by_region = {}
    unmatched = {}
    for k, name in enumerate(labels):
        i = 3 * k
        d2 = grid.nearest(coords[i] + offset[0],
                          coords[i + 1] + offset[1],
                          coords[i + 2] + offset[2])
        if d2 is None:
            unmatched[name] = unmatched.get(name, 0) + 1
            continue
        by_region.setdefault(name, []).append(math.sqrt(d2))

    regions = {}
    for name, values in sorted(by_region.items()):
        row = _quantiles(values)
        row["unmatched"] = unmatched.get(name, 0)
        row["fitted_on"] = (name == args.fit_region)
        regions[name] = row
    for name, count in unmatched.items():
        if name not in regions:
            regions[name] = {"count": 0, "unmatched": count,
                             "fitted_on": name == args.fit_region}

    arm_profile = _axial_profile(coords, labels, sides, offset, grid,
                                 arm_axes, args.bin_mm)

    report = {
        "schema": SCHEMA,
        "producer": "blender_scripts/qa/source_candidate_registration.py",
        "source": {"path": args.source, "sha256": _sha256(args.source),
                   "vertices": len(source) // 3, "units": source_units,
                   "bbox_mm": {"min": [round(v, 4) for v in source_low],
                               "max": [round(v, 4) for v in source_high]},
                   "median_pitch_mm": (round(pitch, 4) if pitch else None)},
        "candidate": {"path": args.candidate,
                      "sha256": _sha256(args.candidate),
                      "vertices": len(coords) // 3, "units": cand_units,
                      "bbox_mm": {"min": [round(v, 4) for v in cand_low],
                                  "max": [round(v, 4) for v in cand_high]}},
        "registration": {
            "kind": "translation-only ICP",
            "fit_region": args.fit_region,
            "fit_vertices": len(picks),
            "extent_ratios": [round(r, 5) for r in ratios],
            "seed_offset_mm": [round(v, 4) for v in start],
            "offset_mm": [round(v, 4) for v in offset],
            "iterations": trail,
        },
        "settings": {"cell_mm": args.cell_mm, "max_shells": MAX_SHELLS,
                     "icp_steps": ICP_STEPS,
                     "icp_settled_mm": ICP_SETTLED_MM},
        "regions": regions,
        "arm_axes": {side: {key: value for key, value in frame.items()
                            if key != "unit"}
                     for side, frame in sorted(arm_axes.items())},
        "arm_profile": arm_profile,
    }

    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=1, sort_keys=True)

    print(json.dumps({
        "wrote": args.out,
        "offset_mm": report["registration"]["offset_mm"],
        "median_pitch_mm": report["source"]["median_pitch_mm"],
        "regions": {name: (row.get("p50_mm"), row.get("count"))
                    for name, row in regions.items()},
    }, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
