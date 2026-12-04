"""What is actually IN a source arm cross-section, component by component.

    blender --background --python \
        blender_scripts/qa/source_arm_section_components.py -- \
        --registration docs/r14/evidence/z28-arm-divergence/registration-current.json \
        --out docs/r14/evidence/z28-arm-divergence/source-arm-components.json

WHY THIS EXISTS.

`source_arm_section_probe` reduces each station to quantiles of one
radial distribution. That is the right summary for a section holding
ONE surface and a misleading one for a section holding two. Its first
run reported, through the whole proximal arm, a p10 near 17 mm beside
a p90 near 96 mm with the section centroid sitting 40 to 60 mm off the
axis. A tube cannot do that: every point on a tube section lies at
roughly the tube radius. So either the axis does not run through the
arm there, or the slab is collecting a second surface -- and a median
taken across both is not a limb radius at all.

Quantiles cannot tell those apart, because a quantile has already
thrown away WHERE the points are. This probe keeps that.

WHAT IT REPORTS.

Each requested station is projected into its slab plane, occupied
cells of a fixed grid are flood-filled into connected components, and
every component is reported with its own count, its own radial
quantiles, and the ANGULAR SPAN it covers about the axis. A limb
section is a closed ring and covers essentially the full turn. Torso
surface caught by the same plane is a wedge. That distinction is
geometric, it is decided per station by the source itself, and no
landmark, fraction or label takes part in making it.

THE GRID IS A CONNECTIVITY TOOL, NOT A FILTER. Nothing is discarded
here. A component that any later rule would drop is still reported,
with the numbers that would have dropped it, so that decision can be
read and disputed rather than inherited.
"""

import argparse
import hashlib
import json
import math
import statistics
import sys
from array import array

import bpy

SCHEMA = "af-source-arm-components/1"

#: Side of the square cells the section is flood-filled on, in
#: millimetres. Chosen against the SOURCE pitch (1.2018 mm median edge)
#: and not against the limb: at roughly six times the pitch a cell is
#: never empty inside a real surface, so one surface cannot break into
#: two components, while two surfaces tens of millimetres apart stay
#: apart.
CELL_MM = 7.0

#: Angular sectors used to measure how much of the turn a component
#: covers. Twenty-four is 15 degrees each -- fine enough that a wedge
#: cannot look like a ring, coarse enough that a sparse ring does not
#: report gaps it does not have.
SECTORS = 24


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


def _frame(unit):
    """An orthonormal pair spanning the plane perpendicular to `unit`."""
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


def _collect(source, origin, unit, e1, e2, along_mm, slab, cap):
    """The slab's points as (u, v) in the section plane."""
    out = []
    for k in range(len(source) // 3):
        i = 3 * k
        dx = source[i] - origin[0]
        dy = source[i + 1] - origin[1]
        dz = source[i + 2] - origin[2]
        along = dx * unit[0] + dy * unit[1] + dz * unit[2]
        if abs(along - along_mm) > slab:
            continue
        px = dx - along * unit[0]
        py = dy - along * unit[1]
        pz = dz - along * unit[2]
        if px * px + py * py + pz * pz > cap * cap:
            continue
        out.append((px * e1[0] + py * e1[1] + pz * e1[2],
                    px * e2[0] + py * e2[1] + pz * e2[2]))
    return out


def _components(points, cell):
    """Flood-fill the occupied cells; one index list per blob."""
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


def _describe(points, members):
    radii = sorted(math.hypot(points[i][0], points[i][1]) for i in members)
    n = len(radii)

    def pick(fraction):
        return radii[min(n - 1, max(0, int(round(fraction * (n - 1)))))]

    sectors = set()
    for i in members:
        u, v = points[i]
        sectors.add(int(math.atan2(v, u) / (2.0 * math.pi) * SECTORS)
                    % SECTORS)
    cu = statistics.fmean(points[i][0] for i in members)
    cv = statistics.fmean(points[i][1] for i in members)
    return {
        "n": n,
        "r_min_mm": round(radii[0], 4),
        "r_p10_mm": round(pick(0.10), 4),
        "r_p50_mm": round(pick(0.50), 4),
        "r_p90_mm": round(pick(0.90), 4),
        "r_max_mm": round(radii[-1], 4),
        "sectors_occupied": len(sectors),
        "angular_span_deg": round(len(sectors) * 360.0 / SECTORS, 1),
        "centroid_off_axis_mm": round(math.hypot(cu, cv), 4),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--registration", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--stations",
                        default="-40,0,40,80,120,160,200,240,280,320,"
                                "360,400,440")
    parser.add_argument("--slab-mm", type=float, default=4.0)
    parser.add_argument("--radius-cap-mm", type=float, default=120.0)
    parser.add_argument("--cell-mm", type=float, default=CELL_MM)
    args = parser.parse_args(argv if argv is not None
                             else sys.argv[sys.argv.index("--") + 1:])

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

    bpy.ops.wm.open_mainfile(filepath=source_path)
    raw = _mesh_points(1.0)
    scale = _scale_to_mm(raw)
    source = array("d", (v * scale for v in raw)) if scale != 1.0 else raw

    wanted = [float(v) for v in args.stations.split(",") if v.strip()]
    sides = {}
    for side, frame in sorted(axes.items()):
        origin = [v + s for v, s in zip(frame["origin_mm"], offset)]
        e1, e2 = _frame(frame["unit"])
        rows = []
        for along in wanted:
            points = _collect(source, origin, frame["unit"], e1, e2,
                              along, args.slab_mm, args.radius_cap_mm)
            blobs = _components(points, args.cell_mm)
            rows.append({
                "along_mm": along,
                "n": len(points),
                "components": [_describe(points, members)
                               for members in blobs],
            })
        sides[side] = {
            "axis": {
                "armature": frame["armature"],
                "origin_source_mm": [round(v, 4) for v in origin],
                "unit": [round(v, 6) for v in frame["unit"]],
                "chord_mm": round(frame["chord_mm"], 4),
                "bone_elbow_along_mm": round(frame["elbow_along_mm"], 4),
            },
            "stations": rows,
        }

    report = {
        "schema": SCHEMA,
        "producer": "blender_scripts/qa/source_arm_section_components.py",
        "registration": {"path": args.registration, "offset_mm": offset},
        "source": {"path": source_path,
                   "sha256": registration["source"]["sha256"],
                   "vertices": len(source) // 3},
        "candidate": {"path": candidate_path,
                      "sha256": registration["candidate"]["sha256"]},
        "settings": {"slab_mm": args.slab_mm,
                     "radius_cap_mm": args.radius_cap_mm,
                     "cell_mm": args.cell_mm, "sectors": SECTORS},
        "sides": sides,
    }
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=1, sort_keys=True)

    print(json.dumps({"wrote": args.out, "sides": {
        side: [{"along_mm": row["along_mm"], "n": row["n"],
                "components": len(row["components"]),
                "largest_span_deg":
                    row["components"][0]["angular_span_deg"]
                    if row["components"] else None}
               for row in data["stations"]]
        for side, data in sides.items()}}, indent=1))


if __name__ == "__main__":
    main()
