"""Print a source arm cross-section as an occupancy map, and nothing else.

    blender --background --python \
        blender_scripts/qa/source_arm_section_ascii.py -- \
        --registration docs/r14/evidence/z28-arm-divergence/registration-current.json \
        --side Left --stations=100,240,360

WHY. The component probe reported, at mid-upper-arm, a single
connected component spanning 345 degrees whose radii run from about 4
mm to about 99 mm with the centroid 50 mm off the axis. A limb section
cannot do that and neither can a limb section plus a separate torso
blob, because the second would be a second component. Something is
being collected that neither reading explains, and the way to find out
what is to LOOK at the section rather than summarise it again.

This prints the slab's points as an ASCII grid in the section plane,
with the axis marked. It writes nothing and decides nothing.
"""

import argparse
import json
import math
import sys
from array import array

import bpy


def _scale_to_mm(coords):
    lows = [min(coords[i::3]) for i in range(3)]
    highs = [max(coords[i::3]) for i in range(3)]
    height = max(h - l for h, l in zip(highs, lows))
    return 1000.0 if height < 100.0 else 1.0


def _objects(scale):
    """Per mesh object: its points, so a stray shell is visible as one."""
    out = []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or not obj.data.vertices:
            continue
        count = len(obj.data.vertices)
        flat = array("f", [0.0]) * (count * 3)
        obj.data.vertices.foreach_get("co", flat)
        matrix = obj.matrix_world
        points = array("d")
        for i in range(count):
            x, y, z = flat[3 * i], flat[3 * i + 1], flat[3 * i + 2]
            points.append((matrix[0][0] * x + matrix[0][1] * y
                           + matrix[0][2] * z + matrix[0][3]) * scale)
            points.append((matrix[1][0] * x + matrix[1][1] * y
                           + matrix[1][2] * z + matrix[1][3]) * scale)
            points.append((matrix[2][0] * x + matrix[2][1] * y
                           + matrix[2][2] * z + matrix[2][3]) * scale)
        out.append((obj.name, points))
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
            unit = [v / length for v in axis]
            out[side] = {"origin_mm": list(shoulder), "unit": unit,
                         "chord_mm": length,
                         "elbow_along_mm": sum((e - s) * u for e, s, u
                                               in zip(elbow, shoulder,
                                                      unit))}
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--registration", required=True)
    parser.add_argument("--side", default="Left")
    parser.add_argument("--stations", default="100,240,360")
    parser.add_argument("--slab-mm", type=float, default=4.0)
    parser.add_argument("--half-width-mm", type=float, default=180.0)
    parser.add_argument("--cols", type=int, default=73)
    args = parser.parse_args(argv if argv is not None
                             else sys.argv[sys.argv.index("--") + 1:])

    with open(args.registration, encoding="utf-8") as handle:
        registration = json.load(handle)
    offset = registration["registration"]["offset_mm"]

    bpy.ops.wm.open_mainfile(filepath=registration["candidate"]["path"])
    cand = _objects(1.0)
    flat = array("d")
    for _, points in cand:
        flat.extend(points)
    axes = _arm_axes(_scale_to_mm(flat))
    frame = axes[args.side]

    bpy.ops.wm.open_mainfile(filepath=registration["source"]["path"])
    objects = _objects(1.0)
    flat = array("d")
    for _, points in objects:
        flat.extend(points)
    scale = _scale_to_mm(flat)

    print("SOURCE MESH OBJECTS")
    for name, points in objects:
        count = len(points) // 3
        lows = [min(points[i::3]) * scale for i in range(3)]
        highs = [max(points[i::3]) * scale for i in range(3)]
        print("  %-28s %8d  x %9.2f..%9.2f  y %9.2f..%9.2f  "
              "z %9.2f..%9.2f" % (name, count, lows[0], highs[0],
                                  lows[1], highs[1], lows[2], highs[2]))

    origin = [v + s for v, s in zip(frame["origin_mm"], offset)]
    e1, e2 = _frame(frame["unit"])
    unit = frame["unit"]
    print("\nAXIS %s  origin_source %s  chord %.4f  bone_elbow %.4f"
          % (args.side, [round(v, 3) for v in origin],
             frame["chord_mm"], frame["elbow_along_mm"]))

    letters = "ABCDEFGHIJ"
    rows = args.cols // 2 + 1
    span = args.half_width_mm
    for along in [float(v) for v in args.stations.split(",")]:
        grid = [[" "] * args.cols for _ in range(rows)]
        counts = {}
        for index, (name, points) in enumerate(objects):
            mark = letters[index % len(letters)]
            for k in range(len(points) // 3):
                i = 3 * k
                dx = points[i] * scale - origin[0]
                dy = points[i + 1] * scale - origin[1]
                dz = points[i + 2] * scale - origin[2]
                dist = dx * unit[0] + dy * unit[1] + dz * unit[2]
                if abs(dist - along) > args.slab_mm:
                    continue
                px = dx - dist * unit[0]
                py = dy - dist * unit[1]
                pz = dz - dist * unit[2]
                u = px * e1[0] + py * e1[1] + pz * e1[2]
                v = px * e2[0] + py * e2[1] + pz * e2[2]
                if abs(u) > span or abs(v) > span:
                    continue
                col = int((u + span) / (2 * span) * (args.cols - 1))
                row = int((span - v) / (2 * span) * (rows - 1))
                grid[row][col] = mark
                counts[name] = counts.get(name, 0) + 1
        grid[(rows - 1) // 2][(args.cols - 1) // 2] = "+"
        print("\n--- along %.1f mm   half-width %.0f mm   %s"
              % (along, span, counts))
        for line in grid:
            print("   |" + "".join(line) + "|")


if __name__ == "__main__":
    main()
