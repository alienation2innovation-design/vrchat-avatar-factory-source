"""HOW MUCH ROOM the digits have at REST, per pair, and where.

`integrity_pairs` answers "which two digits are inside each other"
once the hand is DRIVEN. This asks the question one step earlier and
without driving anything: with the rig at rest, how close does each
pair of digits come, and is that closeness up the fingers or down in
the crotch where fingers touch by design.

WHY IT HAD TO BE ASKED SEPARATELY. Two numbers for this hand are on
the record and they disagree by nearly a factor of three:

  * Wave 0 recorded `RightLittle + RightMiddle` at 2.35mm and
    `LeftLittle + LeftMiddle` at 4.11mm, "against the 5mm
    `distal_digit_gap` allowance". Those came from
    `lb_quest/q10_hand_forensics._digit_gaps`, which measures over
    EVERY digit-labelled vertex.
  * The `distal_digit_gap` gate reads `min_distal_gap_mm`, which is
    6.2826mm on the same lineage and PASSES.

`topology.distal_gap` already explains the difference in its own
docstring: measured through the crotch, every hand ever modelled reads
as welded, so the gate cuts at a fraction along the digit. The two
numbers are therefore not comparable, and comparing them is what makes
this hand look 2.65mm short of an allowance it actually clears.

So this reports the SAME pair at THREE cuts, from one instrument:

    above_fraction = -inf   every vertex -- q10's measurement
    above_fraction = 0.0    past the digit root -- what `HandSkin`
                            emits as `distal_gap_mm`, the gate's fact
    above_fraction = 0.35   `topology.DISTAL_FRACTION`

and for each it names the two vertices and how far along their own
digits they sit, so "that is a crotch number" is checkable rather than
asserted.

IT MEASURES THROUGH `topology.distal_gap`. There is no second
implementation here: a pair is scored by handing that function a
two-digit subset of the same maps `analyse_hand` hands it. This poses
nothing, drives nothing, gates nothing and never saves the scene.

It also records what a REPAIR would have to spend -- per-digit radius
about its own axis, digit-axis separation, and digit length -- because
"open the clearance" is a proposal with a silhouette cost, and the
cost should be a number.

    blender --background --factory-startup --python \
        blender_scripts/authoring/motion/rest_clearance.py -- \
        --blend <path> [--blend <path> ...] --avatar lord-zyvrax \
        --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

# BEFORE THE FIRST PACKAGE IMPORT, for the reason `integrity_probe`
# gives: Blender puts the SCRIPT's directory on `sys.path`, not the
# repository's.
REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring.motion import common as motion_common  # noqa: E402
from blender_scripts.authoring.motion import deform as deform_mod  # noqa: E402
from factory.motion import topology  # noqa: E402

try:                                              # pragma: no cover
    import bpy
except ImportError:                               # pragma: no cover
    bpy = None

MARKER = "<<<RESTCLEARANCE>>>"
END = "<<<END>>>"

#: The three cuts, named. `UNCUT` is a sentinel low enough that no
#: vertex is excluded by it; it is not a threshold and nothing reads
#: it as one.
UNCUT = -1.0e9
CUTS = (("uncut", UNCUT),
        ("past_root", 0.0),
        ("distal", topology.DISTAL_FRACTION))

#: How finely the axis-separation sample walks each digit. 101 steps
#: over a 58mm digit is 0.58mm, an order below the millimetre the
#: `distal_digit_gap` argument says a headset resolves.
AXIS_STEPS = 101


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _side_of(key: str) -> str:
    return "Left" if key.startswith("Left") else "Right"


def _maps(skin):
    """The four maps `topology.distal_gap` reads, from a `HandSkin`.

    `HandSkin.digit_axis` carries (root, unit direction, length) per
    (side, digit); `distal_gap` wants them apart, keyed by a name that
    survives JSON.
    """
    positions, vertices = {}, {}
    for index in skin.hand_vertices:
        label = skin.labels[index]
        if label is None or label not in skin.digit_axis:
            continue
        positions[index] = tuple(skin.rest[index])
        vertices.setdefault("%s%s" % label, []).append(index)
    axis, root, length = {}, {}, {}
    for label, (start, direction, span) in skin.digit_axis.items():
        key = "%s%s" % label
        axis[key] = tuple(direction)
        root[key] = tuple(start)
        length[key] = span
    return positions, vertices, axis, root, length


def _along(position, root, axis) -> float:
    return sum((float(p) - float(r)) * float(a)
               for p, r, a in zip(position, root, axis))


def _fraction(position, root, axis, length) -> float:
    return _along(position, root, axis) / length if length else 0.0


def _radial(position, root, axis) -> float:
    """Perpendicular distance from a point to a digit's own axis."""
    reach = _along(position, root, axis)
    offset = [float(p) - float(r) - reach * float(a)
              for p, r, a in zip(position, root, axis)]
    return math.sqrt(sum(component * component for component in offset))


def _where(positions, vertex, key, axis, root, length) -> dict:
    return {"vertex": int(vertex),
            "fraction_along_digit": round(
                _fraction(positions[vertex], root[key], axis[key],
                          length[key]), 5),
            "radius_from_own_axis_mm": round(
                _radial(positions[vertex], root[key], axis[key])
                * 1000.0, 4)}


def _pair_gaps(positions, vertices, axis, root, length) -> dict:
    """Every same-hand pair, at every cut, through `distal_gap`."""
    out = {}
    names = sorted(vertices)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            if _side_of(left) != _side_of(right):
                continue          # opposite hands: not a gap
            subset = {left: vertices[left], right: vertices[right]}
            row = {}
            for name, cut in CUTS:
                found = topology.distal_gap(
                    positions, subset, axis, root, length,
                    above_fraction=cut)
                entry = {
                    "gap_mm": found["min_distal_gap_mm"],
                    "eligible_vertices": {
                        key: sum(1 for vertex in subset[key]
                                 if _fraction(positions[vertex],
                                              root[key], axis[key],
                                              length[key]) >= cut)
                        for key in subset}}
                pair = found["closest_pair"]
                if pair:
                    left_digit, right_digit, a, b = pair
                    entry["at"] = {
                        left_digit: _where(positions, a, left_digit,
                                           axis, root, length),
                        right_digit: _where(positions, b, right_digit,
                                            axis, root, length)}
                row[name] = entry
            out["%s + %s" % (left, right)] = row
    return out


def _digit_shape(positions, vertices, axis, root, length) -> dict:
    """What a digit is made of: how long, how fat, how many vertices.

    A clearance proposal spends one of these. Thinning spends the
    radius; splaying spends the separation. Both are visible, so both
    are reported as a number rather than as an adjective.
    """
    out = {}
    for key, indexes in sorted(vertices.items()):
        radii = []
        for index in indexes:
            if _fraction(positions[index], root[key], axis[key],
                         length[key]) >= topology.DISTAL_FRACTION:
                radii.append(_radial(positions[index], root[key],
                                     axis[key]) * 1000.0)
        out[key] = {
            "vertices": len(indexes),
            "distal_vertices": len(radii),
            "length_mm": round(length[key] * 1000.0, 4),
            "distal_radius_mean_mm": (round(sum(radii) / len(radii), 4)
                                      if radii else None),
            "distal_radius_max_mm": (round(max(radii), 4)
                                     if radii else None)}
    return out


def _axis_separation(axis, root, length) -> dict:
    """Distance between two digits' AXES, sampled along both.

    The mesh gap is the axis gap minus the two surfaces. Separating
    them says whether a tight pair is tight because the BONES are
    close or because the geometry around them is fat -- and those are
    two different repairs with two different costs.
    """
    out = {}
    names = sorted(axis)
    steps = [step / float(AXIS_STEPS - 1) for step in range(AXIS_STEPS)]
    steps = [value for value in steps
             if value >= topology.DISTAL_FRACTION]
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            if _side_of(left) != _side_of(right):
                continue
            worst, at = None, None
            for fraction in steps:
                a = [float(root[left][c])
                     + fraction * length[left] * float(axis[left][c])
                     for c in range(3)]
                for other in steps:
                    b = [float(root[right][c])
                         + other * length[right] * float(axis[right][c])
                         for c in range(3)]
                    gap = topology._distance(a, b) * 1000.0
                    if worst is None or gap < worst:
                        worst, at = gap, (fraction, other)
            if worst is not None:
                out["%s + %s" % (left, right)] = {
                    "min_axis_separation_mm": round(worst, 4),
                    "at_fractions": [round(at[0], 3), round(at[1], 3)]}
    return out


def _armature(name=None):
    if name:
        found = bpy.data.objects.get(name)
        if found is None:
            raise SystemExit(f"REFUSED: no armature named {name!r}")
        return found
    armatures = [obj for obj in bpy.data.objects if obj.type == "ARMATURE"]
    if len(armatures) != 1:
        raise SystemExit(
            f"REFUSED: {len(armatures)} armatures in this scene; name "
            f"the one to probe with --armature")
    return armatures[0]


def measure(blend: Path, avatar_id: str, armature_name=None,
            repo_root=None) -> dict:
    repo_root = Path(repo_root or REPO_ROOT)
    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
    anatomy = motion_common.Anatomy.load(avatar_id, repo_root)
    armature = _armature(armature_name)
    mesh = deform_mod.body_mesh()
    if mesh is None:
        raise SystemExit("REFUSED: no mesh in this blend to measure")
    skin = deform_mod.HandSkin(anatomy, armature, mesh)
    positions, vertices, axis, root, length = _maps(skin)
    return {"blend": Path(blend).as_posix(),
            "sha256": _sha256(Path(blend)),
            "armature": armature.name,
            "mesh": mesh.name,
            "pair_gaps_mm": _pair_gaps(positions, vertices, axis,
                                       root, length),
            "digit_shape": _digit_shape(positions, vertices, axis,
                                        root, length),
            "axis_separation": _axis_separation(axis, root, length)}


def run(blends, avatar_id: str, out_dir: Path, armature_name=None,
        repo_root=None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {"probe": "rest_clearance",
              "avatar_id": avatar_id,
              "cuts": {name: cut for name, cut in CUTS},
              "distal_fraction": topology.DISTAL_FRACTION,
              "builds": [measure(Path(blend), avatar_id, armature_name,
                                 repo_root)
                         for blend in blends]}
    (out_dir / "rest_clearance.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    return result


def main(argv=None):                              # pragma: no cover
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    parser = argparse.ArgumentParser(prog="rest_clearance")
    parser.add_argument("--blend", required=True, action="append")
    parser.add_argument("--avatar", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--armature")
    args = parser.parse_args(argv)
    result = run(args.blend, args.avatar, Path(args.out), args.armature)
    print(MARKER + json.dumps(result, indent=2, sort_keys=True) + END)


if __name__ == "__main__":                        # pragma: no cover
    main()
