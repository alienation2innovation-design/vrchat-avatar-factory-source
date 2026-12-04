"""Measure the arm+hand SHELL of a rig: stations, half-widths, ratios.

Productionised from `rescued/p1_shell.py`, which is the ONLY code in
this repository that computes deltoid crest / supracondylar, biceps /
supracondylar and forearm belly / wrist. That script lived inside
gitignored `builds/` and was one `rm -rf` from being unrecoverable.

    blender --background <file.blend> --python limb_shell_probe.py -- \
        --avatar-id lord-beeruz --out shell.json

WHAT IS DIFFERENT FROM THE RESCUED SCRIPT, and why.

**The palm defect is fixed.** `rescued/p1_shell.py:157` selected
`{side}Hand`-DOMINANT vertices and then (`:161`) kept only those within
+/-8 mm of the knuckle plane. At the knuckle line the digit Proximal
bones dominate, so that intersection is empty BY CONSTRUCTION and
`mcp_outer_width_mm` / `mcp_outer_depth_mm` came back `None` on both
sides of both builds -- see `docs/r14/evidence/z-blender-1/
p1_shell_current.json` and `..._candidate.json`. Selection is now by
`{side}Hand` weight above an explicit floor (`PALM_WEIGHT_FLOOR`), and
the dominance selector is retained below as a NAMED NEGATIVE CONTROL so
the regression test can prove the two disagree.

**Nothing is hard-coded to one character.** The rescued script did
`bpy.data.objects["Beeruz_Body"]` and took the first armature in the
file. This one takes an explicit `--avatar-id`, records it in the
output, and records which mesh and which armature it actually read, by
name, with their vertex and bone counts, and HOW each was resolved.

**The geometry maths is importable without `bpy`.** Every function
above the driver takes plain sequences of floats, so the whole layer is
unit tested off-Blender in `tests/unit/motion/test_limb_instruments.py`.
Only the thin driver at the bottom touches `bpy`.

**The exit code never carries a verdict.** A non-zero exit from this
module means the probe crashed. It never means "the number was bad".
`region_freeze.py` documents exactly this reasoning and it is inherited
here deliberately.

WHAT IS DELIBERATELY UNCHANGED. The nearest-rank percentile
(`rows[min(n - 1, int(q * n))]`), the 6 mm half-slab, the 21 stations
and the anatomical frame are carried across unmodified, so a re-run on
the same blend reproduces the committed station tables number for
number. Changing any of them would silently invalidate every measured
number this campaign already holds.

WHAT THE RATIOS DO **NOT** MEAN ACROSS BUILDS. `s` is a fraction of
`UpperArm.head -> Hand.head`, and that chain is 572.1146 mm on the
current master and 494.9996 mm on the z-blender-1 candidate. `s = 0.40`
is therefore 228.85 mm along one arm and 198.00 mm along the other:
the "supracondylar" station is not the same anatomical landmark in the
two files. Ratios are dimensionless AT A GIVEN s, which makes them
comparable within a build and only loosely comparable between builds
whose chain length differs. This probe records `chain_mm` and the
absolute `station_mm` of every station so that caveat is checkable
rather than remembered.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

try:                                              # pragma: no cover
    import bpy
except ImportError:                               # pragma: no cover
    bpy = None

#: Stdout framing, following `region_freeze.py`. Blender's stdout is
#: noisy; a caller finds the payload between these two lines.
JSON_BEGIN = "LIMB_SHELL_JSON_BEGIN"
JSON_END = "LIMB_SHELL_JSON_END"

#: 6 mm each side of the station plane. Carried from the rescued script
#: unchanged so the committed station tables stay reproducible.
HALF_SLAB_M = 0.006

#: s = 0.00 .. 1.00 in twentieths, along UpperArm.head -> Hand.head.
STATIONS = tuple(round(i * 0.05, 2) for i in range(21))

#: The three ratios the arm spec is written in, as (numerator station,
#: denominator station). These station numbers ARE the definition of
#: the landmarks; there is no independent landmark detection.
RATIO_LANDMARKS = {
    "deltoid_crest_over_supracondylar": (0.00, 0.40),
    "biceps_belly_over_supracondylar": (0.20, 0.40),
    "forearm_belly_over_wrist": (0.55, 1.00),
}

#: Which per-station measure each ratio is computed over. The spec's
#: ratios are the SAME measure at two stations, so they are invariant
#: to the choice -- but the choice changes the number, so all five are
#: reported and none is privileged.
RATIO_MEASURES = ("max_mm", "p90_mm", "p50_mm", "mean_mm", "lat_mm")

#: THE PALM FIX. Any `{side}Hand` weight at or above this floor makes a
#: vertex a palm vertex. 0.10 is chosen, not inherited:
#:
#:   * it is below the 0.5 dominance boundary that broke the rescued
#:     probe, so a knuckle vertex skinned 0.40 Hand / 0.60 Proximal --
#:     precisely the population at the MCP line -- is now admitted;
#:   * it is above the feathering floor. A weight under 0.10 moves a
#:     vertex by less than a tenth of the bone's motion under linear
#:     blend skinning, and in this rig those are smoothing tails from
#:     bones several joints away rather than palm skin;
#:   * it is a round number, so it is arguable. `palm_extent_sweep()`
#:     reports the measurement at 0.00 / 0.05 / 0.10 / 0.20 / 0.50 in
#:     every run, so the sensitivity of the answer to this constant is
#:     visible in the output instead of being asserted here.
PALM_WEIGHT_FLOOR = 0.10

#: Half-thickness of the slab about the knuckle plane, along the
#: finger-pointing axis. Carried from the rescued script (`:161`).
PALM_BAND_M = 0.008

#: Digit stations and the digit slab, carried unchanged.
DIGIT_STATIONS = (0.0, 0.2, 0.42, 0.58, 0.75, 0.92, 1.0)
DIGIT_HALF_SLAB_M = 0.0035

#: The arm shell excludes Shoulder AND Hand, both deliberately. The
#: Shoulder group's dominant set includes trapezius and chest vertices,
#: which put s = 0.00 at a 172 mm "arm radius"; the deltoid mass proper
#: is weighted to UpperArm. Hand is the palm, not the wrist.
ARM_CHAIN_SUFFIXES = ("UpperArm", "LowerArm")

DIGIT_NAMES = ("Index", "Middle", "Little", "Thumb")
DIGIT_JOINTS = ("Proximal", "Intermediate", "Distal")

#: The three digits whose Proximal heads define the knuckle plane.
#: Thumb is excluded: its MCP does not lie on that plane.
PALM_PLANE_DIGITS = ("Index", "Middle", "Little")


# ---------------------------------------------------------------------
# Vector maths over plain 3-tuples
#
# Deliberately not `mathutils.Vector`: this layer has to import and run
# with no Blender present, because that is the only way it gets tested.
# ---------------------------------------------------------------------

def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def scale(a, k):
    return (a[0] * k, a[1] * k, a[2] * k)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def length(a):
    return math.sqrt(dot(a, a))


def normalized(a):
    n = length(a)
    if n == 0.0:
        raise ValueError("cannot normalise a zero-length vector")
    return (a[0] / n, a[1] / n, a[2] / n)


def framed_json(tag_begin, tag_end, payload) -> str:
    """The `region_freeze.py` stdout convention, as one function.

    Shared by all three limb probes. It lives here rather than in a
    fourth module because this lane owns exactly three module paths and
    inventing a shared one would be writing outside them.
    """
    return "\n".join((tag_begin, json.dumps(payload, indent=2), tag_end))


# ---------------------------------------------------------------------
# The arm axis and its anatomical frame
# ---------------------------------------------------------------------

def axis_frame(root, tip):
    """`(u, anterior, lateral)` for the arm axis `root -> tip`.

    Anterior is -Y (the eye and jaw bones point there) projected off
    the axis; lateral is the spec's half-width direction, which for a
    T-posed arm is the superior axis. Carried from the rescued script,
    including the `lat.z < 0` flip that makes "lateral" point the same
    way on both sides.
    """
    u = normalized(sub(tip, root))
    ant = (0.0, -1.0, 0.0)
    ant = normalized(sub(ant, scale(u, dot(ant, u))))
    lat = normalized(cross(u, ant))
    if lat[2] < 0:
        lat = scale(lat, -1.0)
        ant = normalized(cross(lat, u))
    return u, ant, lat


def station_positions(root, tip, stations=STATIONS):
    """The centre point of each station plane, in order."""
    u = normalized(sub(tip, root))
    chain = length(sub(tip, root))
    return [add(root, scale(u, chain * s)) for s in stations]


def is_monotone_stations(stations) -> bool:
    """Are these station fractions strictly increasing?

    A gate-shaped helper: the station table is only interpretable if
    `s` advances. Used by the driver and asserted, with a known-bad, in
    the unit suite.
    """
    return all(b > a for a, b in zip(stations, stations[1:]))


def nearest_rank(sorted_rows, q):
    """The rescued script's percentile, kept EXACTLY.

    `rows[min(n - 1, int(q * n))]` is a nearest-rank variant, not a
    linear interpolation. It is carried unchanged because every
    committed station number in `docs/r14/evidence/z-blender-1/` was
    produced by it; swapping in a textbook percentile would move
    numbers this campaign has already reasoned about.
    """
    n = len(sorted_rows)
    if n == 0:
        return None
    return sorted_rows[min(n - 1, int(q * n))]


def station_profile(points, root, tip, stations=STATIONS,
                    half_slab=HALF_SLAB_M):
    """Perpendicular half-width statistics at each station.

    `points` is any sequence of `(x, y, z)` in metres -- already
    filtered to the shell population the caller wants measured. The
    result is a list of rows in the same shape the committed evidence
    uses, plus `station_mm`, the ABSOLUTE distance along the axis, which
    the rescued script did not record and without which `s` cannot be
    compared between two builds of different chain length.

    Order-independent: rows are sorted before any statistic is taken,
    so shuffling `points` cannot change the output.
    """
    u, ant, lat = axis_frame(root, tip)
    chain = length(sub(tip, root))
    out = []
    for s in stations:
        plane = add(root, scale(u, chain * s))
        rows, lats, aps = [], [], []
        for p in points:
            d = sub(p, plane)
            t = dot(d, u)
            if abs(t) > half_slab:
                continue
            pv = sub(d, scale(u, t))
            rows.append(length(pv))
            lats.append(abs(dot(pv, lat)))
            aps.append(abs(dot(pv, ant)))
        rows.sort()
        row = {"s": s, "n": len(rows),
               "station_mm": round(chain * s * 1000, 4)}
        if rows:
            row.update({
                "max_mm": round(rows[-1] * 1000, 4),
                "p90_mm": round(nearest_rank(rows, 0.90) * 1000, 4),
                "p50_mm": round(nearest_rank(rows, 0.50) * 1000, 4),
                "mean_mm": round(sum(rows) / len(rows) * 1000, 4),
                "lat_mm": round(max(lats) * 1000, 4),
                "ap_mm": round(max(aps) * 1000, 4),
            })
        else:
            row.update({"max_mm": None, "p90_mm": None, "p50_mm": None,
                        "mean_mm": None, "lat_mm": None, "ap_mm": None})
        out.append(row)
    return out


def station_at(stations, s, key):
    """The value of `key` at station `s`, or None if absent."""
    for row in stations:
        if abs(row["s"] - s) < 1e-9:
            return row.get(key)
    return None


def ratio_table(stations, measures=RATIO_MEASURES,
                landmarks=RATIO_LANDMARKS):
    """The spec's three ratios, per measure, from a station table.

    Fed a committed `stations` block this reproduces that file's own
    `ratios` block exactly -- which is what makes it testable without
    Blender, and what the unit suite asserts against
    `p1_shell_current.json` and `p1_shell_candidate.json`.

    One correction to the rescued arithmetic: it guarded with
    `if crest and supra`, so a genuine measured 0.0 became `None` --
    indistinguishable from "no vertices in the slab". Here a missing
    value is `None` and only a ZERO DENOMINATOR is refused, so a real
    zero numerator reports as `0.0`. No committed number changes: none
    of them is zero.
    """
    out = {}
    for key in measures:
        row = {}
        for name, (num_s, den_s) in landmarks.items():
            num = station_at(stations, num_s, key)
            den = station_at(stations, den_s, key)
            row[name] = (round(num / den, 4)
                         if num is not None and den else None)
        out[key] = row
    return out


# ---------------------------------------------------------------------
# The palm: the defect, the fix, and the sensitivity of the fix
# ---------------------------------------------------------------------

def dominant_group(weights):
    """The heaviest-weighted group name, or None if there are none.

    `weights` is a plain `{group_name: weight}` mapping.
    """
    best, best_w = None, 0.0
    for name, w in weights.items():
        if w > best_w:
            best, best_w = name, w
    return best


def dominance_palm_indices(weights_per_vertex, hand_group):
    """NEGATIVE CONTROL -- the rescued defect, reproduced on purpose.

    `rescued/p1_shell.py:157`. Selects vertices whose DOMINANT group is
    `{side}Hand`. At the knuckle line the digit Proximal bones dominate,
    so intersecting this with the +/-8 mm knuckle slab is empty by
    construction and the palm measurement returns None.

    It is kept, named and documented so the regression test can show
    the old selector returning nothing where the new one returns a
    population. **No driver in this module calls it.**
    """
    return [i for i, w in enumerate(weights_per_vertex)
            if dominant_group(w) == hand_group]


def palm_indices(weights_per_vertex, hand_group,
                 floor=PALM_WEIGHT_FLOOR):
    """THE FIX. Any `{side}Hand` weight at or above `floor`.

    Not dominance. See `PALM_WEIGHT_FLOOR` for why 0.10, and
    `palm_extent_sweep()` for the sensitivity that is reported with
    every measurement rather than argued about once here.
    """
    return [i for i, w in enumerate(weights_per_vertex)
            if w.get(hand_group, 0.0) >= floor]


def palm_frame(prox_heads, prox_tails, wrist_point,
               index_head, little_head):
    """The hand spec's F/S/N frame and the knuckle centroid.

    F is the mean finger-pointing direction, S the index->little
    spread direction with F removed, N their cross product oriented so
    it points AWAY from the wrist. Returns `(F, S, N, centroid)`.
    """
    acc = (0.0, 0.0, 0.0)
    for head, tail in zip(prox_heads, prox_tails):
        acc = add(acc, normalized(sub(tail, head)))
    f = normalized(scale(acc, 1.0 / len(prox_heads)))
    s = sub(little_head, index_head)
    s = normalized(sub(s, scale(f, dot(s, f))))
    n = cross(f, s)
    acc = (0.0, 0.0, 0.0)
    for head in prox_heads:
        acc = add(acc, head)
    centroid = scale(acc, 1.0 / len(prox_heads))
    if dot(sub(wrist_point, centroid), n) < 0:
        n = scale(n, -1.0)
    return f, s, n, centroid


def palm_extent(points, indices, centroid, f, s, n, band=PALM_BAND_M):
    """Outer width and depth across the knuckle slab, in mm.

    Returns `{"n": .., "width_mm": .., "depth_mm": ..,
    "depth_over_width": ..}`. `None` for the measurements means the
    slab was EMPTY -- which after the selector fix is a real finding
    about the mesh, not an artefact of the selector.
    """
    rows = []
    for i in indices:
        d = sub(points[i], centroid)
        if abs(dot(d, f)) <= band:
            rows.append((dot(d, s), dot(d, n)))
    if not rows:
        return {"n": 0, "width_mm": None, "depth_mm": None,
                "depth_over_width": None}
    width = (max(r[0] for r in rows) - min(r[0] for r in rows)) * 1000
    depth = (max(r[1] for r in rows) - min(r[1] for r in rows)) * 1000
    return {"n": len(rows),
            "width_mm": round(width, 4),
            "depth_mm": round(depth, 4),
            "depth_over_width": (round(depth / width, 4)
                                 if width else None)}


#: The floors reported alongside every palm measurement.
PALM_FLOOR_SWEEP = (0.0, 0.05, 0.10, 0.20, 0.50)


def palm_extent_sweep(points, weights_per_vertex, hand_group, centroid,
                      f, s, n, band=PALM_BAND_M,
                      floors=PALM_FLOOR_SWEEP):
    """`palm_extent` at each floor, so the constant is auditable.

    A measurement that moves sharply between 0.05 and 0.20 is a
    measurement whose value was chosen by `PALM_WEIGHT_FLOOR` rather
    than by the mesh, and the reader can see that here instead of
    taking this module's word for it.
    """
    return {f"{floor:.2f}": dict(
        palm_extent(points, palm_indices(weights_per_vertex, hand_group,
                                         floor),
                    centroid, f, s, n, band),
        selected=len(palm_indices(weights_per_vertex, hand_group, floor)))
        for floor in floors}


# ---------------------------------------------------------------------
# Digits
# ---------------------------------------------------------------------

def digit_profile(points, root, tip, stations=DIGIT_STATIONS,
                  half_slab=DIGIT_HALF_SLAB_M):
    """Radius at each digit station, and the proximal/tip taper."""
    u = normalized(sub(tip, root))
    dlen = length(sub(tip, root))
    rows = []
    for s in stations:
        plane = add(root, scale(u, dlen * s))
        vals = []
        for p in points:
            d = sub(p, plane)
            t = dot(d, u)
            if abs(t) > half_slab:
                continue
            vals.append(length(sub(d, scale(u, t))))
        vals.sort()
        rows.append({
            "s": s, "n": len(vals),
            "p90_mm": (round(nearest_rank(vals, 0.9) * 1000, 4)
                       if vals else None),
            "max_mm": round(vals[-1] * 1000, 4) if vals else None})
    taper = None
    if rows[0]["p90_mm"] and rows[-1]["p90_mm"]:
        taper = round(rows[0]["p90_mm"] / rows[-1]["p90_mm"], 4)
    return {"axis_len_mm": round(dlen * 1000, 4),
            "stations": rows,
            "proximal_over_tip": taper}


# ---------------------------------------------------------------------
# Blender driver -- everything below here needs `bpy`
# ---------------------------------------------------------------------

def _resolve_mesh(name=None):                     # pragma: no cover
    """The mesh to measure, and HOW it was chosen, recorded either way."""
    if name:
        found = bpy.data.objects.get(name)
        if found is None or found.type != "MESH":
            raise SystemExit(f"REFUSED: no mesh object named {name!r}")
        return found, "explicit"
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise SystemExit("REFUSED: no mesh in this file")
    return max(meshes, key=lambda o: len(o.data.vertices)), "largest-mesh"


def _resolve_armature(name=None):                 # pragma: no cover
    if name:
        found = bpy.data.objects.get(name)
        if found is None or found.type != "ARMATURE":
            raise SystemExit(f"REFUSED: no armature named {name!r}")
        return found, "explicit"
    found = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if len(found) != 1:
        raise SystemExit(f"REFUSED: {len(found)} armatures in this file; "
                         "pass --armature")
    return found[0], "sole-armature"


def _weights(mesh):                               # pragma: no cover
    names = {g.index: g.name for g in mesh.vertex_groups}
    return [{names[e.group]: e.weight for e in v.groups if e.group in names}
            for v in mesh.data.vertices]


def measure(mesh, armature, sides=("Left", "Right")):  # pragma: no cover
    """Read the shell. Read-only: nothing here mutates the file."""
    bones = armature.data.bones
    points = [tuple(v.co) for v in mesh.data.vertices]
    weights = _weights(mesh)

    def head(name):
        return tuple(bones[name].head_local)

    def tail(name):
        return tuple(bones[name].tail_local)

    rec = {"half_slab_mm": HALF_SLAB_M * 1000.0,
           "palm_weight_floor": PALM_WEIGHT_FLOOR,
           "palm_band_mm": PALM_BAND_M * 1000.0,
           "stations_monotone": is_monotone_stations(STATIONS),
           "sides": {}}

    for side in sides:
        chain_groups = {f"{side}{suffix}" for suffix in ARM_CHAIN_SUFFIXES}
        root, tip = head(f"{side}UpperArm"), head(f"{side}Hand")
        arm_idx = [i for i, w in enumerate(weights)
                   if dominant_group(w) in chain_groups]
        stations = station_profile([points[i] for i in arm_idx], root, tip)

        prox = [f"{side}{d}Proximal" for d in PALM_PLANE_DIGITS]
        f, s, n, centroid = palm_frame(
            [head(p) for p in prox], [tail(p) for p in prox],
            head(f"{side}Hand"),
            head(f"{side}IndexProximal"), head(f"{side}LittleProximal"))
        hand_group = f"{side}Hand"
        palm = palm_extent(points,
                           palm_indices(weights, hand_group),
                           centroid, f, s, n)
        control = palm_extent(points,
                              dominance_palm_indices(weights, hand_group),
                              centroid, f, s, n)

        digits = {}
        for dname in DIGIT_NAMES:
            segs = [f"{side}{dname}{j}" for j in DIGIT_JOINTS]
            present = [b for b in segs if b in bones]
            if not present:
                digits[dname] = {"present": False}
                continue
            didx = [i for i, w in enumerate(weights)
                    if dominant_group(w) in set(segs)]
            prof = digit_profile([points[i] for i in didx],
                                 head(present[0]), tail(present[-1]))
            prof.update({
                "present": True,
                "bone_total_mm": round(
                    sum(bones[b].length for b in present) * 1000, 4),
                "shell_verts": len(didx)})
            digits[dname] = prof

        rec["sides"][side] = {
            "chain_mm": round(length(sub(tip, root)) * 1000, 4),
            "arm_shell_verts": len(arm_idx),
            "stations": stations,
            "ratios": ratio_table(stations),
            "hand": {
                "hand_bone_mm": round(bones[hand_group].length * 1000, 4),
                "mcp_outer_width_mm": palm["width_mm"],
                "mcp_outer_depth_mm": palm["depth_mm"],
                "mcp_depth_over_width": palm["depth_over_width"],
                "palm_verts_selected": palm["n"],
                # Reported EVERY run: this is the rescued behaviour, and
                # a reader can see for themselves that it is empty.
                "rescued_dominance_control": control,
                "floor_sweep": palm_extent_sweep(
                    points, weights, hand_group, centroid, f, s, n),
                "index_little_mcp_spread_mm": round(
                    length(sub(head(f"{side}IndexProximal"),
                               head(f"{side}LittleProximal"))) * 1000, 4),
                "digits": digits,
            },
        }

    if all(f"{s}UpperArm" in bones for s in ("Left", "Right")):
        rec["joint_separation_mm"] = round(
            length(sub(head("LeftUpperArm"), head("RightUpperArm"))) * 1000, 4)
    return rec


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--avatar-id", required=True,
                    help="recorded in the output; this probe never "
                         "guesses which character it is reading")
    ap.add_argument("--out", type=Path,
                    help="write the JSON here as well as to stdout")
    ap.add_argument("--src", type=Path,
                    help="blend to open; omit to measure the open file")
    ap.add_argument("--mesh-object", default=None)
    ap.add_argument("--armature", default=None)
    args = ap.parse_args(_probe_argv(argv))

    if bpy is None:
        raise SystemExit("REFUSED: this driver needs Blender; the "
                         "measurement functions import without it")
    if args.src:
        bpy.ops.wm.open_mainfile(filepath=str(args.src), load_ui=False)

    mesh, how_mesh = _resolve_mesh(args.mesh_object)
    arm, how_arm = _resolve_armature(args.armature)
    rec = measure(mesh, arm)
    rec.update({
        "probe": "limb_shell_probe",
        "avatar_id": args.avatar_id,
        "source": bpy.data.filepath or (str(args.src) if args.src else ""),
        "read": {
            "mesh_object": mesh.name, "mesh_resolved_by": how_mesh,
            "mesh_vertices": len(mesh.data.vertices),
            "mesh_polygons": len(mesh.data.polygons),
            "armature_object": arm.name, "armature_resolved_by": how_arm,
            "bones": len(arm.data.bones)},
    })
    print(framed_json(JSON_BEGIN, JSON_END, rec))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    # No verdict is turned into an exit code. See the module docstring.


def _probe_argv(argv):                            # pragma: no cover
    if argv is not None:
        return argv
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


if __name__ == "__main__":                        # pragma: no cover
    main()
