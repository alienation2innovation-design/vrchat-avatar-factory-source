"""STEP 6: the pinch, measured on SURFACES and not on two bone tails.

    blender --background --factory-startup --python thumbpinch.py -- \
        --blend <in.blend> --out <pinch.json> [--scales 0.2,0.4,...]

READ-ONLY. It opens a .blend, poses in memory, evaluates the depsgraph,
measures, and restores the rest pose. It never saves.

THE INSTRUMENT `docs/r14/ZYVRAX-THUMB-PREP.md` SECTION 5 SPECIFIES, AND
WHY THE ONE IN THE TREE IS NOT IT.

`thumb_pinch_gap_mm` -- the fact carrying Gary's ruling-5 <= 5 mm -- is
produced by `lb_correct/c17_pinch_sweep.py` as the distance between two
BONE TAILS. That was verified by AST: none of `tip_world`, `tip_bone`
or `gap_mm` touches the mesh. A bone-tail gap of 0 mm is compatible
with pads that interpenetrate deeply AND with pads still 8 mm apart,
because each distal tail sits somewhere inside its own fingertip flesh
and nothing measures how far. Generation `9fae9b36c7b0` scored
**1.2773 mm PASS** on it and was rolled back 62 minutes later with the
digits inside one another.

So this measures four things in the same pose, and reports all four:

  bone_tail_gap_mm    the shipped fact, reproduced, so the two numbers
                      can be compared rather than swapped silently
  pad_gap_mm          minimum vertex-to-surface distance between the
                      thumb's palmar pad and the Index's, SIGNED --
                      negative when they interpenetrate, which a
                      distance between two points cannot express
  distal_cross_digit_self_intersections
                      pads that pass THROUGH each other measure a small
                      gap; the gate is the pair, never the gap alone
  pad_population      how many vertices each pad actually has

THE FOURTH ONE IS WHY THIS FILE MATTERS ON THIS SUBJECT. Measured by
`thumbprobe`, `{side}ThumbDistal` carries **ZERO** vertices at the
prep document's 0.5 weight floor, on every build in this lineage
including the 49.34 mm one, and `thumbflesh` finds no mesh within
40 mm of the thumb's own axis past 61.6 mm of a 112.0 mm chain. There
is no thumb pad to measure. This instrument therefore returns
**UNMEASURABLE / EMPTY_PAD**, not a pass and not a small number.

ABSENCE FAILS; IT DOES NOT PASS. That is the same rule
`rigweights.Unmeasurable` already encodes and the same rule
`deformharness.resolve_floor` already applies to `axilla_gap_mm`. A
pinch instrument that returned `inf` -- or worse, that quietly fell
back to the bone tails -- would let a hand with no thumb certify on a
row that says the pads meet.

BLENDER EXITS 0 ON AN UNCAUGHT EXCEPTION, measured on this pin. This
module exits through `os._exit` and its caller passes `--expect-output`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

try:                                              # pragma: no cover
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
except ImportError:                               # pragma: no cover
    bpy = Vector = BVHTree = None

from blender_scripts.authoring.thumb import thumbprobe as tp  # noqa: E402
from factory.motion import digit_axis as da                   # noqa: E402
from factory.motion import pinchboards                        # noqa: E402

SIDES = ("Left", "Right")
JOINTS = ("Proximal", "Intermediate", "Distal")

#: Gary's ruling 5. Quoted, never scaled from here. The boundary is
#: swept to a tenth of a micron elsewhere in the tree: 5.0000 passes and
#: 5.0001 fails, and there is no waiver.
PINCH_LIMIT_MM = 5.0

#: Verdicts. `UNMEASURABLE` is deliberately distinct from `FAIL`: one
#: says the hand cannot pinch, the other says nobody can tell, and a
#: reader who cannot separate them will read silence as success.
PASS = "PASS"
FAIL = "FAIL"
UNMEASURABLE = "UNMEASURABLE"

EMPTY_PAD = "EMPTY_PAD"


def verdict_for(thumb_pad_n, index_pad_n, gap_mm, intersections,
                limit_mm=PINCH_LIMIT_MM):
    """The whole judgement, as a pure function of four measurements.

    Kept out of the Blender path deliberately, so the rule that matters
    most here can be driven by a host-side test with no lease:

      ABSENCE FAILS; IT DOES NOT PASS. An empty pad returns
      UNMEASURABLE, never PASS and never FAIL -- "this hand cannot
      pinch" and "nobody can tell whether this hand pinches" are
      different sentences, and a reader who cannot separate them will
      read silence as success. `rigweights.Unmeasurable` encodes the
      same rule for a floor that cannot be derived.

      INTERPENETRATION IS A REFUSAL, NOT A SMALL NUMBER. Pads that pass
      through each other measure a tiny gap. Generation `9fae9b36c7b0`
      scored 1.2773 mm and was rolled back 62 minutes later with the
      digits inside one another, so the gap is never read without its
      companion count.

    Returns `(verdict, refusal)`.
    """
    if not thumb_pad_n or not index_pad_n:
        return UNMEASURABLE, EMPTY_PAD
    if gap_mm is None:
        return UNMEASURABLE, EMPTY_PAD
    if (intersections or 0) > 0:
        return FAIL, None
    return (PASS if gap_mm <= limit_mm else FAIL), None


def clear_pose(armature):                         # pragma: no cover
    for pb in armature.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()


def elected_local_axis(bones, side, digit, target_bone):  # pragma: no cover
    """Which local cardinal this digit's declared hinge now IS.

    After `thumbaxis` the declared axis and the nearest local cardinal
    agree to ~3e-05 degrees, so naming the cardinal is exact rather
    than a quantisation. `cardinal_error_deg` is returned beside it so
    a caller can see how much was thrown away -- on the unrolled rig
    that is 11.263948 degrees and the name would be a lie.
    """
    digit_rest = tp.digit_rest(bones, side, digit)
    target = tuple(bones[target_bone].tail_local)
    elected = da.elect_closing_axis(digit_rest, target, normal=None)
    rows = [tp.roll_analysis(b, elected.axis) for b in digit_rest.bones]
    return elected, rows


def pose_chain(armature, side, digit, cardinal, sign, table, scale):
    """Drive one digit exactly the way `hand_sweep._pose_digit_table`
    does: an ABSOLUTE Euler angle on ONE local axis of every bone in the
    chain, same axis and same sign at every joint.

    `scale` multiplies the whole table. It is NOT a tuning knob on a
    threshold -- the threshold is 5.0 mm and untouched -- it is the
    amplitude of the stimulus, and sweeping it is how this lane
    distinguishes "cannot reach" from "over-driven past the target".
    """
    index = "XYZ".index(cardinal)
    for joint in JOINTS:
        pb = armature.pose.bones.get(f"{side}{digit}{joint}")
        if pb is None:
            continue
        pb.rotation_mode = "XYZ"
        euler = [0.0, 0.0, 0.0]
        euler[index] = math.radians(float(table[joint]) * scale) * sign
        pb.rotation_euler = euler


def pad_vertices(evaluated, weights, name, head, u, n_axis, want_plus):
    """The palmar pad of one distal bone, on the EVALUATED mesh.

    The weight floor and the two conditions are the prep document's;
    which half is palmar was settled by measurement in `thumbprobe` and
    is passed in here rather than re-decided, so the two instruments
    cannot drift apart on it.
    """
    out = []
    for i, w in enumerate(weights):
        if w.get(name, 0.0) < tp.PAD_WEIGHT_FLOOR:
            continue
        co = tuple(evaluated.vertices[i].co)
        d = da.sub(co, head)
        off = da.sub(d, da.scale(u, da.dot(d, u)))
        if (da.dot(off, n_axis) >= 0.0) == want_plus:
            out.append(i)
    return out


def min_surface_distance(evaluated, a_ids, b_ids):  # pragma: no cover
    """Minimum distance from every vertex of A to the SURFACE of B.

    A vertex-to-vertex minimum would report the distance between two
    samples of two surfaces, which overstates the gap by up to an edge
    length on each side. `BVHTree.find_nearest` asks the actual
    triangles, which is what `snap_to_surface` in the retopo lane
    already uses and what "vertex-to-surface" in the prep document
    names.
    """
    if not a_ids or not b_ids:
        return None
    keep = set(b_ids)
    verts, tris = [], []
    remap = {}
    for poly in evaluated.polygons:
        vs = list(poly.vertices)
        if not any(v in keep for v in vs):
            continue
        idx = []
        for v in vs:
            if v not in remap:
                remap[v] = len(verts)
                verts.append(Vector(evaluated.vertices[v].co))
            idx.append(remap[v])
        for k in range(1, len(idx) - 1):
            tris.append((idx[0], idx[k], idx[k + 1]))
    if not tris:
        return None
    tree = BVHTree.FromPolygons(verts, tris, all_triangles=True)
    best = None
    for i in a_ids:
        loc, _, _, dist = tree.find_nearest(Vector(evaluated.vertices[i].co))
        if loc is None:
            continue
        if best is None or dist < best:
            best = dist
    return None if best is None else best * 1000.0


def cross_digit_intersections(evaluated, a_ids, b_ids, eps_mm=0.0):
    """How many of A's vertices lie INSIDE B's surface.

    Ray-cast along +X and count crossings; odd means inside. This is
    the companion the gap must never be read without: pads that pass
    through each other measure a small gap and a build that scored
    1.2773 mm PASS on the tail number was rolled back for exactly that.
    """
    if not a_ids or not b_ids:
        return None
    keep = set(b_ids)
    verts, tris, remap = [], [], {}
    for poly in evaluated.polygons:
        vs = list(poly.vertices)
        if not any(v in keep for v in vs):
            continue
        idx = []
        for v in vs:
            if v not in remap:
                remap[v] = len(verts)
                verts.append(Vector(evaluated.vertices[v].co))
            idx.append(remap[v])
        for k in range(1, len(idx) - 1):
            tris.append((idx[0], idx[k], idx[k + 1]))
    if not tris:
        return None
    tree = BVHTree.FromPolygons(verts, tris, all_triangles=True)
    inside = 0
    for i in a_ids:
        origin = Vector(evaluated.vertices[i].co)
        direction = Vector((1.0, 0.0, 0.0))
        hits, p = 0, origin
        for _ in range(32):
            loc, _, _, _ = tree.ray_cast(p, direction)
            if loc is None:
                break
            hits += 1
            p = loc + direction * 1.0e-6
        if hits % 2 == 1:
            inside += 1
    return inside


def measure_side(obj, armature, side, scale, pad_choice,
                 anatomy):                        # pragma: no cover
    """One pose, four facts.

    THE DRIVER IS `hand_sweep`'s, NOT A SECOND ONE. The thumb's axis
    comes from `measure_bend_toward` and the Index's from
    `measure_bend`, exactly as `blender_scripts/qa/
    thumb_pinch_geometry_probe.py` elects them, and the pose is written
    by `_pose_digit_table`. That is deliberate: `bone_tail_gap_mm` here
    has to reproduce the SHIPPED fact at `scale = 1.0`, or the pad
    number beside it is being compared against something nobody else
    measures. A private re-implementation of the driver disagreed with
    the shipped one by 29.4 mm on this rig before this was fixed, and
    the disagreement was entirely in the finger's elected sign.
    """
    from blender_scripts.authoring.motion import hand_sweep as hs

    bones = armature.data.bones
    spec = pinchboards.resolve_probe("pinch")
    _, _, n, _ = tp.palm_frame_of(bones, side)
    _, thumb_rows = elected_local_axis(bones, side, "Thumb",
                                       f"{side}IndexDistal")

    hs._clear(armature)
    index_bend = hs.measure_bend(anatomy, armature, side, "Index")
    hs._clear(armature)
    thumb_bend = hs.measure_bend_toward(
        anatomy, armature, side, "Thumb",
        hs._tip_bone(anatomy, side, "Index"))
    hs._clear(armature)
    bpy.context.view_layer.update()

    scaled = {k: v * scale for k, v in spec["curl"]["thumb"].items()}
    hs._pose_digit_table(anatomy, armature, side, "Thumb", scaled,
                         thumb_bend)
    hs._pose_digit_table(anatomy, armature, side, "Index",
                         spec["curl"]["finger"], index_bend)
    bpy.context.view_layer.update()
    tcard = f"{'+' if thumb_bend['sign'] > 0 else '-'}{thumb_bend['axis']}"
    icard = f"{'+' if index_bend['sign'] > 0 else '-'}{index_bend['axis']}"

    tail_t = armature.matrix_world @ armature.pose.bones[
        f"{side}ThumbDistal"].tail
    tail_i = armature.matrix_world @ armature.pose.bones[
        f"{side}IndexDistal"].tail
    bone_tail_gap = (tail_t - tail_i).length * 1000.0

    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph).to_mesh()
    weights = tp.vertex_weights(obj)

    def pads(digit, want_plus):
        b = bones[f"{side}{digit}Distal"]
        head = tuple(b.head_local)
        u = da.unit(da.sub(tuple(b.tail_local), head))
        return pad_vertices(evaluated, weights, f"{side}{digit}Distal",
                            head, u, n, want_plus)

    t_ids = pads("Thumb", pad_choice["thumb"] == "plus_n")
    i_ids = pads("Index", pad_choice["index"] == "plus_n")

    gap = min_surface_distance(evaluated, t_ids, i_ids)
    inter = cross_digit_intersections(evaluated, t_ids, i_ids)
    signed = None if gap is None else (-gap if (inter or 0) > 0 else gap)

    obj.evaluated_get(depsgraph).to_mesh_clear()
    hs._clear(armature)
    bpy.context.view_layer.update()

    verdict, refusal = verdict_for(len(t_ids), len(i_ids), signed, inter)

    return {
        "side": side,
        "table_scale": scale,
        "thumb_local_axis": tcard,
        "thumb_cardinal_error_deg": thumb_rows[0]["cardinal_error_deg"],
        "index_local_axis": icard,
        "bone_tail_gap_mm": round(bone_tail_gap, 4),
        "bone_tail_gap_is": ("the SHIPPED fact: two bone tails, no "
                             "vertex consulted. NECESSARY, NOT "
                             "SUFFICIENT."),
        "pad_population": {"thumb": len(t_ids), "index": len(i_ids),
                           "weight_floor": tp.PAD_WEIGHT_FLOOR},
        "pad_gap_mm": None if signed is None else round(signed, 4),
        "distal_cross_digit_self_intersections": inter,
        "limit_mm": PINCH_LIMIT_MM,
        "verdict": verdict,
        "refusal": refusal,
        # `.replace` USED TO BIND TO THE WHOLE CONDITIONAL. Written as
        #     (None if refusal != EMPTY_PAD else "...").replace(...)
        # it called `.replace` on `None` the instant `refusal` was None --
        # which is exactly the instant a thumb pad EXISTS. Every subject
        # this module had ever seen returned EMPTY_PAD, so the branch had
        # never once executed; `z12-thumb-flesh` produced the first hand
        # in the lineage with a pad and it raised AttributeError.
        # Measured: exit 3 on f2-tight and f1-graft, exit 0 on p1-minimum.
        "why": (
            "{side}ThumbDistal carries ZERO vertices at the 0.5 pad "
            "weight floor, so surface A of Gary's <= 5 mm ruling "
            "does not exist on this mesh. UNMEASURABLE is not a "
            "FAIL and is emphatically not a PASS: nobody can tell "
            "whether this hand pinches, because there is no thumb "
            "pad to bring to the Index."
        ).replace("{side}", side) if refusal == EMPTY_PAD else None,
    }


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scales", default="0.2,0.4,0.6,0.8,1.0,1.2")
    rest = argv
    if rest is None:
        rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(rest)
    scales = [float(x) for x in args.scales.split(",") if x.strip()]

    bpy.ops.wm.open_mainfile(filepath=args.blend, load_ui=False)
    obj = tp.resolve("MESH")
    arm = tp.resolve("ARMATURE")

    weights = tp.vertex_weights(obj)
    choices = {}
    for side in SIDES:
        _, _, n, _ = tp.palm_frame_of(arm.data.bones, side)
        pads = tp.choose_pads(obj, weights, arm.data.bones, side, n)
        choices[side] = pads["chosen"] or {"thumb": "plus_n",
                                           "index": "plus_n"}

    from blender_scripts.authoring.motion import common as motion_common

    anatomy = motion_common.Anatomy.load("lord-zyvrax", REPO_ROOT)
    rows = []
    for scale in scales:
        for side in SIDES:
            rows.append(measure_side(obj, arm, side, scale, choices[side],
                                     anatomy))

    best = {}
    for side in SIDES:
        mine = [r for r in rows if r["side"] == side]
        best[side] = min(mine, key=lambda r: r["bone_tail_gap_mm"])

    rec = {
        "schema": "af-thumb-pinch/1",
        "subject": args.blend,
        "limit_mm": PINCH_LIMIT_MM,
        "limit_source": ("Gary's ruling 5, docs/r14/"
                         "ZYVRAX-RULINGS-BUILD-MODE.md. NO WAIVER, and "
                         "this module may not scale it."),
        "pad_side_chosen": choices,
        "curl_table": pinchboards.PROBE_CURL_TABLES["pinch"],
        "scales": scales,
        "what_the_scale_is": (
            "a multiplier on the SHIPPED pinch curl table, i.e. on the "
            "amplitude of the stimulus. It is not a threshold and no "
            "threshold is touched. Sweeping it separates 'the thumb "
            "cannot reach the target' from 'the thumb is driven past "
            "it', which the single shipped amplitude cannot."),
        "rows": rows,
        "best_by_bone_tail_gap": best,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print("THUMB_PINCH_OK", {s: (best[s]["bone_tail_gap_mm"],
                                 best[s]["verdict"]) for s in SIDES})
    return 0


if __name__ == "__main__":                        # pragma: no cover
    try:
        _rc = main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc)
