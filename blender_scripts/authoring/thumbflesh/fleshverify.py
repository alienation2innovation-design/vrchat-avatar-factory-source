"""Prove the candidate. The comparison `region_freeze` cannot do.

    blender --background --factory-startup --python fleshverify.py -- \
        --base <base.blend> --candidate <cand.blend> --out <freeze.json>

READ-ONLY on both subjects.

WHY THIS EXISTS. `blender_scripts/authoring/motion/region_freeze.py`
returns UNMEASURED for an object whose vertex count changed -- correct
behaviour since its repair, and the whole point of this lane is to add
vertices. `region_freeze` printing PASS on a candidate it never compared
is a defect this repository has already paid for. So the comparison it
declines is made here instead, and it is a STRONGER one than a vertex
count allows:

  * nothing is ever deleted and every new vertex is APPENDED, so base
    index `i` still names the same vertex on the candidate for every
    `i < n_base`. That is what makes an index-for-index comparison legal
    HERE and nowhere else on this mesh.
  * a vertex that did not move can still have its NORMAL turned, because
    a normal is the average of its faces and the rim gains faces. 69
    turned normals at 0.000 mm displacement is a thing that has already
    happened on this rig, so displacement and normals are counted
    separately and neither is allowed to stand in for the other.
  * displacement is graded by LIMB SHARE -- which region owns the vertex
    -- because a field that is zero on one side of a region boundary
    turns frozen normals without moving anything.

WHAT IT ALSO REPORTS, and why each is the lane's own headline.

**THE PAD, PER SEGMENT, AT THE 0.5 FLOOR.** `{side}ThumbDistal` carried
ZERO vertices at that floor on every build in this lineage. The brief
asks for the count per digit segment; this is that table.

**THE PINCH, DRIVEN THROUGH `hand_sweep`.** A privately re-implemented
pose driver disagreed with the shipped one by 29.4 mm on this rig, so
anything reported beside `thumb_pinch_gap_mm` has to go through the
shipped driver. It does: this module calls `thumbpinch`'s OWN
primitives -- `pose_chain`'s inputs from `hand_sweep._pose_digit_table`,
`pad_vertices`, `min_surface_distance`, `cross_digit_intersections` --
and takes its verdict from `thumbpinch.verdict_for` unchanged. It does
not reimplement the gate and it does not touch the 5 mm.

**AND WHY IT DOES NOT SIMPLY RUN `thumbpinch.py`.** Because that script
CRASHES on the first subject in this repository's history that has a
thumb pad. `measure_side`'s last field reads

    (None if refusal != EMPTY_PAD else "...").replace("{side}", side)

and `.replace` binds to the whole conditional, so the moment `refusal`
is None -- which is exactly the moment a pad exists -- it calls
`.replace` on `None` and raises. Every subject that module has ever seen
returned EMPTY_PAD, so the branch was never executed. That file is in
this lane's FORBIDDEN paths and is NOT edited here; the defect is
reported for its owner, and the measurement is taken with the same
module's own functions, which are not affected.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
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

from blender_scripts.authoring.thumb import thumbpinch as tpin  # noqa: E402
from blender_scripts.authoring.thumb import thumbprobe as tp    # noqa: E402
from blender_scripts.authoring.thumbflesh import fleshgeom as fg  # noqa: E402
from factory.motion import digit_axis as da                     # noqa: E402
from factory.motion import pinchboards                          # noqa: E402

_T0 = time.time()
SIDES = ("Left", "Right")
JOINTS = ("Proximal", "Intermediate", "Distal")

#: Which region a dominant vertex group belongs to. The freeze promise
#: the brief names is "the arm, head, torso, palm and three fingers
#: unmoved", so those are the buckets a displacement is graded into.
#: Anything unmatched lands in `other` and is reported, never dropped:
#: a bucket that silently swallows a group is how a moved region reads
#: as frozen.
REGION_RULES = (
    ("thumb", ("Thumb",)),
    ("finger", ("IndexProximal", "IndexIntermediate", "IndexDistal",
                "MiddleProximal", "MiddleIntermediate", "MiddleDistal",
                "LittleProximal", "LittleIntermediate", "LittleDistal")),
    ("palm", ("Hand",)),
    ("arm", ("Shoulder", "UpperArm", "LowerArm")),
    ("head", ("Head", "Neck", "Eye", "Jaw", "Ear", "Tongue", "Teeth")),
    ("torso", ("Hips", "Spine", "Chest", "UpperChest", "Breast")),
    ("leg", ("UpperLeg", "LowerLeg", "Foot", "Toe")),
    ("tail", ("Tail",)),
)


def _stage(msg):                                  # pragma: no cover
    print("[%8.2fs] %s" % (time.time() - _T0, msg), flush=True)


def region_of(group_name):
    """Bucket a vertex group. Pure; the unit test drives it."""
    if not group_name:
        return "unweighted"
    for region, needles in REGION_RULES:
        for nd in needles:
            if nd in group_name:
                return region
    return "other"


def _open(path):                                  # pragma: no cover
    bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
    ob = tp.resolve("MESH")
    arm = tp.resolve("ARMATURE")
    return ob, arm


def snapshot(path):                               # pragma: no cover
    """Everything the freeze needs from one subject, read once."""
    ob, arm = _open(path)
    me = ob.data
    me.calc_normals_split() if hasattr(me, "calc_normals_split") else None
    keys = me.shape_keys
    snap = {
        "path": path,
        "vertices": len(me.vertices),
        "co": [tuple(v.co) for v in me.vertices],
        "normal": [tuple(v.normal) for v in me.vertices],
        "block_names": (list(keys.key_blocks.keys()) if keys else []),
        "basis": ([tuple(d.co) for d in keys.key_blocks[
            list(keys.key_blocks.keys())[0]].data] if keys else []),
        "weights": tp.vertex_weights(ob),
        "bones": {b.name: (tuple(b.head_local), tuple(b.tail_local))
                  for b in arm.data.bones},
    }
    return snap


def pad_census(path):                             # pragma: no cover
    """Vertices per digit segment at the 0.5 pad weight floor.

    The floor is `thumbprobe.PAD_WEIGHT_FLOOR`, imported and never
    restated, so this table and ruling 5's instrument cannot drift.
    """
    ob, arm = _open(path)
    weights = tp.vertex_weights(ob)
    rows = {}
    for side in SIDES:
        for digit in ("Thumb", "Index", "Middle", "Little"):
            for joint in JOINTS:
                name = "%s%s%s" % (side, digit, joint)
                n = sum(1 for w in weights
                        if w.get(name, 0.0) >= tp.PAD_WEIGHT_FLOOR)
                rows[name] = n
    return {"weight_floor": tp.PAD_WEIGHT_FLOOR, "per_segment": rows}


def pinch(path):                                  # pragma: no cover
    """`thumbpinch`'s own measurement, at the SHIPPED table scale 1.0.

    Reproduces `thumbpinch.measure_side` up to -- and not including --
    the line that crashes when a pad exists. Every number comes from
    that module's functions and the verdict from its `verdict_for`.
    """
    from blender_scripts.authoring.motion import common as motion_common
    from blender_scripts.authoring.motion import hand_sweep as hs

    ob, arm = _open(path)
    bones = arm.data.bones
    weights = tp.vertex_weights(ob)
    anatomy = motion_common.Anatomy.load("lord-zyvrax", REPO_ROOT)
    spec = pinchboards.resolve_probe("pinch")

    rows = []
    for side in SIDES:
        _, _, n_axis, _ = tp.palm_frame_of(bones, side)
        chosen = tp.choose_pads(ob, weights, bones, side, n_axis)
        pad_choice = chosen["chosen"] or {"thumb": "plus_n",
                                          "index": "plus_n"}
        hs._clear(arm)
        index_bend = hs.measure_bend(anatomy, arm, side, "Index")
        hs._clear(arm)
        thumb_bend = hs.measure_bend_toward(
            anatomy, arm, side, "Thumb", hs._tip_bone(anatomy, side, "Index"))
        hs._clear(arm)
        bpy.context.view_layer.update()

        hs._pose_digit_table(anatomy, arm, side, "Thumb",
                             spec["curl"]["thumb"], thumb_bend)
        hs._pose_digit_table(anatomy, arm, side, "Index",
                             spec["curl"]["finger"], index_bend)
        bpy.context.view_layer.update()

        tail_t = arm.matrix_world @ arm.pose.bones["%sThumbDistal" % side].tail
        tail_i = arm.matrix_world @ arm.pose.bones["%sIndexDistal" % side].tail
        bone_tail_gap = (tail_t - tail_i).length * 1000.0

        dg = bpy.context.evaluated_depsgraph_get()
        evaluated = ob.evaluated_get(dg).to_mesh()

        def pads(digit, want_plus):
            b = bones["%s%sDistal" % (side, digit)]
            head = tuple(b.head_local)
            u = da.unit(da.sub(tuple(b.tail_local), head))
            return tpin.pad_vertices(evaluated, weights,
                                     "%s%sDistal" % (side, digit),
                                     head, u, n_axis, want_plus)

        t_ids = pads("Thumb", pad_choice["thumb"] == "plus_n")
        i_ids = pads("Index", pad_choice["index"] == "plus_n")
        gap = tpin.min_surface_distance(evaluated, t_ids, i_ids)
        inter = tpin.cross_digit_intersections(evaluated, t_ids, i_ids)
        signed = None if gap is None else (-gap if (inter or 0) > 0 else gap)
        verdict, refusal = tpin.verdict_for(len(t_ids), len(i_ids),
                                            signed, inter)
        ob.evaluated_get(dg).to_mesh_clear()
        hs._clear(arm)
        bpy.context.view_layer.update()

        rows.append({
            "side": side,
            "table_scale": 1.0,
            "pad_side_chosen": pad_choice,
            "bone_tail_gap_mm": round(bone_tail_gap, 4),
            "pad_population": {"thumb": len(t_ids), "index": len(i_ids),
                               "weight_floor": tp.PAD_WEIGHT_FLOOR},
            "pad_gap_mm": None if signed is None else round(signed, 4),
            "distal_cross_digit_self_intersections": inter,
            "limit_mm": tpin.PINCH_LIMIT_MM,
            "verdict": verdict,
            "refusal": refusal,
        })
    return {"limit_mm": tpin.PINCH_LIMIT_MM,
            "limit_source": ("Gary's ruling 5. Quoted, never scaled. "
                             "This module does not own it."),
            "driver": ("blender_scripts/authoring/motion/hand_sweep.py, "
                       "via thumbpinch's own pad and distance "
                       "functions and its verdict_for"),
            "rows": rows}


def freeze(base, cand):                           # pragma: no cover
    n_base = base["vertices"]
    if cand["vertices"] < n_base:
        raise SystemExit("REFUSED: the candidate has FEWER vertices than "
                         "the base; indices no longer correspond")
    buckets = {}
    worst_overall = 0.0
    moved_ids = []
    turned_at_zero = []
    for i in range(n_base):
        d = da.length(da.sub(base["co"][i], cand["co"][i])) * 1e3
        w = base["weights"][i]
        g = max(w.items(), key=lambda kv: kv[1])[0] if w else ""
        r = region_of(g)
        b = buckets.setdefault(r, {"vertices": 0, "moved": 0,
                                   "worst_mm": 0.0, "sum_mm": 0.0})
        b["vertices"] += 1
        if d > 1e-6:
            b["moved"] += 1
            b["sum_mm"] += d
            b["worst_mm"] = max(b["worst_mm"], d)
            worst_overall = max(worst_overall, d)
            moved_ids.append((i, round(d, 6), g))
        else:
            nd = da.length(da.sub(base["normal"][i], cand["normal"][i]))
            if nd > 1e-6:
                turned_at_zero.append((i, round(nd, 8), g))
    for b in buckets.values():
        b["worst_mm"] = round(b["worst_mm"], 6)
        b["mean_move_mm"] = round(b["sum_mm"] / b["moved"], 6) if b["moved"] else 0.0
        b.pop("sum_mm")

    total_move = sum(m[1] for m in moved_ids)
    limb_share = {}
    if total_move > 0:
        acc = {}
        for _i, d, g in moved_ids:
            acc[region_of(g)] = acc.get(region_of(g), 0.0) + d
        limb_share = {k: round(v / total_move, 6) for k, v in acc.items()}

    return {
        "base_vertices": n_base,
        "candidate_vertices": cand["vertices"],
        "vertices_added": cand["vertices"] - n_base,
        "why_region_freeze_cannot_do_this": (
            "region_freeze returns UNMEASURED when the vertex count "
            "changes, which is correct since its repair and is exactly "
            "this lane's situation. Nothing is deleted here and every "
            "new vertex is appended, so base index i names the same "
            "vertex on both subjects for i < base_vertices."),
        "base_vertices_that_moved": len(moved_ids),
        "worst_move_mm": round(worst_overall, 6),
        "by_region": buckets,
        "limb_share_of_total_displacement": limb_share,
        "moved_vertices": sorted(moved_ids, key=lambda r: -r[1]),
        "normals_turned_at_zero_displacement": len(turned_at_zero),
        "normals_turned_rows": sorted(turned_at_zero,
                                      key=lambda r: -r[1])[:64],
        "normals_note": (
            "a vertex normal is the average of its faces, so a rim "
            "vertex that gains faces turns without moving. 69 turned "
            "normals at 0.000 mm is a thing that has already happened "
            "on this rig; counting them separately is how a shading "
            "change is told from a geometry change."),
        "shape_key_blocks_base": len(base["block_names"]),
        "shape_key_blocks_candidate": len(cand["block_names"]),
        "shape_key_names_identical": base["block_names"] == cand["block_names"],
        "base_mesh_vs_basis_worst_mm": round(max(
            (da.length(da.sub(cand["basis"][i], cand["co"][i])) * 1e3
             for i in range(cand["vertices"])), default=0.0), 9),
        "bones_changed": sorted(
            n for n in base["bones"]
            if base["bones"][n] != cand["bones"].get(n)),
        "bone_count_base": len(base["bones"]),
        "bone_count_candidate": len(cand["bones"]),
    }


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--out", required=True)
    rest = argv
    if rest is None:
        rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(rest)

    _stage("snapshot base")
    base = snapshot(args.base)
    _stage("snapshot candidate")
    cand = snapshot(args.candidate)
    _stage("freeze")
    fr = freeze(base, cand)
    _stage("pad census base")
    pad_base = pad_census(args.base)
    _stage("pad census candidate")
    pad_cand = pad_census(args.candidate)
    _stage("pinch candidate")
    pinch_cand = pinch(args.candidate)

    rec = {
        "schema": "af-thumb-flesh-freeze/1",
        "base": args.base,
        "candidate": args.candidate,
        "freeze": fr,
        "pad_census_base": pad_base,
        "pad_census_candidate": pad_cand,
        "pinch_candidate": pinch_cand,
        "not_a_sign_off": ("Gary is the visual gate. Nothing here is an "
                           "aesthetic verdict and nothing here promotes."),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    _stage("FLESH_VERIFY_OK")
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
