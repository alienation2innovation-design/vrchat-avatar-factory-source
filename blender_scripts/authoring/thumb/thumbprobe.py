"""STEP 0 of the thumb: measure the subject before a thing is authored.

    blender --background --factory-startup --python thumbprobe.py -- \
        --blend <in.blend> --out <probe.json> [--avatar lord-zyvrax]

READ-ONLY. It opens a .blend, reads bones and vertices, and writes one
JSON. It never saves and it never poses.

WHY IT EXISTS BESIDE `blender_scripts/qa/thumb_pinch_geometry_probe.py`.
That probe froze the numbers `factory.motion.thumbsolve` needs, and it
is reused unchanged for those. It cannot answer the four questions this
lane is actually gated on:

  1  WHERE IS THE DECLARED AXIS, and can this rig express it? The
     contract declares the opposition axis as a TARGET plus a
     derivation -- aim at `{side}IndexDistal.tail` -- and
     `digit_axis.elect_closing_axis` builds a FREE armature-space
     vector from it. The legacy driver
     (`hand_sweep._pose_digit_table`) can only write ONE local Euler
     axis per bone, so it can only ever drive one of six local
     cardinals. `cardinal_error_deg` per bone is the number that says
     whether those two agree, and it is measured here, not assumed.

  2  WHAT ROLL WOULD MAKE THEM AGREE? A bone's roll rotates its local
     X and Z about its own length and leaves the Y component of any
     armature-space direction alone. So the residual after the best
     possible roll is exactly `asin(|l_y|)` -- the declared axis's
     component ALONG the bone. That is a hard floor on how well this
     rig can be made to express its own contract by rolling, and a
     lane that rolled first and measured after would never see it.

  3  IS THERE SKIN ON THE THUMB? A thumb whose bone rotates through a
     perfect arc while the web does not move passes `deform_checks`
     (every threshold there is a CEILING on badness) and passes
     `poseproof` (which samples bone heads, never a vertex). The
     station census below is what makes that failure visible.

  4  WHERE ARE THE PADS? `thumb_pinch_gap_mm` is a distance between two
     BONE TAILS -- verified by AST in `docs/r14/ZYVRAX-THUMB-PREP.md`
     section 5 -- and a bone-tail gap of 0 mm is compatible with pads
     that interpenetrate deeply AND with pads still 8 mm apart. This
     probe emits the two weighted vertex sets that the real instrument
     measures between.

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
except ImportError:                               # pragma: no cover
    bpy = Vector = None

from factory.motion import digit_axis as da       # noqa: E402

SIDES = ("Left", "Right")
FINGERS = ("Index", "Middle", "Little")
DIGITS = ("Thumb", "Index", "Middle", "Little")
JOINTS = ("Proximal", "Intermediate", "Distal")

#: The pad's weight floor, quoted from `docs/r14/ZYVRAX-THUMB-PREP.md`
#: section 5 rather than re-chosen here. A floor this lane picked for
#: itself would be a floor this lane could tune.
PAD_WEIGHT_FLOOR = 0.5

#: Axial stations along the thumb, as a fraction of the chain length,
#: for the skin census. `1.0` is the tip; past it is the flesh the
#: fingertip lanes measure in a +/-3.5 mm window.
STATIONS = tuple(i / 20.0 for i in range(21))


# ---------------------------------------------------------------------
# Local helpers. Deliberately not imported from the hand or palm lanes:
# those directories are forbidden to this lane, and a three-line weight
# reader is not worth a cross-lane dependency that a reviewer then has
# to reason about.
# ---------------------------------------------------------------------

def resolve(kind, name=None):                     # pragma: no cover
    if name:
        ob = bpy.data.objects.get(name)
        if ob is None or ob.type != kind:
            raise SystemExit(f"REFUSED: no {kind} named {name!r}")
        return ob
    found = [o for o in bpy.data.objects if o.type == kind]
    if not found:
        raise SystemExit(f"REFUSED: no {kind} in this file")
    if kind == "MESH":
        return max(found, key=lambda o: len(o.data.vertices))
    if len(found) != 1:
        raise SystemExit(f"REFUSED: {len(found)} armatures; pass --armature")
    return found[0]


def vertex_weights(mesh):                         # pragma: no cover
    names = {g.index: g.name for g in mesh.vertex_groups}
    return [{names[e.group]: e.weight for e in v.groups if e.group in names}
            for v in mesh.data.vertices]


def bone_rest(bones, name):                       # pragma: no cover
    """`digit_axis.BoneRest` for one Blender bone, in armature space.

    `matrix_local`'s upper-left 3x3 holds the rest frame's COLUMNS, and
    column 1 runs head->tail. Read out column-wise on purpose: reading
    it row-wise transposes the frame, which turns every local axis
    question into a plausible wrong answer.
    """
    b = bones[name]
    m = b.matrix_local
    frame = tuple(tuple(m[r][c] for r in range(3)) for c in range(3))
    return da.BoneRest(name=name, head=tuple(b.head_local),
                       tail=tuple(b.tail_local), frame=frame)


def digit_rest(bones, side, digit):               # pragma: no cover
    chain = [bone_rest(bones, f"{side}{digit}{j}") for j in JOINTS]
    return da.DigitRest(name=f"{side}{digit}", bones=tuple(chain))


def palm_frame_of(bones, side):                   # pragma: no cover
    """F/S/N and the knuckle centroid, in armature space, in metres.

    Reproduces `limb_shell_probe.palm_frame` on the same inputs rather
    than importing it, so this probe stays inside its own lane. The
    orientation rule is that module's and is quoted, not re-chosen: `n`
    is flipped until it points toward the wrist side, which is what
    makes `+N` volar on both hands.
    """
    prox = [bones[f"{side}{d}Proximal"] for d in FINGERS]
    acc = (0.0, 0.0, 0.0)
    for b in prox:
        acc = da.add(acc, da.unit(da.sub(tuple(b.tail_local),
                                         tuple(b.head_local))))
    f = da.unit(da.scale(acc, 1.0 / len(prox)))
    s = da.sub(tuple(bones[f"{side}LittleProximal"].head_local),
               tuple(bones[f"{side}IndexProximal"].head_local))
    s = da.unit(da.sub(s, da.scale(f, da.dot(s, f))))
    n = da.cross(f, s)
    acc = (0.0, 0.0, 0.0)
    for b in prox:
        acc = da.add(acc, tuple(b.head_local))
    centroid = da.scale(acc, 1.0 / len(prox))
    wrist = tuple(bones[f"{side}Hand"].head_local)
    if da.dot(da.sub(wrist, centroid), n) < 0:
        n = da.scale(n, -1.0)
    return f, s, n, centroid


# ---------------------------------------------------------------------
# 1. The declared axis, and whether this rig can express it
# ---------------------------------------------------------------------

def roll_analysis(bone, axis):
    """What a roll can and cannot do to this bone's local axis.

    A roll turns the bone's local X and Z about its own length and
    leaves Y alone, so an armature-space direction's LOCAL Y component
    is a roll invariant. Therefore:

      * the best cardinal alignment any roll can reach is
        `asin(|l_y|)` degrees away from the declared axis, and
      * the roll DELTA that reaches it is the angle that carries the
        local XZ projection onto the nearer of +/-X, +/-Z.

    Both are returned. The floor is the honest half: a lane that rolled
    the bones and then reported the cardinal error it achieved would be
    reporting a number it had no way to improve, without saying so.
    """
    local = da.mat_apply(da.mat_transpose(bone.frame), da.unit(axis))
    lx, ly, lz = local
    planar = math.hypot(lx, lz)
    floor_deg = math.degrees(math.asin(min(1.0, abs(ly))))
    cardinal, sign, error = da._nearest_cardinal(local)

    best = None
    if planar > 1.0e-12:
        phi = math.atan2(lz, lx)          # current angle in the XZ plane
        for target_deg, name, sgn in ((0.0, "X", 1.0), (180.0, "X", -1.0),
                                      (90.0, "Z", 1.0), (270.0, "Z", -1.0)):
            want = math.radians(target_deg)
            # l' = R_Ylocal(-delta) l rotates (lx, lz) by +delta about
            # the local Y, in the sense that carries phi -> phi + delta.
            delta = (want - phi + math.pi) % (2.0 * math.pi) - math.pi
            if best is None or abs(delta) < abs(best[0]):
                best = (delta, name, sgn)
    return {
        "bone": bone.name,
        "axis_local": [round(v, 9) for v in local],
        "nearest_cardinal": f"{'+' if sign > 0 else '-'}{cardinal}",
        "cardinal_error_deg": round(error, 6),
        "roll_invariant_component_along_bone": round(ly, 9),
        "best_reachable_cardinal_error_deg": round(floor_deg, 6),
        "roll_delta_deg": (None if best is None
                           else round(math.degrees(best[0]), 6)),
        "roll_delta_reaches": (None if best is None
                               else f"{'+' if best[2] > 0 else '-'}{best[1]}"),
        "current_roll_deg": round(math.degrees(bone.roll), 6),
        "rolled_roll_deg": (None if best is None else round(
            math.degrees(bone.roll + best[0]), 6)),
    }


def declared_axis(bones, side):                   # pragma: no cover
    """The contract's axis: aim the thumb at `{side}IndexDistal.tail`.

    ONE derivation for CURL and OPPOSE both, which is what
    `docs/r14/ZYVRAX-THUMB-CURL-AXIS.md` settled after finding two
    candidate hinges 56.391 degrees apart. `normal=None` is what selects
    the aim objective; passing a palm normal here would silently produce
    the FINGERS' objective and the basis assertion below is what
    catches that.
    """
    thumb = digit_rest(bones, side, "Thumb")
    target = tuple(bones[f"{side}IndexDistal"].tail_local)
    elected = da.elect_closing_axis(thumb, target, normal=None)
    if elected.basis != "tip-to-target":
        raise SystemExit(
            f"REFUSED: {side} thumb axis came back with basis "
            f"{elected.basis!r}, not 'tip-to-target'. The aim objective "
            f"did not apply, so this is not an opposition axis.")
    return thumb, target, elected


# ---------------------------------------------------------------------
# 2. Is there skin on the thumb?
# ---------------------------------------------------------------------

def thumb_skin_census(mesh, weights, thumb, floor=0.05):  # pragma: no cover
    """Where the thumb's own skin sits along its own chain.

    `s` is the arc-length fraction along the rest chain, so `s = 0` is
    the base, `s = 1` the tip, and `s > 1` is flesh past the last bone
    tail. The brief records 47 L / 64 R shell vertices with ZERO past
    `s = 1.00` on five committed builds; this re-measures it rather
    than inheriting it.
    """
    names = {b.name for b in thumb.bones}
    root = thumb.bones[0].head
    tip = thumb.bones[-1].tail
    axis = da.sub(tip, root)
    span = da.length(axis)
    u = da.unit(axis)

    rows, ids = [], []
    for i, w in enumerate(weights):
        share = sum(v for k, v in w.items() if k in names)
        if share < floor:
            continue
        co = tuple(mesh.data.vertices[i].co)
        d = da.sub(co, root)
        s = da.dot(d, u) / span if span else 0.0
        radial = da.length(da.sub(d, da.scale(u, da.dot(d, u))))
        ids.append(i)
        rows.append({"v": i, "s": round(s, 6),
                     "radial_mm": round(radial * 1000.0, 4),
                     "share": round(share, 6)})
    rows.sort(key=lambda r: r["s"])
    hist = {}
    for r in rows:
        b = min(int(max(r["s"], 0.0) * 20.0), 20)
        hist[b] = hist.get(b, 0) + 1
    return {
        "weight_floor": floor,
        "chain_span_mm": round(span * 1000.0, 4),
        "vertices": len(rows),
        "past_the_tip": sum(1 for r in rows if r["s"] > 1.0),
        "within_3p5mm_of_tip": sum(
            1 for r in rows
            if abs((r["s"] - 1.0) * span * 1000.0) <= 3.5),
        "s_min": rows[0]["s"] if rows else None,
        "s_max": rows[-1]["s"] if rows else None,
        "station_histogram_20": {str(k): hist[k] for k in sorted(hist)},
        "ids": ids,
    }


def pad_set(mesh, weights, bones, side, digit, n_axis):   # pragma: no cover
    """The palmar pad of one distal bone, as vertex ids.

    Two conditions, both from `ZYVRAX-THUMB-PREP.md` section 5: a
    weight of at least `PAD_WEIGHT_FLOOR` on the distal bone, and a
    position on the palmar side of that bone's own axis.

    WHICH SIDE IS PALMAR IS MEASURED, NOT ASSUMED. `palm_frame` flips
    `n` per side until it points toward the wrist, and the prep
    document names the pad side `-N` while `palmshell` calls `+N`
    volar. Rather than pick a sentence to believe, both halves are
    counted and the one whose centroid lies nearer the OTHER digit's
    axis is the pad -- which is the functional definition, since the
    pads are what meet. The choice and both counts are reported.
    """
    name = f"{side}{digit}Distal"
    b = bones[name]
    head = tuple(b.head_local)
    u = da.unit(da.sub(tuple(b.tail_local), head))
    plus, minus = [], []
    for i, w in enumerate(weights):
        if w.get(name, 0.0) < PAD_WEIGHT_FLOOR:
            continue
        co = tuple(mesh.data.vertices[i].co)
        d = da.sub(co, head)
        off = da.sub(d, da.scale(u, da.dot(d, u)))
        (plus if da.dot(off, n_axis) >= 0.0 else minus).append(i)
    return {"bone": name, "plus_n": plus, "minus_n": minus,
            "total": len(plus) + len(minus)}


def centroid_of(mesh, ids):                       # pragma: no cover
    if not ids:
        return None
    acc = (0.0, 0.0, 0.0)
    for i in ids:
        acc = da.add(acc, tuple(mesh.data.vertices[i].co))
    return da.scale(acc, 1.0 / len(ids))


def choose_pads(mesh, weights, bones, side, n_axis):   # pragma: no cover
    thumb = pad_set(mesh, weights, bones, side, "Thumb", n_axis)
    index = pad_set(mesh, weights, bones, side, "Index", n_axis)
    best, best_d = None, None
    for tk in ("plus_n", "minus_n"):
        for ik in ("plus_n", "minus_n"):
            a, b = centroid_of(mesh, thumb[tk]), centroid_of(mesh, index[ik])
            if a is None or b is None:
                continue
            d = da.length(da.sub(a, b))
            if best_d is None or d < best_d:
                best, best_d = (tk, ik), d
    return {
        "thumb": thumb, "index": index,
        "chosen": {"thumb": best[0], "index": best[1]} if best else None,
        "chosen_centroid_gap_mm": (None if best_d is None
                                   else round(best_d * 1000.0, 4)),
        "why": ("the facing halves, chosen by which pair of half-sets "
                "has the nearer centroids. The pads are what meet, so "
                "the functional test picks the side; the prep document "
                "says '-N' and palmshell calls '+N' volar, and this "
                "resolves that by measurement instead of by citation."),
    }


# ---------------------------------------------------------------------
# 3. The whole probe
# ---------------------------------------------------------------------

def probe(mesh, armature):                        # pragma: no cover
    bones = armature.data.bones
    weights = vertex_weights(mesh)
    keys = mesh.data.shape_keys
    out = {
        "schema": "af-thumb-probe/1",
        "mesh": mesh.name,
        "armature": armature.name,
        "vertices": len(mesh.data.vertices),
        "shape_key_blocks": (len(keys.key_blocks) if keys else 0),
        "shape_key_block_names": (list(keys.key_blocks.keys())
                                  if keys else []),
        "bones": len(bones),
        "sides": {},
    }
    for side in SIDES:
        f, s, n, centroid = palm_frame_of(bones, side)
        thumb, target, elected = declared_axis(bones, side)
        index = digit_rest(bones, side, "Index")

        lengths = {d: round(sum(
            bones[f"{side}{d}{j}"].length for j in JOINTS) * 1000.0, 4)
            for d in DIGITS}

        out["sides"][side] = {
            "palm_frame": {"F": [round(c, 9) for c in f],
                           "S": [round(c, 9) for c in s],
                           "N": [round(c, 9) for c in n],
                           "knuckle_centroid": [round(c, 9)
                                                for c in centroid]},
            "digit_total_length_mm": lengths,
            "thumb_over_little": round(lengths["Thumb"] / lengths["Little"], 4),
            "thumb_straightness_deg": round(max(
                (math.degrees(da.angle_between(a.direction, b.direction))
                 for a, b in zip(thumb.bones, thumb.bones[1:])), default=0.0),
                6),
            "declared_axis": {
                "target_bone": f"{side}IndexDistal.tail",
                "target": [round(c, 9) for c in target],
                "derivation": ("digit_axis.elect_closing_axis("
                               "target='{side}IndexDistal.tail', "
                               "normal=None)"),
                "basis": elected.basis,
                "axis": [round(c, 9) for c in elected.axis],
                "angle_deg": round(elected.angle_deg, 6),
                "cardinal": elected.cardinal,
                "sign": elected.sign,
                "cardinal_error_deg": round(elected.cardinal_error_deg, 6),
                "is_a_stored_vector": False,
                "why_not_stored": (
                    "reflect_X(axis_Right) == -axis_Left: a rotation "
                    "axis is a PSEUDO-vector, so a literal vector "
                    "typed once and mirrored drives one thumb across "
                    "the palm and the other away from it."),
            },
            "roll_analysis": [roll_analysis(b, elected.axis)
                              for b in thumb.bones],
            "index_roll_analysis": [
                roll_analysis(b, elected.axis) for b in index.bones],
            "thumb_skin": thumb_skin_census(mesh, weights, thumb),
            "pads": choose_pads(mesh, weights, bones, side, n),
            "thumb_rest": [
                {"bone": b.name,
                 "head": [round(c, 9) for c in b.head],
                 "tail": [round(c, 9) for c in b.tail],
                 "roll_deg": round(math.degrees(b.roll), 6),
                 "length_mm": round(b.length * 1000.0, 4)}
                for b in thumb.bones],
        }
    return out


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mesh", default=None)
    ap.add_argument("--armature", default=None)
    rest = argv
    if rest is None:
        rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(rest)

    bpy.ops.wm.open_mainfile(filepath=args.blend, load_ui=False)
    mesh = resolve("MESH", args.mesh)
    arm = resolve("ARMATURE", args.armature)
    rec = probe(mesh, arm)
    rec["subject"] = args.blend

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print("THUMB_PROBE_OK", rec["vertices"], rec["shape_key_blocks"])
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
