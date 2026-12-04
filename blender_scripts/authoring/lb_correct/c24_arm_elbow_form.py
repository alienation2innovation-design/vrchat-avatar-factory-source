"""Move the arm's VISIBLE elbow onto the skeleton's elbow.

    blender --background --python .../c24_arm_elbow_form.py -- \
        --blend <in.blend> --out <out.blend> --report <report.json>

THE DEFECT, MEASURED TWICE BY METHODS THAT SHARE NOTHING
(`docs/r14/evidence/z27-arm-proportion/`). On the promoted master the
elbow BONE sits at `elbow_fraction` **0.55**, which is the contract
target and a PASS. The SURFACE does not:

  * by weight dominance, the UpperArm/LowerArm boundary sits ~70 mm
    proximal to the joint -- a visible upper arm of 266.67 mm against a
    314.66 mm bone, and a visible forearm of 353.52 mm against 257.45;
  * by geometry alone, with no weights involved, the radius peaks at the
    deltoid (94.76 mm) falls to ~44 mm by t=0.425 and then runs FLAT to
    the wrist. There is no elbow narrowing at t=0.55, or anywhere.

Both land on a visible fraction near **0.43** against a skeletal 0.55.
`c12` moved the elbow bone and `c13` lengthened the chain; the shell was
never resculpted to follow, and `c16_arm_silhouette` only scaled radii.

WHAT THIS WRITER DOES. One thing: a piecewise-linear **axial remap** of
the arm shell that carries the measured visible transition onto the bone
elbow. Knots are `(0,0) -> (hold,hold) -> (visible,target) -> (1,1)`,
so the shoulder and the wrist are fixed points and the deltoid below
`hold` does not move at all.

WHAT IT DELIBERATELY DOES NOT DO:

  * **no bone is touched.** `elbow_fraction` is already correct and
    moving it would break a passing gate to chase a shell defect;
  * **no radius is scaled.** Displacement is purely along the limb axis,
    so shoulder width, arm thickness and the hand are untouched by
    construction rather than by a promise;
  * **no weights are edited.** Gary's rule, and right: repainting
    weights to disguise a rest-form defect would leave the rest pose
    exactly as wrong as it is now;
  * **the chain is not shortened.** 572.115 mm stays. Shortening the
    whole arm was measured on `6.0.0-armredesign` and leaves the same
    0.425 visible fraction, so it is not the fix.

BOTH ENDPOINTS ARE DERIVED, NOT TYPED IN. The writer measures the
visible transition on the file in front of it, the same way the probe
did, and reads the bone elbow from the armature. Hard-coding 0.43 would
make this script true only for one blend.

SHAPE KEYS. The displacement is computed once per vertex from the BASE
position and added to the base and to every one of the 62 key blocks, so
each block's delta from the base is preserved exactly. Warping each
block independently would smear the expressions.
"""
import argparse
import hashlib
import json
import pathlib
import sys

import bpy                                        # noqa: F401
from mathutils import Vector                      # noqa: F401

HERE = pathlib.Path(__file__).resolve()
REPO_ROOT = HERE.parents[3]
for extra in (str(REPO_ROOT), str(HERE.parent)):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import c16_arm_silhouette as c16                  # noqa: E402
from blender_scripts.authoring import stage_report  # noqa: E402
from factory.supervisor.blendwriter import BlendWriter  # noqa: E402

ARM_SUFFIXES = ("UpperArm", "LowerArm")

#: Below this limb parameter nothing moves. The deltoid and the shoulder
#: cap are established anatomy and are outside this revision's scope.
DEFAULT_HOLD = 0.18

#: A vertex must carry at least this much combined arm weight before it
#: is displaced at all; between here and +width it blends in. Reused
#: from `c16` so the two writers agree about where the arm ends.
DEFAULT_WEIGHT_THRESHOLD = 0.35
DEFAULT_FALLOFF_WIDTH = 0.15

#: Refuse rather than produce a silently mangled arm.
DEFAULT_MAX_MOVE_MM = 90.0


def _sub(a, b):
    return [a[i] - b[i] for i in range(3)]


def _dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def _norm(a):
    return _dot(a, a) ** 0.5


def piecewise(t, hold, visible, target):
    """Monotone map with (0,0), (hold,hold), (visible,target), (1,1)."""
    if t <= hold:
        return t
    if t <= visible:
        return hold + (t - hold) * (target - hold) / (visible - hold)
    return target + (t - visible) * (1.0 - target) / (1.0 - visible)


def _groups(obj, side):
    names = {f"{side}{s}" for s in ARM_SUFFIXES}
    return {g.index for g in obj.vertex_groups if g.name in names}


def _weight(vertex, indices):
    return sum(g.weight for g in vertex.groups if g.group in indices)


def measure_visible_transition(obj, armature, side):
    """Where the shell's upper arm stops, as the probe measures it.

    The UpperArm-dominant vertices' furthest reach along the limb axis,
    as a fraction of the shoulder-to-wrist chain. Derived here so the
    correction and the diagnosis cannot drift apart.
    """
    bones = armature.data.bones
    shoulder = tuple(bones[f"{side}UpperArm"].head_local)
    wrist = tuple(bones[f"{side}Hand"].head_local)
    axis = _sub(wrist, shoulder)
    chain = _norm(axis)
    unit = [c / chain for c in axis]

    upper = {g.index for g in obj.vertex_groups
             if g.name == f"{side}UpperArm"}
    lower = {g.index for g in obj.vertex_groups
             if g.name == f"{side}LowerArm"}
    best = None
    for v in obj.data.vertices:
        wu, wl = _weight(v, upper), _weight(v, lower)
        if wu <= 0.0 or wu < wl:
            continue
        along = _dot(_sub(tuple(v.co), shoulder), unit)
        if best is None or along > best:
            best = along
    if best is None:
        raise SystemExit(f"REFUSED: no {side}UpperArm-dominant vertices")
    return {"chain_mm": chain * 1000.0,
            "upper_surface_end_mm": best * 1000.0,
            "visible_fraction": best / chain}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--hold", type=float, default=DEFAULT_HOLD)
    ap.add_argument("--max-move-mm", type=float,
                    default=DEFAULT_MAX_MOVE_MM)
    argv = (sys.argv[sys.argv.index("--") + 1:]
            if "--" in sys.argv else [])
    args = ap.parse_args(argv)

    bpy.ops.wm.open_mainfile(filepath=args.blend, load_ui=False)
    obj, _ = c16._resolve_mesh() if hasattr(c16, "_resolve_mesh") else (None, None)
    if obj is None:
        meshes = [o for o in bpy.data.objects if o.type == "MESH"]
        obj = max(meshes, key=lambda o: len(o.data.vertices))
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if len(arms) != 1:
        raise SystemExit(f"REFUSED: {len(arms)} armatures")
    armature = arms[0]
    bones = armature.data.bones

    report = {
        "schema": "af-arm-elbow-form/1",
        "stage": "c24_arm_elbow_form",
        "what": ("axial remap carrying the measured VISIBLE elbow onto "
                 "the skeletal elbow; no bone, radius or weight is "
                 "changed"),
        "source": {"path": args.blend,
                   "sha256": hashlib.sha256(
                       pathlib.Path(args.blend).read_bytes()).hexdigest()},
        "params": {"hold": args.hold,
                   "weight_threshold": DEFAULT_WEIGHT_THRESHOLD,
                   "falloff_width": DEFAULT_FALLOFF_WIDTH,
                   "max_move_mm": args.max_move_mm},
        "sides": {},
        "deliberately_not_done": [
            "no bone is moved; elbow_fraction stays at its measured value",
            "no radial scaling; shoulder width and arm thickness are "
            "untouched because displacement is purely axial",
            "no vertex weights are edited",
            "the arm chain is not shortened",
            "the hand is excluded; hand-dominant vertices are skipped",
        ],
    }

    base = [tuple(v.co) for v in obj.data.vertices]
    displacement = [[0.0, 0.0, 0.0] for _ in base]

    for side in ("Left", "Right"):
        measured = measure_visible_transition(obj, armature, side)
        shoulder = tuple(bones[f"{side}UpperArm"].head_local)
        elbow = tuple(bones[f"{side}LowerArm"].head_local)
        wrist = tuple(bones[f"{side}Hand"].head_local)
        axis = _sub(wrist, shoulder)
        chain = _norm(axis)
        unit = [c / chain for c in axis]
        target = _norm(_sub(elbow, shoulder)) / chain
        visible = measured["visible_fraction"]

        if not (args.hold < visible < target < 1.0):
            raise SystemExit(
                f"REFUSED: {side} knots are not monotone "
                f"(hold {args.hold}, visible {visible:.4f}, "
                f"target {target:.4f}). The remap would fold the arm.")

        arm_idx = _groups(obj, side)
        hand_idx = {g.index for g in obj.vertex_groups
                    if g.name == f"{side}Hand"}
        moved = 0
        worst = 0.0
        for i, v in enumerate(obj.data.vertices):
            aw = _weight(v, arm_idx)
            if aw <= 0.0:
                continue
            hw = _weight(v, hand_idx) if hand_idx else 0.0
            if hw >= aw:
                continue                       # the hand is not ours
            blend = c16.boundary_falloff(aw, DEFAULT_WEIGHT_THRESHOLD,
                                         DEFAULT_FALLOFF_WIDTH)
            if blend <= 0.0:
                continue
            t = _dot(_sub(base[i], shoulder), unit) / chain
            if t <= 0.0 or t >= 1.0:
                continue
            shift = (piecewise(t, args.hold, visible, target) - t) \
                * chain * blend
            if abs(shift) < 1e-9:
                continue
            for k in range(3):
                displacement[i][k] += unit[k] * shift
            moved += 1
            worst = max(worst, abs(shift) * 1000.0)

        report["sides"][side] = {
            "measured_visible_fraction": round(visible, 5),
            "bone_elbow_fraction": round(target, 5),
            "chain_mm": round(chain * 1000.0, 4),
            "upper_surface_end_mm": round(
                measured["upper_surface_end_mm"], 4),
            "vertices_moved": moved,
            "largest_axial_move_mm": round(worst, 4),
            "knots": [[0, 0], [args.hold, args.hold],
                      [round(visible, 5), round(target, 5)], [1, 1]],
        }
        if worst > args.max_move_mm:
            raise SystemExit(
                f"REFUSED: {side} largest move {worst:.2f}mm exceeds the "
                f"{args.max_move_mm}mm ceiling")

    # -- write base, then every shape key by the SAME displacement -----
    keys = obj.data.shape_keys
    block_names = list(keys.key_blocks.keys()) if keys else []
    for i, v in enumerate(obj.data.vertices):
        d = displacement[i]
        if d == [0.0, 0.0, 0.0]:
            continue
        v.co = Vector((base[i][0] + d[0], base[i][1] + d[1],
                       base[i][2] + d[2]))
    key_moves = 0
    for name in block_names:
        kb = keys.key_blocks[name]
        for i in range(len(kb.data)):
            d = displacement[i]
            if d == [0.0, 0.0, 0.0]:
                continue
            co = kb.data[i].co
            kb.data[i].co = Vector((co[0] + d[0], co[1] + d[1],
                                    co[2] + d[2]))
            key_moves += 1
    report["shape_keys"] = {
        "blocks": len(block_names),
        "point_moves": key_moves,
        "method": ("one displacement per vertex, computed from the BASE "
                   "position and added to the base and to every block, "
                   "so each block's delta from the base is preserved "
                   "exactly"),
    }
    report["total_vertices_moved"] = sum(
        1 for d in displacement if d != [0.0, 0.0, 0.0])

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # THE SANCTIONED WRITE PATH. `BlendWriter` holds the capacity-1
    # Blender lease the DAG has always declared, saves, and files the
    # stage report -- in that order, or it refuses.
    #
    # Both halves were separately forgettable and this module forgot
    # both. It took no lease, so it could have run beside another
    # writer; and it assigned `report["output"]` by hand, which looked
    # equivalent to a stage report and skipped the freshness check that
    # refuses to vouch for a blend the process did not just write. That
    # is the difference between hashing what you produced and describing
    # a file you found.
    with BlendWriter(REPO_ROOT, stage="c24_arm_elbow_form") as writer:
        report["output"] = writer.save(out)
        report["stage_report"] = writer.saved[-1]["stage_report"]
    rp = pathlib.Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                  encoding="utf-8", newline="\n")
    sys.stderr.write(f"c24 wrote {out}\n")


if __name__ == "__main__":
    main()
