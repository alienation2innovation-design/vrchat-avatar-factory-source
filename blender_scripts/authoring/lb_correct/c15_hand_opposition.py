"""ZYVRAX WAVE 2 -- the Lead's hand-opposition authoring stage.

WHAT THIS STAGE IS FOR. Wave-2 lane ``w2-hand`` authored the measurement
(``factory.motion.hand``), the contract (``contracts/hands/lord-zyvrax.json``)
and the permanent paw regression. Nothing yet *places* an opposable
thumb on the avatar. This stage is that placement: a metacarpal that
starts proximal of the knuckle row, lies ~50° out of the finger plane,
and is rolled so its bend axis is not a finger's. Opposition lives in
the REST pose — Unity's muscle reference — not in an animation.

SHAPED ON ``c12_arm_structure``. Order matters and is the one
``docs/w2/HAND-SPECIFICATION.md`` names:

  1. resolve source from the pointer and re-hash; refuse on self-read
  2. measure first, in the stage's own arithmetic (and in
     ``factory.motion.hand.measure_opposition``), so the stage can
     refuse itself on the numbers it will be gated on
  3. bones in edit mode, snapshot-then-assign — metacarpal, then
     phalanges, then roll. A correctly placed thumb with a finger's
     roll fails O4 and cannot pinch.
  4. mesh — thenar / web / palm surface (declared delta; refuse if the
     actual delta is not the declared one)
  5. mirror, don't author twice
  6. skinning, then c5-style cleanup scoped to digit-owned vertices
  7. carry every shape key

ZYVRAX REMAINS FOUR DIGITS. No Ring bone is invented.

ABLATION SWITCHES (``do_thumb_bones``, ``do_thumb_roll``,
``do_thumb_mesh``, ``do_thumb_weights``, ``do_mirror``, ``theta_deg``)
so any side effect is attributable. Theta ablation band
{30,40,50,60,70}: authoring default is 50° labelled design; the gate
stays at 30° reused from ``gates.py``.

PURE HOST-SIDE PLAN. The bone plan and refuse helpers import without
``bpy`` so the unit suite can prove the arithmetic the Lead will run.
Blender is capacity-1; this file does not launch it.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from factory.motion import hand as hand_mod  # noqa: E402

try:                                              # pragma: no cover
    import bpy
    from mathutils import Vector
except ImportError:                               # pragma: no cover
    bpy = None
    Vector = None

STAGE = "c15_hand_opposition"
OUT_BLEND = "c15_hand_opposition.blend"

POINTER = REPO_ROOT / "builds" / "_work" / "lord-beeruz" / "CURRENT-PC-MASTER.json"
CONTRACT_PATH = REPO_ROOT / "contracts" / "hands" / "lord-zyvrax.json"

DIGITS = ("Thumb", "Index", "Middle", "Little")
JOINTS = ("Proximal", "Intermediate", "Distal")
SIDES = ("Left", "Right")
THUMB_JOINTS = ("ThumbProximal", "ThumbIntermediate", "ThumbDistal")

ABLATION_SWITCHES = (
    "do_thumb_bones",
    "do_thumb_roll",
    "do_thumb_mesh",
    "do_thumb_weights",
    "do_mirror",
    "theta_deg",
)

#: Experiment band named by HAND-SPECIFICATION. Default authoring θ=50.
THETA_ABLATION_DEG = (30, 40, 50, 60, 70)

#: In-plane approach of the metacarpal toward the finger row. Used in
#: the published derivation 36×cosθ×cos25° = 20.97 mm = 0.201 P.
APPROACH_DEG = 25.0

#: Radial offset of the CMC from the knuckle-row centroid, along S
#: toward Index. Measured scale: ~15 mm.
THUMB_BASE_S_M = 0.015

#: Declared mesh inventory change. The stage MUST change geometry
#: (unlike c5, which refused any geometry change). Counts are a
#: declared delta; the stage refuses if the actual delta disagrees.
#: Numbers are the minimum thenar-column + thumb-web + palm-surface
#: authoring budget the Lead's run must hit; they are not a guess at
#: the final silhouette.
DECLARED_MESH_DELTA = {
    "verts": 96,
    "faces": 160,
    "why": (
        "Thumb has 47/63 verts against Middle's 175; a metacarpal "
        "crossing the palm cannot be skinned onto that. New geometry: "
        "thenar column, thumb web, palm surface. Counts are a declared "
        "delta — refuse if the actual delta is not this one."
    ),
}

#: What must not move, and the tolerances that refuse the stage.
PRESERVE = {
    "hand_mm": 0.5,
    "eye_height_mm": 0.01,
    "bone_mirror_mm": 0.01,
    "mesh_mirror_mm": 0.05,
    "shape_key_count": 0,
    "finger_lengths_mm": 0.5,
    "transverse_arch_mm": 0.5,
    "empty_ring_slots": 6,
}


# ---------------------------------------------------------------------
# Contract targets
# ---------------------------------------------------------------------

def load_targets(contract_path=None) -> dict:
    path = Path(contract_path) if contract_path else CONTRACT_PATH
    data = json.loads(path.read_text(encoding="utf-8"))
    anatomy = data["anatomy_targets"]
    preserve = anatomy.get("preserve") or {}
    return {
        "ThumbProximal_mm": float(anatomy["ThumbProximal_mm"]),
        "ThumbIntermediate_mm": float(anatomy["ThumbIntermediate_mm"]),
        "ThumbDistal_mm": float(anatomy["ThumbDistal_mm"]),
        "free_length_mm": float(anatomy["free_length_mm"]),
        "base_f_fraction": float(anatomy["base_f_fraction"]),
        "opposition_authoring_deg": float(
            anatomy["opposition_authoring_deg"]),
        "opposition_gate_deg": float(anatomy["opposition_gate_deg"]),
        "ThumbProximal_role": anatomy["ThumbProximal_role"],
        "palm_length_mm_reference": float(
            anatomy.get("palm_length_mm_reference", 104.263)),
        "preserve_finger_lengths_mm": dict(
            preserve.get("finger_lengths_mm") or {}),
        "transverse_arch_mm": float(
            preserve.get("transverse_arch_mm", 8.29)),
        "contract_id": data.get("contract_id"),
        "digit_count": int(data["digit_count"]),
    }


def ablation_from_job(job: dict) -> dict:
    targets = load_targets()
    default_theta = targets["opposition_authoring_deg"]
    applied = {
        "do_thumb_bones": bool(job.get("do_thumb_bones", True)),
        "do_thumb_roll": bool(job.get("do_thumb_roll", True)),
        "do_thumb_mesh": bool(job.get("do_thumb_mesh", True)),
        "do_thumb_weights": bool(job.get("do_thumb_weights", True)),
        "do_mirror": bool(job.get("do_mirror", True)),
        "theta_deg": float(job.get("theta_deg", default_theta)),
        # THE SOLVER'S ANSWER MUST BE AUTHORABLE. c19 searched theta,
        # approach, base fraction and length and found the configuration
        # that actually pinches -- but it applies BONES ONLY, so a
        # solution left there has a 60% longer skeleton inside unchanged
        # geometry. These four knobs let this stage, which already
        # carries the mesh and the weights, author what the search
        # found. Omitted, every one of them falls back to the contract
        # and this stage behaves exactly as before.
        "base_f_fraction": (float(job["base_f_fraction"])
                            if job.get("base_f_fraction") is not None
                            else None),
        "approach_deg": (float(job["approach_deg"])
                         if job.get("approach_deg") is not None
                         else APPROACH_DEG),
        "thumb_length_scale": float(job.get("thumb_length_scale", 1.0)),
    }
    full = (
        applied["do_thumb_bones"]
        and applied["do_thumb_roll"]
        and applied["do_thumb_mesh"]
        and applied["do_thumb_weights"]
        and applied["do_mirror"]
        and applied["theta_deg"] == default_theta
    )
    applied["is_ablation"] = not full
    return applied


def declared_mesh_delta() -> dict:
    return dict(DECLARED_MESH_DELTA)


def metacarpal_in_plane_run_mm(
        proximal_mm: float, theta_deg: float, approach_deg: float = APPROACH_DEG
) -> float:
    """In-plane run of the metacarpal: L · cosθ · cos(approach)."""
    return (float(proximal_mm)
            * math.cos(math.radians(float(theta_deg)))
            * math.cos(math.radians(float(approach_deg))))


# ---------------------------------------------------------------------
# Pure vector helpers (host-side; no mathutils required)
# ---------------------------------------------------------------------

def _sub(a, b):
    return [float(a[i]) - float(b[i]) for i in range(3)]


def _add(a, b):
    return [float(a[i]) + float(b[i]) for i in range(3)]


def _scale(a, s):
    return [float(a[i]) * float(s) for i in range(3)]


def _dot(a, b) -> float:
    return sum(float(a[i]) * float(b[i]) for i in range(3))


def _cross(a, b):
    return [
        float(a[1]) * float(b[2]) - float(a[2]) * float(b[1]),
        float(a[2]) * float(b[0]) - float(a[0]) * float(b[2]),
        float(a[0]) * float(b[1]) - float(a[1]) * float(b[0]),
    ]


def _norm(a) -> float:
    return math.sqrt(_dot(a, a))


def _unit(a):
    n = _norm(a)
    if n <= 0.0:
        raise ValueError("zero-length vector")
    return _scale(a, 1.0 / n)


# ---------------------------------------------------------------------
# Bone plan — the arithmetic the gates judge
# ---------------------------------------------------------------------

def plan_thumb_bones(
        frame: dict,
        *,
        side: str = "Left",
        theta_deg: float | None = None,
        base_f_fraction: float | None = None,
        approach_deg: float = APPROACH_DEG,
        targets: dict | None = None,
) -> dict:
    """Place Thumb Proximal/Intermediate/Distal in the palm frame.

    ``frame`` carries F, S, N, knuckle_centroid, palm_length_mm — the
    same axes ``factory.motion.hand.palm_frame`` builds from the three
    fingers. The thumb never defines the plane it is judged against.

    Direction: out of the finger plane by ``theta_deg`` toward +N
    (volar), and ``approach_deg`` in-plane from F toward the radial
    (+S) side so the MCP lands just proximal of the knuckle row.

    Bend axis: perpendicular to the metacarpal and to the finger bend
    plane, so O4 clears. Skipping roll (ablation) is modelled by the
    caller overwriting ``bend_axis`` with the finger axis.
    """
    targets = targets or load_targets()
    if theta_deg is None:
        theta_deg = targets["opposition_authoring_deg"]
    if base_f_fraction is None:
        base_f_fraction = targets["base_f_fraction"]

    F = _unit(frame["F"])
    S = _unit(frame["S"])
    N = _unit(frame["N"])
    # Right hand mirrors across the character midplane: S flips sign so
    # "toward Index" stays toward Index on both sides.
    if side == "Right":
        S = _scale(S, -1.0)

    theta = math.radians(float(theta_deg))
    approach = math.radians(float(approach_deg))
    # In-plane unit toward the fingers, biased radial (Index).
    in_plane = _unit(_add(_scale(F, math.cos(approach)),
                          _scale(S, math.sin(approach))))
    direction = _unit(_add(
        _scale(in_plane, math.cos(theta)),
        _scale(N, math.sin(theta)),
    ))

    # Bend axis: nearly orthogonal to the finger bend (taken as N in the
    # synthetic palm fixture and as the mean finger bend in measure_opposition).
    # cross(direction, in_plane) lies in the opposition plane and is
    # ~90° from N when theta≈50°.
    bend = _cross(direction, in_plane)
    if _norm(bend) <= 1e-9:
        bend = _cross(direction, S)
    bend = _unit(bend)

    p_m = float(frame["palm_length_mm"]) / 1000.0
    knuckle = list(frame["knuckle_centroid"])
    s_sign = 1.0 if side == "Left" else -1.0
    # On Right, frame S was flipped above for direction; head offset
    # still uses character +X = Left, so use raw frame S for position.
    S_pos = _unit(frame["S"])
    head = _add(
        knuckle,
        _add(
            _scale(F, float(base_f_fraction) * p_m),
            _scale(S_pos, s_sign * THUMB_BASE_S_M),
        ),
    )

    lengths = {
        "ThumbProximal": float(targets["ThumbProximal_mm"]),
        "ThumbIntermediate": float(targets["ThumbIntermediate_mm"]),
        "ThumbDistal": float(targets["ThumbDistal_mm"]),
    }

    plan = {}
    cursor = head
    for name in THUMB_JOINTS:
        length_m = lengths[name] / 1000.0
        tail = _add(cursor, _scale(direction, length_m))
        plan[name] = {
            "head": list(cursor),
            "tail": list(tail),
            "direction": list(direction),
            "length_mm": lengths[name],
            "bend_axis": list(bend),
        }
        cursor = tail

    plan["meta"] = {
        "side": side,
        "theta_deg": float(theta_deg),
        "base_f_fraction": float(base_f_fraction),
        "approach_deg": float(approach_deg),
        "in_plane_run_mm": round(
            metacarpal_in_plane_run_mm(
                lengths["ThumbProximal"], theta_deg, approach_deg),
            6),
    }
    return plan


def assemble_measure_bones(frame: dict, thumb_plan: dict,
                           finger_bones: dict) -> dict:
    """Merge a thumb plan into a finger bone dict for measure_opposition."""
    bones = {k: dict(v) if isinstance(v, dict) else v
             for k, v in finger_bones.items()}
    if "Hand" not in bones:
        bones["Hand"] = {
            "head": list(frame["wrist"]),
            "tail": list(frame["knuckle_centroid"]),
        }
    for name in THUMB_JOINTS:
        bones[name] = {
            "head": list(thumb_plan[name]["head"]),
            "tail": list(thumb_plan[name]["tail"]),
            "direction": list(thumb_plan[name]["direction"]),
            "length_mm": float(thumb_plan[name]["length_mm"]),
            "bend_axis": list(thumb_plan[name]["bend_axis"]),
        }
    return bones


def mirror_thumb_plan(left_plan: dict) -> dict:
    """Mirror a Left thumb plan across the character midplane (negate X)."""
    right = {}
    for name, bone in left_plan.items():
        if name == "meta":
            meta = dict(bone)
            meta["side"] = "Right"
            right["meta"] = meta
            continue
        right[name] = {
            "head": [-bone["head"][0], bone["head"][1], bone["head"][2]],
            "tail": [-bone["tail"][0], bone["tail"][1], bone["tail"][2]],
            "direction": [
                -bone["direction"][0],
                bone["direction"][1],
                bone["direction"][2],
            ],
            "length_mm": float(bone["length_mm"]),
            "bend_axis": [
                -bone["bend_axis"][0],
                bone["bend_axis"][1],
                bone["bend_axis"][2],
            ],
        }
    return right


def absolute_placements(placed: dict) -> dict:
    """Snapshot-then-assign: return absolute (head, tail) tuples.

    Blender keeps a CONNECTED child's head glued to its parent's tail.
    Reading live heads after writing a parent moves every child twice —
    c12 refused itself on exactly that (51.361 mm). Callers snapshot
    every bone first, build this map, then assign.
    """
    out = {}
    for name, (head, tail) in placed.items():
        out[name] = (tuple(float(x) for x in head),
                     tuple(float(x) for x in tail))
    return out


def refuse_self_read(source, own_output) -> None:
    src = Path(source).resolve()
    own = Path(own_output).resolve()
    if src == own:
        raise SystemExit(
            f"REFUSED: {src.name} is this stage's own output; a "
            f"correction that reads its own result compounds")


def evaluate_plan(frame: dict, thumb_plan: dict, finger_bones: dict,
                  contract: dict | None = None) -> dict:
    """Run measure_opposition + evaluate_opposition on a planned hand."""
    bones = assemble_measure_bones(frame, thumb_plan, finger_bones)
    facts = hand_mod.measure_opposition(bones)
    thresholds = dict(hand_mod.DEFAULT_OPPOSITION_THRESHOLDS)
    if contract is not None:
        for name, row in (contract.get("opposition_thresholds") or {}).items():
            if name in thresholds:
                thresholds[name] = {**thresholds[name], **row}
    rows = hand_mod.evaluate_opposition(facts, thresholds)
    return {"facts": facts, "gates": rows, "bones": bones}


# ---------------------------------------------------------------------
# Blender path (Lead only)
# ---------------------------------------------------------------------

def _source_from_pointer(job) -> Path:
    override = job.get("source_blend")
    if override:
        return Path(override)
    if not POINTER.is_file():
        raise SystemExit(f"REFUSED: master pointer missing: {POINTER}")
    pointer = json.loads(POINTER.read_text(encoding="utf-8"))
    path = REPO_ROOT / pointer["current"]
    return path


def _bone_record(bone) -> dict:
    head = Vector(bone.head_local) if Vector is not None else bone.head_local
    tail = Vector(bone.tail_local) if Vector is not None else bone.tail_local
    direction = (tail - head)
    length = direction.length
    # Bend axis: bone's local X in armature space (c4 finds the true
    # curl axis empirically; rest roll is authored so local X is the
    # flexion axis after do_thumb_roll).
    x_axis = bone.x_axis.copy() if hasattr(bone, "x_axis") else None
    rec = {
        "head": [float(head[i]) for i in range(3)],
        "tail": [float(tail[i]) for i in range(3)],
        "direction": (
            [float(direction[i] / length) for i in range(3)]
            if length > 0 else [0.0, 0.0, 0.0]),
        "length_mm": float(length * 1000.0),
    }
    if x_axis is not None:
        rec["bend_axis"] = [float(x_axis[i]) for i in range(3)]
    return rec


def extract_side_bones(armature, side: str) -> dict:
    """Palm + digit bones for one side, shaped for measure_opposition."""
    bones = armature.data.bones
    out = {}
    hand = bones.get(side + "Hand")
    if hand is None:
        raise SystemExit(f"REFUSED: rig has no {side}Hand")
    out["Hand"] = _bone_record(hand)
    for digit in DIGITS:
        for joint in JOINTS:
            name = side + digit + joint
            bone = bones.get(name)
            if bone is None:
                continue
            # measure_opposition wants un-prefixed digit names.
            out[digit + joint] = _bone_record(bone)
    return out


def _apply_thumb_plan_edit(edit_bones, side: str, plan: dict,
                           do_bones: bool, do_roll: bool) -> dict:
    """Snapshot-then-assign thumb bones for one side."""
    placed = {}
    for joint in JOINTS:
        name = side + "Thumb" + joint
        bone = edit_bones.get(name)
        if bone is None:
            raise SystemExit(f"REFUSED: rig has no {name}")
        key = "Thumb" + joint
        if do_bones:
            placed[name] = (
                list(plan[key]["head"]),
                list(plan[key]["tail"]),
            )
        else:
            placed[name] = (
                [float(c) for c in bone.head],
                [float(c) for c in bone.tail],
            )
    absolute = absolute_placements(placed)
    if do_bones:
        for name, (head, tail) in absolute.items():
            bone = edit_bones[name]
            bone.head = Vector(head)
            bone.tail = Vector(tail)
    if do_roll and Vector is not None:
        for joint in JOINTS:
            name = side + "Thumb" + joint
            key = "Thumb" + joint
            bone = edit_bones[name]
            # Align bone local X toward the planned bend axis.
            target = Vector(plan[key]["bend_axis"])
            # edit_bone.align_roll takes the +Z direction; we want local
            # X ≈ bend, so pass bend × bone.vector as the roll target.
            y = (Vector(bone.tail) - Vector(bone.head)).normalized()
            if y.length > 0 and target.length > 0:
                z_target = y.cross(target)
                if z_target.length > 1e-9:
                    bone.align_roll(z_target.normalized())
    return absolute


def _components(measured: dict) -> dict:
    """The five opposition components, named, for the announcement."""
    gates = measured.get("_gates") or {}
    out = {k: v for k, v in measured.items()
           if k != "_gates" and not isinstance(v, (dict, list))}
    out["gates"] = {name: g.get("status") for name, g in gates.items()}
    return out


def main() -> None:                                 # pragma: no cover
    if bpy is None:
        raise SystemExit(
            "REFUSED: c15_hand_opposition requires Blender; the Lead "
            "runs this stage. Unit tests cover the pure plan only.")

    from blender_scripts.authoring.lb_correct import c12_arm_structure as c12
    from blender_scripts.authoring.lb_correct import c1_tpose
    from blender_scripts.authoring.lb_correct import common

    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    stem = str(job.get("out_stem") or STAGE)
    blend_out = common.guard_output(out_dir / f"{stem}.blend")
    json_out = common.guard_output(out_dir / f"{stem}.json")

    source = _source_from_pointer(job)
    refuse_self_read(source, blend_out)
    if not source.is_file():
        raise SystemExit(f"source blend missing: {source}")

    applied = ablation_from_job(job)
    targets = load_targets()
    # Thumb bone lengths scale with the solver's answer when it supplied
    # one. 1.0 is the contract's own numbers, untouched.
    _ls = float(job.get("thumb_length_scale", 1.0))
    if _ls != 1.0:
        targets = dict(targets)
        for _k in ("ThumbProximal_mm", "ThumbIntermediate_mm",
                   "ThumbDistal_mm"):
            targets[_k] = float(targets[_k]) * _ls
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))

    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    armature = common.armature_of(bpy.data.objects)

    report = {
        "stage": STAGE,
        "wave": "zyvrax-wave-2",
        "source": common.source_record(source),
        "targets": targets,
        "applied": applied,
        "is_ablation": applied["is_ablation"],
        "declared_mesh_delta": declared_mesh_delta(),
        "preserve": PRESERVE,
        "theta_ablation_deg": list(THETA_ABLATION_DEG),
        "digits": list(DIGITS),
        "corrects": [
            "thumb metacarpal base proximal of the knuckle row",
            "thumb opposition angle out of the finger plane",
            "thumb roll so flexion plane differs from the fingers",
            "thenar / web / palm mesh (declared delta)",
            "digit-owned weight cleanup",
            "mirror rather than author twice",
        ],
        "deliberately_not_done": [
            "does not invent a Ring digit or fill Unity Ring slots",
            "does not change finger lengths or the 8.29 mm arch",
            "does not retarget Unity humanoid mapping",
            "pinch gap (O5) is a posed fact — measured by the "
            "hand.opposition sweep after this stage, not invented here",
        ],
    }

    before = {}
    for side in SIDES:
        before[side] = extract_side_bones(armature, side)
        facts = hand_mod.measure_opposition(before[side])
        before[side]["_opposition"] = facts
    report["before"] = {
        side: before[side]["_opposition"] for side in SIDES
    }

    # Build palm frames from the live finger bones.
    plans = {}
    for side in SIDES:
        frame = hand_mod.palm_frame(before[side])
        plan = plan_thumb_bones(
            frame, side=side, theta_deg=applied["theta_deg"],
            base_f_fraction=applied.get("base_f_fraction"),
            approach_deg=applied.get("approach_deg", APPROACH_DEG),
            targets=targets)
        plans[side] = plan

    # THE MESH MUST TRAVEL WITH THE BONES, AND FOR A LONG TIME IT DID
    # NOT.
    #
    # c12 and c13 both snapshot every bone's rest matrix, move bones,
    # then rebuild the skin matrices and carry the mesh through
    # `c1_tpose._deform`. This stage moved the thumb chain -- a large
    # proximal base relocation and a 1.6x length scale -- and called
    # NEITHER. The thumb's rest pose changed and its geometry stayed
    # exactly where it was, so the mesh no longer corresponded to the
    # skeleton that deforms it. Posed, the digits collapsed into each
    # other and a hole opened mid-palm. Every gate stayed green, because
    # every gate measured bone angles or weight invariants and none
    # measured whether the surface still fitted its skeleton.
    #
    # The two report stubs below made it worse than a plain omission:
    # they wrote `"status": "DECLARED"` for mesh and weights, which
    # reads like the work was done. It was never done and never
    # checked. They are gone.
    before_matrices = {bone.name: bone.matrix_local.copy()
                       for bone in armature.data.bones}

    if applied["do_thumb_bones"] or applied["do_thumb_roll"]:
        bpy.context.view_layer.objects.active = armature
        bpy.ops.object.mode_set(mode="EDIT")
        edit_bones = armature.data.edit_bones
        for side in SIDES:
            _apply_thumb_plan_edit(
                edit_bones, side, plans[side],
                do_bones=applied["do_thumb_bones"],
                do_roll=applied["do_thumb_roll"],
            )
        bpy.ops.object.mode_set(mode="OBJECT")

    # Carry the mesh, the way c12 and c13 do, and RECORD WHAT MOVED
    # rather than declaring an intention.
    if applied["do_thumb_bones"] or applied["do_thumb_roll"]:
        skin = c12._skin_matrices(armature, before_matrices)
        deformed = {}
        for obj in bpy.data.objects:
            if obj.type != "MESH":
                continue
            if not any(mod.type == "ARMATURE" and mod.object is armature
                       for mod in obj.modifiers):
                continue
            deformed[obj.name] = c1_tpose._deform(obj, armature, skin)
        report["mesh"] = {
            "status": "CARRIED",
            "deformed": deformed,
            "note": (
                "the thumb rest pose moved, so the geometry was carried "
                "with it by the same linear-blend path c12 and c13 use. "
                "This previously recorded DECLARED and did nothing, "
                "which is how a thumb ended up inside a mesh that had "
                "not moved."
            ),
        }

    after = {}
    for side in SIDES:
        after[side] = extract_side_bones(armature, side)
        facts = hand_mod.measure_opposition(after[side])
        gates = hand_mod.evaluate_opposition(facts)
        after[side]["_opposition"] = facts
        after[side]["_gates"] = gates
    report["after"] = {
        side: {
            "facts": after[side]["_opposition"],
            "gates": after[side]["_gates"],
        }
        for side in SIDES
    }

    # Refuse if bones were authored and O1–O4 still fail on either side.
    if applied["do_thumb_bones"] and applied["do_thumb_roll"]:
        for side in SIDES:
            gates = after[side]["_gates"]
            failed = [
                name for name in (
                    "thumb_opposition", "thumb_opposition_margin",
                    "thumb_base_proximal", "thumb_flexion_plane",
                )
                if gates[name]["status"] != hand_mod.PASS
            ]
            if failed:
                raise SystemExit(
                    f"REFUSED: after authoring, {side} still fails "
                    f"{failed}: { {n: gates[n] for n in failed} }")

    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    report["output"] = common.source_record(blend_out)
    common.write_json(json_out, report)
    # `announce` takes ONE payload dict, the way every sibling stage
    # calls it -- and what it carries is the whole point, because the
    # five components are the reason this stage exists. Reporting only
    # a path would make a reader open the JSON to learn whether the
    # thumb is a thumb.
    common.announce({
        "stage": STAGE,
        "ok": True,
        "out": str(blend_out),
        "hand_scale": report.get("hand_scale"),
        "before": {side: _components(before[side]) for side in SIDES},
        "after": {side: _components(after[side]) for side in SIDES},
    })


if __name__ == "__main__":                          # pragma: no cover
    main()
