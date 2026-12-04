"""X1: the muscle-pose spec for tools/phase/PoseDump.cs.txt: the CLAUDE.md gate poses plus a natural IK-style arc, both arms symmetric.

Muscle values are Unity's own (HumanTrait.MuscleName).  They are the humanoid-space request, not a measured angle: PoseDump records the bone world positions and the renderer reports the ACHIEVED
elbow angle from them.  The elbow values come from the motion probe's own sweeps on ship-r6 (Forearm Stretch -0.5 -> 101 deg, -0.9 -> 133 deg, bind 0.82 -> 19 deg).
    python -m tools.phase.pose_spec out.json
"""
from __future__ import annotations

import json
import sys

SIDES = ("Left", "Right")


def mk(name, du=None, fb=None, at=None, fs=None, ft=None, hd=None):
    m = {}
    for s in SIDES:
        for key, v in (("Arm Down-Up", du), ("Arm Front-Back", fb), ("Arm Twist In-Out", at), ("Forearm Stretch", fs),
                       ("Forearm Twist In-Out", ft), ("Hand Down-Up", hd)):
            if v is not None:
                m[f"{s} {key}"] = v
    return {"name": name, "muscles": m}


def mk_sh(name, du=None, fb=None, sh=None):
    """A pose with the clavicle engaged: Shoulder Down-Up driven as the arm elevates (the humanoid's own shoulder muscle, +1 = full raise)."""
    p = mk(name, du=du, fb=fb)
    if sh is not None:
        for s in SIDES:
            p["muscles"][f"{s} Shoulder Down-Up"] = sh
    return p


def poses():
    return [
        mk("rest"),
        mk("elbow60", fs=0.175), mk("elbow90", fs=-0.29), mk("elbow120", fs=-0.62),
        mk("overhead", du=1.0), mk("forward", fb=1.0), mk("cross_body", fb=-1.0), mk("lateral", du=0.0),
        mk("idle", du=-0.8, fb=0.3, fs=0.8),
        mk("wave", du=0.5, fb=0.1, fs=-0.29, ft=0.0),
        mk("point", fb=0.9, du=0.0, fs=1.0),
        mk("elbow90_pronate", fs=-0.29, ft=1.0), mk("elbow90_supinate", fs=-0.29, ft=-1.0),
        mk("elbow120_twist_pos", fs=-0.62, ft=1.0),
        mk("overhead_elbow90", du=1.0, fs=-0.29),
        mk("reach_up_forward", fb=0.8, du=0.7, fs=0.4),
        mk_sh("overhead_clav", du=1.0, sh=1.0), mk_sh("forward_clav", fb=1.0, sh=0.5),
    ]


def _digits(side, stretched=None, spread=None):
    m = {}
    for f in ("Thumb", "Index", "Middle", "Ring", "Little"):
        if stretched is not None:
            for j in ("1", "2", "3"):
                m[f"{side} {f} {j} Stretched"] = stretched
        if spread is not None:
            m[f"{side} {f} Spread"] = spread
    return m


def placement_poses():
    """The wrist-worn placement contract's poses (avatar-projects/lord-z/placement-contract.json: rest, wrist flexion / extension 30 and 55, radial / ulnar
    deviation 20, forearm twist 50, fist, finger spread) as humanoid muscle REQUESTS, both sides at once, for PoseDump / AFCapture -afPoseSpec.

    The muscle values assume Unity's default per-muscle limits (Hand Down-Up +-80 deg, Hand In-Out +-40, Forearm Twist In-Out +-90); the ACHIEVED wrist
    angle is read back from the dumped bone positions and recorded beside the request, never assumed.  Unity's own words (Down / Up, In / Out) name the
    deviation and twist poses here; which of In / Out is radial for a given hand is decided from the measured thumb direction, not from the name.  The
    fist closes every digit (Stretched -1, the sign AFCapture's own probe picks on this avatar); the spread opens and splays them.  `rest_cuffs_off` is
    the rest pose that a PoseDump AF_POSE_SHAPES entry bakes with Toggle_cuffs_off at 100 (the toggle check)."""
    out = [mk("rest")]
    out.append(mk("wrist_flexion_30", hd=-30 / 80))
    out.append(mk("wrist_flexion_55", hd=-55 / 80))
    out.append(mk("wrist_extension_30", hd=30 / 80))
    out.append(mk("wrist_extension_55", hd=55 / 80))
    for name, v in (("wrist_deviation_in_20", -20 / 40), ("wrist_deviation_out_20", 20 / 40)):
        p = mk(name)
        for s in SIDES:
            p["muscles"][f"{s} Hand In-Out"] = v
        out.append(p)
    out.append(mk("forearm_twist_in_50", ft=50 / 90))
    out.append(mk("forearm_twist_out_50", ft=-50 / 90))
    fist = mk("fist")
    spread = mk("finger_spread")
    for s in SIDES:
        fist["muscles"].update(_digits(s, stretched=-1.0))
        spread["muscles"].update(_digits(s, stretched=1.0, spread=1.0))
    out += [fist, spread, mk("rest_cuffs_off")]
    return out


def _legs(name, **per_side):
    """leg muscles by name: l=/r= dicts of {"Upper Leg Front-Back": v, ...}"""
    m = {}
    for side, d in (("Left", per_side.get("l") or {}), ("Right", per_side.get("r") or {})):
        for k, v in d.items():
            m["%s %s" % (side, k)] = v
    return {"name": name, "muscles": m}


def review_poses():
    """The interactive review window's list (2026-11-22: it had arm poses only, so a wrist or a leg could not be looked at live): poses() + the wrist poses of
    placement_poses() with the arms raised forward + single-leg and two-leg muscle fixtures.  Muscle REQUESTS for Editor playback on the scene instance: no FX
    controller, no contacts, hips at a fixed height (not planted feet), not VRChat IK.  The driven garment results come from AFGarment, not from this window."""
    out = list(poses())
    fwd = {"du": 0.0, "fb": -0.5, "fs": 1.0}                                   # the arm raise the wrist sweep used (measured there: forearm 15 degrees below level, forward)
    out.append(mk("arms_forward_wrist_neutral", hd=0.0, **fwd))
    for name, v in (("arms_forward_wrist_down_full", -1.0), ("arms_forward_wrist_down_half", -0.5), ("arms_forward_wrist_up_half", 0.5), ("arms_forward_wrist_up_full", 1.0)):
        out.append(mk(name, hd=v, **fwd))
    for name, v in (("arms_forward_wrist_in_full", -1.0), ("arms_forward_wrist_out_full", 1.0)):
        q = mk(name, hd=0.0, **fwd)
        for s in SIDES:
            q["muscles"]["%s Hand In-Out" % s] = v
        out.append(q)
    out += [p for p in placement_poses() if p["name"] not in ("rest", "rest_cuffs_off")]
    fb, io, ks = "Upper Leg Front-Back", "Upper Leg In-Out", "Lower Leg Stretch"
    out += [_legs("left_leg_forward_deep", l={fb: -1.0}), _legs("right_leg_forward_deep", r={fb: -1.0}),
            _legs("left_leg_forward_half", l={fb: -0.3}), _legs("right_leg_forward_half", r={fb: -0.3}),
            _legs("left_leg_sideways", l={io: 1.0}), _legs("right_leg_sideways", r={io: 1.0}),
            _legs("left_leg_back", l={fb: 1.0}), _legs("right_leg_back", r={fb: 1.0}),
            _legs("crouch_fixture", l={fb: -1.0, ks: -1.0}, r={fb: -1.0, ks: -1.0}),
            _legs("crouch_knees_out_fixture", l={fb: -1.0, ks: -1.0, io: 0.6}, r={fb: -1.0, ks: -1.0, io: 0.6})]
    return out


VISEMES = ["vrc.v_sil", "vrc.v_PP", "vrc.v_FF", "vrc.v_TH", "vrc.v_DD", "vrc.v_kk", "vrc.v_CH", "vrc.v_SS", "vrc.v_nn", "vrc.v_RR", "vrc.v_aa", "vrc.v_E", "vrc.v_ih", "vrc.v_oh", "vrc.v_ou"]


_HEAD_KEYS = {"nt": "Neck Turn Left-Right", "nn": "Neck Nod Down-Up", "ntl": "Neck Tilt Left-Right", "ht": "Head Turn Left-Right", "hn": "Head Nod Down-Up", "htl": "Head Tilt Left-Right"}


def head_motion_poses(visemes=VISEMES):
    """Head/neck motion with every speech shape at zero, every speech shape with the head still, and both combined -- the Unity half of the mouth-motion
    regression check (dr-0439).  Entries carry `muscles` (PoseDump) and `shapes` (PoseDump AF_POSE_SHAPES via shapes_env; AFCapture -afPoseSpec reads them
    directly).  `rest_cuffs_off` is not here; this is the head set.  THIS SET DRIVES NO EAR: the dr-0439 defect is ear (PhysBone) motion, which head/neck poses
    reproduce nothing of (Codex, 2026-11-04); the ear half is ear_motion_poses() and, simulated, AFEarSim."""
    def mk2(name, shapes=None, **m):
        return {"name": name, "muscles": {_HEAD_KEYS[k]: v for k, v in m.items()}, "shapes": dict(shapes or {})}
    out = [mk2("rest"), mk2("neck_turn_L", nt=1.0), mk2("neck_turn_R", nt=-1.0), mk2("head_turn_L", ht=1.0), mk2("head_turn_R", ht=-1.0), mk2("neck_tilt_L", ntl=1.0), mk2("neck_tilt_R", ntl=-1.0),
           mk2("head_tilt_L", htl=1.0), mk2("head_tilt_R", htl=-1.0), mk2("nod_down", nn=-1.0, hn=-1.0), mk2("nod_up", nn=1.0, hn=1.0),
           mk2("turn_tilt_down_L", nt=1.0, ht=0.5, htl=0.5, nn=-0.5, hn=-0.5), mk2("turn_tilt_down_R", nt=-1.0, ht=-0.5, htl=-0.5, nn=-0.5, hn=-0.5), mk2("both_turn_L", nt=1.0, ht=1.0), mk2("both_turn_R", nt=-1.0, ht=-1.0)]
    out += [mk2("vis_" + v.split("_")[1], shapes={v: 100.0}) for v in visemes]
    out += [mk2("turn_tilt_down_L_aa", shapes={"vrc.v_aa": 100.0}, nt=1.0, ht=0.5, htl=0.5, nn=-0.5, hn=-0.5), mk2("turn_tilt_down_R_oh", shapes={"vrc.v_oh": 100.0}, nt=-1.0, ht=-0.5, htl=-0.5, nn=-0.5, hn=-0.5),
            mk2("nod_down_aa", shapes={"vrc.v_aa": 100.0}, nn=-1.0, hn=-1.0), mk2("both_turn_L_E", shapes={"vrc.v_E": 100.0}, nt=1.0, ht=1.0), mk2("neck_tilt_L_ou", shapes={"vrc.v_ou": 100.0}, ntl=1.0)]
    return out


BONE_AXES = ("forward", "right", "up")      # the avatar's own frame (the Animator root), as PoseDump / AFCapture read it; a `bones` key is "<Bone> <axis>" -> degrees
EAR_BONES = ("LeftEar1", "RightEar1")


def ear_motion_poses(ear_bones=EAR_BONES, degs=(25, 40, 60)):
    """Ear-bone motion on the imported renderers (dr-0439; Codex, 2026-11-04: the head set drives no ear, so it cannot verify the removal of an ear-driven defect).
    Entries carry `bones`: {"<Bone> <axis>": degrees} -- a DETERMINISTIC rotation of the named non-humanoid transform about the avatar's forward / right / up axis,
    applied after the humanoid solve (PoseDump, AFCapture), both ears in every entry.  The achieved transforms (local angle from rest, every descendant's world
    position) are read back from the dump and recorded, never assumed.  This is bone driving for a repeatable measurement, NOT PhysBone simulation: the simulated
    half is AFEarSim (Play mode, the SDK's own VRCPhysBones under a root sway), kept separate on purpose.

    Names say the REQUEST: roll = about forward (a sideways swing), pitch = about right (back / forward), splay = opposite rolls (apart / together); p / n is the
    sign of the requested angle.  Which world direction a positive roll moves the ear tips is read from the dump (ear_rows.tip_delta_mm), not from the name.
    Entries ending in a viseme suffix are speech-combined and are listed by the check as informational, exactly like the head set's."""
    def mk3(name, bones, shapes=None, **m):
        return {"name": name, "muscles": {_HEAD_KEYS[k]: v for k, v in m.items()}, "shapes": dict(shapes or {}), "bones": dict(bones)}
    L = [b for b in ear_bones if b.startswith("Left")]
    R = [b for b in ear_bones if not b.startswith("Left")]

    def both(axis, d):
        return {"%s %s" % (b, axis): float(d) for b in ear_bones}

    def splay(d):
        return {**{"%s forward" % b: float(d) for b in L}, **{"%s forward" % b: float(-d) for b in R}}
    out = [mk3("ear_roll_p%d" % d, both("forward", d)) for d in degs]
    out.append(mk3("ear_roll_n40", both("forward", -40)))
    out += [mk3("ear_pitch_p40", both("right", 40)), mk3("ear_pitch_n40", both("right", -40)), mk3("ear_splay_p40", splay(40)), mk3("ear_splay_n40", splay(-40))]
    out += [mk3("head_turn_L_ear_roll_p40", both("forward", 40), ht=1.0), mk3("turn_tilt_down_L_ear_roll_p40", both("forward", 40), nt=1.0, ht=0.5, htl=0.5, nn=-0.5, hn=-0.5),
            mk3("nod_down_ear_pitch_p40", both("right", 40), nn=-1.0, hn=-1.0), mk3("both_turn_R_ear_roll_n40", both("forward", -40), nt=-1.0, ht=-1.0)]
    out += [mk3("ear_roll_p40_aa", both("forward", 40), shapes={"vrc.v_aa": 100.0}), mk3("head_turn_L_ear_roll_p40_oh", both("forward", 40), shapes={"vrc.v_oh": 100.0}, ht=1.0),
            mk3("ear_pitch_n40_E", both("right", -40), shapes={"vrc.v_E": 100.0})]
    return out


def head_and_ear_poses(ear_bones=EAR_BONES):
    """One PoseDump / AFCapture spec: rest, the head/speech set, then the ear set (the complete Unity half of the retained mouth-motion check)."""
    return head_motion_poses() + ear_motion_poses(ear_bones)


def shapes_env(poses):
    """PoseDump's AF_POSE_SHAPES string for a pose list with `shapes` entries: 'pose:Shape=w;Shape=w|pose:...'."""
    return "|".join("%s:%s" % (p["name"], ";".join("%s=%g" % kv for kv in p["shapes"].items())) for p in poses if p.get("shapes"))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "head":
        json.dump({"poses": head_motion_poses()}, open(sys.argv[1], "w"), indent=1)
    elif len(sys.argv) > 2 and sys.argv[2] == "ears":
        json.dump({"poses": [head_motion_poses()[0]] + ear_motion_poses()}, open(sys.argv[1], "w"), indent=1)
    elif len(sys.argv) > 2 and sys.argv[2] == "head+ears":
        json.dump({"poses": head_and_ear_poses()}, open(sys.argv[1], "w"), indent=1)
    elif len(sys.argv) > 2 and sys.argv[2] == "placement":
        json.dump({"poses": placement_poses()}, open(sys.argv[1], "w"), indent=1)
    else:
        json.dump({"poses": poses()}, open(sys.argv[1], "w"), indent=1)
