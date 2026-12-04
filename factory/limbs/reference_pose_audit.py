"""Signed checks of a Humanoid avatar's stored reference pose and of posed leg direction, from files the build already writes.  No application is launched.

WHY (2026-11-19, runtime session lord-z-runtime-wrist-crouch-20261119T2212Z).  A candidate was worn whose hands sat bent against the controllers and whose crouch folded wide,
while every build report was green.  Two things had never been measured with a SIGN:

  * the knee.  The garment report measured knee flexion as an unsigned three-point angle, so a knee bent 8 degrees BACKWARD at rest read as "8 degrees of flexion";
  * the hand's reference pose (the pose VRChat's T-Pose layer and Unity's Humanoid treat as the neutral hand): which way the palm faces, how far it is rolled about the arm,
    how far the hand leaves the forearm line, and whether the left hand is on the left.

WHAT THIS IS NOT.  It reads the importer's stored skeleton (`humanDescription.skeleton` in the model's .meta) and posed joint positions of an Editor pass.  It is not VRChat
runtime IK, not tracking, not a controller offset: every result carries `runtime_ik: UNVERIFIED`.  A PASS here never certifies motion.

NOTHING HERE IS AN AVATAR'S NUMBER.  The hard failures are signs and sides (a hand on the wrong side, a palm facing up, a flexed knee pointing backward or sideways).  Angles
that have no demonstrated limit are REPORTED with the value and marked `REVIEW`; a caller that wants a limit passes its own, measured on its own avatar.
Sources: VRChat Creator Docs, Playable Layers (the T-Pose layer sets viewpoint, wrist alignment and proportions; the IK Pose layer determines major joint bends, joints slightly
bent in their intended direction) and Rig Requirements (UpperChest mapped causes IK problems; shoulders and neck are direct children of the chest; upper legs point straight
down in the T-pose); Unity 2022.3 Manual, Humanoid Avatars / Muscle definitions.  Standard library only."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

SCHEMA = "af-reference-pose-audit/1"
LEG_SCHEMA = "af-leg-direction/1"
RUNTIME = "UNVERIFIED: read from the stored reference skeleton / an Editor pose pass; not VRChat runtime IK, tracking or a controller offset"
SIDES = ("Left", "Right")
FINGERS = ("Index", "Middle", "Ring", "Little")


class AuditError(ValueError):
    """The input cannot be audited (not: the audit failed)."""


# ---- small vector algebra (lists of 3 floats; quaternions x, y, z, w) ----
def _sub(a, b): return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
def _add(a, b): return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
def _mul(a, s): return [a[0] * s, a[1] * s, a[2] * s]
def _dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def _cross(a, b): return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
def _len(a): return math.sqrt(_dot(a, a))


def _unit(a):
    n = _len(a)
    if n < 1e-12:
        raise AuditError("a zero-length segment cannot give a direction")
    return _mul(a, 1.0 / n)


def _angle(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, _dot(_unit(a), _unit(b))))))


def _qrot(q, v):
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    u = [x / n, y / n, z / n]
    w = w / n
    t = _add(_cross(u, v), _mul(v, w))
    return _add(v, _mul(_cross(u, t), 2.0))


def _qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz]


# ---- the importer .meta ----
def parse_meta(text) -> dict:
    """{'human': {humanName: boneName}, 'skeleton': {boneName: {'position', 'rotation', 'scale'}}, 'order': [boneName...]} from a ModelImporter .meta (text YAML)."""
    if "humanDescription:" not in text or "skeleton:" not in text:
        raise AuditError("the .meta holds no humanDescription skeleton (not a Humanoid import, or the Avatar was never built)")
    hd = text[text.index("humanDescription:"):]
    human = {}
    for m in re.finditer(r"- boneName: (.+?)\s*\n\s+humanName: (.+?)\s*\n", hd[:hd.index("skeleton:")]):
        human[m.group(2).strip()] = m.group(1).strip()
    sk = hd[hd.index("skeleton:"):]
    skeleton, order = {}, []

    def vec(block, key):
        m = re.search(key + r": (\{.*?\})", block, re.S)
        if not m:
            raise AuditError("skeleton entry without %s" % key)
        return [float(part.split(":")[1]) for part in m.group(1).strip("{} \n").split(",")]

    for block in re.split(r"\n\s*- name: ", sk)[1:]:
        name = block.split("\n")[0].strip()
        if "position:" not in block:
            continue
        skeleton[name] = {"position": vec(block, "position"), "rotation": vec(block, "rotation"), "scale": vec(block, "scale")}
        order.append(name)
    if not human or not skeleton:
        raise AuditError("the .meta's humanDescription has no human mapping or no skeleton entries")
    return {"human": human, "skeleton": skeleton, "order": order}


_CHAIN = {"Spine": "Hips", "Chest": "Spine", "UpperChest": "Chest", "Neck": ("UpperChest", "Chest"), "Head": "Neck"}
for _s in SIDES:
    _CHAIN.update({_s + "UpperLeg": "Hips", _s + "LowerLeg": _s + "UpperLeg", _s + "Foot": _s + "LowerLeg", _s + "Toes": _s + "Foot",
                   _s + "Shoulder": ("UpperChest", "Chest"), _s + "UpperArm": (_s + "Shoulder", "UpperChest", "Chest"), _s + "LowerArm": _s + "UpperArm", _s + "Hand": _s + "LowerArm"})
    for _f in FINGERS + ("Thumb",):
        _CHAIN.update({"%s %s Proximal" % (_s, _f): _s + "Hand", "%s %s Intermediate" % (_s, _f): "%s %s Proximal" % (_s, _f), "%s %s Distal" % (_s, _f): "%s %s Intermediate" % (_s, _f)})


def world_frames(parsed, parents=None) -> dict:
    """World position and rotation of every MAPPED human bone in the stored reference pose.

    The .meta stores each bone's local pose but not its parent.  `parents` ({boneName: parentBoneName}, e.g. read from the model) is used when given; otherwise the Humanoid
    chain is assumed (each mapped bone's parent is the previous mapped human bone, the hips under the unmapped root bones in file order).  An unmapped bone BETWEEN two mapped
    bones would make that assumption wrong, which is why the result names its `hierarchy_source`."""
    human, sk, order = parsed["human"], parsed["skeleton"], parsed["order"]
    if "Hips" not in human:
        raise AuditError("no Hips mapping")
    by_bone = {b: h for h, b in human.items()}
    hips = human["Hips"]

    def parent_of(bone):
        if parents is not None:
            return parents.get(bone)
        h = by_bone.get(bone)
        if h is None or h == "Hips":
            if bone == hips:                                   # everything stored before the hips, in order, is its ancestry (root, armature)
                before = order[:order.index(hips)]
                return before[-1] if before else None
            i = order.index(bone)
            return order[i - 1] if 0 < i <= order.index(hips) else None
        want = _CHAIN.get(h)
        for cand in ((want,) if isinstance(want, str) else (want or ())):
            if cand in human:
                return human[cand]
        return None

    cache, walking = {}, set()

    def frame(bone):
        if bone in cache:
            return cache[bone]
        if bone in walking:
            raise AuditError("the human mapping gives bone %r itself as an ancestor (two human slots on one bone, or crossed chains)" % bone)
        walking.add(bone)
        b = sk.get(bone)
        if b is None:
            raise AuditError("bone %r is mapped but has no skeleton entry" % bone)
        p = parent_of(bone)
        if p is None or p not in sk:
            cache[bone] = (list(b["position"]), list(b["rotation"]))
        else:
            pp, pr = frame(p)
            ps = sk[p]["scale"]
            local = [b["position"][0] * ps[0], b["position"][1] * ps[1], b["position"][2] * ps[2]]
            cache[bone] = (_add(pp, _qrot(pr, local)), _qmul(pr, b["rotation"]))
        return cache[bone]

    out = {}
    for h, bone in human.items():
        pos, rot = frame(bone)
        out[h] = {"bone": bone, "position": pos, "rotation": rot}
    return out


def _finding(code, level, detail, **values):
    return {"code": code, "level": level, "detail": detail, **values}


def audit(parsed, parents=None, *, limits=None) -> dict:
    """Signed measurements of the stored reference pose, and findings.

    FAIL (structural, no avatar-specific number): a hand or foot on the wrong side of the body; a palm that faces up in the reference pose; left and right not mirror images
    of each other beyond `mirror_tolerance_deg`.  REVIEW (reported, limit not demonstrated): a knee behind the hip-ankle line, palm roll, hand off the forearm line, toe-out,
    thigh off vertical, UpperChest mapped.  `limits` may turn a REVIEW measurement into a FAIL for a caller that has measured its own limit:
    {'palm_roll_deg', 'hand_off_forearm_deg', 'knee_behind_mm', 'mirror_tolerance_deg'}."""
    limits = dict(limits or {})
    mirror_tol = float(limits.get("mirror_tolerance_deg", 10.0))
    W = world_frames(parsed, parents)
    need = ["Hips", "Head"] + [s + n for s in SIDES for n in ("UpperLeg", "LowerLeg", "Foot", "UpperArm", "LowerArm", "Hand")]
    missing = [n for n in need if n not in W]
    if missing:
        raise AuditError("human bones not mapped: " + ", ".join(missing))
    P = {k: v["position"] for k, v in W.items()}
    up = _unit(_sub(P["Head"], P["Hips"]))
    # the avatar's own left-to-right axis from its two hips; forward completes a right-handed frame the way Unity's does (x right, y up, z forward)
    right = _unit(_sub(P["RightUpperLeg"], P["LeftUpperLeg"]))
    fwd = _unit(_cross(right, up))
    findings, sides = [], {}
    for s in SIDES:
        sg = 1.0 if s == "Right" else -1.0
        m = {}
        # ---- which side is it on ----
        for part in ("Hand", "Foot"):
            lateral = _dot(_sub(P[s + part], P["Hips"]), right) * sg
            m[part.lower() + "_lateral_m"] = round(lateral, 4)
            if lateral <= 0:
                findings.append(_finding("side_mirrored", "FAIL", "%s%s sits on the avatar's %s side in the reference pose" % (s, part, "left" if s == "Right" else "right"), side=s, bone=s + part))
        # ---- arm and hand ----
        fore = _unit(_sub(P[s + "Hand"], P[s + "LowerArm"]))
        m["upper_arm_dir"] = [round(x, 4) for x in _unit(_sub(P[s + "LowerArm"], P[s + "UpperArm"]))]
        m["forearm_dir"] = [round(x, 4) for x in fore]
        m["forearm_off_lateral_deg"] = round(_angle(fore, _mul(right, sg)), 2)
        knuckles = {f: P.get("%s %s Proximal" % (s, f)) for f in FINGERS}
        if knuckles["Index"] and knuckles["Little"]:
            mid = knuckles["Middle"] or _mul(_add(knuckles["Index"], knuckles["Little"]), 0.5)
            hand_dir = _unit(_sub(mid, P[s + "Hand"]))
            across = _sub(knuckles["Index"], knuckles["Little"])                     # little -> index: toward the thumb side
            across = _unit(_sub(across, _mul(fore, _dot(across, fore))))             # the knuckle line seen along the forearm
            m["hand_off_forearm_deg"] = round(_angle(hand_dir, fore), 2)
            m["hand_pitch_up_deg"] = round(math.degrees(math.asin(max(-1, min(1, _dot(hand_dir, up))))), 2)
            m["hand_yaw_forward_deg"] = round(math.degrees(math.asin(max(-1, min(1, _dot(hand_dir, fwd))))), 2)
            # roll about the forearm, same sign on both sides: 0 = knuckle line level with the thumb side forward (palm down); + = thumb side raised
            m["palm_roll_deg"] = round(math.degrees(math.atan2(_dot(across, up), _dot(across, fwd))), 2)
            # with the arm out to the side, a hand whose thumb side is forward has its palm down (either side); thumb side backward = the hand is turned over
            if m["forearm_off_lateral_deg"] > 30.0:
                m["palm_faces"] = "UNVERIFIED: the forearm is %.0f deg off the lateral axis in the reference pose" % m["forearm_off_lateral_deg"]
                findings.append(_finding("hand_unverified", "UNVERIFIED", "%s palm direction is not derived: the reference arm is not out to the side" % s, side=s))
            else:
                m["palm_faces"] = "down" if _dot(across, fwd) > 0 else "up"
            if m["palm_faces"] == "up":
                findings.append(_finding("palm_faces_up", "FAIL", "%s palm faces up in the reference pose (thumb side %s): the hand reference is turned over or the hand is the other side's"
                                         % (s, "forward" if _dot(across, fwd) > 0 else "backward"), side=s, palm_roll_deg=m["palm_roll_deg"]))
            lim = limits.get("palm_roll_deg")
            if abs(m["palm_roll_deg"]) > 1e-9 and m["palm_faces"] == "down":
                over = lim is not None and abs(m["palm_roll_deg"]) > float(lim)
                findings.append(_finding("palm_roll", "FAIL" if over else "REVIEW", "%s palm is rolled %.1f deg about the forearm in the reference pose%s"
                                         % (s, m["palm_roll_deg"], " (limit %.1f)" % float(lim) if lim is not None else "; no limit declared"), side=s, value_deg=m["palm_roll_deg"]))
            lim = limits.get("hand_off_forearm_deg")
            over = lim is not None and m["hand_off_forearm_deg"] > float(lim)
            findings.append(_finding("hand_off_forearm", "FAIL" if over else "REVIEW", "%s hand leaves the forearm line by %.1f deg (pitch %+.1f, yaw %+.1f) in the reference pose%s"
                                     % (s, m["hand_off_forearm_deg"], m["hand_pitch_up_deg"], m["hand_yaw_forward_deg"], " (limit %.1f)" % float(lim) if lim is not None else "; no limit declared"),
                                     side=s, value_deg=m["hand_off_forearm_deg"]))
        else:
            m["hand"] = "UNVERIFIED: index and little finger are not both mapped; palm direction cannot be derived"
            findings.append(_finding("hand_unverified", "UNVERIFIED", "%s palm direction cannot be derived without mapped index and little fingers" % s, side=s))
        # ---- leg ----
        m.update(knee_direction(P[s + "UpperLeg"], P[s + "LowerLeg"], P[s + "Foot"], fwd, right, s))
        m["thigh_off_vertical_deg"] = round(_angle(_sub(P[s + "LowerLeg"], P[s + "UpperLeg"]), _mul(up, -1.0)), 2)
        if (s + "Toes") in P:
            fd = _sub(P[s + "Toes"], P[s + "Foot"])
            m["toe_out_deg"] = round(math.degrees(math.atan2(_dot(fd, right) * sg, _dot(fd, fwd))), 2)
        lim = limits.get("knee_behind_mm")
        if m["knee_forward_mm"] < 0:
            over = lim is not None and -m["knee_forward_mm"] > float(lim)
            findings.append(_finding("knee_behind_leg_line", "FAIL" if over else "REVIEW",
                                     "%s knee sits %.1f mm BEHIND the hip-ankle line in the reference pose (bent %.1f deg backward): the bend direction a solver reads from this pose is not forward"
                                     % (s, -m["knee_forward_mm"], m["knee_flexion_unsigned_deg"]), side=s, value_mm=m["knee_forward_mm"]))
        sides[s] = m
    # ---- left / right agreement ----
    for key in ("palm_roll_deg", "hand_pitch_up_deg", "hand_yaw_forward_deg", "toe_out_deg", "knee_azimuth_deg"):
        a, b = sides["Left"].get(key), sides["Right"].get(key)
        if a is None or b is None:
            continue
        diff = abs(a - b)
        if key == "knee_azimuth_deg":
            diff = min(diff, 360.0 - diff)
        if diff > mirror_tol:
            findings.append(_finding("left_right_differ", "FAIL", "%s differs between the sides by %.1f deg (left %.1f, right %.1f; tolerance %.1f)" % (key, diff, a, b, mirror_tol), measure=key))
    if "UpperChest" in parsed["human"]:
        findings.append(_finding("upperchest_mapped", "REVIEW", "UpperChest is mapped in the Humanoid rig. VRChat's Rig Requirements page (read 2026-11-20; it calls itself out of date) says this causes IK problems, "
                                 "and also that the warning 'does not appear for SDK3 avatars, as they have no problem with using armatures with a mapped upper chest'; it still asks for "
                                 "shoulders and neck as direct children of the bone in the Chest slot. Reported for review; not shown to cause any runtime symptom"))
    fails = [f for f in findings if f["level"] == "FAIL"]
    return {"schema": SCHEMA, "result": "FAIL" if fails else "PASS", "ok": not fails, "problems": [f["detail"] for f in fails], "findings": findings, "sides": sides,
            "frame": {"up": [round(x, 4) for x in up], "right": [round(x, 4) for x in right], "forward": [round(x, 4) for x in fwd]},
            "hierarchy_source": "given" if parents is not None else "assumed Humanoid chain (the .meta stores no parents)", "limits_given": limits,
            "leg_runtime_requirements": leg_runtime_requirements(sides),
            "pass_means": "no structural reference-pose error (side, palm direction, left/right agreement); REVIEW findings are measured, not judged", "runtime_ik": RUNTIME}


LEG_RUNTIME_SOURCES = (
    "VRChat docs, Full-Body Tracking (read 2026-11-20): 'There is a very slight bend in the knee and elbows. This is required for the IK solver to operate properly. The bend can be "
    "extremely small, but it should bend \"dominantly\" in the appropriate direction. ... the bend for the knees should be towards the front of the rig.' and 'your legs should not be "
    "buckled inward-outward when viewed from in-front.'",
    "VRChat Creator Docs, Playable Layers (read 2026-11-20): 'In the IK pose, your joints should be bent slightly in the direction they're intended to bend.'")


def leg_runtime_requirements(sides) -> dict:
    """The STORED REFERENCE pose (the Humanoid skeleton in the importer .meta) against the factory's reading of VRChat's rig guidance for a leg:
      1. the knee bends toward the FRONT of the rig: knee_forward_mm > 0;
      2. that bend is dominantly forward, not a sideways buckle: |knee_outward_mm| <= knee_forward_mm.
    WHAT THIS IS (Codex review of 518dfe1f, C1).  Rule 2 is the FACTORY'S operational interpretation of the word "dominantly": a decision boundary equal to at most 45
    degrees of lateral azimuth for a forward offset.  VRChat states no number.  Rule 1 is a sign.
    WHAT IT MEASURES.  Only the stored reference.  It is not the SDK T-Pose clip, not the SDK IK-Pose clip and not runtime.  VRChat's Playable Layers page attributes joint
    bend direction to the IK POSE (and the knee's direction to the foot's rotation in it); on lord-z-ship-z4q the stored reference fails rule 1 (24.7 mm backward) while the
    SDK IK-Pose clip on the same import PASSES both rules (16.8 / 17.1 mm forward, 12.2 / 11.8 mm outward).  So a FAIL here does not show that the IK Pose is wrong, and it
    does not show what causes a worn crouch.
    A FAIL says the stored rig pose departs from the rig guidance as the factory reads it.  It does not say what the runtime does with it: on lord-z-ship-z4q (2026-11-20) both knees
    sat 24.7 mm BEHIND the line while the wearer reported bowed legs, a splayed crouch and sideways ankles; that is an association on one avatar, not a demonstrated cause.
    A PASS is NOT runtime behaviour either: it is one necessary condition, read from an Editor file."""
    problems, rows = [], {}
    for s in SIDES:
        m = (sides or {}).get(s) or {}
        f, o = m.get("knee_forward_mm"), m.get("knee_outward_mm")
        if f is None or o is None:
            problems.append("%s knee: no signed knee position in the reference pose (UNMEASURED)" % s)
            rows[s] = {"state": "UNVERIFIED"}
            continue
        why = []
        if f <= 0:
            why.append("%s knee bends BACKWARD in the stored reference pose (%.1f mm behind the hip-ankle line); VRChat's rig guidance asks for a bend toward the front of the rig" % (s, -f))
        elif abs(o) > f:
            why.append("%s knee's bend is dominantly SIDEWAYS in the stored reference pose (%.1f mm %s against %.1f mm forward); VRChat's rig guidance asks for a dominantly forward bend "
                       "and no inward / outward buckle (the 1:1 boundary is the factory's reading)" % (s, abs(o), "outward" if o > 0 else "inward", f))
        rows[s] = {"state": "FAIL" if why else "PASS", "knee_forward_mm": f, "knee_outward_mm": o}
        problems += why
    unmeasured = any(r["state"] == "UNVERIFIED" for r in rows.values())
    return {"schema": "af-leg-runtime-requirements/1", "state": "UNVERIFIED" if unmeasured else ("FAIL" if problems else "PASS"), "ok": not problems, "problems": problems, "sides": rows,
            "sources": list(LEG_RUNTIME_SOURCES), "measures": "STORED REFERENCE pose only (importer .meta); not the SDK T-Pose clip, not the SDK IK-Pose clip, not runtime",
            "judged_by": "the factory's interpretation: forward offset > 0 (a sign), and |sideways| <= forward as its reading of 'dominantly' (a boundary equal to 45 degrees of lateral "
                         "azimuth; VRChat states no number)",
            "pass_means": "the stored reference pose agrees with the rig guidance as the factory reads it; NOT the IK Pose, NOT VRChat runtime behaviour, NOT evidence that motion is repaired",
            "fail_means": "the stored reference pose departs from that reading; it does not establish that the IK Pose departs from it or what causes any worn behaviour", "runtime_ik": RUNTIME}


STANCE_TOLERANCE = 0.10


def stance_against_model(reference_positions, model_positions, *, tolerance=STANCE_TOLERANCE) -> dict:
    """The stored reference pose's SIDEWAYS stance against the stance the model itself was built in.

    Why (2026-11-21): a reference that stored the legs straight down under the hip joints passed knee direction and the round trip, and the worn avatar stood 22 percent
    narrower than its body and trousers were modelled ("the legs look very off and too close together").  VRChat's standing pose follows the stored reference, so the
    reference's left-to-right separation at the knees and ankles is what the avatar stands in.

    `reference_positions` / `model_positions`: {bone: [x, y, z]} for Left/Right UpperLeg, LowerLeg, Foot, each in its own consistent units (only ratios to the same
    set's hip separation are compared, so the two sets need not share a unit or an origin).  FAIL when the reference's ankle or knee separation, as a multiple of the hip
    separation, departs from the model's by more than `tolerance` of the model's.  `tolerance` (0.10) is the factory's operational limit, not a VRChat number; each
    avatar supplies its own model, and no avatar's stance is a default for another.  Editor fact only: not runtime, not the client's scale match."""
    need = [s + b for s in ("Left", "Right") for b in ("UpperLeg", "LowerLeg", "Foot")]
    miss = [b for b in need if b not in (reference_positions or {})] + ["model:" + b for b in need if b not in (model_positions or {})]
    if miss:
        return {"state": "UNVERIFIED", "why": "leg joints missing: " + ", ".join(miss), "problems": []}

    def seps(P):
        return {k: abs(P["Right" + b][0] - P["Left" + b][0]) for k, b in (("hip", "UpperLeg"), ("knee", "LowerLeg"), ("ankle", "Foot"))}
    r, m = seps(reference_positions), seps(model_positions)
    if r["hip"] <= 1e-9 or m["hip"] <= 1e-9:
        return {"state": "UNVERIFIED", "why": "hip joints coincide left to right", "problems": []}
    rel_r = {k: r[k] / r["hip"] for k in r}; rel_m = {k: m[k] / m["hip"] for k in m}
    problems = []
    for k in ("knee", "ankle"):
        d = (rel_r[k] - rel_m[k]) / rel_m[k]
        if abs(d) > tolerance:
            problems.append("the stored reference stands the %ss %.0f percent %s than the model is built (%.2f of the hip width against %.2f)" %
                            (k, abs(d) * 100, "narrower" if d < 0 else "wider", rel_r[k], rel_m[k]))
    return {"state": "FAIL" if problems else "PASS", "problems": problems, "tolerance": tolerance, "judged_by": "the factory's operational limit; not a VRChat number",
            "reference_over_hip_width": {k: round(v, 3) for k, v in rel_r.items()}, "model_over_hip_width": {k: round(v, 3) for k, v in rel_m.items()},
            "scope": "the stored Humanoid reference against the model's own bind joints, left-to-right only; Editor fact, not runtime"}


def stance_against_model_file(meta_path, model_path, *, tolerance=STANCE_TOLERANCE) -> dict:
    """stance_against_model for an import: the reference from its .meta, the as-modelled joints from the FBX's own bind matrices (factory.qa.fbxbind).  Anything that
    cannot be read is UNVERIFIED, never a pass."""
    try:
        from factory.qa import fbxbind
        frames = world_frames(parse_meta(Path(meta_path).read_text(encoding="utf-8", errors="replace")))
        need = [s + b for s in ("Left", "Right") for b in ("UpperLeg", "LowerLeg", "Foot")]
        bones = fbxbind.report(model_path, need).get("bones") or {}
        model = {b: ((bones.get(b) or {}).get("bind") or {}).get("transform_link_translation") for b in need}
        model = {b: v for b, v in model.items() if v}
        ref = {b: frames[b]["position"] for b in need if b in frames}
        return stance_against_model(ref, model, tolerance=tolerance)
    except Exception as exc:  # noqa: BLE001
        return {"state": "UNVERIFIED", "why": "%s: %s" % (type(exc).__name__, str(exc)[:200]), "problems": []}


def audit_meta_file(meta_path, parents=None, *, limits=None) -> dict:
    p = Path(meta_path)
    raw = p.read_bytes()
    out = audit(parse_meta(raw.decode("utf-8", errors="replace")), parents, limits=limits)
    out["bound"] = {"meta": str(p).replace("\\", "/"), "meta_sha256": hashlib.sha256(raw).hexdigest()}
    return out


def stale(record, meta_path) -> list:
    """Why a stored audit no longer describes this import ([] = current)."""
    bound = (record or {}).get("bound") or {}
    p = Path(meta_path)
    if not p.is_file():
        return ["the import's .meta is missing: %s" % p]
    now = hashlib.sha256(p.read_bytes()).hexdigest()
    if bound.get("meta_sha256") != now:
        return ["the reference-pose audit was made on .meta %s; the import is now %s (rig, mapping or reference changed)" % (str(bound.get("meta_sha256"))[:12], now[:12])]
    return []


# ---- posed legs ----
def knee_direction(hip, knee, ankle, forward, right, side) -> dict:
    """Where the knee points, signed.  forward / right are the PELVIS axes in the same space as the joints.

    knee_forward_mm > 0: the knee is in front of the hip-ankle line (a knee that bends the way a knee bends).  knee_outward_mm > 0: toward the leg's own side.
    knee_azimuth_deg: 0 = straight forward, 90 = straight out to the side, 180 = straight back."""
    sg = 1.0 if side == "Right" else -1.0
    axis = _sub(ankle, hip)
    t = _dot(_sub(knee, hip), axis) / max(_dot(axis, axis), 1e-12)
    off = _sub(knee, _add(hip, _mul(axis, t)))
    f, o = _dot(off, forward), _dot(off, right) * sg
    return {"knee_flexion_unsigned_deg": round(_angle(_sub(knee, hip), _sub(ankle, knee)), 2), "knee_forward_mm": round(f * 1000.0, 2), "knee_outward_mm": round(o * 1000.0, 2),
            "knee_azimuth_deg": round(math.degrees(math.atan2(o, f)), 2)}


def leg_directions(garment_report, *, min_flexion_deg=15.0, max_azimuth_deg=60.0) -> dict:
    """Signed knee direction for every pose of an AFGarment pass (`garment.json` `poses[].leg_motion`).

    A knee flexed at least `min_flexion_deg` must point forward: knee_forward_mm > 0 and |azimuth| <= `max_azimuth_deg` (beyond that the knee points more sideways than a
    declared bound allows; the default is a geometric bound, not an avatar's measurement).  A knee flexed less is REPORTED (a nearly straight leg has no reliable direction),
    and a backward one is named.  The motion source of the pass is copied into the result: synthetic HumanPose targets are not VRChat locomotion or runtime IK."""
    rows, problems, notes = [], [], []
    poses = (garment_report or {}).get("poses") or []
    for pose in poses:
        lm = pose.get("leg_motion") or {}
        for s in SIDES:
            L = lm.get(s)
            if not L or not all(k in L for k in ("hip_world_m", "knee_world_m", "ankle_world_m", "pelvis_rotation_world_xyzw")):
                problems.append("pose %r has no %s leg joints: knee direction cannot be measured" % (pose.get("pose"), s))
                continue
            q = L["pelvis_rotation_world_xyzw"]
            d = knee_direction(L["hip_world_m"], L["knee_world_m"], L["ankle_world_m"], _qrot(q, [0.0, 0.0, 1.0]), _qrot(q, [1.0, 0.0, 0.0]), s)
            row = {"pose": pose.get("pose"), "side": s, **d}
            if d["knee_flexion_unsigned_deg"] >= min_flexion_deg:
                if d["knee_forward_mm"] <= 0:
                    row["verdict"] = "FAIL"
                    problems.append("pose %r %s knee is flexed %.0f deg and points BACKWARD (%.0f mm behind the hip-ankle line)" % (row["pose"], s, d["knee_flexion_unsigned_deg"], -d["knee_forward_mm"]))
                elif abs(d["knee_azimuth_deg"]) > max_azimuth_deg:
                    row["verdict"] = "FAIL"
                    problems.append("pose %r %s knee is flexed %.0f deg and points %.0f deg off forward (limit %.0f)" % (row["pose"], s, d["knee_flexion_unsigned_deg"], d["knee_azimuth_deg"], max_azimuth_deg))
                else:
                    row["verdict"] = "FORWARD"
            else:
                row["verdict"] = "NOT_JUDGED_NEARLY_STRAIGHT"
                if d["knee_forward_mm"] < 0:
                    notes.append("pose %r %s knee is %.1f deg bent BACKWARD (%.0f mm behind the hip-ankle line); below the %.0f deg judging threshold" % (row["pose"], s, d["knee_flexion_unsigned_deg"], -d["knee_forward_mm"], min_flexion_deg))
            rows.append(row)
    if not poses:
        problems.append("the garment report holds no poses")
    judged = [r for r in rows if r["verdict"] in ("FORWARD", "FAIL")]
    if poses and not judged:
        problems.append("no pose flexes a knee by %.0f deg or more: knee direction was not exercised" % min_flexion_deg)
    return {"schema": LEG_SCHEMA, "ok": not problems, "result": "PASS" if not problems else "FAIL", "problems": problems, "notes": notes, "rows": rows,
            "limits": {"min_flexion_deg": min_flexion_deg, "max_azimuth_deg": max_azimuth_deg}, "motion_source": (garment_report or {}).get("motion_source"),
            "pass_means": "every judged knee of this Editor pose pass points forward; transitions between poses, VRChat locomotion and runtime IK are not covered", "runtime_ik": RUNTIME}


def leg_directions_file(garment_json, **kw) -> dict:
    p = Path(garment_json)
    raw = p.read_bytes()
    out = leg_directions(json.loads(raw.decode("utf-8")), **kw)
    out["bound"] = {"garment_json": str(p).replace("\\", "/"), "garment_sha256": hashlib.sha256(raw).hexdigest()}
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--meta")
    ap.add_argument("--garment-json")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    doc = {}
    if a.meta:
        doc["reference_pose"] = audit_meta_file(a.meta)
    if a.garment_json:
        doc["leg_direction"] = leg_directions_file(a.garment_json)
    if not doc:
        ap.error("give --meta and / or --garment-json")
    text = json.dumps(doc, indent=1)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0 if all(v.get("ok") for v in doc.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
