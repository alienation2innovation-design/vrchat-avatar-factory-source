"""Is each captured arm pose the pose it claims to be?  Re-derived from the captured bones alone, never from a pose label or a muscle sign (whole-arm plan, 2026-11-08, step 2).

The body frame is declared, not inferred from the pose under test: right = RightUpperArm - LeftUpperArm in the capture's REST row, flattened to the horizontal; up = world up (the captures keep the pelvis
fixed); forward = right x up (Unity's numeric cross product; the capture refuses an avatar that does not face +z).  Per side:

    elevation  degrees of the upper arm (UpperArm -> LowerArm) above horizontal
    azimuth    degrees in the horizontal plane from straight out to the side: + forward, - backward, beyond 90 across the body; reported on [-90, 270)
    elbow      angle between upper arm and forearm (0 = straight)
    clavicle   elevation of Shoulder -> UpperArm

Two independent checks per side and pose:
  * target: when the capture recorded a numeric target, the achieved angle must be within TOL_DEG of it (REACHED), else NOT_REACHED; an azimuth whose sign is opposite the target's is WRONG_DIRECTION.
  * family: the movement the pose is named for must hold whatever was requested (a forward reach reads forward, a cross-body reach crosses the midline, an overhead raise is above FAMILY_OVERHEAD_MIN...).
    The family rules are pose-validity floors, not anatomical limits and not deformation criteria.
A pose is VALID only when every applicable check on both sides passes.  An INVALID pose's deformation is not evidence about valid movement (a failure seen in it is still reported by the reviewer).
`return_rest` must reproduce the first rest row's bones within RETURN_TOL_M.

Reads AFArmMotion meta.json (targets) and AFArmProbe v1 meta.json (names only: family rules by name)."""
import json
import math
from pathlib import Path

SCHEMA = "af-arm-pose-check/1"
TOL_DEG = 5.0
RETURN_TOL_M = 0.0005
FAMILY_FORWARD_MIN = 45.0       # azimuth: clearly in front of the frontal plane
FAMILY_BACKWARD_MAX = -15.0
FAMILY_CROSS_MIN = 100.0
FAMILY_LATERAL_MAX_ABS = 20.0
FAMILY_OVERHEAD_MIN = 70.0
V1_FAMILY = {"tpose_forward": "forward_reach", "tpose_overhead": "overhead", "rest": "rest", "sample_tpose": "reference", "sample_ikpose": "reference"}
SIDES = (("Left", "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand"), ("Right", "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand"))


def _sub(a, b):
    return [a[i] - b[i] for i in range(3)]


def _dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def _norm(a):
    n = math.sqrt(_dot(a, a))
    return [x / n for x in a] if n > 0 else [0.0, 0.0, 0.0]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _azimuth(a):
    """[-90, 270): continuous through the cross-body range, as the capture measures it."""
    return a + 360.0 if a < -90.0 else a


def body_frame(rest_bones):
    r = _sub(rest_bones["RightUpperArm"], rest_bones["LeftUpperArm"])
    r[1] = 0.0
    right = _norm(r)
    up = [0.0, 1.0, 0.0]
    return {"right": right, "up": up, "forward": _norm(_cross(right, up)), "centre": [(rest_bones["RightUpperArm"][i] + rest_bones["LeftUpperArm"][i]) / 2 for i in range(3)]}


def measure(bones, frame):
    out = {}
    for side, sh, ua, la, ha in SIDES:
        outward = [-x for x in frame["right"]] if side == "Left" else frame["right"]
        d = _norm(_sub(bones[la], bones[ua]))
        f = _norm(_sub(bones[ha], bones[la]))
        c = _norm(_sub(bones[ua], bones[sh]))
        hand_out = _dot(_sub(bones[ha], frame["centre"]), outward)
        out[side] = {"elevation_deg": math.degrees(math.asin(max(-1.0, min(1.0, _dot(d, frame["up"]))))),
                     "azimuth_deg": _azimuth(math.degrees(math.atan2(_dot(d, frame["forward"]), _dot(d, outward)))),
                     "elbow_deg": math.degrees(math.acos(max(-1.0, min(1.0, _dot(d, f))))),
                     "clavicle_elevation_deg": math.degrees(math.asin(max(-1.0, min(1.0, _dot(c, frame["up"]))))),
                     "hand_outward_m": hand_out, "hand_forward_m": _dot(_sub(bones[ha], frame["centre"]), frame["forward"])}
    return out


def _family_problems(family, m):
    """Pose-validity floors for the named movement (one side's measures).  [] = holds."""
    az, el = m["azimuth_deg"], m["elevation_deg"]
    if family == "forward_reach" and az < FAMILY_FORWARD_MIN:
        return ["named a forward reach but the upper arm points %s (azimuth %.1f deg; forward needs >= %.0f)" % ("BACKWARD" if az < 0 else "only slightly forward", az, FAMILY_FORWARD_MIN)]
    if family == "backward_reach" and az > FAMILY_BACKWARD_MAX:
        return ["named a backward reach but the azimuth is %.1f deg (needs <= %.0f)" % (az, FAMILY_BACKWARD_MAX)]
    if family == "cross_body" and (az < FAMILY_CROSS_MIN or m["hand_outward_m"] > 0.0):
        return ["named a cross-body reach but azimuth %.1f deg, hand %.3f m outward of the shoulder midpoint (needs azimuth >= %.0f and the hand across the midline)" % (az, m["hand_outward_m"], FAMILY_CROSS_MIN)]
    if family == "lateral_raise" and abs(az) > FAMILY_LATERAL_MAX_ABS:
        return ["named a lateral raise but the upper arm is %.1f deg out of the frontal plane" % az]
    if family == "overhead" and el < FAMILY_OVERHEAD_MIN:
        return ["named an overhead raise but the upper arm is only %.1f deg above horizontal (needs >= %.0f)" % (el, FAMILY_OVERHEAD_MIN)]
    return []


TWIST_MIN_DEG = 20.0     # a pose named a twist must turn the hand at least this far about the forearm (relative to its own untwisted base)
WRIST_MIN_DEG = 10.0     # a pose named a wrist bend must change the wrist angle at least this far


def _palm_roll(bones, side, ref_dir):
    """Signed angle of the palm-width direction (IndexProximal - LittleProximal) about the forearm axis, relative to ref_dir."""
    ax = _norm(_sub(bones[side + "Hand"], bones[side + "LowerArm"]))
    def flat(v):
        v = _sub(v, [ax[i] * _dot(v, ax) for i in range(3)])
        return _norm(v)
    a, b = flat(_norm(_sub(bones[side + "IndexProximal"], bones[side + "LittleProximal"]))), flat(ref_dir)
    return math.degrees(math.atan2(_dot(_cross(b, a), ax), max(-1.0, min(1.0, _dot(a, b)))))


def _wrist(bones, side):
    f = _norm(_sub(bones[side + "Hand"], bones[side + "LowerArm"])); h = _norm(_sub(bones[side + "MiddleProximal"], bones[side + "Hand"]))
    return math.degrees(math.acos(max(-1.0, min(1.0, _dot(f, h)))))


def _turn_problems(family, row, base, side, frame):
    b, p = base["bones"], row["bones"]
    if any(k not in p or k not in b for k in (side + "IndexProximal", side + "LittleProximal", side + "MiddleProximal")):
        return ["the capture has no finger bones to measure the hand turn"]
    if family == "twist" and "utwist" in row["name"]:
        # upper-arm twist: with the elbow bent it swings the FOREARM about the upper-arm axis (the palm need not roll about the forearm): measure that swing
        ax = _norm(_sub(p[side + "LowerArm"], p[side + "UpperArm"]))
        def flat(v):
            return _norm(_sub(v, [ax[i] * _dot(v, ax) for i in range(3)]))
        a1, b1 = flat(_norm(_sub(p[side + "Hand"], p[side + "LowerArm"]))), flat(_norm(_sub(b[side + "Hand"], b[side + "LowerArm"])))
        sw = math.degrees(math.atan2(_dot(_cross(b1, a1), ax), max(-1.0, min(1.0, _dot(a1, b1)))))
        row.setdefault("_measured", {})[side] = {"forearm_swing_about_upper_arm_deg": sw}
        return [] if abs(sw) >= TWIST_MIN_DEG else ["named an upper-arm twist but the forearm swung only %.1f deg about the upper arm" % sw]
    if family == "twist":
        roll = _palm_roll(p, side, _norm(_sub(b[side + "IndexProximal"], b[side + "LittleProximal"])))
        row.setdefault("_measured", {})[side] = {"palm_roll_deg": roll}
        return [] if abs(roll) >= TWIST_MIN_DEG else ["named a twist but the palm turned only %.1f deg about the forearm" % roll]
    dw = _wrist(p, side) - _wrist(b, side)
    row.setdefault("_measured", {})[side] = {"wrist_change_deg": dw}
    return [] if abs(dw) >= WRIST_MIN_DEG else ["named a wrist bend but the wrist angle changed only %.1f deg" % dw]


def _target_status(key, want, got):
    if want is None:
        return None
    if key == "azimuth_deg" and abs(want) >= 20.0 and abs(got) >= 10.0 and (want > 0) != (got > 0):
        return "WRONG_DIRECTION"
    return "REACHED" if abs(got - want) <= TOL_DEG else "NOT_REACHED"


def check_rows(rows):
    """[{name, bones, family?, target?}] -> the per-pose verdicts.  The first row named 'rest' supplies the body frame."""
    rest = next((r for r in rows if r.get("name") == "rest"), None)
    if rest is None:
        return {"schema": SCHEMA, "summary": {"state": "UNVERIFIED", "why": "no rest row: the body frame cannot be declared"}, "poses": []}
    frame = body_frame(rest["bones"])
    poses = []
    for r in rows:
        family = r.get("family") or V1_FAMILY.get(r["name"]) or ("elbow" if "elbow" in r["name"] else "other")
        meas = measure(r["bones"], frame)
        sides, problems = {}, []
        only = r.get("only")
        base = next((x for x in rows if x["name"] == "%s_fwd_elbow90" % only[0]), None) if only and family in ("twist", "wrist") else None
        for side in (only,) if only else ("Left", "Right"):
            m = meas[side]
            tgt = {k: _target_status(k, (r.get("target") or {}).get(k), m[k]) for k in ("elevation_deg", "azimuth_deg", "elbow_deg")}
            tgt = {k: v for k, v in tgt.items() if v}
            fam = _family_problems(family, m)
            if base is not None:
                fam += _turn_problems(family, r, base, side, frame)
            bad = [k for k, v in tgt.items() if v != "REACHED"]
            problems += ["%s %s: %s (wanted %.1f, got %.1f)" % (side, k, tgt[k], r["target"][k], m[k]) for k in bad] + ["%s: %s" % (side, p) for p in fam]
            sides[side] = {**{k: round(v, 3) for k, v in m.items()}, "target_status": tgt, "family_problems": fam, **((r.get("_measured") or {}).get(side) or {})}
        if r["name"] == "return_rest":
            worst = max(math.sqrt(sum((r["bones"][b][i] - rest["bones"][b][i]) ** 2 for i in range(3))) for b in rest["bones"] if b in r["bones"])
            if worst > RETURN_TOL_M:
                problems.append("return to rest differs from rest by %.4f m (tolerance %.4f)" % (worst, RETURN_TOL_M))
            sides["return_rest_max_bone_m"] = worst
        poses.append({"name": r["name"], "family": family, "only": only, "shoulder_variant": r.get("shoulder_variant"), "valid": not problems, "state": "VALID" if not problems else "INVALID_POSE", "problems": problems, "sides": sides})
    invalid = [p["name"] for p in poses if not p["valid"]]
    return {"schema": SCHEMA, "frame": frame, "tolerances": {"target_deg": TOL_DEG, "return_m": RETURN_TOL_M, "forward_min": FAMILY_FORWARD_MIN, "backward_max": FAMILY_BACKWARD_MAX,
            "cross_min": FAMILY_CROSS_MIN, "lateral_max_abs": FAMILY_LATERAL_MAX_ABS, "overhead_min": FAMILY_OVERHEAD_MIN},
            "summary": {"poses": len(poses), "valid": len(poses) - len(invalid), "invalid": invalid}, "poses": poses,
            "scope": "pose validity from captured bones only: not deformation, not appearance, not VRChat IK"}


def check_capture(meta_path):
    doc = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    return check_rows(doc.get("poses") or [])


if __name__ == "__main__":
    import sys
    print(json.dumps(check_capture(sys.argv[1]), indent=1))
