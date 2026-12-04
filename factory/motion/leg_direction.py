"""Leg-direction evidence, separate from unsigned flexion and garment quality.

Vectors are observed in the pelvis's local ROTATION frame (world distances,
no inverse scale), so rotating/moving the avatar cannot change the result.
The expected signed hinge and limits come from an independent, hash-bound
profile. The observed bad bind never authors its own pass criteria.
This checks declared samples only; it is not appearance or VR runtime approval.
"""
from __future__ import annotations

import hashlib
import json
import math

PROFILE_SCHEMA = "af-leg-direction-profile/2"
HISTORICAL_SCHEMA = "af-leg-direction-profile/1"
VALIDATOR = "leg_direction/2"
QUALIFICATION_SCHEMA = "af-leg-profile-qualification/1"
REACHED = ("REACHED", "NON_MONOTONIC_REACHED")
# A knee solve whose target is the validator's own signed reading cannot test that reading: the sign it aims for is the sign the check then finds.
INDEPENDENT_KNEE_MEASURES = ("unsigned_three_point",)
# What a qualification must show the check catching, each on a capture solved without the validator's formula.
REQUIRED_CONTROL_REASONS = ("reversed knee", "shin swings sideways, out of the hinge plane", "bend beyond the declared range")


def _number(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError("a finite number is required")
    return float(x)


def _unit(v):
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise ValueError("a three-component vector is required")
    v = [_number(x) for x in v]
    n = math.hypot(*v)
    if n < 1e-12:
        raise ValueError("zero-length direction")
    return [x / n for x in v]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]


def measure(sample, hinge_axis, direction_min_bend_deg):
    """The readings of one thigh and shin against one declared hinge.  All in degrees.

    PROJECTED AXIS.  `hinge_axis` is declared in the pelvis rotation frame and is not expected to be perpendicular to a real thigh (a rest thigh is itself angled, and it swings).  The axis this thigh would hinge
    about is h = the declared axis minus its component along the thigh, normalised.  A thigh within 60 degrees of the declared axis has no meaningful hinge and is refused.

      flexion_deg         the unsigned angle between thigh and shin
      signed_flexion_deg  the bend about h, positive when the shin swings backward; negative is a reversed knee
      off_axis_deg        the tilt of the thigh-shin plane away from h.  Poorly conditioned at small bends: a fixed offset of d degrees reads as about asin(sin d / sin flexion)
      out_of_plane_deg    the shin's angle out of the plane across h: the actual sideways swing, in degrees of the shin's direction, and well conditioned at any bend
    A nearly straight or fully folded leg has no plane, so signed_flexion_deg and off_axis_deg are None; out_of_plane_deg stays readable."""
    if sample.get("frame") != "pelvis_rotation_local_metres":
        raise ValueError("independent pelvis frame required; thigh-relative vectors can hide whole-leg twist")
    u, v, raw = _unit(sample["thigh_local"]), _unit(sample["shin_local"]), _unit(hinge_axis)
    minimum = _number(direction_min_bend_deg)
    if not 0 < minimum <= 5:
        raise ValueError("direction resolution must be in (0, 5] degrees")
    along = _dot(u, raw)
    if abs(along) > 0.5:
        raise ValueError("declared hinge is within 60 degrees of the observed thigh")
    h = _unit([x - along * y for x, y in zip(raw, u)])
    cosine = max(-1., min(1., _dot(u, v)))
    flex = math.degrees(math.acos(cosine))
    out = {"flexion_deg": flex, "signed_flexion_deg": None, "off_axis_deg": None, "out_of_plane_deg": math.degrees(math.asin(max(-1., min(1., abs(_dot(v, h)))))), "thigh_to_declared_hinge_deg": math.degrees(math.acos(max(-1., min(1., abs(along)))))}
    if min(flex, 180-flex) < minimum:
        return out
    cross = _cross(u, v)
    out["signed_flexion_deg"] = math.degrees(math.atan2(_dot(h, cross), cosine))
    out["off_axis_deg"] = math.degrees(math.acos(max(0., min(1., abs(_dot(_unit(cross), h))))))
    return out


# TWIST SCOPE (independent review 2026-11-08, record qualification-profile-v3.json): this validator's hinge is declared in the pelvis frame and does not follow the leg's twist (the rig's own hinge is 3.2 degrees
# off at zero twist and 19.1 at the imported rest twist), and joint positions cannot show twist at all.  So a sample is judged only when the capture shows, PER SAMPLE, that the leg is untwisted: the twist muscles the
# Humanoid reports are zero AND the thigh and shin bones, compared with the Humanoid's zero-muscle pose, are not rolled about their own length.  A sample without that record (UNKNOWN) or outside it (OUT_OF_SCOPE)
# keeps its readings as a diagnostic: it is never a PASS and never a FAIL of the check.
MAX_LEG_TWIST_DEG = 1.0          # bone roll about its own length; below the 3 degree reversal tolerance, so a twist this small cannot move a reading across a limit by itself
MAX_LEG_TWIST_MUSCLE = 1e-3      # Humanoid muscle units (1.0 = the full twist range)
TWIST_MUSCLES = ("Upper Leg Twist", "Lower Leg Twist")


def _q(x):
    if not isinstance(x, (list, tuple)) or len(x) != 4:
        raise ValueError("an xyzw quaternion is required")
    x = [_number(c) for c in x]
    n = math.sqrt(sum(c * c for c in x))
    if n < 1e-9:
        raise ValueError("zero quaternion")
    return [c / n for c in x]


def _qinv(q):
    return [-q[0], -q[1], -q[2], q[3]]


def _qmul(a, b):
    ax, ay, az, aw = a; bx, by, bz, bw = b
    return [aw*bx + ax*bw + ay*bz - az*by, aw*by - ax*bz + ay*bw + az*bx, aw*bz + ax*by - ay*bx + az*bw, aw*bw - ax*bx - ay*by - az*bz]


def _qrot(q, v):
    return _qmul(_qmul(q, [v[0], v[1], v[2], 0.0]), _qinv(q))[:3]


def _twist_deg(q_rel, axis_local):
    """The rotation q_rel's component about axis_local (swing-twist decomposition), in degrees, signed in (-180, 180]."""
    a = _unit(axis_local)
    p = _dot(q_rel[:3], a)
    if abs(p) < 1e-12 and abs(q_rel[3]) < 1e-12:      # a half turn about an axis across the bone: pure swing, no twist
        return 0.0
    t = math.degrees(2 * math.atan2(p, q_rel[3]))
    return (t + 180.0) % 360.0 - 180.0


def leg_twist(sample, reference):
    """{state, why, thigh_twist_deg, shin_twist_deg, muscles}.  state: IN_SCOPE | OUT_OF_SCOPE | UNKNOWN.
    `reference` is the capture's leg_twist_reference for this chain: the thigh's rotation relative to the pelvis and the shin's relative to the thigh in the Humanoid's zero-muscle pose.  The twist of each bone is
    the part of its rotation from that reference about the bone's own length (hip->knee, knee->ankle, in the bone's frame), so two legs with identical joint positions and different thigh roll read differently."""
    out = {"state": "UNKNOWN", "why": "", "thigh_twist_deg": None, "shin_twist_deg": None, "muscles": None}
    try:
        if not isinstance(reference, dict):
            raise ValueError("the capture records no zero-twist reference for this leg")
        mus = sample.get("leg_twist_muscles")
        if not isinstance(mus, dict) or any(k not in mus for k in TWIST_MUSCLES):
            raise ValueError("the sample records no leg twist muscles")
        out["muscles"] = {k: _number(mus[k]) for k in TWIST_MUSCLES}
        pelvis, upper, lower = _q(sample["pelvis_rotation_world_xyzw"]), _q(sample["upper_rotation_world_xyzw"]), _q(sample["lower_rotation_world_xyzw"])
        hip, knee, ankle = (sample[k] for k in ("hip_world_m", "knee_world_m", "ankle_world_m"))
        thigh_now, shin_now = _qmul(_qinv(pelvis), upper), _qmul(_qinv(upper), lower)
        thigh_rel = _qmul(_qinv(_q(reference["thigh_pelvis_local_xyzw"])), thigh_now)
        shin_rel = _qmul(_qinv(_q(reference["shin_thigh_local_xyzw"])), shin_now)
        out["thigh_twist_deg"] = _twist_deg(thigh_rel, _qrot(_qinv(upper), [_number(k) - _number(h) for k, h in zip(knee, hip)]))
        out["shin_twist_deg"] = _twist_deg(shin_rel, _qrot(_qinv(lower), [_number(a) - _number(k) for a, k in zip(ankle, knee)]))
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        out["why"] = "leg twist UNKNOWN: " + str(exc)
        return out
    over = [k for k in TWIST_MUSCLES if abs(out["muscles"][k]) > MAX_LEG_TWIST_MUSCLE]
    rolled = [n for n in ("thigh", "shin") if abs(out[n + "_twist_deg"]) > MAX_LEG_TWIST_DEG]
    if over or rolled:
        out["state"] = "OUT_OF_SCOPE"
        out["why"] = "leg twist outside the qualified zero-twist scope: " + ", ".join(["%s %.3f" % (k, out["muscles"][k]) for k in over] + ["%s rolled %.1f deg" % (n, out[n + "_twist_deg"]) for n in rolled])
    else:
        out["state"] = "IN_SCOPE"
    return out


def classify(row, limits):
    """One sample against explicit limits: (class, why).  PASS | FAIL | AMBIGUOUS.
    Order matters.  A reversed knee and a sideways swing are visible at any bend, so they FAIL first.  Below `reliable_bend_deg` the plane reading is dominated by a small fixed offset, so a tilt there proves nothing either
    way: the sample is AMBIGUOUS, never PASS.  From there on the plane must be within its limit and the bend within its range."""
    if row["signed_flexion_deg"] is not None and row["signed_flexion_deg"] < -_number(limits["reversal_tolerance_deg"]):
        return "FAIL", "reversed knee"
    if row["out_of_plane_deg"] > _number(limits["max_out_of_plane_deg"]):
        return "FAIL", "shin swings sideways, out of the hinge plane"
    # the unsigned bend needs no plane: a fully folded knee (180) has none, and it is still beyond a 165 degree limit.  It fails here rather than becoming non-blocking ambiguity.
    if row["flexion_deg"] > _number(limits["max_signed_flexion_deg"]):
        return "FAIL", "bend beyond the declared range"
    if row["flexion_deg"] < _number(limits["reliable_bend_deg"]) or row["off_axis_deg"] is None:
        return "AMBIGUOUS", "bend below the reliable range: the direction cannot be judged here"
    lo, hi = _number(limits["min_signed_flexion_deg"]), _number(limits["max_signed_flexion_deg"])
    if row["off_axis_deg"] > _number(limits["max_off_axis_deg"]):
        return "FAIL", "bend plane tilted away from the hinge"
    if not lo <= row["signed_flexion_deg"] <= hi:
        return "FAIL", "bend outside the declared range"
    return "PASS", ""


def pose_check(capture_row, sid, chain, profile, flexion_deg):
    """Is this sample the pose it is named for?  Problems, [] when it is.
    The target comes from the PROFILE (`sample_targets`), never from the capture.  The capture must keep one solver record per targeted joint (requested, achieved, residual, status, what it measured); the
    request must be the profile's target, the solver must have reached it within `target_tolerance_deg`, and for the knee the bones themselves must read it.  A knee135 sample that reached 45 is not knee135."""
    want = ((profile.get("sample_targets") or {}).get(sid) or {}).get(chain)
    if not isinstance(want, dict) or not want:
        return ["the profile declares no target pose for this sample"]
    tol = _number(profile["target_tolerance_deg"])
    solves = capture_row.get("solve") if isinstance(capture_row, dict) else None
    if not isinstance(solves, list):
        return ["the capture keeps no solver record (requested, achieved, status, residual)"]
    out = []
    for joint, key in (("knee", "knee_flexion_deg"), ("hip", "hip_flexion_deg")):
        if key not in want:
            continue
        target = _number(want[key])
        recs = [s for s in solves if isinstance(s, dict) and s.get("chain") == chain and s.get("joint") == joint]
        if len(recs) != 1:
            out.append("%s %s: %d solver records, one is required" % (chain, joint, len(recs)))
            continue
        s = recs[0]
        req, got, res = _number(s.get("requested_deg")), _number(s.get("achieved_deg")), _number(s.get("residual_deg"))
        if abs(req - target) > 1e-3:
            out.append("%s %s: the solver was requested %.1f, the profile declares %.1f" % (chain, joint, req, target))
        if s.get("status") not in REACHED:
            out.append("%s %s: the solver reports %s (achieved %.1f of %.1f)" % (chain, joint, s.get("status"), got, req))
        if abs(got - target) > tol or res > tol:
            out.append("%s %s: achieved %.1f, residual %.2f, outside %.2f of %.1f" % (chain, joint, got, res, tol, target))
        if joint == "knee":
            if s.get("measure") not in INDEPENDENT_KNEE_MEASURES:
                out.append("%s knee: solved by %s, which is the validator's own reading or unknown; the target must be independent of the check" % (chain, s.get("measure")))
            if abs(flexion_deg - target) > tol:
                out.append("%s knee: the bones read %.1f, not %.1f" % (chain, flexion_deg, target))
    return out


LIMIT_FIELDS = ("hinge_axis", "max_off_axis_deg", "max_out_of_plane_deg", "reliable_bend_deg", "reversal_tolerance_deg", "min_signed_flexion_deg", "max_signed_flexion_deg", "direction_min_bend_deg")


def assess(capture, profile, chains):
    """Recompute declared samples; no default anatomy, limits or successful result.
    Required samples must each be PASS for the check to pass: an AMBIGUOUS required sample leaves it UNVERIFIED.  With `assess_all_transition_frames`, every frame is classified too: a failing frame fails the check, and
    a low-bend frame stays ambiguous without blocking, because a continuous motion must pass through straight."""
    problems, failures, ambiguous, measured = [], [], [], {}
    try:
        if not isinstance(profile, dict) or profile.get("schema") != PROFILE_SCHEMA:
            raise ValueError("a %s profile is required (%s is history, and is not assessed by this validator)" % (PROFILE_SCHEMA, HISTORICAL_SCHEMA))
        if not chains or set(chains) != set(profile["chains"]):
            raise ValueError("profile must cover exactly the declared leg chains")
        required = profile["required_samples"]
        if not isinstance(required, dict) or set(required) != set(chains):
            raise ValueError("required_samples must name each chain's own samples")
        for names in required.values():
            if not isinstance(names, list) or not names or any(not isinstance(x, str) or not x for x in names) or len(set(names)) != len(names):
                raise ValueError("profile must declare distinct required pose/frame samples for each chain")
        samples, rows = {}, {}
        for group, key, prefix in (("poses", "pose", "pose:"), ("transition", "frame", "frame:")):
            for row in capture.get(group, []):
                sid = prefix + str(row[key])
                if sid in samples:
                    raise ValueError("duplicate leg sample: " + sid)
                samples[sid] = row.get("leg_motion")
                rows[sid] = row
        twist_refs = capture.get("leg_twist_reference")
        every = bool(profile.get("assess_all_transition_frames"))
        if every and not capture.get("transition"):
            problems.append("the profile requires the transition frames and the capture has none")
        for chain in chains:
            base = profile["chains"][chain]
            names = list(required[chain])
            extra = [sid for sid in samples if every and sid.startswith("frame:") and sid not in names]
            for sid in names + extra:
                label = sid + "/" + chain
                try:
                    limits = {**base, **base.get("samples", {}).get(sid, {})}
                    missing = [f for f in LIMIT_FIELDS if f not in limits]
                    if missing:
                        raise ValueError("limits missing: " + ", ".join(missing))
                    row = measure(samples[sid][chain], limits["hinge_axis"], limits["direction_min_bend_deg"])
                    kind, why = classify(row, limits)
                    tw = leg_twist(samples[sid][chain], twist_refs.get(chain) if isinstance(twist_refs, dict) else None)
                    if tw["state"] != "IN_SCOPE":
                        # outside the qualified zero-twist scope, or not shown to be inside it: the reading is kept as a diagnostic and is neither a pass nor a failure of the check
                        measured[label] = {**row, "class": "TWIST_" + tw["state"], "why": tw["why"], "diagnostic_class": kind, "diagnostic_why": why, "leg_twist": tw, "required": sid in names}
                        problems.append(label + ": " + tw["why"] + " (reading kept as a diagnostic)")
                        continue
                    measured[label] = {**row, "class": kind, "why": why, "required": sid in names, "leg_twist": tw}
                    if sid in names and sid.startswith("pose:"):
                        # a required pose must be the pose it names; a failure seen in it is still a failure, a pass or an ambiguity in the wrong pose is neither
                        off = pose_check(rows[sid], sid, chain, profile, row["flexion_deg"])
                        measured[label]["pose_check"] = {"ok": not off, "problems": off, "achieved_from_bones_deg": row["flexion_deg"]}
                        if off:
                            problems.append(label + ": not the requested pose: " + "; ".join(off))
                            if kind != "FAIL":
                                measured[label]["class"] = "NOT_THE_REQUESTED_POSE"
                                continue
                    if kind == "FAIL":
                        failures.append(label + ": " + why)
                    elif kind == "AMBIGUOUS":
                        ambiguous.append(label)
                        if sid in names:
                            problems.append(label + ": " + why)
                except (KeyError, TypeError, ValueError, OverflowError, AttributeError) as exc:
                    problems.append(label + ": missing or invalid bone evidence (" + str(exc) + ")")
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError) as exc:
        problems.append(str(exc))
    return {"status": "FAIL" if failures else "UNVERIFIED" if problems else "PASS", "validator": VALIDATOR, "problems": problems, "failures": failures, "ambiguous": ambiguous, "measured": measured,
            "scope": "declared leg-direction samples with untwisted legs only (thigh and shin roll within %.1f deg, twist muscles within %g); appearance and VR runtime remain separate" % (MAX_LEG_TWIST_DEG, MAX_LEG_TWIST_MUSCLE)}


def profile_digest(profile):
    """The profile's content without its qualification block: what a qualification record names."""
    return hashlib.sha256(json.dumps({k: v for k, v in profile.items() if k != "qualification"}, sort_keys=True).encode()).hexdigest()


def qualification(profile, load):
    """{state, problems}.  QUALIFIED only when the profile says so AND a hash-bound record by someone other than the profile's author names this exact profile and shows it catching a reversed knee, a sideways
    swing and an over-range bend, and passing a clean bend, ON EVERY DECLARED CHAIN, on control captures whose knees were NOT solved with the validator's own formula.  The clean control may not be one of the
    judged samples; every control capture records the tool bytes its job loaded (one identity for all); each chain's hinge axis has an accepted review with evidence (2026-11-07 review of profile v3).
    The controls are re-classified now; the record's word is not taken.
    `load(ref)` returns the parsed JSON of a {path, sha256} reference, raising when it is missing or changed.  Anything else is NOT_QUALIFIED: its measurements are diagnostics, never completion evidence."""
    q = profile.get("qualification") if isinstance(profile, dict) else None
    if not isinstance(q, dict):
        return {"state": "NOT_QUALIFIED", "problems": ["the profile records no qualification"]}
    if q.get("state") != "QUALIFIED":
        return {"state": "NOT_QUALIFIED", "problems": ["the profile is %s%s" % (q.get("state"), (": " + str(q["why"])) if q.get("why") else "")]}
    problems, notes = [], []
    try:
        rec = load(q.get("record"))
        author = profile.get("author")
        if not isinstance(author, str) or not author:
            problems.append("the profile names no author, so an independent qualifier cannot be shown")
        if rec.get("schema") != QUALIFICATION_SCHEMA or rec.get("verdict") != "QUALIFIED":
            problems.append("the qualification record is not a %s QUALIFIED verdict" % QUALIFICATION_SCHEMA)
        if rec.get("profile_digest") != profile_digest(profile):
            problems.append("the qualification record names another version of this profile")
        if not rec.get("qualifier") or rec.get("qualifier") == author:
            problems.append("the profile was qualified by its own author")
        seen = set()
        judged = {s for names in (profile.get("required_samples") or {}).values() for s in names}
        tool_ids = set()
        for chain in profile["chains"]:
            # the hinge each chain is judged against needs its own reviewed provenance (independent review 2026-11-07), not only the profile author's word
            hv = (rec.get("hinge_axis_review") or {}).get(chain)
            if not isinstance(hv, dict) or hv.get("verdict") != "ACCEPTED" or not hv.get("evidence"):
                problems.append("the %s hinge axis has no accepted review with evidence" % chain)
        for c in rec.get("controls") or []:
            cap = load(c.get("capture"))
            how = str(cap.get("knee_targets") or "")
            if not how or how.lower().startswith("signed"):
                problems.append("control %s: its knees were solved with the validator's signed formula, or it does not say how" % c.get("name"))
                continue
            # a control is bound to the tool bytes the capture job itself loaded; every control of one qualification ran on the same tools
            loaded = cap.get("capture_tools_loaded")
            if not isinstance(loaded, dict) or not loaded:
                problems.append("control %s: the capture records no capture_tools_loaded identity" % c.get("name"))
                continue
            tool_ids.add(json.dumps(loaded, sort_keys=True))
            sid, chain = c["sample"], c["chain"]
            if c.get("expect") == "PASS" and sid in judged:
                problems.append("control %s: the clean control %s is also a judged sample" % (c.get("name"), sid))
                continue
            pre, _, key = sid.partition(":")
            row = next((r for r in cap.get({"pose": "poses", "frame": "transition"}[pre]) or [] if str(r.get(pre)) == key), None)
            base = profile["chains"][chain]
            limits = {**base, **base.get("samples", {}).get(sid, {})}
            # a control qualifies the check only inside the scope it is qualified for, shown per sample (2026-11-08: suite v5, identical joint positions to v4, measured the sideways controls at a 30 degree
            # thigh twist and the bone-set fold controls with twist muscles 0.73 / 0.46, which the unmeasured v4 captures could not show)
            tw = leg_twist(row["leg_motion"][chain], (cap.get("leg_twist_reference") or {}).get(chain))
            if tw["state"] != "IN_SCOPE":
                problems.append("control %s: %s" % (c.get("name"), tw["why"]))
                continue
            kind, why = classify(measure(row["leg_motion"][chain], limits["hinge_axis"], limits["direction_min_bend_deg"]), limits)
            if (kind, why) != (c.get("expect"), c.get("expect_reason", "")):
                problems.append("control %s: expected %s %s, the check gives %s %s" % (c.get("name"), c.get("expect"), c.get("expect_reason", ""), kind, why))
                continue
            seen.add((chain, kind, why))
        if len(tool_ids) > 1:
            problems.append("the controls ran on %d different capture-tool identities" % len(tool_ids))
        for chain in profile["chains"]:                                       # every declared chain, not only the left leg (independent review 2026-11-07)
            for reason in REQUIRED_CONTROL_REASONS:
                if (chain, "FAIL", reason) not in seen:
                    problems.append("no %s control shows the check failing a %s" % (chain, reason))
            if (chain, "PASS", "") not in seen:
                problems.append("no %s control shows the check passing a clean bend" % chain)
    except (KeyError, TypeError, ValueError, AttributeError, OSError) as exc:
        problems.append("qualification evidence missing or invalid (%s)" % exc)
    return {"state": "NOT_QUALIFIED" if problems else "QUALIFIED", "problems": problems, "scope": "zero leg twist (assess() judges only samples shown to be untwisted)", "notes": notes}


def derived_obligations(comp):
    """Actual declared Humanoid chain bones, or explicit custom leg chains.

    No component-name heuristic: a part named 'legs' does not invent anatomy.
    Custom chains are declared in part.leg_motion.chains and captured by name.
    """
    result = []
    for part in (comp or {}).get("parts", []):
        bones = set((part.get("selector") or {}).get("bones") or [])
        declared = part.get("leg_motion") or {}
        chains = [side for side in ("Left", "Right")
                  if {side + suffix for suffix in ("UpperLeg", "LowerLeg", "Foot")} <= bones]
        for chain in declared.get("chains") or []:
            if chain not in chains:
                chains.append(chain)
        if chains:
            item = "leg_direction:" + part["id"]
            result.append({"id": item + "|rig_movement", "item": item, "kind": "rig_movement",
                           "needs": {"validator": VALIDATOR, "chains": list(chains), "profile": declared.get("profile")},
                           "part": part["id"]})
    return result
