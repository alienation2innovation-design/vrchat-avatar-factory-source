"""Four-digit opposable hand: measurement, contract, certificate guard.

Zyvrax remains FOUR digits. The Gate `thumb_opposition` already exists
in `factory/motion/gates.py` and reads `hands.thumb_opposition_deg`,
but nothing in this repository computed that fact. This module is the
measurement.

PURE HOST-SIDE PYTHON. Bone and pose facts arrive as dicts; Blender is
never imported. The Lead authors the Blender stage; these numbers are
what that stage is judged against.

THE FIVE OPPOSITION COMPONENTS (see docs/w2/HAND-SPECIFICATION.md):

  O1  thumb_opposition_deg            >= 30°   out of the finger plane
  O2  thumb_opposition_margin_ratio   >= 4.0   over worst finger OOP
  O3  thumb_base_proximal_fraction    <= -0.25 defeats a rotated finger
  O4  thumb_flexion_plane_deg         >= 45°   bend axes must differ
      DEFECTIVE AS IMPLEMENTED (Gary, 2026-09-05): both
      operands are bone ROLLS. The roll-free measurement is
      reported beside it as thumb_flexion_plane_roll_free_deg
      by factory/motion/o4.py, and is NOT yet gated because
      it scores a planar paw at 90 deg. Gary must rule on
      what O4 compares. docs/r14/ZYVRAX-O4-REPAIR.md.
  O5  thumb_pinch_gap_mm              <= 5.0   functional pinch

O3 is the component that makes "rotate a finger and call it a thumb"
impossible: rotating a bone does not move its head.

EVERY ONE OF THOSE FIVE IS BONE ARITHMETIC, and that is the hole this
module went through. A generation was promoted with
`thumb_opposition PASS 31.99994`, `thumb_flexion_plane PASS
82.645679` and `thumb_base_proximal PASS -0.282` recorded for both
hands, and was rolled back 62 minutes later because at the pinch pose
the digits were inside one another. No vertex was consulted by any of
those numbers. `evaluate_deformation` is where the surface is asked
about, and since the hand contract's 1.1.0 the rule it reads is
`distal_cross_digit_self_intersections` -- two different digits in the
same space above the crotch -- rather than the total crossing count,
which a correct hand also makes.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from factory.motion import o4 as o4_mod

PASS = "PASS"
FAIL = "FAIL"
UNMEASURED = "UNMEASURED"
NOT_APPLICABLE = "NOT_APPLICABLE"

CERTIFIED = "HAND_CERTIFIED"
REFUSED = "HAND_REFUSED"

FINGER_NAMES = ("Index", "Middle", "Little")
THUMB_NAME = "Thumb"
DEFAULT_DIGITS = (THUMB_NAME,) + FINGER_NAMES

HANDS_DIR = Path("contracts") / "hands"

#: Gate thresholds reused from gates.py / HAND-SPECIFICATION — not invented.
DEFAULT_OPPOSITION_THRESHOLDS = {
    "thumb_opposition": {
        "fact": "thumb_opposition_deg", "kind": "ge", "limit": 30.0,
        "unit": "degrees out of the digit plane",
    },
    "thumb_opposition_margin": {
        "fact": "thumb_opposition_margin_ratio", "kind": "ge", "limit": 4.0,
        "unit": "ratio vs worst finger out-of-plane",
    },
    "thumb_base_proximal": {
        "fact": "thumb_base_proximal_fraction", "kind": "le", "limit": -0.25,
        "unit": "fraction of palm length along F",
    },
    "thumb_flexion_plane": {
        "fact": "thumb_flexion_plane_deg", "kind": "ge", "limit": 45.0,
        "unit": "degrees between bend axes",
    },
    "thumb_pinch_gap": {
        "fact": "thumb_pinch_gap_mm", "kind": "le", "limit": 5.0,
        "unit": "mm",
    },
}

#: Required for the professional-hand certificate. Pinch may be
#: UNMEASURED on a rest-only survey and that still refuses — same rule
#: the motion certificate uses.
REQUIRED_OPPOSITION = (
    "thumb_opposition",
    "thumb_opposition_margin",
    "thumb_base_proximal",
    "thumb_flexion_plane",
    "thumb_pinch_gap",
)


class HandContractError(Exception):
    """A hand contract that cannot be trusted. Carries every problem."""

    def __init__(self, message, problems=None):
        super().__init__(message)
        self.problems = list(problems or [])


# ---------------------------------------------------------------------
# Vector arithmetic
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


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _angle_deg(a, b) -> float:
    ca = _unit(a)
    cb = _unit(b)
    return math.degrees(math.acos(_clamp(_dot(ca, cb), -1.0, 1.0)))


# ---------------------------------------------------------------------
# Palm frame — fingers only, so the thumb never defines its own plane
# ---------------------------------------------------------------------

def palm_frame(bones: dict) -> dict:
    """Build (F, S, N) from the three fingers and the wrist.

    F = unit mean of finger Proximal directions.
    S = knuckle-row direction (Index - Little), orthogonalised against F.
    N = F × S, signed so the wrist sits on +N (volar).
    Palm length P = distance from wrist to knuckle-row centroid, in mm.
    """
    fingers = []
    knuckles = []
    for name in FINGER_NAMES:
        bone = bones.get(f"{name}Proximal")
        if bone is None:
            raise HandContractError(
                f"palm_frame needs {name}Proximal",
                [f"missing bone: {name}Proximal"])
        fingers.append(_unit(bone["direction"]))
        knuckles.append(list(bone["head"]))

    hand = bones.get("Hand")
    if hand is None or "head" not in hand:
        raise HandContractError(
            "palm_frame needs Hand.head as the wrist",
            ["missing bone: Hand"])
    wrist = list(hand["head"])

    f_mean = [0.0, 0.0, 0.0]
    for d in fingers:
        f_mean = _add(f_mean, d)
    F = _unit(f_mean)

    knuckle_centroid = [
        sum(k[i] for k in knuckles) / float(len(knuckles))
        for i in range(3)
    ]
    # Across the row toward Index.
    s_raw = _sub(knuckles[0], knuckles[2])  # Index - Little
    s_rej = _sub(s_raw, _scale(F, _dot(s_raw, F)))
    if _norm(s_rej) <= 1e-12:
        # Degenerate row: invent an axis orthogonal to F.
        helper = (1.0, 0.0, 0.0) if abs(F[0]) < 0.9 else (0.0, 1.0, 0.0)
        s_rej = _cross(F, helper)
    S = _unit(s_rej)
    N = _unit(_cross(F, S))

    wrist_from_knuckles = _sub(wrist, knuckle_centroid)
    if _dot(wrist_from_knuckles, N) < 0.0:
        N = _scale(N, -1.0)
        S = _scale(S, -1.0)

    palm_length_mm = _norm(wrist_from_knuckles) * 1000.0
    if palm_length_mm <= 0.0:
        raise HandContractError(
            "palm length is zero", ["wrist coincides with knuckle row"])

    return {
        "F": F,
        "S": S,
        "N": N,
        "knuckle_centroid": knuckle_centroid,
        "wrist": wrist,
        "palm_length_mm": palm_length_mm,
        "finger_directions": {
            name: list(fingers[i]) for i, name in enumerate(FINGER_NAMES)
        },
    }


def measure_opposition(bones: dict) -> dict:
    """Compute O1–O4 (and historical control) from rest bone geometry.

    `thumb_pinch_gap_mm` is a posed fact and is NOT invented here — the
    caller adds it from a pinch sweep, or the certificate reports
    UNMEASURED.
    """
    frame = palm_frame(bones)
    F, N = frame["F"], frame["N"]
    thumb = bones.get("ThumbProximal")
    if thumb is None:
        raise HandContractError(
            "measure_opposition needs ThumbProximal",
            ["missing bone: ThumbProximal"])

    thumb_dir = _unit(thumb["direction"])
    # O1: asin of the metacarpal direction on N (out of the finger plane).
    o1 = math.degrees(math.asin(_clamp(_dot(thumb_dir, N), -1.0, 1.0)))
    o1_abs = abs(o1)

    finger_oop = []
    for name in FINGER_NAMES:
        d = _unit(bones[f"{name}Proximal"]["direction"])
        finger_oop.append(abs(math.degrees(
            math.asin(_clamp(_dot(d, N), -1.0, 1.0)))))
    worst_finger = max(finger_oop) if finger_oop else 0.0
    # Margin against plane-fit noise. Floor the denominator so a
    # perfectly flat finger row does not explode the ratio; a real
    # thumb still clears 4.0 against a 1° floor.
    o2 = o1_abs / max(worst_finger, 1.0)

    # O3: base position along F as a fraction of palm length.
    # Positive = distal of the knuckle row (today's paw). Required ≤ -0.25.
    base_delta = _sub(thumb["head"], frame["knuckle_centroid"])
    o3 = (_dot(base_delta, F) * 1000.0) / frame["palm_length_mm"]

    # O4, AND THE MEASUREMENT THAT SAYS IT CANNOT SIMPLY BE SWAPPED.
    #
    # Gary's ruling of 2026-09-05: O4 "is DEFECTIVE AS IMPLEMENTED, not
    # waived and not weakened", because `bend_axis` is `bone.x_axis` --
    # a pure function of bone ROLL -- for EVERY bone, thumb and fingers
    # alike. `factory.motion.o4` is the roll-free replacement: both
    # operands from heads, tails and one target point, so no roll can
    # reach the number at all.
    #
    # IT IS REPORTED HERE AND IT DOES NOT YET DRIVE THE GATE, and that
    # is a refusal to weaken the gate rather than a reluctance to fix
    # it. Measured on the paw fixture family, the roll-free reading
    # DECREASES MONOTONICALLY as opposition increases -- 90.000000 deg
    # at 0 deg of opposition, 50.06 at 10, 22.53 at 30, 15.15 at 50 --
    # so a perfectly planar paw, the exact fake this component exists
    # to refuse, scores the MAXIMUM the metric can return and clears
    # the 45 deg floor by the largest possible margin. That is
    # structural, not a fixture artefact: if the thumb chain and its
    # target are coplanar with the fingers, cross(reach, toward) IS the
    # palm normal and the finger flexion hinges lie exactly in the palm
    # plane, so the angle is exactly 90 deg.
    #
    # Re-pointing `>= 45` is Gary's call and not this module's. Until
    # he rules, the gated key keeps its old value -- which he has
    # already called defective -- and the honest measurement sits
    # beside it under its own name. See docs/r14/ZYVRAX-O4-REPAIR.md.
    roll_free = o4_mod.flexion_plane(bones, frame)

    # The SUPERSEDED reading, kept because it is what the gate still
    # reads. It is a roll, and a roll-only edit that moves no vertex
    # moves it across the threshold.
    thumb_bend = thumb.get("bend_axis")
    finger_bends = []
    for name in FINGER_NAMES:
        axis = bones[f"{name}Proximal"].get("bend_axis")
        if axis is not None:
            finger_bends.append(_unit(axis))
    if thumb_bend is None or not finger_bends:
        o4 = None
    else:
        mean_bend = [0.0, 0.0, 0.0]
        for b in finger_bends:
            mean_bend = _add(mean_bend, b)
        o4 = _angle_deg(thumb_bend, mean_bend)
        # Bend axes are axial: 180° means the same plane. Fold to [0, 90].
        if o4 > 90.0:
            o4 = 180.0 - o4

    # Historical control (q10): plain angle to mean finger direction.
    # Kept for comparison; never gated on — cannot tell opposition from splay.
    mean_finger = [0.0, 0.0, 0.0]
    for name in FINGER_NAMES:
        mean_finger = _add(
            mean_finger, _unit(bones[f"{name}Proximal"]["direction"]))
    mean_finger = _unit(mean_finger)
    historical = _angle_deg(thumb_dir, mean_finger)

    return {
        "thumb_opposition_deg": round(o1_abs, 6),
        "thumb_opposition_signed_deg": round(o1, 6),
        "thumb_opposition_margin_ratio": round(o2, 6),
        "thumb_base_proximal_fraction": round(o3, 6),
        # SUPERSEDED / NON-AUTHORITATIVE AS A MEASUREMENT, and still the
        # gated key. Derived from bend_axis (= bone.x_axis = bone roll)
        # on BOTH operands. Gary's ruling of 2026-09-05 calls this
        # implementation defective; docs/r14/ZYVRAX-O4-REPAIR.md carries
        # the replacement and the reason it is not yet wired here.
        "thumb_flexion_plane_deg": (
            None if o4 is None else round(o4, 6)),
        # The ROLL-FREE measurement. Reported, never gated. Both
        # operands derived from heads, tails and one target point.
        "thumb_flexion_plane_roll_free_deg": (
            roll_free["thumb_flexion_plane_deg"]),
        "thumb_flexion_plane_report": roll_free,
        "finger_out_of_plane_deg": {
            name: round(finger_oop[i], 6)
            for i, name in enumerate(FINGER_NAMES)
        },
        "worst_finger_out_of_plane_deg": round(worst_finger, 6),
        "historical_thumb_vs_mean_finger_deg": round(historical, 6),
        "palm_length_mm": round(frame["palm_length_mm"], 6),
        "palm_frame": {
            "F": [round(x, 9) for x in F],
            "S": [round(x, 9) for x in frame["S"]],
            "N": [round(x, 9) for x in N],
        },
    }


# ---------------------------------------------------------------------
# Gate evaluation over opposition facts
# ---------------------------------------------------------------------

def _compare(kind: str, measured, limit) -> bool:
    if kind == "ge":
        return measured >= limit
    if kind == "le":
        return measured <= limit
    if kind == "eq":
        return measured == limit
    raise ValueError(f"unknown kind: {kind!r}")


def evaluate_opposition(facts: dict, thresholds=None) -> dict:
    """Per-component PASS / FAIL / UNMEASURED for O1–O5."""
    thresholds = thresholds or DEFAULT_OPPOSITION_THRESHOLDS
    rows = {}
    for name, spec in thresholds.items():
        key = spec["fact"]
        value = facts.get(key)
        if value is None:
            rows[name] = {
                "gate": name, "status": UNMEASURED,
                "missing": [key], "limit": spec["limit"],
                "unit": spec.get("unit"),
            }
            continue
        ok = _compare(spec["kind"], float(value), float(spec["limit"]))
        rows[name] = {
            "gate": name,
            "status": PASS if ok else FAIL,
            "measured": float(value),
            "limit": float(spec["limit"]),
            "kind": spec["kind"],
            "unit": spec.get("unit"),
        }
    return rows


def professional_hand_certificate(facts: dict, contract: dict) -> dict:
    """HAND_CERTIFIED or HAND_REFUSED for a four-digit professional hand.

    A parallel pseudo-thumb must NOT receive this certificate unless the
    contract explicitly declares `limited_non_humanoid: true` with an
    approver and a date. Waiving via NOT_APPLICABLE on a humanoid
    contract is refused by `lint_humanoid_thumb_waiver` instead.
    """
    if contract.get("limited_non_humanoid") is True:
        return {
            "status": REFUSED,
            "why": "limited_non_humanoid contracts do not receive the "
                   "professional-hand certificate; they are a declared "
                   "exception, not a pass",
            "required_failed": [],
            "gates": {},
        }

    thresholds = dict(DEFAULT_OPPOSITION_THRESHOLDS)
    overrides = contract.get("opposition_thresholds") or {}
    for name, row in overrides.items():
        if name in thresholds:
            thresholds[name] = {**thresholds[name], **row}

    gates = evaluate_opposition(facts, thresholds)

    # Cross-cutting deformation facts the certificate also requires.
    deform = evaluate_deformation(facts, contract)
    gates.update(deform)

    required = list(REQUIRED_OPPOSITION) + [
        "no_digit_interpenetration",
        "no_cross_digit_weights",
        "palm_area_fraction",
    ]
    # thumb_web_integrity is PROVISIONAL — observational, never a
    # release requirement (HAND-SPECIFICATION). So is
    # `self_intersections` since the contract's 1.1.0: it is measured
    # and reported, and the limit as written refuses a correct hand.
    required_failed = []
    required_unmeasured = []
    for name in required:
        row = gates.get(name)
        if row is None:
            required_unmeasured.append(name)
            continue
        if row["status"] == FAIL:
            required_failed.append(name)
        elif row["status"] == UNMEASURED:
            required_unmeasured.append(name)
        elif row["status"] == NOT_APPLICABLE:
            required_failed.append(name)

    refusals = []
    if required_failed:
        refusals.append(f"required gates are RED: {required_failed}")
    if required_unmeasured:
        refusals.append(
            f"required gates have no evidence (UNMEASURED is never "
            f"PASS): {required_unmeasured}")

    status = CERTIFIED if not refusals else REFUSED
    return {
        "status": status,
        "required_failed": required_failed + [
            # Unmeasured required gates refuse exactly as red ones do,
            # and are named so the permanent-regression test can see them.
            n for n in required_unmeasured
            if n in REQUIRED_OPPOSITION
        ],
        "required_unmeasured": required_unmeasured,
        "refusals": refusals,
        "gates": gates,
        "digit_count": contract.get("digit_count"),
    }


# ---------------------------------------------------------------------
# Humanoid waiver lint — stops quiet re-certification of the paw
# ---------------------------------------------------------------------

def lint_humanoid_thumb_waiver(motion_contract: dict) -> list:
    """Refuse a humanoid contract that waives thumb_opposition without
    declaring itself a limited non-humanoid archetype.

    This is the line that stops the paw being quietly re-certified by
    editing a JSON file.
    """
    applies = motion_contract.get("applies_to") or []
    humanoidish = any(
        isinstance(a, str) and "humanoid" in a.lower()
        for a in applies
    )
    if not humanoidish:
        return []

    na = motion_contract.get("not_applicable") or []
    waives = any(
        isinstance(row, dict) and row.get("gate") == "thumb_opposition"
        for row in na
    )
    if not waives:
        return []

    if motion_contract.get("limited_non_humanoid") is True:
        if not motion_contract.get("limited_non_humanoid_approved_by"):
            return [
                "limited_non_humanoid is true but names no approver; "
                "a waiver without an owner is not a waiver"
            ]
        if not motion_contract.get("limited_non_humanoid_approved_utc"):
            return [
                "limited_non_humanoid is true but names no approval date"
            ]
        return []

    return [
        "thumb_opposition may not be waived by a humanoid contract "
        "unless limited_non_humanoid is true with an approver and a "
        "date; silent NOT_APPLICABLE re-certifies a parallel "
        "pseudo-thumb"
    ]


# ---------------------------------------------------------------------
# Gesture matrix evaluation
# ---------------------------------------------------------------------

def evaluate_gesture(name: str, pose_facts: dict, contract: dict) -> dict:
    """PASS/FAIL one gesture or opposition probe against the contract."""
    matrix = contract["gesture_matrix"]
    if name in matrix.get("vrchat_gestures", {}):
        spec = matrix["vrchat_gestures"][name]
    elif name in matrix.get("opposition_probes", {}):
        spec = matrix["opposition_probes"][name]
    else:
        raise HandContractError(
            f"unknown gesture {name!r}",
            [f"gesture not in matrix: {name}"])

    # THE GUARD READS THE DISTAL CROSS-DIGIT COUNT, NOT THE TOTAL.
    # It used to read `self_intersections`, at a time when nothing
    # measured that fact and the check therefore never fired. It fires
    # now, and on the total it would fail every gesture on every build
    # this lineage has: a full curl is 195 degrees across three joints
    # and linear blend skinning creases a CORRECT surface into itself
    # at that angle -- 21 crossings on the repaired master, 111 on the
    # build that was rolled back. Two different digits inside each
    # other above their roots is the half with no benign reading, and
    # it is the half that separates those two builds at zero.
    interpenetration = pose_facts.get(
        "distal_cross_digit_self_intersections")
    if interpenetration is None:
        return {
            "gesture": name, "status": UNMEASURED,
            "why": "missing fact: distal_cross_digit_self_intersections",
            "missing": ["distal_cross_digit_self_intersections"],
        }
    if int(interpenetration) != 0:
        return {
            "gesture": name, "status": FAIL,
            "why": (f"two digits occupy the same space above the "
                    f"crotch: "
                    f"distal_cross_digit_self_intersections="
                    f"{interpenetration}"),
            "measured": int(interpenetration),
            "limit": 0,
        }

    criteria = spec.get("criteria") or {}
    for key, rule in criteria.items():
        measured = pose_facts.get(key)
        if measured is None:
            return {
                "gesture": name, "status": UNMEASURED,
                "why": f"missing fact: {key}", "missing": [key],
            }
        kind = rule["kind"]
        limit = rule["limit"]
        if kind == "signed_opposite":
            # object_hold: thumb and fingers must sit on opposite sides
            # of the held axis. The paired fact is named in the rule.
            other_key = rule["other"]
            other = pose_facts.get(other_key)
            if other is None:
                return {
                    "gesture": name, "status": UNMEASURED,
                    "why": f"missing fact: {other_key}",
                    "missing": [other_key],
                }
            if float(measured) * float(other) >= 0.0:
                return {
                    "gesture": name, "status": FAIL,
                    "why": "thumb and fingers are on the same side of "
                           "the held axis; a non-opposable hand cannot "
                           "enclose",
                    "measured": {
                        key: float(measured), other_key: float(other),
                    },
                }
            continue
        if not _compare(kind, float(measured), float(limit)):
            return {
                "gesture": name, "status": FAIL,
                "why": rule.get("why") or (
                    f"{key}={measured} does not satisfy {kind} {limit}"),
                "measured": float(measured),
                "limit": float(limit),
            }
    return {"gesture": name, "status": PASS, "why": "all criteria held"}


# ---------------------------------------------------------------------
# Deformation / contamination / web / palm
# ---------------------------------------------------------------------

def evaluate_deformation(facts: dict, contract: dict) -> dict:
    """Cross-cutting mesh criteria the hand contract requires."""
    thresholds = contract.get("deformation_thresholds") or {}
    rows = {}

    # DIGIT INTERPENETRATION — must be zero, and it is the rule.
    # Two DIFFERENT digits occupying the same space above the crotch.
    key = "distal_cross_digit_self_intersections"
    dcd = facts.get(key)
    if dcd is None:
        rows["no_digit_interpenetration"] = {
            "gate": "no_digit_interpenetration", "status": UNMEASURED,
            "missing": [key],
        }
    else:
        rows["no_digit_interpenetration"] = {
            "gate": "no_digit_interpenetration",
            "status": PASS if int(dcd) == 0 else FAIL,
            "measured": int(dcd), "limit": 0, "kind": "eq",
            "overlap_mm": facts.get(
                "worst_distal_cross_digit_overlap_mm"),
        }

    # THE TOTAL — measured, reported, and OBSERVATIONAL. The contract
    # says why in as many words: a full curl creases a correct hand
    # into itself, the repaired master reads 21 at a fist and the
    # rolled-back build reads 111, and refusing on the total refuses
    # both. `provisional` here means what it means everywhere else in
    # this repository -- the number is on the certificate, it does not
    # block a build, and the contract names the evidence that would
    # retire it.
    si_spec = thresholds.get("self_intersections") or {}
    si = facts.get("self_intersections")
    if si is None:
        rows["self_intersections"] = {
            "gate": "self_intersections", "status": UNMEASURED,
            "missing": ["self_intersections"],
            "provisional": bool(si_spec.get("provisional", True)),
        }
    else:
        rows["self_intersections"] = {
            "gate": "self_intersections",
            "status": PASS if int(si) == 0 else FAIL,
            "measured": int(si),
            "limit": int(si_spec.get("limit", 0)), "kind": "eq",
            "provisional": bool(si_spec.get("provisional", True)),
        }

    cross_limit = float(
        (thresholds.get("max_cross_digit_weight") or {}).get("limit", 0.05))
    cw = facts.get("max_cross_digit_weight")
    if cw is None:
        rows["no_cross_digit_weights"] = {
            "gate": "no_cross_digit_weights", "status": UNMEASURED,
            "missing": ["max_cross_digit_weight"],
        }
    else:
        rows["no_cross_digit_weights"] = {
            "gate": "no_cross_digit_weights",
            "status": PASS if float(cw) <= cross_limit else FAIL,
            "measured": float(cw), "limit": cross_limit, "kind": "le",
        }

    palm_limit = float(
        (thresholds.get("palm_area_fraction") or {}).get("limit", 0.85))
    pf = facts.get("palm_area_fraction")
    if pf is None:
        rows["palm_area_fraction"] = {
            "gate": "palm_area_fraction", "status": UNMEASURED,
            "missing": ["palm_area_fraction"],
        }
    else:
        rows["palm_area_fraction"] = {
            "gate": "palm_area_fraction",
            "status": PASS if float(pf) >= palm_limit else FAIL,
            "measured": float(pf), "limit": palm_limit, "kind": "ge",
        }

    web_spec = thresholds.get("thumb_web_worst_edge_stretch") or {
        "limit": 1.6, "provisional": True,
    }
    web_limit = float(web_spec.get("limit", 1.6))
    web = facts.get("thumb_web_worst_edge_stretch")
    if web is None:
        rows["thumb_web_integrity"] = {
            "gate": "thumb_web_integrity", "status": UNMEASURED,
            "missing": ["thumb_web_worst_edge_stretch"],
            "provisional": bool(web_spec.get("provisional", True)),
        }
    else:
        rows["thumb_web_integrity"] = {
            "gate": "thumb_web_integrity",
            "status": PASS if float(web) <= web_limit else FAIL,
            "measured": float(web), "limit": web_limit, "kind": "le",
            "provisional": bool(web_spec.get("provisional", True)),
        }

    return rows


# ---------------------------------------------------------------------
# Contract load / validate
# ---------------------------------------------------------------------

def contract_path(repo_root, avatar_id: str = "lord-zyvrax") -> Path:
    return Path(repo_root) / HANDS_DIR / f"{avatar_id}.json"


def load_contract(path) -> dict:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise HandContractError(f"cannot read {path}: {exc}") from exc
    except ValueError as exc:
        raise HandContractError(f"{path} is not JSON: {exc}") from exc
    validate_contract(data)
    return data


def digit_names(contract: dict) -> list:
    return [d["name"] for d in contract.get("digits") or []]


def validate_contract(data: dict) -> list:
    """Structural rules a schema will later encode. schema/ is LEAD_ONLY."""
    problems = []
    if not isinstance(data, dict):
        raise HandContractError("hand contract must be an object",
                                ["not an object"])
    for key in ("schema", "contract_id", "avatar_id", "digit_count",
                "digits", "thumb", "anatomy_targets", "gesture_matrix",
                "opposition_thresholds", "unity_humanoid"):
        if key not in data:
            problems.append(f"missing required key: {key}")
    if problems:
        raise HandContractError(
            "hand contract is missing required keys", problems)

    if data.get("schema") != "af-hand-contract/1":
        problems.append(
            f"schema must be 'af-hand-contract/1', got {data.get('schema')!r}")

    if int(data["digit_count"]) != 4:
        problems.append(
            f"Zyvrax / this archetype is four digits permanently; "
            f"digit_count={data['digit_count']} is refused")

    names = digit_names(data)
    if names != list(DEFAULT_DIGITS):
        problems.append(
            f"digits must be {list(DEFAULT_DIGITS)}, got {names}")
    if "Ring" in names:
        problems.append("Ring must not appear; six Unity Ring slots stay empty")

    if data.get("thumb", {}).get("opposable") is not True:
        problems.append("thumb.opposable must be true for this contract")

    if data.get("limited_non_humanoid") is True:
        problems.append(
            "the professional four-digit hand contract cannot set "
            "limited_non_humanoid; that flag is for the waived paw "
            "archetype only")

    unity = data.get("unity_humanoid") or {}
    if unity.get("expected_unmapped_ring_slots") != 6:
        problems.append("expected_unmapped_ring_slots must be 6")
    if unity.get("ring_slots_filled") != 0:
        problems.append("ring_slots_filled must be 0")

    if problems:
        raise HandContractError(
            "hand contract failed validation", problems)
    return []
