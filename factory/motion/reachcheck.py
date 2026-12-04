"""A second opinion on how much arm is missing.

WHY A SECOND IMPLEMENTATION EXISTS. The Wave-1 Lead computed the
remaining arm extension by BISECTION over `ik_matrix.build`: grow the
shoulder-to-wrist by a trial amount, rebuild the whole matrix, ask
whether every row passes, and binary-search the smallest amount that
does. That produced +141.04mm.

The weakness of that method is not its arithmetic. It is that the
searcher and the thing being searched are the same code: `ik_matrix`
scores the directions, `envelope` supplies the bands, and the bisection
merely asks the pair a yes/no question many times. If either of them
mis-scores a direction, the bisection converges confidently on the wrong
number and nothing in the loop can notice.

So this module answers the same question a DIFFERENT way: it solves each
direction ANALYTICALLY, in closed form, straight from the profile's
declared requirement and the candidate's measured reach, and never calls
`ik_matrix` at all. Two methods that agree are evidence. Two that
disagree are a finding, and this module is built to report the
disagreement rather than to confirm the expectation.

THE DATUM IS THE WHOLE DIFFICULTY, and it is where a naive check goes
wrong. `contracts/bodies/*.json` declares a datum per direction:

  * `shoulder` (forward, overhead, cross_body) -- the requirement is on
    the distance from the SHOULDER JOINT to the wrist, so lengthening
    the arm by L adds exactly L.
  * `centre` (lateral) -- the requirement is on the distance from the
    MIDLINE, which is half the biacromial PLUS the arm's lateral
    contribution. Lengthening still adds L, but the starting point
    already moved when Wave 1 brought the shoulder joints inboard: the
    lateral reach fell by exactly the 51.36mm the joints travelled.
    That is why lateral is the direction Wave 1 made WORSE, and a check
    that ignored the datum would miss it entirely.
  * `to_chest` is `inverted` -- a MINIMUM reach, an UPPER bound on how
    close the wrist can come to the shoulder. **Lengthening the arm
    cannot help it and can only hurt it**, so it is excluded from the
    max and checked separately. A search that treated it as another
    direction to satisfy would either never converge or converge on
    nonsense.

THE ENVELOPE IS THE UNION OF TWO CONVENTIONS THAT DISAGREE ON PURPOSE.
`arm-span-convention` and `segment-sum-convention` differ by 76mm about
this one rig, and `c8_reach.py` records that disagreement rather than
resolving it by fiat. Clearing "the commercial envelope" means clearing
BOTH, so the answer is the maximum over every (profile, direction) pair
-- never one convention's number quoted alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

#: Directions whose requirement is a MINIMUM reach rather than a
#: maximum. Lengthening the arm moves these the wrong way.
INVERTED = ("to_chest",)

#: Where each datum measures from.
DATUM_SHOULDER = "shoulder"
DATUM_CENTRE = "centre"


@dataclass(frozen=True)
class DirectionNeed:
    """What one (profile, direction) pair needs, in millimetres."""
    profile_id: str
    direction: str
    datum: str
    inverted: bool
    required_mm: float
    achieved_mm: float
    #: Positive means the arm is SHORT by this much for this direction.
    deficit_mm: float
    #: How much shoulder-to-wrist must grow to satisfy THIS direction.
    #: None for an inverted direction, which lengthening cannot fix.
    extension_needed_mm: float | None
    satisfied: bool
    why: str


def _eye_height_mm(arms: dict) -> float:
    eye = arms.get("eye_height_m")
    if not eye:
        raise ValueError(
            "reachcheck needs arms.eye_height_m: every profile requirement "
            "is expressed as a ratio of eye height, and without it there "
            "is nothing to multiply. Re-run the arm sweep with "
            "--eye-height; a sweep run without it omits every "
            "over_eye_height field and the matrix reads UNMEASURED "
            "rather than failing, which is the quieter defect.")
    return float(eye) * 1000.0


def _achieved_mm(cell: Any, datum: str, eye_mm: float) -> float | None:
    """The measured reach for one direction, in mm, on its own datum."""
    if not isinstance(cell, dict):
        return None
    key = ("from_centre_over_eye_height" if datum == DATUM_CENTRE
           else "over_eye_height")
    value = cell.get(key)
    if value is None:
        return None
    return float(value) * eye_mm


def direction_needs(profiles: dict, arms: dict) -> list[DirectionNeed]:
    """Solve every (profile, direction) pair in closed form."""
    eye_mm = _eye_height_mm(arms)
    reach = arms.get("reach") or {}
    out: list[DirectionNeed] = []

    for profile_id in sorted(profiles):
        profile = profiles[profile_id]
        directions = getattr(profile, "directions", None)
        if directions is None:
            directions = profile.data.get("directions", {})
        for name in sorted(directions):
            spec = directions[name]
            datum = spec.get("datum", DATUM_SHOULDER)
            inverted = bool(spec.get("inverted")) or name in INVERTED
            required_mm = float(
                spec["required_over_eye_height"]) * eye_mm
            achieved = _achieved_mm(reach.get(name), datum, eye_mm)

            if achieved is None:
                out.append(DirectionNeed(
                    profile_id, name, datum, inverted, required_mm,
                    float("nan"), float("nan"), None, False,
                    "UNMEASURED: the sweep carries no normalised reach "
                    "for this direction. An unmeasured direction is not "
                    "a satisfied one."))
                continue

            if inverted:
                # An UPPER bound: the wrist must come WITHIN this
                # distance of the shoulder. Lengthening cannot help.
                satisfied = achieved <= required_mm
                out.append(DirectionNeed(
                    profile_id, name, datum, inverted, required_mm,
                    achieved, achieved - required_mm, None, satisfied,
                    "MINIMUM reach: satisfied when the wrist comes at "
                    "least this close. Arm length cannot fix it -- only "
                    "the segment-length DIFFERENCE can, which is what "
                    "the elbow position governs."))
                continue

            deficit = required_mm - achieved
            out.append(DirectionNeed(
                profile_id, name, datum, inverted, required_mm, achieved,
                deficit, max(0.0, deficit), deficit <= 0.0,
                f"measured from the {datum}; lengthening shoulder-to-wrist "
                f"by L adds L to this reach"))
    return out


def required_extension(profiles: dict, arms: dict) -> dict:
    """The smallest shoulder-to-wrist increase clearing the FULL envelope.

    The answer is the MAXIMUM over every non-inverted (profile,
    direction) pair, because the envelope is the union of the
    conventions and a candidate clears it only by clearing all of them.
    Reporting one convention's number alone is how +65.11mm came to be
    quoted for a requirement it does not satisfy.
    """
    needs = direction_needs(profiles, arms)
    extendable = [n for n in needs if n.extension_needed_mm is not None]
    unmeasured = [n for n in needs if n.achieved_mm != n.achieved_mm]

    per_profile: dict[str, float] = {}
    for need in extendable:
        current = per_profile.get(need.profile_id, 0.0)
        per_profile[need.profile_id] = max(current, need.extension_needed_mm)

    binding = max(extendable, key=lambda n: n.extension_needed_mm,
                  default=None)
    total = binding.extension_needed_mm if binding else 0.0

    return {
        "method": "analytic closed form, per direction, per profile; no "
                  "call to ik_matrix and no search",
        "eye_height_mm": _eye_height_mm(arms),
        "shoulder_to_wrist_mm": arms.get("shoulder_to_wrist_mm"),
        "biacromial_mm": arms.get("biacromial_mm"),
        "extension_needed_mm": round(total, 3),
        "target_shoulder_to_wrist_mm": (
            round(float(arms["shoulder_to_wrist_mm"]) + total, 3)
            if arms.get("shoulder_to_wrist_mm") is not None else None),
        "binding_constraint": (
            {"profile_id": binding.profile_id,
             "direction": binding.direction,
             "datum": binding.datum,
             "required_mm": round(binding.required_mm, 3),
             "achieved_mm": round(binding.achieved_mm, 3),
             "deficit_mm": round(binding.deficit_mm, 3)}
            if binding else None),
        "per_profile_extension_mm": {
            k: round(v, 3) for k, v in sorted(per_profile.items())},
        "unmeasured_directions": [
            f"{n.profile_id}/{n.direction}" for n in unmeasured],
        "inverted_directions": [
            {"profile_id": n.profile_id, "direction": n.direction,
             "achieved_mm": round(n.achieved_mm, 3),
             "required_mm": round(n.required_mm, 3),
             "satisfied": n.satisfied,
             "note": "lengthening cannot fix a minimum-reach direction"}
            for n in needs if n.inverted and n.achieved_mm == n.achieved_mm],
        "directions": [
            {"profile_id": n.profile_id, "direction": n.direction,
             "datum": n.datum, "inverted": n.inverted,
             "required_mm": round(n.required_mm, 3),
             "achieved_mm": (round(n.achieved_mm, 3)
                             if n.achieved_mm == n.achieved_mm else None),
             "deficit_mm": (round(n.deficit_mm, 3)
                            if n.deficit_mm == n.deficit_mm else None),
             "extension_needed_mm": (
                 round(n.extension_needed_mm, 3)
                 if n.extension_needed_mm is not None else None),
             "satisfied": n.satisfied, "why": n.why}
            for n in needs],
    }


def segment_targets(total_chain_mm: float,
                    elbow_fraction: float = 0.55) -> dict:
    """Split a chain into upper and lower arm at the target fraction.

    `elbow_fraction` is `UpperArm / (UpperArm + LowerArm)` -- read the
    unit string on `factory.motion.gates`'s own gate, because the
    intuition is backwards on this rig: Zyvrax's HUMERUS IS THE SHORT
    BONE (175.587mm against a 256.761mm forearm), which is exactly why
    the fraction measured 0.40612 and the two-bone IK grew an 81.2mm
    minimum reach.

    0.55 is the target BOTH commercial profiles declare, and it is
    deliberately not 0.50: that is the bottom EDGE of the gate band,
    where the two segments become identical and any later change to the
    chain pushes the fraction across it.
    """
    upper = total_chain_mm * elbow_fraction
    lower = total_chain_mm - upper
    return {
        "chain_mm": round(total_chain_mm, 3),
        "elbow_fraction": elbow_fraction,
        "upper_arm_mm": round(upper, 3),
        "lower_arm_mm": round(lower, 3),
        "segment_difference_fraction": round(
            abs(upper - lower) / total_chain_mm, 5),
        "min_reach_mm": round(abs(upper - lower), 3),
    }


def compare(analytic: dict, bisection_mm: float,
            tolerance_mm: float = 1.0) -> dict:
    """Do the two independent methods agree?

    Reported as a measurement with a tolerance rather than a boolean,
    because "they agree" and "they agree to within a millimetre" are
    different claims and only the second one is checkable.
    """
    ours = float(analytic["extension_needed_mm"])
    delta = ours - float(bisection_mm)
    return {
        "analytic_mm": round(ours, 3),
        "bisection_mm": round(float(bisection_mm), 3),
        "difference_mm": round(delta, 3),
        "tolerance_mm": tolerance_mm,
        "agree": abs(delta) <= tolerance_mm,
        "why": ("Two methods with no shared code path: this module solves "
                "each direction in closed form from the profile "
                "requirement and the measured reach; the Wave-1 figure "
                "came from bisection over ik_matrix.build. Agreement is "
                "evidence about the NUMBER; disagreement would be a "
                "finding about one of the two implementations."),
    }
