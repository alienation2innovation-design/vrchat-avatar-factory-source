"""The Multi-Body IK Compatibility Matrix.

    avatar x body_profile x direction -> adequacy

DIRECTIONS ARE SCORED SEPARATELY AND NEVER POOLED, and a matrix row
is PASS only if EVERY direction is PASS. That rule is the entire
point, and Lord Zyvrax is the worked example that produced it:

    shoulder width / crown      0.29495   (25% wider than the body
                                           it is matched to)
    lateral reach from centre   0.67838   against 0.6754 required
                                          -- 3.0mm of margin, a PASS
    shoulder-to-wrist / eye     0.26731   against 0.30768 required
                                          -- forward, overhead and
                                             cross-body all FAIL

The shoulder figure is over the CROWN. Divided by the top of the body
mesh instead it reads 0.27028, because this avatar's ears stand
158.9mm above his crown and a bounding box cannot tell an ear from a
skull. That single substitution moved the ratio across the 0.28 limit,
from FAIL to PASS.

One pooled "reach" score reads green. The avatar is wearable
sideways.

THE COMPENSATING-PROPORTIONS DETECTOR is the reason this module
exists rather than a list of five comparisons. It fires when a
direction passes ONLY because a ratio OUTSIDE ITS OWN ENVELOPE is
subsidising it -- concretely, when lateral passes while the arm chain
is BELOW envelope and the shoulder width is ABOVE it. The morphology
is not itself a defect; a wide-shouldered character is a legitimate
design. What is a defect is a reach check that reads green because of
it.

MARGINAL IS REPORTED, NEVER ROUNDED UP. A cell that passes by less
than the contract's `marginal_fraction` (default 2%) is `MARGINAL`.
Zyvrax's lateral pass is 0.44% of the requirement, and calling that a
clean pass is how the whole defect stayed invisible.
"""
from __future__ import annotations

from factory.motion.envelope import DIRECTIONS

PASS = "PASS"
MARGINAL = "MARGINAL"
FAIL = "FAIL"
UNMEASURED = "UNMEASURED"
NOT_DECLARED = "NOT_DECLARED"

#: Only PASS and MARGINAL clear a cell. MARGINAL clears it while
#: saying so; UNMEASURED never clears anything.
CLEARS = (PASS, MARGINAL)


def score_direction(profile, direction: str, achieved,
                    marginal_fraction=0.02) -> dict:
    """One cell: required, achieved, margin, verdict.

    `achieved` is the avatar's reach in that direction, ALREADY
    normalised against its own eye height and measured from the datum
    the profile declares. The datum matters: lateral reach is
    conventionally measured from the midline and forward reach from
    the shoulder, and comparing one against the other silently adds
    half a shoulder width to the answer.
    """
    wanted = profile.direction(direction)
    if wanted is None:
        return {"direction": direction, "verdict": NOT_DECLARED,
                "why": f"{profile.profile_id} declares no requirement "
                       f"for {direction!r}"}
    if achieved is None:
        return {"direction": direction, "verdict": UNMEASURED,
                "required": wanted["required_over_eye_height"],
                "datum": wanted["datum"],
                "why": "the avatar's sweep did not measure this "
                       "direction; missing evidence is never a pass"}

    required = float(wanted["required_over_eye_height"])
    achieved = float(achieved)
    inverted = bool(wanted.get("inverted"))

    if inverted:
        # A MINIMUM-reach direction: the requirement is a ceiling, and
        # the wrist must come WITHIN it. Scoring it the same way round
        # as the others would reward an arm that cannot bend.
        margin = required - achieved
        clears = achieved <= required
    else:
        margin = achieved - required
        clears = achieved >= required

    relative = (abs(margin) / required) if required else 0.0
    if not clears:
        verdict = FAIL
    elif relative < marginal_fraction:
        verdict = MARGINAL
    else:
        verdict = PASS

    return {"direction": direction, "verdict": verdict,
            "required": round(required, 5),
            "achieved": round(achieved, 5),
            "margin": round(margin, 5),
            "margin_fraction": round(relative, 5),
            "datum": wanted["datum"],
            "inverted": inverted,
            "derivation": wanted.get("derivation")}


def compensating_proportions(profile, ratios: dict,
                             cells: dict) -> dict:
    """Which passes are being SUBSIDISED by a ratio out of envelope.

    The rule, stated as narrowly as the evidence supports it: a
    direction is subsidised when it passes, AND a ratio that helps
    that direction is ABOVE its envelope, AND a ratio that the
    direction actually depends on is BELOW its envelope. Both halves
    are required. A wide-shouldered avatar with a correct arm is not
    compensating; it is wide-shouldered.
    """
    helps = {
        # Lateral reach is measured from the MIDLINE, so half the
        # shoulder width is added to it for free. Nothing else is.
        "lateral": "shoulder_width_over_eye_height",
    }
    depends = "shoulder_to_wrist_over_eye_height"
    chain_band = profile.within(depends,
                                ratios.get(depends))
    findings = []
    for direction, helper in helps.items():
        cell = cells.get(direction)
        if not cell or cell.get("verdict") not in CLEARS:
            continue
        helper_band = profile.within(helper, ratios.get(helper))
        if helper_band.get("verdict") != "ABOVE":
            continue
        if chain_band.get("verdict") != "BELOW":
            continue
        findings.append({
            "direction": direction,
            "verdict": cell["verdict"],
            "margin_fraction": cell.get("margin_fraction"),
            "subsidised_by": helper,
            "subsidy_measured": helper_band.get("measured"),
            "subsidy_envelope": [helper_band.get("low"),
                                 helper_band.get("high")],
            "at_the_expense_of": depends,
            "deficient_measured": chain_band.get("measured"),
            "deficient_envelope": [chain_band.get("low"),
                                   chain_band.get("high")],
            "why": (
                f"{direction} clears its requirement while "
                f"{depends} is BELOW envelope and {helper} is ABOVE "
                f"it. The pass is bought with morphology rather than "
                f"with reach: shoulder width is added to a lateral "
                f"measurement for free and contributes nothing "
                f"forward, overhead or across the body. The wide "
                f"shoulders are not the defect; a reach check that "
                f"reads green because of them is."),
        })
    return {"compensating": bool(findings), "findings": findings,
            "ratio_bands": {
                name: profile.within(name, ratios.get(name))
                for name in sorted(set(helps.values()) | {depends})}}


def score_profile(profile, ratios: dict, reach: dict,
                  marginal_fraction=0.02,
                  directions=DIRECTIONS) -> dict:
    """One row of the matrix: this avatar against this body."""
    cells = {}
    for direction in directions:
        wanted = profile.direction(direction)
        achieved = None
        if wanted is not None:
            achieved = _achieved(reach, direction, wanted["datum"])
        cells[direction] = score_direction(
            profile, direction, achieved, marginal_fraction)

    subsidy = compensating_proportions(profile, ratios, cells)
    failed = sorted(name for name, cell in cells.items()
                    if cell["verdict"] == FAIL)
    unmeasured = sorted(name for name, cell in cells.items()
                        if cell["verdict"] == UNMEASURED)
    marginal = sorted(name for name, cell in cells.items()
                      if cell["verdict"] == MARGINAL)
    not_declared = sorted(name for name, cell in cells.items()
                          if cell["verdict"] == NOT_DECLARED)

    # A ROW IS PASS ONLY IF EVERY DIRECTION IS. Not an average, not a
    # majority, and not "the ones we measured".
    row_verdict = FAIL if (failed or unmeasured) else PASS
    # DIAGNOSTIC, AND SAID TO BE. Every band the profile declares,
    # scored against the avatar. It is NOT a gate: an avatar is
    # allowed to be shaped unlike a human. What IS gated is whether it
    # can be reached with, which is the cells above. Reporting the
    # bands anyway is what lets a person see WHY a direction failed.
    #
    # AND A WARNING ABOUT READING THEM. This avatar first read 0.849
    # on eye-height-over-stature against a human 0.936, which looked
    # like the obvious consequence of being a feline. It was not: it
    # was 158.9mm of EARS in the denominator, and the true figure is
    # 0.9261 -- very nearly human. A ratio that is out of band because
    # the denominator is wrong looks exactly like one that is out of
    # band because the avatar is unusual, and only the anatomy
    # contract's `stature` block tells them apart.
    ratio_report = {
        name: profile.within(name, ratios.get(name))
        for name in sorted(profile.data.get("ratios") or {})}

    return {
        "profile": profile.profile_id,
        "profile_sha256": profile.digest,
        "provisional": profile.provisional,
        "owner_reference": profile.owner_reference,
        "ratios": ratio_report,
        "ratios_are_diagnostic": (
            "these bands describe a human body and are NOT gates. An "
            "avatar is allowed to be shaped unlike a person; what is "
            "gated is whether a person can reach with it, which is "
            "the cells."),
        "cells": cells,
        "failed_directions": failed,
        "unmeasured_directions": unmeasured,
        "marginal_directions": marginal,
        "not_declared_directions": not_declared,
        "compensating_proportions": subsidy,
        "verdict": row_verdict,
        "why": ("a row passes only when EVERY direction passes; a "
                "pooled reach score is exactly how wide shoulders hid "
                "a short arm chain"),
    }


def _achieved(reach: dict, direction: str, datum: str):
    """The avatar's normalised reach, from the datum the profile asks
    for.

    A sweep measures reach from the SHOULDER. A lateral requirement is
    measured from the MIDLINE. Handing one to the other silently adds
    half a shoulder width, so the datum is matched explicitly and a
    measurement taken from the wrong one is reported as absent rather
    than converted.
    """
    row = (reach or {}).get(direction)
    if not row:
        return None
    if datum == "centre":
        return row.get("from_centre_over_eye_height")
    return row.get("over_eye_height")


def build(profiles, ratios: dict, reach: dict,
          marginal_fraction=0.02, directions=DIRECTIONS,
          missing_profiles=()) -> dict:
    """The whole matrix, for one avatar.

    FAILS CLOSED on a profile the contract named and nobody authored:
    it is reported as a missing profile and the matrix is not
    complete, because certifying against a shorter list than was asked
    for is certifying against a different requirement.
    """
    rows = {}
    for profile_id, profile in sorted(
            (profiles or {}).items()):
        rows[profile_id] = score_profile(
            profile, ratios, reach, marginal_fraction, directions)

    # MEASURED-AND-SHORT AND NEVER-MEASURED ARE DIFFERENT FINDINGS.
    # Pooling them would let a matrix built from no sweeps at all
    # report zero failures, and "no direction we measured failed" is
    # a true sentence about an avatar nobody measured.
    failed_cells = sorted(
        f"{profile_id}/{direction}"
        for profile_id, row in rows.items()
        for direction in row["failed_directions"])
    unmeasured_cells = sorted(
        f"{profile_id}/{direction}"
        for profile_id, row in rows.items()
        for direction in row["unmeasured_directions"])
    marginal_cells = sorted(
        f"{profile_id}/{direction}"
        for profile_id, row in rows.items()
        for direction in row["marginal_directions"])
    subsidised = sorted(
        f"{profile_id}/{finding['direction']}"
        for profile_id, row in rows.items()
        for finding in row["compensating_proportions"]["findings"])
    provisional = sorted(profile_id for profile_id, row in rows.items()
                         if row["provisional"])

    return {
        "schema": "af-ik-matrix/1",
        "profiles": sorted(rows),
        "missing_profiles": sorted(missing_profiles),
        "directions": list(directions),
        "rows": rows,
        "failed_cells": failed_cells,
        "unmeasured_cells": unmeasured_cells,
        "marginal_cells": marginal_cells,
        "compensating_cells": subsidised,
        "provisional_profiles": provisional,
        "complete": not missing_profiles,
        "measurable": not unmeasured_cells,
        "all_rows_pass": (not failed_cells and not unmeasured_cells
                          and not missing_profiles),
        "note": (
            "Directions are scored separately and never pooled. A row "
            "passes only when every direction passes. MARGINAL (under "
            "2% of the requirement) is reported and never rounded up: "
            "the lateral pass that hid this avatar's short arms had "
            "0.44% of margin."),
    }


def human(matrix: dict) -> list:
    """The matrix an operator reads."""
    out = ["", "  MULTI-BODY IK COMPATIBILITY MATRIX", ""]
    if matrix.get("missing_profiles"):
        out.append("    PROFILES NAMED BUT NOT AUTHORED")
        for name in matrix["missing_profiles"]:
            out.append(f"      {name}")
        out.append("")
    header = f"    {'profile':<28}"
    for direction in matrix["directions"]:
        header += f"{direction:>13}"
    out.append(header)
    for profile_id, row in sorted(matrix["rows"].items()):
        line = f"    {profile_id:<28}"
        for direction in matrix["directions"]:
            cell = row["cells"].get(direction) or {}
            line += f"{cell.get('verdict', '-'):>13}"
        out.append(line)
    out.append("")
    for profile_id, row in sorted(matrix["rows"].items()):
        for direction in matrix["directions"]:
            cell = row["cells"].get(direction) or {}
            if cell.get("verdict") in (FAIL, MARGINAL):
                out.append(
                    f"    {profile_id}/{direction:<12} "
                    f"required {cell.get('required')} "
                    f"achieved {cell.get('achieved')} "
                    f"margin {cell.get('margin')} "
                    f"({cell.get('datum')})")
    for profile_id, row in sorted(matrix["rows"].items()):
        for finding in row["compensating_proportions"]["findings"]:
            out += ["",
                    f"    COMPENSATING PROPORTIONS  "
                    f"{profile_id}/{finding['direction']}",
                    f"      {finding['why']}"]
    out.append("")
    return out
