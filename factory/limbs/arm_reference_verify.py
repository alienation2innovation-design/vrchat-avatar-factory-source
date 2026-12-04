"""Verifies a `ship_finish_chain.Chain.recover_arm_reference()` run against the avatar's OWN declared calibration
record (`avatar-projects/<avatar>/ship/chain.json#/arm_reference`) -- never a chain-wide default.

Finding `tpose-skeleton.json` or proving a mocked function was called is not a verification: this reads the
actual values TPoseSkeleton.cs.txt (and, for the eye-mapping check, the avatar's own Build script) wrote on
the exact successor and checks them against the record.  Pure: dicts in, a dict out, no files, no Unity.
"""
from __future__ import annotations

PROBLEM_NO_CALIBRATION = "no arm_reference calibration declared"
PROBLEM_NOT_TPOSE = "AF_TPOSE did not apply (tpose_skeleton.tpose is false)"
PROBLEM_STALE = "AF_STALE left the synthetic pre-fix geometry active (tpose_skeleton.stale is true)"
PROBLEM_ROLL_MISSING = "applied_roll_deg is missing a side the calibration declares"
PROBLEM_ROLL_WRONG = "applied_roll_deg does not match the declared calibration"
PROBLEM_HUMAN_CHANGED = "the human[] bone mapping changed (eye mapping / slot assignment not preserved)"
PROBLEM_HUMAN_CHANGED_BY_REIMPORT = "this script's own SaveAndReimport changed the human[] bone mapping (eye mapping / slot assignment not preserved by the reimport itself)"
PROBLEM_ROUNDTRIP = "the fresh roundtrip measurement on this successor did not pass"
PROBLEM_ROUNDTRIP_INCOMPLETE = "the roundtrip result says PASS but carries no measured row for"
REQUIRED_ROUNDTRIP_BONES = {s + n for s in ("Left", "Right") for n in ("UpperArm", "LowerArm", "Hand", "UpperLeg", "LowerLeg", "Foot")}
PROBLEM_NO_ROTATION_CHANGE = "the roll was declared applied but the bone's world rotation did not move from its raw bind"


def _side_from_bone(name: str) -> str | None:
    if name.startswith("Left"):
        return "Left"
    if name.startswith("Right"):
        return "Right"
    return None


def verify(cal: dict, tpose_skeleton: dict, human_before: list, roundtrip: dict | None = None,
           imported_frames: list | None = None, applied_frames: list | None = None,
           human_after_reimport: list | None = None) -> dict:
    """cal: the chain.json `arm_reference` record (or None/{} -- isolation: no record means nothing to verify
    and the caller must not have applied anything). tpose_skeleton: `tpose-skeleton.json`.  human_before: the
    `human-mapping-post-build.json` the avatar's own Build script wrote, for the SAME successor, before recover_arm_reference
    ran.  roundtrip: optional `af-humanoid-roundtrip/1` block measured fresh on this successor.  imported_frames
    / applied_frames: optional `imported-arm-frames.json` / `applied-arm-frames.json` (raw bind vs. post-roll
    world rotations of the same bones), to catch a roll that was recorded as applied but never actually moved
    anything.  human_after_reimport: optional `tpose-skeleton.json#/human_after_reimport` -- the human[] mapping
    re-read from the importer AFTER TPoseSkeleton.cs's own SaveAndReimport, as opposed to `human_before`/the
    `human` field (both captured before that reimport). Catches mapping loss caused BY the reimport itself,
    which a before-only snapshot can never see."""
    problems = []
    if not cal:
        return {"ok": False, "problems": [PROBLEM_NO_CALIBRATION], "cal": cal}

    if not tpose_skeleton.get("tpose"):
        problems.append(PROBLEM_NOT_TPOSE)
    if tpose_skeleton.get("stale"):
        problems.append(PROBLEM_STALE)

    declared = {"Left": float(cal["roll_left_deg"]), "Right": float(cal["roll_right_deg"])}
    applied = tpose_skeleton.get("applied_roll_deg") or {}
    tol = float(cal.get("tolerance_deg", 1.0))
    for side, want in declared.items():
        got = applied.get(side)
        if got is None:
            problems.append(PROBLEM_ROLL_MISSING + (" (%s)" % side))
            continue
        if abs(float(got) - want) > tol:
            problems.append(PROBLEM_ROLL_WRONG + (" (%s: wanted %.2f, applied %.2f)" % (side, want, float(got))))

    before_set = {(h["human"], h["bone"]) for h in (human_before or [])}
    after_set = {(h["human"], h["bone"]) for h in (tpose_skeleton.get("human") or [])}
    if before_set != after_set:
        problems.append(PROBLEM_HUMAN_CHANGED + (": %s" % sorted(before_set ^ after_set)))
    elif not before_set:
        problems.append(PROBLEM_HUMAN_CHANGED + ": no human[] entries recorded on either side (unmeasured, not preserved)")

    if human_after_reimport is not None:
        reimport_set = {(h["human"], h["bone"]) for h in human_after_reimport}
        if reimport_set != after_set:
            problems.append(PROBLEM_HUMAN_CHANGED_BY_REIMPORT + (": %s" % sorted(after_set ^ reimport_set)))
        elif not reimport_set:
            problems.append(PROBLEM_HUMAN_CHANGED_BY_REIMPORT + ": no human[] entries recorded after the reimport (unmeasured, not preserved)")

    if roundtrip is not None and roundtrip.get("result") != "PASS":
        problems.append(PROBLEM_ROUNDTRIP + (": %s" % roundtrip.get("problems")))
    elif roundtrip is not None:
        # a PASS is accepted only with a measured row for every limb bone (2026-11-20, Codex review R1): a verdict over a short table is not a verified successor
        rows = {r.get("bone") for r in (roundtrip.get("table") or []) if isinstance(r, dict) and r.get("rotation_deg") is not None and r.get("moved_mm") is not None}
        absent = sorted(REQUIRED_ROUNDTRIP_BONES - rows)
        if absent:
            problems.append(PROBLEM_ROUNDTRIP_INCOMPLETE + (": %s" % ", ".join(absent)))

    if imported_frames and applied_frames:
        before_by_bone = {f["bone"]: f["world_rot"] for f in imported_frames}
        after_by_bone = {f["bone"]: f["world_rot"] for f in applied_frames}
        for bone, after_rot in after_by_bone.items():
            side = _side_from_bone(bone)
            if side is None or not bone.endswith("UpperArm") or abs(declared.get(side, 0.0)) <= tol:
                continue
            before_rot = before_by_bone.get(bone)
            if before_rot is not None and max(abs(a - b) for a, b in zip(before_rot, after_rot)) < 1e-4:
                problems.append(PROBLEM_NO_ROTATION_CHANGE + (" (%s)" % bone))

    # the forearm's reference roll, when the record declares one (2026-11-19): what was applied must be what was declared, to the same tolerance
    declared_lower = {"Left": float(cal.get("lower_roll_left_deg", 0.0)), "Right": float(cal.get("lower_roll_right_deg", 0.0))}
    applied_lower = tpose_skeleton.get("applied_lower_roll_deg") or {}
    if any(abs(v) > 1e-9 for v in declared_lower.values()):
        for side, want in declared_lower.items():
            got = applied_lower.get(side)
            if got is None or abs(float(got) - want) > 1e-3:
                problems.append("applied_lower_roll_deg does not match the declared calibration (%s: wanted %.2f, applied %s)" % (side, want, got))
    return {"ok": not problems, "problems": problems, "declared_roll_deg": declared, "applied_roll_deg": applied, "declared_lower_roll_deg": declared_lower, "applied_lower_roll_deg": applied_lower}
