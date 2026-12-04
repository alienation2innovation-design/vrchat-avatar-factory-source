"""R-D2 detector: the R-C divergence table, re-run on every export, with thresholds.

Reads `motion-probe-report.json#/rest_matrix` (case `roundtrip.preserved`: GetHumanPose then SetHumanPose of the same struct) and requires every arm joint to move < 5 mm and the UpperArm to rotate
< 5 degrees (LowerArm/Hand rotation is reported and held to 5 degrees as well).  Writes the table into a manifest block (`rig.humanoid_roundtrip`) via `block()`.
    python -m tools.phase.roundtrip_gate <motion-probe-report.json>
"""
from __future__ import annotations

import json
import sys

MAX_MOVE_MM = 5.0
MAX_ROT_DEG = 5.0
CASE = "roundtrip.preserved"
ARM_BONES = {s + n for s in ("Left", "Right") for n in ("UpperArm", "LowerArm", "Hand")}
# 2026-11-20: the legs are held to the same limits.  Until then only the arm chain was gated, and lord-z-ship-z4p went to a headset with its thighs 7.1 and its shins
# 9.9 degrees off their bind (knee 12 mm away) in the unchanged rest pose; a reference change that made it 29 / 41 degrees passed this gate unseen.
LEG_BONES = {s + n for s in ("Left", "Right") for n in ("UpperLeg", "LowerLeg", "Foot")}
REQUIRED_BONES = ARM_BONES | LEG_BONES
CHILD = {s + a: s + b for s in ("Left", "Right") for a, b in (("UpperArm", "LowerArm"), ("LowerArm", "Hand"), ("UpperLeg", "LowerLeg"), ("LowerLeg", "Foot"))}


def signed_twist_deg(q0, q1, axis):
    """the part of the rotation q0 -> q1 (quaternions x, y, z, w, world) that turns about `axis` (a world direction), signed, in degrees"""
    import math
    x0, y0, z0, w0 = q0
    x1, y1, z1, w1 = q1
    # d = q1 * conj(q0)
    cx, cy, cz, cw = -x0, -y0, -z0, w0
    dx = w1 * cx + x1 * cw + y1 * cz - z1 * cy
    dy = w1 * cy - x1 * cz + y1 * cw + z1 * cx
    dz = w1 * cz + x1 * cy - y1 * cx + z1 * cw
    dw = w1 * cw - x1 * cx - y1 * cy - z1 * cz
    n = math.sqrt(sum(a * a for a in axis)) or 1.0
    proj = (dx * axis[0] + dy * axis[1] + dz * axis[2]) / n
    ang = math.degrees(2.0 * math.atan2(proj, dw))
    return (ang + 180.0) % 360.0 - 180.0


def check(report: dict) -> dict:
    rm = report.get("rest_matrix") or {}
    case = next((c for c in rm.get("cases", []) if c.get("case") == CASE), None)
    if case is None:
        return {"schema": "af-humanoid-roundtrip/1", "result": "FAIL", "table": [], "problems": ["no %s case in rest_matrix" % CASE]}
    table, bad = [], []
    for b in case["arm_chain"]:
        row = {"bone": b["bone"], "rotation_deg": round(b["delta_from_bind_deg"], 2), "moved_mm": round(b["head_moved_mm"], 2)}
        table.append(row)
        if row["moved_mm"] >= MAX_MOVE_MM:
            bad.append("%s moved %.2f mm (limit %.1f)" % (b["bone"], row["moved_mm"], MAX_MOVE_MM))
        if row["rotation_deg"] >= MAX_ROT_DEG:
            bad.append("%s rotated %.2f deg (limit %.1f)" % (b["bone"], row["rotation_deg"], MAX_ROT_DEG))
    return {"schema": "af-humanoid-roundtrip/1", "case": CASE, "max_move_mm": MAX_MOVE_MM, "max_rotation_deg": MAX_ROT_DEG,
            "result": "FAIL" if bad else "PASS", "table": table, "problems": bad}


def check_dump(meta: dict) -> dict:
    """The same table from a PoseDump meta.json: `bind` (the imported bind before any SetHumanPose) against the `rest` pose (SetHumanPose of the unchanged GetHumanPose)."""
    import math
    bind = meta.get("bind") or {}
    rest = next((p for p in meta.get("poses", []) if p["name"] == "rest"), None)
    if not bind or rest is None or "rot" not in rest:
        return {"schema": "af-humanoid-roundtrip/1", "result": "FAIL", "table": [], "problems": ["meta has no bind block or no rest pose with rotations"]}
    table, bad = [], []
    # 2026-11-20 (Codex review R1): the judgement needs the whole bilateral limb set.  This function used to walk whichever bind rows existed, so a dump with its six leg
    # rows (or every limb row) removed returned PASS with a shorter table.  A measurement that is not there is refused by name, never passed.
    missing = _missing_measurements(bind, rest)
    if missing:
        return {"schema": "af-humanoid-roundtrip/1", "case": "bind vs rest (PoseDump)", "max_move_mm": MAX_MOVE_MM, "max_rotation_deg": MAX_ROT_DEG, "result": "FAIL", "table": [],
                "required_bones": sorted(REQUIRED_BONES), "missing": missing,
                "problems": ["limb measurement missing or unreadable, nothing was judged: " + "; ".join(missing)]}
    hips_shift = [a - c for a, c in zip(rest["bones"]["Hips"], bind["Hips"]["pos"])]
    for bone in sorted(REQUIRED_BONES):
        b = bind[bone]                     # every humanoid bone is recorded for the host LBS simulation; the gate is the arm and leg chains (Unity re-centres the body with the arms, so the hips legitimately move)
        q0, q1 = b["rot"], rest["rot"][bone]
        dot = abs(sum(x * y for x, y in zip(q0, q1)))
        rot = math.degrees(2 * math.acos(min(1.0, dot)))
        there = rest["bones"][bone]
        if bone in LEG_BONES:              # a leg joint is measured relative to the hips, which Unity may re-centre
            there = [a - c for a, c in zip(there, hips_shift)]
        moved = math.dist(b["pos"], there) * 1000.0
        row = {"bone": bone, "rotation_deg": round(rot, 2), "moved_mm": round(moved, 2)}
        child = CHILD.get(bone)
        if child:
            row["signed_twist_deg"] = round(signed_twist_deg(q0, q1, [a - c for a, c in zip(bind[child]["pos"], b["pos"])]), 2)
        table.append(row)
        if row["moved_mm"] >= MAX_MOVE_MM:
            bad.append("%s moved %.2f mm (limit %.1f)" % (bone, row["moved_mm"], MAX_MOVE_MM))
        if row["rotation_deg"] >= MAX_ROT_DEG:
            bad.append("%s rotated %.2f deg (limit %.1f)" % (bone, row["rotation_deg"], MAX_ROT_DEG))
    return {"schema": "af-humanoid-roundtrip/1", "case": "bind vs rest (PoseDump)", "max_move_mm": MAX_MOVE_MM, "max_rotation_deg": MAX_ROT_DEG,
            "result": "FAIL" if bad else "PASS", "table": table, "required_bones": sorted(REQUIRED_BONES), "missing": [], "problems": bad}


def _vec(v, n):
    """True when v is a sequence of n finite numbers"""
    import math
    try:
        return len(v) == n and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v)
    except TypeError:
        return False


def _missing_measurements(bind: dict, rest: dict) -> list:
    """every required measurement that is absent or not a finite vector: bind position and rotation, round-trip position and rotation, for both arms and both legs, and the hips
    position on both sides (a leg joint is measured relative to the hips)"""
    out = []
    rot, pos = rest.get("rot") or {}, rest.get("bones") or {}
    for bone in sorted(REQUIRED_BONES | {"Hips"}):
        b = bind.get(bone)
        if not isinstance(b, dict):
            out.append("%s: no bind row" % bone)
            b = {}
        else:
            if not _vec(b.get("pos"), 3):
                out.append("%s: bind position" % bone)
            if bone != "Hips" and not _vec(b.get("rot"), 4):
                out.append("%s: bind rotation" % bone)
        if not _vec(pos.get(bone), 3):
            out.append("%s: round-trip position" % bone)
        if bone != "Hips" and not _vec(rot.get(bone), 4):
            out.append("%s: round-trip rotation" % bone)
    return out


def block(report: dict) -> dict:
    """The manifest block recording the table (rig.humanoid_roundtrip)."""
    return check(report)


def main(argv=None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    res = check(json.load(open(argv[0], encoding="utf-8")))
    print(json.dumps(res, indent=1))
    return 0 if res["result"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
