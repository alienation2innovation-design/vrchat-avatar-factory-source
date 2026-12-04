"""PER-RIG ARM CALIBRATION of a computed humanoid reference: the static
reference rolls and the twist windows, SOLVED from the rig's own Unity round
trip -- never typed in.

WHAT IS CALIBRATED (four roll terms, four window shifts, per rig):

  upper_arm.<Side>  the reference roll of the UpperArm only (children
                    counter-rotated). Residual: the ROUND-TRIP axial rotation
                    of the UpperArm about its own bind axis UpperArm->LowerArm.
  forearm.<Side>    the reference roll of the LowerArm only (hand kept as the
                    reference mode builds it). Residual: the round-trip axial
                    rotation of the LowerArm about its own bind axis
                    LowerArm->Hand (`segtwist`'s `lowerarm_own_axis_world_twist`,
                    algebraic).
  window shifts     each arm/forearm twist window moved by the bind's own
                    twist angle, read AT THE CALIBRATED REFERENCE from the bind
                    muscle and converted through the window it was read with.

MEASUREMENT (one definition for both roll terms, the synthetic harness's):
the pose-transforms dump's single `rest` row is the bind; the round trip is
the `rest_matrix` row `roundtrip.preserved` (GetHumanPose then SetHumanPose of
the same struct). Residual = twist of the segment's WORLD delta
D = seg_bind^-1 seg_now about a = seg_bind^-1 unit(child_bind - seg_bind)
(mechoracle.decompose; algebraic = the dump's own left-handed sign). A second
measurement of the same neutral (the Play-Mode `unity.rest` row, else the
edit-mode one) must agree within CROSSCHECK_DEG or the probe is refused.

MUSCLE -> ANGLE through a window [min, max] (centre zero, as authored):
angle = m * max for m >= 0, m * (-min) for m < 0. A window shift is
min_authored - min_default (a pure shift: max moves by the same amount, or
the probe is refused). A bone with no authored window reads through Unity's
default for the recorded Unity version (UNITY_DEFAULT_TWIST_WINDOW_DEG, which
a report's own `unity_defaults` must agree with). |m| >= MUSCLE_END is at the
window end and may be clamped: refused, never converted.

SOLVER (per term, a SECANT on the two most recent probes that share the
term's context -- the same-side other roll and the same-side windows; the
other side is independent):

  1. upper-arm terms first; forearm terms once every upper-arm residual is
     inside the tolerance; windows once all four are;
  2. converged: |residual| < tolerance_deg for every term IN ONE PROBE, and
     that probe's measured shifts within window_tolerance_deg of the shifts
     it applied. The CERTIFYING probe's own settings are the solution;
  3. one point only in the context: the slope of the most recent distinct
     pair of that term in any context (recorded as borrowed), else a first
     step of first_step_deg;
  4. refusals: |slope| < MIN_SLOPE (the setting does not move the residual),
     |next| > MAX_ROLL_DEG (diverged), max_probes probes without convergence,
     probes of different candidates, reference modes, solver versions, Unity
     versions or twist distributions, a run ingested twice.

Pure: numpy + mechoracle, dicts in and out, no files, no product. The driver
(`tools/af/calibrate_arms.py`) reads the evidence and writes the record.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re

import numpy as np

from factory.limbs import mechoracle as O

SCHEMA = "af-arm-calibration/1"
SESSION_SCHEMA = "af-arm-calibration-session/1"
PROBE_SCHEMA = "af-arm-calibration-probe/1"
POSE_TRANSFORMS_SCHEMA = "af-unity-pose-transforms/1"

SIDES = ("Left", "Right")
SEGMENTS = ("upper_arm", "forearm")
#: segment -> (the bone that rolls, the child that names its bind axis)
SEGMENT_BONES = {"upper_arm": ("UpperArm", "LowerArm"), "forearm": ("LowerArm", "Hand")}
#: segment -> the Humanoid bone whose twist dof 0 carries its window
WINDOW_BONE = {"upper_arm": "UpperArm", "forearm": "LowerArm"}
#: segment -> Unity's muscle name pattern for that twist dof
TWIST_MUSCLE = {"upper_arm": "{side} Arm Twist In-Out", "forearm": "{side} Forearm Twist In-Out"}
#: segment -> the solver's per-arm key for the applied reference roll
ROLL_KEY = {"upper_arm": "reference_roll_offset_deg", "forearm": "reference_forearm_roll_offset_deg"}

ROUND_TRIP_CASE = "roundtrip.preserved"
CROSSCHECK_SWEEP = "unity.rest"

# ---- declared method constants (none is a property of any one rig) --------
DEFAULT_TOLERANCE_DEG = 0.05
DEFAULT_WINDOW_TOLERANCE_DEG = 0.1
DEFAULT_FIRST_STEP_DEG = 20.0
DEFAULT_MAX_PROBES = 12
#: |d residual / d setting| below this: the setting does not move the residual
MIN_SLOPE = 0.05
#: a planned roll beyond this is a diverged secant
MAX_ROLL_DEG = 180.0
#: two measurements of one round trip must agree this well
CROSSCHECK_DEG = 0.01
#: two readings of one bind muscle must agree this well (muscle units)
MUSCLE_CROSSCHECK = 5e-4
#: a muscle at or past this magnitude sits at its window end (may be clamped)
MUSCLE_END = 0.999
#: the singularity guard, the same value segtwist and mechruntime use
MAX_VALID_SWING_DEG = 170.0
ROLL_DECIMALS = 4
SHIFT_DECIMALS = 2
#: settings closer than this are the same setting
SAME_SETTING_DEG = 1e-9
#: the bridge prints windows to two decimals: a pure shift moves min and max
#: by the same amount up to that print rounding
PURE_SHIFT_SLACK_DEG = 0.011
#: Unity's HumanTrait default for the arm and forearm twist dofs, per Unity
#: version (as the bridge records it in `authored_limits[].unity_defaults`)
UNITY_DEFAULT_TWIST_WINDOW_DEG = {"2022.3.22f1": {"UpperArm": (-90.0, 90.0), "LowerArm": (-90.0, 90.0)}}

DECLARED = {"MIN_SLOPE": MIN_SLOPE, "MAX_ROLL_DEG": MAX_ROLL_DEG, "CROSSCHECK_DEG": CROSSCHECK_DEG,
            "MUSCLE_CROSSCHECK": MUSCLE_CROSSCHECK, "MUSCLE_END": MUSCLE_END,
            "MAX_VALID_SWING_DEG": MAX_VALID_SWING_DEG, "ROLL_DECIMALS": ROLL_DECIMALS,
            "SHIFT_DECIMALS": SHIFT_DECIMALS, "PURE_SHIFT_SLACK_DEG": PURE_SHIFT_SLACK_DEG}

RESIDUAL_DEFINITION = (
    "twist (deg, algebraic, the dump's left-handed sign) of the segment's round-trip world delta "
    "D = seg_bind^-1 seg_roundtrip about seg_bind^-1 unit(child_bind - seg_bind); bind = the dump's `rest` "
    "row, round trip = rest_matrix `roundtrip.preserved`; upper_arm = UpperArm about UpperArm->LowerArm, "
    "forearm = LowerArm about LowerArm->Hand (segtwist lowerarm_own_axis_world_twist)")
MUSCLE_TO_ANGLE = "angle = m * max (m >= 0) or m * (-min) (m < 0), [min, max] the window the muscle was read with"


class CalibrationError(ValueError):
    """A refusal. `code` names which one."""

    def __init__(self, code, detail):
        super().__init__("%s: %s" % (code, detail))
        self.code = code
        self.detail = detail


def term_key(segment, side):
    return "%s.%s" % (segment, side)


def window_bone(segment, side):
    return side + WINDOW_BONE[segment]


def _bones():
    return [window_bone(seg, side) for side in SIDES for seg in SEGMENTS]


# ==========================================================================
# measurement
# ==========================================================================

def _dump_index(doc):
    ix = {}
    for i, b in enumerate(doc.get("bones") or []):
        if isinstance(b, dict) and isinstance(b.get("name"), str) and b["name"] not in ix:
            ix[b["name"]] = i
    return ix


def _bone(doc, ix, side, role):
    slots = doc.get("humanoid_slots") if isinstance(doc.get("humanoid_slots"), dict) else {}
    name = slots.get(side + role, side + role)
    if name not in ix:
        raise CalibrationError("UNMEASURED", "the dump has no %s%s transform (%r)" % (side, role, name))
    return ix[name]


def _row(doc, i, row):
    t = row.get("transforms") or []
    if i >= len(t) or t[i] is None:
        raise CalibrationError("UNMEASURED", "a dump row has no transform for bone %d" % i)
    return O.q_from_row(t[i])


def own_axis_twist(doc, bind_row, row, side, segment):
    """Twist (deg, algebraic) of the segment's world delta about its own bind
    axis. UNDEFINED is a refusal, never 0."""
    seg, child = SEGMENT_BONES[segment]
    ix = _dump_index(doc)
    i_seg, i_child = _bone(doc, ix, side, seg), _bone(doc, ix, side, child)
    p_b, q_b = _row(doc, i_seg, bind_row)
    p_c, _ = _row(doc, i_child, bind_row)
    _, q_n = _row(doc, i_seg, row)
    f = p_c - p_b
    if not float(np.linalg.norm(f)) > 1e-9:
        raise CalibrationError("UNMEASURED", "%s %s: zero-length bind axis" % (side, segment))
    q_b = q_b / np.linalg.norm(q_b)
    ident = np.array([1.0, 0.0, 0.0, 0.0])
    d = O.decompose(O.relative(ident, q_b, ident, q_n), O.qrot(O.qconj(q_b), f), MAX_VALID_SWING_DEG)
    if not d["valid"]:
        raise CalibrationError("UNMEASURED", "%s %s: %s" % (side, segment, d["reason"]))
    return float(d["twist_deg"])


def _rows(doc):
    if not isinstance(doc, dict) or doc.get("schema") != POSE_TRANSFORMS_SCHEMA:
        raise CalibrationError("UNMEASURED", "not a %s dump" % POSE_TRANSFORMS_SCHEMA)
    rows = [r for r in doc.get("poses") or [] if isinstance(r, dict)]
    rest = [r for r in rows if r.get("source") == "rest"]
    if len(rest) != 1:
        raise CalibrationError("UNMEASURED", "the dump holds %d `rest` rows; the bind needs exactly one" % len(rest))
    return rest[0], rows


def _find(rows, *, case=None, sweep=None):
    hits = [r for r in rows if (case is not None and r.get("source") == "rest_matrix" and r.get("case") == case)
            or (sweep is not None and r.get("source") == "sweep" and r.get("sweep") == sweep)]
    return hits[0] if len(hits) == 1 else None


def _residuals(doc, bind, row):
    return {seg: {side: own_axis_twist(doc, bind, row, side, seg) for side in SIDES} for seg in SEGMENTS}


def round_trip_residuals(edit_dump, play_dump=None) -> dict:
    """The four residuals from the preserved round trip, cross-checked
    against a second measurement of the same neutral."""
    bind, rows = _rows(edit_dump)
    rt = _find(rows, case=ROUND_TRIP_CASE)
    if rt is None:
        raise CalibrationError("UNMEASURED", "the dump has no single rest_matrix `%s` row" % ROUND_TRIP_CASE)
    res = _residuals(edit_dump, bind, rt)
    check = {"measure": None, "worst_deg": None, "status": "UNAVAILABLE"}
    for label, doc in (("play-mode %s" % CROSSCHECK_SWEEP, play_dump), ("edit-mode %s" % CROSSCHECK_SWEEP, edit_dump)):
        if doc is None:
            continue
        b2, r2 = _rows(doc)
        row = _find(r2, sweep=CROSSCHECK_SWEEP)
        if row is None:
            continue
        other = _residuals(doc, b2, row)
        worst = max(abs(O.wrap(res[s][side] - other[s][side])) for s in SEGMENTS for side in SIDES)
        check = {"measure": label, "values_deg": _rounded(other), "worst_deg": round(worst, 6),
                 "status": "AGREES" if worst <= CROSSCHECK_DEG else "DISAGREES"}
        if worst > CROSSCHECK_DEG:
            raise CalibrationError("CROSSCHECK", "the %s neutral differs from the preserved round trip by %.4f deg "
                                                 "(> %.4f): one neutral, two answers" % (label, worst, CROSSCHECK_DEG))
        break
    return {"residuals_deg": _rounded(res), "source": "rest_matrix %s" % ROUND_TRIP_CASE, "crosscheck": check,
            "definition": RESIDUAL_DEFINITION}


def _rounded(res):
    return {seg: {side: round(v, 6) for side, v in d.items()} for seg, d in res.items()}


# ---- windows and muscles --------------------------------------------------

_WINDOW = re.compile(r"^\s*0\s*:\s*(?P<name>[^\[]*)\[\s*(?P<min>[-+0-9.eE]+)\s*,\s*(?P<max>[-+0-9.eE]+)\s*\]")


def _parse_window(entries):
    for e in entries or []:
        m = _WINDOW.match(str(e))
        if m:
            return float(m.group("min")), float(m.group("max"))
    return None


def windows_applied(assemble_report, unity_version) -> dict:
    """{bone: {"window": [min, max], "default": [min, max], "shift_deg", "source"}} for the four twist bones."""
    defaults = UNITY_DEFAULT_TWIST_WINDOW_DEG.get(unity_version)
    hum = (assemble_report or {}).get("humanoid") or {}
    authored = {e.get("human"): e for e in hum.get("authored_limits") or [] if isinstance(e, dict)}
    out = {}
    for side in SIDES:
        for seg in SEGMENTS:
            bone = window_bone(seg, side)
            e = authored.get(bone)
            table = defaults.get(WINDOW_BONE[seg]) if defaults else None
            reported = _parse_window((e or {}).get("unity_defaults")) if e else None
            if reported is not None and table is not None and (abs(reported[0] - table[0]) > 1e-6
                                                              or abs(reported[1] - table[1]) > 1e-6):
                raise CalibrationError("UNITY_DEFAULTS", "%s: the report's Unity default %s differs from the declared "
                                                         "%s for Unity %s" % (bone, reported, table, unity_version))
            default = reported or table
            if default is None:
                raise CalibrationError("UNITY_DEFAULTS", "%s: no Unity default twist window for Unity %r and none "
                                                         "in the report" % (bone, unity_version))
            win = _parse_window((e or {}).get("authored")) if e else None
            if e and (e.get("center_authored") or []):
                raise CalibrationError("NOT_PURE_SHIFT", "%s carries an authored centre %r" % (bone,
                                                                                            e["center_authored"]))
            if win is None:
                out[bone] = {"window": list(default), "default": list(default), "shift_deg": 0.0,
                             "source": "Unity default (no authored twist window)"}
                continue
            lo, hi = win[0] - default[0], win[1] - default[1]
            if abs(lo - hi) > PURE_SHIFT_SLACK_DEG:
                raise CalibrationError("NOT_PURE_SHIFT", "%s window %s is not the default %s shifted (min moved %.3f, "
                                                         "max %.3f)" % (bone, list(win), list(default), lo, hi))
            out[bone] = {"window": list(win), "default": list(default), "shift_deg": round(lo, 6),
                         "source": "authored (assemble report)"}
    return out


def muscle_to_angle(m, window):
    lo, hi = window
    if not lo < 0.0 < hi:
        raise CalibrationError("NOT_PURE_SHIFT", "window %s does not contain its zero" % (list(window),))
    return m * hi if m >= 0.0 else m * (-lo)


def bind_twist(probe_report, assemble_report, windows) -> dict:
    """The bind twist muscles (probe's `rest_matrix.handler_reads_bind_as`,
    cross-checked against the assemble report's readback) and their angles."""
    src = (((probe_report or {}).get("rest_matrix") or {}).get("handler_reads_bind_as") or {}).get("arm_muscles")
    if not isinstance(src, dict):
        raise CalibrationError("UNMEASURED", "the probe report has no rest_matrix.handler_reads_bind_as.arm_muscles")
    ctrl = ((((assemble_report or {}).get("humanoid_reference") or {}).get("reference_muscle_readback") or {})
            .get("control_bind_muscles"))
    muscles, angles, check = {}, {}, {}
    for side in SIDES:
        for seg in SEGMENTS:
            bone, name = window_bone(seg, side), TWIST_MUSCLE[seg].format(side=side)
            if name not in src:
                raise CalibrationError("UNMEASURED", "no bind muscle %r" % name)
            m = float(src[name])
            if abs(m) >= MUSCLE_END:
                raise CalibrationError("WINDOW_END", "%s = %.6f sits at its window end: the reading may be clamped"
                                                     % (name, m))
            if isinstance(ctrl, dict) and name in ctrl:
                d = abs(m - float(ctrl[name]))
                check[bone] = round(d, 9)
                if d > MUSCLE_CROSSCHECK:
                    raise CalibrationError("CROSSCHECK", "%s: probe %.6f vs assemble readback %.6f" % (name, m,
                                                                                                       ctrl[name]))
            muscles[bone] = m
            angles[bone] = round(muscle_to_angle(m, windows[bone]["window"]), 6)
    return {"muscles": muscles, "angle_deg": angles, "muscle_source": "rest_matrix.handler_reads_bind_as",
            "muscle_crosscheck": check or "UNAVAILABLE (no assemble reference_muscle_readback)",
            "conversion": MUSCLE_TO_ANGLE}


# ---- one probe --------------------------------------------------------------

def applied_settings(assemble_report) -> dict:
    """What Unity BUILT (the report, not the flags that asked for it)."""
    hr = (assemble_report or {}).get("humanoid_reference") or {}
    if hr.get("applied") is not True:
        raise CalibrationError("UNMEASURED", "the report says the humanoid reference was not applied")
    arms = ((hr.get("solver") or {}).get("arms")) or {}
    roll, source = {}, {}
    for seg in SEGMENTS:
        roll[seg] = {}
        for side in SIDES:
            v = (arms.get(side) or {}).get(ROLL_KEY[seg])
            roll[seg][side] = float(v) if v is not None else 0.0
            source[term_key(seg, side)] = "report" if v is not None else "absent in the report (0 applied)"
    twist = ((assemble_report.get("humanoid") or {}).get("humanoid_twist")) or {}
    ht = {"upper_arm": twist.get("applied_upper_arm"), "lower_arm": twist.get("applied_lower_arm")}
    if None in ht.values():
        raise CalibrationError("UNMEASURED", "the report does not say which twist distribution was applied")
    return {"reference_mode": hr.get("mode"), "solver_version": (hr.get("solver") or {}).get("solver_version"),
            "roll_deg": roll, "roll_source": source,
            "humanoid_twist": {k: float(v) for k, v in ht.items()}}


def make_probe(*, run, candidate_sha256, identity, roll_deg, window_shift_deg, residuals_deg, bind_angle_deg,
               detail=None, inputs=None) -> dict:
    """A probe from measured values (the evidence reader, or a synthetic rig)."""
    return {"schema": PROBE_SCHEMA, "run": str(run), "candidate_sha256": candidate_sha256,
            "identity": dict(identity),
            "settings": {"roll_deg": {s: dict(roll_deg[s]) for s in SEGMENTS},
                         "window_shift_deg": dict(window_shift_deg)},
            "residuals_deg": {s: dict(residuals_deg[s]) for s in SEGMENTS},
            "bind_angle_deg": dict(bind_angle_deg), "detail": detail or {}, "inputs": inputs or {}}


def probe_from_evidence(*, run, verify, assemble_report, probe_report, edit_dump, play_dump=None,
                        inputs=None) -> dict:
    """One finished verify run -> one probe. Every number is read from the
    run's own evidence; the certified candidate is the run's."""
    cand = ((verify or {}).get("certified_candidate") or {}).get("sha256")
    if not cand:
        raise CalibrationError("UNMEASURED", "verify.json names no certified candidate")
    unity_version = (probe_report or {}).get("unity_version") or ((assemble_report or {}).get("unity") or {}).get(
        "version")
    applied = applied_settings(assemble_report)
    windows = windows_applied(assemble_report, unity_version)
    rt = round_trip_residuals(edit_dump, play_dump)
    bt = bind_twist(probe_report, assemble_report, windows)
    identity = {"reference_mode": applied["reference_mode"], "solver_version": applied["solver_version"],
                "unity_version": unity_version, "humanoid_twist": applied["humanoid_twist"]}
    detail = {"roll_source": applied["roll_source"], "windows": windows, "round_trip": rt, "bind_twist": bt,
              "hands_run": (verify or {}).get("hands_run")}
    return make_probe(run=run, candidate_sha256=cand, identity=identity, roll_deg=applied["roll_deg"],
                      window_shift_deg={b: windows[b]["shift_deg"] for b in _bones()},
                      residuals_deg=rt["residuals_deg"], bind_angle_deg=bt["angle_deg"], detail=detail,
                      inputs=inputs)


# ==========================================================================
# session and solver
# ==========================================================================

def new_session(*, candidate_sha256, reference_mode, humanoid_twist, tolerance_deg=DEFAULT_TOLERANCE_DEG,
                window_tolerance_deg=DEFAULT_WINDOW_TOLERANCE_DEG, first_step_deg=DEFAULT_FIRST_STEP_DEG,
                max_probes=DEFAULT_MAX_PROBES) -> dict:
    if not (isinstance(candidate_sha256, str) and len(candidate_sha256) == 64):
        raise CalibrationError("BAD_SESSION", "a session binds one full sha256 candidate")
    for name, v in (("tolerance_deg", tolerance_deg), ("window_tolerance_deg", window_tolerance_deg),
                    ("first_step_deg", first_step_deg)):
        if not (isinstance(v, (int, float)) and v > 0):
            raise CalibrationError("BAD_SESSION", "%s must be > 0" % name)
    if not (isinstance(max_probes, int) and max_probes >= 3):
        raise CalibrationError("BAD_SESSION", "max_probes must be an integer >= 3")
    return {"schema": SESSION_SCHEMA, "candidate_sha256": candidate_sha256, "reference_mode": reference_mode,
            "humanoid_twist": {k: float(v) for k, v in humanoid_twist.items()},
            "declared": {"tolerance_deg": float(tolerance_deg), "window_tolerance_deg": float(window_tolerance_deg),
                         "first_step_deg": float(first_step_deg), "max_probes": max_probes, **DECLARED}}


def check_probe(session, probes, probe):
    """Refuse a probe that does not belong to this session."""
    if probe.get("schema") != PROBE_SCHEMA:
        raise CalibrationError("BAD_PROBE", "not a %s record" % PROBE_SCHEMA)
    if probe["candidate_sha256"] != session["candidate_sha256"]:
        raise CalibrationError("MIXED_CANDIDATE", "run %s is candidate %s; this calibration is candidate %s"
                               % (probe["run"], str(probe["candidate_sha256"])[:12],
                                  session["candidate_sha256"][:12]))
    ident = probe["identity"]
    if ident.get("reference_mode") != session["reference_mode"]:
        raise CalibrationError("MIXED_REFERENCE", "run %s was built against reference %r; this calibration is %r"
                               % (probe["run"], ident.get("reference_mode"), session["reference_mode"]))
    if ident.get("humanoid_twist") != session["humanoid_twist"]:
        raise CalibrationError("MIXED_IDENTITY", "run %s applied twist %r; this calibration is %r"
                               % (probe["run"], ident.get("humanoid_twist"), session["humanoid_twist"]))
    for p in probes:
        if p["run"] == probe["run"]:
            raise CalibrationError("DUPLICATE_RUN", "run %s is already a probe" % probe["run"])
        for k in ("solver_version", "unity_version"):
            if p["identity"].get(k) != ident.get(k):
                raise CalibrationError("MIXED_REFERENCE", "run %s has %s %r; earlier probes %r"
                                       % (probe["run"], k, ident.get(k), p["identity"].get(k)))


def add_probe(session, probes, probe) -> list:
    check_probe(session, probes, probe)
    return list(probes) + [copy.deepcopy(probe)]


def _setting(p, seg, side):
    return float(p["settings"]["roll_deg"][seg][side])


def _res(p, seg, side):
    return float(p["residuals_deg"][seg][side])


def _context(p, seg, side):
    other = "forearm" if seg == "upper_arm" else "upper_arm"
    return (round(_setting(p, other, side), 6),
            tuple(round(float(p["settings"]["window_shift_deg"].get(window_bone(s, side), 0.0)), 6)
                  for s in SEGMENTS))


def _pair_before(points, latest, seg, side):
    for p in reversed(points):
        if p is not latest and abs(_setting(p, seg, side) - _setting(latest, seg, side)) > SAME_SETTING_DEG:
            return p
    return None


def solve_term(session, probes, seg, side) -> dict:
    """The next setting for one term, from the latest probe."""
    latest = probes[-1]
    ctx = _context(latest, seg, side)
    same = [p for p in probes if _context(p, seg, side) == ctx]
    r1, a1 = _setting(latest, seg, side), _res(latest, seg, side)
    prev = _pair_before(same, latest, seg, side)
    fit = {"latest": [latest["run"], r1, a1]}
    if prev is not None:
        slope = (a1 - _res(prev, seg, side)) / (r1 - _setting(prev, seg, side))
        fit.update(method="secant", points=[[prev["run"], _setting(prev, seg, side), _res(prev, seg, side)],
                                            [latest["run"], r1, a1]])
    else:
        slope = None
        for j in range(len(probes) - 1, -1, -1):
            q = probes[j]
            p = _pair_before([x for x in probes[:j] if _context(x, seg, side) == _context(q, seg, side)], q, seg,
                             side)
            if p is not None:
                slope = (_res(q, seg, side) - _res(p, seg, side)) / (_setting(q, seg, side) - _setting(p, seg, side))
                fit.update(method="newton, slope borrowed from another context",
                           slope_from=[[p["run"], _setting(p, seg, side), _res(p, seg, side)],
                                       [q["run"], _setting(q, seg, side), _res(q, seg, side)]])
                break
    if slope is None:
        nxt = r1 + session["declared"]["first_step_deg"]
        fit.update(method="first step (no slope measured yet)", slope=None)
    else:
        fit["slope"] = round(slope, 6)
        if abs(slope) < MIN_SLOPE:
            raise CalibrationError("ZERO_SLOPE", "%s: slope %.4f (|slope| < %.3f) -- this setting does not move "
                                                 "its residual; it cannot be calibrated this way"
                                   % (term_key(seg, side), slope, MIN_SLOPE))
        nxt = r1 - a1 / slope
    if abs(nxt) > MAX_ROLL_DEG:
        raise CalibrationError("DIVERGED", "%s: next setting %.3f is beyond %.0f deg" % (term_key(seg, side), nxt,
                                                                                        MAX_ROLL_DEG))
    fit["next"] = round(nxt, ROLL_DECIMALS)
    return fit


def _settings_of(p):
    return {"roll_deg": {s: dict(p["settings"]["roll_deg"][s]) for s in SEGMENTS},
            "window_shift_deg": dict(p["settings"]["window_shift_deg"])}


def plan(session, probes) -> dict:
    """PROBE (the next settings to run) or CONVERGED (the certifying probe),
    judged on the LATEST probe. Refusals raise CalibrationError."""
    tol = session["declared"]["tolerance_deg"]
    wtol = session["declared"]["window_tolerance_deg"]
    if not probes:
        zero = {s: {side: 0.0 for side in SIDES} for s in SEGMENTS}
        return {"status": "PROBE", "phase": "baseline", "why": "no probe yet: measure the reference unrolled",
                "next": {"roll_deg": zero, "window_shift_deg": {b: 0.0 for b in _bones()}}, "terms": {}}
    latest = probes[-1]
    terms = {term_key(s, side): {"setting": _setting(latest, s, side), "residual_deg": _res(latest, s, side),
                                 "converged": abs(_res(latest, s, side)) < tol}
             for s in SEGMENTS for side in SIDES}
    out = {"latest_probe": latest["run"], "tolerance_deg": tol, "terms": terms}
    for seg in SEGMENTS:
        bad = [side for side in SIDES if not terms[term_key(seg, side)]["converged"]]
        if bad:
            nxt = _settings_of(latest)
            for side in bad:
                fit = solve_term(session, probes, seg, side)
                terms[term_key(seg, side)]["fit"] = fit
                nxt["roll_deg"][seg][side] = fit["next"]
            _budget(session, probes)
            out.update(status="PROBE", phase=seg, next=nxt,
                       why="%s residual %s outside +/-%g deg" % (seg, ", ".join(
                           "%s %.4f" % (side, _res(latest, seg, side)) for side in bad), tol))
            return out
    windows = {}
    for b in _bones():
        applied = float(latest["settings"]["window_shift_deg"].get(b, 0.0))
        measured = float(latest["bind_angle_deg"][b])
        windows[b] = {"applied_shift_deg": applied, "measured_shift_deg": round(measured, 6),
                      "difference_deg": round(measured - applied, 6), "within": abs(measured - applied) <= wtol}
    out.update(windows=windows, window_tolerance_deg=wtol)
    if all(w["within"] for w in windows.values()):
        out.update(status="CONVERGED", phase="converged", certifying_probe=latest["run"],
                   solution=_settings_of(latest),
                   why="every residual inside +/-%g deg and every applied window within %g deg of the bind's "
                       "measured twist, in ONE probe" % (tol, wtol))
        return out
    nxt = _settings_of(latest)
    nxt["window_shift_deg"] = {b: round(w["measured_shift_deg"], SHIFT_DECIMALS) for b, w in windows.items()}
    _budget(session, probes)
    out.update(status="PROBE", phase="windows", next=nxt,
               why="rolls converged; the windows applied differ from the bind's measured twist by more than %g deg: "
                   "re-run with the measured shifts (the rolls are re-checked there)" % wtol)
    return out


def _budget(session, probes):
    n = session["declared"]["max_probes"]
    if len(probes) >= n:
        raise CalibrationError("NOT_CONVERGED", "%d probes without convergence (max_probes %d)" % (len(probes), n))


# ==========================================================================
# the record
# ==========================================================================

def _canonical(doc):
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def record_digest(doc) -> str:
    body = {k: v for k, v in doc.items() if k != "record_sha256"}
    return hashlib.sha256(_canonical(body)).hexdigest()


def verify_settings(solution, reference_mode, humanoid_twist) -> dict:
    """The record's settings in the shape the verify chain writes into the manifest."""
    r = solution["roll_deg"]
    shifts = {b: v for b, v in solution["window_shift_deg"].items()}
    return {"humanoid_reference": reference_mode,
            "reference_roll": {"Left": r["upper_arm"]["Left"], "Right": r["upper_arm"]["Right"],
                               "LeftForearm": r["forearm"]["Left"], "RightForearm": r["forearm"]["Right"]},
            "twist_window_shift": shifts if any(abs(v) > 0.0 for v in shifts.values()) else None,
            "humanoid_twist": dict(humanoid_twist)}


def calibration_record(session, probes, planned, *, candidate, code) -> dict:
    """The CONVERGED record, bound to the exact candidate and reference."""
    if planned.get("status") != "CONVERGED":
        raise CalibrationError("NOT_CONVERGED", "a record is written only from a CONVERGED plan")
    cert = [p for p in probes if p["run"] == planned["certifying_probe"]]
    if len(cert) != 1 or cert[0] is not probes[-1]:
        raise CalibrationError("NOT_CONVERGED", "the certifying probe must be the latest probe")
    if candidate.get("sha256") != session["candidate_sha256"]:
        raise CalibrationError("MIXED_CANDIDATE", "the record's candidate is not the session's")
    doc = {"schema": SCHEMA, "status": "CONVERGED",
           "candidate": dict(candidate), "reference_mode": session["reference_mode"],
           "humanoid_twist": dict(session["humanoid_twist"]),
           "identity": dict(cert[0]["identity"]),
           "declared": dict(session["declared"]),
           "method": {"residual": RESIDUAL_DEFINITION, "muscle_to_angle": MUSCLE_TO_ANGLE,
                      "solver": "per-term secant on the two most recent probes sharing the term's context; "
                                "upper arm, then forearm, then windows; converged in ONE probe"},
           "solution": planned["solution"],
           "settings": verify_settings(planned["solution"], session["reference_mode"], session["humanoid_twist"]),
           "convergence": {"certifying_probe": planned["certifying_probe"], "terms": planned["terms"],
                           "windows": planned["windows"], "tolerance_deg": planned["tolerance_deg"],
                           "window_tolerance_deg": planned["window_tolerance_deg"]},
           "probes": copy.deepcopy(list(probes)), "code": dict(code),
           "not_a_verdict": "a calibration of Unity import settings for THIS candidate and reference; not a motion, "
                            "deformation or appearance verdict, and never transferable to another candidate"}
    doc["record_sha256"] = record_digest(doc)
    return doc


def check_record(doc, *, candidate_sha256, reference_mode=None) -> dict:
    """Refuse a record that is not intact, not converged, or not THIS
    candidate's and reference's; return its verify settings."""
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise CalibrationError("BAD_RECORD", "not a %s record" % SCHEMA)
    if doc.get("record_sha256") != record_digest(doc):
        raise CalibrationError("BAD_RECORD", "the record does not hash as it says (edited after it was written)")
    if doc.get("status") != "CONVERGED":
        raise CalibrationError("NOT_CONVERGED", "the record's status is %r" % doc.get("status"))
    have = (doc.get("candidate") or {}).get("sha256")
    if have != candidate_sha256:
        raise CalibrationError("MIXED_CANDIDATE", "the record calibrates candidate %s, not %s: a calibration is "
                                                  "never reused across candidates"
                               % (str(have)[:12], str(candidate_sha256)[:12]))
    if reference_mode is not None and doc.get("reference_mode") != reference_mode:
        raise CalibrationError("MIXED_REFERENCE", "the record calibrates reference %r, not %r"
                               % (doc.get("reference_mode"), reference_mode))
    want = verify_settings(doc["solution"], doc["reference_mode"], doc["humanoid_twist"])
    if want != doc.get("settings"):
        raise CalibrationError("BAD_RECORD", "the record's settings do not follow from its solution")
    return want
