"""B7's pre-registered pass criteria, evaluated on one twist-limit measurement.

docs/r14/evidence/replay-r1/limbs/10-calibration-package-b.md section B7
states five criteria, ALL required, before any run:

  1. evaluated neutral preserved -- the preserved Get/Set round trip leaves
     the arm chain within 0.01 deg of the bind;
  2. usable BIDIRECTIONAL range -- driving each twist muscle -1..+1 from the
     bind reaches at least +/-45 deg of signed twist each way, measured
     independently;
  3. continuity -- the 41-step sweep has no step larger than 3x the median
     step and no sign reversal of the slope;
  4. return-to-rest -- after the sweep, rest within 0.01 deg;
  5. combined-pose twist validated by an independent swing-twist
     decomposition (mechoracle.decompose); UNDEFINED is a FAILED
     measurement, never a zero.

This module only EVALUATES them on the JSON the Unity fixture
(unity/tests/HumanoidRoundTrip/TwistLimitTests.cs) emits; it changes none of
them. Pure: no Unity, no files. An UNDEFINED sample never counts as reached,
and a missing number is a FAIL with a reason, never a pass.
"""
from __future__ import annotations

import math
import statistics

import numpy as np

from factory.limbs import mechoracle

NEUTRAL_TOL_DEG = 0.01
RANGE_DEG = 45.0
CONTINUITY_RATIO = 3.0
RETURN_TOL_DEG = 0.01
#: steps smaller than this carry no slope sign (float noise at a clamp)
SLOPE_EPS_DEG = 1e-6
#: the C# decomposition and mechoracle.decompose must agree this closely
INDEPENDENT_TOL_DEG = 1e-6
#: mechoracle.decompose's validity bound equal to the fixture's cos(85 deg) rule
MAX_VALID_SWING_DEG = 170.0

TWIST_MUSCLES = ("Arm Twist In-Out", "Forearm Twist In-Out")
MEASURES = ("bone", "chain")
CRITERIA = ("1_neutral", "2_range", "3_continuity", "4_return", "5_combined")


def _verdict(ok: bool, reason: str | None = None, **facts) -> dict:
    return {"pass": bool(ok), "reason": reason, **facts}


def series(samples: list, measure: str = "bone") -> list:
    """[(muscle, twist_deg | None)] in sweep order; UNDEFINED -> None."""
    out = []
    for s in samples:
        d = s[measure]
        t = d.get("twist_deg")
        out.append((float(s["muscle"]), float(t) if d.get("status") == "DEFINED" and t is not None else None))
    return out


def unwrap_from_anchor(values: list, anchor: int) -> tuple:
    """Unwrap a (-180, 180] series outward from `anchor` (the sample nearest the
    bind, ~0 twist). None stays None and breaks nothing: the next defined value
    is unwrapped against the last defined one. -> (values, adjustments)."""
    out = list(values)
    adjustments = 0
    for rng in (range(anchor + 1, len(out)), range(anchor - 1, -1, -1)):
        prev = out[anchor]
        for i in rng:
            if out[i] is None:
                continue
            if prev is not None:
                while out[i] - prev > 180.0:
                    out[i] -= 360.0
                    adjustments += 1
                while out[i] - prev < -180.0:
                    out[i] += 360.0
                    adjustments += 1
            prev = out[i]
    return out, adjustments


def _anchor(ser: list, bind_muscle: float) -> int | None:
    defined = [i for i, (_, t) in enumerate(ser) if t is not None]
    if not defined:
        return None
    return min(defined, key=lambda i: abs(ser[i][0] - bind_muscle))


def reach(ser: list, bind_muscle: float) -> dict:
    """Criterion 2 on one sweep: signed extremes over DEFINED samples only."""
    n_undef = sum(t is None for _, t in ser)
    a = _anchor(ser, bind_muscle)
    if a is None:
        return _verdict(False, "no DEFINED sample: nothing was reached", min_deg=None, max_deg=None,
                        undefined=n_undef, unwrap_adjustments=0)
    vals, adj = unwrap_from_anchor([t for _, t in ser], a)
    defined = [v for v in vals if v is not None]
    lo, hi = min(defined), max(defined)
    ok = hi >= RANGE_DEG and lo <= -RANGE_DEG
    reason = None if ok else "reachable %.2f .. %+.2f deg; needs <= -%g and >= +%g" % (lo, hi, RANGE_DEG, RANGE_DEG)
    return _verdict(ok, reason, min_deg=lo, max_deg=hi, undefined=n_undef, unwrap_adjustments=adj)


def continuity(ser: list, bind_muscle: float) -> dict:
    """Criterion 3 on one sweep. Any UNDEFINED sample fails it: continuity
    through a sample that was not measured cannot be established."""
    n_undef = sum(t is None for _, t in ser)
    if n_undef:
        return _verdict(False, "%d UNDEFINED sample(s): continuity not measurable" % n_undef,
                        max_step=None, median_step=None, reversals=None)
    if len(ser) < 3:
        return _verdict(False, "fewer than 3 samples", max_step=None, median_step=None, reversals=None)
    vals, _ = unwrap_from_anchor([t for _, t in ser], _anchor(ser, bind_muscle))
    steps = [b - a for a, b in zip(vals, vals[1:])]
    mags = [abs(s) for s in steps]
    med = statistics.median(mags)
    mx = max(mags)
    signs = [1 if s > 0 else -1 for s in steps if abs(s) > SLOPE_EPS_DEG]
    reversals = sum(1 for a, b in zip(signs, signs[1:]) if a != b)
    if not med > SLOPE_EPS_DEG:
        return _verdict(False, "median step %.3g deg: the muscle does not move the measured twist" % med,
                        max_step=mx, median_step=med, reversals=reversals)
    reasons = []
    if mx > CONTINUITY_RATIO * med:
        reasons.append("max step %.4f > %g x median %.4f" % (mx, CONTINUITY_RATIO, med))
    if reversals:
        reasons.append("%d slope sign reversal(s)" % reversals)
    return _verdict(not reasons, "; ".join(reasons) or None, max_step=mx, median_step=med, reversals=reversals)


def independent(dec: dict) -> dict:
    """Re-decompose the emitted quaternion with mechoracle.decompose and compare."""
    q = dec.get("q_wxyz")
    axis = dec.get("axis")
    if q is None or axis is None or any(v is None for v in list(q) + list(axis)):
        return {"valid": False, "twist_deg": None, "agrees": False, "reason": "no quaternion/axis emitted"}
    r = mechoracle.decompose(np.asarray(q, float), np.asarray(axis, float), MAX_VALID_SWING_DEG)
    emitted_defined = dec.get("status") == "DEFINED"
    if r["valid"] != emitted_defined:
        return {"valid": r["valid"], "twist_deg": r["twist_deg"], "agrees": False,
                "reason": "status differs: emitted %s, mechoracle %s" % (dec.get("status"), r["reason"] or "DEFINED")}
    if not r["valid"]:
        return {"valid": False, "twist_deg": None, "agrees": True, "reason": r["reason"]}
    diff = abs(mechoracle.wrap(r["twist_deg"] - float(dec["twist_deg"])))
    return {"valid": True, "twist_deg": r["twist_deg"], "agrees": diff <= INDEPENDENT_TOL_DEG,
            "diff_deg": diff, "reason": None if diff <= INDEPENDENT_TOL_DEG else "differs by %.3g deg" % diff}


def combined(side_doc: dict, measure: str = "bone") -> dict:
    """Criterion 5: the combined pose was posed, its twist is DEFINED, and the
    independent decomposition agrees."""
    c = side_doc.get("combined") or {}
    if c.get("status") != "POSED":
        return _verdict(False, "combined pose not posed: %s" % c.get("status"), twist_deg=None)
    dec = c.get(measure) or {}
    ind = independent(dec)
    if dec.get("status") != "DEFINED":
        return _verdict(False, "UNDEFINED decomposition is a failed measurement: %s" % dec.get("reason"),
                        twist_deg=None, independent=ind)
    if not ind["agrees"]:
        return _verdict(False, "independent decomposition disagrees: %s" % ind["reason"],
                        twist_deg=dec.get("twist_deg"), independent=ind)
    return _verdict(True, None, twist_deg=float(dec["twist_deg"]), independent=ind)


def _num(x):
    return None if x is None else float(x)


def evaluate_side(side_doc: dict, measure: str = "bone") -> dict:
    """All five criteria for one side of one configuration.

    -> {"criteria": {name: verdict (per muscle for 2-4)}, "pass": all required}."""
    rt = side_doc.get("roundtrip") or {}
    neutral = _num(rt.get("arm_chain_max_delta_deg"))
    c1 = (_verdict(False, "no round-trip measurement", delta_deg=None) if neutral is None else
          _verdict(neutral <= NEUTRAL_TOL_DEG,
                   None if neutral <= NEUTRAL_TOL_DEG else "arm chain moved %.4f deg" % neutral, delta_deg=neutral))
    c2, c3, c4 = {}, {}, {}
    sweeps = side_doc.get("sweeps") or {}
    for mus in TWIST_MUSCLES:
        sw = sweeps.get(mus)
        if not sw:
            miss = _verdict(False, "no sweep of %s" % mus)
            c2[mus], c3[mus], c4[mus] = miss, miss, miss
            continue
        ser = series(sw["samples"], measure)
        bm = float(sw["bind_muscle"])
        c2[mus] = reach(ser, bm)
        c3[mus] = continuity(ser, bm)
        back = _num((sw.get("return_to_rest") or {}).get("arm_chain_max_vs_bind_deg"))
        c4[mus] = (_verdict(False, "no return-to-rest measurement", delta_deg=None) if back is None else
                   _verdict(back <= RETURN_TOL_DEG,
                            None if back <= RETURN_TOL_DEG else "rest off by %.4f deg" % back, delta_deg=back))
    c5 = combined(side_doc, measure)
    crit = {"1_neutral": c1, "2_range": c2, "3_continuity": c3, "4_return": c4, "5_combined": c5}
    ok = c1["pass"] and c5["pass"] and all(v["pass"] for d in (c2, c3, c4) for v in d.values())
    return {"criteria": crit, "pass": ok, "measure": measure}


def evaluate_case(doc: dict, measure: str = "bone") -> dict:
    """Both sides of one emitted configuration. A B7 PASS needs BOTH sides."""
    if not doc.get("measured"):
        return {"pass": False, "reason": "not measured", "sides": {}}
    sides = {s: evaluate_side(v, measure) for s, v in (doc.get("sides") or {}).items()}
    ok = set(sides) == {"Left", "Right"} and all(v["pass"] for v in sides.values())
    return {"pass": ok, "reason": None, "sides": sides}


def angles(doc: dict) -> dict:
    """Every recorded angle of one configuration, by path (None = UNDEFINED),
    for comparing a control against default."""
    out = {"roundtrip_arm_chain_max_delta_deg": doc.get("roundtrip_arm_chain_max_delta_deg")}
    for side, s in (doc.get("sides") or {}).items():
        for block in ("roundtrip", "zero_muscle"):
            for k, v in (s.get(block) or {}).items():
                if isinstance(v, dict) and "status" in v:
                    out["%s/%s/%s" % (side, block, k)] = v.get("twist_deg")
                elif isinstance(v, dict):
                    for kk, vv in v.items():
                        out["%s/%s/%s/%s" % (side, block, k, kk)] = vv
                else:
                    out["%s/%s/%s" % (side, block, k)] = v
        for mus, sw in (s.get("sweeps") or {}).items():
            for smp in sw.get("samples", []):
                for m in MEASURES:
                    out["%s/sweep/%s/%02d/%s" % (side, mus, smp["step"], m)] = smp[m].get("twist_deg")
            for k, v in (sw.get("return_to_rest") or {}).items():
                out["%s/return/%s/%s" % (side, mus, k)] = v
        c = s.get("combined") or {}
        for m in MEASURES:
            out["%s/combined/%s" % (side, m)] = (c.get(m) or {}).get("twist_deg")
    return out


def control_diff(default_doc: dict, control_doc: dict) -> tuple:
    """-> (max |difference| deg, worst path). A key present in one only, or a
    DEFINED vs UNDEFINED mismatch, is +inf."""
    a, b = angles(default_doc), angles(control_doc)
    worst, where = 0.0, None
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k, "missing"), b.get(k, "missing")
        if x == "missing" or y == "missing":
            d = math.inf
        elif x is None and y is None:
            d = 0.0
        elif x is None or y is None:
            d = math.inf
        else:
            d = abs(mechoracle.wrap(float(x) - float(y)))
        if d > worst:
            worst, where = d, k
    return worst, where
