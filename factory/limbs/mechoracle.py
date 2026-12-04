"""An independent MECHANICS ORACLE for arm twist helpers.

WHAT IT IS FOR. `factory.limbs.helperevidence` (up_helper_error /
swing_helper_error) proves DESIGN CONFORMANCE: the runtime executes the
declared aim constraint. It cannot prove the arm moves correctly -- a
conforming medial-up helper still flipped overhead. This module answers the
other question: given the bones' actual transforms, did each helper produce
the declared SIGNED MECHANICAL RESPONSE to its driver, and what does the skin
actually do under linear blend skinning? It shares no code with the driver
(the aim-frame look-at) nor with helperevidence / achieved: its quaternion
algebra, decomposition and skinning are written here, and the fixtures
(factory/limbs/mechfixtures.py) drive helpers by the aim-frame mechanism so
agreement between the two is a real cross-check.

CONVENTIONS (R3 section 8; one definition, used everywhere below)

  * Quaternions are (w, x, y, z) internally; dump rows are px,py,pz,qx,qy,qz,qw.
  * RELATIVE ORDER. The motion of a child C against a reference P is
        D = (P_bind^-1 C_bind)^-1 (P_now^-1 C_now)
    i.e. C's local rotation in P with the BIND REMOVED, expressed in C's own
    bind frame (so C_now = P_now P_bind^-1 C_bind D when P is C's parent).
  * TWIST AXIS. The unit segment direction at bind, world
    unit(head(axis_to) - head(axis_from)), carried into C's bind frame:
    a = C_bind^-1 * axis_world. A zero-length segment is UNDEFINED.
  * DECOMPOSITION. D = swing * twist with twist about a (Cayley/"swing-twist").
    Sign policy: D is put in the w >= 0 hemisphere, then
        twist = 2 atan2(v.a, w)  in (-180, 180]   (algebraic: positive is a
    positive quaternion angle about +a in the dump's own coordinates; it is
    not an anatomical name, and a mirrored side reads the opposite sign).
    VALIDITY: n = sqrt(w^2 + (v.a)^2) = cos(swing/2). n below
    cos(max_valid_swing/2) (declared in the spec) is UNDEFINED -- a swing near
    180 deg or a zero-norm twist projection is never zero twist.
  * UNWRAP. A single pose is principal (-180, 180]; residuals are wrapped to
    (-180, 180]. Along an ordered path (and for the slope/offset diagnosis,
    ordered by driver) consecutive values are unwrapped to the nearest 360k.

THE GATE is the angular residual  actual - expected  per pose, where
expected = signed_gain * driver_twist. Small inputs are gated like large
ones; only a zero driver demands a zero response. The per-pose bound is
`residual_deg`, plus -- only when the spec declares `twist_quantum_rad`
(a runtime profile; the analytic profile does not) -- the quantisation
noise of each decomposed twist, which grows as 1/n toward the validity
limit: residual_deg + deg(twist_quantum_rad) * (1/n_driver + 1/n_response). Ratios actual/driver are
diagnostic and reported None below `ratio_defined_min_deg`. The slope/offset
fit only DIAGNOSES a failure (OFFSET vs GAIN/WRONG_SIGN/DISCONNECTED); it
never passes one.

SEPARATE QUANTITIES: `constraint_strength` (the runtime constraint weight),
`signed_gain` (declared slope of the helper's own twist per unit driver twist:
-1 = full cancellation for a helper parented to its driver), and the spatial
vertex weights (mesh input). The LBS measure is reported per station as a
MEASUREMENT (surface roll, radius and area retention), never gated against an
invented quality limit; only an exact structural zero influence refuses.

Blender-free, Unity-free: numpy only.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np

SCHEMA = "af-mech-oracle/1"
POSE_TRANSFORMS_SCHEMA = "af-unity-pose-transforms/1"
SIDES = ("Left", "Right")

REQUIRED_TOLERANCES = ("residual_deg", "aim_residual_deg", "slope", "offset_deg", "max_valid_swing_deg",
                       "quaternion_norm", "axis_declaration_deg", "ratio_defined_min_deg",
                       "fit_min_driver_span_deg", "influence_zero_mm")


# --------------------------------------------------------------------------
# quaternion algebra (w, x, y, z) -- this module's own
# --------------------------------------------------------------------------

def q_from_row(row):
    """A dump row px,py,pz,qx,qy,qz,qw -> (position, quaternion w,x,y,z)."""
    r = [float(v) for v in row]
    return np.array(r[0:3]), np.array([r[6], r[3], r[4], r[5]])


def q_to_row(p, q):
    return [float(p[0]), float(p[1]), float(p[2]), float(q[1]), float(q[2]), float(q[3]), float(q[0])]


def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw])


def qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def qaxis(axis, deg):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    h = math.radians(deg) / 2.0
    return np.array([math.cos(h), *(math.sin(h) * a)])


def qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def qrot(q, v):
    return qmat(q) @ np.asarray(v, float)


def canon(q):
    """Hemisphere policy: w >= 0 (q and -q are one rotation)."""
    q = np.asarray(q, float)
    return -q if q[0] < 0.0 else q


def qangle(q):
    """Total rotation angle of q, degrees in [0, 180]."""
    c = canon(q)
    return math.degrees(2.0 * math.atan2(float(np.linalg.norm(c[1:])), float(c[0])))


def relative(p_bind, c_bind, p_now, c_now):
    """D = (P_b^-1 C_b)^-1 (P_n^-1 C_n): C's motion against P, bind removed,
    in C's bind frame."""
    return qmul(qconj(qmul(qconj(p_bind), c_bind)), qmul(qconj(p_now), c_now))


def wrap(deg):
    """(-180, 180]."""
    r = math.fmod(float(deg) + 180.0, 360.0)
    if r <= 0.0:
        r += 360.0
    return r - 180.0


def unwrap(series):
    """Consecutive values moved to the nearest 360k of their predecessor."""
    out = []
    for v in series:
        if v is None:
            out.append(None)
            continue
        prev = next((o for o in reversed(out) if o is not None), None)
        out.append(v if prev is None else prev + wrap(v - prev))
    return out


def decompose(q, axis, max_valid_swing_deg):
    """Swing-twist of q about the unit `axis` (same frame).

    -> {"valid", "twist_deg", "swing_deg", "twist_norm", "reason"}. An axis of
    zero length, or a twist projection below cos(max_valid_swing/2), is
    UNDEFINED: twist_deg is None, never 0."""
    a = np.asarray(axis, float)
    na = float(np.linalg.norm(a))
    if not na > 1e-9:
        return {"valid": False, "twist_deg": None, "swing_deg": None, "twist_norm": None,
                "reason": "UNDEFINED: zero-length twist axis"}
    a = a / na
    c = canon(q / np.linalg.norm(q))
    p = float(c[1:] @ a)
    n = math.hypot(float(c[0]), p)
    swing = math.degrees(2.0 * math.acos(max(-1.0, min(1.0, n))))
    if n < math.cos(math.radians(max_valid_swing_deg) / 2.0):
        return {"valid": False, "twist_deg": None, "swing_deg": swing, "twist_norm": n,
                "reason": "UNDEFINED: swing %.3f deg exceeds the declared %.1f deg (twist projection norm %.3g)"
                          % (swing, max_valid_swing_deg, n)}
    return {"valid": True, "twist_deg": wrap(math.degrees(2.0 * math.atan2(p, float(c[0])))),
            "swing_deg": swing, "twist_norm": n, "reason": None}


def swing_part(q, axis):
    """The swing of q = swing * twist (unit quaternion), or None when undefined."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    c = canon(q)
    p = float(c[1:] @ a)
    n = math.hypot(float(c[0]), p)
    if n < 1e-9:
        return None
    t = np.array([c[0] / n, *(a * p / n)])
    return qmul(c, qconj(t))


def WRONG_transverse_projection_twist_deg(q, axis, transverse):
    """A NAMED WRONG ORACLE, kept so the fixtures can prove they expose it.

    Rotates a transverse vector by q, projects it onto the plane
    perpendicular to the ORIGINAL axis and reads its angle about that axis.
    It is not swing-twist decomposition: a pure 60 deg swing about the
    diagonal between `transverse` and axis x transverse reads
    atan(tan^2(30 deg)) = 18.43 deg of false roll (R3 section 4.2)."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    e1 = np.asarray(transverse, float)
    e1 = e1 - a * float(e1 @ a)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    r = qrot(q, e1)
    return math.degrees(math.atan2(float(r @ e2), float(r @ e1)))


def lbs_ring_analytic(t, tau_deg):
    """A ring skinned (1 - t) to a bone that stays and t to one twisted by
    tau about the ring's axis: p' = ((1 - t) + t e^{i tau}) p. Returns
    (surface roll deg or None, radius retention). The naive expectation
    t * tau is wrong except at t in {0, 1/2 (for the roll only), 1}."""
    z = complex(1.0 - t, 0.0) + t * complex(math.cos(math.radians(tau_deg)), math.sin(math.radians(tau_deg)))
    ret = abs(z)
    return (math.degrees(math.atan2(z.imag, z.real)) if ret > 1e-12 else None), ret


# --------------------------------------------------------------------------
# the spec binding
# --------------------------------------------------------------------------

def spec_digest(spec: dict) -> str:
    body = {k: v for k, v in spec.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _refusal(code, detail):
    return {"code": code, "detail": detail}


# --------------------------------------------------------------------------
# the evaluator
# --------------------------------------------------------------------------

class _Dump:
    def __init__(self, doc):
        self.doc = doc
        self.names = [b["name"] for b in doc["bones"]]
        self.paths = {b["name"]: b.get("path", "") for b in doc["bones"]}
        self.ix = {n: i for i, n in enumerate(self.names)}
        slots = doc.get("humanoid_slots") or {}
        self.slot_of = {v: k for k, v in slots.items()} if isinstance(slots, dict) else {}
        rows = [p for p in doc.get("poses") or [] if isinstance(p, dict)]
        self.rest = [p for p in rows if p.get("source") == "rest"]
        self.sweeps = [p for p in rows if p.get("source") == "sweep"]

    def parent(self, n):
        p = self.paths.get(n, "").split("/")
        return p[-2] if len(p) >= 2 else None

    def tf(self, row, n):
        return q_from_row(row["transforms"][self.ix[n]])


def _frame_refusals(doc, tol_qn, mesh):
    out = []
    s = (doc.get("avatar_root") or {}).get("lossy_scale")
    if isinstance(s, list) and len(s) == 3 and float(np.prod(s)) < 0.0:
        out.append(_refusal("FRAME_HANDEDNESS", "avatar_root lossy_scale %s has determinant < 0: a mirrored frame "
                            "reverses every twist sign; refused, not reinterpreted" % s))
    for i, m in enumerate((mesh or {}).get("bindposes") or []):
        d = float(np.linalg.det(np.asarray(m, float)[:3, :3]))
        if d < 0.0:
            out.append(_refusal("FRAME_HANDEDNESS", "mesh bindpose %d has det %.3f < 0" % (i, d)))
    for row in doc.get("poses") or []:
        for j, t in enumerate(row.get("transforms") or []):
            n = math.sqrt(sum(float(v) ** 2 for v in t[3:7]))
            if abs(n - 1.0) > tol_qn:
                out.append(_refusal("NONUNIT_QUATERNION", "row %r bone %d |q| = %.6f" % (row.get("sweep") or row.get(
                    "source"), j, n)))
                return out
    return out


def _side_of(dump, name):
    slot = dump.slot_of.get(name, name)
    for s in SIDES:
        if slot.startswith(s):
            return s
    return None


def evaluate(doc: dict, declarations: dict, spec: dict, *, evidence_subject_sha256=None, mesh=None,
             _twist_impl=None) -> dict:
    """Per pose per helper: expected, actual, residual, validity, and (with
    `mesh`) the LBS surface roll / retention / influence per station.

    `declarations` = {"subject_sha256", "spec_sha256", "helpers": [
        {"bone", "side", "carrier", "driven", "axis_from", "axis_to",
         "signed_gain", "constraint_strength", "strength_relation"?,
         "aim_axis_local"?, "parent_helper"? (chain_fraction)}]}
    `mesh` = {"vertices": [[x,y,z]] (world, at the dump's rest row),
              "weights": [{bone: w}], "bindposes"?: [4x4]}.
    `_twist_impl` replaces the decomposition -- for the wrong-oracle exposure
    test only."""
    out = {"schema": SCHEMA, "refusals": [], "helpers": [], "joint_twists": [], "verdict": "REFUSED"}
    if not isinstance(doc, dict) or doc.get("schema") != POSE_TRANSFORMS_SCHEMA:
        out["refusals"].append(_refusal("NOT_A_DUMP", "not an %s document" % POSE_TRANSFORMS_SCHEMA))
        return out
    tol = (spec or {}).get("tolerances") or {}
    missing = [k for k in REQUIRED_TOLERANCES if not isinstance(tol.get(k), (int, float))]
    digest = spec_digest(spec or {})
    out["spec"] = {"id": (spec or {}).get("id"), "version": (spec or {}).get("version"), "sha256": digest}
    if missing:
        out["refusals"].append(_refusal("SPEC_UNBOUND", "tolerances not declared before the run: %s" % missing))
    if declarations.get("spec_sha256") != digest:
        out["refusals"].append(_refusal("SPEC_UNBOUND", "declarations bind spec %s, evaluated against %s: "
                                        "tolerances were not bound before the run"
                                        % (declarations.get("spec_sha256"), digest)))
    declared_subject = declarations.get("subject_sha256")
    evidence_subject = evidence_subject_sha256 or doc.get("subject_sha256")
    out["subject"] = {"declared": declared_subject, "evidence": evidence_subject,
                      "bound": bool(declared_subject) and declared_subject == evidence_subject}
    if not declared_subject or not evidence_subject:
        out["refusals"].append(_refusal("UNBOUND_SUBJECT", "the evidence is not bound to a candidate hash"))
    elif declared_subject != evidence_subject:
        out["refusals"].append(_refusal("STALE_SUBJECT", "evidence is from candidate %s, the declarations are for "
                                        "%s" % (evidence_subject, declared_subject)))
    dump = _Dump(doc)
    if len(dump.rest) != 1:
        out["refusals"].append(_refusal("REST_ROWS", "the dump holds %d rest rows; the bind needs exactly one"
                                        % len(dump.rest)))
    if isinstance(tol.get("quaternion_norm"), (int, float)):
        out["refusals"].extend(_frame_refusals(doc, float(tol["quaternion_norm"]), mesh))
    if out["refusals"]:
        return out

    twist_of = _twist_impl or (lambda q, a: decompose(q, a, float(tol["max_valid_swing_deg"])))
    poses_spec = {p["name"]: p for p in (spec.get("poses") or [])}
    R0 = dump.rest[0]
    frames = []
    prev = None
    for row in dump.sweeps:
        f = row.get("recorded_frame")
        frames.append(None if f is None or prev is None else f - prev)
        prev = f if f is not None else prev

    out["joint_twists"] = _joint_twists(dump, R0, twist_of)
    lbs = _Lbs(dump, R0, mesh, spec, tol) if mesh else None
    if lbs is not None and lbs.refusals:
        out["refusals"].extend(lbs.refusals)
        return out

    for d in declarations.get("helpers") or []:
        out["helpers"].append(_evaluate_helper(dump, R0, d, tol, twist_of, poses_spec, frames, lbs))
    verdicts = [h["verdict"] for h in out["helpers"]]
    out["verdict"] = ("PASS" if verdicts and all(v == "PASS" for v in verdicts)
                      else "FAIL" if "FAIL" in verdicts else "UNMEASURED")
    return out


def _axis_world(dump, row, a, b):
    pa, _ = dump.tf(row, a)
    pb, _ = dump.tf(row, b)
    return pb - pa


def _joint_twists(dump, R0, twist_of):
    """Per sweep row per side: the decomposition of each arm joint about its
    segment -- the known-answer surface for the analytic fixtures."""
    out = []
    joints = (("LowerArm|UpperArm", "UpperArm", "LowerArm", "LowerArm", "Hand"),
              ("Hand|LowerArm", "LowerArm", "Hand", "LowerArm", "Hand"),
              ("UpperArm|Shoulder", "Shoulder", "UpperArm", "UpperArm", "LowerArm"))
    slots = dump.doc.get("humanoid_slots") or {}
    nm = lambda s: slots.get(s, s)                      # noqa: E731
    for row in dump.sweeps:
        sides = {}
        for side in SIDES:
            js = {}
            for key, p, c, fa, fb in joints:
                names = [nm(side + x) for x in (p, c, fa, fb)]
                if any(n not in dump.ix for n in names):
                    js[key] = {"valid": False, "twist_deg": None, "reason": "not in the dump"}
                    continue
                P, C, A, B = names
                _, pb = dump.tf(R0, P)
                _, cb = dump.tf(R0, C)
                _, pn = dump.tf(row, P)
                _, cn = dump.tf(row, C)
                axis = qrot(qconj(cb), _axis_world(dump, R0, A, B))
                js[key] = twist_of(relative(pb, cb, pn, cn), axis)
            sides[side] = js
        out.append({"sweep": row.get("sweep"), "sides": sides})
    return out


def _evaluate_helper(dump, R0, d, tol, twist_of, poses_spec, frames, lbs):
    h = d.get("bone")
    rec = {"bone": h, "side": d.get("side"), "signed_gain": d.get("signed_gain"),
           "constraint_strength": d.get("constraint_strength"), "reasons": [], "diagnosis": [],
           "poses": [], "fit": None, "lbs": None, "verdict": "UNMEASURED"}
    need = [d.get(k) for k in ("carrier", "driven", "axis_from", "axis_to")] + [h]
    absent = [n for n in need if n not in dump.ix]
    if absent:
        rec["reasons"].append(_refusal("MISSING_TRANSFORM", "not in the dump: %s" % absent))
        return rec
    hp = dump.parent(h)
    if hp not in dump.ix:
        rec["reasons"].append(_refusal("MISSING_TRANSFORM", "%s has no parent in the dump" % h))
        return rec
    side = d.get("side")
    wrong = [n for n in need[:4] if _side_of(dump, n) != side]
    path = dump.paths.get(h, "")
    if wrong or not any(("/" + n + "/") in ("/" + path + "/") for n in (d["carrier"], d["driven"])):
        rec["reasons"].append(_refusal("SIDE_MISMATCH", "declared side %s, but %s belong to another side or the "
                                       "helper's path %r does not hang from its own chain"
                                       % (side, wrong or [d["carrier"], d["driven"]], path)))
        return dict(rec, verdict="FAIL")
    g = d.get("signed_gain")
    s = d.get("constraint_strength")
    if not isinstance(g, (int, float)):
        rec["reasons"].append(_refusal("DECLARATION_INCONSISTENT", "no signed_gain declared"))
        return dict(rec, verdict="FAIL")
    rel_kind = d.get("strength_relation")
    if rel_kind == "aim_cancel" and (hp != d["driven"] or not isinstance(s, (int, float))
                                          or abs(g + s) > 1e-9):
        rec["reasons"].append(_refusal("DECLARATION_INCONSISTENT", "strength_relation aim_cancel needs the "
                                       "helper parented to its driven bone and signed_gain = -strength (gain %r, "
                                       "strength %r, parent %s)" % (g, s, hp)))
        return dict(rec, verdict="FAIL")
    # a forearm chain node (factory/limbs/mechruntime.py): parented to the
    # elbow helper, which hangs from the driven bone; response relative to
    # that helper = +strength x the driver's twist
    if rel_kind == "chain_fraction" and (hp != d.get("parent_helper") or dump.parent(hp) != d["driven"]
                                         or not isinstance(s, (int, float)) or not 0.0 < s < 1.0
                                         or abs(g - s) > 1e-9):
        rec["reasons"].append(_refusal("DECLARATION_INCONSISTENT", "strength_relation chain_fraction needs the node "
                                       "parented to its elbow helper %r (itself on %s), strength in (0, 1) and "
                                       "signed_gain = +strength (gain %r, strength %r, parent %s)"
                                       % (d.get("parent_helper"), d["driven"], g, s, hp)))
        return dict(rec, verdict="FAIL")

    _, cb = dump.tf(R0, d["carrier"])
    _, db = dump.tf(R0, d["driven"])
    _, hpb = dump.tf(R0, hp)
    hpos_b, hb = dump.tf(R0, h)
    axw = _axis_world(dump, R0, d["axis_from"], d["axis_to"])
    a_drv = qrot(qconj(db), axw)
    a_hlp = qrot(qconj(hb), axw)
    decl_axis = d.get("aim_axis_local")
    if decl_axis is not None:
        u = np.asarray(decl_axis, float)
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(u @ a_hlp) / (np.linalg.norm(u) * np.linalg.norm(
            a_hlp))))))
        if ang > float(tol["axis_declaration_deg"]):
            rec["reasons"].append(_refusal("AXIS_DECLARATION_MISMATCH", "declared aim axis is %.3f deg from the axis "
                                           "measured on the bind (%s vs %s): a mirrored or corrupted frame"
                                           % (ang, list(np.round(u, 4)), list(np.round(a_hlp / np.linalg.norm(a_hlp),
                                                                                        4)))))
            return dict(rec, verdict="FAIL")

    # the driver joint's key, side stripped ("LowerArm|UpperArm"): what a
    # spec pose names when it declares that joint's decomposition singular
    strip = lambda n: dump.slot_of.get(n, n)[len(side):]       # noqa: E731
    jkey = "%s|%s" % (strip(d["driven"]), strip(d["carrier"]))
    rec["driver_joint"] = jkey
    res_tol, aim_tol = float(tol["residual_deg"]), float(tol["aim_residual_deg"])
    tq = tol.get("twist_quantum_rad")
    tq_deg = math.degrees(float(tq)) if isinstance(tq, (int, float)) else 0.0
    ratio_min = float(tol["ratio_defined_min_deg"])
    for k, row in enumerate(dump.sweeps):
        label = row.get("sweep")
        ps = poses_spec.get(label) or {}
        in_range = ps.get("in_operating_range", True)
        _, cn = dump.tf(row, d["carrier"])
        _, dn = dump.tf(row, d["driven"])
        _, hpn = dump.tf(row, hp)
        hpos_n, hn = dump.tf(row, h)
        drv = twist_of(relative(cb, db, cn, dn), a_drv)
        rsp = twist_of(relative(hpb, hb, hpn, hn), a_hlp)
        # the helper must still point along its segment: a twist-only frozen
        # helper can pass a roll check while pointing the wrong way
        seg_now = _axis_world(dump, row, d["axis_from"], d["axis_to"])
        aim_now = qrot(hn, a_hlp)
        aim_res = math.degrees(math.acos(max(-1.0, min(1.0, float(aim_now @ seg_now) / (
            np.linalg.norm(aim_now) * np.linalg.norm(seg_now) + 1e-300)))))
        p = {"sweep": label, "in_operating_range": in_range, "frames_since_previous": frames[k],
             "recorded_frame": row.get("recorded_frame"), "driver_twist_deg": drv["twist_deg"],
             "driver_swing_deg": drv["swing_deg"], "actual_response_deg": rsp["twist_deg"],
             "expected_response_deg": None, "residual_deg": None, "aim_residual_deg": round(aim_res, 6),
             "ratio": None, "validity": "VALID", "why_undefined": None, "pass": None,
             "residual_tolerance_deg": None}
        if not (drv["valid"] and rsp["valid"]):
            p["validity"] = "UNDEFINED"
            p["why_undefined"] = drv["reason"] or rsp["reason"]
        else:
            exp = g * drv["twist_deg"]
            p["expected_response_deg"] = exp
            p["residual_deg"] = wrap(rsp["twist_deg"] - exp)
            p["residual_tolerance_deg"] = res_tol + (tq_deg * (1.0 / drv["twist_norm"] + 1.0 / rsp["twist_norm"])
                                                     if tq_deg else 0.0)
            if abs(drv["twist_deg"]) >= ratio_min:
                p["ratio"] = rsp["twist_deg"] / drv["twist_deg"]
        expect_undefined = jkey in (ps.get("expect_undefined") or ())
        if expect_undefined:
            p["pass"] = p["validity"] == "UNDEFINED"
            if not p["pass"]:
                rec["reasons"].append(_refusal("EXPECTED_UNDEFINED_BUT_DEFINED", "%s: the spec declares this pose "
                                               "singular and the oracle produced a number" % label))
        elif not in_range:
            p["pass"] = None
        elif p["validity"] == "UNDEFINED":
            rec["reasons"].append(_refusal("UNDEFINED_IN_RANGE", "%s: %s" % (label, p["why_undefined"])))
        else:
            ok_r = abs(p["residual_deg"]) <= p["residual_tolerance_deg"]
            ok_a = aim_res <= aim_tol
            p["pass"] = ok_r and ok_a
            if not ok_r:
                rec["reasons"].append(_refusal("RESIDUAL", "%s: actual %.4f - expected %.4f = %.4f deg (tolerance %g)"
                                               % (label, rsp["twist_deg"], exp, p["residual_deg"],
                                                  p["residual_tolerance_deg"])))
            if not ok_a:
                rec["reasons"].append(_refusal("AIM_RESIDUAL", "%s: the helper's aim is %.4f deg off its segment "
                                               "(tolerance %g)" % (label, aim_res, aim_tol)))
        if lbs is not None:
            p["lbs"] = lbs.pose(row, d, hp, drv)
        rec["poses"].append(p)

    rec["fit"] = _fit(rec["poses"], g, tol)
    rec["diagnosis"] = rec["fit"].pop("diagnosis")
    if lbs is not None:
        rec["lbs"] = lbs.summary(rec["poses"], h)
        moved = any(p["validity"] == "VALID" and p["in_operating_range"] and abs(p["actual_response_deg"]) > res_tol
                    for p in rec["poses"])
        if moved and rec["lbs"]["max_influence_mm"] is not None and rec["lbs"]["max_influence_mm"] <= float(
                tol["influence_zero_mm"]):
            rec["reasons"].append(_refusal("ZERO_INFLUENCE", "the helper rotated (max |response| %.3f deg) but moved "
                                           "no vertex (max %.3g mm; helper weight total %.6g)"
                                           % (max(abs(p["actual_response_deg"]) for p in rec["poses"]
                                                  if p["actual_response_deg"] is not None),
                                              rec["lbs"]["max_influence_mm"], rec["lbs"]["helper_weight_total"])))
    gated = [p for p in rec["poses"] if p["pass"] is not None]
    if rec["reasons"]:
        rec["verdict"] = "FAIL"
    elif gated and all(p["pass"] for p in gated):
        rec["verdict"] = "PASS"
    return rec


def _fit(poses, g, tol):
    """DIAGNOSIS only: residual = offset + slope_error * driver over the valid
    in-range poses, ordered by driver and unwrapped; offset = circular mean
    first so a 180 deg offset is not split into +/-180."""
    pts = [(p["driver_twist_deg"], p["residual_deg"]) for p in poses
           if p["validity"] == "VALID" and p["in_operating_range"] and p["residual_deg"] is not None]
    fit = {"status": "UNMEASURED", "n": len(pts), "offset_deg": None, "slope_error": None, "actual_slope": None,
           "declared_slope": g, "diagnosis": []}
    if not pts:
        return fit
    r = np.radians([v for _, v in pts])
    c0 = math.degrees(math.atan2(float(np.mean(np.sin(r))), float(np.mean(np.cos(r)))))
    pts.sort(key=lambda t: t[0])
    x = np.array([t[0] for t in pts])
    y = np.array(unwrap([wrap(v - c0) for _, v in pts]))
    span = float(x.max() - x.min())
    if span < float(tol["fit_min_driver_span_deg"]):
        spread = float(y.max() - y.min())
        off = wrap(c0 + float(np.mean(y)))
        fit.update({"status": "SLOPE_UNMEASURED", "driver_span_deg": span, "residual_spread_deg": spread})
        if spread <= 2.0 * float(tol["offset_deg"]):
            fit["offset_deg"] = off
            if abs(off) > float(tol["offset_deg"]):
                fit["diagnosis"].append(_refusal("OFFSET", "constant residual %.3f deg (driver span %.2f deg too "
                                                 "small to measure a slope)" % (off, span)))
        elif any(abs(v) > float(tol["residual_deg"]) for _, v in pts):
            fit["diagnosis"].append(_refusal("UNRESOLVED", "residual varies by %.3f deg but the driver span %.2f deg "
                                             "is too small to separate slope from offset" % (spread, span)))
        return fit
    b, c = np.polyfit(x, y, 1)
    off = wrap(c0 + float(c))
    A = g + float(b)
    fit.update({"status": "MEASURED", "offset_deg": off, "slope_error": float(b), "actual_slope": A,
                "driver_span_deg": span})
    st = float(tol["slope"])
    if abs(g) > st and abs(A) <= st:
        fit["diagnosis"].append(_refusal("DISCONNECTED", "response slope %.4f: the helper does not respond to its "
                                         "driver (declared %.4f)" % (A, g)))
    elif abs(g) > st and abs(A + g) <= st:
        fit["diagnosis"].append(_refusal("WRONG_SIGN", "response slope %.4f, declared %.4f: reversed" % (A, g)))
    elif abs(A - g) > st:
        fit["diagnosis"].append(_refusal("GAIN_ERROR", "response slope %.4f, declared %.4f (x%.3f)"
                                         % (A, g, (A / g) if abs(g) > st else float("nan"))))
    if abs(off) > float(tol["offset_deg"]):
        fit["diagnosis"].append(_refusal("OFFSET", "constant residual %.3f deg with slope error %.4f: a frame/up "
                                         "offset, not a gain" % (off, float(b))))
    return fit


# --------------------------------------------------------------------------
# linear blend skinning -- surface roll and retention per station
# --------------------------------------------------------------------------

class _Lbs:
    def __init__(self, dump, R0, mesh, spec, tol):
        self.dump, self.R0 = dump, R0
        self.refusals = []
        cfg = spec.get("lbs") or {}
        self.stations = [float(t) for t in cfg.get("stations") or []]
        self.band = float(cfg.get("band", 0.02))
        self.roll_min_ret = float(cfg.get("roll_defined_min_retention", 0.05))
        self.tol = tol
        self.V = np.asarray(mesh.get("vertices") or [], float).reshape(-1, 3)
        W = mesh.get("weights") or []
        if len(W) != len(self.V) or not self.stations:
            self.refusals.append(_refusal("MESH_INPUT", "vertices/weights mismatch or no stations declared"))
            return
        bones = sorted({b for w in W for b in w})
        unknown = [b for b in bones if b not in dump.ix]
        if unknown:
            self.refusals.append(_refusal("MESH_BONE_UNKNOWN", "weights name bones absent from the dump: %s" % unknown))
            return
        self.bones = bones
        self.Wm = np.array([[float(w.get(b, 0.0)) for b in bones] for w in W])
        sums = self.Wm.sum(axis=1)
        wtol = float(cfg.get("weight_sum_tol", 1e-6))
        if np.any(np.abs(sums - 1.0) > wtol):
            self.refusals.append(_refusal("WEIGHTS_NOT_NORMALIZED", "max |sum - 1| = %.3g (tolerance %g): Unity "
                                          "normalises and this oracle will not guess how"
                                          % (float(np.max(np.abs(sums - 1.0))), wtol)))
        self.max_influences = int(np.max((self.Wm > 0).sum(axis=1))) if len(self.Wm) else 0
        self.bind = {b: dump.tf(R0, b) for b in bones}

    def _skin(self, row, override=None):
        acc = np.zeros_like(self.V)
        for j, b in enumerate(self.bones):
            pb, qb = self.bind[b]
            pn, qn = override[b] if override and b in override else self.dump.tf(row, b)
            M = qmat(qn) @ qmat(qb).T
            acc += self.Wm[:, j:j + 1] * ((self.V - pb) @ M.T + pn)
        return acc

    def pose(self, row, d, hp, drv):
        dump, R0 = self.dump, self.R0
        h = d["bone"]
        out = {"stations": [], "influence_mm": None}
        now = self._skin(row)
        # influence: the same skinning with the helper held riding its parent
        if h in self.bones:
            ppb, pqb = dump.tf(R0, hp)
            ppn, pqn = dump.tf(row, hp)
            hpos_b, hq_b = self.bind[h]
            ride_q = qmul(pqn, qmul(qconj(pqb), hq_b))
            ride_p = ppn + qrot(pqn, qrot(qconj(pqb), hpos_b - ppb))
            ride = self._skin(row, {h: (ride_p, ride_q)})
            out["influence_mm"] = float(np.max(np.linalg.norm(now - ride, axis=1))) * 1000.0
        else:
            out["influence_mm"] = 0.0
        if not drv["valid"]:
            return out
        # reference: the carrier carried by the driven bone's SWING only
        _, cb = dump.tf(R0, d["carrier"])
        dpb, db = dump.tf(R0, d["driven"])
        _, cn = dump.tf(row, d["carrier"])
        dpn, dn = dump.tf(row, d["driven"])
        axw = _axis_world(dump, R0, d["axis_from"], d["axis_to"])
        a_loc = qrot(qconj(db), axw)
        D = relative(cb, db, cn, dn)
        S = swing_part(D, a_loc)
        ref_now = qmul(qmul(cn, qmul(qconj(cb), db)), S)
        # back into bind space: p_b = db * ref_now^-1 (p' - head_now) + head_bind
        back = (now - dpn) @ (qmat(db) @ qmat(ref_now).T).T + dpb
        f = axw / np.linalg.norm(axw)
        L = float(np.linalg.norm(axw))
        e1 = np.cross(f, [0.0, 0.0, 1.0])
        if np.linalg.norm(e1) < 1e-6:
            e1 = np.cross(f, [1.0, 0.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(f, e1)
        t_all = (self.V - dpb) @ f / L
        drv_col = self.bones.index(d["driven"]) if d["driven"] in self.bones else None
        hel_col = self.bones.index(h) if h in self.bones else None
        for t in self.stations:
            sel = np.abs(t_all - t) <= self.band
            if sel.sum() < 3:
                out["stations"].append({"t": t, "n": int(sel.sum()), "validity": "UNDEFINED",
                                        "why_undefined": "fewer than 3 vertices in the band"})
                continue
            x0 = self.V[sel] - dpb
            x1 = back[sel] - dpb
            P0 = np.stack([x0 @ e1, x0 @ e2], axis=1)       # centred on the AXIS, not the centroid
            P1 = np.stack([x1 @ e1, x1 @ e2], axis=1)
            cross = float(np.sum(P0[:, 0] * P1[:, 1] - P0[:, 1] * P1[:, 0]))
            dot = float(np.sum(P0 * P1))
            ret = math.sqrt(float(np.sum(P1 * P1)) / float(np.sum(P0 * P0)))
            C0, C1 = P0.T @ P0, P1.T @ P1
            area = math.sqrt(max(0.0, float(np.linalg.det(C1))) / float(np.linalg.det(C0))) if np.linalg.det(
                C0) > 0 else None
            t_w = float(np.mean(self.Wm[sel, drv_col])) if drv_col is not None else None
            h_w = float(np.mean(self.Wm[sel, hel_col])) if hel_col is not None else 0.0
            tau = drv["twist_deg"]
            ana = lbs_ring_analytic(t_w, tau) if t_w is not None and h_w + t_w > 0 else (None, None)
            st = {"t": t, "n": int(sel.sum()), "driven_weight": t_w, "helper_weight": h_w,
                  "radius_retention": ret, "area_retention": area,
                  "naive_fraction_roll_deg": (t_w * tau) if t_w is not None else None,
                  "lbs_ideal_helper_roll_deg": ana[0], "lbs_ideal_helper_retention": ana[1],
                  "surface_roll_deg": None, "validity": "VALID", "why_undefined": None}
            if ret < self.roll_min_ret:
                st["validity"] = "UNDEFINED"
                st["why_undefined"] = "ring collapsed to %.4f of its radius: its roll is undefined" % ret
            else:
                st["surface_roll_deg"] = math.degrees(math.atan2(cross, dot))
            out["stations"].append(st)
        return out

    def summary(self, poses, helper):
        infl = [p["lbs"]["influence_mm"] for p in poses if p.get("lbs") and p["lbs"]["influence_mm"] is not None]
        hw = float(self.Wm[:, self.bones.index(helper)].sum()) if helper in self.bones else 0.0
        return {"max_influence_mm": max(infl) if infl else None, "max_influences_per_vertex": self.max_influences,
                "helper_weight_total": hw,
                "measured_not_gated": "surface roll, radius and area retention are measurements; no universal "
                                      "quality limit is applied here"}
