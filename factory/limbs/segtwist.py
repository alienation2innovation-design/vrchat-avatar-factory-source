"""PER-SEGMENT forearm twist, measured SEPARATELY -- never one aggregate.

WHY (B10 step 1, Gary 2026-09-29: "measure before tuning"). B8 left the
LowerArm twisted 17.71 deg about its own bind axis while the Hand sat exact,
and `factory.motion.achieved.forearm_roll_deg` read ~0: that reading is the
SUM of the LowerArm's twist in the UpperArm and the Hand's twist in the
LowerArm, so two equal and opposite internal rotations cancel inside it. A
forearm whose LowerArm is wrung +40 and whose Hand is wrung back -40 reads as
an untwisted forearm. This instrument reports each rotation on its own.

WHAT IT READS. A `af-unity-pose-transforms/1` dump (Unity world metres, rows
px,py,pz,qx,qy,qz,qw aligned with `bones[]`) with exactly ONE row whose
`source` is "rest" (case bind.imported): that row is the BIND, and every
value below is bind-relative (bind = 0).

DEFINITIONS (one convention, used by every quantity; `DEFINITIONS` below is
the machine-readable copy emitted with every document)

  * AXIS. f = unit(Hand.position - LowerArm.position) at the BIND, in world:
    the bind forearm axis LowerArm->Hand. EVERY quantity here is decomposed
    about this one axis (carried into the child's bind frame), including the
    Hand-in-LowerArm twist -- the same axis `achieved.core()` uses for both
    joints. A hand axis (Hand->MiddleProximal) is NOT used: it would make the
    two components twists about different lines, and their sum meaningless.
  * ORDER. The motion of a child C against a reference P is
        D = (P_bind^-1 C_bind)^-1 (P_now^-1 C_now)
    (factory.limbs.mechoracle.relative): C's local rotation in P with the bind
    removed, in C's bind frame; the axis is a = C_bind^-1 f. "World" as the
    reference means P = identity.
  * DECOMPOSITION. D = swing * twist about a (mechoracle.decompose): D put in
    the w >= 0 hemisphere, twist = 2 atan2(v.a, w) in (-180, 180].
  * SIGN. `algebraic_deg` is that twist: positive = a positive quaternion
    angle about +a in the dump's own (Unity, left-handed) coordinates. It is
    NOT anatomical, and the mirrored side reads the opposite algebraic sign
    for the same anatomical motion. `deg` is s * algebraic_deg with
    s = side (+1 Right, -1 Left) x handedness (+1 left-handed, -1
    right-handed): POSITIVE = PRONATION on either side -- the sign
    `achieved.forearm_roll_deg` uses.
  * VALIDITY. VALID: a number. UNDEFINED: the decomposition's swing exceeds
    MAX_VALID_SWING_DEG (twist projection norm cos(swing/2) below
    cos(170/2)), or the bind axis has zero length -- value None, never 0.
    MISSING: a bone the quantity needs is not in the dump -- value None.

THE QUANTITIES (per pose, per side)

  lowerarm_in_upperarm_twist   LowerArm vs UpperArm
  hand_in_lowerarm_twist       Hand vs LowerArm
  helper_rel_lowerarm_twist    Z<Side>LowerArmTwist vs LowerArm (the aim
                               helper's designed response: -1 x the first)
  helper_rel_upperarm_twist    Z<Side>LowerArmTwist vs UpperArm (the roll the
                               helper keeps; designed 0 up to the aim
                               design's oblique-swing geometry, mechruntime)
  lowerarm_own_axis_world_twist  LowerArm vs WORLD: its world delta about its
                               own bind axis (what B8's 17.71 deg was). It
                               includes everything above the LowerArm.
  aggregate_hand_in_upperarm_twist  Hand vs UpperArm, decomposed DIRECTLY.

  component_sum_deg = lowerarm_in_upperarm + hand_in_lowerarm. This is
  EXACTLY `achieved.forearm_roll_deg` (core() line: s * (twist(dlu, au) +
  twist(dhl, al)); core's dlu is the same rotation conjugated into the
  parent frame with the axis carried the same way, so each twist is equal).
  The DIRECT aggregate equals that sum when the chain's swings are small or
  share an axis; swing-twist is not additive across a swung joint, so under
  elbow flexion the two differ -- `sum_minus_aggregate_deg` reports how much.

CANCELLATION ("opposing internal rotations fool the aggregate"). Flagged
when the larger component is at least CANCEL_COMPONENT_MIN_DEG, the two
components have opposite signs, and |component_sum| is at most
CANCEL_FRACTION x the larger component: the aggregate hides most of what the
segments did. `cancelled_deg` = |c1| + |c2| - |c1 + c2|. With either
component not VALID the flag is None (unmeasured), never False.

Blender-free, Unity-free: numpy + mechoracle's algebra only.
"""
from __future__ import annotations

import math

import numpy as np

from factory.limbs import mechoracle as O

SCHEMA = "af-seg-twist/1"
POSE_TRANSFORMS_SCHEMA = "af-unity-pose-transforms/1"
SIDES = ("Left", "Right")
VALID, UNDEFINED, MISSING = "VALID", "UNDEFINED", "MISSING"

#: the singularity guard -- the same value as mechruntime.MAX_VALID_SWING_DEG
#: and achieved.TWIST_MAX_VALID_SWING_DEG (a test pins all three together)
MAX_VALID_SWING_DEG = 170.0
#: the larger component must twist at least this far for a cancellation to
#: be worth naming (10x the ~0.5 deg the achieved twist check calls agreement)
CANCEL_COMPONENT_MIN_DEG = 5.0
#: |component sum| at most this fraction of the larger component: the
#: aggregate shows under a quarter of what one segment did
CANCEL_FRACTION = 0.25
#: the default helper name; `{side}` is Left / Right
HELPER_PATTERN = "Z{side}LowerArmTwist"

#: (key, reference, child): reference None = WORLD
QUANTITIES = (
    ("lowerarm_in_upperarm_twist", "UpperArm", "LowerArm"),
    ("hand_in_lowerarm_twist", "LowerArm", "Hand"),
    ("helper_rel_lowerarm_twist", "LowerArm", "Helper"),
    ("helper_rel_upperarm_twist", "UpperArm", "Helper"),
    ("lowerarm_own_axis_world_twist", None, "LowerArm"),
    ("aggregate_hand_in_upperarm_twist", "UpperArm", "Hand"),
)

_AXIS = "the BIND forearm axis unit(Hand - LowerArm), world, carried into the child's bind frame"
DEFINITIONS = {
    "_convention": {
        "axis": _AXIS,
        "order": "D = (P_bind^-1 C_bind)^-1 (P_now^-1 C_now) (mechoracle.relative); P = identity for WORLD",
        "decomposition": "swing-twist, w >= 0 hemisphere, twist = 2 atan2(v.a, w) in (-180, 180]",
        "sign": "deg = s * algebraic_deg, s = (+1 Right, -1 Left) x (+1 left-handed, -1 right-handed): "
                "positive = PRONATION on either side (achieved.forearm_roll_deg's sign); algebraic_deg is the "
                "dump-coordinate sign and flips on the mirrored side",
        "relative_to": "the dump's single `rest` row (bind.imported): bind = 0",
        "validity": {VALID: "a number",
                     UNDEFINED: "swing past MAX_VALID_SWING_DEG or a zero-length bind axis: None, never 0",
                     MISSING: "a bone the quantity needs is not in the dump: None"},
    },
    "lowerarm_in_upperarm_twist": {"reference": "UpperArm", "child": "LowerArm", "axis": _AXIS},
    "hand_in_lowerarm_twist": {"reference": "LowerArm", "child": "Hand", "axis": _AXIS,
                               "note": "the forearm axis, NOT a hand axis, so it sums with the LowerArm's"},
    "helper_rel_lowerarm_twist": {"reference": "LowerArm", "child": HELPER_PATTERN, "axis": _AXIS,
                                  "note": "aim_cancel design: -1 x lowerarm_in_upperarm_twist"},
    "helper_rel_upperarm_twist": {"reference": "UpperArm", "child": HELPER_PATTERN, "axis": _AXIS,
                                  "note": "aim_cancel design: ~0 (the upper arm's roll), up to the oblique-swing "
                                          "geometry mechruntime reports"},
    "lowerarm_own_axis_world_twist": {"reference": "WORLD", "child": "LowerArm", "axis": _AXIS,
                                      "note": "the LowerArm's world delta about its own bind axis (B8's 17.71); "
                                              "includes every rotation above it"},
    "aggregate_hand_in_upperarm_twist": {
        "reference": "UpperArm", "child": "Hand", "axis": _AXIS,
        "note": "the whole chain decomposed DIRECTLY; achieved.forearm_roll_deg is component_sum_deg, which "
                "equals this only when the chain's swings are small or coaxial"},
    "component_sum_deg": {
        "quantity": "lowerarm_in_upperarm_twist + hand_in_lowerarm_twist (both `deg`)",
        "equals": "achieved.forearm_roll_deg (core) exactly, by construction; None unless both VALID"},
    "sum_minus_aggregate_deg": {"quantity": "wrap(component_sum_deg - aggregate_hand_in_upperarm_twist)"},
    "cancellation": {
        "quantity": "max(|c1|,|c2|) >= CANCEL_COMPONENT_MIN_DEG and sign(c1) != sign(c2) and "
                    "|c1 + c2| <= CANCEL_FRACTION * max(|c1|,|c2|)",
        "cancelled_deg": "|c1| + |c2| - |c1 + c2|",
        "unmeasured": "None when either component is not VALID"},
}
DECLARED_CONSTANTS = {"MAX_VALID_SWING_DEG": MAX_VALID_SWING_DEG,
              "CANCEL_COMPONENT_MIN_DEG": CANCEL_COMPONENT_MIN_DEG, "CANCEL_FRACTION": CANCEL_FRACTION}


class SegTwistError(ValueError):
    pass


def _index(doc):
    ix = {}
    for i, b in enumerate(doc.get("bones") or []):
        if isinstance(b, dict) and isinstance(b.get("name"), str) and b["name"] not in ix:
            ix[b["name"]] = i
    return ix


def bone_names(doc, side, helper_pattern=HELPER_PATTERN) -> dict:
    """{role: transform name or None (absent)} for one side."""
    slots = doc.get("humanoid_slots") if isinstance(doc.get("humanoid_slots"), dict) else {}
    ix = _index(doc)
    out = {}
    for role in ("UpperArm", "LowerArm", "Hand"):
        n = slots.get(side + role, side + role)
        out[role] = n if n in ix else None
    h = helper_pattern.format(side=side)
    out["Helper"] = h if h in ix else None
    return out


def _tf(row, i):
    t = (row.get("transforms") or [])[i] if i is not None and i < len(row.get("transforms") or []) else None
    if t is None:
        return None, None
    return O.q_from_row(t)


def _twist(pb, cb, pn, cn, f_world, s):
    """One quantity. p* None = WORLD reference."""
    ident = np.array([1.0, 0.0, 0.0, 0.0])
    pb = ident if pb is None else pb
    pn = ident if pn is None else pn
    axis = O.qrot(O.qconj(cb / np.linalg.norm(cb)), f_world)
    d = O.decompose(O.relative(pb, cb, pn, cn), axis, MAX_VALID_SWING_DEG)
    rec = {"swing_deg": None if d["swing_deg"] is None else round(d["swing_deg"], 4)}
    if not d["valid"]:
        rec.update(status=UNDEFINED, deg=None, algebraic_deg=None, reason=d["reason"])
        return rec
    rec.update(status=VALID, deg=round(s * d["twist_deg"], 4), algebraic_deg=round(d["twist_deg"], 4),
               reason=None)
    return rec


def cancellation(c1, c2):
    """The cancellation flag on two component values (degrees, or None)."""
    if c1 is None or c2 is None:
        return {"flag": None, "cancelled_deg": None, "reason": "a component is not VALID: unmeasured"}
    big = max(abs(c1), abs(c2))
    tot = c1 + c2
    flag = bool(big >= CANCEL_COMPONENT_MIN_DEG and c1 * c2 < 0.0 and abs(tot) <= CANCEL_FRACTION * big)
    return {"flag": flag, "cancelled_deg": round(abs(c1) + abs(c2) - abs(tot), 4),
            "reason": ("components %.3f and %.3f cancel to %.3f: the aggregate hides %.3f deg of segment twist"
                       % (c1, c2, tot, abs(c1) + abs(c2) - abs(tot))) if flag else None}


def side_twists(bind_row, row, ix, names, side, *, left_handed=True) -> dict:
    s = (1 if side == "Right" else -1) * (1 if left_handed else -1)
    B = {r: (_tf(bind_row, ix[n]) if n else (None, None)) for r, n in names.items()}
    N = {r: (_tf(row, ix[n]) if n else (None, None)) for r, n in names.items()}
    out = {}
    f = None
    if B["LowerArm"][0] is not None and B["Hand"][0] is not None:
        f = B["Hand"][0] - B["LowerArm"][0]
    for key, ref, child in QUANTITIES:
        need = [r for r in ((ref,) if ref else ()) + (child, "LowerArm", "Hand")]
        absent = sorted({r if r != "Helper" else HELPER_PATTERN.format(side=side)
                         for r in need if names.get(r) is None or B[r][1] is None or N[r][1] is None})
        if absent:
            out[key] = {"status": MISSING, "deg": None, "algebraic_deg": None, "swing_deg": None,
                        "reason": "not in the dump: " + ", ".join(absent)}
            continue
        if not float(np.linalg.norm(f)) > 1e-9:
            out[key] = {"status": UNDEFINED, "deg": None, "algebraic_deg": None, "swing_deg": None,
                        "reason": "UNDEFINED: zero-length bind forearm axis"}
            continue
        out[key] = _twist(B[ref][1] if ref else None, B[child][1], N[ref][1] if ref else None, N[child][1],
                          f, s)
    c1 = out["lowerarm_in_upperarm_twist"]["deg"]
    c2 = out["hand_in_lowerarm_twist"]["deg"]
    agg = out["aggregate_hand_in_upperarm_twist"]["deg"]
    csum = None if c1 is None or c2 is None else round(c1 + c2, 4)
    out["component_sum_deg"] = csum
    out["sum_minus_aggregate_deg"] = None if csum is None or agg is None else round(O.wrap(csum - agg), 4)
    out["cancellation"] = cancellation(c1, c2)
    return out


def seg_twist(doc: dict, *, left_handed=True, helper_pattern=HELPER_PATTERN) -> dict:
    """Every pose row (the rest row included, as a zero check), both sides."""
    if not isinstance(doc, dict) or doc.get("schema") != POSE_TRANSFORMS_SCHEMA:
        raise SegTwistError("not a %s dump" % POSE_TRANSFORMS_SCHEMA)
    rows = [r for r in doc.get("poses") or [] if isinstance(r, dict)]
    rest = [r for r in rows if r.get("source") == "rest"]
    if len(rest) != 1:
        raise SegTwistError("the dump holds %d `rest` rows; the bind needs exactly one" % len(rest))
    ix = _index(doc)
    names = {side: bone_names(doc, side, helper_pattern) for side in SIDES}
    poses = []
    for r in rows:
        label = r.get("sweep") if r.get("source") == "sweep" else (r.get("case") or r.get("source"))
        poses.append({"source": r.get("source"), "label": label,
                      "sides": {side: side_twists(rest[0], r, ix, names[side], side, left_handed=left_handed)
                                for side in SIDES}})
    return {"schema": SCHEMA, "probe_version": doc.get("probe_version"),
            "relative_to": "the dump's `rest` row (%s): bind = 0" % rest[0].get("case"),
            "handedness": "left" if left_handed else "right", "bones": names,
            "definitions": DEFINITIONS, "declared_constants": DECLARED_CONSTANTS, "poses": poses}


# --------------------------------------------------------------------------
# compact table
# --------------------------------------------------------------------------

TABLE_KEYS = (("LA|UA", "lowerarm_in_upperarm_twist"), ("H|LA", "hand_in_lowerarm_twist"),
              ("Hx|LA", "helper_rel_lowerarm_twist"), ("Hx|UA", "helper_rel_upperarm_twist"),
              ("LA|W", "lowerarm_own_axis_world_twist"), ("H|UA", "aggregate_hand_in_upperarm_twist"))


def _cell(q):
    if q["status"] == VALID:
        return "%.2f" % q["deg"]
    return "UNDEF" if q["status"] == UNDEFINED else "MISS"


def table_rows(result: dict, labels=None) -> list:
    out = []
    for p in result["poses"]:
        if labels is not None and p["label"] not in labels:
            continue
        for side in SIDES:
            sd = p["sides"][side]
            row = {"pose": p["label"], "side": side[0]}
            for short, key in TABLE_KEYS:
                row[short] = _cell(sd[key])
            row["sum"] = "-" if sd["component_sum_deg"] is None else "%.2f" % sd["component_sum_deg"]
            row["sum-agg"] = "-" if sd["sum_minus_aggregate_deg"] is None else "%.2f" % sd["sum_minus_aggregate_deg"]
            c = sd["cancellation"]["flag"]
            row["cancel"] = "?" if c is None else ("CANCEL" if c else "")
            out.append(row)
    if labels is not None:
        order = {l: i for i, l in enumerate(labels)}
        out.sort(key=lambda r: (order.get(r["pose"], 1e9), r["side"]))
    return out


def format_table(rows: list) -> str:
    cols = ["pose", "side"] + [k for k, _ in TABLE_KEYS] + ["sum", "sum-agg", "cancel"]
    w = {c: max([len(c)] + [len(str(r[c])) for r in rows]) for c in cols}
    lines = ["  ".join(c.ljust(w[c]) for c in cols)]
    for r in rows:
        lines.append("  ".join(str(r[c]).ljust(w[c]) for c in cols))
    return "\n".join(lines)
