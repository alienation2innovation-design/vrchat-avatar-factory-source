"""The helper gate's runtime records, from what the probe actually wrote.

`factory.limbs.helpergate.refusals` reads one record per helper:

    {"bone", "driver_moved_deg", "helper_moved_deg", "influence_mm", "reset_deg", "reset_mm"}

This builds them from the exact candidate's probe outputs:

  * `<report>-runtime-mesh.json` (af-unity-runtime-mesh/1): every pose's
    helper rows -- `driver_delta_deg` (an aim helper's parent against its
    up-object's carrier; a rotation helper's source) and
    `helper_local_delta_deg` (the helper against its own parent: the
    constraint's response) -- and the run's `helper_influence` summary
    (`max_influence_when_driven_mm`, against a helper-held-at-rest control);
  * the probe report's `reset_check` (the first `unity.rest` against the
    final `unity.rest.after`), per helper.

A value the dump does not carry stays None, which the gate reads as
UNMEASURED and refuses -- a probe older than twist-helpers-2 has no
`helper_local_delta_deg`, and "the helper's world rotation changed" is not
evidence that the constraint did anything: a helper that merely rides its
parent turns in the world too.
"""
from __future__ import annotations


def _find(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            x = _find(v, key)
            if x is not None:
                return x
    elif isinstance(obj, list):
        for v in obj:
            x = _find(v, key)
            if x is not None:
                return x
    return None


def _num(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def records(runtime_mesh: dict, probe_report: dict, helper_names) -> list:
    out = []
    poses = [p for p in (runtime_mesh or {}).get("poses") or [] if isinstance(p, dict)]
    summary = {r.get("helper"): r for r in (runtime_mesh or {}).get("helper_influence") or [] if isinstance(r, dict)}
    reset = _find(probe_report or {}, "reset_check") or {}
    reset_rows = {r.get("bone"): r for r in (reset.get("bones") or []) + (reset.get("helpers") or [])
                  if isinstance(r, dict)}
    for name in helper_names:
        drv, rsp = [], []
        for p in poses:
            for h in p.get("helpers") or []:
                if h.get("name") != name:
                    continue
                if _num(h.get("driver_delta_deg")) is not None:
                    drv.append(_num(h["driver_delta_deg"]))
                if _num(h.get("helper_local_delta_deg")) is not None:
                    rsp.append(_num(h["helper_local_delta_deg"]))
        s = summary.get(name) or {}
        rr = reset_rows.get(name) or {}
        out.append({"bone": name,
                    "driver_moved_deg": max(drv) if drv else None,
                    "helper_moved_deg": max(rsp) if rsp else None,
                    "influence_mm": _num(s.get("max_influence_when_driven_mm")),
                    "influence_status": s.get("status"),
                    "reset_deg": _num(rr.get("rotation_deg")) if reset.get("checked") else None,
                    "reset_mm": (_num(rr.get("max_vertex_mm")) if _num(rr.get("max_vertex_mm")) is not None
                                 else (0.0 if reset.get("checked") and _num(rr.get("rotation_deg")) == 0.0
                                       else None)),
                    "poses_read": len(drv)})
    return out


# --------------------------------------------------------------------------
# from a pose-transforms dump (the PLAY-MODE probe writes only this)
# --------------------------------------------------------------------------

def _q(row):
    x, y, z, w = row[3:7]
    return (w, x, y, z)


def _qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw)


def _qinv(a):
    w, x, y, z = a
    return (w, -x, -y, -z)


def _qangle(a, b):
    import math
    d = abs(sum(p * q for p, q in zip(a, b)))
    return math.degrees(2.0 * math.acos(min(1.0, d)))


def _rot(q, v):
    w, x, y, z = q
    p = _qmul(_qmul(q, (0.0, v[0], v[1], v[2])), (w, -x, -y, -z))
    return p[1:]


def _unit(v):
    n = sum(c * c for c in v) ** 0.5
    return tuple(c / n for c in v) if n > 1e-12 else (0.0, 0.0, 0.0)


def _twist(q, axis):
    """The twist of q about `axis` (unit, same frame), as a quaternion."""
    w, x, y, z = q
    d = x * axis[0] + y * axis[1] + z * axis[2]
    t = (w, axis[0] * d, axis[1] * d, axis[2] * d)
    n = sum(c * c for c in t) ** 0.5
    return tuple(c / n for c in t) if n > 1e-12 else (1.0, 0.0, 0.0, 0.0)


def _signed_twist(q, axis):
    """Signed twist angle (deg, -180..180] of q about a unit axis."""
    import math
    w, x, y, z = q
    d = x * axis[0] + y * axis[1] + z * axis[2]
    a = math.degrees(2.0 * math.atan2(d, w))
    return (a + 180.0) % 360.0 - 180.0


def _wrap(a):
    return abs((a + 180.0) % 360.0 - 180.0)


def roll_against_carrier(qc0, qh0, qc, qh, aim_world_rest):
    """The helper's ROLL relative to its carrier, degrees in (-180, 180].

    Every twist helper here is designed to KEEP ITS CARRIER'S ROLL: the
    forearm helper takes its roll from the upper arm (its up object rides the
    upper arm's elbow hinge), the swing-only upper-arm helper from the
    shoulder (its parent). So the design says: relative to the carrier the
    helper may swing (elbow flexion, arm elevation) but not roll about its
    aim. The roll is the twist, about the helper's rest aim axis in its own
    rest frame, of its motion relative to the carrier since rest -- computed
    from the bound frames, with no sign chosen to fit the observation.
    A helper that CANCELS its parent's roll reads 0; one that DOUBLES it
    reads twice that roll (Codex 2026-09-29: the previous min(|th-td|,
    |th+td|) read a doubled +90/+90 twist as 0).
    """
    r0 = _qmul(_qinv(qc0), qh0)
    r1 = _qmul(_qinv(qc), qh)
    dq = _qmul(_qinv(r0), r1)                         # helper motion vs carrier, helper rest frame
    axis = _unit(_rot(_qinv(qh0), aim_world_rest))    # aim axis, helper rest frame
    return _signed_twist(dq, axis)


def aim_error(qh0, qh, aim_world_rest, aim_world_now):
    """Degrees between where the helper's aim axis points now and where the
    segment it aims along actually points now."""
    import math
    axis_local = _unit(_rot(_qinv(qh0), aim_world_rest))
    now = _unit(_rot(qh, axis_local))
    d = max(-1.0, min(1.0, sum(a * b for a, b in zip(now, _unit(aim_world_now)))))
    return math.degrees(math.acos(d))


def _from_to(a, b):
    """The minimal rotation taking unit a onto unit b (quaternion w,x,y,z)."""
    import math
    c = sum(x * y for x, y in zip(a, b))
    if c < -0.999999:
        raise ValueError("antiparallel: no minimal rotation")
    ax = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    w = 1.0 + c
    n = math.sqrt(w * w + sum(x * x for x in ax))
    return (w / n, ax[0] / n, ax[1] / n, ax[2] / n)


def up_helper_error(qh, aim_local, up_local, source_pos, up_pos, helper_pos):
    """DESIGN CONFORMANCE of an aim+up-object helper, degrees: its aim axis
    must point at the source and its up axis at the up object (the part
    perpendicular to the aim). A doubled or extra roll turns the up axis away
    from the up object and reads as that roll -- no sign is chosen to fit."""
    import math
    aim_w = _unit(_rot(qh, aim_local))
    to_src = _unit([a - b for a, b in zip(source_pos, helper_pos)])
    to_up = [a - b for a, b in zip(up_pos, helper_pos)]
    d = sum(x * y for x, y in zip(to_up, to_src))
    want_up = _unit([u - to_src[i] * d for i, u in enumerate(to_up)])
    up_w = _unit(_rot(qh, up_local))
    ang = lambda a, b: math.degrees(math.acos(max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b))))))  # noqa: E731
    return max(ang(aim_w, to_src), ang(up_w, want_up))


def swing_helper_error(qp0, qh0, qp, qh, aim_local, source_pos_now, helper_pos_now):
    """DESIGN CONFORMANCE of a swing-only helper, degrees: relative to its
    parent it must equal the MINIMAL rotation from its rest aim to the
    current aim (both in the parent's frame) -- any roll on top is error."""
    rel0 = _qmul(_qinv(qp0), qh0)
    a0 = _unit(_rot(rel0, aim_local))                                            # rest aim, parent frame
    a1 = _unit(_rot(_qinv(qp), [a - b for a, b in zip(source_pos_now, helper_pos_now)]))  # now, parent frame
    expected = _qmul(_from_to(a0, a1), rel0)
    return _qangle(expected, _qmul(_qinv(qp), qh))


def _slerp(a, b, t):
    import math
    d = sum(p * q for p, q in zip(a, b))
    if d < 0.0:
        b, d = tuple(-c for c in b), -d
    if d > 0.9999999:
        q = tuple(p + t * (q - p) for p, q in zip(a, b))
    else:
        th = math.acos(d)
        s0, s1 = math.sin((1.0 - t) * th) / math.sin(th), math.sin(t * th) / math.sin(th)
        q = tuple(s0 * p + s1 * q for p, q in zip(a, b))
    n = sum(c * c for c in q) ** 0.5
    return tuple(c / n for c in q)


def rotation_helper_error(qp0, qs0, qh0, qp, qs, qh, weight):
    """Degrees between a kind-"rotation" node's actual WORLD rotation and the
    SLERP MODEL of its constraint: the node riding its parent (qp qp0^-1 qh0,
    the rest offset kept -- its UNCONSTRAINED rotation) blended toward the
    node carried by its source (qs qs0^-1 qh0, the offset baked at
    activation -- the FULLY CONSTRAINED rotation) by `weight`, which is the
    constraint's GLOBAL weight as the bridge reports it. Never the source
    weight: VRC constraints normalise source weights, so a single source's
    weight cannot fraction the rotation (twist.SINGLE_SOURCE_WEIGHT_FINDING:
    at verify-c493fe6c a node at Weight 0.5 / GlobalWeight 1 followed its
    LowerArm completely, 45.16 deg from this model at 0.5 -- the model was
    right about what 0.5 should do, the runtime was never asked for it).
    A forearm chain node (factory/limbs/twist.py) under the elbow helper with
    source LowerArm is swing + weight x twist exactly when the runtime blends
    this way; a runtime that blends otherwise (nlerp at weights other than
    1/2, per-channel Euler) shows up HERE as design error. It is the
    assumption the Unity Play-Mode run must confirm."""
    import math
    n = lambda q: tuple(c / sum(x * x for x in q) ** 0.5 for c in q)     # noqa: E731  (dump rows are rounded)
    qp0, qs0, qh0, qp, qs, qh = (n(q) for q in (qp0, qs0, qh0, qp, qs, qh))
    ride = _qmul(qp, _qmul(_qinv(qp0), qh0))
    full = _qmul(qs, _qmul(_qinv(qs0), qh0))
    d = _qmul(_qinv(_slerp(ride, full, float(weight))), qh)
    # atan2, not acos of a dot product: acos amplifies a 1e-6 rounding of the
    # dump into ~0.1 deg near zero
    return math.degrees(2.0 * math.atan2(sum(c * c for c in d[1:]) ** 0.5, abs(d[0])))


def declaration(row: dict) -> dict:
    """An assemble-report helper row -> what records_from_transforms reads
    (the local axes are the ones the bridge gave the constraint; a
    kind-"rotation" row carries its kind, source weight and REPORTED
    global_weight instead; the global weight is its fraction)."""
    v = lambda o: [float(o["x"]), float(o["y"]), float(o["z"])] if isinstance(o, dict) else None   # noqa: E731
    d = {"bone": row.get("bone"), "source": row.get("source"), "up_object": row.get("up_object") or None,
         "aim_axis_local": v(row.get("aim_axis_local")), "up_axis_local": v(row.get("up_axis_local"))}
    if row.get("kind") == "rotation":
        d.update({"kind": "rotation", "weight": _num(row.get("weight")),
                  "global_weight": _num(row.get("global_weight"))})
    return d


def rotation_fraction(d: dict, chain_node: bool):
    """(fraction, refusal) of a kind-"rotation" declaration: the fraction its
    constraint blends by is the GLOBAL weight the bridge reported, never the
    source weight. Refused (fraction None): no global_weight reported (a
    bridge that did not report it ran GlobalWeight 1, and whether that was
    the intent cannot be told), a global_weight outside (0, 1], and for a
    CHAIN NODE (one hanging from a declared aim helper) a global_weight of 1
    or a source weight other than 1 -- the fraction would be carried by a
    weight the runtime normalises away. Whether it is i/k is the helper
    gate's question: it knows k."""
    from factory.limbs import twist as TW
    w, g = d.get("weight"), d.get("global_weight")
    if chain_node and w is not None and abs(float(w) - 1.0) > 1e-6:
        return None, ("source weight %r carries the fraction -- %s" % (w, TW.SINGLE_SOURCE_WEIGHT_FINDING))
    if g is None:
        return None, ("no global_weight reported: the constraint ran at GlobalWeight 1, the fraction is unknown "
                      "(the verify-c493fe6c failure)")
    if not 0.0 < float(g) <= 1.0:
        return None, "global_weight %r is not in (0, 1]" % g
    if chain_node and float(g) >= 1.0:
        return None, "a chain node at global_weight 1 follows its source fully: no fraction"
    return float(g), None


def records_from_transforms(doc: dict, declarations: list) -> list:
    """Driver, response and reset per aim helper from the dump's own rows.
    `declarations` are the manifest's helper_constraints (bone, up_object).
    Influence is NOT in this dump (no vertices): it stays None here and is
    supplied by the replay (`unity_pose_replay --helper-influence 1`)."""
    names = [b["name"] for b in doc["bones"]]
    paths = {b["name"]: b.get("path", "") for b in doc["bones"]}
    ix = {n: i for i, n in enumerate(names)}

    def parent(n):
        p = paths.get(n, "").split("/")
        return p[-2] if len(p) >= 2 else None

    rows = [p for p in doc["poses"] if isinstance(p, dict)]
    aim_helpers = {x.get("bone") for x in declarations if x.get("kind") != "rotation"}
    rest = [p for p in rows if p.get("source") == "rest"]
    after = [p for p in rows if p.get("sweep") == "unity.rest.after"]
    first = [p for p in rows if p.get("sweep") == "unity.rest"]
    out = []
    for d in declarations:
        h, up = d.get("bone"), d.get("up_object")
        hp = parent(h)
        # an up-object helper absorbs its PARENT's rotation against the up
        # object's carrier; a swing-only helper (no up object) follows the
        # limb its source hangs from (the source's parent) against its own
        # parent -- the humerus against the shoulder
        # a kind-"rotation" node follows its SOURCE against its own parent:
        # the driver is the source's motion relative to the node's parent
        # (a forearm chain node: the LowerArm against the elbow helper -- the
        # twist the helper cancelled), the response the node's own
        rotation = d.get("kind") == "rotation"
        if rotation:
            carrier, driven = hp, d.get("source")
        elif up:
            carrier, driven = parent(up), hp
        else:
            carrier, driven = hp, parent(d.get("source")) if d.get("source") else None
        rec = {"bone": h, "driver_moved_deg": None, "helper_moved_deg": None, "influence_mm": None,
               "reset_deg": None, "reset_mm": None, "poses_read": 0, "design_error_deg": None, "design_error_at": None}
        frac = None
        if rotation:
            frac, why = rotation_fraction(d, chain_node=hp in aim_helpers)
            rec.update({"global_weight": d.get("global_weight"), "design_fraction": frac})
            if why:
                rec["design_error_refused"] = why
        if not rest or h not in ix or hp not in ix or carrier not in ix or driven not in ix:
            out.append(rec)
            continue
        T0 = rest[0]["transforms"]
        rel = lambda T, a, b: _qmul(_qinv(_q(T[ix[a]])), _q(T[ix[b]]))     # noqa: E731
        drv0, rsp0 = rel(T0, carrier, driven), rel(T0, hp, h)
        src = d.get("source")
        pos = lambda T, n: T[ix[n]][:3]                                        # noqa: E731
        # the segment axis at rest, in world, then in the frames that twist about it
        seg = _unit([a - b for a, b in zip(pos(T0, src), pos(T0, h))]) if src in ix else (0.0, 0.0, 0.0)
        a_drv = _rot(_qinv(_q(T0[ix[driven]])), seg)          # the driven bone's own axis
        a_hlp = _rot(_qinv(_q(T0[ix[h]])), seg)               # the helper's aim axis
        drv, rsp, excess = [], [], (None, None)
        for p in rows:
            if p.get("source") != "sweep":
                continue
            T = p["transforms"]
            dq = _qmul(_qinv(drv0), rel(T, carrier, driven))    # the driven bone's motion, its own frame
            hq = _qmul(_qinv(rsp0), rel(T, hp, h))              # the helper's motion, its own frame
            dv, rv = _qangle((1.0, 0.0, 0.0, 0.0), dq), _qangle((1.0, 0.0, 0.0, 0.0), hq)
            drv.append(dv)
            rsp.append(rv)
            # DEPARTURE FROM THE DESIGN, which is what a flip is (7988c601's
            # medial-up upper arm at arm.overhead turned 174.9 deg, nothing
            # drove it past 88.5):
            #  * up-object helper: it removes its parent's ROLL, so its own
            #    roll about the aim equals the parent's axial twist in size;
            #  * swing-only helper: it IS the humerus's swing, so its motion
            #    equals the swing part of the humerus's motion.
            # DESIGN CONFORMANCE from the helper's own recorded local axes
            # (assemble-report helper rows), never a decomposition guess
            al, ul = d.get("aim_axis_local"), d.get("up_axis_local")
            if rotation:
                dep = (None if frac is None else
                       rotation_helper_error(_q(T0[ix[hp]]), _q(T0[ix[src]]), _q(T0[ix[h]]), _q(T[ix[hp]]),
                                             _q(T[ix[src]]), _q(T[ix[h]]), frac))
            elif al is None or (up and ul is None):
                dep = None
            elif up:
                dep = up_helper_error(_q(T[ix[h]]), al, ul, pos(T, src), pos(T, up), pos(T, h))
            else:
                dep = swing_helper_error(_q(T0[ix[hp]]), _q(T0[ix[h]]), _q(T[ix[hp]]), _q(T[ix[h]]), al,
                                         pos(T, src), pos(T, h))
            if dep is not None and (excess[0] is None or dep > excess[0]):
                excess = (dep, p.get("sweep"))
        rec.update({"driver_moved_deg": round(max(drv), 4) if drv else None,
                    "helper_moved_deg": round(max(rsp), 4) if rsp else None, "poses_read": len(drv),
                    "design_error_deg": round(excess[0], 4) if excess[0] is not None else None,
                    "design_error_at": excess[1]})
        if first and after:
            a, b = first[0]["transforms"], after[-1]["transforms"]
            rec["reset_deg"] = round(_qangle(rel(a, hp, h), rel(b, hp, h)), 4)
            pa, pb = a[ix[h]][:3], b[ix[h]][:3]
            rec["reset_mm"] = round(sum((x - y) ** 2 for x, y in zip(pa, pb)) ** 0.5 * 1000.0, 4)
        out.append(rec)
    return out
