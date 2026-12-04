"""The mechanics oracle (factory/limbs/mechoracle.py) on REAL Unity Play-Mode
evidence: declarations derived from the helper constraints Unity actually
built, a RUNTIME tolerance profile derived from measured noise controls and
bound before the run, and the evidence bound to the certified candidate.

THREE QUESTIONS, KEPT APART. This module answers ONE of them:

  * design conformance  -- factory.limbs.helperevidence / helpergate: does
    the runtime execute the declared aim constraint (aim at the source, up
    toward the up object)? `verify.json#/runtime_helpers`.
  * MECHANICS (here)    -- given the bones' actual transforms, does each
    helper show the SIGNED TWIST RESPONSE the design implies, relative to the
    right carrier, pose by pose? `verify.json#/mechanics_oracle`.
  * motion              -- does the arm move and deform well? The
    deformation instruments, the motion certificate and Gary's review. This
    module never says so: every result is labelled not_a_motion_verdict.

THE DECLARATION, DERIVED (`declarations_from_constraints`). A forearm helper
H is built by factory.limbs.twist.plan and added by the bridge as an AIM
constraint: parented to the LowerArm L (the "driven" bone) with its head at
the elbow, aimed at the Hand, its up axis toward an up object U parented to
the UpperArm C (the "carrier") and lying on the bind elbow hinge
h = unit(u x f), perpendicular to the forearm axis f = unit(Hand - L).

Write L's motion against C, bind removed, in L's bind frame, as the oracle
does: D = S * T, T a twist by tau about the forearm axis a and S a swing
about an axis perpendicular to a. Expressed in C's frame (where the elbow,
the Hand's rest offset along a, and U are all fixed or moved by S only):

  * T does not move the Hand head (it lies on the axis) nor the elbow nor U,
    so T changes neither the aim nor the up vector: H's WORLD rotation is
    independent of tau. H hangs from L, which turned by tau, so H's rotation
    relative to its parent turns by -tau about the same axis.
  * When S's axis is h -- the up direction -- S maps the bind aim onto the
    new aim and leaves the up vector fixed; when S's axis is n = f x h
    (perpendicular to both), the aim swings inside the aim/up plane and the
    up vector's projection off the new aim is exactly S h. Either way the
    look-at frame is S applied to H's bind frame, cancels L's swing, and H
    relative to L is T^-1 alone.

So the mechanical expectation is: the helper's twist RELATIVE TO ITS PARENT
L, about the forearm axis, equals  signed_gain x  (L's twist relative to the
CARRIER C), with signed_gain = -constraint_strength (-1 at weight 1): the
helper keeps the upper arm's roll and cancels the forearm's. That is the
oracle's `strength_relation: aim_cancel`. It is EXACT for pure twist and for a
swing about the up-object direction (the hinge) or about n; a swing about an
OBLIQUE axis (between h and n) gives the look-at frame a roll -- the fixed
up vector's projection is not the swing-transported one -- that is a
property of the DESIGN, not noise (fixture: 1.78 / 7.55 / 35.15 deg at a
20 / 40 / 80 deg swing about the h-n diagonal). `design_geometry_residual_deg` reports that part per pose
(what exact execution of the declared aim/up would give), so a FAIL can be
split into design geometry and runtime execution. It is a diagnostic, never
gated and never design conformance.

Weight w < 1 blends the constraint toward rest; for pure twist that is a
gain of -w, the same relation the C1 fixtures prove (`strength`).

FOREARM TWIST CHAIN NODES (kind "rotation", recipe
`runtime_requirements.helpers.chain`, factory/limbs/twist.py). Node N_i hangs
from the elbow helper H, is constrained to the LowerArm L (one source, source
weight 1) at GLOBAL weight w = i/k, world space -- the global weight, because
VRC constraints normalise source weights and a single source's weight cannot
fraction the rotation (twist.SINGLE_SOURCE_WEIGHT_FINDING: at verify-c493fe6c
a node at Weight 0.5 / GlobalWeight 1 followed L completely). Its declaration
is derived here too, with the SAME driver as the helper (L's twist tau
relative to the carrier C = UpperArm, about the forearm axis) and the node's
twist measured relative to ITS parent H:

  * H relative to L is -tau (aim_cancel), so L relative to H is +tau: the
    rotation from "N riding H" to "N carried by L" is a pure twist tau about
    the forearm axis;
  * the constraint's global weight blends those two by w, so -- IF the
    runtime's blend is a slerp (angle-linear) -- N relative to H twists by
    w tau.

So `signed_gain = +w`, `strength_relation: chain_fraction`, expected
response = w x (L's twist relative to C). EXACTLY: that is w x (L's twist
relative to H) when H cancels exactly (pure twist, hinge swing, swing about
f x h); under an oblique swing H carries its design-geometry roll rho
(reported on H's own rows, `design_geometry_residual_deg`), L relative to H
is tau - rho, and N's residual against this expectation is -w rho -- it
inherits a scaled share of H's geometry, never an independent one. The
oracle judges each node on its own rows, independently of the design
conformance check (helperevidence.rotation_helper_error, the slerp model),
and the slerp assumption itself is verified only by the Unity Play-Mode run.
A node whose parent is not the helper, whose helper does not hang from L, a
source weight other than 1, a reported global_weight absent (the bridge ran
GlobalWeight 1), outside (0, 1) or not i/k for the declared count, a gap in
the node indices, a local-space solve or a source other than L REFUSES by
name. Whether EVERY required node exists is
the helper gate's question (it knows k from the stage report); this builder
checks only what is declared.

Anything the derivation needs and the report or the dump does not carry --
a helper not declared or not added, another constraint kind, a world-up mode
other than object_up, a local-space solve, a rotation offset, a helper that
does not hang from the Hand's parent, an up object that does not hang from
the forearm's parent, a helper head off the forearm axis -- REFUSES with a
named reason. Nothing is guessed.

Blender-free, Unity-free: numpy only.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

import numpy as np

from factory.limbs import helpergate
from factory.limbs import mechoracle as O
from factory.limbs import twist as TW

SCHEMA = "af-mech-runtime/1"
PROFILE_ID = "arm-twist-helper-mechanics-runtime"
PROFILE_VERSION = "0.1.0"
#: float32 unit round-off (2^-23): Unity stores quaternions and positions as float32
FLOAT32_EPS = 2.0 ** -23
#: the decomposition's declared validity limit: a SINGULARITY GUARD, not a
#: noise tolerance -- the same convention the C1 fixture spec declares. Noise
#: approaching it is carried per pose by `twist_quantum_rad` / n instead.
MAX_VALID_SWING_DEG = 170.0
#: a STRUCTURAL switch, not a noise figure: below this driver span the fit
#: reports SLOPE_UNMEASURED instead of a slope. It selects diagnosis wording
#: only; it never changes a verdict.
FIT_MIN_DRIVER_SPAN_DEG = 10.0
LABELS = {"not_a_motion_verdict": True, "not_design_conformance": True,
          "question": "does each helper show the signed twist response its aim/up design implies, pose by pose "
                      "(factory/limbs/mechruntime.py); not whether the helper executes its constraint "
                      "(runtime_helpers) and not whether the arm moves or looks right"}


def _r(code, detail):
    return {"code": code, "detail": detail}


def _vec(o):
    if isinstance(o, dict) and all(isinstance(o.get(k), (int, float)) for k in "xyz"):
        return [float(o["x"]), float(o["y"]), float(o["z"])]
    return None


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def position_quantum(dump) -> float | None:
    """The quantum the dump says it rounded to ('... quantised to 1e-6')."""
    m = re.search(r"quantised to ([0-9.]+(?:e-?[0-9]+)?)", str((dump or {}).get("space") or ""))
    return float(m.group(1)) if m else None


def _paths(dump):
    return {b["name"]: b.get("path", "") for b in dump.get("bones") or []}


def _parent(paths, n):
    p = paths.get(n, "").split("/")
    return p[-2] if len(p) >= 2 else None


def _bind_row(dump):
    rest = [p for p in dump.get("poses") or [] if isinstance(p, dict) and p.get("source") == "rest"]
    return rest[0] if len(rest) == 1 else None


# --------------------------------------------------------------------------
# 1. declarations
# --------------------------------------------------------------------------

def declarations_from_constraints(helper_block, requirement, dump, *, subject_sha256, spec_sha256):
    """(declarations, refusals, design_facts) for the oracle, from the assemble
    report's `helper_constraints` block and the recipe's
    `runtime_requirements.helpers`. See the module docstring for the
    derivation. Refusals are named; a refused helper is left out."""
    refusals, helpers, facts = [], [], []
    req = requirement or {}
    if not req.get("required"):
        return ({"subject_sha256": subject_sha256, "spec_sha256": spec_sha256, "helpers": []},
                [_r("NOT_REQUIRED", "the recipe requires no runtime helpers")], facts)
    if req.get("kind") != "aim":
        return ({"subject_sha256": subject_sha256, "spec_sha256": spec_sha256, "helpers": []},
                [_r("UNSUPPORTED_KIND", "the derivation covers aim helpers; the recipe requires %r" % req.get("kind"))],
                facts)
    block = helper_block if isinstance(helper_block, dict) else {}
    rows = {r.get("bone"): r for r in block.get("helpers") or [] if isinstance(r, dict)}
    paths = _paths(dump or {})
    names = list(paths)
    ix = {n: i for i, n in enumerate(names)}
    R0 = _bind_row(dump or {})
    slots = (dump or {}).get("humanoid_slots") or {}
    slot_of = {v: k for k, v in slots.items()} if isinstance(slots, dict) else {}
    pq = position_quantum(dump)
    if R0 is None:
        refusals.append(_r("REST_ROWS", "the dump needs exactly one bind (source=rest) row"))
    if pq is None:
        refusals.append(_r("QUANTUM_UNDECLARED", "the dump does not say what it rounded positions to"))
    for side in req.get("sides", helpergate.SIDES):
        for seg in req["segments"]:
            name = req["name_pattern"].format(side=side, bone=seg)
            r = rows.get(name)
            why = []
            if r is None:
                refusals.append(_r("HELPER_NOT_DECLARED", "%s: required by the recipe, absent from helper_constraints"
                                   % name))
                continue
            if r.get("ok") is not True or r.get("is_active") is not True or r.get("locked") is not True:
                why.append(_r("HELPER_NOT_ADDED", "%s: ok=%r is_active=%r locked=%r" % (
                    name, r.get("ok"), r.get("is_active"), r.get("locked"))))
            if r.get("kind") != "aim":
                why.append(_r("HELPER_KIND", "%s: kind %r; the derivation is for an aim constraint" % (name, r.get("kind"))))
            if r.get("world_up") != "object_up" or not r.get("up_object"):
                why.append(_r("HELPER_UP_MODE", "%s: world_up %r / up_object %r; the derivation needs an up object"
                              % (name, r.get("world_up"), r.get("up_object"))))
            if r.get("solve_in_local_space") is not False:
                why.append(_r("HELPER_LOCAL_SPACE", "%s: solve_in_local_space=%r; the derivation is for a world-space "
                              "look-at" % (name, r.get("solve_in_local_space"))))
            for k in ("rotation_offset", "rotation_at_rest"):
                v = _vec(r.get(k))
                if v is None or any(abs(c) > 0.0 for c in v):
                    why.append(_r("HELPER_OFFSET", "%s: %s=%r; the derivation assumes none" % (name, k, r.get(k))))
            w = r.get("weight")
            if not isinstance(w, (int, float)) or isinstance(w, bool) or not 0.0 < float(w) <= 1.0:
                why.append(_r("HELPER_WEIGHT", "%s: weight %r is not in (0, 1]" % (name, w)))
            aim_l = _vec(r.get("aim_axis_local"))
            if aim_l is None or np.linalg.norm(aim_l) < 1e-9:
                why.append(_r("HELPER_AXES", "%s: no aim_axis_local recorded" % name))
            src, up = r.get("source"), r.get("up_object")
            absent = [n for n in (name, src, up) if n not in ix]
            if absent:
                why.append(_r("MISSING_TRANSFORM", "%s: not in the dump: %s" % (name, absent)))
            if why:
                refusals.extend(why)
                continue
            for key, nm in (("target_path", name), ("source_path", src), ("up_object_path", up)):
                if r.get(key) and r[key] != paths[nm]:
                    why.append(_r("PATH_MISMATCH", "%s: the report's %s %r is not the dump's %r"
                                  % (name, key, r[key], paths[nm])))
            driven, carrier = _parent(paths, name), _parent(paths, up)
            if _parent(paths, src) != driven or driven not in ix:
                why.append(_r("HELPER_TOPOLOGY", "%s: parent %r, its source %s hangs from %r; the derivation needs the "
                              "helper on the Hand's own parent" % (name, driven, src, _parent(paths, src))))
            elif _parent(paths, driven) != carrier or carrier not in ix:
                why.append(_r("HELPER_TOPOLOGY", "%s: up object %s hangs from %r, the driven %s from %r; the up object "
                              "must ride the forearm's parent" % (name, up, carrier, driven, _parent(paths, driven))))
            else:
                wrong = [n for n in (driven, carrier, src) if not slot_of.get(n, n).startswith(side)]
                if wrong:
                    why.append(_r("SIDE_MISMATCH", "%s: %s are not %s bones" % (name, wrong, side)))
            if why:
                refusals.extend(why)
                continue
            fact = {"bone": name}
            if R0 is not None and pq is not None:
                T = R0["transforms"]
                P = lambda n: np.asarray(T[ix[n]][:3], float)                       # noqa: E731
                Lp, Hp, Sp, Up = P(driven), P(name), P(src), P(up)
                Cp = P(carrier)
                f = Sp - Lp
                if np.linalg.norm(f) < 1e-9:
                    refusals.append(_r("ZERO_SEGMENT", "%s: the forearm axis has zero length on the bind" % name))
                    continue
                fu = _unit(f)
                off = Hp - Lp
                off_axis = float(np.linalg.norm(off - fu * float(off @ fu)))
                lim = math.sqrt(3.0) * pq
                fact.update({"helper_head_off_forearm_axis_m": off_axis, "off_axis_limit_m": lim})
                if off_axis > lim:
                    refusals.append(_r("HELPER_HEAD_OFF_AXIS", "%s: head %.3g m off the forearm axis (limit sqrt(3) x "
                                       "quantum = %.3g m): forearm twist would move the aim origin, and the "
                                       "derivation does not hold" % (name, off_axis, lim)))
                    continue
                hng = np.cross(Lp - Cp, f)
                upv = Up - Hp
                upp = upv - fu * float(upv @ fu)
                if np.linalg.norm(hng) > 1e-12 and np.linalg.norm(upp) > 1e-12:
                    fact["up_direction_from_bind_hinge_deg"] = math.degrees(math.acos(min(1.0, abs(float(
                        _unit(hng) @ _unit(upp))))))
                fact["up_object_along_forearm_deg"] = math.degrees(math.acos(max(-1.0, min(1.0, float(
                    _unit(upv) @ fu)))))
            w = float(r["weight"])
            helpers.append({"bone": name, "side": side, "carrier": carrier, "driven": driven,
                            "axis_from": driven, "axis_to": src, "signed_gain": -w, "constraint_strength": w,
                            "strength_relation": "aim_cancel", "aim_axis_local": aim_l,
                            "up_object": up, "up_axis_local": _vec(r.get("up_axis_local"))})
            facts.append(fact)
    chain = req.get("chain") or {}
    if chain.get("required"):
        for side in req.get("sides", helpergate.SIDES):
            nodes, bad = chain_declarations(chain, block, paths, side)
            helpers.extend(nodes)
            refusals.extend(bad)
    return {"subject_sha256": subject_sha256, "spec_sha256": spec_sha256, "helpers": helpers}, refusals, facts


def chain_declarations(chain, block, paths, side):
    """(declarations, refusals) for one side's declared forearm chain nodes;
    see the module docstring (FOREARM TWIST CHAIN NODES)."""
    decl, bad = [], []
    nodes = helpergate.declared_chain_nodes(chain, block, side)
    if not nodes:
        return decl, bad
    k = max(nodes) + 1
    gaps = [i for i in range(1, k) if i not in nodes]
    if gaps:
        bad.append(_r("CHAIN_INCOMPLETE", "%s forearm chain: nodes %s declared, %s missing -- a gap is a node "
                      "that would carry the wrong fraction" % (side, sorted(nodes),
                                                             [helpergate.chain_node_name(chain, side, i) for i in gaps])))
    helper = chain["parent_pattern"].format(side=side, bone=chain["segment"])
    driven = chain["source_pattern"].format(side=side, bone=chain["segment"])
    for i in sorted(nodes):
        r = nodes[i]
        name = helpergate.chain_node_name(chain, side, i)
        why = []
        if r.get("ok") is not True or r.get("is_active") is not True or r.get("locked") is not True:
            why.append(_r("HELPER_NOT_ADDED", "%s: ok=%r is_active=%r locked=%r" % (
                name, r.get("ok"), r.get("is_active"), r.get("locked"))))
        if r.get("kind") != "rotation":
            why.append(_r("HELPER_KIND", "%s: kind %r; a chain node is a rotation constraint" % (name, r.get("kind"))))
        if r.get("source") != driven:
            why.append(_r("CHAIN_SOURCE", "%s: source %r; the chain node follows %s" % (name, r.get("source"), driven)))
        if r.get("solve_in_local_space") is not False:
            why.append(_r("HELPER_LOCAL_SPACE", "%s: solve_in_local_space=%r; the derivation is for a world-space "
                          "blend" % (name, r.get("solve_in_local_space"))))
        # the fraction is the constraint's GLOBAL weight, as the bridge
        # REPORTS it; a fraction on the single source's weight does nothing
        # (TW.SINGLE_SOURCE_WEIGHT_FINDING, measured at verify-c493fe6c)
        w, gw = r.get("weight"), r.get("global_weight")
        if not TW.is_number(w) or abs(float(w) - 1.0) > 1e-6:
            why.append(_r("HELPER_WEIGHT", "%s: source weight %r; a chain node's single source is weight 1 and its "
                          "fraction the GLOBAL weight -- %s" % (name, w, TW.SINGLE_SOURCE_WEIGHT_FINDING)))
        if gw is None:
            why.append(_r("CHAIN_GLOBAL_WEIGHT", "%s: no global_weight reported: the constraint ran at GlobalWeight 1 "
                          "and follows %s fully (the verify-c493fe6c failure)" % (name, driven)))
        elif not TW.is_number(gw) or not 0.0 < float(gw) < 1.0:
            why.append(_r("CHAIN_GLOBAL_WEIGHT", "%s: global_weight %r is not in (0, 1) (1 follows %s fully)"
                          % (name, gw, driven)))
        elif abs(float(gw) - i / k) > 1e-6:
            why.append(_r("CHAIN_WEIGHT", "%s: global_weight %r, node %d of a %d-segment chain carries %d/%d"
                          % (name, gw, i, k, i, k)))
        absent = [n for n in (name, helper, driven) if n not in paths]
        if absent:
            why.append(_r("MISSING_TRANSFORM", "%s: not in the dump: %s" % (name, absent)))
        else:
            if _parent(paths, name) != helper:
                why.append(_r("CHAIN_TOPOLOGY", "%s: parent %r; a chain node hangs from the elbow helper %s (on %s it "
                              "would carry the full twist plus its fraction)" % (name, _parent(paths, name), helper,
                                                                                _parent(paths, name))))
            if _parent(paths, helper) != driven:
                why.append(_r("CHAIN_TOPOLOGY", "%s: the elbow helper %s hangs from %r, not %s"
                              % (name, helper, _parent(paths, helper), driven)))
        carrier = _parent(paths, driven) if driven in paths else None
        hand = side + "Hand"
        if carrier is None or carrier not in paths or hand not in paths:
            why.append(_r("MISSING_TRANSFORM", "%s: the carrier (%r) or %s is not in the dump" % (name, carrier, hand)))
        if why:
            bad.extend(why)
            continue
        w = float(gw)
        decl.append({"bone": name, "side": side, "carrier": carrier, "driven": driven, "axis_from": driven,
                     "axis_to": hand, "signed_gain": w, "constraint_strength": w,
                     "strength_relation": "chain_fraction", "parent_helper": helper, "chain_index": i,
                     "chain_segments": k})
    return decl, bad


# --------------------------------------------------------------------------
# 2. the runtime tolerance profile
# --------------------------------------------------------------------------

def runtime_profile(dump, runtime_helpers, requirement) -> tuple:
    """(spec, refusals). Every tolerance from a measured noise control that
    does not depend on the twist response being judged:

      * q  -- the dump's own declared quantum (`space`: 'quantised to 1e-6'),
              per quaternion component and per position coordinate (metres);
      * c  -- the runtime's constraint-EXECUTION noise: the largest
              `design_error_deg` over the required helpers in THIS run's
              `runtime_helpers` (helperevidence: the helper's recorded axes
              against the positions of the same frame). It measures how
              exactly Unity executes the look-at, not the twist relation;
      * L  -- the shortest forearm (LowerArm -> Hand) on the dump's bind row.

    A rounding of each of the 4 components by <= q/2 perturbs a quaternion
    by <= q, i.e. its rotation by <= 2q rad; one relative motion composes 4
    quaternions (<= 8q rad) and a twist read from projection norm n moves by
    <= 8q/n rad. Derivations:

      quaternion_norm       = q + 4 x 2^-23          rounding bound + 4 float32 ulps
      twist_quantum_rad     = 8 q                    per relative, divided by n per pose
      residual_deg          = c                      + twist_quantum/n_driver + /n_response per pose
      aim_residual_deg      = c + deg(sqrt(3) q / L + 2 q)   two rounded points over L, one quaternion
      axis_declaration_deg  = deg(sqrt(3) q / L + 2 q + sqrt(3) q/2)  + the report's own 1e-6 rounding
      offset_deg            = residual_deg           an offset below the per-pose gate is noise
      slope                 = 2 residual_deg / FIT_MIN_DRIVER_SPAN_DEG  (diagnosis only)
      ratio_defined_min_deg = 10 residual_deg        ratio relative error <= 10 % (diagnostic)
      influence_zero_mm     = 1000 q                 the smallest displacement the dump resolves
      max_valid_swing_deg   = MAX_VALID_SWING_DEG    singularity guard, not noise
      fit_min_driver_span_deg = FIT_MIN_DRIVER_SPAN_DEG  structural switch, not noise

    NOT folded in, and why: the helpers' `reset_deg` (first vs last rest)
    measures whether the humanoid lands on the same pose twice -- an INPUT
    difference the relation must follow, not noise in it; it is recorded."""
    refusals = []
    q = position_quantum(dump)
    if q is None:
        refusals.append(_r("QUANTUM_UNDECLARED", "the dump does not declare its quantisation"))
    names = helpergate.required_helpers(requirement) if (requirement or {}).get("required") else []
    recs = {r.get("bone"): r for r in ((runtime_helpers or {}).get("records") or []) if isinstance(r, dict)}
    errs = {}
    for n in names:
        e = (recs.get(n) or {}).get("design_error_deg")
        if not isinstance(e, (int, float)) or isinstance(e, bool):
            refusals.append(_r("NOISE_UNMEASURED", "%s: no design_error_deg in runtime_helpers; the constraint "
                               "execution noise is unmeasured and no tolerance is invented" % n))
        else:
            errs[n] = float(e)
    R0 = _bind_row(dump or {})
    paths = _paths(dump or {})
    ix = {n: i for i, n in enumerate(paths)}
    lengths = {}
    if R0 is None:
        refusals.append(_r("REST_ROWS", "the dump needs exactly one bind row"))
    else:
        for side in (requirement or {}).get("sides", helpergate.SIDES):
            a, b = side + "LowerArm", side + "Hand"
            if a in ix and b in ix:
                lengths[side] = float(np.linalg.norm(np.subtract(R0["transforms"][ix[b]][:3],
                                                                 R0["transforms"][ix[a]][:3])))
        if not lengths or min(lengths.values()) <= 0.0:
            refusals.append(_r("NOISE_UNMEASURED", "no forearm length on the bind row"))
    if refusals:
        return None, refusals
    c = max(errs.values())
    L = min(lengths.values())
    pos_aim = math.sqrt(3.0) * q / L + 2.0 * q
    tol = {
        "quaternion_norm": q + 4.0 * FLOAT32_EPS,
        "twist_quantum_rad": 8.0 * q,
        "residual_deg": c,
        "aim_residual_deg": c + math.degrees(pos_aim),
        "axis_declaration_deg": math.degrees(pos_aim + math.sqrt(3.0) * 1e-6 / 2.0),
        "max_valid_swing_deg": MAX_VALID_SWING_DEG,
        "fit_min_driver_span_deg": FIT_MIN_DRIVER_SPAN_DEG,
        "influence_zero_mm": 1000.0 * q,
    }
    tol["offset_deg"] = tol["residual_deg"]
    tol["slope"] = 2.0 * tol["residual_deg"] / FIT_MIN_DRIVER_SPAN_DEG
    tol["ratio_defined_min_deg"] = 10.0 * tol["residual_deg"]
    spec = {
        "schema": "af-mech-runtime-spec/1", "id": PROFILE_ID, "version": PROFILE_VERSION,
        "tolerance_profile": "runtime: derived from measured noise controls independent of the twist response, "
                             "bound by sha256 into the declarations before the oracle runs",
        "conventions": "factory/limbs/mechoracle.py CONVENTIONS; the dump's own frame (Unity world, left-handed "
                       "coordinates -- the algebra is coordinate-exact, twist signs are algebraic)",
        "inputs": {"quantum": q, "quantum_source": "dump.space: %r" % (dump or {}).get("space"),
                   "constraint_execution_deg": c, "constraint_execution_source": {
                       n: {"design_error_deg": errs[n], "at": (recs.get(n) or {}).get("design_error_at")}
                       for n in errs},
                   "constraint_execution_from": "runtime_helpers.records[].design_error_deg (factory/limbs/"
                                                "helperevidence.py) of THIS run",
                   "forearm_length_m": lengths, "float32_eps": FLOAT32_EPS,
                   "recorded_not_used": {n: {"reset_deg": (recs.get(n) or {}).get("reset_deg")} for n in names}},
        "derivation": {
            "quaternion_norm": "q + 4 float32 ulps",
            "twist_quantum_rad": "8 q (4 quaternions per relative motion, 2q rad each); per pose / n",
            "residual_deg": "c (constraint execution) + deg(twist_quantum_rad) (1/n_driver + 1/n_response) per pose",
            "aim_residual_deg": "c + deg(sqrt(3) q / L_min + 2 q)",
            "axis_declaration_deg": "deg(sqrt(3) q / L_min + 2 q + sqrt(3) 1e-6 / 2): bind positions, the helper's "
                                    "bind quaternion, and the report's 6-decimal axis",
            "offset_deg": "= residual_deg", "slope": "2 residual_deg / fit_min_driver_span_deg (diagnosis only)",
            "ratio_defined_min_deg": "10 residual_deg (diagnostic)",
            "influence_zero_mm": "1000 q (inert without a mesh)",
            "max_valid_swing_deg": "singularity guard (C1 convention), not noise",
            "fit_min_driver_span_deg": "structural switch for the diagnosis wording, not noise"},
        "tolerances": tol,
        "poses": [],
        "lbs": {"stations": [], "note": "no mesh in a pose-transforms dump; LBS is not evaluated here"},
    }
    return spec, []


# --------------------------------------------------------------------------
# 3. candidate binding
# --------------------------------------------------------------------------

def bind_run(dump, play_report, *, certified_sha256, fbx_sha256, lineage, assemble_sha256=None,
             assemble_sha256_recorded=None, verify_dir_name=None, runtime_helpers=None) -> dict:
    """Does this pose dump belong to the run that certified `certified_sha256`?

    The run records no sha256 of the dump itself, so membership is a JOIN:
    the play-probe report of the run names the imported FBX (== the export
    bound to the candidate), the avatar, the probe version and instance the
    dump carries, and the exact sweep sequence and count. Any broken link ->
    unbound, and the oracle then refuses UNBOUND_SUBJECT."""
    checks = []

    def chk(name, ok, detail):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    hexsha = isinstance(certified_sha256, str) and re.fullmatch(r"[0-9a-f]{64}", certified_sha256) is not None
    chk("certified_candidate_sha256", hexsha, certified_sha256)
    if verify_dir_name is not None:
        # the verify tool writes verify-<sha8>, and verify-<sha8>-<UTC stamp> for a rerun
        chk("verify_dir_names_candidate", hexsha and re.fullmatch(
            r"verify-%s(-\d{8}T\d{6}Z)?" % certified_sha256[:8], verify_dir_name) is not None,
            verify_dir_name)
    if assemble_sha256_recorded is not None:
        chk("assemble_report_sha256", assemble_sha256 == assemble_sha256_recorded,
            {"file": assemble_sha256, "recorded": assemble_sha256_recorded})
    pr = play_report if isinstance(play_report, dict) else {}
    chk("play_report_present", pr.get("schema") == "af-unity-play-probe/1", pr.get("schema"))
    chk("play_report_avatar", pr.get("avatar") == lineage, {"report": pr.get("avatar"), "lineage": lineage})
    fbx = [a.get("sha256") for a in ((pr.get("binding") or {}).get("model_assets") or []) if isinstance(a, dict)]
    chk("play_report_imported_fbx", bool(fbx_sha256) and fbx_sha256 in fbx, {"report": fbx, "export": fbx_sha256})
    d = dump if isinstance(dump, dict) else {}
    chk("probe_version", bool(d.get("probe_version")) and d.get("probe_version") == pr.get("probe_version"),
        {"dump": d.get("probe_version"), "report": pr.get("probe_version")})
    chk("instance", (d.get("avatar_root") or {}).get("name") == pr.get("instance"),
        {"dump": (d.get("avatar_root") or {}).get("name"), "report": pr.get("instance")})
    pt = pr.get("pose_transforms") or {}
    chk("pose_count", pt.get("recorded") is True and pt.get("pose_count") == len(d.get("poses") or []),
        {"dump": len(d.get("poses") or []), "report": pt.get("pose_count")})
    sweeps = [p.get("sweep") for p in d.get("poses") or [] if isinstance(p, dict) and p.get("source") == "sweep"]
    steps = [s.get("sweep") for s in pr.get("steps") or [] if isinstance(s, dict)]
    chk("sweep_sequence", bool(steps) and steps == sweeps, {"dump": len(sweeps), "report": len(steps)})
    if runtime_helpers and runtime_helpers.get("records"):
        reads = {r.get("poses_read") for r in runtime_helpers["records"] if isinstance(r, dict)}
        chk("runtime_helpers_read_same_sweeps", reads == {len(sweeps)}, {"poses_read": sorted(
            x for x in reads if x is not None), "sweeps": len(sweeps)})
    info = {"bone_count": {"dump": len(d.get("bones") or []), "report": pt.get("bone_count"),
                           "compared": False, "why": "an excerpt keeps only the bones the oracle reads"}}
    bound = all(c["ok"] for c in checks)
    return {"bound": bound, "evidence_subject_sha256": certified_sha256 if bound else None,
            "method": "join (the run records no sha256 of the pose dump itself)", "checks": checks,
            "failed": [c for c in checks if not c["ok"]], "info": info}


# --------------------------------------------------------------------------
# 4. the diagnostic: what exact execution of the declared aim/up would give
# --------------------------------------------------------------------------

def _m2q(m):
    t = float(np.trace(m))
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def design_geometry(dump, d, max_valid_swing_deg):
    """{sweep: twist the helper WOULD show relative to its parent if the
    declared look-at were executed exactly on this pose's positions}."""
    names = [b["name"] for b in dump["bones"]]
    ix = {n: i for i, n in enumerate(names)}
    paths = _paths(dump)
    hp = _parent(paths, d["bone"])
    R0 = _bind_row(dump)
    tf = lambda row, n: O.q_from_row(row["transforms"][ix[n]])           # noqa: E731
    _, hb = tf(R0, d["bone"])
    _, hpb = tf(R0, hp)
    hpos_b, _ = tf(R0, d["bone"])
    src_b, _ = tf(R0, d["axis_to"])
    up_b, _ = tf(R0, d["up_object"])
    aim_l = _unit(O.qrot(O.qconj(hb), src_b - hpos_b))
    upv = O.qrot(O.qconj(hb), up_b - hpos_b)
    up_l = _unit(upv - aim_l * float(upv @ aim_l))
    Fl = np.stack([aim_l, up_l, np.cross(aim_l, up_l)], axis=1)
    la, lb = tf(R0, d["axis_from"])[0], src_b
    a_hlp = O.qrot(O.qconj(hb), lb - la)
    out = {}
    for row in dump["poses"]:
        if row.get("source") != "sweep":
            continue
        hpos, _ = tf(row, d["bone"])
        aim_w = _unit(tf(row, d["axis_to"])[0] - hpos)
        u = tf(row, d["up_object"])[0] - hpos
        up_w = u - aim_w * float(u @ aim_w)
        if np.linalg.norm(up_w) < 1e-12:
            out[row.get("sweep")] = None
            continue
        up_w = _unit(up_w)
        Fw = np.stack([aim_w, up_w, np.cross(aim_w, up_w)], axis=1)
        q_design = _m2q(Fw @ Fl.T)
        _, hpn = tf(row, hp)
        r = O.decompose(O.relative(hpb, hb, hpn, q_design), a_hlp, max_valid_swing_deg)
        out[row.get("sweep")] = r["twist_deg"]
    return out


# --------------------------------------------------------------------------
# 5. one run
# --------------------------------------------------------------------------

def evaluate_run(dump, assemble_report, play_report, recipe, runtime_helpers, *, certified_sha256, fbx_sha256,
                 lineage, assemble_sha256=None, assemble_sha256_recorded=None, verify_dir_name=None) -> dict:
    """Profile -> spec sha -> declarations -> binding -> oracle, in that order."""
    out = dict(LABELS, schema=SCHEMA, status="REFUSED", refusals=[], blocks_acceptance=False)
    req = ((recipe or {}).get("runtime_requirements") or {}).get("helpers") or {}
    out["recipe"] = "%s %s" % ((recipe or {}).get("recipe_id"), (recipe or {}).get("version"))
    # the recipe the run's own runtime_helpers verdict read -- recorded, not
    # joined: a run records the recipe version, not its bytes
    out["recipe_at_run"] = (runtime_helpers or {}).get("recipe")
    if not req.get("required"):
        out.update(status="NOT_REQUIRED", why="the recipe requires no runtime helpers")
        return out
    spec, bad = runtime_profile(dump, runtime_helpers, req)
    out["refusals"].extend(bad)
    if spec is None:
        return out
    spec_sha = O.spec_digest(spec)
    out["spec"] = dict(spec, sha256=spec_sha)
    binding = bind_run(dump, play_report, certified_sha256=certified_sha256, fbx_sha256=fbx_sha256, lineage=lineage,
                       assemble_sha256=assemble_sha256, assemble_sha256_recorded=assemble_sha256_recorded,
                       verify_dir_name=verify_dir_name, runtime_helpers=runtime_helpers)
    out["binding"] = binding
    decl, bad, facts = declarations_from_constraints((assemble_report or {}).get("helper_constraints"), req, dump,
                                                     subject_sha256=certified_sha256, spec_sha256=spec_sha)
    out["declarations"] = decl
    out["design_facts"] = facts
    out["refusals"].extend(bad)
    res = O.evaluate(dump, decl, spec, evidence_subject_sha256=binding["evidence_subject_sha256"])
    out["refusals"].extend(res["refusals"])
    out["oracle"] = res
    out["table"] = table(dump, decl, res, spec)
    out["swing_families"] = swing_families(res, spec)
    if out["refusals"]:
        out["status"] = "REFUSED"
    else:
        out["status"] = res["verdict"]
    return out


def table(dump, decl, res, spec):
    rows = []
    by = {d["bone"]: d for d in decl.get("helpers") or []}
    for h in res.get("helpers") or []:
        d = by.get(h["bone"])
        # design geometry is the aim look-at's; a chain node has none of its own
        geo = (design_geometry(dump, d, float(spec["tolerances"]["max_valid_swing_deg"]))
               if d and d.get("strength_relation") == "aim_cancel" else {})
        for p in h["poses"]:
            g = geo.get(p["sweep"])
            geo_res = (O.wrap(g - p["expected_response_deg"])
                       if g is not None and p["expected_response_deg"] is not None else None)
            rows.append({"helper": h["bone"], "side": h["side"], "sweep": p["sweep"],
                         "driver_twist_deg": p["driver_twist_deg"], "driver_swing_deg": p["driver_swing_deg"],
                         "expected_deg": p["expected_response_deg"], "actual_deg": p["actual_response_deg"],
                         "residual_deg": p["residual_deg"], "tolerance_deg": p.get("residual_tolerance_deg"),
                         "aim_residual_deg": p["aim_residual_deg"], "validity": p["validity"],
                         "verdict": ("UNDEFINED" if p["validity"] == "UNDEFINED" and p["pass"] is None
                                     else "NOT_GATED" if p["pass"] is None else "PASS" if p["pass"] else "FAIL"),
                         "design_geometry_residual_deg": geo_res,
                         "execution_departure_deg": (O.wrap(p["residual_deg"] - geo_res)
                                                     if geo_res is not None and p["residual_deg"] is not None
                                                     else None)})
    return rows


def swing_families(res, spec, *, swing_bin_deg=0.5):
    """DIAGNOSTIC, never gated: the oracle's fit pools every pose, so a
    residual that depends on the SWING reads as a gain error. Here the valid
    poses are grouped by driver swing (to `swing_bin_deg`) and, within each
    group whose driver span reaches `fit_min_driver_span_deg`, the response
    slope and the mean residual are fitted -- the gain at fixed swing, and the
    offset that the swing adds."""
    span_min = float(spec["tolerances"]["fit_min_driver_span_deg"])
    out = {}
    for h in res.get("helpers") or []:
        groups = {}
        for p in h["poses"]:
            if p["validity"] != "VALID" or p["residual_deg"] is None:
                continue
            groups.setdefault(round(p["driver_swing_deg"] / swing_bin_deg) * swing_bin_deg, []).append(p)
        fam = []
        for sw in sorted(groups):
            ps = sorted(groups[sw], key=lambda p: p["driver_twist_deg"])
            x = np.array([p["driver_twist_deg"] for p in ps])
            r = np.radians([p["residual_deg"] for p in ps])
            mean = math.degrees(math.atan2(float(np.mean(np.sin(r))), float(np.mean(np.cos(r)))))
            row = {"driver_swing_deg": sw, "n": len(ps), "sweeps": [p["sweep"] for p in ps],
                   "mean_residual_deg": mean, "residual_spread_deg": float(np.ptp(
                       [O.wrap(p["residual_deg"] - mean) for p in ps])),
                   "driver_span_deg": float(x.max() - x.min()), "response_slope": None}
            if row["driver_span_deg"] >= span_min and isinstance(h.get("signed_gain"), (int, float)):
                # slope of the (wrapped, re-centred) residual: robust to the
                # driver crossing +-180 inside one family
                y = np.array([O.wrap(p["residual_deg"] - mean) for p in ps])
                row["response_slope"] = float(h["signed_gain"]) + float(np.polyfit(x, y, 1)[0])
            fam.append(row)
        out[h["bone"]] = fam
    return out


def status_line(result: dict, record_path=None) -> dict:
    """The compact block `verify.json#/mechanics_oracle` carries."""
    helpers = []
    for h in (result.get("oracle") or {}).get("helpers") or []:
        gated = [p for p in h["poses"] if p["pass"] is not None]
        worst = max((p for p in h["poses"] if p["residual_deg"] is not None), key=lambda p: abs(p["residual_deg"]),
                    default=None)
        helpers.append({"bone": h["bone"], "verdict": h["verdict"], "poses_gated": len(gated),
                        "poses_failed": sum(1 for p in gated if not p["pass"]),
                        "worst_residual_deg": worst and round(worst["residual_deg"], 6),
                        "worst_at": worst and worst["sweep"], "diagnosis": h.get("diagnosis"),
                        "fit": {k: (h.get("fit") or {}).get(k) for k in ("status", "actual_slope", "declared_slope",
                                                                         "offset_deg")}})
    return {"status": result.get("status"), "not_a_motion_verdict": True, "not_design_conformance": True,
            "blocks_acceptance": False, "recipe": result.get("recipe"),
            "tolerance_profile": {"id": (result.get("spec") or {}).get("id"),
                                  "version": (result.get("spec") or {}).get("version"),
                                  "sha256": (result.get("spec") or {}).get("sha256")},
            "subject": (result.get("oracle") or {}).get("subject"),
            "binding_failed": [c["check"] for c in (result.get("binding") or {}).get("failed") or []],
            "refusals": result.get("refusals") or [], "helpers": helpers, "record": record_path,
            "why": result.get("why")}


def sha256_file(path) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def dumps(obj) -> str:
    return json.dumps(obj, indent=1, default=float) + "\n"
