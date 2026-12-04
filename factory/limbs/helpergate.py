"""Does the candidate's rig RUN the helpers its recipe requires?

A recipe that needs runtime twist helpers (`contracts/recipes/arm-mechanics.json`
`runtime_requirements.helpers`) is satisfied only by evidence from the exact
candidate's Unity run: every required helper DECLARED in the manifest, ADDED
by the bridge as an active, locked constraint of the required kind, MOVED
when its driver moved, MOVED VERTICES when it moved, and RETURNED to rest.
Each missing piece is a refusal with its reason; nothing is inferred from a
name, a bone's presence in the FBX, or a declaration alone -- verify-365a8304
reported `helper_constraints declared=0, added=0` beside a rig that was
being judged for twist, and nothing refused it.

Blender-free and Unity-free: it reads the assemble report's
`helper_constraints` block (unity/bridge/HelperConstraints.cs) and a list of
RUNTIME records normalised from the probe (one per helper):

    {"bone", "driver_moved_deg", "helper_moved_deg", "influence_mm", "reset_deg", "reset_mm"}

where the *_moved values are the maxima over the poses in which the helper's
driver moved, `influence_mm` the largest displacement the helper caused on
its own weighted vertices against a helper-at-rest control, and reset_* the
difference between the first and the final rest steps. Any of them None is
UNMEASURED, which refuses.

THE FOREARM TWIST CHAIN (`requirement["chain"]`, recipe arm-mechanics
0.4.0). Its node count is DERIVED per rig (factory.limbs.twist), so the
recipe cannot list names: it gives a pattern, and the candidate's own t1
stage report gives k per side (`chain_segments`). Every node 1..k-1 must be
DECLARED (kind rotation, source the segment bone at source weight exactly
1, GLOBAL weight exactly i/k as the bridge REPORTS it -- world space, axes
xyz), PARENTED to the
elbow helper (the bridge's target_path; a node on the LowerArm would carry
the full twist plus its fraction), ADDED active and locked, and DRIVEN (the
same runtime record as a helper: moved when its driver moved, moved
vertices, reset, and conformed to the slerp model of its constraint --
factory.limbs.helperevidence.rotation_helper_error). A declared node beyond
k, a gap in the indices, or a k that is not known are refusals: an unknown
count is UNMEASURED and never proven.

WHY THE GLOBAL WEIGHT (factory.limbs.twist.SINGLE_SOURCE_WEIGHT_FINDING):
VRC constraints normalise source weights, so a single source's weight
cannot fraction the rotation -- measured at verify-c493fe6c, where the node
at Weight 0.5 / GlobalWeight 1 followed the LowerArm completely. So a
fraction carried by the source weight is refused, and so is a node whose
reported `global_weight` is absent (a bridge older than the field: it ran
GlobalWeight 1), 1, out of (0, 1) or not i/k.
"""
from __future__ import annotations

import re

from factory.limbs import twist as TW

SIDES = ("Left", "Right")


def required_helpers(requirement: dict) -> list:
    """Expand a recipe's helper requirement into helper bone names."""
    out = []
    for side in requirement.get("sides", SIDES):
        for bone in requirement["segments"]:
            out.append(requirement["name_pattern"].format(side=side, bone=bone))
    return out


def chain_node_name(chain: dict, side: str, i: int) -> str:
    return chain["name_pattern"].format(side=side, bone=chain["segment"], i=i)


def declared_chain_nodes(chain: dict, helper_block, side: str) -> dict:
    """{index: row} of the chain nodes the block declares for one side."""
    rx = re.compile("^" + re.escape(chain["name_pattern"]).replace(r"\{side\}", re.escape(side)).replace(
        r"\{bone\}", re.escape(chain["segment"])).replace(r"\{i\}", r"([0-9]+)") + "$")
    block = helper_block if isinstance(helper_block, dict) else {}
    out = {}
    for r in block.get("helpers") or []:
        m = rx.match(str((r or {}).get("bone") or "")) if isinstance(r, dict) else None
        if m:
            out[int(m.group(1))] = r
    return out


def chain_weight_refusals(name, row, i, k) -> list:
    """The weights of chain node i of k AS THE BRIDGE REPORTED THEM: the
    source weight exactly 1 (a fraction there does nothing: the source
    weights are normalised) and the GLOBAL weight exactly i/k in (0, 1).
    An absent global_weight is a bridge that ran GlobalWeight 1 -- the node
    followed the LowerArm fully, as measured at verify-c493fe6c."""
    out = []
    w, g = row.get("weight"), row.get("global_weight")
    if not TW.is_number(w) or abs(float(w) - 1.0) > 1e-6:
        out.append("%s: source weight %r, the chain requires 1.0 and its fraction on the GLOBAL weight -- %s"
                   % (name, w, TW.SINGLE_SOURCE_WEIGHT_FINDING))
    if g is None:
        out.append("%s: no global_weight reported -- the constraint ran at GlobalWeight 1 and follows %s fully "
                   "(the measured verify-c493fe6c failure); the chain requires %d/%d"
                   % (name, row.get("source"), i, k))
    elif not TW.is_number(g) or not 0.0 < float(g) < 1.0 or abs(float(g) - i / k) > 1e-6:
        out.append("%s: global_weight %r, the chain requires %d/%d in (0, 1) (1 follows the source fully)"
                   % (name, g, i, k))
    return out


def _runtime_refusals(name, x, thr) -> list:
    """The runtime record of one helper or chain node: driven, moved,
    influenced, conforming, reset."""
    drive_deg = float(thr.get("driver_moved_deg", 5.0))
    follow_deg = float(thr.get("helper_moved_min_deg", 1.0))
    infl_mm = float(thr.get("influence_min_mm", 0.5))
    reset_deg = float(thr.get("reset_max_deg", 0.5))
    reset_mm = float(thr.get("reset_max_mm", 0.5))
    out = []
    if x is None:
        return ["%s: no runtime record -- UNMEASURED is never proven" % name]
    missing = [k for k in ("driver_moved_deg", "helper_moved_deg", "influence_mm", "reset_deg", "reset_mm")
               if x.get(k) is None]
    if missing:
        return ["%s: runtime values UNMEASURED: %s" % (name, missing)]
    if x["driver_moved_deg"] < drive_deg:
        out.append("%s: its driver never moved more than %.1f deg in the sweep (%.2f): the run cannot "
                   "show it working" % (name, drive_deg, x["driver_moved_deg"]))
    elif x["helper_moved_deg"] < follow_deg:
        out.append("%s: DISCONNECTED DRIVER -- the driver moved %.1f deg, the helper %.2f deg"
                   % (name, x["driver_moved_deg"], x["helper_moved_deg"]))
    if x["influence_mm"] < infl_mm:
        out.append("%s: moved no weighted vertex more than %.2f mm (%.3f)" % (name, infl_mm, x["influence_mm"]))
    # DESIGN CONFORMANCE (factory.limbs.helperevidence): the helper's own
    # recorded axes against its constraint's contract, every pose. It
    # proves the runtime EXECUTES the design; it does not prove the design
    # moves the limb well (a conforming medial-up helper still flipped
    # overhead) -- that is the deformation and visual review's job.
    err = x.get("design_error_deg")
    lim = float(thr.get("helper_design_error_max_deg", 1.0))
    if err is None:
        out.append("%s: design conformance UNMEASURED (%s)"
                   % (name, x.get("design_error_refused") or "no recorded axes or no pose"))
    elif err > lim:
        out.append("%s: departs %.2f deg from its constraint's design (at %s); limit %.1f"
                   % (name, err, x.get("design_error_at"), lim))
    if x["reset_deg"] > reset_deg or x["reset_mm"] > reset_mm:
        out.append("%s: did not return to rest (%.2f deg, %.2f mm)" % (name, x["reset_deg"], x["reset_mm"]))
    return out


def chain_refusals(requirement: dict, helper_block, runtime, chain_segments=None) -> list:
    """Every reason the required forearm twist chain is not proven to run.
    `chain_segments` = {side: k} from the candidate's own t1 stage report."""
    chain = (requirement or {}).get("chain") or {}
    if not requirement or not requirement.get("required") or not chain.get("required"):
        return []
    thr = requirement.get("thresholds") or {}
    rt = {r.get("bone"): r for r in (runtime or []) if isinstance(r, dict)}
    out = []
    for side in requirement.get("sides", SIDES):
        k = (chain_segments or {}).get(side)
        decl = declared_chain_nodes(chain, helper_block, side)
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            out.append("%s forearm chain: segment count UNMEASURED (%r) -- the candidate's t1 derivation is "
                       "needed to know which nodes must exist; %d declared" % (side, k, len(decl)))
            continue
        extra = sorted(i for i in decl if not 1 <= i < k)
        if extra:
            out.append("%s forearm chain: nodes %s declared beyond k=%d"
                       % (side, [chain_node_name(chain, side, i) for i in extra], k))
        parent = chain["parent_pattern"].format(side=side, bone=chain["segment"])
        source = chain["source_pattern"].format(side=side, bone=chain["segment"])
        for i in range(1, k):
            name = chain_node_name(chain, side, i)
            r = decl.get(i)
            if r is None:
                out.append("%s: chain node %d/%d required but not declared" % (name, i, k))
                continue
            if r.get("kind") != chain.get("kind", "rotation"):
                out.append("%s: kind %r, the chain requires %r" % (name, r.get("kind"), chain.get("kind", "rotation")))
            if r.get("source") != source:
                out.append("%s: source %r, the chain requires %s" % (name, r.get("source"), source))
            out.extend(chain_weight_refusals(name, r, i, k))
            if r.get("solve_in_local_space") is not chain.get("local", False) or \
                    str(r.get("axes") or "") != chain.get("axes", "xyz"):
                out.append("%s: solve_in_local_space=%r axes=%r, the chain requires %r / %r"
                           % (name, r.get("solve_in_local_space"), r.get("axes"), chain.get("local", False),
                              chain.get("axes", "xyz")))
            tp = str(r.get("target_path") or "")
            if not tp:
                out.append("%s: no target_path: its parent cannot be verified" % name)
            elif not tp.endswith("/%s/%s" % (parent, name)):
                out.append("%s: parented at %r, the chain requires the elbow helper %s as its parent"
                           % (name, tp, parent))
            if r.get("ok") is not True:
                out.append("%s: the bridge did not add it (ok=%r)" % (name, r.get("ok")))
                continue
            if r.get("is_active") is not True or r.get("locked") is not True:
                out.append("%s: constraint not active and locked (is_active=%r, locked=%r)"
                           % (name, r.get("is_active"), r.get("locked")))
            out.extend(_runtime_refusals(name, rt.get(name), thr))
    return out


def refusals(requirement: dict, helper_block, runtime, chain_segments=None) -> list:
    """Every reason the required helpers (and, when the requirement names
    one, the forearm twist chain) are not proven to run. [] = proven."""
    if not requirement or not requirement.get("required"):
        return []
    block = helper_block if isinstance(helper_block, dict) else {}
    if int(block.get("declared") or 0) == 0:          # one refusal says it all
        return _helper_refusals(requirement, helper_block, runtime)
    return _helper_refusals(requirement, helper_block, runtime) + chain_refusals(
        requirement, helper_block, runtime, chain_segments)


def _helper_refusals(requirement: dict, helper_block, runtime) -> list:
    need = required_helpers(requirement)
    kind = requirement.get("kind")
    thr = requirement.get("thresholds") or {}
    out = []
    block = helper_block if isinstance(helper_block, dict) else {}
    declared = int(block.get("declared") or 0)
    if declared == 0:
        return ["the recipe requires runtime helpers %s but the manifest declared none "
                "(helper_constraints declared=0)" % need]
    rows = {r.get("bone"): r for r in block.get("helpers") or [] if isinstance(r, dict)}
    rt = {r.get("bone"): r for r in (runtime or []) if isinstance(r, dict)}
    for name in need:
        r = rows.get(name)
        if r is None:
            out.append("%s: required but not declared" % name)
            continue
        if kind and r.get("kind") != kind:
            out.append("%s: kind %r, the recipe requires %r" % (name, r.get("kind"), kind))
        if r.get("ok") is not True:
            out.append("%s: the bridge did not add it (ok=%r)" % (name, r.get("ok")))
            continue
        if r.get("is_active") is not True or r.get("locked") is not True:
            out.append("%s: constraint not active and locked (is_active=%r, locked=%r)"
                       % (name, r.get("is_active"), r.get("locked")))
        out.extend(_runtime_refusals(name, rt.get(name), thr))
    return out
