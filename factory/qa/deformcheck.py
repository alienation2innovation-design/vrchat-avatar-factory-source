"""Skin-deformation checks for the arm chain: T-pose armpit / upper-arm edge
stretch, elbow-90 crease compression and candy-wrapper ring collapse.

*** EXPERIMENTAL. THIS IS AN INSTRUMENT, NOT AN ACCEPTANCE GATE. ***

Gary (2026-09-30): "Add the proposed deformation checks before claiming
they protect acceptance." So this module exists to be tested and
calibrated BEFORE anything is allowed to rely on it. It is deliberately not
registered in `factory.motion.gates`, `factory.qa.armgates` or the arm
process gate. Every JSON document it emits says `experimental: true` and
`acceptance_gate: false`, and the caps stay experimental until somebody who
did not write them has reviewed the calibration (`independent_review:
"PENDING"`). A PASS here does not certify an arm; a FAIL here is a
measurement to look at, not a refusal that has been ratified.

WHAT IT MEASURES. Everything is a ratio of POSED over NEUTRAL geometry of
the same mesh, so it is independent of scale, units and topology density:

  edge ratio   |posed edge| / |neutral edge| over region edges (both end
               vertices in the region), degenerate neutral edges excluded
  area ratio   posed triangle area / neutral triangle area over region tris
  ring ratio   median cross-section radius of a limb station about the
               bone axis, posed over neutral, per station; the MINIMUM over
               stations is the candy-wrapper figure (a twisted tube pinches
               to a thread; a healthy one keeps its radius)

WHAT SELECTS A REGION. Only bone WEIGHTS and bone JOINT POSITIONS, never a
vertex index, a mesh name or a constant that belongs to one avatar
(`select_regions`). Roles (shoulder / upper arm / lower arm / spine) are
mapped from bone names by `resolve_roles`, which understands Unity Humanoid
names and the common Blender/Mixamo variants and accepts an explicit
override. A region too small to be a sample is UNMEASURED, never PASS.

  armpit       upper-arm weight in (0.05, 0.95) AND (torso + shoulder) > 0.05
  shoulder_cap shoulder+upper > 0.05, station t < 0.3, not armpit
  upper_mid    upper-arm weight > 0.5 and station t in (0.3, 0.8)
  elbow_crease upper-arm weight > 0.05 AND lower-arm weight > 0.05
  forearm      lower-arm weight > 0.5
  armpit_seam / elbow_seam  EDGES whose two ends are dominantly owned by the two sides of the joint
               (torso+shoulder vs upper arm; upper arm vs forearm). These catch a hard weight split, which has
               no vertex shared by both bones and so leaves the overlap regions empty (UNMEASURED).

(t is the neutral projection on the shoulder->elbow bone segment.) These are
the definitions the earlier hinge-state lane used, so its numbers reproduce.

HOW THE CAPS ARE SET. NOT so that any candidate passes. `derive_caps` reads
the platform-standard control's own distribution (the VRChat sample robot,
a stock Humanoid rig, posed by the same Unity Humanoid solve in the same
poses) and applies a stated margin rule (`MARGIN_RULE`). See the function
and the calibration document for the reasoning; the rule is a proposal.

Pure numpy; nothing here opens Blender or Unity. The pose vertices come from
Unity's own evaluation (`AuditProbe.HingeState`, linear blend skinning from
bones x bindposes), read by `load_hingestate`.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

SCHEMA = "af-deformation-check/1"
CALIBRATION_SCHEMA = "af-deformation-calibration/1"
EXPERIMENTAL = True
ACCEPTANCE_GATE = False
STATUS_NOTE = ("EXPERIMENTAL: the deformation caps are a proposal derived from a small control set (see the "
               "calibration document) and are not an acceptance gate until independently reviewed. "
               "A PASS certifies nothing.")

MIN_EDGE_M = 1e-5
#: A region with fewer measured edges than this is not a sample.
MIN_REGION_EDGES = 30
MIN_STATION_VERTS = 8
STRETCH_FACTOR = 1.5
COMPRESS_FACTOR = 1.0 / 1.5      # 0.6667: the mirror image of 1.5x in log space
SIDES = ("Left", "Right")
REGIONS = ("armpit", "shoulder_cap", "upper_mid", "elbow_crease", "forearm")
#: SEAM regions are edge sets, not vertex sets: the edges whose two ends are OWNED (dominant bone) by the two
#: sides of a joint. They exist because a hard weight split has no vertex shared by both bones, so the
#: overlap regions above are empty there (UNMEASURED) while the seam edges carry the whole defect.
SEAMS = ("armpit_seam", "elbow_seam")

#: Pose kinds. `straight_*` are arms with no commanded elbow flexion; `elbow90_*` command
#: 90 degrees of flexion from the base pose's bind flexion.
KIND_T = ("straight_tpose",)
KIND_E90 = ("elbow90_tpose", "elbow90_ikpose")

#: The margin rule (proposal). See `derive_caps`.
MARGIN_RULE = {
    "id": "control-worst-plus-margin/1",
    "text": ("cap = worst value of the stock-rig control over both sides and every twist/base variant of the pose kind, "
             "widened by margin m in the metric's own space: ratio metrics (p99, p1, ring) by a factor of (1 + m) "
             "in log space, share metrics by an additive m_share. m = max(floor, 2 x the control's own "
             "left/right + twist-variant dispersion of that metric). The floor exists because two near-identical "
             "control samples say nothing about how much variation a sound rig has."),
    "log_floor": 0.10,
    "share_floor": 0.05,
    "dispersion_multiple": 2.0,
}


class DeformCheckError(ValueError):
    """Bad or insufficient input. The instrument refuses rather than guesses."""


# --------------------------------------------------------------------------- roles

_ROLE_PATTERNS = {
    "shoulder": [r"shoulder", r"clavicle", r"collar"],
    "upper": [r"upper_?arm", r"^(left|right)_?arm$", r"^[lr]_?arm$", r"^arm[._]?[lr]$"],
    "lower": [r"lower_?arm", r"fore_?arm"],
    "hand": [r"^(left|right)_?hand$", r"^hand[._]?[lr]$", r"^[lr]_?hand$"],
}
_TORSO_PATTERNS = [r"^spine\d*$", r"^chest$", r"^upper_?chest$", r"^spine_?\d$", r"^torso$"]


def _side_of(name):
    n = name.lower()
    if n.startswith("left") or n.endswith(".l") or n.endswith("_l") or n.startswith("l_") or ".l." in n:
        return "Left"
    if n.startswith("right") or n.endswith(".r") or n.endswith("_r") or n.startswith("r_") or ".r." in n:
        return "Right"
    return None


def resolve_roles(bone_names, overrides=None):
    """Map humanoid roles to bone names, from names only.

    Returns ``{"Left": {"shoulder","upper","lower","hand"}, "Right": {...}, "torso": [names]}``.
    A role that cannot be resolved uniquely raises: the instrument does not guess which bone is
    the elbow. `overrides` (same shape, partial) wins.
    """
    roles = {"Left": {}, "Right": {}, "torso": []}
    names = list(bone_names)
    for name in names:
        low = name.lower()
        side = _side_of(name)
        if side:
            for role in ("lower", "shoulder", "upper", "hand"):
                if any(re.search(p, low) for p in _ROLE_PATTERNS[role]):
                    if role in roles[side] and roles[side][role] != name:
                        raise DeformCheckError("ambiguous %s %s: %r and %r" % (side, role, roles[side][role], name))
                    roles[side][role] = name
                    break
        elif any(re.search(p, low) for p in _TORSO_PATTERNS):
            roles["torso"].append(name)
    if overrides:
        for key, value in overrides.items():
            if key == "torso":
                roles["torso"] = list(value)
            else:
                roles[key].update(value)
    for side in SIDES:
        missing = [r for r in ("shoulder", "upper", "lower") if r not in roles[side]]
        if missing:
            raise DeformCheckError("cannot resolve %s roles %s from bone names" % (side, missing))
        for role in ("shoulder", "upper", "lower"):
            if roles[side][role] not in names:
                raise DeformCheckError("%s %s bone %r is not a skinned bone" % (side, role, roles[side][role]))
    if not roles["torso"]:
        raise DeformCheckError("cannot resolve torso (spine/chest) bones from bone names")
    return roles


# --------------------------------------------------------------------------- geometry

def unique_edges(tris):
    tris = np.asarray(tris, dtype=np.int64)
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    return np.unique(np.sort(e, axis=1), axis=0)


def tri_areas(v, tris):
    a, b, c = v[tris[:, 0]], v[tris[:, 1]], v[tris[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def weight_matrix(n_verts, n_bones, bidx, bw):
    w = np.zeros((n_verts, n_bones))
    rows = np.repeat(np.arange(n_verts), bidx.shape[1])
    np.add.at(w, (rows, np.asarray(bidx).reshape(-1)), np.asarray(bw, dtype=np.float64).reshape(-1))
    return w


def _unit(x):
    n = np.linalg.norm(x)
    if n < 1e-12:
        raise DeformCheckError("zero-length bone segment")
    return x / n


def select_regions(w, bone_names, roles, v_rest, joints_rest):
    """Boolean vertex masks per side and region from weights and joint positions only.

    `joints_rest` maps bone name -> neutral head position (3,). Returns
    ``{side: {region: mask, "_t": station array, "_axis": (S0, E0)}}``.
    """
    idx = {n: i for i, n in enumerate(bone_names)}
    torso = sum(w[:, idx[n]] for n in roles["torso"] if n in idx)
    out = {}
    for side in SIDES:
        r = roles[side]
        sh, ua, la = w[:, idx[r["shoulder"]]], w[:, idx[r["upper"]]], w[:, idx[r["lower"]]]
        s0 = np.asarray(joints_rest[r["upper"]], dtype=np.float64)
        e0 = np.asarray(joints_rest[r["lower"]], dtype=np.float64)
        u = _unit(e0 - s0)
        t = (v_rest - s0) @ u / np.linalg.norm(e0 - s0)
        armpit = (ua > 0.05) & ((torso + sh) > 0.05) & (ua < 0.95)
        out[side] = {
            "armpit": armpit,
            "shoulder_cap": ((sh + ua) > 0.05) & (t < 0.3) & ~armpit,
            "upper_mid": (ua > 0.5) & (t > 0.3) & (t < 0.8),
            "elbow_crease": (ua > 0.05) & (la > 0.05),
            "forearm": la > 0.5,
            "_t": t, "_axis": (s0, e0)}
    return out


def _pct(x, q):
    return float(np.percentile(x, q))


def strain_stats(v_rest, v_pose, tris, edges, mask, edge_mask=None):
    """Edge- and area-ratio statistics of one region, or a bare count dict for an empty one.

    `mask` is a vertex mask (an edge is in when both ends are). `edge_mask` replaces that rule with an
    explicit edge selection (the seam regions), in which case no triangle statistics are produced.
    """
    l0 = np.linalg.norm(v_rest[edges[:, 0]] - v_rest[edges[:, 1]], axis=1)
    inside = edge_mask if edge_mask is not None else (mask[edges[:, 0]] & mask[edges[:, 1]])
    em = inside & (l0 > MIN_EDGE_M)
    n = int(em.sum())
    excluded = int((inside & (l0 <= MIN_EDGE_M)).sum())
    a0 = tri_areas(v_rest, tris)
    if edge_mask is not None:
        tm = np.zeros(len(tris), bool)
    else:
        tm = mask[tris[:, 0]] & mask[tris[:, 1]] & mask[tris[:, 2]] & (a0 > 1e-10)
    if n == 0 or (edge_mask is None and not tm.any()):
        return {"n_edges": n, "n_tris": int(tm.sum()), "degenerate_edges_excluded": excluded}
    lx = np.linalg.norm(v_pose[edges[:, 0]] - v_pose[edges[:, 1]], axis=1)
    ratio = lx[em] / l0[em]
    if edge_mask is not None:
        return {"n_edges": n, "n_tris": 0, "degenerate_edges_excluded": excluded,
                "edge": {"min": float(ratio.min()), "p1": _pct(ratio, 1), "p50": _pct(ratio, 50), "p99": _pct(ratio, 99),
                         "max": float(ratio.max()), "share_gt_1p5": float((ratio > STRETCH_FACTOR).mean()),
                         "share_gt_2p0": float((ratio > 2.0).mean()),
                         "share_lt_0p667": float((ratio < COMPRESS_FACTOR).mean()),
                         "share_lt_0p5": float((ratio < 0.5).mean())}}
    ax = tri_areas(v_pose, tris)
    area = ax[tm] / a0[tm]
    return {
        "n_edges": n, "n_tris": int(tm.sum()), "degenerate_edges_excluded": excluded,
        "edge": {"min": float(ratio.min()), "p1": _pct(ratio, 1), "p50": _pct(ratio, 50), "p99": _pct(ratio, 99),
                 "max": float(ratio.max()),
                 "share_gt_1p5": float((ratio > STRETCH_FACTOR).mean()),
                 "share_gt_2p0": float((ratio > 2.0).mean()),
                 "share_lt_0p667": float((ratio < COMPRESS_FACTOR).mean()),
                 "share_lt_0p5": float((ratio < 0.5).mean())},
        "area": {"min": float(area.min()), "p1": _pct(area, 1), "p50": _pct(area, 50), "p99": _pct(area, 99),
                 "max": float(area.max()),
                 "share_gt_2p0": float((area > 2.0).mean()), "share_lt_0p5": float((area < 0.5).mean())}}


def ring_profile(v_rest, v_pose, member, s0, e0, sx, ex, nbins=12, r_max_frac=0.55):
    """Cross-section radius ratio per station along one limb segment.

    `member` is a vertex mask (dominant-weight vertices of the segment). Stations are equal bins of the
    neutral projection on (s0, e0); radius is the distance from the bone axis, neutral about
    (s0, e0) and posed about (sx, ex), so a limb that only moves rigidly reads exactly 1.0. The candy-wrapper
    figure is the minimum station median ratio.
    """
    length = float(np.linalg.norm(e0 - s0))
    u0, ux = _unit(e0 - s0), _unit(ex - sx)
    t0 = (v_rest - s0) @ u0 / length
    r0 = np.linalg.norm((v_rest - s0) - np.outer(t0 * length, u0), axis=1)
    lx = float(np.linalg.norm(ex - sx))
    tx = (v_pose - sx) @ ux / lx
    rx = np.linalg.norm((v_pose - sx) - np.outer(tx * lx, ux), axis=1)
    mem = member & (t0 > 0.03) & (t0 < 0.97) & (r0 < r_max_frac * length) & (r0 > 1e-6)
    bins = np.linspace(0.03, 0.97, nbins + 1)
    rows = []
    for i in range(nbins):
        m = mem & (t0 >= bins[i]) & (t0 < bins[i + 1])
        if m.sum() < MIN_STATION_VERTS:
            continue
        q = rx[m] / r0[m]
        rows.append({"t": float((bins[i] + bins[i + 1]) / 2), "n": int(m.sum()),
                     "median": float(np.median(q)), "p5": _pct(q, 5)})
    if len(rows) < 3:
        return {"stations": rows, "unmeasured": "fewer than 3 stations with >= %d vertices" % MIN_STATION_VERTS}
    return {"stations": rows, "min_median": min(r["median"] for r in rows),
            "min_p5": min(r["p5"] for r in rows), "segment_length_m": length}


# --------------------------------------------------------------------------- measurement

class Subject:
    """One skinned mesh and the poses Unity (or anything else) evaluated for it."""

    def __init__(self, label, bone_names, bidx, bw, tris, v_neutral, joints_neutral, poses, provenance, w=None):
        self.label = label
        self.bone_names = list(bone_names)
        self.bidx = None if bidx is None else np.asarray(bidx)
        self.bw = None if bw is None else np.asarray(bw)
        self.w = w                    # optional dense (n_verts, n_bones) weights; else built from bidx/bw
        self.tris = np.asarray(tris, dtype=np.int64)
        self.v_neutral = np.asarray(v_neutral, dtype=np.float64)
        self.joints_neutral = joints_neutral
        self.poses = poses            # id -> {"verts": (n,3), "joints": {name: pos}, "kind": str, "state": {...}}
        self.provenance = provenance


def measure_subject(subject, roles=None):
    """Measure every region metric of every pose. Returns a JSON-safe dict."""
    roles = roles or resolve_roles(subject.bone_names)
    n = len(subject.v_neutral)
    w = subject.w if subject.w is not None else weight_matrix(n, len(subject.bone_names), subject.bidx, subject.bw)
    regions = select_regions(w, subject.bone_names, roles, subject.v_neutral, subject.joints_neutral)
    edges = unique_edges(subject.tris)
    idx = {b: i for i, b in enumerate(subject.bone_names)}
    dom = np.argmax(w, axis=1)
    has_w = w.sum(axis=1) > 1e-6
    torso_ids = [idx[n] for n in roles["torso"] if n in idx]
    seam_sets = {}
    for side in SIDES:
        r = roles[side]
        a_set = np.isin(dom, torso_ids + [idx[r["shoulder"]]]) & has_w
        u_set = (dom == idx[r["upper"]]) & has_w
        l_set = (dom == idx[r["lower"]]) & has_w
        seam_sets[side] = {"armpit_seam": (a_set, u_set), "elbow_seam": (u_set, l_set)}
    out = {"roles": roles, "region_sizes": {s: {r: int(regions[s][r].sum()) for r in REGIONS} for s in SIDES}, "poses": {}}
    for pid, pose in subject.poses.items():
        vx = pose["verts"]
        row = {"kind": pose["kind"], "state": pose["state"], "sides": {}}
        for side in SIDES:
            reg = regions[side]
            r = roles[side]
            side_row = {}
            for rn in REGIONS:
                side_row[rn] = strain_stats(subject.v_neutral, vx, subject.tris, edges, reg[rn])
            for sn, (set_a, set_b) in seam_sets.get(side, {}).items():
                da, db = set_a[edges[:, 0]], set_b[edges[:, 1]]
                ea = (set_a[edges[:, 0]] & set_b[edges[:, 1]]) | (set_b[edges[:, 0]] & set_a[edges[:, 1]])
                side_row[sn] = strain_stats(subject.v_neutral, vx, subject.tris, edges, None, edge_mask=ea)
            s0, e0 = reg["_axis"]
            jx = pose["joints"]
            upper_mem = w[:, idx[r["upper"]]] > 0.5
            lower_mem = w[:, idx[r["lower"]]] > 0.5
            hand_j = r.get("hand")
            if hand_j and hand_j in subject.joints_neutral:
                side_row["ring_upper"] = ring_profile(subject.v_neutral, vx, upper_mem, s0, e0,
                                                      np.asarray(jx[r["upper"]]), np.asarray(jx[r["lower"]]))
                side_row["ring_lower"] = ring_profile(subject.v_neutral, vx, lower_mem,
                                                      e0, np.asarray(subject.joints_neutral[hand_j]),
                                                      np.asarray(jx[r["lower"]]), np.asarray(jx[hand_j]))
            row["sides"][side] = side_row
        out["poses"][pid] = row
    return out


# --------------------------------------------------------------------------- the checks

#: NOT capped, on purpose: the crease's triangle-area p1 (control dispersion 0.71 in log space between the two
#: sides and twist variants of the SAME mesh) and the elbow seam's compression, which a hard hinge does not
#: show (its seam edges STRETCH; the guard is the seam p99). Both stay in every report as measured values.
#: The crease's triangle-area p1. Its control dispersion (left/right and twist
#: variants of the SAME mesh) was 0.71 in log space, so any margin rule turns it into a number with no
#: meaning; it stays in every report as a measured value. Edge ratios carry the compression check.
#:
#: id -> (kinds, region, metric path, direction, description). direction "max": larger is worse;
#: "min": smaller is worse.
CHECKS = {
    "tpose_armpit_edge_p99": (KIND_T, "armpit", ("edge", "p99"), "max",
                              "T-pose armpit: p99 edge stretch ratio"),
    "tpose_armpit_share_gt_1p5": (KIND_T, "armpit", ("edge", "share_gt_1p5"), "max",
                                  "T-pose armpit: share of edges stretched > 1.5x"),
    "tpose_upper_mid_edge_p99": (KIND_T, "upper_mid", ("edge", "p99"), "max",
                                 "T-pose mid upper arm: p99 edge stretch ratio"),
    "tpose_upper_mid_share_gt_1p5": (KIND_T, "upper_mid", ("edge", "share_gt_1p5"), "max",
                                     "T-pose mid upper arm: share of edges stretched > 1.5x"),
    "tpose_armpit_area_p99": (KIND_T, "armpit", ("area", "p99"), "max",
                              "T-pose armpit: p99 triangle-area ratio"),
    "elbow90_crease_edge_p1": (KIND_E90, "elbow_crease", ("edge", "p1"), "min",
                               "elbow 90: p1 edge ratio of the crease (compression)"),
    "elbow90_crease_share_lt_0p667": (KIND_E90, "elbow_crease", ("edge", "share_lt_0p667"), "max",
                                      "elbow 90: share of crease edges compressed below 0.667x"),
    "tpose_armpit_seam_edge_p99": (KIND_T, "armpit_seam", ("edge", "p99"), "max",
                                   "T-pose chest/shoulder <-> upper-arm seam edges: p99 stretch ratio (hard-split guard)"),
    "elbow90_seam_edge_p99": (KIND_E90, "elbow_seam", ("edge", "p99"), "max",
                              "elbow 90: upper-arm <-> forearm seam edges: p99 stretch ratio (hard-split guard)"),
    "twist_ring_upper_min": (KIND_T + KIND_E90, "ring_upper", ("min_median",), "min",
                             "candy wrapper: min station radius ratio, upper arm"),
    "twist_ring_lower_min": (KIND_T + KIND_E90, "ring_lower", ("min_median",), "min",
                             "candy wrapper: min station radius ratio, forearm"),
}


def _dig(d, path):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return None
        d = d[p]
    return d


def check_values(measured, check_id):
    """Every (pose id, side, value) the check covers in one measurement, plus UNMEASURED reasons."""
    kinds, region, path, _direction, _ = CHECKS[check_id]
    values, unmeasured = [], []
    for pid, pose in measured["poses"].items():
        if pose["kind"] not in kinds:
            continue
        for side, rows in pose["sides"].items():
            cell = rows.get(region)
            if cell is None:
                unmeasured.append((pid, side, "region %s absent" % region))
                continue
            if region.startswith("ring"):
                v = _dig(cell, path)
                if v is None:
                    unmeasured.append((pid, side, cell.get("unmeasured", "no ring value")))
                    continue
            else:
                if cell.get("n_edges", 0) < MIN_REGION_EDGES:
                    unmeasured.append((pid, side, "%s has %d measurable edges (< %d)" % (region, cell.get("n_edges", 0), MIN_REGION_EDGES)))
                    continue
                v = _dig(cell, path)
            values.append((pid, side, float(v)))
    return values, unmeasured


def _dispersion(values, direction, is_share, measured=None):
    """Spread of a metric across EQUIVALENT control samples: the two sides and the twist variants of the
    same pose kind and base pose. Poses of a different kind or base (straight vs flexed, T vs IK) are
    different physical situations, not repeats, so they are grouped apart and the largest within-group
    spread is returned."""
    groups = {}
    for pid, side, v in values:
        key = "all"
        if measured is not None:
            pose = measured["poses"][pid]
            key = (pose["kind"], pose["state"].get("base_pose"))
        groups.setdefault(key, []).append(v)
    best = 0.0
    for vs in groups.values():
        if len(vs) < 2:
            continue
        if is_share:
            best = max(best, max(vs) - min(vs))
        elif min(vs) > 0:
            best = max(best, math.log(max(vs) / min(vs)))
    return best


def derive_caps(control_measurements, rule=MARGIN_RULE):
    """Caps from the control's own numbers plus the stated margin rule. Never reads a candidate.

    `control_measurements` is a list of `measure_subject` results, one per control rig/instance. The
    WORST value is taken over every control instance, pose of the kind and side; the DISPERSION is taken
    within each instance (left vs right, twist/base variants of the same mesh) and the largest is used,
    because a spread between two different meshes is not measurement noise. A control that has no
    measurable region for a check (a rigid-segment mesh has no armpit skin) contributes nothing to it, and
    if nothing measured it the cap is None and the check is UNMEASURED, never a made-up number.
    """
    caps = {}
    for cid, (kinds, region, path, direction, text) in CHECKS.items():
        values, unmeasured, disps, per_instance = [], [], [], {}
        is_share = path[-1].startswith("share")
        for i, m in enumerate(control_measurements):
            v, u = check_values(m, cid)
            unmeasured += u
            if v:
                disps.append(_dispersion(v, direction, is_share, m))
                values += v
                per_instance[i] = len(v)
        if not values:
            caps[cid] = {"cap": None, "reason": "no control instance measured this: %s" % (unmeasured[:1],),
                         "description": text}
            continue
        disp = max(disps)
        if is_share:
            m = max(rule["share_floor"], rule["dispersion_multiple"] * disp)
            worst = max(v for _, _, v in values)
            cap = min(1.0, worst + m)
            margin_text = "worst %.4f + additive margin %.4f" % (worst, m)
        else:
            m = max(rule["log_floor"], rule["dispersion_multiple"] * disp)
            if direction == "max":
                worst = max(v for _, _, v in values)
                cap = worst * math.exp(m)
            else:
                worst = min(v for _, _, v in values)
                cap = worst * math.exp(-m)
            margin_text = "worst %.4f x exp(%s%.4f)" % (worst, "+" if direction == "max" else "-", m)
        wp = [(p, s_) for p, s_, v in values if v == worst][0]
        caps[cid] = {"cap": round(cap, 5), "direction": direction, "control_worst": round(worst, 5),
                     "control_worst_at": {"pose": wp[0], "side": wp[1]},
                     "control_dispersion": round(disp, 5), "margin": round(m, 5), "margin_rule": rule["id"],
                     "derivation": margin_text, "n_control_samples": len(values),
                     "control_instances_measuring": sorted(per_instance), "description": text,
                     "control_values": {"%d:%s/%s" % (i, p, s_): round(v, 5) for i, m_ in enumerate(control_measurements)
                                        for p, s_, v in check_values(m_, cid)[0]}}
    return caps


def compare_measurements(a, b):
    """Largest absolute difference of each check's per-(pose, side) values between two measurements
    of the same candidate by different evaluators (e.g. Unity vs the Blender replay)."""
    out = {}
    for cid in CHECKS:
        va = {(p, s): v for p, s, v in check_values(a, cid)[0]}
        vb = {(p, s): v for p, s, v in check_values(b, cid)[0]}
        common = sorted(set(va) & set(vb))
        if not common:
            out[cid] = None
            continue
        diffs = [(abs(va[k] - vb[k]), k) for k in common]
        d, k = max(diffs)
        out[cid] = {"max_abs_diff": round(d, 5), "at": {"pose": k[0], "side": k[1]}, "n": len(common),
                    "a": round(va[k], 5), "b": round(vb[k], 5)}
    return out


def evaluate(measured, caps):
    """Score one measurement against caps. PASS/FAIL/UNMEASURED per check; never a gate."""
    rows = []
    for cid, (kinds, region, path, direction, text) in CHECKS.items():
        cap = caps.get(cid, {}).get("cap")
        values, unmeasured = check_values(measured, cid)
        if cap is None or not values:
            why = caps.get(cid, {}).get("reason") or (unmeasured[0][2] if unmeasured else "no pose of kind %s" % (kinds,))
            rows.append({"check": cid, "status": "UNMEASURED", "reason": why, "description": text, "experimental": True})
            continue
        if direction == "max":
            worst = max(values, key=lambda x: x[2])
            failed = [x for x in values if x[2] > cap]
        else:
            worst = min(values, key=lambda x: x[2])
            failed = [x for x in values if x[2] < cap]
        status = "FAIL" if failed else "PASS"
        if unmeasured and not failed:
            status = "UNMEASURED"       # a pose the check needed could not be read: not a PASS
        rows.append({"check": cid, "status": status, "cap": cap, "direction": direction,
                     "worst": round(worst[2], 5), "worst_at": {"pose": worst[0], "side": worst[1]},
                     "ratio_to_cap": round(worst[2] / cap, 4) if cap else None,
                     "failed": [{"pose": p, "side": s, "value": round(v, 5)} for p, s, v in failed],
                     "unmeasured": [{"pose": p, "side": s, "reason": r} for p, s, r in unmeasured],
                     "description": text, "experimental": True})
    summary = {}
    for r in rows:
        summary[r["status"]] = summary.get(r["status"], 0) + 1
    return {"verdicts": rows, "summary": summary}


# --------------------------------------------------------------------------- IO

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _kind_of(base, flex_targeted):
    if base == "bind":
        return "bind_flex" if flex_targeted else "bind"
    return ("elbow90_" if flex_targeted else "straight_") + base


def _twist_state(overrides):
    tw = [o for o in overrides if "Twist" in o["muscle"]]
    if not tw:
        return "clip"
    if all(o.get("at_bind") for o in tw):
        return "bind"
    if all(abs(o["value"]) < 1e-9 for o in tw):
        return "zero"
    return "mixed"


def load_hingestate(out_dir, spec_path, mesh, label, inputs):
    """Read a HingeState probe run into a `Subject`.

    Refuses when a transform row cannot be mapped to a bone, or the run's mesh is absent. The neutral is
    the imported (pre-pose) surface when present, else the bind round-trip.
    """
    out_dir = Path(out_dir)
    hs = json.loads((out_dir / "hinge_state.json").read_text(encoding="utf-8"))
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    info = hs["mesh_info"].get(mesh)
    if info is None:
        raise DeformCheckError("mesh %r not in the run (has %s)" % (mesh, sorted(hs["mesh_info"])))
    nv = info["vertex_count"]
    tris = np.fromfile(out_dir / ("mesh_%s_tris.i32" % mesh), dtype=np.int32).reshape(-1, 3)
    bidx = np.fromfile(out_dir / ("mesh_%s_bidx.i32" % mesh), dtype=np.int32).reshape(-1, 4)
    bw = np.fromfile(out_dir / ("mesh_%s_bw.f32" % mesh), dtype=np.float32).reshape(-1, 4)

    def verts(pid):
        return np.fromfile(out_dir / "verts" / ("%s__%s.f32" % (pid, mesh)), dtype=np.float32).reshape(-1, 3).astype(np.float64)

    names = [p.split("/")[-1] for p in spec["bones"]]
    if len(names) != len(hs["bind_live"]):
        raise DeformCheckError("spec has %d bones, run has %d transform rows" % (len(names), len(hs["bind_live"])))

    def joints(rows):
        return {n: np.array(r[:3], dtype=np.float64) for n, r in zip(names, rows)}

    imported = out_dir / "verts" / ("IMPORTED__%s.f32" % mesh)
    neutral_id = "IMPORTED" if imported.exists() else "E0.bind"
    v_neutral = verts(neutral_id)
    if len(v_neutral) != nv:
        raise DeformCheckError("neutral vertex count %d != mesh %d" % (len(v_neutral), nv))
    spec_by_id = {p["id"]: p for p in spec["poses"]}
    poses = {}
    for p in hs["poses"]:
        pid = p["id"]
        if not (out_dir / "verts" / ("%s__%s.f32" % (pid, mesh))).exists():
            continue
        flexed = bool(p.get("solved"))
        base = p["base"]
        poses[pid] = {"verts": verts(pid), "joints": joints(p["transforms"]), "kind": _kind_of(base, flexed),
                      "state": {"base_pose": base, "twist": _twist_state(p.get("overrides", [])),
                                "commanded_flex_deg": {s: p["solved"][s]["target_abs_flexion_deg"] for s in p.get("solved", {})},
                                "achieved_flex_deg": p.get("flex_deg"),
                                "clip": (hs["clips"].get(base) if base in hs.get("clips", {}) else None)}}
    if not poses:
        raise DeformCheckError("no pose has vertex data")
    provenance = {"neutral_pose": neutral_id, "spec": {"path": str(spec_path), "sha256": sha256_file(spec_path)},
                  "hinge_state_json": {"path": str(out_dir / "hinge_state.json"), "sha256": sha256_file(out_dir / "hinge_state.json")},
                  "mesh": mesh, "vertex_count": nv, "evaluator": "Unity HumanPoseHandler + linear blend skinning (bones x bindposes)",
                  "inputs": inputs}
    return Subject(label, info["bones"], bidx, bw, tris, v_neutral, joints(hs["bind_live"]), poses, provenance)


def load_blender_export(npz_path, variant_label, pose_meta, label, inputs):
    """Read a `blender_scripts/qa/deform_check_export.py` npz into a `Subject`.

    `pose_meta` is ``{pose id: {"kind", "state"}}`` (taken from the Unity run whose transforms drove the
    replay, so both subjects carry the same pose labels). The neutral is the mesh's own rest surface.
    """
    z = np.load(npz_path, allow_pickle=False)
    groups = [str(g) for g in z["groups"]]
    n = len(z["rest_pts"])
    w = np.zeros((n, len(groups)))
    np.add.at(w, (z["w_rows"], z["w_cols"]), z["w_vals"].astype(np.float64))
    jn = [str(x) for x in z["joint_names"]]
    joints_neutral = {k: np.array(v, dtype=np.float64) for k, v in zip(jn, z["joint_rest"])}
    poses = {}
    for pid in [str(x) for x in z["pose_ids"]]:
        if pid not in pose_meta:
            continue
        poses[pid] = {"verts": np.array(z["pose__" + pid], dtype=np.float64),
                      "joints": {k: np.array(v, dtype=np.float64) for k, v in zip(jn, z["joints__" + pid])},
                      "kind": pose_meta[pid]["kind"], "state": pose_meta[pid]["state"]}
    prov = {"neutral_pose": "blender rest surface", "npz": {"path": str(npz_path), "sha256": sha256_file(npz_path)},
            "variant": variant_label, "vertex_count": n,
            "evaluator": "Blender armature-modifier skinning replaying Unity bone transforms (shape keys muted, other modifiers off)",
            "inputs": inputs}
    return Subject(label, groups, None, None, z["tris"], z["rest_pts"], joints_neutral, poses, prov, w=w)


def pose_meta_of(subject):
    return {pid: {"kind": p["kind"], "state": p["state"]} for pid, p in subject.poses.items()}


def report(subject, caps=None, roles=None):
    m = measure_subject(subject, roles)
    doc = {"schema": SCHEMA, "experimental": EXPERIMENTAL, "acceptance_gate": ACCEPTANCE_GATE,
           "status_note": STATUS_NOTE, "independent_review": "PENDING",
           "subject": subject.label, "provenance": subject.provenance,
           "region_sizes": m["region_sizes"], "roles": m["roles"],
           "definitions": {"stretch_factor": STRETCH_FACTOR, "compress_factor": round(COMPRESS_FACTOR, 4),
                           "min_region_edges": MIN_REGION_EDGES, "min_edge_m": MIN_EDGE_M},
           "poses": m["poses"]}
    if caps is not None:
        doc["caps"] = {k: {kk: vv for kk, vv in v.items() if kk != "control_values"} for k, v in caps.items()}
        doc["caps_source"] = "derive_caps(control) under %s" % MARGIN_RULE["id"]
        doc["evaluation"] = evaluate(m, caps)
    return doc, m


def write_json(path, doc):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(doc, indent=1, sort_keys=True, default=float) + "\n")


# --------------------------------------------------------------------------- runner

def _load_entry(entry, loaded):
    inputs = {k: {"path": str(v), "sha256": sha256_file(v)} for k, v in (entry.get("inputs") or {}).items()}
    if entry["kind"] == "hingestate":
        return load_hingestate(entry["run_dir"], entry["spec"], entry["mesh"], entry["label"], inputs)
    if entry["kind"] == "blender":
        meta = pose_meta_of(loaded[entry["pose_meta_from"]])
        return load_blender_export(entry["npz"], entry.get("variant", "as_is"), meta, entry["label"], inputs)
    raise DeformCheckError("unknown loader kind %r" % entry["kind"])


def run(config):
    """Measure every control and subject in `config`, derive caps from the controls ONLY, evaluate each
    subject, write one JSON per subject plus `calibration.json`. Returns the calibration document."""
    out_dir = Path(config["out_dir"])
    if out_dir.exists() and any(out_dir.iterdir()):
        raise DeformCheckError("%s is not empty (fresh run directories only)" % out_dir)
    loaded, measured = {}, {}
    entries = list(config["control"]) + list(config["subjects"])
    for entry in sorted(entries, key=lambda e: e["kind"] != "hingestate"):     # Unity runs carry the pose labels
        sub = _load_entry(entry, loaded)
        loaded[entry["label"]] = sub
        measured[entry["label"]] = measure_subject(sub, entry.get("roles"))
    control_labels = [e["label"] for e in config["control"]]
    caps = derive_caps([measured[k] for k in control_labels])
    docs = {}
    for label, sub in loaded.items():
        doc, _ = report(sub, caps)
        doc["role"] = "control" if label in control_labels else "subject"
        docs[label] = doc
        write_json(out_dir / ("%s.json" % label), doc)
    calibration = {"schema": CALIBRATION_SCHEMA, "experimental": EXPERIMENTAL, "acceptance_gate": ACCEPTANCE_GATE,
                   "status_note": STATUS_NOTE, "independent_review": "PENDING", "margin_rule": MARGIN_RULE,
                   "controls": control_labels, "caps": caps,
                   "evaluator_agreement": {}, "results": {}}
    for pair in config.get("evaluator_pairs", []):
        calibration["evaluator_agreement"]["%s~%s" % tuple(pair)] = compare_measurements(measured[pair[0]], measured[pair[1]])
    for label, doc in docs.items():
        calibration["results"][label] = {"role": doc["role"], "summary": doc["evaluation"]["summary"],
                                         "verdicts": {v["check"]: {k: v[k] for k in ("status", "worst", "cap", "worst_at") if k in v}
                                                      for v in doc["evaluation"]["verdicts"]}}
    write_json(out_dir / "calibration.json", calibration)
    return calibration


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(prog="python -m factory.qa.deformcheck",
                                     description="EXPERIMENTAL deformation-check instrument (not an acceptance gate).")
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="measure controls and subjects from a JSON config, derive caps, evaluate")
    r.add_argument("config")
    args = parser.parse_args(argv)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cal = run(cfg)
    print(STATUS_NOTE)
    for label, res in cal["results"].items():
        print("%-14s %-8s %s" % (label, res["role"], json.dumps(res["summary"], sort_keys=True)))
    return 0


if __name__ == "__main__":                                # pragma: no cover
    raise SystemExit(main())
