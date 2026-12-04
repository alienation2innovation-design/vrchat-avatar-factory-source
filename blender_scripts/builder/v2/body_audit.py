"""LB-1A deterministic canonical BODY audit (pure math, no bpy).

The body-side sibling of face_audit: replaces guessed body
dimensions with hard measurement BEFORE any body-morphology envelope
is proposed (no invented standards). This module MEASURES the
canonical body; it never modifies geometry.

PRE-REGISTRATION CONTRACT (frozen before results are consumed):
  * the measurement definitions below (every dimension names its
    exact geometric rule),
  * the boundary-ring detection methodology (the neck-ring /
    ear-ring walker technique applied to limbs),
  * the segment-contract zone definitions,
  * the body descriptor definitions (body-descriptors-1.0.0) —
    frontal, PROFILE (depth) and girth-mass dimensions from day one
    (the face instrument's measured profile blindness is not
    repeated),
  * the muscularity-readiness verdict rule.
Numeric morphology ENVELOPES are deliberately NOT part of LB-1A:
they are proposed later FROM these measurements.

Conventions follow base_data/face_audit: fsum centroids, 6-decimal
rounding of derived scalars, deterministic traversal everywhere.
"""

from __future__ import annotations

import math

from builder.v2 import base_data, face_audit

BODY_AUDIT_VERSION = "body-audit-1.0.0"
BODY_DESCRIPTOR_VERSION = "body-descriptors-1.0.0"

# ---- pre-registered detection constants (methodology) --------------------
BAND_HALF_M = 0.015          # z half-thickness of dimension bands
SLAB_HALF_M = 0.008          # slab half-thickness for girth stations
RING_SEED_TRIES = 80         # boundary-ring seed walk cap
RING_MAX_LEN = 60            # boundary rings are small closed loops
STATION_GAP_M = 0.004        # axial station clustering gap
GIRTH_TWO_PI = 2.0 * math.pi
# Segment zones (fractions of the joint-to-joint axis):
SEG_PROXIMAL = 0.22          # proximal protected zone
SEG_DISTAL = 0.78            # distal protected zone starts here
# Muscularity readiness thresholds (verdict rule, pre-registered):
# smooth mass morphs need belly vertex pitch at or under SMOOTH_PITCH;
# crisp geometric definition would need CRISP_PITCH.
SMOOTH_PITCH_M = 0.020
CRISP_PITCH_M = 0.006


class BodyAuditError(RuntimeError):
    """STOP: measured structure deviates from audited assumptions."""


def _round6(x):
    return round(x, 6)


def _dist(a, b):
    return math.dist(a, b)


def _c(verts, landmarks, name):
    return face_audit.centroid_fsum(verts, landmarks["sets"][name])


def _band(verts, members, z, half=BAND_HALF_M):
    return [v for v in members if abs(verts[v][2] - z) < half]


def _extent(verts, members, axis):
    vals = [verts[v][axis] for v in members]
    return (max(vals) - min(vals)) if vals else 0.0


# ---------------------------------------------------------------------------
# Boundary rings + component split (torso vs arms vs legs vs head)
# ---------------------------------------------------------------------------


def _separating_ring(verts, faces, adj, ve, ef, zone, inside_seed,
                     outside_seed, target):
    """Closed loop inside `zone`, nearest `target`, whose removal
    separates inside_seed from outside_seed (the ear-ring pattern)."""
    seeds = []
    for e in face_audit.edge_list(faces):
        if e[0] not in zone or e[1] not in zone:
            continue
        m = tuple((verts[e[0]][k] + verts[e[1]][k]) / 2 for k in range(3))
        seeds.append((_round6(_dist(m, target)), e))
    seeds.sort()
    for _, seed in seeds[:RING_SEED_TRIES]:
        loop, closed = face_audit.walk_edge_loop(seed, ve, ef)
        if not closed or len(loop) > RING_MAX_LEN:
            continue
        if inside_seed in loop or outside_seed in loop:
            continue
        comp = face_audit._component_without(adj, set(loop), inside_seed)
        if outside_seed in comp:
            continue
        return loop, comp
    raise BodyAuditError(
        f"no separating boundary ring found near {target}")


def body_regions(base: dict, landmarks: dict) -> dict:
    """Topological body split: arm/leg boundary rings (per side) and
    the torso component (body minus arms/legs/head)."""
    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    adj = face_audit.vertex_adjacency(faces)
    ve = face_audit.vertex_edge_map(faces)
    ef = face_audit.edge_faces(faces)

    chest_seed = landmarks["sets"]["chest"][0]
    pelvis_seed = landmarks["sets"]["pelvis"][0]
    out = {"rings": {}, "components": {}}
    torso_blockers = set()

    for side, sgn in ((".L", 1.0), (".R", -1.0)):
        sh = _c(verts, landmarks, "shoulder" + side)
        el = _c(verts, landmarks, "elbow" + side)
        wrist_seed = landmarks["sets"]["wrist" + side][0]
        # ring target: 22% down the shoulder->elbow axis (below the
        # deltoid/axilla complex, above the biceps belly)
        t = tuple(sh[k] + 0.22 * (el[k] - sh[k]) for k in range(3))
        zone = {i for i in range(len(verts))
                if _dist(verts[i], t) < 0.09 and verts[i][0] * sgn > 0}
        ring, comp = _separating_ring(verts, faces, adj, ve, ef, zone,
                                      wrist_seed, chest_seed, t)
        out["rings"]["arm" + side] = ring
        out["components"]["arm" + side] = sorted(comp)
        torso_blockers |= set(ring) | comp

        hip = _c(verts, landmarks, "hip" + side)
        knee = _c(verts, landmarks, "knee" + side)
        ankle_seed = landmarks["sets"]["ankle" + side][0]
        t = tuple(hip[k] + 0.25 * (knee[k] - hip[k]) for k in range(3))
        zone = {i for i in range(len(verts))
                if _dist(verts[i], t) < 0.13 and verts[i][0] * sgn > 0}
        ring, comp = _separating_ring(verts, faces, adj, ve, ef, zone,
                                      ankle_seed, pelvis_seed, t)
        out["rings"]["leg" + side] = ring
        out["components"]["leg" + side] = sorted(comp)
        torso_blockers |= set(ring) | comp

    # torso: everything reachable from the chest without crossing the
    # limb rings or the neck interface ring (head excluded)
    neck = face_audit.neck_interface_ring(base, landmarks)
    head = set(neck["head_component"])
    blocked = torso_blockers | set(neck["ring"]) | head
    torso = face_audit._component_without(adj, blocked, chest_seed)
    out["components"]["torso"] = sorted(torso | set(neck["ring"]))
    out["neck_interface"] = {k: neck[k] for k in
                             ("ring", "length", "z", "centroid")}
    out["head_verts"] = sorted(head)
    return out


# ---------------------------------------------------------------------------
# Girth stations + axial station structure
# ---------------------------------------------------------------------------


def _axis_slab(verts, members, a, b, t, half=SLAB_HALF_M):
    """Members within `half` of the plane perpendicular to axis a->b
    at parameter t, plus the axis point and unit axis."""
    axis = tuple(b[k] - a[k] for k in range(3))
    ln = math.sqrt(sum(c * c for c in axis)) or 1.0
    u = tuple(c / ln for c in axis)
    p0 = tuple(a[k] + t * (b[k] - a[k]) for k in range(3))
    slab = []
    for v in members:
        d = sum((verts[v][k] - p0[k]) * u[k] for k in range(3))
        if abs(d) < half:
            slab.append(v)
    return slab, p0, u


def girth_proxy(verts, members, a, b, t) -> dict:
    """2*pi*(mean radial distance from the axis) of the slab at t —
    the pre-registered circumference PROXY (not a true perimeter).
    The slab half-thickness widens deterministically (8/16/24/32 mm)
    until at least 8 stations are captured: segment axial rows can
    be sparser than one slab (measured: the mid-shin)."""
    slab = []
    used_half = None
    for half in (SLAB_HALF_M, 2 * SLAB_HALF_M, 3 * SLAB_HALF_M,
                 4 * SLAB_HALF_M):
        slab, p0, u = _axis_slab(verts, members, a, b, t, half)
        used_half = half
        if len(slab) >= 8:
            break
    if not slab:
        raise BodyAuditError(f"empty girth slab at t={t}")
    radii = []
    for v in slab:
        d = tuple(verts[v][k] - p0[k] for k in range(3))
        along = sum(d[k] * u[k] for k in range(3))
        perp = tuple(d[k] - along * u[k] for k in range(3))
        radii.append(math.sqrt(sum(c * c for c in perp)))
    mean_r = math.fsum(radii) / len(radii)
    return {"stations": len(slab),
            "slab_half_m": _round6(used_half),
            "mean_radius_m": _round6(mean_r),
            "girth_proxy_m": _round6(GIRTH_TWO_PI * mean_r)}


def axial_stations(verts, members, a, b) -> dict:
    """Axial station structure of a segment: project members onto the
    a->b axis, cluster into stations (gap > STATION_GAP_M), report
    counts/pitch per zone (proximal / belly / distal)."""
    axis = tuple(b[k] - a[k] for k in range(3))
    ln = math.sqrt(sum(c * c for c in axis)) or 1.0
    u = tuple(c / ln for c in axis)
    ts = sorted(
        sum((verts[v][k] - a[k]) * u[k] for k in range(3)) / ln
        for v in members)
    ts = [t for t in ts if -0.02 <= t <= 1.02]
    stations = []
    for t in ts:
        if stations and (t - stations[-1][-1]) * ln <= STATION_GAP_M:
            stations[-1].append(t)
        else:
            stations.append([t])
    centers = [math.fsum(s) / len(s) for s in stations]

    def zone(lo, hi):
        zc = [c for c in centers if lo <= c < hi]
        pitches = [(zc[i + 1] - zc[i]) * ln for i in range(len(zc) - 1)]
        return {"stations": len(zc),
                "mean_pitch_m": _round6(
                    math.fsum(pitches) / len(pitches))
                if pitches else None}

    return {"length_m": _round6(ln),
            "total_stations": len(centers),
            "proximal": zone(0.0, SEG_PROXIMAL),
            "belly": zone(SEG_PROXIMAL, SEG_DISTAL),
            "distal": zone(SEG_DISTAL, 1.0)}


def _region_pitch(verts, faces, members) -> dict:
    """Surface resolution of a region: mean/max incident edge length
    among edges fully inside the region."""
    ms = set(members)
    lens = []
    for e in face_audit.edge_list(faces):
        if e[0] in ms and e[1] in ms:
            lens.append(_dist(verts[e[0]], verts[e[1]]))
    if not lens:
        return {"edges": 0, "mean_edge_m": None, "max_edge_m": None}
    return {"edges": len(lens),
            "mean_edge_m": _round6(math.fsum(lens) / len(lens)),
            "max_edge_m": _round6(max(lens))}


# ---------------------------------------------------------------------------
# The measurement battery
# ---------------------------------------------------------------------------


def measure(base: dict, landmarks: dict, regions: dict | None = None) -> dict:
    """The complete deterministic body measurement table."""
    verts = [tuple(v) for v in base["verts"]]
    if regions is None:
        regions = body_regions(base, landmarks)
    torso = regions["components"]["torso"]
    arm_l = regions["components"]["arm.L"]
    leg_l = regions["components"]["leg.L"]

    c = lambda n: _c(verts, landmarks, n)  # noqa: E731
    height = max(v[2] for v in verts)
    head_base_z = c("head_base")[2]
    neck_base = c("neck_base")
    pelvis = c("pelvis")
    chest = c("chest")
    upperchest = c("upperchest")
    waist = c("waist")
    sh_l, sh_r = c("shoulder.L"), c("shoulder.R")
    el, wr = c("elbow.L"), c("wrist.L")
    hip_l = c("hip.L")
    knee, ankle = c("knee.L"), c("ankle.L")
    mid_mcp, mid_tip = c("middle_mcp.L"), c("middle_tip.L")
    idx_mcp, lit_mcp = c("index_mcp.L"), c("little_mcp.L")

    # shoulder band: at the shoulder-joint height, over torso+arm roots
    sh_band_members = sorted(set(torso) | set(arm_l)
                             | set(regions["components"]["arm.R"]))
    shoulder_band = _band(verts, sh_band_members, sh_l[2])
    hip_band = _band(verts, torso, hip_l[2])
    chest_band = _band(verts, torso, chest[2])
    waist_band = _band(verts, torso, waist[2])
    rib_z = (chest[2] + waist[2]) / 2.0
    rib_band = _band(verts, torso, rib_z)
    neck_band = _band(
        verts, torso,
        (neck_base[2] + regions["neck_interface"]["z"]) / 2.0, 0.012)

    # feet: leg-component verts below the ankle
    foot = [v for v in leg_l if verts[v][2] < ankle[2]]

    global_m = {
        "standing_height_m": _round6(height),
        "head_height_m": _round6(height - head_base_z),
        "neck_to_floor_m": _round6(neck_base[2]),
        "pelvis_to_floor_m": _round6(pelvis[2]),
    }
    torso_m = {
        "shoulder_surface_width_m": _round6(_extent(verts, shoulder_band, 0)),
        "shoulder_joint_spacing_m": _round6(_dist(sh_l, sh_r)),
        "chest_width_m": _round6(_extent(verts, chest_band, 0)),
        "chest_depth_m": _round6(_extent(verts, chest_band, 1)),
        "ribcage_width_m": _round6(_extent(verts, rib_band, 0)),
        "ribcage_depth_m": _round6(_extent(verts, rib_band, 1)),
        "ribcage_length_m": _round6(upperchest[2] - waist[2]),
        "waist_width_m": _round6(_extent(verts, waist_band, 0)),
        "waist_depth_m": _round6(_extent(verts, waist_band, 1)),
        "hip_width_m": _round6(_extent(verts, hip_band, 0)),
        "hip_depth_m": _round6(_extent(verts, hip_band, 1)),
        "neck_width_m": _round6(_extent(verts, neck_band, 0)),
        "neck_depth_m": _round6(_extent(verts, neck_band, 1)),
        "torso_length_m": _round6(neck_base[2] - pelvis[2]),
        "neck_length_m": _round6(
            regions["neck_interface"]["z"] - neck_base[2]),
    }
    arm_m = {
        "upperarm_length_m": _round6(_dist(sh_l, el)),
        "forearm_length_m": _round6(_dist(el, wr)),
        "full_arm_length_m": _round6(_dist(sh_l, el) + _dist(el, wr)),
        "hand_length_m": _round6(_dist(wr, mid_tip)),
        "hand_width_m": _round6(_dist(idx_mcp, lit_mcp)),
        "upperarm_girth": girth_proxy(verts, arm_l, sh_l, el, 0.5),
        "forearm_girth": girth_proxy(verts, arm_l, el, wr, 0.4),
    }
    leg_m = {
        "thigh_length_m": _round6(_dist(hip_l, knee)),
        "shin_length_m": _round6(_dist(knee, ankle)),
        "full_leg_length_m": _round6(_dist(hip_l, knee)
                                     + _dist(knee, ankle)),
        "hip_to_floor_m": _round6(hip_l[2]),
        "foot_length_m": _round6(_extent(verts, foot, 1)),
        "foot_width_m": _round6(_extent(verts, foot, 0)),
        "thigh_girth": girth_proxy(verts, leg_l, hip_l, knee, 0.5),
        "calf_girth": girth_proxy(verts, leg_l, knee, ankle, 0.35),
    }
    return {"global": global_m, "torso": torso_m, "arms": arm_m,
            "legs": leg_m}


def body_descriptors(measurements: dict) -> dict:
    """body-descriptors-1.0.0 — FROZEN definitions. Frontal, PROFILE
    (depth) and girth-mass dimensions included from day one so
    mass/profile-dominant builds register (the face instrument's
    measured frontal blindness is not repeated). Separation floors
    are NOT defined here (a later gate's job)."""
    g, t = measurements["global"], measurements["torso"]
    a, l = measurements["arms"], measurements["legs"]
    h = g["standing_height_m"]
    d = {
        "shoulder/waist": t["shoulder_surface_width_m"] / t["waist_width_m"],
        "chest/waist": t["chest_width_m"] / t["waist_width_m"],
        "hip/waist": t["hip_width_m"] / t["waist_width_m"],
        "shoulder/hip": t["shoulder_surface_width_m"] / t["hip_width_m"],
        "chest_depth/width": t["chest_depth_m"] / t["chest_width_m"],
        "waist_depth/width": t["waist_depth_m"] / t["waist_width_m"],
        "hip_depth/width": t["hip_depth_m"] / t["hip_width_m"],
        "torso/height": t["torso_length_m"] / h,
        "leg/height": l["full_leg_length_m"] / h,
        "arm/height": a["full_arm_length_m"] / h,
        "head/height": g["head_height_m"] / h,
        "hand/height": a["hand_length_m"] / h,
        "foot/height": l["foot_length_m"] / h,
        "upperarm/forearm": a["upperarm_length_m"] / a["forearm_length_m"],
        "thigh/shin": l["thigh_length_m"] / l["shin_length_m"],
        "neck/shoulder": t["neck_width_m"] / t["shoulder_surface_width_m"],
        "upperarm_mass": (a["upperarm_girth"]["girth_proxy_m"]
                          / a["upperarm_length_m"]),
        "forearm_mass": (a["forearm_girth"]["girth_proxy_m"]
                         / a["forearm_length_m"]),
        "thigh_mass": (l["thigh_girth"]["girth_proxy_m"]
                       / l["thigh_length_m"]),
        "calf_mass": (l["calf_girth"]["girth_proxy_m"]
                      / l["shin_length_m"]),
    }
    return {"version": BODY_DESCRIPTOR_VERSION,
            "normalized": {k: _round6(v) for k, v in sorted(d.items())}}


# ---------------------------------------------------------------------------
# Segment contracts + readiness
# ---------------------------------------------------------------------------


def segment_contracts(base: dict, landmarks: dict, regions: dict) -> dict:
    """The four limb-segment contracts LB-1B must honor: proximal
    protected / mid absorption / distal protected / rigid distal
    block, with measured axial station structure per zone."""
    verts = [tuple(v) for v in base["verts"]]
    c = lambda n: _c(verts, landmarks, n)  # noqa: E731
    arm = regions["components"]["arm.L"]
    leg = regions["components"]["leg.L"]
    wrist_z_guard = 0.02

    def block(members, below_axis_t, a, b):
        """Distal block: members beyond parameter t on axis a->b."""
        axis = tuple(b[k] - a[k] for k in range(3))
        ln2 = sum(x * x for x in axis)
        out = []
        for v in members:
            t = sum((verts[v][k] - a[k]) * axis[k]
                    for k in range(3)) / ln2
            if t > below_axis_t:
                out.append(v)
        return sorted(out)

    sh, el, wr = c("shoulder.L"), c("elbow.L"), c("wrist.L")
    hip, knee, ankle = c("hip.L"), c("knee.L"), c("ankle.L")
    mid_tip = c("middle_tip.L")

    contracts = {
        "upperarm": {
            "proximal_protected": "shoulder/deltoid/axilla complex "
                                  "(r7 rings; axis t < 0.22)",
            "absorption": "mid-humerus belly (t 0.22-0.78)",
            "distal_protected": "elbow complex (t > 0.78)",
            "rigid_distal_block_verts": len(
                block(arm, 0.9, sh, el)
                + block(arm, 0.0, el, wr)),
            "stations": axial_stations(verts, [
                v for v in arm
                if verts[v][2] > el[2] - wrist_z_guard], sh, el),
        },
        "forearm": {
            "proximal_protected": "elbow complex (t < 0.22)",
            "absorption": "mid-forearm belly (t 0.22-0.78)",
            "distal_protected": "wrist transition (t > 0.78)",
            "rigid_distal_block_verts": len(block(arm, 0.95, el, wr)),
            "stations": axial_stations(verts, [
                v for v in arm
                if _dist(verts[v], el) + _dist(verts[v], wr)
                < 1.25 * _dist(el, wr)], el, wr),
        },
        "thigh": {
            "proximal_protected": "hip/glute/crotch (t < 0.22)",
            "absorption": "mid-thigh belly (t 0.22-0.78)",
            "distal_protected": "r6 KNEE COMPLEX (t > 0.78) - the "
                                "inserted knee loops NEVER stretch",
            "rigid_distal_block_verts": len(block(leg, 0.9, hip, knee)),
            "stations": axial_stations(verts, [
                v for v in leg if verts[v][2] > knee[2] - 0.02],
                hip, knee),
        },
        "shin": {
            "proximal_protected": "r6 knee complex (t < 0.22)",
            "absorption": "mid-shin belly (t 0.22-0.78)",
            "distal_protected": "ankle transition (t > 0.78)",
            "rigid_distal_block_verts": len(
                [v for v in leg if verts[v][2] < ankle[2]]),
            "stations": axial_stations(verts, [
                v for v in leg
                if ankle[2] - 0.01 < verts[v][2] < knee[2] + 0.02],
                knee, ankle),
        },
    }
    contracts["hand_block"] = {
        "note": "rigid block distal of the wrist (scale about the "
                "wrist centroid)",
        "verts": len(block(arm, 0.98, el, wr)),
        "length_m": _round6(_dist(wr, mid_tip)),
    }
    return contracts


def muscularity_readiness(base: dict, landmarks: dict,
                          regions: dict) -> dict:
    """Verdict A/B/C per the pre-registered pitch rule, from measured
    surface resolution of every planned mass region."""
    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    c = lambda n: _c(verts, landmarks, n)  # noqa: E731
    torso = regions["components"]["torso"]
    arm = regions["components"]["arm.L"]
    leg = regions["components"]["leg.L"]
    chest = c("chest")
    waist = c("waist")
    hip = c("hip.L")
    sh, el, wr = c("shoulder.L"), c("elbow.L"), c("wrist.L")
    knee, ankle = c("knee.L"), c("ankle.L")

    def sphere(members, center, r):
        return [v for v in members if _dist(verts[v], center) < r]

    def seg_belly(members, a, b, t, r):
        p = tuple(a[k] + t * (b[k] - a[k]) for k in range(3))
        return sphere(members, p, r)

    regions_map = {
        "pec": sphere(torso, (0.06, chest[1] - 0.04, chest[2]), 0.06),
        "abdomen": sphere(torso, (0.0, waist[1] - 0.05, waist[2]), 0.07),
        "deltoid": seg_belly(arm, sh, el, 0.12, 0.06),
        "upperarm": seg_belly(arm, sh, el, 0.5, 0.06),
        "forearm": seg_belly(arm, el, wr, 0.4, 0.05),
        "thigh": seg_belly(leg, hip, knee, 0.5, 0.09),
        "calf": seg_belly(leg, knee, ankle, 0.35, 0.07),
        "glute": sphere(torso, (0.09, hip[1] + 0.06, hip[2]), 0.08),
        "waistline": sphere(torso, (0.12, waist[1], waist[2]), 0.06),
    }
    rows = {}
    worst_smooth = True
    any_crisp = False
    for name, members in sorted(regions_map.items()):
        pitch = _region_pitch(verts, faces, members)
        ok_smooth = (pitch["mean_edge_m"] is not None
                     and pitch["mean_edge_m"] <= SMOOTH_PITCH_M)
        ok_crisp = (pitch["mean_edge_m"] is not None
                    and pitch["mean_edge_m"] <= CRISP_PITCH_M)
        worst_smooth &= ok_smooth
        any_crisp |= ok_crisp
        rows[name] = dict(pitch, verts=len(members),
                          smooth_ok=ok_smooth, crisp_ok=ok_crisp)
    # abdomen centerline structure (linea-alba feasibility)
    ab_center = sorted(
        v for v in torso
        if verts[v][0] == 0.0 and verts[v][1] < waist[1]
        and waist[2] - 0.02 < verts[v][2] < chest[2] + 0.01)
    verdict = ("A: TOPOLOGY SUFFICIENT FOR SMOOTH BODY-MASS MORPHS"
               if worst_smooth and any_crisp else
               "B: SUFFICIENT FOR MASS BUT NOT CRISP MUSCLE DEFINITION"
               if worst_smooth else
               "C: REUSABLE LOCAL TOPOLOGY REVISION REQUIRED")
    return {
        "rule": f"smooth mass needs mean belly edge <= {SMOOTH_PITCH_M} m; "
                f"crisp definition needs <= {CRISP_PITCH_M} m",
        "regions": rows,
        "abdomen_centerline_stations": len(ab_center),
        "linea_alba_feasible": len(ab_center) >= 3,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# Neck-interface spec (the LB-2 head-weld contract structure)
# ---------------------------------------------------------------------------


def neck_interface_spec(base: dict, landmarks: dict, *,
                        topology_hash: str | None = None) -> dict:
    """The derived neck-interface specification: the SINGLE data
    structure a future derived body serializes and the LB-2 feline
    head weld consumes. Measured here on the canonical body; the
    topology_hash override serves explicitly-versioned candidate
    derivatives (default: the canonical r8 pin)."""
    verts = [tuple(v) for v in base["verts"]]
    ring = face_audit.neck_interface_ring(base, landmarks)
    ordered = ring["ring_ordered"]
    cen, normal = face_audit._ring_plane(verts, ordered)
    xs = [verts[v][0] for v in ordered]
    ys = [verts[v][1] for v in ordered]
    zs = [verts[v][2] for v in ordered]
    radii = [_dist(verts[v], cen) for v in ordered]
    return {
        "version": BODY_AUDIT_VERSION,
        "ring_indices": sorted(ordered),
        "ring_ordered": ordered,
        "positions": [[_round6(c2) for c2 in verts[v]]
                      for v in ordered],
        "centroid": [_round6(c2) for c2 in cen],
        "normal": [_round6(c2) for c2 in normal],
        "width_m": _round6(max(xs) - min(xs)),
        "depth_m": _round6(max(ys) - min(ys)),
        "ellipse_a_m": _round6((max(xs) - min(xs)) / 2.0),
        "ellipse_b_m": _round6((max(ys) - min(ys)) / 2.0),
        "mean_radius_m": _round6(math.fsum(radii) / len(radii)),
        "z_min": _round6(min(zs)),
        "z_max": _round6(max(zs)),
        "topology_hash": (topology_hash
                          or base_data.CANONICAL_TOPOLOGY_HASH),
        "inputs": {
            "canonical_mesh_hash": base_data.canonical_mesh_hash(base),
        },
        "note": "LB-2's feline head weld MUST consume exactly this "
                "spec from the derived body it attaches to — no "
                "freehand mismatch.",
    }


# ---------------------------------------------------------------------------
# Stature-vs-overall-scale evidence (report only; NO morph geometry)
# ---------------------------------------------------------------------------

# Approximate proportions measured visually from the PRIMARY concept
# sheet (assets/reference/lord-beeruz/, SHA-256 a3fe17f0...).
# ART-DIRECTION EVIDENCE ONLY — approximate by nature, never
# canonical geometry truth, never traced.
REFERENCE_PROPORTIONS = {
    "source_sha256": "a3fe17f08a18e0435b25213ff3daea7a81093d00acb8f4"
                     "3e66d8055406add27d",
    "method": "approximate visual proportion reading of the front "
              "view of the concept sheet (art-direction evidence "
              "only; not traced, not canonical)",
    "head/height": 0.125,        # ~1:8 deity proportion (ears excl.)
    "shoulder/height": 0.26,
    "hip/height": 0.155,
    "leg/height": 0.53,
    "torso/height": 0.30,
    "target_height_m": 2.1,
}


def stature_evidence(measurements: dict) -> dict:
    """What +28% UNIFORM scaling of the canonical body implies vs the
    concept proportions — the evidence behind the stature-vs-
    overall_scale architecture recommendation. Report only."""
    g, t = measurements["global"], measurements["torso"]
    a, l = measurements["arms"], measurements["legs"]
    h = g["standing_height_m"]
    s = REFERENCE_PROPORTIONS["target_height_m"] / h
    uniform = {
        "scale_factor": _round6(s),
        "head_height_m": _round6(g["head_height_m"] * s),
        "shoulder_surface_width_m": _round6(
            t["shoulder_surface_width_m"] * s),
        "chest_width_m": _round6(t["chest_width_m"] * s),
        "hip_width_m": _round6(t["hip_width_m"] * s),
        "hand_length_m": _round6(a["hand_length_m"] * s),
        "foot_length_m": _round6(l["foot_length_m"] * s),
        "note": "uniform scaling preserves EVERY canonical ratio — "
                "head/height, shoulder/height, leg/height are "
                "unchanged, so the result is exactly the reference "
                "mannequin enlarged.",
    }
    canonical_ratios = {
        "head/height": _round6(g["head_height_m"] / h),
        "shoulder/height": _round6(t["shoulder_surface_width_m"] / h),
        "hip/height": _round6(t["hip_width_m"] / h),
        "leg/height": _round6(l["full_leg_length_m"] / h),
        "torso/height": _round6(t["torso_length_m"] / h),
    }
    deltas = {
        k: _round6(REFERENCE_PROPORTIONS[k] - canonical_ratios[k])
        for k in canonical_ratios}
    return {
        "canonical_ratios": canonical_ratios,
        "reference_ratios": {k: REFERENCE_PROPORTIONS[k]
                             for k in canonical_ratios},
        "ratio_deltas_reference_minus_canonical": deltas,
        "uniform_scale_projection": uniform,
        "recommendation": (
            "TWO controls, distinct roles: OVERALL_SCALE = exact "
            "uniform grounded scaling (legitimate separate use case: "
            "world-scale fitting of ANY finished body while "
            "preserving its proportions) and STATURE = a META "
            "control decomposing into coordinated VERTICAL fields "
            "(torso_length, thigh_length, shin_length, neck_length, "
            "plus a bounded uniform component) while transverse "
            "dimensions (shoulder/chest/waist/hip widths, head, "
            "hands, feet) remain independently controlled. The "
            "measured evidence: the concept's proportions differ "
            "from the canonical ratios (see deltas — notably "
            "leg/height and head/height), so a pure uniform +28% "
            "reproduces the reference mannequin enlarged and CANNOT "
            "hit the concept silhouette; Beeruz needs longer-than-"
            "uniform legs/neck and narrower-than-uniform waist with "
            "independent hand/foot sizing."),
    }


# ---------------------------------------------------------------------------
# The full audit
# ---------------------------------------------------------------------------


def audit(base: dict, landmarks: dict, *,
          revision: str | None = None,
          topology_hash: str | None = None) -> dict:
    """Defaults audit the current canonical revision; historical
    replays (the archived LB-1A evidence over the m1b-r8 stage) pass
    the stage's revision + topology hash explicitly."""
    regions = body_regions(base, landmarks)
    measurements = measure(base, landmarks, regions)
    descriptors = body_descriptors(measurements)
    contracts = segment_contracts(base, landmarks, regions)
    muscularity = muscularity_readiness(base, landmarks, regions)
    interface = neck_interface_spec(base, landmarks,
                                    topology_hash=topology_hash)
    evidence = stature_evidence(measurements)
    lean = {k: v for k, v in regions.items() if k != "components"}
    lean["component_sizes"] = {
        k: len(v) for k, v in regions["components"].items()}
    lean["ring_lengths"] = {k: len(v)
                            for k, v in regions["rings"].items()}
    return {
        "audit_version": BODY_AUDIT_VERSION,
        "descriptor_version": BODY_DESCRIPTOR_VERSION,
        "canonical_revision": revision or base_data.CANONICAL_REVISION,
        "regions": lean,
        "measurements": measurements,
        "descriptors": descriptors,
        "segment_contracts": contracts,
        "muscularity": muscularity,
        "neck_interface_spec": interface,
        "stature_evidence": evidence,
        "reference_proportions": REFERENCE_PROPORTIONS,
    }
