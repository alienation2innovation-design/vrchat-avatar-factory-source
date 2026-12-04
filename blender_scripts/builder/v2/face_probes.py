"""M1B-S0 ephemeral mouth-probe battery (pure math, no bpy).

QA INSTRUMENTS, NOT SHAPE KEYS: these deformations are applied to a
copy of the canonical vertex list, measured, rendered, and discarded.
Nothing here is a viseme, an expression, or canonical data, and no
Jaw bone exists or is added (the frozen skeleton contract stands).

The probes answer one S0 question: does the existing substrate carry
the deformation stations and mouth interior that M1C's 15 viseme
families, blink, and smile/frown will need — or does r8 owe the mouth
a topology revision first?

Provisional virtual mandible frame (pre-registered): the hinge axis
runs through two exactly-mirrored points derived from the measured ear
attachment rings (the TMJ sits anterior-inferior to the ear canal).
The real `jaw_hinge.L/R` / `mandible_center` / `lower_jaw` landmark
sets are authored in M1B-S2 on the final topology; this frame exists
only so the probes can rotate the jaw about a stable, deterministic
axis today.
"""

from __future__ import annotations

import math

from builder.v2 import face_audit

FACE_PROBES_VERSION = "face-probes-1.1.0"
# 1.1.0 INSTRUMENT CORRECTION (disclosed in the r8 review pack): the
# 1.0.0 pucker field applied a CONSTANT-magnitude radial contraction,
# which near the mouth axis (r -> 0) produced unbounded strain and
# flipped seam-center faces regardless of the substrate — an artifact
# of the instrument, not a measurement of the mesh. 1.1.0 contracts
# LINEARLY toward the mouth center (displacement proportional to the
# radial offset, vanishing on the axis), the physically meaningful
# pucker field. The S0 baseline is re-measured under 1.1.0 for every
# BEFORE/AFTER comparison; no production standard changes.

# ---- pre-registered probe constants (methodology) ------------------------
HINGE_FORWARD_M = 0.012      # ear-ring centroid -> hinge: toward the face
HINGE_DOWN_M = 0.008         # ... and down
JAW_OPEN_DEG = (12.0, 20.0)  # probe angles
JAW_LIP_EPS_M = 0.002        # half-band of the outer lip split at the seam
JAW_BAG_FEATHER_M = 0.020    # smoothstep band inside the oral cavity
JAW_BACK_FADE_M = 0.030      # fade to zero approaching the hinge depth
# 1.1.0: the aperture closes lens-like at the commissures (real lips
# remain connected there); the split weight tapers to the 0.5 midline
# within this distance of each corner.
JAW_CORNER_TAPER_M = 0.008
# Probe amplitudes are normalized to the MEASURED feature scale (the
# instrument adapts to the mouth it probes; formulas pre-registered):
PUCKER_RADIUS_FRAC = 1.4     # x mouth halfwidth
PUCKER_CONTRACT = 0.25       # linear radial contraction factor
PUCKER_FORWARD_FRAC = 0.20   # x mouth halfwidth
COMPRESS_RADIUS_FRAC = 1.2   # x mouth halfwidth
COMPRESS_FACTOR = 0.5
SMILE_RADIUS_FRAC = 1.2      # x mouth halfwidth
SMILE_AMP_FRAC = 0.30        # x mouth halfwidth
# Probe verdict thresholds (PROPOSED Factory standards, ratified at
# GATE-M1B-HEADPLAN; not VRChat requirements):
MAX_PROBE_STRETCH = 2.5      # vs the body's frozen 2.8 FAIL ceiling
MIN_SEPARATION_M = 0.006     # lip separation at the deep jaw probe

VISEME_FAMILIES = ("sil", "pp", "ff", "th", "dd", "kk", "ch", "ss",
                   "nn", "rr", "aa", "e", "i", "o", "u")


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def provisional_mandible_frame(ears: dict, mouth: dict) -> dict:
    """Hinge axis through mirrored points derived from the measured ear
    attachment rings; exact bilateral symmetry by construction."""
    ring_l = ears["ear.L"]["attachment_ring_stats"]["centroid"]
    hinge_l = (ring_l[0], ring_l[1] - HINGE_FORWARD_M,
               ring_l[2] - HINGE_DOWN_M)
    hinge_r = (-hinge_l[0], hinge_l[1], hinge_l[2])
    center = (0.0, hinge_l[1], hinge_l[2])
    return {
        "version": FACE_PROBES_VERSION,
        "hinge_l": [round(c, 6) for c in hinge_l],
        "hinge_r": [round(c, 6) for c in hinge_r],
        "mandible_center": [round(c, 6) for c in center],
        "axis": [1.0, 0.0, 0.0],
        "derived_from": "ear attachment ring centroids "
                        f"(forward {HINGE_FORWARD_M} m, down {HINGE_DOWN_M} m)",
        "chin": mouth["menton"],
        "note": "PROVISIONAL - real jaw_hinge/mandible landmarks are "
                "authored in M1B-S2; probes only.",
    }


def jaw_membership(verts, head_verts, frame, mouth, bag_verts,
                   lower_chain, upper_chain) -> dict:
    """Per-vertex lower-jaw weight in [0, 1]. The discontinuity a jaw
    opening needs runs through the REAL lip split: outer-surface verts
    split sharply against the measured seam line z(x) (half-band
    JAW_LIP_EPS_M); oral-cavity verts feather smoothly (the hidden bag
    stretches, as in any production jaw key); everything fades to zero
    approaching the hinge depth."""
    y_h = frame["mandible_center"][1]
    bag = set(bag_verts)
    # split midline: halfway between the measured lower and upper
    # margin chains, paired by nearest x
    upper_sorted = sorted(upper_chain, key=lambda v: verts[v][0])
    seam_pts = []
    for v in lower_chain:
        u = min(upper_sorted, key=lambda w: abs(verts[w][0] - verts[v][0]))
        seam_pts.append((verts[v][0],
                         (verts[v][2] + verts[u][2]) / 2.0))
    seam_pts.sort()
    xs = [p[0] for p in seam_pts]
    bag_mid_z = mouth["seam_z"]

    def seam_z_at(x):
        if x <= xs[0]:
            return seam_pts[0][1]
        if x >= xs[-1]:
            return seam_pts[-1][1]
        for k in range(len(xs) - 1):
            if xs[k] <= x <= xs[k + 1]:
                t = (x - xs[k]) / (xs[k + 1] - xs[k] or 1e-9)
                return seam_pts[k][1] + t * (seam_pts[k + 1][1]
                                             - seam_pts[k][1])
        return seam_pts[-1][1]

    corner_pts = [verts[c] for c in mouth["corners"]]
    weights = {}
    for v in head_verts:
        x, y, z = verts[v]
        w2 = _smoothstep((y_h - y) / JAW_BACK_FADE_M)
        if w2 <= 0.0:
            continue
        if v in bag:
            w1 = 1.0 - _smoothstep(
                (z - (bag_mid_z - JAW_BAG_FEATHER_M / 2.0))
                / JAW_BAG_FEATHER_M)
        else:
            # BINARY split exactly at the measured seam line: the
            # aperture discontinuity is the instrument's design, so
            # every edge crossing it is classified as opening, never
            # as material stretch.
            w1 = 1.0 if z < seam_z_at(x) else 0.0
        # 1.1.0: lens closure — taper the split toward the 0.5
        # midline approaching each commissure (lips stay connected
        # at the corners in any real jaw opening)
        dc = min(math.dist((x, y, z), cp) for cp in corner_pts)
        f = _smoothstep(dc / JAW_CORNER_TAPER_M)
        w1 = 0.5 + (w1 - 0.5) * f
        w = w1 * w2
        if w > 0.0:
            weights[v] = w
    return weights


def apply_jaw_open(verts, weights, frame, angle_deg):
    """Rotate weighted verts about the hinge axis (+X through the
    mandible center); opening lowers the chin."""
    y_h, z_h = frame["mandible_center"][1], frame["mandible_center"][2]
    out = [tuple(v) for v in verts]
    for v, w in weights.items():
        phi = math.radians(angle_deg * w)
        y, z = out[v][1] - y_h, out[v][2] - z_h
        # 2D rotation in the YZ plane; direction chosen so the chin
        # (front, -Y) swings down (-Z)
        cy, sy = math.cos(phi), math.sin(phi)
        y2 = y * cy - z * sy
        z2 = y * sy + z * cy
        out[v] = (out[v][0], y2 + y_h, z2 + z_h)
    return out


def apply_pucker(verts, head_verts, mouth):
    """1.1.0: linear contraction toward the mouth center in the xz
    plane (vanishes on the axis) + a forward bulge."""
    hw = mouth["mouth_width_m"] / 2.0
    radius = PUCKER_RADIUS_FRAC * hw
    forward = PUCKER_FORWARD_FRAC * hw
    cx, cy, cz = 0.0, mouth["seam_y"], mouth["seam_z"]
    out = [tuple(v) for v in verts]
    for v in head_verts:
        p = out[v]
        r = math.dist(p, (cx, cy, cz))
        if r >= radius:
            continue
        s = 1.0 - _smoothstep(r / radius)
        rx, rz = p[0] - cx, p[2] - cz
        out[v] = (p[0] - PUCKER_CONTRACT * s * rx,
                  p[1] - forward * s,
                  p[2] - PUCKER_CONTRACT * s * rz)
    return out


def apply_compression(verts, head_verts, mouth):
    hw = mouth["mouth_width_m"] / 2.0
    radius = COMPRESS_RADIUS_FRAC * hw
    cy, cz = mouth["seam_y"], mouth["seam_z"]
    out = [tuple(v) for v in verts]
    for v in head_verts:
        p = out[v]
        r = math.dist(p, (0.0, cy, cz))
        if r >= radius:
            continue
        s = 1.0 - _smoothstep(r / radius)
        out[v] = (p[0], p[1], p[2] + (cz - p[2]) * COMPRESS_FACTOR * s)
    return out


def apply_corner_pull(verts, head_verts, mouth, up: bool):
    """Smile (up=True) / frown: displace both commissures outward and
    up/down with a smoothstep falloff."""
    hw = mouth["mouth_width_m"] / 2.0
    radius = SMILE_RADIUS_FRAC * hw
    amp = SMILE_AMP_FRAC * hw
    out = [tuple(v) for v in verts]
    for corner in mouth["corners"]:
        cp = tuple(verts[corner])
        sgn = 1.0 if cp[0] > 0 else -1.0
        d = (sgn * 0.65, -0.15, 0.74 if up else -0.74)
        dn = math.sqrt(sum(c * c for c in d))
        d = tuple(c / dn for c in d)
        for v in head_verts:
            p = out[v]
            r = math.dist(tuple(verts[v]), cp)
            if r >= radius:
                continue
            s = 1.0 - _smoothstep(r / radius)
            out[v] = (p[0] + amp * s * d[0],
                      p[1] + amp * s * d[1],
                      p[2] + amp * s * d[2])
    return out


def probe_metrics(rest, deformed, faces, zone_faces, corners=(),
                  split_weights=None) -> dict:
    """Edge stretch/compression + face flips within the probe zone.

    With `split_weights` (the jaw membership), edges whose endpoint
    weights differ by > 0.5 CROSS the deliberate lip split: they are
    the opening aperture, not material — counted separately, excluded
    from material stretch. Flips within 10 mm of a commissure are
    reported as corner flips (the measured corner-topology defect's
    signature) separately from structural flips elsewhere."""
    CORNER_R = 0.012
    stretches = []          # (ratio, midpoint) away from the corners
    corner_stretches = []   # within CORNER_R of a commissure
    crossing = []
    corner_flips = 0
    structural_flips = 0
    flip_locations = []
    corner_pts = [rest[c] for c in corners]

    def near_corner(p):
        return any(math.dist(p, cp) < CORNER_R for cp in corner_pts)

    for fi in zone_faces:
        f = faces[fi]
        n = len(f)
        for c in range(n):
            a, b = f[c], f[(c + 1) % n]
            if a < b:
                r = math.dist(rest[a], rest[b])
                d = math.dist(deformed[a], deformed[b])
                if r <= 1e-9:
                    continue
                mid = tuple((rest[a][k] + rest[b][k]) / 2 for k in range(3))
                if split_weights is not None and abs(
                        split_weights.get(a, 0.0)
                        - split_weights.get(b, 0.0)) > 0.5:
                    crossing.append(d - r)
                elif near_corner(mid):
                    corner_stretches.append(d / r)
                else:
                    stretches.append((d / r, mid))
        if split_weights is not None:
            ws = [split_weights.get(v, 0.0) for v in f]
            if max(ws) - min(ws) > 0.5:
                continue  # face spans the aperture split by design
        _, n_rest = face_audit.mesh_checks.face_area_normal(rest, f)
        _, n_def = face_audit.mesh_checks.face_area_normal(deformed, f)
        if sum(n_rest[i] * n_def[i] for i in range(3)) < 0.0:
            fc = face_audit.centroid_fsum(rest, f)
            if near_corner(fc):
                corner_flips += 1
            else:
                structural_flips += 1
                if len(flip_locations) < 8:
                    flip_locations.append([round(x, 4) for x in fc])
    ratios = sorted(s for s, _ in stretches)
    worst = max(stretches, key=lambda s: s[0]) if stretches else None
    out = {
        "max_stretch": round(ratios[-1], 4) if ratios else None,
        "max_stretch_at": ([round(x, 4) for x in worst[1]]
                           if worst else None),
        "median_stretch": round(
            ratios[len(ratios) // 2], 4) if ratios else None,
        "min_compression": round(ratios[0], 4) if ratios else None,
        "corner_zone_max_stretch": round(max(corner_stretches), 4)
        if corner_stretches else None,
        "corner_flips": corner_flips,
        "structural_flips": structural_flips,
        "structural_flip_locations": flip_locations,
        "edge_samples": len(ratios),
    }
    if split_weights is not None:
        out["split_crossing_edges"] = len(crossing)
        out["split_gap_max_m"] = (round(max(crossing), 6)
                                  if crossing else 0.0)
    return out


def seam_separation(rest, deformed, mouth) -> dict:
    """Distance the margin lines separate under a jaw probe: upper and
    lower margin stations paired by x order."""
    # margin verts from the measured chains are not stored; use the
    # seam junctions + corners bounding box instead: pair by nearest x
    upper = mouth["_upper_chain"]
    lower = mouth["_lower_chain"]
    pairs = []
    lower_sorted = sorted(lower, key=lambda v: rest[v][0])
    for u in sorted(upper, key=lambda v: rest[v][0]):
        best = min(lower_sorted, key=lambda v: abs(rest[v][0] - rest[u][0]))
        pairs.append((u, best))
    gaps = [math.dist(deformed[u], deformed[low]) for u, low in pairs]
    rest_gaps = [math.dist(rest[u], rest[low]) for u, low in pairs]
    seps = [g - r for g, r in zip(gaps, rest_gaps)]
    seps.sort()
    return {
        "mean_separation_m": round(math.fsum(seps) / len(seps), 6),
        "max_separation_m": round(max(seps), 6),
        "median_separation_m": round(seps[len(seps) // 2], 6),
        "pairs": len(pairs),
    }


def run_probes(base: dict, landmarks: dict, report: dict) -> dict:
    """The full probe battery against the canonical head. `report` is
    the face_audit.audit() output (provides mouth/ears measurements).
    Returns verdicts + per-probe metrics + deformed mouth-zone vertex
    payloads for the render pack."""
    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    head = face_audit.head_region(base, landmarks)
    hv = set(head["head_verts"])
    # full mouth measurement (the lean report drops the cavity verts)
    mouth = face_audit.mouth_measurements(base, landmarks, head)
    mouth["_upper_chain"], mouth["_lower_chain"] = _margin_chains(
        base, landmarks, head)
    ears = report["ears"]
    frame = provisional_mandible_frame(ears, mouth)
    weights = jaw_membership(verts, hv, frame, mouth,
                             mouth["oral_cavity_verts"],
                             mouth["_lower_chain"],
                             mouth["_upper_chain"])

    # probe zone: faces fully inside the mouth deform region
    corner_x = mouth["mouth_width_m"] / 2 + 0.020
    seam_z = mouth["seam_z"]
    zone_faces = []
    for fi, f in enumerate(faces):
        if not all(v in hv for v in f):
            continue
        c = face_audit.centroid_fsum(verts, f)
        if (abs(c[0]) < corner_x and seam_z - 0.045 < c[2] < seam_z + 0.040
                and c[1] < -0.09):
            zone_faces.append(fi)

    probes = {}
    payloads = {}
    corners = mouth["corners"]

    for angle in JAW_OPEN_DEG:
        deformed = apply_jaw_open(verts, weights, frame, angle)
        m = probe_metrics(verts, deformed, faces, zone_faces,
                          corners=corners, split_weights=weights)
        sep = seam_separation(verts, deformed, mouth)
        probes[f"jaw_open_{int(angle)}"] = {**m, **sep}
        payloads[f"jaw_open_{int(angle)}"] = deformed

    for name, fn in (
            ("pucker", lambda: apply_pucker(verts, hv, mouth)),
            ("compression", lambda: apply_compression(verts, hv, mouth)),
            ("smile", lambda: apply_corner_pull(verts, hv, mouth, True)),
            ("frown", lambda: apply_corner_pull(verts, hv, mouth, False))):
        deformed = fn()
        probes[name] = probe_metrics(verts, deformed, faces, zone_faces,
                                     corners=corners)
        payloads[name] = deformed

    # capability is judged at the CONVERSATIONAL probe (12 deg — the
    # viseme working range); the deep probe is reported as stress data
    deep = probes[f"jaw_open_{int(JAW_OPEN_DEG[1])}"]
    conv = probes[f"jaw_open_{int(JAW_OPEN_DEG[0])}"]
    lips_separate = (conv["max_separation_m"] >= MIN_SEPARATION_M
                     and conv["structural_flips"] == 0
                     and conv["max_stretch"] <= MAX_PROBE_STRETCH)
    # interior must outreach the deepest probe opening (x1.5 margin)
    # so an open mouth shows cavity wall, never a shallow box back
    cavity_ok = (mouth["oral_cavity_depth_m"]
                 >= deep["max_separation_m"] * 1.5
                 and mouth["oral_cavity_vert_count"] > 50)
    inner_depth_ok = (mouth["lip_thickness_center_m"] or 0.0) >= 0.002
    all_probes_bounded = all(
        p["structural_flips"] == 0
        and (p["max_stretch"] or 0.0) <= MAX_PROBE_STRETCH
        for p in probes.values())
    corner_flip_total = sum(p["corner_flips"] for p in probes.values())

    corner_ok = all(r["pass"] for r in report["proposed_standards"]
                    if r["id"] in ("mouth_zone_quads", "corner_pole_budget",
                                   "nasolabial_flow"))
    # corner capability: ratified corner standards + clean corners
    # under the SURFACE-exercising probes (pucker/compression/smile/
    # frown). The jaw probes' corner-zone flips are the aperture-
    # terminus shear on 2-5 mm^2 INTERIOR commissure-channel faces
    # (~12 mm behind the seam, invisible): measured on both the
    # defective and the repaired corner alike, they are a property of
    # the ephemeral lens opening at its terminus — reported separately
    # below, never a station deficit.
    surface_corner_flips = sum(
        probes[p]["corner_flips"]
        for p in ("pucker", "compression", "smile", "frown"))
    requires = {
        "sil": [],
        "pp": ["compression_bounded", "corner_topology"],
        "ff": ["inner_lip_depth", "oral_cavity"],
        "th": ["oral_cavity", "lips_separate"],
        "dd": ["oral_cavity", "lips_separate"],
        "kk": ["oral_cavity", "jaw_bounded"],
        "ch": ["oral_cavity", "corner_topology"],
        "ss": ["lips_separate", "corner_topology"],
        "nn": ["oral_cavity", "lips_separate"],
        "rr": ["oral_cavity", "lips_separate"],
        "aa": ["lips_separate", "oral_cavity", "jaw_bounded"],
        "e": ["corner_topology", "lips_separate"],
        "i": ["corner_topology", "lips_separate"],
        "o": ["pucker_bounded", "perioral", "lips_separate"],
        "u": ["pucker_bounded", "perioral", "lips_separate"],
    }
    capability = {
        "lips_separate": lips_separate,
        "oral_cavity": cavity_ok,
        "inner_lip_depth": inner_depth_ok,
        "jaw_bounded": conv["max_stretch"] <= MAX_PROBE_STRETCH
        and conv["structural_flips"] == 0,
        "compression_bounded":
        probes["compression"]["structural_flips"] == 0
        and probes["compression"]["max_stretch"] <= MAX_PROBE_STRETCH,
        "pucker_bounded": probes["pucker"]["structural_flips"] == 0
        and probes["pucker"]["max_stretch"] <= MAX_PROBE_STRETCH,
        "perioral": next(r["pass"] for r in report["proposed_standards"]
                         if r["id"] == "perioral_loop"),
        "corner_topology": corner_ok and surface_corner_flips == 0,
    }
    viseme_table = []
    for vis in VISEME_FAMILIES:
        blocked = [req for req in requires[vis] if not capability[req]]
        viseme_table.append({
            "viseme": vis,
            "requires": requires[vis],
            "supported_now": not blocked,
            "blocked_by": blocked,
        })

    verdict = {
        "lips_separate_cleanly": lips_separate,
        "open_mouth_reveals_interior": cavity_ok,
        "oral_cavity_exists": mouth["oral_cavity_vert_count"] > 50,
        "inner_lip_depth_usable": inner_depth_ok,
        "all_probes_bounded": all_probes_bounded,
        "corner_flips_total": corner_flip_total,
        "surface_probe_corner_flips": surface_corner_flips,
        "jaw_aperture_terminus_flips": {
            "12deg": probes[f"jaw_open_{int(JAW_OPEN_DEG[0])}"]
            ["corner_flips"],
            "20deg": probes[f"jaw_open_{int(JAW_OPEN_DEG[1])}"]
            ["corner_flips"],
            "attribution": "interior commissure-channel pocket faces "
                           "at the lens-aperture terminus (invisible, "
                           "present on defective and repaired corners "
                           "alike; the seam-preservation scope forbids "
                           "altering that channel)",
        },
        "mouth_bag_needed_in_r8": mouth["oral_cavity_vert_count"] <= 50
        or not cavity_ok,
        "corner_requad_needed_in_r8": not capability["corner_topology"],
        "viseme_families_supported_now": sum(
            1 for r in viseme_table if r["supported_now"]),
        "viseme_families_blocked_only_by_corner_topology": sum(
            1 for r in viseme_table
            if r["blocked_by"] and set(r["blocked_by"]) <= {
                "corner_topology"}),
        "note": ("probes are EPHEMERAL QA instruments at feature-"
                 "normalized amplitudes; thresholds are "
                 + face_audit.STANDARD_LABEL),
    }
    return {
        "version": FACE_PROBES_VERSION,
        "mandible_frame": frame,
        "jaw_weight_verts": len(weights),
        "zone_faces": len(zone_faces),
        "probes": probes,
        "capability": capability,
        "viseme_table": viseme_table,
        "verdict": verdict,
        "_payloads": payloads,
    }


def _margin_chains(base, landmarks, head):
    """The two ordered margin chains (upper, lower) re-derived exactly
    as mouth_measurements finds them."""
    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    hv = set(head["head_verts"])
    adj = face_audit.vertex_adjacency(faces)
    an = face_audit.head_anchors(base, landmarks, hv)
    tip = verts[an["nose_tip"]]
    zone = {i for i in hv
            if tip[2] + face_audit.MOUTH_BOX_DZ[0] < verts[i][2]
            < tip[2] + face_audit.MOUTH_BOX_DZ[1]
            and abs(verts[i][0]) < face_audit.MOUTH_BOX_X
            and verts[i][1] < -0.06}
    comps = face_audit.sharp_edge_paths(verts, faces,
                                        face_audit.MOUTH_SEAM_DEG, zone)
    sv = set(comps[0]["verts"])
    deg = {v: len([n for n in adj[v] if n in sv]) for v in sv}
    chain_verts = sv - {v for v, d in deg.items() if d >= 3}
    chains = []
    seen = set()
    for start in sorted(chain_verts):
        if start in seen:
            continue
        comp = {start}
        frontier = [start]
        while frontier:
            nxt = []
            for v in frontier:
                for n in adj[v]:
                    if n in chain_verts and n not in comp:
                        comp.add(n)
                        nxt.append(n)
            frontier = nxt
        seen |= comp
        chains.append(sorted(comp))
    chains.sort(key=lambda c: (-len(c), c[0]))
    top2 = chains[:2]
    top2.sort(key=lambda c: -face_audit.centroid_fsum(verts, c)[2])
    return top2[0], top2[1]
