"""m1b-r8 lip-roll respace (positions-only, pure math, no bpy).

Stage D of the r8 repair: the S0 pucker probe proved the sub-mm
lip-roll sliver faces crumple (4 structural flips at the seam
centerline), and the commissure micro-cluster carries 0.32-0.71 mm
edges. This module respaces the ROLL-BAND INTERIOR vertices —
strictly between the measured margin chains; margin verts, commissure
verts, and every outer-lip vertex NEVER move — so every roll edge
reaches a candidate floor.

Mechanism: fixed-count Jacobi relaxation. Each pass computes, from the
pass-start snapshot, a tangent-projected repulsion step for every
eligible vertex whose incident band edge is shorter than the floor;
displacement is capped per pass and in total. LEFT/centerline verts
are authored; the right side is the exact mirror through the partner
map every pass. Positions round to 6 decimals once, at the end
(sign-symmetric, so exact bilateral symmetry survives).

Candidates (the ratified sweep): floors 1.0 / 1.3 / 1.6 mm.
"""

from __future__ import annotations

import math

from builder.v2 import face_audit, face_probes

FACE_ANATOMY_VERSION = "face-anatomy-1.0.0"

CANDIDATES = {"floor10": 0.0010, "floor13": 0.0013, "floor16": 0.0016}
MAX_MOVE_M = 0.0016          # hard per-vertex total movement cap
RELAX_PASSES = 60
PASS_STEP_CAP_M = 0.00012
# Roll band (detection): around the measured seam, behind the outer
# lip surface, inside the corner span plus the commissure cluster.
BAND_DZ = 0.005
BAND_Y_BEHIND = 0.0035       # band starts this far in front of seam_y
BAND_Y_DEPTH = 0.012         # ... and ends this far behind (roll only)
BAND_X_PAD = 0.004


class AnatomyError(RuntimeError):
    pass


def roll_band(body: dict, landmarks: dict):
    """(eligible_verts, band_verts, mouth) — eligible excludes margin
    chains, commissures, and everything outside the roll band."""
    verts = [tuple(v) for v in body["verts"]]
    head = face_audit.head_region(body, landmarks)
    hv = set(head["head_verts"])
    mouth = face_audit.mouth_measurements(body, landmarks, head)
    upper, lower = face_probes._margin_chains(body, landmarks, head)
    seam_y, seam_z = mouth["seam_y"], mouth["seam_z"]
    corner_x = mouth["mouth_width_m"] / 2.0
    band = {
        i for i in hv
        if abs(verts[i][2] - seam_z) < BAND_DZ
        and seam_y - BAND_Y_BEHIND < verts[i][1] < seam_y + BAND_Y_DEPTH
        and abs(verts[i][0]) < corner_x + BAND_X_PAD}
    frozen = set(upper) | set(lower) | set(mouth["corners"])
    eligible = sorted(band - frozen)
    return eligible, sorted(band | frozen & band), mouth


def _vertex_normals(verts, faces, needed: set):
    acc = {v: [0.0, 0.0, 0.0] for v in needed}
    for f in faces:
        if not (set(f) & needed):
            continue
        _, n = face_audit.mesh_checks.face_area_normal(verts, f)
        for v in f:
            if v in needed:
                a = acc[v]
                a[0] += n[0]
                a[1] += n[1]
                a[2] += n[2]
    out = {}
    for v, a in acc.items():
        ln = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) or 1.0
        out[v] = (a[0] / ln, a[1] / ln, a[2] / ln)
    return out


def respace(body: dict, partner: list, landmarks: dict,
            floor_m: float) -> tuple[dict, dict]:
    """Return (respaced body, report). Deterministic; body untouched."""
    verts = [list(v) for v in body["verts"]]
    faces = [tuple(f) for f in body["faces"]]
    eligible, band, mouth = roll_band(body, landmarks)
    eligible_set = set(eligible)
    initial = {v: tuple(verts[v]) for v in eligible}
    # edges with at least one eligible endpoint, both in the band area
    edges = []
    band_set = set(band) | eligible_set
    for e in face_audit.edge_list(faces):
        if (e[0] in eligible_set or e[1] in eligible_set) \
                and e[0] in band_set and e[1] in band_set:
            edges.append(e)
    incident: dict[int, list] = {}
    for e in edges:
        for v in e:
            if v in eligible_set:
                incident.setdefault(v, []).append(e)

    # author left + centerline; mirror the right every pass
    authored = [v for v in eligible if verts[v][0] >= 0.0
                or partner[v] == v]
    mirrored = [v for v in eligible if verts[v][0] < 0.0
                and partner[v] != v]

    def edge_len(e):
        return math.dist(verts[e[0]], verts[e[1]])

    before_min = min(edge_len(e) for e in edges) if edges else None
    total_move = {v: 0.0 for v in eligible}

    for _ in range(RELAX_PASSES):
        snapshot = {v: tuple(verts[v]) for v in band_set}
        normals = _vertex_normals(verts, faces, set(authored))
        steps = {}
        for v in authored:
            if total_move[v] >= MAX_MOVE_M:
                continue
            disp = [0.0, 0.0, 0.0]
            for e in incident.get(v, ()):  # snapshot distances
                other = e[0] if e[1] == v else e[1]
                d = math.dist(snapshot[v], snapshot[other])
                if d >= floor_m or d <= 1e-9:
                    continue
                scale = (floor_m - d) / (2.0 * d)
                for k in range(3):
                    disp[k] += (snapshot[v][k] - snapshot[other][k]) * scale
            n = normals[v]
            dot = disp[0] * n[0] + disp[1] * n[1] + disp[2] * n[2]
            t = [disp[k] - dot * n[k] for k in range(3)]
            if partner[v] == v:
                t[0] = 0.0  # centerline verts stay on the plane
            ln = math.sqrt(sum(c * c for c in t))
            if ln <= 1e-12:
                continue
            cap = min(PASS_STEP_CAP_M, MAX_MOVE_M - total_move[v])
            if ln > cap:
                t = [c * cap / ln for c in t]
                ln = cap
            steps[v] = (t, ln)
        if not steps:
            break
        for v, (t, ln) in steps.items():
            for k in range(3):
                verts[v][k] += t[k]
            total_move[v] += ln
        for v in mirrored:
            p = partner[v]
            verts[v] = [-verts[p][0], verts[p][1], verts[p][2]]

    # final: mirror once more, then round (sign-symmetric)
    for v in mirrored:
        p = partner[v]
        verts[v] = [-verts[p][0], verts[p][1], verts[p][2]]
    for v in eligible:
        verts[v] = [round(verts[v][0], 6), round(verts[v][1], 6),
                    round(verts[v][2], 6)]
        if partner[v] == v:
            verts[v][0] = 0.0

    after_min = min(edge_len(e) for e in edges) if edges else None
    # count every vertex that actually moved (authored AND mirrored)
    moved = sorted(v for v in eligible if tuple(verts[v]) != initial[v])
    out = dict(body)
    out["verts"] = [list(v) for v in verts]
    report = {
        "version": FACE_ANATOMY_VERSION,
        "floor_m": floor_m,
        "eligible_verts": len(eligible),
        "moved_verts": len(moved),
        "max_move_m": round(max(total_move.values()), 6) if eligible
        else 0.0,
        "band_min_edge_before_m": round(before_min, 6)
        if before_min is not None else None,
        "band_min_edge_after_m": round(after_min, 6)
        if after_min is not None else None,
        "floor_reached": (after_min is not None
                          and after_min >= floor_m - 1e-6),
    }
    return out, report
