"""M1B-S0 deterministic head/face topology audit (pure math, no bpy).

Replaces the canonical head's PROVISIONAL status with hard measurement.
This module MEASURES the m1a-r7 head; it never modifies geometry. The
audit is the instrument for GATE-M1B-HEADPLAN (keep / smallest-r8 /
head-swap) and for ratifying the proposed Factory production standards.

PRE-REGISTRATION CONTRACT
-------------------------
Frozen BEFORE any measurement is consumed to form a verdict:
  * the measurement algorithms in this module,
  * the region definitions (`ZONE_ORDER` + the partition rules),
  * the identity-descriptor definitions (`descriptor_vector`),
  * the probe definitions (face_probes.py),
  * WHAT EVIDENCE each future production standard evaluates
    (`STANDARD_EVIDENCE`).

Deliberately NOT frozen up front: numeric production thresholds.
VRChat publishes no facial topology requirements (no eyelid/lip loop
counts); every numeric threshold this audit proposes is derived from
the measured feature scale (normalized quantities) and is labeled
"FACTORY PRODUCTION STANDARD — PROPOSED" until Gary ratifies it at
GATE-M1B-HEADPLAN. Detection constants below are methodology (how to
FIND a feature), not standards (how to JUDGE it); both are recorded in
the report.

Hash/serialization conventions follow base_data (canonical JSON bytes,
6-decimal rounding of derived positions, math.fsum for centroids).
"""

from __future__ import annotations

import math

from builder.v2 import base_data, mesh_checks

FACE_AUDIT_VERSION = "face-audit-1.2.0"
# 1.1.0 INSTRUMENT CORRECTION (disclosed in the r8 review pack): the
# 1.0.0 nasolabial-flow sampling walked only the FIVE nearest seed
# edges of the 4-20 mm corner-lateral window — three of the five walks
# duplicated the innermost loop, and loops in the outer half of the
# window were never sampled at all. 1.1.0 walks every seed edge in the
# window and counts DISTINCT loops reaching both bands (the ratified
# threshold — >= 2 loops, both bands — is unchanged; the sample now
# honestly covers the window the standard names).
# 1.2.0 INSTRUMENT ROBUSTNESS CORRECTIONS (disclosed in the S3-B
# pack; canonical results BYTE-identical, verified by the pinned
# tests — no threshold changes):
#   * brow transverse loop: 1.1.0 walked only the single edge nearest
#     the target point; under S3-B morphs (the socket assembly or
#     brow moving a few mm) the nearest edge can change to one whose
#     loop hits a pole, misreporting "open". 1.2.0 walks candidate
#     seeds in ascending distance and reports the first CLOSED
#     midline-crossing loop (the neck-ring multi-seed pattern); the
#     canonical head's first seed already closes, so the canonical
#     measurement is unchanged.
#   * oral-cavity entry: the 1.1.0 bag BFS entered ONLY through the
#     >=45-degree seam component, so the whole cavity measurement
#     hinged on two marginal-dihedral gateway verts staying in that
#     component; a sub-degree dihedral shift there (measured under
#     the S3-B mouth_width scale, with the bag geometry itself
#     byte-untouched in y) read as "cavity destroyed". 1.2.0 widens
#     the ENTRY REGION to the component's inboard one-ring
#     (|x| < corner_x, within 10 mm of the seam z — never the outer
#     cheek). On the canonical head the widened entry seeds only
#     existing bag members, so the canonical cavity (171 verts) is
#     byte-identical (pinned).
#   * lip thickness window: the 1.1.0 centerline sampling window was
#     anchored to the NOSE TIP and slid off the inner lip wall under
#     nose-length morphs. 1.2.0 re-anchors it to the measured seam z
#     (the lip's own frame) keeping exactly the interval the 1.1.0
#     window covered on the canonical head, so the canonical sampled
#     set and value (3.516 mm) are byte-identical.

# ---------------------------------------------------------------------------
# Pre-registered DETECTION constants (methodology, not judgment).
# ---------------------------------------------------------------------------
# Neck interface ring: searched as a closed horizontal edge cycle in a
# z-window around the neck_base landmark centroid (the axilla-collar
# ring technique, axis = +Z).
NECK_RING_Z_WINDOW = 0.045       # m, half-window around neck_base z
NECK_RING_MAX_RADIUS = 0.14      # m, max horizontal distance from neck axis
NECK_RING_EDGE_AXIS_DOT = 0.5    # ring edges near-perpendicular to +Z

# Sharp/crease edge detection (dihedral between adjacent face normals).
# 85 deg matches the recorded S1 evidence: the eyelid margins are the
# only >85 deg folds on the canonical body (118 mirror-paired edges).
SHARP_EDGE_DEG = 85.0
# Softer creases (lip seam, nostril rims, ear folds) are detected at a
# lower angle inside their feature search regions only.
CREASE_EDGE_DEG = 25.0

# Ring expansion around a feature is walked while each frontier stays a
# single simple cycle; this caps runaway walks on open regions.
MAX_FEATURE_RINGS = 12

# High-valence pole census threshold: on a quad-dominant mesh the
# regular valence is 4; 3 and 5 are ordinary poles; >= 6 is flagged.
HIGH_VALENCE = 6

# 1.2.0: brow transverse-loop seeding walks candidates in ascending
# distance until one closes across the midline (capped).
BROW_LOOP_SEED_TRIES = 40

# ---------------------------------------------------------------------------
# Basic mesh machinery (deterministic traversal everywhere: indices
# ascending, edges as (min, max) tuples, sorted iteration).
# ---------------------------------------------------------------------------


def edge_list(faces):
    edges = set()
    for f in faces:
        n = len(f)
        for c in range(n):
            a, b = f[c], f[(c + 1) % n]
            edges.add((a, b) if a < b else (b, a))
    return sorted(edges)


def vertex_adjacency(faces):
    adj: dict[int, set] = {}
    for f in faces:
        n = len(f)
        for c in range(n):
            a, b = f[c], f[(c + 1) % n]
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
    return adj


def edge_faces(faces):
    ef: dict[tuple[int, int], list[int]] = {}
    for i, f in enumerate(faces):
        n = len(f)
        for c in range(n):
            a, b = f[c], f[(c + 1) % n]
            key = (a, b) if a < b else (b, a)
            ef.setdefault(key, []).append(i)
    return ef


def edge_dihedrals(verts, faces):
    """{edge: dihedral deg between its two face normals} (interior edges)."""
    normals = [mesh_checks.face_area_normal(verts, f)[1] for f in faces]
    out = {}
    for edge, incident in edge_faces(faces).items():
        if len(incident) == 2:
            a, b = normals[incident[0]], normals[incident[1]]
            d = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))
            out[edge] = math.degrees(math.acos(d))
    return out


def centroid_fsum(verts, indices):
    n = len(indices)
    return (
        math.fsum(verts[i][0] for i in indices) / n,
        math.fsum(verts[i][1] for i in indices) / n,
        math.fsum(verts[i][2] for i in indices) / n,
    )


def _dist(a, b):
    return math.dist(a, b)


def _round6(value):
    return round(value, 6)


class AuditError(RuntimeError):
    """STOP condition: measured structure deviates from the audited
    assumptions; the audit refuses to guess."""


# ---------------------------------------------------------------------------
# Topological edge-loop walking (the audit's core instrument).
#
# On a quad mesh, an edge loop continues through a valence-4 vertex via
# the unique edge that shares NO face with the incoming edge. A vertex
# where that continuation is not unique (a pole) deterministically ends
# the walk. This is a measurement of the mesh's actual loop structure —
# exactly what M1B needs to know about eyes, lips, brows and the neck.
# ---------------------------------------------------------------------------


def vertex_edge_map(faces):
    ve: dict[int, list] = {}
    for e in edge_list(faces):
        ve.setdefault(e[0], []).append(e)
        ve.setdefault(e[1], []).append(e)
    return ve


def _loop_continuation(edge, at_vertex, ve, ef):
    """The unique edge at `at_vertex` sharing no face with `edge`, or
    None (pole / boundary / ambiguity ends the loop)."""
    own = set(ef.get(edge, ()))
    cands = [e for e in ve.get(at_vertex, ())
             if e != edge and not (own & set(ef.get(e, ())))]
    return cands[0] if len(cands) == 1 else None


def walk_edge_loop(start_edge, ve, ef):
    """Walk the full edge loop through `start_edge` in both directions.
    Returns (ordered_verts, closed). Closed loops are normalized to
    start at their smallest vertex and run toward its smaller loop
    neighbour (deterministic orientation)."""
    a, b = start_edge
    seq = [a, b]
    edge, tip = start_edge, b
    closed = False
    while True:
        nxt = _loop_continuation(edge, tip, ve, ef)
        if nxt is None:
            break
        newtip = nxt[0] if nxt[1] == tip else nxt[1]
        if newtip == a:
            closed = True
            break
        if newtip in seq:
            break
        seq.append(newtip)
        edge, tip = nxt, newtip
    if closed:
        s = seq.index(min(seq))
        seq = seq[s:] + seq[:s]
        if len(seq) > 2 and seq[1] > seq[-1]:
            seq = [seq[0]] + list(reversed(seq[1:]))
        return seq, True
    back = []
    edge, tip = start_edge, a
    seen = set(seq)
    while True:
        nxt = _loop_continuation(edge, tip, ve, ef)
        if nxt is None:
            break
        newtip = nxt[0] if nxt[1] == tip else nxt[1]
        if newtip in seen:
            break
        back.append(newtip)
        seen.add(newtip)
        edge, tip = nxt, newtip
    seq = list(reversed(back)) + seq
    if seq[0] > seq[-1]:
        seq = list(reversed(seq))
    return seq, False


def ring_edges_of(ordered_ring):
    n = len(ordered_ring)
    return [tuple(sorted((ordered_ring[i], ordered_ring[(i + 1) % n])))
            for i in range(n)]


def offset_ring(ordered_ring, side_verts: set, ef, faces):
    """The next parallel ring of a closed quad strip, on the side of
    `side_verts`. For ring edge (r_i, r_i+1) pick its adjacent face
    whose off-ring vertices lie in `side_verts`; the next-ring vertex
    paired with r_i is r_i's quad neighbour other than r_i+1.
    Returns (ordered_verts | None, clean)."""
    ring = list(ordered_ring)
    ring_set = set(ring)
    n = len(ring)
    nxt_ring = []
    clean = True
    for i in range(n):
        ra, rb = ring[i], ring[(i + 1) % n]
        e = (ra, rb) if ra < rb else (rb, ra)
        picked = None
        for fi in ef.get(e, ()):
            f = faces[fi]
            outside = [v for v in f if v not in ring_set]
            if outside and all(v in side_verts for v in outside):
                picked = f
                break
        if picked is None or len(picked) != 4:
            clean = False
            nxt_ring.append(None)
            continue
        k = picked.index(ra)
        neighbours = (picked[(k + 1) % 4], picked[(k - 1) % 4])
        partner = neighbours[0] if neighbours[1] == rb else neighbours[1]
        nxt_ring.append(partner)
    if not clean or None in nxt_ring:
        return None, False
    if len(set(nxt_ring)) != n:
        return nxt_ring, False
    for i in range(n):
        va, vb = nxt_ring[i], nxt_ring[(i + 1) % n]
        e = (va, vb) if va < vb else (vb, va)
        if e not in ef:
            return nxt_ring, False
    return nxt_ring, True


def ring_stats(verts, ordered_ring):
    """Centroid, mean/max edge pitch (m) of a ring/path."""
    n = len(ordered_ring)
    pts = [verts[i] for i in ordered_ring]
    lens = [
        _dist(pts[i], pts[(i + 1) % n]) for i in range(n)
    ]
    c = centroid_fsum(verts, ordered_ring)
    return {
        "length": n,
        "centroid": [_round6(x) for x in c],
        "mean_edge_m": _round6(math.fsum(lens) / len(lens)),
        "max_edge_m": _round6(max(lens)),
        "min_edge_m": _round6(min(lens)),
    }


def _closed_cycles(candidates: set, adj: dict[int, set]):
    """Simple closed cycles among `candidates` where every member has
    exactly two candidate neighbours. Deterministic: cycles discovered
    from their smallest vertex, walked toward the smaller neighbour."""
    degree = {v: sorted(n for n in adj.get(v, ()) if n in candidates)
              for v in candidates}
    core = {v for v, ns in degree.items() if len(ns) == 2}
    seen = set()
    cycles = []
    for start in sorted(core):
        if start in seen:
            continue
        cycle = [start]
        seen.add(start)
        prev, cur = None, start
        closed = False
        while True:
            nxt = [n for n in degree[cur] if n in core and n != prev]
            if not nxt:
                break
            step = min(nxt) if prev is None else nxt[0]
            if step == start:
                closed = True
                break
            if step in seen:
                break
            cycle.append(step)
            seen.add(step)
            prev, cur = cur, step
        if closed and len(cycle) >= 6:
            cycles.append(cycle)
    return cycles


# Max z spread a candidate neck loop may have to count as the
# horizontal interface ring (detection constant).
NECK_RING_MAX_Z_SPREAD = 0.09
NECK_RING_SEED_TRIES = 60


def neck_interface_ring(base: dict, landmarks: dict) -> dict:
    """The closed topological edge loop around the neck nearest the
    neck_base landmark centroid: seeds are near-horizontal edges close
    to that centroid, tried in ascending-distance order; the first
    closed, z-flat loop that separates head_top from pelvis wins.
    STOP (AuditError) if none is found."""
    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    neck_c = centroid_fsum(verts, landmarks["sets"]["neck_base"])
    adj = vertex_adjacency(faces)
    ve = vertex_edge_map(faces)
    ef = edge_faces(faces)

    lo, hi = neck_c[2] - NECK_RING_Z_WINDOW, neck_c[2] + NECK_RING_Z_WINDOW
    seeds = []
    for e in edge_list(faces):
        pa, pb = verts[e[0]], verts[e[1]]
        mz = (pa[2] + pb[2]) / 2.0
        if not (lo < mz < hi):
            continue
        mx, my = (pa[0] + pb[0]) / 2.0, (pa[1] + pb[1]) / 2.0
        r = math.hypot(mx - neck_c[0], my - neck_c[1])
        if r > NECK_RING_MAX_RADIUS:
            continue
        d = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
        dn = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) or 1.0
        if abs(d[2] / dn) > NECK_RING_EDGE_AXIS_DOT:
            continue
        seeds.append((_round6(math.dist((mx, my, mz), neck_c)), e))
    seeds.sort()

    head_seed = landmarks["sets"]["head_top"][0]
    body_seed = landmarks["sets"]["pelvis"][0]
    for _, seed in seeds[:NECK_RING_SEED_TRIES]:
        ring, closed = walk_edge_loop(seed, ve, ef)
        if not closed:
            continue
        zs = [verts[i][2] for i in ring]
        if max(zs) - min(zs) > NECK_RING_MAX_Z_SPREAD:
            continue
        comp = _component_without(adj, set(ring), head_seed)
        if body_seed in comp or head_seed in set(ring):
            continue
        ring_c = centroid_fsum(verts, ring)
        return {
            "ring": sorted(ring),
            "ring_ordered": ring,
            "length": len(ring),
            "z": _round6(ring_c[2]),
            "z_spread": _round6(max(zs) - min(zs)),
            "centroid": [_round6(c) for c in ring_c],
            "seed_edge": list(seed),
            "head_component": comp,
        }
    raise AuditError("no closed separating neck loop found near neck_base")


def _component_without(adj, blocked: set, seed: int) -> set:
    comp = {seed}
    frontier = [seed]
    while frontier:
        nxt = []
        for v in frontier:
            for n in adj.get(v, ()):
                if n in blocked or n in comp:
                    continue
                comp.add(n)
                nxt.append(n)
        frontier = nxt
    return comp


def head_region(base: dict, landmarks: dict) -> dict:
    """Neck interface ring + head ROI (head component + the ring) with
    the head's share of the frozen r7 budget."""
    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    ring = neck_interface_ring(base, landmarks)
    head_verts = set(ring["head_component"]) | set(ring["ring"])
    head_faces = [i for i, f in enumerate(faces)
                  if all(v in head_verts for v in f)]
    tri_faces = [i for i in head_faces if len(faces[i]) == 3]
    quad_faces = [i for i in head_faces if len(faces[i]) == 4]
    triangles = len(quad_faces) * 2 + len(tri_faces)
    zs = [verts[i][2] for i in head_verts]
    return {
        "neck_interface": {k: ring[k] for k in
                           ("ring", "length", "z", "centroid")},
        "head_verts": sorted(head_verts),
        "head_faces": head_faces,
        "vert_count": len(head_verts),
        "face_count": len(head_faces),
        "quad_count": len(quad_faces),
        "tri_face_count": len(tri_faces),
        "triangle_count": triangles,
        "share_of_body_triangles": _round6(
            triangles / base_data.EXPECTED_TRIANGLES),
        "z_range": [_round6(min(zs)), _round6(max(zs))],
    }


# ---------------------------------------------------------------------------
# Sharp/crease edge sets, poles, triangles, anchors
# ---------------------------------------------------------------------------


def sharp_edge_paths(verts, faces, min_deg, within: set | None = None):
    """Connected paths/cycles of edges with dihedral >= min_deg,
    optionally restricted to a vertex set. Returns a list of components
    sorted by size desc then smallest vertex, each as
    {verts, edges, closed}."""
    dih = edge_dihedrals(verts, faces)
    picked = [e for e, d in sorted(dih.items())
              if d >= min_deg
              and (within is None or (e[0] in within and e[1] in within))]
    adj: dict[int, set] = {}
    for a, b in picked:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    seen = set()
    comps = []
    for start in sorted(adj):
        if start in seen:
            continue
        comp = {start}
        frontier = [start]
        while frontier:
            nxt = []
            for v in frontier:
                for n in adj[v]:
                    if n not in comp:
                        comp.add(n)
                        nxt.append(n)
            frontier = nxt
        seen |= comp
        comp_edges = [e for e in picked if e[0] in comp]
        degs = {v: len([n for n in adj[v] if n in comp]) for v in comp}
        closed = all(d == 2 for d in degs.values())
        comps.append({
            "verts": sorted(comp),
            "edges": comp_edges,
            "closed": closed,
        })
    comps.sort(key=lambda c: (-len(c["verts"]), c["verts"][0]))
    return comps


def order_cycle(vert_set, adj):
    """Order a set of verts forming a simple cycle; None if not one."""
    vs = set(vert_set)
    nbr = {v: sorted(n for n in adj.get(v, ()) if n in vs) for v in vs}
    if any(len(ns) != 2 for ns in nbr.values()):
        return None
    start = min(vs)
    seq = [start]
    prev, cur = None, start
    while True:
        a, b = nbr[cur]
        nxt = a if a != prev else b
        if nxt == start:
            break
        seq.append(nxt)
        prev, cur = cur, nxt
        if len(seq) > len(vs):
            return None
    if len(seq) != len(vs):
        return None
    if len(seq) > 2 and seq[1] > seq[-1]:
        seq = [seq[0]] + list(reversed(seq[1:]))
    return seq


def pole_census(faces, within: set | None = None):
    """Vertex face-valence census. Returns {valence: count} plus the
    flagged >= HIGH_VALENCE and ==3 pole vertex lists."""
    valence: dict[int, int] = {}
    for f in faces:
        for v in f:
            valence[v] = valence.get(v, 0) + 1
    if within is not None:
        valence = {v: k for v, k in valence.items() if v in within}
    hist: dict[int, int] = {}
    for v, k in valence.items():
        hist[k] = hist.get(k, 0) + 1
    high = sorted(v for v, k in valence.items() if k >= HIGH_VALENCE)
    three = sorted(v for v, k in valence.items() if k == 3)
    five = sorted(v for v, k in valence.items() if k == 5)
    return {"histogram": {str(k): hist[k] for k in sorted(hist)},
            "high_poles": high, "poles3": three, "poles5": five,
            "valence": valence}


def triangle_faces(faces, head_faces=None):
    ids = [i for i, f in enumerate(faces) if len(f) == 3]
    if head_faces is not None:
        hf = set(head_faces)
        ids = [i for i in ids if i in hf]
    return ids


def head_anchors(base: dict, landmarks: dict, head_verts: set) -> dict:
    """Deterministic geometric anchors on the head (indices + points).
    Character faces -Y; +X is the character's left. Seam-dependent
    anchors (menton, subnasale, glabella) are refined in audit()."""
    verts = [tuple(v) for v in base["verts"]]
    hv = sorted(head_verts)
    eye_l = centroid_fsum(verts, landmarks["sets"]["eye_socket.L"])
    eye_r = centroid_fsum(verts, landmarks["sets"]["eye_socket.R"])
    top = centroid_fsum(verts, landmarks["sets"]["head_top"])
    eye_z = (eye_l[2] + eye_r[2]) / 2.0

    # nose tip: the frontmost (-Y) head vertex below eye level and
    # above eye_z - 60 mm, near the centerline.
    nose_band = [i for i in hv
                 if eye_z - 0.06 < verts[i][2] < eye_z
                 and abs(verts[i][0]) < 0.02]
    nose_tip = min(nose_band, key=lambda i: (verts[i][1], i))

    xs = [verts[i][0] for i in hv]
    ys = [verts[i][1] for i in hv]
    zs = [verts[i][2] for i in hv]
    return {
        "eye_center_l": [_round6(c) for c in eye_l],
        "eye_center_r": [_round6(c) for c in eye_r],
        "head_top": [_round6(c) for c in top],
        "eye_z": _round6(eye_z),
        "nose_tip": nose_tip,
        "nose_tip_p": [_round6(c) for c in verts[nose_tip]],
        "head_width_m": _round6(max(xs) - min(xs)),
        "head_depth_m": _round6(max(ys) - min(ys)),
        "head_top_z": _round6(max(zs)),
    }


# ---------------------------------------------------------------------------
# Concentric ring expansion (eyes, chin pad, brows)
# ---------------------------------------------------------------------------


def expand_rings(verts, ring0, side_component, ef, faces,
                 max_rings=MAX_FEATURE_RINGS):
    """Expand parallel rings from closed ring0 into side_component.
    Ring pairing is positional (offset_ring keeps vertex pairing), so
    per-station chain arcs are exact. Returns ring dicts + chain data."""
    rings = [list(ring0)]
    used = set(ring0)
    side = set(side_component)
    table = []
    while len(rings) <= max_rings:
        cur = rings[-1]
        nxt, clean = offset_ring(cur, side - used, ef, faces)
        if not clean or nxt is None:
            break
        pitches = [_dist(verts[cur[i]], verts[nxt[i]]) for i in range(len(cur))]
        table.append({
            "ring": len(rings),
            "stats": ring_stats(verts, nxt),
            "mean_pitch_m": _round6(math.fsum(pitches) / len(pitches)),
            "max_pitch_m": _round6(max(pitches)),
        })
        used |= set(nxt)
        rings.append(nxt)
    return rings, table


def _ring_plane(verts, ordered_ring):
    """Newell normal + centroid of a closed ring, normal oriented
    toward the character's front (-Y half-space)."""
    pts = [verts[i] for i in ordered_ring]
    c = centroid_fsum(verts, ordered_ring)
    nx = ny = nz = 0.0
    n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        nx += (a[1] - b[1]) * (a[2] + b[2])
        ny += (a[2] - b[2]) * (a[0] + b[0])
        nz += (a[0] - b[0]) * (a[1] + b[1])
    ln = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
    nrm = (nx / ln, ny / ln, nz / ln)
    if nrm[1] > 0.0:
        nrm = (-nrm[0], -nrm[1], -nrm[2])
    return c, nrm


def eye_measurements(base: dict, landmarks: dict, head: dict) -> dict:
    """Socket-opening rings (the sharp lid-margin cycles), concentric
    lid-ring expansion, upper/lower station counts, socket fill census,
    provisional gaze axes."""
    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    hv = set(head["head_verts"])
    adj = vertex_adjacency(faces)
    ve = vertex_edge_map(faces)
    ef = edge_faces(faces)
    an = head_anchors(base, landmarks, hv)

    out = {}
    for side, cen_key in ((".L", "eye_center_l"), (".R", "eye_center_r")):
        cen = an[cen_key]
        zone = {i for i in hv if _dist(verts[i], cen) < 0.055}
        comps = sharp_edge_paths(verts, faces, SHARP_EDGE_DEG, zone)
        # The canonical head's eye is a HOLLOW SOCKET: the strongest
        # closed sharp cycle is the pocket's deep bottom cap; the
        # concentric ring expansion from it covers the socket walls AND
        # the lids in one clean walk (measured, see the audit report).
        ring_comp = next((c for c in comps if c["closed"]), None)
        if ring_comp is None:
            raise AuditError(f"no closed socket-cap ring found for eye{side}")
        cap = order_cycle(ring_comp["verts"], adj)
        if cap is None:
            raise AuditError(f"socket cap ring{side} is not a simple cycle")
        cap_c = centroid_fsum(verts, cap)

        # side components around the cap: cap disc (small) vs the rest
        neighbours = set()
        for v in cap:
            neighbours |= set(adj[v])
        neighbours -= set(cap)
        comps_adj = []
        seen = set()
        for v in sorted(neighbours):
            if v in seen:
                continue
            comp = _component_without(adj, set(cap), v)
            seen |= comp
            comps_adj.append(comp)
        comps_adj.sort(key=len)
        outward = comps_adj[-1]

        rings, table = expand_rings(verts, cap, outward, ef, faces)
        # classify rings by depth AND by fold strength: the free lid
        # margin is the ring whose own edges carry the maximum
        # dihedral (the recorded ~180-degree eyelid folds); rings
        # inside it are socket/lid-pocket interior, rings outside are
        # the visible lid surface.
        dih = edge_dihedrals(verts, faces)
        ring_class = []
        for k, ring in enumerate(rings):
            my = math.fsum(verts[v][1] for v in ring) / len(ring)
            ring_d = [dih.get(e, 0.0) for e in ring_edges_of(ring)]
            ring_class.append({
                "ring": k,
                "mean_y": _round6(my),
                "max_dihedral_deg": _round6(max(ring_d)),
                "mean_dihedral_deg": _round6(
                    math.fsum(ring_d) / len(ring_d)),
            })
        aperture_idx = max(range(1, len(rings)),
                           key=lambda k: ring_class[k]["max_dihedral_deg"])
        for rc_row in ring_class:
            rc_row["interior"] = rc_row["ring"] < aperture_idx
        if aperture_idx == 0:
            raise AuditError(f"eye{side}: aperture ring not identified")
        aperture = rings[aperture_idx]
        ap_c, normal = _ring_plane(verts, aperture)
        width = (max(verts[v][0] for v in aperture)
                 - min(verts[v][0] for v in aperture))
        height = (max(verts[v][2] for v in aperture)
                  - min(verts[v][2] for v in aperture))
        upper = [v for v in aperture if verts[v][2] > ap_c[2]]
        lid_rings = len(rings) - 1 - aperture_idx

        # gaze axis: socket cap centroid -> aperture centroid
        gaze = tuple(ap_c[i] - cap_c[i] for i in range(3))
        gl = math.sqrt(sum(c * c for c in gaze)) or 1.0
        gaze = tuple(c / gl for c in gaze)

        interior_verts = {v for k, ring in enumerate(rings)
                          for v in ring if ring_class[k]["interior"]}
        cap_disc = comps_adj[0]
        socket_depth = cap_c[1] - ap_c[1]

        out["eye" + side] = {
            "socket_cap_ring": cap,
            "socket_cap_center": [_round6(c) for c in cap_c],
            "socket_depth_m": _round6(socket_depth),
            "socket_interior_verts": len(interior_verts) + len(cap_disc)
            + len(cap),
            "aperture_ring_index": aperture_idx,
            "aperture_ring": aperture,
            "aperture_center": [_round6(c) for c in ap_c],
            "aperture_width_m": _round6(width),
            "aperture_height_m": _round6(height),
            "aperture_stations": len(aperture),
            "upper_lid_margin_stations": len(upper),
            "lower_lid_margin_stations": len(aperture) - len(upper),
            "gaze_axis": [_round6(c) for c in gaze],
            "normal": [_round6(c) for c in normal],
            "concentric_clean_rings_total": len(rings) - 1,
            "lid_rings_outside_aperture": lid_rings,
            "ring_table": table,
            "ring_classification": ring_class,
        }
    return out


# ---------------------------------------------------------------------------
# Mouth / lips
# ---------------------------------------------------------------------------

# Mouth detection region: a box below the nose tip, in front of the
# skull, straddling the centerline (detection constants).
MOUTH_BOX_DZ = (-0.055, -0.020)   # z window relative to nose tip
MOUTH_BOX_X = 0.055
MOUTH_SEAM_DEG = 45.0             # margin LINES are strong creases
MOUTH_INTERIOR_Y_OFF = 0.012      # behind the margin-line mean depth


def mouth_measurements(base: dict, landmarks: dict, head: dict) -> dict:
    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    hv = set(head["head_verts"])
    adj = vertex_adjacency(faces)
    an = head_anchors(base, landmarks, hv)
    tip = verts[an["nose_tip"]]

    zone = {i for i in hv
            if tip[2] + MOUTH_BOX_DZ[0] < verts[i][2] < tip[2] + MOUTH_BOX_DZ[1]
            and abs(verts[i][0]) < MOUTH_BOX_X and verts[i][1] < -0.06}
    comps = sharp_edge_paths(verts, faces, MOUTH_SEAM_DEG, zone)
    if not comps:
        raise AuditError("no lip-seam crease structure found in mouth zone")
    seam = comps[0]
    sv = set(seam["verts"])
    deg = {v: len([n for n in adj[v] if n in sv]) for v in sv}
    junctions = sorted(v for v, d in deg.items() if d >= 3)
    chain_verts = sv - set(junctions)

    # decompose into open chains (junctions removed)
    chains = []
    seen = set()
    for start in sorted(chain_verts):
        if start in seen:
            continue
        comp = set()
        frontier = [start]
        comp.add(start)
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
    top2.sort(key=lambda c: -centroid_fsum(verts, c)[2])  # upper first

    def chain_stats(c):
        xs = [verts[i][0] for i in c]
        zsl = [verts[i][2] for i in c]
        ysl = [verts[i][1] for i in c]
        return {
            "stations": len(c),
            "x_extent_m": _round6(max(xs) - min(xs)),
            "z_mean": _round6(math.fsum(zsl) / len(zsl)),
            "y_mean": _round6(math.fsum(ysl) / len(ysl)),
        }

    upper_m, lower_m = (chain_stats(c) for c in top2)
    seam_y = (upper_m["y_mean"] + lower_m["y_mean"]) / 2.0
    seam_z = (upper_m["z_mean"] + lower_m["z_mean"]) / 2.0

    corner_x = max(abs(verts[v][0]) for v in sv)
    corners = sorted(
        (v for v in sv if abs(abs(verts[v][0]) - corner_x) < 0.004),
        key=lambda v: verts[v][0])
    mouth_width = 2.0 * corner_x

    # interior (oral cavity): the mouth bag is a blind sack whose only
    # graph connection to the outer skin runs through the lips, so a
    # BFS from the seam RESTRICTED to verts behind the seam depth
    # yields exactly the bag (throat/neck skin is only reachable via
    # paths that dip in front of the threshold).
    thr = seam_y + MOUTH_INTERIOR_Y_OFF
    bag = set()
    # 1.2.0: the entry region is the seam component PLUS its inboard
    # one-ring (|x| < corner_x and within 10 mm of the seam z — never
    # the outer cheek). 1.1.0 entered only through the component
    # itself, so the whole cavity measurement hinged on two
    # marginal-dihedral gateway verts staying above the 45-degree
    # detector. On the canonical head the widened entry seeds only
    # existing bag members, so the canonical measurement is
    # byte-identical (pinned).
    entry = set(sv)
    for v in sorted(sv):
        for n in adj[v]:
            if (abs(verts[n][0]) < corner_x
                    and abs(verts[n][2] - seam_z) < 0.010):
                entry.add(n)
    frontier = sorted(
        {n for v in sorted(entry) for n in adj[v]
         if verts[n][1] > thr}
        | {v for v in entry if verts[v][1] > thr})
    bag.update(frontier)
    while frontier:
        nxt = []
        for v in frontier:
            for n in adj[v]:
                if n in bag or verts[n][1] <= thr:
                    continue
                bag.add(n)
                nxt.append(n)
        frontier = nxt
    bag = sorted(bag)
    bag_depth = (max(verts[i][1] for i in bag) - seam_y) if bag else 0.0
    bag_z = ([min(verts[i][2] for i in bag), max(verts[i][2] for i in bag)]
             if bag else [0.0, 0.0])
    bag_x = (max(abs(verts[i][0]) for i in bag) if bag else 0.0)

    # lip thickness: outer lip surface vs the inner lip wall (the
    # roll between the seam and the cavity threshold). 1.2.0: the
    # sampling region anchors to the MEASURED MARGIN CHAINS instead
    # of a nose-tip-relative centerline window — the 1.1.0 window
    # slid off the inner wall under nose-length morphs and held a
    # single inner station at |x| < 4 mm, so near-boundary noise
    # read as "lip destroyed" while the lip was untouched. Sampling
    # within 10 mm of a chain vert, off-corner (the commissures thin
    # to zero by anatomy), classified relative to the measured seam
    # depth exactly as before.
    bag_set = set(bag)
    chain_pts = [verts[v] for v in sorted(set(top2[0]) | set(top2[1]))]
    off_corner_x = corner_x - 0.008
    near_chain = [
        i for i in hv
        if abs(verts[i][0]) < off_corner_x
        and abs(verts[i][2] - seam_z) < 0.020
        and min(_dist(verts[i], p) for p in chain_pts) < 0.010]
    # the roll CURL band (within 4 mm behind the seam depth) belongs
    # to neither sheet: classifying it as "inner" made adjacent verts
    # on the curling surface read as a 0.4 mm "thickness"
    outer = [i for i in near_chain if verts[i][1] <= seam_y]
    inner = [i for i in near_chain
             if seam_y + 0.004 < verts[i][1] < seam_y + 0.030]
    thickness = []
    for o in outer:
        near = [i for i in inner if abs(verts[i][2] - verts[o][2]) < 0.005]
        if near:
            thickness.append(min(verts[i][1] for i in near) - verts[o][1])
    lip_thickness = min(thickness) if thickness else None

    # menton (chin bottom): lowest frontal centerline vertex below the
    # seam on the outer skin (the chin underside curves back, so the
    # frontal test allows up to 40 mm behind the seam depth)
    chin_band = [i for i in hv if abs(verts[i][0]) < 0.008
                 and verts[i][2] < seam_z - 0.01
                 and verts[i][1] < seam_y + 0.040
                 and i not in bag_set]
    menton = min(chin_band, key=lambda i: (verts[i][2], i))

    # corner pole census: poles within 12 mm of each corner
    pc = pole_census(faces, hv)
    corner_pts = [verts[corners[0]], verts[corners[-1]]] if corners else []
    corner_poles = []
    for cp in corner_pts:
        near3 = [v for v in pc["poles3"] if _dist(verts[v], cp) < 0.012]
        near5 = [v for v in pc["poles5"] if _dist(verts[v], cp) < 0.012]
        corner_poles.append({"poles3": near3, "poles5": near5})

    return {
        "seam_component_verts": len(sv),
        "junction_verts": junctions,
        "upper_margin": upper_m,
        "lower_margin": lower_m,
        "margin_gap_z_m": _round6(upper_m["z_mean"] - lower_m["z_mean"]),
        "mouth_width_m": _round6(mouth_width),
        "corners": [corners[0], corners[-1]] if corners else [],
        "corner_poles": corner_poles,
        "seam_y": _round6(seam_y),
        "seam_z": _round6(seam_z),
        "oral_cavity_verts": bag,
        "oral_cavity_vert_count": len(bag),
        "oral_cavity_depth_m": _round6(bag_depth),
        "oral_cavity_z_range": [_round6(z) for z in bag_z],
        "oral_cavity_halfwidth_m": _round6(bag_x),
        "lip_thickness_center_m": (_round6(lip_thickness)
                                   if lip_thickness is not None else None),
        "menton": menton,
        "menton_p": [_round6(c) for c in verts[menton]],
        "chains_found": [len(c) for c in chains[:6]],
    }


# ---------------------------------------------------------------------------
# Vertical loop tracing (lid/brow flow, nasolabial flow)
# ---------------------------------------------------------------------------


def outward_spoke(vertex, ring_set, interior_set, ve, ef):
    """At a ring vertex of valence 4, the edge that is neither a ring
    edge nor the interior spoke. None when the local structure is not
    the clean quad case."""
    edges = ve.get(vertex, ())
    if len(edges) != 4:
        return None
    cands = []
    for e in edges:
        other = e[0] if e[1] == vertex else e[1]
        if other in ring_set or other in interior_set:
            continue
        cands.append(e)
    return cands[0] if len(cands) == 1 else None


def trace_loop_from(edge, from_vertex, ve, ef, max_steps=60):
    """Follow the edge loop starting at `edge` away from `from_vertex`;
    stops at a pole (no unique continuation). Returns the ordered
    vertex chain (excluding from_vertex)."""
    chain = []
    tip = edge[0] if edge[1] == from_vertex else edge[1]
    chain.append(tip)
    cur = edge
    for _ in range(max_steps):
        nxt = _loop_continuation(cur, tip, ve, ef)
        if nxt is None:
            break
        newtip = nxt[0] if nxt[1] == tip else nxt[1]
        if newtip in chain or newtip == from_vertex:
            break
        chain.append(newtip)
        cur, tip = nxt, newtip
    return chain


# ---------------------------------------------------------------------------
# Nose / nostrils
# ---------------------------------------------------------------------------

NOSE_ZONE_RADIUS = 0.038
NOSTRIL_NORMAL_NZ = -0.35


def nose_measurements(base: dict, landmarks: dict, head: dict) -> dict:
    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    hv = set(head["head_verts"])
    an = head_anchors(base, landmarks, hv)
    tip = verts[an["nose_tip"]]

    zone = {i for i in hv if _dist(verts[i], tip) < NOSE_ZONE_RADIUS}
    # nostril underside: down-facing faces in the zone
    under = []
    for fi, f in enumerate(faces):
        if all(v in zone for v in f):
            _, n = mesh_checks.face_area_normal(verts, f)
            if n[2] < NOSTRIL_NORMAL_NZ:
                under.append(fi)
    under_l = [fi for fi in under
               if centroid_fsum(verts, faces[fi])[0] > 0.004]
    under_r = [fi for fi in under
               if centroid_fsum(verts, faces[fi])[0] < -0.004]
    under_verts = sorted({v for fi in under for v in faces[fi]})
    penetration = 0.0
    if under_verts:
        penetration = (max(verts[v][2] for v in under_verts)
                       - min(verts[v][2] for v in under_verts))

    # crease structure (alar folds, nostril rims)
    comps = sharp_edge_paths(verts, faces, CREASE_EDGE_DEG, zone)
    crease_sizes = [len(c["verts"]) for c in comps[:6]]

    # glabella: frontmost centerline vertex in the band ABOVE eye level
    # (the brow ridge, not the nasal bridge)
    glabella_band = [i for i in hv if abs(verts[i][0]) < 0.004
                     and an["eye_z"] + 0.008 < verts[i][2]
                     < an["eye_z"] + 0.028]
    glabella = min(glabella_band, key=lambda i: (verts[i][1], i))
    bridge = [i for i in hv if abs(verts[i][0]) < 0.004
              and tip[2] < verts[i][2] < verts[glabella][2]
              and verts[i][1] < -0.12]
    bridge = sorted(bridge, key=lambda i: verts[i][2])
    pitches = [_dist(verts[bridge[k]], verts[bridge[k + 1]])
               for k in range(len(bridge) - 1)]
    pc = pole_census(faces, zone)
    return {
        "zone_verts": len(zone),
        "nostril_under_faces_l": len(under_l),
        "nostril_under_faces_r": len(under_r),
        "nostril_penetration_m": _round6(penetration),
        "crease_component_sizes": crease_sizes,
        "glabella": glabella,
        "glabella_p": [_round6(c) for c in verts[glabella]],
        "bridge_stations": len(bridge),
        "bridge_mean_pitch_m": _round6(
            math.fsum(pitches) / len(pitches)) if pitches else None,
        "poles3": len(pc["poles3"]),
        "poles5": len(pc["poles5"]),
        "high_poles": pc["high_poles"],
        "nose_width_m": _round6(
            (max(verts[v][0] for v in under_verts)
             - min(verts[v][0] for v in under_verts))
            if under_verts else 0.0),
    }


# ---------------------------------------------------------------------------
# Ears
# ---------------------------------------------------------------------------

EAR_MIN_ABS_X = 0.055
EAR_RING_SEED_TRIES = 80
EAR_RING_MAX_LEN = 80
EAR_ZONE_RADIUS = 0.055


def ear_measurements(base: dict, landmarks: dict, head: dict) -> dict:
    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    hv = set(head["head_verts"])
    adj = vertex_adjacency(faces)
    ve = vertex_edge_map(faces)
    ef = edge_faces(faces)
    head_seed = landmarks["sets"]["head_top"][0]

    out = {}
    for side, sgn in ((".L", 1.0), (".R", -1.0)):
        side_verts = [i for i in hv if verts[i][0] * sgn > EAR_MIN_ABS_X]
        if not side_verts:
            raise AuditError(f"no ear-side verts found ({side})")
        ear_tip = max(side_verts, key=lambda i: (verts[i][0] * sgn, -i))
        tip_p = verts[ear_tip]
        zone = {i for i in hv if _dist(verts[i], tip_p) < EAR_ZONE_RADIUS}

        # attachment ring: closed loop, entirely in the zone, whose
        # removal separates the ear tip from head_top
        target = (tip_p[0] - sgn * 0.018, tip_p[1], tip_p[2])
        seeds = []
        for e in edge_list(faces):
            if e[0] not in zone or e[1] not in zone:
                continue
            m = tuple((verts[e[0]][k] + verts[e[1]][k]) / 2 for k in range(3))
            seeds.append((_round6(_dist(m, target)), e))
        seeds.sort()
        ring = None
        for _, seed in seeds[:EAR_RING_SEED_TRIES]:
            loop, closed = walk_edge_loop(seed, ve, ef)
            if not closed or len(loop) > EAR_RING_MAX_LEN:
                continue
            if not all(v in zone for v in loop):
                continue
            if ear_tip in loop:
                continue
            comp = _component_without(adj, set(loop), ear_tip)
            if head_seed in comp:
                continue
            ring = loop
            ear_comp = comp
            break
        crease = sharp_edge_paths(verts, faces, CREASE_EDGE_DEG, zone)
        pc = pole_census(faces, zone)
        entry = {
            "ear_tip": ear_tip,
            "ear_tip_p": [_round6(c) for c in tip_p],
            "zone_verts": len(zone),
            "crease_component_sizes": [len(c["verts"]) for c in crease[:4]],
            "poles3_in_zone": len(pc["poles3"]),
            "poles5_in_zone": len(pc["poles5"]),
            "high_poles": pc["high_poles"],
            "attachment_ring_found": ring is not None,
        }
        if ring is not None:
            entry.update({
                "attachment_ring": ring,
                "attachment_ring_stats": ring_stats(verts, ring),
                "ear_component_verts": len(ear_comp),
                "ear_component_triangles": sum(
                    2 if len(f) == 4 else 1 for f in faces
                    if all(v in ear_comp for v in f)),
            })
        out["ear" + side] = entry
    return out


# ---------------------------------------------------------------------------
# Brow flow, nasolabial flow, jaw/chin
# ---------------------------------------------------------------------------


def brow_measurements(base, landmarks, head, eyes) -> dict:
    """Vertical lid->brow loop traces from every upper aperture
    station, plus the transverse brow loop continuity."""
    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    hv = set(head["head_verts"])
    ve = vertex_edge_map(faces)
    ef = edge_faces(faces)
    an = head_anchors(base, landmarks, hv)

    adj = vertex_adjacency(faces)
    out = {}
    for side in (".L", ".R"):
        e = eyes["eye" + side]
        aperture = e["aperture_ring"]
        ring_set = set(aperture)
        # the interior spoke at a margin vertex heads toward the socket
        # cap; identify it by proximity to the cap center
        cap_c = e["socket_cap_center"]
        traces = []
        upper = [v for v in aperture
                 if verts[v][2] > e["aperture_center"][2]]
        cen0 = e["aperture_center"]
        half_w = e["aperture_width_m"] / 4.0
        for v in sorted(upper):
            interior_set = {n for n in adj[v]
                            if _dist(verts[n], cap_c)
                            < _dist(verts[v], cap_c)}
            central = abs(verts[v][0] - cen0[0]) <= half_w
            spoke = outward_spoke(v, ring_set, interior_set, ve, ef)
            if spoke is None:
                traces.append({"station": v, "central": central,
                               "stations_up": 0, "in_band_stations": 0,
                               "mean_pitch_m": None})
                continue
            chain = trace_loop_from(spoke, v, ve, ef)
            # stations within the lid band: cumulative chain distance
            # from the margin (1.5 x aperture height)
            band = 1.5 * e["aperture_height_m"]
            cum = 0.0
            prev = v
            in_band = 0
            for c in chain:
                cum += _dist(verts[prev], verts[c])
                prev = c
                if cum <= band:
                    in_band += 1
                else:
                    break
            up = [c for c in chain if verts[c][2] > verts[v][2] - 0.002]
            pitches = ([_dist(verts[v], verts[chain[0]])]
                       + [_dist(verts[chain[k]], verts[chain[k + 1]])
                          for k in range(len(chain) - 1)])
            traces.append({
                "station": v,
                "central": central,
                "stations_up": len(up),
                "in_band_stations": in_band,
                "chain_end_z": _round6(verts[chain[-1]][2]) if chain else None,
                "mean_pitch_m": _round6(
                    math.fsum(pitches) / len(pitches)) if pitches else None,
            })
        # transverse brow loop: horizontal edge nearest the point 35 mm
        # above the eye center on the face surface
        cen = e["aperture_center"]
        target = (cen[0], cen[1], cen[2] + 0.035)
        cands = []
        for edge in edge_list(faces):
            if edge[0] not in hv or edge[1] not in hv:
                continue
            pa, pb = verts[edge[0]], verts[edge[1]]
            d = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
            dn = math.sqrt(sum(c * c for c in d)) or 1.0
            if abs(d[2] / dn) > 0.5:
                continue
            m = tuple((pa[k] + pb[k]) / 2 for k in range(3))
            cands.append((_dist(m, target), edge))
        cands.sort()
        # 1.2.0: walk seeds in ascending distance until a CLOSED
        # midline-crossing loop is found (single-seed detection was
        # morph-fragile; the canonical first seed already closes)
        brow_loop, closed = walk_edge_loop(cands[0][1], ve, ef)
        for _, seed in cands[:BROW_LOOP_SEED_TRIES]:
            loop_try, closed_try = walk_edge_loop(seed, ve, ef)
            xs_try = [verts[v][0] for v in loop_try]
            if closed_try and min(xs_try) < 0.0 < max(xs_try):
                brow_loop, closed = loop_try, closed_try
                break
        xs = [verts[v][0] for v in brow_loop]
        out["brow" + side] = {
            "vertical_traces": traces,
            "min_stations_up": min(t["stations_up"] for t in traces),
            "median_stations_up": sorted(
                t["stations_up"] for t in traces)[len(traces) // 2],
            "transverse_loop_len": len(brow_loop),
            "transverse_loop_closed": closed,
            "transverse_crosses_midline": min(xs) < 0.0 < max(xs),
        }
    return out


def nasolabial_jaw_measurements(base, landmarks, head, mouth, ears) -> dict:
    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    hv = set(head["head_verts"])
    adj = vertex_adjacency(faces)
    ve = vertex_edge_map(faces)
    ef = edge_faces(faces)
    pc = pole_census(faces, hv)
    menton = mouth["menton"]

    out = {}
    for side, sgn, corner in ((".L", 1.0, mouth["corners"][-1]),
                              (".R", -1.0, mouth["corners"][0])):
        cp = verts[corner]
        # nasolabial band: poles between the alar base and the jawline
        band = {i for i in hv
                if 0.008 < verts[i][0] * sgn < 0.052
                and cp[2] - 0.045 < verts[i][2] < cp[2] + 0.045
                and verts[i][1] < -0.10}
        poles3 = [v for v in pc["poles3"] if v in band]
        poles5 = [v for v in pc["poles5"] if v in band]
        tris = [fi for fi, f in enumerate(faces) if len(f) == 3
                and all(v in band for v in f)]

        # flow traces: vertical loops through the band lateral of the
        # corner, seeded on near-vertical edges beside the corner
        seeds = []
        for e in edge_list(faces):
            if e[0] not in band or e[1] not in band:
                continue
            pa, pb = verts[e[0]], verts[e[1]]
            d = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
            dn = math.sqrt(sum(c * c for c in d)) or 1.0
            if abs(d[2] / dn) < 0.6:
                continue
            m = tuple((pa[k] + pb[k]) / 2 for k in range(3))
            lateral = (m[0] - cp[0]) * sgn
            if not (0.004 < lateral < 0.020):
                continue
            seeds.append((_round6(_dist(m, cp)), e))
        seeds.sort()
        flows = []
        seam_z = mouth["seam_z"]
        corner_x = mouth["mouth_width_m"] / 2.0
        # 1.1.0: walk EVERY window seed; report DISTINCT loops
        seen_loops = set()
        for _, seed in seeds:
            loop, closed = walk_edge_loop(seed, ve, ef)
            key = (min(loop), len(loop), closed)
            if key in seen_loops:
                continue
            seen_loops.add(key)
            zs = [verts[v][2] for v in loop]
            xs_ = [abs(verts[v][0]) for v in loop]
            flows.append({
                "len": len(loop), "closed": closed,
                "z_min": _round6(min(zs)), "z_max": _round6(max(zs)),
                # alar band: above the seam by 25 mm (beside the nose
                # wing); jaw band: below the seam by 20 mm (the chin
                # crease line)
                "reaches_jaw_band": min(zs) < seam_z - 0.020,
                "reaches_alar_band": max(zs) > seam_z + 0.025,
                # perioral: closed, straddles the seam, stays in the
                # mouth region laterally
                "perioral": (closed and min(zs) < seam_z < max(zs)
                             and max(xs_) < corner_x + 0.020),
            })
            if len(flows) >= 12:
                break

        # mandible path: ear attachment ring bottom -> menton (Dijkstra)
        ear = ears["ear" + side]
        if ear["attachment_ring_found"]:
            start = min(ear["attachment_ring"],
                        key=lambda v: (verts[v][2], v))
        else:
            start = ear["ear_tip"]
        path = _shortest_path(verts, adj, hv, start, menton)
        pitches = [_dist(verts[path[k]], verts[path[k + 1]])
                   for k in range(len(path) - 1)]
        gon_idx, gon_angle = _max_turn(verts, path)
        out["side" + side] = {
            "nasolabial_poles3": poles3,
            "nasolabial_poles5": poles5,
            "nasolabial_triangles": tris,
            "flow_traces": flows,
            "mandible_path_stations": len(path),
            "mandible_path_length_m": _round6(math.fsum(pitches)),
            "mandible_mean_pitch_m": _round6(
                math.fsum(pitches) / len(pitches)) if pitches else None,
            "gonion": path[gon_idx] if path else None,
            "gonion_p": [_round6(c) for c in verts[path[gon_idx]]]
            if path else None,
            "gonial_angle_deg": _round6(gon_angle) if gon_angle else None,
        }
    return out


# ---------------------------------------------------------------------------
# Identity descriptor vector (pre-registered definitions).
#
# Deterministic, normalized, pure geometry. These definitions are the
# frozen vocabulary later M1B anchor/matrix gates measure identity
# with; they may not be redefined after results are seen.
# ---------------------------------------------------------------------------

DESCRIPTOR_VERSION = "face-descriptors-1.0.0"


def descriptor_vector(base, landmarks, head, eyes, mouth, nose, ears) -> dict:
    verts = [tuple(v) for v in base["verts"]]
    hv = set(head["head_verts"])
    an = head_anchors(base, landmarks, hv)
    eye_l = eyes["eye.L"]
    eye_r = eyes["eye.R"]
    menton_z = mouth["menton_p"][2]
    glabella_z = nose["glabella_p"][2]
    glabella_y = nose["glabella_p"][1]
    tip = an["nose_tip_p"]

    def width_in_band(z_lo, z_hi, y_max=-0.075):
        xs = [verts[i][0] for i in hv
              if z_lo < verts[i][2] < z_hi and verts[i][1] < y_max]
        return (max(xs) - min(xs)) if xs else 0.0

    eye_z = an["eye_z"]
    bizygo = width_in_band(eye_z - 0.025, eye_z + 0.005)
    bigonial = width_in_band(menton_z, menton_z + 0.025)
    cran_xs = [verts[i][0] for i in hv if verts[i][2] > eye_z + 0.04]
    cran_ys = [verts[i][1] for i in hv if verts[i][2] > eye_z + 0.04]
    cranium_w = max(cran_xs) - min(cran_xs)
    cranium_d = max(cran_ys) - min(cran_ys)
    interocular = abs(eye_l["aperture_center"][0]
                      - eye_r["aperture_center"][0])
    face_h = glabella_z - menton_z
    head_h = an["head_top_z"] - menton_z
    # philtrum proxy: nose tip z to lip seam z (stable, anchor-based)
    philtrum = tip[2] - mouth["seam_z"]

    raw = {
        "head_width_m": an["head_width_m"],
        "head_depth_m": an["head_depth_m"],
        "head_height_m": _round6(head_h),
        "face_height_m": _round6(face_h),
        "bizygomatic_width_m": _round6(bizygo),
        "bigonial_width_m": _round6(bigonial),
        "cranium_width_m": _round6(cranium_w),
        "cranium_depth_m": _round6(cranium_d),
        "interocular_m": _round6(interocular),
        "eye_aperture_width_m": eye_l["aperture_width_m"],
        "eye_aperture_height_m": eye_l["aperture_height_m"],
        "brow_eye_separation_m": _round6(
            glabella_z - eye_l["aperture_center"][2]),
        "nose_width_m": nose["nose_width_m"],
        "nose_length_m": _round6(glabella_z - tip[2]),
        "nose_projection_m": _round6(glabella_y - tip[1]),
        "mouth_width_m": mouth["mouth_width_m"],
        "philtrum_length_m": _round6(philtrum),
        "chin_height_m": _round6(mouth["seam_z"] - menton_z),
        "ear_ring_height_m": _round6(
            max(verts[v][2] for v in ears["ear.L"].get(
                "attachment_ring", [ears["ear.L"]["ear_tip"]]))
            - min(verts[v][2] for v in ears["ear.L"].get(
                "attachment_ring", [ears["ear.L"]["ear_tip"]]))),
    }
    W = raw["head_width_m"]
    normalized = {
        "bizygomatic/head_width": _round6(bizygo / W),
        "bigonial/bizygomatic": _round6(bigonial / bizygo),
        "interocular/bizygomatic": _round6(interocular / bizygo),
        "eye_aperture_h/w": _round6(raw["eye_aperture_height_m"]
                                    / raw["eye_aperture_width_m"]),
        "nose_width/bizygomatic": _round6(raw["nose_width_m"] / bizygo),
        "nose_length/face_height": _round6(raw["nose_length_m"] / face_h),
        "nose_projection/head_depth": _round6(
            raw["nose_projection_m"] / raw["head_depth_m"]),
        "mouth_width/bigonial": _round6(raw["mouth_width_m"] / bigonial),
        "philtrum/face_height": _round6(philtrum / face_h),
        "chin_height/face_height": _round6(raw["chin_height_m"] / face_h),
        "face_height/bizygomatic": _round6(face_h / bizygo),
        "cranium_w/cranium_d": _round6(cranium_w / cranium_d),
        "brow_eye_separation/face_height": _round6(
            raw["brow_eye_separation_m"] / face_h),
        "head_height/head_width": _round6(head_h / W),
    }
    return {"version": DESCRIPTOR_VERSION, "raw": raw,
            "normalized": normalized}


def _shortest_path(verts, adj, allowed, start, goal):
    import heapq
    dist = {start: 0.0}
    prev = {}
    heap = [(0.0, start)]
    while heap:
        d, v = heapq.heappop(heap)
        if v == goal:
            break
        if d > dist.get(v, float("inf")):
            continue
        for n in sorted(adj[v]):
            if n not in allowed:
                continue
            nd = d + _dist(verts[v], verts[n])
            if nd < dist.get(n, float("inf")) - 1e-12:
                dist[n] = nd
                prev[n] = v
                heapq.heappush(heap, (nd, n))
    if goal not in prev and goal != start:
        return [start]
    path = [goal]
    while path[-1] != start:
        path.append(prev[path[-1]])
    return list(reversed(path))


def _max_turn(verts, path, window=3):
    if len(path) < 2 * window + 1:
        return 0, None
    best = (0, 180.0)
    for k in range(window, len(path) - window):
        a = verts[path[k - window]]
        b = verts[path[k]]
        c = verts[path[k + window]]
        v1 = tuple(a[i] - b[i] for i in range(3))
        v2 = tuple(c[i] - b[i] for i in range(3))
        n1 = math.sqrt(sum(x * x for x in v1)) or 1.0
        n2 = math.sqrt(sum(x * x for x in v2)) or 1.0
        cosang = max(-1.0, min(1.0, sum(v1[i] * v2[i] for i in range(3))
                               / (n1 * n2)))
        ang = math.degrees(math.acos(cosang))
        if ang < best[1]:
            best = (k, ang)
    return best


# ---------------------------------------------------------------------------
# Factory production standards (PROPOSED) + adequacy
# ---------------------------------------------------------------------------

STANDARD_LABEL = "FACTORY PRODUCTION STANDARD - PROPOSED"

# Pre-registered: WHAT EVIDENCE each standard evaluates (frozen before
# measurement is consumed for a verdict). The numeric thresholds are
# derived from measured feature scale at audit time and are NOT final
# until Gary ratifies them at GATE-M1B-HEADPLAN. None of these are
# VRChat requirements: VRChat publishes no facial topology values.
STANDARD_EVIDENCE = {
    "lid_concentric_rings": (
        "Blink (M1C) folds the lid over the aperture; K1/T1 proved a "
        "feature below the local loop pitch smears. Requires enough "
        "clean concentric rings in the socket/lid complex to carry a "
        "closing lid: bend needs two segments plus an anchor station."),
    "lid_outer_stations": (
        "The visible upper-lid surface must carry the blink fold: "
        "vertical loop stations within 1.5x aperture height above the "
        "free margin."),
    "lid_ring_pitch": (
        "Lid ring pitch must resolve the lid's own height: pitch at or "
        "under half the aperture height, or the fold aliases (K1)."),
    "margin_station_density": (
        "Eyelid margin stations must resolve the aperture perimeter so "
        "lid morphs and blink keys keep a smooth margin curve."),
    "socket_cavity_depth": (
        "S4 mounts a real eyeball inside the socket: the pocket must "
        "be deep enough to house it behind the aperture plane."),
    "lip_margin_station_density": (
        "Viseme lip shapes (pp/ou compression, wide e/i) need margin "
        "stations resolving the mouth width; station pitch at or under "
        "a twelfth of the mouth width."),
    "perioral_loop": (
        "Pucker/compression contract concentrically around the mouth: "
        "at least one closed edge loop encircling the lips."),
    "lip_margin_thickness": (
        "Lips must separate onto a real inner surface: measurable "
        "outer-to-inner thickness at the margin."),
    "oral_cavity_depth": (
        "Open visemes (aa/oh) reveal the cavity; later teeth/tongue "
        "need housing: cavity depth proportional to mouth width."),
    "mouth_zone_quads": (
        "Shape-key deformation concentrates at the lips/corners; "
        "triangle faces there shade and fold worse than quads and "
        "break loop flow (the factory's quad-engine discipline). "
        "Deformation-zone faces must be quads."),
    "corner_pole_budget": (
        "Mouth corners concentrate smile/pucker deformation; pole "
        "clusters at the commissure pin the surface and kink the "
        "seam. Bounded pole count adjacent to each commissure."),
    "nasolabial_flow": (
        "Smile/frown carry the corner along the nasolabial line; "
        "vertical loops lateral to the corner must connect the alar "
        "band to the jaw band without pole interruption."),
    "nostril_structure": (
        "Nostril morphs (width/flare) and close-up quality need real "
        "apertures with interior penetration on both sides."),
    "bridge_flow": (
        "Nose bridge/length morphs slide profile stations; the "
        "centerline needs enough stations glabella-to-tip."),
    "brow_flow": (
        "Brow morphs and M1C brow expressions ride transverse loops: "
        "a continuous brow loop crossing the midline plus vertical "
        "stations above each eye."),
    "ear_interface": (
        "Ear morphs (and later ear component swaps) need a closed "
        "attachment ring per ear."),
    "neck_interface": (
        "The M1B morph boundary: a closed separating neck ring below "
        "which every byte stays canonical."),
    "no_high_valence_poles": (
        "Valence >= 6 poles inside the head deform zones pinch under "
        "morphs and shape keys."),
    "triangles_outside_deform_zones": (
        "All head triangle faces must sit outside the primary facial "
        "deformation zones (eyes, lips/corners, nose, nasolabial)."),
}


def proposed_standards(head, eyes, mouth, nose, ears, brow, njaw,
                       derived) -> list:
    """The evidence-based standards table: threshold values derived
    from measured feature scale, PASS/FAIL per standard, raw values
    always shown. Every row is PROPOSED until GATE-M1B-HEADPLAN."""
    e = eyes["eye.L"]
    m = mouth
    rows = []

    def row(sid, threshold, measured, ok, revision=None, note=None):
        rows.append({
            "id": sid,
            "label": STANDARD_LABEL,
            "evidence": STANDARD_EVIDENCE[sid],
            "threshold": threshold,
            "measured": measured,
            "pass": bool(ok),
            "smallest_revision_if_fail": revision if not ok else None,
            "note": note,
        })

    ap_h = e["aperture_height_m"]
    row("lid_concentric_rings", ">= 3 clean concentric rings",
        e["concentric_clean_rings_total"],
        e["concentric_clean_rings_total"] >= 3)
    row("lid_outer_stations",
        f">= 3 stations within {1.5 * ap_h * 1000:.1f} mm above margin",
        derived["lid_outer_stations_min"],
        derived["lid_outer_stations_min"] >= 3,
        revision="insert lid-surface loops (knee/axilla engine)")
    row("lid_ring_pitch",
        f"<= {ap_h / 2 * 1000:.2f} mm (aperture_height/2)",
        derived["lid_ring_pitch_max_mm"],
        derived["lid_ring_pitch_max_mm"] <= ap_h / 2 * 1000,
        revision="insert lid rings to halve the pitch")
    perim = 2.0 * (e["aperture_width_m"] + ap_h)
    min_st = math.ceil(perim / (ap_h / 2))
    row("margin_station_density",
        f">= {min_st} aperture stations (perimeter/(h/2))",
        e["aperture_stations"], e["aperture_stations"] >= min_st,
        revision="subdivide the margin ring")
    row("socket_cavity_depth",
        f">= {0.25 * e['aperture_width_m'] * 1000:.2f} mm (w/4)",
        _round6(e["socket_depth_m"] * 1000),
        e["socket_depth_m"] >= 0.25 * e["aperture_width_m"],
        revision="deepen socket (rest-reserve displacement)")
    max_pitch_mm = m["mouth_width_m"] / 12 * 1000
    row("lip_margin_station_density",
        f"margin station pitch <= {max_pitch_mm:.2f} mm (width/12)",
        derived["lip_margin_pitch_max_mm"],
        derived["lip_margin_pitch_max_mm"] <= max_pitch_mm,
        revision="insert radial lip loops")
    row("perioral_loop", ">= 1 closed loop encircling the mouth",
        derived["perioral_closed_loops"],
        derived["perioral_closed_loops"] >= 1,
        revision="insert a perioral loop")
    row("lip_margin_thickness", ">= 2.0 mm",
        _round6((m["lip_thickness_center_m"] or 0.0) * 1000),
        (m["lip_thickness_center_m"] or 0.0) >= 0.002,
        revision="thicken the lip roll (displacement)")
    row("oral_cavity_depth",
        f">= {0.6 * m['mouth_width_m'] * 1000:.1f} mm (0.6 x width)",
        _round6(m["oral_cavity_depth_m"] * 1000),
        m["oral_cavity_depth_m"] >= 0.6 * m["mouth_width_m"],
        revision="add a minimal deterministic mouth bag (r8)")
    row("mouth_zone_quads", "0 triangle faces in the mouth deform zone",
        derived["mouth_zone_triangles"],
        derived["mouth_zone_triangles"] == 0,
        revision="deterministic corner/lip-roll requad (r8)")
    row("corner_pole_budget",
        "<= 2 poles within 8 mm of each commissure",
        derived["corner_poles_8mm_max"],
        derived["corner_poles_8mm_max"] <= 2,
        revision="consolidate commissure poles in the corner requad (r8)")
    row("nasolabial_flow",
        ">= 2 corner-lateral loops reaching both alar and jaw bands",
        derived["nasolabial_through_loops_min"],
        derived["nasolabial_through_loops_min"] >= 2,
        revision="restore corner loop flow in the corner requad (r8)")
    row("nostril_structure",
        "both nostrils apertured, penetration >= 6 mm",
        {"faces_l": nose["nostril_under_faces_l"],
         "faces_r": nose["nostril_under_faces_r"],
         "penetration_mm": _round6(nose["nostril_penetration_m"] * 1000)},
        nose["nostril_under_faces_l"] > 0
        and nose["nostril_under_faces_r"] > 0
        and nose["nostril_penetration_m"] >= 0.006,
        revision="open nostril apertures (r8)")
    row("bridge_flow", ">= 8 centerline stations glabella->tip",
        nose["bridge_stations"], nose["bridge_stations"] >= 8,
        revision="insert bridge loops")
    row("brow_flow",
        "transverse loop closed across midline AND >= 3 vertical "
        "stations above each eye",
        {"closed": brow["brow.L"]["transverse_loop_closed"],
         "crosses": brow["brow.L"]["transverse_crosses_midline"],
         "median_vertical": brow["brow.L"]["median_stations_up"]},
        brow["brow.L"]["transverse_loop_closed"]
        and brow["brow.L"]["transverse_crosses_midline"]
        and brow["brow.L"]["median_stations_up"] >= 3
        and brow["brow.R"]["median_stations_up"] >= 3,
        revision="insert brow loops")
    row("ear_interface", "closed attachment ring both sides",
        {"L": ears["ear.L"]["attachment_ring_found"],
         "R": ears["ear.R"]["attachment_ring_found"]},
        ears["ear.L"]["attachment_ring_found"]
        and ears["ear.R"]["attachment_ring_found"],
        revision="define ear-base ring topology (r8)")
    row("neck_interface", "closed separating ring near neck_base",
        head["neck_interface"]["length"], True,
        note="found by construction or the audit STOPs")
    row("no_high_valence_poles", "0 valence >= 6 verts in the head",
        derived["high_pole_count"], derived["high_pole_count"] == 0,
        revision="pole diffusion requad (r8)")
    row("triangles_outside_deform_zones",
        "0 triangle faces inside eye/lip/nose/nasolabial zones",
        derived["deform_zone_triangles"],
        derived["deform_zone_triangles"] == 0,
        revision="deterministic requad of affected fans (r8)")
    return rows


def audit(base: dict, landmarks: dict) -> dict:
    """The full deterministic M1B-S0 head audit report (pure math)."""
    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    head = head_region(base, landmarks)
    hv = set(head["head_verts"])
    an = head_anchors(base, landmarks, hv)
    eyes = eye_measurements(base, landmarks, head)
    mouth = mouth_measurements(base, landmarks, head)
    nose = nose_measurements(base, landmarks, head)
    ears = ear_measurements(base, landmarks, head)
    brow = brow_measurements(base, landmarks, head, eyes)
    njaw = nasolabial_jaw_measurements(base, landmarks, head, mouth, ears)

    # ---- derived quantities the standards read -----------------------
    e = eyes["eye.L"]
    ap_h = e["aperture_height_m"]
    # central-half upper-lid stations only: the lid portion that folds
    # over the cornea in a blink (canthi legitimately end loops)
    lid_in_band = []
    for side in (".L", ".R"):
        for t in brow["brow" + side]["vertical_traces"]:
            if t["central"]:
                lid_in_band.append(t["in_band_stations"])
    lid_ring_rows = [r for r in e["ring_table"]
                     if r["ring"] > e["aperture_ring_index"] - 4]
    pitch_max = max(r["mean_pitch_m"] for r in lid_ring_rows) * 1000

    um = mouth["upper_margin"]
    lm = mouth["lower_margin"]
    lip_pitch_max = max(
        um["x_extent_m"] / max(um["stations"] - 1, 1),
        lm["x_extent_m"] / max(lm["stations"] - 1, 1)) * 1000

    perioral_closed = 0
    seen_loops = set()
    for side in ("side.L", "side.R"):
        for f in njaw[side]["flow_traces"]:
            if f["perioral"]:
                key = (f["len"], f["z_min"], f["z_max"])
                if key not in seen_loops:
                    seen_loops.add(key)
                    perioral_closed += 1

    corner_pole_counts = []
    pc = pole_census(faces, hv)
    for corner in mouth["corners"]:
        cp = verts[corner]
        n = sum(1 for v in pc["poles3"] + pc["poles5"]
                if _dist(verts[v], cp) < 0.008)
        corner_pole_counts.append(n)

    through = []
    for side in ("side.L", "side.R"):
        through.append(sum(
            1 for f in njaw[side]["flow_traces"]
            if f["reaches_alar_band"] and f["reaches_jaw_band"]))

    # mouth deform zone triangles
    corner_x = mouth["mouth_width_m"] / 2
    menton_z = mouth["menton_p"][2]
    seam_z = mouth["seam_z"]
    tri_rows = []
    for fi in triangle_faces(faces, head["head_faces"]):
        c = centroid_fsum(verts, faces[fi])
        tri_rows.append({"face": fi, "centroid": [_round6(x) for x in c]})

    def in_mouth_zone(c):
        return (abs(c[0]) < corner_x + 0.012
                and menton_z - 0.005 < c[2] < seam_z + 0.030
                and c[1] < -0.10)

    mouth_tris = [t for t in tri_rows if in_mouth_zone(t["centroid"])]

    def in_deform_zone(c):
        if in_mouth_zone(c):
            return True
        for side in (".L", ".R"):
            if _dist(c, eyes["eye" + side]["aperture_center"]) < 0.035:
                return True
        if _dist(c, an["nose_tip_p"]) < 0.035:
            return True
        for side, sgn in ((".L", 1.0), (".R", -1.0)):
            cp = verts[mouth["corners"][-1 if sgn > 0 else 0]]
            if (0.0 < (c[0] - cp[0]) * sgn < 0.030
                    and abs(c[2] - cp[2]) < 0.035 and c[1] < -0.10):
                return True
        return False

    deform_tris = [t for t in tri_rows if in_deform_zone(t["centroid"])]

    derived = {
        "lid_outer_stations_min": min(lid_in_band),
        "lid_outer_stations_median": sorted(lid_in_band)[
            len(lid_in_band) // 2],
        "lid_ring_pitch_max_mm": _round6(pitch_max),
        "lip_margin_pitch_max_mm": _round6(lip_pitch_max),
        "perioral_closed_loops": perioral_closed,
        "corner_poles_8mm_max": max(corner_pole_counts),
        "nasolabial_through_loops_min": min(through),
        "mouth_zone_triangles": len(mouth_tris),
        "deform_zone_triangles": len(deform_tris),
        "high_pole_count": len(pc["high_poles"]),
        "triangle_faces": tri_rows,
        "mouth_zone_triangle_faces": [t["face"] for t in mouth_tris],
    }
    standards = proposed_standards(head, eyes, mouth, nose, ears, brow,
                                   njaw, derived)
    descriptors = descriptor_vector(base, landmarks, head, eyes, mouth,
                                    nose, ears)

    # lean report: bulk index lists are regenerable deterministically
    head_lean = {k: v for k, v in head.items()
                 if k not in ("head_verts", "head_faces")}
    mouth_lean = {k: v for k, v in mouth.items()
                  if k != "oral_cavity_verts"}

    failures = [r["id"] for r in standards if not r["pass"]]
    return {
        "audit_version": FACE_AUDIT_VERSION,
        "descriptor_version": DESCRIPTOR_VERSION,
        "canonical_revision": base_data.CANONICAL_REVISION,
        "standards_status": ("all proposed standards PASS" if not failures
                             else "proposed-standard FAILURES: "
                             + ", ".join(failures)),
        "head": head_lean,
        "anchors": an,
        "eyes": eyes,
        "mouth": mouth_lean,
        "nose": nose,
        "ears": ears,
        "brow": brow,
        "nasolabial_jaw": njaw,
        "derived": derived,
        "descriptors": descriptors,
        "proposed_standards": standards,
        "failed_standards": failures,
    }
