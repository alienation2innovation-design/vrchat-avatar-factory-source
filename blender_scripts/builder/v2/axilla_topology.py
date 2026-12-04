"""m1a-r7 local AXILLA loop-insertion engine (pure math, no bpy).

The T-pose investigation proved the underarm web is STRUCTURAL: the
axilla has no fold path (calibration exhausted: web invariant
57-62 mm; weights exhausted: the first visible improvement breaks the
frozen 2.8 stretch ceiling — measured trade-off curve in the m1a-r7
plan). This module performs the smallest local topology upgrade, the
architectural sibling of knee_topology.py:

MEASURED FOUNDATION (canonical r6): the upper arm carries clean closed
20-vertex cross rings at arm-axis stations t = 0.057 / 0.076 / 0.094 m
below the shoulder head, and the band between the innermost ring and
the COLLAR loop (the arm/torso junction ring: every ring-1 vertex has
exactly one proximal neighbour, and those 20 form a closed loop) is a
clean closed 20-quad strip with 14-23 mm edges. The engine re-verifies
all of this on every run and refuses (STOP) on any deviation.

INSERTED RINGS (per side, 3 rings = 60 verts):
  band collar<->ring1: fractions 0.30 (AXILLARY CREASE ring — the fold
      line hugging the junction) and 0.65 (fold-wall transition);
  band ring1<->ring2:  fraction 0.50 (upper-arm transition).
Budget: +120 verts / +120 quads / +240 tris (~1.1%).

HARD CONTRACT (identical to the knee engine, test-enforced):
- APPEND-ONLY vertices; original positions byte-identical.
- Band quads rewritten in place (proximal strip) + appended strips;
  all other faces byte-identical.
- UVs are FACE-CORNER data (seams preserved; original corners
  byte-identical; new corners interpolate at the band fraction).
- LEFT authored; right side derived edge-by-edge through the frozen
  partner map; partner map extended append-only.
- Landmark sets untouched; skelfit-2.0.0 output BIT-IDENTICAL on the
  inserted mesh.
- Canonical data stays r6 during this slice.
"""

from __future__ import annotations

import math

from builder.v2 import base_data, skeleton_fit

AXILLA_TOPOLOGY_VERSION = "axilla-topology-1.0.0"
PROPOSED_REVISION = "m1a-r7-axilla"

RING_LEN = 20                    # measured closed-ring size (STOP if violated)
RING_COUNT = 3                   # rings walked below the collar
RING_T_WINDOW = (-0.06, 0.115)   # arm-axis window containing them (m)
RING_MAX_RADIUS = 0.10           # max distance from the arm axis (m)
RING_EDGE_AXIS_DOT = 0.4         # ring edges are near-perpendicular to the axis
# (band, fraction from the band's CURRENT proximal loop) per ring.
# Fractions are sequential-relative: after a ring is inserted it
# becomes the band's proximal loop, so (0, 0.30) then (0, 0.50) place
# rings at 0.30 and 0.65 of the ORIGINAL collar<->ring1 band.
BAND_FRACTIONS = ((0, 0.30), (0, 0.50), (1, 0.50))
EXPECTED_NEW_VERTS = len(BAND_FRACTIONS) * RING_LEN * 2   # 120
EXPECTED_NEW_FACES = len(BAND_FRACTIONS) * RING_LEN * 2   # 120


def _arm_frame(layout: dict, side: str):
    head = layout["bones"]["UpperArm" + side]["head"]
    tail = layout["bones"]["UpperArm" + side]["tail"]
    axis = tuple(tail[i] - head[i] for i in range(3))
    n = math.sqrt(sum(c * c for c in axis))
    return head, tuple(c / n for c in axis)


def _closed_rings(base: dict, layout: dict):
    """All closed RING_LEN-vertex arm cross rings in the measurement
    window, sorted proximal -> distal, plus the vertex adjacency."""
    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    head, axis = _arm_frame(layout, ".L")

    def arm_t(p):
        return sum((p[i] - head[i]) * axis[i] for i in range(3))

    edges = set()
    vadj: dict[int, set] = {}
    for f in faces:
        n = len(f)
        for c in range(n):
            a, b = f[c], f[(c + 1) % n]
            edges.add((a, b) if a < b else (b, a))
            vadj.setdefault(a, set()).add(b)
            vadj.setdefault(b, set()).add(a)

    lo, hi = RING_T_WINDOW
    adj: dict[int, list] = {}
    perp = []
    for a, b in edges:
        ma = tuple((verts[a][i] + verts[b][i]) / 2 for i in range(3))
        t = arm_t(ma)
        if not (lo < t < hi):
            continue
        foot = tuple(head[i] + t * axis[i] for i in range(3))
        if math.dist(ma, foot) > RING_MAX_RADIUS:
            continue
        d = tuple(verts[b][i] - verts[a][i] for i in range(3))
        dn = math.sqrt(sum(c * c for c in d)) or 1.0
        if abs(sum(d[i] * axis[i] for i in range(3)) / dn) < RING_EDGE_AXIS_DOT:
            perp.append((a, b))
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)

    seen = set()
    rings = []
    for a, b in sorted(perp):
        if (min(a, b), max(a, b)) in seen:
            continue
        chain = [a, b]
        seen.add((min(a, b), max(a, b)))
        closed = False
        while True:
            cur, prev = chain[-1], chain[-2]
            nxts = [n for n in adj.get(cur, []) if n != prev]
            if not nxts:
                break
            nx = nxts[0]
            e = (min(cur, nx), max(cur, nx))
            if e in seen:
                closed = nx == chain[0]
                break
            chain.append(nx)
            seen.add(e)
            if nx == chain[0]:
                closed = True
                chain.pop()
                break
        if closed and len(chain) == RING_LEN:
            tm = sum(arm_t(verts[v]) for v in chain) / len(chain)
            rings.append((tm, chain))
    rings.sort()
    return rings, vadj, verts, arm_t


def _proximal_loop(ring, vadj, verts, arm_t):
    """The unique proximal neighbour loop of a closed ring; STOP on
    any structural deviation."""
    ring_set = set(ring)
    collar = []
    for v in ring:
        cands = [n for n in vadj[v] if n not in ring_set
                 and arm_t(verts[n]) < arm_t(verts[v]) - 1e-9]
        if len(cands) != 1:
            raise ValueError(
                f"ring vertex {v} has {len(cands)} proximal neighbours, "
                "expected exactly 1 — STOP"
            )
        collar.append(cands[0])
    if len(set(collar)) != RING_LEN:
        raise ValueError("proximal loop is not a 20-vertex loop — STOP")
    collar_set = set(collar)
    for v in collar:
        if sum(1 for n in vadj[v] if n in collar_set) != 2:
            raise ValueError(f"proximal vertex {v} breaks loop continuity — STOP")
    return collar


def collar_loop(base: dict, layout: dict) -> list[int]:
    """The arm/torso junction loop (works on both the r6 mesh and the
    loop-inserted mesh: the most proximal closed ring's proximal loop
    is the collar in both)."""
    rings, vadj, verts, arm_t = _closed_rings(base, layout)
    if not rings:
        raise ValueError("no closed arm rings found — STOP")
    return _proximal_loop(rings[0][1], vadj, verts, arm_t)


def find_arm_rings(base: dict, layout: dict) -> list[list[int]]:
    """The LEFT arm's ordered vertex loops bounding the target bands:
    [collar, ring1, ring2] (proximal -> distal). Fully measured from
    the mesh + fit; STOP on any structural deviation."""
    rings, vadj, verts, arm_t = _closed_rings(base, layout)
    if len(rings) != RING_COUNT:
        raise ValueError(
            f"expected {RING_COUNT} closed {RING_LEN}-vertex arm rings, "
            f"found {len(rings)} — STOP (no special cases)"
        )
    ring1 = rings[0][1]
    collar = _proximal_loop(ring1, vadj, verts, arm_t)

    # align ring2 to ring1 the same way (distal neighbours)
    ring2_raw = set(rings[1][1])
    ring2 = []
    for v in ring1:
        cands = [n for n in vadj[v] if n in ring2_raw]
        if len(cands) != 1:
            raise ValueError(
                f"ring-1 vertex {v} has {len(cands)} ring-2 neighbours — STOP"
            )
        ring2.append(cands[0])

    # canonical deterministic order: start the band at the lowest
    # collar vertex index, direction toward the lower second element
    start = collar.index(min(collar))
    collar = collar[start:] + collar[:start]
    ring1 = ring1[start:] + ring1[:start]
    ring2 = ring2[start:] + ring2[:start]
    if collar[-1] < collar[1]:
        collar = [collar[0]] + collar[:0:-1]
        ring1 = [ring1[0]] + ring1[:0:-1]
        ring2 = [ring2[0]] + ring2[:0:-1]
    return [collar, ring1, ring2]


def _band_quads(faces, lo_loop, hi_loop):
    """Face indices of the closed quad band between two aligned loops;
    STOP-checked to exactly RING_LEN quads each with 2+2 membership."""
    lo_set, hi_set = set(lo_loop), set(hi_loop)
    out = []
    for fi, face in enumerate(faces):
        if len(face) != 4:
            continue
        nlo = sum(1 for v in face if v in lo_set)
        nhi = sum(1 for v in face if v in hi_set)
        if nlo == 2 and nhi == 2:
            out.append(fi)
    if len(out) != RING_LEN:
        raise ValueError(
            f"band has {len(out)} quads, expected {RING_LEN} — STOP"
        )
    return out


def _rotate_lo_lo_hi_hi(face, corner_uvs, lo_set):
    for r in range(4):
        rot = face[r:] + face[:r]
        uvs = corner_uvs[r:] + corner_uvs[:r]
        member = [v in lo_set for v in rot]
        if member == [True, True, False, False]:
            return rot, uvs
    raise ValueError(f"band quad {face} does not span the loops cleanly — STOP")


def insert_axilla_loops(base: dict, sym: dict) -> tuple[dict, list[int]]:
    """Insert the three axilla rings per side into a copy of the r6
    body. Returns (new_base_dict, extended_partner). Deterministic:
    per ring, left band edges are processed in sorted (lo, hi) index
    order; right news mirror the rounded left; vertices append
    left-block then right-block per ring; face rewrites keep original
    order with appended distal halves in band order."""
    verts = [list(v) for v in base["verts"]]
    faces = [list(f) for f in base["faces"]]
    partner = list(sym["partner"])
    nd = base_data.ROUND_DECIMALS
    landmarks = base_data.load_landmarks()
    layout = skeleton_fit.fit_skeleton(base, landmarks)

    uvs_flat = base["uv"]["uvs"]
    face_uvs: list[list] = []
    cursor = 0
    for face in faces:
        face_uvs.append([list(uvs_flat[cursor + c]) for c in range(len(face))])
        cursor += len(face)
    if cursor != len(uvs_flat):
        raise ValueError("uv loop count does not match faces — STOP")

    original_vert_count = len(verts)
    loops = find_arm_rings(base, layout)

    for band_idx, fraction in BAND_FRACTIONS:
        lo_loop, hi_loop = loops[band_idx], loops[band_idx + 1]
        lo_set = set(lo_loop)
        band_l = _band_quads(faces, lo_loop, hi_loop)
        # band edges: aligned (lo_i, hi_i) pairs
        pair_of = dict(zip(lo_loop, hi_loop))
        edges_l = {}
        for a, b in pair_of.items():
            edges_l[(a, b) if a < b else (b, a)] = (a, b)

        # right side through the frozen partner map
        lo_r = [partner[v] for v in lo_loop]
        hi_r = [partner[v] for v in hi_loop]
        band_r = _band_quads(faces, lo_r, hi_r)
        lo_r_set = set(lo_r)

        new_of_l: dict[tuple[int, int], int] = {}
        new_of_r: dict[tuple[int, int], int] = {}
        ordered = sorted(edges_l)
        left_new_start = len(verts)
        for key in ordered:
            a, b = edges_l[key]          # a proximal, b distal
            nx = round(verts[a][0] + fraction * (verts[b][0] - verts[a][0]), nd)
            ny = round(verts[a][1] + fraction * (verts[b][1] - verts[a][1]), nd)
            nz = round(verts[a][2] + fraction * (verts[b][2] - verts[a][2]), nd)
            new_of_l[key] = len(verts)
            verts.append([nx, ny, nz])
        for k, key in enumerate(ordered):
            li = left_new_start + k
            a, b = edges_l[key]
            pa, pb = partner[a], partner[b]
            rkey = (pa, pb) if pa < pb else (pb, pa)
            lx, ly, lz = verts[li]
            new_of_r[rkey] = len(verts)
            verts.append([round(-lx, nd), ly, lz])
        right_new_start = left_new_start + len(ordered)
        partner.extend([0] * (2 * len(ordered)))
        for k in range(len(ordered)):
            partner[left_new_start + k] = right_new_start + k
            partner[right_new_start + k] = left_new_start + k

        def split_band(band, new_of, loset):
            for fi in sorted(band):
                face = faces[fi]
                cuv = face_uvs[fi]
                (b0, b1, t1, t0), (ub0, ub1, ut1, ut0) = \
                    _rotate_lo_lo_hi_hi(face, cuv, loset)
                e1 = (b1, t1) if b1 < t1 else (t1, b1)
                e0 = (b0, t0) if b0 < t0 else (t0, b0)
                m1, m0 = new_of[e1], new_of[e0]
                um1 = [round(ub1[k] + fraction * (ut1[k] - ub1[k]), nd)
                       for k in range(2)]
                um0 = [round(ub0[k] + fraction * (ut0[k] - ub0[k]), nd)
                       for k in range(2)]
                faces[fi] = [b0, b1, m1, m0]
                face_uvs[fi] = [ub0, ub1, um1, um0]
                faces.append([m0, m1, t1, t0])
                face_uvs.append([list(um0), list(um1), ut1, ut0])

        split_band(band_l, new_of_l, lo_set)
        split_band(band_r, new_of_r, lo_r_set)

        # the freshly inserted ring becomes the new proximal loop of its
        # band for subsequent fractions in the SAME band: rebuild loop
        # bookkeeping so the second band-0 fraction splits the strip
        # between the new crease ring and ring1 (fractions are given
        # relative to the ORIGINAL band, converted here)
        new_ring_l = [new_of_l[(a, b) if a < b else (b, a)]
                      for a, b in zip(lo_loop, hi_loop)]
        loops[band_idx] = new_ring_l

    added = len(verts) - original_vert_count
    if added != EXPECTED_NEW_VERTS:
        raise ValueError(
            f"inserted {added} vertices, expected {EXPECTED_NEW_VERTS} — STOP"
        )

    new_uvs = []
    for cuv in face_uvs:
        new_uvs.extend([list(u) for u in cuv])

    refined = dict(base)
    refined["verts"] = verts
    refined["faces"] = faces
    refined["uv"] = {"layer": base["uv"]["layer"], "uvs": new_uvs}
    return refined, partner


def extended_symmetry(sym: dict, partner: list[int]) -> dict:
    out = dict(sym)
    out["partner"] = partner
    out["extended"] = {
        "by": AXILLA_TOPOLOGY_VERSION,
        "revision": PROPOSED_REVISION,
        "note": "append-only extension for the inserted axilla rings; "
                "original entries unchanged; full topological proof "
                "battery re-run on the extended map",
    }
    return out
