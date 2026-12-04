"""m1a-r6 local knee LOOP INSERTION engine (pure math, no bpy).

GATE-K1 proved that position-only anatomy on the 8-loop knee is
smeared away under flexion (24-33 mm loop pitch: every anatomical
feature lives on ONE loop and every bend interpolates it across a
single quad span). This module performs the approved SMALLEST local
topology upgrade: deterministic edge-loop insertion in the knee bands,
adding four loops per side so each anatomical region (patella top,
patella apex / posterior crease, tendon / condyle base, tuberosity
crest) owns a dedicated loop.

MEASURED FOUNDATION: every target band of the canonical r4 mesh is a
clean closed ring of exactly 18 quads with zero non-valence-4
vertices. The engine VERIFIES this on every run and refuses (STOP) on
any deviation — no special cases are invented.

HARD CONTRACT (all test-enforced):
- APPEND-ONLY vertices: every original r4 vertex keeps its exact
  index and byte-identical position.
- Faces: band quads are rewritten in place (lower half) with the
  upper halves appended; all other faces byte-identical.
- UVs are FACE-CORNER data: each new corner interpolates its own
  face's corner UVs, so UV seams crossing the band survive exactly
  (seam multiplicity preserved; original corners byte-identical).
- The LEFT band is split; the right side is derived edge-by-edge
  through the frozen symmetry map, and the partner map is EXTENDED so
  every new left vertex has exactly one mirrored right partner.
- Landmark index sets remain untouched and valid; because original
  positions are unchanged, skelfit-2.0.0 output is BIT-IDENTICAL on
  the inserted mesh.
- Canonical data stays r4 during T1: this module only produces
  proposed-revision data in memory / scratch outputs.
"""

from __future__ import annotations

from builder.v2 import base_data

KNEE_TOPOLOGY_VERSION = "knee-topology-1.0.0"
PROPOSED_REVISION = "m1a-r6-knee-topology"

# New loop stations (rest z, metres), processed in ascending order.
LOOP_STATIONS = (0.415, 0.440, 0.462, 0.492)

SIDE_MIN_X = 0.02          # the legs are strictly lateral here
EXPECTED_BAND_QUADS = 18   # measured clean-ring size (STOP if violated)

# Expected budget for the full four-station insertion (both sides).
EXPECTED_NEW_VERTS = 4 * EXPECTED_BAND_QUADS * 2      # 144
EXPECTED_NEW_FACES = 4 * EXPECTED_BAND_QUADS * 2      # 144


def _find_band_quads(verts, faces, z_station: float, side: int) -> list[int]:
    """Indices of the closed quad ring straddling z_station on one
    side (side=+1 left / -1 right). STOP-checked to the measured
    18-clean-quad structure."""
    out = []
    for fi, face in enumerate(faces):
        if len(face) != 4:
            continue
        pts = [verts[i] for i in face]
        if not all(p[0] * side > SIDE_MIN_X for p in pts):
            continue
        below = sum(1 for p in pts if p[2] < z_station)
        if below == 2 and all(p[2] != z_station for p in pts):
            out.append(fi)
    if len(out) != EXPECTED_BAND_QUADS:
        raise ValueError(
            f"band at z={z_station} side={side}: found {len(out)} quads, "
            f"expected the measured clean ring of {EXPECTED_BAND_QUADS} — "
            "STOP (no special cases)"
        )
    return out


def _vertical_edges(verts, faces, band, z_station: float) -> dict:
    """The band's split edges: (lo_vert, hi_vert) keyed by sorted pair.
    Ring continuity check: exactly EXPECTED_BAND_QUADS unique edges,
    each shared by exactly two band quads."""
    counts: dict[tuple[int, int], int] = {}
    for fi in band:
        face = faces[fi]
        for c in range(4):
            a, b = face[c], face[(c + 1) % 4]
            za, zb = verts[a][2], verts[b][2]
            if (za < z_station) != (zb < z_station):
                key = (a, b) if a < b else (b, a)
                counts[key] = counts.get(key, 0) + 1
    if len(counts) != EXPECTED_BAND_QUADS or any(v != 2 for v in counts.values()):
        raise ValueError(
            f"band at z={z_station}: broken ring continuity "
            f"({len(counts)} vertical edges, shares {sorted(set(counts.values()))}) — STOP"
        )
    return counts


def _rotate_to_low_low_high_high(face, corner_uvs, verts, z_station):
    """Rotate quad corners (and their UVs) so corners[0], corners[1]
    are below the station and corners[2], corners[3] above, preserving
    winding."""
    for r in range(4):
        rot = face[r:] + face[:r]
        uvs = corner_uvs[r:] + corner_uvs[:r]
        zs = [verts[i][2] < z_station for i in rot]
        if zs == [True, True, False, False]:
            return rot, uvs
    raise ValueError(f"band quad {face} does not straddle z={z_station} cleanly — STOP")


def insert_knee_loops(base: dict, sym: dict) -> tuple[dict, list[int]]:
    """Insert the four knee loops per side into a copy of the r4 body.

    Returns (new_base_dict, extended_partner). Deterministic: left
    split edges are processed in sorted (lo, hi) index order per
    station; right-side news mirror the left order through the frozen
    partner map; new vertices are appended left-block then right-block
    per station; face rewrites keep original face order with upper
    halves appended in band order.
    """
    verts = [list(v) for v in base["verts"]]
    faces = [list(f) for f in base["faces"]]
    partner = list(sym["partner"])
    nd = base_data.ROUND_DECIMALS

    # per-face corner UVs (loop data), tracked through the surgery
    uvs_flat = base["uv"]["uvs"]
    face_uvs: list[list] = []
    cursor = 0
    for face in faces:
        face_uvs.append([list(uvs_flat[cursor + c]) for c in range(len(face))])
        cursor += len(face)
    if cursor != len(uvs_flat):
        raise ValueError("uv loop count does not match faces — STOP")

    original_vert_count = len(verts)

    for z_station in LOOP_STATIONS:
        band_l = _find_band_quads(verts, faces, z_station, +1)
        band_r = _find_band_quads(verts, faces, z_station, -1)
        edges_l = _vertical_edges(verts, faces, band_l, z_station)
        edges_r = _vertical_edges(verts, faces, band_r, z_station)

        # right band must be the exact partner image of the left band
        mirrored = set()
        for a, b in edges_l:
            pa, pb = partner[a], partner[b]
            mirrored.add((pa, pb) if pa < pb else (pb, pa))
        if mirrored != set(edges_r):
            raise ValueError(
                f"band at z={z_station}: right band is not the symmetry "
                "image of the left band — STOP"
            )

        # split left edges in sorted order; right partner edges in the
        # SAME order (index k left <-> index k right)
        new_of_l: dict[tuple[int, int], int] = {}
        new_of_r: dict[tuple[int, int], int] = {}
        ordered = sorted(edges_l)
        left_new_start = len(verts)
        for a, b in ordered:
            za, zb = verts[a][2], verts[b][2]
            t = (z_station - za) / (zb - za)
            nx = round(verts[a][0] + t * (verts[b][0] - verts[a][0]), nd)
            ny = round(verts[a][1] + t * (verts[b][1] - verts[a][1]), nd)
            nz = round(za + t * (zb - za), nd)
            new_of_l[(a, b)] = len(verts)
            verts.append([nx, ny, nz])
        for k, (a, b) in enumerate(ordered):
            li = left_new_start + k
            pa, pb = partner[a], partner[b]
            key = (pa, pb) if pa < pb else (pb, pa)
            lx, ly, lz = verts[li]
            new_of_r[key] = len(verts)
            verts.append([round(-lx, nd), ly, lz])
        # extend the partner map: left k <-> right k
        right_new_start = left_new_start + len(ordered)
        for k in range(len(ordered)):
            partner.append(0)  # placeholder, filled below
        for k in range(len(ordered)):
            partner.append(0)
        for k in range(len(ordered)):
            partner[left_new_start + k] = right_new_start + k
            partner[right_new_start + k] = left_new_start + k

        # rewrite band quads (both sides), in band order: lower half
        # replaces the original face; upper half is appended
        def split_band(band, new_of):
            for fi in sorted(band):
                face = faces[fi]
                cuv = face_uvs[fi]
                (b0, b1, t1, t0), (ub0, ub1, ut1, ut0) = \
                    _rotate_to_low_low_high_high(face, cuv, verts, z_station)
                e1 = (b1, t1) if b1 < t1 else (t1, b1)
                e0 = (b0, t0) if b0 < t0 else (t0, b0)
                m1, m0 = new_of[e1], new_of[e0]
                # per-edge t for UV interpolation (z-based; identical
                # across both sides since z is mirror-invariant)
                tt1 = (z_station - verts[b1][2]) / (verts[t1][2] - verts[b1][2])
                tt0 = (z_station - verts[b0][2]) / (verts[t0][2] - verts[b0][2])
                um1 = [round(ub1[k] + tt1 * (ut1[k] - ub1[k]), nd) for k in range(2)]
                um0 = [round(ub0[k] + tt0 * (ut0[k] - ub0[k]), nd) for k in range(2)]
                faces[fi] = [b0, b1, m1, m0]
                face_uvs[fi] = [ub0, ub1, um1, um0]
                faces.append([m0, m1, t1, t0])
                face_uvs.append([list(um0), list(um1), ut1, ut0])

        split_band(band_l, new_of_l)
        split_band(band_r, new_of_r)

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
    """The r6 symmetry-map dict: the extended partner array plus the
    inherited r4 seeding provenance fields (recorded as inherited)."""
    out = dict(sym)
    out["partner"] = partner
    out["extended"] = {
        "by": KNEE_TOPOLOGY_VERSION,
        "revision": PROPOSED_REVISION,
        "note": "append-only extension for the inserted knee loops; "
                "original entries unchanged; full topological proof "
                "battery re-run on the extended map",
    }
    return out
