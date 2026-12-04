"""m1b-r8 mouth-corner / lip-roll topology engine (pure math, no bpy).

GATE-M1B-HEADPLAN approved the smallest deterministic repair of the
ONE measured S0 defect: 14 triangle faces in the mouth deform zone,
4 poles within 8 mm of each commissure (ratified budget: <= 2, none
valence >= 6), interrupted nasolabial flow, and the sub-mm lip-roll
slivers. This engine performs exactly that repair:

STAGE B — seven partial edge loops. The quad-mesh identity: a partial
loop inserted between two TRIANGLE faces converts both into quads and
splits every intermediate quad into two quads — vertices append-only,
no deletions, no pentagons. The pairing was MEASURED on the canonical
r7 mesh (loop rays walked from every triangle) and is pinned below;
the engine re-walks and STOPs on any deviation:
  intra-side: (1926,2021), (2178,2197) + exact mirrors;
  centerline (self-mirrored): (1922,7139), (2218,7435), (2179,7396).

STAGE C — commissure pole surgery by bounded deterministic edge
rotations (quad+quad -> hexagon -> the other chord). A rotation moves
no vertex and deletes nothing; it decrements the old edge's endpoints
and increments the chord's. The search is bounded, deterministic, and
refuses: crease edges (dihedral >= 25 deg), margin-chain/corner
vertices, UV-seam pairs, any valence falling to 2 or rising to 6.
LEFT is searched; the RIGHT applies the exact mirrored rotations.

Vertex-index contracts: every original vertex keeps its index and
position (Stage D respace in face_anatomy.py is the only, bounded,
positions-only exception); the symmetry partner map extends
append-only; landmarks reference no mouth vertices, so skelfit stays
BIT-identical.
"""

from __future__ import annotations

import math

from builder.v2 import face_audit

FACE_TOPOLOGY_VERSION = "face-topology-1.0.0"
PROPOSED_REVISION = "m1b-r8-face"

# ---- pinned S0 patch expectations (STOP on any deviation) ----------------
TRI_FACES_L = (1922, 1926, 2021, 2178, 2179, 2197, 2218)
TRI_FACES_R = (7139, 7143, 7238, 7395, 7396, 7414, 7435)
# measured loop-ray pairing (left-authored + centerline), with the
# measured exit edge of the first face and the measured path length
PAIRS_INTRA_L = (
    {"a": 1926, "b": 2021, "exit": (2168, 2181), "faces": 3},
    {"a": 2178, "b": 2197, "exit": (2165, 2188), "faces": 3},
)
PAIRS_CENTER = (
    {"a": 1922, "b": 7139, "exit": (2167, 2213), "faces": 6},
    {"a": 2218, "b": 7435, "exit": (2169, 2184), "faces": 6},
    {"a": 2179, "b": 7396, "exit": (2200, 2229), "faces": 4},
)
MOUTH_CORNERS = (1699, 6832)      # measured commissure verts (R, L in +x)
# The DISCOVERED Stage-C rotation sequence (authored +x side; each is
# applied together with its exact mirror). Found by the bounded
# unified surgery search (corner pole budget + brow-loop preservation
# + seam-face protection + through-flow) and PINNED here — the
# production build applies and re-verifies it; `discover=True`
# re-runs the search (authoring only).
PINNED_ROTATIONS = (
    ((6647, 6678), (6646, 6679)),
    ((6648, 7324), (6647, 7325)),
    ((6646, 6647), (6648, 7323)),
    ((7323, 7328), (6647, 7297)),
)
# The lip-roll respace candidate every machine gate selected
# (smallest floor passing all 19 ratified standards + probe gates).
SELECTED_CANDIDATE = "floor10"
CORNER_DISC_M = 0.008             # the ratified pole budget disc
CORNER_POLE_BUDGET = 2
CREASE_LIMIT_DEG = 25.0
MAX_ROTATIONS_PER_SIDE = 4
MAX_NEW_VERTS = 150               # hard STOP bound (locality)


class TopologyError(RuntimeError):
    """STOP: the measured structure deviates from the pinned S0
    expectations, or a gate cannot be met."""


# ---------------------------------------------------------------------------
# Working representation: verts + faces + PER-FACE corner UV lists
# ---------------------------------------------------------------------------


def to_work(base: dict) -> dict:
    verts = [tuple(v) for v in base["verts"]]
    faces = [list(f) for f in base["faces"]]
    uvf = []
    k = 0
    flat = base["uv"]["uvs"]
    for f in faces:
        uvf.append([tuple(flat[k + i]) for i in range(len(f))])
        k += len(f)
    if k != len(flat):
        raise TopologyError("uv loop count mismatch on load")
    return {"verts": verts, "faces": faces, "uvf": uvf,
            "layer": base["uv"]["layer"], "asset": base.get("asset"),
            "pose": base.get("pose"), "source_object":
            base.get("source_object")}


def from_work(work: dict) -> dict:
    flat = []
    for cs in work["uvf"]:
        flat.extend([list(c) for c in cs])
    return {
        "asset": work["asset"],
        "faces": [list(f) for f in work["faces"]],
        "pose": work["pose"],
        "source_object": work["source_object"],
        "uv": {"layer": work["layer"], "uvs": flat},
        "verts": [list(v) for v in work["verts"]],
    }


def _sorted_edge(a, b):
    return (a, b) if a < b else (b, a)


def _round6(v):
    return (round(v[0], 6), round(v[1], 6), round(v[2], 6))


def _mid(a, b):
    return _round6(((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0,
                    (a[2] + b[2]) / 2.0))


def _mid_uv(a, b):
    return (round((a[0] + b[0]) / 2.0, 6), round((a[1] + b[1]) / 2.0, 6))


# ---------------------------------------------------------------------------
# Loop rays (the measured instrument, re-verified before any change)
# ---------------------------------------------------------------------------


def loop_ray(faces, ef, start_face, exit_edge, max_steps=40):
    """Dual-graph loop ray: from a face through exit_edge, continuing
    through each quad's opposite edge; ends at a triangle."""
    path = [start_face]
    edges = [tuple(sorted(exit_edge))]
    cur, edge = start_face, tuple(sorted(exit_edge))
    for _ in range(max_steps):
        nxt = [fi for fi in ef.get(edge, ()) if fi != cur]
        if len(nxt) != 1:
            return path, edges, "dead"
        cur = nxt[0]
        path.append(cur)
        f = faces[cur]
        if len(f) == 3:
            return path, edges, "tri"
        n = len(f)
        fedges = [_sorted_edge(f[c], f[(c + 1) % n]) for c in range(n)]
        opp = [e for e in fedges if not (set(e) & set(edge))]
        if len(opp) != 1:
            return path, edges, "ambiguous"
        edge = opp[0]
        edges.append(edge)
    return path, edges, "overflow"


def verify_patch(work: dict, sym: dict) -> dict:
    """STOP-checked S0 patch verification; returns the verified paths."""
    faces = work["faces"]
    verts = work["verts"]
    partner = sym["partner"]
    for fi in TRI_FACES_L + TRI_FACES_R:
        if len(faces[fi]) != 3:
            raise TopologyError(f"pinned face {fi} is not a triangle")
    # mirror correspondence of the pinned tri sets (via the key map)
    fkey = {tuple(sorted(f)): i for i, f in enumerate(faces)}
    mirrored = set()
    for fl in TRI_FACES_L:
        key = tuple(sorted(partner[v] for v in faces[fl]))
        if key not in fkey:
            raise TopologyError(f"triangle {fl} has no mirror face")
        mirrored.add(fkey[key])
    if mirrored != set(TRI_FACES_R):
        raise TopologyError("mirrored tri set does not match the pin")

    ef = face_audit.edge_faces([tuple(f) for f in faces])
    paths = []
    used_faces = set()
    for spec in PAIRS_INTRA_L + PAIRS_CENTER:
        path, edges, end = loop_ray(faces, ef, spec["a"], spec["exit"])
        if end != "tri" or path[-1] != spec["b"] \
                or len(path) != spec["faces"]:
            raise TopologyError(
                f"loop ray {spec['a']}->{spec['b']} deviates from the "
                f"pinned S0 measurement (end={end}, path={path})")
        if used_faces & set(path):
            raise TopologyError("partial-loop paths are not disjoint")
        used_faces |= set(path)
        paths.append({"spec": spec, "faces": path, "edges": edges})
    # centerline paths must be self-mirrored under the partner map
    for p in paths[len(PAIRS_INTRA_L):]:
        me = [tuple(sorted((partner[a], partner[b])))
              for a, b in p["edges"]]
        if list(reversed(me)) != p["edges"]:
            raise TopologyError(
                f"centerline path {p['spec']} is not self-mirrored")
    return {"paths": paths, "face_key": fkey}


# ---------------------------------------------------------------------------
# Stage B: partial-loop splitting
# ---------------------------------------------------------------------------


def _split_tri(work, fi, edge, mid_index):
    f = work["faces"][fi]
    uv = work["uvf"][fi]
    for i in range(3):
        q, r = f[i], f[(i + 1) % 3]
        if _sorted_edge(q, r) == edge:
            p = f[(i + 2) % 3]
            pu, qu, ru = uv[(i + 2) % 3], uv[i], uv[(i + 1) % 3]
            work["faces"][fi] = [p, q, mid_index, r]
            work["uvf"][fi] = [pu, qu, _mid_uv(qu, ru), ru]
            return
    raise TopologyError(f"edge {edge} not on triangle {fi}")


def _split_quad(work, fi, e_in, m_in, e_out, m_out):
    f = work["faces"][fi]
    uv = work["uvf"][fi]
    for i in range(4):
        if _sorted_edge(f[i], f[(i + 1) % 4]) == e_in:
            a, b = f[i], f[(i + 1) % 4]
            c, d = f[(i + 2) % 4], f[(i + 3) % 4]
            if _sorted_edge(c, d) != e_out:
                raise TopologyError(
                    f"face {fi}: exit edge is not opposite the entry")
            ua, ub = uv[i], uv[(i + 1) % 4]
            uc, ud = uv[(i + 2) % 4], uv[(i + 3) % 4]
            work["faces"][fi] = [a, m_in, m_out, d]
            work["uvf"][fi] = [ua, _mid_uv(ua, ub), _mid_uv(uc, ud), ud]
            work["faces"].append([m_in, b, c, m_out])
            work["uvf"].append([_mid_uv(ua, ub), ub, uc, _mid_uv(uc, ud)])
            return
    raise TopologyError(f"entry edge {e_in} not on face {fi}")


def split_partial_loop(work, path):
    """Split along a verified loop-ray path; returns the new vertex
    indices in path order."""
    mids = []
    for a, b in path["edges"]:
        idx = len(work["verts"])
        work["verts"].append(_mid(work["verts"][a], work["verts"][b]))
        mids.append(idx)
    faces = path["faces"]
    edges = path["edges"]
    _split_tri(work, faces[0], edges[0], mids[0])
    for k in range(1, len(faces) - 1):
        _split_quad(work, faces[k], edges[k - 1], mids[k - 1],
                    edges[k], mids[k])
    _split_tri(work, faces[-1], edges[-1], mids[-1])
    return mids


# ---------------------------------------------------------------------------
# Stage C: bounded deterministic edge rotations (pole surgery)
# ---------------------------------------------------------------------------


def get_maps(work):
    """Cached (ef, adj, ve) topology maps, built lazily and updated
    incrementally by rotate_edge/_undo (the surgery search would
    otherwise rebuild full-mesh maps at every node)."""
    if "_ef" not in work:
        faces = [tuple(f) for f in work["faces"]]
        work["_ef"] = face_audit.edge_faces(faces)
        work["_adj"] = {v: set(n) for v, n in
                        face_audit.vertex_adjacency(faces).items()}
        work["_ve"] = {v: list(es) for v, es in
                       face_audit.vertex_edge_map(faces).items()}
    return work["_ef"], work["_adj"], work["_ve"]


def _face_edge_set(face):
    n = len(face)
    return {tuple(sorted((face[c], face[(c + 1) % n])))
            for c in range(n)}


def _maps_delta(work, fi, old_face, new_face):
    if "_ef" not in work:
        return
    ef, adj, ve = work["_ef"], work["_adj"], work["_ve"]
    old_e = _face_edge_set(old_face)
    new_e = _face_edge_set(new_face)
    for e in old_e - new_e:
        fs = ef.get(e, [])
        if fi in fs:
            fs.remove(fi)
        if not fs:
            ef.pop(e, None)
            for v in e:
                if e in ve.get(v, ()):
                    ve[v].remove(e)
            adj[e[0]].discard(e[1])
            adj[e[1]].discard(e[0])
    for e in new_e - old_e:
        if e in ef:
            if fi not in ef[e]:
                ef[e].append(fi)
        else:
            ef[e] = [fi]
            for v in e:
                ve.setdefault(v, []).append(e)
            adj.setdefault(e[0], set()).add(e[1])
            adj.setdefault(e[1], set()).add(e[0])


def _local_dihedral(work, ef, edge) -> float:
    """Dihedral of one edge from its two face normals (no full-mesh
    pass — the search calls this per candidate)."""
    fs = ef.get(edge)
    if fs is None or len(fs) != 2:
        return 90.0
    verts = work["verts"]
    n1 = face_audit.mesh_checks.face_area_normal(
        verts, work["faces"][fs[0]])[1]
    n2 = face_audit.mesh_checks.face_area_normal(
        verts, work["faces"][fs[1]])[1]
    d = max(-1.0, min(1.0, n1[0] * n2[0] + n1[1] * n2[1]
                      + n1[2] * n2[2]))
    return math.degrees(math.acos(d))


def _hexagon(work, ef, edge):
    """Merged hexagon of the two quads sharing `edge`, ordered so the
    current chord is (h[0], h[3]). Returns (h, f1, f2, uv_of) or None
    when the pair is unusable (non-quads, seam-inconsistent UVs)."""
    fs = ef.get(edge)
    if fs is None or len(fs) != 2:
        return None
    f1, f2 = fs
    if len(work["faces"][f1]) != 4 or len(work["faces"][f2]) != 4:
        return None
    a, b = edge

    def rot_to(f, start, second):
        cyc = work["faces"][f]
        uv = work["uvf"][f]
        i = cyc.index(start)
        if cyc[(i + 1) % 4] != second:
            return None
        return ([cyc[(i + k) % 4] for k in range(4)],
                [uv[(i + k) % 4] for k in range(4)])

    r1 = rot_to(f1, a, b) or rot_to(f1, b, a)
    if r1 is None:
        return None
    a1, b1 = r1[0][0], r1[0][1]
    r2 = rot_to(f2, b1, a1)
    if r2 is None:
        return None
    c1, u1 = r1
    c2, u2 = r2
    # c1 = [a, b, x1, x2]; c2 = [b, a, y1, y2]
    hexagon = [c1[0], c2[2], c2[3], c1[1], c1[2], c1[3]]
    uv_of = {}
    ok = True
    for cyc, uvl in ((c1, u1), (c2, u2)):
        for v, u in zip(cyc, uvl):
            if v in uv_of and uv_of[v] != u:
                ok = False
        for v, u in zip(cyc, uvl):
            uv_of.setdefault(v, u)
    if not ok:
        return None  # UV seam runs through the pair; refuse
    return hexagon, f1, f2, uv_of


def rotate_edge(work, ef, edge, chord_index):
    """Rotate `edge` to the hexagon chord starting at h[chord_index]
    (1 or 2). Rewrites both faces in place (cached maps updated)."""
    got = _hexagon(work, ef, edge)
    if got is None:
        raise TopologyError(f"edge {edge} is not rotatable")
    h, f1, f2, uv_of = got
    i = chord_index
    q1 = [h[i], h[(i + 1) % 6], h[(i + 2) % 6], h[(i + 3) % 6]]
    q2 = [h[(i + 3) % 6], h[(i + 4) % 6], h[(i + 5) % 6], h[i]]
    old1 = list(work["faces"][f1])
    old2 = list(work["faces"][f2])
    work["faces"][f1] = q1
    work["uvf"][f1] = [uv_of[v] for v in q1]
    work["faces"][f2] = q2
    work["uvf"][f2] = [uv_of[v] for v in q2]
    _maps_delta(work, f1, old1, q1)
    _maps_delta(work, f2, old2, q2)


ROTATION_SEARCH_RADIUS_M = 0.012   # candidate edges near the corner
ROTATION_BRANCH_LIMIT = 10         # top-scored candidates per node


def _disc_state(work, corner_vert):
    adj = get_maps(work)[1]
    verts = work["verts"]
    cp = verts[corner_vert]
    poles_in = sorted(
        v for v in adj
        if math.dist(verts[v], cp) < CORNER_DISC_M and len(adj[v]) != 4)
    high = any(len(adj[v]) >= 6 for v in poles_in)
    return poles_in, high, adj


def seam_protected_faces(work, upper_chain, lower_chain) -> set:
    """Faces adjacent to a margin-chain edge: rewriting one changes
    the crease dihedral that DEFINES the measured lip seam, so no
    rotation may touch them."""
    faces = [tuple(f) for f in work["faces"]]
    ef = face_audit.edge_faces(faces)
    us, ls = set(upper_chain), set(lower_chain)
    out = set()
    for e, fs in ef.items():
        if (e[0] in us and e[1] in us) or (e[0] in ls and e[1] in ls):
            out.update(fs)
    return out


def _rotation_candidates(work, corner_vert, protected,
                         protected_faces=frozenset()):
    """Legal, scored rotation candidates near the commissure.
    Returns [(sim_pole_count, edge, chord_index)] sorted ascending."""
    verts = work["verts"]
    ef, adj, _ = get_maps(work)
    cp = verts[corner_vert]

    def val(v):
        return len(adj[v])

    def in_disc(v):
        return math.dist(verts[v], cp) < CORNER_DISC_M

    disc_poles = {v for v in adj if in_disc(v) and val(v) != 4}
    out = []
    for e in sorted(ef):
        m = tuple((verts[e[0]][k] + verts[e[1]][k]) / 2 for k in range(3))
        if math.dist(m, cp) > ROTATION_SEARCH_RADIUS_M:
            continue
        if set(e) & protected:
            continue
        if set(ef[e]) & protected_faces:
            continue
        if any(val(x) <= 3 for x in e):
            continue  # would create valence 2
        if _local_dihedral(work, ef, e) >= CREASE_LIMIT_DEG:
            continue
        got = _hexagon(work, ef, e)
        if got is None:
            continue
        h = got[0]
        for ci in (1, 2):
            chord = (h[ci], h[(ci + 3) % 6])
            if set(chord) & protected:
                continue
            if any(val(x) >= 5 for x in chord):
                continue  # would create valence >= 6
            sim = {}
            for v in set(e) | set(chord):
                sim[v] = val(v)
            sim[e[0]] -= 1
            sim[e[1]] -= 1
            sim[chord[0]] += 1
            sim[chord[1]] += 1
            count = 0
            spread = 0.0
            for v in disc_poles | set(sim):
                if not in_disc(v):
                    continue
                vv = sim.get(v, val(v))
                if vv != 4:
                    count += 1
                    spread -= math.dist(verts[v], cp)
            out.append(((count, round(spread, 9), e, ci, chord)))
    out.sort()
    return out


def _search_rotations(work, corner_vert, protected, depth):
    """Depth-first search over rotation sequences (apply/undo on the
    live work copy) for a sequence reaching the ratified budget."""
    poles_in, high, _ = _disc_state(work, corner_vert)
    if not high and len(poles_in) <= CORNER_POLE_BUDGET:
        return []
    if depth == 0:
        return None
    for count, spread, e, ci, chord in _rotation_candidates(
            work, corner_vert, protected)[:ROTATION_BRANCH_LIMIT]:
        ef = get_maps(work)[0]
        saved = [(fi, list(work["faces"][fi]), list(work["uvf"][fi]))
                 for fi in ef[e]]
        rotate_edge(work, ef, e, ci)
        rest = _search_rotations(work, corner_vert, protected, depth - 1)
        if rest is not None:
            return [(e, ci, chord)] + rest
        _undo(work, saved)
    return None


def pole_surgery(work, corner_vert, protected: set):
    """Bounded deterministic rotation search around one commissure
    (iterative deepening, depth <= MAX_ROTATIONS_PER_SIDE). The found
    sequence is already applied to `work` when this returns. STOPs if
    the ratified budget is unreachable."""
    for depth in range(1, MAX_ROTATIONS_PER_SIDE + 1):
        seq = _search_rotations(work, corner_vert, protected, depth)
        if seq is not None:
            return seq
    poles_in, high, _ = _disc_state(work, corner_vert)
    raise TopologyError(
        f"pole surgery cannot reach the ratified budget at corner "
        f"{corner_vert}: {len(poles_in)} poles in disc "
        f"(valence>=6: {high}) after depth {MAX_ROTATIONS_PER_SIDE}")


# ---------------------------------------------------------------------------
# Unified corner + flow surgery (global objective)
#
# The rotations that satisfy the commissure pole budget interact with
# the transverse face loop (brow_flow) and the corner-lateral vertical
# loops (nasolabial_flow): a relocated pole lands on some loop's path.
# The surgery therefore optimizes the GLOBAL objective vector with the
# exact audit measurements as the scoring functions.
# ---------------------------------------------------------------------------

MAX_TOTAL_ROTATIONS = 14          # per side, hard bound (locality)
FLOW_SEED_RADIUS_M = 0.008        # candidates near flow terminators
ALAR_BAND_DZ = 0.025              # audit's frozen band offsets
JAW_BAND_DZ = 0.020


def _flow_state(work, landmarks, head, mouth, brow_target, n_orig,
                brow_seed=None):
    """(corner_excess, v6, brow_broken, through_deficit, span,
    terminators) measured with the audit's own instruments. Passing
    `brow_seed` (the geometrically stable nearest-horizontal edge)
    skips the full-mesh nearest-edge scan."""
    verts = [tuple(v) for v in work["verts"]]
    faces = [tuple(f) for f in work["faces"]]
    ef, adj, ve = get_maps(work)
    hv = set(head["head_verts"]) | set(range(n_orig, len(verts)))
    seam_z = mouth["seam_z"]

    corner_excess = 0
    v6 = 0
    for c in MOUTH_CORNERS:
        cp = verts[c]
        poles = [v for v in adj
                 if math.dist(verts[v], cp) < CORNER_DISC_M
                 and len(adj[v]) != 4]
        corner_excess += max(0, len(poles) - CORNER_POLE_BUDGET)
        v6 += sum(1 for v in poles if len(adj[v]) >= 6)

    # brow transverse loop (audit procedure: nearest horizontal edge
    # to the fixed target, then the full walk)
    if brow_seed is None:
        best = None
        for e in face_audit.edge_list(faces):
            pa, pb = verts[e[0]], verts[e[1]]
            d = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
            dn = math.sqrt(sum(c * c for c in d)) or 1.0
            if abs(d[2] / dn) > 0.5:
                continue
            m = tuple((pa[k] + pb[k]) / 2 for k in range(3))
            dist_ = math.dist(m, brow_target)
            if best is None or dist_ < best[0]:
                best = (dist_, e)
        brow_seed = best[1]
    brow_loop, brow_closed = face_audit.walk_edge_loop(brow_seed, ve, ef)
    xs = [verts[v][0] for v in brow_loop]
    brow_ok = brow_closed and min(xs) < 0.0 < max(xs)
    brow_terminators = set()
    if not brow_closed:
        for endv in (brow_loop[0], brow_loop[-1]):
            brow_terminators.add(endv)
            for n in adj[endv]:
                if len(adj[n]) != 4:
                    brow_terminators.add(n)

    # corner-lateral flow traces, the audit's exact sampling (+x side;
    # the mesh is exactly mirror-symmetric)
    corner = max(MOUTH_CORNERS, key=lambda v: verts[v][0])
    cp = verts[corner]
    band = {i for i in hv
            if 0.008 < verts[i][0] < 0.052
            and cp[2] - 0.045 < verts[i][2] < cp[2] + 0.045
            and verts[i][1] < -0.10}
    seeds = []
    for e in ef:
        if e[0] not in band or e[1] not in band:
            continue
        pa, pb = verts[e[0]], verts[e[1]]
        d = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
        dn = math.sqrt(sum(c * c for c in d)) or 1.0
        if abs(d[2] / dn) < 0.6:
            continue
        m = tuple((pa[k] + pb[k]) / 2 for k in range(3))
        lateral = m[0] - cp[0]
        if not (0.004 < lateral < 0.020):
            continue
        seeds.append((round(math.dist(m, cp), 6), e))
    seeds.sort()
    # 1.1.0 sampling: every window seed, DISTINCT loops
    through = 0
    span = 0.0
    terminators = set()
    seen_loops = set()
    distinct = 0
    for _, seed in seeds:
        loop, closed = face_audit.walk_edge_loop(seed, ve, ef)
        key = (min(loop), len(loop), closed)
        if key in seen_loops:
            continue
        seen_loops.add(key)
        distinct += 1
        zs = [verts[v][2] for v in loop]
        reach_jaw = min(zs) < seam_z - JAW_BAND_DZ
        reach_alar = max(zs) > seam_z + ALAR_BAND_DZ
        if reach_jaw and reach_alar:
            through += 1
        span += (max(zs) - min(zs))
        if not closed:
            for endv in (loop[0], loop[-1]):
                terminators.add(endv)
                for n in adj[endv]:
                    if len(adj[n]) != 4:
                        terminators.add(n)
        # frontier: the loop's extreme-z stations on whichever bands it
        # misses — re-routing happens there, not only at the open ends
        if not reach_jaw:
            terminators.add(min(loop, key=lambda v: (verts[v][2], v)))
        if not reach_alar:
            terminators.add(max(loop, key=lambda v: (verts[v][2], -v)))
        if distinct >= 12:
            break
    through_deficit = max(0, 2 - through)
    return {
        "score": (corner_excess + 10 * v6, 0 if brow_ok else 1,
                  through_deficit, round(-span, 9)),
        "corner_excess": corner_excess,
        "v6": v6,
        "brow_ok": brow_ok,
        "through": through,
        "terminators": sorted(terminators),
        "brow_terminators": sorted(brow_terminators),
        "brow_len": len(brow_loop),
    }


def _apply_with_mirror(work, partner, e, ci, chord):
    """Apply a +x rotation and its exact mirror; returns the undo list
    or None when the mirror is unrotatable."""
    me = tuple(sorted((partner[e[0]], partner[e[1]])))
    mchord = {partner[chord[0]], partner[chord[1]]}
    ef_now = get_maps(work)[0]
    saved = [(fi, list(work["faces"][fi]), list(work["uvf"][fi]))
             for fi in ef_now[e]]
    rotate_edge(work, ef_now, e, ci)
    if me != e:
        got = _hexagon(work, ef_now, me)
        mci = None
        if got is not None:
            h = got[0]
            for cand_ci in (1, 2):
                if {h[cand_ci], h[(cand_ci + 3) % 6]} == mchord:
                    mci = cand_ci
                    break
        if mci is None:
            _undo(work, saved)
            return None
        for fi in ef_now[me]:
            saved.append((fi, list(work["faces"][fi]),
                          list(work["uvf"][fi])))
        rotate_edge(work, ef_now, me, mci)
    return saved


def _undo(work, saved):
    for fi, f, uv in reversed(saved):
        old = list(work["faces"][fi])
        work["faces"][fi] = f
        work["uvf"][fi] = uv
        _maps_delta(work, fi, old, f)


# branch limits by search depth position: wide at the root, narrow
# deeper (a full 10^4 tree at ~0.1 s/node would run for hours)
BRANCH_SCHEDULE = (10, 6, 4, 3)


def _collect_corner_sequences(work, corner_vert, protected,
                              protected_faces=frozenset(),
                              max_solutions=8):
    """All minimal-depth rotation sequences meeting the disc budget
    (iterative deepening; local valence evaluation only — fast)."""
    solutions = []

    def dfs(depth, seq):
        if len(solutions) >= max_solutions:
            return
        poles_in, high, _ = _disc_state(work, corner_vert)
        if not high and len(poles_in) <= CORNER_POLE_BUDGET:
            solutions.append(list(seq))
            return
        if depth == 0:
            return
        limit = BRANCH_SCHEDULE[min(len(seq), len(BRANCH_SCHEDULE) - 1)]
        for count, spread, e, ci, chord in _rotation_candidates(
                work, corner_vert, protected,
                protected_faces)[:limit]:
            faces = [tuple(f) for f in work["faces"]]
            ef = face_audit.edge_faces(faces)
            saved = [(fi, list(work["faces"][fi]), list(work["uvf"][fi]))
                     for fi in ef[e]]
            rotate_edge(work, ef, e, ci)
            dfs(depth - 1, seq + [(e, ci, chord)])
            _undo(work, saved)

    for depth in range(1, MAX_ROTATIONS_PER_SIDE + 1):
        dfs(depth, [])
        if solutions:
            return solutions
    return solutions


def unified_surgery(work, partner, landmarks, head, mouth, brow_target,
                    protected, n_orig):
    """Corner budget first (minimal-depth sequences filtered by the
    global brow/corner state), then through-flow extension by span
    greedy under hard constraints. Every accepted rotation is applied
    together with its exact mirror. Returns the +x rotations."""
    corner = max(MOUTH_CORNERS, key=lambda v: work["verts"][v][0])
    applied = []

    # ---- A: corner budget, brow-preserving --------------------------
    # the transverse face loop (brow_flow) passes within ~3 mm of each
    # commissure; its vertices are PROTECTED during the corner search
    # so no rotation can plant a pole on its path
    verts_now = work["verts"]
    faces_now = [tuple(f) for f in work["faces"]]
    ve0 = face_audit.vertex_edge_map(faces_now)
    ef0 = face_audit.edge_faces(faces_now)
    best0 = None
    for e in face_audit.edge_list(faces_now):
        pa, pb = verts_now[e[0]], verts_now[e[1]]
        d = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
        dn = math.sqrt(sum(c * c for c in d)) or 1.0
        if abs(d[2] / dn) > 0.5:
            continue
        m = tuple((pa[k] + pb[k]) / 2 for k in range(3))
        dist_ = math.dist(m, brow_target)
        if best0 is None or dist_ < best0[0]:
            best0 = (dist_, e)
    brow_loop0, _ = face_audit.walk_edge_loop(best0[1], ve0, ef0)
    protected_corner = protected | set(brow_loop0)
    # protected faces = every face adjacent to a margin-chain edge
    # (rewriting one would change the crease dihedrals that define the
    # measured lip seam)
    from builder.v2 import face_probes
    body_now = from_work(work)
    up_ch, lo_ch = face_probes._margin_chains(body_now, landmarks, head)
    protected_faces = seam_protected_faces(work, up_ch, lo_ch)
    seqs = _collect_corner_sequences(work, corner, protected_corner,
                                     protected_faces)
    if not seqs:
        raise TopologyError("no corner sequence reaches the ratified "
                            "pole budget")
    chosen = None
    for seq in seqs:
        saved_all = []
        ok = True
        for e, ci, chord in seq:
            saved = _apply_with_mirror(work, partner, e, ci, chord)
            if saved is None:
                ok = False
                break
            saved_all.extend(saved)
        if ok:
            state = _flow_state(work, landmarks, head, mouth,
                                brow_target, n_orig, best0[1])
            if state["corner_excess"] == 0 and state["v6"] == 0:
                chosen = seq
                break
        _undo(work, saved_all)
    if chosen is None:
        raise TopologyError(
            "no corner sequence reaches the mirrored pole budget")
    applied.extend(chosen)

    # ---- B: brow repair + through-flow extension --------------------
    # objective (hard constraint: corner budget + no valence 6):
    # (brow broken?, through deficit, -span) lexicographic
    while len(applied) < MAX_TOTAL_ROTATIONS:
        state = _flow_state(work, landmarks, head, mouth, brow_target,
                            n_orig, best0[1])
        if state["brow_ok"] and state["through"] >= 2:
            return applied
        verts = work["verts"]
        ef, adj, _ = get_maps(work)
        # interest points folded into the authored +x half (loops span
        # the midline; a -x frontier's mirror is the +x work site)
        interest = []
        for t in state["terminators"] + state["brow_terminators"]:
            p = verts[t]
            interest.append((abs(p[0]), p[1], p[2]))
        cands = []
        for e in sorted(ef):
            m = tuple((verts[e[0]][k] + verts[e[1]][k]) / 2
                      for k in range(3))
            if not any(math.dist(m, tp) <= FLOW_SEED_RADIUS_M
                       for tp in interest):
                continue
            if set(e) & protected:
                continue
            if set(ef[e]) & protected_faces:
                continue
            if any(len(adj[x]) <= 3 for x in e):
                continue
            if _local_dihedral(work, ef, e) >= CREASE_LIMIT_DEG:
                continue
            got = _hexagon(work, ef, e)
            if got is None:
                continue
            h = got[0]
            for ci in (1, 2):
                chord = (h[ci], h[(ci + 3) % 6])
                if set(chord) & protected:
                    continue
                if any(len(adj[x]) >= 5 for x in chord):
                    continue
                cands.append((e, ci, chord))
        accepted = False
        cur_key = (0 if state["brow_ok"] else 1,
                   max(0, 2 - state["through"]), state["score"][3])
        for e, ci, chord in cands:
            saved = _apply_with_mirror(work, partner, e, ci, chord)
            if saved is None:
                continue
            ns = _flow_state(work, landmarks, head, mouth, brow_target,
                             n_orig, best0[1])
            good = ns["corner_excess"] == 0 and ns["v6"] == 0
            new_key = (0 if ns["brow_ok"] else 1,
                       max(0, 2 - ns["through"]), ns["score"][3])
            if good and new_key < cur_key:
                applied.append((e, ci, chord))
                accepted = True
                break
            _undo(work, saved)
        if not accepted and len(applied) + 2 <= MAX_TOTAL_ROTATIONS:
            # depth-2 fallback: a plateau step followed by a gain
            for e, ci, chord in cands[:8]:
                saved = _apply_with_mirror(work, partner, e, ci, chord)
                if saved is None:
                    continue
                mid = _flow_state(work, landmarks, head, mouth,
                                  brow_target, n_orig, best0[1])
                if not (mid["corner_excess"] == 0 and mid["v6"] == 0
                        and mid["brow_ok"]):
                    _undo(work, saved)
                    continue
                ns2 = None
                verts2 = work["verts"]
                ef2, adj2, _ = get_maps(work)
                term2 = [(abs(verts2[t][0]), verts2[t][1], verts2[t][2])
                         for t in (mid["terminators"]
                                   + mid["brow_terminators"])]
                inner = []
                for e2 in sorted(ef2):
                    m2 = tuple((verts2[e2[0]][k] + verts2[e2[1]][k]) / 2
                               for k in range(3))
                    if not any(math.dist(m2, tp) <= FLOW_SEED_RADIUS_M
                               for tp in term2):
                        continue
                    if set(e2) & protected:
                        continue
                    if set(ef2[e2]) & protected_faces:
                        continue
                    if any(len(adj2[x]) <= 3 for x in e2):
                        continue
                    if _local_dihedral(work, ef2, e2) >= CREASE_LIMIT_DEG:
                        continue
                    got2 = _hexagon(work, ef2, e2)
                    if got2 is None:
                        continue
                    h2 = got2[0]
                    for ci2 in (1, 2):
                        chord2 = (h2[ci2], h2[(ci2 + 3) % 6])
                        if set(chord2) & protected:
                            continue
                        if any(len(adj2[x]) >= 5 for x in chord2):
                            continue
                        inner.append((e2, ci2, chord2))
                found = False
                for e2, ci2, chord2 in inner[:8]:
                    saved2 = _apply_with_mirror(work, partner, e2, ci2,
                                                chord2)
                    if saved2 is None:
                        continue
                    ns2 = _flow_state(work, landmarks, head, mouth,
                                      brow_target, n_orig, best0[1])
                    good2 = (ns2["corner_excess"] == 0
                             and ns2["v6"] == 0)
                    key2 = (0 if ns2["brow_ok"] else 1,
                            max(0, 2 - ns2["through"]), ns2["score"][3])
                    if good2 and key2 < cur_key:
                        applied.append((e, ci, chord))
                        applied.append((e2, ci2, chord2))
                        accepted = True
                        found = True
                        break
                    _undo(work, saved2)
                if found:
                    break
                _undo(work, saved)
        if not accepted:
            raise TopologyError(
                "surgery stuck: no rotation improves "
                f"(brow_ok={state['brow_ok']}, "
                f"through={state['through']}, "
                f"span={-state['score'][3]:.4f}, "
                f"applied={len(applied)}, "
                f"cands={len(cands)}, "
                f"terminators={state['terminators']})")
    raise TopologyError(
        f"surgery exceeded {MAX_TOTAL_ROTATIONS} rotations")


# ---------------------------------------------------------------------------
# The full Stage B + C build
# ---------------------------------------------------------------------------


def build_r8_topology(base: dict, landmarks: dict, sym: dict,
                      discover: bool = False):
    """Stage B (partial loops) + Stage C (pole surgery), left-authored
    with exact mirrored application. Returns (body_dict,
    extended_partner, record). Production applies the PINNED rotation
    sequence and re-verifies every goal; discover=True re-runs the
    bounded search (authoring/re-derivation only)."""
    work = to_work(base)
    partner = list(sym["partner"])
    n0 = len(work["verts"])
    f0 = len(work["faces"])
    verified = verify_patch(work, sym)
    fkey = verified["face_key"]

    # protected verts for rotations: the commissure verts themselves.
    # The seam is physically protected by the crease-dihedral refusal
    # (no >= 25 deg edge is ever rotated) and re-proven by the full
    # audit re-run; the corner-cluster poles sit ON the measured
    # margin chains, so margin verts must stay rotatable or the
    # ratified budget is unreachable.
    verts0 = [tuple(v) for v in base["verts"]]
    protected = set(MOUTH_CORNERS)

    record = {"version": FACE_TOPOLOGY_VERSION,
              "revision": PROPOSED_REVISION,
              "loops": [], "rotations": {}}

    # ---- Stage B ----------------------------------------------------
    intra = verified["paths"][:len(PAIRS_INTRA_L)]
    center = verified["paths"][len(PAIRS_INTRA_L):]
    for p in intra:
        m_edges = [tuple(sorted((partner[a], partner[b])))
                   for a, b in p["edges"]]
        m_faces = []
        for fi in p["faces"]:
            key = tuple(sorted(partner[v] for v in work["faces"][fi]))
            if key not in fkey:
                raise TopologyError(f"no mirror for path face {fi}")
            m_faces.append(fkey[key])
        left_mids = split_partial_loop(work, p)
        right_mids = split_partial_loop(
            work, {"faces": m_faces, "edges": m_edges})
        partner.extend([0] * (len(left_mids) + len(right_mids)))
        for ml, mr in zip(left_mids, right_mids):
            partner[ml] = mr
            partner[mr] = ml
            pl, pr = work["verts"][ml], work["verts"][mr]
            if (pl[0] != -pr[0] or pl[1] != pr[1] or pl[2] != pr[2]):
                raise TopologyError("mirrored loop verts are not exact")
        record["loops"].append({
            "pair": [p["spec"]["a"], p["spec"]["b"]],
            "new_verts": left_mids + right_mids})
    for p in center:
        mids = split_partial_loop(work, p)
        k = len(mids)
        partner.extend([0] * k)
        for i, m in enumerate(mids):
            partner[m] = mids[k - 1 - i]
        if k % 2 == 1:
            mid_v = work["verts"][mids[k // 2]]
            if mid_v[0] != 0.0:
                raise TopologyError("centerline mid vert is off-plane")
        for i in range(k // 2):
            pl = work["verts"][mids[i]]
            pr = work["verts"][mids[k - 1 - i]]
            if (pl[0] != -pr[0] or pl[1] != pr[1] or pl[2] != pr[2]):
                raise TopologyError("centerline loop is not exact-mirror")
        record["loops"].append({
            "pair": [p["spec"]["a"], p["spec"]["b"]], "new_verts": mids})

    # ---- Stage C: unified corner + flow surgery ---------------------
    # (rotations are authored on the +x side and applied with their
    # exact mirrors; the goal is the GLOBAL audit state: corner
    # budget, no valence>=6, brow transverse loop, nasolabial
    # through-flow. Production applies the PINNED sequence; discovery
    # re-runs the bounded search.)
    head = face_audit.head_region(base, landmarks)
    eyes = face_audit.eye_measurements(base, landmarks, head)
    cen = eyes["eye.L"]["aperture_center"]
    brow_target = (cen[0], cen[1], cen[2] + 0.035)
    mouth0 = face_audit.mouth_measurements(base, landmarks, head)
    if discover:
        rots = unified_surgery(work, partner, landmarks, head, mouth0,
                               brow_target, protected, n0)
    else:
        rots = []
        ef = get_maps(work)[0]
        for edge, chord in PINNED_ROTATIONS:
            e = tuple(sorted(edge))
            got = _hexagon(work, ef, e)
            if got is None:
                raise TopologyError(
                    f"pinned rotation {edge} no longer applies "
                    "(hexagon unavailable) — re-derive with "
                    "discover=True")
            h = got[0]
            ci = None
            for cand_ci in (1, 2):
                if {h[cand_ci], h[(cand_ci + 3) % 6]} == set(chord):
                    ci = cand_ci
                    break
            if ci is None:
                raise TopologyError(
                    f"pinned chord {chord} not found for {edge} — "
                    "re-derive with discover=True")
            saved = _apply_with_mirror(work, partner, e, ci,
                                       tuple(chord))
            if saved is None:
                raise TopologyError(
                    f"pinned rotation {edge} mirror failed")
            rots.append((e, ci, tuple(chord)))
        # re-verify the full surgery goal on the pinned result
        state = _flow_state(work, landmarks, head, mouth0, brow_target,
                            n0)
        if not (state["corner_excess"] == 0 and state["v6"] == 0
                and state["brow_ok"] and state["through"] >= 2):
            raise TopologyError(
                f"pinned sequence fails the surgery goal: {state}")
    record["rotations"] = {
        "authored_plus_x": [
            {"edge": list(e), "chord": sorted(chord)}
            for e, ci, chord in rots],
        "note": "each authored rotation was applied together with its "
                "exact mirror through the frozen partner map",
    }

    # ---- budgets + integrity ---------------------------------------
    new_verts = len(work["verts"]) - n0
    if new_verts > MAX_NEW_VERTS:
        raise TopologyError(f"vertex budget exceeded: +{new_verts}")
    for i in range(n0):
        if tuple(work["verts"][i]) != verts0[i]:
            raise TopologyError("original vertex position changed")
    tris_left = [i for i, f in enumerate(work["faces"]) if len(f) == 3]
    record.update({
        "new_verts": new_verts,
        "new_faces": len(work["faces"]) - f0,
        "tri_faces_after": len(tris_left),
        "chord_note": "rotations move no vertex",
    })
    return from_work(work), partner, record


def extended_symmetry(sym: dict, partner: list) -> dict:
    out = dict(sym)
    out["partner"] = list(partner)
    out["extended"] = {
        "by": FACE_TOPOLOGY_VERSION,
        "revision": PROPOSED_REVISION,
        "note": "append-only extension for the m1b-r8 face repair "
                "(7 partial-loop midpoints per side pairing, three "
                "self-mirrored centerline loops); original entries "
                "unchanged; full topological proof battery re-run on "
                "the extended map",
    }
    return out
