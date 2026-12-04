"""Deterministic bilateral symmetry map: seeding, PROOF, symmetrization.

Pure math, no bpy. This is the M1A-R4-S1 hard gate: a geometry-seeded
mirror pairing is only ever a CANDIDATE — before the map may be frozen
into `symmetry_map.json`, `verify_symmetry_map` must prove the full
topological correspondence (bijection, involution, opposite side,
valence, mirrored one-ring, mirrored edges, legitimate centerline
self-pairs, digit/limb isolation, no unmatched vertices) with the hard
10 mm pairing ceiling. Any failure is a STOP for ingestion — the
factory never guesses or silently repairs a symmetry map.

The frozen map is the permanent contract for mirrored weights and
mirrored morph targets on the canonical production topology.
"""

from __future__ import annotations

import heapq
import math

# Hard FAIL ceiling for the seeded mirror-pair distance (metres). Never
# a clamp: a vertex whose mirror candidate is farther than this makes
# the whole map unprovable.
MIRROR_MAX_DISTANCE = 0.010

# A self-paired vertex sits within half the pairing ceiling of the
# mirror plane (its distance to its own mirror image is 2*|x|).
CENTERLINE_MAX_ABS_X = MIRROR_MAX_DISTANCE / 2.0


def vertex_adjacency(vert_count: int, faces) -> list[list[int]]:
    """Sorted one-ring neighbour lists from the face list."""
    neighbours: list[set[int]] = [set() for _ in range(vert_count)]
    for face in faces:
        n = len(face)
        for corner in range(n):
            a, b = face[corner], face[(corner + 1) % n]
            neighbours[a].add(b)
            neighbours[b].add(a)
    return [sorted(ring) for ring in neighbours]


def _grid_key(point, cell: float):
    return (
        int(math.floor(point[0] / cell)),
        int(math.floor(point[1] / cell)),
        int(math.floor(point[2] / cell)),
    )


def build_symmetry_map(verts, max_distance: float = MIRROR_MAX_DISTANCE) -> dict:
    """Geometry-SEEDED candidate pairing (greedy ascending distance).

    Mirrors every vertex across the x = mean-x plane and greedily matches
    mutually nearest vertices in ascending-distance order (deterministic
    tie-break on vertex indices). Self-pairs are allowed — they are what
    legitimate centerline vertices produce. Distance alone NEVER freezes
    the map; callers must pass the result through `verify_symmetry_map`.

    Returns {"partner": list[int], "pair_distance": list[float],
    "seed_center_x": float}. Raises ValueError if any vertex has no
    candidate within max_distance (the hard ceiling, not a clamp).
    """
    count = len(verts)
    center_x = sum(v[0] for v in verts) / count

    cell = max(max_distance, 1e-6)
    grid: dict[tuple[int, int, int], list[int]] = {}
    for index, v in enumerate(verts):
        grid.setdefault(_grid_key(v, cell), []).append(index)

    def candidates(index):
        """(distance, other) for all verts within max_distance of the
        mirrored position, ascending, deterministic."""
        x, y, z = verts[index]
        mirrored = (2.0 * center_x - x, y, z)
        found = []
        cx, cy, cz = _grid_key(mirrored, cell)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for other in grid.get((cx + dx, cy + dy, cz + dz), ()):
                        ox, oy, oz = verts[other]
                        dist = math.sqrt(
                            (mirrored[0] - ox) ** 2
                            + (mirrored[1] - oy) ** 2
                            + (mirrored[2] - oz) ** 2
                        )
                        if dist <= max_distance:
                            found.append((dist, other))
        found.sort()
        return found

    all_candidates = []
    for index in range(count):
        cands = candidates(index)
        if not cands:
            raise ValueError(
                f"vertex {index} at {verts[index]} has no mirror candidate within "
                f"{max_distance} m — the {max_distance * 1000:.0f} mm ceiling is a hard FAIL, not a clamp"
            )
        all_candidates.append(cands)

    # Greedy ascending-distance matching over a heap; when a vertex's
    # best candidate is already taken, its next candidate is pushed.
    partner = [-1] * count
    heap = []
    cursor = [0] * count
    for index in range(count):
        dist, other = all_candidates[index][0]
        heap.append((dist, index, other))
    heapq.heapify(heap)

    while heap:
        dist, index, other = heapq.heappop(heap)
        if partner[index] != -1:
            continue
        if partner[other] == -1:
            partner[index] = other
            partner[other] = index
            continue
        # candidate taken — push this vertex's next still-free candidate
        # (skipped candidates are permanently taken, so never revisited);
        # if none remain the vertex stays unmatched and verify reports it
        while cursor[index] + 1 < len(all_candidates[index]):
            cursor[index] += 1
            ndist, nother = all_candidates[index][cursor[index]]
            if partner[nother] == -1:
                heapq.heappush(heap, (ndist, index, nother))
                break

    distances = []
    for index in range(count):
        other = partner[index]
        if other == -1:
            distances.append(float("inf"))
            continue
        x, y, z = verts[index]
        ox, oy, oz = verts[other]
        distances.append(
            math.sqrt((2.0 * center_x - x - ox) ** 2 + (y - oy) ** 2 + (z - oz) ** 2)
        )

    return {"partner": partner, "pair_distance": distances, "seed_center_x": center_x}


def geodesic_field(verts, adjacency, source: int) -> list[float]:
    """Euclidean-edge-length Dijkstra distance field from one vertex."""
    dist = [math.inf] * len(verts)
    dist[source] = 0.0
    heap = [(0.0, source)]
    while heap:
        d, v = heapq.heappop(heap)
        if d > dist[v]:
            continue
        vx, vy, vz = verts[v]
        for n in adjacency[v]:
            nx, ny, nz = verts[n]
            nd = d + math.sqrt((vx - nx) ** 2 + (vy - ny) ** 2 + (vz - nz) ** 2)
            if nd < dist[n]:
                dist[n] = nd
                heapq.heappush(heap, (nd, n))
    return dist


def bfs_ball(adjacency, seed: int, rings: int) -> set[int]:
    """All vertices within `rings` graph edges of seed (seed included)."""
    seen = {seed}
    frontier = {seed}
    for _ in range(rings):
        nxt: set[int] = set()
        for v in frontier:
            nxt.update(adjacency[v])
        nxt -= seen
        if not nxt:
            break
        seen |= nxt
        frontier = nxt
    return seen


# The canonical fingertip vertices (identical on every archived
# stage r4/r6/r7/r8 and the canonical revision — hands are
# byte-identical through the whole promotion chain; pinned by
# tests against the landmark-free detector).
FROZEN_TIP_VERTS = {
    "left": {"thumb": 9921, "index": 9858, "middle": 9650,
             "ring": 10125, "little": 9903},
    "right": {"thumb": 4625, "index": 4562, "middle": 4354,
              "ring": 4829, "little": 4607},
}


def find_fingertips(verts, adjacency, landmarks=None) -> dict:
    """Deterministic fingertip detection on the production base topology.

    Local maxima (over the 2-ring) of the geodesic field from the
    highest vertex (head top) are the anatomical extremities. Hand
    extremities are isolated by field range, then deduplicated so each
    digit keeps its single deepest vertex. Digits are named thumb/
    index/middle/ring/little per side: the thumb tip is the hand
    extremity nearest the body midline (smallest |x|); the remaining
    four order index->little by ascending y (front to back in the
    -Y-facing A-pose).

    Returns {"left": {digit: vertex}, "right": {...}, "head_top": v}
    where "left" is the character's left (+X). Raises ValueError if
    exactly five digits per side cannot be established — a STOP.
    """
    head_top = max(range(len(verts)), key=lambda i: (verts[i][2], i))

    # LB-1B1 instrument revision (disclosed): when the frozen v1
    # landmarks are provided, the tips are the FROZEN canonical tip
    # vertices (validated against the frozen `<digit>_tip` landmark
    # sets). The landmark-free detector below decides micro-ties
    # between ADJACENT tip verts by micrometer-level geodesic path
    # differences THROUGH THE TORSO — a chest/shoulder proportion
    # morph measurably flipped the middle/ring tip to a neighboring
    # vertex, shifted the digit weight masks a ring, and blew the
    # fist past the frozen 2.8 stretch ceiling. The pinned indices
    # are what the detector finds on the canonical body AND on every
    # archived stage r4/r6/r7/r8 (hands byte-identical through the
    # whole chain; regression-tested), so canonical/stage weight
    # generation is byte-identical while morphed bodies get STABLE
    # digit masks under every proportion vector.
    if landmarks is not None:
        for side_name, side in (("left", ".L"), ("right", ".R")):
            for digit, v in FROZEN_TIP_VERTS[side_name].items():
                if v not in landmarks["sets"][f"{digit}_tip{side}"]:
                    raise ValueError(
                        f"frozen {digit}{side} tip vertex {v} is not "
                        "inside its landmark tip set — landmark "
                        "contract drift, STOP")
        return {"left": dict(FROZEN_TIP_VERTS["left"]),
                "right": dict(FROZEN_TIP_VERTS["right"]),
                "head_top": head_top}

    field = geodesic_field(verts, adjacency, head_top)

    maxima = [
        v
        for v in range(len(verts))
        if all(field[v] >= field[u] for u in bfs_ball(adjacency, v, 2) - {v})
    ]

    # Landmark-free detection: hands sit in a well-separated geodesic
    # band (a fixed fraction of the maximum field on the ~1.64 m
    # canonical body).
    lo = 0.55 * max(f for f in field if math.isfinite(f))
    hi = 0.75 * max(f for f in field if math.isfinite(f))

    def digits_for_band(band_lo, band_hi):
        hand_maxima = [v for v in maxima
                       if band_lo <= field[v] <= band_hi]
        out = {}
        for side_name, sign in (("left", 1.0), ("right", -1.0)):
            side = sorted(
                (v for v in hand_maxima if verts[v][0] * sign > 0.0),
                key=lambda v: (-field[v], v),
            )
            # Deduplicate maxima of the same digit (graph-close).
            kept: list[int] = []
            for v in side:
                if all(v not in bfs_ball(adjacency, k, 6) for k in kept):
                    kept.append(v)
            out[side_name] = kept
        return out

    # Deterministic band-widening fallback (same LB-1B1 rationale as
    # the landmark-informed band; applies to the landmark-less path
    # too, e.g. validate_weights): widen symmetrically up to twice —
    # the canonical body resolves on the first attempt, so canonical
    # behavior is byte-identical.
    result = None
    for widen in (1.0, 1.08, 1.16):
        cand = digits_for_band(lo / widen, hi * widen)
        if len(cand["left"]) == 5 and len(cand["right"]) == 5:
            result = cand
            break
    if result is None:
        cand = digits_for_band(lo, hi)
        raise ValueError(
            f"fingertip detection found {len(cand['left'])} digits on the left "
            f"hand (need exactly 5) — STOP, symmetry/digit proof cannot proceed"
        )

    tips = {}
    for side_name in ("left", "right"):
        digits = result[side_name]
        thumb = min(digits, key=lambda v: (abs(verts[v][0]), v))
        rest = sorted((v for v in digits if v != thumb), key=lambda v: (verts[v][1], v))
        tips[side_name] = {
            "thumb": thumb,
            "index": rest[0],
            "middle": rest[1],
            "ring": rest[2],
            "little": rest[3],
        }
    return {"left": tips["left"], "right": tips["right"], "head_top": head_top}


DIGIT_BALL_RINGS = 9  # covers a digit without reaching the neighbouring one


def verify_symmetry_map(verts, faces, partner, max_distance: float = MIRROR_MAX_DISTANCE) -> list[dict]:
    """The full S1 topological proof battery. Returns [check dicts]
    shaped like mesh_checks results ({name, ok, expected, actual}).

    Every check must pass before a symmetry map may be frozen.
    """
    count = len(verts)
    adjacency = vertex_adjacency(count, faces)
    checks: list[dict] = []

    def check(name, ok, expected, actual):
        checks.append({"name": name, "ok": bool(ok), "expected": expected, "actual": actual})

    unmatched = [v for v in range(count) if not (0 <= partner[v] < count)]
    check("no_unmatched_vertices", not unmatched, [], unmatched[:8])
    if unmatched:
        return checks  # nothing below is meaningful

    # Bijection: partner[] is a permutation (no duplicate partner claims).
    image = set(partner)
    check("bijection", len(image) == count, count, len(image))

    involution_bad = [v for v in range(count) if partner[partner[v]] != v]
    check("involution", not involution_bad, [], involution_bad[:8])

    # Hard distance ceiling about the exact mirror plane implied by the
    # pairing (x_i + x_j)/2 average — reported against x=0 canonical
    # convention: distance between vert i and mirrored partner.
    center_x = sum(v[0] for v in verts) / count
    worst = 0.0
    over_cap = []
    for v in range(count):
        x, y, z = verts[v]
        ox, oy, oz = verts[partner[v]]
        dist = math.sqrt((2.0 * center_x - x - ox) ** 2 + (y - oy) ** 2 + (z - oz) ** 2)
        worst = max(worst, dist)
        if dist > max_distance:
            over_cap.append((v, partner[v], round(dist, 6)))
    check("max_pair_distance_within_10mm", not over_cap, f"<= {max_distance}", round(worst, 6))

    # Opposite side (or legitimate centerline self-pair).
    side_bad = []
    self_pairs = []
    for v in range(count):
        p = partner[v]
        if p == v:
            self_pairs.append(v)
            continue
        dx_v = verts[v][0] - center_x
        dx_p = verts[p][0] - center_x
        # Both may sit within the centerline band; otherwise signs must oppose.
        if abs(dx_v) > CENTERLINE_MAX_ABS_X or abs(dx_p) > CENTERLINE_MAX_ABS_X:
            if not (dx_v * dx_p < 0.0):
                side_bad.append((v, p))
    check("opposite_side_pairing", not side_bad, [], side_bad[:8])

    centerline_bad = [
        v for v in self_pairs if abs(verts[v][0] - center_x) > CENTERLINE_MAX_ABS_X
    ]
    check(
        "centerline_self_pairs_legitimate",
        not centerline_bad,
        f"self-pairs only within |x| <= {CENTERLINE_MAX_ABS_X}",
        {"self_pairs": len(self_pairs), "violations": centerline_bad[:8]},
    )

    valence_bad = [
        v for v in range(count) if len(adjacency[v]) != len(adjacency[partner[v]])
    ]
    check("matching_vertex_valence", not valence_bad, [], valence_bad[:8])

    # Mirrored one-ring: partner's neighbourhood == mapped neighbourhood.
    ring_bad = []
    for v in range(count):
        mapped = sorted(partner[n] for n in adjacency[v])
        if mapped != adjacency[partner[v]]:
            ring_bad.append(v)
    check("mirrored_one_ring_topology", not ring_bad, [], ring_bad[:8])

    # Every source edge maps to a real counterpart edge.
    edge_set = set()
    for face in faces:
        n = len(face)
        for corner in range(n):
            a, b = face[corner], face[(corner + 1) % n]
            edge_set.add((a, b) if a < b else (b, a))
    edge_bad = []
    for a, b in edge_set:
        ma, mb = partner[a], partner[b]
        key = (ma, mb) if ma < mb else (mb, ma)
        if key not in edge_set:
            edge_bad.append(((a, b), key))
    check("mirrored_edges_exist", not edge_bad, [], edge_bad[:8])

    # Digit + limb isolation. Fingertips are detected deterministically;
    # each left digit tip must map to the SAME-NAMED right digit tip, the
    # digit balls must map exactly, and per-hand digit balls must be
    # pairwise disjoint. Cross-limb integrity additionally pins the two
    # foot regions onto each other.
    try:
        tips = find_fingertips(verts, adjacency)
    except ValueError as exc:
        check("digit_isolation", False, "5 digits per hand", str(exc))
        return checks

    digit_map_bad = []
    ball_map_bad = []
    for digit in ("thumb", "index", "middle", "ring", "little"):
        left_tip = tips["left"][digit]
        right_tip = tips["right"][digit]
        if partner[left_tip] != right_tip:
            digit_map_bad.append((digit, left_tip, partner[left_tip], right_tip))
            continue
        left_ball = bfs_ball(adjacency, left_tip, DIGIT_BALL_RINGS)
        right_ball = bfs_ball(adjacency, right_tip, DIGIT_BALL_RINGS)
        if {partner[v] for v in left_ball} != right_ball:
            ball_map_bad.append(digit)
    check("no_cross_finger_pairing", not digit_map_bad, [], digit_map_bad)
    check("digit_ball_correspondence", not ball_map_bad, [], ball_map_bad)

    overlap_bad = []
    for side in ("left", "right"):
        balls = {
            digit: bfs_ball(adjacency, tips[side][digit], DIGIT_BALL_RINGS)
            for digit in ("thumb", "index", "middle", "ring", "little")
        }
        names = sorted(balls)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                if balls[a] & balls[b]:
                    overlap_bad.append((side, a, b))
    check("digit_balls_disjoint", not overlap_bad, [], overlap_bad)

    # Cross-limb: lowest-z extremity per side (a toe tip) must map to the
    # opposite foot, and its region ball must correspond under the map.
    limb_bad = []
    left_toe = min(
        (v for v in range(count) if verts[v][0] - center_x > CENTERLINE_MAX_ABS_X),
        key=lambda v: (verts[v][2], v),
    )
    mapped_toe = partner[left_toe]
    if verts[mapped_toe][0] - center_x >= 0.0:
        limb_bad.append(("toe_maps_to_opposite_side", left_toe, mapped_toe))
    else:
        left_foot = bfs_ball(adjacency, left_toe, 12)
        right_foot = bfs_ball(adjacency, mapped_toe, 12)
        if {partner[v] for v in left_foot} != right_foot:
            limb_bad.append(("foot_ball_correspondence", left_toe, mapped_toe))
    check("no_cross_limb_pairing", not limb_bad, [], limb_bad)

    return checks


def symmetrize(verts, partner) -> list[tuple[float, float, float]]:
    """Pair-average positions into exact bilateral symmetry about x=0.

    For a pair (i, j): the canonical position of i is the average of i
    and the x-mirror of j; j gets the exact x-mirror of i's result.
    Self-paired centerline vertices land on x=0 exactly. Topology,
    index order and UVs are untouched — positions only.
    """
    count = len(verts)
    result: list[tuple[float, float, float] | None] = [None] * count
    for v in range(count):
        p = partner[v]
        if result[v] is not None:
            continue
        x, y, z = verts[v]
        ox, oy, oz = verts[p]
        if p == v:
            result[v] = (0.0, (y + oy) / 2.0, (z + oz) / 2.0)
            continue
        ax = (x - ox) / 2.0
        ay = (y + oy) / 2.0
        az = (z + oz) / 2.0
        # deterministic canonical orientation: the vertex with the
        # lexicographically smaller index keeps its own side's sign
        result[v] = (ax, ay, az)
        result[p] = (-ax, ay, az)
    return [r for r in result]  # type: ignore[misc]


def max_symmetrization_movement(verts, symmetrized) -> float:
    worst = 0.0
    for (x, y, z), (nx, ny, nz) in zip(verts, symmetrized):
        worst = max(worst, math.sqrt((x - nx) ** 2 + (y - ny) ** 2 + (z - nz) ** 2))
    return worst
