"""Hand topology and skinning, measured rather than eyeballed.

PURE PYTHON OVER A MESH DESCRIPTION. The Blender harness extracts
vertices, faces, weights and digit labels; every judgement about them
is made here, where a unit test can construct the exact hand that
breaks a rule.

THE FIVE MEASUREMENTS AND THE MISTAKE EACH ONE ENCODES.

  * THE WEBBING FRACTION IS SIGNED. Measured unsigned, this rig read
    as webbed "0.428 of the way up both digits" -- and every bridging
    face is in fact BEHIND the finger roots, where fingers are
    supposed to be joined. Negative is behind the root; positive is up
    the finger and is a web.

  * THE DISTAL GAP IS MEASURED ABOVE THE CROTCH. Measured through the
    crotch, where fingers touch by construction, every hand ever
    modelled reads as welded.

  * PALM VERTICES CARRY NO DIGIT LABEL. A vertex dominated by the
    palm bone belongs to no digit, so it cannot raise a cross-digit
    false positive. This is q10's insight and it is what makes the
    cross-digit measurement usable at all.

  * ASPECT RATIO IS LONGEST EDGE OVER SHORTEST ALTITUDE, which is
    what a sliver actually is. The face that fails it on the Quest
    tiers is 10.81mm long with an area of 1.72mm2, and it sits on the
    density cliff at the boundary of the protected region.

  * A SPIKE IS A VERTEX FAR FROM ITS OWN NEIGHBOURS, not a vertex far
    from the origin. v19908 was weighted 1.000 to LeftUpperArm -- a
    bone that is a stranger to every mesh neighbour it has -- and the
    A-posed master hid it completely, because nothing deforms at rest.
"""
from __future__ import annotations

import math

#: A skin weight below this is not driving anything.
WEIGHT_FLOOR = 0.05


def _distance(a, b) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2
                         for x, y in zip(a, b)))


def _sub(a, b):
    return [float(x) - float(y) for x, y in zip(a, b)]


def _dot(a, b) -> float:
    return sum(float(x) * float(y) for x, y in zip(a, b))


def _norm(a) -> float:
    return math.sqrt(_dot(a, a))


def triangle_aspect(p0, p1, p2):
    """Longest edge over shortest altitude.

    A degenerate triangle has no altitude, so it returns infinity
    rather than dividing by zero: a face with no area is the worst
    possible sliver, and reporting it as 0.0 would make it the best.
    """
    edges = [_distance(p0, p1), _distance(p1, p2), _distance(p2, p0)]
    longest = max(edges)
    s = sum(edges) / 2.0
    under = s * (s - edges[0]) * (s - edges[1]) * (s - edges[2])
    area = math.sqrt(under) if under > 0 else 0.0
    if area <= 0:
        return float("inf"), 0.0
    shortest_altitude = 2.0 * area / longest
    return longest / shortest_altitude, area


def owner_of(weights, digit_bones, palm_bones=()) -> str | None:
    """Which digit dominates this vertex, or None for the palm.

    `digit_bones` maps a bone name to a digit key. It comes from the
    anatomy contract, so nothing here knows how many digits a hand
    has, or that a hand has a thumb.
    """
    if not weights:
        return None
    name, weight = max(weights.items(), key=lambda kv: kv[1])
    if name in set(palm_bones):
        return None
    return digit_bones.get(name)


def cross_digit(weights, owner, digit_bones,
                floor=WEIGHT_FLOOR) -> dict:
    """The largest influence this vertex takes from another digit."""
    worst, worst_from = 0.0, None
    for name, weight in (weights or {}).items():
        if float(weight) < floor:
            continue
        other = digit_bones.get(name)
        if other is None or other == owner:
            continue
        if float(weight) > worst:
            worst, worst_from = float(weight), other
    return {"weight": round(worst, 6), "from": worst_from}


def analyse_skinning(vertices, weights, digit_bones,
                     palm_bones=(), floor=WEIGHT_FLOOR,
                     vertex_digit=None) -> dict:
    """Cross-digit and cross-hand influence, and weight sums.

    `vertex_digit` (vertex -> "Left:Index", or None for palm / web) is
    INDEPENDENT anatomical membership -- which finger the vertex sits
    on, established from geometry and connectivity, not from these
    weights.  When it is given it is the owner.  Without it the owner
    is the vertex's own dominant bone, and that reading cannot see the
    worst case: a vertex carried wholly by the neighbouring finger is
    its "owner" there and scores 0.0 (lord-z dr-0450/0451, 2026-11-05).
    The result says which was used (`owner_from`).

    `digit_bones` maps bone -> "Left:Index". The side is part of the
    key so cross-HAND influence is a comparison of the prefix rather
    than a second table.
    """
    worst_cross_digit = 0.0
    worst_cross_hand = 0.0
    min_sum, max_sum = None, None
    offenders = []
    for index in vertices:
        vertex_weights = weights.get(index) or {}
        total = sum(float(v) for v in vertex_weights.values())
        min_sum = total if min_sum is None else min(min_sum, total)
        max_sum = total if max_sum is None else max(max_sum, total)
        if vertex_digit is not None:
            owner = vertex_digit.get(index)
        else:
            owner = owner_of(vertex_weights, digit_bones, palm_bones)
        if owner is None:
            continue
        side = owner.split(":")[0]
        found = cross_digit(vertex_weights, owner, digit_bones, floor)
        if found["weight"] > 0 and found["from"]:
            if found["from"].split(":")[0] == side:
                if found["weight"] > worst_cross_digit:
                    worst_cross_digit = found["weight"]
                    offenders.append({"vertex": index, "owner": owner,
                                      **found})
        for name, weight in vertex_weights.items():
            if float(weight) < floor:
                continue
            other = digit_bones.get(name)
            if other and other.split(":")[0] != side:
                worst_cross_hand = max(worst_cross_hand, float(weight))
    return {
        "max_cross_digit_weight": round(worst_cross_digit, 6),
        "worst_cross_hand_weight": round(worst_cross_hand, 6),
        "min_normalised_weight_sum": (round(min_sum, 6)
                                      if min_sum is not None else None),
        "max_normalised_weight_sum": (round(max_sum, 6)
                                      if max_sum is not None else None),
        "worst_offenders": offenders[-5:],
        "owner_from": ("independent_membership" if vertex_digit is not None
                       else "candidate_weights"),
    }


def analyse_bridges(faces, positions, vertex_digit, digit_axis,
                    digit_root, digit_length) -> dict:
    """Faces that join two digits, and WHERE along the digit.

    THE SIGN IS THE MEASUREMENT. The fraction is projected along the
    digit's own axis from its root: negative is behind the root, which
    is where a hand is joined; positive is up the finger, which is a
    web. This rig reads -0.0258 signed and 0.428 unsigned, and only
    one of those two numbers is about a defect.
    """
    bridges = []
    worst_fraction = None
    for face in faces:
        owners = {vertex_digit.get(v) for v in face}
        owners.discard(None)
        if len(owners) < 2:
            continue
        # A face bridging two digits. Where is it?
        for vertex in face:
            digit = vertex_digit.get(vertex)
            if digit is None or digit not in digit_axis:
                continue
            along = _sub(positions[vertex], digit_root[digit])
            axis = digit_axis[digit]
            length = digit_length.get(digit) or _norm(axis) or 1.0
            unit = [c / (_norm(axis) or 1.0) for c in axis]
            fraction = _dot(along, unit) / length
            worst_fraction = (fraction if worst_fraction is None
                              else max(worst_fraction, fraction))
        bridges.append({"face": list(face),
                        "between": sorted(owners)})
    return {"bridge_faces": len(bridges),
            "worst_bridge_signed_fraction": (
                round(worst_fraction, 6)
                if worst_fraction is not None else None),
            "bridges": bridges[:20]}


def analyse_faces(faces, positions) -> dict:
    """Slivers, degenerate faces and the worst aspect ratio."""
    worst_aspect = 0.0
    worst_face = None
    degenerate = 0
    smallest_area = None
    for face in faces:
        if len(face) < 3:
            degenerate += 1
            continue
        points = [positions[v] for v in face[:3]]
        aspect, area = triangle_aspect(*points)
        if aspect == float("inf") or area <= 0:
            degenerate += 1
            continue
        smallest_area = (area if smallest_area is None
                         else min(smallest_area, area))
        if aspect > worst_aspect:
            worst_aspect, worst_face = aspect, list(face)
    return {"worst_aspect": round(worst_aspect, 5),
            "worst_aspect_face": worst_face,
            "degenerate_faces": degenerate,
            "smallest_area": (round(smallest_area, 8)
                              if smallest_area is not None else None)}


def analyse_manifold(faces) -> dict:
    """Edges shared by anything other than two faces.

    A boundary edge (one face) is legitimate on an open mesh, so it is
    counted separately from a genuinely non-manifold edge (three or
    more). Conflating them would make every open hand fail.
    """
    counts = {}
    for face in faces:
        for index in range(len(face)):
            edge = tuple(sorted(
                (face[index], face[(index + 1) % len(face)])))
            counts[edge] = counts.get(edge, 0) + 1
    boundary = sum(1 for count in counts.values() if count == 1)
    non_manifold = sum(1 for count in counts.values() if count > 2)
    return {"edges": len(counts),
            "boundary_edges": boundary,
            "non_manifold_edges": non_manifold}


def analyse_spikes(positions, neighbours, threshold_mm=20.0) -> dict:
    """A vertex far from its OWN NEIGHBOURS.

    Not far from the origin, and not far from where it started: v19908
    was weighted 1.000 to LeftUpperArm, a bone that is a stranger to
    every mesh neighbour it has, and it sat perfectly still in the
    A-posed master because nothing deforms at rest. What makes it a
    spike is that its incident edges are enormous while its
    neighbours' are not.
    """
    worst = 0.0
    worst_vertex = None
    spiked = []
    for vertex, adjacent in neighbours.items():
        if vertex not in positions:
            continue
        edges = [_distance(positions[vertex], positions[other]) * 1000.0
                 for other in adjacent if other in positions]
        if not edges:
            continue
        longest = max(edges)
        if longest > worst:
            worst, worst_vertex = longest, vertex
        if longest > threshold_mm:
            spiked.append({"vertex": vertex,
                           "worst_incident_edge_mm": round(longest, 4)})
    return {"worst_incident_edge_mm": round(worst, 4),
            "worst_vertex": worst_vertex,
            "spike_vertices": len(spiked),
            "spikes": spiked[:10]}


def distal_gap(positions, digit_vertices, digit_axis, digit_root,
               digit_length, above_fraction=None) -> dict:
    """Closest approach between two digits ABOVE the crotch.

    `above_fraction` is where "above the crotch" starts, as a fraction
    of digit length. Measured through the crotch -- where fingers
    touch by construction -- every hand ever modelled reads as welded,
    so this measurement is meaningless without the cut.
    """
    above_fraction = (DISTAL_FRACTION if above_fraction is None
                      else above_fraction)
    eligible = {}
    for digit, vertices in digit_vertices.items():
        axis = digit_axis.get(digit)
        root = digit_root.get(digit)
        length = digit_length.get(digit)
        if axis is None or root is None or not length:
            continue
        unit = [c / (_norm(axis) or 1.0) for c in axis]
        kept = []
        for vertex in vertices:
            if vertex not in positions:
                continue
            fraction = _dot(_sub(positions[vertex], root),
                            unit) / length
            if fraction >= above_fraction:
                kept.append(vertex)
        eligible[digit] = kept

    worst = None
    pair = None
    names = sorted(eligible)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            for a in eligible[left]:
                for b in eligible[right]:
                    gap = _distance(positions[a], positions[b]) * 1000.0
                    if worst is None or gap < worst:
                        worst, pair = gap, (left, right, a, b)
    return {"min_distal_gap_mm": (round(worst, 4)
                                  if worst is not None else None),
            "closest_pair": pair,
            "measured_above_fraction": above_fraction,
            "why": ("measured ABOVE the crotch; through it, where "
                    "fingers touch by construction, every hand reads "
                    "as welded")}


def analyse_hand(mesh: dict, floor=WEIGHT_FLOOR) -> dict:
    """Everything above, on one hand at one pose.

    `mesh` carries `positions`, `faces`, `weights`, `digit_bones`,
    `palm_bones`, `neighbours`, `digit_vertices`, `digit_axis`,
    `digit_root`, `digit_length`. Any block that is absent produces
    absent facts, never zeroed ones: a gate reading a fact nobody
    measured must report UNMEASURED, not PASS.
    """
    positions = mesh.get("positions") or {}
    faces = mesh.get("faces") or []
    facts = {}

    if mesh.get("weights") is not None:
        facts.update(analyse_skinning(
            list(positions), mesh["weights"],
            mesh.get("digit_bones") or {},
            mesh.get("palm_bones") or (), floor,
            vertex_digit=mesh.get("vertex_digit")))
    if faces:
        facts.update(analyse_faces(faces, positions))
        facts.update(analyse_manifold(faces))
        facts["worst_cross_digit_aspect"] = facts.get("worst_aspect")
    if mesh.get("vertex_digit") and faces:
        facts.update(analyse_bridges(
            faces, positions, mesh["vertex_digit"],
            mesh.get("digit_axis") or {},
            mesh.get("digit_root") or {},
            mesh.get("digit_length") or {}))
    if mesh.get("neighbours"):
        facts.update(analyse_spikes(positions, mesh["neighbours"]))
        facts["spike_mm"] = facts.get("worst_incident_edge_mm")
    if mesh.get("digit_vertices"):
        facts.update(distal_gap(
            positions, mesh["digit_vertices"],
            mesh.get("digit_axis") or {},
            mesh.get("digit_root") or {},
            mesh.get("digit_length") or {}))
    return facts


def unexpected_bridges(rest_bridges, posed_bridges) -> int:
    """Bridges that POSING created.

    A hand joined at the crotch at rest is a hand; a face that appears
    between two digits only once they are curled is something the
    wearer will see and nobody modelled.
    """
    rest = {tuple(sorted(row["between"])) + tuple(sorted(row["face"]))
            for row in rest_bridges or []}
    posed = {tuple(sorted(row["between"])) + tuple(sorted(row["face"]))
             for row in posed_bridges or []}
    return len(posed - rest)


# --------------------------------------------------------------------
# THE SURFACE PASSING THROUGH ITSELF
#
# O1-O5 measure BONE geometry -- angles, positions, tip distances --
# and everything above measures WEIGHTS and TOPOLOGY INVARIANTS. A
# generation was promoted with all of them green and rolled back 62
# minutes later: "rendered at the pinch pose the four digits collapse
# into one another, a hole opens mid-hand and the thumb reads as a
# stub". Nothing measured whether the SURFACE folded through itself,
# because a bone can be in exactly the right place while the skin
# wrapped round it sits inside the neighbouring digit.
#
# `self_intersections` was already a declared contract fact, already
# failed a gesture in `hand.evaluate_gesture`, and already reported
# UNMEASURED in `hand.evaluate_deformation`. `deform.py` declined to
# approximate it, in as many words: "an honest one needs a BVH pass
# per pose per digit". This is that arithmetic. Blender supplies the
# broad phase from a real BVH; the decision about whether two
# triangles actually cross is made HERE, where a unit test can build
# the exact pair.
# --------------------------------------------------------------------

#: Below this a crossing is a graze, not a penetration. Metres: a
#: micrometre of overlap where two triangles meet at a seam is not a
#: defect anybody sees, and counting it would make every welded hand
#: read as self-intersecting.
INTERSECTION_EPS = 1e-9

#: How many crossing pairs a report keeps. Enough to find them in the
#: viewport, few enough that a sweep report stays readable.
KEEP_PAIRS = 12

#: Where "above the crotch" starts, as a fraction of digit length.
#: NOT A NEW NUMBER. It is `distal_gap`'s own `above_fraction`
#: default, lifted to module scope so the two measurements cannot
#: drift apart: a crossing through the crotch and a gap through the
#: crotch are the same false positive, and answering it at two
#: different fractions would be answering it twice.
DISTAL_FRACTION = 0.35


def _cross3(a, b):
    return [a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]]


def _alone_vertex(d):
    """Which vertex sits by itself on one side of the other plane."""
    if d[0] * d[1] > 0:
        return 2
    if d[0] * d[2] > 0:
        return 1
    if d[1] * d[2] > 0 or d[0] != 0.0:
        return 0
    if d[1] != 0.0:
        return 1
    if d[2] != 0.0:
        return 2
    return None                       # coplanar


def _interval(projected, distances):
    """Where one triangle meets the line its plane shares with the
    other's."""
    alone = _alone_vertex(distances)
    if alone is None:
        return None
    out = []
    for other in (i for i in (0, 1, 2) if i != alone):
        span = distances[alone] - distances[other]
        if span == 0.0:
            return None
        t = distances[alone] / span
        out.append(projected[alone]
                   + (projected[other] - projected[alone]) * t)
    return min(out), max(out)


def triangle_overlap(t0, t1, eps=INTERSECTION_EPS):
    """How far two triangles cross, in metres, or None if they do not.

    The two planes share a line; each triangle cuts a segment out of
    it, and the length the two segments have in common is HOW DEEPLY
    the pair penetrates. Zero-ish is a graze at a seam. Millimetres is
    one surface inside another.

    Measured along the intersection line's UNIT direction, not along
    whichever coordinate axis is most nearly parallel to it, because
    the second is the projection Moller's test uses for speed and it
    shortens the answer by an arbitrary cosine.

    Moller's interval test: both triangles are cut by the line their
    planes share, and they intersect exactly when the two segments
    overlap by more than `eps`.

    TWO THINGS IT DELIBERATELY ANSWERS 'NO' TO, said out loud rather
    than hidden, because a count that quietly includes them is not
    the count the contract asked for:

      * A COPLANAR PAIR. Two sheets lying exactly flat on one another
        overlap in AREA, not along a line, and the interval test has
        nothing to measure. A hand that folds through itself crosses
        at an angle; a pair that manages to be exactly parallel is
        invisible to this arithmetic and is named as such.

      * A DEGENERATE TRIANGLE. It has no plane, so it bounds no
        volume anything can be inside of. `analyse_faces` already
        counts those and `degenerate_faces` is already a fact.
    """
    p0 = [[float(c) for c in v] for v in t0]
    p1 = [[float(c) for c in v] for v in t1]

    n1 = _cross3(_sub(p1[1], p1[0]), _sub(p1[2], p1[0]))
    scale1 = _norm(n1)
    if scale1 <= eps:
        return None
    offset1 = -_dot(n1, p1[0])
    du = [(_dot(n1, v) + offset1) / scale1 for v in p0]
    du = [0.0 if abs(x) <= eps else x for x in du]
    if du[0] * du[1] > 0 and du[0] * du[2] > 0:
        return None

    n0 = _cross3(_sub(p0[1], p0[0]), _sub(p0[2], p0[0]))
    scale0 = _norm(n0)
    if scale0 <= eps:
        return None
    offset0 = -_dot(n0, p0[0])
    dv = [(_dot(n0, v) + offset0) / scale0 for v in p1]
    dv = [0.0 if abs(x) <= eps else x for x in dv]
    if dv[0] * dv[1] > 0 and dv[0] * dv[2] > 0:
        return None

    if du == [0.0, 0.0, 0.0]:
        return None                   # coplanar; see the docstring

    axis = _cross3(n0, n1)
    length = _norm(axis)
    if length <= eps:
        return None
    unit = [c / length for c in axis]
    left = _interval([_dot(v, unit) for v in p0], du)
    right = _interval([_dot(v, unit) for v in p1], dv)
    if left is None or right is None:
        return None
    overlap = min(left[1], right[1]) - max(left[0], right[0])
    return overlap if overlap > eps else None


def triangles_intersect(t0, t1, eps=INTERSECTION_EPS) -> bool:
    """Whether two triangles cross at all. `triangle_overlap` says by
    how much; this is the yes/no a count reads."""
    return triangle_overlap(t0, t1, eps) is not None


def triangulate(faces):
    """[(triangle, the face it came from)], fan-wise.

    A quad that folds through itself does so as one of its two
    triangles, and every renderer draws it as two triangles anyway.
    """
    out = []
    for position, face in enumerate(faces):
        if len(face) < 3:
            continue
        for corner in range(1, len(face) - 1):
            out.append(((face[0], face[corner], face[corner + 1]),
                        position))
    return out


def _bounds(points):
    return ([min(p[i] for p in points) for i in range(3)],
            [max(p[i] for p in points) for i in range(3)])


def grid_pairs(triangles, positions, eps=INTERSECTION_EPS):
    """Candidate pairs, from a uniform grid over triangle bounds.

    THE BROAD PHASE IS NOT THE MEASUREMENT. Blender hands this module
    a real BVH's overlap set instead; this exists so the same
    arithmetic runs with no Blender at all, over a mesh somebody
    typed out by hand.
    """
    boxes = []
    span = 0.0
    for indices, _face in triangles:
        low, high = _bounds([positions[i] for i in indices])
        boxes.append((low, high))
        span = max(span, max(high[i] - low[i] for i in range(3)))
    if not boxes:
        return []
    cell = span * 2.0
    if cell <= eps:
        return [(a, b) for a in range(len(boxes))
                for b in range(a + 1, len(boxes))]
    buckets = {}
    for index, (low, high) in enumerate(boxes):
        spans = [range(int(math.floor(low[axis] / cell)),
                       int(math.floor(high[axis] / cell)) + 1)
                 for axis in range(3)]
        for x in spans[0]:
            for y in spans[1]:
                for z in spans[2]:
                    buckets.setdefault((x, y, z), []).append(index)
    pairs = set()
    for members in buckets.values():
        for position, a in enumerate(members):
            for b in members[position + 1:]:
                pairs.add((a, b) if a < b else (b, a))
    return sorted(pairs)


def analyse_self_intersections(faces, positions, vertex_digit=None,
                               candidate_pairs=None,
                               vertex_fraction=None,
                               above_fraction=DISTAL_FRACTION,
                               eps=INTERSECTION_EPS,
                               keep=KEEP_PAIRS) -> dict:
    """How many pairs of a surface's own triangles cross.

    `candidate_pairs` are indices into `triangulate(faces)`, in the
    shape a BVH's overlap set arrives in. Given none, `grid_pairs`
    does the broad phase here -- correct, and only fast enough for a
    mesh a test typed out.

    A PAIR SHARING A VERTEX IS NEVER A CROSSING. Two triangles either
    share an index or they do not; excluding them by distance instead
    would put a tolerance on a fact that has none, and every welded
    seam on every hand would read as a penetration.

    `cross_digit_self_intersections` is the DIGIT INTERPENETRATION
    count: pairs whose two triangles are owned by different digits.
    That is the defect the rollback describes as "the four digits
    collapse into one another", and separating it from the total is
    what tells a fold inside one finger apart from two fingers
    occupying the same space.
    """
    triangles = triangulate(faces)
    if candidate_pairs is None:
        candidate_pairs = grid_pairs(triangles, positions, eps)

    def owners(indices):
        if not vertex_digit:
            return set()
        found = {vertex_digit.get(i) for i in indices}
        found.discard(None)
        return found

    def distal(indices):
        """Is every corner of this triangle ABOVE the crotch?

        The same cut `distal_gap` argues for and at the same default
        fraction, reused rather than re-derived. Through the crotch,
        where digits are joined by construction, every hand ever
        modelled reads as welded -- and it reads as SELF-INTERSECTING
        too, for exactly the same reason.
        """
        if vertex_fraction is None:
            return True
        for index in indices:
            fraction = vertex_fraction.get(index)
            if fraction is None or fraction < above_fraction:
                return False
        return True

    crossings = 0
    cross_digit = 0
    distal_cross_digit = 0
    worst_overlap = 0.0
    worst_distal_overlap = 0.0
    hit_faces = set()
    tested = 0
    kept = []
    for a, b in candidate_pairs:
        if a == b:
            continue
        if a >= len(triangles) or b >= len(triangles):
            continue
        left, right = triangles[a][0], triangles[b][0]
        if set(left) & set(right):
            continue
        tested += 1
        overlap = triangle_overlap([positions[i] for i in left],
                                   [positions[i] for i in right],
                                   eps)
        if overlap is None:
            continue
        crossings += 1
        worst_overlap = max(worst_overlap, overlap)
        hit_faces.add(triangles[a][1])
        hit_faces.add(triangles[b][1])
        own_left, own_right = owners(left), owners(right)
        mixed = bool(own_left and own_right and own_left != own_right)
        above = mixed and distal(left) and distal(right)
        if mixed:
            cross_digit += 1
        if above:
            distal_cross_digit += 1
            worst_distal_overlap = max(worst_distal_overlap, overlap)
        if len(kept) < keep:
            kept.append({"faces": [triangles[a][1], triangles[b][1]],
                         "between": sorted(own_left | own_right),
                         "cross_digit": mixed,
                         "above_the_crotch": above,
                         "overlap_mm": round(overlap * 1000.0, 5)})
    return {
        "self_intersections": crossings,
        "cross_digit_self_intersections": cross_digit,
        "distal_cross_digit_self_intersections": distal_cross_digit,
        "worst_self_intersection_overlap_mm": round(
            worst_overlap * 1000.0, 5),
        "worst_distal_cross_digit_overlap_mm": round(
            worst_distal_overlap * 1000.0, 5),
        "self_intersecting_faces": len(hit_faces),
        "self_intersection_pairs_tested": tested,
        "self_intersection_measured_above_fraction": (
            above_fraction if vertex_fraction is not None else None),
        "self_intersection_examples": kept,
    }


# --------------------------------------------------------------------
# FOLDING, AND LOSING VOLUME, WITHOUT CROSSING ANYTHING
#
# A triangle-pair count is the right measurement and it is not the
# only one the rollback describes. Two of the observed defect classes
# do not need a crossing at all:
#
#   * THE HOLE MID-HAND. A surface that doubles back on itself shows
#     its own backfaces, and a renderer with backface culling draws
#     that as a hole. The fold is a CREASE -- two triangles that were
#     nearly flat to each other at rest, standing at 180 degrees once
#     posed -- and the crease exists whether or not the two sheets
#     have gone far enough to cross.
#
#   * THE THUMB READING AS A STUB. A digit whose skin is crushed into
#     its own axis loses local area everywhere along it. Nothing
#     crosses; the surface simply is not there any more.
#
# BOTH ARE MEASURED AS GROWTH FROM REST, for the reason the spike
# measurement already gives: a knuckle legitimately creases and a
# fingertip legitimately sits far from its neighbours' centroid. What
# no correct vertex does is change by that much BECAUSE it was posed.
# --------------------------------------------------------------------

#: A crease this much sharper than it was at rest is a fold, not a
#: bend. Degrees between adjacent face normals.
CREASE_GROWTH_DEG = 120.0

#: A triangle keeping less than this fraction of its rest area has
#: been crushed rather than deformed.
AREA_COLLAPSE_FRACTION = 0.10


def _face_normal(points):
    if len(points) < 3:
        return None
    normal = _cross3(_sub(points[1], points[0]),
                     _sub(points[2], points[0]))
    length = _norm(normal)
    if length <= 0.0:
        return None
    return [c / length for c in normal]


def _face_area(points):
    total = 0.0
    for corner in range(1, len(points) - 1):
        total += _norm(_cross3(_sub(points[corner], points[0]),
                               _sub(points[corner + 1], points[0]))) / 2.0
    return total


def _dihedral_deg(left, right):
    if left is None or right is None:
        return None
    value = max(-1.0, min(1.0, _dot(left, right)))
    return math.degrees(math.acos(value))


def analyse_creases(faces, rest_positions, posed_positions,
                    growth_deg=CREASE_GROWTH_DEG, keep=10) -> dict:
    """Edges where posing folded the surface back on itself.

    Per interior edge -- an edge with exactly two faces -- the angle
    between its two face normals is measured at rest and again in the
    pose, and the GROWTH is reported. Zero is a flat pair; 180 is a
    sheet doubled onto itself.

    THE SUBTRACTION IS WHAT MAKES IT USABLE, exactly as it is for the
    spike. A knuckle is a crease at rest and stays one; a finger that
    has folded through its own web was flat there and is not.
    """
    edges = {}
    for position, face in enumerate(faces):
        if len(face) < 3:
            continue
        for corner in range(len(face)):
            key = tuple(sorted((face[corner],
                                face[(corner + 1) % len(face)])))
            edges.setdefault(key, []).append(position)

    normals_rest = {}
    normals_posed = {}
    for position, face in enumerate(faces):
        normals_rest[position] = _face_normal(
            [rest_positions[i] for i in face])
        normals_posed[position] = _face_normal(
            [posed_positions[i] for i in face])

    worst = 0.0
    worst_edge = None
    creased = []
    interior = 0
    for key, owners in edges.items():
        if len(owners) != 2:
            continue
        interior += 1
        at_rest = _dihedral_deg(normals_rest[owners[0]],
                                normals_rest[owners[1]])
        posed = _dihedral_deg(normals_posed[owners[0]],
                              normals_posed[owners[1]])
        if at_rest is None or posed is None:
            continue
        growth = posed - at_rest
        if growth > worst:
            worst, worst_edge = growth, list(key)
        if growth >= growth_deg:
            creased.append({"edge": list(key),
                            "rest_deg": round(at_rest, 4),
                            "posed_deg": round(posed, 4),
                            "growth_deg": round(growth, 4)})
    creased.sort(key=lambda row: -row["growth_deg"])
    return {"worst_crease_growth_deg": round(worst, 4),
            "worst_crease_edge": worst_edge,
            "creased_edges": len(creased),
            "interior_edges_measured": interior,
            "crease_growth_threshold_deg": growth_deg,
            "creases": creased[:keep]}


def analyse_area_collapse(faces, rest_positions, posed_positions,
                          floor=AREA_COLLAPSE_FRACTION,
                          keep=10) -> dict:
    """Faces that lost most of their area to the pose.

    LOCAL, and that is the point. A hand keeps its total surface area
    almost exactly while one digit is being crushed flat, so a whole
    mesh area ratio reads green on the build that was rolled back. A
    per-face minimum does not.
    """
    worst = None
    worst_face = None
    collapsed = []
    measured = 0
    for position, face in enumerate(faces):
        if len(face) < 3:
            continue
        rest_area = _face_area([rest_positions[i] for i in face])
        if rest_area <= 0.0:
            continue
        measured += 1
        ratio = _face_area([posed_positions[i] for i in face]) / rest_area
        if worst is None or ratio < worst:
            worst, worst_face = ratio, position
        if ratio < floor:
            collapsed.append({"face": position,
                              "area_ratio": round(ratio, 6)})
    collapsed.sort(key=lambda row: row["area_ratio"])
    return {"worst_face_area_ratio": (round(worst, 6)
                                      if worst is not None else None),
            "worst_area_face": worst_face,
            "collapsed_faces": len(collapsed),
            "faces_area_measured": measured,
            "area_collapse_floor": floor,
            "collapses": collapsed[:keep]}
