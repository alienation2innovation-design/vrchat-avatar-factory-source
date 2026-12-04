"""Pure host-side feasibility checks for evaluated thumb pinches.

This module consumes measured skin coordinates.  It never approximates
deformation from a dominant bone and it never talks to Blender.  O4's
signed trajectory remains advisory under contract v2; this module only
combines that verdict with pad-gap and collision measurements.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import statistics

from factory.motion import o4traj, topology

PASS = "PASS"
FAIL = "FAIL"
STOP = "STOP"

PINCH_CEILING_MM = 5.0
DISTAL_FRACTION = topology.DISTAL_FRACTION

# `topology.INTERSECTION_EPS` is expressed in metres.  Evaluated probe
# coordinates are millimetres, so use the identical physical length.
INTERSECTION_EPS_MM = topology.INTERSECTION_EPS * 1000.0

_DIGIT = {
    "thumb_pad": "thumb", "thumb_body": "thumb",
    "index_pad": "index", "index_nonpad": "index",
    "middle": "middle", "little": "little", "palm": "palm",
}

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _distance(a, b):
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2
                         for i in range(3)))


def project_vertex_fractions(positions_mm, *, digit_root_mm,
                             digit_axis, digit_length_mm):
    """The exact projection/fraction convention used by topology.

    This is a straight-axis anatomical cut, not a bone-name shortcut
    and not a piecewise curve fitted after seeing a collision.
    """
    try:
        length = float(digit_length_mm)
        axis = tuple(float(value) for value in digit_axis)
        root = tuple(float(value) for value in digit_root_mm)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "digit geometry must contain finite numeric values") from exc
    if (len(axis) != 3 or len(root) != 3 or
            not math.isfinite(length) or length <= 0.0 or
            not all(math.isfinite(value) for value in (*axis, *root))):
        raise ValueError(
            "digit axis, root and digit_length_mm must be finite and positive")
    axis_norm = math.sqrt(sum(value * value for value in axis))
    if not math.isfinite(axis_norm) or axis_norm <= 0.0:
        raise ValueError("digit axis norm must be finite and positive")
    unit = tuple(value / axis_norm for value in axis)
    projected = {}
    for vertex, point in positions_mm.items():
        try:
            coordinates = tuple(float(point[i]) for i in range(3))
        except (IndexError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"vertex {vertex} position must be a finite 3D point") from exc
        if not all(math.isfinite(value) for value in coordinates):
            raise ValueError(
                f"vertex {vertex} position must be a finite 3D point")
        fraction = sum((coordinates[i] - root[i]) * unit[i]
                       for i in range(3)) / length
        if not math.isfinite(fraction):
            raise ValueError(
                f"vertex {vertex} projected fraction must be finite")
        projected[int(vertex)] = fraction
    return projected


def stable_pair_key(left, right):
    """Stable identity for two triangles, using original vertex IDs."""
    a, b = tuple(sorted(int(i) for i in left)), tuple(sorted(int(i) for i in right))
    return tuple(sorted((a, b)))


def _clip_above_fraction(points, values, threshold):
    """Clip one triangle to the portion at/above an interpolated cut."""
    polygon = [(tuple(float(c) for c in point), float(value))
               for point, value in zip(points, values)]
    output = []
    for index, current in enumerate(polygon):
        previous = polygon[index - 1]
        previous_inside = previous[1] >= threshold
        current_inside = current[1] >= threshold
        if previous_inside != current_inside:
            amount = ((threshold - previous[1]) /
                      (current[1] - previous[1]))
            point = tuple(previous[0][axis] + amount *
                          (current[0][axis] - previous[0][axis])
                          for axis in range(3))
            output.append((point, threshold))
        if current_inside:
            output.append(current)
    return [
        [output[0][0], output[index][0], output[index + 1][0]]
        for index in range(1, len(output) - 1)
    ] if len(output) >= 3 else []


def _intersection_reaches_above_fraction(left_points, left_values,
                                         right_points, right_values,
                                         threshold):
    """Whether the measured crossing touches either distal face part."""
    left_distal = _clip_above_fraction(
        left_points, left_values, threshold)
    right_distal = _clip_above_fraction(
        right_points, right_values, threshold)
    return (
        any(topology.triangle_overlap(
            triangle, right_points, eps=INTERSECTION_EPS_MM) is not None
            for triangle in left_distal) or
        any(topology.triangle_overlap(
            left_points, triangle, eps=INTERSECTION_EPS_MM) is not None
            for triangle in right_distal)
    )


def sweep_aabb_pairs(triangles, positions_mm, eps=INTERSECTION_EPS_MM):
    """Return deterministic triangle candidates with overlapping AABBs.

    This is a host-side broad phase only; :func:`analyse_collisions` still
    applies the repository's interval-arithmetic narrow phase to every
    returned pair.  Sweeping the lowest x bound avoids the uniform grid's
    pathological bucket expansion on the evaluated 1,700-face hand while
    retaining every pair whose boxes overlap within the physical epsilon.
    """
    try:
        tolerance = float(eps)
    except (TypeError, ValueError) as exc:
        raise ValueError("eps must be finite and non-negative") from exc
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("eps must be finite and non-negative")

    boxes = []
    for index, (vertices, _face) in enumerate(triangles):
        try:
            points = [tuple(float(value) for value in positions_mm[vertex])
                      for vertex in vertices]
        except KeyError as exc:
            raise ValueError(
                f"missing position for vertex {exc.args[0]}") from exc
        if any(len(point) != 3 or not all(math.isfinite(value)
                                         for value in point)
               for point in points):
            raise ValueError(
                f"triangle {index} has a non-finite 3D position")
        low = tuple(min(point[axis] for point in points)
                    for axis in range(3))
        high = tuple(max(point[axis] for point in points)
                     for axis in range(3))
        boxes.append((low, high))

    ordered = sorted(range(len(boxes)),
                     key=lambda index: (boxes[index][0][0], index))
    active = []
    pairs = []
    for current in ordered:
        current_low, current_high = boxes[current]
        active = [other for other in active
                  if boxes[other][1][0] + tolerance >= current_low[0]]
        for other in active:
            other_low, other_high = boxes[other]
            if all(other_high[axis] + tolerance >= current_low[axis] and
                   current_high[axis] + tolerance >= other_low[axis]
                   for axis in (1, 2)):
                pairs.append((min(other, current), max(other, current)))
        active.append(current)
    return sorted(pairs)


def analyse_collisions(faces, positions_mm, vertex_region,
                       vertex_fraction, candidate_pairs=None,
                       above_fraction=DISTAL_FRACTION):
    """Classify measured triangle crossings in one evaluated frame.

    The narrow phase is the repository's tested interval arithmetic.
    Inputs stay in millimetres, with its metre epsilon converted to the
    same physical tolerance.  Crossings are localized against the same
    interpolated crotch cut used by :func:`topology.distal_gap`; a face
    that merely spans a region boundary is not automatically waived or
    stopped.
    """
    triangles = topology.triangulate(faces)
    if candidate_pairs is None:
        candidate_pairs = sweep_aabb_pairs(
            triangles, positions_mm, eps=INTERSECTION_EPS_MM)
    candidate_pairs = list(candidate_pairs)

    rows = []
    forbidden = 0
    attachment = 0
    unmeasured = 0
    tested = 0
    shared_vertex_pairs = 0
    for a, b in candidate_pairs:
        if a == b or a < 0 or b < 0:
            continue
        if a >= len(triangles) or b >= len(triangles):
            continue
        left, right = triangles[a][0], triangles[b][0]
        if set(left) & set(right):
            shared_vertex_pairs += 1
            continue
        tested += 1
        try:
            overlap = topology.triangle_overlap(
                [positions_mm[i] for i in left],
                [positions_mm[i] for i in right],
                eps=INTERSECTION_EPS_MM)
        except KeyError as exc:
            raise ValueError(f"missing position for vertex {exc.args[0]}") from exc
        if overlap is None:
            continue

        left_regions = {vertex_region.get(i) for i in left}
        right_regions = {vertex_region.get(i) for i in right}
        attachment_digit = None
        attachment_fraction_range = None
        thumb_fraction_range = None
        intersection_above_fraction = None
        if None in left_regions or None in right_regions:
            classification = "UNMEASURED_MISSING_REGION"
            unmeasured += 1
        else:
            left_digits = [_DIGIT.get(vertex_region.get(vertex))
                           for vertex in left]
            right_digits = [_DIGIT.get(vertex_region.get(vertex))
                            for vertex in right]
            all_digits = set(left_digits + right_digits)
            if None in all_digits:
                classification = "UNMEASURED_UNKNOWN_REGION"
                unmeasured += 1
            elif len(all_digits) == 1:
                classification = "WITHIN_SURFACE_DIAGNOSTIC"
            else:
                non_palm = sorted(all_digits - {"palm"})
                attachment_digit = "+".join(non_palm) or None
                left_values = []
                right_values = []
                missing_fraction = False
                involved = []
                thumb_values = []
                for triangle, digits in ((left, left_digits),
                                          (right, right_digits)):
                    triangle_values = (left_values if triangle is left
                                       else right_values)
                    for vertex, digit in zip(triangle, digits):
                        if digit == "palm":
                            triangle_values.append(0.0)
                            continue
                        value = vertex_fraction.get(vertex)
                        if value is None:
                            missing_fraction = True
                            triangle_values.append(0.0)
                            continue
                        value = float(value)
                        triangle_values.append(value)
                        involved.append(value)
                        if digit == "thumb":
                            thumb_values.append(value)
                if involved:
                    attachment_fraction_range = [min(involved), max(involved)]
                if thumb_values:
                    thumb_fraction_range = [min(thumb_values),
                                            max(thumb_values)]
                if missing_fraction or not involved:
                    classification = "UNMEASURED_MISSING_FRACTION"
                    unmeasured += 1
                else:
                    left_points = [positions_mm[vertex] for vertex in left]
                    right_points = [positions_mm[vertex] for vertex in right]
                    intersection_above_fraction = (
                        _intersection_reaches_above_fraction(
                            left_points, left_values, right_points,
                            right_values, above_fraction))
                    mixed = (len(left_regions) != 1 or
                             len(right_regions) != 1)
                    if not intersection_above_fraction:
                        classification = (
                            "ATTACHMENT_CROTCH_SEAM" if mixed or
                            len(non_palm) > 1 else "ATTACHMENT_SEAM")
                        attachment += 1
                    elif mixed:
                        classification = "FORBIDDEN_ABOVE_CROTCH_MIXED"
                        forbidden += 1
                    elif all_digits == {"palm", "thumb"}:
                        classification = "FORBIDDEN_DISTAL_THUMB_PALM"
                        forbidden += 1
                    elif "palm" in all_digits and len(non_palm) == 1:
                        classification = (
                            f"FORBIDDEN_DISTAL_{non_palm[0].upper()}_PALM")
                        forbidden += 1
                    else:
                        # Pad proximity is intended; actual surface
                        # crossing above the attachment cut is not.
                        classification = "FORBIDDEN_CROSS_SURFACE"
                        forbidden += 1

        rows.append({
            "pair_key": stable_pair_key(left, right),
            "triangles": [tuple(left), tuple(right)],
            "surface_regions": [sorted(left_regions, key=str),
                                sorted(right_regions, key=str)],
            "attachment_digit": attachment_digit,
            "attachment_fraction_range": attachment_fraction_range,
            "thumb_fraction_range": thumb_fraction_range,
            "intersection_above_fraction": intersection_above_fraction,
            "classification": classification,
            "intersection_segment_mm": overlap,
        })

    by_classification = {}
    for row in rows:
        name = row["classification"]
        by_classification[name] = by_classification.get(name, 0) + 1
    status = FAIL if forbidden else STOP if unmeasured else PASS
    return {
        "status": status,
        "above_fraction": above_fraction,
        "intersection_eps_mm": INTERSECTION_EPS_MM,
        "intersections": sorted(rows, key=lambda row: row["pair_key"]),
        "by_classification": dict(sorted(by_classification.items())),
        "candidate_pairs": len(candidate_pairs),
        "tested_nonadjacent_pairs": tested,
        "shared_vertex_pairs_excluded": shared_vertex_pairs,
        "forbidden_intersections": forbidden,
        "attachment_intersections": attachment,
        "unmeasured_intersections": unmeasured,
        "measurement": (
            "triangle intersection-line segment length; not penetration depth"),
        "coplanar_blind_spot": True,
    }


def compare_intersection_sets(rest, posed):
    """Identity-aware delta; aggregate counts never establish sameness."""
    def keys(report):
        return {tuple(tuple(int(v) for v in tri) for tri in row["pair_key"])
                for row in report.get("intersections", ())}

    rest_keys = keys(rest)
    posed_keys = keys(posed)
    persistent = rest_keys & posed_keys
    introduced = posed_keys - rest_keys
    resolved = rest_keys - posed_keys
    return {
        "rest_count": len(rest_keys),
        "posed_count": len(posed_keys),
        "persistent_count": len(persistent),
        "introduced_count": len(introduced),
        "resolved_count": len(resolved),
        "persistent_pair_keys": sorted(persistent),
        "introduced_pair_keys": sorted(introduced),
        "resolved_pair_keys": sorted(resolved),
        "counts_alone_are_insufficient": rest_keys != posed_keys,
    }


def _is_exact_rest_frame(frame):
    try:
        return float(frame.get("frac")) == 0.0
    except (TypeError, ValueError, OverflowError):
        return False


def classify_collision_trajectory(collision_frames):
    """Bind posed intersections to an exact neutral-pose whitelist.

    A location below the anatomical attachment cut explains *where* a
    crossing was measured; it does not prove that an arbitrary new pair of
    surface triangles is an authored seam.  Only exact pair identities already
    present at ``frac=0`` are inherited.  A newly intersecting pair therefore
    STOPs sampled collision clearance even when its per-frame classification
    is ``ATTACHMENT_*`` and even when the aggregate count is unchanged.
    """
    frames = list(collision_frames or [])
    rest_indices = [
        index for index, frame in enumerate(frames)
        if _is_exact_rest_frame(frame)
    ]
    if len(rest_indices) != 1:
        return {
            "status": STOP,
            "pair_delta_status": STOP,
            "rest_frame_index": None,
            "pair_deltas": [],
            "rest_whitelist_pair_count": None,
            "introduced_pair_count": None,
            "introduced_pair_occurrences": None,
            "stop_reasons": [
                "exactly one frac=0 collision frame is required to bind "
                "the neutral-pose pair whitelist"],
            "rest_whitelist_method": "exact triangle pair identity at frac=0",
        }

    rest_index = rest_indices[0]
    rest = frames[rest_index]
    introduced_unique = set()
    introduced_occurrences = 0
    deltas = []
    pair_delta_statuses = []
    frame_statuses = []
    for frame in frames:
        delta = compare_intersection_sets(rest, frame)
        by_key = {
            tuple(tuple(int(vertex) for vertex in triangle)
                  for triangle in row["pair_key"]): row
            for row in frame.get("intersections") or []
        }
        introduced_keys = {
            tuple(tuple(int(vertex) for vertex in triangle)
                  for triangle in key)
            for key in delta["introduced_pair_keys"]
        }
        introduced_rows = [by_key[key] for key in sorted(introduced_keys)]
        introduced_by_classification = {}
        for row in introduced_rows:
            name = str(row.get("classification") or "UNMEASURED_UNKNOWN")
            introduced_by_classification[name] = (
                introduced_by_classification.get(name, 0) + 1)
        introduced_attachment = sorted(
            key for key in introduced_keys
            if str(by_key[key].get("classification") or "").startswith(
                "ATTACHMENT_"))
        introduced_within_surface = sorted(
            key for key in introduced_keys
            if by_key[key].get("classification")
            == "WITHIN_SURFACE_DIAGNOSTIC")
        introduced_forbidden = any(
            str(row.get("classification") or "").startswith("FORBIDDEN_")
            for row in introduced_rows)

        raw_status = frame.get("status")
        if raw_status == FAIL:
            frame_status = FAIL
        elif raw_status == STOP or introduced_keys:
            frame_status = STOP
        else:
            frame_status = PASS
        if introduced_forbidden:
            pair_delta_status = FAIL
        elif introduced_keys:
            pair_delta_status = STOP
        else:
            pair_delta_status = PASS

        delta.update({
            "frame_status": frame_status,
            "pair_delta_status": pair_delta_status,
            "introduced_by_classification": dict(sorted(
                introduced_by_classification.items())),
            "introduced_attachment_pair_keys": introduced_attachment,
            "introduced_within_surface_pair_keys": introduced_within_surface,
        })
        deltas.append(delta)
        frame_statuses.append(frame_status)
        pair_delta_statuses.append(pair_delta_status)
        introduced_unique.update(introduced_keys)
        introduced_occurrences += len(introduced_keys)

    status = (FAIL if FAIL in frame_statuses else
              STOP if STOP in frame_statuses else PASS)
    pair_delta_status = (
        FAIL if FAIL in pair_delta_statuses else
        STOP if STOP in pair_delta_statuses else PASS)
    stop_reasons = []
    if introduced_unique:
        stop_reasons.append(
            f"{len(introduced_unique)} posed intersection pair(s) are not "
            "in the exact frac=0 whitelist; below-cut location alone does "
            "not prove an authored attachment seam")
    return {
        "status": status,
        "pair_delta_status": pair_delta_status,
        "rest_frame_index": rest_index,
        "pair_deltas": deltas,
        "rest_whitelist_pair_count": len(
            {tuple(tuple(int(vertex) for vertex in triangle)
                   for triangle in row["pair_key"])
             for row in rest.get("intersections") or []}),
        "introduced_pair_count": len(introduced_unique),
        "introduced_pair_occurrences": introduced_occurrences,
        "stop_reasons": stop_reasons,
        "rest_whitelist_method": "exact triangle pair identity at frac=0",
    }


COLLAR_ALLOWANCE_SCHEMA = "af-z25-collar-allowance/1"

#: HOW FAR A SEAM MAY MIGRATE AND STILL BE THE SAME AUTHORED SEAM.
#: Pre-registered at 1 BEFORE the posed frames were scored: a crossing
#: may move into the faces immediately adjacent to a rest seam without
#: becoming a different contact. Migration beyond one ring is the collar
#: folding into the palm, which is a weighting defect and is reported as
#: one. This number is never tuned after seeing a candidate.
COLLAR_RING_K = 1

ALLOWED_SEAM = "ALLOWED_SEAM"
FORBIDDEN_OUTSIDE_COLLAR = "FORBIDDEN_OUTSIDE_COLLAR"
FORBIDDEN_ABOVE_CUT = "FORBIDDEN_ABOVE_CUT"
COLLAR_UNMEASURED = "UNMEASURED"
COLLAR_DIAGNOSTIC = "DIAGNOSTIC"

#: The ordering Gary ruled on 2026-09-06, recorded in the document so a
#: later reader cannot quietly re-derive it from the code alone.
COLLAR_ORDERING = (
    "seed membership is unconditional; exactly one adjacency expansion "
    "is performed; the non-palm vertex-fraction eligibility test is "
    "applied ONLY to triangles introduced by that expansion")


def _triangle_key(triangle):
    """Vertex-sorted identity, matching stable_pair_key's halves."""
    return tuple(sorted(int(vertex) for vertex in triangle))


def triangle_adjacency(triangles):
    """Shared-EDGE neighbours for a triangulated surface.

    Adjacency is by edge, not by vertex. A vertex fan would sweep the
    whole crotch into one ring and make the ring size meaningless.
    """
    by_edge = {}
    for index, item in enumerate(triangles):
        triangle = tuple(int(vertex) for vertex in item[0])
        for first, second in ((triangle[0], triangle[1]),
                              (triangle[1], triangle[2]),
                              (triangle[2], triangle[0])):
            edge = (min(first, second), max(first, second))
            by_edge.setdefault(edge, []).append(index)
    adjacency = {}
    for owners in by_edge.values():
        for left in owners:
            for right in owners:
                if left != right:
                    adjacency.setdefault(left, set()).add(right)
    return adjacency


def _collar_eligible(triangle, vertex_region, vertex_fraction, cut):
    """Whether an EXPANSION candidate may join a collar.

    A pad-owned triangle never may. Every non-palm vertex must carry a
    finite measured fraction strictly below the cut: at or above it the
    triangle is distal surface, not attachment collar.
    """
    for vertex in triangle:
        region = vertex_region.get(vertex)
        if region in ("thumb_pad", "index_pad"):
            return False
        digit = _DIGIT.get(region)
        if digit is None:
            return False
        if digit == "palm":
            continue
        value = vertex_fraction.get(vertex)
        if value is None:
            return False
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError):
            return False
        if not math.isfinite(value) or value >= cut:
            return False
    return True


def _max_digit_fraction(triangle, vertex_region, vertex_fraction):
    best = None
    for vertex in triangle:
        if _DIGIT.get(vertex_region.get(vertex)) in (None, "palm"):
            continue
        value = vertex_fraction.get(vertex)
        if value is None:
            continue
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(value) and (best is None or value > best):
            best = value
    return best


def _collar_canonical_sha256(document):
    payload = {key: value for key, value in document.items()
               if key != "canonical_sha256"}
    return hashlib.sha256(
        (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode(
            "utf-8")).hexdigest()


def build_collar_allowance(rest_frame, faces, vertex_region, vertex_fraction,
                           *, cut=DISTAL_FRACTION, ring_k=COLLAR_RING_K):
    """Author a topology-bound attachment collar from the REST frame only.

    The rest-identity whitelist could say whether an exact triangle pair
    had been seen at frac=0; it could not say whether a NEW pair was the
    same authored seam arriving on adjacent faces. This builds that
    missing instrument: per digit, the triangles that participate in a
    rest-frame attachment crossing, closed by ring_k shared-edge steps.

    It reads the rest frame and nothing else. A posed frame is refused
    rather than quietly widened, because a collar derived from the poses
    it is meant to judge would certify anything.
    """
    try:
        frac = float(rest_frame.get("frac"))
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "the collar allowance needs the exact frac=0 collision frame; "
            "this frame carries no numeric frac") from exc
    if frac != 0.0:
        raise ValueError(
            "the collar allowance may only be built from the exact frac=0 "
            f"rest frame; refused a frame at frac={frac!r}")
    ring_k = int(ring_k)
    if ring_k < 0:
        raise ValueError("ring_k must not be negative")
    cut = float(cut)
    if not math.isfinite(cut):
        raise ValueError("the collar cut must be finite")

    triangles = topology.triangulate(faces)
    tri_vertices = [tuple(int(vertex) for vertex in item[0])
                    for item in triangles]
    index_of = {}
    for index, triangle in enumerate(tri_vertices):
        index_of.setdefault(_triangle_key(triangle), index)
    adjacency = triangle_adjacency(triangles)

    seeds = {}
    for row in rest_frame.get("intersections") or []:
        classification = str(row.get("classification") or "")
        digit_name = row.get("attachment_digit")
        if not classification.startswith("ATTACHMENT_") or not digit_name:
            continue
        members = []
        for half in row["pair_key"]:
            key = _triangle_key(half)
            if key not in index_of:
                raise ValueError(
                    "a rest-frame intersection names a triangle absent from "
                    "this triangulation; the allowance and the collision "
                    "report must share one mesh")
            members.append(index_of[key])
        for digit in str(digit_name).split("+"):
            seeds.setdefault(digit, set()).update(members)

    collars = {}
    ring_max_fraction = None
    seed_max_fraction = None
    for digit in sorted(seeds):
        seed_set = set(seeds[digit])
        # Seeds are unconditional. Eligibility filters the EXPANSION.
        introduced = set()
        frontier = set(seed_set)
        for _step in range(ring_k):
            candidates = set()
            for index in frontier:
                candidates.update(adjacency.get(index, ()))
            candidates -= seed_set | introduced
            admitted = {index for index in candidates
                        if _collar_eligible(tri_vertices[index],
                                            vertex_region, vertex_fraction,
                                            cut)}
            introduced |= admitted
            frontier = admitted
        above_cut = []
        for index in sorted(seed_set):
            value = _max_digit_fraction(tri_vertices[index], vertex_region,
                                        vertex_fraction)
            if value is not None and (seed_max_fraction is None or
                                      value > seed_max_fraction):
                seed_max_fraction = value
            if not _collar_eligible(tri_vertices[index], vertex_region,
                                    vertex_fraction, cut):
                above_cut.append(index)
        for index in introduced:
            value = _max_digit_fraction(tri_vertices[index], vertex_region,
                                        vertex_fraction)
            if value is not None and (ring_max_fraction is None or
                                      value > ring_max_fraction):
                ring_max_fraction = value
        members = sorted(seed_set | introduced)
        collars[digit] = {
            "triangle_indices": members,
            "triangle_keys": [list(_triangle_key(tri_vertices[index]))
                              for index in members],
            "seed_triangle_indices": sorted(seed_set),
            "seed_triangle_indices_above_cut": above_cut,
            "introduced_triangle_indices": sorted(introduced),
        }

    document = {
        "schema": COLLAR_ALLOWANCE_SCHEMA,
        "cut_fraction": cut,
        "ring_k": ring_k,
        "rest_frac": 0.0,
        "ordering": COLLAR_ORDERING,
        "seed_membership_is_unconditional": True,
        "derived_from": "the exact frac=0 rest frame only",
        "triangulation": {
            "method": "factory.motion.topology.triangulate",
            "triangle_count": len(tri_vertices),
            "digest": hashlib.sha256(
                json.dumps([list(_triangle_key(triangle))
                            for triangle in tri_vertices],
                           sort_keys=True).encode("utf-8")).hexdigest(),
        },
        "collars": collars,
        "counts": {digit: len(row["triangle_indices"])
                   for digit, row in sorted(collars.items())},
        "seed_counts": {digit: len(row["seed_triangle_indices"])
                        for digit, row in sorted(collars.items())},
        "max_digit_fraction_in_seeds": seed_max_fraction,
        "max_digit_fraction_in_expanded_ring": ring_max_fraction,
        "expanded_ring_is_below_the_cut": (
            ring_max_fraction is None or ring_max_fraction < cut),
        "why_seeds_may_exceed_the_cut": (
            "Gary's ordering ruling of 2026-09-06. Filtering seeds by the "
            "cut removes rest-seam triangles that ARE the authored seam, "
            "which fails this document's own control that a rest-frame "
            "seam pair is ALLOWED."),
        "generated_by":
            "factory.motion.pinchfeasibility.build_collar_allowance",
        "contains_no_pair_keys": True,
        "contains_no_posed_frame_reference": True,
    }
    document["canonical_sha256"] = _collar_canonical_sha256(document)
    return document


def classify_against_collar(occurrence, allowance):
    """Judge ONE measured crossing against the authored collar.

    Below-cut location alone was never a proof; membership of the collar
    a digit actually owns is. A crossing above the cut, an unmeasured
    region and a within-surface fold each keep their own name rather than
    being swept into one verdict, because they need different repairs.
    """
    classification = str(occurrence.get("classification") or "")
    if classification == "WITHIN_SURFACE_DIAGNOSTIC":
        return {"verdict": COLLAR_DIAGNOSTIC,
                "why": "a fold inside one surface is diagnostic by "
                       "construction and gates nothing"}
    if classification.startswith("UNMEASURED_"):
        return {"verdict": COLLAR_UNMEASURED,
                "why": f"{classification}: the crossing was not measured"}
    if not classification.startswith("ATTACHMENT_"):
        return {"verdict": FORBIDDEN_ABOVE_CUT,
                "why": f"{classification}: a crossing that reaches above the "
                       "attachment cut is not a seam"}
    if occurrence.get("intersection_above_fraction") is not False:
        return {"verdict": FORBIDDEN_ABOVE_CUT,
                "why": "the crossing is not recorded as staying below the "
                       "attachment cut"}
    digit_name = occurrence.get("attachment_digit")
    if not digit_name:
        return {"verdict": FORBIDDEN_OUTSIDE_COLLAR,
                "why": "the crossing names no digit, so no collar owns it"}
    collars = (allowance or {}).get("collars") or {}
    try:
        halves = [_triangle_key(half) for half in occurrence["pair_key"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("occurrence must carry a pair_key") from exc
    checked = []
    for digit in str(digit_name).split("+"):
        checked.append(digit)
        collar = collars.get(digit) or {}
        members = {tuple(int(vertex) for vertex in key)
                   for key in collar.get("triangle_keys") or []}
        if all(half in members for half in halves):
            return {"verdict": ALLOWED_SEAM,
                    "why": f"both triangles are in the {digit} collar",
                    "allowed_by_digit": digit}
    return {"verdict": FORBIDDEN_OUTSIDE_COLLAR,
            "why": ("a below-cut crossing whose triangles are outside every "
                    f"collar it names ({'+'.join(checked)}); location is not "
                    "an authored-seam proof"),
            "digits_checked": sorted(checked)}


def classify_frames_against_collar(collision_frames, allowance):
    """Roll per-occurrence collar verdicts up to one side status."""
    per_frame = []
    totals = {ALLOWED_SEAM: 0, FORBIDDEN_OUTSIDE_COLLAR: 0,
              FORBIDDEN_ABOVE_CUT: 0, COLLAR_UNMEASURED: 0,
              COLLAR_DIAGNOSTIC: 0}
    for frame in collision_frames or []:
        counts = {name: 0 for name in totals}
        for row in frame.get("intersections") or []:
            verdict = classify_against_collar(row, allowance)["verdict"]
            counts[verdict] += 1
            totals[verdict] += 1
        per_frame.append({"frac": frame.get("frac"), **counts})
    status = (FAIL if totals[FORBIDDEN_ABOVE_CUT] else
              STOP if (totals[FORBIDDEN_OUTSIDE_COLLAR] or
                       totals[COLLAR_UNMEASURED]) else PASS)
    return {
        "status": status,
        "ring_k": (allowance or {}).get("ring_k"),
        "cut": (allowance or {}).get("cut_fraction"),
        "allowed": totals[ALLOWED_SEAM],
        "forbidden_outside_collar": totals[FORBIDDEN_OUTSIDE_COLLAR],
        "forbidden_above_cut": totals[FORBIDDEN_ABOVE_CUT],
        "unmeasured": totals[COLLAR_UNMEASURED],
        "diagnostic": totals[COLLAR_DIAGNOSTIC],
        "document_sha256": (allowance or {}).get("canonical_sha256"),
        "per_frame": per_frame,
        "authority": (
            "exact rest-identity membership is retained as a diagnostic "
            "column and decides nothing"),
    }


def _palm_point(value):
    try:
        point = (float(value["F"]), float(value["S"]), float(value["N"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("palm point must carry finite F, S and N") from exc
    if not all(math.isfinite(component) for component in point):
        raise ValueError("palm point must carry finite F, S and N")
    return point


def derive_vertex_fractions(subject, rest_chains):
    """Project every digit vertex onto its own measured rest chain.

    The fractions are used only for the common palm-attachment cut.
    They are derived from geometry, never inferred from a bone or region
    name.  Palm vertices intentionally have no fraction.
    """
    rest = [row for row in subject.get("frames") or []
            if _is_exact_rest_frame(row)]
    if len(rest) != 1:
        raise ValueError("exactly one rest frame is required")
    positions = rest[0].get("positions_mm") or {}
    regions = subject.get("vertex_region") or {}
    result = {}
    for digit in ("thumb", "index", "middle", "little"):
        vertices = {int(vertex): positions[vertex]
                    for vertex, region in regions.items()
                    if _DIGIT.get(region) == digit and vertex in positions}
        if not vertices:
            continue
        chain = (rest_chains or {}).get(digit.title())
        if not isinstance(chain, list) or not chain:
            raise ValueError(f"rest chain is missing {digit.title()}")
        root = _palm_point(chain[0].get("head_palm"))
        tail = _palm_point(chain[-1].get("tail_palm"))
        axis = tuple(tail[i] - root[i] for i in range(3))
        try:
            lengths = [float(row["length_mm"]) for row in chain]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"rest chain {digit.title()} has no measured length") from exc
        if (not all(math.isfinite(value) and value > 0.0
                    for value in lengths)):
            raise ValueError(
                f"rest chain {digit.title()} lengths must be finite and positive")
        length = sum(lengths)
        if not math.isfinite(length) or length <= 0.0:
            raise ValueError(
                f"rest chain {digit.title()} length sum must be finite and positive")
        result.update(project_vertex_fractions(
            vertices, digit_root_mm=root, digit_axis=axis,
            digit_length_mm=length))
    return result


def _minimum_between(positions, left, right):
    if not left or not right:
        return None
    return min(_distance(positions[a], positions[b])
               for a in left for b in right)


def measure_refinement_samples(subject, *,
                               above_fraction=DISTAL_FRACTION):
    """Measure the coarse facts consumed by :func:`plan_refinement`.

    Clearances use actual evaluated vertices.  They are only refinement
    signals (upper bounds on a continuous surface distance); collision
    decisions continue to come from triangle intersections.
    """
    regions = subject.get("vertex_region") or {}
    fractions = subject.get("vertex_fraction") or {}
    thumb_surface = [vertex for vertex, region in regions.items()
                     if _DIGIT.get(region) == "thumb" and
                     fractions.get(vertex) is not None and
                     float(fractions[vertex]) >= above_fraction]
    if not thumb_surface:
        raise ValueError(
            "no measured distal thumb vertices exist above the attachment cut")
    targets = {
        name: [vertex for vertex, region in regions.items() if region == name]
        for name in ("index_nonpad", "middle", "little", "palm")
    }
    thumb_pad = subject.get("thumb_pad_vertices") or []
    index_pad = subject.get("index_pad_vertices") or []
    rows = []
    collisions = []
    for frame in subject.get("frames") or []:
        positions = frame.get("positions_mm") or {}
        collision = analyse_collisions(
            subject.get("faces") or [], positions, regions, fractions,
            above_fraction=above_fraction)
        collision["frac"] = float(frame["frac"])
        collisions.append(collision)
        clearances = {
            name: _minimum_between(positions, thumb_surface, vertices)
            for name, vertices in targets.items() if vertices}
        rows.append({
            "frac": float(frame["frac"]),
            "pad_gap_mm": _minimum_between(
                positions, thumb_pad, index_pad),
            "clearances_mm": clearances,
            "all_intersection_pair_keys": [
                row["pair_key"] for row in collision["intersections"]],
            "forbidden_intersections": collision[
                "forbidden_intersections"],
            "attachment_intersections": collision[
                "attachment_intersections"],
            "unmeasured_intersections": collision[
                "unmeasured_intersections"],
        })

    trajectory = classify_collision_trajectory(collisions)
    if len(trajectory["pair_deltas"]) != len(rows):
        for row in rows:
            row.update({
                "collision_status": STOP,
                "collision_pair_keys": [],
                "introduced_pair_keys": [],
                "introduced_attachment_pair_keys": [],
                "introduced_by_classification": {},
            })
        return rows

    for row, collision, delta in zip(
            rows, collisions, trajectory["pair_deltas"]):
        introduced = {
            tuple(tuple(int(vertex) for vertex in triangle)
                  for triangle in key)
            for key in delta["introduced_pair_keys"]
        }
        outcome_bearing = set(introduced)
        outcome_bearing.update(
            tuple(tuple(int(vertex) for vertex in triangle)
                  for triangle in item["pair_key"])
            for item in collision["intersections"]
            if str(item.get("classification") or "").startswith(
                ("FORBIDDEN_", "UNMEASURED_")))
        row.update({
            "collision_status": delta["frame_status"],
            "collision_pair_keys": sorted(outcome_bearing),
            "introduced_pair_keys": sorted(introduced),
            "introduced_attachment_pair_keys": copy.deepcopy(
                delta["introduced_attachment_pair_keys"]),
            "introduced_by_classification": copy.deepcopy(
                delta["introduced_by_classification"]),
        })
    return rows


def _area_normal(faces, positions, selected):
    total = [0.0, 0.0, 0.0]
    used = 0
    for triangle, _source_face in topology.triangulate(faces):
        if not set(triangle) <= selected:
            continue
        a, b, c = (positions[vertex] for vertex in triangle)
        ab = tuple(float(b[i]) - float(a[i]) for i in range(3))
        ac = tuple(float(c[i]) - float(a[i]) for i in range(3))
        cross = (ab[1] * ac[2] - ab[2] * ac[1],
                 ab[2] * ac[0] - ab[0] * ac[2],
                 ab[0] * ac[1] - ab[1] * ac[0])
        magnitude = math.sqrt(sum(value * value for value in cross))
        if magnitude <= INTERSECTION_EPS_MM:
            continue
        used += 1
        for axis in range(3):
            total[axis] += cross[axis]
    magnitude = math.sqrt(sum(value * value for value in total))
    if not used or magnitude <= INTERSECTION_EPS_MM:
        return None, used
    return tuple(value / magnitude for value in total), used


def pad_orientation_diagnostic(subject, *, frame_index=-1):
    """Angle between evaluated outward pad normals; diagnostic only.

    Mesh winding supplies the outward direction.  No threshold exists
    in the z25 contract, so this reading can corroborate opposition but
    cannot manufacture a release gate.
    """
    frames = subject.get("frames") or []
    if not frames:
        return {"status": STOP, "why": "no evaluated frame exists",
                "gate_threshold": None}
    try:
        frame = frames[frame_index]
    except IndexError:
        return {"status": STOP, "why": "frame_index is outside frames",
                "gate_threshold": None}
    faces = subject.get("faces") or []
    positions = frame.get("positions_mm") or {}
    thumb, thumb_count = _area_normal(
        faces, positions, set(subject.get("thumb_pad_vertices") or []))
    index, index_count = _area_normal(
        faces, positions, set(subject.get("index_pad_vertices") or []))
    if thumb is None or index is None:
        return {
            "status": STOP,
            "why": "one or both pad patches carry no stable evaluated normal",
            "thumb_pad_face_count": thumb_count,
            "index_pad_face_count": index_count,
            "opposing_surface_normals_deg": None,
            "gate_threshold": None,
        }
    dot = max(-1.0, min(1.0, sum(thumb[i] * index[i]
                                  for i in range(3))))
    return {
        "status": PASS,
        "frac": float(frame["frac"]),
        "thumb_pad_face_count": thumb_count,
        "index_pad_face_count": index_count,
        "thumb_outward_normal_palm": list(thumb),
        "index_outward_normal_palm": list(index),
        "opposing_surface_normals_deg": math.degrees(math.acos(dot)),
        "face_winding_source": "evaluated mesh topology",
        "gate_threshold": None,
        "disposition": "DIAGNOSTIC_ONLY",
    }


def _same_subject_geometry(left, right):
    for field in ("side", "units", "candidate_sha256", "vertex_ids",
                  "faces", "vertex_region", "vertex_fraction",
                  "thumb_pad_vertices", "index_pad_vertices"):
        if left.get(field) != right.get(field):
            raise ValueError(
                f"evaluated subjects disagree on {field}; cannot merge")


def _merge_controls(left, right, tolerance):
    merged = copy.deepcopy(left or {})
    for key, value in (right or {}).items():
        if key in merged:
            try:
                error = _distance(_palm_point(merged[key]),
                                  _palm_point(value))
            except ValueError:
                if merged[key] != value:
                    raise ValueError(
                        f"duplicate frame control {key} disagrees")
            else:
                if error > tolerance:
                    raise ValueError(
                        f"duplicate frame control {key} disagrees by "
                        f"{error} mm")
        merged[key] = copy.deepcopy(value)
    return merged


def merge_evaluated_subjects(*subjects, duplicate_tolerance_mm=1.0e-4):
    """Merge coarse/refined receipts while proving duplicate agreement."""
    if len(subjects) < 2:
        raise ValueError("at least two evaluated subjects are required")
    if float(duplicate_tolerance_mm) < 0.0:
        raise ValueError("duplicate_tolerance_mm must be non-negative")
    first = subjects[0]
    for subject in subjects[1:]:
        _same_subject_geometry(first, subject)

    by_fraction = {}
    duplicates = {}
    for subject in subjects:
        for frame in subject.get("frames") or []:
            fraction = float(frame["frac"])
            incoming = copy.deepcopy(frame)
            if fraction not in by_fraction:
                by_fraction[fraction] = incoming
                continue
            current = by_fraction[fraction]
            left = current.get("positions_mm") or {}
            right = incoming.get("positions_mm") or {}
            if set(left) != set(right):
                raise ValueError(
                    f"duplicate frame {fraction} has different vertex IDs")
            maximum = max((_distance(left[vertex], right[vertex])
                           for vertex in left), default=0.0)
            if maximum > duplicate_tolerance_mm:
                raise ValueError(
                    f"duplicate frame {fraction} disagrees by {maximum} mm")
            duplicates[fraction] = max(duplicates.get(fraction, 0.0), maximum)
            incoming["controls"] = _merge_controls(
                current.get("controls"), incoming.get("controls"),
                duplicate_tolerance_mm)
            by_fraction[fraction] = incoming

    probe_hashes = set()
    pad_hashes = set()
    subject_hashes = set()
    for subject in subjects:
        sources = subject.get("source_digests") or {}
        probe_hashes.update(sources.get("probe_sha256s") or [])
        if sources.get("probe_sha256"):
            probe_hashes.add(sources["probe_sha256"])
        if sources.get("pads_sha256"):
            pad_hashes.add(sources["pads_sha256"])
        if subject.get("evidence_digest"):
            subject_hashes.add(subject["evidence_digest"])
    if len(pad_hashes) > 1:
        raise ValueError("evaluated subjects bind different pad documents")
    frames = [by_fraction[value] for value in sorted(by_fraction)]
    projection = {
        "candidate_sha256": first.get("candidate_sha256"),
        "side": first.get("side"),
        "probe_sha256s": sorted(probe_hashes),
        "pads_sha256s": sorted(pad_hashes),
        "subject_evidence_digests": sorted(subject_hashes),
        "fractions": [row["frac"] for row in frames],
    }
    evidence_digest = hashlib.sha256(json.dumps(
        projection, sort_keys=True, separators=(",", ":"),
        ensure_ascii=True).encode("ascii")).hexdigest()
    merged = copy.deepcopy(first)
    merged.update({
        "evidence_digest": evidence_digest,
        "producer": "factory.motion.pinchfeasibility.merge_evaluated_subjects",
        "source_digests": {
            "probe_sha256s": sorted(probe_hashes),
            "pads_sha256": (next(iter(pad_hashes)) if pad_hashes else None),
        },
        "frames": frames,
        "opposition_facts": {},
        "merge": {
            "duplicate_tolerance_mm": float(duplicate_tolerance_mm),
            "duplicate_fractions_validated": sorted(duplicates),
            "duplicate_max_vertex_error_mm": {
                format(key, ".12g"): value
                for key, value in sorted(duplicates.items())},
            "projection": projection,
        },
    })
    return merged


def _round6(value):
    return None if value is None else round(float(value), 6)


def _centroid(positions, vertices):
    if not vertices:
        raise ValueError("pad vertex set is empty")
    return tuple(sum(float(positions[vertex][axis]) for vertex in vertices)
                 / float(len(vertices)) for axis in range(3))


def observed_opposition_facts(subject, palm_frame, *, palm_length_mm=None):
    """Project evaluated pad samples into O4 contract-v2 fact fields.

    This function does not synthesize or interpolate a motion.  It uses
    the measured sample points exactly, and its arithmetic is held in
    parity with :func:`o4traj.sample_opposition_trajectory` by test.
    The opposition target is the final evaluated IndexDistal tail, fixed
    for the metric just as the O4 interface requires; the endpoint gap
    still uses the final evaluated index-pad surface.
    """
    frames = subject.get("frames") or []
    stops = []
    facts = {
        "candidate": subject.get("candidate_sha256"),
        "evidence_digest": subject.get("evidence_digest"),
        "producer": "factory.motion.pinchfeasibility.observed_opposition_facts",
        "coordinate_frame": copy.deepcopy(palm_frame),
        "pose": {
            "start": "neutral", "end": "opposition",
            "samples_requested": len(frames),
            "sample_fractions": [float(row.get("frac")) for row in frames],
            "sampling": "evaluated mesh at explicit fractions",
        },
        "stop_reasons": stops,
    }
    if len(frames) < 2:
        stops.append("at least two evaluated trajectory samples are required")
        return facts
    sample_fractions = [float(row.get("frac")) for row in frames]
    intervals = [sample_fractions[index + 1] - sample_fractions[index]
                 for index in range(len(sample_fractions) - 1)]
    if (not intervals or min(intervals) <= 0.0 or
            max(intervals) - min(intervals) > 1.0e-9):
        stops.append(
            "O4 continuity requires uniformly spaced trajectory samples; "
            "adaptive refinement fractions may measure gap and collision "
            "but may not be scored as equal-time steps")
    final_controls = frames[-1].get("controls") or {}
    raw_target = final_controls.get("index_distal_tail_palm_mm")
    if raw_target is None:
        stops.append(
            "final evaluated IndexDistal tail control is missing")
        return facts
    target = _palm_point(raw_target)
    thumb = subject.get("thumb_pad_vertices") or []
    index = subject.get("index_pad_vertices") or []
    try:
        raw_points = [_centroid(row.get("positions_mm") or {}, thumb)
                      for row in frames]
    except (KeyError, ValueError) as exc:
        stops.append(f"thumb pad trajectory is incomplete: {exc}")
        return facts
    # o4traj publishes centroids to six decimal places and computes the
    # contract facts from those published samples.  Preserve that exact
    # data boundary for observed evaluated samples too.
    points = [tuple(_round6(value) for value in point)
              for point in raw_points]
    facts["samples"] = [
        {"t": float(frame["frac"]), "point_palm_mm": list(point)}
        for frame, point in zip(frames, points)]
    facts["sample_count"] = len(points)
    start, end = points[0], points[-1]
    if abs(start[1]) <= o4traj.ZERO_MM:
        stops.append(
            "neutral thumb-pad centroid sits on the palm mid-line")
        return facts
    across_sign = -1.0 if start[1] > 0.0 else 1.0
    displacement = tuple(end[i] - start[i] for i in range(3))
    facts["across_palm_progress_mm"] = _round6(
        displacement[1] * across_sign)
    facts["volar_excursion_mm"] = _round6(
        max(point[2] - start[2] for point in points))
    facts["volar_position_mm"] = {
        "at_neutral": _round6(start[2]),
        "at_end": _round6(end[2]),
        "lowest_on_the_path": _round6(min(point[2] for point in points)),
        "gated_fact_is": "volar_excursion_mm, the signed displacement",
    }
    facts["target_progress_mm"] = _round6(
        _distance(target, start) - _distance(target, end))
    steps = [_distance(points[index + 1], points[index])
             for index in range(len(points) - 1)]
    path_length = sum(steps)
    chord = _distance(end, start)
    median = statistics.median(steps) if steps else None
    facts["path_length_mm"] = _round6(path_length)
    facts["continuity"] = {
        "steps_measured": len(steps),
        "max_step_mm": _round6(max(steps) if steps else None),
        "median_step_mm": _round6(median),
        "step_ratio": _round6(
            max(steps) / median if steps and median > o4traj.ZERO_MM
            else None),
        "chord_mm": _round6(chord),
        "straightness": _round6(
            chord / path_length if path_length > o4traj.ZERO_MM else None),
    }
    measured_side = (None if abs(target[1]) <= o4traj.ZERO_MM else
                     "Left" if target[1] < 0.0 else "Right")
    facts["handedness"] = {
        "declared_side": subject.get("side"),
        "measured_side": measured_side,
        "target_across_mm": _round6(target[1]),
        "across_axis_palm": [0.0, across_sign, 0.0],
        "measured_from": (
            "the final evaluated IndexDistal tail's across-coordinate "
            "in the canonical right-handed palm frame"),
    }
    if measured_side is None:
        stops.append("opposition target sits on the palm mid-line")
    final_positions = frames[-1].get("positions_mm") or {}
    try:
        endpoint_gap = _minimum_between(final_positions, thumb, index)
    except KeyError as exc:
        stops.append(f"endpoint pad surface is incomplete: {exc}")
    else:
        facts["endpoint_surface_gap_mm"] = _round6(endpoint_gap)
    scale = (float(palm_length_mm) if palm_length_mm is not None else
             (palm_frame or {}).get("palm_length_mm"))
    facts["anatomical_scales_mm"] = {
        "palm_length_mm": _round6(scale),
        "knuckle_row_half_width_mm": _round6(abs(target[1])),
        "pad_to_target_at_neutral_mm": _round6(_distance(target, start)),
        "pad_travel_radius_mm": None,
    }
    facts["target"] = {
        "point_palm_mm": list(target),
        "point_from": "final evaluated IndexDistal.tail control",
        "endpoint_surface_from": "final evaluated IndexDistal pad vertices",
        "fixed_for_metric": True,
    }
    return facts


def plan_refinement(samples, *, threshold_mm=PINCH_CEILING_MM,
                    near_threshold_mm=0.25, min_interval=1.0e-6,
                    max_new_samples=16):
    """Select bounded midpoint samples from measured coarse evidence.

    This is deliberately a host-side planner.  It does not interpolate
    a verdict or claim continuous swept coverage; it names intervals
    where another evaluated Blender sample would reduce uncertainty.
    """
    if not isinstance(max_new_samples, int) or max_new_samples < 0:
        raise ValueError("max_new_samples must be a non-negative integer")
    ordered = sorted(samples, key=lambda row: float(row["frac"]))
    fractions = [float(row["frac"]) for row in ordered]
    if (not ordered or len(set(fractions)) != len(fractions)
            or any(value < 0.0 or value > 1.0 for value in fractions)):
        raise ValueError("samples need unique fractions in [0, 1]")

    requested = {}

    def add(left, right, reason):
        lo, hi = fractions[left], fractions[right]
        if hi - lo <= min_interval:
            return
        midpoint = (lo + hi) / 2.0
        if midpoint in fractions:
            return
        requested.setdefault(midpoint, set()).add(reason)

    def pair_set(row):
        return {tuple(tuple(int(v) for v in tri) for tri in key)
                for key in row.get("collision_pair_keys") or []}

    for index in range(len(ordered) - 1):
        left, right = ordered[index], ordered[index + 1]
        left_gap, right_gap = left.get("pad_gap_mm"), right.get("pad_gap_mm")
        if left_gap is not None and right_gap is not None:
            left_delta = float(left_gap) - threshold_mm
            right_delta = float(right_gap) - threshold_mm
            if left_delta * right_delta <= 0.0 and left_delta != right_delta:
                add(index, index + 1, "pad_gap_threshold_crossing")
            if min(abs(left_delta), abs(right_delta)) <= near_threshold_mm:
                add(index, index + 1, "pad_gap_near_threshold")
        if pair_set(left) != pair_set(right):
            add(index, index + 1, "collision_pair_set_change")

    for index in range(1, len(ordered) - 1):
        previous = ordered[index - 1].get("clearances_mm") or {}
        current = ordered[index].get("clearances_mm") or {}
        following = ordered[index + 1].get("clearances_mm") or {}
        for name in sorted(set(previous) & set(current) & set(following)):
            a, b, c = (float(previous[name]), float(current[name]),
                       float(following[name]))
            if b <= a and b <= c and (b < a or b < c):
                reason = f"local_clearance_minimum:{name}"
                add(index - 1, index, reason)
                add(index, index + 1, reason)

    all_fractions = sorted(requested)
    chosen = all_fractions[:max_new_samples]
    return {
        "fractions": chosen,
        "reasons": {format(frac, ".12g"): sorted(requested[frac])
                    for frac in chosen},
        "candidate_count": len(all_fractions),
        "truncated_by_cap": len(all_fractions) > len(chosen),
        "limits": {"threshold_mm": threshold_mm,
                   "near_threshold_mm": near_threshold_mm,
                   "min_interval": min_interval,
                   "max_new_samples": max_new_samples},
        "bounded_sampled_evidence_only": True,
        "continuous_swept_proof": False,
    }


def _trajectory_facts(side, *, planar=False):
    return {
        "across_palm_progress_mm": 4.0,
        "volar_excursion_mm": 0.0 if planar else 3.0,
        "target_progress_mm": 5.0,
        "path_length_mm": 7.0,
        "sample_count": 3,
        "continuity": {"max_step_mm": 3.6,
                       "median_step_mm": 3.5,
                       "step_ratio": 3.6 / 3.5},
        "handedness": {"declared_side": side,
                       "measured_side": side,
                       "target_across_mm": 10.0 if side == "Left" else -10.0},
        "candidate": "0" * 64,
        "evidence_digest": "1" * 64,
        "producer": "factory.motion.pinchfeasibility.synthetic_control",
        "coordinate_frame": {"name": "synthetic palm frame", "units": "mm"},
        "pose": {"start": "neutral", "end": "opposition",
                 "samples_requested": 3},
        "endpoint_surface_gap_mm": math.sqrt(8.0),
        "stop_reasons": [],
    }


def _trajectory_thresholds():
    return {
        "schema": "af-o4-thresholds/1",
        "version": "synthetic-separation-control",
        "raw_mm": {"across_palm_progress_mm": 1.0,
                   "volar_excursion_mm": 1.0,
                   "target_progress_mm": 1.0,
                   "step_ratio_max": 2.0},
        "gate_eligible": False,
    }


def _require_sha256(name, value):
    value = str(value or "")
    if not _SHA256_RE.fullmatch(value):
        raise ValueError(f"{name} must be a full lowercase SHA-256")
    return value


def from_probe_documents(probe, pads, side, vertex_fraction, *,
                         probe_sha256, pads_sha256, opposition_facts,
                         opposition_thresholds, candidate_id=None):
    """Normalize the Blender receipt without losing original vertex IDs.

    Both probe schemas index faces into their aligned ``vertex_ids``
    list.  Version 2 carries multiple explicitly named candidates, so a
    caller must select one rather than accidentally merging poses.  The
    normalized host representation uses the original mesh IDs directly
    so pair identities survive face and sample ordering.
    """
    probe_schema = probe.get("schema")
    if probe_schema not in {"af-posed-hand/1", "af-posed-hand/2"}:
        raise ValueError(
            "probe schema must be af-posed-hand/1 or af-posed-hand/2")
    if probe.get("read_only") is not True:
        raise ValueError("probe receipt is not marked read_only")
    if pads.get("schema") != "af-pad-coordinates/1":
        raise ValueError("pads schema must be af-pad-coordinates/1")
    if side not in {"Left", "Right"}:
        raise ValueError("side must be Left or Right")
    probe_digest = _require_sha256("probe_sha256", probe_sha256)
    pads_digest = _require_sha256("pads_sha256", pads_sha256)

    candidate = (probe.get("subject") or {}).get("candidate_sha256")
    pad_candidate = (pads.get("subject") or {}).get("candidate_sha256")
    candidate = _require_sha256("probe subject candidate_sha256", candidate)
    _require_sha256("pads subject candidate_sha256", pad_candidate)
    if candidate != pad_candidate:
        raise ValueError(
            "probe and pads candidate_sha256 do not match")

    raw = (probe.get("sides") or {}).get(side)
    pad_side = (pads.get("sides") or {}).get(side)
    if raw is None or pad_side is None:
        raise ValueError(f"both documents must carry side {side}")
    selected_candidate = None
    if probe_schema == "af-posed-hand/2":
        if not candidate_id:
            raise ValueError("candidate_id is required for af-posed-hand/2")
        matches = [row for row in raw.get("candidates") or []
                   if row.get("id") == candidate_id]
        if len(matches) != 1:
            raise ValueError(
                f"candidate_id {candidate_id!r} was not found exactly once")
        selected_candidate = matches[0]
        raw = {**raw, "frames": selected_candidate.get("frames")}
        declared = [float(value) for value in
                    selected_candidate.get("fractions") or []]
        measured = [float(row.get("frac")) for row in
                    selected_candidate.get("frames") or []]
        if declared != measured:
            raise ValueError(
                "selected candidate fractions do not match its frames")
    elif candidate_id not in {None, "legacy"}:
        raise ValueError(
            "candidate_id is only selectable on af-posed-hand/2")
    ids = [int(value) for value in raw.get("vertex_ids") or []]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("probe vertex_ids must be non-empty and unique")
    raw_regions = raw.get("vertex_region") or []
    if len(raw_regions) != len(ids):
        raise ValueError("vertex_region must align exactly with vertex_ids")
    if raw.get("faces_index_into") != "the per-side vertex_ids order":
        raise ValueError("probe faces do not declare their index basis")

    faces = []
    for face in raw.get("faces") or []:
        try:
            faces.append([ids[int(index)] for index in face])
        except (IndexError, TypeError, ValueError) as exc:
            raise ValueError("probe face index is outside vertex_ids") from exc

    digits = pad_side.get("digits") or {}
    thumb_pad = {int(value) for value in
                 (digits.get("thumb") or {}).get("vertex_ids") or []}
    index_pad = {int(value) for value in
                 (digits.get("index") or {}).get("vertex_ids") or []}
    known = set(ids)
    if not thumb_pad or not index_pad:
        raise ValueError("both thumb and index pad vertex sets are required")
    if not (thumb_pad | index_pad) <= known:
        raise ValueError("pad document names vertices absent from the probe")

    regions = {}
    for vertex, raw_region in zip(ids, raw_regions):
        region = str(raw_region)
        if vertex in thumb_pad:
            region = "thumb_pad"
        elif vertex in index_pad:
            region = "index_pad"
        elif region == "thumb":
            region = "thumb_body"
        elif region == "index":
            region = "index_nonpad"
        regions[vertex] = region

    fractions = {}
    for vertex in ids:
        value = (vertex_fraction.get(vertex)
                 if vertex in vertex_fraction
                 else vertex_fraction.get(str(vertex)))
        if value is not None:
            fractions[vertex] = float(value)

    frames = []
    seen_fractions = set()
    for number, frame in enumerate(raw.get("frames") or []):
        frac = float(frame.get("frac"))
        if not 0.0 <= frac <= 1.0 or frac in seen_fractions:
            raise ValueError("frame fractions must be unique and in [0, 1]")
        seen_fractions.add(frac)
        coords = frame.get("co_palm_mm") or []
        if len(coords) != len(ids):
            raise ValueError(
                f"frame {number} coordinates do not align with vertex_ids")
        positions = {}
        for vertex, coord in zip(ids, coords):
            try:
                positions[vertex] = (float(coord["F"]), float(coord["S"]),
                                     float(coord["N"]))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"frame {number} has a malformed palm coordinate") from exc
        frames.append({"frac": frac, "positions_mm": positions,
                       "controls": {key: copy.deepcopy(value)
                                    for key, value in frame.items()
                                    if key not in {"frac", "co_palm_mm"}}})
    if not frames:
        raise ValueError("probe side carries no evaluated frames")
    if [row["frac"] for row in frames] != sorted(seen_fractions):
        raise ValueError("frame fractions must be sorted")

    evidence_digest = hashlib.sha256(
        f"probe:{probe_digest}\npads:{pads_digest}\n".encode("ascii")
    ).hexdigest()
    return {
        "schema": "af-pinch-feasibility-side/1",
        "side": side,
        "units": "mm",
        "candidate_sha256": candidate,
        "evidence_digest": evidence_digest,
        "producer": "factory.motion.pinchfeasibility.from_probe_documents",
        "probe_schema": probe_schema,
        "probe_candidate_id": (candidate_id if selected_candidate else
                               "legacy"),
        "probe_candidate_pose": copy.deepcopy(
            (selected_candidate or {}).get("pose")),
        "probe_candidate_pose_sha256": (
            (selected_candidate or {}).get("pose_sha256")),
        "source_digests": {"probe_sha256": probe_digest,
                           "pads_sha256": pads_digest},
        "vertex_ids": ids,
        "faces": faces,
        "vertex_region": regions,
        "vertex_fraction": fractions,
        "thumb_pad_vertices": sorted(thumb_pad),
        "index_pad_vertices": sorted(index_pad),
        "frames": frames,
        "opposition_facts": copy.deepcopy(opposition_facts),
        "opposition_thresholds": copy.deepcopy(opposition_thresholds),
    }


def synthetic_control(kind, side):
    """A tiny auditable control, never evidence about the real avatar."""
    if kind not in {"positive", "planar"}:
        raise ValueError(f"unknown synthetic control {kind!r}")
    if side not in {"Left", "Right"}:
        raise ValueError(f"unknown side {side!r}")
    positions = {
        101: (0.0, 0.0, 0.0),
        102: (0.0, 1.0, 0.0),
        103: (0.0, 0.0, 1.0),
        201: (2.0, 3.0, 0.0),
        202: (2.0, 4.0, 0.0),
        203: (2.0, 3.0, 1.0),
    }
    return {
        "schema": "af-pinch-feasibility-side/1",
        "side": side,
        "units": "mm",
        "candidate_sha256": "0" * 64,
        "evidence_digest": "1" * 64,
        "producer": "factory.motion.pinchfeasibility.synthetic_control",
        "vertex_ids": [101, 102, 103, 201, 202, 203],
        "faces": [[101, 102, 103], [201, 202, 203]],
        "vertex_region": {
            101: "thumb_pad", 102: "thumb_pad", 103: "thumb_pad",
            201: "index_pad", 202: "index_pad", 203: "index_pad",
        },
        "vertex_fraction": {
            101: 0.8, 102: 0.8, 103: 0.8,
            201: 0.8, 202: 0.8, 203: 0.8,
        },
        "thumb_pad_vertices": [101, 102, 103],
        "index_pad_vertices": [201, 202, 203],
        "frames": [
            {"frac": 0.0, "positions_mm": copy.deepcopy(positions)},
            {"frac": 1.0, "positions_mm": copy.deepcopy(positions)},
        ],
        "opposition_facts": _trajectory_facts(side, planar=kind == "planar"),
        "opposition_thresholds": _trajectory_thresholds(),
    }


#: The exogenous coverage guard, or None. `_validate_subject`
#: checks the subject against its OWN vertex_ids and is therefore
#: structurally blind to a subject that SHRANK -- there is no
#: reference in it to be smaller *than*. This is where one gets
#: injected, without `factory/` importing `tools/`.
#:
#: SHAPE, and it is not a detail. The guard takes
#: `(subject, result)` and returns a RESULT: it may downgrade
#: `status` and ADD strings to `stop_reasons`, and every measured
#: field survives. `tools/af/z33_coverage_gate.guard_result` is
#: exactly this shape.
#:
#: A hook that instead returned REASONS before measurement -- the
#: shape first proposed -- routes the refusal through
#: `_stopped_result`, and that carries no `pad_gap_trajectory`,
#: no `endpoint_pad_vertex_gap_mm` and an `opposition` with no
#: `conditions`. The only production caller,
#: `tools/af/z25_evaluated_feasibility.py`, reads all three at
#: lines 1053, 1080 and 1083. It would raise KeyError before it
#: could report the refusal.
#:
#: `None` is PERMISSIVE and is deliberately the landing default:
#: flipping it fail-closed in the same change STOPs every
#: existing caller including z25's synthetic controls. That flip
#: is its own change -- see B3d. Until it happens this hook
#: protects nothing on its own.
COVERAGE_GUARD = None


def _validate_subject(subject):
    reasons = []
    if subject.get("schema") != "af-pinch-feasibility-side/1":
        reasons.append("schema must be af-pinch-feasibility-side/1")
    if subject.get("side") not in {"Left", "Right"}:
        reasons.append("side must be independently declared Left or Right")
    if subject.get("units") != "mm":
        reasons.append("units must be explicitly mm")
    for field in ("candidate_sha256", "evidence_digest"):
        if not _SHA256_RE.fullmatch(str(subject.get(field, ""))):
            reasons.append(f"{field} must be a full lowercase SHA-256")
    if not subject.get("producer"):
        reasons.append("producer is required")
    vertex_ids = subject.get("vertex_ids") or []
    if not vertex_ids:
        reasons.append("vertex_ids is empty")
    elif len(set(vertex_ids)) != len(vertex_ids):
        reasons.append("vertex_ids contains duplicates")
    known = set(vertex_ids)
    for field in ("thumb_pad_vertices", "index_pad_vertices"):
        values = subject.get(field) or []
        if not values:
            reasons.append(f"{field} is empty")
        elif not set(values) <= known:
            reasons.append(f"{field} names vertices outside vertex_ids")
    frames = subject.get("frames") or []
    if not frames:
        reasons.append("frames is empty")
    fractions = []
    for index, frame in enumerate(frames):
        try:
            frac = float(frame.get("frac"))
        except (TypeError, ValueError):
            reasons.append(f"frames[{index}].frac is not numeric")
            continue
        fractions.append(frac)
        if not 0.0 <= frac <= 1.0:
            reasons.append(f"frames[{index}].frac is outside [0, 1]")
        positions = frame.get("positions_mm") or {}
        missing = known - set(positions)
        if missing:
            reasons.append(
                f"frames[{index}].positions_mm misses {len(missing)} vertices")
    if fractions:
        if len(set(fractions)) != len(fractions) or fractions != sorted(fractions):
            reasons.append("frame fractions must be sorted and unique")
        if fractions[0] != 0.0:
            reasons.append("frame fractions must start at rest (0.0)")
    faces = subject.get("faces") or []
    if not faces:
        reasons.append("faces is empty; collision absence was not measured")
    region_map = subject.get("vertex_region") or {}
    for face in faces:
        if len(face) < 3 or not set(face) <= known:
            reasons.append("faces contain an invalid or unknown vertex")
            break
        if any(vertex not in region_map for vertex in face):
            reasons.append("vertex_region is incomplete for surface faces")
            break
    facts = subject.get("opposition_facts")
    thresholds = subject.get("opposition_thresholds")
    if not isinstance(facts, dict):
        reasons.append("opposition_facts is required")
    else:
        if facts.get("candidate") != subject.get("candidate_sha256"):
            reasons.append(
                "opposition_facts.candidate does not match candidate_sha256")
        if facts.get("evidence_digest") != subject.get("evidence_digest"):
            reasons.append(
                "opposition_facts.evidence_digest does not match evidence_digest")
    if not isinstance(thresholds, dict):
        reasons.append("opposition_thresholds is required")
    elif thresholds.get("gate_eligible") is not False:
        reasons.append(
            "opposition_thresholds.gate_eligible must remain false for z25")
    return reasons


def _stopped_result(subject, reasons):
    return {
        "schema": "af-pinch-feasibility-result/1",
        "side": subject.get("side"),
        "status": STOP,
        "stop_reasons": list(reasons),
        "min_pad_vertex_gap_mm": None,
        "pinch": {"status": STOP, "ceiling_mm": PINCH_CEILING_MM},
        "collision": {"status": STOP},
        "opposition": {"verdict": STOP, "gate_eligible": False},
        "gate_eligible": False,
    }


def evaluate_side(subject):
    """Combine the measured pad gap with the signed O4 verdict."""
    reasons = _validate_subject(subject)
    if reasons:
        return _stopped_result(subject, reasons)
    thumb = subject["thumb_pad_vertices"]
    index = subject["index_pad_vertices"]
    pad_gap_trajectory = []
    for frame in subject["frames"]:
        positions = frame["positions_mm"]
        gap = min(_distance(positions[a], positions[b])
                  for a in thumb for b in index)
        pad_gap_trajectory.append({"frac": float(frame["frac"]),
                                   "vertex_gap_mm": gap})
    min_gap = min(row["vertex_gap_mm"] for row in pad_gap_trajectory)
    endpoint_gap = pad_gap_trajectory[-1]["vertex_gap_mm"]
    pinch_status = PASS if endpoint_gap <= PINCH_CEILING_MM else STOP
    measurement_stops = []
    declared_endpoint = subject["opposition_facts"].get(
        "endpoint_surface_gap_mm")
    try:
        endpoint_error = abs(float(declared_endpoint) - endpoint_gap)
    except (TypeError, ValueError):
        endpoint_error = None
    if endpoint_error is None or endpoint_error > 1.0e-6:
        measurement_stops.append(
            "opposition_facts.endpoint_surface_gap_mm does not match "
            "the evaluated pad vertex measurement")
    collision_frames = []
    for frame in subject["frames"]:
        measured = analyse_collisions(
            subject.get("faces") or [], frame["positions_mm"],
            subject.get("vertex_region") or {},
            subject.get("vertex_fraction") or {})
        measured["frac"] = frame["frac"]
        collision_frames.append(measured)
    trajectory_collision = classify_collision_trajectory(collision_frames)
    rest_index = trajectory_collision["rest_frame_index"]
    allowance = None
    allowance_verdict = None
    if rest_index is None:
        allowance_verdict = {
            "status": STOP,
            "why": ("no exact frac=0 rest frame exists, so no collar could "
                    "be authored from topology")}
    else:
        try:
            allowance = build_collar_allowance(
                collision_frames[rest_index],
                subject.get("faces") or [],
                subject.get("vertex_region") or {},
                subject.get("vertex_fraction") or {})
        except ValueError as exc:
            allowance_verdict = {
                "status": STOP,
                "why": f"the collar allowance could not be built: {exc}"}
        else:
            allowance_verdict = classify_frames_against_collar(
                collision_frames, allowance)
    collision_status = allowance_verdict["status"]
    collision = {
        "status": collision_status,
        "allowance": allowance_verdict,
        "allowance_document": allowance,
        "authority": (
            "the topology-bound collar allowance decides; exact rest-pair "
            "identity is retained below as a diagnostic and decides nothing"),
        "frames": collision_frames,
        "rest_frame_index": rest_index,
        "pair_deltas": trajectory_collision["pair_deltas"],
        "pair_delta_status": trajectory_collision["pair_delta_status"],
        "rest_whitelist_pair_count": trajectory_collision[
            "rest_whitelist_pair_count"],
        "rest_whitelist_method": trajectory_collision[
            "rest_whitelist_method"],
        "introduced_pair_count": trajectory_collision[
            "introduced_pair_count"],
        "introduced_pair_occurrences": trajectory_collision[
            "introduced_pair_occurrences"],
        "stop_reasons": trajectory_collision["stop_reasons"],
        "forbidden_intersections": sum(
            row["forbidden_intersections"] for row in collision_frames),
        "unmeasured_intersections": sum(
            row["unmeasured_intersections"] for row in collision_frames),
    }
    trajectory = o4traj.evaluate(subject["opposition_facts"],
                                 subject["opposition_thresholds"])
    statuses = (pinch_status, collision_status, trajectory["verdict"])
    status = (FAIL if FAIL in statuses else
              STOP if STOP in statuses or measurement_stops else PASS)
    # An unmeasured crossing is not a crossing that did not
    # happen. `collision_status` already STOPs on these; without
    # this the side STOPs with an EMPTY stop_reasons list and a
    # caller summarising by reason reports a cleaner hand than
    # exists.
    unmeasured_stops = []
    collar_unmeasured = int((allowance_verdict or {}).get("unmeasured") or 0)
    if collision["unmeasured_intersections"] or collar_unmeasured:
        unmeasured_stops.append(
            f"{collision['unmeasured_intersections']} crossing(s) could not "
            f"be measured and {collar_unmeasured} were classified UNMEASURED "
            f"against the collar")
    stop_reasons = [
        *measurement_stops,
        *trajectory_collision["stop_reasons"],
        *unmeasured_stops,
    ]
    result = {
        "schema": "af-pinch-feasibility-result/1",
        "side": subject["side"],
        "status": status,
        "stop_reasons": stop_reasons,
        "min_pad_vertex_gap_mm": min_gap,
        "endpoint_pad_vertex_gap_mm": endpoint_gap,
        "pad_gap_trajectory": pad_gap_trajectory,
        "pinch": {
            "status": pinch_status,
            "ceiling_mm": PINCH_CEILING_MM,
            "measurement": "minimum evaluated thumb-pad/index-pad vertex distance",
            "bound_on_true_surface_gap": "UPPER",
        },
        "collision": collision,
        "opposition": trajectory,
        "gate_eligible": False,
    }
    if COVERAGE_GUARD is None:
        return result
    return COVERAGE_GUARD(subject, result)


def evaluate_bilateral(subjects):
    """Evaluate two independently supplied sides; never mirror either."""
    missing = [side for side in ("Left", "Right") if side not in subjects]
    if missing:
        return {
            "schema": "af-pinch-feasibility-bilateral/1",
            "status": STOP,
            "stop_reasons": [
                f"{side} subject is required; bilateral evidence may not be derived"
                for side in missing],
            "sides": {},
            "bilateral_independence": True,
            "gate_eligible": False,
        }
    mismatched = [side for side in ("Left", "Right")
                  if subjects[side].get("side") != side]
    if mismatched:
        return {
            "schema": "af-pinch-feasibility-bilateral/1",
            "status": STOP,
            "stop_reasons": [
                f"{side} key carries a {subjects[side].get('side')!r} subject"
                for side in mismatched],
            "sides": {},
            "bilateral_independence": True,
            "gate_eligible": False,
        }
    sides = {side: evaluate_side(subjects[side])
             for side in ("Left", "Right")}
    statuses = [row["status"] for row in sides.values()]
    status = FAIL if FAIL in statuses else STOP if STOP in statuses else PASS
    return {
        "schema": "af-pinch-feasibility-bilateral/1",
        "status": status,
        # Both sides' reasons, kept. This return hardcoded an
        # empty list, so a side that STOPped contributed its
        # status to the bilateral verdict and none of its reasons.
        "stop_reasons": [f"{side}: {reason}"
                         for side in ("Left", "Right")
                         for reason in sides[side]["stop_reasons"]],
        "sides": sides,
        "bilateral_independence": True,
        "gate_eligible": False,
    }
