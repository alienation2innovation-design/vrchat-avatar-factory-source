"""Conservative-advancement clearance between evaluated frames.

WHAT THIS IS NOT. It is not a swept-volume proof by the intersection
method, and it does not pretend to be one. `analyse_collisions` measures
triangle CROSSINGS at the instants that were actually evaluated; between
two instants it says nothing at all, and no finite set of samples ever
will.

WHAT IT IS. For the class of contacts that would be forbidden, a bound
that holds for the whole interval rather than at its ends. If two
triangles are further apart at the start of an interval than the furthest
either of them can travel during it, they cannot touch inside it. That is
a distance argument, so it does not share the intersection method's
declared coplanar blind spot -- two coplanar triangles sliding past each
other are 0 mm apart and this reports 0 mm.

WHERE THE TRAVEL BOUND COMES FROM. Every vertex is carried by bones whose
motion is a rotation about a known pivot, so its distance from that pivot
times the angle turned bounds the arc it sweeps. Under linear blend
skinning a vertex path is a convex combination of those rigid arcs, so the
largest of them bounds the vertex. That premise is not assumed here: the
pivots are reconstructed host-side and checked against the probe's own
recorded bone endpoints, and the resulting bound is checked against every
measured displacement. Both checks travel with the certificate, because a
bound nobody falsified is not evidence.

The probe does not record the armature modifier's skinning mode. Rather
than treat that recording gap as a geometric fact, the premise is
established from the measurements that exist and the gap is reported.
"""
from __future__ import annotations

import math

from factory.motion import topology

PASS = "PASS"
FAIL = "FAIL"
STOP = "STOP"

CERTIFIED = "CERTIFIED"
UNCERTIFIED = "UNCERTIFIED"
NOT_APPLICABLE = "NOT_APPLICABLE"

#: ARC VERSUS CHORD. A rotation moves a point along an arc while the
#: radius-times-angle product is the arc length itself, so the product is
#: already an upper bound on the straight-line displacement. The margin is
#: carried anyway, fixed before measurement, to absorb the reconstruction
#: residual and the fact that a vertex is carried by several bones whose
#: pivots move. It is never tuned to make an interval certify.
ARC_MARGIN = 0.05

IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


# ------------------------------------------------------------------
# VECTORS
# ------------------------------------------------------------------


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale(a, k):
    return (a[0] * k, a[1] * k, a[2] * k)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm(a):
    return math.sqrt(_dot(a, a))


def _distance(a, b):
    return _norm(_sub(a, b))


# ------------------------------------------------------------------
# FORWARD KINEMATICS -- the pivots the probe actually posed about
# ------------------------------------------------------------------


def rotation_about(axis, degrees):
    """Rodrigues rotation about a unit-normalized axis."""
    length = _norm(axis)
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError("a rotation axis must be finite and non-zero")
    x, y, z = (component / length for component in axis)
    theta = math.radians(float(degrees))
    cos, sin = math.cos(theta), math.sin(theta)
    delta = 1.0 - cos
    return ((cos + x * x * delta, x * y * delta - z * sin,
             x * z * delta + y * sin),
            (y * x * delta + z * sin, cos + y * y * delta,
             y * z * delta - x * sin),
            (z * x * delta - y * sin, z * y * delta + x * sin,
             cos + z * z * delta))


def _mat_vec(matrix, vector):
    return tuple(sum(matrix[row][k] * vector[k] for k in range(3))
                 for row in range(3))


def _mat_mat(left, right):
    return tuple(tuple(sum(left[row][k] * right[k][column]
                           for k in range(3))
                       for column in range(3)) for row in range(3))


def chain_pose(joints, frac):
    """Walk one bone chain and return its live transform and pivots.

    ``joints`` is ordered root-first as ``(rest_head, axis_palm, degrees)``.
    `posed_hand_probe._set_hinge` writes each rotation in the bone's OWN
    rest space, so a child's effective axis travels with its parent; the
    parent transform is affine rather than a rotation about the root,
    which is the part that is easy to get wrong and produces a plausible
    answer tens of millimetres out.
    """
    rotation, translation = IDENTITY, (0.0, 0.0, 0.0)
    pivots = []
    for rest_head, axis, degrees in joints:
        head = _add(_mat_vec(rotation, rest_head), translation)
        pivots.append(head)
        turn = rotation_about(_mat_vec(rotation, axis),
                              float(degrees) * float(frac))
        rotation = _mat_mat(turn, rotation)
        translation = _add(_mat_vec(turn, _sub(translation, head)), head)
    return {"rotation": rotation, "translation": translation,
            "pivots": pivots}


def place(pose, point):
    return _add(_mat_vec(pose["rotation"], point), pose["translation"])


def thumb_joints(rest_chains, config):
    chain = rest_chains["Thumb"]
    return [
        (_palm(chain[0]["head_palm"]), tuple(config["cmc_axis_palm"]),
         float(config["cmc_deg"])),
        (_palm(chain[1]["head_palm"]), tuple(config["mcp_axis_palm"]),
         float(config["mcp_deg"])),
        (_palm(chain[2]["head_palm"]), tuple(config["ip_axis_palm"]),
         float(config["ip_deg"])),
    ]


def finger_joints(rest_chains, digit, finger_table):
    chain = rest_chains[digit]
    axis = tuple(finger_table["axis_palm"])
    sign = float(finger_table.get("sign", 1.0))
    return [
        (_palm(chain[index]["head_palm"]), axis,
         sign * float(finger_table[name]))
        for index, name in enumerate(("Proximal", "Intermediate", "Distal"))
        if index < len(chain)
    ]


def _palm(value):
    try:
        point = (float(value["F"]), float(value["S"]), float(value["N"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("a palm point needs finite F, S and N") from exc
    if not all(math.isfinite(component) for component in point):
        raise ValueError("a palm point needs finite F, S and N")
    return point


DIGITS = ("Thumb", "Index", "Middle", "Little")


def hand_joints(rest_chains, config, finger_table):
    """Every driven joint of one hand, per digit, root-first."""
    joints = {"Thumb": thumb_joints(rest_chains, config)}
    for digit in ("Index", "Middle", "Little"):
        if digit in rest_chains:
            joints[digit] = finger_joints(rest_chains, digit, finger_table)
    return joints


def verify_pivot_reconstruction(joints, frames, *, tolerance_mm,
                                rest_chains):
    """Falsify the pivot model against the probe's own bone endpoints.

    The probe records the ThumbDistal tail at every frame, and the v2
    probe adds head and tail for thumb and index. If the reconstruction
    cannot reproduce those, the displacement bound is being built on
    invented radii and the certificate is NOT_APPLICABLE.
    """
    checks = {
        "thumb_distal_tail_palm_mm": ("Thumb", "tail_palm", -1),
        "thumb_distal_head_palm_mm": ("Thumb", "head_palm", -1),
        "index_distal_tail_palm_mm": ("Index", "tail_palm", -1),
        "index_distal_head_palm_mm": ("Index", "head_palm", -1),
    }
    worst = 0.0
    worst_at = None
    compared = 0
    missing = []
    for frame in frames:
        frac = float(frame["frac"])
        controls = frame.get("controls") or frame
        for name, (digit, endpoint, bone) in checks.items():
            recorded = controls.get(name)
            if recorded is None:
                missing.append(name)
                continue
            if digit not in joints:
                continue
            pose = chain_pose(joints[digit], frac)
            rest = _palm(rest_chains[digit][bone][endpoint])
            error = _distance(place(pose, rest), _palm(recorded))
            compared += 1
            if error > worst:
                worst, worst_at = error, (name, frac)
    status = PASS if compared and worst <= tolerance_mm else (
        STOP if not compared else FAIL)
    return {
        "status": status,
        "comparisons": compared,
        "worst_error_mm": worst if compared else None,
        "worst_at": list(worst_at) if worst_at else None,
        "tolerance_mm": tolerance_mm,
        "controls_absent": sorted(set(missing)),
        "why": (
            "the reconstructed chain reproduces the probe's own recorded "
            "bone endpoints, so the pivots the bound uses are the pivots "
            "the pose actually turned about"
            if status == PASS else
            "the reconstruction does not reproduce the recorded bone "
            "endpoints, so no displacement bound may be built on it"),
    }


# ------------------------------------------------------------------
# DISPLACEMENT BOUND
# ------------------------------------------------------------------


#: The bound written into the z25 decisions: sum every driven joint's
#: radius-times-angle. Correct, and on this hand a vertex is charged for
#: nine finger joints it is not weighted to.
SUM_OVER_ALL_JOINTS = "sum_over_all_joints"

#: The bound the SAME convexity premise implies. Under linear blend
#: skinning p = sum_j w_j M_j p with sum_j w_j = 1, so the displacement is
#: bounded by the LARGEST rigid image's displacement rather than by their
#: sum; and each rigid image only turns about its own chain's joints. So
#: the bound is the max over digits of the within-chain sum. It is never
#: larger than SUM_OVER_ALL_JOINTS and is derived from the premise D2
#: already states, not from a new one.
MAX_OVER_CHAINS = "max_over_chains"


def _interval_pivots(joints, frac_start, frac_end):
    span = float(frac_end) - float(frac_start)
    per_digit = {}
    for digit, chain in sorted(joints.items()):
        start = chain_pose(chain, frac_start)["pivots"]
        end = chain_pose(chain, frac_end)["pivots"]
        rows = []
        for index, (_head, _axis, degrees) in enumerate(chain):
            turn = abs(math.radians(float(degrees) * span))
            if turn > 0.0:
                rows.append((start[index], end[index], turn))
        per_digit[digit] = rows
    return per_digit


def vertex_displacement_bounds(joints, positions_start, positions_end,
                               frac_start, frac_end, *,
                               margin=ARC_MARGIN,
                               model=MAX_OVER_CHAINS):
    """Bound how far each vertex can travel across one interval.

    ``r_vj`` is always the LARGER of the vertex's distance to joint j's
    pivot at each end of the interval, so the radius is valid throughout.
    The two models differ only in how those contributions are combined --
    see SUM_OVER_ALL_JOINTS and MAX_OVER_CHAINS.

    WHY THE COMBINATION MATTERS, measured on this candidate at interval
    [0.0, 0.03125] of the Left hand: the largest vertex actually moves
    4.347346 mm, the sum over all joints bounds it at 48.429126 mm, and
    the max over chains bounds it at 16.869703 mm. Both are valid; only
    the second is close enough to be worth anything, and neither is close
    enough to certify this hand -- which is a fact about the missing
    per-vertex weights, not about the geometry.
    """
    per_digit = _interval_pivots(joints, frac_start, frac_end)
    bounds = {}
    for vertex, start_point in positions_start.items():
        end_point = positions_end.get(vertex)

        def chain_total(rows):
            total = 0.0
            for pivot_start, pivot_end, turn in rows:
                radius = max(_distance(start_point, pivot_start),
                             _distance(end_point, pivot_end)
                             if end_point is not None else 0.0)
                total += radius * turn
            return total

        if model == SUM_OVER_ALL_JOINTS:
            value = sum(chain_total(rows) for rows in per_digit.values())
        elif model == MAX_OVER_CHAINS:
            value = max((chain_total(rows) for rows in per_digit.values()),
                        default=0.0)
        else:
            raise ValueError(f"unknown displacement bound model {model!r}")
        bounds[vertex] = value * (1.0 + margin)
    return bounds


def falsify_displacement_bound(bounds, positions_start, positions_end):
    """Every MEASURED displacement must fit inside its own bound.

    This cannot see the interior of an interval, so it is necessary and
    not sufficient. It is here because a bound that is already violated at
    the sampled ends is not a bound at all, and the worst observed ratio
    says how much room the argument actually had.
    """
    worst_ratio = 0.0
    worst_vertex = None
    violations = []
    for vertex, bound in bounds.items():
        start = positions_start.get(vertex)
        end = positions_end.get(vertex)
        if start is None or end is None:
            continue
        moved = _distance(start, end)
        if bound <= 0.0:
            if moved > 0.0:
                violations.append(int(vertex))
            continue
        ratio = moved / bound
        if ratio > worst_ratio:
            worst_ratio, worst_vertex = ratio, int(vertex)
        if ratio > 1.0:
            violations.append(int(vertex))
    return {
        "status": FAIL if violations else PASS,
        "worst_measured_over_bound": worst_ratio,
        "worst_vertex": worst_vertex,
        "violating_vertices": sorted(violations)[:20],
        "violating_vertex_count": len(violations),
    }


# ------------------------------------------------------------------
# TRIANGLE-TO-TRIANGLE MINIMUM DISTANCE
# ------------------------------------------------------------------


def segment_distance(p0, p1, q0, q1):
    """Closest approach between two 3D segments, clamped at both ends."""
    u = _sub(p1, p0)
    v = _sub(q1, q0)
    w = _sub(p0, q0)
    a, b, c = _dot(u, u), _dot(u, v), _dot(v, v)
    d, e = _dot(u, w), _dot(v, w)
    denominator = a * c - b * b
    if denominator > 1.0e-12:
        s = max(0.0, min(1.0, (b * e - c * d) / denominator))
    else:
        s = 0.0
    t = (b * s + e) / c if c > 1.0e-12 else 0.0
    if t < 0.0:
        t = 0.0
        s = max(0.0, min(1.0, -d / a)) if a > 1.0e-12 else 0.0
    elif t > 1.0:
        t = 1.0
        s = max(0.0, min(1.0, (b - d) / a)) if a > 1.0e-12 else 0.0
    return _distance(_add(p0, _scale(u, s)), _add(q0, _scale(v, t)))


def point_triangle_distance(point, triangle):
    """Distance from a point to the closest point of a triangle."""
    a, b, c = triangle
    ab, ac, ap = _sub(b, a), _sub(c, a), _sub(point, a)
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return _distance(point, a)
    bp = _sub(point, b)
    d3, d4 = _dot(ab, bp), _dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return _distance(point, b)
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        denominator = d1 - d3
        weight = d1 / denominator if abs(denominator) > 1.0e-12 else 0.0
        return _distance(point, _add(a, _scale(ab, weight)))
    cp = _sub(point, c)
    d5, d6 = _dot(ab, cp), _dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return _distance(point, c)
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        denominator = d2 - d6
        weight = d2 / denominator if abs(denominator) > 1.0e-12 else 0.0
        return _distance(point, _add(a, _scale(ac, weight)))
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        denominator = (d4 - d3) + (d5 - d6)
        weight = (d4 - d3) / denominator if abs(denominator) > 1.0e-12 else 0.0
        return _distance(point, _add(b, _scale(_sub(c, b), weight)))
    denominator = va + vb + vc
    if abs(denominator) <= 1.0e-12:
        return min(_distance(point, a), _distance(point, b),
                   _distance(point, c))
    closest = _add(a, _add(_scale(ab, vb / denominator),
                           _scale(ac, vc / denominator)))
    return _distance(point, closest)


def triangle_distance(left, right):
    """Minimum distance between two triangles; 0.0 when they meet.

    The repository had no such routine. `topology.triangle_overlap`
    answers a different question -- how far a crossing extends -- and
    returns None for triangles that miss, so it carries no distance for a
    disjoint pair, which is exactly the pair a clearance argument is about.
    """
    if topology.triangle_overlap(list(left), list(right),
                                 eps=0.0) is not None:
        return 0.0
    best = math.inf
    for index in range(3):
        p0, p1 = left[index], left[(index + 1) % 3]
        for other in range(3):
            q0, q1 = right[other], right[(other + 1) % 3]
            best = min(best, segment_distance(p0, p1, q0, q1))
    for point in left:
        best = min(best, point_triangle_distance(point, right))
    for point in right:
        best = min(best, point_triangle_distance(point, left))
    return best


# ------------------------------------------------------------------
# BROAD PHASE WITH PER-TRIANGLE INFLATION
# ------------------------------------------------------------------


def _bounds(points):
    lows = [min(point[axis] for point in points) for axis in range(3)]
    highs = [max(point[axis] for point in points) for axis in range(3)]
    return lows, highs


def inflated_pairs(triangles, positions, radii):
    """Pairs whose boxes overlap once each is grown by its OWN radius.

    `pinchfeasibility.sweep_aabb_pairs` grows every box by one shared
    epsilon, which answers "who might already be touching". This answers
    "who might touch during the interval", where each triangle carries a
    different reach, so it is a different query rather than a second copy
    of the same one.
    """
    boxes = []
    for index, item in enumerate(triangles):
        points = [positions[vertex] for vertex in item[0]]
        lows, highs = _bounds(points)
        radius = radii[index]
        boxes.append((lows[0] - radius, highs[0] + radius,
                      lows[1] - radius, highs[1] + radius,
                      lows[2] - radius, highs[2] + radius))
    order = sorted(range(len(boxes)), key=lambda index: boxes[index][0])
    pairs = []
    active = []
    for index in order:
        box = boxes[index]
        active = [other for other in active if boxes[other][1] >= box[0]]
        for other in active:
            candidate = boxes[other]
            if (candidate[3] < box[2] or box[3] < candidate[2] or
                    candidate[5] < box[4] or box[5] < candidate[4]):
                continue
            pairs.append((min(other, index), max(other, index)))
        active.append(index)
    return pairs


# ------------------------------------------------------------------
# THE CERTIFICATE
# ------------------------------------------------------------------


def forbidden_pair_filter(triangles, vertex_region, allowance,
                          *, pad_regions=("thumb_pad", "index_pad")):
    """Decide which triangle pairs are ALLOWED to come into contact.

    Three classes may touch and everything else may not: a pair inside one
    digit's authored collar, a fold inside a single surface, and the
    thumb-pad against the index-pad, which is the contact the whole task
    is FOR. `forbidden` is the complement, and it is the class the
    clearance argument has to keep apart.
    """
    collars = {}
    for digit, collar in ((allowance or {}).get("collars") or {}).items():
        collars[digit] = {tuple(int(v) for v in key)
                          for key in collar.get("triangle_keys") or []}
    keys = [tuple(sorted(int(v) for v in item[0])) for item in triangles]
    regions = [tuple(sorted({vertex_region.get(v) for v in item[0]},
                            key=str)) for item in triangles]
    is_pad = [any(region in pad_regions for region in row) for row in regions]
    thumb_pad = [row == ("thumb_pad",) for row in regions]
    index_pad = [row == ("index_pad",) for row in regions]

    def allowed(left, right):
        if thumb_pad[left] and index_pad[right]:
            return True
        if index_pad[left] and thumb_pad[right]:
            return True
        if regions[left] == regions[right] and len(regions[left]) == 1:
            return True
        if is_pad[left] or is_pad[right]:
            return False
        for members in collars.values():
            if keys[left] in members and keys[right] in members:
                return True
        return False

    return allowed


def certify_interval(triangles, positions_start, positions_end, joints,
                     *, frac_start, frac_end, allowed, margin=ARC_MARGIN,
                     keep=12, model=MAX_OVER_CHAINS, bounds_provider=None):
    """Can any forbidden pair meet between these two evaluated frames?

    ``bounds_provider`` is how measured skin weights get in. Without it
    every vertex is charged against every digit's chain, because nothing
    says which bones carry it; with it a palm vertex is charged nothing
    for the thumb's sixty degrees. Both bounds are reported either way,
    so the reader can see which one the verdict rests on.
    """
    if bounds_provider is not None:
        bounds = bounds_provider(positions_start, frac_start, frac_end)
        model = "weighted_max_over_carrying_chains"
    else:
        bounds = vertex_displacement_bounds(
            joints, positions_start, positions_end, frac_start, frac_end,
            margin=margin, model=model)
    declared = vertex_displacement_bounds(
        joints, positions_start, positions_end, frac_start, frac_end,
        margin=margin, model=SUM_OVER_ALL_JOINTS)
    falsifier = falsify_displacement_bound(
        bounds, positions_start, positions_end)
    radii = [max(bounds.get(vertex, 0.0) for vertex in item[0])
             for item in triangles]
    candidates = inflated_pairs(triangles, positions_start, radii)

    tested = 0
    uncertified = []
    tightest = None
    for left, right in candidates:
        if set(triangles[left][0]) & set(triangles[right][0]):
            continue
        if allowed(left, right):
            continue
        reach = radii[left] + radii[right]
        clearance = triangle_distance(
            [positions_start[vertex] for vertex in triangles[left][0]],
            [positions_start[vertex] for vertex in triangles[right][0]])
        tested += 1
        slack = clearance - reach
        if tightest is None or slack < tightest[0]:
            tightest = (slack, left, right, clearance, reach)
        if clearance <= reach:
            uncertified.append({
                "triangles": [left, right],
                "clearance_mm": clearance,
                "travel_bound_mm": reach,
            })

    verdict = CERTIFIED if not uncertified else UNCERTIFIED
    if falsifier["status"] != PASS:
        verdict = NOT_APPLICABLE
    return {
        "frac_start": float(frac_start),
        "frac_end": float(frac_end),
        "verdict": verdict,
        "forbidden_pairs_tested": tested,
        "broad_phase_candidates": len(candidates),
        "uncertified_pair_count": len(uncertified),
        "uncertified_pairs": sorted(
            uncertified, key=lambda row: row["clearance_mm"])[:keep],
        "bound_model": model,
        "max_travel_bound_mm": max(radii) if radii else 0.0,
        "max_travel_bound_declared_sum_mm": (
            max(declared.values()) if declared else 0.0),
        "max_measured_movement_mm": max(
            (_distance(point, positions_end[vertex])
             for vertex, point in positions_start.items()
             if vertex in positions_end), default=0.0),
        "tightest_margin_mm": None if tightest is None else tightest[0],
        "displacement_bound_falsifier": falsifier,
    }


def certify_trajectory(subject, joints, allowance, *, margin=ARC_MARGIN,
                       pivot_check=None, bounds_provider=None,
                       reskin_check=None):
    """Certify every interval of one evaluated trajectory."""
    frames = list(subject.get("frames") or [])
    if len(frames) < 2:
        return {"status": STOP, "intervals": [],
                "why": "a certificate needs at least two evaluated frames"}
    triangles = topology.triangulate(subject.get("faces") or [])
    allowed = forbidden_pair_filter(
        triangles, subject.get("vertex_region") or {}, allowance)

    intervals = []
    for index in range(len(frames) - 1):
        start, end = frames[index], frames[index + 1]
        intervals.append(certify_interval(
            triangles, start["positions_mm"], end["positions_mm"], joints,
            frac_start=start["frac"], frac_end=end["frac"],
            allowed=allowed, margin=margin,
            bounds_provider=bounds_provider))

    verdicts = {row["verdict"] for row in intervals}
    if NOT_APPLICABLE in verdicts:
        status = STOP
    elif UNCERTIFIED in verdicts:
        status = FAIL
    else:
        status = PASS
    if pivot_check is not None and pivot_check.get("status") != PASS:
        status = STOP
    # A WEIGHTED BOUND IS ONLY AS GOOD AS THE RE-SKINNER IT CAME FROM.
    # If the host cannot reproduce the recorded mesh, the weights it used
    # are not this mesh's weights and no interval may certify on them.
    if reskin_check is not None and reskin_check.get("status") != PASS:
        status = STOP
    return {
        "status": status,
        "arc_margin": margin,
        "reskin_falsifier": reskin_check,
        "bound_source": ("measured per-vertex deform weights"
                         if bounds_provider is not None else
                         "no weights recorded; every vertex charged "
                         "against every digit's chain"),
        "interval_count": len(intervals),
        "certified": sum(1 for row in intervals
                         if row["verdict"] == CERTIFIED),
        "uncertified": sum(1 for row in intervals
                           if row["verdict"] == UNCERTIFIED),
        "intervals": intervals,
        "pivot_reconstruction": pivot_check,
        "coplanar_blind_spot": False,
        "why_not_a_swept_proof": (
            "this bounds the FORBIDDEN class by distance and travel over "
            "each interval; it is not the intersection method's swept "
            "proof and does not replace one for any other class"),
    }


def certify_by_subdivision(triangles, frames, joints, *, allowed,
                           bounds_provider, reskin, max_depth=6,
                           margin=ARC_MARGIN, keep=8):
    """Narrow an uncertified interval until the bound stops being the
    reason, using frames the HOST generates.

    THIS IS WHAT THE RECORDED WEIGHTS BOUGHT. The travel bound scales
    with the interval, so an interval that fails only because the bound
    is wide can be split until it does not -- but every split used to
    need another Blender run to produce the intermediate frame. With a
    falsified re-skinner the host makes that frame itself, so depth costs
    arithmetic instead of a lease.

    It cannot separate a pair that ALREADY interpenetrates, and it does
    not pretend to: those are reported as `interpenetrating` and belong
    to the collar repair, not to sampling.
    """
    def clearance_at(positions, left, right):
        return triangle_distance(
            [positions[vertex] for vertex in triangles[left][0]],
            [positions[vertex] for vertex in triangles[right][0]])

    def one(start_frac, end_frac, start_positions, end_positions, depth):
        bounds = bounds_provider(start_positions, start_frac, end_frac)
        radii = [max(bounds.get(vertex, 0.0) for vertex in item[0])
                 for item in triangles]
        outstanding = []
        interpenetrating = []
        for left, right in inflated_pairs(triangles, start_positions, radii):
            if set(triangles[left][0]) & set(triangles[right][0]):
                continue
            if allowed(left, right):
                continue
            clearance = clearance_at(start_positions, left, right)
            if clearance > radii[left] + radii[right]:
                continue
            if clearance <= 0.0:
                interpenetrating.append(
                    {"triangles": [left, right], "clearance_mm": 0.0,
                     "frac": start_frac})
            else:
                outstanding.append(
                    {"triangles": [left, right],
                     "clearance_mm": clearance,
                     "travel_bound_mm": radii[left] + radii[right]})
        if not outstanding or depth <= 0:
            return {
                "frac_start": start_frac, "frac_end": end_frac,
                "depth_used": max_depth - depth,
                "verdict": (CERTIFIED if not outstanding
                            and not interpenetrating else UNCERTIFIED),
                "max_travel_bound_mm": max(radii) if radii else 0.0,
                "bound_limited_pairs": len(outstanding),
                "interpenetrating_pairs": len(interpenetrating),
                "worst": sorted(outstanding,
                                key=lambda row: row["clearance_mm"])[:keep],
                "interpenetrating": interpenetrating[:keep],
            }
        middle = (start_frac + end_frac) / 2.0
        middle_positions = reskin(middle)
        left_half = one(start_frac, middle, start_positions,
                        middle_positions, depth - 1)
        right_half = one(middle, end_frac, middle_positions,
                         end_positions, depth - 1)
        halves = [left_half, right_half]
        return {
            "frac_start": start_frac, "frac_end": end_frac,
            "depth_used": max(row["depth_used"] for row in halves),
            "verdict": (CERTIFIED
                        if all(row["verdict"] == CERTIFIED for row in halves)
                        else UNCERTIFIED),
            "max_travel_bound_mm": max(row["max_travel_bound_mm"]
                                       for row in halves),
            "bound_limited_pairs": sum(row["bound_limited_pairs"]
                                       for row in halves),
            "interpenetrating_pairs": sum(row["interpenetrating_pairs"]
                                          for row in halves),
            "worst": sorted(
                [item for row in halves for item in row["worst"]],
                key=lambda row: row["clearance_mm"])[:keep],
            "interpenetrating": [item for row in halves
                                 for item in row["interpenetrating"]][:keep],
        }

    rows = []
    for index in range(len(frames) - 1):
        start, end = frames[index], frames[index + 1]
        rows.append(one(float(start["frac"]), float(end["frac"]),
                        start["positions_mm"], end["positions_mm"],
                        max_depth))
    verdicts = {row["verdict"] for row in rows}
    return {
        "status": FAIL if UNCERTIFIED in verdicts else PASS,
        "max_depth": max_depth,
        "intervals_certified": sum(1 for row in rows
                                   if row["verdict"] == CERTIFIED),
        "interval_count": len(rows),
        "bound_limited_remaining": sum(row["bound_limited_pairs"]
                                       for row in rows),
        "interpenetrating_remaining": sum(row["interpenetrating_pairs"]
                                          for row in rows),
        "intervals": rows,
        "frames_are_host_generated": True,
        "why": ("subdivision narrows the travel bound and nothing else; a "
                "pair already interpenetrating belongs to the collar "
                "repair, not to sampling"),
    }
