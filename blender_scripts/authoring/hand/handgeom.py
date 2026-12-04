"""Hand geometry, with no `bpy` in it.

Every number this lane authors or measures is computed here, off
Blender, so `tests/unit/motion/test_hand_shell.py` can exercise it
against synthetic tubes whose right answer is known by construction.
`limb_shell_probe` established this split and it is the only reason the
arithmetic in `docs/r14/ZYVRAX-HAND-SHELL.md` is checkable.

THREE THINGS IN HERE ARE NOT OBVIOUS AND ARE THE WHOLE POINT.

**A ring census needs no threshold.** `digit_joint_loop_density` is
UNMEASURED and `ZYVRAX-HAND-TOPOLOGY-PLAN.md` §1a derives ring and
pitch from a verts-per-millimetre figure under a stated near-square-quad
assumption. `ring_census` counts them instead: an edge is
CIRCUMFERENTIAL when it runs mostly around the digit and LONGITUDINAL
when it runs mostly along it, which is a comparison between an edge's
axial component and its own length -- not a tuned millimetre. Rings are
then the connected components of the circumferential subgraph.

**The tip criterion is a window, not a density.** `tip_window_count`
takes ring stations and reports how many vertices land inside
+/-3.5 mm of `s = 1.00`. A digit can carry twice the vertices it needs
and still measure 1, which is exactly what the right Middle does.

**A cap of N = 4m closes all-quad.** `grid_cap` returns the
(m+1) x (m+1) patch whose boundary IS the terminal ring, so the tip has
no pole. `faceparts.cap_ring` -- a triangle fan to a single apex -- is
kept in `POLE_CAP_IS_THE_NEGATIVE_CONTROL` as the named negative
control, because `ZYVRAX-HAND-PIPELINE.md` H9 names it as the port and
forbids a pole four lines later (plan finding 11.1).
"""

from __future__ import annotations

import math

# --------------------------------------------------------------------
# constants that come from somewhere, with the somewhere named
# --------------------------------------------------------------------

#: `contracts/hand-topology/lord-zyvrax.json#/features/fingertips`, and
#: `limb_shell_probe.DIGIT_HALF_SLAB_M`. Half the window the fingertip
#: measurability criterion is expressed in. NOT the `half_slab_mm: 6.0`
#: the `p1_shell_*.json` records declare at top level -- that is the arm
#: slab, and the digit sections use this undeclared 3.5 (plan §11.2).
TIP_HALF_WINDOW_MM = 3.5

#: The same contract's floor. Eight DOMINANT-weight shell vertices.
MIN_TIP_VERTS = 8

#: `MIN_RING_RESOLUTION` from the topology contract. A ring below this
#: is not a ring the contract will accept.
MIN_RING_RESOLUTION = 8

#: `MIN_LOOPS_IN_ZONE` -- loops that must sit inside a bending joint's
#: zone, from the same contract.
MIN_LOOPS_IN_ZONE = 3

#: An edge is circumferential when its axial component is less than
#: this fraction of its own length -- i.e. when it runs more around the
#: digit than along it. It is a direction test, not a distance
#: threshold, so it does not need calibrating to a mesh density.
CIRCUMFERENTIAL_AXIAL_FRACTION = 0.5

#: Kept so the report can name it. `faceparts.cap_ring` is a triangle
#: fan to one apex; H9 names it as the port for the fingertip and
#: forbids a pole. It is the negative control, never the operator.
POLE_CAP_IS_THE_NEGATIVE_CONTROL = "blender_scripts/authoring/lb_retopo/faceparts.py:307"


# --------------------------------------------------------------------
# vectors
# --------------------------------------------------------------------

def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def scale(a, k):
    return (a[0] * k, a[1] * k, a[2] * k)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def length(a):
    return math.sqrt(dot(a, a))


def dist(a, b):
    return length(sub(a, b))


def normalized(a):
    n = length(a)
    if n == 0.0:
        raise ValueError("cannot normalise a zero vector")
    return (a[0] / n, a[1] / n, a[2] / n)


def axial_t(p, root, tip):
    """Distance of `p` along the root->tip axis, in metres, unclamped.

    Unclamped deliberately: half the tip window lies PAST the Distal
    bone tail and the plan (§2c) records that nothing in the repository
    had ever reported whether any mesh is there.
    """
    u = normalized(sub(tip, root))
    return dot(sub(p, root), u)


def radial_r(p, root, tip):
    """Perpendicular distance of `p` from the root->tip axis."""
    u = normalized(sub(tip, root))
    d = sub(p, root)
    return length(sub(d, scale(u, dot(d, u))))


def frame(root, tip, up_hint=(0.0, 0.0, 1.0)):
    """An orthonormal frame with `w` along the axis.

    `up_hint` only picks which way `u` points around the axis; it is
    swapped for a second hint if it is parallel to the axis, so the
    frame is defined for every digit direction.
    """
    w = normalized(sub(tip, root))
    hint = up_hint
    if abs(dot(w, normalized(hint))) > 0.99:
        hint = (1.0, 0.0, 0.0)
    u = normalized(cross(hint, w))
    v = cross(w, u)
    return u, v, w


# --------------------------------------------------------------------
# the loop census
# --------------------------------------------------------------------

def adjacency(n_verts, edges):
    """Undirected adjacency as a list of sets, sized `n_verts`."""
    adj = [set() for _ in range(n_verts)]
    for a, b in edges:
        if a == b:
            continue
        adj[a].add(b)
        adj[b].add(a)
    return adj


def is_circumferential(pa, pb, axis_u,
                       fraction=CIRCUMFERENTIAL_AXIAL_FRACTION):
    """True when the edge runs more AROUND the digit than ALONG it.

    A comparison of the edge's axial component against its own length.
    No millimetre appears, so the test transfers between a 49 mm Index
    and a 104 mm redesigned Middle unchanged.
    """
    d = sub(pb, pa)
    ln = length(d)
    if ln == 0.0:
        return True
    return abs(dot(d, axis_u)) < fraction * ln


def ring_census(indices, coords, adj, root, tip,
                fraction=CIRCUMFERENTIAL_AXIAL_FRACTION):
    """Walk the real edge graph and count the rings.

    `indices` is the digit's vertex set, `coords` the whole mesh's
    positions, `adj` the whole mesh's adjacency. Only edges with BOTH
    ends in the set are considered, so a ring is never joined across
    the web to its neighbour.

    Returns rings sorted proximal to distal, each with its vertex
    count, its mean axial station and its mean radius; plus the median
    longitudinal pitch between consecutive rings and the largest
    valence seen, which is how a pole announces itself.
    """
    u = normalized(sub(tip, root))
    inside = set(indices)
    groups = {i: i for i in indices}

    def find(x):
        while groups[x] != x:
            groups[x] = groups[groups[x]]
            x = groups[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            groups[ry] = rx

    n_circ = n_long = 0
    max_valence = 0
    for i in indices:
        nbrs = [j for j in adj[i] if j in inside]
        max_valence = max(max_valence, len(nbrs))
        for j in nbrs:
            if j < i:
                continue
            if is_circumferential(coords[i], coords[j], u, fraction):
                union(i, j)
                n_circ += 1
            else:
                n_long += 1

    buckets = {}
    for i in indices:
        buckets.setdefault(find(i), []).append(i)

    rings = []
    for members in buckets.values():
        ts = [dot(sub(coords[i], root), u) for i in members]
        rs = [radial_r(coords[i], root, tip) for i in members]
        rings.append({
            "n": len(members),
            "t_mm": round(sum(ts) / len(ts) * 1000.0, 4),
            "t_span_mm": round((max(ts) - min(ts)) * 1000.0, 4),
            "r_mean_mm": round(sum(rs) / len(rs) * 1000.0, 4),
        })
    rings.sort(key=lambda r: r["t_mm"])

    steps = [rings[k + 1]["t_mm"] - rings[k]["t_mm"]
             for k in range(len(rings) - 1)]
    closed = [r for r in rings if r["n"] >= MIN_RING_RESOLUTION]
    return {
        "rings": rings,
        "ring_count": len(rings),
        "rings_at_or_above_min_resolution": len(closed),
        "min_ring_resolution_constant": MIN_RING_RESOLUTION,
        "median_pitch_mm": round(median(steps), 4) if steps else None,
        "circumferential_edges": n_circ,
        "longitudinal_edges": n_long,
        "max_valence": max_valence,
    }


def median(values):
    if not values:
        raise ValueError("median of nothing")
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


# --------------------------------------------------------------------
# the tip criterion, expressed as the window it actually is
# --------------------------------------------------------------------

def tip_window_count(ring_stations, axis_len_mm,
                     half_window_mm=TIP_HALF_WINDOW_MM):
    """How many vertices a ring schedule puts inside the tip window.

    `ring_stations` is `[(t_mm, n), ...]`. The criterion counts
    vertices within `+/-half_window` of `s = 1.00`, i.e. of
    `axis_len_mm` -- an ABSOLUTE window, which is why lengthening a
    digit makes the criterion harder rather than easier (plan §2b).
    """
    total = 0
    hit = []
    for t, n in ring_stations:
        if abs(t - axis_len_mm) <= half_window_mm + 1e-9:
            total += n
            hit.append((t, n))
    return {"count": total, "rings_in_window": hit,
            "meets_floor": total >= MIN_TIP_VERTS,
            "floor": MIN_TIP_VERTS,
            "half_window_mm": half_window_mm}


def window_fraction(axis_len_mm, half_window_mm=TIP_HALF_WINDOW_MM):
    """The window as a fraction of the digit, which is what shrinks."""
    return 2.0 * half_window_mm / axis_len_mm


# --------------------------------------------------------------------
# the tip ring schedule this lane authors
# --------------------------------------------------------------------

def tip_ring_stations(last_ring_t_mm, tip_t_mm, cuts):
    """Where `cuts` new rings go between the last ring and the tip.

    Even division of the terminal band. `cuts = 1` puts one ring at the
    midpoint; the band is ~7 mm today, so one cut lands ~3.5 mm short of
    the tip -- ON the edge of the window and not reliably inside it.
    `cuts = 2` puts rings at 1/3 and 2/3, and the distal one is ~2.3 mm
    short: inside, with margin, on every finger.

    Returns the new stations proximal to distal, in millimetres.
    """
    if cuts < 1:
        return []
    span = tip_t_mm - last_ring_t_mm
    return [last_ring_t_mm + span * (k + 1) / (cuts + 1) for k in range(cuts)]


def choose_cuts(last_ring_t_mm, tip_t_mm, ring_n,
                half_window_mm=TIP_HALF_WINDOW_MM,
                floor=MIN_TIP_VERTS, max_cuts=6):
    """The FEWEST cuts that put a whole ring inside the window.

    Deliberately the fewest: every cut is triangles on a budget that
    the Quest derivative has 450 of (plan §9), and the acceptance is
    that the tip can be measured, not that it is dense. Returns
    `(cuts, stations, predicted_count)`; `cuts` is None when no number
    of even cuts inside the terminal band can do it, which happens when
    the band itself is shorter than the window and the tip is already
    measurable.
    """
    for cuts in range(1, max_cuts + 1):
        stations = tip_ring_stations(last_ring_t_mm, tip_t_mm, cuts)
        inside = [t for t in stations
                  if abs(t - tip_t_mm) <= half_window_mm - 1e-9]
        if len(inside) * ring_n >= floor:
            return cuts, stations, len(inside) * ring_n
    return None, [], 0


# --------------------------------------------------------------------
# the all-quad cap
# --------------------------------------------------------------------

def grid_cap(n_ring):
    """The (m+1)x(m+1) all-quad patch that closes a ring of `n = 4m`.

    Returns `(boundary_order, interior_count, quads)` where `quads` are
    index quadruples into a combined list: boundary vertices occupy
    `0 .. n-1` in the order `boundary_order` walks the ring, and
    interior vertices follow. A ring of 16 gives a 5x5 grid: 9 interior
    vertices, 16 quads, maximum valence 4, NO POLE.

    A pole is what `faceparts.cap_ring` builds and what the fingertip
    must not have: `digit_density` requires 40% of the master's
    per-digit vertices to survive two decimation passes and a fan apex
    is the first thing a decimator collapses.
    """
    if n_ring % 4 != 0:
        raise ValueError(f"a grid cap needs n = 4m; got {n_ring}")
    m = n_ring // 4
    grid = [[None] * (m + 1) for _ in range(m + 1)]

    # walk the boundary of the (m+1)x(m+1) grid, which has exactly 4m
    # cells, and hand each one the next ring vertex
    boundary = []
    for j in range(m):
        boundary.append((0, j))
    for i in range(m):
        boundary.append((i, m))
    for j in range(m, 0, -1):
        boundary.append((m, j))
    for i in range(m, 0, -1):
        boundary.append((i, 0))
    assert len(boundary) == 4 * m

    for k, (i, j) in enumerate(boundary):
        grid[i][j] = k

    nxt = n_ring
    for i in range(1, m):
        for j in range(1, m):
            grid[i][j] = nxt
            nxt += 1
    interior = nxt - n_ring

    quads = []
    for i in range(m):
        for j in range(m):
            quads.append((grid[i][j], grid[i][j + 1],
                          grid[i + 1][j + 1], grid[i + 1][j]))
    return boundary, interior, quads


def cap_valences(n_ring):
    """Maximum vertex valence in the grid cap. 4 for every legal n."""
    boundary, interior, quads = grid_cap(n_ring)
    val = {}
    for q in quads:
        for k in range(4):
            a, b = q[k], q[(k + 1) % 4]
            val.setdefault(a, set()).add(b)
            val.setdefault(b, set()).add(a)
    return max(len(v) for v in val.values())


# --------------------------------------------------------------------
# girth: the part topology cannot buy (plan §5)
# --------------------------------------------------------------------

def girth_ceiling(spread_mm, r_a_mm, r_b_mm, clearance_mm):
    """Largest uniform girth scale two neighbouring digits allow.

    Three fingers make two gaps, so adjacent MCP centres sit
    `spread / 2` apart. `k_max = (spread/2 - g) / (r_a + r_b)`.
    """
    return (spread_mm / 2.0 - clearance_mm) / (r_a_mm + r_b_mm)


def mcp_audit_window(spread_mm, max_digit_radius_mm):
    """`s3_limbs.measure_joint`'s spherical filter has a window at the
    MCP row: the radius must exceed the digit's own shell radius and
    stay below HALF the adjacent-MCP spacing, or two digits pool into
    one measurement. Negative means the audit cannot be performed.

    Three fingers make two gaps, so adjacent centres are `spread / 2`
    apart and half of that is `spread / 4` -- not `spread / 2`, which
    is the outer-to-outer distance and would report a 20 mm window
    where there is a 1.9 mm one.
    """
    return spread_mm / 4.0 - max_digit_radius_mm


# --------------------------------------------------------------------
# the palm
# --------------------------------------------------------------------

def chord_error_mm(arch_h_mm, width_mm, samples):
    """Faceting of a transverse arch sampled `samples` times across.

    One half period of a cup, `y = h(1 - (2x/w)^2)`; the chord error
    between two samples `d` apart is `|y''| d^2 / 8` with
    `y'' = -8h/w^2`.

    **The width cancels.** `d = w/(n-1)`, so the result is `h/(n-1)^2`
    and the palm's transverse sampling requirement does not depend on
    how wide the palm turns out to be. `width_mm` is kept in the
    signature because the derivation is only checkable with it there,
    and because a caller that passes a width is a caller that has
    thought about the cup; but a table that varies the width and holds
    the sample count is reporting the same number twice.
    """
    if samples < 2:
        raise ValueError("an arch needs at least two samples")
    d = width_mm / (samples - 1)
    return abs(-8.0 * arch_h_mm / (width_mm ** 2)) * d * d / 8.0


def palm_width_lower_bound_mm(spread_mm, r_index_mm, r_little_mm):
    """The palm's outer width is at least the knuckle-centre spread
    plus each outer digit's own MCP radius. DERIVED, not measured:
    `mcp_outer_width_mm` is null in every committed record."""
    return spread_mm + r_index_mm + r_little_mm


def split_ring_resolution(n_digits, digit_ring, shared_columns_per_web=2):
    """The palm's closed ring at the split station.

    Four digits of ring `r` demand `n * r` boundary vertices; adjacent
    digits share `shared_columns_per_web` at each of `n - 1` webs.
    """
    webs = max(0, n_digits - 1)
    return n_digits * digit_ring - webs * shared_columns_per_web


# --------------------------------------------------------------------
# the fingertip dome -- what this lane actually authors
# --------------------------------------------------------------------
#
# THE MEASUREMENT CORRECTS THE PLAN HERE, so the arithmetic is written
# against what the mesh says rather than against §3 of
# `ZYVRAX-HAND-TOPOLOGY-PLAN.md`.
#
# The plan modelled the digits as ring-12 tubes at a ~7 mm pitch and
# priced the tip fix as extra rings in the terminal band. The terminal
# band of this mesh has no ring-12 in it: `handtipprobe` measures 3 to
# 17 vertices in the last 16 mm of a finger, all quads, valence 3-4,
# and the most distal vertex of the right Middle is a valence-3 point
# 1.819 mm short of its own bone tail with a radius of 1.503 mm. The
# tip is a CONE, not an under-sampled dome, and subdividing a cone
# cannot put eight vertices inside a 3.5 mm window: the apex has three
# incident edges, so every even subdivision of them contributes at most
# three interior points, whatever the cut count.
#
# So the operator is a REBUILT tip: a rounded fingertip of radius `R`
# whose rings are spaced by equal angle on that sphere. Equal angle is
# what puts several rings inside the window -- the axial spacing of a
# sphere's rings collapses towards the apex, which is exactly the
# property a cone does not have.


def interp_profile(samples, x):
    """Linear interpolation of a radius profile `[(x, r), ...]`.

    Clamped at both ends. `samples` need not be sorted.
    """
    if not samples:
        raise ValueError("an empty profile has no radius")
    pts = sorted(samples)
    if x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        return pts[-1][1]
    for k in range(len(pts) - 1):
        x0, r0 = pts[k]
        x1, r1 = pts[k + 1]
        if x0 <= x <= x1:
            if x1 == x0:
                return 0.5 * (r0 + r1)
            f = (x - x0) / (x1 - x0)
            return r0 + f * (r1 - r0)
    return pts[-1][1]


def bin_profile(samples, bin_mm=1.5, quantile=0.9):
    """A radius profile from a scatter of `(x, r)` vertex samples.

    A cross-section is an OVAL, so several vertices share an `x` at
    different radii and the raw scatter is not a profile at all -- the
    first version of `solve_tip_radius` written against the raw scatter
    solved for the apex's own 1.5 mm and produced a fingertip sphere
    smaller than the vertex spacing. Binned by `bin_mm` and reduced by
    a nearest-rank quantile, following `limb_shell_probe.nearest_rank`
    and its `p90`, which is what every committed digit radius in this
    campaign already is.
    """
    if not samples:
        raise ValueError("an empty scatter has no profile")
    bins = {}
    for x, r in samples:
        bins.setdefault(int(x // bin_mm), []).append((x, r))
    out = []
    for key in sorted(bins):
        rows = sorted(bins[key], key=lambda p: p[1])
        pick = rows[min(len(rows) - 1, int(quantile * len(rows)))]
        xs = [p[0] for p in bins[key]]
        out.append((sum(xs) / len(xs), pick[1]))
    return out


def solve_tip_radius(samples, lo=0.5, hi=12.0, steps=240, iterations=60):
    """The radius of the sphere that rounds this fingertip off.

    A sphere of radius `R` tangent to the digit axis at the tip has
    `r(x) = sqrt(2Rx - x^2)`, and at `x = R` that is exactly `R`. So
    the self-consistent tip radius is where the digit's OWN radius
    profile crosses the line `r = x`.

    **The LARGEST crossing, not the first.** A cone whose half-angle
    exceeds 45 degrees crosses `r = x` twice: once at its own sharp
    apex and once out on the shaft. The apex crossing is the defect --
    on the right Middle it is 1.4 mm, which would author a fingertip
    sphere smaller than the mesh's vertex spacing. The outer crossing
    is the largest sphere that still sits inside the finger, which is
    the one a rounded fingertip wants. Scanned coarsely from `hi`
    downwards, then bisected. Returns `None` when the profile never
    crosses and the caller has to choose, and say that it chose.
    """
    def f(x):
        return interp_profile(samples, x) - x

    prev_x = hi
    prev_f = f(hi)
    for k in range(1, steps + 1):
        x = hi - (hi - lo) * k / steps
        cur = f(x)
        if prev_f == 0.0:
            return prev_x
        if cur == 0.0:
            return x
        if (cur > 0.0) != (prev_f > 0.0):
            a, b = x, prev_x
            fa = cur
            for _ in range(iterations):
                m = 0.5 * (a + b)
                fm = f(m)
                if (fm > 0.0) == (fa > 0.0):
                    a, fa = m, fm
                else:
                    b = m
            return 0.5 * (a + b)
        prev_x, prev_f = x, cur
    return None


def sphere_radius_at(x, R):
    """`r(x) = sqrt(2Rx - x^2)` -- the tip sphere, `x` from the apex."""
    if x <= 0.0:
        return 0.0
    if x >= R:
        return R
    return math.sqrt(max(0.0, 2.0 * R * x - x * x))


#: Equal-angle rings on the tip sphere, equator first, innermost last.
#: 90 degrees is the equator (`x = R`) where the dome meets the shaft;
#: 18 is the innermost ring, which the quad cap closes.
#:
#: FIVE rings at equal angle, and the count is derived, not chosen for
#: neatness. `x = R(1 - cos t)`, so at these angles the stations are
#: `R x {1.000, 0.691, 0.412, 0.191, 0.049}`. The measured tip radii on
#: this mesh run 5.855 (right Middle) to 8.021 mm (right Little), and
#: over that whole range the three innermost stations all land inside
#: the +/-3.5 mm window: 2.41 / 1.12 / 0.29 mm at R = 5.855 and
#: 3.30 / 1.53 / 0.39 at R = 8.021. Four rings would leave the third at
#: 4.05 mm on the right Middle -- outside. Three rings inside the
#: window is what makes the criterion hold with the 2x margin the plan
#: asks for (§2a: it counts DOMINANT weight, and weights are H11).
DOME_ANGLES_DEG = (90.0, 72.0, 54.0, 36.0, 18.0)


def dome_stations(R, angles_deg=DOME_ANGLES_DEG):
    """Ring stations on the tip sphere, as `(x_from_tip, radius)`.

    `x = R(1 - cos t)` and `r = R sin t`. Proximal first.
    """
    out = []
    for a in angles_deg:
        t = math.radians(a)
        out.append((R * (1.0 - math.cos(t)), R * math.sin(t)))
    return out


def tip_schedule(boundary_x_mm, boundary_r_mm, R, target_pitch_mm=3.2,
                 angles_deg=DOME_ANGLES_DEG):
    """The full ring schedule from the cut boundary down to the cap.

    `boundary_x_mm` is the boundary loop's mean distance from the
    `s = 1.00` plane and `boundary_r_mm` its mean radius. Between the
    boundary and the sphere's equator the profile is a straight taper
    sampled at about `target_pitch_mm`; from the equator inwards it is
    the sphere at `angles_deg`.

    Returns `[(x_from_tip_mm, radius_mm), ...]`, distal-most LAST, not
    including the boundary loop itself.
    """
    if R >= boundary_x_mm:
        raise ValueError(
            f"tip radius {R:.4f} reaches past the cut at {boundary_x_mm:.4f}; "
            "cut deeper or choose a smaller radius")
    dome = dome_stations(R, angles_deg)
    equator_x, equator_r = dome[0]
    gap = boundary_x_mm - equator_x
    n_trans = max(0, int(round(gap / target_pitch_mm)) - 1)
    trans = []
    for k in range(1, n_trans + 1):
        f = k / (n_trans + 1.0)
        x = boundary_x_mm - f * gap
        r = boundary_r_mm + f * (equator_r - boundary_r_mm)
        trans.append((x, r))
    return trans + dome


def schedule_window_count(schedule, ring_n, cap_interior=0,
                          half_window_mm=TIP_HALF_WINDOW_MM):
    """How many vertices a schedule puts inside the tip window.

    The cap's interior vertices sit between the innermost ring and the
    apex, so they are inside the window whenever that ring is.
    """
    inside = [(x, r) for x, r in schedule if x <= half_window_mm + 1e-9]
    n = len(inside) * ring_n
    if inside:
        n += cap_interior
    return {"rings_inside": len(inside), "count": n,
            "meets_floor": n >= MIN_TIP_VERTS,
            "floor": MIN_TIP_VERTS,
            "stations_inside_mm": [round(x, 4) for x, _ in inside]}


def even_grid_dims(boundary_n):
    """The most balanced `(a, b)` with `2(a + b) == boundary_n`.

    A quad grid patch with an `a x b` cell layout has a boundary of
    `2(a + b)` edges and `(a - 1)(b - 1)` interior vertices, and every
    interior vertex has valence 4 -- there is no pole. Odd boundaries
    have no such patch and the caller must say what it did instead.
    """
    if boundary_n % 2 != 0:
        return None
    half = boundary_n // 2
    a = half // 2
    b = half - a
    if a < 1 or b < 1:
        return None
    return a, b


def grid_interior_count(boundary_n):
    dims = even_grid_dims(boundary_n)
    if dims is None:
        return None
    a, b = dims
    return (a - 1) * (b - 1)


def grid_cap_dims(a, b):
    """The all-quad patch that closes a rim of `2(a + b)` vertices.

    A generalisation of `grid_cap`, which is the square case `a == b`.
    Returns `(boundary, interior, quads)`:

      * `boundary` is the `(i, j)` walk of the rim, in order, so the
        caller can hand it the rim's own vertices;
      * `interior` is `(a - 1)(b - 1)`, every one of valence 4;
      * `quads` index a combined list -- rim first, in `boundary`
        order, then interior.

    THE WINDING MATTERS AND IS FIXED HERE. Quad `(i, j)` is emitted as
    `(i,j) (i,j+1) (i+1,j+1) (i+1,j)`, and the boundary walk starts by
    going `(0,0) -> (0,1)`, so a face on the rim traverses the rim in
    the SAME direction the walk does. The band below the cap traverses
    its last ring in the direction the ring is indexed, so the caller
    must hand this the rim REVERSED -- and it checks, rather than
    assuming, because a fingertip wound inside out renders as a hole.
    """
    if a < 1 or b < 1:
        raise ValueError(f"a grid patch needs a, b >= 1; got {a}, {b}")
    grid = [[None] * (b + 1) for _ in range(a + 1)]
    boundary = []
    for j in range(b):
        boundary.append((0, j))
    for i in range(a):
        boundary.append((i, b))
    for j in range(b, 0, -1):
        boundary.append((a, j))
    for i in range(a, 0, -1):
        boundary.append((i, 0))
    if len(boundary) != 2 * (a + b):
        raise ValueError("the boundary walk did not close")
    for k, (i, j) in enumerate(boundary):
        grid[i][j] = k
    nxt = len(boundary)
    for i in range(1, a):
        for j in range(1, b):
            grid[i][j] = nxt
            nxt += 1
    quads = []
    for i in range(a):
        for j in range(b):
            quads.append((grid[i][j], grid[i][j + 1],
                          grid[i + 1][j + 1], grid[i + 1][j]))
    return boundary, nxt - len(boundary), quads


def coons(corner_uv, edge_lookup):
    """A Coons blend at `(u, v)` from four boundary curves.

    `edge_lookup` supplies `left(v)`, `right(v)`, `bottom(u)`, `top(u)`
    as 3-vectors. Used to place a cap's interior vertices from its rim
    alone, so the patch inherits the fingertip's oval instead of being
    laid out on a circle.
    """
    u, v = corner_uv
    left, right, bottom, top = edge_lookup
    lc = add(scale(left(v), 1.0 - u), scale(right(v), u))
    tc = add(scale(bottom(u), 1.0 - v), scale(top(u), v))
    bl = scale(bottom(0.0), (1.0 - u) * (1.0 - v))
    br = scale(bottom(1.0), u * (1.0 - v))
    tl = scale(top(0.0), (1.0 - u) * v)
    tr = scale(top(1.0), u * v)
    corners = add(add(bl, br), add(tl, tr))
    return sub(add(lc, tc), corners)


# --------------------------------------------------------------------
# the CLAW alternative to the dome
# --------------------------------------------------------------------
#
# `contracts/hand-topology/lord-zyvrax.json#/features/fingertips` opens
# with a character requirement, not a measurement:
#
#     "Claw-like, not a rounded pad."
#
# A sphere cap is a rounded pad by definition -- near its apex
# `r ~ sqrt(2Rx)`, i.e. `r ∝ x^0.5`, and the surface meets the axis
# perpendicular to it. So the dome schedule above cannot be the only
# candidate this lane offers, and the second one is a power taper
#
#     r(x) = r_rim * (x / x_rim) ** p
#
# whose exponent is the finger's OWN, fitted in log-log to the vertices
# the cut is about to delete. p = 0.5 is the sphere, p = 1 is a straight
# cone, p > 1 is a needle. Fitting rather than choosing is what makes
# this a resample of the character instead of a new opinion about it,
# and the fitted value is reported per finger so the difference between
# the two candidates is a number rather than a preference.

#: The claw exponent is clamped into this band and the clamp is
#: reported. Below 0.5 the taper is blunter than a hemisphere, which is
#: the "rounded pad" the contract refuses; above 1.2 it is a needle,
#: and `#/features/fingertips` also says the tip "may not be so pointed
#: that it decimates away" on Quest.
CLAW_EXPONENT_MIN = 0.5
CLAW_EXPONENT_MAX = 1.2

#: Six rings at equal angle for the claw schedule, rim excluded. The
#: stations are `x_rim * (1 - cos t)`, so at 78..18 degrees they are
#: `x_rim x {0.792, 0.593, 0.412, 0.257, 0.134, 0.049}`. Over the rim
#: distances this mesh produces -- 9.88 to 13.20 mm -- that puts three
#: rings inside the +/-3.5 mm window on every finger.
CLAW_ANGLES_DEG = (78.0, 66.0, 54.0, 42.0, 30.0, 18.0)


def fit_taper_exponent(samples, x_min_mm=0.25):
    """Least-squares `p` in `r = c x^p`, in log-log.

    `samples` are the raw `(x_from_tip, radius)` vertex scatter -- NOT
    a binned profile, because binning by a quantile takes the fattest
    vertex in each bin and biases a taper flat. Returns `None` when
    fewer than three usable samples survive `x > x_min_mm`.
    """
    pts = [(math.log(x), math.log(r)) for x, r in samples
           if x > x_min_mm and r > 1e-9]
    n = len(pts)
    if n < 3:
        return None
    sx = sum(a for a, _ in pts)
    sy = sum(b for _, b in pts)
    sxx = sum(a * a for a, _ in pts)
    sxy = sum(a * b for a, b in pts)
    den = n * sxx - sx * sx
    if abs(den) < 1e-12:
        return None
    return (n * sxy - sx * sy) / den


def claw_schedule(boundary_x_mm, boundary_r_mm, p,
                  angles_deg=CLAW_ANGLES_DEG):
    """Ring stations and radii for a power taper to a point.

    Stations are `x_rim (1 - cos t)`, the same equal-angle spacing the
    dome uses -- the spacing is a SAMPLING choice and the exponent is
    the SHAPE choice, and keeping them separate is what lets the two
    candidates differ in exactly one thing.
    """
    if boundary_x_mm <= 0.0:
        raise ValueError("the rim must sit distal of the tip plane")
    out = []
    for a in angles_deg:
        x = boundary_x_mm * (1.0 - math.cos(math.radians(a)))
        out.append((x, boundary_r_mm * (x / boundary_x_mm) ** p))
    return out


def power_axial_at(radius_mm, boundary_x_mm, boundary_r_mm, p):
    """Invert `r(x)`: where on the taper does this radius sit?

    Used to drop a cap's interior vertices onto the taper without
    re-parameterising the patch, exactly as the dome does with the
    sphere.
    """
    if radius_mm <= 0.0:
        return 0.0
    f = min(1.0, radius_mm / boundary_r_mm)
    return boundary_x_mm * (f ** (1.0 / p))
