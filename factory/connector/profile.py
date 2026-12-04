"""The adapter's RADIAL PROFILE: how the collar gets from the body's
seam to the part's contour, in the space between them.

WHY THIS IS A MODULE AND NOT THREE LINES IN THE WRITER. The first
collar was a straight lerp:

    blended = canonical[i] * (1.0 - t) + survivor_coords[i] * t

Station and radius are then driven by the SAME t, so radius is exactly
linear in station and the collar is a straight frustum. Every topology
instrument passed it -- one shell, zero boundary edges, zero true
non-manifold edges, 0.000103 mm outside the mask -- and Gary rejected
it on sight: "the collar creates an obvious bulge projecting into the
forearm just above the wrist seam".

He was reading a real thing that nothing measured. A straight loft
meets both frozen surfaces at C0 and never at C1. On this wrist the
BODY ARRIVES AT THE SEAM STILL WIDENING -- d(radius)/d(station) is
positive on 50 of 55 seam vertices, mean +0.2305 mm/mm and up to
+0.9560 -- while the straight collar leaves the same edge loop heading
INWARD at about -0.5 mm/mm on the wide sectors. That is a slope
reversal of ~1.4 mm/mm across one edge loop. The forearm's own mass,
still flaring right up to the cut, is left standing proud of a surface
that turns hard away behind it. There is no extra material anywhere:
the bulge is the crease.

WHAT REPLACES IT, and why not simply "make it C1". Continuing the
body's outward slope into the collar is exactly how you BUILD the
ballooned ridge Gary rejected -- the surface would widen, peak, and
come back. So the rule is narrower than tangency:

    FOLLOW THE BODY'S OWN DIRECTION WHEREVER FOLLOWING IT ADDS NO
    MATERIAL, AND OTHERWISE LEAVE THE SEAM PARALLEL TO THE LIMB.

That is `min(body_slope, 0)`: the five narrowing vertices get true
tangency, the fifty widening ones get zero, and no vertex gets a slope
that grows the silhouette. Zero is not a fudge -- it is the largest end
slope that cannot add radius.

At the far end the part's own surface slope IS followed, because
following it there removes material rather than adding it, and because
the crease at the hand junction is the second half of what the render
shows.

NO OVERSHOOT, PROVABLY. Both end slopes then go through the
Fritsch-Carlson monotonicity limiter, so the interpolant is monotone on
[r0, r1] and therefore cannot leave the interval its own endpoints
define. A monotone curve between two fixed radii has no ridge in it.
That is a guarantee from the arithmetic, not a hope about the geometry,
and it is the one property a reviewer should not have to take on
trust.

WHAT THIS DELIBERATELY DOES NOT TOUCH. Not the station distribution --
ring k stays at `smoothstep(k/rings) * span`, where it already is. Not
the angular path -- each ring vertex keeps the direction the straight
loft gave it, so seam correspondence is arithmetically unchanged. Not
the endpoints: at t=0 and t=1 the interpolant returns r0 and r1
exactly, because the assembler welds those two rows by exact
coordinate lookup and a rounding error there is a raise, not a seam.

Only |r| between them moves.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "limb_surface_slope",
    "surface_slope_from_cloud",
    "fritsch_carlson",
    "hermite",
    "collar_radii",
]


def limb_surface_slope(tangents, normals, axis, radial_units):
    """d(radius)/d(station) of a ring's own surface, per vertex.

    The surface direction along the limb at a ring vertex is
    `cross(loop_tangent, surface_normal)`, oriented distally. Its
    radial component divided by its axial component is the slope the
    surface is travelling at as it reaches the ring.

    Taken from the connector's OWN stored per-vertex tangents and
    normals, so the body's slope is read from the body-owned artifact
    rather than re-sampled from a mesh that might have moved.

    Returns `(slope, axial)`. Where `axial` is near zero the surface is
    running perpendicular to the limb -- a lip, not a wall -- and the
    slope is meaningless; the caller is given the axial component so it
    can refuse to use those rather than being handed a large number
    with no warning attached.
    """
    tangents = np.asarray(tangents, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    radial_units = np.asarray(radial_units, dtype=np.float64)

    m = np.cross(tangents, normals)
    norm = np.linalg.norm(m, axis=1)
    norm[norm == 0.0] = 1.0
    m = m / norm[:, None]
    # Orient distally. A tangent stored the other way round the loop
    # flips the cross product, and the loop's own winding is not a
    # statement about which way is toward the hand.
    m = m * np.sign(m @ axis)[:, None]

    axial = m @ axis
    radial = m - np.outer(axial, axis)
    radial_component = np.einsum("ij,ij->i", radial, radial_units)
    safe = np.where(np.abs(axial) < 1e-9, np.nan, axial)
    return radial_component / safe, axial


def surface_slope_from_cloud(points, origin, axis, u_axis, v_axis,
                             ring_angles, station_lo, station_hi):
    """d(radius)/d(station) at a ring, fitted from the surface beyond it.

    For the PART side there is no stored per-vertex tangent to read:
    the contour was retopologised, and its neighbours are whatever the
    generated mesh happens to carry. So the slope is fitted from the
    frozen surface itself -- every vertex in a station window just past
    the ring, binned to the nearest ring angle, least-squares fitted as
    radius against station.

    A fit, not a difference of two rings, because this hand is dense
    and irregular: two nearby vertices can disagree by more than the
    slope being measured, and a difference would report that noise as
    shape. Bins with fewer than `MIN_SAMPLES` points return NaN rather
    than a number the caller cannot distinguish from a measurement.
    """
    MIN_SAMPLES = 8
    points = np.asarray(points, dtype=np.float64)
    origin = np.asarray(origin, dtype=np.float64)
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    u_axis = np.asarray(u_axis, dtype=np.float64)
    v_axis = np.asarray(v_axis, dtype=np.float64)
    ring_angles = np.asarray(ring_angles, dtype=np.float64)

    d = points - origin
    s = d @ axis
    window = (s > station_lo) & (s <= station_hi)
    if not window.any():
        return np.full(len(ring_angles), np.nan), np.zeros(len(ring_angles), int)
    d, s = d[window], s[window]
    perp = d - np.outer(s, axis)
    r = np.linalg.norm(perp, axis=1)
    theta = np.arctan2(perp @ v_axis, perp @ u_axis)

    # Nearest ring angle, on the circle.
    delta = np.abs(theta[:, None] - ring_angles[None, :])
    delta = np.minimum(delta, 2.0 * np.pi - delta)
    owner = np.argmin(delta, axis=1)

    slopes = np.full(len(ring_angles), np.nan)
    counts = np.zeros(len(ring_angles), dtype=int)
    for k in range(len(ring_angles)):
        sel = owner == k
        n = int(sel.sum())
        counts[k] = n
        if n < MIN_SAMPLES:
            continue
        ss, rr = s[sel], r[sel]
        if float(ss.max() - ss.min()) < 1e-9:
            continue
        slopes[k] = float(np.polyfit(ss, rr, 1)[0])
    return slopes, counts


def fritsch_carlson(r0, r1, d0, d1, span):
    """Limit two end slopes so the cubic between them is MONOTONE.

    Fritsch & Carlson (1980). The consequence this is used for is the
    one that matters here: a monotone interpolant stays inside
    `[min(r0, r1), max(r0, r1)]`, so no ring can be wider than both of
    the rings it sits between. That is the ballooned ridge, ruled out
    arithmetically rather than inspected for.

    Returns `(d0, d1, clamped)` where `clamped` says what happened:
    "" if the slopes were already admissible, "sign" if one pointed
    against the overall change, "magnitude" if the pair was scaled
    down, "flat" if the two radii are equal and any slope at all would
    make a bump.
    """
    secant = (r1 - r0) / span
    if secant == 0.0:
        return 0.0, 0.0, "flat" if (d0 or d1) else ""

    note = ""
    alpha, beta = d0 / secant, d1 / secant
    if alpha < 0.0:
        alpha, note = 0.0, "sign"
    if beta < 0.0:
        beta, note = 0.0, "sign"
    magnitude = alpha * alpha + beta * beta
    if magnitude > 9.0:
        scale = 3.0 / np.sqrt(magnitude)
        alpha, beta = alpha * scale, beta * scale
        note = "magnitude" if not note else note + "+magnitude"
    return alpha * secant, beta * secant, note


def hermite(r0, r1, d0, d1, span, t):
    """Cubic Hermite on a normalised parameter, slopes in units per span."""
    t2, t3 = t * t, t * t * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return h00 * r0 + h10 * span * d0 + h01 * r1 + h11 * span * d1


def collar_radii(r0, r1, body_slope, part_slope, span, ts):
    """The radius of every collar ring, for one vertex column.

    `body_slope` is used only where it does not widen the silhouette --
    `min(body_slope, 0)` -- because continuing an outward flare into
    the adapter is how the rejected ridge gets built. `part_slope` is
    used as measured. Both are then limited for monotonicity.

    A NaN slope means "not measured" and becomes 0.0, never a guess:
    the flat end is the one that adds nothing.

    Returns `(radii, detail)`; `radii[k]` corresponds to `ts[k]`, and
    `ts` must start at 0.0 and end at 1.0 so the welded end rows come
    back exactly `r0` and `r1`.
    """
    d0 = 0.0 if not np.isfinite(body_slope) else min(float(body_slope), 0.0)
    d1 = 0.0 if not np.isfinite(part_slope) else float(part_slope)
    used0, used1, note = fritsch_carlson(float(r0), float(r1), d0, d1, float(span))
    radii = np.array([hermite(float(r0), float(r1), used0, used1,
                              float(span), float(t)) for t in ts])
    detail = {
        "body_slope": None if not np.isfinite(body_slope) else round(float(body_slope), 6),
        "part_slope": None if not np.isfinite(part_slope) else round(float(part_slope), 6),
        "d0_used": round(used0, 6),
        "d1_used": round(used1, 6),
        "limiter": note,
        "body_slope_suppressed": bool(np.isfinite(body_slope) and body_slope > 0.0),
    }
    return radii, detail
