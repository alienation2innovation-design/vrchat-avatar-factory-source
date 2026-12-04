"""Facial deformation operators, and the landmarks they run on.

Two decisions shape everything here.

FALLOFF IS GEODESIC, NOT EUCLIDEAN. The upper and lower lips are 3 mm
apart in space and a long way apart across the surface; a Euclidean
falloff around the mouth drags the lower lip whenever the upper one
moves, which is exactly the "lip inversion / corner tearing" the brief
forbids. Distance is measured along mesh edges from a seed set, so a
control can move one lip and leave the other alone.

RIMS COME FROM THE MESH, NOT FROM A GUESS. The retopology flagged every
face it built inside the head with ``lb_interior`` -- two eye sockets
and one mouth bag. The boundary between flagged and unflagged faces IS
the eyelid margin and the lip line, exactly, so no landmark search is
needed for them.
"""
from __future__ import annotations

import heapq
import math

import numpy as np


# =====================================================================
# mesh helpers
# =====================================================================


def neighbour_table(mesh):
    edges = np.empty(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    table = {}
    for a, b in edges:
        table.setdefault(int(a), []).append(int(b))
        table.setdefault(int(b), []).append(int(a))
    return table


def geodesic(points, table, seeds, limit):
    """Distance along the surface from a seed set, capped at ``limit``."""
    distance = np.full(len(points), np.inf)
    heap = []
    for seed in seeds:
        distance[seed] = 0.0
        heapq.heappush(heap, (0.0, int(seed)))
    while heap:
        current, index = heapq.heappop(heap)
        if current > distance[index] or current > limit:
            continue
        for other in table.get(index, ()):
            step = current + float(np.linalg.norm(points[other]
                                                  - points[index]))
            if step < distance[other] and step <= limit:
                distance[other] = step
                heapq.heappush(heap, (step, other))
    return distance


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def falloff_from(points, table, seeds, radius, plateau=0.0):
    """1 at the seeds, smoothly 0 at ``radius`` measured along the mesh."""
    distance = geodesic(points, table, seeds, radius)
    weight = np.zeros(len(points))
    reached = np.isfinite(distance)
    span = max(radius - plateau, 1e-6)
    weight[reached] = smoothstep(
        1.0 - np.clip((distance[reached] - plateau) / span, 0.0, 1.0))
    return weight, distance


def smooth_weight(table, weight, passes=3):
    """Laplacian-relax a weight field along the mesh.

    A weight built as the PRODUCT of two falloffs has a ridge wherever
    one is still rising while the other is already falling. The
    displacement gradient across that ridge is what reverses a face
    normal -- the MouthClosed counter-rotation creased 123 faces on a
    band 16 mm out from the lip line, nowhere near the lip itself.
    Relaxing the field removes the ridge without changing where the
    shape acts or how far it travels at its centre.
    """
    current = np.asarray(weight, dtype=np.float64).copy()
    for _ in range(passes):
        nxt = current.copy()
        for index, neighbours in table.items():
            if not neighbours:
                continue
            nxt[index] = 0.5 * current[index] + 0.5 * float(
                np.mean(current[neighbours]))
        current = nxt
    return current


# =====================================================================
# landmarks
# =====================================================================


def interior_rims(obj, points):
    """The lip line and both eyelid margins, from ``lb_interior``.

    A rim vertex is one shared by a flagged interior face and an
    unflagged exterior one. The three resulting rings are separated by
    position: two eye sockets high and lateral, one mouth bag low and
    central.
    """
    mesh = obj.data
    attribute = mesh.attributes.get("lb_interior")
    if attribute is None:
        raise SystemExit("the shell carries no lb_interior attribute")
    flags = np.empty(len(mesh.polygons), dtype=np.int32)
    attribute.data.foreach_get("value", flags)

    interior_verts, exterior_verts = set(), set()
    for index, poly in enumerate(mesh.polygons):
        target = interior_verts if flags[index] else exterior_verts
        target.update(int(v) for v in poly.vertices)
    rim = sorted(interior_verts & exterior_verts)
    if not rim:
        raise SystemExit("no interior/exterior boundary found")

    # Separate the three rings by MESH CONNECTIVITY, not by height. The
    # rings are three disjoint loops -- no edge joins the lip line to an
    # eyelid margin -- so a component walk splits them exactly. Splitting
    # by a median height instead put eight low eyelid vertices into the
    # mouth group, which reported the lip line as 81 mm tall and its
    # corners up at eye level.
    rim_set = set(rim)
    edges = np.empty(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", edges)
    adjacency = {}
    for a, b in edges.reshape(-1, 2):
        a, b = int(a), int(b)
        if a in rim_set and b in rim_set:
            adjacency.setdefault(a, []).append(b)
            adjacency.setdefault(b, []).append(a)

    seen, components = set(), []
    for start in rim:
        if start in seen:
            continue
        stack, group = [start], []
        seen.add(start)
        while stack:
            current = stack.pop()
            group.append(current)
            for other in adjacency.get(current, ()):
                if other not in seen:
                    seen.add(other)
                    stack.append(other)
        components.append(sorted(group))

    components.sort(key=lambda g: float(points[g][:, 2].mean()))
    groups = {"mouth": [], "eye_left": [], "eye_right": []}
    if len(components) < 3:
        raise SystemExit(
            f"expected three interior rims, found {len(components)}")
    groups["mouth"] = components[0]
    for group in components[1:]:
        side = "eye_left" if float(points[group][:, 0].mean()) >= 0 \
            else "eye_right"
        groups[side].extend(group)
    return groups, flags


def split_rim(points, indices, reference_z):
    upper = [i for i in indices if points[i][2] >= reference_z]
    lower = [i for i in indices if points[i][2] < reference_z]
    return upper, lower


def rim_frame(points, indices):
    subset = points[indices]
    centre = subset.mean(axis=0)
    extent = subset.max(axis=0) - subset.min(axis=0)
    return centre, extent


def corners(points, indices, count=6):
    """The two most lateral vertices of a rim, as index lists."""
    subset = points[indices]
    order = np.argsort(subset[:, 0])
    left = [indices[i] for i in order[-count:]]
    right = [indices[i] for i in order[:count]]
    return left, right


# =====================================================================
# operators -- each returns a (V,3) delta
# =====================================================================


def rotate_about(points, indices, weight, origin, axis, angle):
    axis = np.array(axis, dtype=np.float64)
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    delta = np.zeros_like(points)
    selected = np.nonzero(weight > 1e-6)[0]
    if not len(selected):
        return delta
    offset = points[selected] - np.array(origin)
    theta = angle * weight[selected]
    cos = np.cos(theta)[:, None]
    sin = np.sin(theta)[:, None]
    dot = (offset @ axis)[:, None]
    rotated = (offset * cos + np.cross(axis, offset) * sin
               + axis[None, :] * dot * (1.0 - cos))
    delta[selected] = rotated - offset
    del indices
    return delta


def translate(points, weight, direction, amount):
    direction = np.array(direction, dtype=np.float64)
    norm = np.linalg.norm(direction)
    if norm > 1e-12:
        direction = direction / norm
    delta = np.zeros_like(points)
    delta += weight[:, None] * direction[None, :] * amount
    return delta


def toward_axis(points, weight, origin, axis, amount):
    """Pull weighted vertices toward (positive) or away from a line."""
    axis = np.array(axis, dtype=np.float64)
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    offset = points - np.array(origin)
    along = offset @ axis
    radial = offset - np.outer(along, axis)
    length = np.linalg.norm(radial, axis=1)
    unit = np.zeros_like(radial)
    good = length > 1e-9
    unit[good] = radial[good] / length[good][:, None]
    return -unit * (weight * amount)[:, None]


def lid_close(points, upper, lower, weight, eye_centre, side_axis,
              forward, gap=0.0009, overshoot=1.0):
    """Swing the upper lid down the eyeball until it meets the lower one.

    The lid is rotated about the eye's own horizontal axis THROUGH the
    eyeball centre, so every vertex stays on a sphere concentric with
    the eye. That is what keeps a closed eyelid seated instead of
    sinking into the eyeball or floating off it.
    """
    centre = np.array(eye_centre, dtype=np.float64)
    side = np.array(side_axis, dtype=np.float64)
    side = side / max(np.linalg.norm(side), 1e-12)
    ahead = np.array(forward, dtype=np.float64)
    ahead = ahead / max(np.linalg.norm(ahead), 1e-12)
    up = np.cross(side, ahead)
    up = up / max(np.linalg.norm(up), 1e-12)

    def polar(indices):
        offset = points[indices] - centre
        return np.arctan2(offset @ up, offset @ ahead)

    upper_angle = float(np.mean(polar(upper)))
    lower_angle = float(np.mean(polar(lower)))
    travel = (lower_angle - upper_angle) * overshoot

    delta = rotate_about(points, upper, weight, centre, side, travel)
    # Lift the moved lid just clear of the eyeball so it cannot pass
    # through it once it is bunched against the lower lid.
    moved = np.nonzero(weight > 1e-6)[0]
    if len(moved):
        after = points[moved] + delta[moved]
        radius = np.linalg.norm(after - centre, axis=1)
        target = np.maximum(radius, np.linalg.norm(
            points[upper] - centre, axis=1).mean() + gap)
        scale = (target / np.maximum(radius, 1e-9))[:, None]
        delta[moved] = centre + (after - centre) * scale - points[moved]
    return delta, math.degrees(travel)
