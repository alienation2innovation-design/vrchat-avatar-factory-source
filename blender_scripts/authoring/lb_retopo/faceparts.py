"""Building the parts of a face the approved master does not have.

The Meshy master has NO eyeballs, NO mouth opening, NO cavity, NO teeth
and NO tongue. Its eyes are painted almonds on a closed skull and its
mouth is a painted line. Everything in this module therefore ADDS
geometry -- but it adds it where the paint says, so the approved look is
the authority for placement even though the geometry is new.

The two apertures are cut out of the retopology shell rather than
modelled and stitched in. Stitching an authored patch into arbitrary
QuadriFlow topology headless is fragile; deleting the faces inside a
measured outline and extruding the resulting rim is not, and it leaves
the surrounding loops exactly where the remesher put them.
"""
from __future__ import annotations

import math

import bmesh
import numpy as np
from mathutils import Matrix, Vector


# =====================================================================
# frames
# =====================================================================


def tangent_frame(normal):
    """A right-handed basis with ``normal`` as its third axis."""
    n = Vector(normal).normalized()
    up = Vector((0.0, 0.0, 1.0))
    if abs(n.dot(up)) > 0.95:
        up = Vector((0.0, 1.0, 0.0))
    u = up.cross(n).normalized()
    v = n.cross(u).normalized()
    return u, v, n


def eye_frame(iris_points, iris_normals, *, aperture_scale=0.85,
              extent_percentile=98.0):
    """Centre, outward normal, tilted axes and semi-axes of one eye.

    The long axis is not assumed horizontal: it is the principal
    direction of the painted iris itself, measured in the tangent plane,
    which on this character comes out tilted like a cat's eye because
    the character's eye IS tilted.
    """
    centre = Vector(iris_points.mean(axis=0))
    normal = Vector(iris_normals.mean(axis=0)).normalized()
    u0, v0, n = tangent_frame(normal)

    rel = iris_points - np.array(centre)
    local = np.stack([rel @ np.array(u0), rel @ np.array(v0)], axis=1)
    cov = np.cov(local.T)
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values)[::-1]
    vectors = vectors[:, order]

    major = vectors[:, 0]
    minor = vectors[:, 1]
    proj_major = local @ major
    proj_minor = local @ minor
    a = float(np.percentile(np.abs(proj_major), extent_percentile))
    b = float(np.percentile(np.abs(proj_minor), extent_percentile))

    axis_u = (u0 * float(major[0]) + v0 * float(major[1])).normalized()
    axis_v = (u0 * float(minor[0]) + v0 * float(minor[1])).normalized()
    if axis_u.cross(axis_v).dot(n) < 0:
        axis_v = -axis_v

    return {
        "centre": centre,
        "normal": n,
        "axis_u": axis_u,
        "axis_v": axis_v,
        "iris_semi_major_m": round(a, 5),
        "iris_semi_minor_m": round(b, 5),
        "aperture_a_m": round(a * aperture_scale, 5),
        "aperture_b_m": round(b * aperture_scale, 5),
        # A principal axis has no sign, so the raw angle is only defined
        # modulo 180 degrees; folding it keeps a 16-degree cat-eye tilt
        # from being reported as -164.
        "tilt_deg": round((math.degrees(math.atan2(float(major[1]),
                                                   float(major[0])))
                           + 90.0) % 180.0 - 90.0, 3),
    }


# =====================================================================
# local densification
# =====================================================================


def densify(bm, predicate, cuts=1):
    """Subdivide the faces a predicate selects, and report how many.

    ``use_grid_fill`` keeps the interior all-quads; the ring of faces
    that straddles the selection boundary becomes n-gons, so the caller
    picks a boundary far enough from the feature that the n-gons never
    reach it.
    """
    faces = [f for f in bm.faces if predicate(f)]
    if not faces:
        return {"faces_selected": 0}
    edges = {e for f in faces for e in f.edges}
    bmesh.ops.subdivide_edges(bm, edges=list(edges), cuts=cuts,
                              use_grid_fill=True)
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    return {"faces_selected": len(faces), "edges_subdivided": len(edges),
            "cuts": cuts}


# =====================================================================
# cutting an opening and walking its rim
# =====================================================================


def cut_faces(bm, predicate):
    doomed = [f for f in bm.faces if predicate(f)]
    if not doomed:
        return 0
    bmesh.ops.delete(bm, geom=doomed, context="FACES")
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    return len(doomed)


def boundary_loops(bm):
    """Every boundary edge loop, each as an ordered vertex list."""
    edges = [e for e in bm.edges if e.is_boundary]
    by_vert = {}
    for edge in edges:
        for vert in edge.verts:
            by_vert.setdefault(vert.index, []).append(edge)

    seen = set()
    loops = []
    for start in edges:
        if start.index in seen:
            continue
        chain = [start.verts[0], start.verts[1]]
        seen.add(start.index)
        while True:
            tail = chain[-1]
            following = [e for e in by_vert.get(tail.index, [])
                         if e.index not in seen]
            if not following:
                break
            edge = following[0]
            seen.add(edge.index)
            nxt = edge.other_vert(tail)
            if nxt is None or nxt is chain[0]:
                break
            chain.append(nxt)
        loops.append(chain)
    loops.sort(key=len, reverse=True)
    return loops


def snap_to_surface(bvh, position):
    location, _, _, _ = bvh.find_nearest(Vector(position))
    return Vector(location) if location is not None else Vector(position)


def snap_rim_to_ellipse(bvh, rim, centre, u, v, n, a, b):
    """Pull a cut rim onto a clean ellipse, then back onto the surface.

    A face-centre test cuts along quad boundaries, so the raw aperture
    comes out serrated: on the eyes the sawtooth was several millimetres
    deep on a 13 mm-tall opening, which is a lid margin nobody can
    animate. Each rim vertex keeps its angle around the opening and is
    moved radially onto the exact ellipse, then dropped back onto the
    approved surface so the outline stays on the head rather than on a
    flat plane through it.
    """
    moved = []
    for vert in rim:
        d = vert.co - Vector(centre)
        du, dv, dn = d.dot(u), d.dot(v), d.dot(n)
        radius = math.hypot(du / a, dv / b)
        if radius < 1e-9:
            continue
        du, dv = du / radius, dv / radius
        target = Vector(centre) + u * du + v * dv + n * dn
        vert.co = snap_to_surface(bvh, target)
        moved.append(float(radius))
    return {"rim_vertices": len(moved),
            "radial_correction_min": round(min(moved), 4) if moved else None,
            "radial_correction_max": round(max(moved), 4) if moved else None}


def snap_rim_to_lens(rim, polyline, z_of_x, half_width, half_height,
                     *, corner_floor=0.20):
    """Redistribute the mouth rim EVENLY along a lens outline.

    Keeping each rim vertex at its own x and only correcting its height
    leaves the spacing the face-centre cut happened to produce, and
    neighbouring vertices that land on the same stretch of the mouth
    line end up on top of each other -- which showed up as a row of thin
    spikes along the lip. The ordered rim splits into an upper and a
    lower arc at its two corners; each arc is then respaced evenly
    across the opening and placed on the measured 3-D mouth curve,
    offset by a lens profile.
    """
    ordered = list(rim)
    count = len(ordered)
    above = [(vert.co.z - float(z_of_x(vert.co.x))) >= 0 for vert in ordered]
    corners = [i for i in range(count) if above[i] != above[(i + 1) % count]]
    if len(corners) != 2:
        return {"respaced": False, "corner_transitions": len(corners),
                "why": "the rim does not split cleanly into two arcs"}

    first, second = corners
    arcs = [[ordered[(first + 1 + k) % count]
             for k in range((second - first) % count)],
            [ordered[(second + 1 + k) % count]
             for k in range((first - second) % count)]]

    # Each vertex KEEPS its own x. Respacing them evenly along the lip
    # was tried and is worse: sliding a rim vertex sideways shears the
    # quad that ties it to the stationary skin behind it, and the arcs
    # are not even the same length (47 against 39), so the quads across
    # the slit end up pairing mismatched vertices. Only the height is
    # corrected, and only the height is then smoothed along the arc.
    for arc in arcs:
        if len(arc) < 2:
            continue
        middle = arc[len(arc) // 2]
        side = 1.0 if (middle.co.z - float(z_of_x(middle.co.x))) >= 0 else -1.0
        for vert in arc:
            ratio = min(1.0, abs(vert.co.x) / max(half_width, 1e-9))
            profile = max(corner_floor,
                          math.sqrt(max(0.0, 1.0 - ratio * ratio)))
            vert.co.z = (float(z_of_x(vert.co.x))
                         + side * half_height * profile)
        for _ in range(3):
            heights = [v.co.z for v in arc]
            for index in range(1, len(arc) - 1):
                arc[index].co.z = (heights[index] * 0.5
                                   + (heights[index - 1]
                                      + heights[index + 1]) * 0.25)
    return {"respaced": False, "height_corrected": True,
            "arcs": [len(a) for a in arcs], "corner_floor": corner_floor,
            "z_smoothing_passes": 3}


def relax_around_rim(bvh, rim, rings=2, factor=0.5, iterations=2):
    """Smooth the faces next to a repaired rim, back onto the surface.

    Moving the rim leaves the ring of quads behind it stretched. This
    relaxes only that neighbourhood -- never the rim itself, which was
    just placed deliberately -- and re-snaps every moved vertex to the
    approved surface so relaxation cannot deflate the head.
    """
    frontier = set(rim)
    neighbourhood = set()
    for _ in range(rings):
        nxt = set()
        for vert in frontier:
            for edge in vert.link_edges:
                other = edge.other_vert(vert)
                if other is not None and other not in frontier:
                    nxt.add(other)
        neighbourhood |= nxt
        frontier = nxt
    neighbourhood -= set(rim)
    movable = [v for v in neighbourhood if len(v.link_faces) > 2]
    for _ in range(iterations):
        updates = {}
        for vert in movable:
            neighbours = [e.other_vert(vert) for e in vert.link_edges]
            neighbours = [n for n in neighbours if n is not None]
            if not neighbours:
                continue
            average = Vector((0.0, 0.0, 0.0))
            for other in neighbours:
                average += other.co
            average /= len(neighbours)
            updates[vert] = vert.co.lerp(average, factor)
        for vert, position in updates.items():
            vert.co = snap_to_surface(bvh, position)
    return {"relaxed_vertices": len(movable), "rings": rings,
            "iterations": iterations}


def ring_from(bm, previous, positions):
    """Extrude one ring of quads from ``previous`` to ``positions``."""
    made = [bm.verts.new(Vector(p)) for p in positions]
    bm.verts.ensure_lookup_table()
    faces = []
    count = len(previous)
    for i in range(count):
        j = (i + 1) % count
        try:
            faces.append(bm.faces.new(
                (previous[i], previous[j], made[j], made[i])))
        except ValueError:
            pass                       # a face that already exists
    bm.faces.ensure_lookup_table()
    return made, faces


def cap_ring(bm, ring, apex):
    apex_vert = bm.verts.new(Vector(apex))
    bm.verts.ensure_lookup_table()
    faces = []
    for i in range(len(ring)):
        j = (i + 1) % len(ring)
        try:
            faces.append(bm.faces.new((ring[i], ring[j], apex_vert)))
        except ValueError:
            pass
    bm.faces.ensure_lookup_table()
    return apex_vert, faces


# =====================================================================
# eye socket
# =====================================================================


def build_socket(bm, rim, eye_centre, radius, normal, *, gap=0.0009,
                 fractions=(0.10, 0.30, 0.60, 0.88)):
    """Wrap the aperture rim back around the eyeball and close it.

    Each rim vertex is carried around the eyeball along the great circle
    that runs from the forward pole through that vertex, so the rings
    stay parallel to the aperture's own shape instead of to a circle --
    an elliptical opening on a round eyeball has a different polar angle
    at its corners than at its middle, and rings built at fixed angles
    would twist.

    The socket is CLOSED at the back. An open funnel would leave the
    head with a boundary loop, and "no unintended holes" is an
    acceptance requirement; a capped socket is a pocket with the eyeball
    loose inside it, which is how the part gets rigged later anyway.
    """
    centre = Vector(eye_centre)
    n = Vector(normal).normalized()
    shell = radius + gap

    base = []
    for vert in rim:
        d = (vert.co - centre)
        if d.length < 1e-9:
            d = n.copy()
        base.append(d.normalized())

    previous = list(rim)
    made_faces = []
    for frac in fractions:
        positions = []
        for direction in base:
            theta0 = math.acos(max(-1.0, min(1.0, direction.dot(n))))
            theta = theta0 + (math.pi - theta0) * frac
            axis = n.cross(direction)
            if axis.length < 1e-9:
                axis = Vector((0.0, 0.0, 1.0))
            axis.normalize()
            rotated = Matrix.Rotation(theta, 3, axis) @ n
            positions.append(centre + rotated * shell)
        previous, faces = ring_from(bm, previous, positions)
        made_faces.extend(faces)
    _, faces = cap_ring(bm, previous, centre - n * shell)
    made_faces.extend(faces)
    return {"rings": len(fractions), "rim_vertices": len(rim),
            "_faces": made_faces, "faces_created": len(made_faces)}


def make_eyeball(name, centre, normal, radius, *, segments=24, rings=14,
                 flatten=1.0):
    """A UV sphere with its pole on the iris, as its own object."""
    import bpy

    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=rings,
                              radius=radius)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    # The sphere is born with its pole on +Z; aim that pole down the eye
    # normal so the UV pole lands on the iris and the texture bake has
    # its least-distorted region exactly where the iris is.
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = Vector(normal).to_track_quat("Z", "Y")
    obj.location = Vector(centre)
    if flatten != 1.0:
        obj.scale = (1.0, 1.0, flatten)
    return obj


# =====================================================================
# mouth
# =====================================================================


def curve_on_surface(bvh, xs, z_of_x, *, from_y=-0.6, to_y=0.4):
    """Ray-cast the mouth line onto the shell to get it in 3-D."""
    points = []
    for x in xs:
        z = float(z_of_x(x))
        origin = Vector((float(x), from_y, z))
        hit, _, _, _ = bvh.ray_cast(origin, Vector((0.0, 1.0, 0.0)),
                                    to_y - from_y)
        if hit is not None:
            points.append(np.array(hit))
    return np.array(points) if points else None


def distance_to_polyline(points, polyline):
    """Per-point distance to a polyline, and the nearest segment index."""
    a = polyline[:-1]
    b = polyline[1:]
    ab = b - a
    denom = np.maximum((ab * ab).sum(axis=1), 1e-18)
    ap = points[:, None, :] - a[None, :, :]
    t = np.clip((ap * ab[None, :, :]).sum(axis=2) / denom[None, :], 0.0, 1.0)
    closest = a[None, :, :] + ab[None, :, :] * t[..., None]
    delta = points[:, None, :] - closest
    dist = np.linalg.norm(delta, axis=2)
    which = dist.argmin(axis=1)
    return dist.min(axis=1), which


def build_cavity(bm, rim, axis, *, shrinks=(0.98, 0.80, 0.46),
                 depths=(0.008, 0.020, 0.030), apex_depth=0.037):
    """Extrude the lip rim back into a closed mouth bag."""
    centre = Vector((0.0, 0.0, 0.0))
    for vert in rim:
        centre += vert.co
    centre /= len(rim)
    direction = Vector(axis).normalized()

    previous = list(rim)
    made = []
    made_faces = []
    for shrink, depth in zip(shrinks, depths):
        positions = []
        for vert in rim:
            offset = (vert.co - centre) * shrink
            positions.append(centre + offset + direction * depth)
        made.extend(positions)
        previous, faces = ring_from(bm, previous, positions)
        made_faces.extend(faces)
    apex = centre + direction * apex_depth
    made.append(apex)
    _, faces = cap_ring(bm, previous, apex)
    made_faces.extend(faces)
    return {"rings": len(shrinks), "rim_vertices": len(rim),
            "_positions": made, "_faces": made_faces,
            "faces_created": len(made_faces),
            "centre": [round(float(v), 5) for v in centre],
            "axis": [round(float(v), 5) for v in direction],
            "apex_depth_m": apex_depth}


INTERIOR_LAYER = "lb_interior"


def mark_interior(bm, faces):
    """Flag faces that are deliberately INSIDE the head.

    The eye sockets and the mouth bag are new surface with no
    counterpart on the approved master, so a retopo->source deviation
    that samples them measures the depth of a pocket, not a retopology
    error: unflagged, the mouth bag alone pushed the head region's
    reverse deviation to a 44.7 mm maximum. Flagging them lets QA report
    the exterior surface match and the whole delivered mesh separately,
    instead of choosing one and hiding the other.
    """
    layer = bm.faces.layers.int.get(INTERIOR_LAYER)
    if layer is None:
        layer = bm.faces.layers.int.new(INTERIOR_LAYER)
    for face in faces:
        if face.is_valid:
            face[layer] = 1
    return sum(1 for f in bm.faces if f[layer])


def containment(bvh, positions):
    """How far outside a closed surface a set of points strays.

    Anything built INSIDE the head -- the mouth bag, the teeth, the
    tongue -- has to stay there, and the cheapest way to be sure is to
    ask rather than to reason. The nearest point on the surface and its
    normal give a sign; positive means the point has broken out.
    """
    worst = -1e9
    outside = 0
    for position in positions:
        location, normal, _, _ = bvh.find_nearest(Vector(position))
        if location is None:
            continue
        signed = (Vector(position) - Vector(location)).dot(Vector(normal))
        if signed > 0:
            outside += 1
        worst = max(worst, signed)
    return {"points": len(positions), "outside": outside,
            "max_protrusion_mm": round(worst * 1000, 3),
            "contained": outside == 0}


def make_box(bm, centre, half, frame):
    u, v, n = frame
    corners = []
    for su in (-1, 1):
        for sv in (-1, 1):
            for sn in (-1, 1):
                corners.append(Vector(centre) + u * (su * half[0])
                               + v * (sv * half[1]) + n * (sn * half[2]))
    verts = [bm.verts.new(c) for c in corners]
    bm.verts.ensure_lookup_table()
    # indices: (su, sv, sn) -> 4*i + 2*j + k
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
             (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    for quad in quads:
        try:
            bm.faces.new([verts[i] for i in quad])
        except ValueError:
            pass
    bm.faces.ensure_lookup_table()


def make_teeth(name, arc_points, frame, *, height, half_width, thickness,
               canine_at=(), canine_height=None):
    """A row of blocky teeth along a measured arc, as its own object."""
    import bpy

    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    for index, point in enumerate(arc_points):
        tall = (canine_height if (canine_height and index in canine_at)
                else height)
        make_box(bm, point, (half_width, tall / 2.0, thickness / 2.0), frame)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def make_tongue(name, centre, frame, *, length, width, thickness,
                segments=16, rings=10):
    import bpy

    u, v, n = frame
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=rings,
                              radius=1.0)
    for vert in bm.verts:
        vert.co = Vector((vert.co.x * width / 2.0,
                          vert.co.y * length / 2.0,
                          vert.co.z * thickness / 2.0))
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.matrix_world = Matrix((
        (u.x, v.x, n.x, centre[0]),
        (u.y, v.y, n.y, centre[1]),
        (u.z, v.z, n.z, centre[2]),
        (0.0, 0.0, 0.0, 1.0),
    ))
    return obj
