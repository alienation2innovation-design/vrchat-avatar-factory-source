"""Deterministic assembly by ordered-loop correspondence.

Vertex i connects to vertex i. That is the whole algorithm, and it is
short precisely because the hard part was moved earlier: the part's
seam is a COPY of the body's, so there is nothing to search for, nothing
to pair by proximity, and no mismatch to fan across.

Compare what this replaces. Cutting both sides independently gave a
61-vertex ring and a 1,533-vertex ring, and `bridge_edge_loops` --
which pairs by walking two loops at whatever rate keeps them in step --
answered with 1,081 true non-manifold edges. No parameter of that
operator fixes it, because the inputs did not correspond.

It also carries the MANDATORY POSITIVE CONTROL: a synthetic socket and
a synthetic part built from one connector, assembled by this exact
function and measured by `factory.connector.mesh`. If the control ever
stops producing one manifold shell, the fault is in the assembler and
not in whatever candidate happened to be running.
"""
from __future__ import annotations

import math

from factory.connector.mesh import Mesh


def assemble(body, body_ring, part, part_ring):
    """Weld the part's seam onto the body's, vertex i to vertex i.

    Returns (mesh, report). The report is the measured proof, shaped for
    `canonical.assembly_refusals`.
    """
    body_ring = [int(i) for i in body_ring]
    part_ring = [int(i) for i in part_ring]
    if len(body_ring) != len(part_ring):
        raise ValueError(
            "seam rings of %d and %d vertices cannot correspond: vertex i "
            "connects to vertex i, and there is no pairing to make when "
            "the counts differ" % (len(body_ring), len(part_ring)))

    merged, offset = body.merged_with(part)
    pairs = [(b, p + offset) for b, p in zip(body_ring, part_ring)]
    welded = merged.welded(pairs)

    # WHERE THE SEAM WENT. `welded` renumbers, so the seam has to be
    # located again by the same correspondence rather than assumed to
    # have kept its indices -- an assumed index set is how a cap check
    # ends up examining the wrong faces and reporting a confident zero.
    seam = _relocate(merged, welded, [b for b, _ in pairs])
    report = welded.measure(seam=seam)
    report["boundary_edges_at_attachment"] = _boundary_on_seam(welded, seam)
    # MEASURED, NOT ASSERTED. What stood here was the literal `0`,
    # beside seven counts the mesh actually takes, in a report whose own
    # contract says every REQUIRED_PROOF key is measured and none may be
    # asserted. The control that certifies the gate was itself asserting
    # the one field the gate could not check.
    probe = welded.self_intersections()
    report["self_intersections"] = probe["count"]
    report["self_intersection_probe"] = probe
    report["correspondence_exact"] = True
    report["seam_welded"] = True
    report["seam_vertices"] = len(seam)
    return welded, report


def _relocate(before, after, indices):
    """Find the seam in the welded mesh by position, not by index."""
    lookup = {}
    for i, v in enumerate(after.verts):
        lookup.setdefault(tuple(round(c, 9) for c in v), i)
    out = []
    for i in indices:
        key = tuple(round(c, 9) for c in before.verts[i])
        if key in lookup:
            out.append(lookup[key])
    return out


def _boundary_on_seam(mesh, seam):
    ring = set(seam)
    counts = mesh.edge_multiplicity()
    return sum(1 for (a, b), n in counts.items()
               if n == 1 and a in ring and b in ring)


# --------------------------------------------------------------------
# the mandatory positive control
# --------------------------------------------------------------------

def ring(count, radius, station, wobble=0.0):
    """A closed loop of `count` vertices at height `station`.

    `wobble` breaks the circular symmetry on purpose. A perfect circle
    would let a rotated correspondence -- vertex i paired with vertex
    i+k -- assemble just as cleanly and prove nothing about the anchor.
    """
    out = []
    for i in range(count):
        angle = 2.0 * math.pi * i / count
        r = radius * (1.0 + wobble * math.cos(3.0 * angle))
        out.append((r * math.cos(angle), r * math.sin(angle), station))
    return out


def tube(rings):
    """Quad-strip a stack of equal-length rings into an open tube."""
    count = len(rings[0])
    verts, faces = [], []
    for row in rings:
        verts.extend(row)
    for level in range(len(rings) - 1):
        base, nxt = level * count, (level + 1) * count
        for i in range(count):
            j = (i + 1) % count
            faces.append((base + i, base + j, nxt + j, nxt + i))
    return Mesh(verts, faces), list(range(count)), \
        list(range((len(rings) - 1) * count, len(rings) * count))


def synthetic_pair(count=24, radius=0.035, collar_mm=46.0, rings_each=6,
                   wobble=0.08, frozen_rings=3):
    """A body socket and a replacement part sharing one connector seam.

    The body runs PROXIMAL to the seam; the part runs DISTAL from it.
    Their seam rings are the same coordinates in the same order, which
    is the property the whole system exists to guarantee.

    `frozen_rings` EXTENDS THE PART PAST THE MASK, and it is not
    decoration. Without it the part stopped exactly at the collar's
    distal end, so the synthetic pair had NO geometry in the region the
    preservation measurement is about -- and the control asserted
    0.0 mm of drift out there rather than measuring it, because there
    was nothing to measure. A control that cannot exercise a check
    cannot demonstrate it. These rings are the stand-in for the
    approved hand: the part owns them, the assembly must not move
    them, and `positive_control` compares them before and after.
    """
    step = (collar_mm / 1000.0) / rings_each

    body_rings = [ring(count, radius, -step * (rings_each - i), wobble)
                  for i in range(rings_each + 1)]
    body, _far, body_seam = tube(body_rings)

    part_rings = [ring(count, radius, step * i, wobble)
                  for i in range(rings_each + 1 + frozen_rings)]
    part, part_seam, _tip = tube(part_rings)

    return body, body_seam, part, part_seam


def positive_control(collar_mm=46.0):
    """Assemble the synthetic pair and return its measured proof.

    THE DRIFT IS MEASURED HERE, NOT ASSERTED. What stood here set
    `max_deviation_outside_mask_mm = 0.0` because nothing in the
    synthetic assembly moves the part -- true, and still the wrong
    thing to write down. A proof that states a number it did not take
    is indistinguishable from one whose measurement silently compared
    against nothing, which is exactly the failure `assembly_refusals`
    now refuses on the real writer. The control has to be held to the
    rule it exists to demonstrate.
    """
    from factory.connector.nearest import NearestPoints

    body, body_seam, part, part_seam = synthetic_pair(collar_mm=collar_mm)
    mesh, report = assemble(body, body_seam, part, part_seam)

    # The part's frozen surface is everything distal of the mask; the
    # synthetic tubes run along +z from the seam at z = 0.
    edge = collar_mm / 1000.0 + 1e-9
    distal = [v for v in mesh.verts if v[2] > edge]
    source = [v for v in part.verts if v[2] > edge]
    if not distal or not source:
        raise ValueError(
            "the control has %d distal and %d source vertices: with "
            "either empty there is nothing to compare and the drift it "
            "would report is an initialiser"
            % (len(distal), len(source)))
    worst, _where = NearestPoints(source).max_distance(distal)
    report["max_deviation_outside_mask_mm"] = round(worst * 1000.0, 9)
    report["preservation_probe"] = {"distal_vertices": len(distal),
                                    "source_vertices": len(source),
                                    "sampled": False}
    return mesh, report


# --------------------------------------------------------------------
# deformation
# --------------------------------------------------------------------

def skin(mesh, weights, transforms):
    """Linear blend skinning. `weights` is per-vertex {bone: weight}."""
    out = []
    for vert, row in zip(mesh.verts, weights):
        x = y = z = 0.0
        for bone, w in row.items():
            m = transforms[bone]
            px = m[0][0] * vert[0] + m[0][1] * vert[1] + m[0][2] * vert[2] + m[0][3]
            py = m[1][0] * vert[0] + m[1][1] * vert[1] + m[1][2] * vert[2] + m[1][3]
            pz = m[2][0] * vert[0] + m[2][1] * vert[1] + m[2][2] * vert[2] + m[2][3]
            x += w * px
            y += w * py
            z += w * pz
        out.append((x, y, z))
    return Mesh(out, mesh.faces)


def _rot(axis, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    if axis == "x":
        r = [[1, 0, 0], [0, c, -s], [0, s, c]]
    elif axis == "y":
        r = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    else:
        r = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    return [row + [0.0] for row in r]


def _area(mesh, face):
    a, b, c = (mesh.verts[i] for i in face[:3])
    u = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    v = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
    n = (u[1] * v[2] - u[2] * v[1],
         u[2] * v[0] - u[0] * v[2],
         u[0] * v[1] - u[1] * v[0])
    return 0.5 * math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2)


def deformation_report(mesh, weights, bend_deg=45.0, twist_deg=60.0,
                       parent="parent", child="child"):
    """Bend and twist the seam and report what the surface did.

    A WELDED seam cannot tear -- there is one vertex where there were
    two -- so "did it tear" is not the interesting question and
    reporting it as a pass would be circular. What can still go wrong is
    the surface COLLAPSING or INVERTING as the blend carries neighbours
    past each other, so that is what this measures.
    """
    rest_areas = [_area(mesh, f) for f in mesh.faces]
    rest_min = min(rest_areas) if rest_areas else 0.0
    out = {"rest_min_face_area": rest_min, "poses": {}}

    for name, (axis, deg) in (("bend", ("x", bend_deg)),
                              ("twist", ("z", twist_deg))):
        posed = skin(mesh, weights,
                     {parent: _rot("x", 0.0), child: _rot(axis, deg)})
        areas = [_area(posed, f) for f in posed.faces]
        worst = min(areas) if areas else 0.0
        out["poses"][name] = {
            "axis": axis,
            "degrees": deg,
            "min_face_area": worst,
            "min_area_ratio": (worst / rest_min) if rest_min else 0.0,
            "collapsed_faces": sum(1 for a in areas if a <= 1e-12),
            "topology": posed.measure(),
        }
    return out
