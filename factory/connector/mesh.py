"""A minimal indexed mesh, and the topology proof taken on it.

WHY THIS IS NOT IN THE BLENDER SCRIPT. The proof that an assembled part
is one continuous solid is the whole point of the connector system, and
a proof that only exists inside a Blender process cannot be exercised
by the unit suite, cannot be run against a synthetic positive control,
and cannot be compared against the number a previous run reported.

So the measurement lives here, in a bare interpreter, and the Blender
writer hands its geometry to the SAME function. One implementation, one
number. Two implementations of a topology count is how a candidate
reports zero non-manifold edges to one instrument and 1,081 to another.

TRUE NON-MANIFOLD MEANS FACE MULTIPLICITY >= 3. It does not mean
bmesh's `is_manifold`, which is False for an ordinary boundary edge and
which once turned 59,722 boundaries into 59,722 reported defects in
this campaign's own records.
"""
from __future__ import annotations

from collections import defaultdict


def _edge(a, b):
    return (a, b) if a < b else (b, a)


def _sub3(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross3(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _segment_hits_triangle(p, q, tri, eps=1e-12):
    """Does the open segment p->q pass through the triangle's interior?

    Moller-Trumbore, with the endpoints and the triangle's own boundary
    treated as NOT a crossing: two surfaces that merely touch along an
    edge or at a corner are not intersecting, and counting them would
    make the measurement useless on any welded seam.
    """
    a, b, c = tri
    e1, e2 = _sub3(b, a), _sub3(c, a)
    direction = _sub3(q, p)
    h = _cross3(direction, e2)
    det = _dot3(e1, h)
    if abs(det) < eps:
        return False                      # parallel: coplanar, not counted
    inv = 1.0 / det
    s = _sub3(p, a)
    u = _dot3(s, h) * inv
    if u <= eps or u >= 1.0 - eps:
        return False
    qv = _cross3(s, e1)
    v = _dot3(direction, qv) * inv
    if v <= eps or u + v >= 1.0 - eps:
        return False
    t = _dot3(e2, qv) * inv
    return eps < t < 1.0 - eps


def _tris_cross(ta, tb):
    for i in range(3):
        if _segment_hits_triangle(ta[i], ta[(i + 1) % 3], tb):
            return True
    for i in range(3):
        if _segment_hits_triangle(tb[i], tb[(i + 1) % 3], ta):
            return True
    return False


class Mesh:
    """Vertices and polygon faces, by index. No attributes it cannot prove."""

    __slots__ = ("verts", "faces")

    def __init__(self, verts, faces):
        self.verts = [tuple(float(x) for x in v) for v in verts]
        self.faces = [tuple(int(i) for i in f) for f in faces]

    # -- construction ------------------------------------------------

    def merged_with(self, other):
        """Concatenate, returning the offset applied to `other`."""
        offset = len(self.verts)
        verts = list(self.verts) + list(other.verts)
        faces = list(self.faces) + [tuple(i + offset for i in f)
                                    for f in other.faces]
        return Mesh(verts, faces), offset

    def welded(self, pairs):
        """Merge vertex `b` into vertex `a` for each (a, b) in `pairs`.

        Positional, not proximity-based. `remove_doubles` merges whatever
        happens to be close, which is how a weld intended for a seam
        also moved 19 vertices that were nowhere near it; an explicit
        correspondence merges exactly what was asked for and nothing
        else.
        """
        remap = list(range(len(self.verts)))

        def root(i):
            while remap[i] != i:
                remap[i] = remap[remap[i]]
                i = remap[i]
            return i

        for keep, drop in pairs:
            a, b = root(int(keep)), root(int(drop))
            if a != b:
                remap[b] = a

        survivors, index = [], {}
        for i in range(len(self.verts)):
            r = root(i)
            if r not in index:
                index[r] = len(survivors)
                survivors.append(self.verts[r])

        faces = []
        for face in self.faces:
            collapsed, seen = [], set()
            for i in face:
                j = index[root(i)]
                # A face that collapses onto a repeated vertex is
                # degenerate and is DROPPED rather than kept as a
                # zero-area sliver, which is what shows up later as a
                # multiplicity-3 edge.
                if j not in seen:
                    seen.add(j)
                    collapsed.append(j)
            if len(collapsed) >= 3:
                faces.append(tuple(collapsed))
        return Mesh(survivors, faces)

    # -- the proof ---------------------------------------------------

    def edge_multiplicity(self):
        counts = defaultdict(int)
        for face in self.faces:
            for i, a in enumerate(face):
                counts[_edge(a, face[(i + 1) % len(face)])] += 1
        return counts

    def shells(self):
        """Connected components over shared vertices."""
        parent = list(range(len(self.verts)))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for face in self.faces:
            first = face[0]
            for other in face[1:]:
                a, b = root(first), root(other)
                if a != b:
                    parent[b] = a
        used = {i for face in self.faces for i in face}
        return len({root(i) for i in used})

    def cap_faces(self, seam):
        """Faces lying ENTIRELY on the seam ring.

        This is the leftover disc a bisect-and-cap leaves inside the
        join: invisible from outside, and it makes every seam edge carry
        a third face. Nothing else in a tube has all of its corners on
        one ring, so the test is specific rather than a heuristic.
        """
        ring = set(int(i) for i in seam)
        return [f for f in self.faces if ring.issuperset(f)]

    # -- self-intersection, measured rather than asserted -------------

    def triangles(self):
        """Fan-triangulated faces, as (face_index, (i, j, k)) rows."""
        out = []
        for fi, face in enumerate(self.faces):
            for k in range(1, len(face) - 1):
                out.append((fi, (face[0], face[k], face[k + 1])))
        return out

    def self_intersections(self, cell=None):
        """Count face pairs whose surfaces actually cross.

        WHY THIS EXISTS AT ALL. `self_intersections` is one of the eight
        REQUIRED_PROOF keys, and both writers set it to the literal `0`
        -- `factory/connector/assemble.py` and the Blender
        `assemble_region.py`. Seven measured counts and one assertion,
        in a report whose contract says none may be asserted. A literal
        that reads as a pass is the false-green shape this repo names,
        and it is the one field of the eight that no candidate has ever
        been checked on.

        WHAT IS COUNTED AND WHAT IS NOT. Faces are fan-triangulated and
        pairs that SHARE A VERTEX are excluded: adjacent faces meet
        along their shared edge by construction, and counting that would
        report every mesh as riddled. The narrow phase is the
        segment-vs-triangle test run both ways, which catches every
        transversal crossing. It does NOT catch COPLANAR overlap -- two
        faces lying exactly in one plane and overlapping in area -- and
        the probe says so rather than letting the reader assume
        otherwise. The broad phase is a uniform grid over face bounding
        boxes; `pairs_tested` is reported so a count of 0 taken over 0
        pairs cannot be mistaken for a clean surface.
        """
        tris = self.triangles()
        verts = self.verts
        boxes = []
        for fi, tri in tris:
            pts = [verts[i] for i in tri]
            lo = tuple(min(p[a] for p in pts) for a in range(3))
            hi = tuple(max(p[a] for p in pts) for a in range(3))
            boxes.append((fi, tri, lo, hi))

        if cell is None:
            spans = [max(hi[a] - lo[a] for _f, _t, lo, hi in boxes)
                     for a in range(3)] if boxes else [0.0]
            cell = max(spans) if max(spans) > 0.0 else 1.0

        grid = defaultdict(list)
        for index, (_fi, _tri, lo, hi) in enumerate(boxes):
            for gx in range(int(lo[0] // cell), int(hi[0] // cell) + 1):
                for gy in range(int(lo[1] // cell), int(hi[1] // cell) + 1):
                    for gz in range(int(lo[2] // cell), int(hi[2] // cell) + 1):
                        grid[(gx, gy, gz)].append(index)

        seen, pairs_tested, hits = set(), 0, set()
        for bucket in grid.values():
            for a_i in range(len(bucket)):
                for b_i in range(a_i + 1, len(bucket)):
                    a, b = bucket[a_i], bucket[b_i]
                    key = (a, b) if a < b else (b, a)
                    if key in seen:
                        continue
                    seen.add(key)
                    fa, ta, lo_a, hi_a = boxes[a]
                    fb, tb, lo_b, hi_b = boxes[b]
                    if fa == fb or set(ta) & set(tb):
                        continue
                    if any(lo_a[k] > hi_b[k] or lo_b[k] > hi_a[k]
                           for k in range(3)):
                        continue
                    pairs_tested += 1
                    if _tris_cross([verts[i] for i in ta],
                                   [verts[i] for i in tb]):
                        hits.add((fa, fb) if fa < fb else (fb, fa))

        return {
            "count": len(hits),
            "method": ("fan triangulation, uniform-grid broad phase, "
                       "segment-vs-triangle narrow phase both ways; "
                       "face pairs sharing a vertex excluded"),
            "coplanar_overlap_detected": False,
            "faces_tested": len(self.faces),
            "triangles_tested": len(tris),
            "pairs_tested": pairs_tested,
            "pairs": sorted(hits)[:64],
        }

    def measure(self, seam=()):
        counts = self.edge_multiplicity()
        boundary = sorted(e for e, n in counts.items() if n == 1)
        nonman = sorted(e for e, n in counts.items() if n >= 3)
        histogram = defaultdict(int)
        for n in counts.values():
            histogram[n] += 1
        return {
            "verts": len(self.verts),
            "faces": len(self.faces),
            "shells": self.shells(),
            "boundary_edges": len(boundary),
            "true_non_manifold_edges": len(nonman),
            "internal_cap_faces": len(self.cap_faces(seam)),
            "edge_multiplicity": {str(k): v
                                  for k, v in sorted(histogram.items())},
        }
