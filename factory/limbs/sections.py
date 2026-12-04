"""Cross-sections of a limb: one plane cut, one enclosing ring, its numbers.

WHAT A SECTION SEES. A limb that collapses, pinches, balloons or
flattens under a pose changes the AREA, WIDTH, DEPTH and ASPECT of its
cross-section at the station where it does so. Measured at the same
station fractions on the same segment frame, the rest form, a posed
candidate and a reference source are comparable ring for ring, and a
ratio of 1.000 means "unchanged here", independent of how big the limb
is or where the world axes point.

WHAT A SECTION MUST NOT DO, each learned once:

  * SUM RINGS. A plane through a sleeve and the arm inside it cuts two
    rings. Their areas added is the shape of the `arc_mm` defect
    (`blender_scripts/qa/arm_section_proof.py`). Here the ring that
    ENCLOSES THE AXIS POINT is the section; a second enclosing ring is
    reported as `MULTIPLE_ENCLOSING_RINGS` and the station is INVALID,
    never averaged and never summed.
  * QUOTE A GIRTH FROM AN OPEN CHAIN. Unwelded UV shells cut into open
    paths, never a loop; a "perimeter" of an open chain is a path
    length. Any open chain at a station makes it INVALID (`OPEN_CHAIN`).
  * CALL A COUNT A RING. CLAUDE.md records "S3's rings are CROSSING-EDGE
    COUNTS". Here a ring is an ordered, closed polygon of intersection
    points, and `crossings` is its vertex count, reported as such.
  * MEASURE A SECTION THE AXIS DOES NOT PASS THROUGH. A frame whose axis
    misses the limb (a mislocated joint) cuts a ring whose centroid
    sits far off the axis point; `OFF_AXIS` marks it. A radius is
    meaningless until its centre is named.

THE CUT IS EXACT-WELDED. Every intersection point is keyed by the
MESH EDGE it lies on (or the mesh vertex it is), so the two triangles
sharing an edge produce bit-identical points and chain without any
distance weld. The only tolerance is `eps`, which classifies a vertex
as ON the plane; it is used for the cut and for nothing else (one
tolerance, `arm_section_proof.py`).

NO ACCEPTANCE THRESHOLD LIVES HERE. `MIN_CROSSINGS` and
`OFF_AXIS_FRACTION` are validity floors from the analytic controls in
`tests/unit/limbs/test_limbs_sections.py`; whether a ratio is
acceptable is the caller's contract.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .frames import SegmentFrame

#: Below this many polygon vertices, area and perimeter are not
#: resolved: a 12-gon inscribed in a circle carries 4.5% less area
#: than the circle, and coarser is a guess. The analytic controls use
#: 64 and land within 1%.
MIN_CROSSINGS = 12

#: A ring whose centroid is more than this fraction of its own depth
#: away from the axis point is not a section of the limb the axis
#: names (or the axis is not that limb's).
OFF_AXIS_FRACTION = 0.4

VALID = "VALID"
INVALID = "INVALID"
OPEN_CHAIN = "OPEN_CHAIN"
MULTIPLE_ENCLOSING_RINGS = "MULTIPLE_ENCLOSING_RINGS"
NO_ENCLOSING_RING = "NO_ENCLOSING_RING"
TOO_FEW_CROSSINGS = "TOO_FEW_CROSSINGS"
OFF_AXIS = "OFF_AXIS"


class SectionError(ValueError):
    """Inputs that cannot be sectioned at all (shape, NaN, bad frame)."""


# --------------------------------------------------------------------------
# plane cut of a triangle list
# --------------------------------------------------------------------------

def plane_cut(vertices, faces, origin, normal, eps: float = 1e-9):
    """Intersect triangles with a plane; chain the pieces into rings.

    Returns `(rings, open_chains, coplanar_faces)`: `rings` is a list of
    (k, 3) arrays of ordered points, each a closed loop; `open_chains` a
    list of (k, 3) arrays that did not close; `coplanar_faces` the count
    of triangles lying IN the plane (they bound nothing and are skipped,
    but a caller should know a cut landed on a cap).

    Points are keyed exactly: a vertex within `eps` of the plane is key
    ('v', i); a crossing of edge (a, b) is key ('e', a, b) with a < b
    and its position computed once per edge. This is what lets the
    chaining need no distance weld.
    """
    rings, opens, coplanar, _rf, _of = plane_cut_faces(vertices, faces, origin,
                                                       normal, eps)
    return rings, opens, coplanar


def plane_cut_faces(vertices, faces, origin, normal, eps: float = 1e-9):
    """`plane_cut`, also returning WHICH TRIANGLE made each ring edge.

    Returns `(rings, open_chains, coplanar_faces, ring_faces, open_faces)`.
    `ring_faces[i][j]` is the index (into `faces`) of the triangle whose
    crossing produced the edge from `rings[i][j]` to `rings[i][(j+1) % k]`;
    `open_faces[i][j]` likewise for the j-th edge of an open chain (one
    fewer than its points). Every ring edge lies inside exactly one
    triangle, so a per-face attribute (a material slot, a dominant
    vertex group, an object) is carried onto the ring EXACTLY, edge by
    edge, rather than sampled near it. The composition of a ring is then
    a fraction of its own edges or of its own length, never a count of
    nearby vertices.
    """
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    if V.ndim != 2 or V.shape[1] != 3:
        raise SectionError("vertices must be (n, 3)")
    if F.ndim != 2 or F.shape[1] != 3:
        raise SectionError("faces must be (m, 3) triangles")
    if not np.isfinite(V).all():
        raise SectionError("vertices contain NaN or inf")
    o = np.asarray(origin, dtype=np.float64)
    n = np.asarray(normal, dtype=np.float64)
    nn = float(np.linalg.norm(n))
    if nn < 1e-12:
        raise SectionError("plane normal has zero length")
    n = n / nn

    d = (V - o) @ n
    on = np.abs(d) <= eps
    sgn = np.where(on, 0, np.sign(d)).astype(np.int8)
    s = sgn[F]
    # Triangles entirely on one side (no vertex on the plane) cannot
    # contribute; skip them before the Python loop.
    cand = np.where(~((s > 0).all(axis=1) | (s < 0).all(axis=1)))[0]

    points: dict = {}
    #: (key_a, key_b) sorted -> index of the triangle that produced the
    #: segment. Two triangles cannot both produce the same key pair on a
    #: manifold surface (they would have to share two crossed edges); if
    #: a degenerate mesh does, the first is kept and the ring is the same.
    segments: dict = {}
    coplanar = 0
    for fi in cand:
        tri = F[fi]
        st = s[fi]
        keys = []
        for k in range(3):
            a, b = int(tri[k]), int(tri[(k + 1) % 3])
            sa, sb = int(st[k]), int(st[(k + 1) % 3])
            if sa == 0:
                key = ("v", a)
                if key not in points:
                    points[key] = V[a]
                if key not in keys:
                    keys.append(key)
            if sa != 0 and sb != 0 and sa != sb:
                key = ("e", min(a, b), max(a, b))
                if key not in points:
                    da, db = float(d[a]), float(d[b])
                    t = da / (da - db)
                    points[key] = V[a] + (V[b] - V[a]) * t
                if key not in keys:
                    keys.append(key)
        if len(keys) == 2:
            pair = ((keys[0], keys[1]) if keys[0] < keys[1]
                    else (keys[1], keys[0]))
            segments.setdefault(pair, int(fi))
        elif len(keys) == 3:
            coplanar += 1
        # one key: the triangle touches the plane at a vertex; no segment.

    rings_k, open_k = _cycles(segments)
    rings = [np.array([points[k] for k in r]) for r in rings_k]
    opens = [np.array([points[k] for k in c]) for c in open_k]

    def _faces_of(keys, closed):
        n = len(keys)
        pairs = [(keys[j], keys[(j + 1) % n]) for j in range(n if closed else n - 1)]
        return np.array([segments[(a, b) if a < b else (b, a)] for a, b in pairs],
                        dtype=np.int64)

    ring_faces = [_faces_of(r, True) for r in rings_k]
    open_faces = [_faces_of(c, False) for c in open_k]
    return rings, opens, coplanar, ring_faces, open_faces


def _cycles(edges):
    """Walk undirected edges into closed rings and open chains.

    The walk of `arm_section_proof._cycles`, returning the open chains
    themselves rather than a count so a caller can see WHERE the cut
    failed to close.
    """
    adj: dict = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    seen: set = set()
    rings, opens = [], []
    for start in list(adj):
        for nxt in adj[start]:
            key = (start, nxt) if start < nxt else (nxt, start)
            if key in seen:
                continue
            seen.add(key)
            chain = [start]
            prev, cur = start, nxt
            closed = False
            while True:
                chain.append(cur)
                if cur == start:
                    closed = True
                    break
                step = None
                for v in adj.get(cur, []):
                    if v == prev:
                        continue
                    k2 = (cur, v) if cur < v else (v, cur)
                    if k2 not in seen:
                        seen.add(k2)
                        step = v
                        break
                if step is None:
                    break
                prev, cur = cur, step
            if closed:
                rings.append(chain[:-1])
            else:
                # walk the other way from `start` so an open chain is
                # reported whole, not as the half we happened to start in
                back = []
                prev, cur = nxt, start
                while True:
                    step = None
                    for v in adj.get(cur, []):
                        if v == prev:
                            continue
                        k2 = (cur, v) if cur < v else (v, cur)
                        if k2 not in seen:
                            seen.add(k2)
                            step = v
                            break
                    if step is None:
                        break
                    back.append(step)
                    prev, cur = cur, step
                opens.append(list(reversed(back)) + chain)
    return rings, opens


# --------------------------------------------------------------------------
# ring measurement
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Validity:
    status: str
    reasons: tuple[str, ...] = ()
    detail: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == VALID


@dataclass(frozen=True)
class SectionMeasure:
    """Numbers of ONE closed ring in a frame's section plane.

    Every field carries the mesh's own length unit (the census records
    which). What each one sees:

      crossings      -- polygon vertex count; resolution, not a ring count
      width          -- extent along the FLEXION axis. A limb that
                        flattens under a bend loses depth, not width.
      depth          -- extent along the DEPTH axis (axis x flexion). A
                        pinch or an LBS candy-wrapper collapse shows here.
      area           -- shoelace area in the plane. Volume loss per
                        station; the cos(theta/2) LBS signature.
      perimeter      -- polygon length. A crumpled ring keeps area and
                        gains perimeter.
      aspect         -- width / depth; 1.0 is round. Flattening.
      eq_radius      -- sqrt(area / pi), the round radius of the same area.
      isoperimetric  -- perimeter / (2 pi eq_radius); 1.0 is a circle,
                        below 1.0 is impossible for a closed curve and
                        marks a label or a chaining error.
      pca_semi_major, pca_semi_minor, pca_aspect, pca_orientation_deg
                     -- ellipse fitted from the vertex covariance:
                        semi-axes sqrt(2 * eigenvalue), exact for an
                        angle-parameterised ellipse, an estimate for any
                        other sampling. Orientation is the major axis's
                        angle from the flexion axis. A twisted section
                        rotates here while width/depth barely move.
      centroid_offset -- distance from the ring centroid to the axis
                        point, in the plane. Off-axis frames.
    """
    crossings: int
    width: float
    depth: float
    area: float
    perimeter: float
    aspect: float
    eq_radius: float
    isoperimetric: float
    pca_semi_major: float
    pca_semi_minor: float
    pca_aspect: float
    pca_orientation_deg: float
    centroid_offset: float
    centroid: tuple[float, float, float]

    def to_json(self) -> dict:
        d = dict(self.__dict__)
        d["centroid"] = list(self.centroid)
        return d

    @classmethod
    def from_json(cls, doc: dict) -> "SectionMeasure":
        d = dict(doc)
        d["centroid"] = tuple(float(v) for v in d["centroid"])
        return cls(**d)


def _plane_coords(points, frame: SegmentFrame, axis_point):
    rel = np.asarray(points, dtype=np.float64) - np.asarray(axis_point)
    return np.stack([rel @ frame.flexion, rel @ frame.depth], axis=1)


def _point_in_polygon(xy, px, py) -> bool:
    """Even-odd rule; a point ON an edge counts as inside."""
    x, y = xy[:, 0], xy[:, 1]
    xj, yj = np.roll(x, 1), np.roll(y, 1)
    cross = (y > py) != (yj > py)
    with np.errstate(divide="ignore", invalid="ignore"):
        xint = xj + (py - yj) * (x - xj) / (y - yj)
    hits = cross & (px < xint)
    return bool(hits.sum() % 2)


def _shoelace(xy) -> float:
    x, y = xy[:, 0], xy[:, 1]
    return float(abs(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def measure_ring(points, frame: SegmentFrame, axis_point) -> SectionMeasure:
    """Measure an ordered closed ring in the frame's section plane.

    The ring is assumed to lie in the plane through `axis_point` with
    normal `frame.axis`; components along the axis are discarded, so a
    ring handed in slightly off-plane is measured by its projection.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 3:
        raise SectionError("a ring needs at least three 3D points")
    xy = _plane_coords(pts, frame, axis_point)
    width = float(np.ptp(xy[:, 0]))
    depth = float(np.ptp(xy[:, 1]))
    area = _shoelace(xy)
    per = float(np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0),
                               axis=1).sum())
    eq_r = math.sqrt(area / math.pi) if area > 0 else 0.0
    iso = per / (2.0 * math.pi * eq_r) if eq_r > 0 else float("inf")
    c2 = xy.mean(axis=0)
    rel = xy - c2
    cov = rel.T @ rel / len(rel)
    evals, evecs = np.linalg.eigh(cov)
    major = float(math.sqrt(max(2.0 * evals[1], 0.0)))
    minor = float(math.sqrt(max(2.0 * evals[0], 0.0)))
    mv = evecs[:, 1]
    orient = math.degrees(math.atan2(mv[1], mv[0]))
    if orient < 0:
        orient += 180.0
    if orient >= 180.0:
        orient -= 180.0
    centroid3 = pts.mean(axis=0)
    return SectionMeasure(
        crossings=int(len(pts)), width=width, depth=depth, area=area,
        perimeter=per, aspect=width / depth if depth > 0 else float("inf"),
        eq_radius=eq_r, isoperimetric=iso, pca_semi_major=major,
        pca_semi_minor=minor,
        pca_aspect=major / minor if minor > 0 else float("inf"),
        pca_orientation_deg=orient,
        centroid_offset=float(np.linalg.norm(c2)),
        centroid=tuple(float(v) for v in centroid3))


@dataclass(frozen=True)
class StationSection:
    fraction: float
    validity: Validity
    measure: SectionMeasure | None
    rings_found: int
    open_chains: int
    enclosing_rings: int
    coplanar_faces: int = 0
    #: the enclosing ring's outline in the section plane (width axis, depth
    #: axis), same units as the measure -- kept so two censuses can be
    #: OVERLAID ring for ring, not only compared as numbers
    ring_xy: tuple | None = None

    def to_json(self) -> dict:
        doc = {"fraction": self.fraction,
               "status": self.validity.status,
               "reasons": list(self.validity.reasons),
               "detail": self.validity.detail,
               "rings_found": self.rings_found,
               "open_chains": self.open_chains,
               "enclosing_rings": self.enclosing_rings,
               "coplanar_faces": self.coplanar_faces,
               "measure": self.measure.to_json() if self.measure else None}
        if self.ring_xy is not None:
            doc["ring_xy"] = [[round(float(x), 3), round(float(y), 3)]
                              for x, y in self.ring_xy]
        return doc

    @classmethod
    def from_json(cls, doc: dict) -> "StationSection":
        return cls(float(doc["fraction"]),
                   Validity(doc["status"], tuple(doc.get("reasons", ())),
                            dict(doc.get("detail", {}))),
                   SectionMeasure.from_json(doc["measure"])
                   if doc.get("measure") else None,
                   int(doc["rings_found"]), int(doc["open_chains"]),
                   int(doc["enclosing_rings"]), int(doc.get("coplanar_faces", 0)),
                   tuple(tuple(p) for p in doc["ring_xy"]) if doc.get("ring_xy") else None)


def select_section(rings, open_chains, frame: SegmentFrame, axis_point,
                   fraction: float, min_crossings: int = MIN_CROSSINGS,
                   coplanar_faces: int = 0) -> StationSection:
    """Choose the ring enclosing the axis point and judge the station.

    Validity reasons, all of which make the station INVALID:
      OPEN_CHAIN                -- the cut did not close everywhere
      NO_ENCLOSING_RING         -- no ring contains the axis point
      MULTIPLE_ENCLOSING_RINGS  -- more than one does (nested shells, or
                                   a self-intersecting surface at the
                                   plane)
      TOO_FEW_CROSSINGS         -- the enclosing ring has < min_crossings
      OFF_AXIS                  -- centroid offset > OFF_AXIS_FRACTION *
                                   depth
    The measure of the enclosing ring is still returned when one exists
    and closes, so a caller can SEE why a station failed; its validity
    says whether a ratio may be quoted from it.
    """
    reasons, detail = [], {}
    if open_chains:
        reasons.append(OPEN_CHAIN)
        detail["open_chain_points"] = [int(len(c)) for c in open_chains]
    enclosing = []
    for r in rings:
        if len(r) < 3:
            continue
        xy = _plane_coords(r, frame, axis_point)
        if _point_in_polygon(xy, 0.0, 0.0):
            enclosing.append(r)
    measure = None
    ring_xy = None
    if not enclosing:
        reasons.append(NO_ENCLOSING_RING)
    elif len(enclosing) > 1:
        reasons.append(MULTIPLE_ENCLOSING_RINGS)
        detail["enclosing_ring_areas"] = sorted(
            (measure_ring(r, frame, axis_point).area for r in enclosing),
            reverse=True)
    else:
        measure = measure_ring(enclosing[0], frame, axis_point)
        ring_xy = tuple(map(tuple, _plane_coords(enclosing[0], frame, axis_point)))
        if measure.crossings < min_crossings:
            reasons.append(TOO_FEW_CROSSINGS)
            detail["crossings"] = measure.crossings
            detail["min_crossings"] = min_crossings
        if measure.depth > 0 and \
                measure.centroid_offset > OFF_AXIS_FRACTION * measure.depth:
            reasons.append(OFF_AXIS)
            detail["centroid_offset_over_depth"] = (
                measure.centroid_offset / measure.depth)
    validity = Validity(INVALID if reasons else VALID, tuple(reasons), detail)
    return StationSection(float(fraction), validity, measure, len(rings),
                          len(open_chains), len(enclosing), coplanar_faces,
                          ring_xy)


def section_from_ring(points, frame: SegmentFrame, fraction: float,
                      min_crossings: int = MIN_CROSSINGS) -> StationSection:
    """Judge and measure a ring the caller already has (e.g. a ray-cast
    polygon or a Blender bisect loop) at a station fraction."""
    return select_section([np.asarray(points, dtype=np.float64)], [], frame,
                          frame.station_point(fraction), fraction, min_crossings)


def section_from_cut(vertices, faces, frame: SegmentFrame, fraction: float,
                     min_crossings: int = MIN_CROSSINGS,
                     eps: float = 1e-9) -> StationSection:
    """Cut a triangle list at a station and judge the result."""
    axis_point = frame.station_point(fraction)
    rings, opens, coplanar = plane_cut(vertices, faces, axis_point, frame.axis,
                                       eps)
    return select_section(rings, opens, frame, axis_point, fraction,
                          min_crossings, coplanar)


# --------------------------------------------------------------------------
# census and ratios
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Census:
    """Sections of one segment at ordered station fractions."""
    segment: str
    side: str
    units: str
    frame: SegmentFrame
    stations: tuple[StationSection, ...]

    def valid_stations(self) -> list[StationSection]:
        return [s for s in self.stations if s.validity.ok]

    def by_fraction(self) -> dict[float, StationSection]:
        return {s.fraction: s for s in self.stations}

    def to_json(self) -> dict:
        return {"segment": self.segment, "side": self.side, "units": self.units,
                "frame": self.frame.to_json(),
                "stations": [s.to_json() for s in self.stations],
                "valid_stations": len(self.valid_stations()),
                "total_stations": len(self.stations)}

    @classmethod
    def from_json(cls, doc: dict) -> "Census":
        """Read a census back from its `to_json()` so a saved reference or
        rest census can be ratioed against a fresh one. The numbers are
        the recorded ones; nothing is re-measured."""
        return cls(doc["segment"], doc["side"], doc["units"],
                   SegmentFrame.from_json(doc["frame"]),
                   tuple(StationSection.from_json(s) for s in doc["stations"]))


def census(vertices, faces, frame: SegmentFrame, fractions, units: str,
           min_crossings: int = MIN_CROSSINGS, eps: float = 1e-9) -> Census:
    """Cut a mesh at every station fraction of a frame."""
    fr = tuple(float(f) for f in fractions)
    if not fr:
        raise SectionError("no station fractions")
    stations = tuple(section_from_cut(vertices, faces, frame, f, min_crossings,
                                      eps) for f in fr)
    return Census(frame.segment, frame.side, units, frame, stations)


RATIO_FIELDS = ("area", "width", "depth", "perimeter", "aspect")


@dataclass(frozen=True)
class StationRatio:
    fraction: float
    comparable: bool
    reasons: tuple[str, ...]
    ratios: dict

    def to_json(self) -> dict:
        return {"fraction": self.fraction, "comparable": self.comparable,
                "reasons": list(self.reasons), "ratios": self.ratios}


def ratios(subject: Census, reference: Census,
           tol: float = 1e-9) -> tuple[StationRatio, ...]:
    """Per-station subject / reference for area, width, depth, perimeter,
    aspect. The two censuses must be of the same segment at the same
    station fractions (this is what "same station fractions" means:
    exact, not nearest). A station is `comparable` only where BOTH are
    VALID; otherwise its ratios are None and the reasons name which side
    failed, so an invalid station can never read as 1.000 or as a
    defect.

    Used both against a REFERENCE census (a source, a sibling side) and
    against REST (the same candidate unposed); the function does not
    know or care which.
    """
    if subject.segment != reference.segment:
        raise SectionError(f"segment mismatch: {subject.segment!r} vs "
                           f"{reference.segment!r}")
    if subject.units != reference.units:
        raise SectionError(f"units differ: {subject.units!r} vs "
                           f"{reference.units!r}; a ratio across units is a "
                           "scale factor, not a comparison")
    sf = [s.fraction for s in subject.stations]
    rf = [s.fraction for s in reference.stations]
    if len(sf) != len(rf) or any(abs(a - b) > tol for a, b in zip(sf, rf)):
        raise SectionError("station fractions differ; a ratio needs the same "
                           "stations on both censuses")
    out = []
    for s, r in zip(subject.stations, reference.stations):
        reasons = []
        if not s.validity.ok:
            reasons.extend("subject:" + x for x in s.validity.reasons)
        if not r.validity.ok:
            reasons.extend("reference:" + x for x in r.validity.reasons)
        if reasons:
            out.append(StationRatio(s.fraction, False, tuple(reasons),
                                    {k: None for k in RATIO_FIELDS}))
            continue
        vals = {}
        for k in RATIO_FIELDS:
            a, b = getattr(s.measure, k), getattr(r.measure, k)
            vals[k] = a / b if b else None
        out.append(StationRatio(s.fraction, True, (), vals))
    return tuple(out)
