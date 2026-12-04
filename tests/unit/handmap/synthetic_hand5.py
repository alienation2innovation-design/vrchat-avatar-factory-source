"""A synthetic five-digit hand mesh for the landmark-record producer's tests.

PROPOSED for tests/unit/handmap/synthetic_hand5.py (lane L2b, namespace
copy under builds/_lead/p1-ringchain/ until the Lead moves it).

The mesh is a DESIGN, and the tests compare what the producer MEASURES
against what was DESIGNED. Nothing here is read by the producer except
points, triangles, edges, the palm frame and the wrist ring: the digit
labels and joint fractions in `DigitDesign` are the test's private
answer key, never an input.

Construction (all lengths in millimetres, converted to metres at the
end because the contract's units are metres,
contracts/hand-landmarks/zyvrax-hand-5.json#/units):

  * the PALM is a ring sweep along +Y (wrist -> knuckles) of ellipses
    (half-width in X grows wrist -> knuckles, half-thickness in Z is
    constant), open at the wrist -- that open ring IS the wrist
    attachment ring -- and capped with a fan at the knuckle end;
  * each DIGIT is a ring sweep of circles along its own direction, with
    Gaussian CONSTRICTIONS of the radius at the designed joint fractions
    (these are the perimeter minima the producer must find), a taper
    over the last 20 % and a single cap vertex at exactly
    base + direction * length (the designed TIP);
  * each digit's base ring is BRIDGED to the palm by one triangle per
    ring edge to the nearest palm vertex. The result is connected but
    not manifold at the bridges, which is deliberate: the producer only
    walks edges and cuts a tube's OWN triangles, and a synthetic hand
    that is watertight would be testing the generator, not the
    producer.

The RIGHT hand is built palm-down in the contract frame: fingers run
+Y, the thumb leaves toward -X, and the palmar normal is -Z. A LEFT
hand is a mirrored DESIGN (x -> -x) rebuilt from scratch, never a
mirrored mesh, so that the producer measures each side on its own
surface (L2 §1.3: "Left and Right run the same code on their own
mesh").
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace

import numpy as np

MM = 1.0e-3

#: stations a nailed design is built and measured at: one ring per
#: station, so a one-ring nail is a one-station artefact.
NAIL_STATIONS = 120


@dataclass(frozen=True)
class DigitDesign:
    label: str                       # answer key only
    base_mm: tuple[float, float, float]
    direction: tuple[float, float, float]
    length_mm: float
    radius_mm: float = 7.0
    constrictions: tuple[float, ...] = (0.45, 0.75)   # PIP, DIP fractions
    constriction_depth: float = 0.28  # radius reduction at the joint
    constriction_width: float = 0.05  # Gaussian sigma, fraction of length
    #: per-constriction depths, when the creases are NOT all equally
    #: deep. Empty means `constriction_depth` for every one of them,
    #: which is what every design written before Lord Z's source was
    #: measured assumed. A real finger's DIP is shallower than its PIP,
    #: and that is exactly what makes "the two most prominent" and "the
    #: two most distal" disagree.
    constriction_depths: tuple[float, ...] = ()
    #: how far this digit bows OFF the straight base-to-tip chord, in
    #: millimetres, at mid-span, along +Z. Zero is a perfectly straight
    #: tube, which is what every design before Lord Z's Middle finger
    #: assumed -- and a straight tube cannot show that the chord is the
    #: wrong thing to measure a contour's distance from.
    bow_mm: float = 0.0
    bow_direction: tuple[float, float, float] = (0.0, 0.0, 1.0)
    #: a FINGERNAIL: one ring's worth of surface standing proud of the
    #: skin over a sector of the digit's back, at this fraction of the
    #: length. Zero is a bare digit, which is what every design before
    #: Lord Z's source was measured assumed -- and a bare digit cannot
    #: show that a cutting plane grazing a nail manufactures a crease.
    nail_at: float = 0.0
    nail_mm: float = 0.0
    nail_sector: float = 0.30        # fraction of the circumference

    @property
    def depths(self):
        if not self.constriction_depths:
            return tuple(self.constriction_depth for _ in self.constrictions)
        if len(self.constriction_depths) != len(self.constrictions):
            raise ValueError(
                "%s: %d depth(s) for %d constriction(s)"
                % (self.label, len(self.constriction_depths),
                   len(self.constrictions)))
        return tuple(float(x) for x in self.constriction_depths)

    @property
    def base(self):
        return np.asarray(self.base_mm, dtype=np.float64)

    @property
    def unit_direction(self):
        d = np.asarray(self.direction, dtype=np.float64)
        return d / np.linalg.norm(d)

    @property
    def bow_unit(self):
        b = np.asarray(self.bow_direction, dtype=np.float64)
        b = b - self.unit_direction * float(b @ self.unit_direction)
        n = float(np.linalg.norm(b))
        if n < 1.0e-12:
            raise ValueError("%s: the bow direction is along the digit"
                             % self.label)
        return b / n

    @property
    def tip(self):
        return self.base + self.unit_direction * self.length_mm

    def joint(self, fraction):
        return self.base + self.unit_direction * (self.length_mm * fraction)


@dataclass(frozen=True)
class HandDesign:
    digits: tuple[DigitDesign, ...]
    palm_wrist_y_mm: float = -40.0
    palm_knuckle_y_mm: float = 40.0
    palm_half_width_wrist_mm: float = 25.0
    palm_half_width_knuckle_mm: float = 34.0
    palm_half_thickness_mm: float = 11.0
    palm_ring_segments: int = 28
    palm_stations: int = 24
    digit_ring_segments: int = 16
    digit_stations: int = 48
    # the palmar normal of the DESIGN; the mesh frame handed to the
    # producer is derived from this and the sweep axis
    palmar_normal: tuple[float, float, float] = (0.0, 0.0, -1.0)

    def digit(self, label):
        for d in self.digits:
            if d.label == label:
                return d
        raise KeyError(label)


def right_hand_design(**overrides) -> HandDesign:
    """Five digits, right hand, palm down: thumb toward -X."""
    digits = (
        DigitDesign("Thumb", (-36.0, -6.0, -5.0), (-0.72, 0.66, -0.20), 56.0,
                    radius_mm=7.5),
        DigitDesign("Index", (-27.0, 40.0, 0.0), (-0.10, 1.0, 0.0), 70.0),
        DigitDesign("Middle", (-9.0, 40.0, 0.0), (0.0, 1.0, 0.0), 78.0),
        DigitDesign("Ring", (9.0, 40.0, 0.0), (0.05, 1.0, 0.0), 72.0),
        DigitDesign("Little", (27.0, 40.0, 0.0), (0.16, 1.0, 0.0), 58.0,
                    radius_mm=6.0),
    )
    return HandDesign(digits=digits, **overrides)


def mirror_design(design: HandDesign) -> HandDesign:
    """The same hand for the other side: x -> -x in every design row."""
    def flip(v):
        return (-float(v[0]), float(v[1]), float(v[2]))
    digits = tuple(replace(d, base_mm=flip(d.base_mm), direction=flip(d.direction))
                   for d in design.digits)
    return replace(design, digits=digits, palmar_normal=flip(design.palmar_normal))


def four_digit_design() -> HandDesign:
    base = right_hand_design()
    return replace(base, digits=tuple(d for d in base.digits if d.label != "Ring"))


def two_thumb_design() -> HandDesign:
    """Three parallel fingers and two opposed thumbs: the 2026-09-08
    hand master's arrangement (chronicle seq 436). Five lobes, so the
    lobe count passes; the thumb election must refuse it."""
    digits = (
        DigitDesign("ThumbA", (-36.0, -6.0, -5.0), (-0.72, 0.66, -0.20), 56.0,
                    radius_mm=7.5),
        DigitDesign("ThumbB", (36.0, -6.0, -5.0), (0.72, 0.66, -0.20), 56.0,
                    radius_mm=7.5),
        DigitDesign("F1", (-18.0, 40.0, 0.0), (-0.05, 1.0, 0.0), 72.0),
        DigitDesign("F2", (0.0, 40.0, 0.0), (0.0, 1.0, 0.0), 78.0),
        DigitDesign("F3", (18.0, 40.0, 0.0), (0.05, 1.0, 0.0), 72.0),
    )
    return HandDesign(digits=digits)


def order_disagreement_design() -> HandDesign:
    """Across-palm order says Ring < Little, distance-from-thumb says
    Little < Ring: the Ring's base sits far distal of the row."""
    base = right_hand_design()
    digits = tuple(
        replace(d, base_mm=(9.0, 66.0, 0.0), length_mm=58.0) if d.label == "Ring"
        else d for d in base.digits)
    return replace(base, digits=digits)


def missing_pip_design() -> HandDesign:
    """The Index carries a single constriction: one interior minimum."""
    base = right_hand_design()
    digits = tuple(
        replace(d, constrictions=(0.72,)) if d.label == "Index" else d
        for d in base.digits)
    return replace(base, digits=digits)


def three_crease_design() -> HandDesign:
    """Every finger carries MCP, PIP and DIP, and the DIP is shallowest.

    A hand whose two DEEPEST creases are a different pair of joints on
    different fingers, so that `SELECT_MOST_PROMINENT` and
    `SELECT_MOST_DISTAL` disagree and the rule under test is the thing
    deciding the answer.

    IT IS NOT A MODEL OF LORD Z'S SOURCE, and an earlier version of this
    docstring said it was: "three interior creases on each finger, the
    distal one the faintest of the three (Index 7.295 / 10.726 / 2.625
    mm)". That 2.625 mm is the FINGERNAIL, not a crease -- see
    `nailed_design`, which is the faithful fixture. hand4-a carries two
    cross-sectional waists per finger and one on the thumb.
    """
    base = right_hand_design()
    digits = tuple(
        d if d.label == "Thumb" else replace(
            d, constrictions=(0.26, 0.50, 0.72),
            constriction_depths=(0.32, 0.34, 0.18))
        for d in base.digits)
    return replace(base, digits=digits)


def flattened_design(depth: float = 0.025) -> HandDesign:
    """The same hand with its creases decimated almost flat.

    The retopology analogue: the joints are still exactly where the
    design puts them, but the perimeter dip left at 8,000 triangles is
    far below `MIN_PROMINENCE_FRACTION` of the median, so the producer
    refuses on its own surface and must be given the source's.
    """
    base = right_hand_design()
    digits = tuple(replace(d, constriction_depth=depth) for d in base.digits)
    return replace(base, digits=digits)


def nailed_design(nail_mm: float = 3.0) -> HandDesign:
    """Three real creases per finger, and a nail over the distal one.

    Lord Z's hand4-a source is this hand. Every digit grows a nail proud
    of the skin, and where the cutting plane grazes it the perimeter
    does not dip -- it SPIKES, by one station: the Index reads 63.79,
    63.02, 65.65, 62.46, 61.59 mm and the Thumb 72.07, 71.26, 77.78,
    73.77, 72.41. A minimum's prominence is the highest ground it meets
    walking away, so the ordinary value BESIDE a spike is reported as a
    crease with the spike's height for its depth -- 2.625 mm on the
    Index, 6.519 mm on the Thumb, 17.266 mm on the Middle. Every one of
    those was read as a real distal crease and none of them is a waist.

    The nail sits at 0.66, on BARE digit between the designed PIP at
    0.50 and the designed DIP at 0.72, and on the DECLINING side of
    that stretch -- a spike on a flat run manufactures nothing, because
    neither of its feet is a local minimum. Placed on the decline the
    measured Index profile reads

        0.6625  42.673    <- reported as a crease, prominence 0.851 mm
        0.6708  47.372    <- the nail, ONE station
        0.6792  43.538
        0.6875  40.261    <- the decline resumes

    which is the source's shape. `digit_stations` is raised to match the
    station count the measurement uses, because the artefact is one ring
    grazed by one plane and a ring spanning ten stations is a different
    feature.
    """
    base = three_crease_design()
    digits = tuple(
        d if d.label == "Thumb" else replace(
            d, nail_at=0.66, nail_mm=float(nail_mm))
        for d in base.digits)
    return replace(base, digits=digits, digit_stations=NAIL_STATIONS)


def bowed_middle_design(bow_mm: float = 26.0) -> HandDesign:
    """The Middle finger hooked far enough off its chord to be lost.

    `measure_tube` sweeps the perimeter along the straight base-to-tip
    chord, which is right, and -- when a dense profile mesh is supplied
    -- has to decide WHICH contour on that plane is this finger. A
    straight tube cannot tell the two candidate rules apart, because the
    chord runs down the middle of it. Bow the digit and they separate:
    the chord leaves the finger, and the contour nearest the CHORD stops
    being the contour nearest THIS TUBE'S OWN VERTICES.

    Lord Z's hand4-a does this for real and worse: measured from the
    chord its Middle read a 53.02 mm perimeter collapse at t=0.802 that
    is not on the finger at all.
    """
    base = right_hand_design()
    digits = tuple(
        replace(d, bow_mm=float(bow_mm)) if d.label == "Middle" else d
        for d in base.digits)
    return replace(base, digits=digits)


def displaced_design(offset_mm: float = 400.0) -> HandDesign:
    """A hand somewhere else entirely: a profile mesh that is not the
    subject's surface, offered as if it were."""
    base = right_hand_design()
    digits = tuple(
        replace(d, base_mm=(d.base_mm[0] + offset_mm, d.base_mm[1],
                            d.base_mm[2]))
        for d in base.digits)
    return replace(base, digits=digits)


@dataclass
class SyntheticHand:
    points: np.ndarray          # (n, 3) metres
    triangles: np.ndarray       # (m, 3) int
    edges: np.ndarray           # (k, 2) int, a < b, unique
    wrist_ring: np.ndarray      # vertex indices of the open wrist ring
    frame_origin: np.ndarray    # metres
    frame_axis: np.ndarray      # wrist -> fingers, unit
    frame_normal: np.ndarray    # PALMAR, unit
    design: HandDesign
    digit_vertices: dict = field(default_factory=dict)   # label -> indices
    mesh_sha256: str = ""


def _perp_basis(direction):
    d = np.asarray(direction, dtype=np.float64)
    d = d / np.linalg.norm(d)
    helper = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(d, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    return d, e1, e2


def _sweep_triangles(ring_ids):
    """Quads between consecutive rings, as two triangles each."""
    tris = []
    for a, b in zip(ring_ids[:-1], ring_ids[1:]):
        n = len(a)
        for j in range(n):
            k = (j + 1) % n
            tris.append((a[j], a[k], b[j]))
            tris.append((a[k], b[k], b[j]))
    return tris


def _digit_radius(d: DigitDesign, t):
    r = d.radius_mm
    for c, depth in zip(d.constrictions, d.depths):
        r = r * (1.0 - depth
                 * np.exp(-((t - c) / d.constriction_width) ** 2))
    if t > 0.80:
        r = r * (1.0 - 0.65 * (t - 0.80) / 0.20)
    return float(r)


def edges_from_triangles(triangles):
    t = np.asarray(triangles, dtype=np.int64)
    e = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    e = np.sort(e, axis=1)
    return np.unique(e, axis=0)


def build_mesh(design: HandDesign) -> SyntheticHand:
    pts = []
    tris = []
    digit_vertices = {}

    # --- palm ---------------------------------------------------------
    rings = []
    S = design.palm_stations
    N = design.palm_ring_segments
    for i in range(S + 1):
        f = i / S
        y = design.palm_wrist_y_mm + (design.palm_knuckle_y_mm - design.palm_wrist_y_mm) * f
        a = design.palm_half_width_wrist_mm + (
            design.palm_half_width_knuckle_mm - design.palm_half_width_wrist_mm) * f
        b = design.palm_half_thickness_mm
        ring = []
        for j in range(N):
            th = 2.0 * np.pi * j / N
            ring.append(len(pts))
            pts.append((a * np.cos(th), y, b * np.sin(th)))
        rings.append(ring)
    tris += _sweep_triangles(rings)
    cap = len(pts)
    pts.append((0.0, design.palm_knuckle_y_mm, 0.0))
    last = rings[-1]
    for j in range(N):
        tris.append((last[j], last[(j + 1) % N], cap))
    wrist_ring = np.array(rings[0], dtype=np.int64)
    palm_pts = np.asarray(pts, dtype=np.float64)

    # --- digits -------------------------------------------------------
    for d in design.digits:
        direction, e1, e2 = _perp_basis(d.unit_direction)
        M = design.digit_stations
        K = design.digit_ring_segments
        drings = []
        first = len(pts)
        for i in range(M):
            t = i / M
            centre = d.base + direction * (d.length_mm * t)
            if d.bow_mm:
                centre = centre + d.bow_unit * (
                    d.bow_mm * float(np.sin(np.pi * t)))
            r = _digit_radius(d, t)
            # the nail: ONE ring, a sector of it, standing proud. One
            # ring and not several, because the artefact this reproduces
            # is a plane GRAZING a shelf, which is a single station wide.
            nail = d.nail_mm and abs(t - d.nail_at) < 0.5 / M
            ring = []
            for j in range(K):
                th = 2.0 * np.pi * j / K
                proud = (nail and
                         abs(((th + np.pi) % (2.0 * np.pi)) - np.pi)
                         <= np.pi * d.nail_sector)
                rj = r + d.nail_mm if proud else r
                ring.append(len(pts))
                pts.append(tuple(centre + rj * (np.cos(th) * e1
                                                + np.sin(th) * e2)))
            drings.append(ring)
        tris += _sweep_triangles(drings)
        tip = len(pts)
        pts.append(tuple(d.tip))
        lastr = drings[-1]
        for j in range(K):
            tris.append((lastr[j], lastr[(j + 1) % K], tip))
        digit_vertices[d.label] = np.arange(first, len(pts), dtype=np.int64)
        # bridge the base ring to the palm: nearest palm vertex per ring vertex
        base_ring = drings[0]
        base_xyz = np.asarray([pts[v] for v in base_ring])
        nearest = [int(np.argmin(np.linalg.norm(palm_pts - p, axis=1))) for p in base_xyz]
        for j in range(K):
            k = (j + 1) % K
            tris.append((base_ring[j], base_ring[k], nearest[j]))

    points = np.asarray(pts, dtype=np.float64) * MM
    triangles = np.asarray(tris, dtype=np.int64)
    edges = edges_from_triangles(triangles)
    axis = np.array([0.0, 1.0, 0.0])
    normal = np.asarray(design.palmar_normal, dtype=np.float64)
    normal = normal / np.linalg.norm(normal)
    digest = hashlib.sha256(points.tobytes() + triangles.tobytes()).hexdigest()
    return SyntheticHand(points=points, triangles=triangles, edges=edges,
                         wrist_ring=wrist_ring, frame_origin=np.zeros(3),
                         frame_axis=axis, frame_normal=normal, design=design,
                         digit_vertices=digit_vertices, mesh_sha256=digest)


def designed_joints_m(design: HandDesign, label: str):
    """The answer key: (base, first constriction, second constriction,
    tip) in metres for one designed digit."""
    d = design.digit(label)
    rows = [d.base] + [d.joint(c) for c in d.constrictions] + [d.tip]
    return [np.asarray(r) * MM for r in rows]
