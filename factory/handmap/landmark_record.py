"""A producer of `af-hand-landmark-record/1` from a hand mesh.

PROPOSED for factory/handmap/landmark_record.py (lane L2b; namespace
copy under builds/_lead/p1-ringchain/ until the Lead moves it). Pure
numpy, no Blender: the one Blender step feeds it points, triangles,
edges, a palm frame and the wrist ring, and validates what comes back
with `factory.handmap.contracts.require_valid_record` before a bone is
created (L2 §1.3, docs/portfolio/lanes/L2-ring-chain-unity-mapping.md:46-66).

WHAT IT REFUSES, AND WHY EACH REFUSAL IS TYPED. The tracked extractor
`lb_rig/landmarks.digits()` borrowed a thumb length and set
`substituted: True` (L2 §1.3 citing landmarks.py:288-306), and
`g1_armature.py:99-109` mirrored Left onto Right. The validator now
refuses both (contracts.py:226-239, :186-194). This producer has NO
path that could emit them: every stage that cannot measure RAISES a
subclass of `LandmarkRaise` carrying the measurement it made, so the
caller sees the lobe curve, the two thumb rankings, the two finger
orders or the perimeter profile -- not a number that looks like a
joint.

THE INSTRUMENTS

  1. DIGIT TUBES BY SURFACE CONNECTIVITY. Everything farther than r
     from the palm centre, walked along the mesh's own edges
     (`hand_master_probe.py:210-240` `_digit_lobes`: a plane sweep
     cannot cross a splayed thumb and a grid bridges a 2-3 mm air
     gap; edges cannot). The count as a function of r is the LOBE
     CURVE; the producer requires a run of >= FIVE_LOBE_RUN
     consecutive radii with EXACTLY five lobes above the shard floor,
     and raises `DigitCountError` with the whole curve otherwise.
     The five lobes at the run's lowest radius are the SEEDS; each
     seed is then grown to lower radii until its component would
     contain another seed. The last pure component is the digit's
     TUBE and the tube vertices with an edge to a non-tube vertex are
     its JUNCTION RING.

  2. THUMB ELECTION by two criteria that must agree (`ThumbElectionError`
     otherwise, or when either margin is below THUMB_MARGIN_M):
       A. the digit whose junction centroid is most PROXIMAL along the
          palm axis;
       B. the digit whose junction centroid lies farthest OFF THE ROW
          fitted through the other four.

  3. FINGER ORDER Index/Middle/Ring/Little by ACROSS-PALM projection
     (direction fixed so Index is nearest the thumb) cross-checked
     against Euclidean DISTANCE FROM THE THUMB; `FingerOrderError`
     on disagreement, and on across-coordinates closer than
     ORDER_MARGIN_M (undecidable).

  4. JOINTS PER TUBE. base = junction ring centroid; TIP = the tube
     vertex of maximum geodesic distance from the junction ring
     (Dijkstra over tube edges); the two interior joints = the two
     most prominent local minima of the plane-cut PERIMETER profile
     along base -> tip, with topographic prominence of at least
     MIN_PROMINENCE_FRACTION of the median perimeter; fewer than two
     -> `JointMinimaError` with the profile. The contract names
     these (CMC, MCP, IP, TIP) on the thumb and (MCP, PIP, DIP, TIP)
     on a finger (contracts.py:22-23); the extraction is the same.

Provenance of every digit joint, pad and the wrist ring is MEASURED
with the subject digest; the seven surface regions are DERIVED from
measured landmarks by a stated rule with confidence 0.5. `mirrored`
is always false and `bilateral_requirement` always true; the symmetric
residual between Left and Right is REPORTED and never used. Nothing
here takes a fraction of a length, borrows from another digit or
mirrors the other side, and there is no argument that would ask it to.
"""
from __future__ import annotations

import heapq
import math
import re
from dataclasses import dataclass, field

import numpy as np

from . import phalanx

RECORD_SCHEMA = "af-hand-landmark-record/1"
SIDES = ("Left", "Right")
DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")
THUMB_JOINTS = ("CMC", "MCP", "IP", "TIP")
FINGER_JOINTS = ("MCP", "PIP", "DIP", "TIP")
#: the creases a digit's PROFILE must carry for its signature to be
#: complete. The base (junction ring centroid) supplies the proximal
#: position -- MCP on a finger, CMC on the thumb -- so a finger needs an
#: MCP crease to PROVE the signature while PIP and DIP supply positions,
#: and both of the thumb's creases supply positions.
FINGER_CREASES = ("MCP", "PIP", "DIP")
THUMB_CREASES = ("MCP", "IP")
FINGERS = ("Index", "Middle", "Ring", "Little")
WEBS = (("Thumb", "Index", "web_thumb_index"),
        ("Index", "Middle", "web_index_middle"),
        ("Middle", "Ring", "web_middle_ring"),
        ("Ring", "Little", "web_ring_little"))
WRIST_SOURCE_KINDS = ("ANATOMY", "COSTUME_BOUNDARY")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

SWEEP_RADII = 96                 # sphere radii between 0 and the hand's reach
FIVE_LOBE_RUN = 3                # consecutive radii with exactly five lobes
SHARD_FLOOR_VERTICES = 20        # a lobe smaller than max(this, 1 %) is a shard
SHARD_FLOOR_FRACTION = 0.01
THUMB_MARGIN_M = 0.005           # both thumb criteria need this lead
ORDER_MARGIN_M = 0.002           # finger across-coordinates must differ by this
PROFILE_STATIONS = 60            # perimeter cuts along a tube
PROFILE_GUARD = 2                # stations at each end that cannot be minima
MIN_PROMINENCE_FRACTION = 0.04   # of the median perimeter
PROFILE_RADIUS_FACTOR = 1.9      # of the tube's own radius, when a separate
                                 # profile mesh is swept about its axis
PROFILE_MESH_FLOOR = 200         # triangles that cylinder must catch
PROFILE_ANCHOR_BAND = 0.02       # of the tube's length: the slab of the
                                 # tube's OWN vertices that says where this
                                 # digit is at a station, when a separate
                                 # profile mesh is swept
PROFILE_SMOOTH_STATIONS = 1      # stations in the running median taken
                                 # before minima are found; 1 is no
                                 # filter, and is the default

SELECT_MOST_PROMINENT = "most_prominent"   # today's rule; the default
SELECT_MOST_DISTAL = "most_distal"         # the two distal-most accepted
SELECTIONS = (SELECT_MOST_PROMINENT, SELECT_MOST_DISTAL)
MIN_JUNCTION_RING = 4            # fewer vertices is not a ring
TIP_RUNNER_UP_FRACTION = 0.10    # runner-up geodesic outside this Euclidean band
TIP_TIE_FRACTION = 0.01          # geodesic ties this close are broken by reach
DERIVED_CONFIDENCE = 0.5


# ---------------------------------------------------------------- errors
class LandmarkRaise(ValueError):
    """The producer cannot deliver a landmark. Never a fallback.

    `measurement` carries what WAS measured before the refusal so the
    caller can see the curve, the rankings or the profile.
    """

    def __init__(self, message, measurement=None):
        super().__init__(message)
        self.measurement = dict(measurement or {})


class DigitCountError(LandmarkRaise):
    """The lobe curve never holds exactly five digits long enough."""


class ThumbElectionError(LandmarkRaise):
    """The two thumb criteria disagree or cannot decide."""


class FingerOrderError(LandmarkRaise):
    """Across-palm order and distance-from-thumb order disagree."""


class JointMinimaError(LandmarkRaise):
    """A tube's perimeter profile has fewer than two interior minima."""


class TubeError(LandmarkRaise):
    """A tube is not a usable digit surface (disconnected, no ring...)."""


class SubjectDigestError(LandmarkRaise):
    """The subject digest is missing, malformed or inconsistent."""


# ---------------------------------------------------------------- inputs
@dataclass(frozen=True)
class PalmFrame:
    """origin: palm centre (metres); axis: wrist -> fingers; normal: PALMAR.

    The palm normal's sign convention is palmnormal.py's ("signed
    PALMAR by claw curl", blender_scripts/authoring/connector/palmnormal.py:21-24).
    """
    origin: tuple
    axis: tuple
    normal: tuple

    def arrays(self):
        origin = np.asarray(self.origin, dtype=np.float64)
        axis = unit(self.axis)
        normal = np.asarray(self.normal, dtype=np.float64)
        normal = unit(normal - axis * float(normal @ axis))
        across = unit(np.cross(axis, normal))
        return origin, axis, normal, across


@dataclass
class Tube:
    seed_index: int
    vertices: np.ndarray
    junction_ring: np.ndarray
    junction_radius_m: float
    base: np.ndarray
    base_confidence: float
    tip: np.ndarray = None
    tip_index: int = -1
    tip_confidence: float = 0.0
    tip_geodesic_m: float = 0.0
    profile: dict = field(default_factory=dict)
    interior: list = field(default_factory=list)   # [(pos, confidence, detail)] proximal first
    signature: dict = field(default_factory=dict)  # the classified crease signature, when one was required
    chain: list = field(default_factory=list)      # the fitted four-joint chain, when a template was supplied
    chain_summary: dict = field(default_factory=dict)
    name: str = ""

    @property
    def joints(self):
        if self.chain:
            return [row["position"] for row in self.chain]
        return [self.base, self.interior[0][0], self.interior[1][0], self.tip]

    @property
    def confidences(self):
        if self.chain:
            return [row["confidence"] for row in self.chain]
        return [self.base_confidence, self.interior[0][1],
                self.interior[1][1], self.tip_confidence]


# ---------------------------------------------------------------- numpy
def unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n == 0.0:
        raise TubeError("cannot normalise a zero vector")
    return v / n


def edges_from_triangles(triangles):
    t = np.asarray(triangles, dtype=np.int64)
    e = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    return np.unique(np.sort(e, axis=1), axis=0)


def components(sel, edges, n):
    """Mesh-connected components of the vertices `sel`, largest first.

    Same answer as palmnormal.py:181-204 (union-find), computed by
    min-label propagation with pointer jumping so an 800k-vertex hand
    does not spend minutes in a Python loop. Labels only ever
    decrease along edges, so the fixed point has one label per
    component.
    """
    sel = np.asarray(sel, dtype=np.int64)
    inside = np.zeros(n, dtype=bool)
    inside[sel] = True
    keep = edges[inside[edges[:, 0]] & inside[edges[:, 1]]]
    label = np.arange(n, dtype=np.int64)
    if len(keep):
        a, b = keep[:, 0], keep[:, 1]
        while True:
            m = np.minimum(label[a], label[b])
            new = label.copy()
            np.minimum.at(new, a, m)
            np.minimum.at(new, b, m)
            new = new[new]
            if np.array_equal(new, label):
                break
            label = new
    groups = {}
    for v in sel.tolist():
        groups.setdefault(int(label[v]), []).append(v)
    out = [np.asarray(g, dtype=np.int64) for g in groups.values()]
    out.sort(key=lambda g: (-len(g), int(g.min())))
    return out


def contours_at(points, triangles, plane_point, plane_normal):
    """Closed polylines where the plane cuts the triangle soup.

    Same code as palmnormal.py:121-178 (and p1_roll_measure.py); copied
    because blender_scripts/ is not an importable package. Returns
    rows sorted by perimeter, largest first.

    Each row keeps the loop's own cut points as well as its summary,
    because a caller cutting a whole hand has to decide WHICH loop is
    the one it meant, and a centroid cannot tell two concentric loops
    apart. Lord Z's Middle finger carries an interior shell at t=0.80
    whose centroid is 1.10 mm from the digit's own centre while the
    finger wall's is 1.97 mm away -- so centroid-nearest chose the
    inside of the finger and read a 54 mm collapse that is not on the
    surface at all.
    """
    signed = (points - plane_point) @ plane_normal
    st = signed[triangles]
    positive = st > 0.0
    count = positive.sum(axis=1)
    crossed = np.nonzero((count == 1) | (count == 2))[0]
    if not len(crossed):
        return []
    parent = {}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    segs = []
    for index in crossed:
        tri = triangles[index]
        keys = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            if positive[index, i] != positive[index, j]:
                a, b = int(tri[i]), int(tri[j])
                key = (a, b) if a < b else (b, a)
                parent.setdefault(key, key)
                keys.append(key)
        if len(keys) == 2:
            ra, rb = find(keys[0]), find(keys[1])
            if ra != rb:
                parent[ra] = rb
            segs.append((keys[0], keys[1]))

    def cut(key):
        a, b = key
        sa, sb = signed[a], signed[b]
        d = sb - sa
        t = -sa / d if abs(d) > 1e-30 else 0.5
        return points[a] + (points[b] - points[a]) * t

    groups = {}
    for ka, kb in segs:
        groups.setdefault(find(ka), []).append((ka, kb))
    out = []
    for keys in groups.values():
        pa = np.array([cut(k[0]) for k in keys])
        pb = np.array([cut(k[1]) for k in keys])
        pts = np.vstack([pa, pb])
        span = pts.max(axis=0) - pts.min(axis=0)
        out.append({"perimeter": float(np.linalg.norm(pa - pb, axis=1).sum()),
                    "centroid": pts.mean(axis=0),
                    "diagonal": float(np.linalg.norm(span)),
                    "points": pts,
                    "segments": int(len(keys))})
    out.sort(key=lambda r: r["perimeter"], reverse=True)
    return out


def geodesic_from(sources, vertices, points, edges, source_offsets=None):
    """Dijkstra over the edges among `vertices`, from all `sources`.

    Returns distances aligned with `vertices` (inf where unreachable).
    `source_offsets` are per-source starting distances (may be
    negative): a junction ring cut by a sphere is TILTED against the
    tube, and a plain multi-source geodesic then favours the side of
    the tube that starts farther back. Offsetting each ring vertex by
    its signed station along the tube axis measures from the ring's
    centroid plane instead.
    """
    vertices = np.asarray(vertices, dtype=np.int64)
    local = {int(v): i for i, v in enumerate(vertices.tolist())}
    inside = np.zeros(int(points.shape[0]), dtype=bool)
    inside[vertices] = True
    keep = edges[inside[edges[:, 0]] & inside[edges[:, 1]]]
    lengths = np.linalg.norm(points[keep[:, 0]] - points[keep[:, 1]], axis=1)
    adjacency = [[] for _ in range(len(vertices))]
    for (a, b), w in zip(keep.tolist(), lengths.tolist()):
        ia, ib = local[a], local[b]
        adjacency[ia].append((ib, w))
        adjacency[ib].append((ia, w))
    dist = np.full(len(vertices), np.inf)
    heap = []
    sources = np.asarray(sources, dtype=np.int64).tolist()
    offsets = ([0.0] * len(sources) if source_offsets is None
               else [float(x) for x in source_offsets])
    for s, start in zip(sources, offsets):
        i = local[s]
        dist[i] = start
        heap.append((start, i))
    heapq.heapify(heap)
    while heap:
        d, i = heapq.heappop(heap)
        if d > dist[i]:
            continue
        for j, w in adjacency[i]:
            nd = d + w
            if nd < dist[j]:
                dist[j] = nd
                heapq.heappush(heap, (nd, j))
    return dist


def minima_with_prominence(values):
    """Interior local minima of `values` with topographic prominence.

    Prominence of a minimum is the lower of the two highest values met
    walking away from it on each side before a value lower than the
    minimum (or the end of the profile). Returns [(index, value,
    prominence)] sorted by index.
    """
    v = [float(x) for x in values]
    n = len(v)
    out = []
    for i in range(1, n - 1):
        if not (v[i] <= v[i - 1] and v[i] <= v[i + 1]
                and (v[i] < v[i - 1] or v[i] < v[i + 1])):
            continue
        left = v[i]
        j = i - 1
        while j >= 0 and v[j] >= v[i]:
            left = max(left, v[j])
            j -= 1
        right = v[i]
        j = i + 1
        while j < n and v[j] >= v[i]:
            right = max(right, v[j])
            j += 1
        out.append((i, v[i], min(left, right) - v[i]))
    return out


def _ray_hit(points, candidates, origin, direction):
    """The candidate vertex closest to the ray origin + t*direction, t > 0."""
    rel = points[candidates] - origin
    t = rel @ direction
    ahead = t > 0.0
    if not ahead.any():
        raise TubeError("no surface vertex ahead of the ray",
                        {"origin_m": origin.tolist(), "direction": direction.tolist()})
    perp = np.linalg.norm(rel - np.outer(t, direction), axis=1)
    perp[~ahead] = np.inf
    return int(candidates[int(np.argmin(perp))])


def _line_residual(point, others):
    """Distance of `point` from the principal line through `others`."""
    others = np.asarray(others, dtype=np.float64)
    c = others.mean(axis=0)
    _u, _s, vt = np.linalg.svd(others - c, full_matrices=False)
    d = vt[0]
    rel = np.asarray(point) - c
    return float(np.linalg.norm(rel - d * float(rel @ d)))


# ---------------------------------------------------------------- stage 1
def lobe_curve(points, edges, hand_sel, centre, radii, shard_floor):
    distance = np.linalg.norm(points - centre, axis=1)
    rows = []
    for r in radii:
        beyond = hand_sel[distance[hand_sel] > r]
        lobes = components(beyond, edges, int(points.shape[0])) if len(beyond) else []
        sizes = [int(len(g)) for g in lobes]
        big = [g for g in lobes if len(g) >= shard_floor]
        rows.append({"radius_m": float(r), "lobes": len(lobes),
                     "digits": len(big), "sizes": sizes[:12], "big": big})
    return rows


def five_digit_run(curve, run_length=FIVE_LOBE_RUN):
    """Index into `curve` of the first run of >= run_length radii with
    exactly five digit-sized lobes; DigitCountError with the curve."""
    counts = [row["digits"] for row in curve]
    best_start, best_len = None, 0
    start = None
    for i, c in enumerate(counts + [None]):
        if c == 5:
            if start is None:
                start = i
        else:
            if start is not None:
                length = i - start
                if length > best_len:
                    best_start, best_len = start, length
                if length >= run_length:
                    return start, length
                start = None
    raise DigitCountError(
        "the lobe curve never holds exactly five digit-sized lobes for %d "
        "consecutive radii (longest five-run %d); counts by radius: %s"
        % (run_length, best_len, counts),
        {"lobe_curve": [{k: v for k, v in row.items() if k != "big"}
                        for row in curve],
         "longest_five_run": best_len, "required_run": run_length})


def grow_tubes(points, edges, hand_sel, centre, curve, i_lo):
    """Grow each seed lobe to lower radii until it would swallow another
    seed; the last pure component is the tube."""
    n = int(points.shape[0])
    distance = np.linalg.norm(points - centre, axis=1)
    seeds = curve[i_lo]["big"]
    if len(seeds) != 5:
        raise DigitCountError("run start does not carry five seeds",
                              {"seed_sizes": [len(s) for s in seeds]})
    seed_label = np.full(n, -1, dtype=np.int64)
    for k, s in enumerate(seeds):
        seed_label[s] = k
    current = {k: np.asarray(s) for k, s in enumerate(seeds)}
    fixed = {}
    for i in range(i_lo - 1, -1, -1):
        if len(fixed) == 5:
            break
        r = curve[i]["radius_m"]
        beyond = hand_sel[distance[hand_sel] > r]
        comps = components(beyond, edges, n)
        owner = np.full(n, -1, dtype=np.int64)
        for c_index, comp in enumerate(comps):
            owner[comp] = c_index
        for k in range(5):
            if k in fixed:
                continue
            comp = comps[int(owner[int(seeds[k][0])])]
            present = set(seed_label[comp].tolist()) - {-1}
            if present != {k}:
                fixed[k] = (curve[i + 1]["radius_m"], current[k])
            else:
                current[k] = comp
    missing = [k for k in range(5) if k not in fixed]
    if missing:
        raise TubeError(
            "seed lobe(s) %s never joined the rest of the hand at any radius: "
            "the digit is not surface-connected to the palm" % missing,
            {"seed_sizes": [len(s) for s in seeds], "unjoined": missing})
    tubes = []
    inside = np.zeros(n, dtype=bool)
    for k in range(5):
        radius, verts = fixed[k]
        inside[:] = False
        inside[verts] = True
        touching = edges[inside[edges[:, 0]] != inside[edges[:, 1]]]
        ring = np.unique(np.concatenate([touching[:, 0][inside[touching[:, 0]]],
                                         touching[:, 1][inside[touching[:, 1]]]]))
        if len(ring) < MIN_JUNCTION_RING:
            raise TubeError(
                "seed %d: junction ring has %d vertices, fewer than %d"
                % (k, len(ring), MIN_JUNCTION_RING),
                {"seed": k, "junction_ring_size": int(len(ring))})
        ring_pts = points[ring]
        c = ring_pts.mean(axis=0)
        _u, s, _vt = np.linalg.svd(ring_pts - c, full_matrices=False)
        plane_rms = float(s[2] / math.sqrt(len(ring)))
        mean_radius = float(np.linalg.norm(ring_pts - c, axis=1).mean())
        confidence = max(0.0, min(1.0, 1.0 - plane_rms / mean_radius)) \
            if mean_radius > 0.0 else 0.0
        tubes.append(Tube(seed_index=k, vertices=np.asarray(verts),
                          junction_ring=ring, junction_radius_m=float(radius),
                          base=c, base_confidence=confidence))
    return tubes


# ---------------------------------------------------------------- stage 2/3
def elect_thumb(tubes, frame_origin, frame_axis, margin_m=THUMB_MARGIN_M):
    bases = np.asarray([t.base for t in tubes])
    station = (bases - frame_origin) @ frame_axis
    order_a = np.argsort(station)
    lead_a = float(station[order_a[1]] - station[order_a[0]])
    residual = np.array([_line_residual(bases[k], np.delete(bases, k, axis=0))
                         for k in range(len(tubes))])
    order_b = np.argsort(-residual)
    lead_b = float(residual[order_b[0]] - residual[order_b[1]])
    report = {
        "criterion_a_most_proximal": {
            "station_m": station.tolist(), "winner": int(order_a[0]),
            "margin_m": lead_a},
        "criterion_b_off_row": {
            "residual_m": residual.tolist(), "winner": int(order_b[0]),
            "margin_m": lead_b},
        "margin_floor_m": margin_m,
    }
    if lead_a < margin_m or lead_b < margin_m:
        raise ThumbElectionError(
            "thumb election undecidable: criterion A lead %.4f m, criterion "
            "B lead %.4f m, floor %.4f m (two digits look like the thumb)"
            % (lead_a, lead_b, margin_m), report)
    if int(order_a[0]) != int(order_b[0]):
        raise ThumbElectionError(
            "thumb election disputed: most-proximal names seed %d, off-row "
            "names seed %d" % (order_a[0], order_b[0]), report)
    return int(order_a[0]), report


def order_fingers(tubes, thumb, frame_origin, frame_across, margin_m=ORDER_MARGIN_M):
    others = [k for k in range(len(tubes)) if k != thumb]
    bases = {k: tubes[k].base for k in others}
    thumb_base = tubes[thumb].base
    across = {k: float((bases[k] - frame_origin) @ frame_across) for k in others}
    thumb_across = float((thumb_base - frame_origin) @ frame_across)
    by_across = sorted(others, key=lambda k: across[k])
    if thumb_across > np.mean([across[k] for k in others]):
        by_across = by_across[::-1]
    gaps = [abs(across[b] - across[a]) for a, b in zip(by_across[:-1], by_across[1:])]
    distance = {k: float(np.linalg.norm(bases[k] - thumb_base)) for k in others}
    by_distance = sorted(others, key=lambda k: distance[k])
    report = {"across_m": across, "thumb_across_m": thumb_across,
              "order_by_across": by_across, "across_gaps_m": gaps,
              "distance_from_thumb_m": distance,
              "order_by_distance": by_distance, "margin_floor_m": margin_m}
    if min(gaps) < margin_m:
        raise FingerOrderError(
            "finger order undecidable: two bases within %.4f m across the "
            "palm (floor %.4f m)" % (min(gaps), margin_m), report)
    if by_across != by_distance:
        raise FingerOrderError(
            "finger order disputed: across-palm says %s, distance-from-thumb "
            "says %s" % (by_across, by_distance), report)
    return by_across, report


# ---------------------------------------------------------------- stage 4
def _profile_cylinder(points, tube, axis, length, profile_mesh, radius_factor):
    """The part of a supplied mesh that lies about THIS tube's axis.

    A whole hand's triangles cannot be swept station by station: the
    plane cuts every other digit too. The tube's own radius bounds a
    cylinder around its axis, extended a quarter length past each end
    so the base and tip stations still have surface either side. If
    that cylinder catches almost nothing, the supplied mesh is not
    co-located with this tube and the producer raises rather than
    measuring a neighbour.
    """
    pm_points, pm_tris = profile_mesh
    pm_points = np.asarray(pm_points, dtype=np.float64)
    pm_tris = np.asarray(pm_tris, dtype=np.int64)
    own = points[tube.vertices] - tube.base
    own_along = own @ axis
    own_radial = np.linalg.norm(own - np.outer(own_along, axis), axis=1)
    radius = float(own_radial.max()) * float(radius_factor)
    rel = pm_points - tube.base
    along = rel @ axis
    radial = np.linalg.norm(rel - np.outer(along, axis), axis=1)
    keep = ((along > -0.25 * length) & (along < 1.25 * length)
            & (radial < radius))
    tris = pm_tris[keep[pm_tris].all(axis=1)]
    if len(tris) < PROFILE_MESH_FLOOR:
        raise TubeError(
            "tube %s: the supplied profile mesh puts %d triangle(s) inside a "
            "cylinder of radius %.5f m about this tube's axis (floor %d); it "
            "is not co-located with this tube"
            % (tube.name or tube.seed_index, int(len(tris)), radius,
               PROFILE_MESH_FLOOR))
    rule = ("a cylinder of radius %.5f m (%.2f x the tube radius) about this "
            "tube's axis on a supplied mesh: %d of %d triangles"
            % (radius, float(radius_factor), int(len(tris)), int(len(pm_tris))))
    return pm_points, tris, rule


def _running_median(values, width):
    """A running median of odd `width`, clamped at the ends.

    The nail folds on this hand are ONE-STATION UPWARD SPIKES on an
    otherwise smooth profile -- the Index reads 63.79, 63.02, 65.65,
    62.46, 61.59 mm across its distal band and the Thumb 72.07, 71.26,
    77.78, 73.77, 72.41. A minimum's prominence is the highest ground it
    meets walking away, so a single spike MANUFACTURES a minimum out of
    the ordinary value beside it: those two stations were read as
    2.63 mm and 6.52 mm creases and neither is a waist. A median of
    width 5 erases all five of the hand's distal spikes and leaves the
    MCP and PIP waists, which are eight to twenty stations wide,
    standing at 96-98 percent of their unfiltered prominence.
    """
    half = int(width) // 2
    arr = np.asarray(values, dtype=np.float64)
    return [float(np.median(arr[max(0, i - half):i + half + 1]))
            for i in range(len(arr))]


def _centre_of(run):
    """The middle STATION of a flat floor, not the middle candidate.

    A plateau reports only its two ends, so the middle of the candidate
    list is one of the ends. The crease is halfway between them.
    """
    mid = (run[0][0] + run[-1][0]) // 2
    return (mid, run[0][1], max(r[2] for r in run))


def _collapse_plateaus(candidates, series):
    """One minimum per flat bottom, at its centre.

    A median filter flattens the floor of a dip, and a flat floor is
    reported as its two ENDS and not its middle: the local-minimum test
    needs a strictly higher neighbour on one side, which the interior of
    a plateau does not have. So the Index's PIP comes back twice, at
    stations 0.5687 and 0.5813, with the same value and two stations
    between them. They are one crease. Two candidates belong to the same
    floor when they share a value and every station between them holds
    that same value, and the crease is at the centre of that run.
    """
    out, run = [], []
    for row in candidates:
        if run:
            lo, hi = run[-1][0], row[0]
            flat = (row[1] == run[-1][1]
                    and all(s == row[1] for s in series[lo:hi + 1]))
            if flat:
                run.append(row)
                continue
            out.append(_centre_of(run))
        run = [row]
    if run:
        out.append(_centre_of(run))
    return out


def _surface_gap(contour, own_points):
    """How far this loop lies from a digit's own surface, in metres.

    The mean over the digit's own vertices of the distance to the
    nearest point on the loop. The digit's own cross-section runs
    through those vertices and scores a retopology deviation; every
    other loop the plane produced scores its distance away -- an
    interior shell scores the digit's radius, a neighbour scores the
    gap between two fingers.
    """
    loop = contour["points"]
    gap = np.linalg.norm(own_points[:, None, :] - loop[None, :, :], axis=2)
    return float(gap.min(axis=1).mean())


def station_t(index, stations):
    """A station's centre as a fraction of the tube's length.

    The SAME convention the committed source measurement uses --
    `docs/r14/evidence/lord-z-digit-measurement/median_threshold.py`
    writes `(i + 0.5) / stations` with the TOTAL station count, never
    `valid_stations`. A window read off that evidence therefore means
    here exactly what it meant there, and the two are comparable without
    a conversion that could quietly shift a boundary.
    """
    return (float(index) + 0.5) / float(stations)


def validate_joint_windows(windows, expected):
    """A window table is a CONTRACT; a malformed one is a ValueError.

    `windows` maps a joint name to a (t_lo, t_hi) pair. It must name
    every crease in `expected`, in that order, with 0 <= lo < hi <= 1 and
    no two windows overlapping.

    A caller that leaves a crease out of the table is not measuring a
    missing crease -- it is declining to look for one -- and that is a
    programming error rather than a measurement, so it raises here and
    not as a JointMinimaError. Overlapping windows are refused for the
    same reason: one minimum answering two joints is not a signature.
    """
    if not isinstance(windows, dict):
        raise ValueError("joint_windows must be a mapping, got %r"
                         % (type(windows).__name__,))
    if tuple(windows) != tuple(expected):
        raise ValueError(
            "joint_windows must name exactly %r, in that order, got %r"
            % (list(expected), list(windows)))
    out = []
    last_hi = 0.0
    last_name = None
    for name in expected:
        pair = windows[name]
        if len(pair) != 2:
            raise ValueError("joint_windows[%r] must be a (t_lo, t_hi) pair, got %r"
                             % (name, pair))
        lo, hi = float(pair[0]), float(pair[1])
        if not (0.0 <= lo < hi <= 1.0):
            raise ValueError("joint_windows[%r] = (%.6f, %.6f) is not "
                             "0 <= t_lo < t_hi <= 1" % (name, lo, hi))
        if lo < last_hi:
            raise ValueError(
                "joint_windows[%r] opens at t=%.4f, inside the %r window that "
                "ends at t=%.4f; windows must be ordered and disjoint"
                % (name, lo, last_name, last_hi))
        last_hi, last_name = hi, name
        out.append((name, lo, hi))
    return out


def check_windows_source(source):
    """A window table must name the mesh it was read off, by hash.

    Gary's ruling: *use the exact high-resolution hand4-a Meshy source
    and its hash as authority.* A t-window is a statement about one
    surface, so a table that does not say which surface cannot be
    checked against the thing it is measuring, and a later reader
    could not tell a window derived from the 1.93 M triangle sculpt
    from one derived from the 8 k flattening that lost the creases.
    """
    if not isinstance(source, dict):
        raise ValueError("joint_windows requires joint_windows_source, a mapping "
                         "with at least {'path', 'sha256'}; got %r"
                         % (type(source).__name__,))
    missing = [k for k in ("path", "sha256") if not source.get(k)]
    if missing:
        raise ValueError("joint_windows_source is missing %r" % (missing,))
    digest = source["sha256"]
    if not isinstance(digest, str) or not SHA256_RE.match(digest):
        raise SubjectDigestError(
            "joint_windows_source['sha256'] must be a 64-char lowercase sha256, "
            "got %r" % (digest,))
    return source


def crease_model(name):
    """(expected creases, the joint the BASE supplies) for a named digit."""
    if name == "Thumb":
        return THUMB_CREASES, "CMC"
    if name in FINGERS:
        return FINGER_CREASES, "MCP"
    raise ValueError("a crease signature needs a named digit; tube.name is %r, "
                     "which is not one of %r" % (name, list(DIGITS)))


def _signature_raise(tube, message, detected, windows, floor, floor_rule, **extra):
    payload = {
        "tube": tube.name or tube.seed_index,
        "expected_joints": [n for n, _lo, _hi in windows],
        "windows_t": [{"joint": n, "t_lo": lo, "t_hi": hi} for n, lo, hi in windows],
        "detected_stations": [d["station_index"] for d in detected],
        "detected_t": [d["t"] for d in detected],
        "detected_prominence_m": [d["prominence_m"] for d in detected],
        "detected": detected,
        "prominence_floor_m": floor,
        "prominence_rule": floor_rule,
        "profile": tube.profile,
    }
    payload.update(extra)
    raise JointMinimaError(message, payload)


def joint_signature(tube, windows, accepted, stations, floor, floor_rule,
                    source=None):
    """The complete, ordered, source-bound crease signature of one digit.

    Gary's ruling, 2026-09-13: **two accepted minima are not a PIP and a
    DIP.** Every crease the digit's joint model expects must be PRESENT,
    correctly ORDERED, and inside a station window DERIVED FROM THE
    SOURCE -- and only then do the two distal creases become the two
    interior joints. The base stays the proximal reference: MCP on a
    finger, CMC on the thumb.

    So on a finger the MCP crease supplies no position. It is required
    anyway, because a signature that has not found the knuckle crease has
    not established which creases the other two are -- and the failure
    that produced this rule was exactly that: calling whatever two minima
    survived a floor "PIP and DIP".

    Nothing here borrows, mirrors, substitutes or infers. Every failure
    raises `JointMinimaError` naming the digit, every station actually
    detected, their prominences, and the expected joint that is missing.
    """
    name = tube.name or tube.seed_index
    expected, base_joint = crease_model(tube.name)
    ordered = validate_joint_windows(windows, expected)
    detected = [{"station_index": i, "t": station_t(i, stations),
                 "perimeter_m": v, "prominence_m": p}
                for i, v, p in sorted(accepted, key=lambda c: c[0])]

    chosen = []
    for joint, lo, hi in ordered:
        hits = [d for d in detected if lo <= d["t"] < hi]
        if not hits:
            _signature_raise(
                tube,
                "digit %s: NO accepted perimeter minimum in the %s window "
                "t=[%.4f, %.4f). The source-derived signature %s is incomplete, "
                "and no other minimum, no mirror of the other hand and no "
                "fraction of the length may stand in for %s."
                % (name, joint, lo, hi, "/".join(expected), joint),
                detected, ordered, floor, floor_rule,
                missing_joint=joint, window_t=[lo, hi], reason="absent",
                source=source)
        if len(hits) > 1:
            _signature_raise(
                tube,
                "digit %s: %d accepted perimeter minima in the %s window "
                "t=[%.4f, %.4f) at stations %r. A joint that two minima answer "
                "is ambiguous, and is not resolved by preferring one of them."
                % (name, len(hits), joint, lo, hi,
                   [d["station_index"] for d in hits]),
                detected, ordered, floor, floor_rule,
                missing_joint=joint, window_t=[lo, hi], reason="ambiguous",
                candidates_in_window=hits, source=source)
        chosen.append((joint, hits[0]))

    claimed = {d["station_index"] for _j, d in chosen}
    stray = [d for d in detected if d["station_index"] not in claimed]
    if stray:
        _signature_raise(
            tube,
            "digit %s: %d accepted perimeter minimum(a) at stations %r fall "
            "outside every source-derived window. An unexplained crease means "
            "the windows or the floor do not describe this digit, and reading "
            "the signature off the remaining minima is the move this gate "
            "exists to refuse."
            % (name, len(stray), [d["station_index"] for d in stray]),
            detected, ordered, floor, floor_rule,
            missing_joint=None, reason="outside_window", outside_windows=stray,
            source=source)

    order = [d["station_index"] for _j, d in chosen]
    if any(b <= a for a, b in zip(order, order[1:])):
        # Disjoint ordered windows make this unreachable today. It is
        # checked anyway because the ruling names out-of-order as its own
        # refusal, and nothing but validate_joint_windows keeps a future
        # window table disjoint.
        _signature_raise(
            tube,
            "digit %s: the signature %s resolved to stations %r, which are not "
            "strictly proximal-to-distal."
            % (name, "/".join(expected), order),
            detected, ordered, floor, floor_rule,
            missing_joint=None, reason="out_of_order", source=source)

    tube.signature = {
        "expected": list(expected),
        "base_joint": base_joint,
        "base_rule": ("junction ring centroid; the crease of the same name is "
                      "required as proof of the signature and supplies no "
                      "position" if base_joint == "MCP"
                      else "junction ring centroid"),
        "windows_t": [{"joint": n, "t_lo": lo, "t_hi": hi} for n, lo, hi in ordered],
        "joints": [dict({"joint": j}, **d) for j, d in chosen],
        "interior_joints": [j for j, _d in chosen[-2:]],
        "source": source,
        "rule": ("every expected crease present, ordered and inside its "
                 "source-derived window; the two distal creases are the "
                 "interior joints"),
    }
    return [(d["station_index"], d["perimeter_m"], d["prominence_m"])
            for _j, d in chosen[-2:]]


def measure_tube(points, triangles, edges, tube, stations=PROFILE_STATIONS,
                 guard=PROFILE_GUARD, min_prominence=MIN_PROMINENCE_FRACTION,
                 *, profile_mesh=None,
                 profile_radius_factor=PROFILE_RADIUS_FACTOR,
                 selection=SELECT_MOST_PROMINENT, absolute_prominence=None,
                 smooth_stations=PROFILE_SMOOTH_STATIONS,
                 joint_windows=None, joint_windows_source=None,
                 phalanx_template=None):
    """Tip, perimeter profile and the two interior joints of one tube.

    Three options exist because Lord Z's retopologised hand flattened
    creases its own sculpt carries -- Little's proximal crease is
    3.096 mm on the 1.93M-triangle source and 0.019 mm at 8k. They
    change nothing unless a caller asks for them.

    `profile_mesh` -- (points, triangles) of a DIFFERENT surface, in the
    same space and the same units, swept in place of this tube's own
    triangles. Only a cylinder about the tube's own axis is used, and
    each station takes the contour whose centroid is nearest the
    centroid of THIS tube's own vertices at that station, so a
    neighbouring digit caught by the cylinder cannot be read as this
    one. The anchor is the tube's vertices and not the axis because the
    axis is a straight chord and a finger bows off it. The tube, its
    vertices and its tip still come from the subject; only the perimeter
    curve is measured elsewhere.

    `absolute_prominence` -- a prominence floor in METRES, replacing
    `min_prominence` x the median perimeter. The relative floor lands at
    2.7-3.2 mm on these digits, inside a crease population that starts
    at 1.263 mm, while the source's own noise tops out at 0.253 mm.

    `smooth_stations` -- the width of a running median taken over the
    perimeter profile before minima are found; 1, the default, is no
    filter at all. It exists because the dense source's noise is not
    jitter: every digit on hand4-a grows a fingernail proud of the skin,
    the cutting plane catches it for a station or two, and the upward
    spike that makes invents a distal "crease" on all five digits. See
    `_running_median`.

    `selection` -- SELECT_MOST_PROMINENT takes the two deepest accepted
    minima and is the default, unchanged. SELECT_MOST_DISTAL takes the
    two furthest along the tube, which is PIP and DIP when a finger
    carries three creases and the deepest pair would otherwise mix
    schemes between fingers. Neither invents a minimum: both choose
    among ACCEPTED ones, and fewer than two still raises.

    `joint_windows` -- REPLACES `selection` with the crease signature
    Gary ruled for on 2026-09-13, and is the only option here that can
    refuse a digit that both of the others would happily answer. A
    mapping of joint name to a (t_lo, t_hi) station window, naming
    every crease this digit's model expects (FINGER_CREASES or
    THUMB_CREASES) in proximal-to-distal order. See `joint_signature`.
    `joint_windows_source` is REQUIRED alongside it -- a window table
    with no source is not source-bound, and these windows only mean
    anything against the mesh they were read off.
    """
    if selection not in SELECTIONS:
        raise ValueError("selection must be one of %s, got %r"
                         % (SELECTIONS, selection))
    if joint_windows is not None:
        check_windows_source(joint_windows_source)
    elif joint_windows_source is not None:
        raise ValueError("joint_windows_source was supplied without joint_windows")
    inside = np.zeros(int(points.shape[0]), dtype=bool)
    inside[tube.vertices] = True
    # --- tip: maximum geodesic from the junction ring's centroid plane
    tube_pts = points[tube.vertices]
    _u, _s, vt = np.linalg.svd(tube_pts - tube_pts.mean(axis=0), full_matrices=False)
    pca_axis = vt[0] if float((tube_pts.mean(axis=0) - tube.base) @ vt[0]) >= 0.0         else -vt[0]
    offsets = (points[tube.junction_ring] - tube.base) @ pca_axis
    geo = geodesic_from(tube.junction_ring, tube.vertices, points, edges,
                        source_offsets=offsets)
    geo = geo - float(geo.min())
    if not np.isfinite(geo).all():
        raise TubeError("tube %s: %d vertices unreachable from its junction ring"
                        % (tube.name or tube.seed_index, int((~np.isfinite(geo)).sum())))
    g_max = float(geo.max())
    if g_max <= 0.0:
        raise TubeError("tube %s has zero geodesic extent" % tube.seed_index)
    # A geodesic maximum on a tessellated tube is a near-tie between the
    # apex and the last ring (measured: 74.07 vs 73.92 mm on the synthetic
    # Index, decided by the bridge fans). Ties within TIP_TIE_FRACTION are
    # broken by Euclidean distance from the junction centroid; the tie
    # set's size is reported.
    near = np.nonzero(geo >= g_max * (1.0 - TIP_TIE_FRACTION))[0]
    reach = np.linalg.norm(points[tube.vertices[near]] - tube.base, axis=1)
    tip_local = int(near[int(np.argmax(reach))])
    tip_index = int(tube.vertices[tip_local])
    tip = points[tip_index]
    tie_set = int(len(near))
    euclid = np.linalg.norm(points[tube.vertices] - tip, axis=1)
    far = euclid > TIP_RUNNER_UP_FRACTION * g_max
    runner = float(geo[far].max()) if far.any() else 0.0
    tube.tip, tube.tip_index, tube.tip_geodesic_m = tip, tip_index, g_max
    tube.tip_confidence = max(0.0, min(1.0, 10.0 * (g_max - runner) / g_max))

    # --- perimeter profile along base -> tip -----------------------
    axis = unit(tip - tube.base)
    length = float(np.linalg.norm(tip - tube.base))
    if profile_mesh is None:
        sweep_points = points
        sweep_tris = triangles[inside[triangles].all(axis=1)]
        sweep_rule = "this tube's own triangles"
        nearest_contour = False
    else:
        sweep_points, sweep_tris, sweep_rule = _profile_cylinder(
            points, tube, axis, length, profile_mesh, profile_radius_factor)
        nearest_contour = True
    # WHICH loop is this digit, at each station? The plane cuts every
    # surface inside the crop cylinder, and on Lord Z's hand4-a source
    # two of the candidates are wrong in two different ways.
    #
    # The obvious rule -- the loop whose centroid is nearest the station
    # centre -- fails first because the axis is a straight base-to-tip
    # chord and a finger bows away from it, so past the bend the chord
    # is nearer a NEIGHBOURING digit than it is to this one. It fails
    # again, and worse, on a loop that is concentric with this digit:
    # the Middle carries an interior shell from t=0.777 to t=0.802 whose
    # centroid sits 1.10 mm from the digit's centre while the finger
    # wall's sits 1.97 mm away. Centroid-nearest took the inside of the
    # finger and reported a 54 mm perimeter collapse.
    #
    # So the loop is chosen by the only thing that actually identifies
    # it: this tube's OWN vertices, in a slab about the station. The
    # digit's cross-section passes THROUGH them (they are the same
    # surface, one retopologised); a neighbour's loop is a digit's width
    # away and an interior shell is a radius away. Distance from the
    # own vertices to the loop separates all three by an order of
    # magnitude where the centroids differ by under a millimetre.
    own = points[tube.vertices] - tube.base
    own_along = own @ axis
    half_band = PROFILE_ANCHOR_BAND * length
    anchored = 0
    profile = []
    for k in range(stations):
        s = length * (k + 0.5) / stations
        centre = tube.base + axis * s
        own_here = None
        if nearest_contour:
            band = np.abs(own_along - s) <= half_band
            if band.any():
                own_here = points[tube.vertices[band]]
                anchored += 1
        cs = contours_at(sweep_points, sweep_tris, centre, axis)
        if cs:
            if own_here is not None:
                row = min(cs, key=lambda c: _surface_gap(c, own_here))
            elif nearest_contour:
                row = min(cs, key=lambda c: float(
                    np.linalg.norm(c["centroid"] - centre)))
            else:
                row = cs[0]
            profile.append({"station_m": s, "perimeter_m": row["perimeter"],
                            "centroid": row["centroid"], "contours": len(cs)})
        else:
            profile.append({"station_m": s, "perimeter_m": None,
                            "centroid": None, "contours": 0})
    valid = 0
    while valid < len(profile) and profile[valid]["perimeter_m"] is not None:
        valid += 1
    perims = [row["perimeter_m"] for row in profile[:valid]]
    median = float(np.median(perims)) if perims else 0.0
    if absolute_prominence is None:
        floor = min_prominence * median
        floor_rule = ("%.0f%% of the median perimeter %.5f m"
                      % (100.0 * min_prominence, median))
    else:
        floor = float(absolute_prominence)
        floor_rule = "a caller-supplied absolute %.5f m" % floor
    width = int(smooth_stations)
    if width < 1 or width % 2 == 0:
        raise ValueError("smooth_stations must be an odd positive number of "
                         "stations, got %r" % (smooth_stations,))
    series = perims if width == 1 else _running_median(perims, width)
    candidates = [(i, v, p) for i, v, p in minima_with_prominence(series)
                  if guard <= i < valid - guard]
    if width > 1:
        candidates = _collapse_plateaus(candidates, series)
    accepted = [c for c in candidates if c[2] >= floor]
    tube.profile = {
        "axis": axis.tolist(), "length_m": length, "stations": stations,
        "valid_stations": valid, "median_perimeter_m": median,
        "prominence_floor_m": floor, "prominence_rule": floor_rule,
        "profile_source": sweep_rule, "selection": selection,
        "anchored_stations": anchored, "smooth_stations": width,
        "smoothed_m": None if width == 1 else series,
        "perimeter_m": [row["perimeter_m"] for row in profile],
        "contours": [row["contours"] for row in profile],
        "minima": [{"station_index": i, "perimeter_m": v, "prominence_m": p,
                    "accepted": p >= floor} for i, v, p in candidates],
        "tip_geodesic_m": g_max, "tip_runner_up_geodesic_m": runner,
        "tip_tie_set": tie_set, "tip_geodesic_at_choice_m": float(geo[tip_local]),
        "joint_windows_source": joint_windows_source,
    }
    if phalanx_template is not None:
        # Gary's RIG-AUTHORITY AMENDMENT item 8: the strict census stays
        # as EVIDENCE and stops being a prerequisite. The signature is
        # still computed when windows were supplied, its verdict is
        # recorded either way, and it no longer decides whether this
        # digit gets a rig.
        if joint_windows is not None:
            try:
                joint_signature(tube, joint_windows, accepted, stations,
                                floor, floor_rule, source=joint_windows_source)
            except JointMinimaError as exc:
                census = dict(exc.measurement)
                census.pop("profile", None)
                tube.profile["crease_census"] = {
                    "verdict": "REFUSED", "message": str(exc),
                    "detail": census,
                    "rule": "kept as evidence; not a prerequisite for the rig"}
            else:
                tube.profile["crease_census"] = {
                    "verdict": "CLASSIFIED", "signature": tube.signature,
                    "rule": "kept as evidence; not a prerequisite for the rig"}
        return _fit_phalanx_chain(tube, points, profile, accepted, stations,
                                  length, phalanx_template, floor)
    if joint_windows is not None:
        # the ruling's gate: a complete, ordered, source-bound signature
        # or a raise. `selection` does not apply -- it chooses between
        # two minima, and this decides whether two may be chosen at all.
        chosen = joint_signature(tube, joint_windows, accepted, stations,
                                 floor, floor_rule,
                                 source=joint_windows_source)
        return _place_interior(tube, profile, chosen, floor)
    if len(accepted) < 2:
        raise JointMinimaError(
            "tube %s: %d interior perimeter minimum(a) of prominence >= %.5f m "
            "(%s); two are required for the interior joints and no fraction of "
            "the length may stand in"
            % (tube.name or tube.seed_index, len(accepted), floor, floor_rule),
            {"tube": tube.name or tube.seed_index, "profile": tube.profile})
    if selection == SELECT_MOST_DISTAL:
        chosen = sorted(accepted, key=lambda c: c[0])[-2:]
    else:
        accepted.sort(key=lambda c: -c[2])
        chosen = sorted(accepted[:2], key=lambda c: c[0])
    return _place_interior(tube, profile, chosen, floor)


def _station_confidence(prominence, floor):
    if not floor > 0.0:
        return 0.0
    return max(0.0, min(1.0, float(prominence) / (2.0 * float(floor))))


def _fit_phalanx_chain(tube, points, profile, accepted, stations, length,
                       template, floor):
    """This digit's complete four-joint chain, fitted to this digit alone.

    The template supplies a FRACTION and never a coordinate: every
    position here is either the junction ring centroid, the centroid of
    a measured cross-section station, or the measured tip. Nothing is
    copied from another digit or from the other hand (amendment item 5),
    and each row records whether it was crease-supported or
    template-fitted (item 7).
    """
    axis = np.asarray(tube.profile["axis"], dtype=np.float64)
    radii = phalanx.radius_series(points, tube.vertices, tube.base, axis,
                                  stations, length)
    fitted, summary = phalanx.fit_digit_chain(
        tube.name, accepted, radii, stations, length, template)
    tube.profile["own_radius_m"] = radii
    rows = []
    for entry in fitted:
        detail = {"rule": entry["rule"]}
        if entry["source"] == "base":
            position = tube.base
            confidence = tube.base_confidence
            detail["ring_vertices"] = int(len(tube.junction_ring))
            detail["junction_radius_m"] = tube.junction_radius_m
        elif entry["source"] == "tip":
            position = tube.tip
            confidence = tube.tip_confidence
            detail["geodesic_m"] = tube.tip_geodesic_m
            detail["vertex_index"] = tube.tip_index
        elif entry["provenance"] == "MEASURED":
            i = int(entry["station_index"])
            position = np.asarray(profile[i]["centroid"])
            confidence = _station_confidence(entry["prominence_m"], floor)
            detail.update({"station_index": i,
                           "station_m": profile[i]["station_m"],
                           "perimeter_m": entry["perimeter_m"],
                           "prominence_m": entry["prominence_m"]})
        else:
            i = phalanx.nearest_station(profile, entry["station_m"])
            position = np.asarray(profile[i]["centroid"])
            confidence = DERIVED_CONFIDENCE
            detail.update({
                "station_index": i, "station_m": profile[i]["station_m"],
                "template_station_m": entry["station_m"],
                "snapped_by": "the template chooses a DISTANCE; the joint sits "
                              "on the nearest measured cross-section centroid, "
                              "never at a synthesised coordinate"})
            detail["derived_from"] = entry["derived_from"]
        rows.append({"joint": entry["joint"], "position": np.asarray(position),
                     "confidence": float(confidence),
                     "provenance": entry["provenance"],
                     "derived_from": entry.get("derived_from"),
                     "detail": detail})
    tube.chain = rows
    tube.chain_summary = summary
    return tube


def _place_interior(tube, profile, chosen, floor):
    """The two interior joints, from two ALREADY-CHOSEN accepted minima."""
    tube.interior = []
    for i, v, p in chosen:
        confidence = max(0.0, min(1.0, p / (2.0 * floor))) if floor > 0.0 else 0.0
        tube.interior.append((np.asarray(profile[i]["centroid"]), confidence,
                              {"station_index": i, "station_m": profile[i]["station_m"],
                               "perimeter_m": v, "prominence_m": p}))
    return tube


def _distal_interior_station_m(tube):
    """Where the distal segment starts: DIP on a finger, IP on the thumb.

    The four-joint chain names that joint at index 2 whether or not a
    crease supported it, so the pad is the same patch of surface under
    either reading.
    """
    if tube.chain:
        return float(tube.chain[2]["detail"]["station_m"])
    return tube.interior[1][2]["station_m"]


def pad_of(points, tube, frame_normal):
    """Palmar patch of the distal segment: mean position and outward normal."""
    axis = np.asarray(tube.profile["axis"])
    start = _distal_interior_station_m(tube)
    rel = points[tube.vertices] - tube.base
    station = rel @ axis
    pad_normal = frame_normal - axis * float(frame_normal @ axis)
    pad_normal = unit(pad_normal)
    lateral = rel - np.outer(station, axis)
    palmar = (lateral @ pad_normal) > 0.0
    distal = station >= start
    keep = tube.vertices[distal & palmar]
    if len(keep) < 3:
        raise TubeError("tube %s: %d palmar distal vertices, no pad"
                        % (tube.name, len(keep)))
    position = points[keep].mean(axis=0)
    outward = lateral[distal & palmar].mean(axis=0)
    return position, unit(outward), int(len(keep))


# ---------------------------------------------------------------- record
def _interior_rule(tube, k):
    """What an interior joint's position actually came from.

    Without a signature this is the pre-ruling wording, unchanged, and
    it says only WHERE on the profile the minimum sat. With one it
    names the joint the crease was CLASSIFIED as, because the whole
    point of the ruling is that those are different claims.
    """
    if not tube.signature:
        return "perimeter minimum (%s)" % ("proximal" if k == 0 else "distal")
    joint = tube.signature["interior_joints"][k]
    return ("perimeter minimum classified %s by the complete ordered "
            "source-bound signature %s"
            % (joint, "/".join(tube.signature["expected"])))


def _signature_detail(tube):
    if not tube.signature:
        return {}
    return {"joint_signature": tube.signature}


def _joint_row(side, digit, joint, position, confidence, digest, detail,
               provenance="MEASURED", derived_from=None):
    """One joint row. DERIVED rows do NOT cite the digest as their source.

    `source_mesh_sha256` is the claim "this position was measured on
    that mesh", and the contract holds MEASURED rows to it exactly. A
    template-fitted joint was fitted BETWEEN measurements on that mesh
    and is not one, so it records `fitted_on_mesh_sha256` and its whole
    `derived_from` block instead, and no reader can mistake the two.
    """
    row = {"id": f"{side}.digit.{digit}.{joint}", "kind": "digit_joint",
           "digit": digit, "joint": joint,
           "position_m": [float(c) for c in position],
           "provenance": provenance, "confidence": float(confidence),
           "measurement": detail}
    if provenance == "MEASURED":
        row["source_mesh_sha256"] = digest
    else:
        row["fitted_on_mesh_sha256"] = digest
        row["derived_from"] = derived_from
    return row


def produce_side(points, triangles, edges, frame, wrist_ring, *, side,
                 mesh_sha256, wrist_source_kind, unit_to_m=1.0,
                 sweep_radii=SWEEP_RADII, profile_mesh=None,
                 profile_radius_factor=PROFILE_RADIUS_FACTOR,
                 profile_stations=PROFILE_STATIONS,
                 selection=SELECT_MOST_PROMINENT, absolute_prominence=None,
                 smooth_stations=PROFILE_SMOOTH_STATIONS,
                 joint_windows=None, joint_windows_source=None,
                 phalanx_template=None):
    """One side's landmark block from its OWN mesh. Raises, never guesses.

    points/triangles/edges: the mesh carrying the hand (edges may be
    None and are then derived from the triangles). `frame` is a
    PalmFrame in mesh units; `wrist_ring` the vertex indices of the
    attachment ring; only vertices at or distal of that ring's station
    along the palm axis are the hand. `unit_to_m` scales mesh units to
    metres (hand4-a: 0.145493 m per unit, palmnormal.py:289-291).

    The six measurement options are passed through to `measure_tube`
    unchanged and default to today's behaviour exactly. `profile_mesh`
    is a (points, triangles) pair in the SAME space and the same mesh
    units as `points`; it is scaled by `unit_to_m` here alongside the
    subject, so a caller supplies both in one system and neither is
    silently in metres while the other is not. `absolute_prominence` is
    already in metres, because it is a floor on a measured perimeter and
    not a mesh coordinate.

    `joint_windows` is PER DIGIT: a mapping of digit name to that
    digit's window table, and it must name every digit in DIGITS, so
    the gate cannot be applied to four digits and quietly skipped on
    the fifth. `joint_windows_source` is required alongside it and is
    recorded on every joint row the signature produces.

    `phalanx_template` is a `phalanx.Template`, loaded from its own
    committed evidence file by `phalanx.load_template`. With one, each
    digit gets its complete four-joint chain fitted from its OWN
    measurement: the creases it carries supply the joints they support,
    and a joint the surface carries no crease for is placed by the
    declared template between that digit's own anchor and its own pulp
    end. It also demotes `joint_windows` from a gate to a recorded
    census (Gary's RIG-AUTHORITY AMENDMENT, item 8), which is the only
    way any option here changes what another option does -- so supplying
    it is a deliberate act and the default is still None.
    """
    if side not in SIDES:
        raise ValueError("side must be one of %s, got %r" % (SIDES, side))
    if wrist_source_kind not in WRIST_SOURCE_KINDS:
        raise ValueError("wrist_source_kind must be one of %s" % (WRIST_SOURCE_KINDS,))
    if not isinstance(mesh_sha256, str) or not SHA256_RE.match(mesh_sha256):
        raise SubjectDigestError("mesh_sha256 must be a 64-char lowercase sha256")
    if joint_windows is not None:
        check_windows_source(joint_windows_source)
        if not isinstance(joint_windows, dict) \
                or set(joint_windows) != set(DIGITS):
            raise ValueError(
                "joint_windows must name every digit %r; got %r. A gate applied "
                "to four digits and skipped on the fifth is not a gate."
                % (list(DIGITS), sorted(joint_windows)
                   if isinstance(joint_windows, dict) else joint_windows))
        for _d in DIGITS:
            _expected, _base = crease_model(_d)
            validate_joint_windows(joint_windows[_d], _expected)
    if selection not in SELECTIONS:
        raise ValueError("selection must be one of %s, got %r"
                         % (SELECTIONS, selection))
    points = np.asarray(points, dtype=np.float64) * float(unit_to_m)
    triangles = np.asarray(triangles, dtype=np.int64)
    if profile_mesh is not None:
        pm_points, pm_tris = profile_mesh
        profile_mesh = (np.asarray(pm_points, dtype=np.float64) * float(unit_to_m),
                        np.asarray(pm_tris, dtype=np.int64))
    edges = edges_from_triangles(triangles) if edges is None \
        else np.asarray(edges, dtype=np.int64)
    n = int(points.shape[0])
    origin, axis, normal, across = frame.arrays()
    origin = origin * float(unit_to_m)
    wrist_ring = np.asarray(wrist_ring, dtype=np.int64)
    if len(wrist_ring) < MIN_JUNCTION_RING:
        raise TubeError("wrist ring has %d vertices" % len(wrist_ring))
    station = (points - origin) @ axis
    wrist_station = float(station[wrist_ring].min())
    hand_sel = np.nonzero(station >= wrist_station - 1e-9)[0]
    if len(hand_sel) < 50:
        raise TubeError("only %d vertices distal of the wrist ring" % len(hand_sel))
    distance = np.linalg.norm(points[hand_sel] - origin, axis=1)
    reach = float(distance.max())
    radii = [reach * (k + 0.5) / sweep_radii for k in range(sweep_radii)]
    shard_floor = max(SHARD_FLOOR_VERTICES, int(SHARD_FLOOR_FRACTION * len(hand_sel)))

    curve = lobe_curve(points, edges, hand_sel, origin, radii, shard_floor)
    i_lo, run = five_digit_run(curve)
    tubes = grow_tubes(points, edges, hand_sel, origin, curve, i_lo)
    thumb, election = elect_thumb(tubes, origin, axis)
    order, ordering = order_fingers(tubes, thumb, origin, across)
    names = {thumb: "Thumb"}
    for name, k in zip(FINGERS, order):
        names[k] = name
    for k, tube in enumerate(tubes):
        tube.name = names[k]
        measure_tube(points, triangles, edges, tube,
                     stations=profile_stations, profile_mesh=profile_mesh,
                     profile_radius_factor=profile_radius_factor,
                     selection=selection,
                     absolute_prominence=absolute_prominence,
                     smooth_stations=smooth_stations,
                     joint_windows=None if joint_windows is None
                     else joint_windows[tube.name],
                     joint_windows_source=None if joint_windows is None
                     else joint_windows_source,
                     phalanx_template=phalanx_template)
    by_name = {t.name: t for t in tubes}

    rows = []
    for digit in DIGITS:
        tube = by_name[digit]
        if tube.chain:
            for entry in tube.chain:
                rows.append(_joint_row(
                    side, digit, entry["joint"], entry["position"],
                    entry["confidence"], mesh_sha256, entry["detail"],
                    provenance=entry["provenance"],
                    derived_from=entry["derived_from"]))
            continue
        joints = THUMB_JOINTS if digit == "Thumb" else FINGER_JOINTS
        details = [
            {"rule": "junction ring centroid", "ring_vertices": int(len(tube.junction_ring)),
             "junction_radius_m": tube.junction_radius_m},
            {"rule": _interior_rule(tube, 0), **tube.interior[0][2],
             **_signature_detail(tube)},
            {"rule": _interior_rule(tube, 1), **tube.interior[1][2],
             **_signature_detail(tube)},
            {"rule": "maximum geodesic from the junction ring",
             "geodesic_m": tube.tip_geodesic_m, "vertex_index": tube.tip_index},
        ]
        for joint, position, confidence, detail in zip(
                joints, tube.joints, tube.confidences, details):
            rows.append(_joint_row(side, digit, joint, position, confidence,
                                   mesh_sha256, detail))

    # --- surfaces (DERIVED by rule) ---------------------------------
    wrist_centroid = points[wrist_ring].mean(axis=0)
    finger_bases = np.asarray([by_name[f].base for f in FINGERS])
    palm_target = np.vstack([finger_bases, wrist_centroid[None, :]]).mean(axis=0)
    thenar_target = 0.5 * (by_name["Thumb"].base + palm_target)
    hypothenar_target = 0.5 * (by_name["Little"].base + wrist_centroid)
    surfaces = []
    for name, target in (("palm", palm_target), ("thenar", thenar_target),
                         ("hypothenar", hypothenar_target)):
        hit = _ray_hit(points, hand_sel, target, normal)
        surfaces.append({"id": f"{side}.surface.{name}", "kind": "surface",
                         "surface": name, "position_m": points[hit].tolist(),
                         "provenance": "DERIVED", "confidence": DERIVED_CONFIDENCE,
                         "derived_from": "palmar ray from the mean of measured "
                                         "landmarks; a region is not a point",
                         "vertex_index": int(hit)})
    for a, b, name in WEBS:
        mid = 0.5 * (by_name[a].base + by_name[b].base)
        hit = int(hand_sel[int(np.argmin(np.linalg.norm(points[hand_sel] - mid, axis=1)))])
        surfaces.append({"id": f"{side}.surface.{name}", "kind": "surface",
                         "surface": name, "position_m": points[hit].tolist(),
                         "provenance": "DERIVED", "confidence": DERIVED_CONFIDENCE,
                         "derived_from": f"nearest surface vertex to the midpoint "
                                         f"of the {a} and {b} junction centroids",
                         "vertex_index": hit})
    for digit in DIGITS:
        position, contact, count = pad_of(points, by_name[digit], normal)
        surfaces.append({"id": f"{side}.surface.pad_{digit.lower()}",
                         "kind": "surface", "surface": f"pad_{digit.lower()}",
                         "position_m": position.tolist(),
                         "contact_normal": contact.tolist(),
                         "provenance": "MEASURED", "confidence": 0.6,
                         "source_mesh_sha256": mesh_sha256,
                         "measurement": {"rule": "mean of the palmar-side tube "
                                                 "vertices distal of the distal "
                                                 "perimeter minimum",
                                         "vertices": count}})
    wrist_row = {"id": f"{side}.wrist.attachment_ring", "kind": "wrist_interface",
                 "source_kind": wrist_source_kind,
                 "anatomical_provenance": wrist_source_kind == "ANATOMY",
                 "position_m": wrist_centroid.tolist(),
                 "provenance": "MEASURED", "confidence": 1.0,
                 "source_mesh_sha256": mesh_sha256,
                 "measurement": {"rule": "centroid of the given ring",
                                 "ring_vertices": int(len(wrist_ring))}}

    extraction = {
        "unit_to_m": float(unit_to_m),
        "measurement_options": {
            "profile_stations": int(profile_stations),
            "profile_mesh_supplied": profile_mesh is not None,
            "profile_radius_factor": float(profile_radius_factor),
            "selection": selection,
            "absolute_prominence_m": (None if absolute_prominence is None
                                      else float(absolute_prominence)),
            "smooth_stations": int(smooth_stations),
            "joint_windows": (None if joint_windows is None else
                              {d: {j: [float(w[0]), float(w[1])]
                                   for j, w in joint_windows[d].items()}
                               for d in DIGITS}),
            "joint_windows_source": joint_windows_source,
            "phalanx_template": (None if phalanx_template is None else {
                "template_id": phalanx_template.template_id,
                "pulp_fraction": phalanx_template.pulp_fraction,
                "min_span_fraction": phalanx_template.min_span_fraction,
                "interior_fraction": dict(phalanx_template.interior),
                "little_two_joints": list(phalanx_template.two_joint),
                "reference": phalanx_template.reference_citation,
                "declared_on": phalanx_template.subject}),
            "crease_census_is_a_prerequisite": joint_windows is not None
            and phalanx_template is None,
        },
        "hand_vertices": int(len(hand_sel)),
        "wrist_station_m": wrist_station,
        "shard_floor_vertices": shard_floor,
        "lobe_curve": [{k: v for k, v in row.items() if k != "big"} for row in curve],
        "five_lobe_run": {"start_index": i_lo, "length": run,
                          "radius_m": curve[i_lo]["radius_m"]},
        "thumb_election": {**election, "winner_name": "Thumb"},
        "finger_order": {**ordering, "names": {int(k): v for k, v in names.items()}},
        "tubes": {t.name: {"vertices": int(len(t.vertices)),
                           "junction_radius_m": t.junction_radius_m,
                           "junction_ring_vertices": int(len(t.junction_ring)),
                           "chain": t.chain_summary,
                           "profile": {k: v for k, v in t.profile.items()
                                       if k != "axis"}} for t in tubes},
    }
    return {"side": side,
            "palm_frame": {"origin_m": origin.tolist(), "axis": axis.tolist(),
                           "normal_palmar": normal.tolist(), "across": across.tolist()},
            "landmarks": rows + surfaces + [wrist_row],
            "extraction": extraction}


def produce_record(sides, *, mesh_sha256):
    """Assemble the bilateral record. `sides` maps side -> produce_side()."""
    if not isinstance(mesh_sha256, str) or not SHA256_RE.match(mesh_sha256):
        raise SubjectDigestError("mesh_sha256 must be a 64-char lowercase sha256")
    record = {"schema": RECORD_SCHEMA,
              "subject": {"mesh_sha256": mesh_sha256},
              "mirrored": False,
              "bilateral_requirement": True,
              "sides": {}}
    for side, block in sides.items():
        if side not in SIDES or block.get("side") != side:
            raise ValueError("side block %r is not for side %r" % (block.get("side"), side))
        for row in block["landmarks"]:
            cited = row.get("source_mesh_sha256")
            if row.get("provenance") == "MEASURED" and cited != mesh_sha256:
                raise SubjectDigestError(
                    "%s cites digest %s but the subject is %s: the sides were "
                    "not measured on this subject" % (row["id"], cited, mesh_sha256),
                    {"landmark": row["id"]})
        record["sides"][side] = {k: v for k, v in block.items() if k != "side"}
    if all(s in record["sides"] for s in SIDES):
        record["symmetry_report"] = symmetry_report(record)
    return record


def symmetry_report(record):
    """|Left - mirror(Right)| per digit joint, REPORTED and never used.

    Mirror flips x, the contract's +character-left axis
    (contracts/hand-landmarks/zyvrax-hand-5.json#/frame/axes;
    lb_rig/skeleton.py:33-36 does the same).
    """
    def joints(side):
        return {row["id"].split(".", 1)[1]: np.asarray(row["position_m"])
                for row in record["sides"][side]["landmarks"]
                if row["kind"] == "digit_joint"}
    left, right = joints("Left"), joints("Right")
    rows = {}
    for key in sorted(left):
        if key not in right:
            continue
        flipped = right[key].copy()
        flipped[0] = -flipped[0]
        rows[key] = float(np.linalg.norm(left[key] - flipped))
    return {"rule": "|Left - mirror_x(Right)| per digit joint, metres; "
                    "informational only, never applied",
            "residual_m": rows,
            "max_residual_m": max(rows.values()) if rows else None}
