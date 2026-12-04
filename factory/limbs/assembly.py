"""Elbow-to-fingertip assembly census: sections, composition, corroborated landmarks.

WHAT THIS ANSWERS. A cuff, a wrist and a hand assembled from separate
sources can each be right and still be wrong TOGETHER: the cuff border
can sit where the cuff was, the hand where the hand was, and the skin
between them belong to neither. To find the earliest divergence between
a source, a pre-attachment body and two candidates, every subject has to
be walked along ONE axis in ONE frame with the SAME instrument, and the
landmarks that define the relationship -- cuff borders, anatomical wrist,
hand root, attachment seam -- have to be LOCATED on each one from more
than one cue. A landmark elected from one cue is a guess with a name.

THE WALK. The caller supplies the frame (`af-assembly-frame/1`): the
reference rig's forearm axis (LowerArm head -> Hand head) and, when a
hand exists, the MCP heads that give the palm frame, all as points
already mapped into the subject's own coordinates. Station 0 is the
elbow; stations run distal in fixed steps; past the hand head the walk
follows the palm frame's axis (`frames.from_hand_registration`) to the
fingertip extent. At every station the mesh is cut with
`sections.plane_cut_faces` and judged by `sections.select_section`; the
ring is the one that ENCLOSES the axis point, exactly as elsewhere. Two
nested enclosing rings (a garment shell over skin, or a separate cuff
object) make the station INVALID as a section, and the OUTER ring is
then measured and reported as the ENVELOPE with `nested` set, because
that is what the eye sees and the report must say which it is.

COMPOSITION. Each ring edge lies in exactly one triangle, so per-face
labels -- material slot name, dominant vertex group, object -- are
carried onto the ring exactly. Fractions are of the ring's own edges
(crossings) and of its own length. "Garment" and "skin" are ROLES the
caller assigns to slot names; nothing here knows which slot is which.

LANDMARKS ARE ELECTED, NOT READ. Each landmark gathers independent
CUES (a material boundary, a signed radius ridge, a declared band, a
skin-only minimum, a vertex-group boundary, a recorded seam loop, a rig
head). A landmark is ELECTED only where at least two cues agree within
the tolerance AND at least one of them is MEASURED on the mesh; a rig
head or a frame origin is `declared` and can corroborate but never
elect alone. One cue is reported as SINGLE_CUE with its station, never
promoted. Disagreeing cues are listed beside the agreeing ones.

COMPARE. `compare(a, b)` puts two censuses of the same frame side by
side: per landmark the station delta, per station the radius and area
delta, each station classified CUFF_GEOMETRY / SKIN / HAND / SEAM /
UNCLASSIFIED from the rings' own composition -- with the standing note
that a reference station whose ring carries garment is NOT a skin
target: the difference there is cuff construction, not skin to inflate.

No Blender, no product, no build path, no millimetre constant: the step
and every tolerance arrive from the caller and are recorded.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import sections
from .frames import FrameError, SegmentFrame, from_hand_registration

SCHEMA = "af-arm-assembly-census/1"
FRAME_SCHEMA = "af-assembly-frame/1"
COMPARE_SCHEMA = "af-arm-assembly-compare/1"

FOREARM = "forearm"
HAND = "hand"

#: cue kinds
MEASURED = "measured"      # read off this subject's mesh
DECLARED = "declared"      # a rig head, a frame origin, a recorded loop, a known band

#: landmark statuses
ELECTED = "ELECTED"
SINGLE_CUE = "SINGLE_CUE"
NO_CUE = "NO_CUE"
DISAGREE = "DISAGREE"
DECLARED_ONLY = "DECLARED_ONLY"

#: compare classes
CUFF_GEOMETRY = "CUFF_GEOMETRY"
SKIN = "SKIN"
HAND_CLASS = "HAND"
SEAM = "SEAM"
UNCLASSIFIED = "UNCLASSIFIED"

#: A ring is "of" a role when that role holds at least this fraction of
#: its length. Half: a majority, so a ring is never two roles at once.
MAJORITY = 0.5

#: A ring counts as skin-ONLY (for the anatomical-wrist minimum) when
#: garment holds none of it. Zero, not "nearly none": a station whose
#: ring includes any garment is not a skin section.
NONE_OF_IT = 0.0

LANDMARKS = ("cuff_proximal_border", "cuff_distal_border", "anatomical_wrist",
             "hand_root", "attachment_seam")

NOT_MEASURED_HERE = (
    "cuff texture placement: a geometry census carries no colour; the "
    "junction census's colour channel or a matched textured render is the "
    "instrument for it",
    "connecting-skin PROVENANCE (source-preserved vs reconstructed): needs "
    "the per-vertex provenance labels the separation contract requires; "
    "this census reports the connecting skin's SHAPE only",
)


class AssemblyError(ValueError):
    pass


# --------------------------------------------------------------------------
# frame
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class AssemblyFrame:
    """The walk's frames, in the census units.

    `forearm`: origin = elbow, axis -> hand head. `hand`: origin = hand
    head, axis -> MCP centroid (None without MCP heads; the walk then
    continues along the forearm axis and says so). `end` is the last
    station to cut; `declared` holds the stations the caller's points
    imply (hand head, MCP row, a hand source's own wrist, a seam, known
    bands), each with the provenance string it came with.
    """
    side: str
    forearm: SegmentFrame
    hand: SegmentFrame | None
    end: float
    declared: dict = field(default_factory=dict)
    notes: dict = field(default_factory=dict)

    @property
    def hand_head(self) -> float:
        return float(self.forearm.length)

    def frame_at(self, station: float):
        """(segment name, SegmentFrame, fraction) for a station distance."""
        if station <= self.forearm.length or self.hand is None:
            return FOREARM, self.forearm, station / self.forearm.length
        s = station - self.forearm.length
        return HAND, self.hand, s / self.hand.length

    def station_of(self, point) -> float:
        """Station of a 3D point: forearm projection while it lands on the
        forearm span, else hand-head + projection on the palm axis."""
        p = np.asarray(point, dtype=np.float64)
        s = float(np.dot(p - self.forearm.origin, self.forearm.axis))
        if s <= self.forearm.length or self.hand is None:
            return s
        return self.forearm.length + float(np.dot(p - self.hand.origin, self.hand.axis))

    def to_json(self) -> dict:
        return {"side": self.side, "forearm": self.forearm.to_json(),
                "hand": self.hand.to_json() if self.hand is not None else None,
                "end": self.end, "declared": self.declared, "notes": self.notes}


def _unit(v, what):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise AssemblyError(f"{what} has zero length")
    return v / n


def frame_from_doc(doc: dict, scale: float = 1.0, end: float | None = None) -> AssemblyFrame:
    """Build the walk's frames from an `af-assembly-frame/1` dict.

    Required: `side`, `lower_arm_head`, `hand_head`. Optional:
    `flexion_hint` (a direction; the forearm's width axis is its
    perpendicular projection -- recorded as a hint, it orients width
    against depth and nothing else), `mcp_heads` {digit: xyz} for the
    palm frame, `fingertip` (end of the walk), `hand_source_wrist` (the
    hand source's own wrist, mapped in), `seam` {origin, normal},
    `known_bands` [{name, from_point|from_station, to_point|to_station,
    provenance}]. Points are multiplied by `scale` (the driver's unit
    conversion). `end` overrides the fingertip as the last station.
    """
    if doc.get("schema") != FRAME_SCHEMA:
        raise AssemblyError(f"frame doc is not {FRAME_SCHEMA}: {doc.get('schema')!r}")
    side = str(doc["side"])
    P = lambda k: np.asarray(doc[k], dtype=np.float64) * scale  # noqa: E731
    elbow, hand_head = P("lower_arm_head"), P("hand_head")
    axis = hand_head - elbow
    length = float(np.linalg.norm(axis))
    if length < 1e-12:
        raise AssemblyError("lower_arm_head and hand_head coincide")
    axis /= length
    hint = np.asarray(doc.get("flexion_hint", [0.0, 0.0, 1.0]), dtype=np.float64)
    flex = hint - axis * float(np.dot(hint, axis))
    if np.linalg.norm(flex) < 1e-6:
        raise AssemblyError("flexion_hint is parallel to the forearm axis")
    flex = _unit(flex, "flexion hint")
    forearm = SegmentFrame(FOREARM, side, elbow, axis, flex, np.cross(axis, flex),
                           length, "assembly_flexion_hint",
                           {"hint": hint.tolist(),
                            "meaning": "orients width against depth only; "
                                       "area and eq_radius do not depend on it"})
    declared = {"hand_head": {"station": length, "kind": DECLARED,
                              "provenance": doc.get("provenance", {}).get(
                                  "hand_head", "caller frame: reference rig Hand head")}}
    notes = {}
    hand = None
    if doc.get("mcp_heads"):
        mcp = {k: (np.asarray(v, dtype=np.float64) * scale).tolist()
               for k, v in doc["mcp_heads"].items()}
        try:
            hand = from_hand_registration(side, hand_head, mcp, HAND)
        except FrameError as e:
            raise AssemblyError(f"palm frame refused: {e}") from e
        declared["mcp_row"] = {"station": length + float(hand.length), "kind": DECLARED,
                               "provenance": doc.get("provenance", {}).get(
                                   "mcp_heads", "caller frame: MCP heads")}
    else:
        notes["no_palm_frame"] = ("no mcp_heads: stations past the hand head continue "
                                  "along the forearm axis; no hand-root cue from a row")
    af = AssemblyFrame(side, forearm, hand, 0.0, declared, notes)

    if doc.get("hand_source_wrist") is not None:
        declared["hand_source_wrist"] = {
            "station": af.station_of(P("hand_source_wrist")), "kind": DECLARED,
            "provenance": doc.get("provenance", {}).get(
                "hand_source_wrist", "caller frame: the hand source's own wrist, mapped in")}
    if doc.get("seam") is not None:
        s = doc["seam"]
        declared["seam"] = {"station": af.station_of(np.asarray(s["origin"]) * scale),
                            "kind": DECLARED,
                            "provenance": s.get("provenance", "caller frame: seam origin")}
    bands = []
    for b in doc.get("known_bands", []) or []:
        row = {"name": b["name"], "provenance": b.get("provenance", "caller frame"),
               "kind": DECLARED}
        for end_ in ("from", "to"):
            if b.get(end_ + "_point") is not None:
                row[end_] = af.station_of(np.asarray(b[end_ + "_point"]) * scale)
            elif b.get(end_ + "_station") is not None:
                row[end_] = float(b[end_ + "_station"]) * scale
            else:
                raise AssemblyError(f"known band {b['name']!r} lacks {end_}_point/_station")
        bands.append(row)
    declared["known_bands"] = bands

    if end is not None:
        last = float(end)
        notes["end_source"] = "caller"
    elif doc.get("fingertip") is not None:
        last = af.station_of(P("fingertip"))
        notes["end_source"] = "frame fingertip point"
    else:
        last = length
        notes["end_source"] = ("hand head: no fingertip and no end given; the "
                               "driver may extend it from the mesh extent")
    return AssemblyFrame(side, forearm, hand, last, declared, notes)


def extent_along(af: AssemblyFrame, vertices, reach: float) -> float:
    """Furthest station of any vertex within `reach` of the walk axis --
    the fingertip extent when the caller gave none. `reach` is the
    driver's, recorded by it."""
    V = np.asarray(vertices, dtype=np.float64)
    best = af.hand_head
    for name, fr in ((FOREARM, af.forearm), (HAND, af.hand)):
        if fr is None:
            continue
        rel = V - fr.origin
        along = rel @ fr.axis
        radial = np.linalg.norm(rel - np.outer(along, fr.axis), axis=1)
        keep = (radial <= reach) & (along >= 0.0)
        if keep.any():
            s = float(along[keep].max())
            if name == HAND:
                s += af.hand_head
            best = max(best, s)
    return best


# --------------------------------------------------------------------------
# the walk
# --------------------------------------------------------------------------

def _fractions(labels, lengths):
    """{label: (edge fraction, length fraction)} over one ring."""
    labels = np.asarray(labels)
    n = len(labels)
    total = float(lengths.sum())
    out = {}
    for lab in sorted(set(labels.tolist())):
        m = labels == lab
        out[str(lab)] = {"by_crossings": round(float(m.sum()) / n, 4),
                         "by_length": round(float(lengths[m].sum()) / total, 4)
                         if total > 0 else 0.0}
    return out


def _measure_station(V, F, fr: SegmentFrame, fraction: float, station: float,
                     segment: str, labels: dict, min_crossings: int, eps: float) -> dict:
    axis_point = fr.station_point(fraction)
    rings, opens, coplanar, ring_faces, _ = sections.plane_cut_faces(
        V, F, axis_point, fr.axis, eps)
    sec = sections.select_section(rings, opens, fr, axis_point, fraction,
                                  min_crossings, coplanar)
    row = {"station": round(float(station), 4), "segment": segment,
           "section": sec.to_json(), "envelope": None, "nested": 0,
           "envelope_note": None, "composition": None, "all_rings": None}
    # which ring is the envelope: the single enclosing ring, or the OUTER
    # of several nested ones (largest area), reported as such
    enclosing = []
    for r, rf in zip(rings, ring_faces):
        if len(r) < 3:
            continue
        xy = sections._plane_coords(r, fr, axis_point)
        if sections._point_in_polygon(xy, 0.0, 0.0):
            enclosing.append((r, rf, sections.measure_ring(r, fr, axis_point)))
    if rings:
        row["all_rings"] = {"count": len(rings),
                            "area_sum": round(float(sum(
                                sections.measure_ring(r, fr, axis_point).area
                                for r in rings if len(r) >= 3)), 4),
                            "note": "every closed ring at the station, enclosing or not; "
                                    "a digit station has several and none enclosing"}
    if not enclosing:
        return row
    enclosing.sort(key=lambda t: -t[2].area)
    ring, rf, meas = enclosing[0]
    row["nested"] = len(enclosing) - 1
    if len(enclosing) > 1:
        row["envelope_note"] = ("%d enclosing rings: the OUTER one is measured as the "
                                "envelope; the station is INVALID as a single section "
                                "(%s)" % (len(enclosing), sections.MULTIPLE_ENCLOSING_RINGS))
        row["envelope"] = meas.to_json()
        row["envelope_ring_xy"] = [[round(float(x), 3), round(float(y), 3)] for x, y in
                                   sections._plane_coords(ring, fr, axis_point)]
    else:
        row["envelope"] = meas.to_json()
        row["envelope_note"] = ("the enclosing ring" if sec.validity.ok else
                                "the enclosing ring, at a station INVALID for: %s"
                                % ", ".join(sec.validity.reasons))
    lengths = np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1)
    comp = {}
    for name, per_face in labels.items():
        comp[name] = _fractions(np.asarray(per_face)[rf], lengths)
    row["composition"] = comp
    return row


def walk(vertices, faces, af: AssemblyFrame, step: float, labels: dict | None = None,
         min_crossings: int = sections.MIN_CROSSINGS, eps: float = 1e-9,
         start: float = 0.0) -> list[dict]:
    """Cut the mesh at every station from `start` to `af.end` in `step`.

    `labels` maps a label name (e.g. "material", "group", "object") to a
    per-face sequence of strings, aligned with `faces`. Returns one row
    per station (see `_measure_station`). A station at exactly the hand
    head is cut in the forearm frame.
    """
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    if step <= 0:
        raise AssemblyError("step must be positive")
    labels = labels or {}
    for k, v in labels.items():
        if len(v) != len(F):
            raise AssemblyError(f"label {k!r} has {len(v)} entries for {len(F)} faces")
    n = int(math.floor((af.end - start) / step + 1e-9)) + 1
    rows = []
    for i in range(n):
        s = start + i * step
        seg, fr, frac = af.frame_at(s)
        rows.append(_measure_station(V, F, fr, frac, s, seg, labels, min_crossings, eps))
    return rows


# --------------------------------------------------------------------------
# profile, roles, curvature
# --------------------------------------------------------------------------

def role_fraction(row: dict, label: str, names, by: str = "by_length") -> float | None:
    """Fraction of the row's envelope ring carried by any of `names` under
    label `label`; None when the row has no envelope or no such label."""
    comp = (row.get("composition") or {}).get(label)
    if comp is None:
        return None
    return float(sum(v[by] for k, v in comp.items() if k in set(names)))


#: Role names are matched against these label channels: a role can be a
#: material slot on one mesh, a separate object (the separation contract
#: wants a cuff to be its own mesh), OR a per-face COLOUR CLASS read off the
#: subject's own base-colour texture -- the only channel that can see a
#: garment on a single-material source such as a generated master, where
#: the cuff is fused into one surface and shares the skin's slot. The
#: fraction is the largest of the channels, never their sum, so two channels
#: naming the same faces count once. A channel the census did not record is
#: absent (None), never zero.
ROLE_CHANNELS = ("material", "object", "colour")


def role_share(row: dict, names, by: str = "by_length") -> float | None:
    """The role's share of the envelope ring across `ROLE_CHANNELS`; None
    when the row has no envelope or no channel at all."""
    vals = [role_fraction(row, ch, names, by) for ch in ROLE_CHANNELS]
    vals = [v for v in vals if v is not None]
    return max(vals) if vals else None


def profile(rows: list[dict]):
    """(stations, eq_radius, area) arrays; NaN where a row has no envelope."""
    s = np.array([r["station"] for r in rows], dtype=np.float64)
    r_ = np.array([r["envelope"]["eq_radius"] if r["envelope"] else np.nan for r in rows])
    a = np.array([r["envelope"]["area"] if r["envelope"] else np.nan for r in rows])
    return s, r_, a


def derivatives(stations, radius):
    """d(radius)/d(station) and its second difference, per station, by
    central differences over finite neighbours; NaN where a neighbour
    is missing. A ridge or a step shows as a peak of |d1|; its two feet
    as opposite-signed peaks of d2."""
    n = len(stations)
    d1 = np.full(n, np.nan)
    d2 = np.full(n, np.nan)
    for i in range(n):
        lo, hi = i - 1, i + 1
        if lo < 0 or hi >= n:
            continue
        if not (np.isfinite(radius[lo]) and np.isfinite(radius[hi]) and np.isfinite(radius[i])):
            continue
        h = stations[hi] - stations[lo]
        d1[i] = (radius[hi] - radius[lo]) / h
        hh = (stations[hi] - stations[i]) * (stations[i] - stations[lo])
        d2[i] = (radius[hi] - 2.0 * radius[i] + radius[lo]) / hh
    return d1, d2


def ridges(stations, d1, ridge_slope: float) -> list[dict]:
    """Signed local maxima of |d1| at or above `ridge_slope` (a pure
    ratio: radius change per unit station). + means the radius GROWS
    distally (entering something), - means it shrinks (leaving it).
    Each ridge carries its station and slope; adjacent stations of one
    ramp collapse to the strongest."""
    out = []
    n = len(d1)
    for i in range(n):
        v = d1[i]
        if not np.isfinite(v) or abs(v) < ridge_slope:
            continue
        left = abs(d1[i - 1]) if i > 0 and np.isfinite(d1[i - 1]) else -np.inf
        right = abs(d1[i + 1]) if i + 1 < n and np.isfinite(d1[i + 1]) else -np.inf
        if abs(v) >= left and abs(v) > right:
            out.append({"station": float(stations[i]), "slope": round(float(v), 5),
                        "sign": "+" if v > 0 else "-"})
    return out


def runs_of(mask) -> list[tuple[int, int]]:
    """Contiguous index runs [i0, i1] where mask is True."""
    out = []
    start = None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i - 1))
            start = None
    return out


def _boundary_station(stations, i_before, i_after) -> float:
    """The station between two adjacent rows: the midpoint, since the
    change happened somewhere in between and nowhere is more honest."""
    return float(0.5 * (stations[i_before] + stations[i_after]))


# --------------------------------------------------------------------------
# cues and election
# --------------------------------------------------------------------------

def cue(name: str, station: float | None, kind: str, detail: str, **extra) -> dict:
    d = {"cue": name, "station": (round(float(station), 4) if station is not None else None),
         "kind": kind, "detail": detail}
    d.update(extra)
    return d


def elect(name: str, cues: list[dict], tol: float) -> dict:
    """Elect a landmark from its cues.

    Cues without a station are recorded as absent. Of those with one, the
    largest cluster within `tol` (about its median) with >= 2 members of
    which >= 1 is MEASURED elects the cluster's median station. A tie
    between clusters is DISAGREE. One located cue is SINGLE_CUE. None is
    NO_CUE. Nothing is ever elected from declared cues alone.
    """
    present = [c for c in cues if c["station"] is not None]
    absent = [c for c in cues if c["station"] is None]
    doc = {"landmark": name, "status": NO_CUE, "station": None,
           "cues_agree": [], "cues_disagree": [], "cues_absent": absent,
           "rule": ("elected only where >= 2 cues agree within tol and >= 1 of them is "
                    "measured on the mesh; a declared cue (rig head, frame origin, "
                    "recorded loop, known band) corroborates and never elects alone"),
           "tol": tol}
    if not present:
        return doc
    if len(present) == 1:
        doc.update(status=SINGLE_CUE, cues_disagree=[], cues_agree=present)
        doc["note"] = "one cue located it; not elected"
        return doc
    # clusters: greedy by station order
    present = sorted(present, key=lambda c: c["station"])
    clusters = []
    for c in present:
        placed = False
        for cl in clusters:
            med = float(np.median([x["station"] for x in cl]))
            if abs(c["station"] - med) <= tol:
                cl.append(c)
                placed = True
                break
        if not placed:
            clusters.append([c])
    eligible = [cl for cl in clusters
                if len(cl) >= 2 and any(x["kind"] == MEASURED for x in cl)]
    if not eligible:
        declared_only = [cl for cl in clusters if len(cl) >= 2]
        if declared_only:
            doc.update(status=DECLARED_ONLY, cues_agree=[], cues_disagree=present)
            doc["note"] = ("only declared cues agree (%s); nothing measured on the mesh "
                           "joins them, so nothing is elected"
                           % [x["cue"] for x in declared_only[0]])
        else:
            doc.update(status=DISAGREE, cues_agree=[], cues_disagree=present)
            doc["note"] = "no two cues agree within tol"
        return doc
    eligible.sort(key=lambda cl: (-len(cl), -sum(x["kind"] == MEASURED for x in cl)))
    if len(eligible) > 1 and len(eligible[0]) == len(eligible[1]) and \
            sum(x["kind"] == MEASURED for x in eligible[0]) == \
            sum(x["kind"] == MEASURED for x in eligible[1]):
        doc.update(status=DISAGREE, cues_agree=[], cues_disagree=present)
        doc["note"] = "two clusters of equal weight; no station is elected"
        doc["clusters"] = [[x["cue"] for x in cl] for cl in eligible]
        return doc
    win = eligible[0]
    winners = {id(x) for x in win}
    doc.update(status=ELECTED,
               station=round(float(np.median([x["station"] for x in win])), 4),
               cues_agree=win, cues_disagree=[c for c in present if id(c) not in winners])
    return doc


def _nearest(cands, station, tol, pred=lambda c: True):
    best = None
    for c in cands:
        if not pred(c):
            continue
        d = abs(c["station"] - station)
        if d <= tol and (best is None or d < best[0]):
            best = (d, c)
    return best[1] if best else None


def derive_landmarks(rows: list[dict], af: AssemblyFrame, roles: dict,
                     agree_tol: float, ridge_slope: float,
                     seam_groups: tuple[str, str] | None = None) -> dict:
    """Candidate landmarks with corroboration from the station rows.

    `roles`: {"garment": [slot names], "skin": [slot names]} -- the
    caller's assignment. `seam_groups`: (proximal group, distal group)
    vertex-group names either side of the attachment. `agree_tol` is the
    station agreement tolerance; `ridge_slope` the ridge floor (ratio).
    Returns the landmark docs plus the channels they were read from.
    """
    stations, radius, _ = profile(rows)
    d1, d2 = derivatives(stations, radius)
    rid = ridges(stations, d1, ridge_slope)
    garment = roles.get("garment", []) or []

    def _frac(names):
        vals = [role_share(r, names) for r in rows]
        return np.array([np.nan if v is None else v for v in vals], dtype=np.float64)

    g = _frac(garment)
    has_material = bool(np.isfinite(g).any())
    channels = {"ridges": rid,
                "roles_known": has_material,
                "garment_runs": [], "material_transitions": [], "group_transitions": []}

    # garment runs: contiguous stations whose ring is majority garment
    gmask = np.isfinite(g) & (g >= MAJORITY)
    runs = runs_of(gmask)
    for i0, i1 in runs:
        channels["garment_runs"].append({
            "from": _boundary_station(stations, i0 - 1, i0) if i0 > 0 else float(stations[i0]),
            "to": _boundary_station(stations, i1, i1 + 1) if i1 + 1 < len(rows)
            else float(stations[i1]),
            "stations": int(i1 - i0 + 1),
            "from_open": i0 == 0, "to_open": i1 + 1 >= len(rows)})

    # dominant material per station and its transitions
    dom = []
    for r in rows:
        comp = (r.get("composition") or {}).get("material")
        dom.append(max(comp, key=lambda kk: comp[kk]["by_length"]) if comp else None)
    for i in range(1, len(rows)):
        if dom[i] is not None and dom[i - 1] is not None and dom[i] != dom[i - 1]:
            channels["material_transitions"].append(
                {"station": _boundary_station(stations, i - 1, i),
                 "from": dom[i - 1], "to": dom[i]})
    # dominant group per station and its transitions
    gdom = []
    for r in rows:
        comp = (r.get("composition") or {}).get("group")
        gdom.append(max(comp, key=lambda kk: comp[kk]["by_length"]) if comp else None)
    for i in range(1, len(rows)):
        if gdom[i] is not None and gdom[i - 1] is not None and gdom[i] != gdom[i - 1]:
            channels["group_transitions"].append(
                {"station": _boundary_station(stations, i - 1, i),
                 "from": gdom[i - 1], "to": gdom[i]})

    declared = af.declared
    hand_head = af.hand_head
    mcp = declared.get("mcp_row", {}).get("station")

    # ---- hand root (needed first: the cuff is the garment run proximal of it)
    hr = []
    # measured: the first station distal of the hand head where the cut
    # no longer encloses the axis in one ring (the digits split)
    split = None
    for r in rows:
        if r["station"] <= hand_head:
            continue
        if r["envelope"] is None and r["all_rings"] and r["all_rings"]["count"] >= 2:
            split = r["station"]
            break
    hr.append(cue("digit_split", split, MEASURED,
                  "first station past the hand head where the plane cuts >= 2 rings and "
                  "none encloses the axis" if split is not None else
                  "no station past the hand head cuts the surface into separate rings"))
    hr.append(cue("mcp_row", mcp, DECLARED,
                  declared.get("mcp_row", {}).get("provenance", "no MCP heads in the frame")))
    hr.append(cue("hand_frame_origin", hand_head, DECLARED,
                  "the frame's hand head; a rig bone, not an anatomical measurement"))
    # measured: the palm flare -- the strongest + ridge between the hand
    # head and the split (or the end)
    upper = split if split is not None else af.end
    flare = None
    cands = [x for x in rid if x["sign"] == "+" and hand_head - agree_tol <= x["station"] <= upper]
    if cands:
        flare = max(cands, key=lambda x: x["slope"])["station"]
    hr.append(cue("palm_flare", flare, MEASURED,
                  "strongest + radius ridge between the hand head and the digit split"
                  if flare is not None else "no + ridge between the hand head and the split"))
    hand_root = elect("hand_root", hr, agree_tol)
    root_station = hand_root["station"]
    if root_station is None:
        # the cuff and wrist searches still need a distal bound. It is
        # MEASURED: the last station whose cut still encloses the axis in
        # one ring (the palm's end), never the rig head, so that no answer
        # below depends on where a bone was placed.
        enclosed = [r["station"] for r in rows if r["envelope"] is not None]
        root_station_for_window = max(enclosed) if enclosed else af.end
        window_note = ("hand root not elected; the last enclosing station %.1f bounds "
                       "the cuff and wrist searches" % root_station_for_window)
    else:
        root_station_for_window = root_station
        window_note = None

    # ---- cuff borders: the most distal garment run that starts proximal of the root
    cuff_run = None
    for run in channels["garment_runs"]:
        if run["from"] < root_station_for_window:
            cuff_run = run
    known = [b for b in declared.get("known_bands", [])]
    prox, dist = [], []
    prox.append(cue("material_boundary", cuff_run["from"] if cuff_run and not cuff_run["from_open"]
                    else None, MEASURED,
                    "skin -> garment majority crossing of the most distal garment run "
                    "proximal of the hand root" if cuff_run else
                    ("no garment-majority run" if has_material else "no material labels")))
    dist.append(cue("material_boundary", cuff_run["to"] if cuff_run and not cuff_run["to_open"]
                    else None, MEASURED,
                    "garment -> skin majority crossing of the same run" if cuff_run else
                    ("no garment-majority run" if has_material else "no material labels")))
    # ridge cues: a + ridge near the proximal border, a - ridge near the distal
    # one. Independent of the material channel in what it measures; the
    # material cue only says WHERE to look, and if no ridge is there, none
    # is reported.
    for cues_, ref, sign, label in ((prox, prox[0]["station"], "+", "proximal"),
                                    (dist, dist[0]["station"], "-", "distal")):
        rr = None
        if ref is not None:
            rr = _nearest(rid, ref, agree_tol, lambda c, s=sign: c["sign"] == s)
        elif known:
            kref = known[-1]["from" if label == "proximal" else "to"]
            rr = _nearest(rid, kref, agree_tol, lambda c, s=sign: c["sign"] == s)
        cues_.append(cue("radius_ridge", rr["station"] if rr else None, MEASURED,
                         ("%s radius ridge (slope %.3f) within tol of the material or "
                          "known-band cue" % (sign, rr["slope"])) if rr else
                         ("no %s ridge within tol of another cue; unassigned ridges are "
                          "listed in channels.ridges" % sign),
                         slope=rr["slope"] if rr else None))
    for b in known:
        prox.append(cue("known_band:" + b["name"], b["from"], DECLARED, b["provenance"]))
        dist.append(cue("known_band:" + b["name"], b["to"], DECLARED, b["provenance"]))
    cuff_prox = elect("cuff_proximal_border", prox, agree_tol)
    cuff_dist = elect("cuff_distal_border", dist, agree_tol)

    # ---- anatomical wrist: skin-only minimum between the cuff's distal
    # border and the hand root; a hand source's own wrist; the rig head
    aw = []
    lo = cuff_dist["station"]
    if lo is None and cuff_run is not None:
        lo = cuff_run["to"]
    hi = root_station_for_window
    wmin, wmin_detail = None, None
    if lo is None:
        wmin_detail = "no cuff distal border (elected or run end) to open the window"
    else:
        idx = [i for i, r in enumerate(rows)
               if lo <= r["station"] <= hi and r["envelope"] is not None
               and np.isfinite(g[i]) and g[i] <= NONE_OF_IT]
        if not idx:
            wmin_detail = ("no skin-only ring between %.1f and %.1f (%s)"
                           % (lo, hi, "every ring there carries garment" if has_material
                              else "no material labels to prove skin-only"))
        else:
            j = min(idx, key=lambda i: radius[i])
            # a waist is a LOCAL minimum: the smallest ring at the edge of
            # the window is the window's edge, not the wrist
            inner = idx[0] < j < idx[-1]
            if inner and radius[j - 1] >= radius[j] and radius[j + 1] >= radius[j]:
                wmin = rows[j]["station"]
                wmin_detail = ("local minimum eq_radius %.3f over %d skin-only rings in "
                               "[%.1f, %.1f]" % (radius[j], len(idx), lo, hi))
            else:
                wmin_detail = ("the smallest skin-only ring (%.3f at %.1f) sits on the "
                               "window edge [%.1f, %.1f]: a window edge is not a waist"
                               % (radius[j], rows[j]["station"], lo, hi))
    aw.append(cue("skin_only_minimum", wmin, MEASURED, wmin_detail))
    hsw = declared.get("hand_source_wrist")
    aw.append(cue("hand_source_wrist", hsw["station"] if hsw else None, DECLARED,
                  hsw["provenance"] if hsw else "no hand source wrist in the frame"))
    aw.append(cue("rig_hand_head", hand_head, DECLARED,
                  "the rig's Hand head: a cue, never the answer"))
    wrist = elect("anatomical_wrist", aw, agree_tol)

    # ---- attachment seam
    se = []
    seam_decl = declared.get("seam")
    se.append(cue("recorded_seam_loop", seam_decl["station"] if seam_decl else None, DECLARED,
                  seam_decl["provenance"] if seam_decl else "no seam recorded in the frame"))
    gb = None
    if seam_groups is not None:
        p, d = seam_groups
        for t in channels["group_transitions"]:
            if t["from"] == p and t["to"] == d:
                gb = t["station"]
                break
    se.append(cue("group_boundary", gb, MEASURED,
                  ("dominant vertex group %s -> %s" % seam_groups) if gb is not None else
                  ("no %s -> %s dominant-group transition" % seam_groups if seam_groups
                   else "no seam groups named")))
    # a material transition between two NON-garment materials inside the
    # window cuff-distal .. hand-root (a hand carrying its own slot)
    mt = None
    w_lo = lo if lo is not None else 0.0
    for t in channels["material_transitions"]:
        if t["from"] in garment or t["to"] in garment:
            continue
        if w_lo - agree_tol <= t["station"] <= hi + agree_tol:
            mt = t
            break
    se.append(cue("material_boundary", mt["station"] if mt else None, MEASURED,
                  ("%s -> %s inside the wrist window" % (mt["from"], mt["to"])) if mt else
                  "no non-garment material transition inside the wrist window"))
    seam = elect("attachment_seam", se, agree_tol)

    out = {"cuff_proximal_border": cuff_prox, "cuff_distal_border": cuff_dist,
           "anatomical_wrist": wrist, "hand_root": hand_root, "attachment_seam": seam}
    if window_note:
        out["cuff_proximal_border"]["window_note"] = window_note
        out["anatomical_wrist"]["window_note"] = window_note
    channels["cuff_run"] = cuff_run
    return {"landmarks": out, "channels": channels,
            "curvature": {"d_radius_d_station": [None if not np.isfinite(v) else round(float(v), 5)
                                                 for v in d1],
                          "second_difference": [None if not np.isfinite(v) else round(float(v), 6)
                                                for v in d2]}}


# --------------------------------------------------------------------------
# the census document
# --------------------------------------------------------------------------

def census_doc(af: AssemblyFrame, rows: list[dict], roles: dict, step: float,
               agree_tol: float, ridge_slope: float, units: str,
               seam_groups: tuple[str, str] | None = None, subject: dict | None = None,
               labels_note: dict | None = None) -> dict:
    """Assemble the `af-arm-assembly-census/1` document."""
    derived = derive_landmarks(rows, af, roles, agree_tol, ridge_slope, seam_groups)
    return {"schema": SCHEMA, "side": af.side, "units": units, "step": step,
            "subject": subject or {}, "frame": af.to_json(),
            "slot_roles": {"garment": list(roles.get("garment", []) or []),
                           "skin": list(roles.get("skin", []) or [])},
            "seam_groups": list(seam_groups) if seam_groups else None,
            "labels": labels_note or {},
            "parameters": {"agree_tol": agree_tol, "ridge_slope": ridge_slope},
            "stations": rows,
            "landmarks": derived["landmarks"], "channels": derived["channels"],
            "curvature": derived["curvature"],
            "not_measured_here": list(NOT_MEASURED_HERE),
            "reading": ("a landmark is ELECTED only from >= 2 agreeing cues with >= 1 "
                        "measured; SINGLE_CUE and DISAGREE are reported, not promoted; a "
                        "station with `nested` > 0 is INVALID as one section and its "
                        "envelope is the OUTER ring")}


# --------------------------------------------------------------------------
# compare
# --------------------------------------------------------------------------

def _interp(stations_b, values_b, s):
    ok = np.isfinite(values_b)
    if ok.sum() < 2:
        return np.nan
    sb, vb = stations_b[ok], values_b[ok]
    if s < sb[0] or s > sb[-1]:
        return np.nan
    return float(np.interp(s, sb, vb))


def compare(a: dict, b: dict, seam_band: float | None = None) -> dict:
    """Reference `a` against subject `b`, same frame. Deltas are b - a.

    Both must be `af-arm-assembly-census/1` in the same units with the
    same side. Stations are matched by value (within half of a's step);
    where b's grid is offset, b's radius and area are linearly
    interpolated onto a's stations and the row says so. Per landmark:
    both stations, statuses and the delta where both are ELECTED. Per
    station: radius/area delta and a class:

      CUFF_GEOMETRY  either ring is majority garment. NOTE: a reference
                     station whose ring carries garment is NOT a skin
                     target -- matching it would inflate skin to a
                     clothed cross-section.
      HAND           distal of the hand root (a's if elected, else b's)
      SEAM           within seam_band/2 of an elected attachment seam
                     (either census); seam_band defaults to a's agree_tol*2
      SKIN           both rings majority skin
      UNCLASSIFIED   anything else (no material labels, no envelope)
    """
    for name, d in (("a", a), ("b", b)):
        if d.get("schema") != SCHEMA:
            raise AssemblyError(f"{name} is not {SCHEMA}")
    if a["units"] != b["units"]:
        raise AssemblyError(f"units differ: {a['units']!r} vs {b['units']!r}")
    if a["side"] != b["side"]:
        raise AssemblyError(f"sides differ: {a['side']!r} vs {b['side']!r}; sides are "
                            "independent and are never compared across")
    step = float(a["step"])
    sa, ra, aa = profile(a["stations"])
    sb, rb, ab = profile(b["stations"])
    la, lb = a["landmarks"], b["landmarks"]

    def _cues(x):
        out = {}
        for key in ("cues_agree", "cues_disagree", "cues_absent"):
            for c in x.get(key, []) or []:
                out[c["cue"]] = c
        return out

    landmarks = {}
    for name in LANDMARKS:
        xa, xb = la.get(name, {}), lb.get(name, {})
        both = xa.get("status") == ELECTED and xb.get("status") == ELECTED
        ca, cb = _cues(xa), _cues(xb)
        # per-cue deltas: even an unelected landmark says WHICH cue moved,
        # which is the question when a hand moved and its frame did not
        cue_deltas = {}
        for cname in sorted(set(ca) | set(cb)):
            pa, pb = ca.get(cname), cb.get(cname)
            sa_, sb_ = (pa or {}).get("station"), (pb or {}).get("station")
            cue_deltas[cname] = {
                "a": sa_, "b": sb_,
                "kind": (pa or pb)["kind"],
                "delta": round(float(sb_ - sa_), 4) if (sa_ is not None and sb_ is not None)
                else None}
        landmarks[name] = {
            "a": {"status": xa.get("status"), "station": xa.get("station"),
                  "cues_agree": [c["cue"] for c in xa.get("cues_agree", [])]},
            "b": {"status": xb.get("status"), "station": xb.get("station"),
                  "cues_agree": [c["cue"] for c in xb.get("cues_agree", [])]},
            "delta": round(float(xb["station"] - xa["station"]), 4) if both else None,
            "comparable": both,
            "why_not": None if both else "both landmarks must be ELECTED for a delta",
            "cue_deltas": cue_deltas}

    def root_of(doc):
        x = doc["landmarks"].get("hand_root", {})
        return x.get("station") if x.get("status") == ELECTED else None

    root = root_of(a) if root_of(a) is not None else root_of(b)
    seams = [d["landmarks"]["attachment_seam"]["station"] for d in (a, b)
             if d["landmarks"].get("attachment_seam", {}).get("status") == ELECTED]
    band = float(seam_band) if seam_band is not None else 2.0 * float(a["parameters"]["agree_tol"])
    ga, gs = a["slot_roles"]["garment"], a["slot_roles"]["skin"]
    gb_, gsb = b["slot_roles"]["garment"], b["slot_roles"]["skin"]

    rows = []
    b_by_station = {round(float(r["station"]), 6): r for r in b["stations"]}
    for i, ra_row in enumerate(a["stations"]):
        s = float(ra_row["station"])
        rb_row = None
        for key, r in b_by_station.items():
            if abs(key - s) <= step * 0.5:
                rb_row = r
                break
        interpolated = rb_row is None
        r_b = rb_row["envelope"]["eq_radius"] if (rb_row and rb_row["envelope"]) else (
            _interp(sb, rb, s) if interpolated else np.nan)
        a_b = rb_row["envelope"]["area"] if (rb_row and rb_row["envelope"]) else (
            _interp(sb, ab, s) if interpolated else np.nan)
        r_a, a_a = ra[i], aa[i]
        fa_g = role_share(ra_row, ga) if ra_row["envelope"] else None
        fa_s = role_share(ra_row, gs) if ra_row["envelope"] else None
        fb_g = role_share(rb_row, gb_) if (rb_row and rb_row["envelope"]) else None
        fb_s = role_share(rb_row, gsb) if (rb_row and rb_row["envelope"]) else None
        note = None
        if (fa_g is not None and fa_g >= MAJORITY) or (fb_g is not None and fb_g >= MAJORITY):
            cls = CUFF_GEOMETRY
            if fa_g is not None and fa_g >= MAJORITY:
                note = ("reference ring carries garment (%.2f): NOT a skin target; the "
                        "difference here is cuff construction" % fa_g)
        elif root is not None and s > root:
            cls = HAND_CLASS
        elif any(abs(s - x) <= band * 0.5 for x in seams):
            cls = SEAM
        elif fa_s is not None and fb_s is not None and fa_s >= MAJORITY and fb_s >= MAJORITY:
            cls = SKIN
        else:
            cls = UNCLASSIFIED
            note = ("no majority material role on both rings"
                    if (fa_s is not None and fb_s is not None) else
                    "no envelope or no material labels on one side")
        both = np.isfinite(r_a) and np.isfinite(r_b)
        rows.append({"station": s, "class": cls, "note": note,
                     "radius_a": None if not np.isfinite(r_a) else round(float(r_a), 4),
                     "radius_b": None if not np.isfinite(r_b) else round(float(r_b), 4),
                     "radius_delta": round(float(r_b - r_a), 4) if both else None,
                     "area_delta": round(float(a_b - a_a), 4)
                     if (np.isfinite(a_a) and np.isfinite(a_b)) else None,
                     "garment_fraction": {"a": fa_g, "b": fb_g},
                     "b_interpolated": interpolated,
                     "nested": {"a": ra_row.get("nested", 0),
                                "b": rb_row.get("nested", 0) if rb_row else None}})

    bands = {}
    for cls in (CUFF_GEOMETRY, SKIN, HAND_CLASS, SEAM, UNCLASSIFIED):
        sel = [r for r in rows if r["class"] == cls and r["radius_delta"] is not None]
        if not sel:
            bands[cls] = {"stations": 0}
            continue
        d = np.array([r["radius_delta"] for r in sel])
        bands[cls] = {"stations": len(sel),
                      "from": sel[0]["station"], "to": sel[-1]["station"],
                      "radius_delta_mean": round(float(d.mean()), 4),
                      "radius_delta_abs_max": round(float(np.abs(d).max()), 4),
                      "radius_delta_abs_max_at": sel[int(np.abs(d).argmax())]["station"]}
    return {"schema": COMPARE_SCHEMA, "side": a["side"], "units": a["units"],
            "reference": a.get("subject", {}), "subject": b.get("subject", {}),
            "delta_is": "b - a (subject minus reference)",
            "seam_band": band, "hand_root_used": root,
            "landmarks": landmarks, "stations": rows, "bands": bands,
            "standing_note": ("a reference station whose ring includes garment material "
                              "is NOT a skin target: matching it would inflate skin to a "
                              "clothed cross-section (the separation contract's hidden-"
                              "skin clause)"),
            "not_measured_here": list(NOT_MEASURED_HERE)}


# --------------------------------------------------------------------------
# profile figure (PIL only)
# --------------------------------------------------------------------------

def profile_figure(doc: dict, out_png, width: int = 1400, height: int = 560) -> dict:
    """eq_radius vs station with landmark markers and a composition strip.

    Solid line: the envelope radius (a gap where no ring encloses the
    axis); hollow marks: nested stations (INVALID as one section). Under
    the plot, one strip per material slot role at each station: garment,
    skin, other, none. Landmarks: ELECTED as a solid vertical, SINGLE_CUE
    dashed, DISAGREE dotted, each labelled. Returns the layout so a test
    can check what was drawn without reading pixels back.
    """
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size=13)
        small = ImageFont.load_default(size=11)
    except TypeError:
        font = small = ImageFont.load_default()

    rows = doc["stations"]
    s, r, _ = profile(rows)
    garment = set(doc["slot_roles"]["garment"])
    skin = set(doc["slot_roles"]["skin"])
    left, right, top, bottom = 70, 30, 40, 110
    pw, ph = width - left - right, height - top - bottom
    img = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(img)
    s0, s1 = float(s.min()), float(s.max())
    fin = r[np.isfinite(r)]
    r1 = float(fin.max()) * 1.1 if len(fin) else 1.0
    if r1 <= 0:
        r1 = 1.0

    def X(v):
        return left + (v - s0) / max(s1 - s0, 1e-9) * pw

    def Y(v):
        return top + ph - v / r1 * ph

    # axes
    d.rectangle([left, top, left + pw, top + ph], outline="black")
    for k in range(6):
        v = r1 * k / 5
        d.line([left - 4, Y(v), left, Y(v)], fill="black")
        d.text((4, Y(v) - 6), "%.0f" % v, fill="black", font=small)
    nt = 10
    for k in range(nt + 1):
        v = s0 + (s1 - s0) * k / nt
        d.line([X(v), top + ph, X(v), top + ph + 4], fill="black")
        d.text((X(v) - 10, top + ph + 6), "%.0f" % v, fill="black", font=small)
    d.text((left, 6), "%s %s: envelope eq_radius (%s) vs station from the elbow (%s)"
           % (doc.get("subject", {}).get("name", "subject"), doc["side"], doc["units"],
              doc["units"]), fill="black", font=font)

    # composition strip
    strip_y = top + ph + 24
    colours = {"garment": (200, 120, 40), "skin": (230, 190, 160),
               "other": (150, 150, 150), "none": (235, 235, 235)}
    half = (X(s0 + (doc["step"])) - X(s0)) * 0.5
    for i, row in enumerate(rows):
        fg, fs = role_share(row, garment), role_share(row, skin)
        if fg is None or row.get("envelope") is None:
            col = colours["none"]
        else:
            col = (colours["garment"] if fg >= MAJORITY else colours["skin"] if fs >= MAJORITY
                   else colours["other"])
        d.rectangle([X(s[i]) - half, strip_y, X(s[i]) + half, strip_y + 14], fill=col)
    lx = left
    for name, col in colours.items():
        d.rectangle([lx, strip_y + 20, lx + 12, strip_y + 32], fill=col, outline="black")
        d.text((lx + 16, strip_y + 19), name, fill="black", font=small)
        lx += 90

    # profile
    last = None
    marks = []
    for i in range(len(rows)):
        if not np.isfinite(r[i]):
            last = None
            continue
        p = (X(s[i]), Y(r[i]))
        if last is not None:
            d.line([last, p], fill=(30, 60, 160), width=2)
        if rows[i].get("nested", 0):
            d.ellipse([p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3], outline=(160, 30, 30))
            marks.append(("nested", s[i]))
        last = p

    # landmarks
    styles = {ELECTED: None, SINGLE_CUE: 6, DISAGREE: 2, DECLARED_ONLY: 2}
    drawn = []
    for j, (name, lm) in enumerate(doc["landmarks"].items()):
        st = lm.get("station")
        if st is None:
            # a single cue still has a station in cues_agree
            if lm.get("status") == SINGLE_CUE and lm.get("cues_agree"):
                st = lm["cues_agree"][0]["station"]
            else:
                continue
        dash = styles.get(lm["status"], 2)
        x = X(st)
        y0, y1 = top, top + ph
        if dash is None:
            d.line([x, y0, x, y1], fill=(20, 120, 20), width=2)
        else:
            y = y0
            while y < y1:
                d.line([x, y, x, min(y + dash, y1)], fill=(120, 20, 20))
                y += 2 * dash
        label = "%s %s %.1f" % (name, lm["status"], st)
        d.text((x + 3, top + 4 + 14 * (j % 5)), label, fill="black", font=small)
        drawn.append({"landmark": name, "status": lm["status"], "station": float(st)})

    d.text((left, height - 16),
           "solid vertical = ELECTED; dashed = SINGLE_CUE; dotted = DISAGREE; hollow red "
           "= nested rings (INVALID as one section; envelope = outer ring)",
           fill="black", font=small)
    img.save(str(out_png))
    return {"png": str(out_png), "landmarks_drawn": drawn, "nested_marks": len(marks),
            "stations": len(rows), "radius_axis_max": r1}
