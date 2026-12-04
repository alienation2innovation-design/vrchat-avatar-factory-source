"""AUTHOR the Zyvrax thumb-little web: one crease where the tube folds.

    blender --background --factory-startup --python handweb.py -- \
        --blend <in.blend> --out <out.blend> --report <report.json> \
        [--crease-mm Left=0.0,Right=-1.2] [--thumb-crease-mm ...] \
        [--thumb-ramp Left=,Right=] [--survey-only] [--dry-run]

WHAT THE REGION ACTUALLY IS. THE BRIEF IS WRONG ABOUT THIS AND THE
CORRECTION IS LOAD-BEARING.

`docs/r14/z28-web-repair-authoring.md` describes the region as "the first
web space / thenar span", and reads
`docs/r14/evidence/z21-web-ring/web-ring.json` as evidence that the ten
thumb-side vertices "lie within 5.271e-07 of ONE plane at digit fraction
0.4681, while `thumb_body` overall spans -0.15 to 0.999 across 218
distinct fractions", i.e. that a flat lathe ring has been dropped into
anatomy that should be a saddle.

Measured on the bound candidate, from topology, in this module's survey
mode: the region is a LOOP-TO-LOOP BAND OF THE THUMB'S OWN LATHE SHAFT.

  * Both loops are circles. The thumb-side loop has radius 12.2347 mm
    (spread 0.00009 mm over ten vertices); the ulnar loop 12.5911 mm.
  * They are 3.1714 mm apart, and the ring centres sit within 2.4 mm of
    the thumb's own root-to-tip axis.
  * The 0.4681 plane is NOT distinguished. Its neighbours in the same
    stack are equally planar, at thumb fractions 0.43980, 0.46811,
    0.49643, 0.52475 and 0.55306 -- EXACTLY 0.02832 apart, which is the
    3.1714 mm ring pitch over the 112.000 mm thumb chain. Every ring of
    this thumb is a generated lathe ring; planarity at 0.4681 is a
    property of the whole shaft, not a foreign object inside it.
  * The "218 distinct fractions" that made 0.4681 look anomalous is the
    count over ALL rings pooled together. Comparing one ring against the
    pool compares a ring to a shaft.
  * Nothing here is a membrane. There is no web surface to give a saddle
    to, and authoring one would be damage.

WHAT IS ACTUALLY WRONG. The thumb chain's weight STEPS across single
ring boundaries in the middle of a smooth tube:

    ring at thumb 0.4115   ThumbProximal 0.0000   LittleProximal 0.9851
    ring at thumb 0.4398   ThumbProximal 0.1858   LittleProximal 0.7967
    ring at thumb 0.4681   ThumbProximal 0.5363   LittleProximal 0.4066
                           (+ ThumbIntermediate 0.0398 -> 0.5761 total)

The thumb's own shaft is skinned to the LITTLE FINGER over its proximal
half. Under the trajectory the two consecutive quad strips that share the
middle ring are therefore driven by two different digits across 5.7% of
the thumb's length, and the tube folds back through itself: the measured
crossings are always <strip(r0,r1)> x <strip(r1,r2)>, never anything
else. That is why "the surfaces move APART, 2.8425 mm at rest to
5.5089 mm at full curl" and are still recorded as crossing -- the ring
centres separate 3.17 mm -> 19.34 mm while the strips shear past each
other. There is no clearance shortage, exactly as z21 said, and no
saddle to author, which z21 did not say.

WHAT THIS OPERATOR DOES, AND WHY IT IS THE SMALLEST THING THAT WORKS.

  CREASE. The ulnar loop -- ten vertices, one derived closed cycle -- is
  drawn inward along its own in-plane radius. That makes the shared ring
  a concave crease instead of a smooth continuation, so the two strips
  meet at a fold LINE and hinge about it rather than shearing across a
  common surface. It is the brief's own criterion ("it folds along a line
  rather than shearing across a plane") arrived at by measurement.

  The direction is not a guess and not symmetric in effect: pushing the
  same loop OUTWARD by the same amount takes the Right residual from 8 to
  41. Inward, it goes to 0. The amplitude is chosen as the smallest that
  clears with margin, swept in 0.1 mm steps and reported.

  SKINNING. A thumb-influence ramp on the shaft rings BELOW the 0.35 cut
  is implemented here and was measured. It is NOT in the delivered
  candidate, because measurement says it does not earn its place: the C4
  acceptance chain applies `cap_out(Thumb=0.8)` below the cut before it
  scores, which scales any candidate-side increase straight back down,
  and the residual did not move. That is reported as a measured
  neutrality, not as a thing not tried.

THE HOUSE RULES, WHICH ARE NOT NEGOTIABLE HERE.

  * NEVER delete a vertex, and never add one. `region_freeze` and every
    committed landmark pair BY INDEX, so a renumber silently invalidates
    them. This operator changes NO topology: same vertex count, same
    polygons, same loops, same winding. There is therefore no
    correspondence record to write, and the report proves that by
    comparing the polygon table before and after rather than claiming it.
  * Shape keys are rewritten EXPLICITLY: every block receives the SAME
    displacement on the SAME vertices, so each block's offset from the
    base is bit-identical afterwards. Measured first -- no block carries
    any offset in this neighbourhood on this candidate -- and verified
    after.
  * UVs are per-loop and no loop is created, destroyed or reordered, so
    the UV layer is untouched; the report hashes it before and after
    instead of asserting it.
  * Weights are untouched unless `--thumb-ramp` is given, and the report
    hashes them before and after either way.
  * Both hands are assessed INDEPENDENTLY. `--crease-mm` is per side so
    the cleared Left can be given less than the folding Right, or
    nothing.

WHAT IT DELIBERATELY DOES NOT DO: no bone moves, no vertex outside the
declared edit scope moves, no face is created or destroyed, no vertex is
relabelled, no gate, threshold, cut or allowance is touched, no
certificate is issued and nothing is promoted.

THIS IS A BOUNDED LOCAL SURFACE EDIT, NOT A RE-AUTHORED REGION.
`CLAUDE.md` warns that "applying a radial gain is NOT authoring". A
1.2 mm inward crease on one derived ten-vertex loop is a local surface
feature and not a radial gain on a chain -- but it is also not the
ten-stage region rebuild `docs/REGION-AUTHORING-STANDARD.md` describes,
and this module does not claim to be one. Gary is the visual gate.

BLENDER EXITS 0 ON AN UNCAUGHT EXCEPTION. Exits through `os._exit`.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

try:                                              # pragma: no cover
    import bpy
    from mathutils import Vector
except ImportError:                               # pragma: no cover
    bpy = Vector = None

SCHEMA = "af-hand-web/1"
SIDES = ("Left", "Right")

#: The digit attachment cut every weight lever in this campaign already
#: respects. NOT redefined and NOT relaxed here: carried as a number only
#: so the optional skinning ramp can refuse to write above it.
CUT = 0.35

#: Region labels that are not digits. `palm` not being a digit is what
#: makes "two or more distinct non-palm digits" a bridge test rather than
#: a "touches the palm" test.
NON_DIGIT = ("palm",)

#: The two labels whose bridge is this lane's region. Named because the
#: LANE is scoped to this band, not because the derivation is: the rule
#: below finds any digit-pair bridge it is pointed at.
WEB_PAIR = ("thumb", "little")

#: The dominant-influence labelling floor. `posed_hand_probe.py`'s, not a
#: new one -- and it is a DOMINANT-INFLUENCE label, never a topology
#: label. A ring of the thumb's own shaft is labelled `little` here
#: because LittleProximal carries 0.98 of it, which is the defect, not
#: the anatomy.
LABEL_FLOOR = 0.5

REGION_BONES = {
    "thumb": ("ThumbProximal", "ThumbIntermediate", "ThumbDistal"),
    "index": ("IndexProximal", "IndexIntermediate", "IndexDistal"),
    "middle": ("MiddleProximal", "MiddleIntermediate", "MiddleDistal"),
    "little": ("LittleProximal", "LittleIntermediate", "LittleDistal"),
    "palm": ("Hand",),
}


# ---------------------------------------------------------------------
# Pure geometry / topology. No bpy, so the unit suite can drive it.
# ---------------------------------------------------------------------

def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _mul(a, k):
    return (a[0] * k, a[1] * k, a[2] * k)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _norm(a):
    return math.sqrt(_dot(a, a))


def _unit(a, eps=1e-12):
    n = _norm(a)
    return (0.0, 0.0, 0.0) if n < eps else _mul(a, 1.0 / n)


def _centroid(points):
    if not points:
        return (0.0, 0.0, 0.0)
    return _mul((sum(p[0] for p in points), sum(p[1] for p in points),
                 sum(p[2] for p in points)), 1.0 / len(points))


def label_of(row, side, floor=LABEL_FLOOR):
    """One vertex's dominant-influence region label, or None.

    The order of `REGION_BONES` decides ties exactly as the probe's does;
    it is reproduced rather than imported because `posed_hand_probe.py`
    is a path this lane may not edit and a three-line labelling rule is
    not worth a cross-lane dependency a reader then has to trust.
    """
    for region, suffixes in REGION_BONES.items():
        if any(row.get(f"{side}{s}", 0.0) >= floor for s in suffixes):
            return region
    return None


def bridging_faces(faces, region_of, pair=WEB_PAIR):
    """Faces where two named digits meet. A topological fact, no ids.

    A face qualifies when its vertices carry two or more DISTINCT
    non-palm digit labels and both members of `pair` are among them.
    """
    wanted = set(pair)
    out = []
    for face in faces:
        digits = {region_of.get(v) for v in face}
        digits = {d for d in digits if d and d not in NON_DIGIT}
        if len(digits) >= 2 and wanted <= digits:
            out.append(tuple(face))
    return out


def edges_of(faces):
    """Undirected edge neighbours, from the polygon table."""
    edges = collections.defaultdict(set)
    for face in faces:
        n = len(face)
        for i in range(n):
            a, b = face[i], face[(i + 1) % n]
            edges[a].add(b)
            edges[b].add(a)
    return edges


def close_under_edges(seed, edges, permitted):
    """Grow `seed` along mesh edges while `permitted(v)` holds.

    This is what makes the region a LOOP rather than a vertex list: the
    seed is whatever the bridge faces contributed, and the closure is the
    rest of the ring those vertices sit on.
    """
    out = set(seed)
    frontier = list(out)
    while frontier:
        v = frontier.pop()
        for n in edges.get(v, ()):
            if n not in out and permitted(n):
                out.add(n)
                frontier.append(n)
    return out


def order_loop(vertices, edges):
    """Walk a closed cycle. Returns (ordered, is_one_closed_cycle).

    A lathe ring is a single cycle in which every member has exactly two
    neighbours inside the ring. When that is not true the walk still
    returns what it found and flags it -- silently returning a partial
    ring is how a "loop" becomes a vertex list again.
    """
    members = set(vertices)
    if not members:
        return [], False
    local = {v: sorted(n for n in edges.get(v, ()) if n in members)
             for v in members}
    regular = all(len(local[v]) == 2 for v in members)
    start = min(members)
    order, prev, cur = [start], None, start
    while True:
        step = [n for n in local[cur] if n != prev]
        if not step:
            return order, False
        step = step[0]
        if step == start:
            break
        if step in order or len(order) > len(members):
            return order, False
        order.append(step)
        prev, cur = cur, step
    return order, regular and len(order) == len(members)


def plane_fit(points):
    """Best-fit plane. Returns (origin, normal, max_abs_residual).

    Power iteration on `trace*I - cov`, whose dominant direction is the
    covariance's MINIMUM direction, from several seeds so a symmetric
    starting vector cannot land on a saddle and be believed.
    """
    origin = _centroid(points)
    rel = [_sub(p, origin) for p in points]
    cov = [[sum(r[i] * r[j] for r in rel) for j in range(3)]
           for i in range(3)]
    trace = cov[0][0] + cov[1][1] + cov[2][2]
    best, best_val = None, None
    for seed in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
                 (1.0, 1.0, 1.0)):
        v = _unit(seed)
        for _ in range(200):
            w = tuple(trace * v[i] - sum(cov[i][j] * v[j] for j in range(3))
                      for i in range(3))
            v = _unit(w) or v
        val = sum(v[i] * sum(cov[i][j] * v[j] for j in range(3))
                  for i in range(3))
        if best_val is None or val < best_val:
            best, best_val = v, val
    normal = _unit(best)
    residual = (max(abs(_dot(_sub(p, origin), normal)) for p in points)
                if points else 0.0)
    return origin, normal, residual


def loop_axis(order, position):
    """A ring's centre and its own axis, oriented by the traversal."""
    points = [position[v] for v in order]
    origin, normal, residual = plane_fit(points)
    area = (0.0, 0.0, 0.0)
    for i in range(len(order)):
        area = _add(area, _cross(_sub(points[i], origin),
                                 _sub(points[(i + 1) % len(order)], origin)))
    if _dot(area, normal) < 0.0:
        normal = _mul(normal, -1.0)
    return origin, normal, residual


def crease_field(order, position, crease_mm):
    """The authored displacement, in METRES, keyed by vertex id.

    Each vertex of the loop moves along its OWN in-plane radius from the
    loop's centre, by the same signed amount. Negative draws the loop
    inward, which is the direction that turns the shared ring into a
    concave fold line; positive would inflate it and was measured to make
    the residual four times worse.

    Only the loop moves. The rings on either side are untouched, so the
    crease is a V of depth `crease_mm` over the +/- 3.1714 mm ring pitch
    -- a local surface feature, not a scale applied to a chain.
    """
    if not order or crease_mm == 0.0:
        return {}
    origin, normal, _ = loop_axis(order, position)
    out = {}
    for v in order:
        rel = _sub(position[v], origin)
        radial = _unit(_sub(rel, _mul(normal, _dot(rel, normal))))
        out[v] = _mul(radial, crease_mm / 1000.0)
    return out


def hops_from(seed, edges, max_hops):
    """Edge distance from a seed set, bounded. 0 for the seed itself."""
    distance = {v: 0 for v in seed}
    frontier = set(seed)
    for hop in range(1, max_hops + 1):
        nxt = {n for v in frontier for n in edges.get(v, ())} - set(distance)
        for n in nxt:
            distance[n] = hop
        frontier = nxt
    return distance


def thumb_ramp(weights, side, ramp, thumb_loop, edges, fractions, protected):
    """Raise thumb mass on the shaft rings BELOW the cut, along a ramp.

    Implemented, measured and NOT delivered -- see the module docstring.
    The target for hop `h` is `ramp[h-1]` times the thumb-side loop's own
    mean thumb mass, so the ramp is expressed relative to what the shaft
    already carries rather than as a number chosen to reach an outcome.
    The remainder is handed to the vertex's OTHER existing influences in
    proportion; a vertex at or above the cut, or in `protected`, is
    copied through untouched, which is the existing protection and not a
    new one.
    """
    thumb = {f"{side}ThumbProximal", f"{side}ThumbIntermediate",
             f"{side}ThumbDistal"}
    masses = [sum(w for b, w in weights.get(v, {}).items() if b in thumb)
              for v in thumb_loop]
    reference = sum(masses) / len(masses) if masses else 0.0
    distance = hops_from(thumb_loop, edges, len(ramp))
    out, touched = {}, 0
    for vertex, row in weights.items():
        hop = distance.get(vertex)
        fraction = fractions.get(vertex)
        if (not hop or hop > len(ramp) or vertex in protected
                or fraction is None or float(fraction) >= CUT):
            out[vertex] = dict(row)
            continue
        target = reference * ramp[hop - 1]
        mass = sum(w for b, w in row.items() if b in thumb)
        if target <= mass:
            out[vertex] = dict(row)
            continue
        new = ({b: w * (target / mass) for b, w in row.items() if b in thumb}
               if mass > 0.0 else {f"{side}ThumbProximal": target})
        others = {b: w for b, w in row.items() if b not in thumb and w > 0.0}
        total_other = sum(others.values())
        if total_other > 0.0:
            for bone, w in others.items():
                new[bone] = new.get(bone, 0.0) + (1.0 - target) * (
                    w / total_other)
        total = sum(new.values())
        out[vertex] = {b: w / total for b, w in new.items() if w > 0.0}
        touched += 1
    return out, touched


def declared_scope(geometry_vertices, skinning_vertices):
    """The edit scope, stated before anything moves.

    Geometry and skinning are declared SEPARATELY because they are
    different promises: a vertex whose weights changed but whose position
    did not is not a moved vertex and must never be reported as one.
    """
    return {"geometry_vertices": sorted(geometry_vertices),
            "skinning_vertices": sorted(skinning_vertices),
            "geometry_vertex_count": len(set(geometry_vertices)),
            "skinning_vertex_count": len(set(skinning_vertices))}


def digest_rows(rows):
    """A stable digest of an ordered table of float rows."""
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------
# Host-side measurement. No bpy: this is the design bench and the
# scorer, and it deliberately IMPORTS the campaign's instruments rather
# than reimplementing them -- a like-for-like comparison that runs a
# second implementation is not like-for-like.
# ---------------------------------------------------------------------

def measure_side(subject, joints, weights, allowance, side):  # pragma: no cover
    """One pass of the campaign's own scorer. Imported, never copied."""
    from tools.af.z21_little_control import measure
    from factory.motion import pinchfeasibility as pf
    m = measure(subject, joints, weights, allowance, side)
    residual = {k: v for k, v in m["forbidden"].items() if v["thumb_present"]}
    return {
        "physical": set(m["physical"]),
        "forbidden": set(m["forbidden"]),
        "thumb_involved": sorted(str(k) for k in residual),
        "non_thumb": len(m["forbidden"]) - len(residual),
        "above_cut": m["totals"][pf.FORBIDDEN_ABOVE_CUT],
        "outside": m["totals"][pf.FORBIDDEN_OUTSIDE_COLLAR],
        "allowed": m["totals"][pf.ALLOWED_SEAM],
        "min_pad_gap_mm": m["min_gap_mm"],
    }


def frozen_profile(base, subject, chains, side):  # pragma: no cover
    """The C4 acceptance chain, exactly as z21 froze it.

    `cap_out(Thumb=0.8, Middle=...)` then the ring transition. Reproduced
    by import so a candidate is scored by the SAME weights the recorded
    verdict was scored by; the returned digest is what proves it.
    """
    from tools.af import z21_ring_transition as rt
    from tools.af.z21_cap_extend import cap_out_digits
    from tools.af.z21_little_control import BASELINE
    spec = rt.PROPOSED[side]
    p0, _ = cap_out_digits(base, subject, side, chains, BASELINE[side])
    editable = rt.editable_vertices(subject, spec["hops"])
    w = rt.smooth(p0, editable, rt.adjacency(subject),
                  spec["strength"], spec["iterations"])
    return w, rt.weight_digest(w), spec, BASELINE[side]


def derived_loops(subject):                       # pragma: no cover
    """The band, derived from the SUBJECT's topology and labels.

    The same rule the Blender side uses, over `thumb_body`/`little`
    rather than `thumb`/`little`, because `from_probe_documents` splits
    the pads out of the thumb label. Returns (thumb_loop, ulnar, outward).
    """
    from factory.motion import topology
    faces = subject["faces"]
    region = subject["vertex_region"]
    edges = collections.defaultdict(set)
    for item in topology.triangulate(faces):
        a, b, c = item[0]
        for u, v in ((a, b), (b, c), (a, c)):
            edges[u].add(v)
            edges[v].add(u)
    bridges = [item[0] for item in topology.triangulate(faces)
               if {"thumb_body", "little"} <= {region.get(v) for v in item[0]}]
    thumb = sorted({v for t in bridges for v in t
                    if region.get(v) == "thumb_body"})
    ulnar = sorted({v for t in bridges for v in t
                    if region.get(v) == "little"})
    band = set(thumb) | set(ulnar)
    outward = sorted({n for v in ulnar for n in edges[v]
                      if n not in band and region.get(n) == "little"})
    return thumb, ulnar, outward, edges


def apply_crease_to_rest(subject, order, crease_mm):  # pragma: no cover
    """Perturb the REST frame in place, so a candidate can be designed
    before the single writer run is spent.

    Legitimate only because the probe recorded `deformation_facts` with
    no `use_deform_preserve_volume`, no envelopes and no modifier after
    the armature: the deformation is plain linear blend skinning, which
    is linear in the rest position, so re-skinning a moved rest vertex
    is exactly what Blender would do with it.
    """
    rest = [f for f in subject["frames"] if float(f["frac"]) == 0.0][0]
    position = {int(v): tuple(p) for v, p in rest["positions_mm"].items()}
    # `crease_field` is defined on METRES, the space the mesh is in, so
    # the millimetre rest frame is scaled into it and back rather than
    # the function growing a unit argument nobody would check.
    metres = {v: _mul(p, 0.001) for v, p in position.items()}
    field = crease_field(order, metres, crease_mm)
    for v, d in field.items():
        position[v] = _add(position[v], _mul(d, 1000.0))
    rest["positions_mm"] = {v: list(p) for v, p in position.items()}
    return len(field)


# ---------------------------------------------------------------------
# Blender driver
# ---------------------------------------------------------------------

def _stage(msg):                                  # pragma: no cover
    print(f"[handweb] {msg}", flush=True)


class HandWebError(RuntimeError):
    pass


def _resolve(kind):                               # pragma: no cover
    found = [o for o in bpy.data.objects if o.type == kind]
    if not found:
        raise HandWebError(f"no {kind} in this file")
    if kind == "MESH":
        return max(found, key=lambda o: len(o.data.vertices))
    if len(found) != 1:
        raise HandWebError(f"{len(found)} armatures in this file")
    return found[0]


def _digit_fraction(bones, side, digit, co):      # pragma: no cover
    """Position along a digit chain as a fraction of its own length.

    Done in armature space because that is the space the mesh is in, so
    no frame conversion stands between the mesh and the question "is this
    above the cut". The chain is root head -> tip tail, which is the
    projection `pinchfeasibility.project_vertex_fractions` performs.
    """
    chain = [bones[f"{side}{digit}{j}"]
             for j in ("Proximal", "Intermediate", "Distal")]
    root = tuple(chain[0].head_local)
    axis = _sub(tuple(chain[-1].tail_local), root)
    length = _norm(axis)
    if length <= 0.0:
        return None
    return _dot(_sub(co, root), _mul(axis, 1.0 / length)) / length


def derive_region(ob, arm, side, position):       # pragma: no cover
    """The band, derived from topology. Nothing here is a looked-up id."""
    names = {g.index: g.name for g in ob.vertex_groups}
    weights = [{names[e.group]: e.weight for e in v.groups
                if e.group in names} for v in ob.data.vertices]
    region_of = {i: label_of(row, side) for i, row in enumerate(weights)}
    region_of = {i: r for i, r in region_of.items() if r}
    faces = [tuple(p.vertices) for p in ob.data.polygons]

    bridges = bridging_faces(faces, region_of)
    edges = edges_of(faces)
    in_bridge = {v for f in bridges for v in f}

    def only(label):
        return lambda v: region_of.get(v) == label and v in in_bridge

    thumb_order, thumb_closed = order_loop(
        close_under_edges({v for f in bridges for v in f
                           if region_of.get(v) == "thumb"}, edges,
                          only("thumb")), edges)
    ulnar_order, ulnar_closed = order_loop(
        close_under_edges({v for f in bridges for v in f
                           if region_of.get(v) == "little"}, edges,
                          only("little")), edges)
    band = set(thumb_order) | set(ulnar_order)
    outward = sorted({n for v in ulnar_order for n in edges.get(v, ())
                      if n not in band and region_of.get(n) == "little"})
    return {"weights": weights, "region_of": region_of, "faces": faces,
            "edges": edges, "bridges": bridges,
            "thumb_order": thumb_order, "thumb_closed": thumb_closed,
            "ulnar_order": ulnar_order, "ulnar_closed": ulnar_closed,
            "outward": outward}


def survey_side(ob, arm, side, position, derived):  # pragma: no cover
    """Describe the region. Moves nothing, decides nothing."""
    thumb_order = derived["thumb_order"]
    ulnar_order = derived["ulnar_order"]
    edges = derived["edges"]
    bones = {b.name: b for b in arm.data.bones}

    band = set(thumb_order) | set(ulnar_order)
    rings, seen, frontier = [sorted(band)], set(band), set(band)
    for _ in range(3):
        nxt = {n for v in frontier for n in edges.get(v, ())} - seen
        if not nxt:
            break
        rings.append(sorted(nxt))
        seen |= nxt
        frontier = nxt

    key_blocks = {}
    keys = ob.data.shape_keys
    if keys:
        for name, block in keys.key_blocks.items():
            offsets = [_norm(_sub(tuple(block.data[v].co), position[v]))
                       for v in sorted(seen)]
            key_blocks[name] = {
                "vertices_offset_from_base": sum(1 for d in offsets
                                                 if d > 1e-9),
                "worst_offset_mm": max(offsets) * 1000.0 if offsets else 0.0}

    def ring_facts(order, digit):
        if not order:
            return None
        origin, normal, residual = loop_axis(order, position)
        radii = [_norm(_sub(position[v], origin)) for v in order]
        fracs = [_digit_fraction(bones, side, digit, position[v])
                 for v in order]
        fracs = [f for f in fracs if f is not None]
        return {"vertices": list(order), "centre_m": list(origin),
                "normal": list(normal), "max_plane_residual_m": residual,
                "radius_min_mm": min(radii) * 1000.0,
                "radius_max_mm": max(radii) * 1000.0,
                "digit": digit,
                "digit_fraction_min": min(fracs) if fracs else None,
                "digit_fraction_max": max(fracs) if fracs else None,
                "digit_fraction_spread": (max(fracs) - min(fracs))
                if fracs else None,
                "all_above_cut": (min(fracs) >= CUT) if fracs else None}

    # THE CLAIM THE BRIEF RESTS ON, TESTED. Every ring of the stack is
    # measured along the THUMB, not only the labelled-thumb one, so
    # "0.4681 is a foreign plane" is answered by its neighbours rather
    # than by the pooled fraction count that suggested it.
    stack = []
    for order in rings[:1] + rings[1:3]:
        for group in _split_rings(order, edges):
            if len(group) < 6:
                continue
            fracs = [_digit_fraction(bones, side, "Thumb", position[v])
                     for v in group]
            fracs = [f for f in fracs if f is not None]
            origin, _, residual = loop_axis(group, position)
            radii = [_norm(_sub(position[v], origin)) for v in group]
            stack.append({
                "vertices": sorted(group), "count": len(group),
                "thumb_fraction_min": min(fracs), "thumb_fraction_max": max(fracs),
                "thumb_fraction_spread": max(fracs) - min(fracs),
                "max_plane_residual_m": residual,
                "radius_mm": [min(radii) * 1000.0, max(radii) * 1000.0],
                "labels": sorted({derived["region_of"].get(v)
                                  for v in group}, key=str)})
    stack.sort(key=lambda row: row["thumb_fraction_min"])

    thumb_bones = {f"{side}Thumb{j}"
                   for j in ("Proximal", "Intermediate", "Distal")}
    return {
        "bridging_face_count": len(derived["bridges"]),
        "bridging_faces": [list(f) for f in derived["bridges"]],
        "loops_in_region": 2,
        "thumb_side_loop": list(thumb_order),
        "thumb_side_loop_is_one_closed_cycle": derived["thumb_closed"],
        "ulnar_loop": list(ulnar_order),
        "ulnar_loop_is_one_closed_cycle": derived["ulnar_closed"],
        "one_ring_outward_of_the_ulnar_loop": derived["outward"],
        "thumb_ring_facts": ring_facts(thumb_order, "Thumb"),
        "ulnar_ring_facts": ring_facts(ulnar_order, "Little"),
        "ulnar_ring_measured_along_the_thumb": ring_facts(ulnar_order,
                                                          "Thumb"),
        "lathe_stack_along_the_thumb": stack,
        "band_length_mm": (_norm(_sub(loop_axis(thumb_order, position)[0],
                                      loop_axis(ulnar_order, position)[0]))
                           * 1000.0) if thumb_order and ulnar_order else None,
        "thumb_chain_mass_by_ring": {
            str(min(order)): sum(
                w for b, w in derived["weights"][order[0]].items()
                if b in thumb_bones)
            for order in (derived["outward"], ulnar_order, thumb_order)
            if order},
        "shape_key_offsets_in_neighbourhood": key_blocks,
        "weights": {str(v): derived["weights"][v]
                    for v in sorted(band | set(derived["outward"]))},
        "region_label_counts": dict(
            collections.Counter(derived["region_of"].values())),
    }


def _split_rings(vertices, edges):                # pragma: no cover
    """Connected components of a vertex set under the mesh edges."""
    remaining = set(vertices)
    out = []
    while remaining:
        seed = remaining.pop()
        comp, frontier = {seed}, [seed]
        while frontier:
            v = frontier.pop()
            for n in edges.get(v, ()):
                if n in remaining:
                    remaining.discard(n)
                    comp.add(n)
                    frontier.append(n)
        out.append(sorted(comp))
    return out


def _per_side(text, cast=float):                  # pragma: no cover
    out = {}
    for chunk in (text or "").split(","):
        if not chunk.strip():
            continue
        name, _, value = chunk.partition("=")
        if not value.strip():
            continue
        out[name.strip()] = cast(value)
    return out


def _ramp(text):                                  # pragma: no cover
    return tuple(float(x) for x in text.split("|") if x.strip())


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser(prog="handweb")
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out")
    ap.add_argument("--report", required=True)
    ap.add_argument("--survey-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--sides", default="Left,Right")
    ap.add_argument("--crease-mm", default="",
                    help="per side, e.g. Left=-1.2,Right=-1.2; negative "
                         "draws the ulnar loop inward")
    ap.add_argument("--thumb-crease-mm", default="")
    ap.add_argument("--thumb-ramp", default="",
                    help="per side, e.g. Left=1.0|0.6 -- measured and "
                         "NOT delivered; see the module docstring")
    rest = argv
    if rest is None:
        rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(rest)

    sides = [s for s in args.sides.split(",") if s]
    crease = _per_side(args.crease_mm)
    thumb_crease = _per_side(args.thumb_crease_mm)
    ramps = _per_side(args.thumb_ramp, cast=_ramp)

    bpy.ops.wm.open_mainfile(filepath=args.blend)
    ob = _resolve("MESH")
    arm = _resolve("ARMATURE")
    me = ob.data
    n_base = len(me.vertices)
    base_co = [tuple(v.co) for v in me.vertices]
    position = dict(enumerate(base_co))
    polygons_before = [tuple(p.vertices) for p in me.polygons]
    uv_before = _uv_digest(me)
    weights_before = _weight_digest(ob)
    _stage(f"opened {n_base} verts, {len(polygons_before)} polygons")

    report = {
        "schema": SCHEMA,
        "subject": args.blend,
        "subject_sha256": hashlib.sha256(
            Path(args.blend).read_bytes()).hexdigest(),
        "base_vertices": n_base,
        "base_polygons": len(polygons_before),
        "survey_only": bool(args.survey_only),
        "crease_mm": crease,
        "thumb_crease_mm": thumb_crease,
        "thumb_ramp": {k: list(v) for k, v in ramps.items()},
        "digests_before": {"uv": uv_before, "weights": weights_before},
        "sides": {},
    }

    displacement, skinned = {}, {}
    for side in sides:
        _stage(f"derive {side}")
        derived = derive_region(ob, arm, side, position)
        survey = survey_side(ob, arm, side, position, derived)
        moved = {}
        moved.update(crease_field(derived["ulnar_order"], position,
                                  crease.get(side, 0.0)))
        moved.update(crease_field(derived["thumb_order"], position,
                                  thumb_crease.get(side, 0.0)))
        ramp = ramps.get(side)
        skin_ids = []
        if ramp:
            bones = {b.name: b for b in arm.data.bones}
            fractions = {}
            for v, label in derived["region_of"].items():
                digit = {"thumb": "Thumb", "little": "Little",
                         "index": "Index", "middle": "Middle"}.get(label)
                if digit:
                    fractions[v] = _digit_fraction(bones, side, digit,
                                                   position[v])
            rows = {v: dict(derived["weights"][v])
                    for v in derived["region_of"]}
            after, touched = thumb_ramp(
                rows, side, ramp, derived["thumb_order"], derived["edges"],
                fractions, protected=set())
            skinned.update({v: r for v, r in after.items()
                            if r != rows.get(v)})
            skin_ids = sorted(v for v in after if after[v] != rows.get(v))
            survey["thumb_ramp_touched"] = touched
        scope = declared_scope(moved, skin_ids)
        survey["declared_edit_scope"] = scope
        survey["declared_displacement_mm"] = {
            str(v): _norm(d) * 1000.0 for v, d in sorted(moved.items())}
        report["sides"][side] = survey
        displacement.update(moved)

    report["declared_geometry_vertices"] = sorted(displacement)
    report["declared_skinning_vertices"] = sorted(skinned)

    if args.survey_only or (not displacement and not skinned):
        _write(report, args.report)
        print("HAND_WEB_SURVEY_OK", n_base)
        return 0

    # -- apply, then rewrite what depends on it -------------------------
    keys = me.shape_keys
    block_names = list(keys.key_blocks.keys()) if keys else []
    offsets_before = _key_offsets(me, base_co)

    _stage(f"applying {len(displacement)} displacements")
    for v, d in displacement.items():
        me.vertices[v].co = Vector(_add(base_co[v], d))

    # SHAPE KEYS, EXPLICITLY. Every block gets the SAME displacement on
    # the SAME vertices, so each block's offset from the base is
    # unchanged by construction rather than by bmesh's interpolation.
    for name in block_names:
        block = keys.key_blocks[name]
        if len(block.data) != n_base:
            raise HandWebError(
                f"key block {name!r} is {len(block.data)} long, "
                f"mesh is {n_base}")
        for v, d in displacement.items():
            block.data[v].co = Vector(_add(tuple(block.data[v].co), d))
    me.update()

    if skinned:
        _stage(f"writing {len(skinned)} weight rows")
        _write_weights(ob, skinned)

    offsets_after = _key_offsets(me, [tuple(v.co) for v in me.vertices])
    report["shape_key_blocks"] = len(block_names)
    report["shape_key_offsets_before"] = offsets_before
    report["shape_key_offsets_after"] = offsets_after
    report["shape_key_offsets_unchanged"] = offsets_before == offsets_after
    report["shape_keys_set_from"] = (
        "each block's own coordinate plus the SAME authored displacement, "
        "so every block's offset from the base mesh is bit-identical")
    report["weights_set_from"] = (
        "unchanged -- no vertex group was written" if not skinned else
        "an explicit rewrite of the ramped rows; every other row untouched")
    report["uv_set_from"] = (
        "not touched -- no loop was created, destroyed or reordered")

    # -- verify the promises, rather than repeat them -------------------
    polygons_after = [tuple(p.vertices) for p in me.polygons]
    report["polygons_identical"] = polygons_after == polygons_before
    report["vertex_count_identical"] = len(me.vertices) == n_base
    report["topology_changed"] = not (report["polygons_identical"]
                                      and report["vertex_count_identical"])
    report["correspondence_record"] = (
        None if not report["topology_changed"] else
        "REQUIRED AND ABSENT -- this operator must not change topology")
    report["digests_after"] = {"uv": _uv_digest(me),
                               "weights": _weight_digest(ob)}
    report["uv_unchanged"] = report["digests_after"]["uv"] == uv_before
    report["weights_unchanged"] = (
        report["digests_after"]["weights"] == weights_before)

    declared = set(displacement)
    outside, worst_outside = 0, 0.0
    inside_error = 0.0
    for i in range(n_base):
        d = _norm(_sub(base_co[i], tuple(me.vertices[i].co)))
        if i in declared:
            inside_error = max(
                inside_error, abs(d - _norm(displacement[i])))
        elif d > 1e-8:
            outside += 1
            worst_outside = max(worst_outside, d * 1000.0)
    report["undeclared_vertices_that_moved"] = outside
    report["worst_undeclared_move_mm"] = worst_outside
    report["worst_declared_displacement_error_mm"] = inside_error * 1000.0
    report["every_edited_vertex_is_declared"] = (outside == 0)

    if not args.dry_run:
        from blender_scripts.authoring import stage_report
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(out), copy=True,
                                    compress=False)
        report["out"] = str(out)
        report["output"] = stage_report.output_record(out)
        report["stage_report"] = str(stage_report.write_stage_report(
            out, stage="hand/handweb",
            extra={"schema": SCHEMA, "subject": report["subject"],
                   "subject_sha256": report["subject_sha256"],
                   "crease_mm": crease}))

    _write(report, args.report)
    print("HAND_WEB_OK", n_base, len(displacement), len(skinned))
    return 0


def _write(report, path):                         # pragma: no cover
    rp = Path(path)
    rp.parent.mkdir(parents=True, exist_ok=True)
    with open(rp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(report, indent=1, sort_keys=True) + "\n")


def _uv_digest(me):                               # pragma: no cover
    layer = me.uv_layers.active
    if layer is None:
        return None
    return digest_rows([[round(c, 9) for c in d.uv] for d in layer.data])


def _weight_digest(ob):                           # pragma: no cover
    names = {g.index: g.name for g in ob.vertex_groups}
    return digest_rows([
        sorted((names[e.group], round(e.weight, 9)) for e in v.groups
               if e.group in names) for v in ob.data.vertices])


def _key_offsets(me, reference):                  # pragma: no cover
    keys = me.shape_keys
    if not keys:
        return {}
    return {name: digest_rows(
        [[round(x, 9) for x in _sub(tuple(d.co), reference[i])]
         for i, d in enumerate(block.data)])
        for name, block in keys.key_blocks.items()}


def _write_weights(ob, rows):                     # pragma: no cover
    groups = {g.name: g for g in ob.vertex_groups}
    for vertex, row in rows.items():
        for name, group in groups.items():
            if name not in row:
                try:
                    group.remove([vertex])
                except RuntimeError:
                    pass
        for name, weight in row.items():
            group = groups.get(name)
            if group is None:
                group = ob.vertex_groups.new(name=name)
                groups[name] = group
            group.add([vertex], float(weight), "REPLACE")


# ---------------------------------------------------------------------
# `--mode measure` -- the host-side bench, run WITHOUT Blender.
# ---------------------------------------------------------------------

def _load_inputs(probe_path, weights_path, pads_path=None):  # pragma: no cover
    """Everything the scorer needs, each item hashed where it is read."""
    repo = REPO_ROOT
    lead = Path("C:/Projects/vrchat-avatar-factory/builds/_lead/z25")

    def load(path):
        raw = Path(path).read_bytes()
        return json.loads(raw), hashlib.sha256(raw).hexdigest()

    probe, probe_sha = load(probe_path or (lead / "posed-hand.json"))
    weights, weights_sha = load(weights_path or (
        lead / "deformation-20260907T000000Z" / "deform-probe.json"))
    # THE PAD DOCUMENT IS CANDIDATE-BOUND AND `from_probe_documents`
    # enforces it: a pad table derived from another mesh may not
    # certify this one. A changed candidate therefore arrives with a
    # freshly derived pad table from `pad_coordinates_probe.py`, not
    # with the interlock switched off.
    pads, pads_sha = load(pads_path or (
        repo / "docs/r14/evidence/z24-pad-coordinates"
               "/pad-coordinates.json"))
    geom, geom_sha = load(repo / "tests/fixtures/motion"
                                 "/zyvrax-thumb-pinch-geometry-8.4.0.json")
    cfg, cfg_sha = load(lead / "candidate-config.json")
    allow, allow_sha = load(repo / "docs/r14/evidence/z25-evaluated-refinement"
                                   "/collar-allowance.json")
    return {"probe": probe, "weights": weights, "pads": pads, "geom": geom,
            "cfg": cfg, "allow": allow,
            "digests": {"probe": probe_sha, "weights": weights_sha,
                        "pads": pads_sha, "geometry": geom_sha,
                        "config": cfg_sha, "allowance": allow_sha}}


def measure_main(args):                           # pragma: no cover
    from factory.motion import pinchcontinuity as cont
    from factory.motion import pinchfeasibility as pf

    inputs = _load_inputs(args.probe, args.weights, args.pads)
    crease = _per_side(args.crease_mm)
    report = {"schema": "af-hand-web-measure/1",
              "producer": "blender_scripts/authoring/hand/handweb.py",
              "producer_sha256": hashlib.sha256(
                  Path(__file__).resolve().read_bytes()).hexdigest(),
              "read_only": True,
              "inputs": inputs["digests"],
              "candidate_sha256": (inputs["probe"].get("subject") or {}).get(
                  "candidate_sha256"),
              "weights_candidate_sha256": (
                  inputs["weights"].get("subject") or {}).get(
                      "candidate_sha256"),
              "deformation_facts": inputs["weights"].get("deformation_facts"),
              "crease_mm": crease,
              "profile": args.profile,
              "sides": {}}

    for side in SIDES:
        subject = pf.from_probe_documents(
            inputs["probe"], inputs["pads"], side, {},
            probe_sha256=inputs["digests"]["probe"],
            pads_sha256=inputs["digests"]["pads"], opposition_facts={},
            opposition_thresholds={"gate_eligible": False})
        chains = inputs["geom"]["sides"][side]["rest_chain_palm_mm"]
        subject["vertex_fraction"] = pf.derive_vertex_fractions(
            subject, chains)
        thumb, ulnar, outward, _edges = derived_loops(subject)
        moved = 0
        if crease.get(side):
            moved = apply_crease_to_rest(subject, ulnar, crease[side])
        joints = cont.hand_joints(chains, inputs["cfg"][side],
                                  inputs["cfg"]["finger_table"])
        ids = [int(v) for v in inputs["weights"]["sides"][side]["vertex_ids"]]
        base = {v: dict(r) for v, r in
                zip(ids, inputs["weights"]["sides"][side]["deform_weights"])}
        if args.profile == "frozen":
            weights, digest, spec, caps = frozen_profile(
                base, subject, chains, side)
        else:
            weights, digest, spec, caps = base, None, None, None

        # THE ALLOWANCE IS REBUILT FROM THIS CANDIDATE'S OWN REST FRAME.
        # Scoring a changed rest geometry against a collar derived from
        # the old one would be the "old ids certify new geometry" error
        # the brief names, so both are reported and neither is dropped.
        rest = [f for f in subject["frames"] if float(f["frac"]) == 0.0][0]
        rest_measured = pf.analyse_collisions(
            subject["faces"], rest["positions_mm"], subject["vertex_region"],
            subject["vertex_fraction"])
        rest_measured["frac"] = 0.0
        rebuilt = pf.build_collar_allowance(
            rest_measured, subject["faces"], subject["vertex_region"],
            subject["vertex_fraction"])
        frozen_side = inputs["allow"]["sides"][side]

        rows = {}
        for name, allowance in (("frozen_allowance", frozen_side),
                                ("rebuilt_allowance", rebuilt)):
            scored = measure_side(subject, joints, weights, allowance, side)
            rows[name] = {k: (sorted(v) if isinstance(v, set) else v)
                          for k, v in scored.items()}
            rows[name]["physical_count"] = len(scored["physical"])
            rows[name]["forbidden_count"] = len(scored["forbidden"])
            rows[name]["thumb_involved_count"] = len(scored["thumb_involved"])
            rows[name].pop("physical")
            rows[name]["forbidden"] = [str(k) for k in
                                       sorted(scored["forbidden"], key=str)]
            rows[name]["_physical_keys"] = [str(k) for k in
                                            sorted(scored["physical"],
                                                   key=str)]

        report["sides"][side] = {
            "loops": {"thumb_side": thumb, "ulnar": ulnar,
                      "one_ring_outward": outward},
            "crease_vertices_moved": moved,
            "weight_digest": digest,
            "profile_spec": spec,
            "profile_caps": caps,
            "collar_counts_rebuilt": rebuilt["counts"],
            "collar_counts_frozen": frozen_side["counts"],
            "collar_rebuilt_matches_frozen": (
                rebuilt.get("canonical_sha256")
                == frozen_side.get("canonical_sha256")),
            "scored": rows,
        }

    _write(report, args.out)
    for side in SIDES:
        row = report["sides"][side]["scored"]["frozen_allowance"]
        print(f"{side:6s} physical={row['physical_count']:5d} "
              f"forbidden={row['forbidden_count']:3d} "
              f"thumb_involved={row['thumb_involved_count']:3d} "
              f"non_thumb={row['non_thumb']:3d} "
              f"above_cut={row['above_cut']:2d} "
              f"gap={row['min_pad_gap_mm']:.4f} "
              f"digest={str(report['sides'][side]['weight_digest'])[:12]}")
    print("HAND_WEB_MEASURE_OK")
    return 0


# ---------------------------------------------------------------------
# `--mode boards` -- MATCHED before/after renders.
#
# The camera, the lighting and the render settings are `handboards.py`'s
# and `lb_retopo.common`'s, called rather than copied, because a
# side-by-side that changes the framing or the lighting is comparing two
# framings. The frames come from the RIG, and no bone moves in this
# repair, so the base and the candidate are framed identically by
# construction rather than by care.
#
# The POSE is `posed_hand_probe._apply_pose`, the same function that
# produced the numbers -- so the rendered fold is the fold that was
# measured, not a similar-looking one.
# ---------------------------------------------------------------------

def boards_main(args):                            # pragma: no cover
    from blender_scripts.authoring.hand import handboards as hb
    from blender_scripts.authoring.lb_retopo import common as cm
    from factory.motion import probeconfig
    sys.path.insert(0, str(REPO_ROOT / "blender_scripts" / "qa"))
    import posed_hand_probe as php

    raw = Path(args.config).read_bytes()
    spec = probeconfig.normalise(json.loads(raw), legacy_samples=33)
    fractions = [float(x) for x in args.fractions.split(",") if x.strip()]

    bpy.ops.wm.open_mainfile(filepath=args.blend)
    ob = _resolve("MESH")
    arm = _resolve("ARMATURE")
    bones = arm.data.bones
    palm = php._canonical_frame({b.name: b for b in bones})

    cm.setup_world()
    cm.add_lights(cm.world_bounds([o for o in bpy.data.objects
                                   if o.type == "MESH"]), prefix="z28")

    # Band centres, derived at REST before anything is posed.
    position = dict(enumerate(tuple(v.co) for v in ob.data.vertices))
    centres, loops = {}, {}
    for side in SIDES:
        derived = derive_region(ob, arm, side, position)
        band = derived["thumb_order"] + derived["ulnar_order"]
        centres[side] = _centroid([position[v] for v in band])
        loops[side] = {"thumb_side": derived["thumb_order"],
                       "ulnar": derived["ulnar_order"]}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []

    def shoot(name, centre, direction, ortho, tag):
        data = bpy.data.cameras.new(name)
        data.type = "ORTHO"
        data.ortho_scale = ortho
        cam = bpy.data.objects.new(name, data)
        bpy.context.collection.objects.link(cam)
        origin = Vector(centre)
        cam.location = origin + Vector(direction).normalized() * 2.0
        cam.rotation_euler = (origin - cam.location).to_track_quat(
            "-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        path = out_dir / f"{args.label}-{tag}.png"
        cm.render_to(str(path), cam, px=hb.RENDER_PX, exposure=-1.0)
        frames.append({"label": args.label, "tag": tag, "path": str(path),
                       "sha256": cm.sha256_file(path),
                       "ortho_scale_m": round(ortho, 6),
                       "camera_direction": [round(c, 6)
                                            for c in direction],
                       "camera_centre_m": [round(c, 6) for c in centre]})
        bpy.data.objects.remove(cam, do_unlink=True)

    for frac in fractions:
        for side in SIDES:
            php._apply_pose(arm, side, spec["sides"][side][0]["pose"],
                            frac, palm[side], spec["finger_table"])
        bpy.context.view_layer.update()
        key = f"f{frac:.5f}".replace(".", "p")
        for side in SIDES:
            frame = hb.hand_frame(bones, side)
            s, n = frame["s"], frame["n"]
            for vname, direction in hb.views_for(frame):
                shoot(f"z28_{side}_{vname}", frame["centre"], direction,
                      frame["span"] * hb.FRAME_SPAN,
                      f"{side.lower()}-hand-{vname}-{key}")
            for vname, direction in (("palmar", _mul(n, -1.0)),
                                     ("dorsal", n), ("lateral", s)):
                shoot(f"z28_{side}_web_{vname}", centres[side], direction,
                      args.web_span_mm / 1000.0,
                      f"{side.lower()}-web-{vname}-{key}")
        if frac in (fractions[0], args.arm_fraction):
            for side in SIDES:
                frame = hb.hand_frame(bones, side)
                shoulder = tuple(bones[f"{side}UpperArm"].head_local) \
                    if f"{side}UpperArm" in bones else \
                    tuple(bones[f"{side}Hand"].head_local)
                hand = tuple(bones[f"{side}Hand"].head_local)
                centre = _mul(_add(shoulder, hand), 0.5)
                span = max(_norm(_sub(shoulder, hand)) * 1.6, 0.2)
                shoot(f"z28_{side}_arm", centre, _mul(frame["n"], -1.0),
                      span, f"{side.lower()}-arm-palmar-{key}")

    record = {"schema": "af-hand-web-boards/1", "subject": args.blend,
              "subject_sha256": hashlib.sha256(
                  Path(args.blend).read_bytes()).hexdigest(),
              "label": args.label, "render_px": hb.RENDER_PX,
              "fractions": fractions, "mesh": ob.name,
              "config_sha256": hashlib.sha256(raw).hexdigest(),
              "pose_producer": "posed_hand_probe._apply_pose",
              "camera_producer": "handboards.hand_frame / views_for",
              "band_centres_m": {k: list(v) for k, v in centres.items()},
              "band_loops": loops, "frames": frames}
    _write(record, args.index)
    print("HAND_WEB_BOARDS_OK", args.label, len(frames))
    return 0


def boards_cli(argv=None):                        # pragma: no cover
    ap = argparse.ArgumentParser(prog="handweb-boards")
    ap.add_argument("--mode", required=True, choices=("boards",))
    ap.add_argument("--blend", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--fractions", default="0.0,0.3125,0.40625,0.5")
    ap.add_argument("--arm-fraction", type=float, default=0.40625)
    ap.add_argument("--web-span-mm", type=float, default=160.0)
    return boards_main(ap.parse_args(argv))


def measure_cli(argv=None):                       # pragma: no cover
    ap = argparse.ArgumentParser(prog="handweb-measure")
    ap.add_argument("--mode", required=True, choices=("measure",))
    ap.add_argument("--probe")
    ap.add_argument("--weights")
    ap.add_argument("--pads")
    ap.add_argument("--out", required=True)
    ap.add_argument("--crease-mm", default="")
    ap.add_argument("--profile", default="frozen",
                    choices=("frozen", "none"))
    return measure_main(ap.parse_args(argv))


if __name__ == "__main__":                        # pragma: no cover
    _argv = (sys.argv[sys.argv.index("--") + 1:]
             if "--" in sys.argv else sys.argv[1:])
    if "--mode" in _argv:
        _mode = _argv[_argv.index("--mode") + 1]
        if _mode == "boards":
            try:
                raise SystemExit(boards_cli(_argv))
            except SystemExit:
                raise
            except BaseException:
                traceback.print_exc()
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(3)
        raise SystemExit(measure_cli(_argv))
    try:
        _rc = main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
