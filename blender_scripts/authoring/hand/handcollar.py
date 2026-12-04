"""AUTHOR the Zyvrax thumb/palm COLLAR's skinning -- the band where the
thumb's tube leaves the hand -- and declare the two neighbouring domains
this lane also holds without editing them.

    blender --background --factory-startup --python handcollar.py --
        --blend <in.blend> --out <out.blend> --report <report.json>
        [--mode <name>] [--expect-domain <json>] [--survey-only] [--dry-run]

    python handcollar.py --mode derive --out <json>          # host bench
    python handcollar.py --mode variants --out <json>        # host bench

WHY THIS OPERATOR EXISTS.

z29 scored the DELIVERED weights -- the field the avatar actually ships,
with no `cap_out` -- and found Left 1394 / Right 740 forbidden crossings,
of which only 15 a hand lie in the thumb shaft it was allowed to edit.
61 of the Left's 97 offending vertices carry EXACTLY ZERO thumb mass and
42 are palm. Gary's 2026-09-07 authorisation adds the thumb/palm collar
transition on both hands to this lane's scope.

WHAT THE DEFECT ACTUALLY IS, MEASURED, AND THE TWO FRAMINGS THAT ARE
WRONG.

  NOT "the thumb dives into the palm". `above_cut` is 0 on both hands:
  every single one of the 1394 / 740 is an `ATTACHMENT_*` crossing, i.e.
  a crossing the classifier already found to stay BELOW the 0.35
  attachment cut. Nothing reaches above it.

  NOT "the thumb collar's influence step is anomalous". It is not. All
  four digits' first palm ring carries EXACTLY ZERO of that digit
  (measured: mean digit mass 0.0000 for thumb, index, middle and little
  alike), and the thumb's blend band is 19.0% of its carried vertices
  against index 15.4%, middle 21.5%, little 27.6%. Every collar in this
  hand is a cliff. That refutation is kept in the record because it was
  this lane's opening hypothesis.

  WHAT IT IS. `classify_against_collar` allows a below-cut crossing only
  when BOTH triangles are in the collar the crossing names. 1239 of the
  Left's 1394 and 631 of the Right's 740 have EXACTLY ONE half inside;
  the other half is one to four shared-edge hops outside it, and 813 /
  631 of those are at hop ONE. The whole defect resolves to 49 distinct
  triangles over 70 vertices on the Left and 36 over 67 on the Right --
  the ring immediately outside the authored collar, on both the thumb
  side and the palm side of the same seam.

  `COLLAR_RING_K = 1` names this in the instrument itself: "Migration
  beyond one ring is the collar folding into the palm, which is a
  weighting defect and is reported as one."

WHAT THIS OPERATOR DOES.

  THE DOMAIN IS DERIVED, NEVER LISTED. A vertex is in the thumb/palm
  collar domain iff

    * it lies within `HOPS` shared-edge hops of a SEAM EDGE -- an edge
      whose two endpoints straddle the thumb chain's `LABEL_FLOOR`
      influence contour, which is the transition itself and not a
      neighbourhood of a chosen point; AND
    * its thumb-chain fraction is undefined (it is palm) or strictly
      BELOW ZERO -- proximal to the CMC head, so the domain is the base
      the tube emerges from; AND
    * it carries NO mass of any foreign digit chain. A thumb/palm collar
      is where the thumb meets the HAND. A vertex a second digit also
      carries is on a digit-to-digit bridge, which is a different domain
      with a different owner; AND
    * it is not a pad vertex, because a pad is a measurement surface.

  The foreign-mass clause is what makes domain 1 DISJOINT FROM DOMAIN 2
  BY CONSTRUCTION rather than by subtracting a list. Without it the band
  reaches six vertices a hand that lie on z29's own shaft rings -- ring B
  members whose LITTLE-chain fraction is negative (28742 at -0.0210,
  28743 at -0.0697, 28744 at -0.0572) and so pass the fraction clause
  honestly while being thumb/little web and not thumb/palm collar at all.
  Two domains that overlap are one domain with two names.

  The band is reported split by SIDE OF THE SEAM (thumb-side vs
  palm-side) and by hop distance, because those are the two things a
  correction acts on differently.

  THE EDIT is a monotone decay of thumb-chain influence outward from the
  seam across the palm side, and its complement inward across the thumb
  side, so the velocity field is continuous across a fold that currently
  has a step in it. It is NOT a Laplacian smoothing pass and NOT a
  cap-strength scale: both of those are refuted in
  `Chronicle.by_type("lesson_retained")` and neither is restarted here.
  Nor could either have reached this band -- z21's editable-set predicate
  admits a vertex only from a triangle carrying two or more non-palm
  digits, and a thumb/palm collar triangle carries one.

  The COMPLEMENT is a separate axis from the RAMP, because z29 paid for
  that lesson: V2 and V4 differed only in who carried the complement and
  moved the score in opposite directions.

WHAT IT DELIBERATELY DOES NOT DO: no bone moves, no vertex moves, no
face is created or destroyed, no vertex is relabelled, no gate,
threshold, cut, allowance or label floor is touched, `cap_out` is
neither applied nor redefined, no certificate is issued and nothing is
promoted. Gary is the visual gate.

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
except ImportError:                               # pragma: no cover
    bpy = None

SCHEMA = "af-hand-collar/1"
SIDES = ("Left", "Right")

#: The digit chains of this rig. Four digits is owner-permanent; the
#: frozen `vrchat-humanoid-v2` core is 48 bones and this is not the
#: place that decides either.
DIGITS = ("Thumb", "Index", "Middle", "Little")
JOINTS = ("Proximal", "Intermediate", "Distal")

#: The parent every digit chain hangs from. UNDRIVEN in the pinch/curl
#: trajectory, so weight on it means "stay at rest".
PARENT = "Hand"

#: `posed_hand_probe.py`'s dominant-influence labelling floor, carried
#: here as the CONTOUR the seam is defined by. It is NOT redefined and
#: NOT lowered: this module reads it, and the one thing it must never do
#: is move a weight in order to keep a label on the right side of it.
LABEL_FLOOR = 0.5

#: How many shared-edge hops from a seam edge the collar band reaches.
#: One is the ring the instrument already allows and the ring the defect
#: is measured in; two is the first ring beyond it. Stated as the default
#: and re-derived, never as a tuned number.
HOPS = 2

#: A vertex whose own-chain fraction is at or above this is on the SHAFT,
#: not on the collar, and belongs to z29's domain. Zero, because the
#: chain fraction is measured from the CMC head: negative means proximal
#: to it, which is the hand the tube emerges from.
SHAFT_FRACTION_FLOOR = 0.0

#: Region labels that are not digits.
NON_DIGIT = ("palm",)
#: Pad labels. A pad is a measurement surface and is never edited.
PAD_LABELS = ("thumb_pad", "index_pad")

#: Rows are renormalised to this tolerance and asserted.
NORMALISE_TOL = 1e-9


class HandCollarError(RuntimeError):
    pass


# ---------------------------------------------------------------------
# Pure geometry / weights. No bpy, so the unit suite drives all of it.
# ---------------------------------------------------------------------

def chain_bones(side, digit):
    """The three deform bones of one digit chain, root first."""
    return tuple("{0}{1}{2}".format(side, digit, j) for j in JOINTS)


def chain_mass(row, bones):
    """The summed weight a row gives one chain."""
    return sum(float(w) for b, w in (row or {}).items() if b in bones)


def edges_of(faces):
    """Undirected vertex adjacency from a face table."""
    edges = collections.defaultdict(set)
    for face in faces:
        members = [int(v) for v in face]
        for index, vertex in enumerate(members):
            other = members[(index + 1) % len(members)]
            edges[vertex].add(other)
            edges[other].add(vertex)
    return {v: sorted(n) for v, n in edges.items()}


def seam_edges(weights, edges, side, digit, floor=LABEL_FLOOR):
    """Every edge whose endpoints straddle a digit's influence contour.

    THE SEAM IS THE TRANSITION, not a neighbourhood of a chosen vertex.
    Two adjacent vertices on one continuous surface, one of which the
    digit carries and one of which it does not, are the place where the
    surface has a step in its velocity field. Derived from the weights
    and the topology alone.
    """
    bones = set(chain_bones(side, digit))
    mass = {v: chain_mass(weights.get(v), bones) for v in edges}
    out = []
    for a, neighbours in sorted(edges.items()):
        for b in neighbours:
            if a >= b:
                continue
            lo, hi = sorted((mass.get(a, 0.0), mass.get(b, 0.0)))
            if lo < floor <= hi:
                out.append((a, b))
    return sorted(out)


def hop_distance(seed, edges, limit):
    """Shared-edge hop distance from a seed set, capped at `limit`."""
    dist = {v: 0 for v in seed}
    frontier = sorted(seed)
    step = 0
    while frontier and step < limit:
        step += 1
        following = []
        for vertex in frontier:
            for other in edges.get(vertex, ()):
                if other not in dist:
                    dist[other] = step
                    following.append(other)
        frontier = following
    return dist


def foreign_digit_mass(row, side, own_digit):
    """Weight held by any digit chain that is not this vertex's own."""
    total = 0.0
    for digit in DIGITS:
        if digit == own_digit:
            continue
        total += chain_mass(row, set(chain_bones(side, digit)))
    return total


def collar_band(weights, edges, side, digit, region_of, fraction_of, *,
                hops=HOPS, floor=LABEL_FLOOR,
                shaft_floor=SHAFT_FRACTION_FLOOR,
                foreign_floor=0.0):
    """The DECLARED thumb/palm collar domain, as a criterion.

    Returns ``{vertex: {"hop": int, "seam_side": "thumb"|"palm",
    "chain_mass": float}}``. The four clauses are exactly the ones the
    module docstring states, and each is applied here rather than being
    described anywhere else:

    1. within `hops` shared-edge hops of a seam edge;
    2. own-chain fraction undefined (palm) or strictly below
       `shaft_floor`, so the domain is the base and not the shaft;
    3. no foreign-digit mass, which makes it disjoint from the
       digit-to-digit domains rather than overlapping them;
    4. not a pad vertex.
    """
    bones = set(chain_bones(side, digit))
    seam = seam_edges(weights, edges, side, digit, floor)
    if not seam:
        return {}
    seed = {v for edge in seam for v in edge}
    dist = hop_distance(seed, edges, hops)
    out = {}
    for vertex, hop in sorted(dist.items()):
        label = region_of.get(vertex)
        if label in PAD_LABELS:
            continue
        fraction = fraction_of.get(vertex)
        if fraction is not None and float(fraction) >= shaft_floor:
            continue
        row = weights.get(vertex)
        if foreign_digit_mass(row, side, digit) > foreign_floor:
            continue
        mass = chain_mass(row, bones)
        out[vertex] = {"hop": hop,
                       "seam_side": "thumb" if mass >= floor else "palm",
                       "chain_mass": mass,
                       "region": label}
    return out


def decay(hop, hops, peak):
    """The monotone field the band carries, outward from the seam.

    Linear in hop distance and pinned to zero one hop beyond the band, so
    the value at the outer edge of the domain matches the untouched
    surface exactly and the edit introduces no new step of its own. A
    field that ends at a nonzero value would move the discontinuity
    rather than remove it.
    """
    if hops <= 0:
        raise HandCollarError("a band needs at least one hop")
    if hop < 0:
        raise HandCollarError("hop distance may not be negative")
    if hop > hops:
        return 0.0
    return peak * (1.0 - hop / float(hops + 1))


def normalise(row, tol=NORMALISE_TOL):
    """Nonnegative and summing to one, or a stated failure."""
    clean = {b: float(w) for b, w in (row or {}).items() if float(w) > 0.0}
    total = sum(clean.values())
    if total <= 0.0:
        raise HandCollarError("row has no positive mass")
    out = {b: w / total for b, w in clean.items()}
    if abs(sum(out.values()) - 1.0) > tol:
        raise HandCollarError("row failed to normalise")
    return out


def blend_row(row, side, digit, target, *, to_parent=True):
    """Give a row `target` of one digit chain and place the complement.

    `target` is the chain's TOTAL. An existing split within the chain is
    preserved in proportion, so the intra-chain blend the mesh already
    has is never invented anew; a row with no existing chain mass
    receives it on the chain ROOT, which is the bone the collar hangs
    from.

    `to_parent` chooses the COMPLEMENT and is a SEPARATE AXIS from the
    target, because z29 measured that the two move the score in opposite
    directions: V2 and V4 differed only here, 1473/826 against 1377/707.
    True hands the complement to the undriven parent; False hands it back
    to whatever already carries the vertex, in proportion.
    """
    bones = set(chain_bones(side, digit))
    parent = "{0}{1}".format(side, PARENT)
    current = {b: float(w) for b, w in (row or {}).items()
               if float(w) > 0.0}
    own = {b: w for b, w in current.items() if b in bones}
    own_mass = sum(own.values())
    if target is None:
        target = own_mass
    target = max(0.0, min(1.0, float(target)))
    if own_mass > 0.0:
        scale = target / own_mass
        kept = {b: w * scale for b, w in own.items()}
    elif target > 0.0:
        kept = {chain_bones(side, digit)[0]: target}
    else:
        kept = {}
    remainder = max(0.0, 1.0 - target)
    new = dict(kept)
    if remainder <= 0.0:
        return normalise(new)
    others = {b: w for b, w in current.items() if b not in bones}
    total_other = sum(others.values())
    if to_parent or total_other <= 0.0:
        new[parent] = new.get(parent, 0.0) + remainder
    else:
        for bone, weight in others.items():
            new[bone] = new.get(bone, 0.0) + remainder * (weight / total_other)
    return normalise(new)


def author_collar(weights, band, side, digit, *, hops=HOPS, peak=0.0,
                  relief=0.0, to_parent=False, cap=None):
    """Apply the monotone field over a declared band. Returns rows CHANGED.

    Two coefficients, one per side of the seam, because they are two
    different statements and must be separable:

    `peak`   how much of the digit chain the PALM side of the seam takes
             at hop 0, decaying outward. This is the thenar following
             the metacarpal instead of standing still.
    `relief` how much of the digit chain the THUMB side of the seam GIVES
             UP at hop 0, decaying inward, handed to the complement. This
             is the tube's own base blending into the hand.

    `cap` is an upper bound on any SINGLE bone's weight in an edited row.
    It exists so the operator can be asked what a bounded edit does, and
    it is reported; it is never set in order to keep a vertex on one side
    of a labelling floor. Every consequence for the labels is measured
    and stated separately instead.
    """
    changed = {}
    for vertex, entry in sorted(band.items()):
        row = weights.get(vertex)
        if not row:
            continue
        amount = decay(entry["hop"], hops,
                       peak if entry["seam_side"] == "palm" else relief)
        if amount <= 0.0:
            continue
        if entry["seam_side"] == "palm":
            target = min(1.0, entry["chain_mass"] + amount)
        else:
            target = max(0.0, entry["chain_mass"] - amount)
        new = blend_row(row, side, digit, target, to_parent=to_parent)
        if cap is not None:
            worst = max(new.values())
            if worst > cap:
                new = normalise({b: min(w, cap) for b, w in new.items()})
        if new != row:
            changed[vertex] = new
    return changed


def declared_scope(geometry_vertices, skinning_vertices):
    """The edit scope, stated before anything is written.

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


def weight_field_digest(weights, places=6):
    """A digest of a weight FIELD, quantised before hashing.

    Quantised because `weight_digest` being blind to dict insertion order
    is already a paid-for lesson in this repo: two processes can match a
    digest bit for bit and still skin a vertex 1e-15 mm apart.
    """
    table = [[int(v)] + sorted((b, round(float(w), places))
                               for b, w in sorted(weights[v].items()))
             for v in sorted(weights)]
    return digest_rows(table)


def dominant_label(row, side, floor=LABEL_FLOOR):
    """`posed_hand_probe._surface_index`'s label rule, reproduced.

    A vertex is labelled by the FIRST region, in the probe's own order,
    that holds a SINGLE bone at or above the floor. A vertex holding no
    such bone is labelled None -- and the probe drops it from the region
    map with no error, which is how an authored weight field can shrink
    the subject it is scored on. Reproduced here so that consequence can
    be MEASURED rather than discovered later.
    """
    order = (("thumb", chain_bones(side, "Thumb")),
             ("index", chain_bones(side, "Index")),
             ("middle", chain_bones(side, "Middle")),
             ("little", chain_bones(side, "Little")),
             ("palm", ("{0}{1}".format(side, PARENT),)))
    for label, bones in order:
        for bone in bones:
            if float((row or {}).get(bone, 0.0)) >= floor:
                return label
    return None


def coverage(before_labels, after_labels):
    """Vertex-identity coverage between two labellings.

    NOT equal counts. A vertex that leaves the labelled set is named, a
    vertex that joins it is named, and a vertex that changes region is
    named, because a score computed on a smaller subject falls for a
    bookkeeping reason and reads as progress.
    """
    before = {v for v, label in before_labels.items() if label is not None}
    after = {v for v, label in after_labels.items() if label is not None}
    moved = sorted(v for v in (before & after)
                   if before_labels[v] != after_labels[v])
    return {
        "before_labelled": len(before),
        "after_labelled": len(after),
        "counts_equal": len(before) == len(after),
        "lost": sorted(before - after),
        "gained": sorted(after - before),
        "relabelled": [{"vertex": v, "from": before_labels[v],
                        "to": after_labels[v]} for v in moved],
        "identity_preserved": not (before - after) and not (after - before),
        "why": ("equal counts do not establish coverage: a lost vertex and "
                "a gained vertex cancel in a total and are two defects"),
    }


def face_coverage(faces, labels):
    """Which faces survive a labelling, by identity.

    `posed_hand_probe._surface_index` keeps a face only when EVERY one of
    its vertices is labelled, so a single unlabelled vertex removes every
    face touching it from the scored surface. Counting vertices alone
    would miss that entirely.
    """
    kept = set()
    for face in faces:
        members = [int(v) for v in face]
        if all(labels.get(v) is not None for v in members):
            kept.add(tuple(members))
    return kept


def chain_fraction(position, root, tail, length):
    """`pinchfeasibility.project_vertex_fractions`' convention.

    ``dot(p - root, unit(tail - root)) / length`` with `length` positive.

    THIS OPERATOR USES ONLY THE SIGN OF THIS NUMBER, and that is a
    deliberate robustness property rather than an accident. The host
    bench divides by the SUM OF THE THREE BONE LENGTHS, in palm-frame
    millimetres; a Blender-side re-derivation divides by whatever
    positive length it has, in Blender units, in armature space. Sign is
    invariant under any positive normalisation and under any rigid
    transform of the frame, so the domain this module derives from the
    mesh alone is the SAME domain the bench derived from the probe --
    by construction, not by the two happening to agree.
    """
    axis = tuple(tail[i] - root[i] for i in range(3))
    norm = math.sqrt(sum(c * c for c in axis))
    if norm <= 0.0 or length <= 0.0:
        raise HandCollarError("a chain axis needs a positive length")
    unit = tuple(c / norm for c in axis)
    return sum((position[i] - root[i]) * unit[i]
               for i in range(3)) / float(length)


# ---------------------------------------------------------------------
# The writer. bpy from here down; one canonical writer, run through the
# broker so the LAUNCHER owns the capacity-1 transaction.
# ---------------------------------------------------------------------

def _stage(msg):                                  # pragma: no cover
    print("[handcollar] {0}".format(msg), flush=True)


def _resolve(kind):                               # pragma: no cover
    found = [o for o in bpy.data.objects if o.type == kind]
    if not found:
        raise HandCollarError("no {0} in this file".format(kind))
    if kind == "MESH":
        return max(found, key=lambda o: len(o.data.vertices))
    if len(found) != 1:
        raise HandCollarError("{0} armatures in this file".format(len(found)))
    return found[0]


def _rows(ob):                                    # pragma: no cover
    names = {g.index: g.name for g in ob.vertex_groups}
    return [{names[e.group]: float(e.weight) for e in v.groups
             if e.group in names} for v in ob.data.vertices]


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
        [[round(d.co[axis] - reference[i][axis], 9) for axis in range(3)]
         for i, d in enumerate(block.data)])
        for name, block in keys.key_blocks.items()}


def _write_weights(ob, rows):                     # pragma: no cover
    """Rewrite exactly the given rows. Every other row is untouched."""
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


def probe_subject(rows, polygons, positions, bones, side):  # pragma: no cover
    """Reproduce `posed_hand_probe._surface_index`'s subject.

    The domain must be derived over the SAME surface the bench derived it
    over, or the two are answering different questions about different
    meshes. The probe keeps a vertex when a SINGLE bone of one region is
    at or above the label floor, in its own region order, and keeps a
    face only when every one of its vertices is kept. Reproduced here
    rather than assumed, and the resulting counts are reported so they
    can be checked against the probe's own.
    """
    labels = {}
    for index, row in enumerate(rows):
        label = dominant_label(row, side)
        if label is not None:
            labels[index] = label
    faces = [tuple(int(v) for v in polygon)
             for polygon in polygons
             if all(int(v) in labels for v in polygon)]
    fractions = {}
    for digit in DIGITS:
        chain = [bones["{0}{1}{2}".format(side, digit, j)] for j in JOINTS]
        root = tuple(chain[0].head_local)
        tail = tuple(chain[-1].tail_local)
        length = sum(math.dist(tuple(b.head_local), tuple(b.tail_local))
                     for b in chain)
        name = digit.lower()
        for vertex, label in labels.items():
            if label != name:
                continue
            fractions[vertex] = chain_fraction(positions[vertex], root,
                                               tail, length)
    return labels, faces, fractions


#: mode -> (relief at the seam, palm-side peak, complement to the parent)
#: `release` is the delivered operator. The others exist so the two
#: coefficients can be exercised separately and so the brackets that
#: chose the direction can be reproduced rather than quoted.
MODES = {
    "release": (1.0, 0.0, False),
    "release-parent": (1.0, 0.0, True),
    "bracket-palm-welded": (0.0, 1.0, False),
    "survey": (0.0, 0.0, False),
}


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser(prog="handcollar")
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out")
    ap.add_argument("--report", required=True)
    ap.add_argument("--sides", default="Left,Right")
    ap.add_argument("--mode", default="release", choices=sorted(MODES))
    ap.add_argument("--hops", type=int, default=HOPS)
    ap.add_argument("--expect-domain")
    ap.add_argument("--survey-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    rest = argv
    if rest is None:
        rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(rest)

    sides = [s for s in args.sides.split(",") if s]
    expected = (json.loads(Path(args.expect_domain).read_bytes())
                if args.expect_domain else None)
    relief, peak, to_parent = MODES[args.mode]

    bpy.ops.wm.open_mainfile(filepath=args.blend)
    ob = _resolve("MESH")
    arm = _resolve("ARMATURE")
    me = ob.data
    n_base = len(me.vertices)
    base_co = [tuple(v.co) for v in me.vertices]
    polygons_before = [tuple(p.vertices) for p in me.polygons]
    uv_before = _uv_digest(me)
    weights_before = _weight_digest(ob)
    offsets_before = _key_offsets(me, base_co)
    rows = _rows(ob)
    bones = {b.name: b for b in arm.data.bones}
    _stage("opened {0} verts, {1} polygons".format(
        n_base, len(polygons_before)))

    report = {
        "schema": SCHEMA,
        "mode": args.mode,
        "hops": args.hops,
        "subject": args.blend,
        "subject_sha256": hashlib.sha256(
            Path(args.blend).read_bytes()).hexdigest(),
        "base_vertices": n_base,
        "base_polygons": len(polygons_before),
        "survey_only": bool(args.survey_only),
        "digests_before": {"uv": uv_before, "weights": weights_before},
        "operator": {"relief": relief, "peak": peak,
                     "to_parent": to_parent},
        "sides": {},
    }

    changed = {}
    for side in sides:
        _stage("derive {0}".format(side))
        labels, faces, fractions = probe_subject(
            rows, polygons_before, base_co, bones, side)
        edges = edges_of(faces)
        weights = {v: rows[v] for v in labels}
        band = collar_band(weights, edges, side, "Thumb", labels, fractions,
                           hops=args.hops)
        side_changed = author_collar(weights, band, side, "Thumb",
                                     hops=args.hops, peak=peak,
                                     relief=relief, to_parent=to_parent)
        resolved = sorted(side_changed)
        if expected is not None:
            declared = sorted(int(v) for v in expected.get(side, []))
            if resolved != declared:
                raise HandCollarError(
                    "{0}: the edit re-derived from this mesh is not the "
                    "declared one -- {1} rows here against {2} declared, "
                    "{3} only here and {4} only declared. A weight field "
                    "verified against a different domain certifies "
                    "nothing.".format(
                        side, len(resolved), len(declared),
                        sorted(set(resolved) - set(declared))[:8],
                        sorted(set(declared) - set(resolved))[:8]))
        by_seam = collections.Counter(e["seam_side"] for e in band.values())
        by_hop = collections.Counter(e["hop"] for e in band.values())
        report["sides"][side] = {
            "subject_vertices": len(labels),
            "subject_faces": len(faces),
            "seam_edges": len(seam_edges(weights, edges, side, "Thumb")),
            "declared_band_vertices": sorted(band),
            "declared_band_size": len(band),
            "declared_band_by_seam_side": dict(by_seam),
            "declared_band_by_hop": {str(k): v for k, v
                                     in sorted(by_hop.items())},
            "declared_band_detail": {str(v): band[v] for v in sorted(band)},
            "rows_changed": len(side_changed),
            "declared_skinning_vertices": resolved,
            "declared_domain_matched_expected": expected is not None,
            "labels_before": {str(v): labels[v] for v in sorted(band)},
        }
        changed.update(side_changed)

    report["declared_edit_scope"] = declared_scope([], sorted(changed))
    report["declared_geometry_vertices"] = []
    report["declared_skinning_vertices"] = sorted(changed)
    # Computed on BOTH paths. A survey run is how a SAVED candidate is
    # verified, and a verification that stops before the digest cannot
    # demonstrate which field the file actually holds.
    report["base_weight_field_digest"] = weight_field_digest(
        {i: rows[i] for i in range(n_base) if rows[i]})

    if args.survey_only or not changed:
        _write(report, args.report)
        print("HAND_COLLAR_SURVEY_OK", n_base, len(changed))
        return 0

    _stage("writing {0} weight rows".format(len(changed)))
    _write_weights(ob, changed)
    me.update()

    after_co = [tuple(v.co) for v in me.vertices]
    moved = [i for i in range(n_base)
             if math.dist(base_co[i], after_co[i]) > 0.0]
    polygons_after = [tuple(p.vertices) for p in me.polygons]
    after_rows = _rows(ob)
    differing = sorted(
        i for i in range(n_base)
        if {b: round(w, 9) for b, w in after_rows[i].items()}
        != {b: round(w, 9) for b, w in rows[i].items()})
    bad = [i for i in differing if i not in changed]
    negative = sorted({i for i in range(n_base)
                       for w in after_rows[i].values() if w < 0.0})
    sums = [sum(after_rows[i].values()) for i in changed]
    worst_sum = max((abs(s - 1.0) for s in sums), default=0.0)

    report["vertices_that_moved"] = len(moved)
    report["geometry_unchanged"] = not moved
    report["polygons_identical"] = polygons_after == polygons_before
    report["vertex_count_identical"] = len(me.vertices) == n_base
    report["topology_changed"] = not (report["polygons_identical"]
                                      and report["vertex_count_identical"])
    report["rows_that_differ"] = len(differing)
    report["undeclared_rows_that_changed"] = sorted(bad)
    report["every_edited_row_is_declared"] = not bad
    report["negative_weights"] = negative
    report["worst_row_sum_error"] = worst_sum
    report["weights_nonnegative_and_normalised"] = (
        not negative and worst_sum <= 1e-6)
    offsets_after = _key_offsets(me, after_co)
    report["shape_key_blocks"] = len(offsets_after)
    report["shape_key_offsets_unchanged"] = offsets_before == offsets_after
    report["digests_after"] = {"uv": _uv_digest(me),
                               "weights": _weight_digest(ob)}
    report["uv_unchanged"] = report["digests_after"]["uv"] == uv_before
    report["weights_unchanged"] = (
        report["digests_after"]["weights"] == weights_before)
    report["evaluated_weight_field_digest"] = weight_field_digest(
        {i: after_rows[i] for i in range(n_base) if after_rows[i]})

    # THE LABEL CONSEQUENCE, MEASURED RATHER THAN DISCOVERED LATER.
    for side in sides:
        before = {v: dominant_label(rows[v], side) for v in range(n_base)}
        after = {v: dominant_label(after_rows[v], side) for v in range(n_base)}
        cov = coverage(before, after)
        faces_before = face_coverage(polygons_before, before)
        faces_after = face_coverage(polygons_after, after)
        report["sides"][side]["label_coverage"] = {
            k: v for k, v in cov.items() if k != "relabelled"}
        report["sides"][side]["relabelled"] = cov["relabelled"]
        report["sides"][side]["face_coverage"] = {
            "before": len(faces_before), "after": len(faces_after),
            "lost": sorted(list(f) for f in (faces_before - faces_after)),
            "gained": sorted(list(f) for f in (faces_after - faces_before)),
            "identity_preserved": faces_before == faces_after,
        }

    for name, ok in (("geometry_unchanged", report["geometry_unchanged"]),
                     ("polygons_identical", report["polygons_identical"]),
                     ("every_edited_row_is_declared",
                      report["every_edited_row_is_declared"]),
                     ("weights_nonnegative_and_normalised",
                      report["weights_nonnegative_and_normalised"]),
                     ("uv_unchanged", report["uv_unchanged"]),
                     ("shape_key_offsets_unchanged",
                      report["shape_key_offsets_unchanged"])):
        if not ok:
            raise HandCollarError(
                "post-write check failed: {0}".format(name))

    if not args.dry_run:
        from blender_scripts.authoring import stage_report
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(out), copy=True,
                                    compress=False)
        report["out"] = str(out)
        report["output"] = stage_report.output_record(out)
        report["stage_report"] = str(stage_report.write_stage_report(
            out, stage="hand/handcollar",
            extra={"schema": SCHEMA, "subject": report["subject"],
                   "subject_sha256": report["subject_sha256"],
                   "mode": args.mode,
                   "skinning_vertices": len(changed)}))

    _write(report, args.report)
    print("HAND_COLLAR_OK", n_base, len(changed))
    return 0


# ---------------------------------------------------------------------
# `--mode boards` -- MATCHED renders, and the CLAY control the chevron
# diagnosis needs.
#
# The camera, the lighting and the render settings are `handboards.py`'s
# and `lb_retopo.common`'s, CALLED rather than copied, because a
# side-by-side that changes the framing or the lighting is comparing two
# framings. The POSE is `posed_hand_probe._apply_pose`, the same function
# that produced the numbers.
#
# `--material clay` replaces every material slot with one neutral
# diffuse surface AT RENDER TIME, on the in-memory scene, and the file is
# never saved. That single control discriminates a UV/texture cause from
# a geometry cause and needs no geometry permission -- which is the whole
# reason it is run FIRST.
# ---------------------------------------------------------------------

#: The clay control's albedo and the exposure it is shot at.
#:
#: THESE ARE NOT FREE PARAMETERS AND THEY ARE NOT TUNING. The lighting
#: rig is `lb_retopo.common`'s, calibrated for this avatar's dark violet
#: textured skin at exposure -1.0. A mid-grey clay under those same
#: lights CLIPS: the first control this lane shot came back as a pure
#: white silhouette with no shading whatsoever, which answers no question
#: at all. A control that is not legible is not a control, so the albedo
#: and the exposure are set to put the clay in range and are stated here
#: rather than being adjusted per frame. Base and candidate are shot with
#: identical values, which is what makes the pair a comparison.
CLAY_ALBEDO = (0.42, 0.41, 0.40, 1.0)
CLAY_EXPOSURE = -5.0


def _clay_override(colour=CLAY_ALBEDO):           # pragma: no cover
    """One neutral diffuse material on every slot of every mesh.

    Returns what was replaced, so the report can state that the override
    is a RENDER OVERRIDE and name every slot it touched. Nothing is
    saved: `boards_main` never calls `save_as_mainfile`, and
    `tests/unit/motion/test_handcollar.py` asserts that from the AST
    rather than from this sentence.
    """
    clay = bpy.data.materials.new("z30_clay")
    clay.use_nodes = True
    nodes = clay.node_tree.nodes
    principled = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if principled is not None:
        principled.inputs["Base Color"].default_value = colour
        for name, value in (("Roughness", 0.62), ("Metallic", 0.0),
                            ("Specular IOR Level", 0.25)):
            if name in principled.inputs:
                principled.inputs[name].default_value = value
    replaced = []
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        for index, slot in enumerate(obj.material_slots):
            replaced.append({"object": obj.name, "slot": index,
                             "was": slot.material.name if slot.material
                             else None})
            slot.material = clay
    return {"material": clay.name, "colour": list(colour),
            "slots_replaced": replaced,
            "saved_to_disk": False,
            "why": ("a matched neutral-material control discriminates a "
                    "UV or texture cause from a geometry one, and needs "
                    "no geometry permission")}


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

    override = None
    exposure = -1.0 if args.exposure is None else float(args.exposure)
    if args.material == "clay":
        override = _clay_override()
        if args.exposure is None:
            exposure = CLAY_EXPOSURE
        override["exposure"] = exposure

    cm.setup_world()
    cm.add_lights(cm.world_bounds([o for o in bpy.data.objects
                                   if o.type == "MESH"]), prefix="z30")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []

    def shoot(name, centre, direction, ortho, tag):
        from mathutils import Vector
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
        path = out_dir / "{0}-{1}.png".format(args.label, tag)
        cm.render_to(str(path), cam, px=hb.RENDER_PX, exposure=exposure)
        frames.append({"label": args.label, "tag": tag, "path": str(path),
                       "sha256": cm.sha256_file(path),
                       "material": args.material, "exposure": exposure,
                       "ortho_scale_m": round(ortho, 6),
                       "camera_direction": [round(c, 6) for c in direction],
                       "camera_centre_m": [round(c, 6) for c in centre]})
        bpy.data.objects.remove(cam, do_unlink=True)

    for frac in fractions:
        for side in SIDES:
            php._apply_pose(arm, side, spec["sides"][side][0]["pose"],
                            frac, palm[side], spec["finger_table"])
        bpy.context.view_layer.update()
        key = "f{0:.5f}".format(frac).replace(".", "p")
        for side in SIDES:
            frame = hb.hand_frame(bones, side)
            # HAND-SCALE FIRST, then the arm. Gary's ordering.
            for vname, direction in hb.views_for(frame):
                shoot("z30_{0}_{1}".format(side, vname), frame["centre"],
                      direction, frame["span"] * hb.FRAME_SPAN,
                      "{0}-hand-{1}-{2}".format(side.lower(), vname, key))
            shoulder = (tuple(bones["{0}UpperArm".format(side)].head_local)
                        if "{0}UpperArm".format(side) in bones
                        else tuple(bones["{0}Hand".format(side)].head_local))
            hand = tuple(bones["{0}Hand".format(side)].head_local)
            centre = tuple((shoulder[i] + hand[i]) * 0.5 for i in range(3))
            span = max(math.dist(shoulder, hand) * 1.6, 0.2)
            for vname, direction in (
                    ("palmar", tuple(-c for c in frame["n"])),
                    ("dorsal", tuple(frame["n"]))):
                shoot("z30_{0}_arm_{1}".format(side, vname), centre,
                      direction, span,
                      "{0}-arm-{1}-{2}".format(side.lower(), vname, key))

    record = {"schema": "af-hand-collar-boards/1", "subject": args.blend,
              "subject_sha256": hashlib.sha256(
                  Path(args.blend).read_bytes()).hexdigest(),
              "label": args.label, "render_px": hb.RENDER_PX,
              "fractions": fractions, "mesh": ob.name,
              "material_mode": args.material,
              "exposure": exposure,
              "render_override": override,
              "config_sha256": hashlib.sha256(raw).hexdigest(),
              "pose_producer": "posed_hand_probe._apply_pose",
              "camera_producer": "handboards.hand_frame / views_for",
              "frames": frames}
    _write(record, args.index)
    print("HAND_COLLAR_BOARDS_OK", args.label, len(frames))
    return 0


def boards_cli(argv=None):                        # pragma: no cover
    ap = argparse.ArgumentParser(prog="handcollar-boards")
    ap.add_argument("--mode", required=True, choices=("boards",))
    ap.add_argument("--blend", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--material", default="as-is",
                    choices=("as-is", "clay"))
    ap.add_argument("--exposure", type=float, default=None,
                    help="stops; defaults to -1.0 textured, "
                         "CLAY_EXPOSURE for clay")
    ap.add_argument("--fractions", default="0.0,0.40625,1.0")
    return boards_main(ap.parse_args(argv))


def _write(report, path):                         # pragma: no cover
    rp = Path(path)
    rp.parent.mkdir(parents=True, exist_ok=True)
    with open(rp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(report, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":                        # pragma: no cover
    _argv = (sys.argv[sys.argv.index("--") + 1:]
             if "--" in sys.argv else sys.argv[1:])
    try:
        if "--mode" in _argv and _argv[_argv.index("--mode") + 1] == "boards":
            _code = boards_cli(_argv)
        else:
            _code = main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(int(_code or 0))
