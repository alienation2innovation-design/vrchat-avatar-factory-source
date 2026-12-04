"""AUTHOR the Zyvrax thumb shaft's SKINNING: the thumb's own tube driven
by the thumb and the hand, not by the neighbouring digit.

    blender --background --factory-startup --python handweight.py --
        --blend <in.blend> --out <out.blend> --report <report.json>
        [--mode minimal|ramped] [--junction] [--survey-only] [--dry-run]

WHY THIS OPERATOR EXISTS, AND WHY IT IS A WEIGHT WRITER AND NOT A
SURFACE ONE.

`ruling:cap_out-is-a-diagnostic-override` (Chronicle seq 410) established
that `cap_out` appears nowhere in `factory/`, that every caller is a
host-side `tools/af/z21_*` analysis tool, and that no writer, exporter or
Unity path applies it. So every C4 verdict this campaign has recorded was
scored on a weight field the avatar does not contain. Measured on the
shipped base 6071c3ee, the DELIVERED weights give Left 1394 forbidden
crossings and Right 740, against the override's 57 and 8 -- and the
PHYSICAL counts differ too (9482 vs 6705, 11015 vs 8565), so the two are
a different deformation and not a relabelling.

WHAT IS ACTUALLY WRONG, MEASURED. The thumb is a surface of revolution.
Its lathe rings are exactly planar and evenly pitched at 0.02832 of the
chain (3.17 mm on a 112 mm thumb). Reading the rings outward from the
hand, with each ring's mean chain masses:

    ring   thumb-frac  radius mm   thumb   little   Hand    own-frac
    A      (junction)    ---       0.0000  0.9971   0.0029   0.1119
    B        0.4398    12.5911     0.1858  0.8135   0.0006   0.0906
    C        0.4681    12.2347     0.5761  0.4236   0.0012   0.4681
    D        0.4964    11.8698     0.9200  0.0799   0.0000   0.4964
    E        0.5247    11.4956     1.0000  0.0000   0.0000   0.5247

B, C and D are lathe rings of the THUMB: their radius about the thumb
axis is constant to 0.0007 mm and continues E's taper exactly. They are
NOT rings of the little finger -- their radius about the LITTLE axis
spreads 13.13..33.49 mm, and the little's proximal bone runs 22 mm away
and not parallel. The little mass on them is bone-heat bleed from the
nearest foreign bone, not anatomy.

The consequence is a cross-digit drive. Under the trajectory the thumb
opposes while the little curls, so two consecutive quad strips of ONE
smooth tube are driven by two DIFFERENT digits, and the tube shears
through itself. That is why the recorded crossings are always
strip(A,B) x strip(B,C) and why the surfaces move APART -- 2.8425 mm at
rest to 5.5089 mm at full curl -- while still being recorded as crossing.
There is no clearance shortage to relieve.

WHY EVERY EARLIER LEVER MISSED IT. `vertex_fraction`, which the 0.35 cut
is applied to, projects a vertex onto the chain of the digit it is
LABELLED to, and the label is dominant influence at floor 0.5. Ring B is
labelled `little` because LittleProximal carries 0.8135 of it, so B is
measured against the LITTLE chain and lands at own-fraction 0.0906 --
below the cut. Ring C is labelled `thumb_body` and lands at 0.4681 --
above it. ONE step in ONE surface therefore sits on both sides of the
editing boundary, which is exactly why no lever confined to one side
could ever close it, and why Gary's 2026-09-07 authorisation is scoped
to "both sides of the 0.35 editing boundary".

`cap_out` could not have done it either, for a second and independent
reason recorded at Chronicle seq 395: it scales a chain's mass
proportionally, so it preserves the ratio between adjacent rings and can
never close a STEP. And `handweb.thumb_ramp` could not: it refuses any
vertex whose own fraction is at or above the cut, so C and D are
invisible to it.

WHAT THIS OPERATOR DOES.

  The DOMAIN is derived, never listed. A vertex is in scope iff it lies
  on a lathe ring of the thumb's own shaft -- a maximal group sharing a
  thumb-chain fraction, of at least `RING_MIN` vertices, whose radius
  about the thumb axis is constant to `RING_RADIUS_TOL_MM` -- AND that
  ring carries foreign-digit mass above `FOREIGN_FLOOR`. On this
  candidate that criterion resolves to B, C and D, 30 vertices a hand.
  The resolved list is stated in the report BEFORE anything is written.

  The EDIT moves every foreign-DIGIT weight to `Hand`, which is the
  thumb's own parent and is undriven in this trajectory, so the shaft
  blends thumb-to-static like every other digit root in this rig instead
  of thumb-to-another-digit.

    minimal  each ring keeps its existing thumb mass exactly; only the
             foreign digit is replaced. The smallest edit that removes
             the cross-digit drive.
    ramped   additionally sets the thumb mass to the even monotone ramp
             anchored on the junction below and the first clean ring
             above, which evens the gradient to 0.25 a ring against the
             delivered 0.3903 maximum.

  `--junction` adds the junction ring A as a SEPARATE declared domain.
  It is declared apart because A is not a lathe ring of the thumb and so
  does not satisfy the criterion above; it is the hand surface the tube
  emerges from.

  Weights are renormalised per vertex and are nonnegative by
  construction. NO VERTEX MOVES: this operator writes vertex groups
  only, so geometry, shape keys and UVs are untouched, and the report
  proves that by comparing the coordinate and UV tables before and after
  rather than by asserting it.

WHAT IT DELIBERATELY DOES NOT DO: no bone moves, no vertex moves, no
face is created or destroyed, no vertex is relabelled, no gate,
threshold, cut or allowance is touched, `cap_out` is neither applied nor
redefined, no certificate is issued and nothing is promoted. Gary is the
visual gate.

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

SCHEMA = "af-hand-weight/1"
SIDES = ("Left", "Right")

#: The digit chains of this rig. Four digits is owner-permanent; the
#: frozen `vrchat-humanoid-v2` core is 48 bones and this is not the
#: place that decides either.
DIGITS = ("Thumb", "Index", "Middle", "Little")
JOINTS = ("Proximal", "Intermediate", "Distal")

#: The parent every digit chain hangs from, and the bone foreign mass is
#: handed to. It is UNDRIVEN in the pinch/curl trajectory, so weight on
#: it means "stay at rest" -- an ordinary digit-root blend.
PARENT = "Hand"

#: A lathe ring is a group sharing a chain fraction to this tolerance.
#: The measured within-ring spread on this candidate is about 5e-09 of
#: the chain (the rings are planar to 5.271e-07 mm), while unrelated
#: palm vertices are spaced ~1e-03 apart in fraction. Anything between
#: those two scales separates rings from everything else; a loose value
#: chains the palm into one blob and finds no rings at all.
RING_FRACTION_TOL = 1e-6
#: ...of at least this many vertices...
RING_MIN = 8
#: ...whose radius about the chain axis is constant to this, in mm. The
#: measured spread on this candidate's shaft rings is 0.00072 mm.
RING_RADIUS_TOL_MM = 0.05
#: The same tolerance as a FRACTION of the chain's own length, so the
#: criterion means the same thing whatever units the caller is holding.
#: The host bench reads a probe in millimetres; the writer reads a mesh
#: in Blender units. A tolerance stated in millimetres is silently
#: enormous in the second, and would admit things that are not rings.
NOMINAL_CHAIN_MM = 112.0
RING_RADIUS_TOL_FRACTION = RING_RADIUS_TOL_MM / NOMINAL_CHAIN_MM
#: Foreign-digit mass above which a shaft ring is contaminated.
FOREIGN_FLOOR = 0.01
#: Region labels that are not digits, so a "digit + palm" seam is a
#: different thing from a "digit + digit" bridge.
NON_DIGIT = ("palm",)
#: Rows are renormalised to this tolerance and asserted.
NORMALISE_TOL = 1e-9


class HandWeightError(RuntimeError):
    pass


# ---------------------------------------------------------------------
# Pure geometry / weights. No bpy, so the unit suite drives all of it.
# ---------------------------------------------------------------------

def _sub(a, b):
    return tuple(a[i] - b[i] for i in range(3))


def _dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def _norm(a):
    return math.sqrt(_dot(a, a))


def chain_bones(side, digit):
    """The three deform bones of one digit chain, root first."""
    return tuple("{0}{1}{2}".format(side, digit, j) for j in JOINTS)


def axis_frame(root, tip):
    """Root point, unit axis and length of a straight chain axis.

    This is the projection `pinchfeasibility.project_vertex_fractions`
    performs and the one `handweb._digit_fraction` performs, so a
    fraction derived here is the same number either of them would give.
    """
    axis = _sub(tip, root)
    length = _norm(axis)
    if length <= 0.0:
        raise HandWeightError("chain axis has zero length")
    return root, tuple(c / length for c in axis), length


def project(position, frame):
    """(fraction along the axis, perpendicular distance from it)."""
    root, unit, length = frame
    delta = _sub(position, root)
    along = _dot(delta, unit)
    perp = tuple(delta[i] - along * unit[i] for i in range(3))
    return along / length, _norm(perp)


def lathe_rings(positions, frame, *, ring_min=RING_MIN,
                fraction_tol=RING_FRACTION_TOL, radius_tol=None):
    """The rings of a surface of revolution about `frame`'s axis.

    A ring is a maximal set of vertices sharing a chain fraction whose
    radius about that axis is constant. This is a statement about the
    generated surface, not a list: a lathe has planar, equally pitched
    rings everywhere, which is what makes it one.

    Grouped by GAP rather than by fixed bins. Fixed bins split a ring
    that happens to straddle a bin edge, and a ring split in two falls
    under `ring_min` and vanishes -- which silently dropped exactly the
    three contaminated rings this operator exists for.
    """
    if radius_tol is None:
        radius_tol = RING_RADIUS_TOL_FRACTION * frame[2]
    measured = {}
    for vertex, position in positions.items():
        measured[vertex] = project(position, frame)
    ordered = sorted(measured, key=lambda v: measured[v][0])
    rings, group = {}, []

    def flush(members):
        if len(members) < ring_min:
            return
        radii = [measured[v][1] for v in members]
        if max(radii) - min(radii) > radius_tol:
            return
        centre = sum(measured[v][0] for v in members) / len(members)
        rings[round(centre, 6)] = sorted(members)

    for vertex in ordered:
        if group and (measured[vertex][0]
                      - measured[group[-1]][0]) > fraction_tol:
            flush(group)
            group = []
        group.append(vertex)
    flush(group)
    return rings


def chain_mass(row, bones):
    """The summed weight a row gives one chain."""
    return sum(float(w) for b, w in row.items() if b in bones)


def foreign_digit_mass(row, side, own_digit):
    """Weight held by any digit chain that is not this vertex's own."""
    total = 0.0
    for digit in DIGITS:
        if digit == own_digit:
            continue
        total += chain_mass(row, set(chain_bones(side, digit)))
    return total


def contaminated_rings(rings, weights, side, own_digit,
                       floor=FOREIGN_FLOOR):
    """The declared domain: shaft rings carrying foreign-digit mass.

    Stated as a criterion over derived rings, so it can be recomputed
    from the mesh alone and compared against what was written.
    """
    out = {}
    for fraction, members in rings.items():
        masses = [foreign_digit_mass(weights.get(v, {}), side, own_digit)
                  for v in members]
        mean = sum(masses) / len(masses) if masses else 0.0
        if mean > floor:
            out[fraction] = {"vertices": sorted(members),
                             "mean_foreign_mass": mean}
    return out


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


def junction_ring(rings, domain, edges):
    """The hand surface the tube emerges from: neighbours of the
    innermost contaminated ring that lie on NO lathe ring.

    Declared SEPARATELY from `contaminated_rings` because it does not
    satisfy that criterion -- it is not a ring of the thumb's shaft at
    all -- and conflating the two would let a junction edit be reported
    as a shaft edit.
    """
    if not domain:
        return []
    on_a_ring = set()
    for members in rings.values():
        on_a_ring.update(members)
    inner = min(domain)
    seed = domain[inner]["vertices"]
    return sorted({n for v in seed for n in edges.get(v, ())}
                  - on_a_ring)


def digit_palm_seam(faces, region_of, digit_of):
    """Vertices on a seam between ONE digit and the palm.

    z21's editable-set predicate admits a vertex only from a triangle
    carrying TWO OR MORE distinct non-palm digits. Every NT-L1..L4
    triangle carries {index, palm} -- one non-palm digit -- so those 57
    occurrences were never in its editable set, and no strength,
    iteration count or hop width could ever have moved them (Chronicle
    seq 405). A digit-to-DIGIT predicate cannot reach a digit-to-PALM
    seam at any parameter, so reaching them needs THIS predicate, not a
    different setting of that one.

    Declaring the domain is not authorisation to edit it, and this
    module never does: it is stated so the 57 are carried as an owned,
    reachable defect instead of being waived by construction.
    """
    seam = {}
    for face in faces:
        members = [int(v) for v in face]
        digits = {digit_of(region_of.get(v)) for v in members}
        non_palm = {d for d in digits if d not in (None,) + tuple(NON_DIGIT)}
        if len(non_palm) == 1 and any(
                digit_of(region_of.get(v)) in NON_DIGIT for v in members):
            for vertex in members:
                seam.setdefault(sorted(non_palm)[0], set()).add(vertex)
    return {digit: sorted(vertices) for digit, vertices in seam.items()}


def ramp_anchors(rings, domain):
    """(low, high) fractions the monotone ramp is anchored on.

    `low` is one ring pitch below the innermost contaminated ring -- the
    junction, where the tube leaves the hand. `high` is the first CLEAN
    shaft ring above the domain, whose own-chain mass the ramp must
    arrive at without a step. Both are derived from the ring stack, so
    neither is a number chosen to reach an outcome.
    """
    if not domain:
        raise HandWeightError("no domain to anchor a ramp on")
    ordered = sorted(rings)
    if len(ordered) < 2:
        raise HandWeightError("a pitch needs two rings")
    inner = min(domain)
    above = [f for f in ordered if f > max(domain)]
    if not above:
        raise HandWeightError("no clean ring above the domain")
    # The LOCAL pitch, taken at the inner end of the domain. This lathe
    # is not evenly pitched over its whole length -- the rings crowd
    # toward the tip, where the gap falls to 0.0091 against 0.0283 on
    # the shaft -- so a global minimum would anchor the ramp in the
    # wrong place entirely.
    following = [f for f in ordered if f > inner]
    if not following:
        raise HandWeightError("no ring above the inner domain ring")
    pitch = following[0] - inner
    return inner - pitch, above[0]


def even_ramp(fraction, low, high):
    """The monotone ramp anchored on the junction and the clean ring."""
    if high <= low:
        raise HandWeightError("ramp anchors are not ordered")
    return min(1.0, max(0.0, (fraction - low) / (high - low)))


def normalise(row, tol=NORMALISE_TOL):
    """Nonnegative and summing to one, or a stated failure."""
    clean = {b: float(w) for b, w in row.items() if float(w) > 0.0}
    total = sum(clean.values())
    if total <= 0.0:
        raise HandWeightError("row has no positive mass")
    out = {b: w / total for b, w in clean.items()}
    if abs(sum(out.values()) - 1.0) > tol:
        raise HandWeightError("row failed to normalise")
    return out


def retarget(row, side, own_digit, target_own=None, to_parent=True):
    """Set a row's own-chain mass and decide who carries the remainder.

    `target_own` None keeps the vertex's existing own-chain mass
    exactly. A number sets the own-chain total, preserving the row's
    existing split WITHIN the chain so the intra-chain blend the mesh
    already has is not invented anew.

    `to_parent` chooses the COMPLEMENT, and the two options answer
    different questions. True hands the remainder to `PARENT`, removing
    the cross-digit drive. False hands it back to whatever already
    carries the vertex, in proportion -- which changes the STEP while
    leaving the drive exactly as it was. Keeping both is what let this
    lane separate the two, after changing them together first and
    learning nothing from the result.
    """
    own = set(chain_bones(side, own_digit))
    parent = "{0}{1}".format(side, PARENT)
    own_mass = chain_mass(row, own)
    kept = {b: float(w) for b, w in row.items() if b in own}
    if target_own is not None:
        if own_mass > 0.0:
            scale = target_own / own_mass
            kept = {b: w * scale for b, w in kept.items()}
        else:
            kept = {chain_bones(side, own_digit)[0]: target_own}
        own_mass = target_own
    remainder = max(0.0, 1.0 - own_mass)
    new = dict(kept)
    if remainder <= 0.0:
        return normalise(new)
    others = {b: float(w) for b, w in row.items()
              if b not in own and float(w) > 0.0}
    total_other = sum(others.values())
    if to_parent or total_other <= 0.0:
        new[parent] = new.get(parent, 0.0) + remainder
    else:
        for bone, weight in others.items():
            new[bone] = new.get(bone, 0.0) + remainder * (
                weight / total_other)
    return normalise(new)


def reweight(weights, domain, side, own_digit, *, ramp=None,
             to_parent=True, fraction_of=None):
    """Apply `retarget` over a declared domain. Returns rows CHANGED.

    `fraction_of` evaluates the ramp at each VERTEX's own chain fraction
    rather than at its ring's. A lathe ring is planar, so for the shaft
    the two agree exactly; the junction ring is not planar -- it runs
    diagonally across the tube, spanning 0.4080..0.4556 -- and giving
    every one of its vertices the ring's mean would impose a step inside
    a ring that does not have one.
    """
    changed = {}
    for fraction in sorted(domain):
        for vertex in domain[fraction]["vertices"]:
            row = weights.get(vertex)
            if not row:
                continue
            target = None
            if ramp is not None:
                target = ramp(fraction if fraction_of is None
                              else fraction_of(vertex))
            new = retarget(row, side, own_digit, target, to_parent)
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

    Quantised because `weight_digest` being blind to dict insertion
    order is already a paid-for lesson in this repo: two processes can
    match a digest bit for bit and still skin a vertex 1e-15 mm apart.
    """
    table = [[int(v)] + sorted((b, round(float(w), places))
                               for b, w in sorted(weights[v].items()))
             for v in sorted(weights)]
    return digest_rows(table)


def ring_profile(rings, weights, side, own_digit):
    """Per-ring mean chain masses -- the table the report prints."""
    own = set(chain_bones(side, own_digit))
    parent = "{0}{1}".format(side, PARENT)
    rows = []
    for fraction in sorted(rings):
        members = (rings[fraction]["vertices"]
                   if isinstance(rings[fraction], dict) else rings[fraction])
        n = len(members) or 1
        rows.append({
            "fraction": fraction,
            "vertices": len(members),
            "own_mass": sum(chain_mass(weights.get(v, {}), own)
                            for v in members) / n,
            "foreign_mass": sum(
                foreign_digit_mass(weights.get(v, {}), side, own_digit)
                for v in members) / n,
            "parent_mass": sum(float(weights.get(v, {}).get(parent, 0.0))
                               for v in members) / n,
        })
    return rows


def largest_step(profile):
    """The biggest own-chain jump between consecutive rings.

    The defect is a STEP, so this -- not a magnitude -- is the number a
    remedy has to move. `cap_out` scales proportionally and cannot move
    it at all, which is Chronicle seq 395.
    """
    worst, at = 0.0, None
    for before, after in zip(profile, profile[1:]):
        step = abs(after["own_mass"] - before["own_mass"])
        if step > worst:
            worst, at = step, (before["fraction"], after["fraction"])
    return worst, at


# ---------------------------------------------------------------------
# The writer. bpy from here down; one canonical writer, run through the
# broker so the LAUNCHER owns the capacity-1 transaction.
# ---------------------------------------------------------------------

def _stage(msg):                                  # pragma: no cover
    print("[handweight] {0}".format(msg), flush=True)


def _resolve(kind):                               # pragma: no cover
    found = [o for o in bpy.data.objects if o.type == kind]
    if not found:
        raise HandWeightError("no {0} in this file".format(kind))
    if kind == "MESH":
        return max(found, key=lambda o: len(o.data.vertices))
    if len(found) != 1:
        raise HandWeightError("{0} armatures in this file".format(len(found)))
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
        [[round(x, 9) for x in _sub(tuple(d.co), reference[i])]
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


def _hand_vertices(rows, side):                   # pragma: no cover
    """Vertices the bones of this hand actually carry.

    The ring criterion is a statement about a surface of revolution, and
    run over a WHOLE body some far-away torso loop could satisfy it by
    coincidence. Restricting to the influence of this hand is the
    natural boundary and costs no generality.
    """
    owned = {"{0}{1}".format(side, PARENT)}
    for digit in DIGITS:
        owned.update(chain_bones(side, digit))
    return {i for i, row in enumerate(rows)
            if any(b in owned and w > 0.0 for b, w in row.items())}


def _shading_facts(me):                           # pragma: no cover
    """LEG 3 of the shattered-surface check, recorded not guessed.

    Legs 1 and 2 are already excluded from the probe of the bound
    candidate: at the neutral pose the evaluated surface IS the rest
    surface to 2.0e-14 mm, so skinning cannot be producing a
    neutral-pose appearance; and the rings are round to 0.00072 mm with
    a taper that never reverses, which is not a shattered surface. What
    remains is how the surface is SHADED, so this records that state
    rather than smoothing anything because a close-up looked rough.
    """
    smooth = sum(1 for p in me.polygons if p.use_smooth)
    sides = collections.Counter(len(p.vertices) for p in me.polygons)
    facts = {
        "polygons": len(me.polygons),
        "polygons_smooth_shaded": smooth,
        "polygons_flat_shaded": len(me.polygons) - smooth,
        "polygon_sides": {str(k): v for k, v in sorted(sides.items())},
        "has_custom_split_normals": bool(
            getattr(me, "has_custom_normals", False)),
        "sharp_edges": sum(1 for e in me.edges
                           if getattr(e, "use_edge_sharp", False)),
        "material_slots": len(me.materials),
        "uv_layers": [layer.name for layer in me.uv_layers],
    }
    facts["use_auto_smooth"] = getattr(me, "use_auto_smooth", None)
    facts["modifier_note"] = (
        "Blender 4.1 removed mesh.use_auto_smooth; smoothing by angle is "
        "a modifier now, and a sharp-marked edge splits the normal "
        "directly. So on a fully smooth-shaded mesh with no custom split "
        "normals, the sharp edges ARE the shading discontinuities.")
    return facts


def sharp_locality(me, groups):                   # pragma: no cover
    """Where the sharp edges are, per named vertex set.

    A count alone cannot say whether the shading discontinuities are in
    the region that looks wrong. This reports the share of each set's
    own edges that carry the sharp flag, so the region can be compared
    against the mesh it sits in instead of against nothing.
    """
    out = {}
    total_sharp = 0
    for edge in me.edges:
        if getattr(edge, "use_edge_sharp", False):
            total_sharp += 1
    out["mesh"] = {"edges": len(me.edges), "sharp": total_sharp,
                   "share": (total_sharp / len(me.edges))
                   if me.edges else None}
    for name, members in groups.items():
        inside = [e for e in me.edges
                  if e.vertices[0] in members and e.vertices[1] in members]
        sharp = [e for e in inside if getattr(e, "use_edge_sharp", False)]
        out[name] = {"edges": len(inside), "sharp": len(sharp),
                     "share": (len(sharp) / len(inside)) if inside else None}
    return out


#: mode -> (set the own-chain ramp?, hand the remainder to the parent?)
MODES = {
    "ramp-keep": (True, False),
    "ramp-parent": (True, True),
    "minimal": (False, True),
}


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser(prog="handweight")
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out")
    ap.add_argument("--report", required=True)
    ap.add_argument("--sides", default="Left,Right")
    ap.add_argument("--mode", default="ramp-keep", choices=sorted(MODES))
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
    set_ramp, to_parent = MODES[args.mode]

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
    _stage("opened {0} verts, {1} polygons".format(
        n_base, len(polygons_before)))

    report = {
        "schema": SCHEMA,
        "mode": args.mode,
        "subject": args.blend,
        "subject_sha256": hashlib.sha256(
            Path(args.blend).read_bytes()).hexdigest(),
        "base_vertices": n_base,
        "base_polygons": len(polygons_before),
        "survey_only": bool(args.survey_only),
        "digests_before": {"uv": uv_before, "weights": weights_before},
        "shading_facts": _shading_facts(me),
        "shattered_surface_legs": {
            "leg1_rest_form_geometry": "EXCLUDED host-side",
            "leg2_evaluated_deformation": "EXCLUDED host-side",
            "leg3_shading": "recorded in shading_facts; nothing smoothed",
        },
        "sides": {},
    }

    bones = {b.name: b for b in arm.data.bones}
    changed = {}
    edges = edges_of(polygons_before)
    for side in sides:
        _stage("derive {0}".format(side))
        chain = [bones["{0}Thumb{1}".format(side, j)] for j in JOINTS]
        frame = axis_frame(tuple(chain[0].head_local),
                           tuple(chain[-1].tail_local))
        hand = _hand_vertices(rows, side)
        positions = {i: base_co[i] for i in hand}
        weights = {i: rows[i] for i in hand}
        rings = lathe_rings(positions, frame)
        domain = contaminated_rings(rings, weights, side, "Thumb")
        resolved = sorted(v for d in domain.values() for v in d["vertices"])
        if expected is not None and resolved != sorted(expected.get(side, [])):
            raise HandWeightError(
                "{0}: the domain re-derived from this mesh is not the "
                "declared one -- {1} vertices here against {2} declared. "
                "A weight field verified against a different domain "
                "certifies nothing.".format(
                    side, len(resolved), len(expected.get(side, []))))
        low, high = ramp_anchors(rings, domain)
        ramp = ((lambda f: even_ramp(f, low, high)) if set_ramp else None)
        side_changed = reweight(weights, domain, side, "Thumb",
                                ramp=ramp, to_parent=to_parent)
        profile_before = ring_profile(rings, weights, side, "Thumb")
        after = dict(weights)
        after.update(side_changed)
        profile_after = ring_profile(rings, after, side, "Thumb")
        shaft = [f for f in sorted(rings) if f <= max(domain) + 1e-9]
        step_before, step_at = largest_step(
            [r for r in profile_before if r["fraction"] in shaft])
        step_after, _ = largest_step(
            [r for r in profile_after if r["fraction"] in shaft])
        report["sides"][side] = {
            "hand_vertices": len(hand),
            "rings": len(rings),
            "ring_fractions": sorted(rings),
            "declared_domain": {
                "{0:.6f}".format(f): {
                    "vertices": domain[f]["vertices"],
                    "mean_foreign_mass": domain[f]["mean_foreign_mass"]}
                for f in sorted(domain)},
            "declared_domain_vertices": resolved,
            "declared_domain_matched_expected": expected is not None,
            "junction_vertices": junction_ring(rings, domain, edges),
            "ramp_anchors": [low, high],
            "rows_changed": len(side_changed),
            "largest_own_step_before": step_before,
            "largest_own_step_after": step_after,
            "largest_step_between": list(step_at) if step_at else None,
            "ring_profile_before": profile_before,
            "ring_profile_after": profile_after,
        }
        report["sides"][side]["sharp_locality"] = sharp_locality(me, {
            "hand": hand,
            "declared_domain": set(resolved),
            "domain_and_junction": set(resolved) | set(
                junction_ring(rings, domain, edges)),
        })
        changed.update(side_changed)

    report["declared_edit_scope"] = declared_scope([], sorted(changed))
    report["declared_geometry_vertices"] = []
    report["declared_skinning_vertices"] = sorted(changed)
    # Computed on BOTH paths. A survey run is how a SAVED candidate is
    # verified, and a verification that stops before the digest cannot
    # demonstrate which field the file actually holds -- which is the
    # one thing this lane exists to show.
    report["base_weight_field_digest"] = weight_field_digest(
        {i: rows[i] for i in range(n_base) if rows[i]})

    if args.survey_only or not changed:
        _write(report, args.report)
        print("HAND_WEIGHT_SURVEY_OK", n_base, len(changed))
        return 0

    _stage("writing {0} weight rows".format(len(changed)))
    _write_weights(ob, changed)
    me.update()

    after_co = [tuple(v.co) for v in me.vertices]
    moved = [i for i in range(n_base)
             if _norm(_sub(base_co[i], after_co[i])) > 0.0]
    polygons_after = [tuple(p.vertices) for p in me.polygons]
    after_rows = _rows(ob)
    differing = sorted(
        i for i in range(n_base)
        if {b: round(w, 9) for b, w in after_rows[i].items()}
        != {b: round(w, 9) for b, w in rows[i].items()})
    bad = [i for i in differing if i not in changed]
    negative = sorted(i for i in range(n_base)
                      for w in after_rows[i].values() if w < 0.0)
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
            raise HandWeightError(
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
            out, stage="hand/handweight",
            extra={"schema": SCHEMA, "subject": report["subject"],
                   "subject_sha256": report["subject_sha256"],
                   "mode": args.mode,
                   "skinning_vertices": len(changed)}))

    _write(report, args.report)
    print("HAND_WEIGHT_OK", n_base, len(changed))
    return 0


def _write(report, path):                         # pragma: no cover
    rp = Path(path)
    rp.parent.mkdir(parents=True, exist_ok=True)
    with open(rp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(report, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":                        # pragma: no cover
    try:
        _code = main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(int(_code or 0))
