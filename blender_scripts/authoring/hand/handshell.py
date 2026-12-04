"""AUTHOR the Zyvrax fingertips: rebuild six conical tips as domes.

    blender --background --factory-startup --python handshell.py -- \
        --blend <in.blend> --out <out.blend> --report <report.json> \
        [--cut 9.0] [--dry-run]

WHAT THIS DOES AND WHY IT IS NOT WHAT THE PLAN PRICED.

`docs/r14/ZYVRAX-HAND-TOPOLOGY-PLAN.md` §3 prices the fingertip fix as
extra rings inside a ring-12 tube at a ~7 mm pitch. `handsurvey` and
`handtipprobe` measured the tube and it is not there. The terminal
16 mm of a finger carries 12 to 29 vertices in 6 to 16 all-quad faces
at valence 3-4, and the right Middle's most distal vertex is a single
valence-3 point 1.819 mm short of its own bone tail at a radius of
1.503 mm. **The tips are cones.** Subdividing a cone cannot close the
criterion: the apex has three incident edges, so every even
subdivision of the apex's neighbourhood contributes at most three
points inside the window, against a floor of eight.

So the operator rebuilds each tip:

  1  CUT. The cap region is the connected component of
     `{from_tip < cut}` containing the most distal vertex, closed under
     "every one of my faces is being deleted". Only FACES are deleted,
     never vertices, so **no surviving vertex is renumbered** -- which
     matters because `region_freeze` and every committed landmark index
     pair by index. The freed cap vertices are re-used in the dome, so
     nothing is left loose and the vertex count only ever grows.
  2  LOOP. The hole's boundary is walked as an ordered cycle, and the
     direction the surviving face traverses each edge is recorded, so
     the new faces are wound consistently with the shell instead of
     being recalculated afterwards. Recalculating normals over a patch
     is a guess; inheriting the winding is a fact.
  3  DOME. Five rings at equal angle on the tip sphere whose radius is
     the digit's own -- `handgeom.solve_tip_radius`, the OUTER crossing
     of the measured profile with `r = x` -- plus a quad grid cap. The
     cross-section is not made circular: each ring is the boundary
     loop's own radial vectors scaled, so the finger keeps its oval and
     its orientation.
  4  REBIND. Shape keys, weights and UVs are rewritten explicitly
     afterwards rather than left to bmesh's interpolation, and the
     report states what every one of them was set from.

WHAT IS DELIBERATELY NOT DONE HERE: no landmark vertex is displaced, no
vertex outside a tip region moves, the palm is not re-authored, the arm
is untouched past the wrist, and the thumb is not touched at all
(ruling 5).

BLENDER EXITS 0 ON AN UNCAUGHT EXCEPTION. Exits through `os._exit`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

try:                                              # pragma: no cover
    import bmesh
    import bpy
    from mathutils import Vector
except ImportError:                               # pragma: no cover
    bmesh = bpy = Vector = None

from blender_scripts.authoring import stage_report  # noqa: E402
from blender_scripts.authoring.hand import handgeom as hg  # noqa: E402

SIDES = ("Left", "Right")
FINGERS = ("Index", "Middle", "Little")
JOINTS = ("Proximal", "Intermediate", "Distal")

#: How far back from `s = 1.00` the rebuilt cap starts, in mm. 9.0 is
#: chosen against the measurement, not inherited: at 9 mm the cap
#: regions are 4 to 12 vertices, every boundary loop measured is a
#: single clean cycle, and the region stays inside the Distal segment
#: on all six fingers (the Distal fraction is 0.24999 of a 49.5 mm
#: Index, i.e. 12.4 mm). The driver widens it automatically, 1 mm at a
#: time, when a cut does not produce one clean cycle.
DEFAULT_CUT_MM = 9.0
MAX_CUT_MM = 15.0

#: Anything further from the digit axis than this is a different
#: finger, not this one. The largest measured digit radius on this mesh
#: is 17.0812 mm, so 25 mm admits the whole shell and excludes a
#: neighbour whose axis is `spread / 2` = 37.5 mm away.
AXIS_RADIUS_LIMIT_MM = 25.0

#: The cap closure is a growth rule, so it is bounded. A fingertip cap
#: on this mesh is 3 to 17 vertices; anything that reaches 400 has left
#: the digit and the driver refuses that cut rather than authoring
#: something it cannot verify.
CLOSURE_MAX_ROUNDS = 8
CLOSURE_MAX_VERTICES = 400

#: The tip sphere is clamped into this band. The lower end keeps a
#: rebuilt tip from being sharper than the mesh's own 4.93 mm median
#: vertex spacing; the upper end is a fraction of the cut, so the dome
#: always has some shaft to blend into.
MIN_TIP_RADIUS_MM = 3.0
TIP_RADIUS_CUT_FRACTION = 0.80


_T0 = time.time()


def _stage(msg):                                  # pragma: no cover
    """Progress, flushed, with elapsed seconds.

    Blender BLOCK-BUFFERS a redirected stdout, so a run that is killed
    prints nothing at all -- which is exactly how the first attempt at
    this authoring pass produced fifteen minutes of silence and no
    evidence of where it had stopped. The elapsed time is here for the
    same reason: without it, a sequence of markers says where a run got
    to and not which step cost the time.
    """
    print(f"[handshell {time.time() - _T0:7.1f}s] {msg}", flush=True)


class HandShellError(RuntimeError):
    """This tip cannot be rebuilt, and the driver refuses rather than
    authoring something it cannot verify."""


# ---------------------------------------------------------------------
# pure helpers that the driver uses (no bpy)
# ---------------------------------------------------------------------

def affine_uv_fit(samples):
    """Least-squares `uv = A p + c` over `[(p3, uv2), ...]`.

    Eight unknowns, solved as two independent 4-parameter fits with
    normal equations and Gaussian elimination -- `numpy` is not a
    dependency of this repository's Blender scripts and this is a 4x4.

    Returns a callable `p -> (u, v)`, or `None` when the samples are
    degenerate (fewer than four, or a singular design). A `None` here
    is reported, never silently replaced by zeros.
    """
    if len(samples) < 4:
        return None
    ata = [[0.0] * 4 for _ in range(4)]
    atb = [[0.0] * 2 for _ in range(4)]
    for p, uv in samples:
        row = (p[0], p[1], p[2], 1.0)
        for i in range(4):
            for j in range(4):
                ata[i][j] += row[i] * row[j]
            atb[i][0] += row[i] * uv[0]
            atb[i][1] += row[i] * uv[1]
    sol = _solve4(ata, atb)
    if sol is None:
        return None

    def apply(p):
        row = (p[0], p[1], p[2], 1.0)
        return (sum(row[i] * sol[i][0] for i in range(4)),
                sum(row[i] * sol[i][1] for i in range(4)))
    return apply


def _solve4(a, b):
    """Gaussian elimination with partial pivoting on a 4x4 with two
    right-hand sides. Returns None on a singular matrix."""
    n = 4
    m = [list(a[i]) + list(b[i]) for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-14:
            return None
        m[col], m[piv] = m[piv], m[col]
        inv = 1.0 / m[col][col]
        for j in range(col, n + 2):
            m[col][j] *= inv
        for r in range(n):
            if r == col:
                continue
            f = m[r][col]
            if f == 0.0:
                continue
            for j in range(col, n + 2):
                m[r][j] -= f * m[col][j]
    return [[m[i][n], m[i][n + 1]] for i in range(n)]


def blend_weights(neighbours, point, power=2.0, eps=1e-9):
    """Inverse-distance blend of `[(pos, {group: w}), ...]` at `point`.

    Normalised to sum 1, so a blended vertex is still fully skinned.
    Used for every vertex the dome creates: the boundary loop is
    Distal-dominant on all six fingers, so a blend of it is too -- and
    the driver verifies that afterwards rather than assuming it, because
    the fingertip criterion counts DOMINANT weight (plan §2a).
    """
    acc, total = {}, 0.0
    for pos, w in neighbours:
        d = hg.dist(pos, point)
        k = 1.0 / ((d + eps) ** power)
        total += k
        for g, val in w.items():
            acc[g] = acc.get(g, 0.0) + k * val
    if total == 0.0:
        return {}
    out = {g: v / total for g, v in acc.items()}
    s = sum(out.values())
    return {g: v / s for g, v in out.items()} if s > 0 else out


def dominant(w):
    return max(w.items(), key=lambda kv: kv[1])[0] if w else ""


# ---------------------------------------------------------------------
# the driver
# ---------------------------------------------------------------------

def _resolve(kind, name=None):                    # pragma: no cover
    if name:
        ob = bpy.data.objects.get(name)
        if ob is None or ob.type != kind:
            raise HandShellError(f"no {kind} named {name!r}")
        return ob
    found = [o for o in bpy.data.objects if o.type == kind]
    if not found:
        raise HandShellError(f"no {kind} in this file")
    if kind == "MESH":
        return max(found, key=lambda o: len(o.data.vertices))
    if len(found) != 1:
        raise HandShellError(f"{len(found)} armatures; pass --armature")
    return found[0]


def _cap_region(bm, verts_in_range):              # pragma: no cover
    """Connected component of `verts_in_range` containing its most
    distal member, then closed under "all my faces are going"."""
    if not verts_in_range:
        return set()
    seed = max(verts_in_range, key=lambda kv: kv[1])[0]
    inrange = {v for v, _ in verts_in_range}
    region, stack = {seed}, [seed]
    while stack:
        v = stack.pop()
        for e in v.link_edges:
            o = e.other_vert(v)
            if o in inrange and o not in region:
                region.add(o)
                stack.append(o)
    # Closure: a vertex every one of whose faces is being deleted would
    # be left loose, so it belongs to the region. BOUNDED, because the
    # closure is a growth rule and an unbounded growth rule on a closed
    # surface can walk off the fingertip and eat the arm. A cut that
    # needs more than a handful of rounds is a cut that has escaped its
    # digit, and refusing is how the driver finds that out in seconds
    # instead of grinding.
    for _round in range(CLOSURE_MAX_ROUNDS):
        if len(region) > CLOSURE_MAX_VERTICES:
            raise HandShellError(
                f"the cap closure reached {len(region)} vertices; this cut "
                "is not bounded by the digit")
        doomed = {f for v in region for f in v.link_faces}
        extra = set()
        for f in doomed:
            for v in f.verts:
                if v in region:
                    continue
                if v.link_faces and all(g in doomed for g in v.link_faces):
                    extra.add(v)
        if not extra:
            return region
        region |= extra
    raise HandShellError(
        f"the cap closure did not settle in {CLOSURE_MAX_ROUNDS} rounds")


def _boundary_cycle(rim):                         # pragma: no cover
    """Order the hole's rim and record which way the shell winds it.

    `rim` is `[(edge, surviving_face), ...]`. Returns the rim vertices
    in the order the SURVIVING faces traverse them, so a new face built
    on that edge must use it backwards -- which is how a manifold
    stays consistently wound without recalculating anything.
    """
    directed = {}
    for e, f in rim:
        a = b = None
        for lp in f.loops:
            nx = lp.link_loop_next
            if {lp.vert, nx.vert} == set(e.verts):
                a, b = lp.vert, nx.vert
                break
        if a is None:
            continue
        if a in directed:
            raise HandShellError(
                "the hole rim is pinched: a vertex leaves it twice")
        directed[a] = b
    if not directed:
        raise HandShellError("no hole rim was produced by the cut")
    start = next(iter(directed))
    cycle, seen = [start], {start}
    cur = directed[start]
    while cur != start:
        if cur not in directed:
            raise HandShellError("the hole rim is not a closed cycle")
        if cur in seen:
            raise HandShellError("the hole rim self-intersects")
        cycle.append(cur)
        seen.add(cur)
        cur = directed[cur]
    if len(cycle) != len(directed):
        raise HandShellError(
            f"the cut produced {len(directed) - len(cycle)} extra rim "
            "vertices: more than one hole")
    return cycle


def _agree_with(seed_faces, patch_faces):         # pragma: no cover
    """Make a patch agree with the shell it is stitched to.

    A shared manifold edge is traversed in OPPOSITE directions by its
    two faces. The patch is internally consistent by construction --
    `handgeom.grid_cap_dims` emits every quad the same way round -- so
    ONE shared edge decides the whole patch, and if it disagrees every
    patch face is flipped.

    This replaces a breadth-first propagation that hung for fifteen
    minutes on the first authoring attempt. A walk was never needed: a
    patch whose winding is generated, rather than found, has one degree
    of freedom, not one per face.
    """
    def traversal(f, e):
        for lp in f.loops:
            if {lp.vert, lp.link_loop_next.vert} == set(e.verts):
                return (lp.vert, lp.link_loop_next.vert)
        return None

    seeds = set(seed_faces)
    for f in patch_faces:
        for e in f.edges:
            for g in e.link_faces:
                if g not in seeds:
                    continue
                tf, tg = traversal(f, e), traversal(g, e)
                if tf is None or tg is None:
                    continue
                if tf != tg:
                    return 0
                for h in patch_faces:
                    h.normal_flip()
                return len(patch_faces)
    return 0


def plan_tip(bm, root, tip, cut_mm, kind="dome"):  # pragma: no cover
    """Decide the cut WITHOUT touching the mesh.

    A cut that turns out not to produce one clean rim has to be
    retried at a deeper station, and a retry after a partial mutation
    would be operating on a mesh the previous attempt had already torn.
    So everything that can refuse is decided here, read-only, and
    `apply_tip` only ever runs on a plan that is already known good.
    """
    axis_len = hg.dist(tip, root)
    u = hg.normalized(hg.sub(tip, root))

    def from_tip(p):
        return (axis_len - hg.dot(hg.sub(p, root), u)) * 1000.0

    def radial(p):
        d = hg.sub(p, root)
        return hg.sub(d, hg.scale(u, hg.dot(d, u)))

    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    cand = []
    for v in bm.verts:
        p = tuple(v.co)
        if from_tip(p) < cut_mm and hg.length(radial(p)) * 1000.0 \
                < AXIS_RADIUS_LIMIT_MM:
            cand.append((v, hg.dot(hg.sub(p, root), u)))
    if not cand:
        raise HandShellError(f"no vertex within {cut_mm:.1f} mm of the tip")

    region = _cap_region(bm, cand)
    doomed = sorted({f for v in region for f in v.link_faces},
                    key=lambda f: f.index)
    if not doomed:
        raise HandShellError("the cap region carries no faces")
    doomed_set = set(doomed)

    rim = []
    for e in {e for f in doomed for e in f.edges}:
        surviving = [f for f in e.link_faces if f not in doomed_set]
        if len(surviving) == 1:
            rim.append((e, surviving[0]))
    cycle = _boundary_cycle(rim)
    B = len(cycle)
    if B < 4:
        raise HandShellError(f"the rim is only {B} vertices; nothing to "
                             "loft from")

    rim_pos = [tuple(v.co) for v in cycle]
    rim_x = [from_tip(p) for p in rim_pos]
    rim_q = [radial(p) for p in rim_pos]
    rim_r = [hg.length(q) * 1000.0 for q in rim_q]
    if min(rim_r) <= 1e-6:
        raise HandShellError("a rim vertex sits on the digit axis")
    x_b = sum(rim_x) / B
    r_b = sum(rim_r) / B

    scatter = [(from_tip(tuple(v.co)),
                hg.length(radial(tuple(v.co))) * 1000.0) for v in region]
    profile = hg.bin_profile(scatter)
    solved = hg.solve_tip_radius(profile)
    fitted = hg.fit_taper_exponent(scatter)
    r_cap = TIP_RADIUS_CUT_FRACTION * x_b
    if r_cap <= MIN_TIP_RADIUS_MM:
        raise HandShellError(
            f"the rim sits {x_b:.3f} mm from the tip, too close to carry a "
            f"{MIN_TIP_RADIUS_MM} mm tip")
    R = solved if solved is not None else 0.6 * x_b
    R = max(MIN_TIP_RADIUS_MM, min(R, r_cap))
    exponent = hg.CLAW_EXPONENT_MIN if fitted is None else max(
        hg.CLAW_EXPONENT_MIN, min(hg.CLAW_EXPONENT_MAX, fitted))
    try:
        if kind == "claw":
            schedule = hg.claw_schedule(x_b, r_b, exponent)
        else:
            schedule = hg.tip_schedule(x_b, r_b, R)
    except ValueError as exc:
        raise HandShellError(str(exc)) from exc

    return {
        "axis_len": axis_len, "u": u, "root": root, "tip": tip,
        "from_tip": from_tip, "radial": radial,
        "cut_mm": cut_mm, "region": region, "doomed": doomed,
        "cycle": cycle, "B": B, "rim_x": rim_x, "rim_q": rim_q,
        "rim_r": rim_r, "x_b": x_b, "r_b": r_b,
        "profile": profile, "solved": solved, "R": R,
        "kind": kind, "exponent_fitted": fitted, "exponent": exponent,
        "schedule": schedule, "scatter": scatter,
    }


def apply_tip(bm, plan, uv_layer, deform_layer,
              group_names):                       # pragma: no cover
    """Author the dome the plan describes. Returns what it did."""
    region = plan["region"]
    doomed = plan["doomed"]
    cycle = plan["cycle"]
    B = plan["B"]
    root, u, axis_len = plan["root"], plan["u"], plan["axis_len"]
    radial = plan["radial"]
    R, schedule = plan["R"], plan["schedule"]
    rim_x, rim_q, rim_r = plan["rim_x"], plan["rim_q"], plan["rim_r"]
    x_b, r_b = plan["x_b"], plan["r_b"]

    region_indices = sorted(v.index for v in region)
    mat_nr = doomed[0].material_index
    smooth = doomed[0].smooth

    # UV samples over the domain being REPLACED, not extrapolated from
    # its rim. An affine fit over the patch that is going away is an
    # interpolation; a fit over the rim alone is an extrapolation into
    # the one place the texture is about to change.
    uv_samples = []
    seamed = False
    if uv_layer is not None:
        per_vert = {}
        for f in doomed:
            for lp in f.loops:
                uv = tuple(lp[uv_layer].uv)
                uv_samples.append((tuple(lp.vert.co), uv))
                prev = per_vert.get(lp.vert.index)
                if prev is not None and (abs(prev[0] - uv[0]) > 1e-6
                                         or abs(prev[1] - uv[1]) > 1e-6):
                    seamed = True
                per_vert[lp.vert.index] = uv
    uv_fn = affine_uv_fit(uv_samples) if uv_samples else None
    _stage('  uv fit done')

    rim_weights = []
    if deform_layer is not None:
        for v in cycle:
            rim_weights.append(
                (tuple(v.co), {group_names[k]: w
                               for k, w in v[deform_layer].items()
                               if k in group_names}))

    _stage('  rim weights done')
    edges_of_doomed = {e for f in doomed for e in f.edges}
    bmesh.ops.delete(bm, geom=doomed, context="FACES_ONLY")
    _stage('  faces deleted')
    wire = [e for e in edges_of_doomed if e.is_valid and not e.link_faces]
    for e in wire:
        bm.edges.remove(e)

    def ring_positions(x_mm, r_mm):
        s = r_mm / r_b
        out = []
        for i in range(B):
            # the rim's own axial waviness decays with the radius, so
            # the apex is a point rather than a wobble
            x_i = x_mm + (rim_x[i] - x_b) * s
            axis_pt = hg.add(root, hg.scale(u, axis_len - x_i / 1000.0))
            dirn = hg.scale(rim_q[i], 1000.0 / rim_r[i])
            out.append(hg.add(axis_pt,
                              hg.scale(dirn, rim_r[i] * s / 1000.0)))
        return out

    wanted = [ring_positions(x, r) for x, r in schedule]
    free = sorted(region, key=lambda v: v.index)
    needed = sum(len(r) for r in wanted)
    if needed < len(free):
        raise HandShellError(
            f"the dome wants {needed} vertices and the cut freed "
            f"{len(free)}; the extra would be left loose")

    _stage('  ring positions done')
    made, reused, created = [], 0, 0
    fi = 0
    for ring in wanted:
        row = []
        for p in ring:
            if fi < len(free):
                v = free[fi]
                fi += 1
                v.co = Vector(p)
                reused += 1
            else:
                v = bm.verts.new(Vector(p))
                created += 1
            row.append(v)
        made.append(row)
    _stage('  verts placed')
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    _stage('  tables updated')

    new_faces = []
    prev = cycle
    for row in made:
        for i in range(B):
            a, b = prev[i], prev[(i + 1) % B]
            wa, wb = row[i], row[(i + 1) % B]
            f = bm.faces.new((b, a, wa, wb))
            f.material_index = mat_nr
            f.smooth = smooth
            new_faces.append(f)
        prev = row
    band_faces = list(new_faces)

    # -- the cap ---------------------------------------------------------
    # `bmesh.ops.grid_fill` was tried first and is NOT used: on this rim
    # it returned no faces, and the fallback path then cost fifteen
    # minutes inside a normal-propagation walk over geometry the fill
    # had left in an odd state. The cap is built here instead, from
    # `handgeom.grid_cap_dims`, which is deterministic, all-quad,
    # pole-free for every even rim, and unit tested off Blender.
    last = made[-1]
    dims = hg.even_grid_dims(B)
    cap_faces, cap_new_verts = [], []
    if dims is None:
        # An odd rim has no all-quad patch. An n-gon, NOT a fan to an
        # apex: a fan is the pole `ZYVRAX-HAND-PIPELINE.md` H9 forbids
        # and the first thing `digit_density`'s decimator collapses.
        f = bm.faces.new(list(reversed(last)))
        f.material_index = mat_nr
        f.smooth = smooth
        cap_faces = [f]
        cap_kind = f"ngon-{B}"
    else:
        a, b = dims
        walk, n_interior, quads = hg.grid_cap_dims(a, b)
        # reversed, because the band traverses its last ring forwards
        # and the two faces on a shared edge must disagree
        rim_verts = [last[(-k) % B] for k in range(B)]
        node = {}
        for k, ij in enumerate(walk):
            node[ij] = rim_verts[k]

        def _at(i, j):
            return tuple(node[(i, j)].co)

        edges = (lambda v: _at(0, min(int(round(v * b)), b)),
                 lambda v: _at(a, min(int(round(v * b)), b)),
                 lambda uu: _at(min(int(round(uu * a)), a), 0),
                 lambda uu: _at(min(int(round(uu * a)), a), b))
        for i in range(1, a):
            for j in range(1, b):
                p3 = hg.coons((i / a, j / b), edges)
                v = bm.verts.new(Vector(p3))
                node[(i, j)] = v
                cap_new_verts.append(v)
        for q in quads:
            corners = []
            for idx in q:
                if idx < B:
                    corners.append(node[walk[idx]])
                else:
                    ii = (idx - B) // (b - 1) + 1
                    jj = (idx - B) % (b - 1) + 1
                    corners.append(node[(ii, jj)])
            f = bm.faces.new(corners)
            f.material_index = mat_nr
            f.smooth = smooth
            cap_faces.append(f)
        cap_kind = f"grid-{a}x{b}"

    # the Coons blend lays the interior flat; put it on the tip sphere,
    # which is the surface every ring is already on. `axis_pt + q` keeps
    # the patch's own azimuth and radius and moves only the axial
    # coordinate, so the grid is not re-parameterised.
    for v in cap_new_verts:
        q3 = radial(tuple(v.co))
        d = hg.length(q3) * 1000.0
        if plan["kind"] == "claw":
            x = hg.power_axial_at(d, x_b, r_b, plan["exponent"])
        else:
            x = R - math.sqrt(max(0.0, R * R - min(d, R) ** 2))
        axis_pt = hg.add(root, hg.scale(u, axis_len - x / 1000.0))
        v.co = Vector(hg.add(axis_pt, q3)) if d > 1e-9 else Vector(axis_pt)

    flipped = _agree_with(band_faces, cap_faces)
    _stage('  oriented')
    new_faces += cap_faces

    authored = [v for row in made for v in row] + cap_new_verts

    if uv_layer is not None and uv_fn is not None:
        for f in new_faces:
            for lp in f.loops:
                lp[uv_layer].uv = uv_fn(tuple(lp.vert.co))

    if deform_layer is not None and rim_weights:
        for v in authored:
            w = blend_weights(rim_weights, tuple(v.co))
            v[deform_layer].clear()
            for g, val in w.items():
                if val <= 1e-6:
                    continue
                key = group_names.inverse.get(g)
                if key is not None:
                    v[deform_layer][key] = val

    _stage('  rebound')
    bm.verts.index_update()
    bm.faces.index_update()
    bm.edges.index_update()
    _stage('  indices updated')

    dom_groups = sorted({dominant(blend_weights(rim_weights, tuple(v.co)))
                         for v in authored}) if rim_weights else []

    return {
        "cut_mm": plan["cut_mm"],
        "axis_len_mm": round(axis_len * 1000.0, 4),
        "region_vertices": len(region),
        "region_vertex_indices": region_indices,
        "faces_deleted": len(doomed),
        "wire_edges_removed": len(wire),
        "rim_size": B,
        "rim_mean_from_tip_mm": round(x_b, 4),
        "rim_mean_radius_mm": round(r_b, 4),
        "profile_kind": plan["kind"],
        "taper_exponent_fitted": (round(plan["exponent_fitted"], 4)
                                  if plan["exponent_fitted"] is not None
                                  else None),
        "taper_exponent_used": round(plan["exponent"], 4),
        "taper_exponent_clamped": (
            plan["exponent_fitted"] is None
            or abs(plan["exponent"] - plan["exponent_fitted"]) > 1e-9),
        "tip_radius_solved_mm": (round(plan["solved"], 4)
                                 if plan["solved"] is not None else None),
        "tip_radius_used_mm": round(R, 4),
        "tip_radius_clamped": (plan["solved"] is None
                               or abs(R - plan["solved"]) > 1e-9),
        "profile_binned": [(round(a, 4), round(b, 4))
                           for a, b in plan["profile"]],
        "ring_stations_from_tip_mm": [round(x, 4) for x, _ in schedule],
        "ring_radii_mm": [round(r, 4) for _, r in schedule],
        "rings_added": len(made),
        "vertices_reused": reused,
        "vertices_created": created + len(cap_new_verts),
        "cap": cap_kind,
        "cap_interior_vertices": len(cap_new_verts),
        "cap_faces": len(cap_faces),
        "faces_created": len(new_faces),
        "cap_faces_flipped_to_agree": flipped,
        "uv_fit": "affine" if uv_fn is not None else "NONE",
        "uv_samples": len(uv_samples),
        "uv_boundary_seamed": seamed,
        "dominant_groups_authored": dom_groups,
        "predicted_window": hg.schedule_window_count(
            schedule, B, len(cap_new_verts)),
        "authored_vertex_ids": sorted(v.index for v in authored),
        # The rim is NOT authored -- not one of its vertices moves --
        # but every one of them gains new faces, and a vertex normal is
        # the average of its faces. So the rim is exactly where a
        # shading normal is expected to turn at 0.000 mm displacement,
        # and naming it here is what lets the freeze tell that apart
        # from a normal turning somewhere it has no business turning.
        "rim_vertex_ids": sorted(v.index for v in cycle),
    }

class _Names(dict):                               # pragma: no cover
    """`{deform key -> group name}` with a reverse view, so the deform
    layer can be written back by key."""

    def __init__(self, mapping):
        super().__init__(mapping)
        self.inverse = {v: k for k, v in mapping.items()}


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--cut", type=float, default=DEFAULT_CUT_MM)
    ap.add_argument("--profile", choices=("dome", "claw"), default="dome",
                    help="dome = a sphere cap at the digit's own inscribed "
                         "radius; claw = a power taper to a point at the "
                         "finger's own fitted exponent")
    ap.add_argument("--dry-run", action="store_true")
    rest = argv
    if rest is None:
        rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(rest)

    bpy.ops.wm.open_mainfile(filepath=args.blend)
    ob = _resolve("MESH")
    arm = _resolve("ARMATURE")
    me = ob.data
    bones = arm.data.bones

    n_base = len(me.vertices)
    base_co = [tuple(v.co) for v in me.vertices]
    keys = me.shape_keys
    block_names = list(keys.key_blocks.keys()) if keys else []
    block_data = {n: [tuple(d.co) for d in keys.key_blocks[n].data]
                  for n in block_names}

    _stage(f"opened {n_base} verts, {len(block_names)} key blocks")
    bm = bmesh.new()
    bm.from_mesh(me)
    _stage("bmesh loaded")
    bm.verts.ensure_lookup_table()
    uv_layer = bm.loops.layers.uv.active
    deform_layer = bm.verts.layers.deform.active
    group_names = _Names({g.index: g.name for g in ob.vertex_groups})

    report = {"schema": "af-hand-shell/1",
              "subject": args.blend,
              "base_vertices": n_base,
              "shape_key_blocks": len(block_names),
              "cut_requested_mm": args.cut,
              "profile_kind": args.profile,
              "digits": {}}

    for side in SIDES:
        for dname in FINGERS:
            segs = [f"{side}{dname}{j}" for j in JOINTS]
            present = [b for b in segs if b in bones]
            if not present:
                report["digits"][f"{side}{dname}"] = {"present": False}
                continue
            root = tuple(bones[present[0]].head_local)
            tip = tuple(bones[present[-1]].tail_local)
            cut = args.cut
            plan = None
            errors = []
            while cut <= MAX_CUT_MM:
                try:
                    _stage(f"{side}{dname} plan cut={cut:.1f}")
                    plan = plan_tip(bm, root, tip, cut,
                                    kind=args.profile)
                    break
                except HandShellError as exc:
                    errors.append(f"cut {cut:.1f}: {exc}")
                    cut += 1.0
            if plan is None:
                raise HandShellError(
                    f"{side}{dname}: no cut in [{args.cut}, {MAX_CUT_MM}] "
                    f"produced one clean rim; {errors}")
            _stage(f"{side}{dname} plan ok rim={plan['B']} "
                   f"region={len(plan['region'])} R={plan['R']:.3f} "
                   f"p={plan['exponent']:.3f}")
            rec = apply_tip(bm, plan, uv_layer, deform_layer, group_names)
            _stage(f"{side}{dname} authored +{rec['vertices_created']}v "
                   f"{rec['faces_created']}f cap={rec['cap']}")
            rec["cut_attempts"] = errors
            report["digits"][f"{side}{dname}"] = rec

    _stage("to_mesh")
    bm.to_mesh(me)
    bm.free()
    me.update()
    _stage("to_mesh done")

    n_new = len(me.vertices)
    report["candidate_vertices"] = n_new
    report["vertices_added"] = n_new - n_base

    authored = set()
    for rec in report["digits"].values():
        if rec.get("present") is False:
            continue
        authored.update(rec["authored_vertex_ids"])
        authored.update(rec["region_vertex_indices"])
    report["authored_vertex_count"] = len(authored)

    # -- shape keys, rewritten explicitly -------------------------------
    # bmesh interpolates shape layers on its own and this does not trust
    # it: every block is written from the recorded base, and the Basis
    # is set to the mesh so `base mesh == Basis` (Z5's repair) holds by
    # construction rather than by hope.
    key_report = {}
    if keys:
        _stage("shape keys")
        new_co = [tuple(v.co) for v in me.vertices]
        for name in block_names:
            kb = keys.key_blocks[name]
            if len(kb.data) != n_new:
                raise HandShellError(
                    f"key block {name!r} is {len(kb.data)} long, "
                    f"mesh is {n_new}")
            old = block_data[name]
            moved = 0
            for i in range(n_new):
                if i < n_base and i not in authored:
                    if tuple(kb.data[i].co) != old[i]:
                        kb.data[i].co = Vector(old[i])
                        moved += 1
                else:
                    kb.data[i].co = Vector(new_co[i])
            key_report[name] = moved
    report["shape_key_blocks_after"] = (
        len(keys.key_blocks) if keys else 0)
    report["shape_key_values_restored"] = sum(key_report.values())
    report["shape_key_offsets_on_authored_vertices"] = "zeroed to base"

    # -- verify the promises this lane makes ---------------------------
    _stage("shape keys done")
    unmoved = 0
    worst = 0.0
    for i in range(n_base):
        if i in authored:
            continue
        d = hg.dist(base_co[i], tuple(me.vertices[i].co)) * 1000.0
        if d > 1e-5:
            unmoved += 1
            worst = max(worst, d)
    report["untouched_vertices_that_moved"] = unmoved
    report["worst_untouched_move_mm"] = round(worst, 6)

    _stage("verify done")
    if not args.dry_run:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(out), copy=True,
                                    compress=False)
        report["out"] = str(out)
        # Hash what was just written, beside what was just written. See
        # `blender_scripts/authoring/stage_report.py`: a candidate that
        # cannot prove what it is does not get built from, and only the
        # producer can prove it.
        report["output"] = stage_report.output_record(out)
        report["stage_report"] = str(stage_report.write_stage_report(
            out, stage="hand/handshell",
            extra={"schema": report["schema"],
                   "subject": report["subject"],
                   "profile_kind": report["profile_kind"],
                   "cut_requested_mm": report["cut_requested_mm"]}))

    rp = Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    with open(rp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print("HAND_SHELL_OK", n_base, "->", n_new)
    return 0


if __name__ == "__main__":                        # pragma: no cover
    try:
        _rc = main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc)
