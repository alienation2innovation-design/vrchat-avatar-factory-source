"""Author the thumb. THIS WRITES A CANDIDATE .blend.

    blender --background --factory-startup --python thumbshell.py -- \
        --blend <in.blend> --out <cand.blend> --report <r.json>

The lane holds the Blender lease, capacity 1, pinned 4.5.12.

WHAT IT DOES, in one paragraph. For each side it cuts a patch out of the
palm around the thumb's METACARPAL HEAD -- `ThumbProximal.tail`, which
is the knuckle row the fingers are also rooted on -- lofts a web from
that rim up to the first ring of the free thumb, runs rings along the
chain on the accepted fingers' own claw taper, and closes the tip with
the same all-quad grid cap `z11-hand-shell` used. Then it rewrites every
shape-key block explicitly from the recorded base, sets the Basis to the
mesh so `base == Basis` holds by construction, and measures how far
every vertex it did NOT author moved.

WHAT IT DELIBERATELY DOES NOT DO. It does not move a bone head, tail or
roll -- the armature is opened, read, and written back untouched. It does
not re-author the palm, the fingertips or the arm: the only existing
vertices it may move are the interior of the cut patch, and those are
enumerated by index in the report, with their displacement and their
dominant vertex group, because "the palm is unmoved" is a claim that has
to survive somebody checking it.

THE INSTRUMENT THAT WILL NOT SEE THIS. `region_freeze.py` returns
UNMEASURED for an object whose vertex count changed -- correct behaviour
since its repair, and this lane changes it. So the comparison it cannot
do is done here and in `fleshverify.py` instead: base-vertex-for-base-
vertex, by original index, which is well defined because nothing is ever
deleted and the new vertices are all appended.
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
    import bpy
    import bmesh
    from mathutils import Vector
except ImportError:                               # pragma: no cover
    bpy = bmesh = Vector = None

from blender_scripts.authoring import stage_report            # noqa: E402
from blender_scripts.authoring.hand import handgeom as hg     # noqa: E402
from blender_scripts.authoring.hand import handshell as hs    # noqa: E402
from blender_scripts.authoring.thumb import thumbprobe as tp  # noqa: E402
from blender_scripts.authoring.thumbflesh import fleshgeom as fg  # noqa: E402
from factory.motion import digit_axis as da                   # noqa: E402

_T0 = time.time()
SIDES = ("Left", "Right")

#: Cut radii to try, in millimetres, around the metacarpal head. The
#: search starts at 16 and stops at 30: measured, the palm surface is
#: 12.94 mm from the axis at the MCP station, so a ball smaller than
#: about 14 mm touches nothing, and one larger than 30 mm is reaching
#: for the adjacent digit rather than the web.
CUT_RADII_MM = (16.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0, 30.0)

#: Rings interpolated between the cut rim and the first thumb ring.
#: The rim lies ON the palm and the first ring encircles the axis about
#: 13 mm above it; two intermediate loops turn that step into a web.
WEB_RINGS = 2

#: A rim smaller than this cannot carry a digit. `z11-hand-shell` used
#: the same floor for the same reason.
MIN_RIM = 8


def _stage(msg):                                  # pragma: no cover
    print("[%8.2fs] %s" % (time.time() - _T0, msg), flush=True)


class ThumbShellError(RuntimeError):
    pass


# ---------------------------------------------------------------------


def _loop_offset(rim_pts, ring_pts):              # pragma: no cover
    """Best `(offset, direction)` matching two closed loops.

    Both loops have the same length. The rim's traversal order is fixed
    by `_boundary_cycle` -- it is the order the SURVIVING faces walk it
    -- so the ring is the one that has to agree, and it has exactly
    `2n` ways to. Chosen by total squared distance, which is the same
    criterion a bridge tool uses and the reason a bridged loop does not
    come out twisted.
    """
    n = len(rim_pts)
    best = None
    for direction in (1, -1):
        for off in range(n):
            tot = 0.0
            for i in range(n):
                j = (off + direction * i) % n
                d = da.sub(rim_pts[i], ring_pts[j])
                tot += da.dot(d, d)
            if best is None or tot < best[0]:
                best = (tot, off, direction)
    return best[1], best[2], math.sqrt(best[0] / n) * 1000.0


def plan_side(bm, bones, side, hand_vec, min_rim=MIN_RIM,
              force_cut=None):                    # pragma: no cover
    """Decide the cut WITHOUT touching the mesh.

    Everything that can refuse lives here, exactly as `plan_tip` does,
    so a retry at a wider radius never operates on a mesh a previous
    attempt has already torn.
    """
    thumb = tp.digit_rest(bones, side, "Thumb")
    segs = [da.length(da.sub(b.tail, b.head)) * 1e3 for b in thumb.bones]
    bounds = fg.chain_bounds_mm(segs)
    joints = [thumb.bones[0].head] + [b.tail for b in thumb.bones]
    root, tip = thumb.bones[0].head, thumb.bones[-1].tail
    chain_len = bounds[-1]
    u = da.unit(da.sub(tip, root))
    mcp = thumb.bones[0].tail

    e1, e2 = fg.ring_frame(u, hand_vec)
    sign = 1 if side == "Left" else -1

    bm.verts.ensure_lookup_table()
    bm.verts.index_update()

    errors = []
    viable = []
    radii = CUT_RADII_MM if force_cut is None else (force_cut,)
    for cut in radii:
        cand = [(v, -hg.dist(tuple(v.co), mcp)) for v in bm.verts
                if hg.dist(tuple(v.co), mcp) * 1e3 <= cut]
        if not cand:
            errors.append("cut %.1f: no vertex in the ball" % cut)
            continue
        try:
            region = hs._cap_region(bm, cand)
        except hs.HandShellError as exc:
            errors.append("cut %.1f: %s" % (cut, exc))
            continue
        doomed = sorted({f for v in region for f in v.link_faces},
                        key=lambda f: f.index)
        if not doomed:
            errors.append("cut %.1f: the region carries no faces" % cut)
            continue
        doomed_set = set(doomed)
        rim = []
        for e in {e for f in doomed for e in f.edges}:
            surviving = [f for f in e.link_faces if f not in doomed_set]
            if len(surviving) == 1:
                rim.append((e, surviving[0]))
        try:
            cycle = hs._boundary_cycle(rim)
        except hs.HandShellError as exc:
            errors.append("cut %.1f: %s" % (cut, exc))
            continue
        B = len(cycle)
        if B < min_rim:
            errors.append("cut %.1f: rim is only %d vertices" % (cut, B))
            continue

        rim_pos = [tuple(v.co) for v in cycle]
        rim_s = [da.dot(da.sub(p, root), u) * 1e3 for p in rim_pos]
        rim_x = [chain_len - s for s in rim_s]
        x_b = sum(rim_x) / B
        rim_q = [da.sub(da.sub(p, root),
                        da.scale(u, da.dot(da.sub(p, root), u)))
                 for p in rim_pos]
        rim_r = [da.length(q) * 1e3 for q in rim_q]
        r_b = sum(rim_r) / B
        if x_b <= fg.CLAW_RIM_MM:
            errors.append("cut %.1f: the rim sits %.3f mm from the tip, "
                          "inside the claw" % (cut, x_b))
            continue
        viable.append({
            "side": side, "cut_mm": cut, "attempts": errors,
            "region": region, "doomed": doomed, "cycle": cycle, "B": B,
            "root": root, "tip": tip, "u": u, "e1": e1, "e2": e2,
            "sign": sign, "mcp": mcp, "chain_len_mm": chain_len,
            "bounds_mm": bounds, "joints": joints, "segments_mm": segs,
            "rim_x_mm": rim_x, "rim_r_mm": rim_r,
            "rim_mean_x_mm": x_b, "rim_mean_r_mm": r_b,
            "free_start_mm": fg.free_start_mm(segs),
            "free_length_mm": fg.free_length_mm(segs),
            "footprint": len(region),
        })
    if not viable:
        raise ThumbShellError("%s: no cut in %s produced one clean rim; %s"
                              % (side, list(radii), errors))
    #: THE RULE, stated so it is not a preference. Take the SMALLEST
    #: cut that clears `min_rim`. The palm lane rejected `p2-legible`
    #: for turning 224 normals to move 39 per cent fewer vertices, so
    #: a wider cut has to buy something; a rim that already carries
    #: the digit buys nothing and costs palm.
    chosen = min(viable, key=lambda v: v["cut_mm"])
    chosen["viable_cuts"] = [
        {"cut_mm": v["cut_mm"], "rim": v["B"],
         "footprint_vertices": v["footprint"],
         "rim_mean_from_tip_mm": round(v["rim_mean_x_mm"], 4),
         "rim_mean_radius_mm": round(v["rim_mean_r_mm"], 4)}
        for v in viable]
    return chosen


def digit_scatter(mesh, weights, bones, side, digit):  # pragma: no cover
    """Raw `(x_from_tip_mm, radius_mm)` for a digit's own skin.

    Raw, NOT binned: `fit_taper_exponent` says in its own docstring that
    binning by a quantile takes the fattest vertex in each bin and
    biases a taper flat.
    """
    d = tp.digit_rest(bones, side, digit)
    root, tip = d.bones[0].head, d.bones[-1].tail
    span = da.length(da.sub(tip, root))
    u = da.unit(da.sub(tip, root))
    names = {b.name for b in d.bones}
    out = []
    for i, v in enumerate(mesh.data.vertices):
        if sum(w for k, w in weights[i].items() if k in names) < 0.05:
            continue
        p = tuple(v.co)
        dd = da.sub(p, root)
        t = da.dot(dd, u)
        if not (0.0 <= t <= span):
            continue
        r = da.length(da.sub(dd, da.scale(u, t))) * 1e3
        out.append(((span - t) * 1e3, r))
    return out


def apply_side(bm, plan, exponent, uv_layer, deform_layer,
               group_names, tip_station=1.0, shared_x_mm=None,
               shared_r_mm=None):                  # pragma: no cover
    """Author the thumb the plan describes. Returns what it did.

    `shared_x_mm` / `shared_r_mm` override the side's OWN rim mean.
    The rim is inherited from a mesh with 0 bit-exact mirror partners
    out of 263 in the hand, so left and right rims differ -- 66.024 /
    12.744 against 65.803 / 13.135. Driving each side's schedule from
    its own rim makes the two thumbs different SHAPES, which is this
    lane reproducing somebody else's asymmetry rather than inheriting
    it. The attachment stays asymmetric because the palm is; the
    DIGIT does not.
    """
    cycle, region, doomed = plan["cycle"], plan["region"], plan["doomed"]
    B = plan["B"]
    root, u = plan["root"], plan["u"]
    e1, e2, sign = plan["e1"], plan["e2"], plan["sign"]
    chain_len = plan["chain_len_mm"]
    own_x, own_r = plan["rim_mean_x_mm"], plan["rim_mean_r_mm"]
    x_b = own_x if shared_x_mm is None else shared_x_mm
    r_b = own_r if shared_r_mm is None else shared_r_mm

    #: The vertex groups are SIDE-PREFIXED. `fleshgeom.THUMB_JOINTS`
    #: is unqualified, and the first run of this script passed it
    #: straight through: every thumb weight was written to a group
    #: named `ThumbDistal`, which does not exist, so the writer
    #: dropped it in silence -- and the report still said `pad 102`,
    #: because that count came from the PLAN. Refuse on the names,
    #: and count the pad off the deform layer instead.
    jnames = tuple("%s%s" % (plan["side"], j) for j in fg.THUMB_JOINTS)
    for jn in jnames:
        if group_names.inverse.get(jn) is None:
            raise ThumbShellError(
                "no vertex group named %r; the thumb cannot be "
                "weighted" % jn)
    region_indices = sorted(v.index for v in region)
    region_before = {v.index: tuple(v.co) for v in region}
    mat_nr = doomed[0].material_index
    smooth = doomed[0].smooth

    uv_samples = []
    if uv_layer is not None:
        for f in doomed:
            for lp in f.loops:
                uv_samples.append((tuple(lp.vert.co), tuple(lp[uv_layer].uv)))
    uv_fn = hs.affine_uv_fit(uv_samples) if uv_samples else None

    rim_weights = []
    if deform_layer is not None:
        for v in cycle:
            rim_weights.append(
                (tuple(v.co), {group_names[k]: w
                               for k, w in v[deform_layer].items()
                               if k in group_names}))

    #: The schedule is cut off at `tip_station` so the same code can
    #: draw the SHORT-thumb silhouette Gary is owed a picture of. The
    #: candidate always runs to 1.0; anything else is an exhibit.
    schedule = fg.thumb_schedule(x_b, r_b, exponent)
    x_stop = chain_len * (1.0 - tip_station)
    schedule = [(x, r) for x, r in schedule if x >= x_stop - 1e-9]
    if not schedule:
        raise ThumbShellError("tip_station %.3f leaves no rings" % tip_station)

    #: The handover finishes at the metacarpal head, not at some
    #: fraction of the rim distance. See `fleshgeom.seam_full_mm`.
    seam_full = fg.seam_full_mm(x_b, chain_len, plan["free_start_mm"])

    rim_pts = [tuple(v.co) for v in cycle]

    def ring_at(x_mm, r_mm, phase=0.0):
        c = fg.point_on_chain(plan["joints"], chain_len - x_mm,
                              plan["bounds_mm"])
        return fg.ring_points(c, e1, e2, r_mm, B, sign=sign, phase=phase)

    first = ring_at(*schedule[0])
    off, direction, rms = _loop_offset(rim_pts, first)
    #: The RAW rings, before the rim-matching permutation. The mirror
    #: check has to run on these: `off` and `direction` are chosen
    #: per side against an asymmetric rim (4/-1 left, 5/+1 right), so
    #: comparing `made[k][i]` across sides compares two different
    #: azimuths and reports a 25 mm residual on geometry that is in
    #: fact mirrored.
    raw_rings = [ring_at(x, r) for x, r in schedule]

    def ordered(ring):
        return [ring[(off + direction * i) % B] for i in range(B)]

    web = []
    for k in range(1, WEB_RINGS + 1):
        f = fg.smoothstep01(k / (WEB_RINGS + 1.0))
        target = ordered(first)
        web.append([da.add(rim_pts[i], da.scale(
            da.sub(target[i], rim_pts[i]), f)) for i in range(B)])

    wanted = list(web) + [ordered(r) for r in raw_rings]

    free = sorted(region, key=lambda v: v.index)
    needed = sum(len(r) for r in wanted)
    if needed < len(free):
        raise ThumbShellError(
            "the thumb wants %d vertices and the cut freed %d; the extra "
            "would be left loose" % (needed, len(free)))

    edges_of_doomed = {e for f in doomed for e in f.edges}
    bmesh.ops.delete(bm, geom=doomed, context="FACES_ONLY")
    wire = [e for e in edges_of_doomed if e.is_valid and not e.link_faces]
    for e in wire:
        bm.edges.remove(e)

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
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()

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

    # -- the cap, the same all-quad patch the fingers got -------------
    last = made[-1]
    dims = hg.even_grid_dims(B)
    cap_faces, cap_new_verts = [], []
    if dims is None:
        f = bm.faces.new(list(reversed(last)))
        f.material_index = mat_nr
        f.smooth = smooth
        cap_faces = [f]
        cap_kind = "ngon-%d" % B
    else:
        a, b = dims
        walk, n_interior, quads = hg.grid_cap_dims(a, b)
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
        cap_kind = "grid-%dx%d" % (a, b)

    # The Coons blend lays the cap flat; put it on the taper, moving
    # only the axial coordinate so the patch is not re-parameterised.
    x_last = schedule[-1][0]
    for v in cap_new_verts:
        p = tuple(v.co)
        d = da.sub(p, root)
        t = da.dot(d, u)
        q3 = da.sub(d, da.scale(u, t))
        rad = da.length(q3) * 1e3
        x = hg.power_axial_at(rad, x_b, r_b, exponent) if rad > 1e-9 else 0.0
        x = min(x, x_last)
        c = fg.point_on_chain(plan["joints"], chain_len - x, plan["bounds_mm"])
        v.co = Vector(da.add(c, q3)) if rad > 1e-9 else Vector(c)

    flipped = hs._agree_with(band_faces, cap_faces)
    new_faces += cap_faces

    authored = [v for row in made for v in row] + cap_new_verts

    if uv_layer is not None and uv_fn is not None:
        for f in new_faces:
            for lp in f.loops:
                lp[uv_layer].uv = uv_fn(tuple(lp.vert.co))

    # -- weights -------------------------------------------------------
    # Near the rim the authored surface inherits exactly what the palm
    # had; it crosses to pure thumb over `seam_blend`. Without that the
    # seam is a weight discontinuity and it tears on the first pose.
    pad_counts = {}
    if deform_layer is not None and rim_weights:
        for row_i, row in enumerate(made):
            if row_i < WEB_RINGS:
                x_row = x_b
            else:
                x_row = schedule[row_i - WEB_RINGS][0]
            s_row = chain_len - x_row
            thumb_w = fg.segment_weights(s_row, plan["bounds_mm"],
                                         names=jnames)
            frac = fg.seam_blend(x_row, x_b, seam_full)
            for v in row:
                inherited = hs.blend_weights(rim_weights, tuple(v.co))
                merged = {}
                for g, val in inherited.items():
                    merged[g] = merged.get(g, 0.0) + val * (1.0 - frac)
                for g, val in thumb_w.items():
                    merged[g] = merged.get(g, 0.0) + val * frac
                _write_weights(v, merged, deform_layer, group_names)
        for v in cap_new_verts:
            thumb_w = fg.segment_weights(chain_len, plan["bounds_mm"],
                                         names=jnames)
            _write_weights(v, thumb_w, deform_layer, group_names)

    # THE PAD, READ BACK OFF THE MESH. A weight written to a group
    # that does not exist is dropped in silence and the plan cannot
    # tell; this can.
    if deform_layer is not None:
        for jn in jnames:
            pad_counts[jn] = 0
        for v in authored:
            got = {group_names[k]: w for k, w in v[deform_layer].items()
                   if k in group_names}
            for jn in jnames:
                if got.get(jn, 0.0) >= fg.PAD_WEIGHT_FLOOR:
                    pad_counts[jn] += 1

    bm.verts.index_update()
    bm.faces.index_update()
    bm.edges.index_update()

    moved = []
    for v in region:
        before = region_before[v.index]
        moved.append((v.index, round(hg.dist(before, tuple(v.co)) * 1e3, 6)))
    moved.sort(key=lambda r: -r[1])

    return {
        "cut_mm": plan["cut_mm"],
        "cut_attempts": plan["attempts"],
        "rim_size": B,
        "rim_mean_from_tip_mm": round(x_b, 4),
        "rim_mean_radius_mm": round(r_b, 4),
        "own_rim_mean_from_tip_mm": round(own_x, 4),
        "own_rim_mean_radius_mm": round(own_r, 4),
        "schedule_driven_by": ("shared" if shared_x_mm is not None
                               else "own rim"),
        "free_start_mm": round(plan["free_start_mm"], 4),
        "free_length_mm": round(plan["free_length_mm"], 4),
        "chain_length_mm": round(chain_len, 4),
        "taper_exponent_used": round(exponent, 6),
        "loop_offset": off,
        "loop_direction": direction,
        "loop_match_rms_mm": round(rms, 4),
        "web_rings": WEB_RINGS,
        "seam_full_mm": round(seam_full, 4),
        "schedule": [(round(x, 4), round(r, 4)) for x, r in schedule],
        "rings_total": len(made),
        "vertices_reused": reused,
        "vertices_created": created + len(cap_new_verts),
        "faces_deleted": len(doomed),
        "faces_created": len(new_faces),
        "wire_edges_removed": len(wire),
        "cap": cap_kind,
        "cap_interior_vertices": len(cap_new_verts),
        "cap_faces_flipped_to_agree": flipped,
        "uv_fit": "affine" if uv_fn is not None else "NONE",
        "uv_samples": len(uv_samples),
        "pad_vertices_at_floor": pad_counts,
        "pad_ring_plan": fg.pad_ring_count(schedule, chain_len,
                                           plan["bounds_mm"],
                                           names=jnames),
        "tip_window": hg.schedule_window_count(schedule, B,
                                               len(cap_new_verts)),
        "authored_vertex_ids": sorted(v.index for v in authored),
        "rim_vertex_ids": sorted(v.index for v in cycle),
        # The attachment footprint: existing vertices this lane MOVED.
        # Named, with displacements, because "the palm is unmoved" is a
        # claim somebody has to be able to check.
        "attachment_footprint_vertex_ids": region_indices,
        "attachment_footprint_moves_mm": moved,
        "attachment_footprint_worst_mm": (round(moved[0][1], 6)
                                          if moved else 0.0),
        "ring_points_for_mirror_check": [
            [tuple(round(c, 12) for c in q) for q in ring]
            for ring in raw_rings],
        "web_points_for_mirror_check": [
            [tuple(round(c, 12) for c in q) for q in ring]
            for ring in web],
    }


def _write_weights(v, merged, deform_layer, group_names):  # pragma: no cover
    """Write `merged`, normalised over what is WRITABLE.

    Normalising over the whole of `merged` and then dropping the
    groups that do not exist leaves a vertex whose weights sum to
    less than one -- it collapses toward the armature origin instead
    of failing loudly. So the unwritable part is removed FIRST, and
    the caller is expected to have refused on the names already.
    """
    writable = {g: val for g, val in merged.items()
                if val > 1e-6 and group_names.inverse.get(g) is not None}
    total = sum(writable.values())
    v[deform_layer].clear()
    if total <= 0.0:
        return
    for g, val in writable.items():
        v[deform_layer][group_names.inverse[g]] = val / total


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--min-rim", type=int, default=MIN_RIM,
                    help="smallest acceptable rim; the cut search "
                         "takes the narrowest radius that clears it")
    ap.add_argument("--cut", type=float, default=None,
                    help="force one cut radius in mm instead of "
                         "searching; refuses if it does not work")
    ap.add_argument("--tip-station", type=float, default=1.0,
                    help="stop the flesh at this fraction of the chain. "
                         "1.0 is the candidate; anything else is a "
                         "silhouette exhibit and must not be promoted.")
    ap.add_argument("--dry-run", action="store_true")
    rest = argv
    if rest is None:
        rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(rest)

    _stage("open %s" % args.blend)
    bpy.ops.wm.open_mainfile(filepath=args.blend)
    ob = tp.resolve("MESH")
    arm = tp.resolve("ARMATURE")
    me = ob.data
    bones = arm.data.bones

    n_base = len(me.vertices)
    base_co = [tuple(v.co) for v in me.vertices]
    keys = me.shape_keys
    block_names = list(keys.key_blocks.keys()) if keys else []
    block_data = {n: [tuple(d.co) for d in keys.key_blocks[n].data]
                  for n in block_names}
    bone_before = {b.name: (tuple(b.head_local), tuple(b.tail_local),
                            round(b.matrix_local.to_quaternion().w, 12))
                   for b in bones}
    _stage("opened %d verts, %d key blocks, %d bones"
           % (n_base, len(block_names), len(bones)))

    weights = tp.vertex_weights(ob)

    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    uv_layer = bm.loops.layers.uv.active
    deform_layer = bm.verts.layers.deform.active
    group_names = hs._Names({g.index: g.name for g in ob.vertex_groups})

    report = {"schema": "af-thumb-flesh-shell/1",
              "subject": args.blend,
              "base_vertices": n_base,
              "shape_key_blocks": len(block_names),
              "tip_station": args.tip_station,
              "is_candidate": args.tip_station >= 1.0,
              "min_rim": args.min_rim,
              "forced_cut_mm": args.cut,
              "sides": {}}

    # ONE taper for both thumbs, fitted over the POOLED scatter of
    # both adjacent digits. Fitting per side gave 0.6432 left and
    # 0.4731 right off the same nominal digit -- inherited asymmetry
    # in a mesh with 0 bit-exact mirror partners out of 263 -- and
    # feeding that into the schedule made the two authored thumbs
    # different SHAPES, a 25.16 mm mirror residual on geometry this
    # lane generates itself. The mesh's asymmetry is not this lane's
    # to reproduce.
    pooled = []
    per_side_fit = {}
    for side in SIDES:
        sc = digit_scatter(ob, weights, bones, side, "Little")
        per_side_fit[side] = hg.fit_taper_exponent(sc)
        pooled += sc
    fitted = hg.fit_taper_exponent(pooled)
    exponent = (hg.CLAW_EXPONENT_MIN if fitted is None
                else max(hg.CLAW_EXPONENT_MIN,
                         min(hg.CLAW_EXPONENT_MAX, fitted)))
    report["taper"] = {
        "reference_digit": "Little",
        "pooled_samples": len(pooled),
        "pooled_fit": round(fitted, 6) if fitted is not None else None,
        "per_side_fit": {k: (round(v, 6) if v is not None else None)
                         for k, v in per_side_fit.items()},
        "used": round(exponent, 6),
        "clamped": (fitted is None or abs(exponent - fitted) > 1e-9),
        "clamp_range": [hg.CLAW_EXPONENT_MIN, hg.CLAW_EXPONENT_MAX]}
    _stage("taper pooled fit %s -> used %.4f over %d samples"
           % ("None" if fitted is None else "%.4f" % fitted,
              exponent, len(pooled)))

    # BOTH sides are planned before EITHER is applied, so the shared
    # rim mean exists before the first cut is made. `plan_side` is
    # read-only by construction, which is what makes this legal.
    plans = {}
    for side in SIDES:
        hb = bones["%sHand" % side]
        hand_vec = da.sub(tuple(hb.tail_local), tuple(hb.head_local))
        plans[side] = plan_side(bm, bones, side, hand_vec,
                                min_rim=args.min_rim, force_cut=args.cut)
        _stage("%s cut %.1f mm rim=%d x_b=%.3f r_b=%.3f"
               % (side, plans[side]["cut_mm"], plans[side]["B"],
                  plans[side]["rim_mean_x_mm"],
                  plans[side]["rim_mean_r_mm"]))
    if len({plans[s]["B"] for s in SIDES}) != 1:
        raise ThumbShellError(
            "the two rims are different sizes (%s); the thumbs cannot "
            "be built as mirrors" % {s: plans[s]["B"] for s in SIDES})
    shared_x = sum(plans[s]["rim_mean_x_mm"] for s in SIDES) / len(SIDES)
    shared_r = sum(plans[s]["rim_mean_r_mm"] for s in SIDES) / len(SIDES)
    report["shared_rim"] = {"from_tip_mm": round(shared_x, 6),
                            "radius_mm": round(shared_r, 6),
                            "per_side": {
                                s: [round(plans[s]["rim_mean_x_mm"], 4),
                                    round(plans[s]["rim_mean_r_mm"], 4)]
                                for s in SIDES}}
    _stage("shared rim x=%.4f r=%.4f" % (shared_x, shared_r))

    for side in SIDES:
        plan = plans[side]
        rec = apply_side(bm, plan, exponent, uv_layer, deform_layer,
                         group_names, tip_station=args.tip_station,
                         shared_x_mm=shared_x, shared_r_mm=shared_r)
        rec["viable_cuts"] = plan["viable_cuts"]
        _stage("%s authored +%d v, %d faces, pad %s"
               % (side, rec["vertices_created"], rec["faces_created"],
                  rec["pad_vertices_at_floor"]))
        report["sides"][side] = rec

    _stage("to_mesh")
    bm.to_mesh(me)
    bm.free()
    me.update()

    n_new = len(me.vertices)
    report["candidate_vertices"] = n_new
    report["vertices_added"] = n_new - n_base

    authored = set()
    for rec in report["sides"].values():
        authored.update(rec["authored_vertex_ids"])
        authored.update(rec["attachment_footprint_vertex_ids"])
    report["authored_vertex_count"] = len(authored)

    # -- the mirror, measured on what was GENERATED -------------------
    def _mirror(key):
        lrows = report["sides"]["Left"][key]
        rrows = report["sides"]["Right"][key]
        if len(lrows) != len(rrows):
            return float("inf")
        w = 0.0
        for a, b in zip(lrows, rrows):
            if len(a) != len(b):
                return float("inf")
            w = max(w, fg.mirror_residual_mm(a, b))
        return w

    ring_worst = _mirror("ring_points_for_mirror_check")
    report["mirror_worst_residual_mm"] = round(ring_worst, 9)
    #: The web is anchored to the INHERITED rim, whose traversal
    #: starts wherever the boundary walk started, so it is compared
    #: over the best cyclic alignment and never index for index.
    lweb = report["sides"]["Left"]["web_points_for_mirror_check"]
    rweb = report["sides"]["Right"]["web_points_for_mirror_check"]
    web_rows = []
    for a, b in zip(lweb, rweb):
        web_rows.append(fg.best_aligned_mirror_mm(a, b))
    report["mirror_web_aligned"] = [
        {"worst_mm": round(w["worst_mm"], 6), "offset": w["offset"],
         "direction": w["direction"]} for w in web_rows]
    report["mirror_worst_web_residual_mm"] = round(
        max((w["worst_mm"] for w in web_rows), default=0.0), 6)
    report["mirror_note"] = (
        "rings are GENERATED from each side's own bones and are "
        "mirror-exact by construction; the web interpolates to the "
        "INHERITED rim, whose asymmetry belongs to the mesh -- 0 "
        "bit-exact mirror partners out of 263 in this hand.")
    for rec in report["sides"].values():
        rec.pop("ring_points_for_mirror_check", None)
        rec.pop("web_points_for_mirror_check", None)

    # -- shape keys, rewritten explicitly -----------------------------
    key_report = {}
    if keys:
        _stage("shape keys")
        new_co = [tuple(v.co) for v in me.vertices]
        for name in block_names:
            kb = keys.key_blocks[name]
            if len(kb.data) != n_new:
                raise ThumbShellError(
                    "key block %r is %d long, mesh is %d"
                    % (name, len(kb.data), n_new))
            old = block_data[name]
            restored = 0
            for i in range(n_new):
                if i < n_base and i not in authored:
                    if tuple(kb.data[i].co) != old[i]:
                        kb.data[i].co = Vector(old[i])
                        restored += 1
                else:
                    kb.data[i].co = Vector(new_co[i])
            key_report[name] = restored
    report["shape_key_blocks_after"] = (
        len(keys.key_blocks) if keys else 0)
    report["shape_key_block_names_unchanged"] = (
        list(keys.key_blocks.keys()) == block_names if keys else True)
    report["shape_key_values_restored"] = sum(key_report.values())

    # -- the promises --------------------------------------------------
    unmoved_that_moved = 0
    worst_untouched = 0.0
    for i in range(n_base):
        if i in authored:
            continue
        d = hg.dist(base_co[i], tuple(me.vertices[i].co)) * 1e3
        if d > 1e-6:
            unmoved_that_moved += 1
            worst_untouched = max(worst_untouched, d)
    report["untouched_vertices_that_moved"] = unmoved_that_moved
    report["worst_untouched_move_mm"] = round(worst_untouched, 9)

    basis_worst = 0.0
    if keys:
        basis = keys.key_blocks[block_names[0]]
        for i in range(n_new):
            basis_worst = max(basis_worst, hg.dist(
                tuple(basis.data[i].co), tuple(me.vertices[i].co)) * 1e3)
    report["base_mesh_vs_basis_worst_mm"] = round(basis_worst, 9)

    bone_after = {b.name: (tuple(b.head_local), tuple(b.tail_local),
                           round(b.matrix_local.to_quaternion().w, 12))
                  for b in arm.data.bones}
    bone_moved = [n for n in bone_before
                  if bone_before[n] != bone_after.get(n)]
    report["bones_changed"] = bone_moved
    report["bone_count"] = len(bone_after)

    _stage("verified: %d untouched moved, basis %.9f, bones changed %d"
           % (unmoved_that_moved, basis_worst, len(bone_moved)))

    if not args.dry_run:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(out), copy=True,
                                    compress=False)
        report["out"] = str(out)
        # HASH WHAT WAS JUST WRITTEN, BESIDE WHAT WAS JUST WRITTEN.
        # This block used to record the path and stop. So
        # `f2-tight.blend` -- the current R14 candidate, written by this
        # module -- shipped with no digest from its own producer, and
        # `lb_unity.common.candidate_master` correctly refused to build
        # a Unity FBX from it. Nobody downstream can supply this
        # honestly: a report written by a later session is that session
        # vouching for a candidate it did not produce.
        report["output"] = stage_report.output_record(out)
        report["stage_report"] = str(stage_report.write_stage_report(
            out, stage="thumbflesh/thumbshell",
            extra={"schema": report["schema"],
                   "subject": report["subject"],
                   "is_candidate": report["is_candidate"],
                   "tip_station": report["tip_station"]}))

    rp = Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    with open(rp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print("THUMB_SHELL_OK", n_base, "->", n_new, flush=True)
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
