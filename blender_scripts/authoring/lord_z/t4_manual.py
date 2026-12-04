# -*- coding: utf-8 -*-
"""Direct, side-specific retopology of the Lord Z ear. Stage 1.

NOT ANOTHER LOFT. Procedural lofting is REJECTED_METHOD: five attempts
ended in terracing, then shards from a hopping u=0, then -- with a guide
the overlay proves correct -- shards at the tip, a gap beside the rim
and a sawtooth attachment. What carries forward from all of that is the
MEASUREMENT, never the mesh.

WHAT IS DIFFERENT HERE. The connectivity is authored, not derived. A
retopologist laying this ear out by hand would run a border loop along
the rim, a second along the leading edge, a handful of spans between
them, rows placed where the FORM changes rather than every 3 mm, and a
pole at the tip that steps down rather than fanning. That is what this
builds: a deliberate coarse cage of named loops, projected onto the
approved surface. It is roughly 200 triangles an ear, against the
22,760 the loft spent, because a cage is meant to be coarse and correct
before it is dense.

STAGE 1 IS THE BLADE AND THE TIP ONLY. The rim tube, the bead chain,
the concha and the attachment are later stages and are not started
here. The blade is built as its own object so it can be looked at
before anything is cut from the head.

WHAT IT USES, all of it already measured and validated:
  * the rim guide curve, drawn over the target and checked by eye
  * the target's own cross-sections
  * the measured tip position
  * per-side axes and attachment fractions -- Left and Right are
    authored independently and nothing is mirrored
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import retopo_head
from blender_scripts.authoring.lord_z import t4_export
from blender_scripts.authoring.lord_z import t4_ears
from blender_scripts.authoring.lord_z import t4_refit

RECEIPT_SCHEMA = "af-lord-z-t4-manual/1"
INSTRUMENT = "t4_manual"
INSTRUMENT_VERSION = "1"

#: THE CAGE'S ROWS, at fractions of the free ear chosen for what the
#: form does there rather than by even spacing: the attachment, the top
#: of the concha, mid-blade, the point where the taper tightens, the
#: shoulder below the tip, and the tip ring itself.
BLADE_ROWS = (0.00, 0.14, 0.30, 0.48, 0.66, 0.82, 0.92)

#: COLUMNS AROUND THE SECTION. Twelve, with column 0 pinned to the rim
#: guide so the rim gets a border loop of its own to build the rolled
#: tube on later. Stepping down to six near the tip gives a pole
#: instead of a twelve-way fan.
BLADE_COLUMNS = 12
TIP_COLUMNS = 6

#: COLUMNS PACKED AGAINST THE RIM. Twelve columns around a 400 mm
#: section are 33 mm apart, so the cage cannot express a 5 mm roll at
#: all -- which is why the first stage-2 attempt built the rim as a
#: separate tube, and why that tube read as a worm stuck on the blade.
#: A rolled rim is the blade's OWN edge rolled over. These extra
#: columns sit at fixed fractions of each section's arc length either
#: side of column 0, so they never collide with a uniform column and
#: they scale down with the section toward the tip.
DENSE_RING = 360
RIM_COLUMN_OFFSETS = (3, 8, 15)

#: WHERE THE RIM COLUMNS GO, corrected. Fixed arc-length offsets from
#: the guide's closest approach assume the roll sits exactly where the
#: guide says and is the same width at every height. It is not: on the
#: LEFT ear rows 0, 2 and 6 came out turning 13, 7 and 2 degrees --
#: radii of 14.69, 20.30 and 16.54 mm against a target roll of 3.6-8.2
#: mm -- because the columns straddled the roll instead of landing on
#: it. These are fractions of each row's OWN measured high-curvature
#: run, either side of its crest: the crest itself, two pairs inside
#: the roll, and the pair at the saddles where it meets the flanks.
RIM_PROFILE_SHARES = (0.30, 0.65, 1.00)
RIM_ROW_COLUMNS = 1 + 2 * len(RIM_PROFILE_SHARES)
BLADE_RING_COLUMNS = 18
RIM_MIN_HALF_RUN = 3

#: STAGE 2b -- THE BEAD CHAIN, as FUSED RELIEF.
#:
#: Gary: the approved beads are fused relief, so stop looking for
#: detached components or separate closed slice curves. They are found
#: the way they actually exist -- as bulges in the rolled rim. The rim
#: is walked in fine stations along the ear's own axis, its roll
#: measured at each, and a bead is a run where that roll swells above
#: the rim's own smoothed trend, bounded by the saddles either side.
BEAD_STATIONS = 300
BEAD_BASELINE_WINDOW = 31
BEAD_BASELINE_DEGREE = 5
BEAD_MIN_SWELL = 1.30
BEAD_MIN_PROJECTION_MM = 1.2
BEAD_MIN_STATIONS = 3
BEAD_DETECT_MEDIAN = 3
BEAD_SADDLE_WALK = 8

#: THE LOWER EAR IS WHERE THE CHAIN IS, and none of it measured: the
#: ear region is an open patch, so sections through it below fraction
#: 0.42 do not CLOSE, and `contour_at` only returns closed curves. A
#: roll needs the local arc around its crest, not a closed loop, so the
#: profile reads open sections as well.
BEAD_SAMPLES = 480

#: THE CREST ZIGZAGS, SO IT IS NOT THE LANDMARK. Drawn on the target
#: the crest polyline wobbles several millimetres station to station:
#: on a bead the sharpest turn flips between the bead's own edge and
#: the rim's roll. Detection on that noise found one lobe spanning 123
#: stations. REACH -- how far the surface stands out along the rim's
#: outward direction -- is smooth where the crest is not, and it is
#: the highest-projection landmark named in the ruling.
BEAD_REACH_WINDOW_M = 0.040

#: A CHAIN IS A RUN OF PEAKS, NOT ONE REGION ABOVE A BASELINE. Runs
#: above a fitted baseline merged neighbouring beads -- one came out 48
#: mm long over 12 stations -- and missed the shallower ones, because a
#: degree-5 fit through a chain averages through its bumps. PROMINENCE
#: separates them: how far a peak stands above the higher of the two
#: valleys beside it. It is the instrument this repo already used to
#: keep real finger creases and drop single-sample spikes.
BEAD_MIN_PROMINENCE_MM = 0.8
BEAD_MIN_SEPARATION = 6

#: The tip ring's radius as a share of the last full row's, and how far
#: up toward the measured tip the pole sits.
TIP_RING_SHARE = 0.45
TIP_POLE_SHARE = 0.86


#: STAGE 2 -- THE ROLLED RIM AND THE BEAD CHAIN.
#:
#: A ROLLED EDGE IS WHERE THE SECTION TURNS SHARPLY. The first attempt
#: fitted a circle to every contour point within 20 mm of the guide; at
#: the tip that was 153 points spanning 347 degrees -- the whole
#: cross-section -- and it reported that as an 11 mm "rim". Selecting
#: the roll by CURVATURE needs no window, and 1 / curvature is a second
#: estimate of the radius that the circle fit must agree with.
ROLL_SAMPLES = 720
ROLL_MAX_SHARE = 0.35
#: THE ARC MINIMUM IS REPORTED, NOT ENFORCED. It was calibrated on a
#: synthetic 180-degree cap. The overlay shows Lord Z's rim is a narrow
#: rolled LIP that turns through roughly 50-75 degrees, and it shows the
#: refused arcs sitting correctly ON that rim -- so an 80-degree floor
#: described a shape this ear does not have. What still gates is the
#: radius range, the share of the section, and the agreement between
#: the circle fit and the run's own curvature, which is two independent
#: estimates of one number rather than a threshold I chose.
ROLL_MIN_ARC_DEG, ROLL_MAX_ARC_DEG = 80.0, 300.0
ROLL_ARC_MINIMUM_IS_ENFORCED = False
ROLL_AGREEMENT = 0.45

RIM_STATIONS = 17
RIM_SIDES = 8
RIM_MIN_M, RIM_MAX_M = 0.0010, 0.0130
#: THE RIM SPANS WHAT MEASURES. Requiring 10 of 17 stations described a
#: tube this ear does not have: the rim is a 4-6 mm rolled lip over the
#: lower and middle rim that tapers to a sub-2 mm edge near the tip, so
#: the upper stations SHOULD refuse. What is required instead is
#: structural -- a contiguous run of measured stations, with no gap
#: wider than one -- and the tube is built through those stations
#: themselves. Nothing is interpolated across a refusal.
RIM_MIN_SPAN = 4
RIM_MAX_GAP = 2

#: The bead chain hangs to about z 1.63, which is EAR_FLOOR_Z, so the
#: standard ear region cuts it off. Sections for the downward track are
#: taken from a region with a lower floor. Used for MEASUREMENT only.
TRACK_FLOOR_Z = 1.555
TRACK_MISSES = 3

#: TRACKING THE RIM PAST THE ATTACHMENT. The bead chain hangs BELOW the
#: guide's lowest anchor, so it is not in u = 0..1 at all. Rather than
#: invent a second mechanism for beads, the same roll measurement is
#: walked down the rim step by step: a bead is simply where the tracked
#: radius bulges. The walk stops the moment it wanders or the radius
#: jumps, and reports where it stopped.
TRACK_STEP_M = 0.0035
TRACK_STEPS = 26
TRACK_MAX_WANDER_M = 0.0040
TRACK_MAX_GROWTH = 0.60
BEAD_MIN_BULGE = 1.25

#: On the 1,959,522-triangle target the per-point curvature fluctuates,
#: so one sample dipping below the floor truncated runs that were really
#: 12 points long -- 12 of 17 stations refused as "too short". A running
#: median is the instrument that already separated real finger creases
#: from single-sample spikes in this repo; a short dip is bridged rather
#: than treated as the end of the roll.
CURVATURE_MEDIAN = 5
CURVATURE_BRIDGE = 2


def rim_graded_columns():
    """Column positions on a DENSE_RING: uniform, packed near the rim."""
    step = DENSE_RING // BLADE_COLUMNS
    index = {k * step for k in range(BLADE_COLUMNS)}
    for offset in RIM_COLUMN_OFFSETS:
        if not 0 < offset < step:
            raise common.JobError(
                f"a rim column at {offset} would collide with the uniform "
                f"columns, which are {step} apart")
        index.add(offset)
        index.add(DENSE_RING - offset)
    return sorted(index)


def rim_row_columns(curvature, count, spacing_m=None, guide_index=0):
    """Dense-ring indices for one row: the roll, then the rest.

    Column 0 is the crest of THIS row's roll. Three pairs follow it
    into the roll and out to its saddles, so the built profile is held
    by the same points the measurement found. The remaining columns are
    spread over what is left of the section.
    """
    floor = 1.0 / RIM_MAX_M
    reach = max(3, count // 24)
    window = [(guide_index + off) % count
              for off in range(-reach, reach + 1)]
    seed = window[int(np.argmax(curvature[window]))]
    if float(curvature[seed]) < floor:
        return None, {"measured": False,
                      "why": (f"no roll within {reach} samples of the "
                              f"guide: the sharpest turn is "
                              f"{curvature[seed]:.0f}/m, a radius of "
                              f"{1000.0 / max(curvature[seed], 1e-9):.0f}"
                              f" mm")}

    low, high = rolled_run(curvature, seed, floor,
                           int(ROLL_MAX_SHARE * count))
    # RE-CENTRE ON THE CREST. The seed is wherever the search first
    # found a sharp enough turn, which can be the run's edge -- rows
    # 0.80 and 0.95 reported "0 samples one way and 27 the other" and
    # refused a roll that was plainly there. The crest is the peak
    # INSIDE the run.
    span = [i % count for i in range(low, high + 1)]
    seed = span[int(np.argmax(curvature[span]))]
    if seed < low:
        seed += count
    back, forward = seed - low, high - seed

    # CAP THE HALF-RUN TO WHAT A ROLL OF THIS RADIUS SUBTENDS. Rows
    # whose run ran 21 and 50 samples put the shoulder columns far off
    # the roll and the circle fit through them read 13.03 and 11.77 mm
    # with residuals of 0.75 and 1.36. A half-round of radius r spans
    # about pi*r/2 either side of its crest, and nothing beyond that is
    # still the roll.
    radius = 1.0 / max(float(np.median(curvature[span])), 1e-9)
    if spacing_m:
        cap = max(RIM_MIN_HALF_RUN,
                  int(round((np.pi * radius / 2.0) / spacing_m)))
        back, forward = min(back, cap), min(forward, cap)
    # A ONE-SIDED FILLET IS STILL A ROLL. Four rows refused with 13 to
    # 27 samples on one flank and 0 to 2 on the other: the roll is
    # there, its crest just sits where it meets a flat. Padding the
    # short side to the minimum still places every column on the
    # approved section -- nothing is invented, the points are simply
    # taken closer in.
    padded = None
    if min(back, forward) < RIM_MIN_HALF_RUN:
        if max(back, forward) < RIM_MIN_HALF_RUN:
            return None, {"measured": False,
                          "why": (f"the roll reaches {back} samples one "
                                  f"way and {forward} the other; there "
                                  f"is no roll here at all")}
        padded = "back" if back < forward else "forward"
        back = max(back, RIM_MIN_HALF_RUN)
        forward = max(forward, RIM_MIN_HALF_RUN)

    picks = {seed % count}
    for share in RIM_PROFILE_SHARES:
        picks.add((seed - int(round(back * share))) % count)
        picks.add((seed + int(round(forward * share))) % count)
    if len(picks) != RIM_ROW_COLUMNS:
        return None, {"measured": False,
                      "why": (f"the roll gave {len(picks)} distinct "
                              f"columns, not {RIM_ROW_COLUMNS}")}

    # THE SPARE COLUMNS MUST NOT COLLIDE WITH THE RIM ONES. Adding them
    # to a set and checking the total afterwards threw away 44% of the
    # stations, which broke real beads into one-station lobes. Each is
    # nudged along the gap until it lands somewhere unused.
    spare = BLADE_RING_COLUMNS - RIM_ROW_COLUMNS
    gap_start = (high + 1) % count
    gap = count - (high - low + 1)
    if gap < spare:
        return None, {"measured": False,
                      "why": (f"the roll leaves only {gap} samples of "
                              f"section for {spare} columns")}
    lane = [(gap_start + t) % count for t in range(gap)]
    for k in range(spare):
        at = int(round((k + 0.5) * gap / float(spare))) % gap
        while lane[at % gap] in picks:
            at += 1
        picks.add(lane[at % gap])
    if len(picks) != BLADE_RING_COLUMNS:
        return None, {"measured": False,
                      "why": (f"the row produced {len(picks)} columns, "
                              f"not {BLADE_RING_COLUMNS}")}

    ordered = [i % count for i in range(low, low + count)
               if i % count in picks]
    turn = ordered.index(seed % count)
    ordered = ordered[turn:] + ordered[:turn]
    return ordered, {
        "measured": True,
        "roll_samples": int(high - low + 1),
        "roll_radius_mm": round(radius * 1000.0, 2),
        "half_run_used": [int(back), int(forward)],
        "short_side_padded": padded,
        "crest_index": int(seed % count),
    }


def named_rows(bound, guide_at, curve):
    """The cage's rows, each resampled from u=0 on the rim guide."""
    fallback = rim_graded_columns()
    rows = []
    for share in BLADE_ROWS:
        frac = bound["attach"] + (0.995 - bound["attach"]) * share
        origin = bound["centre"] + bound["axis"] * (
            bound["low"] + (bound["high"] - bound["low"]) * frac)
        found = t4_ears.contour_at(bound["triangles"], origin,
                                   bound["axis"], bound["width"],
                                   bound["thick"])
        if found is None:
            raise common.JobError(
                f"the cage row at {frac:.3f} has no closed section")
        dense, phase = t4_ears.ring_from_guide(
            found["points"], origin, bound["axis"], bound["width"],
            bound["thick"], curve, DENSE_RING)
        dense = np.asarray(dense, dtype=np.float64)
        curvature = running_median(contour_curvature(dense),
                                   CURVATURE_MEDIAN)
        closed = np.vstack([dense, dense[:1]])
        spacing = float(np.linalg.norm(np.diff(closed, axis=0),
                                       axis=1).sum()) / DENSE_RING
        columns, roll = rim_row_columns(curvature, DENSE_RING, spacing)
        if roll is not None:
            roll["section_perimeter_mm"] = round(spacing * DENSE_RING
                                                 * 1000.0, 1)
            roll["used_fallback_columns"] = columns is None
        if columns is None:
            columns = fallback
        ring = dense[columns]
        rows.append({"fraction": round(frac, 4), "ring": ring,
                     "roll_on_the_target": roll,
                     "u_zero_m": phase["u_zero_m"],
                     "distance_to_the_guide_mm":
                         phase["distance_to_the_guide_mm"],
                     "origin": origin})
    return rows


def tip_pole(rows, apex):
    """A stepped pole: twelve columns to six, then the measured tip.

    Not a fan. A twelve-way fan over a rounded tip is what put shards on
    the last three builds; stepping the column count down once and
    closing six quads onto the apex keeps the faces square-ish and the
    silhouette round.
    """
    last = np.asarray(rows[-1]["ring"], dtype=np.float64)
    centre = last.mean(axis=0)
    group = max(1, len(last) // TIP_COLUMNS)
    ring = []
    for k in range(TIP_COLUMNS):
        chunk = last[[(k * group + j) % len(last) for j in range(group)]]
        middle = chunk.mean(axis=0)
        ring.append(centre + (middle - centre) * TIP_RING_SHARE
                    + (apex - centre) * TIP_POLE_SHARE)
    return np.array(ring)


def build_cage(name, rows, tip, apex):
    """The authored cage. Explicit quads, one pole, no sampled rings."""
    import bmesh
    import bpy

    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()

    grid = []
    for row in rows:
        grid.append([bm.verts.new(tuple(p)) for p in row["ring"]])
    tip_ring = [bm.verts.new(tuple(p)) for p in tip]
    pole = bm.verts.new(tuple(apex))
    bm.verts.ensure_lookup_table()

    quads = 0
    for r in range(len(grid) - 1):
        lower, upper = grid[r], grid[r + 1]
        for c in range(len(lower)):
            d = (c + 1) % len(lower)
            try:
                bm.faces.new((lower[c], lower[d], upper[d], upper[c]))
                quads += 1
            except ValueError:
                pass

    # the single column step, twelve to six
    top = grid[-1]
    group = max(1, len(top) // TIP_COLUMNS)
    steps = 0
    for k in range(TIP_COLUMNS):
        here = tip_ring[k]
        nxt = tip_ring[(k + 1) % TIP_COLUMNS]
        start = k * group
        for j in range(group - 1):
            corners = (top[(start + j) % len(top)],
                       top[(start + j + 1) % len(top)], here)
            try:
                bm.faces.new(corners)
                steps += 1
            except ValueError:
                pass
        corners = (top[(start + group - 1) % len(top)],
                   top[(start + group) % len(top)], nxt, here)
        try:
            bm.faces.new(corners)
            steps += 1
        except ValueError:
            pass

    cap = 0
    for k in range(TIP_COLUMNS):
        try:
            bm.faces.new((tip_ring[k], tip_ring[(k + 1) % TIP_COLUMNS],
                          pole))
            cap += 1
        except ValueError:
            pass

    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return obj, {"quads": quads, "step_faces": steps, "cap_faces": cap,
                 "rows": len(grid), "columns": len(grid[0]),
                 "uniform_columns": BLADE_COLUMNS,
                 "packed_against_the_rim": 2 * len(RIM_COLUMN_OFFSETS),
                 "tip_columns": TIP_COLUMNS}


def conform(obj, tree, reach=0.030):
    """Pull the cage onto the approved surface, checking the side.

    A refused vertex is NOT left where it was -- that is what spiked the
    first B projection. It keeps its cage position, which is already on
    the measured section, and is counted.
    """
    from mathutils import Vector

    rotation = obj.matrix_world.to_3x3()
    inverse = obj.matrix_world.inverted()
    moved, refused, travel = 0, 0, []
    for vertex in obj.data.vertices:
        here = obj.matrix_world @ vertex.co
        normal = rotation @ vertex.normal
        if normal.length == 0:
            refused += 1
            continue
        normal = normal.normalized()
        best, best_distance = None, None
        for direction in (normal, -normal):
            hit = tree.ray_cast(here, direction, reach)
            if hit[0] is None:
                continue
            if float(Vector(hit[1]) @ normal) <= 0.0:
                continue
            if best_distance is None or hit[3] < best_distance:
                best, best_distance = Vector(hit[0]), hit[3]
        if best is None:
            refused += 1
            continue
        travel.append(float((best - here).length) * 1000.0)
        vertex.co = inverse @ best
        moved += 1
    obj.data.update()
    arr = np.asarray(travel) if travel else np.zeros(0)
    return {"moved": moved, "kept_at_the_measured_section": refused,
            "travel_mm": ({"mean": round(float(arr.mean()), 3),
                           "max": round(float(arr.max()), 3)}
                          if len(arr) else {})}


def census(obj) -> dict:
    """What the cage is, counted."""
    import bmesh

    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    obj.data.calc_loop_triangles()
    row = {
        "vertices": len(mesh.verts), "faces": len(mesh.faces),
        "triangles": len(obj.data.loop_triangles),
        "boundary_edges": sum(1 for e in mesh.edges
                              if len(e.link_faces) == 1),
        "non_manifold_edges": sum(1 for e in mesh.edges
                                  if len(e.link_faces) > 2),
        "loose_vertices": sum(1 for v in mesh.verts if not v.link_faces),
        "quads": sum(1 for f in mesh.faces if len(f.verts) == 4),
        "triangle_faces": sum(1 for f in mesh.faces if len(f.verts) == 3),
    }
    mesh.free()
    return row


def run_blade(job: dict) -> dict:
    """`author-blade`: stage 1 -- the broad rolled-cone blade and tip."""
    import bpy
    from factory.qa import writerprovenance

    owner = common.transaction_owner("lord_z t4_manual blade")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "t4-blade"
    out_dir.mkdir(parents=True, exist_ok=True)

    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if "model.glb" in str(s.path)), None)
    glb_sha, glb_bytes = common.sha256_file(Path(glb.path))
    contract = retopo_head.load_contract(job["repo_root"])
    reconciled = contract["interfaces"]["neck"][
        "reconciled_into_candidate_frame"]
    offset = np.array(contract["interfaces"]["frame"][
        "candidate_to_master_offset_m"], dtype=np.float64)
    budget = int(contract["interfaces"]["triangle-targets"]["regions"][
        "head-face-ears"])

    head, candidate = t4_export.disposable_head(job)
    version, mask_path, mask, indices = t4_export.load_mask(job)
    removal_points = retopo_head.world_points(head)[
        sorted({int(k) for i in indices
                for k in head.data.polygons[int(i)].vertices})]
    t4_export.delete_faces(head, indices)
    glb_head, approved = t4_refit.approved_head(
        glb.path,
        np.array(reconciled["centroid_m"], dtype=np.float64) - offset,
        np.array(reconciled["normal"], dtype=np.float64), offset, head)
    tree = t4_refit.surface_tree(glb_head)

    render_common.configure_scene(
        treatment="clay", resolution=render_common.BOARD_RESOLUTION)

    sides, boards, blades = {}, {}, {}
    for side in ("left", "right"):
        bound = t4_ears.bind_regions(head, glb_head, side, removal_points)
        side_removal = np.array([
            p for p in removal_points
            if (p[0] if side == "left" else -p[0]) >= t4_ears.EAR_LATERAL])
        guide_at, guide_report = t4_ears.author_guide(
            bound["triangles"], bound["centre"], bound["axis"],
            bound["width"], bound["thick"], bound["low"], bound["high"],
            bound["attach"], side_removal, strict=False)
        curve = np.array([guide_at(k / 200.0) for k in range(201)])

        rows = named_rows(bound, guide_at, curve)
        apex = t4_ears.target_tip(bound["target"], bound["axis"],
                                  bound["centre"])
        tip = tip_pole(rows, apex)
        blade, layout = build_cage(f"af_blade_{side}", rows, tip, apex)
        pulled = conform(blade, tree)
        counted = census(blade)

        problems = []
        if counted["non_manifold_edges"]:
            problems.append(
                f"{side}: {counted['non_manifold_edges']} non-manifold edges")
        if counted["loose_vertices"]:
            problems.append(
                f"{side}: {counted['loose_vertices']} loose vertices")
        expected_open = BLADE_COLUMNS
        if counted["boundary_edges"] != expected_open:
            problems.append(
                f"{side}: {counted['boundary_edges']} open edges; the only "
                f"open edge should be the declared attachment interface, "
                f"which is {expected_open}")

        blades[side] = blade
        sides[side] = {
            "layout": layout, "census": counted, "conform": pulled,
            "rows_at": [r["fraction"] for r in rows],
            "u_zero_distance_to_the_guide_mm": [
                r["distance_to_the_guide_mm"] for r in rows],
            "tip_apex_m": apex.round(6).tolist(),
            "guide_anchors_off_the_rim": guide_report[
                "anchors_off_the_rim"],
            "authored_independently": True, "mirrored": False,
            "problems": problems,
        }
        bpy.data.objects.remove(bound["region"], do_unlink=True)

    total = sum(s["census"]["triangles"] for s in sides.values())
    for treatment in ("clay", "wireframe"):
        added = (render_common.wireframe_modifier()
                 if treatment == "wireframe" else [])
        for side, facing in t4_export.EAR_VIEWS:
            camera = t4_export.ear_camera(glb_head, side, facing)
            for subject, obj, tag in (("candidate", blades[side],
                                       "candidate"),
                                      ("meshy-target", glb_head, "target")):
                image = (out_dir / f"{tag}-{side}-{facing}-{treatment}-"
                         f"{operation}.png")
                if image.exists():
                    raise common.JobError(f"{image} already exists")
                boards[f"{tag}|{side}-{facing}|{treatment}"] = {
                    "path": str(image), "subject": subject,
                    "treatment": treatment,
                    "block": render_common.render_to(
                        image, camera, treatment="clay",
                        allow_list=[obj.name], subject=subject,
                        tile="ear", subject_of={obj.name: subject})}
        for obj, mod in added:
            obj.modifiers.remove(mod)

    problems = [p for s in sides.values() for p in s["problems"]]
    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "author-blade",
        "stage": "1 of 4 -- broad blade and rounded tip",
        "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"),
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": owner,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha,
                                 "gate": "GATE-LB-VR1-VISUAL"},
        "method": ("authored cage: named border loops, rows at feature "
                   "heights, a stepped pole at the tip. Not a loft of "
                   "sampled rings."),
        "sides": sides, "boards": boards,
        "blade_triangles_both_sides": total,
        "head_allocation": budget,
        "not_yet_attached": ("the blades are their own objects; the head "
                             "is untouched and nothing has been cut from "
                             "it. Attachment is stage 3."),
        "stages_remaining": ["rim and bead chain",
                             "concha and base relief, final attachment",
                             "complete head front and three-quarter"],
        "problems": problems,
        "verdict": "REFUSED" if problems else "BLADE_AUTHORED",
        "reserve_spent": False,
        "seconds": round(time.time() - started, 3),
        "wrote_blend": False, "mutated_sources": False,
        "approves": "NOTHING.",
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt

def circle_fit(points2):
    """Kasa algebraic circle fit: centre, radius, RMS residual."""
    p = np.asarray(points2, dtype=np.float64)
    a = np.column_stack([p[:, 0], p[:, 1], np.ones(len(p))])
    b = p[:, 0] ** 2 + p[:, 1] ** 2
    solution, *_ = np.linalg.lstsq(a, b, rcond=None)
    centre = np.array([solution[0] / 2.0, solution[1] / 2.0])
    radius = float(np.sqrt(max(
        0.0, solution[2] + float(centre @ centre))))
    spread = np.linalg.norm(p - centre, axis=1)
    return centre, radius, float(np.sqrt(((spread - radius) ** 2).mean()))


def arc_coverage_deg(points2, centre):
    """How much of a circle the fitted arc actually spans."""
    delta = np.asarray(points2, dtype=np.float64) - centre
    angles = np.sort(np.degrees(np.arctan2(delta[:, 1], delta[:, 0])))
    if len(angles) < 3:
        return 0.0
    gaps = np.diff(np.concatenate([angles, angles[:1] + 360.0]))
    return float(360.0 - gaps.max())


def section_at(triangles, origin, axis):
    """The closed section NEAREST this point, and its companions.

    `contour_at` takes the LARGEST closed curve, which is right for the
    blade. The roll is measured on a plane perpendicular to the rim's
    own direction, where the nearest curve is the one that matters.
    """
    from factory.qa import seamloop

    segments = seamloop.plane_segments(triangles, tuple(origin),
                                       tuple(axis))
    if not segments:
        return None, []
    closed = [np.array(c["points"]) for c in seamloop.stitch(segments)
              if c.get("closed")]
    if not closed:
        return None, []
    best = min(closed, key=lambda c: float(
        np.linalg.norm(c - origin, axis=1).min()))
    return best, [c for c in closed if c is not best]


def contour_curvature(ring):
    """Turning angle per metre, along an arc-length resampled curve."""
    points = np.asarray(ring, dtype=np.float64)
    back = points - np.roll(points, 1, axis=0)
    ahead = np.roll(points, -1, axis=0) - points
    back_len = np.linalg.norm(back, axis=1)
    ahead_len = np.linalg.norm(ahead, axis=1)
    cosine = np.einsum("ij,ij->i", back, ahead) / np.maximum(
        back_len * ahead_len, 1e-12)
    turn = np.arccos(np.clip(cosine, -1.0, 1.0))
    return turn / np.maximum((back_len + ahead_len) / 2.0, 1e-9)


def running_median(values, width):
    """A circular running median. Kills single-sample spikes and dips."""
    series = np.asarray(values, dtype=np.float64)
    count = len(series)
    half = max(1, int(width) // 2)
    offsets = np.arange(-half, half + 1)
    window = (np.arange(count)[:, None] + offsets[None, :]) % count
    return np.median(series[window], axis=1)


def rolled_run(curvature, seed, floor, limit, bridge=CURVATURE_BRIDGE):
    """The contiguous turn around a seed, bridging short noisy dips."""
    count = len(curvature)
    low = high = seed
    for direction in (-1, 1):
        cursor = seed
        while (high - low + 1) < limit:
            step = None
            for reach in range(1, bridge + 2):
                if curvature[(cursor + direction * reach) % count] >= floor:
                    step = reach
                    break
            if step is None:
                break
            cursor += direction * step
            if direction < 0:
                low = cursor
            else:
                high = cursor
    return low, high


def plane_basis(direction):
    """Two unit vectors spanning the plane perpendicular to a direction."""
    axis = np.asarray(direction, dtype=np.float64)
    axis = axis / float(np.linalg.norm(axis))
    helper = np.array([0.0, 0.0, 1.0])
    if abs(float(axis @ helper)) > 0.9:
        helper = np.array([1.0, 0.0, 0.0])
    e1 = np.cross(axis, helper)
    e1 = e1 / float(np.linalg.norm(e1))
    return axis, e1, np.cross(axis, e1)


def roll_at(triangles, about, direction):
    """Measure the rolled edge nearest a point. No window is chosen.

    The roll is the contiguous run of the section whose curvature
    exceeds 1 / RIM_MAX_M -- a radius of curvature no larger than the
    largest roll declared. The circle fitted to that run must agree
    with the run's own mean curvature, which is the control: two
    independent estimates of one radius.
    """
    axis, e1, e2 = plane_basis(direction)
    about = np.asarray(about, dtype=np.float64)
    contour, _companions = section_at(triangles, about, axis)
    if contour is None or len(contour) < 8:
        return {"measured": False, "why": "no closed section here"}

    ring = t4_ears.resample_by_arclength(contour, ROLL_SAMPLES)
    curvature = running_median(contour_curvature(ring), CURVATURE_MEDIAN)
    count = len(ring)
    floor = 1.0 / RIM_MAX_M

    spread = np.linalg.norm(ring - about, axis=1)
    seed = int(np.argmin(spread))
    if curvature[seed] < floor:
        reach = count // 12
        window = [(seed + off) % count for off in range(-reach, reach + 1)]
        seed = window[int(np.argmax(curvature[window]))]
    peak = float(curvature[seed])
    if peak < floor:
        return {"measured": False,
                "why": (f"nothing rolled here: the sharpest turn near the "
                        f"station is {peak:.0f}/m, a radius of curvature "
                        f"of {1000.0 / max(peak, 1e-9):.0f} mm")}

    limit = int(ROLL_MAX_SHARE * count)
    low, high = rolled_run(curvature, seed, floor, limit)
    index = [i % count for i in range(low, high + 1)]
    run = ring[index]
    share = len(index) / float(count)
    if len(index) < 5:
        return {"measured": False, "why": "the rolled run is too short"}

    flat = np.column_stack([(run - about) @ e1, (run - about) @ e2])
    centre2, radius, residual = circle_fit(flat)
    coverage = arc_coverage_deg(flat, centre2)
    # MEDIAN, not mean: the run's two end points are corners where
    # the roll meets the flank, and their curvature spikes. On a
    # known 4.00 mm roll the mean returned 2.11 mm and the median
    # 3.99 mm, against a circle fit of 3.90 mm.
    by_curvature = 1.0 / max(float(np.median(curvature[index])), 1e-9)
    agreement = abs(radius - by_curvature) / max(by_curvature, 1e-9)

    row = {
        "points": int(len(index)), "share_of_the_section": round(share, 3),
        "radius_mm": round(radius * 1000.0, 3),
        "radius_from_curvature_mm": round(by_curvature * 1000.0, 3),
        "agreement": round(agreement, 3),
        "fit_residual_mm": round(residual * 1000.0, 3),
        "arc_coverage_deg": round(coverage, 1),
        "centre_m": (about + e1 * centre2[0]
                     + e2 * centre2[1]).round(6).tolist(),
        "tangent": axis.round(6).tolist(),
        "run_m": run.round(6).tolist(),
        "seed_m": ring[seed].round(6).tolist(),
        "probe_m": about.round(6).tolist(),
    }
    refusals = []
    if not (RIM_MIN_M <= radius <= RIM_MAX_M):
        refusals.append(f"radius {radius * 1000.0:.2f} mm is outside the "
                        f"declared roll range")
    if share >= ROLL_MAX_SHARE:
        refusals.append(f"the run reached {share:.0%} of the section, so "
                        f"it is the section and not a roll")
    if coverage > ROLL_MAX_ARC_DEG:
        refusals.append(f"the run wraps {coverage:.0f} deg, so it has gone "
                        f"round the section rather than over a roll")
    if ROLL_ARC_MINIMUM_IS_ENFORCED and coverage < ROLL_MIN_ARC_DEG:
        refusals.append(f"the run spans only {coverage:.0f} deg")
    if agreement > ROLL_AGREEMENT:
        refusals.append(
            f"the circle fit says {radius * 1000.0:.2f} mm and the run's "
            f"own curvature says {by_curvature * 1000.0:.2f} mm -- they "
            f"do not agree")
    row["measured"] = not refusals
    if refusals:
        row["why"] = "; ".join(refusals)
    return row


def longest_span(stations, max_gap=RIM_MAX_GAP):
    """The longest run of measured stations with no gap wider than one."""
    measured = [i for i, r in enumerate(stations) if r.get("measured")]
    if not measured:
        return []
    best, run = [], [measured[0]]
    for previous, here in zip(measured, measured[1:]):
        if here - previous <= max_gap:
            run.append(here)
        else:
            best, run = (best if len(best) >= len(run) else run), [here]
    return best if len(best) >= len(run) else run


def track_rim(bound, guide_at, triangles=None):
    """The rim up the guide, then tracked DOWN past the attachment.

    The bead chain hangs below the guide's lowest anchor, so it is not
    in u = 0..1 at all. The same roll measurement is walked down the
    rim; a bead is where the tracked radius bulges. The walk stops on
    the first wander or radius jump and says where.
    """
    up = []
    for k in range(RIM_STATIONS):
        u = k / float(RIM_STATIONS - 1)
        here = np.asarray(guide_at(min(0.999, u)), dtype=np.float64)
        ahead = np.asarray(guide_at(min(1.0, u + 0.02)), dtype=np.float64)
        behind = np.asarray(guide_at(max(0.0, u - 0.02)), dtype=np.float64)
        step = ahead - behind
        if float(np.linalg.norm(step)) <= 1e-9:
            up.append({"u": round(u, 4), "measured": False,
                       "why": "the guide has no tangent here"})
            continue
        row = roll_at(bound["triangles"], here, step)
        row["u"] = round(u, 4)
        up.append(row)

    walk = bound["triangles"] if triangles is None else triangles

    first = next((r for r in up if r.get("measured")), None)
    down = []
    if first is not None:
        centre = np.array(first["centre_m"], dtype=np.float64)
        direction = -np.array(first["tangent"], dtype=np.float64)
        radius = first["radius_mm"] / 1000.0
        missed = 0
        for step in range(TRACK_STEPS):
            predicted = centre + direction * TRACK_STEP_M
            row = roll_at(walk, predicted, direction)
            row["step"] = step
            row["walked_mm"] = round((step + 1) * TRACK_STEP_M * 1000.0, 1)
            if not row.get("measured"):
                # a single station may miss without ending the walk; the
                # prediction carries it across. TRACK_MISSES in a row
                # stops it, and the receipt says where.
                missed += 1
                row["missed_in_a_row"] = missed
                down.append(row)
                centre = predicted
                if missed >= TRACK_MISSES:
                    break
                continue
            missed = 0
            found = np.array(row["centre_m"], dtype=np.float64)
            wander = float(np.linalg.norm(found - predicted))
            grew = abs(row["radius_mm"] / 1000.0 - radius) / max(radius,
                                                                 1e-9)
            row["wander_mm"] = round(wander * 1000.0, 3)
            row["radius_change"] = round(grew, 3)
            if wander > TRACK_MAX_WANDER_M or grew > TRACK_MAX_GROWTH:
                row["measured"] = False
                row["why"] = (f"the track jumped: it wandered "
                              f"{wander * 1000.0:.1f} mm from the "
                              f"prediction and the radius changed "
                              f"{grew:.0%}")
                down.append(row)
                break
            direction = found - centre
            direction = direction / max(float(np.linalg.norm(direction)),
                                        1e-9)
            centre, radius = found, row["radius_mm"] / 1000.0
            down.append(row)
    return up, down


def beads_from(track):
    """Where the tracked rim BULGES. Measured, not placed by hand."""
    good = [r for r in track if r.get("measured")]
    if len(good) < 5:
        return [], "too few tracked stations to see a bulge"
    radii = np.array([r["radius_mm"] for r in good])
    base = float(np.median(radii))
    beads = []
    for i in range(1, len(good) - 1):
        if (radii[i] >= radii[i - 1] and radii[i] >= radii[i + 1]
                and radii[i] >= BEAD_MIN_BULGE * base):
            beads.append({"walked_mm": good[i].get("walked_mm"),
                          "radius_mm": good[i]["radius_mm"],
                          "against_a_median_of_mm": round(base, 3),
                          "centre_m": good[i]["centre_m"]})
    return beads, (f"{len(beads)} bulge(s) at or above "
                   f"{BEAD_MIN_BULGE:.2f} x the tracked median of "
                   f"{base:.2f} mm")


def transported_frames(centres):
    """Rotation-minimising frames: a tube that does not wind up.

    A twisted tube passes every topology check, so the frame is carried
    along the curve by projection rather than rebuilt from a fixed
    reference at each station.
    """
    points = np.asarray(centres, dtype=np.float64)
    tangents = []
    for i in range(len(points)):
        lo = max(0, i - 1)
        hi = min(len(points) - 1, i + 1)
        step = points[hi] - points[lo]
        length = float(np.linalg.norm(step))
        if length <= 1e-12:
            step, length = np.array([0.0, 0.0, 1.0]), 1.0
        tangents.append(step / length)

    helper = np.array([0.0, 0.0, 1.0])
    if abs(float(tangents[0] @ helper)) > 0.9:
        helper = np.array([1.0, 0.0, 0.0])
    up = np.cross(tangents[0], helper)
    up = up / float(np.linalg.norm(up))

    frames = []
    for tangent in tangents:
        up = up - tangent * float(up @ tangent)
        length = float(np.linalg.norm(up))
        if length <= 1e-9:
            up = np.cross(tangent, np.array([1.0, 0.0, 0.0]))
            length = float(np.linalg.norm(up))
        up = up / length
        frames.append((up, np.cross(tangent, up)))
    return frames


def build_tube(name, centres, radii, sides=RIM_SIDES):
    """The rolled rim: one authored tube, capped at both ends.

    The beads are not separate spheres. They are this tube's own
    measured thickening, which is what the target shows.
    """
    import bmesh
    import bpy

    points = np.asarray(centres, dtype=np.float64)
    frames = transported_frames(points)
    angles = [2.0 * np.pi * k / sides for k in range(sides)]

    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()

    rings = []
    for centre, radius, (up, side) in zip(points, radii, frames):
        rings.append([bm.verts.new(tuple(
            centre + up * radius * np.cos(a) + side * radius * np.sin(a)))
            for a in angles])
    bm.verts.ensure_lookup_table()

    quads = 0
    for r in range(len(rings) - 1):
        lower, upper = rings[r], rings[r + 1]
        for c in range(sides):
            d = (c + 1) % sides
            try:
                bm.faces.new((lower[c], lower[d], upper[d], upper[c]))
                quads += 1
            except ValueError:
                pass

    caps = 0
    for ring, centre in ((rings[0], points[0]), (rings[-1], points[-1])):
        hub = bm.verts.new(tuple(centre))
        for c in range(sides):
            try:
                bm.faces.new((ring[c], ring[(c + 1) % sides], hub))
                caps += 1
            except ValueError:
                pass

    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return obj, {"stations": len(rings), "sides": sides,
                 "quads": quads, "cap_faces": caps}


def cage_roll_radius(blade, columns, bound):
    """Fit a circle to the cage's OWN rim columns, row by row.

    The same fit the target's roll gets, so the two numbers compare.
    The previous metric took the turn across plus/minus 30% of the run,
    which is a different chord at every row width -- it read 74.7 deg
    on a wide row and 5.3 deg on a narrow one and meant neither.
    """
    world = blade.matrix_world
    e1 = np.asarray(bound["width"], dtype=np.float64)
    e2 = np.asarray(bound["thick"], dtype=np.float64)
    rim = [15, 16, 17, 0, 1, 2, 3]
    out = []
    for row in range(len(BLADE_ROWS)):
        base = row * columns
        points = np.array([
            tuple(world @ blade.data.vertices[base + c].co) for c in rim])
        about = points.mean(axis=0)
        flat = np.column_stack([(points - about) @ e1,
                                (points - about) @ e2])
        _centre, radius, residual = circle_fit(flat)
        out.append({"row": row,
                    "radius_mm": round(radius * 1000.0, 2),
                    "fit_residual_mm": round(residual * 1000.0, 3)})
    return out


def cage_rim_radius(blade, columns):
    """The roll the CONFORMED cage carries at column 0, row by row.

    The check that matters: the measurement says the target's rim is a
    4-6 mm roll, and this says what the built cage turns through at the
    same place. If the cage cannot express the roll these disagree, and
    that is visible in the render rather than hidden in a mean.
    """
    world = blade.matrix_world
    point = lambda i: np.array(tuple(world @ blade.data.vertices[i].co))
    out = []
    for row in range(len(BLADE_ROWS)):
        base = row * columns
        here = point(base)
        left = point(base + columns - 1)
        right = point(base + 1)
        back, ahead = here - left, right - here
        lengths = (float(np.linalg.norm(back)),
                   float(np.linalg.norm(ahead)))
        if min(lengths) <= 1e-9:
            continue
        cosine = float(back @ ahead) / (lengths[0] * lengths[1])
        turn = float(np.arccos(np.clip(cosine, -1.0, 1.0)))
        if turn <= 1e-6:
            out.append({"row": row, "radius_mm": None,
                        "why": "the cage does not turn at the rim here"})
            continue
        radius = (sum(lengths) / 2.0) / turn
        out.append({"row": row, "radius_mm": round(radius * 1000.0, 2),
                    "turn_deg": round(np.degrees(turn), 1)})
    return out


def blade_camera(bound, side, facing):
    """Look at one ear along ITS OWN thickness axis.

    `t4_export.ear_camera` frames from the whole head's bounding box
    with a fixed view vector mirrored between sides, so it never
    consults either ear's orientation. Lord Z's ears are splayed
    differently, so the left came out face-on and the right came out
    oblique and dark -- for two stages I showed a right ear that could
    not really be judged. The ear's measured frame already exists; this
    uses it, and the target is shot with the same camera so the pair
    still matches.
    """
    # THE BLADE'S OWN NORMAL, from the cage that was just built. The
    # region frame is no use here: its "thick" axis measures 134 mm and
    # 127 mm, because the isolated region is the ear AND the skull
    # around it, not a blade. The cage's 133 vertices lie on the blade,
    # so their thinnest direction IS the face normal.
    points = np.asarray(bound["blade_points"], dtype=np.float64)
    centre = points.mean(axis=0)
    centred = points - centre
    _u, _s, vectors = np.linalg.svd(centred, full_matrices=False)
    thick = vectors[2]
    span = float(np.linalg.norm(centred, axis=1).max()) * 2.0

    lateral = 1.0 if side == "left" else -1.0
    if float(thick[0]) * lateral < 0.0:
        thick = -thick
    if facing == "inner":
        thick = -thick

    aim = centre
    # a 70 mm lens on a 36 mm sensor needs about 1.94 x the subject's
    # height just to fit it; 1.25 cropped the ear. 2.4 leaves a margin.
    position = aim + thick * span * 2.4
    return render_common.place_camera(
        f"af-blade-{side}-{facing}",
        {"position_m": [float(v) for v in position],
         "look_at_m": [float(v) for v in aim], "focal_mm": 70.0})


def normal_orientation(obj):
    """What share of the cage's faces point AWAY from its own axis.

    The right blade rendered dark, with its interior showing through.
    That is either inverted winding or a camera on the other side, and
    the two are not distinguishable by eye. This counts.
    """
    world = obj.matrix_world
    rotation = world.to_3x3()
    points = np.array([tuple(world @ v.co) for v in obj.data.vertices])
    centre = points.mean(axis=0)
    outward = 0
    for polygon in obj.data.polygons:
        middle = np.array(tuple(world @ polygon.center))
        normal = np.array(tuple(rotation @ polygon.normal))
        if float(normal @ (middle - centre)) > 0.0:
            outward += 1
    total = max(1, len(obj.data.polygons))
    return {"faces": total, "pointing_outward": outward,
            "share": round(outward / float(total), 3)}


def facing_the_camera(obj, camera):
    """Of the faces NEAREST the camera, how many point back at it.

    The centroid test said both cages were 80% outward, which did not
    explain the right one rendering dark with its far wall showing
    through. This measures the symptom directly: a correctly wound
    shell presents its lit front face to the lens.
    """
    world = obj.matrix_world
    rotation = world.to_3x3()
    eye = np.array(tuple(camera.matrix_world.translation))
    centres, normals = [], []
    for polygon in obj.data.polygons:
        centres.append(np.array(tuple(world @ polygon.center)))
        normals.append(np.array(tuple(rotation @ polygon.normal)))
    centres, normals = np.array(centres), np.array(normals)
    away = np.linalg.norm(centres - eye, axis=1)
    near = away <= np.median(away)
    toward = np.einsum("ij,ij->i", normals[near], eye - centres[near])
    return {"near_faces": int(near.sum()),
            "facing_the_lens": int((toward > 0).sum()),
            "share": round(float((toward > 0).mean()), 3)}


def surface_deviation(obj, tree):
    """How far the authored piece sits from the approved surface."""
    spread = []
    for vertex in obj.data.vertices:
        here = obj.matrix_world @ vertex.co
        nearest = tree.find_nearest(here)
        if nearest[0] is None:
            continue
        spread.append(float((nearest[0] - here).length) * 1000.0)
    if not spread:
        return {"measured": 0}
    arr = np.asarray(spread)
    return {"measured": int(len(arr)),
            "mean_mm": round(float(arr.mean()), 3),
            "p90_mm": round(float(np.percentile(arr, 90)), 3),
            "max_mm": round(float(arr.max()), 3)}


def merged_copy(name, objects):
    """One display object from several, for a render that allows one."""
    import bpy

    points, faces = [], []
    for source in objects:
        base = len(points)
        world = source.matrix_world
        points.extend([tuple(world @ v.co) for v in source.data.vertices])
        faces.extend([tuple(base + int(i) for i in p.vertices)
                      for p in source.data.polygons])
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def run_rim(job: dict) -> dict:
    """`author-rim`: stage 2 -- the rolled rim tube and the bead chain."""
    import bpy
    from factory.qa import writerprovenance

    owner = common.transaction_owner("lord_z t4_manual rim")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "t4-rim"
    out_dir.mkdir(parents=True, exist_ok=True)

    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if "model.glb" in str(s.path)), None)
    glb_sha, glb_bytes = common.sha256_file(Path(glb.path))
    contract = retopo_head.load_contract(job["repo_root"])
    reconciled = contract["interfaces"]["neck"][
        "reconciled_into_candidate_frame"]
    offset = np.array(contract["interfaces"]["frame"][
        "candidate_to_master_offset_m"], dtype=np.float64)
    budget = int(contract["interfaces"]["triangle-targets"]["regions"][
        "head-face-ears"])

    head, candidate = t4_export.disposable_head(job)
    version, mask_path, mask, indices = t4_export.load_mask(job)
    removal_points = retopo_head.world_points(head)[
        sorted({int(k) for i in indices
                for k in head.data.polygons[int(i)].vertices})]
    t4_export.delete_faces(head, indices)
    glb_head, approved = t4_refit.approved_head(
        glb.path,
        np.array(reconciled["centroid_m"], dtype=np.float64) - offset,
        np.array(reconciled["normal"], dtype=np.float64), offset, head)
    tree = t4_refit.surface_tree(glb_head)

    render_common.configure_scene(
        treatment="clay", resolution=render_common.BOARD_RESOLUTION)

    sides, boards, display, frames = {}, {}, {}, {}
    for side in ("left", "right"):
        bound = t4_ears.bind_regions(head, glb_head, side, removal_points)
        side_removal = np.array([
            p for p in removal_points
            if (p[0] if side == "left" else -p[0]) >= t4_ears.EAR_LATERAL])
        guide_at, guide_report = t4_ears.author_guide(
            bound["triangles"], bound["centre"], bound["axis"],
            bound["width"], bound["thick"], bound["low"], bound["high"],
            bound["attach"], side_removal, strict=False)
        curve = np.array([guide_at(k / 200.0) for k in range(201)])

        # stage 1, rebuilt deterministically so the rim is shown on it
        rows = named_rows(bound, guide_at, curve)
        apex = t4_ears.target_tip(bound["target"], bound["axis"],
                                  bound["centre"])
        blade, layout = build_cage(f"af_blade_{side}", rows,
                                   tip_pole(rows, apex), apex)
        pulled = conform(blade, tree)
        columns = int(layout["columns"])

        # stage 2: measure, then build only what measured
        taller = t4_ears.isolate_region(
            glb_head, side=side, name=f"af_track_ear_{side}",
            floor=TRACK_FLOOR_Z)
        tall_points = retopo_head.world_points(taller)
        tall = []
        for polygon in taller.data.polygons:
            corners = [int(v) for v in polygon.vertices]
            for i in range(1, len(corners) - 1):
                tall.append((tuple(tall_points[corners[0]]),
                             tuple(tall_points[corners[i]]),
                             tuple(tall_points[corners[i + 1]])))
        up, down = track_rim(bound, guide_at, triangles=tall)
        good_up = [r for r in up if r.get("measured")]
        good_down = [r for r in down if r.get("measured")]
        beads, bead_note = beads_from(down)
        span = longest_span(up)
        problems = []
        if len(span) < RIM_MIN_SPAN:
            problems.append(
                f"{side}: the longest contiguous run of measured rim "
                f"stations is {len(span)}, under {RIM_MIN_SPAN}; there is "
                f"no measured length of rim to build on")

        for station in list(up) + list(down):
            station.pop("run_m", None)
            station.pop("seed_m", None)
            station.pop("probe_m", None)
        row = {
            "rim_stations": up, "tracked_below_the_attachment": down,
            "stations_measured": len(good_up), "of": RIM_STATIONS,
            "tracked_stations_measured": len(good_down),
            "tracked_stopped_because": (
                down[-1].get("why") if down and not down[-1].get("measured")
                else "the walk ran its full length"),
            "beads": beads, "bead_note": bead_note,
            "span_of_measured_rim": [up[i]["u"] for i in span],
            "above_the_span": ("the rim thins to a sub-2 mm edge that the "
                               "blade cage's column-0 loop already "
                               "carries; stage 3 blends the tube into "
                               "it"),
            "authored_independently": True, "mirrored": False,
        }

        if problems:
            row["problems"] = problems
            sides[side] = row
            for dead in (bound["region"], taller):
                bpy.data.objects.remove(dead, do_unlink=True)
            continue

        # the tube passes through the MEASURED stations of the span and
        # through the measured tracked stations below it. A refused
        # station inside the span is skipped, never interpolated.
        chain = list(reversed(good_down)) + [up[i] for i in span]
        measured = np.array([r["radius_mm"] for r in chain])

        column0 = np.array([
            tuple(blade.matrix_world @ blade.data.vertices[i].co)
            for i in range(0, len(rows) * columns, columns)])
        to_loop = [float(np.linalg.norm(column0 - np.array(r["centre_m"]),
                                        axis=1).min()) * 1000.0
                   for r in good_up]

        whole = blade
        cage_points = np.array([
            tuple(blade.matrix_world @ v.co) for v in blade.data.vertices])
        frames[side] = {"blade_points": cage_points}
        spread = np.linalg.svd(cage_points - cage_points.mean(axis=0),
                               full_matrices=False)[1]
        row["blade_plane_spread"] = {
            "singular_values_mm": [round(float(v) * 1000.0, 1)
                                   for v in spread],
            "note": ("the third value is the blade's thickness; the "
                     "region frame's own thick axis measured 134 mm and "
                     "127 mm because that frame describes the ear AND "
                     "the skull around it, not a blade")}
        bpy.data.objects.remove(taller, do_unlink=True)
        display[side] = whole
        row.update({
            "rim": {
                "cage": layout, "conform": pulled,
                "row_by_row": [
                    {"fraction": r["fraction"],
                     "target": r["roll_on_the_target"],
                     "cage": c}
                    for r, c in zip(rows, cage_roll_radius(
                        blade, columns, bound))],
                "measured_on_the_target_mm": {
                    "min": round(float(measured.min()), 2),
                    "max": round(float(measured.max()), 2)},
                "worst_fit_residual_mm": round(max(
                    r["fit_residual_mm"] for r in chain), 3),
                "worst_agreement": round(max(
                    r["agreement"] for r in chain), 3),
                "largest_share_of_a_section": round(max(
                    r["share_of_the_section"] for r in chain), 3),
                "distance_to_the_blade_column_0_mm": {
                    "min": round(min(to_loop), 2),
                    "max": round(max(to_loop), 2)},
                "normals": normal_orientation(blade),
                "near_faces_facing_the_lens": facing_the_camera(
                    blade, t4_export.ear_camera(glb_head, side, "outer")),
                "why_no_deviation_number": (
                    "a nearest-point deviation measured on a cage that "
                    "was just ray-snapped onto that same surface is "
                    "tautological -- it read 0.000 mm for all 133 "
                    "vertices. The conform travel above is the honest "
                    "figure.")},
            "census": census(whole), "problems": problems,
        })
        sides[side] = row
        bpy.data.objects.remove(bound["region"], do_unlink=True)

    total = sum(s["census"]["triangles"] for s in sides.values()
                if "census" in s)
    if display:
        for treatment in ("clay", "wireframe"):
            added = (render_common.wireframe_modifier()
                     if treatment == "wireframe" else [])
            for side, facing in t4_export.EAR_VIEWS:
                if side not in display:
                    continue
                camera = blade_camera(frames[side], side, facing)
                for subject, obj, tag in (
                        ("candidate", display[side], "candidate"),
                        ("meshy-target", glb_head, "target")):
                    image = (out_dir / f"{tag}-{side}-{facing}-{treatment}-"
                             f"{operation}.png")
                    if image.exists():
                        raise common.JobError(f"{image} already exists")
                    boards[f"{tag}|{side}-{facing}|{treatment}"] = {
                        "path": str(image), "subject": subject,
                        "treatment": treatment,
                        "block": render_common.render_to(
                            image, camera, treatment="clay",
                            allow_list=[obj.name], subject=subject,
                            tile="ear", subject_of={obj.name: subject})}
            for obj, mod in added:
                obj.modifiers.remove(mod)

    problems = [p for s in sides.values() for p in s.get("problems", [])]
    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "author-rim",
        "stage": "2 of 4 -- rolled rim and bead chain",
        "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"),
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": owner,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha,
                                 "gate": "GATE-LB-VR1-VISUAL"},
        "method": (
            "the roll is found by CURVATURE, not by a window: the run of "
            "the section whose radius of curvature is no larger than the "
            "largest declared roll. The circle fitted to that run must "
            "agree with the run's own mean curvature -- two independent "
            "estimates of one radius. The bead chain is the same "
            "measurement walked DOWN the rim past the attachment, where "
            "a bead is where the tracked radius bulges."),
        "what_the_first_attempt_got_wrong": (
            "it fitted a circle to every contour point within 20 mm of "
            "the guide. At the tip that took 153 points spanning 347 "
            "degrees -- the whole cross-section -- and called its radius "
            "the rim. The arc-coverage gate meant to reject a flat edge "
            "rewarded exactly that."),
        "sides": sides, "boards": boards,
        "triangles_both_ears": total,
        "head_allocation": budget,
        "the_camera_was_wrong_too": (
            "`ear_camera` frames from the head's bounding box with a "
            "fixed view vector, so the splayed right ear was shot "
            "obliquely and read dark for two stages. These boards use "
            "each ear's own measured frame, for the target as well, so "
            "the pair still matches. Earlier stages' images used the "
            "old camera and are not directly comparable to these."),
        "the_tube_was_the_wrong_construction": (
            "the first build made the rim a separate 8-sided tube beside "
            "the blade. It rendered as a short crumpled worm stuck on the "
            "lower edge, because a rolled rim is not an object beside the "
            "blade -- it is the blade's own edge rolled over. "
            "`build_tube` is kept for the bead chain and is not called "
            "here."),
        "not_yet_attached": (
            "the ear is still its own object; nothing has been cut from "
            "the head. Attachment is stage 3."),
        "stages_remaining": ["concha and base relief, final attachment",
                             "complete head front and three-quarter"],
        "problems": problems,
        "verdict": "REFUSED" if problems else "RIM_AND_BEADS_AUTHORED",
        "reserve_spent": False,
        "seconds": round(time.time() - started, 3),
        "wrote_blend": False, "mutated_sources": False,
        "approves": "NOTHING.",
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt


def run_rim_overlay(job: dict) -> dict:
    """`rim-overlay`: draw the rim measurement on the target.

    THE STEP THAT SETTLES IT. Twelve of seventeen stations refused, and
    the two candidate explanations -- the guide is off the roll, or the
    rim near the tip is a knife edge rather than a tube -- are not
    distinguishable from the numbers. They are obvious in a picture.
    Nothing here builds or refuses anything.
    """
    import bpy
    from factory.qa import writerprovenance
    owner = common.transaction_owner("lord_z t4_manual rim overlay")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "t4-rim-overlay"
    out_dir.mkdir(parents=True, exist_ok=True)

    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if "model.glb" in str(s.path)), None)
    glb_sha, glb_bytes = common.sha256_file(Path(glb.path))
    contract = retopo_head.load_contract(job["repo_root"])
    reconciled = contract["interfaces"]["neck"][
        "reconciled_into_candidate_frame"]
    offset = np.array(contract["interfaces"]["frame"][
        "candidate_to_master_offset_m"], dtype=np.float64)

    head, candidate = t4_export.disposable_head(job)
    version, mask_path, mask, indices = t4_export.load_mask(job)
    removal_points = retopo_head.world_points(head)[
        sorted({int(k) for i in indices
                for k in head.data.polygons[int(i)].vertices})]
    t4_export.delete_faces(head, indices)
    glb_head, approved = t4_refit.approved_head(
        glb.path,
        np.array(reconciled["centroid_m"], dtype=np.float64) - offset,
        np.array(reconciled["normal"], dtype=np.float64), offset, head)

    render_common.configure_scene(
        treatment="clay", resolution=render_common.BOARD_RESOLUTION)
    bpy.context.scene.display.shading.color_type = "OBJECT"
    glb_head.color = (0.60, 0.61, 0.64, 1.0)

    sides, boards = {}, {}
    for side in ("left", "right"):
        bound = t4_ears.bind_regions(head, glb_head, side, removal_points)
        side_removal = np.array([
            p for p in removal_points
            if (p[0] if side == "left" else -p[0]) >= t4_ears.EAR_LATERAL])
        guide_at, guide_report = t4_ears.author_guide(
            bound["triangles"], bound["centre"], bound["axis"],
            bound["width"], bound["thick"], bound["low"], bound["high"],
            bound["attach"], side_removal, strict=False)
        curve = np.array([guide_at(k / 200.0) for k in range(201)])
        up, down = track_rim(bound, guide_at)

        kept = [r for r in up + down
                if r.get("measured") and r.get("run_m")]
        refused = [r for r in up + down
                   if not r.get("measured") and r.get("run_m")]
        probes = [r["probe_m"] for r in up + down if r.get("probe_m")]

        drawn = []
        tube = t4_ears.tube_along(curve, f"af_guide_{side}",
                                   radius=0.0015,
                                   colour=(0.95, 0.18, 0.12, 1.0))
        drawn.append(tube)
        if kept:
            drawn.append(t4_ears.marks_at(
                np.array([p for r in kept for p in r["run_m"]]),
                f"af_kept_{side}", size=0.0013,
                colour=(0.16, 0.80, 0.35, 1.0)))
        if refused:
            drawn.append(t4_ears.marks_at(
                np.array([p for r in refused for p in r["run_m"]]),
                f"af_refused_{side}", size=0.0013,
                colour=(0.98, 0.72, 0.10, 1.0)))
        if probes:
            drawn.append(t4_ears.marks_at(
                np.array(probes), f"af_probe_{side}", size=0.0030,
                colour=(0.20, 0.45, 0.98, 1.0)))

        region = bound["region"]
        region.color = (0.60, 0.61, 0.64, 1.0)
        for view in ("outer", "inner"):
            camera = t4_export.ear_camera(glb_head, side, view)
            image = out_dir / f"rim-{side}-{view}-{operation}.png"
            if image.exists():
                raise common.JobError(f"{image} already exists")
            names = [region.name] + [d.name for d in drawn]
            boards[f"{side}|{view}"] = {
                "path": str(image), "camera": camera.name,
                "shows": ("the approved ear in grey, the guide in RED, "
                          "every station's probe point in BLUE, the arc "
                          "the fit accepted in GREEN and the arc it "
                          "refused in AMBER"),
                "block": render_common.render_to(
                    image, camera, treatment="clay", allow_list=names,
                    subject="meshy-target", tile="ear",
                    subject_of={n: "meshy-target" for n in names},
                    annotations=[d.name for d in drawn])}

        sides[side] = {
            "stations_measured": len(
                [r for r in up if r.get("measured")]), "of": RIM_STATIONS,
            "tracked_measured": len([r for r in down if r.get("measured")]),
            "radius_mm": sorted(round(r["radius_mm"], 2) for r in kept),
            "refused_arcs_deg": sorted(
                round(r["arc_coverage_deg"], 1) for r in refused
                if "arc_coverage_deg" in r),
        }
        for dead in [region] + drawn:
            bpy.data.objects.remove(dead, do_unlink=True)

    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "rim-overlay",
        "stage": "2 of 4 -- looking at the rim measurement",
        "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"),
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": owner,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha},
        "sides": sides, "boards": boards,
        "built_no_geometry": True,
        "judges": ("NOTHING. This draws where the rim measurement looked "
                   "and what it accepted, so the refusals can be seen "
                   "rather than argued about."),
        "seconds": round(time.time() - started, 3),
        "wrote_blend": False, "mutated_sources": False,
        "approves": "NOTHING.",
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt


def rim_profile(bound, curve, stations=BEAD_STATIONS, floor=0.0,
                ceiling=1.0):
    """Walk the rim in fine stations and measure its roll at each.

    Sections are taken perpendicular to the EAR'S OWN AXIS, which cut
    cleanly everywhere, rather than perpendicular to the rim tangent,
    which is what made the earlier downward track die after one step.
    """
    # WALK DOWNWARD, CARRYING THE RIM WITH YOU. The guide stops at the
    # attachment, so a window anchored on it never reaches the chain
    # hanging below -- the whole profile started at fraction 0.284 and
    # the beads at the base were never looked at. Each station anchors
    # its window on the previous station's own reach point instead.
    rows = []
    anchor = None
    for k in range(stations - 1, -1, -1):
        frac = floor + (ceiling - floor) * k / float(stations - 1)
        origin = bound["centre"] + bound["axis"] * (
            bound["low"] + (bound["high"] - bound["low"]) * frac)
        reference = curve if anchor is None else np.vstack(
            [curve, np.asarray(anchor, dtype=np.float64)[None, :]])
        section = section_near_guide(bound["triangles"], origin,
                                     bound["axis"], reference)
        if section is None:
            rows.append({"fraction": round(frac, 5), "measured": False,
                         "why": "no section at all"})
            continue
        roll = roll_here(section, reference)
        roll["fraction"] = round(frac, 5)
        if anchor is not None:
            guide_point = np.asarray(anchor, dtype=np.float64)
        else:
            gaps = np.linalg.norm(
                curve - np.asarray(section["points"])[:, None, :], axis=2)
            guide_point = curve[int(np.unravel_index(
                np.argmin(gaps), gaps.shape)[1])]
        stand = reach_here(section, origin, bound["axis"], guide_point)
        if stand:
            roll.update(stand)
            anchor = np.asarray(stand["reach_point_m"], dtype=np.float64)
        elif roll.get("measured"):
            roll["measured"] = False
            roll["why"] = "no section points near the rim to reach with"
        rows.append(roll)
    return list(reversed(rows))


def measured_ranges(profile):
    """Contiguous spans of fraction where the rim could be measured."""
    spans, run = [], None
    for row in profile:
        if row.get("measured"):
            run = [row["fraction"], row["fraction"]] if run is None else [
                run[0], row["fraction"]]
        elif run is not None:
            spans.append(run)
            run = None
    if run is not None:
        spans.append(run)
    return [[round(a, 3), round(b, 3)] for a, b in spans]


def refusal_census(profile):
    """What actually stopped the stations that did not measure."""
    counted = {}
    for row in profile:
        if row.get("measured"):
            continue
        why = str(row.get("why", "unknown"))
        key = why.split(":")[0].split(";")[0][:60]
        counted[key] = counted.get(key, 0) + 1
    return counted


def bead_lobes(profile):
    """Every swell in the rim's roll, with the landmarks Gary listed.

    A bead is a run of stations whose roll stands above the rim's own
    smoothed trend, bounded by the saddles either side. Its peak, its
    two saddles, its long axis, its length, width and projection, and
    the arc of rim it is attached along, are all read off the profile.
    """
    good = [r for r in profile if r.get("measured")]
    if len(good) < BEAD_BASELINE_WINDOW:
        return [], (f"only {len(good)} stations measured, under the "
                    f"{BEAD_BASELINE_WINDOW} the trend needs")
    # DETECT ON OUTWARD PROJECTION, not on roll radius. A bead is a
    # lobe that stands OUT of the rim; its local roll need not change
    # much, and detecting on radius found one lobe on the Left and
    # called two stretches 25 and 29 mm wide beads. The rim's own
    # smoothed centreline is the baseline, and a bead is how far the
    # crest stands off it -- which is the landmark Gary named.
    good = [r for r in good if "reach_mm" in r]
    if len(good) < BEAD_BASELINE_WINDOW:
        return [], (f"only {len(good)} stations carry a reach")
    crests = np.array([r["reach_point_m"] for r in good],
                      dtype=np.float64)
    # A SMOOTH CURVE, not a running median. A median over coordinates
    # cuts the corners of a curved rim, so the whole rim read as
    # standing 28 mm off its own baseline and single lobes came out
    # 120 stations long. A low-order polynomial in arc length follows
    # the rim's sweep while leaving a 10-station bead as a deviation.
    walked = np.concatenate([[0.0], np.cumsum(
        np.linalg.norm(np.diff(crests, axis=0), axis=1))])
    t = walked / max(float(walked[-1]), 1e-9)
    reach = np.array([r["reach_mm"] for r in good], dtype=np.float64)
    # PROMINENCE IS BASELINE-FREE. Subtracting a fitted curve first only
    # added a second error source; the peaks are found on the reach
    # itself, lightly smoothed.
    baseline = np.polyval(np.polyfit(t, reach, BEAD_BASELINE_DEGREE), t)
    stand = reach
    radii = running_median(
        np.array([r["roll_radius_mm"] for r in good]), BEAD_DETECT_MEDIAN)
    trend = running_median(radii, BEAD_BASELINE_WINDOW)
    swell = running_median(stand, BEAD_DETECT_MEDIAN)

    peaks = []
    for i in range(1, len(swell) - 1):
        if swell[i] >= swell[i - 1] and swell[i] > swell[i + 1]:
            peaks.append(i)
    lobes = []
    for i in peaks:
        lo = i
        while lo > 0 and swell[lo - 1] <= swell[lo]:
            lo -= 1
        hi = i
        while hi < len(swell) - 1 and swell[hi + 1] <= swell[hi]:
            hi += 1
        prominence = float(swell[i] - max(swell[lo], swell[hi]))
        lobes.append({"peak": i, "lower": lo, "upper": hi,
                      "prominence": prominence})
    lobes.sort(key=lambda r: -r["prominence"])
    chosen = []
    for lobe in lobes:
        if any(abs(lobe["peak"] - k["peak"]) < BEAD_MIN_SEPARATION
               for k in chosen):
            continue
        chosen.append(lobe)
    lobes = sorted(chosen, key=lambda r: r["peak"])

    beads, rejected = [], []
    for lobe in lobes:
        peak = lobe["peak"]
        projection = lobe["prominence"]
        lower, upper = lobe["lower"], lobe["upper"]
        arc = np.array([good[i]["reach_point_m"]
                        for i in range(lower, upper + 1)])
        axis = arc[-1] - arc[0]
        length = float(np.linalg.norm(axis))
        row = {
            "stations": int(upper - lower + 1),
            "prominence_mm": round(projection, 2),
            "highest_projection_point_m": good[peak]["reach_point_m"],
            "lower_saddle_m": good[lower]["reach_point_m"],
            "upper_saddle_m": good[upper]["reach_point_m"],
            "reach_mm": round(float(reach[peak]), 2),
            "baseline_reach_mm": round(float(baseline[peak]), 2),
            "long_axis": (axis / max(length, 1e-9)).round(5).tolist(),
            "length_mm": round(length * 1000.0, 2),
            "width_mm": good[peak]["roll_width_mm"],
            "outward_projection_mm": round(projection, 2),
            "roll_radius_mm": good[peak]["roll_radius_mm"],
            "trend_radius_mm": round(float(trend[peak]), 2),

            "stands_off_the_rim_mm": round(float(swell[peak]), 2),
            "attachment_arc_on_the_rim_m": arc.round(6).tolist(),
            "fractions": [good[lower]["fraction"], good[peak]["fraction"],
                          good[upper]["fraction"]],
        }
        why = []
        if (upper - lower + 1) < BEAD_MIN_STATIONS:
            why.append(f"{upper - lower + 1} station(s), under "
                       f"{BEAD_MIN_STATIONS}")
        if projection < BEAD_MIN_PROMINENCE_MM:
            why.append(f"it rises {projection:.2f} mm above the valleys "
                       f"beside it, under {BEAD_MIN_PROMINENCE_MM}")
        if why:
            row["why"] = "; ".join(why)
            rejected.append(row)
        else:
            beads.append(row)
    beads.sort(key=lambda b: b["fractions"][1])
    return beads, {"peaks_found": len(peaks),
                   "after_separation": len(lobes), "kept": len(beads),
                   "rejected": rejected,
                   "trend_radius_mm": [round(float(v), 2)
                                       for v in trend[::10]]}


def run_bead_landmarks(job: dict) -> dict:
    """`bead-landmarks`: draw the lobes on the target. Builds nothing."""
    import bpy
    from factory.qa import writerprovenance

    owner = common.transaction_owner("lord_z t4_manual beads")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "t4-beads"
    out_dir.mkdir(parents=True, exist_ok=True)

    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if "model.glb" in str(s.path)), None)
    glb_sha, glb_bytes = common.sha256_file(Path(glb.path))
    contract = retopo_head.load_contract(job["repo_root"])
    reconciled = contract["interfaces"]["neck"][
        "reconciled_into_candidate_frame"]
    offset = np.array(contract["interfaces"]["frame"][
        "candidate_to_master_offset_m"], dtype=np.float64)

    head, candidate = t4_export.disposable_head(job)
    version, mask_path, mask, indices = t4_export.load_mask(job)
    removal_points = retopo_head.world_points(head)[
        sorted({int(k) for i in indices
                for k in head.data.polygons[int(i)].vertices})]
    t4_export.delete_faces(head, indices)
    glb_head, approved = t4_refit.approved_head(
        glb.path,
        np.array(reconciled["centroid_m"], dtype=np.float64) - offset,
        np.array(reconciled["normal"], dtype=np.float64), offset, head)

    render_common.configure_scene(
        treatment="clay", resolution=render_common.BOARD_RESOLUTION)
    bpy.context.scene.display.shading.color_type = "OBJECT"

    sides, boards = {}, {}
    for side in ("left", "right"):
        bound = t4_ears.bind_regions(head, glb_head, side, removal_points)
        taller = t4_ears.isolate_region(
            glb_head, side=side, name=f"af_bead_ear_{side}",
            floor=TRACK_FLOOR_Z)
        tall_points = retopo_head.world_points(taller)
        tall = []
        for polygon in taller.data.polygons:
            corners = [int(v) for v in polygon.vertices]
            for i in range(1, len(corners) - 1):
                tall.append((tuple(tall_points[corners[0]]),
                             tuple(tall_points[corners[i]]),
                             tuple(tall_points[corners[i + 1]])))
        walk = dict(bound)
        walk["triangles"] = tall

        side_removal = np.array([
            p for p in removal_points
            if (p[0] if side == "left" else -p[0]) >= t4_ears.EAR_LATERAL])
        guide_at, guide_report = t4_ears.author_guide(
            bound["triangles"], bound["centre"], bound["axis"],
            bound["width"], bound["thick"], bound["low"], bound["high"],
            bound["attach"], side_removal, strict=False)
        curve = np.array([guide_at(k / 200.0) for k in range(201)])

        profile = rim_profile(walk, curve)
        beads, note = bead_lobes(profile)

        drawn = []
        for bead, colour in zip(beads, [(0.95, 0.18, 0.12, 1.0)] * 12):
            arc = np.array(bead["attachment_arc_on_the_rim_m"])
            drawn.append(t4_ears.tube_along(
                arc, f"af_arc_{side}_{len(drawn)}", radius=0.0016,
                colour=colour))
        if beads:
            drawn.append(t4_ears.marks_at(
                np.array([b["highest_projection_point_m"] for b in beads]),
                f"af_peak_{side}", size=0.0038,
                colour=(0.16, 0.80, 0.35, 1.0)))
            drawn.append(t4_ears.marks_at(
                np.array([p for b in beads
                          for p in (b["lower_saddle_m"],
                                    b["upper_saddle_m"])]),
                f"af_saddle_{side}", size=0.0030,
                colour=(0.20, 0.45, 0.98, 1.0)))

        taller.color = (0.60, 0.61, 0.64, 1.0)
        for view in ("outer", "inner"):
            camera = t4_export.ear_camera(glb_head, side, view)
            image = out_dir / f"beads-{side}-{view}-{operation}.png"
            if image.exists():
                raise common.JobError(f"{image} already exists")
            names = [taller.name] + [d.name for d in drawn]
            boards[f"{side}|{view}"] = {
                "path": str(image), "camera": camera.name,
                "shows": ("the approved ear in grey, each lobe's "
                          "attachment arc on the rim in RED, its "
                          "highest-projection point in GREEN and its "
                          "two saddles in BLUE"),
                "block": render_common.render_to(
                    image, camera, treatment="clay", allow_list=names,
                    subject="meshy-target", tile="ear",
                    subject_of={n: "meshy-target" for n in names},
                    annotations=[d.name for d in drawn])}

        sides[side] = {
            "stations": len(profile),
            "stations_measured": len([r for r in profile
                                      if r.get("measured")]),
            "why_the_rest_refused": refusal_census(profile),
            "measured_fraction_spans": measured_ranges(profile),
            "reach_profile": [[r["fraction"], r.get("reach_mm")]
                              for r in profile if r.get("measured")],
            "beads": beads, "search": note,
            "authored_independently": True, "mirrored": False,
        }
        for dead in [bound["region"], taller] + drawn:
            bpy.data.objects.remove(dead, do_unlink=True)

    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "bead-landmarks",
        "stage": "2b -- the bead chain, landmarks bound and drawn",
        "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"),
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": owner,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha,
                                 "gate": "GATE-LB-VR1-VISUAL"},
        "method": ("the beads are FUSED RELIEF and are found as such: "
                   "the rim is walked in fine stations along the ear's "
                   "own axis, its roll measured at each, and a bead is "
                   "a run where that roll swells above the rim's own "
                   "smoothed trend, bounded by the saddles either "
                   "side. No detached component and no separate closed "
                   "slice curve is looked for."),
        "sides": sides, "boards": boards,
        "built_no_geometry": True,
        "judges": ("NOTHING. These are the landmarks, drawn on the "
                   "target before anything is built on them."),
        "seconds": round(time.time() - started, 3),
        "wrote_blend": False, "mutated_sources": False,
        "approves": "NOTHING.",
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt


def resample_polyline(points, count, closed):
    """`count` points spaced by arc length, open or closed."""
    ring = np.asarray(points, dtype=np.float64)
    if closed:
        return t4_ears.resample_by_arclength(ring, count)
    steps = np.linalg.norm(np.diff(ring, axis=0), axis=1)
    total = float(steps.sum())
    if total <= 0:
        raise common.JobError("a section has zero length")
    walked = np.concatenate([[0.0], np.cumsum(steps)])
    wanted = np.linspace(0.0, total, int(count))
    out = []
    for target in wanted:
        j = int(np.searchsorted(walked, target, side="right") - 1)
        j = min(max(j, 0), len(steps) - 1)
        span = steps[j]
        t = 0.0 if span <= 0 else (target - walked[j]) / span
        out.append(ring[j] * (1.0 - t) + ring[j + 1] * t)
    return np.array(out)


def curvature_of(points, closed):
    """Turning per metre; an open curve's ends simply do not turn."""
    ring = np.asarray(points, dtype=np.float64)
    if closed:
        return contour_curvature(ring)
    back = ring[1:-1] - ring[:-2]
    ahead = ring[2:] - ring[1:-1]
    back_len = np.linalg.norm(back, axis=1)
    ahead_len = np.linalg.norm(ahead, axis=1)
    cosine = np.einsum("ij,ij->i", back, ahead) / np.maximum(
        back_len * ahead_len, 1e-12)
    turn = np.arccos(np.clip(cosine, -1.0, 1.0))
    inner = turn / np.maximum((back_len + ahead_len) / 2.0, 1e-9)
    return np.concatenate([[0.0], inner, [0.0]])


def expand_run(curvature, seed, floor, limit, closed,
               bridge=CURVATURE_BRIDGE):
    """The run around a seed. Wraps on a closed curve, clamps on an open."""
    if closed:
        return rolled_run(curvature, seed, floor, limit, bridge)
    count = len(curvature)
    low = high = seed
    for direction in (-1, 1):
        cursor = seed
        while (high - low + 1) < limit:
            step = None
            for reach in range(1, bridge + 2):
                probe = cursor + direction * reach
                if 0 <= probe < count and curvature[probe] >= floor:
                    step = reach
                    break
            if step is None:
                break
            cursor += direction * step
            if direction < 0:
                low = cursor
            else:
                high = cursor
    return low, high


def section_near_guide(triangles, origin, axis, guide):
    """The section curve nearest the guide -- closed OR open.

    `contour_at` returns closed curves only, which discards the whole
    lower ear: that region is an open patch, so its sections there do
    not close. A roll is measured from the arc around its crest, and
    an arc does not need a loop.
    """
    from factory.qa import seamloop

    segments = seamloop.plane_segments(triangles, tuple(origin),
                                       tuple(axis))
    if not segments:
        return None
    best, best_gap, best_closed = None, None, False
    for curve in seamloop.stitch(segments):
        points = np.asarray(curve["points"], dtype=np.float64)
        if len(points) < 8:
            continue
        gap = float(np.linalg.norm(
            points[:, None, :] - guide[None, :, :], axis=2).min())
        if best_gap is None or gap < best_gap:
            best, best_gap = points, gap
            best_closed = bool(curve.get("closed"))
    if best is None:
        return None
    return {"points": best, "closed": best_closed,
            "gap_to_the_guide_mm": round(best_gap * 1000.0, 2)}


def reach_here(section, origin, axis, guide_point,
               window=BEAD_REACH_WINDOW_M):
    """How far the section stands out along the rim's own direction.

    The outward direction is from the ear's axis toward the guide at
    this height, perpendicular to the axis. The reach is the furthest
    the surface gets along it, among the points near the rim.
    """
    points = np.asarray(section["points"], dtype=np.float64)
    outward = np.asarray(guide_point, dtype=np.float64) - origin
    outward = outward - axis * float(outward @ axis)
    length = float(np.linalg.norm(outward))
    if length <= 1e-9:
        return None
    outward = outward / length
    near = points[np.linalg.norm(points - guide_point, axis=1) <= window]
    if len(near) < 3:
        return None
    along = (near - origin) @ outward
    best = int(np.argmax(along))
    return {"reach_mm": round(float(along[best]) * 1000.0, 3),
            "reach_point_m": near[best].round(6).tolist(),
            "outward": outward.round(5).tolist(),
            "points_near_the_rim": int(len(near))}


def roll_here(section, guide, samples=BEAD_SAMPLES):
    """The rolled edge on one section, closed or open."""
    points = resample_polyline(section["points"], samples,
                               section["closed"])
    closed = section["closed"]
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    spacing = float(steps.sum()) / max(len(points) - 1, 1)
    curvature = running_median(curvature_of(points, closed),
                               CURVATURE_MEDIAN)
    floor = 1.0 / RIM_MAX_M

    gaps = np.linalg.norm(points[:, None, :] - guide[None, :, :],
                          axis=2).min(axis=1)
    seed = int(np.argmin(gaps))
    reach = max(3, samples // 24)
    window = [i for i in range(seed - reach, seed + reach + 1)
              if closed or 0 <= i < samples]
    window = [i % samples for i in window]
    seed = window[int(np.argmax(curvature[window]))]
    if float(curvature[seed]) < floor:
        return {"measured": False,
                "why": (f"nothing rolled near the guide: the sharpest "
                        f"turn is {curvature[seed]:.0f}/m")}

    low, high = expand_run(curvature, seed, floor,
                           int(ROLL_MAX_SHARE * samples), closed)
    span = [i % samples for i in range(low, high + 1)]
    crest = span[int(np.argmax(curvature[span]))]
    radius = 1.0 / max(float(np.median(curvature[span])), 1e-9)
    if not (RIM_MIN_M <= radius <= RIM_MAX_M):
        return {"measured": False,
                "why": f"radius {radius * 1000.0:.2f} mm is not a roll"}
    return {"measured": True,
            "crest_m": points[crest].round(6).tolist(),
            "roll_radius_mm": round(radius * 1000.0, 3),
            "roll_samples": int(high - low + 1),
            "roll_width_mm": round((high - low + 1) * spacing * 1000.0, 2),
            "closed_section": closed,
            "gap_to_the_guide_mm": section["gap_to_the_guide_mm"]}
