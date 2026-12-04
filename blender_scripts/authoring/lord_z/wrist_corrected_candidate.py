"""STEP 4 -- the corrected candidate. Route A: the wrap is a GARMENT.

Gary's VISUAL RULING of 2026-09-24 chose Route A: the pale band between
bracer and hand is authored as an intentional fabric wrap, because the
bound rank-1 target visibly contains one on both arms. The ruling is
equally explicit that this is NOT authorisation to keep the current
defective band, and this stage keeps none of it.

WHAT IT COMBINES, all three proven separately first:

  STEP 1 (material) -- `AF_EXTRA_BAND_*` and the empty slot go; the body
  material is DERIVED by proximal adjacency, never named.
  STEP 2 (geometry) -- a swept profile on a CENTRELINE through measured
  section centroids, never the bone chord, carrying the bound ring's own
  r(theta) so its ellipticity survives.
  STEP 3 (the finding) -- 1,040 faces at zero UV area, all sampling one
  texel whose metallic is 0.9961. They are authored here.

THE LAYOUT IS AN INPUT, AND IT IS NOT A TARGET MEASUREMENT. This file
used to size the wrap from a "target ratio" wrap / limb thickness and
then check the midpoint it had just applied against the same range.
Both halves are WITHDRAWN (`docs/r14/evidence/phase-2/
WRIST-RECONSTRUCTION-PLAN.md` section 0, and
`WRIST-PLAN-SUPERSESSION-2026-09-24.md`): the ratio came from row scans
on arms at -46.3 / +45.4 deg, inflated x1.45, and a check derived from
its own inputs validates nothing. The same section withdraws the
"purple wrist ~3 px" colour row, which clipped the hand. So the wrap
length per side now arrives in `job["wrap_layout"]` WITH ITS OWN
PROVENANCE TAG -- in practice DECLARED, a clay proposal judged jointly
with cuff placement, flare and gap beside the final target -- and a job
without one is REFUSED as UNMEASURED rather than defaulted.

TWO DEDICATED MATERIALS, AND WHY. The wrap gets `af_wrist_wrap`. The
purple wrist gets `af_wrist_skin` rather than the body atlas, because
there is no non-overlapping purple region of `af_atlas_after` to map
into: the band's only body-material neighbours are the DARK bracer, and
the ruling forbids UV overlap and spill. Its albedo is sampled from the
body atlas's own purple skin so it matches the body exactly rather than
matching a render, and the wrap's albedo carries the TARGET's measured
wrap-to-skin colour relationship applied to that same sampled skin. A
later bake can merge both into the atlas; nothing here forecloses it,
and the P-8k hands are not rebaked.

THE ENVELOPE GATE REPLACES THE OLD RADIUS GATE RATHER THAN LOOSENING
IT. Every radius here is about ITS OWN SECTION'S CENTROID. The old gate
compared a limb-axis radius against a ring-centroid radius -- two
different quantities, 14.601 mm apart on the Left -- and the ruling
requires the replacement to be a piecewise per-station envelope through
four measured anchors, with a tolerance derived from mesh resolution
rather than chosen to let this candidate pass.
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import wrist_material_diagnostic as MD

SIDES = ("Left", "Right")
INTERFACE_REL = "contracts/components/lord-z/pre-authoring-geometry.json"
INTERFACE_KEY = {"Left": "wrist-left", "Right": "wrist-right"}
STATION_T = {"Left": 0.7375, "Right": 0.779167}
HAND_MATERIALS = ("Material_0", "Material_0.001")

#: Evaluated by the review packet, not by the mesh writer -- they
#: are statements about boards and human verdicts.
PACKET_GATES = ("matched_close_camera_target_comparison_is_present",
                "a_distant_match_cannot_approve_a_failed_closeup")

WRAP_MATERIAL = "af_wrist_wrap"
SKIN_MATERIAL = "af_wrist_skin"

#: THE WRAP RATIO AND THE GAP RATIO THAT USED TO LIVE HERE ARE
#: WITHDRAWN, not moved. See the module docstring and
#: `factory.qa.wrist_measurement.WITHDRAWN`. Nothing in this file may
#: size a wrist region from a target ratio; the layout is a job input
#: carrying its own provenance tag (`wrap_layout`).

#: The target's wrap-to-skin colour relationship, per linear channel.
#: PROVENANCE: DECLARED. It was read from the target's pale run against
#: its forearm purple by an instrument this file cannot re-run, and the
#: withdrawn colour-row instrument worked on the same image, so it is
#: carried as an asserted appearance input -- never as a measurement --
#: and appearance is judged in neutral clay and textured beside the
#: target, not by this number.
TARGET_WRAP_OVER_SKIN = (1.6501, 1.9942, 0.8427)
TARGET_WRAP_OVER_SKIN_PROVENANCE = {
    "tag": "DECLARED",
    "why": ("read from the target image by an instrument this writer "
            "cannot re-run; an appearance input, not a measurement")}

#: A cross-section fitted from too few vertices is not a section.
#: The Right proximal anchor was fitted from 11 and manufactured a
#: breach at s = -38 in geometry nothing had touched.
ANCHOR_MIN_VERTS = 40

#: ONE tolerance for the border cut and for every classification that
#: reads what it made. A bisect at 1e-7 classified at 1e-9 once left
#: `on_plane` empty and produced a 401 mm jagged seam with no refusals.
CUT_EPS = 1e-6

SLIVER_ASPECT = 8.0
SLIVER_AREA_M2 = 2e-8
CEILING = 70000


def wrap_layout(job: dict) -> dict:
    """The wrap length per side, WITH its provenance, or a refusal.

    No default. A missing layout used to be impossible because the
    withdrawn target ratio filled it in; now a missing layout is
    UNMEASURED and the writer refuses before opening Blender. A layout
    may claim OBSERVED or INFERRED only with the fields those tags
    require (`factory.qa.wrist_measurement.tag_problem`).
    """
    from factory.qa import wrist_measurement as WM
    spec = job.get("wrap_layout")
    if not isinstance(spec, dict):
        raise common.JobError(
            "wrap layout UNMEASURED: no job['wrap_layout']. The target "
            "wrap ratio was WITHDRAWN (row scans on arms at -46.3/+45.4 "
            "deg) and nothing replaces it by default; supply "
            "wrap_length_mm per side with a provenance tag")
    lengths = spec.get("wrap_length_mm") or {}
    bad = [s for s in SIDES
           if not isinstance(lengths.get(s), (int, float))
           or not float(lengths[s]) > 0.0]
    if bad:
        raise common.JobError(
            "wrap layout UNMEASURED for %s: wrap_length_mm must be a "
            "positive number per side" % bad)
    prov = dict(spec.get("provenance") or {})
    tag = prov.get("tag")
    if tag not in (WM.OBSERVED, WM.INFERRED, WM.DECLARED):
        raise common.JobError(
            "wrap layout carries no usable provenance tag (%r)" % tag)
    if tag == WM.DECLARED and not prov.get("why"):
        raise common.JobError("a DECLARED wrap layout must say why")
    if tag in (WM.OBSERVED, WM.INFERRED):
        problem = WM.tag_problem("wrap_length_mm",
                                 {"wrap_length_mm": prov})
        if problem is not None:
            raise common.JobError("wrap layout provenance refused: %s"
                                  % problem[1])
    return {"wrap_length_mm": {s: float(lengths[s]) for s in SIDES},
            "provenance": prov}


def _rest(rig):
    for pb in rig.pose.bones:
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)


def _world_points(obj) -> np.ndarray:
    me = obj.data
    co = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    M = np.array(obj.matrix_world, dtype=np.float64)
    return co @ M[:3, :3].T + M[:3, 3]


def _frame(axis):
    axis = axis / np.linalg.norm(axis)
    seed = np.array([0.0, 0.0, 1.0])
    if abs(float(seed @ axis)) > 0.9:
        seed = np.array([0.0, 1.0, 0.0])
    u = seed - axis * float(seed @ axis)
    u /= np.linalg.norm(u)
    return u, np.cross(axis, u)


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _uv_area(me, uvl, face) -> float:
    uvs = np.array([uvl.data[li].uv for li in face.loop_indices],
                   dtype=np.float64)
    x, y = uvs[:, 0], uvs[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1))
                           - np.dot(y, np.roll(x, -1))))


def _degenerate_faces(me, uvl):
    return {p.index for p in me.polygons if _uv_area(me, uvl, p) < 1e-9}


def _periodic(theta, r):
    order = np.argsort(theta)
    theta, r = np.asarray(theta)[order], np.asarray(r)[order]
    tw = np.concatenate([theta - 2 * np.pi, theta, theta + 2 * np.pi])
    rw = np.concatenate([r, r, r])
    return lambda q: np.interp(q, tw, rw)


def _ring_function(ring_pts, centre, axis, u, v):
    d = ring_pts - centre
    radial = d - np.outer(d @ axis, axis)
    theta = np.arctan2(radial @ v, radial @ u)
    r = np.linalg.norm(radial, axis=1)
    return _periodic(theta, r), float(r.mean()), float(r.max())


def _section(points, sel, station, axis, at_mm, band_mm=6.0):
    """Centre and radial statistics of one cross-section.

    ABOUT ITS OWN CENTRE, which is the convention the contract's
    radius_max_m uses and the one the replaced gate did not.

    BUT THE CENTRE IS FITTED, NOT AVERAGED. A vertex mean is pulled by
    vertex density, and on this mesh that is severe: measured on the
    refused candidate, the mean-centre wandered from 0.96 mm to 49.39 mm
    off the limb axis between ADJACENT 2 mm stations, which manufactured
    8-12 mm "bulges" at s = +9..+13 out of nothing but where the
    triangles happened to be. A tube's centre is the one that minimises
    radius variance, so it is obtained by a least-squares circle fit in
    the section plane (Kasa), with the mean kept as the fallback when
    the fit is ill-conditioned and BOTH reported so the difference stays
    visible. Same class as a mixed-pose centroid not being a joint.
    """
    d = points - station
    s = (d @ axis) * 1000.0
    near = sel & (np.abs(s - at_mm) <= band_mm)
    n = int(near.sum())
    if n < 8:
        return None
    P = points[near]
    mean_c = P.mean(axis=0)
    u, v = _frame(axis)
    dm = P - mean_c
    x = dm @ u
    y = dm @ v
    centre, fitted = mean_c, False
    try:
        A = np.column_stack([2.0 * x, 2.0 * y, np.ones(len(x))])
        b = x ** 2 + y ** 2
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        if np.all(np.isfinite(sol[:2])):
            span = float(max(np.ptp(x), np.ptp(y)))
            if abs(sol[0]) < span and abs(sol[1]) < span:
                centre = mean_c + sol[0] * u + sol[1] * v
                fitted = True
    except np.linalg.LinAlgError:
        pass
    dc = P - centre
    radial = dc - np.outer(dc @ axis, axis)
    r = np.linalg.norm(radial, axis=1)
    return {"centroid": centre, "mean_centroid": mean_c, "fitted": fitted,
            "fit_shift_mm": float(np.linalg.norm(centre - mean_c)) * 1000.0,
            "n": n, "r_mean": float(r.mean()), "r_max": float(r.max())}


def _section_radius_function(points, sel, station, centre, axis, u, v,
                             at_mm, band_mm=6.0):
    d = points - station
    s = (d @ axis) * 1000.0
    near = sel & (np.abs(s - at_mm) <= band_mm)
    if int(near.sum()) < 8:
        return None
    dc = points[near] - centre
    radial = dc - np.outer(dc @ axis, axis)
    theta = np.arctan2(radial @ v, radial @ u)
    r = np.linalg.norm(radial, axis=1)
    nb = 24
    idx = np.clip(((theta + np.pi) / (2 * np.pi) * nb).astype(int), 0, nb - 1)
    centres, values = [], []
    for b in range(nb):
        m = idx == b
        if not m.any():
            continue
        centres.append(-np.pi + (b + 0.5) * 2 * np.pi / nb)
        values.append(float(np.median(r[m])))
    if len(centres) < 6:
        return None
    return _periodic(np.asarray(centres), np.asarray(values))


def _sliver_indices(bm, s_of_face, lo, hi):
    out = []
    for face in bm.faces:
        s = s_of_face.get(face.index)
        if s is None or not (lo - 8.0 <= s <= hi + 8.0):
            continue
        lengths = sorted(e.calc_length() for e in face.edges)
        if lengths[0] <= 1e-12:
            out.append(face.index)
            continue
        if (lengths[-1] / lengths[0] >= SLIVER_ASPECT
                or face.calc_area() < SLIVER_AREA_M2):
            out.append(face.index)
    return out


def _topology(bm):
    seen, shells = set(), 0
    for face in bm.faces:
        if face.index in seen:
            continue
        shells += 1
        stack = [face]
        seen.add(face.index)
        while stack:
            f = stack.pop()
            for edge in f.edges:
                for nb in edge.link_faces:
                    if nb.index not in seen:
                        seen.add(nb.index)
                        stack.append(nb)
    return {"components": shells,
            "boundary_edges": sum(1 for e in bm.edges
                                  if len(e.link_faces) == 1),
            "non_manifold_edges": sum(1 for e in bm.edges
                                      if len(e.link_faces) > 2),
            "non_manifold_verts": sum(1 for v in bm.verts
                                      if not v.is_manifold)}


def _triangles(obj):
    me = obj.data
    me.calc_loop_triangles()
    return np.array([list(t.vertices) for t in me.loop_triangles],
                    dtype=np.int64)


def _crossing_keys(points, tris):
    """Keyed by POSITION, so a topology change cannot fake a difference."""
    from mathutils.bvhtree import BVHTree
    tree = BVHTree.FromPolygons([tuple(p) for p in points],
                                [tuple(t) for t in tris.tolist()],
                                all_triangles=True, epsilon=0.0)
    centroids = points[tris].mean(axis=1)
    out = set()
    for a, b in tree.overlap(tree):
        if a == b:
            continue
        out.add(tuple(sorted((tuple(np.round(centroids[a], 4)),
                              tuple(np.round(centroids[b], 4))))))
    return out


def _flat_material(name, linear_rgb, *, roughness=0.78):
    """A matte, NON-METALLIC material. Metallic 0.0 is the point: the
    defect being corrected is 39,165 mm2 sampling a texel at 0.9961."""
    import bpy
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*linear_rgb, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = roughness
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(bsdf.outputs[0], out.inputs[0])
    return mat


def _sample_skin_albedo(obj, me, uvl, body_material):
    """The body's OWN purple skin albedo, from its own atlas.

    Matching a render would match the lighting; this matches the avatar.
    Faces with degenerate UVs are excluded, because a collapsed face
    reports one texel however many of them there are.
    """
    image = MD._base_colour_image(body_material)
    if image is None:
        return None, {"UNMEASURED": "the body material has no base colour image"}
    w, h = image.size
    px = np.array(image.pixels[:], dtype=np.float32).reshape(h, w, 4)
    slots = [s.material.name if s.material else None
             for s in obj.material_slots]
    want = body_material.name
    samples = []
    for poly in me.polygons:
        if slots[poly.material_index] != want:
            continue
        if _uv_area(me, uvl, poly) < 1e-9:
            continue
        uvs = np.array([uvl.data[li].uv for li in poly.loop_indices],
                       dtype=np.float64)
        u, v = uvs.mean(axis=0)
        x = int(np.clip(u, 0.0, 0.999999) * (w - 1))
        y = int(np.clip(v, 0.0, 0.999999) * (h - 1))
        rgb = px[y, x, :3]
        if MD._classify(rgb) == "purple-skin":
            samples.append(rgb)
    if len(samples) < 200:
        return None, {"UNMEASURED": "too few purple-skin faces: %d"
                      % len(samples)}
    arr = np.array(samples, dtype=np.float64)
    med = np.median(arr, axis=0)
    return tuple(float(x) for x in med), {
        "faces_sampled": len(samples),
        "median_linear_rgb": [round(float(x), 5) for x in med],
        "image": image.name,
        "note": ("sampled from the body's own atlas, excluding degenerate "
                 "UV faces, so it matches the avatar rather than a render")}


def run_corrected_candidate(job: dict) -> dict:
    import bpy
    import bmesh
    common.transaction_owner("lord_z wrist corrected candidate")

    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "stage-wrist-corrected"
    out_dir.mkdir(parents=True, exist_ok=True)
    timeline, refusals = [], []

    def mark(what):
        timeline.append({"t_s": round(time.time() - started, 1),
                         "step": what})

    repo_root = Path(job.get("repo_root") or ".")
    subject = Path(job["subject"]["path"])
    subject_sha, _ = common.sha256_file(subject)
    if job["subject"].get("sha256") and job["subject"]["sha256"] != subject_sha:
        raise common.JobError(
            "the subject is not the declared candidate: %s" % subject_sha)
    # BEFORE Blender opens anything: no layout is UNMEASURED, not a default
    layout = wrap_layout(job)
    geo = json.loads((repo_root / INTERFACE_REL).read_text(encoding="utf-8"))
    interfaces = geo["interfaces"]

    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    obj = bpy.data.objects["af_candidate"]
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    _rest(rig)
    bpy.context.view_layer.update()
    me = obj.data
    uvl = me.uv_layers.active
    if uvl is None:
        raise common.JobError("the candidate has no active UV layer")
    mark("opened: %d polygons" % len(me.polygons))

    base_tris = _triangles(obj)
    base_pts = _world_points(obj)
    bm0 = bmesh.new()
    bm0.from_mesh(me)
    bm0.verts.ensure_lookup_table()
    bm0.edges.ensure_lookup_table()
    bm0.faces.ensure_lookup_table()
    base_topo = _topology(bm0)
    bm0.free()
    base_keys = _crossing_keys(base_pts, base_tris)
    ledger = {"base": {"triangles": int(len(base_tris)),
                       "topology": base_topo,
                       "self_intersections": len(base_keys)},
              "wrap_layout": layout}

    # ---- the band, by MEASUREMENT: the faces with no UVs at all ------
    band_faces = _degenerate_faces(me, uvl)
    ledger["band"] = {"faces": len(band_faces),
                      "defined_by": ("zero UV area -- the constructed band, "
                                     "measured rather than named by a station "
                                     "window")}
    mark("band located by zero UV area: %d faces" % len(band_faces))
    # The zero-UV faces LOCATE the wrist window; they are not the whole
    # of it. A first build froze every vertex touching a non-band face
    # and left 6 Left / 5 Right envelope breaches at s = +10..+28 --
    # measured afterwards, nearly every breaching vertex touched BOTH
    # the wrap and the body material, i.e. they were the frozen seam
    # itself. The constructed band is INTERLEAVED with body-atlas faces
    # through that range, and those are what bulge. So the authorised
    # window is the band's STATION EXTENT, and everything in it that is
    # not the P-8k hand is in scope -- which is what the ruling says:
    # the hands are preserved and everything OUTSIDE the wrist/bracer
    # neighbourhood is frozen.

    # ---------------- PHASE 1: material (STEP 1) ----------------------
    before_slots = [s.material.name if s.material else None
                    for s in obj.material_slots]
    before_names = MD._face_material_names(obj)
    before_counts = Counter(before_names)
    empty_slots = [i for i, n in enumerate(before_slots) if n is None]
    debug_owned = {n: c for n, c in before_counts.items()
                   if n and MD._is_debug(n)}

    M = np.array(obj.matrix_world, dtype=np.float64)
    A = np.array(rig.matrix_world, dtype=np.float64)
    centres = np.array([list(p.center) for p in me.polygons], dtype=np.float64)
    centres_w = centres @ M[:3, :3].T + M[:3, 3]

    stations, face_s_side = {}, {}
    for side in SIDES:
        lo_b = rig.data.bones[side + "LowerArm"]
        hb = rig.data.bones[side + "Hand"]
        lo_h = (np.array(lo_b.head_local, dtype=np.float64)
                @ A[:3, :3].T + A[:3, 3])
        hd_h = (np.array(hb.head_local, dtype=np.float64)
                @ A[:3, :3].T + A[:3, 3])
        chord = hd_h - lo_h
        axis = chord / float(np.linalg.norm(chord))
        station = lo_h + chord * STATION_T[side]
        ring = np.asarray(
            interfaces[INTERFACE_KEY[side]]
            ["reconciled_into_candidate_frame"]["ordered_points_m"],
            dtype=np.float64)
        u, v = _frame(axis)
        ring_centre = ring.mean(axis=0)
        r_ring, ring_mean, ring_max = _ring_function(
            ring, ring_centre, axis, u, v)
        sgn = 1.0 if side == "Left" else -1.0
        stations[side] = {
            "station": station, "axis": axis, "u": u, "v": v, "sgn": sgn,
            "hand_x": abs(hd_h[0]), "ring_centre": ring_centre,
            "r_ring": r_ring, "ring_mean": ring_mean, "ring_max": ring_max,
            "limb_thickness_mm": ring_mean * 2000.0}
        s_all = (centres_w - station) @ axis
        face_s_side[side] = {
            i: float(s_all[i]) * 1000.0 for i in range(len(me.polygons))
            if sgn * centres_w[i, 0] > abs(hd_h[0]) * 0.55}

    band_by_side = {side: {f for f in band_faces if f in face_s_side[side]}
                    for side in SIDES}
    body_choice = {}
    for side in SIDES:
        debug = {i for i, n in enumerate(before_names)
                 if n == "AF_EXTRA_BAND_%s" % side}
        if not debug:
            body_choice[side] = {"material": None,
                                 "evidence": {"why": "no debug band faces"}}
            continue
        name, evidence = MD._proximal_neighbour_material(
            obj, debug, None, None, face_s_side[side])
        body_choice[side] = {"material": name, "evidence": evidence}
        if name is None or MD._is_debug(name):
            refusals.append("%s: cannot derive a body material: %s"
                            % (side, evidence))
    if refusals:
        return _refuse(job, out_dir, operation, subject, subject_sha,
                       refusals, timeline, started, ledger)

    slot_of = {n: i for i, n in enumerate(before_slots) if n}
    expected = list(before_names)
    restored = 0
    for side in SIDES:
        target = body_choice[side]["material"]
        for i, n in enumerate(before_names):
            if n == "AF_EXTRA_BAND_%s" % side:
                me.polygons[i].material_index = slot_of[target]
                expected[i] = target
                restored += 1
    after_idx = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("material_index", after_idx)
    used = set(int(i) for i in after_idx)
    drop = sorted({i for i, n in enumerate(before_slots)
                   if n is None or (MD._is_debug(n) and i not in used)},
                  reverse=True)
    # POP FIRST, THEN ASSIGN -- `materials.pop()` renumbers surviving
    # faces itself, and computing indices before popping shifts them a
    # second time. Measured once as 3,659 wrong faces.
    for i in drop:
        obj.data.materials.pop(index=i)
    survivors = [s.material.name if s.material else None
                 for s in obj.material_slots]
    new_slot_of = {n: i for i, n in enumerate(survivors) if n}
    for poly in me.polygons:
        poly.material_index = new_slot_of[expected[poly.index]]
    ledger["phase1_material"] = {
        "debug_owned_before": debug_owned, "empty_slots_before": empty_slots,
        "faces_restored_to_body": restored, "dropped_slots": drop,
        "body_material": {s: body_choice[s]["material"] for s in SIDES},
        "body_material_evidence": {s: body_choice[s]["evidence"]
                                   for s in SIDES},
        "slots_after": survivors}
    mark("phase 1: %d faces restored, slots %s -> %s"
         % (restored, len(before_slots), len(survivors)))

    # ---------------- PHASE 2: geometry envelope ----------------------
    # The window, per side, from the band's own measured station extent.
    window_mm = {}
    for side in SIDES:
        ss = [face_s_side[side][f] for f in band_by_side[side]]
        window_mm[side] = (min(ss), max(ss)) if ss else None

    names_now = MD._face_material_names(obj)
    hand_verts = set()
    for poly in me.polygons:
        if names_now[poly.index] in HAND_MATERIALS:
            hand_verts.update(poly.vertices)

    def in_window(side, vi, pts_w):
        st = stations[side]
        if st["sgn"] * pts_w[vi, 0] <= st["hand_x"] * 0.55:
            return False
        w = window_mm[side]
        if w is None:
            return False
        s = float((pts_w[vi] - st["station"]) @ st["axis"]) * 1000.0
        return w[0] <= s <= w[1]

    pts_probe = _world_points(obj)
    writable = set()
    for side in SIDES:
        for vi in range(len(me.vertices)):
            if vi in hand_verts:
                continue
            if in_window(side, vi, pts_probe):
                writable.add(vi)
    ledger["freeze"] = {
        "window_mm": {s: [round(x, 3) for x in window_mm[s]]
                      if window_mm[s] else None for s in SIDES},
        "writable": len(writable),
        "frozen_because_hand": len(hand_verts),
        "rule": ("writable = inside the authorised wrist window AND not "
                 "touching any P-8k hand face. Everything outside the "
                 "window is frozen, and the hand, its digits and its claws "
                 "are frozen absolutely."),
        "why_not_the_band_alone": (
            "freezing every vertex that touched a non-band face left the "
            "bulge untouched: the band is interleaved with body-atlas faces "
            "through s = +10..+28 and the breaching vertices were the seam "
            "between them.")}

    verts_local = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", verts_local)
    verts_local = verts_local.reshape(-1, 3)
    Minv = np.linalg.inv(M)
    pts = _world_points(obj)
    pre_reshape_local = np.array(verts_local, copy=True)

    geom = {}
    for side in SIDES:
        st = stations[side]
        station, axis, u, v = st["station"], st["axis"], st["u"], st["v"]
        mine = st["sgn"] * pts[:, 0] > st["hand_x"] * 0.55
        d = pts - station
        s_mm = (d @ axis) * 1000.0
        side_writable = [i for i in writable if mine[i]]
        if not side_writable or window_mm[side] is None:
            geom[side] = {"UNMEASURED": "no writable vertex on this side"}
            continue
        lo_w, hi_w = window_mm[side]

        c_lo = _section(pts, mine, station, axis, lo_w - 4.0)
        c_hi = _section(pts, mine, station, axis, hi_w + 4.0)
        if c_lo is None or c_hi is None:
            refusals.append("%s: cannot sample a frozen boundary section"
                            % side)
            continue
        f_lo = _section_radius_function(pts, mine, station,
                                        c_lo["centroid"], axis, u, v,
                                        lo_w - 4.0)
        f_hi = _section_radius_function(pts, mine, station,
                                        c_hi["centroid"], axis, u, v,
                                        hi_w + 4.0)
        if f_lo is None or f_hi is None:
            refusals.append("%s: cannot fit a frozen boundary profile" % side)
            continue
        ring_centre = st["ring_centre"]

        def centre_at(s, _lo=lo_w, _hi=hi_w, _cl=c_lo["centroid"],
                      _ch=c_hi["centroid"], _rc=ring_centre,
                      _st=station, _ax=axis):
            if s <= 0.0:
                t = _smoothstep((s - _lo) / max(0.0 - _lo, 1e-6))
                base = _cl * (1.0 - t) + _rc * t
            else:
                t = _smoothstep(s / max(_hi, 1e-6))
                base = _rc * (1.0 - t) + _ch * t
            off = base - _st
            return _st + (off - (off @ _ax) * _ax)

        before_r, after_r = [], []
        new_pts = np.array(pts, copy=True)
        for i in side_writable:
            s = float(s_mm[i])
            c = centre_at(s)
            along = float((pts[i] - c) @ axis)
            radial = (pts[i] - c) - along * axis
            r_now = float(np.linalg.norm(radial))
            if r_now < 1e-9:
                continue
            th = float(np.arctan2(radial @ v, radial @ u))
            r_w = float(st["r_ring"](th))
            if s <= 0.0:
                t = _smoothstep((s - lo_w) / max(0.0 - lo_w, 1e-6))
                r_t = float(f_lo(th)) * (1.0 - t) + r_w * t
            else:
                t = _smoothstep(s / max(hi_w, 1e-6))
                r_t = r_w * (1.0 - t) + float(f_hi(th)) * t
            before_r.append(r_now)
            after_r.append(r_t)
            new_pts[i] = c + along * axis + (radial / r_now) * r_t
        local = (new_pts - M[:3, 3]) @ Minv[:3, :3].T
        for i in side_writable:
            verts_local[i] = local[i]
        geom[side] = {
            "band_s_mm": [round(lo_w, 3), round(hi_w, 3)],
            "writable": len(side_writable),
            "max_radius_mm": {
                "before": round(float(np.max(before_r)) * 1000, 4),
                "after": round(float(np.max(after_r)) * 1000, 4)},
            "bound_ring_max_mm": round(st["ring_max"] * 1000, 4),
            "measured_about": "each section's own centroid, on a centreline"}
    if refusals:
        return _refuse(job, out_dir, operation, subject, subject_sha,
                       refusals, timeline, started, ledger)
    me.vertices.foreach_set("co", verts_local.reshape(-1))
    me.update()

    # ---- RELAX ANY CROSSING THE CORRECTION ITSELF INTRODUCED --------
    # A vertex that cannot take the full correction without its own
    # neighbourhood folding is walked BACK toward where it started, in
    # quarter steps, until the crossing clears. The residual is
    # reported: "this vertex kept 25% of its old position" is a fact
    # about the surface, and silently leaving two intersections in a
    # candidate is not.
    relax = {"introduced_before": 0, "introduced_after": 0, "steps": []}
    tris_now = _triangles(obj)
    keys_now = _crossing_keys(_world_points(obj), tris_now)
    introduced = keys_now - base_keys
    relax["introduced_before"] = len(introduced)
    if introduced:
        writable_sorted = sorted(writable)
        for frac in (0.75, 0.5, 0.25, 0.0):
            pts_w = _world_points(obj)
            involved = set()
            for ka, kb in introduced:
                for centre in (np.array(ka), np.array(kb)):
                    dist = np.linalg.norm(pts_w[writable_sorted] - centre,
                                          axis=1)
                    near = np.argsort(dist)[:6]
                    involved.update(int(writable_sorted[i]) for i in near)
            if not involved:
                break
            for vi in involved:
                verts_local[vi] = (frac * verts_local[vi]
                                   + (1.0 - frac) * pre_reshape_local[vi])
            me.vertices.foreach_set("co", verts_local.reshape(-1))
            me.update()
            tris_now = _triangles(obj)
            introduced = _crossing_keys(_world_points(obj),
                                        tris_now) - base_keys
            relax["steps"].append({"kept_fraction_of_correction": frac,
                                   "vertices_relaxed": len(involved),
                                   "introduced_after": len(introduced)})
            if not introduced:
                break
    relax["introduced_after"] = len(introduced)
    relax["locations"] = [
        {"a_m": [round(float(x), 5) for x in ka],
         "b_m": [round(float(x), 5) for x in kb]}
        for ka, kb in sorted(introduced)][:8]
    ledger["phase2_relaxation"] = relax
    mark("relaxation: %d introduced -> %d"
         % (relax["introduced_before"], relax["introduced_after"]))
    ledger["phase2_geometry"] = geom
    mark("phase 2: %s" % {s: geom[s].get("max_radius_mm") for s in SIDES})

    # ---------------- PHASE 3: the cuff and wrap border ---------------
    sliver_rounds = []
    for round_no in range(12):
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        pts_now = _world_points(obj)
        s_of_face, lo_all, hi_all = {}, [], []
        for side in SIDES:
            st = stations[side]
            for face in bm.faces:
                c = np.array(face.calc_center_median())
                cw = c @ M[:3, :3].T + M[:3, 3]
                if st["sgn"] * cw[0] <= st["hand_x"] * 0.55:
                    continue
                s_of_face[face.index] = float(
                    (cw - st["station"]) @ st["axis"]) * 1000.0
            g = geom[side].get("band_s_mm")
            if g:
                lo_all.append(g[0])
                hi_all.append(g[1])
        lo, hi = min(lo_all), max(hi_all)
        found = _sliver_indices(bm, s_of_face, lo, hi)
        if not found:
            bm.free()
            sliver_rounds.append({"round": round_no, "found": 0})
            break
        shortest = [min(e.calc_length() for e in bm.faces[fi].edges)
                    for fi in found]
        dist = float(np.median(shortest)) * 1.05
        edges = {e for fi in found for e in bm.faces[fi].edges
                 if e.calc_length() <= dist}
        # SCOPED. Offering every edge in the mesh at a tolerance derived
        # from the slivers split the body into two components and
        # destroyed 2,462 triangles.
        if not edges:
            bm.free()
            sliver_rounds.append({"round": round_no, "found": len(found),
                                  "offered": 0,
                                  "stopped": "no edge under the tolerance"})
            break
        bmesh.ops.dissolve_degenerate(bm, dist=dist, edges=list(edges))
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.to_mesh(me)
        me.update()
        bm.free()
        sliver_rounds.append({"round": round_no, "found": len(found),
                              "offered": len(edges),
                              "tolerance_mm": round(dist * 1000, 5)})
    ledger["phase3_border"] = {"rounds": sliver_rounds}
    mark("phase 3: %d rounds, last found %s"
         % (len(sliver_rounds), sliver_rounds[-1].get("found")))

    # ---------------- PHASE 3b: clean rings at the wrap borders -------
    #
    # The sliver gate reads zero and the BOARDS still show a sawtooth,
    # because what is left is a MATERIAL boundary, not a geometry one:
    # the wrap ends wherever the triangulation happens to put a face
    # edge, so the bracer's dark faces interleave into the cream as
    # teeth. A count of degenerate faces cannot see that, which is the
    # same lesson as a numeric anatomy PASS not being a visual one.
    #
    # So the border is CUT: a planar ring at each wrap boundary, after
    # which "everything distal of this ring" is an exact statement and
    # the visible edge is a circle. The ruling authorises exactly this
    # -- rebuild the distal border or local cuff structure required to
    # conceal the seam and remove spikes.
    wrap_len_mm = layout["wrap_length_mm"]
    cut_report = {"cuts": [], "triangles_before": int(len(_triangles(obj)))}
    R3 = M[:3, :3]
    Rinv = np.linalg.inv(R3)
    for side in SIDES:
        if window_mm[side] is None:
            continue
        st = stations[side]
        lo_c, hi_c = window_mm[side]
        wrap_end_c = min(lo_c + wrap_len_mm[side], hi_c)
        for label, at in (("wrap_proximal", lo_c), ("wrap_distal",
                                                    wrap_end_c)):
            bm = bmesh.new()
            bm.from_mesh(me)
            bm.verts.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            co_w = np.array([v.co for v in bm.verts],
                            dtype=np.float64) @ R3.T + M[:3, 3]
            s_v = (co_w - st["station"]) @ st["axis"] * 1000.0
            side_ok = st["sgn"] * co_w[:, 0] > st["hand_x"] * 0.55
            near = np.nonzero(side_ok & (np.abs(s_v - at) <= 14.0))[0]
            if len(near) < 12:
                bm.free()
                continue
            vset = {bm.verts[int(i)] for i in near}
            faces = [f for f in bm.faces
                     if any(v in vset for v in f.verts)]
            edges = {e for f in faces for e in f.edges}
            # NAMED `cut_geom`, NOT `geom`. Binding `geom` here shadowed
            # the per-side geometry DICT that `_gates` is handed forty
            # lines later, and the stage died with
            #   TypeError: list indices must be integers or slices, not str
            # at `geom[s]["band_s_mm"]` -- exit 17, no candidate, no
            # receipt, no boards. A local name that collides with a
            # long-lived one is not a style question.
            cut_geom = list(vset) + list(edges) + faces
            p_w = st["station"] + st["axis"] * (at / 1000.0)
            p_l = (p_w - M[:3, 3]) @ Rinv.T
            n_l = R3.T @ st["axis"]
            n_l = n_l / np.linalg.norm(n_l)
            # ONE tolerance for the cut and for everything that reads it
            bmesh.ops.bisect_plane(
                bm, geom=cut_geom, dist=CUT_EPS,
                plane_co=tuple(float(x) for x in p_l),
                plane_no=tuple(float(x) for x in n_l),
                clear_inner=False, clear_outer=False)
            bm.verts.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            bm.to_mesh(me)
            me.update()
            bm.free()
            cut_report["cuts"].append(
                {"side": side, "border": label, "s_mm": round(at, 3),
                 "candidate_verts": int(len(near)),
                 "triangles_after": int(len(_triangles(obj)))})
    cut_report["triangles_after"] = int(len(_triangles(obj)))
    cut_report["cost"] = (cut_report["triangles_after"]
                          - cut_report["triangles_before"])
    cut_report["why"] = (
        "a material boundary that follows the triangulation renders as a "
        "sawtooth however few slivers the mesh has; a planar ring renders "
        "as a circle")
    ledger["phase3b_border_rings"] = cut_report
    mark("phase 3b: %d cuts, %+d triangles"
         % (len(cut_report["cuts"]), cut_report["cost"]))

    # ---------------- PHASE 4: wrap and wrist regions -----------------
    uvl = me.uv_layers.active
    band_faces = _degenerate_faces(me, uvl)
    for side in SIDES:
        st = stations[side]
        centres = np.array([list(p.center) for p in me.polygons],
                           dtype=np.float64)
        cw = centres @ M[:3, :3].T + M[:3, 3]
        face_s_side[side] = {
            i: float((cw[i] - st["station"]) @ st["axis"]) * 1000.0
            for i in range(len(me.polygons))
            if st["sgn"] * cw[i, 0] > st["hand_x"] * 0.55}

    regions = {}
    wrap_faces, skin_faces = set(), set()
    names_now = MD._face_material_names(obj)
    for side in SIDES:
        st = stations[side]
        if window_mm[side] is None:
            regions[side] = {"UNMEASURED": "no window on this side"}
            continue
        lo, hi = window_mm[side]
        # EVERY face in the window that is not the P-8k hand, not only
        # the ones that happened to have no UVs. A garment with body
        # atlas interleaved through it is not "cleanly bounded".
        mine = {f for f, s in face_s_side[side].items()
                if lo <= s <= hi and names_now[f] not in HAND_MATERIALS}
        if not mine:
            regions[side] = {"UNMEASURED": "no window face on this side"}
            continue
        ss = {f: face_s_side[side][f] for f in mine}
        thickness_mm = st["limb_thickness_mm"]
        wrap_len = wrap_len_mm[side]
        wrap_end = lo + wrap_len
        if wrap_end > hi:
            wrap_end = hi
        for f, s in ss.items():
            (wrap_faces if s <= wrap_end else skin_faces).add(f)
        regions[side] = {
            "band_s_mm": [round(lo, 3), round(hi, 3)],
            "band_length_mm": round(hi - lo, 3),
            "limb_thickness_mm": round(thickness_mm, 3),
            "limb_thickness_is": ("2 x the bound ring's MEAN radius over "
                                  "angles about the ring's vertex mean"),
            "wrap_length_requested_mm": round(wrap_len, 3),
            "wrap_length_provenance": layout["provenance"],
            "wrap_end_s_mm": round(wrap_end, 3),
            "wrap_length_mm": round(wrap_end - lo, 3),
            "wrap_over_limb_thickness": round(
                (wrap_end - lo) / thickness_mm, 4),
            "purple_wrist_length_mm": round(hi - wrap_end, 3),
            "band_over_limb_thickness_before": round(
                (hi - lo) / thickness_mm, 4),
            "wrap_faces": sum(1 for f, s in ss.items() if s <= wrap_end),
            "skin_faces": sum(1 for f, s in ss.items() if s > wrap_end)}
    ledger["phase4_regions"] = regions
    mark("phase 4: wrap length %s"
         % {s: regions[s].get("wrap_length_mm") for s in SIDES})

    # ---------------- PHASE 5: materials and UVs ----------------------
    body_name = body_choice["Left"]["material"]
    body_material = bpy.data.materials.get(body_name)
    skin_rgb, skin_evidence = _sample_skin_albedo(obj, me, uvl, body_material)
    if skin_rgb is None:
        refusals.append("cannot sample the body skin albedo: %s"
                        % skin_evidence)
        return _refuse(job, out_dir, operation, subject, subject_sha,
                       refusals, timeline, started, ledger)
    wrap_rgb = tuple(min(1.0, skin_rgb[i] * TARGET_WRAP_OVER_SKIN[i])
                     for i in range(3))
    wrap_mat = _flat_material(WRAP_MATERIAL, wrap_rgb, roughness=0.82)
    skin_mat = _flat_material(SKIN_MATERIAL, skin_rgb, roughness=0.62)
    obj.data.materials.append(wrap_mat)
    obj.data.materials.append(skin_mat)
    slots = [s.material.name if s.material else None
             for s in obj.material_slots]
    wrap_slot = slots.index(WRAP_MATERIAL)
    skin_slot = slots.index(SKIN_MATERIAL)
    for f in wrap_faces:
        me.polygons[f].material_index = wrap_slot
    for f in skin_faces:
        me.polygons[f].material_index = skin_slot

    # cylindrical authoring, per region, in its own 0-1 space
    authored = {}
    for label, faces in (("wrap", wrap_faces), ("skin", skin_faces)):
        if not faces:
            authored[label] = {"faces": 0}
            continue
        pts_now = _world_points(obj)
        count = 0
        spans = []
        for side in SIDES:
            st = stations[side]
            mine = [f for f in faces if f in face_s_side[side]]
            if not mine:
                continue
            ss = [face_s_side[side][f] for f in mine]
            s0, s1 = min(ss), max(ss)
            span = max(s1 - s0, 1e-6)
            spans.append(round(span, 3))
            for f in mine:
                poly = me.polygons[f]
                loops = list(poly.loop_indices)
                world = np.array([pts_now[me.loops[li].vertex_index]
                                  for li in loops], dtype=np.float64)
                rel = world - st["station"]
                along = rel @ st["axis"]
                radial = rel - np.outer(along, st["axis"])
                theta = np.arctan2(radial @ st["v"], radial @ st["u"])
                # per-FACE seam handling: UVs are per-loop, so each face
                # is unwrapped relative to its own mean angle and no face
                # straddles the wrap discontinuity.
                mean = np.arctan2(np.sin(theta).mean(), np.cos(theta).mean())
                adj = mean + np.angle(np.exp(1j * (theta - mean)))
                uu = (adj - mean) / (2 * np.pi) + 0.5 + (mean / (2 * np.pi))
                vv = (along * 1000.0 - s0) / span
                for k, li in enumerate(loops):
                    uvl.data[li].uv = (float(uu[k]), float(vv[k]))
                count += 1
        authored[label] = {"faces": count, "axial_spans_mm": spans,
                           "projection": "cylindrical about the limb axis, "
                                         "per-face seam relief"}
    me.update()

    # A SECOND SWEEP, because the first pass authored by a window that
    # was measured BEFORE the border rebuild moved face centroids. 18
    # faces fell outside it and kept UV (0,0). They are authored into
    # whichever region their station puts them in -- and a hand-material
    # face among them is a REFUSAL, never a silent re-author, because
    # the P-8k hand's UVs are preserved by instruction.
    names_final = MD._face_material_names(obj)
    stragglers = _degenerate_faces(me, uvl)
    straggler_census = []
    swept = 0
    if stragglers:
        pts_now = _world_points(obj)
        centres = np.array([list(p.center) for p in me.polygons],
                           dtype=np.float64) @ M[:3, :3].T + M[:3, 3]
        for f in sorted(stragglers):
            owner = names_final[f]
            placed = None
            for side in SIDES:
                st = stations[side]
                if st["sgn"] * centres[f][0] <= st["hand_x"] * 0.55:
                    continue
                s = float((centres[f] - st["station"]) @ st["axis"]) * 1000.0
                placed = (side, s)
                break
            straggler_census.append(
                {"face": int(f), "material": owner,
                 "side": None if not placed else placed[0],
                 "s_mm": None if not placed else round(placed[1], 3)})
            if owner in HAND_MATERIALS:
                refusals.append(
                    "face %d has no UVs and belongs to the P-8k hand (%s); "
                    "re-authoring it would overwrite preserved hand UVs"
                    % (f, owner))
                continue
            if placed is None:
                continue
            side, s = placed
            reg = regions.get(side) or {}
            end = reg.get("wrap_end_s_mm")
            target = (wrap_slot if (end is not None and s <= end)
                      else skin_slot)
            me.polygons[f].material_index = target
            st = stations[side]
            poly = me.polygons[f]
            loops = list(poly.loop_indices)
            world = np.array([pts_now[me.loops[li].vertex_index]
                              for li in loops], dtype=np.float64)
            rel = world - st["station"]
            along = rel @ st["axis"]
            radial = rel - np.outer(along, st["axis"])
            theta = np.arctan2(radial @ st["v"], radial @ st["u"])
            lo_r, hi_r = reg.get("band_s_mm", [s - 1.0, s + 1.0])
            span = max(hi_r - lo_r, 1e-6)
            for k, li in enumerate(loops):
                uvl.data[li].uv = (float(theta[k] / (2 * np.pi) + 0.5),
                                   float((along[k] * 1000.0 - lo_r) / span))
            swept += 1
        me.update()

    remaining = _degenerate_faces(me, uvl)
    at_origin = 0
    for f in remaining:
        uvs = [tuple(uvl.data[li].uv) for li in me.polygons[f].loop_indices]
        if all(abs(x) < 1e-9 and abs(y) < 1e-9 for x, y in uvs):
            at_origin += 1
    ledger["phase5_materials_and_uv"] = {
        "skin_albedo": skin_evidence,
        "skin_linear_rgb": [round(x, 5) for x in skin_rgb],
        "wrap_linear_rgb": [round(x, 5) for x in wrap_rgb],
        "wrap_over_skin_from_target": list(TARGET_WRAP_OVER_SKIN),
        "wrap_over_skin_provenance": TARGET_WRAP_OVER_SKIN_PROVENANCE,
        "materials_added": [WRAP_MATERIAL, SKIN_MATERIAL],
        "metallic": 0.0,
        "why_dedicated_materials": (
            "there is no non-overlapping purple region of the body atlas to "
            "map into -- the band's only body-material neighbours are the "
            "DARK bracer -- and the ruling forbids UV overlap and spill. "
            "Both albedos descend from the body's own atlas, so a later bake "
            "can merge them. The P-8k hands are NOT rebaked."),
        "authored": authored,
        "second_sweep": {
            "found": len(straggler_census), "authored": swept,
            "why": ("the first pass authored by a window measured BEFORE "
                    "the border rebuild moved face centroids; these fell "
                    "outside it and kept UV (0,0)"),
            "census": straggler_census[:40]},
        "degenerate_uv_faces_remaining": len(remaining),
        "faces_still_at_uv_origin": at_origin}
    mark("phase 5: authored %s; %d degenerate remain"
         % ({k: v["faces"] for k, v in authored.items()}, len(remaining)))

    # ---------------- gates -------------------------------------------
    ledger["gates"] = _gates(obj, me, uvl, bmesh, stations, geom, regions,
                             base_topo, base_keys, wrap_faces, skin_faces,
                             refusals,
                             body_materials=[body_choice[s]["material"]
                                             for s in SIDES
                                             if body_choice[s]["material"]])
    mark("gates measured")

    if refusals:
        diag = out_dir / "REFUSED-corrected-diagnostic.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(diag), copy=True)
        dsha, _ = common.sha256_file(diag)
        ledger["refused_diagnostic"] = {"path": str(diag), "sha256": dsha}
        try:
            ledger["boards"] = _render_boards(job, out_dir, stations,
                                              prefix="REFUSED-corrected")
        except Exception as exc:                       # pragma: no cover
            ledger["boards"] = {"UNRENDERED": str(exc)}
        return _refuse(job, out_dir, operation, subject, subject_sha,
                       refusals, timeline, started, ledger)

    out_blend = out_dir / "candidate.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), copy=True)
    cand_sha, _ = common.sha256_file(out_blend)
    ledger["candidate"] = {"path": str(out_blend), "sha256": cand_sha,
                           "approves": "NOTHING"}
    mark("candidate saved %s" % cand_sha[:12])

    ledger["boards"] = _render_boards(job, out_dir, stations,
                                      prefix="corrected")
    mark("boards rendered: %d" % ledger["boards"].get("count", 0))

    receipt = {
        "schema": "af-lord-z-wrist-corrected-receipt/1",
        "operation_id": operation,
        "verdict": "CORRECTED_CANDIDATE_BUILT",
        "subject": {"path": str(subject), "sha256": subject_sha},
        "ledger": ledger,
        "refusals": [],
        "approves": ("NOTHING. A technical pass is not a visual approval and "
                     "Gary makes the visual ruling on this candidate."),
        "timeline": timeline,
        "seconds": round(time.time() - started, 1),
    }
    MD._write_receipt(job, out_dir, receipt)
    return receipt


#: What this writer can NOT measure, and why. Each becomes an UNMEASURED
#: record in the values it hands the wrist gates -- never a literal.
NOT_MEASURED_HERE = {
    "connector_faces_visible_outside_bracer": (
        "this writer does not identify connector faces or a bracer "
        "surface; it used to pass the literal 0 here, which gate 5 read "
        "as a clean wrist"),
    "bracer_window_s_mm": (
        "no bracer surface is identified; cuff placement is a joint "
        "clay decision (WRIST-PLAN-SUPERSESSION-2026-09-24)"),
    "connector_max_radius_mm": (
        "no connector is identified in this candidate; the band spans "
        "forearm to hand, so its maximum against one ring bound is the "
        "wrong comparison -- the per-station envelope is the gate"),
    "reference_max_radius_mm": (
        "no connector radius is measured here, so no bound is applied"),
    "connector_axial_length_mm": (
        "no connector is identified in this candidate"),
    "reference_axial_bound_mm": (
        "the bracer coverage it would come from is not measured"),
}

#: The wrist-gate keys whose raw value this writer reads off the mesh.
_OBSERVED_KEYS = {
    "material_names": ("slots", "material slot names", "names"),
    "visible_faces_by_material": (
        "faces_by_material",
        "face census by material_index over ALL faces (a superset of the "
        "visible ones; visibility is not ray-tested)", "faces"),
    "visible_faces_without_material": (
        "faces_without_material",
        "faces whose material_index names an empty or missing slot",
        "faces"),
    "empty_material_slots": ("empty_slots", "empty material slots",
                             "slots"),
    "narrow_point_s_mm": (
        "narrow_point_s_mm",
        "_envelope_gate: start of the minimum plateau of the section "
        "MEAN radius about each section's fitted centre, w=5 median",
        "mm along the limb axis from the wrist station"),
    "cuff_border_sliver_faces": (
        "cuff_border_sliver_faces",
        "_sliver_indices inside this side's band window: longest/shortest "
        "edge >= 8 or area < 0.02 mm2", "faces"),
    "degenerate_uv_faces": (
        "degenerate_uv_faces",
        "faces with UV polygon area < 1e-9 anywhere on the mesh", "faces"),
}


def build_wrist_values(side, raw, *, source_sha256):
    """The wrist-gate values document for ONE side, every value tagged.

    `raw` is what the Blender half read off the mesh -- numbers and
    names only. A raw value of None is UNMEASURED with the reason the
    reader gave (`raw["why"][key]`). Everything in NOT_MEASURED_HERE is
    UNMEASURED by construction. The role map is INFERRED from the slot
    names and the body material(s) this run DERIVED by proximal
    adjacency; an unrecognised material is "unknown", never "body".
    """
    from factory.qa import wrist_measurement as WM
    why = dict(raw.get("why") or {})
    frame = "candidate world; %s limb axis from the wrist station" % side
    records = {}
    for key, (field, instrument, units) in _OBSERVED_KEYS.items():
        value = raw.get(field)
        if value is None:
            records[key] = WM.unmeasured(
                why.get(field) or "%s was not measured on %s" % (field,
                                                                 side))
        else:
            records[key] = WM.observed(value, source_sha256=source_sha256,
                                       frame=frame, units=units,
                                       instrument=instrument)
    for key, reason in NOT_MEASURED_HERE.items():
        records[key] = WM.unmeasured(reason)
    slots = [n for n in (raw.get("slots") or []) if n]
    body = list(raw.get("body_materials") or [])
    records["material_roles"] = WM.inferred(
        _roles(slots, body_materials=body),
        inputs=["material_names"],
        how=("factory.qa.wrist_measurement.material_role: explicit body "
             "(derived by proximal adjacency this run: %s), hand %s, wrap "
             "-> bracer, wrist skin -> body; name patterns bracer/cuff/"
             "connector; ANYTHING ELSE -> unknown" % (body,
                                                      list(HAND_MATERIALS))))
    values = WM.assemble(records)
    # the review-packet keys are not this writer's; they are passed empty
    # so the two packet gates report where they belong, and are skipped
    values.update({"close_camera_comparison": {}, "distant_match": None,
                   "closeup_verdicts": []})
    return values


def envelope_verdict(sides, tolerance_mm):
    """PASS only when every side was measured against a tolerance and
    breached nowhere. A missing band, a missing tolerance or a side
    without a breach count is UNMEASURED -- the old gate began
    `pass: True` and only a measured breach could lower it."""
    if not tolerance_mm:
        return "UNMEASURED"
    status = "PASS"
    for side in SIDES:
        row = sides.get(side)
        if not isinstance(row, dict) or "breach_count" not in row:
            return "UNMEASURED"
        if int(row["breach_count"]) > 0:
            status = "FAIL"
    return status


def _mesh_digest(me, uvl):
    """A content hash of exactly what the gates measured: coordinates,
    face corners, material indices and UVs of the in-memory mesh."""
    from factory.qa import wrist_measurement as WM
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    corners = np.empty(len(me.loops), dtype=np.int32)
    me.loops.foreach_get("vertex_index", corners)
    starts = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("loop_start", starts)
    mat = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("material_index", mat)
    uv = np.empty(len(uvl.data) * 2, dtype=np.float32)
    uvl.data.foreach_get("uv", uv)
    return WM.content_digest({"co": co, "corners": corners,
                              "loop_start": starts, "material_index": mat,
                              "uv": uv})


def _row(status, measured, **extra):
    row = {"status": status, "measured": measured,
           "pass": status == "PASS"}
    row.update(extra)
    return row


def _gates(obj, me, uvl, bmesh, stations, geom, regions, base_topo,
           base_keys, wrap_faces, skin_faces, refusals, body_materials=()):
    import numpy as np
    from factory.qa import wristgates as WG

    digest = _mesh_digest(me, uvl)
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    M = np.array(obj.matrix_world, dtype=np.float64)
    s_by_side = {side: {} for side in SIDES}
    for face in bm.faces:
        c = np.array(face.calc_center_median())
        cw = c @ M[:3, :3].T + M[:3, 3]
        for side in SIDES:
            st = stations[side]
            if st["sgn"] * cw[0] <= st["hand_x"] * 0.55:
                continue
            s_by_side[side][face.index] = float(
                (cw - st["station"]) @ st["axis"]) * 1000.0
    # PER SIDE, in that side's own band window. The old census pooled
    # both sides' windows into one [min, max] and reported one number.
    slivers = {}
    for side in SIDES:
        band = (geom.get(side) or {}).get("band_s_mm")
        slivers[side] = (len(_sliver_indices(bm, s_by_side[side],
                                             band[0], band[1]))
                         if band else None)
    topo = _topology(bm)
    # mesh resolution, for the envelope tolerance: never a number chosen
    # to let this candidate pass
    window_verts = {v.index for f in bm.faces
                    if any(f.index in s_by_side[sd] for sd in SIDES)
                    for v in f.verts}
    lengths = [e.calc_length() for e in bm.edges
               if e.verts[0].index in window_verts]
    bm.free()
    median_edge_mm = (float(np.median(lengths)) * 1000.0
                      if lengths else None)

    tris = _triangles(obj)
    keys = _crossing_keys(_world_points(obj), tris)
    introduced = keys - base_keys

    slots = [s.material.name if s.material else None
             for s in obj.material_slots]
    names = MD._face_material_names(obj)
    counts = Counter(n for n in names if n)
    degenerate = len(_degenerate_faces(me, uvl))

    envelope = _envelope_gate(obj, stations, geom, median_edge_mm)

    wrist, values_by_side = {}, {}
    for side in SIDES:
        env_side = envelope["sides"].get(side) or {}
        raw = {
            "slots": list(slots),
            "faces_by_material": dict(counts),
            "faces_without_material": sum(1 for n in names if n is None),
            "empty_slots": sum(1 for n in slots if n is None),
            "body_materials": list(body_materials),
            "narrow_point_s_mm": env_side.get("narrow_point_s_mm"),
            "cuff_border_sliver_faces": slivers[side],
            "degenerate_uv_faces": degenerate,
            "why": {"narrow_point_s_mm": env_side.get("UNMEASURED"),
                    "cuff_border_sliver_faces": (
                        None if slivers[side] is not None
                        else "no band window on this side")},
        }
        values = build_wrist_values(side, raw, source_sha256=digest)
        values_by_side[side] = values["provenance"]
        wrist[side] = {r["gate"]: r for r in WG.evaluate(values)}

    sliver_total = (None if any(v is None for v in slivers.values())
                    else sum(slivers.values()))
    from factory.qa import wrist_measurement as WM
    af_extra = WM.debug_materials(slots)
    np_rows = {k: envelope["sides"][k] for k in SIDES
               if isinstance(envelope["sides"].get(k), dict)}
    np_ok = [np_rows[k].get("narrow_point_is_at_or_beneath_the_wrap")
             for k in SIDES]
    hard = {
        "one_assembled_component": _row(
            "PASS" if topo["components"] == base_topo["components"]
            else "FAIL", topo["components"]),
        "zero_boundary_edges": _row(
            "PASS" if topo["boundary_edges"] == 0 else "FAIL",
            topo["boundary_edges"]),
        "zero_non_manifold_edges": _row(
            "PASS" if topo["non_manifold_edges"] == 0 else "FAIL",
            topo["non_manifold_edges"]),
        "zero_non_manifold_vertices": _row(
            "PASS" if topo["non_manifold_verts"] == 0 else "FAIL",
            topo["non_manifold_verts"]),
        "zero_new_self_intersections": _row(
            "PASS" if not introduced else "FAIL", len(introduced),
            locations=[{"a_m": [round(float(x), 5) for x in ka],
                        "b_m": [round(float(x), 5) for x in kb]}
                       for ka, kb in sorted(introduced)][:8]),
        "triangles_within_the_ceiling": _row(
            "PASS" if len(tris) <= CEILING else "FAIL", int(len(tris)),
            limit=CEILING),
        "zero_cuff_border_sliver_or_spike_faces": _row(
            "UNMEASURED" if sliver_total is None
            else ("PASS" if sliver_total == 0 else "FAIL"),
            slivers),
        "zero_degenerate_uv_faces": _row(
            "PASS" if degenerate == 0 else "FAIL", degenerate),
        "no_af_extra_material": _row(
            "PASS" if not af_extra else "FAIL", af_extra),
        "no_empty_material_slot": _row(
            "PASS" if all(slots) else "FAIL",
            sum(1 for n in slots if n is None)),
        "section_envelope": envelope,
        "narrow_point_at_or_beneath_the_wrap": _row(
            "UNMEASURED" if any(v is None for v in np_ok)
            else ("PASS" if all(np_ok) else "FAIL"),
            {k: np_rows[k].get("narrow_point_s_mm") for k in np_rows},
            argmin_s_mm={k: np_rows[k].get("argmin_s_mm") for k in np_rows},
            minimum_plateau_s_mm={k: np_rows[k].get("minimum_plateau_s_mm")
                                  for k in np_rows},
            decreasing_forearm_to_wrist={
                k: np_rows[k].get("decreasing_forearm_to_wrist")
                for k in np_rows},
            noise_floor_mm={k: np_rows[k].get("noise_floor_mm")
                            for k in np_rows},
            bound_is=("this side's own band window end; NOT a bracer "
                      "window, which is UNMEASURED")),
    }
    # A HARD GATE THIS WRITER CANNOT ANSWER REFUSES. It is the writer's
    # own measurement of its own output; UNMEASURED here is not a pass.
    for name, row in hard.items():
        if row.get("status") != "PASS":
            refusals.append("%s: %s, measured %s"
                            % (name, row.get("status"), row.get("measured")))
    # GATES 10 AND 11 ARE THE REVIEW PACKET'S, NOT THE MESH WRITER'S.
    # `matched_close_camera_target_comparison_is_present` and
    # `a_distant_match_cannot_approve_a_failed_closeup` describe a
    # packet of boards and a set of human close-up verdicts. A mesh
    # stage cannot satisfy either, and stubbing them with empty inputs
    # made the writer refuse itself for not being a review. They are
    # evaluated where they can be answered.
    for side in SIDES:
        for name, row in wrist[side].items():
            if name in PACKET_GATES:
                continue
            if row["status"] == "FAIL":
                refusals.append("wristgate %s %s: measured %s"
                                % (side, name, row.get("measured")))
    return {"hard": hard, "wristgates": wrist,
            "wristgate_provenance": values_by_side,
            "measured_mesh_sha256": digest,
            "measured_mesh_is": ("content digest of the in-memory mesh the "
                                 "gates read (coordinates, face corners, "
                                 "material indices, UVs); the saved .blend "
                                 "carries its own file sha256"),
            "unmeasured_by_this_writer": dict(NOT_MEASURED_HERE),
            "withdrawn": {
                "wrap_ratio_within_the_target_range": (
                    "WITHDRAWN: it checked the wrap midpoint this writer "
                    "had just applied against the range it was taken "
                    "from, and that range came from x1.45-inflated row "
                    "scans. It validated nothing."),
            },
            "median_edge_mm": median_edge_mm,
            "deferred_to_the_review_packet": list(PACKET_GATES),
            "why_deferred": ("both are statements about a packet of boards "
                             "and human close-up verdicts. A mesh stage "
                             "cannot answer either, and answering them with "
                             "empty inputs made the writer refuse itself for "
                             "not being a review.")}


def _envelope_gate(obj, stations, geom, median_edge_mm):
    """The replacement radius gate: a per-station piecewise envelope.

    Four measured anchors -- proximal forearm, the bracer/wrap
    transition, the bound anatomical wrist ring, and the hand root --
    every radius about ITS OWN SECTION'S CENTROID, with the tolerance
    taken from mesh resolution. The gate it replaces compared a
    limb-axis radius against a ring-centroid radius.
    """
    pts = _world_points(obj)
    out = {"convention": ("radius about each section's own centre, FITTED "
                          "by least squares rather than averaged -- a vertex "
                          "mean is pulled by vertex density and wandered "
                          "0.96 to 49.39 mm between adjacent stations on the "
                          "refused candidate"),
           "tolerance_mm": round(median_edge_mm, 4) if median_edge_mm else None,
           "tolerance_source": "median edge length in the wrist neighbourhood",
           "sides": {}, "narrow_point_s_mm": {}}
    for side in SIDES:
        st = stations[side]
        g = geom.get(side) or {}
        if "band_s_mm" not in g:
            out["sides"][side] = {"UNMEASURED": "no band on this side"}
            continue
        lo, hi = g["band_s_mm"]
        mine = st["sgn"] * pts[:, 0] > st["hand_x"] * 0.55
        anchors = {}
        for label, at in (("proximal_forearm", lo - 40.0),
                          ("bracer_wrap_transition", lo - 4.0),
                          ("bound_wrist_ring", 0.0),
                          ("hand_root", hi + 6.0)):
            # AN ANCHOR NEEDS ENOUGH VERTICES TO BE ONE. The Right
            # proximal anchor was fitted from 11 of them and produced a
            # breach at s = -38 in frozen bracer geometry -- a sampling
            # artefact, not a defect. Widen the slab until the sample is
            # adequate, and record the width that was needed.
            sec, width = None, 6.0
            while width <= 24.0:
                sec = _section(pts, mine, st["station"], st["axis"], at,
                               band_mm=width)
                if sec is not None and sec["n"] >= ANCHOR_MIN_VERTS:
                    break
                width += 6.0
            anchors[label] = (None if sec is None else
                              {"s_mm": round(at, 2), "n": sec["n"],
                               "slab_mm": width,
                               "r_max_mm": round(sec["r_max"] * 1000, 4),
                               "r_mean_mm": round(sec["r_mean"] * 1000, 4),
                               "centre_fitted": sec["fitted"],
                               "fit_shift_mm": round(sec["fit_shift_mm"], 3),
                               "undersampled": sec["n"] < ANCHOR_MIN_VERTS})
        anchors["bound_wrist_ring_contract_max_mm"] = round(
            st["ring_max"] * 1000, 4)
        usable = [(a["s_mm"], a["r_max_mm"]) for a in anchors.values()
                  if isinstance(a, dict) and "s_mm" in a]
        usable.sort()
        # AN ENVELOPE NEEDS ITS ANCHORS. Fewer than two is no envelope,
        # and "no envelope" is UNMEASURED, never "nothing breached".
        if len(usable) < 2:
            out["sides"][side] = {
                "UNMEASURED": "only %d usable envelope anchors" % len(usable),
                "anchors": anchors}
            continue
        profile, breaches = [], []
        for t in np.arange(lo - 40.0, hi + 10.0, 2.0):
            sec = _section(pts, mine, st["station"], st["axis"], float(t))
            if sec is None:
                continue
            env = float(np.interp(t, [p[0] for p in usable],
                                  [p[1] for p in usable]))
            r = sec["r_max"] * 1000.0
            row = {"s_mm": round(float(t), 1), "n": sec["n"],
                   "r_max_mm": round(r, 4),
                   "r_mean_mm": round(sec["r_mean"] * 1000, 4),
                   "envelope_mm": round(env, 4),
                   "centre_fitted": sec["fitted"],
                   "fit_shift_mm": round(sec["fit_shift_mm"], 3)}
            profile.append(row)
            # r_max against an envelope interpolated through r_max
            # anchors: one statistic (max over angles), one centre
            # convention (each section's fitted centre).
            if median_edge_mm and r > env + median_edge_mm:
                breaches.append(row)
        # THE MINIMUM IS A PLATEAU, NOT AN ARGMIN.
        #
        # Measured on this candidate, the Left profile reads 32.07,
        # 32.16, 31.83, 31.85, 31.71, 31.62 across s = 68.7..78.7 --
        # flat to within 0.5 mm over 10 mm, while the section slab that
        # produced each figure is 6 mm wide. Choosing 78.7 out of that
        # run as "the narrow point" discriminates below the noise, and
        # it is what made this gate refuse a profile that narrows
        # correctly. So the gate reports where the minimum REGION
        # begins, with the noise floor stated, and tests the property
        # the ruling actually asks for: decreasing into the wrist, a
        # minimum at or beneath the distal wrist region, then widening.
        #
        # The running median is w=5 because a one-station spike has
        # already manufactured a landmark in this repository once.
        means = [(p["s_mm"], p["r_mean_mm"]) for p in profile]
        smooth = []
        for i in range(len(means)):
            lo_i, hi_i = max(0, i - 2), min(len(means), i + 3)
            smooth.append(float(np.median([m[1] for m in means[lo_i:hi_i]])))
        argmin = min(means, key=lambda p: p[1])[0] if means else None
        plateau_start = plateau_end = None
        noise = None
        if smooth:
            mn = float(min(smooth))
            steps = np.abs(np.diff(smooth)) if len(smooth) > 1 else [0.0]
            noise = float(max(0.01 * mn, np.median(steps)))
            inside = [means[i][0] for i in range(len(smooth))
                      if smooth[i] <= mn + noise]
            if inside:
                plateau_start, plateau_end = min(inside), max(inside)
        decreasing = None
        if smooth:
            pre = [smooth[i] for i in range(len(means))
                   if means[i][0] <= 0.0]
            decreasing = (len(pre) < 2 or
                          pre[-1] <= pre[0] + (noise or 0.0))
        out["narrow_point_s_mm"][side] = plateau_start
        out["sides"][side] = {
            "anchors": anchors, "profile": profile,
            "breaches": breaches[:12], "breach_count": len(breaches),
            "narrow_point_s_mm": plateau_start,
            "argmin_s_mm": argmin,
            "minimum_plateau_s_mm": [plateau_start, plateau_end],
            "noise_floor_mm": None if noise is None else round(noise, 4),
            "decreasing_forearm_to_wrist": decreasing,
            "why_a_plateau": (
                "the profile is flat to well under the section slab width "
                "across the minimum, so an argmin is not resolvable; the "
                "plateau start is."),
            "narrow_point_is_at_or_beneath_the_wrap": (
                plateau_start is not None and plateau_start <= hi
                and bool(decreasing))}
    out["measured"] = {s: (out["sides"][s].get("breach_count")
                           if isinstance(out["sides"][s], dict) else None)
                       for s in SIDES}
    out["status"] = envelope_verdict(out["sides"], median_edge_mm)
    out["pass"] = out["status"] == "PASS"
    return out


def _roles(slots, body_materials=()):
    """Each slot's ownership role. NO FALLBACK: a material nobody
    declared is "unknown", and gate 4 refuses an unknown owner. This
    used to end `else: roles[name] = "body"`, which made an unknown
    material -- a debug band, a stray append -- a clean body face."""
    from factory.qa import wrist_measurement as WM
    roles = {}
    for name in slots:
        if not name:
            continue
        roles[name] = WM.material_role(
            name, body=tuple(body_materials) + (SKIN_MATERIAL,),
            hand=HAND_MATERIALS,
            bracer=(WRAP_MATERIAL,))     # the wrap IS a garment
    return roles


def _refuse(job, out_dir, operation, subject, subject_sha, refusals,
            timeline, started, ledger):
    receipt = {
        "schema": "af-lord-z-wrist-corrected-receipt/1",
        "operation_id": operation, "verdict": "REFUSED",
        "subject": {"path": str(subject), "sha256": subject_sha},
        "ledger": ledger, "refusals": refusals, "approves": "NOTHING.",
        "timeline": timeline, "seconds": round(time.time() - started, 1),
    }
    MD._write_receipt(job, out_dir, receipt)
    raise common.JobError(
        "wrist corrected candidate REFUSED: %s" % "; ".join(refusals[:8]))


def _render_boards(job, out_dir, stations, *, prefix):
    """Matched wrist boards in every treatment the ruling names."""
    import bpy
    board_dir = Path(job.get("boards_dir") or (out_dir / "boards"))
    board_dir.mkdir(parents=True, exist_ok=True)
    plan = MD._wrist_cameras(
        {s: {"ring_centroid_m": [float(x) for x in stations[s]["ring_centre"]]}
         for s in SIDES}, None)
    rows = {}
    for treatment in ("textured", "clay", "wireframe"):
        render_common.configure_scene(
            treatment=treatment, resolution=render_common.BOARD_RESOLUTION)
        render_common.colour_management(bpy.context.scene)
        extra = (render_common.wireframe_modifier(0.00035)
                 if treatment == "wireframe" else [])
        for name, aim, direction, size in plan:
            eye = direction / float(np.linalg.norm(direction))
            cam = render_common.place_camera(
                "cc_%s_%s" % (treatment, name),
                {"position_m": (aim + eye * (size * 85.0 / 36.0)).tolist(),
                 "look_at_m": [float(x) for x in aim], "focal_mm": 85.0})
            path = board_dir / ("%s-%s-%s.png" % (prefix, name, treatment))
            rows[path.name] = render_common.render_to(
                path, cam, treatment=treatment, allow_list=["af_candidate"],
                subject="candidate", tile="whole-character",
                subject_of={"af_candidate": "candidate"})
        for o, mod in extra:
            o.modifiers.remove(mod)
    # full front and three-quarter, for the target comparison
    obj = bpy.data.objects["af_candidate"]
    pts = _world_points(obj)
    centre = pts.mean(axis=0)
    for treatment in ("textured", "clay"):
        render_common.configure_scene(
            treatment=treatment, resolution=render_common.BOARD_RESOLUTION)
        render_common.colour_management(bpy.context.scene)
        for name, direction in (("full-front", (0.0, -1.0, 0.06)),
                                ("full-three-quarter", (0.62, -0.75, 0.12))):
            eye = np.asarray(direction, dtype=np.float64)
            eye /= np.linalg.norm(eye)
            cam = render_common.place_camera(
                "cc_%s_%s" % (treatment, name),
                {"position_m": (centre + eye * (1.95 * 85.0 / 36.0)).tolist(),
                 "look_at_m": [float(x) for x in centre], "focal_mm": 85.0})
            path = board_dir / ("%s-%s-%s.png" % (prefix, name, treatment))
            rows[path.name] = render_common.render_to(
                path, cam, treatment=treatment, allow_list=["af_candidate"],
                subject="candidate", tile="whole-character",
                subject_of={"af_candidate": "candidate"})
    return {"dir": str(board_dir), "count": len(rows), "rows": rows}
