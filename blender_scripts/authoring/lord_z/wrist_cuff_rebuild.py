"""Rebuild both wrist cuffs with deliberate ring topology, from d45.

WHY A NEW METHOD. Three radial re-profiles of d45's existing vertices
(clay v1-v3: 5dc62cba, e4f1c239, 1055c187) could not make the cuff read
as a garment: the arm is an irregular triangulation with ~7-10 mm edges,
so a crisp rim or step cannot be placed between vertices. Two attempts
without visible improvement means the METHOD changes: this stage deletes
each arm's forearm-cuff-wrap-wrist window and builds it again as rings.

WHAT IT BUILDS, per arm, along the limb axis (the LowerArm-head ->
Hand-head chord, the same frame every earlier wrist stage used):

    untouched forearm | forearm rings | crease | proximal rim |
    cuff band | distal rim | step | pale wrap | step | purple wrist |
    frozen five-digit hand

  * rings of M vertices at designed stations, dense where the form
    changes (rims, steps), sparse along the flat band and skin;
  * the first ring is STITCHED to the ragged boundary the deletion
    leaves in the forearm, and the last to the frozen hand's own opening,
    with `hand_integration._bridge_ordered` (topological walk, correspondence
    by unwrapped angle -- the rule that keeps a collar from winding);
  * cross-section SHAPE follows the limb (ellipse morph from the untouched
    forearm ring to the hand-root ring); radii follow the target's own
    cross-section ratios (wrist_clay_silhouette.plan_side).

MATERIALS AND UVs. Cuff faces take the body material with UVs sampled
from d45's own black/gold cuff paint, remapped from the old painted span
into the new, shorter cuff; forearm faces sample the original skin; the
wrap and the purple wrist take d45's flat `af_wrist_wrap` / `af_wrist_skin`.
Every UV of a new face comes from ONE source triangle's affine map, so no
face straddles an atlas seam.

BUDGET. The 70,000-triangle ceiling holds: rings are chosen so the new
triangles plus a 20% margin fit what the deleted window frees; if they do
not, the ring count drops before anything else is touched, and if even
the sparsest layout does not fit the stage refuses and names the deficit.

PRESERVATION is proved by POSITION, because deleting faces renumbers
every index: faces, UVs, material names and face attributes outside the
window; weights and point attributes of every surviving vertex; custom
corner normals of every surviving corner; objects, materials, images,
bones and pose; the hands, medallion and pendant.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import wrist_material_diagnostic as MD
from blender_scripts.authoring.lord_z import wrist_corrected_candidate as CC
from blender_scripts.authoring.lord_z import wrist_clay_silhouette as W
from blender_scripts.authoring.lord_z import hand_integration as HI

SCHEMA = "af-lord-z-cuff-rebuild-receipt/1"
SIDES = ("Left", "Right")
CEILING = 70000
MARGIN = 0.20
RING_CHOICES = (32, 28, 24)
SPACING_SCALES = (1.0,)
#: Donor reclaim, lowest risk first (lane-c 5_reclaim, dominant-bone
#: census of d45): the baggy trousers carry their pattern in texture, not
#: geometry. Each donor gives at most `cap` of its own triangles, by
#: error-driven collapse restricted to its vertices (weight >= 0.6 on its
#: bones), symmetric in X. The canonical-view renders prove it.
DONORS = (("thighs-knees", ("LeftUpperLeg", "RightUpperLeg"), 0.18),
          ("lower-legs", ("LeftLowerLeg", "RightLowerLeg"), 0.12))
DONOR_GROUP = "_af_donor"
STITCH_WORST_DEG = 15.0
#: New vertices take d45's DEFORM weights as a function of station only:
#: the angle-mean over this bin width, smoothed over WEIGHT_SMOOTH_BINS bins,
#: and blended into the preserved loops' own weights over WEIGHT_LOOP_BLEND_MM.
#: Copying the nearest source vertex's weights per vertex (7c39f920) left
#: neighbouring rings disagreeing and the wrist-bend crossings went 106 -> 710.
WEIGHT_BIN_MM = 2.0
WEIGHT_SMOOTH_BINS = 5
WEIGHT_LOOP_BLEND_MM = 8.0
WEIGHT_HINGE_MM = 3.0

BODY_MATERIAL = "Material_0.medallion-field.001"
WRAP_MATERIAL = "af_wrist_wrap"
SKIN_MATERIAL = "af_wrist_skin"
HAND_MATERIALS = W.HAND_MATERIALS

#: The crisp profile rings can carry (ring spacing at the features is
#: ~0.8-1.5 mm, so these no longer alias -- cf. MIN_FEATURE_MM in the
#: radial writer, which applied to d45's ~7-10 mm triangles).
RIM_HEIGHT_MM = 3.0
RIM_SIGMA_MM = 1.1
RIM_INSET_MM = 1.4
CREASE_MM = 3.0
STEP_HALF_MM = 1.2
WRAP_TO_SKIN_MM = 2.5
CUT_ABOVE_OLD_RIM_MM = 15.0     # delete from this far above d45's rim
#: Each loop-conforming ring is the ragged loop ITSELF moved this far along
#: the limb axis (into the window), vertex by vertex, so the strip joining
#: them is a short even band that follows the loop. A single-station ring
#: made long strip quads that cut through the hand where its opening dips
#: (28 crossings at one point on the Right hand seam, T151247Z).
CONFORM_OFFSET_MM = 2.0
#: Never decimate within this distance of the body's centre plane: the
#: inner thighs and crotch nearly touch, and the first reclaim made one
#: crossing there (T152314Z).
DONOR_CENTRE_KEEPOUT_M = 0.12
#: Between an end ring (the offset loop resampled at the regular angles)
#: and the first flat regular ring, vertex j is interpolated linearly in
#: steps of at most this many mm, so no column can fold back over another
#: (the single bridge folded on the ragged Right loops, 16 mm of axial
#: spread: 30 crossings, T152059Z).
MORPH_STEP_MM = 4.0
KIND_CODES = {"band": 1, "strip-proximal": 2, "strip-hand": 3,
              "bridge-proximal": 4, "bridge-hand": 5, "morph": 6}
KIND_NAMES = {v: k for k, v in KIND_CODES.items()}

#: Forearm faces sample the ORIGINAL skin this far above the cut, not the
#: sliver between the ragged loop and the old rim (1.4 mm wide on the Left,
#: which collapsed 102 faces' UVs to zero area, T151247Z).
FOREARM_SOURCE_MM = (25.0, 2.0)   # superseded by the mirrored map below
FOREARM_MIRROR_RATE = 0.8   # 0.5 stretched the skin wrinkles 2x into streaks (84adbd15)
#: The proximal regular rings start this far past the cut loop, so the
#: morph from the preserved forearm's own shape into the designed rings is
#: gradual (a 2 mm lead read as a soft step at the cut, 034e3afe).
PROXIMAL_LEAD_MM = 10.0


def _bump(s, at, h, sig):
    return h * float(np.exp(-((s - at) / sig) ** 2))


def _sm(t):
    t = min(max(float(t), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def ring_profile_mm(s, L):
    """Mean radius (mm) at station s (mm) for the ring rebuild."""
    RR, Rf, Rc, Rw, Rm, RH = (L["cut_mm"], L["forearm_at_cuff_mm"],
                              L["cuff_mm"], L["wrap_mm"], L["wrist_min_mm"],
                              L["hand_root_mm"])
    s0, sP, sD, sW, sM, sH = (L["ring_start_s_mm"], L["cuff_proximal_mm"],
                              L["cuff_distal_mm"], L["wrap_distal_mm"],
                              L["wrist_min_s_mm"], L["ring_end_s_mm"])

    def piping(x):
        return (_bump(x, sP + RIM_INSET_MM, RIM_HEIGHT_MM, RIM_SIGMA_MM)
                + _bump(x, sD - RIM_INSET_MM, RIM_HEIGHT_MM, RIM_SIGMA_MM))

    if s <= sP - CREASE_MM:
        return RR + (Rf - RR) * _sm((s - s0) / max(sP - CREASE_MM - s0, 1e-6))
    if s <= sP:
        t = _sm((s - (sP - CREASE_MM)) / CREASE_MM)
        return Rf * (1 - t) + (Rc - 0.8) * t + piping(s)
    if s <= sP + 1.0:
        return (Rc - 0.8) * (1 - _sm(s - sP)) + Rc * _sm(s - sP) + piping(s)
    if s <= sD - STEP_HALF_MM:
        return Rc + piping(s)
    if s <= sD + STEP_HALF_MM:
        t = _sm((s - (sD - STEP_HALF_MM)) / (2 * STEP_HALF_MM))
        return Rc * (1 - t) + Rw * t + piping(s)
    # The wrap steps straight down to the narrow wrist, and the skin then
    # flares ONCE, smoothly, over the whole purple wrist into the hand. A
    # waist pinned 5 mm before the hand's opening (skin 32.9 -> 28.6 -> 32.9
    # mm within 14 mm) made a V-notch that closed and folded on itself at
    # wrist_bend (af_wrist_skin x af_wrist_skin 123/50 pairs, 3302fb28).
    if s <= sW - STEP_HALF_MM:
        return Rw
    if s <= sW + STEP_HALF_MM:
        t = _sm((s - (sW - STEP_HALF_MM)) / (2 * STEP_HALF_MM))
        return Rw * (1 - t) + Rm * t
    s1 = sW + STEP_HALF_MM
    return Rm + (RH - Rm) * _sm((s - s1) / max(sH - s1, 1e-6))


def ring_stations(L, scale=1.0):
    """Axial stations (mm): dense at the form changes, sparse between."""
    s0, sP, sD, sW, sH = (L["ring_start_s_mm"], L["cuff_proximal_mm"],
                          L["cuff_distal_mm"], L["wrap_distal_mm"],
                          L["ring_end_s_mm"])
    dense = []
    for c in (sP, sD):
        dense += [c + d for d in (-2.5, -1.5, -0.7, 0.0, 0.6, 1.2, 1.9, 2.8)]
    dense += [sW + d for d in (-1.0, 0.0, 1.0)]
    base = []

    def fill(a, b, step):
        n = max(1, int(np.ceil((b - a) / (step * scale))))
        return list(np.linspace(a, b, n + 1)[1:-1])

    first, last = s0, sH
    base += fill(first, sP - 2.5, 10.0)      # smooth forearm taper
    base += fill(sP + 2.8, sD - 2.5, 14.0)   # the flat cuff band
    base += fill(sD + 2.8, sW - 1.0, 7.0)    # the wrap
    base += fill(sW + 1.0, last, 5.0)        # the wrist narrows
    st = sorted({round(x, 3) for x in [first, last] + dense + base
                 if first <= x <= last})
    return st


def planned_triangles(n_rings, m, n_prox, n_hand, morph_prox=0, morph_hand=0):
    """Bands over every ring of the chain (end ring + morph rings + regular
    + morph rings + end ring), plus one zipped strip (n + m) at each end."""
    chain = n_rings + morph_prox + morph_hand + 2
    return 2 * m * (chain - 1) + (n_prox + m) + (n_hand + m)


def zip_by_angle(a_th, b_th):
    """Triangles between two closed rings whose vertex angles are known.

    Both angle lists are unwrapped to increase from a common start; the
    walk advances whichever ring's NEXT angle is smaller, so every
    triangle joins vertices that face each other. Returns index triples
    (('a', i) / ('b', j) tagged) and the worst angular spread of a
    triangle, in degrees. _bridge_ordered pairs by NORMALISED cumulative
    angle, which misaligns an unevenly spaced ring by up to ~20 deg
    (T150846Z)."""
    two_pi = 2 * np.pi
    base = a_th[0]
    a = [(x - base) % two_pi for x in a_th]
    for k in range(1, len(a)):
        while a[k] <= a[k - 1]:
            a[k] += two_pi
    rel = [(x - base) % two_pi for x in b_th]
    order = sorted(range(len(b_th)), key=lambda k: rel[k])
    b = [rel[k] for k in order]
    if two_pi - b[-1] < b[0]:              # the nearest vertex sits just below 0
        order = order[-1:] + order[:-1]
        b = [b[-1] - two_pi] + b[:-1]
    bi = order
    na, nb = len(a), len(b)
    A = a + [a[0] + two_pi]
    B = b + [b[0] + two_pi]
    tris, i, j = [], 0, 0
    links = {}                                   # a index -> angles of b it joins
    while i < na or j < nb:
        if j >= nb or (i < na and A[i + 1] <= B[j + 1]):
            tris.append((("a", i % na), ("a", (i + 1) % na), ("b", bi[j % nb])))
            links.setdefault(i % na, []).append(B[j])
            links.setdefault((i + 1) % na, []).append(B[j])
            i += 1
        else:
            tris.append((("a", i % na), ("b", bi[(j + 1) % nb]), ("b", bi[j % nb])))
            links.setdefault(i % na, []).extend([B[j], B[j + 1]])
            j += 1
    # CORRESPONDENCE, the quantity the 15 deg seam limit is about: for every
    # a-vertex, the nearest b-vertex it is actually joined to
    worst = 0.0
    for k, angs in links.items():
        ak = a[k]
        d = min(abs(((x - ak + np.pi) % (2 * np.pi)) - np.pi) for x in angs)
        worst = max(worst, float(np.degrees(d)))
    return tris, worst


# -- boundary loops ------------------------------------------------------

def ordered_boundary_cycles(bm):
    """Every boundary cycle as an ordered vertex list, or a refusal list."""
    bedges = [e for e in bm.edges if len(e.link_faces) == 1]
    adj = {}
    for e in bedges:
        a, b = e.verts
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    pinched = [v for v, n in adj.items() if len(n) != 2]
    if pinched:
        return None, "%d boundary vertices are pinched (valence != 2)" % len(pinched)
    seen, cycles = set(), []
    for start in adj:
        if start in seen:
            continue
        cyc, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [x for x in adj[cur] if x is not prev]
            nxt = nxt[0] if nxt else None
            if nxt is None or nxt is start:
                break
            if nxt in seen:
                return None, "a boundary walk revisited a vertex"
            cyc.append(nxt)
            seen.add(nxt)
            prev, cur = cur, nxt
        cycles.append(cyc)
    return cycles, None


# -- the stage -----------------------------------------------------------

def run_cuff_rebuild(job: dict) -> dict:
    import bpy
    import bmesh
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree
    common.transaction_owner("lord_z wrist cuff rebuild")
    started = time.time()
    timeline = []

    repo_root = Path(job.get("repo_root") or ".")
    out_dir = Path(job["staging"]) / "stage-wrist-cuff-rebuild"
    out_dir.mkdir(parents=True, exist_ok=True)

    def mark(w):
        row = {"t_s": round(time.time() - started, 1), "step": w}
        timeline.append(row)
        # flushed at once, so a killed run still shows where it stopped
        with open(out_dir / "progress.log", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + chr(10))
    board_root = Path(job.get("boards_dir") or (out_dir / "boards"))
    subject = Path(job["subject"]["path"])
    subject_sha, _ = common.sha256_file(subject)
    if job["subject"].get("sha256") and job["subject"]["sha256"] != subject_sha:
        raise common.JobError("subject is not the declared file: %s" % subject_sha)
    props = W.target_proportions(repo_root)
    geo = json.loads((repo_root / W.INTERFACE_REL).read_text(encoding="utf-8"))

    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    obj = bpy.data.objects["af_candidate"]
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    rig_name, mesh_name = rig.name, obj.name   # the objects are gone once the renders reload
    me = obj.data
    mark("opened parent %s" % subject_sha[:12])

    snap_before = W.snapshot(obj, rig)
    M = np.array(obj.matrix_world, dtype=np.float64)
    Minv = np.linalg.inv(M)
    R3 = M[:3, :3]
    names = MD._face_material_names(obj)
    slot_index = {s.material.name: i for i, s in enumerate(obj.material_slots)
                  if s.material}
    for need in (BODY_MATERIAL, WRAP_MATERIAL, SKIN_MATERIAL):
        if need not in slot_index:
            raise common.JobError("material slot %r missing on the parent" % need)

    # ---- the ORIGINAL surface, kept for sampling ------------------------
    pts0 = CC._world_points(obj)
    me.calc_loop_triangles()
    lt_verts = np.array([t.vertices[:] for t in me.loop_triangles], dtype=np.int64)
    lt_loops = np.array([t.loops[:] for t in me.loop_triangles], dtype=np.int64)
    lt_poly = np.array([t.polygon_index for t in me.loop_triangles], dtype=np.int64)
    uv0 = np.empty(len(me.loops) * 2, dtype=np.float64)
    me.uv_layers["UVMap"].data.foreach_get("uv", uv0)
    uv0 = uv0.reshape(-1, 2)
    bvh0 = BVHTree.FromPolygons([tuple(p) for p in pts0],
                                [tuple(t) for t in lt_verts.tolist()],
                                all_triangles=True, epsilon=0.0)
    kd0 = KDTree(len(pts0))
    for i, p in enumerate(pts0):
        kd0.insert(p, i)
    kd0.balance()
    weights0 = [[(g.group, float(g.weight)) for g in v.groups] for v in me.vertices]
    point_attrs = {}
    for a in me.attributes:
        if a.domain == "POINT" and not a.name.startswith(".") and a.name != "position":
            if a.data_type in ("INT", "FLOAT"):
                arr = np.empty(len(me.vertices), dtype=np.float64)
                a.data.foreach_get("value", arr)
                point_attrs[a.name] = (a.data_type, arr)
            elif a.data_type in ("FLOAT_COLOR",):
                arr = np.empty(len(me.vertices) * 4, dtype=np.float64)
                a.data.foreach_get("color", arr)
                point_attrs[a.name] = (a.data_type, arr.reshape(-1, 4))
    face_attrs = {}
    for a in me.attributes:
        if a.domain == "FACE" and a.data_type == "INT" and not a.name.startswith(".") \
                and a.name != "material_index":
            arr = np.empty(len(me.polygons), dtype=np.int64)
            a.data.foreach_get("value", arr)
            face_attrs[a.name] = arr
    corner_n0 = np.array([tuple(n.vector) for n in me.corner_normals], dtype=np.float64)
    loop_vert0 = np.empty(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("vertex_index", loop_vert0)
    hand_v = set()
    for poly in me.polygons:
        if names[poly.index] in HAND_MATERIALS:
            hand_v.update(poly.vertices)
    hand_mask = np.zeros(len(me.vertices), dtype=bool)
    hand_mask[sorted(hand_v)] = True
    hand_digest0 = W._h(np.sort(np.round(pts0[hand_mask], 6), axis=0))
    tris0 = CC._triangles(obj)
    crossings0 = CC._crossing_keys(pts0, tris0)
    mark("original surface indexed")

    # ---- layout per side ---------------------------------------------
    cuff_now_mean = float(np.mean([W.CUFF_NOW[s][1] - W.CUFF_NOW[s][0] for s in SIDES]))
    cuff_len = W.CUFF_SHORTENING * cuff_now_mean
    frames, layouts, refusals = {}, {}, []
    stations_centre = {}
    for side in SIDES:
        ring = np.asarray(geo["interfaces"]["wrist-" + side.lower()]
                          ["reconciled_into_candidate_frame"]["ordered_points_m"],
                          dtype=np.float64)
        stations_centre[side] = ring.mean(axis=0).tolist()
        fr = W._side_frame(rig, side)
        frames[side] = fr
        sgn = 1.0 if side == "Left" else -1.0
        mine = sgn * pts0[:, 0] > abs(fr["hand_head"][0]) * 0.55
        L, problem = W.plan_side(side, fr, pts0, mine, hand_mask & mine, props, cuff_len)
        if L is None or problem:
            refusals.append(problem or "%s: no layout" % side)
            continue
        s_cut = W.CUFF_NOW[side][0] - CUT_ABOVE_OLD_RIM_MM
        g_cut, R_cut, sec_cut = None, None, None
        for slab in (3.0, 6.0, 9.0, 12.0):
            sec = CC._section(pts0, mine, fr["station"], fr["axis"], s_cut, band_mm=slab)
            if sec is None:
                continue
            g, Rr = W._ring_shape(pts0, mine, fr["station"], sec["centroid"],
                                  fr["axis"], fr["u"], fr["v"], s_cut, slab=slab)
            if g is not None:
                g_cut, R_cut, sec_cut = g, Rr, sec
                break
        if g_cut is None:
            refusals.append("%s: cannot fit the cut ring at s=%.1f" % (side, s_cut))
            continue
        L["cut_s_mm"], L["cut_mm"] = s_cut, R_cut * 1000.0
        L["centre_cut"] = sec_cut["centroid"].tolist()
        L["_g_cut"] = g_cut
        L["profile"] = {"rim_height_mm": RIM_HEIGHT_MM, "rim_sigma_mm": RIM_SIGMA_MM,
                        "crease_mm": CREASE_MM, "step_half_mm": STEP_HALF_MM}
        layouts[side] = (L, mine)
    mark("layouts: %s" % sorted(layouts))

    def in_window(p):
        for side, (L, mine) in layouts.items():
            fr = frames[side]
            sgn = 1.0 if side == "Left" else -1.0
            if sgn * p[0] <= abs(fr["hand_head"][0]) * 0.55:
                continue
            s = float((p - fr["station"]) @ fr["axis"] * 1000.0)
            lo = L.setdefault("digest_window_lo_mm", L["cut_s_mm"] - 25.0)
            if lo < s < L["hand_root_s_mm"] + 45.0:
                return True
        return False

    donor_gi = {obj.vertex_groups[b_].index for _, bones, _ in DONORS
                for b_ in bones if b_ in obj.vertex_groups}

    def donor_mask(mesh):
        """Donor region with a margin: excluded from the outside digest,
        because the reclaim is proved by canonical renders instead."""
        return np.array([sum(g.weight for g in v.groups if g.group in donor_gi) >= 0.3
                         for v in mesh.vertices])

    def outside_digests(pts, mesh):
        nm = MD._face_material_names(obj)
        uvs = np.empty(len(mesh.loops) * 2)
        mesh.uv_layers["UVMap"].data.foreach_get("uv", uvs)
        uvs = uvs.reshape(-1, 2)
        win = np.array([in_window(p) for p in pts]) | donor_mask(mesh)
        faces = []
        for poly in mesh.polygons:
            vs = list(poly.vertices)
            if win[vs].any():
                continue
            rows = sorted((tuple(np.round(pts[vi], 6)), tuple(np.round(uvs[li], 6)))
                          for vi, li in zip(vs, poly.loop_indices))
            faces.append((tuple(rows), nm[poly.index], bool(poly.use_smooth)))
        faces.sort()
        wts = sorted((tuple(np.round(pts[v.index], 6)),
                      tuple(sorted((g.group, round(float(g.weight), 6)) for g in v.groups)))
                     for v in mesh.vertices if not win[v.index])
        return {"faces": len(faces),
                "faces_sha256": hashlib.sha256(repr(faces).encode()).hexdigest(),
                "vertices": len(wts),
                "weights_sha256": hashlib.sha256(repr(wts).encode()).hexdigest()}

    outside0 = outside_digests(pts0, me)
    corner_key0 = {}
    for poly in me.polygons:
        if any(in_window(pts0[vi]) for vi in poly.vertices):
            continue
        c = tuple(np.round(pts0[list(poly.vertices)].mean(axis=0), 6))
        for li in poly.loop_indices:
            corner_key0[(c, tuple(np.round(pts0[loop_vert0[li]], 6)))] = corner_n0[li]
    mark("outside-window digests: %d faces" % outside0["faces"])

    # ---- delete the windows -------------------------------------------
    # The PROXIMAL end is cut by a PLANE: the deletion boundary used to be
    # the ragged edge of whole faces, 23 mm deep along the Left arm and
    # overhanging, so preserved faces sat between two parts of the loop and
    # every seam method crossed them (T152652Z). The hand end stays the
    # frozen hand's own opening. Faces are then classified by CENTROID, one
    # rule for the cut and for what it made.
    bm = bmesh.new()
    bm.from_mesh(me)
    orig_index = bm.verts.layers.int.new("_af_orig")
    for v in bm.verts:
        v[orig_index] = v.index
    face_orig = bm.faces.layers.int.new("_af_forig")
    for f in bm.faces:
        f[face_orig] = f.index
    hand_slots = {i for i, s_ in enumerate(obj.material_slots)
                  if s_.material and s_.material.name in HAND_MATERIALS}

    def wpos(bv):
        return M[:3, :3] @ np.array(bv.co) + M[:3, 3]

    def on_side(p_, side_):
        fr_ = frames[side_]
        sgn = 1.0 if side_ == "Left" else -1.0
        return sgn * p_[0] > abs(fr_["hand_head"][0]) * 0.55

    def s_at(p_, side_):
        fr_ = frames[side_]
        return float((p_ - fr_["station"]) @ fr_["axis"] * 1000.0)

    def plane_cut(side, want_mm):
        """Bisect this arm's non-hand faces by the plane s = station within
        +-3 mm of `want_mm` that keeps farthest from any vertex."""
        fr = frames[side]
        sv = np.array([s_at(wpos(v), side) for v in bm.verts if on_side(wpos(v), side)])
        best, best_gap = want_mm, -1.0
        for cand in np.arange(want_mm - 3.0, want_mm + 3.001, 0.25):
            gap = float(np.abs(sv - cand).min()) if len(sv) else 0.0
            if gap > best_gap:
                best, best_gap = float(cand), gap
        slab = [f for f in bm.faces
                if f.material_index not in hand_slots
                and all(on_side(wpos(v), side) for v in f.verts)
                and min(s_at(wpos(v), side) for v in f.verts) < best
                < max(s_at(wpos(v), side) for v in f.verts)]
        geom = list({x for f in slab for x in list(f.verts) + list(f.edges)}) + slab
        pw_ = fr["station"] + fr["axis"] * (best / 1000.0)
        co_l = (pw_ - M[:3, 3]) @ Minv[:3, :3].T
        no_l = M[:3, :3].T @ fr["axis"]
        res = bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-7,
                                     plane_co=Vector(co_l.tolist()),
                                     plane_no=Vector(no_l.tolist()))
        for x in res["geom_cut"]:
            if isinstance(x, bmesh.types.BMVert):
                x[orig_index] = -2
        return best, {"station_mm": round(best, 3), "nearest_vertex_mm": round(best_gap, 3),
                      "faces_bisected": len(slab)}

    cut_report = {}
    for side, (L, mine) in layouts.items():
        L["cut_s_mm"], rp = plane_cut(side, L["cut_s_mm"])
        # THE HAND END IS CUT TOO, just proximal of all hand material: the
        # frozen hand's opening has a narrow notch where d45's wrist faces
        # reach deep into it, and every offset folded a strip there (2-5
        # crossings, T153400Z/T153656Z). The notch faces stay as they are.
        hs = np.array([s_at(wpos(v), side) for v in bm.verts
                       if on_side(wpos(v), side)
                       and any(f.material_index in hand_slots for f in v.link_faces)])
        L["hand_cut_s_mm"], rh = plane_cut(side, float(hs.min()) - 2.5)
        cut_report[side] = {"proximal": rp, "hand": rh}
    mark("cut planes %s" % cut_report)

    uid = bm.verts.layers.int.new("_af_uid")
    for k, v in enumerate(bm.verts):
        v[uid] = k
    delete, removed = [], {s_: 0 for s_ in SIDES}
    for f in bm.faces:
        if f.material_index in hand_slots:
            continue
        ps = [wpos(v) for v in f.verts]
        c = sum(ps) / len(ps)
        for side, (L, mine) in layouts.items():
            if not all(on_side(p_, side) for p_ in ps):
                continue
            sc = s_at(c, side)
            if L["cut_s_mm"] < sc < L["hand_cut_s_mm"]:
                delete.append(f)
                removed[side] += 1
                break
    bmesh.ops.delete(bm, geom=delete, context="FACES_ONLY")
    loose = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=loose, context="VERTS")
    loose_e = [e for e in bm.edges if not e.link_faces]
    bmesh.ops.delete(bm, geom=loose_e, context="EDGES")
    mark("deleted %s faces" % removed)

    cycles, why = ordered_boundary_cycles(bm)
    if cycles is None:
        refusals.append("after deletion: " + why)
        cycles = []
    loops_by_side = {}
    for cyc in cycles:
        pw = np.array([wpos(v) for v in cyc])
        side = "Left" if float(np.mean(pw[:, 0])) > 0 else "Right"
        if side not in layouts:
            continue
        ss = np.array([s_at(p_, side) for p_ in pw])
        on_hand = float(ss.mean()) > 0.5 * (layouts[side][0]["cut_s_mm"]
                                            + layouts[side][0]["hand_cut_s_mm"])
        loops_by_side.setdefault(side, []).append(
            {"verts": cyc, "s_mean": float(ss.mean()), "s": ss, "on_hand": on_hand,
             "n": len(cyc), "uids": [v[uid] for v in cyc]})
    for side in layouts:
        ls = loops_by_side.get(side, [])
        if len(ls) == 2:
            L, mine = layouts[side]
            ls = sorted(ls, key=lambda x: x["s_mean"])
            sp, sh = ls[0]["s"], ls[1]["s"]
            L["ring_start_s_mm"] = float(sp.max()) + CONFORM_OFFSET_MM + PROXIMAL_LEAD_MM
            L["ring_end_s_mm"] = float(sh.min()) - CONFORM_OFFSET_MM - 2.0
            L["proximal_loop_s_mm"] = [round(float(sp.min()), 2), round(float(sp.max()), 2)]
            L["hand_loop_s_mm"] = [round(float(sh.min()), 2), round(float(sh.max()), 2)]
            if L["wrist_min_s_mm"] > L["ring_end_s_mm"] - 5.0:
                L["wrist_min_s_mm"] = L["ring_end_s_mm"] - 5.0
            if not (L["ring_start_s_mm"] < L["cuff_proximal_mm"] - 6.0
                    and L["wrap_distal_mm"] < L["wrist_min_s_mm"] - 3.0):
                refusals.append("%s: the loops leave no room for the layout "
                                "(start %.1f, cuff %.1f, wrap end %.1f, wrist %.1f, end %.1f)"
                                % (side, L["ring_start_s_mm"], L["cuff_proximal_mm"],
                                   L["wrap_distal_mm"], L["wrist_min_s_mm"],
                                   L["ring_end_s_mm"]))
        if len(ls) != 2:
            refusals.append("%s: expected 2 boundary cycles after deletion, found "
                            "%d (%s)" % (side, len(ls), [(round(x["s_mean"], 1), x["n"])
                                                        for x in ls]))
    mark("boundary cycles %s" % {s_: [(round(x["s_mean"], 1), x["n"], x["on_hand"],
                                       [round(float(x["s"].min()), 1), round(float(x["s"].max()), 1)])
                                      for x in v] for s_, v in loops_by_side.items()})

    # ---- budget and donor reclaim -------------------------------------
    tris_left = sum(len(f.verts) - 2 for f in bm.faces)
    available = CEILING - tris_left
    donor_pool = {}
    for name, bones, cap in DONORS:
        gi = [obj.vertex_groups[b_].index for b_ in bones if b_ in obj.vertex_groups]
        n = 0
        for poly_i, poly in enumerate(me.polygons):
            if all(sum(w for g, w in weights0[vi] if g in gi) >= 0.6
                   for vi in poly.vertices):
                n += 1
        donor_pool[name] = {"bones": list(bones), "triangles": n,
                            "cap": int(n * cap)}
    choice, deficit = None, 0
    if not refusals:
        for m in RING_CHOICES:
            need = 0
            for side, (L, mine) in layouts.items():
                ls = sorted(loops_by_side[side], key=lambda x: x["s_mean"])
                sp_, sh_ = ls[0]["s"], ls[1]["s"]
                kp = max(0, int(np.ceil((float(np.ptp(sp_)) + CONFORM_OFFSET_MM
                                         + PROXIMAL_LEAD_MM + 0.5) / MORPH_STEP_MM)))
                kh = max(0, int(np.ceil((float(np.ptp(sh_)) + 4.5) / MORPH_STEP_MM)))
                need += planned_triangles(len(ring_stations(L)), m,
                                          ls[0]["n"], ls[1]["n"], kp, kh)
            d = int(np.ceil(need * (1.0 + MARGIN) - available))
            if d <= sum(v["cap"] for v in donor_pool.values()):
                choice, deficit = (m, 1.0, need), max(d, 0)
                break
        if choice is None:
            refusals.append("budget: even %d-vertex rings need more than the "
                            "donors' caps can give" % RING_CHOICES[-1])
    reclaim = {"deficit": deficit, "donors": donor_pool, "taken": {}}
    if deficit > 0 and not refusals:
        # write the holed mesh, decimate the donors, read it back
        bm.to_mesh(me)
        bm.free()
        me.update()
        remaining = deficit
        for name, bones, cap in DONORS:
            if remaining <= 0:
                break
            gi = [obj.vertex_groups[b_].index for b_ in bones if b_ in obj.vertex_groups]
            wco = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get("co", wco)
            wco = wco.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
            idx = [v.index for v in me.vertices
                   if sum(g.weight for g in v.groups if g.group in gi) >= 0.6
                   and abs(float(wco[v.index][0])) >= DONOR_CENTRE_KEEPOUT_M]
            take = min(remaining, donor_pool[name]["cap"])
            vg = obj.vertex_groups.new(name=DONOR_GROUP)
            vg.add(idx, 1.0, "REPLACE")
            t_before = sum(len(p.vertices) - 2 for p in me.polygons)
            mod = obj.modifiers.new("_af_reclaim", "DECIMATE")
            mod.decimate_type = "COLLAPSE"
            mod.vertex_group = DONOR_GROUP
            mod.vertex_group_factor = 1.0
            mod.use_symmetry = True
            mod.symmetry_axis = "X"
            mod.use_collapse_triangulate = True
            mod.ratio = (t_before - take) / t_before
            with bpy.context.temp_override(object=obj, active_object=obj):
                bpy.ops.object.modifier_apply(modifier=mod.name)
            obj.vertex_groups.remove(obj.vertex_groups[DONOR_GROUP])
            t_after = sum(len(p.vertices) - 2 for p in me.polygons)
            reclaim["taken"][name] = {"asked": take, "removed": t_before - t_after,
                                      "donor_vertices": len(idx)}
            remaining -= (t_before - t_after)
        reclaim["short_by"] = max(remaining, 0)
        if remaining > 0:
            refusals.append("donor reclaim fell %d triangles short" % remaining)
        bm = bmesh.new()
        bm.from_mesh(me)
        orig_index = bm.verts.layers.int.get("_af_orig")
        face_orig = bm.faces.layers.int.get("_af_forig")
        uid = bm.verts.layers.int.get("_af_uid")
        cycles2, why2 = ordered_boundary_cycles(bm)
        if cycles2 is None:
            refusals.append("after reclaim: " + why2)
            cycles2 = []
        by_first = {}
        for cyc in cycles2:
            key = frozenset(v[uid] for v in cyc)
            by_first[key] = cyc
        for side, ls in loops_by_side.items():
            for x in ls:
                key = frozenset(x["uids"])
                if key in by_first:
                    x["verts"] = by_first[key]
                else:
                    refusals.append("%s: a stitch loop changed during reclaim" % side)
        tris_left = sum(len(f.verts) - 2 for f in bm.faces)
        available = CEILING - tris_left
        mark("reclaimed %s" % reclaim["taken"])
    budget = {"triangles_before": len(tris0), "removed_by_side": removed,
              "triangles_after_delete_and_reclaim": tris_left, "available": available,
              "ceiling": CEILING, "margin": MARGIN, "reclaim": reclaim,
              "choice": ({"ring_vertices": choice[0], "planned_triangles": choice[2]}
                         if choice else None)}
    if choice and choice[2] * (1.0 + MARGIN) > available + 0.5:
        refusals.append("budget after reclaim: %d planned x 1.2 > %d available"
                        % (choice[2], available))
    mark("budget %s" % budget["choice"])

    # ---- build rings, stitch -------------------------------------------
    deform = bm.verts.layers.deform.verify()
    uvl = bm.loops.layers.uv["UVMap"]
    vint = {n: bm.verts.layers.int.get(n) for n, (t, _) in point_attrs.items() if t == "INT"}
    vflt = {n: bm.verts.layers.float.get(n) for n, (t, _) in point_attrs.items() if t == "FLOAT"}
    vcol = {n: bm.verts.layers.float_color.get(n) for n, (t, _) in point_attrs.items()
            if t == "FLOAT_COLOR"}
    fint = {n: bm.faces.layers.int.get(n) for n in face_attrs}
    new_faces, stitch_report, sampling_misses = [], {}, 0
    end_shrunk = [0]
    kind_layer = bm.faces.layers.int.new("_af_kind")
    orient_conflicts, orient_unreached, uv_fallback_total = [0], [0], [0]
    uv_sharing = {}

    def sample_surface(fr, L, s_old, th, centre):
        axis, u, v = fr["axis"], fr["u"], fr["v"]
        c = fr["station"] + axis * (s_old / 1000.0)
        off = centre - fr["station"]
        c = c + (off - axis * float(off @ axis))
        d = np.cos(th) * u + np.sin(th) * v
        loc, nrm, tri, dist = bvh0.ray_cast(Vector(c.tolist()), Vector(d.tolist()), 0.3)
        return (None if tri is None else (np.array(loc), int(tri)))

    def tri_uv(tri, p):
        a, b, c = pts0[lt_verts[tri]]
        v0, v1, v2 = b - a, c - a, p - a
        d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
        d20, d21 = v2 @ v0, v2 @ v1
        den = d00 * d11 - d01 * d01
        if abs(den) < 1e-18:
            return uv0[lt_loops[tri][0]]
        bv = (d11 * d20 - d01 * d21) / den
        bw = (d00 * d21 - d01 * d20) / den
        bu = 1.0 - bv - bw
        L3 = uv0[lt_loops[tri]]
        return bu * L3[0] + bv * L3[1] + bw * L3[2]

    bvh_cur = BVHTree.FromBMesh(bm)
    if not refusals and choice:
        m, scale, _need = choice
        for side, (L, mine) in layouts.items():
            fr = frames[side]
            axis, u, v = fr["axis"], fr["u"], fr["v"]
            ls = sorted(loops_by_side[side], key=lambda x: x["s_mean"])
            prox_loop, hand_loop = ls[0]["verts"], ls[1]["verts"]
            st = ring_stations(L, scale)
            L["stations"] = len(st)
            s0, sH = L["ring_start_s_mm"], L["ring_end_s_mm"]
            cA = np.asarray(L["centre_cut"]); cB = np.asarray(L["centre_H"])
            g_a, g_b = L["_g_cut"], L["_g_H"]
            def new_vertex(s_, th, t, base, c, R):
                shape = float(g_a(th)) * (1 - t) + float(g_b(th)) * t
                pw = c + (np.cos(th) * u + np.sin(th) * v) * R * shape
                pl = (pw - M[:3, 3]) @ Minv[:3, :3].T
                bv = bm.verts.new(Vector(pl.tolist()))
                hit = sample_surface(fr, L, s_, th, base)
                src = kd0.find(Vector((hit[0] if hit else pw).tolist()))[1]
                for g, w in weights0[src]:
                    bv[deform][g] = w
                for n, lay in vint.items():
                    if lay is not None:
                        bv[lay] = (-1 if n == "af_vid" else int(point_attrs[n][1][src]))
                for n, lay in vflt.items():
                    if lay is not None:
                        bv[lay] = float(point_attrs[n][1][src])
                for n, lay in vcol.items():
                    if lay is not None:
                        bv[lay] = tuple(point_attrs[n][1][src])
                bv[orig_index] = -1
                return (bv, s_, th, base)

            def ring_at(s_, thetas):
                t = _sm((s_ - s0) / (sH - s0))
                base = cA * (1 - t) + cB * t
                off = base - fr["station"]
                c = fr["station"] + (off - axis * float(off @ axis)) + axis * (s_ / 1000.0)
                R = ring_profile_mm(s_, L) / 1000.0
                return [new_vertex(s_, th, t, base, c, R) for th in thetas]

            def loop_corner(vv, base):
                p = np.array(M[:3, :3] @ np.array(vv.co) + M[:3, 3])
                sv = float((p - fr["station"]) @ axis * 1000.0)
                rv = p - fr["station"] - axis * (sv / 1000.0)
                return (vv, sv, float(np.arctan2(rv @ v, rv @ u)), base)

            def conform(loop_verts):
                """The loop in increasing-angle order, and MONOTONE angles
                (unwrapped, running max, scaled to exactly one turn) for a
                ring with one vertex per loop vertex."""
                P = [M[:3, :3] @ np.array(x.co) + M[:3, 3] for x in loop_verts]
                ang = []
                for p in P:
                    r_ = p - fr["station"]
                    r_ = r_ - axis * float(r_ @ axis)
                    ang.append(float(np.arctan2(r_ @ v, r_ @ u)))
                steps = [((ang[(k + 1) % len(ang)] - ang[k] + np.pi) % (2 * np.pi)) - np.pi
                         for k in range(len(ang))]
                if sum(steps) < 0:
                    return conform(list(reversed(loop_verts)))
                cum = [ang[0]]
                for k in range(1, len(ang)):
                    cum.append(max(cum[-1] + steps[k - 1], cum[-1] + 1e-4))
                total = cum[-1] + max(steps[-1], 1e-4) - cum[0]
                th = [cum[0] + (x - cum[0]) * (2 * np.pi / total) for x in cum]
                skew = max(abs(((t_ - a_ + np.pi) % (2 * np.pi)) - np.pi)
                           for t_, a_ in zip(th, ang))
                return loop_verts, th, float(np.degrees(skew))

            def attach(bv, src):
                for g, w in weights0[src]:
                    bv[deform][g] = w
                for n, lay in vint.items():
                    if lay is not None:
                        bv[lay] = (-1 if n == "af_vid" else int(point_attrs[n][1][src]))
                for n, lay in vflt.items():
                    if lay is not None:
                        bv[lay] = float(point_attrs[n][1][src])
                for n, lay in vcol.items():
                    if lay is not None:
                        bv[lay] = tuple(point_attrs[n][1][src])
                bv[orig_index] = -1

            def vertex_at(pw, th):
                s_ = float((pw - fr["station"]) @ axis * 1000.0)
                t = _sm((s_ - s0) / (sH - s0))
                base = cA * (1 - t) + cB * t
                pl = (pw - M[:3, 3]) @ Minv[:3, :3].T
                bv = bm.verts.new(Vector(pl.tolist()))
                attach(bv, kd0.find(Vector(pw.tolist()))[1])
                return (bv, s_, th, base)

            def into_hole(loop_verts, hole_sign):
                """Per loop vertex, the unit direction ALONG THE SURFACE into
                the hole: perpendicular to its boundary edges within their
                own faces, pointing away from them. An offset along the limb
                axis instead slid zigzag loop segments over each other (23 of
                24 crossings were strips, T152314Z)."""
                n_ = len(loop_verts)
                P = [M[:3, :3] @ np.array(x.co) + M[:3, 3] for x in loop_verts]
                dirs = [np.zeros(3) for _ in range(n_)]
                for k in range(n_):
                    x, y = loop_verts[k], loop_verts[(k + 1) % n_]
                    e_ = bm.edges.get((x, y))
                    if e_ is None or len(e_.link_faces) != 1:
                        continue
                    g = e_.link_faces[0]
                    gc = M[:3, :3] @ np.array(g.calc_center_median()) + M[:3, 3]
                    gn = M[:3, :3] @ np.array(g.normal)
                    gn = gn / max(float(np.linalg.norm(gn)), 1e-12)
                    # the hole-ward LIMB AXIS projected into this face's plane:
                    # it continues the surface toward the window and cannot
                    # point back over its own face at a zigzag, which the
                    # edge-perpendicular direction did (2 folded strips on
                    # the hand openings, T153400Z)
                    hole = axis * hole_sign
                    d = hole - gn * float(hole @ gn)
                    nd = float(np.linalg.norm(d))
                    if nd > 1e-12:
                        d = d / nd
                        dirs[k] += d
                        dirs[(k + 1) % n_] += d
                out = []
                for d in dirs:
                    nd = float(np.linalg.norm(d))
                    out.append(d / nd if nd > 1e-12 else np.zeros(3))
                return np.array(P), np.array(out)

            def resampled_end(loop_verts, thetas, along_mm, targets):
                """The loop extended ALONG ITS SURFACE into the hole,
                resampled at `targets` angles by linear interpolation along
                the loop in angle. Each vertex takes the largest offset of
                |along_mm|, 70%, 40%, 20% whose path hits no preserved face:
                where the frozen hand folds back beside its opening, a fixed
                2 mm offset put strip triangles through it (T153105Z)."""
                P, D = into_hole(loop_verts, 1.0 if along_mm > 0 else -1.0)
                shrunk = 0
                for k in range(len(P)):
                    chosen = 0.0
                    for frac in (1.0, 0.7, 0.4, 0.2):
                        off = abs(along_mm) * frac / 1000.0
                        o_l = Minv[:3, :3] @ (P[k] + D[k] * 1e-5 - M[:3, 3])
                        d_l = Minv[:3, :3] @ D[k]
                        nd = float(np.linalg.norm(d_l))
                        if nd < 1e-12:
                            break
                        hit = bvh_cur.ray_cast(Vector(o_l.tolist()),
                                               Vector((d_l / nd).tolist()),
                                               off * nd * 1.5)
                        if hit[0] is None:
                            chosen = off
                            break
                    if chosen < abs(along_mm) / 1000.0:
                        shrunk += 1
                    P[k] = P[k] + D[k] * chosen
                end_shrunk[0] += shrunk
                th = np.array(thetas, dtype=np.float64)
                base = th[0]
                rel = (th - base)
                out = []
                for tq in targets:
                    q = (tq - base) % (2 * np.pi)
                    k = int(np.searchsorted(rel, q, side="right")) - 1
                    k0 = k % len(P)
                    k1 = (k + 1) % len(P)
                    r0 = rel[k0]
                    r1 = rel[k1] if k1 != 0 else 2 * np.pi
                    w = 0.0 if r1 <= r0 else (q - r0) / (r1 - r0)
                    pw = P[k0] * (1 - w) + P[k1] * w
                    out.append(vertex_at(pw, tq))
                return out

            def world(c):
                return M[:3, :3] @ np.array(c[0].co) + M[:3, 3]

            uniform = [-np.pi + 2 * np.pi * j / m for j in range(m)]
            regular = [ring_at(s_, uniform) for s_ in st]
            loopP, thP, skewP = conform(prox_loop)
            loopH, thH, skewH = conform(hand_loop)
            CP = resampled_end(loopP, thP, +CONFORM_OFFSET_MM, uniform)
            CH = resampled_end(loopH, thH, -CONFORM_OFFSET_MM, uniform)

            def morph(end_ring, reg_ring):
                d = max(abs(e[1] - r_[1]) for e, r_ in zip(end_ring, reg_ring))
                K = max(0, int(np.ceil(d / MORPH_STEP_MM)) - 1)
                rings_ = [end_ring]
                for k in range(1, K + 1):
                    w = k / (K + 1)
                    rings_.append([vertex_at(world(e) * (1 - w) + world(r_) * w, e[2])
                                   for e, r_ in zip(end_ring, reg_ring)])
                rings_.append(reg_ring)
                return rings_

            morphP = morph(CP, regular[0])
            morphH = morph(CH, regular[-1])[::-1]
            L["morph_rings"] = {"proximal": len(morphP) - 2, "hand": len(morphH) - 2}


            def band_class(s_mid):
                if s_mid < L["cuff_proximal_mm"] - 0.3:
                    return "forearm"
                if s_mid <= L["cuff_distal_mm"] + 0.3:
                    return "cuff"
                if s_mid <= L["wrap_distal_mm"]:
                    return "wrap"
                return "wrist"

            old_p, old_d = W.CUFF_NOW[side]

            def uv_source_s(cls, s):
                if cls == "cuff":
                    # LINEAR, never clamped per corner: a face straddling the
                    # cuff edge had every corner past it clamped to one old
                    # station, collapsing its UVs (102 faces at s=8.0-8.2 mm
                    # on the Left, T152059Z); a few mm of extrapolation is fine
                    k = (s - L["cuff_proximal_mm"]) / (L["cuff_distal_mm"] - L["cuff_proximal_mm"])
                    return old_p + k * (old_d - old_p)
                if cls == "forearm":
                    # MIRRORED about the cut, at half rate: identical to the
                    # preserved skin AT the seam, so the texture is continuous
                    # there (a linear map from 25 mm above made a visible band
                    # and a line at the cut, 2a2b4015), and it reaches only
                    # ~27 mm up the arm, short of the upper-arm band
                    return L["cut_s_mm"] - (s - L["cut_s_mm"]) * FOREARM_MIRROR_RATE
                return None

            def create_face(corners, cls, s_mid):
                vs = [c[0] for c in corners]
                if len({id(x) for x in vs}) != 3:
                    return None
                try:
                    f = bm.faces.new(vs)
                except ValueError:
                    return None
                f.smooth = True
                mat = {"cuff": BODY_MATERIAL, "forearm": BODY_MATERIAL,
                       "wrap": WRAP_MATERIAL, "wrist": SKIN_MATERIAL}[cls]
                f.material_index = slot_index[mat]
                for n, lay in fint.items():
                        if lay is not None:
                            f[lay] = 1 if n == "af_auth" else 0
                f[face_orig] = -1
                src_s = uv_source_s(cls, s_mid)
                if src_s is None:
                    for loop, c in zip(f.loops, corners):
                        loop[uvl].uv = (0.02 + 0.06 * ((c[2] + np.pi) / (2 * np.pi)),
                                        0.02 + (c[1] - s0) / 4000.0)
                    return f
                th_mid = float(np.angle(np.mean([np.exp(1j * c[2]) for c in corners])))
                hit = sample_surface(fr, L, src_s, th_mid, corners[0][3])
                if hit is None:
                    nonlocal_miss[0] += 1
                    for loop in f.loops:
                        loop[uvl].uv = (0.5, 0.5)
                    return f
                tri = hit[1]
                a, b, cc = pts0[lt_verts[tri]]
                nrm = np.cross(b - a, cc - a)
                nrm /= max(np.linalg.norm(nrm), 1e-18)
                uvs_ = []
                for c in corners:
                    s_c = uv_source_s(cls, c[1])
                    pos = fr["station"] + axis * (s_c / 1000.0)
                    off = c[3] - fr["station"]
                    pos = pos + (off - axis * float(off @ axis))
                    d = np.cos(c[2]) * u + np.sin(c[2]) * v
                    den = float(d @ nrm)
                    tt = float((a - pos) @ nrm) / den if abs(den) > 1e-9 else 0.0
                    uvs_.append(tri_uv(tri, pos + d * tt))

                def uv_area(q):
                    return 0.5 * abs((q[1][0] - q[0][0]) * (q[2][1] - q[0][1])
                                     - (q[2][0] - q[0][0]) * (q[1][1] - q[0][1]))

                # ONE UV PER VERTEX, shared by every face that uses it: the
                # per-face map above projects each face onto its OWN source
                # triangle, so two neighbours disagreed at their shared
                # vertices and every triangle read as a separate patch of
                # skin or cuff paint (494c31d9, two mirror-rate attempts did
                # not touch it). The per-face map stays only where the
                # corners straddle a source UV-island seam, which the
                # shared UVs would smear across the atlas.
                per = []
                for c in corners:
                    key = (id(c[0]), cls)
                    if key not in vert_uv:
                        h = sample_surface(fr, L, uv_source_s(cls, c[1]), c[2], c[3])
                        vert_uv[key] = None if h is None else tri_uv(h[1], h[0])
                    per.append(vert_uv[key])
                if all(q is not None for q in per):
                    q_ = np.array(uvs_)
                    diam = max(float(np.linalg.norm(q_[i] - q_[j]))
                               for i in range(3) for j in range(i + 1, 3))
                    dev = max(float(np.linalg.norm(np.asarray(per[i]) - q_[i]))
                              for i in range(3))
                    if dev <= max(2.0 * diam, 1e-4) and uv_area(per) >= 1e-12:
                        uvs_ = [np.asarray(q) for q in per]
                        uv_shared[0] += 1
                    else:
                        uv_island_straddle[0] += 1
                if uv_area(uvs_) < 1e-9:
                    # the one-triangle affine map collapsed this face; sample
                    # each corner on its own hit instead
                    per = []
                    for c in corners:
                        h = sample_surface(fr, L, uv_source_s(cls, c[1]), c[2], c[3])
                        per.append(tri_uv(h[1], h[0]) if h else uvs_[len(per)])
                    uvs_ = per
                    uv_fallbacks[0] += 1
                for loop, q in zip(f.loops, uvs_):
                    loop[uvl].uv = tuple(q)
                return f

            nonlocal_miss = [0]
            uv_fallbacks = [0]
            vert_uv = {}
            uv_shared = [0]
            uv_island_straddle = [0]
            specs = []
            chain = morphP[:-1] + regular + morphH[1:]
            for k in range(len(chain) - 1):
                A_, B_ = chain[k], chain[k + 1]
                s_mid = 0.5 * (A_[0][1] + B_[0][1])
                cls = band_class(s_mid)
                for j in range(m):
                    a0, a1 = A_[j], A_[(j + 1) % m]
                    b0, b1 = B_[j], B_[(j + 1) % m]
                    for tri in ((a0, a1, b1), (a0, b1, b0)):
                        specs.append((list(tri), cls, s_mid, "band"))
            local_axis = (Minv[:3, :3] @ axis)
            local_axis = local_axis / np.linalg.norm(local_axis)
            report = {}
            for tag, loop_verts, thX, C, cls, skew in (
                    ("proximal", loopP, thP, CP, "forearm", skewP),
                    ("hand", loopH, thH, CH, "wrist", skewH)):
                # the ragged loop <-> its own offset, resampled: two curves
                # 2.5 mm apart that follow each other, zipped by angle
                n = len(loop_verts)
                base = C[0][3]
                LC = [loop_corner(x, base) for x in loop_verts]
                ztris, worst = zip_by_angle(thX, [c[2] for c in C])
                for t_ in ztris:
                    corners = [(LC if w == "a" else C)[k] for w, k in t_]
                    specs.append((corners, cls, float(np.mean([c[1] for c in corners])),
                                  "strip-" + tag))
                report[tag] = {"loop_vertices": n, "ring_vertices": m,
                               "strip_triangles": len(ztris),
                               "strip_worst_angle_deg": round(worst, 2),
                               "loop_angle_skew_deg": round(skew, 2),
                               "morph_rings": L["morph_rings"][tag]}
                if worst > STITCH_WORST_DEG:
                    refusals.append("%s %s strip winds %.1f deg (> %.0f)"
                                    % (side, tag, worst, STITCH_WORST_DEG))
            # ORIENTATION, SOLVED OVER TRIANGLE TUPLES before any BMesh face
            # exists: every shared edge must run opposite ways in its two
            # triangles; the seeds are the preserved faces' own direction on
            # each loop edge. (A radial "outward" test left 95 disagreements
            # on strip/bridge triangles, T150503Z; a BMesh walk hung, T142539Z.)
            edge_uses = {}
            for i, (corners, _c, _s, _k) in enumerate(specs):
                ids = [id(c[0]) for c in corners]
                for k in range(3):
                    key = frozenset((ids[k], ids[(k + 1) % 3]))
                    edge_uses.setdefault(key, []).append((i, ids[k], ids[(k + 1) % 3]))
            flip = [None] * len(specs)
            queue = []
            for loop_verts in (loopP, loopH):
                n_ = len(loop_verts)
                for k in range(n_):
                    x, y = loop_verts[k], loop_verts[(k + 1) % n_]
                    e_ = bm.edges.get((x, y))
                    if e_ is None:
                        continue
                    old = [g for g in e_.link_faces]
                    if len(old) != 1:
                        continue
                    gv = list(old[0].verts)
                    j = gv.index(x)
                    old_xy = gv[(j + 1) % len(gv)] == y
                    for (i, p_, q_) in edge_uses.get(frozenset((id(x), id(y))), []):
                        runs_xy = (p_ == id(x))
                        want_flip = (runs_xy == old_xy)
                        if flip[i] is None:
                            flip[i] = want_flip
                            queue.append(i)
                        elif flip[i] != want_flip:
                            orient_conflicts[0] += 1
            head = 0
            while head < len(queue):
                i = queue[head]
                head += 1
                corners = specs[i][0]
                ids = [id(c[0]) for c in corners]
                for k in range(3):
                    p_, q_ = ids[k], ids[(k + 1) % 3]
                    if flip[i]:
                        p_, q_ = q_, p_
                    for (j, pj, qj) in edge_uses[frozenset((p_, q_))]:
                        if j == i:
                            continue
                        need = (pj == p_)       # same direction -> j must flip
                        if flip[j] is None:
                            flip[j] = need
                            queue.append(j)
                        elif flip[j] != need:
                            orient_conflicts[0] += 1
            orient_unreached[0] += sum(1 for f_ in flip if f_ is None)
            for i, (corners, cls_, s_mid_, kind_) in enumerate(specs):
                if flip[i]:
                    corners = [corners[0], corners[2], corners[1]]
                f = create_face(corners, cls_, s_mid_)
                if f:
                    f[kind_layer] = KIND_CODES[kind_] + (10 if side == "Right" else 0)
                    new_faces.append(f)
            sampling_misses += nonlocal_miss[0]
            uv_fallback_total[0] += uv_fallbacks[0]
            uv_sharing[side] = {"faces_vertex_shared": uv_shared[0],
                                "faces_island_straddle_per_face": uv_island_straddle[0]}
            stitch_report[side] = report
        mark("built %d faces" % len(new_faces))

    # ---- verify winding, write back, custom normals -----------------------
    # New faces were wound outward at creation. Verify, in a BOUNDED loop
    # over the new faces only, that every edge they share runs in opposite
    # directions in its two faces (a propagation walk here spun a run at
    # 100% CPU for 29 minutes and was abandoned as a method).
    bm.faces.index_update()
    bm.faces.ensure_lookup_table()
    new_idx = sorted({f.index for f in new_faces if f.is_valid})
    disagree, flips, guard = 0, 0, 0
    for fi in new_idx:
        f = bm.faces[fi]
        vs = list(f.verts)
        for k in range(len(vs)):
            x, y = vs[k], vs[(k + 1) % len(vs)]
            e_ = bm.edges.get((x, y))
            if e_ is None:
                continue
            for g in e_.link_faces:
                if g.index == fi:
                    continue
                gv = list(g.verts)
                j = gv.index(x)
                if gv[(j + 1) % len(gv)] == y:
                    disagree += 1
    unoriented = disagree + orient_conflicts[0] + orient_unreached[0]
    if orient_conflicts[0] or orient_unreached[0]:
        refusals.append("orientation solve: %d conflicts, %d triangles unreached"
                        % (orient_conflicts[0], orient_unreached[0]))
    if disagree:
        refusals.append("%d shared edges run the same way in both faces" % disagree)
    mark("winding verified: %d disagreements over %d new faces" % (disagree, len(new_idx)))
    # ---- station-profile deform weights for every NEW vertex -------------
    arm_obj = obj.find_armature()
    deform_bones = ({b.name for b in arm_obj.data.bones if b.use_deform}
                    if arm_obj is not None else set())
    deform_gi = {vg.index for vg in obj.vertex_groups if vg.name in deform_bones}
    weight_report = {}
    if deform_gi:
        bm.verts.ensure_lookup_table()
        for side, (L, mine) in layouts.items():
            fr = frames[side]
            sgn = 1.0 if side == "Left" else -1.0
            lo = L.get("digest_window_lo_mm", L["cut_s_mm"] - 25.0)
            hi = L["hand_root_s_mm"] + 45.0
            s0v = (pts0 - fr["station"]) @ fr["axis"] * 1000.0
            onside = sgn * pts0[:, 0] > abs(fr["hand_head"][0]) * 0.55
            sel = np.nonzero(onside & (s0v > lo - 10.0) & (s0v < hi + 10.0))[0]
            nb = int(np.ceil((hi - lo + 20.0) / WEIGHT_BIN_MM)) + 1
            gl = sorted(deform_gi)
            col = {g: k for k, g in enumerate(gl)}
            acc = np.zeros((nb, len(gl)))
            cnt = np.zeros(nb)
            for i in sel:
                b = int((s0v[i] - (lo - 10.0)) // WEIGHT_BIN_MM)
                if 0 <= b < nb:
                    cnt[b] += 1
                    for g, w in weights0[i]:
                        if g in col:
                            acc[b, col[g]] += w
            prof = np.where(cnt[:, None] > 0, acc / np.maximum(cnt[:, None], 1), np.nan)
            filled = np.nonzero(cnt > 0)[0]
            for k in range(len(gl)):
                prof[:, k] = np.interp(np.arange(nb), filled, prof[filled, k])
            h = WEIGHT_SMOOTH_BINS // 2
            sm = np.array([prof[max(0, b - h):b + h + 1].mean(axis=0) for b in range(nb)])
            sm = sm / np.maximum(sm.sum(axis=1, keepdims=True), 1e-9)

            def profile_at(sv):
                x = (sv - (lo - 10.0)) / WEIGHT_BIN_MM - 0.5
                return np.array([np.interp(x, np.arange(nb), sm[:, k]) for k in range(len(gl))])

            ls = sorted(loops_by_side.get(side, []), key=lambda x: x["s_mean"])
            if len(ls) != 2:
                continue
            loop_pts, loop_w = [], []
            for lp in ls:
                for bv in lp["verts"]:
                    if not bv.is_valid:
                        continue
                    loop_pts.append(M[:3, :3] @ np.array(bv.co) + M[:3, 3])
                    loop_w.append(np.array([bv[deform].get(g, 0.0) for g in gl]))
            loop_pts = np.array(loop_pts)
            s_prox_top = float(ls[0]["s"].max())
            s_hand_bot = float(ls[1]["s"].min())
            changed, worst_step, ramped = 0, 0.0, 0
            for bv in bm.verts:
                if bv[orig_index] != -1:
                    continue
                pw = M[:3, :3] @ np.array(bv.co) + M[:3, 3]
                if not sgn * pw[0] > abs(fr["hand_head"][0]) * 0.55:
                    continue
                sv = float((pw - fr["station"]) @ fr["axis"] * 1000.0)
                w = profile_at(sv)
                k = int(np.argmin(((loop_pts - pw) ** 2).sum(axis=1))) if len(loop_pts) else None
                wd = L["wrap_distal_mm"]
                if k is not None and sv > wd and s_hand_bot > wd + 1.0:
                    # the PURPLE WRIST is the bend: one smooth ramp from the
                    # wrap's own weights to the hand loop's, over its whole
                    # length (d45's profile switched to the hand within a few
                    # mm and the hand's back folded into the wrap rim at
                    # wrist_bend, 106 -> 412, b19a61c1)
                    # a HINGE at the wrap's distal edge, as d45 bent: the
                    # purple wrist moves with the hand. Smooth fields (the
                    # station profile, a ramp over the whole purple wrist)
                    # crumpled the short wrist on itself at wrist_bend
                    # (af_wrist_skin x af_wrist_skin 123/127 pairs)
                    a = _sm(min(1.0, max(0.0, (sv - wd) / WEIGHT_HINGE_MM)))
                    w = profile_at(wd) * (1.0 - a) + loop_w[k] * a
                    ramped += 1
                else:
                    ds = abs(sv - s_prox_top)
                    a = min(1.0, ds / WEIGHT_LOOP_BLEND_MM)
                    if a < 1.0 and k is not None:
                        w = loop_w[k] * (1.0 - a) + w * a
                w = w / max(float(w.sum()), 1e-9)
                for g in gl:
                    if g in bv[deform]:
                        del bv[deform][g]
                for g, x in zip(gl, w):
                    if x > 1e-4:
                        bv[deform][g] = float(x)
                changed += 1
            weight_report[side] = {"new_vertices_reweighted": changed,
                                   "purple_wrist_ramped": ramped,
                                   "profile_source_vertices": int(len(sel)),
                                   "window_mm": [round(lo, 2), round(hi, 2)]}
    mark("station weights %s" % weight_report)

    mark("writing back")
    bm.verts.layers.int.remove(orig_index)
    bm.verts.layers.int.remove(uid)
    keep_face_orig = [f[face_orig] for f in bm.faces]
    face_kind = [f[kind_layer] for f in bm.faces]
    bm.faces.layers.int.remove(face_orig)
    bm.faces.layers.int.remove(kind_layer)
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    me.update()
    mark("written back")

    # ---- the purple wrist: colour from the hand, the notch faces reassigned
    # The target's wrist is the hand's purple, continuous into it; d45's
    # flat af_wrist_skin was a pale lavender and its leftover wrap faces made
    # a cream zigzag at the hand (034e3afe). af_wrist_skin is used only by
    # wrist faces, so it is the one material this stage may change.
    wrist_colour = {"before": None, "after": None}
    skin_mat = bpy.data.materials.get(SKIN_MATERIAL)
    bsdf = next((n for n in skin_mat.node_tree.nodes
                 if n.bl_idname == "ShaderNodeBsdfPrincipled"), None) if skin_mat else None
    samples = []
    uvh = np.empty(len(me.loops) * 2)
    me.uv_layers["UVMap"].data.foreach_get("uv", uvh)
    uvh = uvh.reshape(-1, 2)
    ptsh = CC._world_points(obj)
    namesh = MD._face_material_names(obj)
    for poly in me.polygons:
        mname = namesh[poly.index]
        if mname not in HAND_MATERIALS:
            continue
        c = ptsh[list(poly.vertices)].mean(axis=0)
        for sd, (L, _m) in layouts.items():
            fr_ = frames[sd]
            sgn = 1.0 if sd == "Left" else -1.0
            if sgn * c[0] <= abs(fr_["hand_head"][0]) * 0.55:
                continue
            sc = float((c - fr_["station"]) @ fr_["axis"] * 1000.0)
            if L["hand_cut_s_mm"] < sc < L["hand_cut_s_mm"] + 18.0:
                mat = bpy.data.materials.get(mname)
                img = next((n.image for n in mat.node_tree.nodes
                            if getattr(n, "image", None) is not None), None) if mat else None
                if img is None or not img.size[0]:
                    continue
                uvc = uvh[list(poly.loop_indices)].mean(axis=0)
                samples.append((img, uvc))
    rgb = []
    pix_cache = {}
    for img, uvc in samples:
        if img.name not in pix_cache:
            arr = np.empty(img.size[0] * img.size[1] * img.channels, dtype=np.float32)
            img.pixels.foreach_get(arr)
            pix_cache[img.name] = arr.reshape(img.size[1], img.size[0], img.channels)
        a_ = pix_cache[img.name]
        x = int((uvc[0] % 1.0) * (a_.shape[1] - 1))
        y = int((uvc[1] % 1.0) * (a_.shape[0] - 1))
        rgb.append(a_[y, x, :3])
    if bsdf is not None and rgb:
        med = np.median(np.array(rgb), axis=0)
        # image pixels of an 8-bit sRGB texture read back display-encoded;
        # a Principled base colour is linear
        lin = np.where(med <= 0.04045, med / 12.92, ((med + 0.055) / 1.055) ** 2.4)
        wrist_colour["before"] = [round(float(x), 4) for x in bsdf.inputs["Base Color"].default_value[:3]]
        bsdf.inputs["Base Color"].default_value = (float(lin[0]), float(lin[1]), float(lin[2]), 1.0)
        wrist_colour["after"] = [round(float(x), 4) for x in lin]
        wrist_colour["hand_samples"] = len(rgb)
    notch = 0
    for poly in me.polygons:
        if namesh[poly.index] in HAND_MATERIALS or namesh[poly.index] == SKIN_MATERIAL:
            continue
        c = ptsh[list(poly.vertices)].mean(axis=0)
        for sd, (L, _m) in layouts.items():
            fr_ = frames[sd]
            sgn = 1.0 if sd == "Left" else -1.0
            if sgn * c[0] <= abs(fr_["hand_head"][0]) * 0.55:
                continue
            sc = float((c - fr_["station"]) @ fr_["axis"] * 1000.0)
            if L["hand_cut_s_mm"] < sc < L["hand_root_s_mm"] + 40.0:
                poly.material_index = slot_index[SKIN_MATERIAL]
                notch += 1
                break
    wrist_colour["notch_faces_reassigned"] = notch
    me.update()
    mark("wrist colour %s" % wrist_colour)

    # custom normals: every surviving corner keeps its ORIGINAL normal (by
    # position key: polygon centroid + vertex position); new corners get a
    # zero vector, which Blender reads as "automatic smooth normal".
    pts_w = CC._world_points(obj)
    lv1 = np.empty(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("vertex_index", lv1)
    custom, kept, missing = [], 0, 0
    for poly, fo in zip(me.polygons, keep_face_orig):
        c = tuple(np.round(pts_w[list(poly.vertices)].mean(axis=0), 6))
        for li in poly.loop_indices:
            n = corner_key0.get((c, tuple(np.round(pts_w[lv1[li]], 6)))) if fo >= 0 else None
            if n is None:
                custom.append((0.0, 0.0, 0.0))
                if fo >= 0:
                    missing += 1
            else:
                custom.append(tuple(float(x) for x in n))
                kept += 1
    me.normals_split_custom_set(custom)
    me.update()
    cn1 = np.array([tuple(n.vector) for n in me.corner_normals], dtype=np.float64)
    worst_dev, idx_ = 0.0, 0
    for poly, fo in zip(me.polygons, keep_face_orig):
        for li in poly.loop_indices:
            want_n = custom[li]
            if want_n != (0.0, 0.0, 0.0):
                d = float(np.degrees(np.arccos(np.clip(np.dot(cn1[li], want_n), -1, 1))))
                worst_dev = max(worst_dev, d)
    normals_report = {"preserved_corners_kept": kept,
                      "window_edge_corners_without_key": missing,
                      "worst_preserved_deviation_deg": round(worst_dev, 3)}
    mark("custom normals restored: %s" % normals_report)

    # ---- measurements and gates -----------------------------------------
    pts1 = CC._world_points(obj)
    tris1 = CC._triangles(obj)
    bm2 = bmesh.new(); bm2.from_mesh(me)
    topo1 = CC._topology(bm2); bm2.free()
    crossings1 = CC._crossing_keys(pts1, tris1)
    new_cross_keys = sorted(crossings1 - crossings0)
    new_cross = len(new_cross_keys)
    tri_cent = {tuple(np.round(pts1[t_].mean(axis=0), 4)): k for k, t_ in enumerate(tris1)}
    me.calc_loop_triangles()
    lt_poly1 = [t.polygon_index for t in me.loop_triangles]
    hand_mask1 = np.zeros(len(me.vertices), dtype=bool)
    names1 = MD._face_material_names(obj)
    for poly in me.polygons:
        if names1[poly.index] in HAND_MATERIALS:
            hand_mask1[list(poly.vertices)] = True
    hand_digest1 = W._h(np.sort(np.round(pts1[hand_mask1], 6), axis=0))
    uvl1 = me.uv_layers.active
    # A UV face is COLLAPSED when its UV area is tiny RELATIVE TO ITS
    # SURFACE AREA, not below an absolute number: the rebuild's rim rings are
    # deliberately ~0.6 mm wide, and T150846Z flagged 122 of them under the
    # absolute 1e-9 threshold. Exact zero still fails outright.
    uv_all = np.empty(len(me.loops) * 2)
    me.uv_layers["UVMap"].data.foreach_get("uv", uv_all)
    uv_all = uv_all.reshape(-1, 2)
    dens, zero_uv = {}, set()
    for poly in me.polygons:
        li = list(poly.loop_indices)
        q = uv_all[li]
        ua = 0.5 * abs(float(np.dot(q[:, 0], np.roll(q[:, 1], -1))
                             - np.dot(q[:, 1], np.roll(q[:, 0], -1))))
        pp = pts1[list(poly.vertices)]
        sa = 0.5 * float(np.linalg.norm(np.cross(pp[1] - pp[0], pp[2] - pp[0])))
        if ua < 1e-14:
            zero_uv.add(poly.index)
        if sa > 1e-12:
            dens[poly.index] = ua / sa
    body_idx = slot_index[BODY_MATERIAL]
    ref = [dv for fi, dv in dens.items()
           if keep_face_orig[fi] >= 0 and me.polygons[fi].material_index == body_idx]
    med_density = float(np.median(ref)) if ref else 0.0
    collapsed = {fi for fi, dv in dens.items()
                 if keep_face_orig[fi] < 0 and med_density > 0 and dv < 0.01 * med_density
                 and me.polygons[fi].material_index == body_idx}
    degen_set = zero_uv | collapsed
    degenerate1 = len(degen_set)
    dmask1 = donor_mask(me)
    def describe(fi):
        poly = me.polygons[fi]
        c = pts1[list(poly.vertices)].mean(axis=0)
        code = face_kind[fi] if fi < len(face_kind) else 0
        side_ = "Right" if code >= 10 else ("Left" if code else None)
        kind_ = KIND_NAMES.get(code % 10) if code else "preserved"
        out = {"face": fi, "kind": kind_, "side": side_,
               "material": names1[fi] if fi < len(names1) else None,
               "centroid_m": [round(float(x), 4) for x in c]}
        for sd, fr_ in frames.items():
            sgn = 1.0 if sd == "Left" else -1.0
            if sgn * c[0] > 0:
                out["s_mm_" + sd] = round(float((c - fr_["station"]) @ fr_["axis"] * 1000.0), 2)
        return out

    degen_by = {"new": 0, "donor_region": 0, "other": 0}
    degen_samples = []
    for fi in sorted(degen_set):
        poly = me.polygons[fi]
        if keep_face_orig[fi] < 0:
            degen_by["new"] += 1
        elif dmask1[list(poly.vertices)].any():
            degen_by["donor_region"] += 1
        else:
            degen_by["other"] += 1
        if len(degen_samples) < 40:
            degen_samples.append(describe(fi))

    def region(lo, hi):
        a0 = np.all((pts0 >= lo) & (pts0 <= hi), axis=1)
        a1 = np.all((pts1 >= lo) & (pts1 <= hi), axis=1)
        k0 = np.sort(np.round(pts0[a0], 6), axis=0)
        k1 = np.sort(np.round(pts1[a1], 6), axis=0)
        return {"vertices": int(a0.sum()),
                "unchanged": bool(k0.shape == k1.shape and np.array_equal(k0, k1)),
                "moved_inside": 0 if (k0.shape == k1.shape and np.array_equal(k0, k1)) else 1}
    off = np.asarray(geo["interfaces"]["frame"]["candidate_to_master_offset_m"])
    medallion = region(np.array([-0.047, -0.40, 0.3826 - 0.047]) + off,
                       np.array([0.047, -0.10, 0.3826 + 0.047]) + off)
    pendant = region(np.array([-0.022, -1.0, 0.235]) + off,
                     np.array([0.022, -0.19, 0.340]) + off)

    outside1 = outside_digests(pts1, me)
    snap_after = W.snapshot(obj, rig)
    def _no_skin(mats):
        return {k: v for k, v in (mats or {}).items() if k != SKIN_MATERIAL}
    diff_global = [k for k in ("objects", "images", "bones", "pose",
                               "material_slots", "vertex_groups")
                   if snap_before.get(k) != snap_after.get(k)]
    if _no_skin(snap_before.get("materials")) != _no_skin(snap_after.get("materials")):
        diff_global.append("materials (other than %s)" % SKIN_MATERIAL)

    measured = {}
    for side, (L, mine0) in layouts.items():
        fr = frames[side]
        sgn = 1.0 if side == "Left" else -1.0
        mine1 = (sgn * pts1[:, 0] > abs(fr["hand_head"][0]) * 0.55) & ~hand_mask1
        prof = W.measure_profile(pts1, mine1, fr, L["cut_s_mm"], L["hand_root_s_mm"], step=1.0)
        rows = [r for r in prof if "r_mean_mm" in r
                and L["cuff_proximal_mm"] <= r["s_mm"] <= L["cuff_distal_mm"]]
        fore = [r["r_mean_mm"] for r in prof if "r_mean_mm" in r
                and L["cuff_proximal_mm"] - 12 <= r["s_mm"] <= L["cuff_proximal_mm"] - 5]
        med = W.running_median([r["r_mean_mm"] for r in rows], 3)
        flare = (max(med) / float(np.mean(fore))) if med and fore else None
        wrap = [r["r_mean_mm"] for r in prof if "r_mean_mm" in r
                and L["cuff_distal_mm"] + 3 <= r["s_mm"] <= L["wrap_distal_mm"] - 2]
        purple = [r for r in prof if "r_mean_mm" in r
                  and L["wrap_distal_mm"] + 2 <= r["s_mm"] <= L["hand_root_s_mm"] - 2]
        narrow = min(purple, key=lambda r: r["r_mean_mm"]) if purple else None
        measured[side] = {"profile": prof, "flare": round(flare, 4) if flare else None,
                          "wrap_mean_mm": round(float(np.mean(wrap)), 3) if wrap else None,
                          "narrow_point": narrow, "hand_root_mm": round(L["hand_root_mm"], 3)}

    def gate(name, ok, detail, unmeasured=False):
        return {"gate": name, "status": ("UNMEASURED" if unmeasured else
                                         ("PASS" if ok else "FAIL")), "measured": detail}

    new_mats = sorted({names1[p.index] for p in me.polygons
                       if keep_face_orig[p.index] < 0})
    gates = [
        gate("triangle_ceiling", len(tris1) <= CEILING,
             {"after": len(tris1), "ceiling": CEILING, "before": len(tris0)}),
        gate("budget_margin", bool(choice) and (len(tris1) - tris_left) * (1 + MARGIN)
             <= available, budget),
        gate("single_closed_manifold_shell",
             topo1["components"] == 1 and topo1["boundary_edges"] == 0
             and topo1["non_manifold_edges"] == 0, topo1),
        gate("no_new_self_intersections", new_cross == 0,
             {"before": len(crossings0), "after": len(crossings1), "new": new_cross,
              "pairs": [[describe(lt_poly1[tri_cent[a_]]) if a_ in tri_cent else list(a_),
                         describe(lt_poly1[tri_cent[b_]]) if b_ in tri_cent else list(b_)]
                        for a_, b_ in new_cross_keys[:20]]}),
        gate("no_degenerate_uv_faces", degenerate1 == 0,
             {"faces": degenerate1, "exact_zero": len(zero_uv),
              "collapsed_relative_to_surface": len(collapsed),
              "median_body_uv_density": med_density,
              "rule": "exact-zero UV area, or a new body-material face whose UV "
                      "area / surface area is below 1% of the preserved body median",
              "by_region": degen_by, "samples": degen_samples}),
        gate("new_faces_use_only_named_materials",
             set(new_mats) <= {BODY_MATERIAL, WRAP_MATERIAL, SKIN_MATERIAL},
             {"materials": new_mats}),
        gate("uv_sampling_hit_the_source", sampling_misses == 0,
             {"misses": sampling_misses}),
        gate("winding_consistent_with_neighbours", unoriented == 0,
             {"shared_edges_disagreeing": disagree,
              "solve_conflicts": orient_conflicts[0],
              "solve_unreached": orient_unreached[0],
              "uv_per_corner_fallbacks": uv_fallback_total[0]}),
        gate("outside_window_faces_uvs_materials_weights_unchanged",
             outside1 == outside0, {"before": outside0, "after": outside1}),
        gate("preserved_custom_normals_kept", worst_dev <= 1.0, normals_report),
        gate("hands_unchanged", hand_digest1 == hand_digest0,
             {"hand_vertices": int(hand_mask.sum())}),
        gate("medallion_region_unchanged", W.region_unchanged(medallion), medallion),
        gate("pendant_region_unchanged", W.region_unchanged(pendant), pendant),
        gate("objects_materials_images_rig_unchanged", not diff_global,
             {"changed": diff_global,
              "scoped_change": {"material": SKIN_MATERIAL, "base_colour": wrist_colour}}),
    ]
    for side in SIDES:
        if side not in measured:
            gates.append(gate("%s_built" % side, False, "no layout"))
            continue
        m_ = measured[side]
        gates.append(gate("%s_flare_at_most_%.2f" % (side, W.FLARE_MAX),
                          m_["flare"] is not None and m_["flare"] <= W.FLARE_MAX,
                          {"flare": m_["flare"]}, unmeasured=m_["flare"] is None))
        nar = m_["narrow_point"]
        gates.append(gate("%s_wrist_narrows_before_the_hand" % side,
                          bool(nar) and nar["r_mean_mm"] < m_["hand_root_mm"]
                          and (m_["wrap_mean_mm"] or 0) > nar["r_mean_mm"],
                          {"narrow": nar, "wrap_mean_mm": m_["wrap_mean_mm"],
                           "hand_root_mm": m_["hand_root_mm"]}, unmeasured=not nar))
    refusals += ["gate %s FAILED" % g["gate"] for g in gates if g["status"] == "FAIL"]
    mark("gates: %d FAIL" % sum(1 for g in gates if g["status"] == "FAIL"))

    stem = "candidate" if not refusals else "REFUSED-cuff-rebuild-diagnostic"
    out_blend = out_dir / ("%s.blend" % stem)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), copy=True)
    cand_sha, cand_size = common.sha256_file(out_blend)
    mark("%s saved %s" % (stem, cand_sha[:12]))

    plan, cand_rows, parent_rows, render_error = None, {}, {}, None
    try:
        CC._rest(rig)
        centre = CC._world_points(obj).mean(axis=0).tolist()
        plan = W.camera_plan(stations_centre, centre, frames,
                             {s: L for s, (L, _) in layouts.items()})
        # donor proof: the reclaimed trousers from every canonical side
        legs = pts0[[i for i in range(len(pts0))
                     if sum(w for g, w in weights0[i] if g in donor_gi) >= 0.6]]
        lc = legs.mean(axis=0).tolist() if len(legs) else centre
        for name, direction, aim, frame, tr in (
                ("full-back", (0.0, 1.0, 0.06), centre, 1.95, ["textured", "clay"]),
                ("full-profile-left", (1.0, -0.05, 0.04), centre, 1.95, ["textured", "clay"]),
                ("legs-front", (0.0, -1.0, 0.08), lc, 0.95, ["textured", "clay", "wireframe"]),
                ("legs-back", (0.0, 1.0, 0.08), lc, 0.95, ["textured", "clay", "wireframe"])):
            plan.append({"name": name, "aim": list(aim), "direction": list(direction),
                         "frame_m": frame, "treatments": tr})
        cand_rows = W.render_set(plan, board_root / "candidate", "new")
        bpy.ops.wm.read_homefile(use_empty=True)
        bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
        CC._rest(next(o for o in bpy.data.objects if o.type == "ARMATURE"))
        parent_rows = W.render_set(plan, board_root / "parent-d45", "d45")
        mark("boards %d + %d" % (len(cand_rows), len(parent_rows)))
    except Exception as exc:                                  # pragma: no cover
        import traceback
        render_error = traceback.format_exc()
        refusals.append("rendering failed: %s" % exc)

    common.write_json_lf(out_dir / "parent-render-receipt.json",
                         {"schema": "af-lord-z-render-receipt/1",
                          "candidate": {"path": str(subject), "sha256": subject_sha},
                          "images": parent_rows, "camera_plan": plan})
    frames_out = {sd: {"station": fr_["station"].tolist(), "axis": fr_["axis"].tolist()}
                  for sd, fr_ in frames.items()}
    clean_layouts = {s: {k: (round(v, 4) if isinstance(v, float) else v)
                         for k, v in L.items() if not k.startswith("_")}
                     for s, (L, _) in layouts.items()}
    receipt = {
        "schema": SCHEMA, "operation_id": str(job.get("operation_id") or "unset"),
        "verdict": "CUFF_REBUILD_CANDIDATE_BUILT" if not refusals else "REFUSED",
        "subject": {"path": str(subject), "sha256": subject_sha},
        "candidate": {"path": str(out_blend), "sha256": cand_sha, "bytes": cand_size,
                      "approves": "NOTHING"},
        # the chain block downstream stages read (unity_export): this stage is
        # a correction downstream of the rig bind, and names its output
        "output": ({"path": str(out_blend), "sha256": cand_sha, "armature": rig_name,
                    "mesh": mesh_name} if not refusals else None),
        "images": cand_rows, "camera_plan": plan,
        "parent_render_receipt": str(out_dir / "parent-render-receipt.json"),
        "render_error": render_error,
        "ledger": {"layouts": clean_layouts, "frames": frames_out, "cut": cut_report,
                   "end_offsets_shrunk": end_shrunk[0],
                   "uv_sharing": uv_sharing,
                   "station_weights": weight_report,
                   "budget": budget, "stitch": stitch_report,
                   "measured": measured, "gates": gates,
                   "target_proportions": props,
                   "unmeasured": {"visual_appearance": "Gary judges",
                                  "deformation": "not in this stage",
                                  "custom_normals": "new corners use automatic normals"}},
        "refusals": refusals,
        "approves": "NOTHING. A technical pass is not a visual approval.",
        "timeline": timeline, "seconds": round(time.time() - started, 1),
    }
    MD._write_receipt(job, out_dir, receipt)
    return receipt
