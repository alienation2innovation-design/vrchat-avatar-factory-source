"""ONE neutral clay wrist/cuff candidate from d45, geometry only.

WHAT GARY REFUSED ON d45 (TECHNICAL_PASS, VISUAL_REFUSED): the cuff is
oversized and reaches too far up the forearm, the cream wrap is an
enormous tube, the purple wrist is effectively absent, the borders are
jagged. Measured on d45's own receipt, the section MEAN radius falls
steadily from ~44.7 mm under the cuff through ~37 mm along the wrap to
32.2 mm at the hand root -- one tapering tube with no wrist at all.

WHAT THIS STAGE DOES. It re-profiles the forearm/cuff/wrap/wrist
neighbourhood RADIALLY about a named centreline -- the limb axis from
the LowerArm head to the Hand head, with section centres blended between
two measured untouched rings -- and moves no vertex along the axis. No
face, edge, UV, material, weight or shape-key delta is created or
destroyed; shape keys move WITH the Basis so every delta is preserved.
Everything outside the moved set is hashed before and after.

HOW THE LAYOUT IS CHOSEN (every input recorded in the receipt):
  * anchor: the OBSERVED hand root -- the proximal extent of the frozen
    five-digit hand's own material, on each side;
  * cuff length: 0.80 of d45's mean cuff length, the same both sides.
    A DESIGN DECISION taken from Gary's refusal ("oversized", "extends
    too far proximally"), not from the target: measured along the arm
    the target's cuff is NOT shorter relative to wrist or hand scale, and
    the elbow-relative coverage that would say how much is UNMEASURED
    (WRIST-PLAN-SUPERSESSION-2026-09-24). The receipt says so;
  * cuff-to-hand gap: 0.721 x cuff length, and wrap : purple wrist
    0.505 : 0.495 of it -- the target's own proportions along each arm's
    axis (wrist-packet/target-quantities.json), averaged over both arms;
  * radii: cuff mean = hand-root mean / 0.874, wrap = 0.846 x cuff,
    wrist minimum = hand-root / 1.113 -- target cross-section ratios,
    which do not depend on the elbow or the slant;
  * flare: cuff maximum INCLUDING its rims = 0.965 x the forearm just
    proximal of it (Gary's ruling; never above 0.98);
  * cross-section SHAPE: the limb's own ellipse, morphed from the
    untouched forearm ring to the frozen hand-root ring.

NOTHING HERE IS A VISUAL PASS. Texture is NOT re-authored: the cuff and
wrap paint stays on the faces that carried it on d45, so textured views
show d45's paint on the new shape. Clay is the decision surface, and
Gary makes the decision.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import wrist_material_diagnostic as MD
from blender_scripts.authoring.lord_z import wrist_corrected_candidate as CC

SCHEMA = "af-lord-z-wrist-clay-receipt/1"
SIDES = ("Left", "Right")
STATION_T = {"Left": 0.7375, "Right": 0.779167}
HAND_MATERIALS = ("Material_0", "Material_0.001")
INTERFACE_REL = "contracts/components/lord-z/pre-authoring-geometry.json"
TARGET_QUANTITIES_REL = "docs/r14/evidence/phase-2/wrist-packet/target-quantities.json"
OWNERSHIP_REL = "docs/r14/evidence/phase-2/wrist-packet/lane-b-candidate-ownership.json"
CEILING = 70000

#: d45's cuff edges on the limb axis, from Lane B's metallic-step
#: measurement. DECLARED: used to state how far the edge moves and to
#: place the untouched forearm reference, never as a gate input.
CUFF_NOW = {"Left": (-130.244, -14.122), "Right": (-140.353, -14.371)}

CUFF_SHORTENING = 0.80
FLARE_TARGET = 0.965
FLARE_MAX = 0.98
#: PROFILE v2/v3 (2026-09-25). v1 (candidate 5dc62cba, TECHNICAL_PASS /
#: VISUAL_PENDING) let the cuff dissolve into the tapering forearm:
#: no legible rim at either edge. v2 builds the cuff as a GARMENT --
#: a short crease where the skin meets its proximal edge, narrow raised
#: piping at both edges, a crisp step down onto the wrap -- and shortens
#: the cuff-to-hand transition and strengthens the wrist.
PROFILE_VERSION = "v3"
#: v3: MESH-RESOLVABLE features. v2's piping (sigma 1.0 mm) and 2 mm steps
#: were narrower than one triangle -- the mesh here is an irregular
#: triangulation with ~7-10 mm edges along the arm (candidate e4f1c239's
#: own cuff-edge wireframe), so radial re-profiling aliased them away.
#: A trim band of ~7 mm and 6 mm steps are what these vertices can carry.
#: The narrowest feature these vertices can carry: ~7-10 mm triangle
#: edges along the arm (e4f1c239's cuff-edge wireframe). Every designed
#: feature must be at least this wide (tests pin it).
MIN_FEATURE_MM = 6.0
RIM_HEIGHT_MM = 3.5        # trim band at both cuff edges (target: raised gold trim)
RIM_SIGMA_MM = 3.0
RIM_INSET_MM = 3.5         # trim-band centre, inside the cuff edge
CREASE_MM = 5.0            # the skin descends into the cuff edge over this span
STEP_HALF_MM = 3.0         # half-width of the cuff->wrap and wrap->skin steps
WRAP_TO_SKIN_MM = 2.5      # the purple wrist starts this far below the wrap
#: The gap uses the target arm with the SHORTER measured cuff-to-hand gap
#: (min over arms) -- the visual ruling found the transition too long.
GAP_RULE = "min_over_arms"
#: DECLARED beyond the target's 1.11: the visual ruling found the wrist
#: taper too subtle at 1.11.
HAND_OVER_WRIST = 1.15
MIN_BINS = 12              # of 24 angular bins, for a section radius
WRIST_MIN_AT = 0.35        # fraction of the purple wrist from the hand root
REFERENCE_GAP_MM = 26.0    # forearm reference ring: this far proximal of d45's rim
FOREARM_BLEND_MM = 10.0
HAND_BLEND_MM = 5.0


# -- target proportions, read and hashed ------------------------------

def target_proportions(repo_root) -> dict:
    """The target's own ratios, OBSERVED on the target image by the
    wrist-packet instrument (arm-axis, de-slanted), averaged over arms."""
    path = Path(repo_root) / TARGET_QUANTITIES_REL
    raw = path.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    per_arm = {}
    for arm, a in doc["arms"].items():
        bands = a["bands_distal_to_proximal"]
        pale = next(b for b in bands if b["class"] == "pale")
        cuff = next(b for b in bands if b["class"] == "cuff")
        root = a["hand_root"]["axial_px_from_extremity"]
        gap = cuff["axial_from_extremity_mm_px"][0] - root
        per_arm[arm] = {
            "gap_over_cuff": gap / cuff["axial_length_px"],
            "wrap_over_gap": pale["axial_length_px"] / gap,
            "hand_root_over_cuff_diameter":
                a["hand_root"]["diameter_px"] / cuff["diameter_mean_px"],
            "wrap_over_cuff_diameter":
                pale["diameter_mean_px"] / cuff["diameter_mean_px"],
            "hand_root_over_wrist_diameter":
                a["hand_root"]["diameter_px"] / a["wrist"]["diameter_px"],
        }
    keys = next(iter(per_arm.values())).keys()
    mean = {k: float(np.mean([v[k] for v in per_arm.values()])) for k in keys}
    spread = {k: float(np.ptp([v[k] for v in per_arm.values()])) for k in keys}
    return {"source": {"path": TARGET_QUANTITIES_REL,
                       "sha256": hashlib.sha256(raw).hexdigest()},
            "tag": "OBSERVED_ON_TARGET_IMAGE",
            "per_arm": per_arm, "mean": mean, "arm_spread": spread}


# -- whole-file preservation snapshot ---------------------------------

def _h(arr) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def snapshot(obj, rig, moved=()):
    """Digests of everything this stage must NOT change.

    Coordinates are digested for every vertex OUTSIDE `moved`; shape keys
    as DELTAS from the Basis for every vertex, so moving a Basis vertex
    and its keys together is proved to preserve every delta.
    """
    import bpy
    me = obj.data
    n = len(me.vertices)
    keep = np.ones(n, dtype=bool)
    if len(moved):
        keep[np.asarray(sorted(moved), dtype=np.int64)] = False
    co = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    out = {"vertices": n, "edges": len(me.edges), "faces": len(me.polygons),
           "coords_outside_scope": _h(np.round(co[keep], 7)),
           "vertices_outside_scope": int(keep.sum())}
    lv = np.empty(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("vertex_index", lv)
    out["loop_vertices"] = _h(lv)
    ev = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", ev)
    out["edge_vertices"] = _h(ev)
    mi = np.empty(len(me.polygons), dtype=np.int64)
    me.polygons.foreach_get("material_index", mi)
    out["face_material_index"] = _h(mi)
    out["material_slots"] = [s.material.name if s.material else None
                             for s in obj.material_slots]
    uvs = {}
    for layer in me.uv_layers:
        a = np.empty(len(me.loops) * 2, dtype=np.float64)
        layer.data.foreach_get("uv", a)
        uvs[layer.name] = _h(np.round(a, 7))
    out["uv_layers"] = uvs
    groups = [g.name for g in obj.vertex_groups]
    rows = []
    for v in me.vertices:
        rows.append(tuple(sorted((g.group, round(float(g.weight), 7))
                                 for g in v.groups)))
    out["vertex_groups"] = groups
    out["weights"] = hashlib.sha256(repr(rows).encode()).hexdigest()
    keys = {}
    if me.shape_keys:
        basis = me.shape_keys.reference_key
        b = np.empty(n * 3, dtype=np.float64)
        basis.data.foreach_get("co", b)
        for kb in me.shape_keys.key_blocks:
            k = np.empty(n * 3, dtype=np.float64)
            kb.data.foreach_get("co", k)
            keys[kb.name] = {"delta": _h(np.round(k - b, 7)),
                             "relative_to": kb.relative_key.name}
        out["basis_equals_mesh"] = bool(np.allclose(b.reshape(-1, 3), co,
                                                    atol=1e-7))
    out["shape_keys"] = keys
    out["attributes"] = sorted((a.name, a.domain, a.data_type)
                               for a in me.attributes)
    objects = {}
    for o in bpy.data.objects:
        objects[o.name] = {
            "type": o.type,
            "parent": o.parent.name if o.parent else None,
            "matrix_world": [round(float(x), 7) for row in o.matrix_world
                             for x in row],
            "modifiers": [(m.name, m.type,
                           getattr(getattr(m, "object", None), "name", None))
                          for m in o.modifiers],
        }
    out["objects"] = objects
    mats = {}
    for m in bpy.data.materials:
        nodes = []
        if m.use_nodes and m.node_tree:
            for nd in m.node_tree.nodes:
                img = getattr(nd, "image", None)
                nodes.append((nd.name, nd.bl_idname,
                              img.name if img else None))
            links = sorted((l.from_node.name, l.from_socket.identifier,
                            l.to_node.name, l.to_socket.identifier)
                           for l in m.node_tree.links)
        else:
            links = []
        mats[m.name] = hashlib.sha256(
            repr((sorted(nodes), links)).encode()).hexdigest()
    out["materials"] = mats
    imgs = {}
    for im in bpy.data.images:
        if im.type != "IMAGE":
            continue
        entry = {"filepath": im.filepath, "size": list(im.size),
                 "packed": bool(im.packed_file)}
        if im.size[0] and im.size[1]:
            px = np.empty(im.size[0] * im.size[1] * im.channels,
                          dtype=np.float32)
            im.pixels.foreach_get(px)
            entry["pixels"] = _h(px)
        imgs[im.name] = entry
    out["images"] = imgs
    bones = []
    for b in rig.data.bones:
        bones.append((b.name, tuple(round(float(x), 7) for x in b.head_local),
                      tuple(round(float(x), 7) for x in b.tail_local)))
    out["bones"] = hashlib.sha256(repr(bones).encode()).hexdigest()
    pose = []
    for pb in rig.pose.bones:
        pose.append((pb.name,
                     tuple(round(float(x), 7) for x in pb.location),
                     tuple(round(float(x), 7) for x in pb.rotation_quaternion),
                     tuple(round(float(x), 7) for x in pb.rotation_euler),
                     tuple(round(float(x), 7) for x in pb.scale)))
    out["pose"] = hashlib.sha256(repr(pose).encode()).hexdigest()
    return out


def snapshot_diff(before, after) -> list:
    diffs = []
    for key in sorted(set(before) | set(after)):
        if before.get(key) != after.get(key):
            diffs.append(key)
    return diffs


def running_median(values, w=5):
    """w-wide running median: a one-station spike cannot become an extremum."""
    h = w // 2
    return [float(np.median(values[max(0, i - h):i + h + 1]))
            for i in range(len(values))]


def region_unchanged(region) -> bool:
    """AN EMPTY REGION PROVES NOTHING. A preservation box holding zero
    vertices (wrong frame, wrong units) must fail, never read as kept."""
    return (region.get("vertices", 0) > 0 and bool(region.get("unchanged"))
            and region.get("moved_inside", 1) == 0)


# -- geometry helpers --------------------------------------------------

def _side_frame(rig, side):
    A = np.array(rig.matrix_world, dtype=np.float64)
    lo = np.array(rig.data.bones[side + "LowerArm"].head_local,
                  dtype=np.float64) @ A[:3, :3].T + A[:3, 3]
    hd = np.array(rig.data.bones[side + "Hand"].head_local,
                  dtype=np.float64) @ A[:3, :3].T + A[:3, 3]
    chord = hd - lo
    axis = chord / float(np.linalg.norm(chord))
    station = lo + chord * STATION_T[side]
    u, v = CC._frame(axis)
    return {"axis": axis, "station": station, "u": u, "v": v,
            "hand_head": hd, "lower_arm_head": lo}


def _ring_shape(pts, sel, station, centre, axis, u, v, at_mm, slab=3.0):
    """Normalised r(theta)/mean and the mean, of one section."""
    s = (pts - station) @ axis * 1000.0
    near = sel & (np.abs(s - at_mm) <= slab)
    if int(near.sum()) < 12:
        return None, None
    dc = pts[near] - centre
    radial = dc - np.outer(dc @ axis, axis)
    theta = np.arctan2(radial @ v, radial @ u)
    r = np.linalg.norm(radial, axis=1)
    nb = 24
    idx = np.clip(((theta + np.pi) / (2 * np.pi) * nb).astype(int), 0, nb - 1)
    cs, vs = [], []
    for b in range(nb):
        m = idx == b
        if m.any():
            cs.append(-np.pi + (b + 0.5) * 2 * np.pi / nb)
            vs.append(float(np.median(r[m])))
    if len(cs) < 8:
        return None, None
    mean = float(np.mean(vs))
    f = CC._periodic(np.asarray(cs), np.asarray(vs) / mean)
    return f, mean


def _smooth(t):
    t = min(max(float(t), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def _bump(s, at, height, sigma):
    return height * float(np.exp(-((s - at) / sigma) ** 2))


def profile_mm(s, L):
    """Target MEAN radius (mm) at axial station s (mm), for layout L.

    v2: forearm skin -> a short crease into the cuff edge -> the cuff as
    a flat band with narrow raised piping at BOTH edges -> a crisp step
    down onto the wrap -> the wrap -> a step down onto the purple wrist
    -> the wrist narrows -> it widens into the frozen hand root."""
    Rf, Rc, Rw, Rm, RH = (L["forearm_at_cuff_mm"], L["cuff_mm"],
                          L["wrap_mm"], L["wrist_min_mm"], L["hand_root_mm"])
    sP, sD, sW, sM, sH = (L["cuff_proximal_mm"], L["cuff_distal_mm"],
                          L["wrap_distal_mm"], L["wrist_min_s_mm"],
                          L["hand_root_s_mm"])
    sR, RR = L["reference_s_mm"], L["reference_mm"]
    rim = L["rim_mm"]
    pipe_p, pipe_d = sP + RIM_INSET_MM, sD - RIM_INSET_MM

    def piping(x):
        return (_bump(x, pipe_p, rim, RIM_SIGMA_MM)
                + _bump(x, pipe_d, rim, RIM_SIGMA_MM))

    if s <= sP - CREASE_MM:                             # forearm skin
        t = _smooth((s - sR) / max(sP - CREASE_MM - sR, 1e-6))
        return RR * (1 - t) + Rf * t
    if s <= sP:                                         # crease into the edge
        t = _smooth((s - (sP - CREASE_MM)) / CREASE_MM)
        return Rf * (1 - t) + (Rc - 1.0) * t + piping(s)
    if s <= sP + 2.0:                                   # onto the band
        t = _smooth((s - sP) / 2.0)
        return (Rc - 1.0) * (1 - t) + Rc * t + piping(s)
    if s <= sD - STEP_HALF_MM:                          # cuff band
        return Rc + piping(s)
    if s <= sD + STEP_HALF_MM:                          # crisp step to the wrap
        t = _smooth((s - (sD - STEP_HALF_MM)) / (2 * STEP_HALF_MM))
        return Rc * (1 - t) + Rw * t + piping(s)
    skin_top = min(Rw - WRAP_TO_SKIN_MM, max(RH, Rm + 0.5))
    if s <= sW - STEP_HALF_MM:                          # wrap
        return Rw + piping(s)
    if s <= sW + STEP_HALF_MM:                          # step onto the wrist
        t = _smooth((s - (sW - STEP_HALF_MM)) / (2 * STEP_HALF_MM))
        return Rw * (1 - t) + skin_top * t
    if s <= sM:                                         # the wrist narrows
        t = _smooth((s - (sW + STEP_HALF_MM))
                    / max(sM - (sW + STEP_HALF_MM), 1e-6))
        return skin_top * (1 - t) + Rm * t
    t = _smooth((s - sM) / max(sH - sM, 1e-6))          # out to the hand
    return Rm * (1 - t) + RH * t


def plan_side(side, fr, pts, mine, hand_side, props, cuff_len_mm):
    """Measure one side and lay it out. Returns (layout, refusal)."""
    s_all = (pts - fr["station"]) @ fr["axis"] * 1000.0
    hs = s_all[hand_side]
    if hs.size < 50:
        return None, "%s: too few hand-material vertices to find the hand root" % side
    s_H = float(np.percentile(hs, 2.0))
    prox_now, dist_now = CUFF_NOW[side]
    s_R = prox_now - REFERENCE_GAP_MM
    # The forearm reference ring is on SPARSE mesh (a few vertices per mm
    # proximal of the old rim), so the slab widens until a ring can be
    # fitted; the slab used is recorded.
    g_R = R_R = sec_R = None
    forearm_tried = []
    for slab in (3.0, 6.0, 9.0, 12.0):
        n = int(np.sum(mine & (np.abs(s_all - s_R) <= slab)))
        forearm_tried.append("s=%.1f+-%.0f n=%d" % (s_R, slab, n))
        sec = CC._section(pts, mine, fr["station"], fr["axis"], s_R,
                          band_mm=slab)
        if sec is None:
            continue
        g, R = _ring_shape(pts, mine, fr["station"], sec["centroid"],
                           fr["axis"], fr["u"], fr["v"], s_R, slab=slab)
        if g is not None:
            g_R, R_R, sec_R = g, R, sec
            forearm_ring_source = forearm_tried[-1]
            break
    if g_R is None:
        return None, ("%s: no forearm ring could be fitted; tried %s"
                      % (side, forearm_tried))
    # The hand-root ring: the skin just proximal of the frozen hand, in a
    # widening slab; failing that, the frozen hand's own first ring. The
    # source used is recorded -- it is the anchor every radius hangs on.
    g_H = R_H = sec_H = None
    tried = []
    for sel_name, sel, at in (("skin", mine & ~hand_side, s_H - 2.0),
                              ("skin", mine & ~hand_side, s_H - 3.0),
                              ("hand+skin", mine, s_H + 1.0)):
        for slab in (2.0, 4.0, 6.0):
            sec = CC._section(pts, sel, fr["station"], fr["axis"], at,
                              band_mm=slab)
            n = int(np.sum(sel & (np.abs(s_all - at) <= slab)))
            tried.append("%s@%.1f+-%.0f n=%d" % (sel_name, at, slab, n))
            if sec is None:
                continue
            g, R = _ring_shape(pts, sel, fr["station"], sec["centroid"],
                               fr["axis"], fr["u"], fr["v"], at, slab=slab)
            if g is not None:
                g_H, R_H, sec_H = g, R, sec
                hand_ring_source = tried[-1]
                break
        if g_H is not None:
            break
    if g_H is None:
        return None, ("%s: no hand-root ring could be fitted near s_H=%.1f; "
                      "tried %s" % (side, s_H, tried))
    m = props["mean"]
    gap_ratio = (min(v["gap_over_cuff"] for v in props["per_arm"].values())
                 if GAP_RULE == "min_over_arms" else m["gap_over_cuff"])
    gap = gap_ratio * cuff_len_mm
    wrap = m["wrap_over_gap"] * gap
    purple = gap - wrap
    s_D = s_H - gap
    s_P = s_D - cuff_len_mm
    s_W = s_D + wrap
    s_M = s_H - WRIST_MIN_AT * purple
    R_H_mm = R_H * 1000.0
    Rc = R_H_mm / m["hand_root_over_cuff_diameter"]
    Rw = m["wrap_over_cuff_diameter"] * Rc
    Rm = R_H_mm / HAND_OVER_WRIST
    Rf = (Rc + RIM_HEIGHT_MM) / FLARE_TARGET
    L = {
        "hand_root_s_mm": s_H, "hand_root_mm": R_H_mm,
        "reference_s_mm": s_R, "reference_mm": R_R * 1000.0,
        "cuff_proximal_mm": s_P, "cuff_distal_mm": s_D,
        "wrap_distal_mm": s_W, "wrist_min_s_mm": s_M,
        "cuff_length_mm": cuff_len_mm, "gap_mm": gap, "wrap_len_mm": wrap,
        "purple_wrist_len_mm": purple,
        "cuff_mm": Rc, "wrap_mm": Rw, "wrist_min_mm": Rm,
        "forearm_at_cuff_mm": Rf, "rim_mm": RIM_HEIGHT_MM,
        "cuff_now_mm": [prox_now, dist_now],
        "proximal_edge_moves_distally_mm": s_P - prox_now,
        "distal_edge_moves_mm": s_D - dist_now,
        "centre_R": sec_R["centroid"].tolist(),
        "centre_H": sec_H["centroid"].tolist(),
        "profile_version": PROFILE_VERSION,
        "gap_ratio": gap_ratio, "gap_rule": GAP_RULE,
        "hand_over_wrist": HAND_OVER_WRIST,
        "hand_ring_source": hand_ring_source,
        "forearm_ring_source": forearm_ring_source,
        "hand_vertices_on_side": int(hs.size),
        "hand_s_percentiles_mm": {q: round(float(np.percentile(hs, q)), 2)
                                  for q in (0, 2, 10, 50)},
    }
    L["_g_R"], L["_g_H"] = g_R, g_H
    problems = []
    if not (s_R < s_P < s_D < s_W < s_M < s_H):
        problems.append("layout is not ordered along the arm")
    if not (Rm < Rw < Rc):
        problems.append("radii are not wrist < wrap < cuff")
    if Rm >= R_H_mm:
        problems.append("the wrist minimum is not below the hand root")
    return L, ("; ".join(problems) if problems else None)


def author_side(side, fr, L, pts, mine, hand_side, M, Minv, co_local):
    """Move every in-window, non-hand vertex of this side radially.
    Returns {vertex index: new local coordinate}."""
    axis, station, u, v = fr["axis"], fr["station"], fr["u"], fr["v"]
    s_R, s_H = L["reference_s_mm"], L["hand_root_s_mm"]
    cR = np.asarray(L["centre_R"]); cH = np.asarray(L["centre_H"])
    g_R, g_H = L["_g_R"], L["_g_H"]
    s_all = (pts - station) @ axis * 1000.0
    cand = np.nonzero(mine & ~hand_side & (s_all > s_R) & (s_all < s_H))[0]
    out = {}
    for i in cand:
        s = float(s_all[i])
        t = _smooth((s - s_R) / (s_H - s_R))
        base = cR * (1 - t) + cH * t
        off = base - station
        c = station + (off - float(off @ axis) * axis)
        d = pts[i] - c
        along = float(d @ axis)
        radial = d - along * axis
        rn = float(np.linalg.norm(radial))
        if rn < 1e-9:
            continue
        th = float(np.arctan2(radial @ v, radial @ u))
        shape = float(g_R(th)) * (1 - t) + float(g_H(th)) * t
        target = profile_mm(s, L) / 1000.0 * shape
        w = (_smooth((s - s_R) / FOREARM_BLEND_MM)
             * _smooth((s_H - s) / HAND_BLEND_MM))
        r_new = (1 - w) * rn + w * target
        world = c + along * axis + (radial / rn) * r_new
        out[int(i)] = (world - M[:3, 3]) @ Minv[:3, :3].T
    return out


def binned_radius(pts, sel, fr, at_mm, band_mm):
    """Section radius as the MEAN OF 24 ANGULAR-BIN MEDIANS about the
    section's fitted centre, or None.

    A plain vertex mean is weighted by where the vertices happen to be:
    on this mesh the forearm is sparse and the old cuff/wrap region is
    dense, so the first flare figure (1.0306 Left) compared two
    differently-weighted samples of one ellipse. Binning by angle weights
    every direction once. Needs 16 of 24 bins filled."""
    sec = CC._section(pts, sel, fr["station"], fr["axis"], float(at_mm),
                      band_mm=band_mm)
    if sec is None:
        return None, None
    s = (pts - fr["station"]) @ fr["axis"] * 1000.0
    near = sel & (np.abs(s - at_mm) <= band_mm)
    dc = pts[near] - sec["centroid"]
    radial = dc - np.outer(dc @ fr["axis"], fr["axis"])
    theta = np.arctan2(radial @ fr["v"], radial @ fr["u"])
    r = np.linalg.norm(radial, axis=1)
    idx = np.clip(((theta + np.pi) / (2 * np.pi) * 24).astype(int), 0, 23)
    meds = [float(np.median(r[idx == b])) for b in range(24) if (idx == b).any()]
    if len(meds) < MIN_BINS:
        return None, sec
    return float(np.mean(meds)), sec


def measure_profile(pts, mine, fr, lo, hi, step=2.0):
    rows = []
    for at in np.arange(lo, hi + 1e-6, step):
        rb, sec = None, None
        for band in (1.5, 3.0, 5.0, 8.0):
            rb, sec = binned_radius(pts, mine, fr, float(at), band)
            if rb is not None:
                break
        if rb is None:
            rows.append({"s_mm": round(float(at), 2), "UNMEASURED": True})
            continue
        rows.append({"s_mm": round(float(at), 2),
                     "r_mean_mm": round(rb * 1000.0, 3),
                     "r_vertex_mean_mm": round(sec["r_mean"] * 1000.0, 3),
                     "r_max_mm": round(sec["r_max"] * 1000.0, 3),
                     "band_mm": band,
                     "centre_fitted": bool(sec["fitted"]), "n": sec["n"]})
    return rows


def _mean_in(rows, lo, hi):
    vals = [r["r_mean_mm"] for r in rows
            if "r_mean_mm" in r and lo <= r["s_mm"] <= hi]
    return vals


# -- rendering ---------------------------------------------------------

def _arm_view_dirs(fr, side):
    """View directions from the ARM's own frame, not world axes: the arm
    hangs at ~45 degrees, so a world-x 'side' camera looked down the limb
    axis (end-on) -- which is what d45's 'side' boards were."""
    a = np.asarray(fr["axis"], dtype=np.float64)
    front = np.array([0.0, -1.0, 0.0]) - a * float(a[1] * -1.0)
    front /= float(np.linalg.norm(front))
    up = np.array([0.0, 0.0, 1.0])
    up = up - a * float(up @ a) - front * float(up @ front)
    up /= float(np.linalg.norm(up))
    out = np.cross(a, up) if side == "Left" else np.cross(up, a)
    def n(v):
        v = np.asarray(v, dtype=np.float64)
        return (v / float(np.linalg.norm(v))).tolist()
    return {"dorsal": n(0.35 * front + 0.94 * up),
            "palm": n(0.35 * front - 0.94 * up),
            "side": n(front),
            "oblique": n(0.55 * front + 0.45 * up + 0.35 * out)}


FRAME_SPAN_M = 0.30   # the whole edited span, cuff edge to hand root


def camera_plan(stations, centre, frames, layouts=None):
    """Wrist cameras aim at the MIDDLE of each arm's edited span (the new
    cuff proximal edge to the hand root), framed wide enough to hold all
    of it; the cuff-edge detail aims at the new proximal rim. The same
    plan renders d45 and the candidate, so the pair is matched."""
    plan = []
    for side in SIDES:
        fr, L = frames[side], (layouts or {}).get(side)
        axis = np.asarray(fr["axis"], dtype=np.float64)
        ring = np.asarray(stations[side], dtype=np.float64)
        if L:
            mid = 0.5 * ((L["cuff_proximal_mm"] - 15.0) + L["hand_root_s_mm"])
            aim = (ring + axis * (mid / 1000.0)).tolist()
            edge = (ring + axis * (L["cuff_proximal_mm"] / 1000.0)).tolist()
        else:
            aim = edge = ring.tolist()
        dirs = _arm_view_dirs(fr, side)
        for tag in ("dorsal", "palm", "side", "oblique"):
            plan.append({"name": "wrist-%s-%s" % (side, tag), "aim": aim,
                         "direction": dirs[tag], "frame_m": FRAME_SPAN_M,
                         "treatments": ["textured", "clay", "wireframe"]})
        plan.append({"name": "cuffedge-%s-dorsal" % side, "aim": edge,
                     "direction": dirs["dorsal"],
                     "frame_m": float(MD.FRAME_DETAIL_M),
                     "treatments": ["textured", "clay", "wireframe"]})
    for name, direction in (("full-front", (0.0, -1.0, 0.06)),
                            ("full-three-quarter", (0.62, -0.75, 0.12))):
        plan.append({"name": name, "aim": [float(x) for x in centre],
                     "direction": list(direction), "frame_m": 1.95,
                     "treatments": ["textured", "clay"]})
    return plan


def render_set(plan, board_dir, prefix, allow=None):
    """Render every planned view of `af_candidate`; rows carry the image
    sha256 and a full PERSPECTIVE camera block (reviewevidence contract)."""
    import bpy
    board_dir.mkdir(parents=True, exist_ok=True)
    rows = {}
    for treatment in ("textured", "clay", "wireframe"):
        views = [p for p in plan if treatment in p["treatments"]]
        if not views:
            continue
        render_common.configure_scene(
            treatment=treatment, resolution=render_common.BOARD_RESOLUTION)
        render_common.colour_management(bpy.context.scene)
        extra = (render_common.wireframe_modifier(0.00035)
                 if treatment == "wireframe" else [])
        for p in views:
            aim = np.asarray(p["aim"], dtype=np.float64)
            eye = np.asarray(p["direction"], dtype=np.float64)
            eye /= float(np.linalg.norm(eye))
            cam = render_common.place_camera(
                "wc_%s_%s_%s" % (prefix, treatment, p["name"]),
                {"position_m": (aim + eye * (p["frame_m"] * 85.0 / 36.0)).tolist(),
                 "look_at_m": aim.tolist(), "focal_mm": 85.0})
            path = board_dir / ("%s-%s-%s.png" % (prefix, p["name"], treatment))
            block = render_common.render_to(
                path, cam, treatment=treatment, allow_list=list(allow or ["af_candidate"]),
                subject="candidate", tile="whole-character",
                subject_of={n: "candidate" for n in (allow or ["af_candidate"])})
            block.update({
                "projection": str(cam.data.type),
                "lens_mm": float(cam.data.lens),
                "sensor_width_mm": float(cam.data.sensor_width),
                "sensor_fit": str(cam.data.sensor_fit),
            })
            sha, size = common.sha256_file(path)
            rows[path.name] = {"path": str(path), "sha256": sha,
                               "bytes": size, "view": p["name"],
                               "treatment": treatment, "camera": block}
        for o, mod in extra:
            o.modifiers.remove(mod)
    return rows


# -- the stage ---------------------------------------------------------

def run_clay_silhouette(job: dict) -> dict:
    import bpy
    import bmesh
    common.transaction_owner("lord_z wrist clay silhouette")
    started = time.time()
    timeline = []

    def mark(w):
        timeline.append({"t_s": round(time.time() - started, 1), "step": w})

    operation = str(job.get("operation_id") or "unset")
    repo_root = Path(job.get("repo_root") or ".")
    out_dir = Path(job["staging"]) / "stage-wrist-clay-silhouette"
    out_dir.mkdir(parents=True, exist_ok=True)
    board_root = Path(job.get("boards_dir") or (out_dir / "boards"))
    subject = Path(job["subject"]["path"])
    subject_sha, _ = common.sha256_file(subject)
    if job["subject"].get("sha256") and job["subject"]["sha256"] != subject_sha:
        raise common.JobError("subject is not the declared file: %s" % subject_sha)
    props = target_proportions(repo_root)
    ownership_sha, _ = common.sha256_file(repo_root / OWNERSHIP_REL)
    geo = json.loads((repo_root / INTERFACE_REL).read_text(encoding="utf-8"))

    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    obj = bpy.data.objects["af_candidate"]
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    me = obj.data
    mark("opened parent %s" % subject_sha[:12])

    before = snapshot(obj, rig)
    names = MD._face_material_names(obj)
    hand_v = set()
    for poly in me.polygons:
        if names[poly.index] in HAND_MATERIALS:
            hand_v.update(poly.vertices)
    hand_mask = np.zeros(len(me.vertices), dtype=bool)
    hand_mask[sorted(hand_v)] = True
    pts0 = CC._world_points(obj)
    hand_digest_before = _h(np.round(pts0[hand_mask], 7))
    tris0 = CC._triangles(obj)
    crossings0 = CC._crossing_keys(pts0, tris0)
    bm = bmesh.new(); bm.from_mesh(me)
    topo0 = CC._topology(bm); bm.free()
    uvl = me.uv_layers.active
    degenerate0 = len(CC._degenerate_faces(me, uvl)) if uvl else None
    mark("baseline measured")

    M = np.array(obj.matrix_world, dtype=np.float64)
    Minv = np.linalg.inv(M)
    co_local = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co_local)
    co_local = co_local.reshape(-1, 3)

    cuff_now_mean = float(np.mean([CUFF_NOW[s][1] - CUFF_NOW[s][0] for s in SIDES]))
    cuff_len = CUFF_SHORTENING * cuff_now_mean
    frames, layouts, refusals, moves = {}, {}, [], {}
    stations_centre = {}
    for side in SIDES:
        ring = np.asarray(geo["interfaces"]["wrist-" + side.lower()]
                          ["reconciled_into_candidate_frame"]["ordered_points_m"],
                          dtype=np.float64)
        stations_centre[side] = ring.mean(axis=0).tolist()
    for side in SIDES:
        fr = _side_frame(rig, side)
        frames[side] = fr
        sgn = 1.0 if side == "Left" else -1.0
        mine = sgn * pts0[:, 0] > abs(fr["hand_head"][0]) * 0.55
        L, problem = plan_side(side, fr, pts0, mine, hand_mask & mine, props, cuff_len)
        if L is None or problem:
            refusals.append(problem or "%s: no layout" % side)
            if L is None:
                continue
        layouts[side] = L
        moves.update(author_side(side, fr, L, pts0, mine, hand_mask & mine,
                                 M, Minv, co_local))
    mark("layout planned; %d vertices to move" % len(moves))

    if not refusals:
        idx = np.asarray(sorted(moves), dtype=np.int64)
        new_local = co_local.copy()
        new_local[idx] = np.asarray([moves[i] for i in idx.tolist()])
        delta = new_local - co_local
        if me.shape_keys:
            for kb in me.shape_keys.key_blocks:
                k = np.empty(len(me.vertices) * 3, dtype=np.float64)
                kb.data.foreach_get("co", k)
                k = k.reshape(-1, 3) + delta
                kb.data.foreach_set("co", k.reshape(-1))
        me.vertices.foreach_set("co", new_local.reshape(-1))
        me.update()
    mark("authored")

    after = snapshot(obj, rig, moved=moves.keys())
    changed = snapshot_diff(
        {k: v for k, v in before.items() if k != "coords_outside_scope"
         and k != "vertices_outside_scope"},
        {k: v for k, v in after.items() if k != "coords_outside_scope"
         and k != "vertices_outside_scope"})
    # coordinates outside scope, compared on the same vertex set
    keep = np.ones(len(me.vertices), dtype=bool)
    if moves:
        keep[np.asarray(sorted(moves), dtype=np.int64)] = False
    pts1 = CC._world_points(obj)
    outside_same = bool(np.array_equal(np.round(pts0[keep], 7),
                                       np.round(pts1[keep], 7)))
    hand_same = _h(np.round(pts1[hand_mask], 7)) == hand_digest_before
    tris1 = CC._triangles(obj)
    crossings1 = CC._crossing_keys(pts1, tris1)
    new_crossings = len(crossings1 - crossings0)
    bm = bmesh.new(); bm.from_mesh(me)
    topo1 = CC._topology(bm); bm.free()
    degenerate1 = len(CC._degenerate_faces(me, uvl)) if uvl else None

    # medallion / pendant: position boxes, proved untouched
    def _box(lo, hi):
        sel = np.all((pts0 >= lo) & (pts0 <= hi), axis=1)
        return {"vertices": int(sel.sum()),
                "unchanged": bool(np.array_equal(np.round(pts0[sel], 7),
                                                 np.round(pts1[sel], 7))),
                "moved_inside": int(sum(1 for i in moves if sel[i]))}
    # The medallion/pendant regions are defined in the MASTER frame
    # (medallion_field.FIELD, pendant_reconstruct.DROP_BOX); the candidate
    # frame is master + frame.candidate_to_master_offset_m (the same
    # relation factory.qa.reviewevidence uses for the wrist regions).
    off = np.asarray(geo["interfaces"]["frame"]["candidate_to_master_offset_m"],
                     dtype=np.float64)
    medallion = _box(np.array([-0.047, -0.40, 0.3826 - 0.047]) + off,
                     np.array([0.047, -0.10, 0.3826 + 0.047]) + off)
    pendant = _box(np.array([-0.022, -1.0, 0.235]) + off,
                   np.array([0.022, -0.19, 0.340]) + off)
    medallion["frame_offset_m"] = off.tolist()
    pendant["frame_offset_m"] = off.tolist()

    measured = {}
    for side in SIDES:
        if side not in layouts:
            continue
        L, fr = layouts[side], frames[side]
        sgn = 1.0 if side == "Left" else -1.0
        mine = (sgn * pts0[:, 0] > abs(fr["hand_head"][0]) * 0.55) & ~hand_mask
        lo, hi = L["reference_s_mm"], L["hand_root_s_mm"]
        prof0 = measure_profile(pts0, mine, fr, lo, hi)
        prof1 = measure_profile(pts1, mine, fr, lo, hi)
        # A ONE-STATION SPIKE IS NOT A FEATURE (lesson: a spike
        # manufactures an extremum; use a running median). Station
        # s=-30.35 on the Right read 46.7 mm on d45 and 43.6 mm after,
        # against ~39-40 on both neighbours: a fitted-centre artefact of
        # that station's vertex arrangement. The maximum is taken over a
        # w=5 running median; the raw maximum is reported beside it.
        cuff_rows = [r for r in prof1 if "r_mean_mm" in r
                     and L["cuff_proximal_mm"] <= r["s_mm"] <= L["cuff_distal_mm"]]
        raw = [r["r_mean_mm"] for r in cuff_rows]
        cuff_vals = running_median(raw, 5)
        raw_max = (max(cuff_rows, key=lambda r: r["r_mean_mm"])
                   if cuff_rows else None)
        fore = _mean_in(prof1, L["cuff_proximal_mm"] - 12.0,
                        L["cuff_proximal_mm"] - 5.0)
        wrap_vals = _mean_in(prof1, L["cuff_distal_mm"] + 4.0, L["wrap_distal_mm"] - 3.0)
        purple = [r for r in prof1 if "r_mean_mm" in r
                  and L["wrap_distal_mm"] + 3.0 <= r["s_mm"] <= hi - 1.0]
        narrow = min(purple, key=lambda r: r["r_mean_mm"]) if purple else None
        flare = (max(cuff_vals) / float(np.mean(fore))
                 if cuff_vals and fore else None)
        measured[side] = {
            "profile_before": prof0, "profile_after": prof1,
            "flare": {"value": round(flare, 4) if flare else None,
                      "definition": "max of the w=5 running median of section radius over the cuff (rims "
                                    "included) / mean section radius 5-12 mm "
                                    "proximal of it (the skin above the tuck); each section radius is the "
                                    "mean of >=12 of 24 angular-bin medians about "
                                    "that section's fitted centre (binned_radius)",
                      "instrument_note": "the first run measured vertex-mean "
                                         "sections and read 1.0306 Left: "
                                         "density-biased, withdrawn",
                      "target": FLARE_TARGET, "limit": FLARE_MAX},
            "cuff_raw_max_row": raw_max,
            "flare_raw_max_unfiltered": (round(raw_max["r_mean_mm"] / float(np.mean(fore)), 4)
                                         if raw_max and fore else None),
            "cuff_mean_mm": round(float(np.mean(cuff_vals)), 3) if cuff_vals else None,
            "wrap_mean_mm": round(float(np.mean(wrap_vals)), 3) if wrap_vals else None,
            "narrow_point": narrow,
            "hand_root_mm": round(L["hand_root_mm"], 3),
        }

    def gate(name, ok, detail, unmeasured=False):
        status = "UNMEASURED" if unmeasured else ("PASS" if ok else "FAIL")
        return {"gate": name, "status": status, "measured": detail}

    gates = [
        gate("triangles_unchanged", len(tris1) == len(tris0),
             {"before": len(tris0), "after": len(tris1)}),
        gate("triangle_ceiling", len(tris1) <= CEILING,
             {"after": len(tris1), "ceiling": CEILING}),
        gate("topology_unchanged", topo1 == topo0,
             {"before": topo0, "after": topo1}),
        gate("single_closed_manifold_shell",
             topo1["components"] == 1 and topo1["boundary_edges"] == 0
             and topo1["non_manifold_edges"] == 0, topo1),
        gate("no_new_self_intersections", new_crossings == 0,
             {"before": len(crossings0), "after": len(crossings1),
              "new": new_crossings}),
        gate("degenerate_uv_faces_unchanged", degenerate1 == degenerate0,
             {"before": degenerate0, "after": degenerate1}),
        gate("everything_outside_scope_unchanged",
             outside_same and not changed,
             {"coords_outside_scope_identical": outside_same,
              "changed_digests": changed,
              "vertices_moved": len(moves)}),
        gate("hands_unchanged", hand_same,
             {"hand_vertices": int(hand_mask.sum())}),
        # AN EMPTY REGION PROVES NOTHING: the first run's boxes were in the
        # wrong frame, held 0 vertices, and read as "unchanged".
        gate("medallion_region_unchanged", region_unchanged(medallion), medallion),
        gate("pendant_region_unchanged", region_unchanged(pendant), pendant),
    ]
    for side in SIDES:
        m = measured.get(side)
        if not m:
            gates.append(gate("%s_measured" % side, False, "no layout"))
            continue
        L = layouts[side]
        f = m["flare"]["value"]
        gates.append(gate("%s_flare_at_most_%.2f" % (side, FLARE_MAX),
                          f is not None and f <= FLARE_MAX,
                          m["flare"], unmeasured=f is None))
        gates.append(gate("%s_cuff_shorter_from_its_proximal_end" % side,
                          L["proximal_edge_moves_distally_mm"] > 0
                          and L["cuff_length_mm"] < (CUFF_NOW[side][1] - CUFF_NOW[side][0]),
                          {"cuff_length_mm": round(L["cuff_length_mm"], 2),
                           "was_mm": round(CUFF_NOW[side][1] - CUFF_NOW[side][0], 2),
                           "proximal_edge_moves_distally_mm":
                               round(L["proximal_edge_moves_distally_mm"], 2)}))
        nar = m["narrow_point"]
        gates.append(gate(
            "%s_wrist_narrows_before_the_hand" % side,
            bool(nar) and nar["r_mean_mm"] < m["hand_root_mm"]
            and (m["wrap_mean_mm"] or 0) > nar["r_mean_mm"],
            {"narrow_point": nar, "hand_root_mm": m["hand_root_mm"],
             "wrap_mean_mm": m["wrap_mean_mm"]}, unmeasured=not nar))
    unmeasured = {
        "visual_appearance": "Gary judges; nothing here is a visual pass",
        "texture_fit": "texture is NOT re-authored on this clay candidate",
        "deformation": "no pose or rig test in this stage",
        "target_elbow_coverage": "UNMEASURED by the supersession record",
        "connector_gates_5_to_8": "no connector or bracer surface identified",
    }
    hard_fail = [g["gate"] for g in gates if g["status"] == "FAIL"]
    refusals.extend("gate %s FAILED" % g for g in hard_fail)
    mark("gates measured: %d FAIL" % len(hard_fail))

    ledger = {"layouts": {s: {k: (round(v, 4) if isinstance(v, float) else v)
                              for k, v in L.items() if not k.startswith("_")}
                          for s, L in layouts.items()},
              "layout_inputs": {
                  "target_proportions": props,
                  "cuff_length": {"mm": round(cuff_len, 3),
                                  "rule": "%.2f x d45 mean cuff length %.3f mm"
                                          % (CUFF_SHORTENING, cuff_now_mean),
                                  "tag": "DECLARED",
                                  "why": "Gary refused the cuff as oversized and too far "
                                         "proximal; the elbow-relative coverage that "
                                         "would size it is UNMEASURED"},
                  "cuff_now": {"values": CUFF_NOW, "tag": "DECLARED",
                               "source": {"path": OWNERSHIP_REL,
                                          "sha256": ownership_sha}},
                  "flare_target": FLARE_TARGET, "rim_height_mm": RIM_HEIGHT_MM},
              "measured": measured, "gates": gates, "unmeasured": unmeasured,
              "preservation": {"before": before, "after": after,
                               "changed_outside_coords": changed}}

    stem = "candidate" if not refusals else "REFUSED-clay-diagnostic"
    out_blend = out_dir / ("%s.blend" % stem)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), copy=True)
    cand_sha, cand_size = common.sha256_file(out_blend)
    mark("%s saved %s" % (stem, cand_sha[:12]))

    # ---- render: candidate first, from the saved state; then the parent
    plan, cand_rows, parent_rows, render_error = None, {}, {}, None
    try:
        CC._rest(rig)
        centre = CC._world_points(obj).mean(axis=0).tolist()
        plan = camera_plan(stations_centre, centre, frames, layouts)
        cand_rows = render_set(plan, board_root / "candidate", "new")
        mark("candidate boards: %d" % len(cand_rows))
        bpy.ops.wm.read_homefile(use_empty=True)
        bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
        CC._rest(next(o for o in bpy.data.objects if o.type == "ARMATURE"))
        parent_rows = render_set(plan, board_root / "parent-d45", "d45")
        mark("parent boards: %d" % len(parent_rows))
    except Exception as exc:                          # pragma: no cover
        import traceback
        render_error = traceback.format_exc()
        refusals.append("rendering failed: %s" % exc)
        mark("rendering FAILED")

    parent_receipt = {"schema": "af-lord-z-render-receipt/1",
                      "candidate": {"path": str(subject), "sha256": subject_sha},
                      "images": parent_rows, "camera_plan": plan}
    common.write_json_lf(out_dir / "parent-render-receipt.json", parent_receipt)

    receipt = {
        "schema": SCHEMA,
        "operation_id": operation,
        "verdict": ("CLAY_CANDIDATE_BUILT" if not refusals
                    else "REFUSED"),
        "subject": {"path": str(subject), "sha256": subject_sha},
        "candidate": {"path": str(out_blend), "sha256": cand_sha,
                      "bytes": cand_size, "approves": "NOTHING"},
        "images": cand_rows,
        "camera_plan": plan,
        "parent_render_receipt": str(out_dir / "parent-render-receipt.json"),
        "render_error": render_error,
        "ledger": ledger,
        "refusals": refusals,
        "approves": ("NOTHING. A technical pass is not a visual approval; "
                     "Gary rules on this clay silhouette."),
        "timeline": timeline,
        "seconds": round(time.time() - started, 1),
    }
    MD._write_receipt(job, out_dir, receipt)
    return receipt
