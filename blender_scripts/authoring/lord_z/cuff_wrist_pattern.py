# -*- coding: utf-8 -*-
"""The wrist pattern as an AUTHORED TEXTURE, and the cuff's shading/fit
diagnostics (Gary 2026-09-26).

`author` paints the final target's wrist pattern -- a short cream wrap, a
STEPPED cream-to-peach edge, a peach band, a smooth peach-to-purple boundary,
thin darker outlines -- into an image laid out in each forearm's own
cylindrical coordinates (angle around the bone axis x distance from the cuff's
distal rim), so the pattern is set by the target's measurements and never by
polygon edges.

Frozen data stays frozen and is PROVED unchanged by hash: vertex coordinates,
every existing UV layer (the wrist faces' frozen UVs are degenerate, which is
why the pattern gets its own ADDITIONAL layer, used only by the new material)
and the vertex-group weights. What changes: one added UV layer, one added
material and image, and the material index of the wrist faces.

`shading_and_fit` measures, for the refused cuffs (defects tracked separately
from the wrist pattern): how many faces are smooth-shaded and how sharp the
dihedral angles between neighbours are (geometry vs shading), and the radial
clearance between the parent's surface and the cuff's inner wall at every
angle and station along the cuff (a 3D fit profile, not one front-view gap).
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import wrist_corrected_candidate as CC

UV_NAME = "af_wrist_pattern"
MATERIAL_NAME = "af_wrist_pattern_target"


# --- proofs -----------------------------------------------------------------

def frozen_digests(obj) -> dict:
    """sha256 of coordinates, of every existing UV layer and of the weights."""
    me = obj.data
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    out = {"coordinates": hashlib.sha256(co.tobytes()).hexdigest(), "uv_layers": {}}
    for layer in me.uv_layers:
        if layer.name == UV_NAME:
            continue
        uv = np.empty(len(me.loops) * 2, dtype=np.float32)
        layer.data.foreach_get("uv", uv)
        out["uv_layers"][layer.name] = hashlib.sha256(uv.tobytes()).hexdigest()
    h = hashlib.sha256()
    for v in me.vertices:
        for g in v.groups:
            h.update(np.array([v.index, g.group], dtype=np.int64).tobytes())
            h.update(np.array([g.weight], dtype=np.float32).tobytes())
    out["weights"] = h.hexdigest()
    return out


# --- geometry helpers ---------------------------------------------------------

def _frame(elbow, wrist, front=(0.0, -1.0, 0.0)):
    axis = wrist - elbow
    axis = axis / np.linalg.norm(axis)
    ref = np.asarray(front, dtype=np.float64)
    ref = ref - axis * float(ref @ axis)
    ref /= np.linalg.norm(ref)
    return elbow, axis, ref, np.cross(axis, ref)


def _cyl(points, frame):
    c, axis, ref, ref2 = frame
    rel = points - c
    s = rel @ axis
    d = rel - np.outer(s, axis)
    return s * 1000.0, np.arctan2(d @ ref2, d @ ref), np.linalg.norm(d, axis=1) * 1000.0


def _rim_by_angle(cuff, frame, bins=72):
    """The cuff's distal rim (mm along the axis) as a function of angle."""
    s, th, _r = _cyl(CC._world_points(cuff), frame)
    edges = np.linspace(-math.pi, math.pi, bins + 1)
    rim = np.full(bins, np.nan)
    counts = np.zeros(bins, dtype=int)
    for k in range(bins):
        sel = (th >= edges[k]) & (th < edges[k + 1])
        counts[k] = int(sel.sum())
        if counts[k] >= 20:                        # a sparse bin is not a rim (run 164225Z: 115.7 mm)
            rim[k] = np.percentile(s[sel], 99)
    good = ~np.isnan(rim)
    centres = (edges[:-1] + edges[1:]) / 2
    rim = np.interp(centres, centres[good], rim[good], period=2 * math.pi)
    # circular median over five bins: one odd bin never moves the pattern
    padded = np.concatenate([rim[-2:], rim, rim[:2]])
    rim = np.array([np.median(padded[k:k + 5]) for k in range(bins)])
    return centres, rim


def _step(theta, spec):
    """The stepped cream-to-peach edge offset (mm) at each angle."""
    period = math.radians(spec["period_deg"])
    phase = math.radians(spec.get("phase_deg", 0.0))
    duty = float(spec.get("duty", 0.5))
    frac = np.mod((theta - phase) / period, 1.0)
    return np.where(frac < duty, 0.5, -0.5) * float(spec["amplitude_mm"])


# --- the hand's own purple, from its own texture ---------------------------------

def _base_colour_image(mat):
    if mat is None or not mat.use_nodes:
        return None
    bsdf = next((n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if bsdf is None:
        return None
    link = next((l for l in mat.node_tree.links if l.to_socket == bsdf.inputs["Base Color"]), None)
    return getattr(link.from_node, "image", None) if link else None


def sample_adjacent_skin(obj, wrist_faces):
    """Median LINEAR base colour of the non-wrist textured faces touching the
    wrist faces (the hand/forearm skin the painted purple must meet)."""
    me = obj.data
    wset = set(int(f) for f in wrist_faces)
    wverts = set()
    for f in wset:
        wverts.update(me.polygons[f].vertices)
    uvl = me.uv_layers.active.data
    samples, used = [], {}
    for p in me.polygons:
        if p.index in wset or not (set(p.vertices) & wverts):
            continue
        mat = me.materials[p.material_index] if p.material_index < len(me.materials) else None
        img = _base_colour_image(mat)
        if img is None:
            continue
        key = img.name
        if key not in used:
            arr = np.empty(img.size[0] * img.size[1] * img.channels, dtype=np.float32)
            img.pixels.foreach_get(arr)
            used[key] = (arr.reshape(img.size[1], img.size[0], img.channels)[..., :3], img.colorspace_settings.name)
        pix, space = used[key]
        for li in p.loop_indices:
            u, v = uvl[li].uv
            c = pix[int((v % 1) * (pix.shape[0] - 1)), int((u % 1) * (pix.shape[1] - 1))]
            samples.append(c)
    if not samples:
        raise common.JobError("no textured skin face touches the wrist faces")
    med = np.median(np.array(samples), axis=0)
    # Blender stores byte images' pixels as sRGB-encoded floats when the space is sRGB
    if "srgb" in str(list(used.values())[0][1]).lower():
        med = np.where(med <= 0.04045, med / 12.92, ((med + 0.055) / 1.055) ** 2.4)
    return med.tolist(), {"samples": len(samples), "images": sorted(used)}


# --- the correction ------------------------------------------------------------

def author(bpy, body, cuffs, bones, spec, out_dir):
    before = frozen_digests(body)
    me = body.data
    wrap_mats = [i for i, m in enumerate(me.materials)
                 if m is not None and any(k in m.name.lower() for k in ("wrap", "wrist_skin"))]
    if not wrap_mats:
        raise common.JobError("the parent carries no wrist wrap/skin material")
    mi = np.empty(len(me.polygons), dtype=np.int64)
    me.polygons.foreach_get("material_index", mi)
    wrist_faces = np.nonzero(np.isin(mi, wrap_mats))[0]
    # the frozen UVs of these faces: how much UV area do they have?
    uvl = me.uv_layers.active
    uv = np.empty(len(me.loops) * 2)
    uvl.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    degenerate = 0
    for f in wrist_faces:
        li = list(me.polygons[int(f)].loop_indices)
        q = uv[li]
        area = 0.5 * abs(sum(q[k][0] * q[(k + 1) % len(q)][1] - q[(k + 1) % len(q)][0] * q[k][1]
                             for k in range(len(q))))
        degenerate += int(area < 1e-10)
    purple, purple_src = sample_adjacent_skin(body, wrist_faces)
    W_, H_ = [int(x) for x in spec.get("texture_px", (2048, 1024))]
    half = H_ // 2
    img_arr = np.zeros((H_, W_, 4), dtype=np.float32)
    img_arr[..., 3] = 1.0
    cols = spec["colours_linear"]
    cream, peach = np.array(cols["cream"]), np.array(cols["peach"])
    purple = np.array(cols["purple"]) if cols.get("purple") not in (None, "sample-adjacent-skin") else np.array(purple)
    outline = spec.get("outline") or {}
    pts = CC._world_points(body)
    sides = {}
    new_uv = me.uv_layers.get(UV_NAME) or me.uv_layers.new(name=UV_NAME, do_init=False)
    active_render = next(l.name for l in me.uv_layers if l.active_render)
    active = me.uv_layers.active.name
    face_uv = np.zeros((len(me.loops), 2), dtype=np.float32)
    for row, side in enumerate(("Left", "Right")):
        b = bones[side]
        frame = _frame(b["elbow"], b["wrist"])
        ps = spec["per_side"][side]
        # this arm's wrist faces
        cen = np.array([pts[list(me.polygons[int(f)].vertices)].mean(axis=0) for f in wrist_faces])
        s_c, th_c, r_c = _cyl(cen, frame)
        L = float(np.linalg.norm(b["wrist"] - b["elbow"])) * 1000.0
        mine = wrist_faces[(r_c < 80) & (s_c > -50) & (s_c < L + 150)]
        centres, rim = _rim_by_angle(cuffs[side], frame)
        s_all = []
        for f in mine:
            li = list(me.polygons[int(f)].loop_indices)
            vs = np.array([me.loops[k].vertex_index for k in li])
            s, th, _r = _cyl(pts[vs], frame)
            s_all.append(s)
        s_all = np.concatenate(s_all)
        s0, s1 = float(np.min(s_all)) - 3.0, float(np.max(s_all)) + 3.0
        for f in mine:
            li = list(me.polygons[int(f)].loop_indices)
            vs = np.array([me.loops[k].vertex_index for k in li])
            s, th, _r = _cyl(pts[vs], frame)
            th = th[0] + np.angle(np.exp(1j * (th - th[0])))            # continuous across +/-pi
            u = (th + math.pi) / (2 * math.pi)
            v = (s - s0) / (s1 - s0) * 0.5 + 0.5 * row
            face_uv[li, 0] = u
            face_uv[li, 1] = v
        # paint this arm's half: theta across, s along
        theta = (np.arange(W_) + 0.5) / W_ * 2 * math.pi - math.pi
        sv = s0 + (np.arange(half) + 0.5) / half * (s1 - s0)
        rim_t = np.interp(theta, centres, rim, period=2 * math.pi)
        step = _step(theta, ps["step"])
        edge1 = rim_t + ps["cream_mm"] + step                              # cream -> peach
        curve = ps.get("peach_edge_curve") or {}
        edge2 = (rim_t + ps["cream_mm"] + ps["peach_mm"]
                 + float(curve.get("amplitude_mm", 0.0)) * np.cos(theta - math.radians(curve.get("phase_deg", 0.0))))
        S = sv[:, None]
        region = np.where(S < edge1[None, :], 0, np.where(S < edge2[None, :], 1, 2))
        colour = np.where(region[..., None] == 0, cream, np.where(region[..., None] == 1, peach, purple))
        if outline:
            w = float(outline.get("width_mm", 0.8))
            dk = float(outline.get("darken", 0.8))
            near = (np.abs(S - edge1[None, :]) < w / 2) | (np.abs(S - edge2[None, :]) < w / 2)
            colour = np.where(near[..., None], colour * dk, colour)
        img_arr[row * half:(row + 1) * half, :, :3] = colour
        sides[side] = {"faces": int(len(mine)), "s_range_mm": [round(s0, 1), round(s1, 1)],
                       "rim_mm_min_max": [round(float(rim.min()), 1), round(float(rim.max()), 1)],
                       "cream_mm": ps["cream_mm"], "peach_mm": ps["peach_mm"], "step": ps["step"]}
    new_uv.data.foreach_set("uv", face_uv.reshape(-1))
    # the render UV and the active UV stay what they were
    for l in me.uv_layers:
        l.active_render = (l.name == active_render)
    me.uv_layers.active = me.uv_layers[active]
    img = bpy.data.images.new("af_wrist_pattern_img", W_, H_, alpha=False, float_buffer=True)
    img.colorspace_settings.name = "Linear Rec.709"           # BEFORE the pixels (retained lesson)
    img.pixels.foreach_set(img_arr.reshape(-1))
    img.update()
    img.pack()
    np.save(str(out_dir / "wrist_pattern_linear.npy"), img_arr[..., :3])
    mat = bpy.data.materials.new(MATERIAL_NAME)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.extension = "REPEAT"
    uvn = nt.nodes.new("ShaderNodeUVMap")
    uvn.uv_map = UV_NAME
    nt.links.new(uvn.outputs["UV"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = float(spec.get("roughness", 0.6))
    bsdf.inputs["Metallic"].default_value = 0.0
    me.materials.append(mat)
    new_index = len(me.materials) - 1
    painted = np.concatenate([np.array([], dtype=np.int64)] + [
        np.array([f for f in wrist_faces], dtype=np.int64)])
    mi[painted] = new_index
    me.polygons.foreach_set("material_index", mi)
    me.update()
    after = frozen_digests(body)
    if after != before:
        raise common.JobError("the texture correction changed frozen data: %s"
                              % [k for k in before if before[k] != after[k]])
    return {"name": "wrist_pattern_texture", "scope": spec.get("scope"), "why": spec.get("why"),
            "per_side": sides, "material": MATERIAL_NAME, "uv_layer_added": UV_NAME,
            "texture_px": [W_, H_], "colours_linear": {"cream": cream.tolist(), "peach": peach.tolist(),
                                                       "purple": purple.tolist(), "purple_source": purple_src},
            "outline": outline, "roughness": spec.get("roughness", 0.6),
            "wrist_faces": int(len(wrist_faces)), "wrist_faces_with_degenerate_frozen_uv": degenerate,
            "frozen_before": before, "frozen_after": after, "frozen_unchanged": True}


# --- the cuff: geometry vs shading, and a 3D fit profile -------------------------

def shading_and_fit(bpy, body, cuffs, bones, angles=72, step_mm=5.0):
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    me = body.data
    me.calc_loop_triangles()
    pb = CC._world_points(body)
    tv = np.array([t.vertices[:] for t in me.loop_triangles])
    body_tree = BVHTree.FromPolygons(pb.tolist(), tv.tolist(), all_triangles=True)
    out = {}
    for side in ("Left", "Right"):
        o = cuffs[side]
        cm = o.data
        smooth = np.empty(len(cm.polygons), dtype=bool)
        cm.polygons.foreach_get("use_smooth", smooth)
        # dihedral angles between neighbouring faces (the geometric facets)
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(cm)
        dih = [math.degrees(e.calc_face_angle(0.0)) for e in bm.edges if len(e.link_faces) == 2]
        bm.free()
        dih = np.array(dih)
        cp = CC._world_points(o)
        cm.calc_loop_triangles()
        ct = np.array([t.vertices[:] for t in cm.loop_triangles])
        cuff_tree = BVHTree.FromPolygons(cp.tolist(), ct.tolist(), all_triangles=True)
        b = bones[side]
        frame = _frame(b["elbow"], b["wrist"])
        c, axis, ref, ref2 = frame
        s_c, _th, _r = _cyl(cp, frame)
        lo, hi = float(np.percentile(s_c, 1)) + 2.0, float(np.percentile(s_c, 99)) - 2.0
        gaps, poke, miss = [], 0, 0
        table = []
        for s in np.arange(lo, hi, step_mm):
            row = []
            for k in range(angles):
                th = 2 * math.pi * k / angles - math.pi
                d = math.cos(th) * ref + math.sin(th) * ref2
                o3 = c + axis * (s / 1000.0)
                hb = body_tree.ray_cast(Vector(o3.tolist()), Vector(d.tolist()), 0.2)
                hc = cuff_tree.ray_cast(Vector(o3.tolist()), Vector(d.tolist()), 0.2)
                far = o3 + d * 0.2
                ho = cuff_tree.ray_cast(Vector(far.tolist()), Vector((-d).tolist()), 0.2)
                if hb[0] is None or hc[0] is None or ho[0] is None:
                    miss += 1
                    row.append(None)
                    continue
                r_body, r_in = hb[3] * 1000.0, hc[3] * 1000.0
                r_out = (0.2 - ho[3]) * 1000.0
                gap = r_in - r_body
                if r_body > r_out:
                    poke += 1
                gaps.append(gap)
                row.append(round(gap, 1))
            table.append({"s_mm": round(float(s), 1), "gap_mm_by_angle": row})
        g = np.array(gaps)
        out[side] = {
            "shading": {"faces": int(len(smooth)), "smooth_shaded_fraction": round(float(smooth.mean()), 4)},
            "geometry": {"dihedral_deg_p50": round(float(np.percentile(dih, 50)), 2),
                         "dihedral_deg_p90": round(float(np.percentile(dih, 90)), 2),
                         "dihedral_deg_p99": round(float(np.percentile(dih, 99)), 2),
                         "edges_over_20deg": int((dih > 20).sum()), "edges": int(len(dih))},
            "fit": {"meaning": ("radial gap between the parent's surface and the cuff's INNER wall, "
                                "every %d deg and every %.0f mm along the cuff; negative = the parent is inside "
                                "the cuff's wall; poking = the parent is outside the cuff's OUTER surface"
                                % (360 // angles, step_mm)),
                    "samples": int(len(g)), "ray_misses": miss,
                    "gap_mm_p5": round(float(np.percentile(g, 5)), 2), "gap_mm_p50": round(float(np.percentile(g, 50)), 2),
                    "gap_mm_p95": round(float(np.percentile(g, 95)), 2),
                    "fraction_parent_inside_wall": round(float(np.mean(g < 0)), 4),
                    "fraction_loose_over_3mm": round(float(np.mean(g > 3.0)), 4),
                    "poking_samples": poke, "table": table}}
    return out
