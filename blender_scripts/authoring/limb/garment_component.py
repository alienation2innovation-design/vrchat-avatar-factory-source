"""Stage c1: a limb garment (a cuff) as its OWN closed component, sampled
from the approved source surface it was fused into. Core:
`factory/limbs/garment.py` (read its docstring for WHY each step is what it
is). This driver does the Blender work: rays, the source's own UVs and
textures, the mesh, the material, the proof.

    blender -b --factory-startup --python blender_scripts/authoring/limb/garment_component.py -- \\
        --subject <body.blend> --out <dir> --side Left \\
        --forearm-bone LeftLowerArm --hand-bone LeftHand \\
        --master <source.blend> [--master-sha256 <hex>] --master-mesh Mesh_0 --translate "x,y,z" \\
        --garment-classes cloth_dark,cloth_green,gold [--skin-classes skin] \
        [--close-gap-mm 4] --name LeftCuff \\
        [--search-from-mm 0] [--search-to-mm <forearm length>] [--angles 48] \\
        [--rings 24] [--inner-rings 6] [--thickness-mm 1.5] [--lip-steps 3] \\
        [--sample-step-mm 0.5] [--min-run-mm 30] [--step-window-mm 4] \\
        [--step-drop-mm 0.2] [--smooth-half 2] [--uniform-share 0.35] \\
        [--tex 2048x1024] [--tex-row 0] [--tex-rows 512] [--material AF_LimbGarment] \\
        [--reach-mm 120]

`--translate` (metres) maps the SOURCE into the subject's frame (a
registration, recorded). The subject's armature supplies the limb axis. The
component is written into a copy of the subject (`component.blend`), with its
three textures (base colour, metallic/roughness, tangent normal) transferred
texel by texel from the source's own maps through the source's own UVs.
Refuses (exit 1, `REFUSED` in the report) when the source has no garment run
at some angle, when the textures cannot be read, or when the closed shell
fails its own validity checks. Writes `garment-<side>.json`.

Several sides go into ONE texture: `--tex-row/--tex-rows` give this side its
band of rows; a second run with the first run's `component.blend` as the
subject adds the other side into the same images.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (REPO_ROOT, REPO_ROOT / "blender_scripts" / "authoring", REPO_ROOT / "blender_scripts" / "qa"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from factory.limbs import garment as G      # noqa: E402

# a WRITER: it runs only inside the family launcher's owned transaction
# (tools/af/lord_z_replay.run_cli_stage holds the capacity-1 lease)
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402
assert_inherited_transaction('limb_garment_component')

SCHEMA = "af-limb-garment-component/1"
MM = 1000.0


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    i = 0
    while i < len(argv):
        k = argv[i].lstrip("-").replace("-", "_")
        out[k] = argv[i + 1] if i + 1 < len(argv) else ""
        i += 2
    return out


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _refuse(report, out_dir, why):
    report.setdefault("refusals", []).append(why)
    report["verdict"] = "REFUSED"
    (out_dir / ("garment-%s.json" % report.get("side", "x"))).write_text(
        json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print("REFUSED: " + why)
    raise SystemExit(1)


# --------------------------------------------------------------------------
# images
# --------------------------------------------------------------------------

def _image_pixels(img):
    w, h = img.size
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    return buf.reshape(h, w, 4)


def _bilinear(px, uv):
    """Sample an (H, W, C) image at (N, 2) UV, wrapping, bilinear."""
    H, W = px.shape[:2]
    x = (uv[:, 0] % 1.0) * W - 0.5
    y = (uv[:, 1] % 1.0) * H - 0.5
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    tx = (x - x0)[:, None]
    ty = (y - y0)[:, None]
    x0 %= W
    y0 %= H
    x1 = (x0 + 1) % W
    y1 = (y0 + 1) % H
    return ((1 - ty) * ((1 - tx) * px[y0, x0] + tx * px[y0, x1])
            + ty * ((1 - tx) * px[y1, x0] + tx * px[y1, x1]))


def _material_maps(mat):
    """(base, mr, normal) images of a Principled material wired like a
    generated master: Base Color <- image; Metallic/Roughness <- Separate
    Color of an image; Normal <- Normal Map <- image. Any may be None."""
    base = mr = nrm = None
    nodes = mat.node_tree.nodes
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return base, mr, nrm

    def upstream_image(sock):
        seen, stack = set(), [sock]
        while stack:
            s = stack.pop()
            for lk in getattr(s, "links", []):
                nd = lk.from_node
                if nd in seen:
                    continue
                seen.add(nd)
                if nd.type == "TEX_IMAGE" and nd.image is not None:
                    return nd.image
                stack.extend(nd.inputs)
        return None

    base = upstream_image(bsdf.inputs["Base Color"])
    mr = upstream_image(bsdf.inputs["Roughness"]) or upstream_image(bsdf.inputs["Metallic"])
    nrm = upstream_image(bsdf.inputs["Normal"])
    return base, mr, nrm


# --------------------------------------------------------------------------
# the source region
# --------------------------------------------------------------------------

def _region(bpy, master, T, axis0, axis, lo_mm, hi_mm, reach_mm):
    """Triangles of the source within the station window and reach of the
    axis, as a temporary mesh (for tangents) + numpy arrays + a BVH."""
    from mathutils.bvhtree import BVHTree
    me = master.data
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    tv = np.empty(nt * 3, dtype=np.int64)
    me.loop_triangles.foreach_get("vertices", tv)
    tl = np.empty(nt * 3, dtype=np.int64)
    me.loop_triangles.foreach_get("loops", tl)
    nv = len(me.vertices)
    co = np.empty(nv * 3)
    me.vertices.foreach_get("co", co)
    M = np.array(master.matrix_world)
    W = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3] + T
    tv = tv.reshape(-1, 3)
    tl = tl.reshape(-1, 3)
    cen = W[tv].mean(axis=1)
    rel = cen - axis0
    st = rel @ axis * MM
    rad = np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1) * MM
    keep = (st >= lo_mm) & (st <= hi_mm) & (rad <= reach_mm)
    tv, tl = tv[keep], tl[keep]
    used, inv = np.unique(tv, return_inverse=True)
    V = W[used]
    F = inv.reshape(-1, 3)
    uv_all = np.empty(len(me.loops) * 2)
    me.uv_layers.active.data.foreach_get("uv", uv_all)
    uv_all = uv_all.reshape(-1, 2)
    UV = uv_all[tl]                      # (T, 3, 2) per corner
    # a temporary mesh with the region, for MikkTSpace tangents
    tmp = bpy.data.meshes.new("__garment_src_region__")
    tmp.from_pydata(V.tolist(), [], F.tolist())
    tmp.update()
    uvl = tmp.uv_layers.new(name="UVMap")
    uvl.data.foreach_set("uv", UV.reshape(-1).tolist())
    tmp.shade_smooth()
    tmp.calc_tangents(uvmap="UVMap")
    nl = len(tmp.loops)
    tan = np.empty(nl * 3)
    tmp.loops.foreach_get("tangent", tan)
    sgn = np.empty(nl)
    tmp.loops.foreach_get("bitangent_sign", sgn)
    nrm = np.empty(nl * 3)
    tmp.corner_normals.foreach_get("vector", nrm) if hasattr(tmp, "corner_normals") \
        else tmp.loops.foreach_get("normal", nrm)
    TAN = tan.reshape(-1, 3, 3)
    SGN = sgn.reshape(-1, 3)
    NRM = nrm.reshape(-1, 3, 3)
    bpy.data.meshes.remove(tmp)
    bvh = BVHTree.FromPolygons(V.tolist(), F.tolist(), all_triangles=True)
    return {"V": V, "F": F, "UV": UV, "TAN": TAN, "SGN": SGN, "NRM": NRM, "bvh": bvh,
            "triangles": int(len(F))}


def _bary(P, A, B, C):
    v0, v1, v2 = B - A, C - A, P - A
    d00 = (v0 * v0).sum(-1)
    d01 = (v0 * v1).sum(-1)
    d11 = (v1 * v1).sum(-1)
    d20 = (v2 * v0).sum(-1)
    d21 = (v2 * v1).sum(-1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-30, 1e-30, den)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    return np.stack([1 - v - w, v, w], axis=-1)


def _lookup(reg, points):
    """Nearest source point for each query: (tri index, barycentric, dist)."""
    bvh = reg["bvh"]
    tri = np.empty(len(points), dtype=np.int64)
    loc = np.empty((len(points), 3))
    dist = np.empty(len(points))
    for i, p in enumerate(points):
        hit = bvh.find_nearest(p)
        if hit[0] is None:
            tri[i], loc[i], dist[i] = -1, p, np.inf
        else:
            loc[i] = hit[0]
            tri[i] = hit[2]
            dist[i] = hit[3]
    ok = tri >= 0
    t = np.where(ok, tri, 0)
    V, F = reg["V"], reg["F"]
    b = _bary(loc, V[F[t, 0]], V[F[t, 1]], V[F[t, 2]])
    b = np.clip(b, 0.0, 1.0)
    b /= b.sum(axis=1, keepdims=True)
    return t, b, dist, ok


def _ray(reg, origins, dirs, reach_m):
    """First hit going outward from the axis: (points, tri, radius-free dist)."""
    from mathutils import Vector
    bvh = reg["bvh"]
    pts = np.full((len(origins), 3), np.nan)
    tri = np.full(len(origins), -1, dtype=np.int64)
    for i, (o, d) in enumerate(zip(origins, dirs)):
        hit = bvh.ray_cast(Vector(o), Vector(d), reach_m)
        if hit[0] is not None:
            pts[i] = hit[0]
            tri[i] = hit[2]
    return pts, tri


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main() -> int:
    import bpy
    t_start = time.time()
    a = _args()
    for k in ("subject", "out", "side", "forearm_bone", "hand_bone", "master", "translate",
              "garment_classes", "name"):
        if not a.get(k):
            raise SystemExit("--%s is required" % k.replace("_", "-"))
    out_dir = Path(a["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    side = a["side"]
    P = {
        "angles": int(a.get("angles") or 48), "rings": int(a.get("rings") or 24),
        "inner_rings": int(a.get("inner_rings") or 6),
        "thickness_mm": float(a.get("thickness_mm") or 1.5),
        "lip_steps": int(a.get("lip_steps") or 3),
        "sample_step_mm": float(a.get("sample_step_mm") or 0.5),
        "min_run_mm": float(a.get("min_run_mm") or 30.0),
        "step_window_mm": float(a.get("step_window_mm") or 4.0),
        "step_drop_mm": float(a.get("step_drop_mm") or 0.2),
        "smooth_half": int(a.get("smooth_half") or 2),
        "uniform_share": float(a.get("uniform_share") or 0.35),
        "border_rings": int(a.get("border_rings") or 0),
        "border_zone_mm": float(a.get("border_zone_mm") or 6.0),
        "reach_mm": float(a.get("reach_mm") or 120.0),
        "tex": a.get("tex") or "2048x1024", "tex_row": int(a.get("tex_row") or 0),
        "tex_rows": int(a.get("tex_rows") or 512),
        "material": a.get("material") or "AF_LimbGarment",
        "garment_classes": [c for c in a["garment_classes"].split(",") if c],
        "skin_classes": [c for c in (a.get("skin_classes") or "skin").split(",") if c],
        "close_gap_mm": float(a.get("close_gap_mm") or 4.0),
    }
    subject = Path(a["subject"]).resolve()
    master_path = Path(a["master"]).resolve()
    T = np.array([float(x) for x in a["translate"].split(",")])
    report = {"schema": SCHEMA, "side": side, "name": a["name"], "parameters": P,
              "inputs": {"subject": {"path": subject.as_posix(), "sha256": _sha(subject)},
                         "master": {"path": master_path.as_posix(), "sha256": _sha(master_path),
                                    "mesh": a.get("master_mesh") or "Mesh_0"},
                         "translate_m": T.tolist()},
              "refusals": [], "derived": {
                  "what": "the component's OUTER surface is sampled on the source at every "
                          "vertex; its LIP and INNER WALL are constructed (derived) and "
                          "labelled so (face attribute af_derived = 1)"}}

    # the construction source is HASH-BOUND: a different file under the same
    # path must refuse, never quietly become the authority
    if a.get("master_sha256") and a["master_sha256"] != report["inputs"]["master"]["sha256"]:
        _refuse(report, out_dir, "the master at %s is not the bound source (sha256 %s, bound %s)"
                % (master_path.as_posix(), report["inputs"]["master"]["sha256"], a["master_sha256"]))
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if arm is None:
        _refuse(report, out_dir, "the subject has no armature to take the limb axis from")
    Mw = np.array(arm.matrix_world)
    fb, hb = arm.data.bones.get(a["forearm_bone"]), arm.data.bones.get(a["hand_bone"])
    if fb is None or hb is None:
        _refuse(report, out_dir, "bones %s/%s not in the armature" % (a["forearm_bone"], a["hand_bone"]))
    lh = np.array(fb.head_local) @ Mw[:3, :3].T + Mw[:3, 3]
    hh = np.array(hb.head_local) @ Mw[:3, :3].T + Mw[:3, 3]
    axis = (hh - lh) / np.linalg.norm(hh - lh)
    length_mm = float(np.linalg.norm(hh - lh) * MM)
    lo = float(a.get("search_from_mm") or 0.0)
    hi = float(a["search_to_mm"]) if a.get("search_to_mm") else length_mm
    report["frame"] = {"origin_bone_head": a["forearm_bone"], "toward": a["hand_bone"],
                       "origin_m": lh.tolist(), "axis": axis.tolist(),
                       "forearm_length_mm": round(length_mm, 3), "search_mm": [lo, hi]}

    # the source, linked in (its material and images come with it)
    with bpy.data.libraries.load(str(master_path), link=False) as (src, dst):
        dst.objects = [a.get("master_mesh") or "Mesh_0"]
    master = dst.objects[0]
    if master is None or master.type != "MESH":
        _refuse(report, out_dir, "the master mesh was not found in the source file")
    reg = _region(bpy, master, T, lh, axis, lo - 25.0, hi + 25.0, P["reach_mm"])
    report["source_region_triangles"] = reg["triangles"]
    base_img, mr_img, nrm_img = _material_maps(master.material_slots[0].material)
    if base_img is None:
        _refuse(report, out_dir, "the source material has no base-colour image")
    base_px = _image_pixels(base_img)
    mr_px = _image_pixels(mr_img) if mr_img is not None else None
    nrm_px = _image_pixels(nrm_img) if nrm_img is not None else None
    report["source_maps"] = {k: (None if im is None else {"name": im.name, "size": list(im.size)})
                             for k, im in (("base", base_img), ("metal_rough", mr_img), ("normal", nrm_img))}

    from lb_retopo.common import classify_colours, MAT_CLASSES   # noqa: E402

    # --- the axis through the section centres (not the bone line) --------
    ref = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = ref - axis * (ref @ axis)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    s_fine = np.arange(lo, hi + 1e-9, P["sample_step_mm"])
    A = P["angles"]
    th = np.linspace(0.0, 2 * np.pi, A, endpoint=False)
    # seam on the MEDIAL side: the angle facing the body's midline
    mid = np.array([0.0, lh[1], lh[2]])
    med = mid - lh
    med = med - axis * (med @ axis)
    phi0 = math.atan2(float(med @ e2), float(med @ e1))
    th = th + phi0
    dirs = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2

    def sample(stations, centres):
        o = np.repeat(centres[None, :, :], A, axis=0).reshape(-1, 3)
        d = np.repeat(dirs[:, None, :], len(stations), axis=1).reshape(-1, 3)
        pts, tri = _ray(reg, o, d, P["reach_mm"] / MM)
        return pts.reshape(A, len(stations), 3), tri.reshape(A, len(stations))

    centres = lh + np.outer(s_fine / MM, axis)
    pts, tri = sample(s_fine, centres)
    # refit the axis through the per-station centroid of the hits
    cen = np.nanmean(pts, axis=0)
    ok = np.all(np.isfinite(cen), axis=1)
    if ok.sum() < 10:
        _refuse(report, out_dir, "too few stations hit the source around the axis")
    c_ok = cen[ok]
    m0 = c_ok.mean(axis=0)
    _u, _s, vt = np.linalg.svd(c_ok - m0)
    ax2 = vt[0] if vt[0] @ axis > 0 else -vt[0]
    report["axis_refit"] = {"angle_to_bone_axis_deg": round(math.degrees(math.acos(min(1.0, float(ax2 @ axis)))), 3),
                            "through_mm": (m0 * MM).round(3).tolist()}
    axis = ax2
    e1 = e1 - axis * (e1 @ axis)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    dirs = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2
    origin = m0 + axis * ((lh - m0) @ axis)          # station 0 = the forearm bone head's station
    report["frame_refit"] = {"axis": axis.tolist(), "origin_m": origin.tolist(), "e1": e1.tolist(),
                             "what": "the limb axis refitted through the section centres; station 0 is "
                                     "the forearm bone head's station on it"}

    def centre_at(st_mm):
        return origin + np.outer(np.atleast_1d(st_mm) / MM, axis)

    pts, tri = sample(s_fine, centre_at(s_fine))
    rad = np.linalg.norm(pts - centre_at(s_fine)[None, :, :], axis=2) * MM

    # --- colour of every hit, through the source's own UVs -------------
    tflat = tri.reshape(-1)
    hit_ok = tflat >= 0
    t_safe = np.where(hit_ok, tflat, 0)
    V, F = reg["V"], reg["F"]
    pflat = np.nan_to_num(pts.reshape(-1, 3))
    b = _bary(pflat, V[F[t_safe, 0]], V[F[t_safe, 1]], V[F[t_safe, 2]])
    uv = (reg["UV"][t_safe] * b[:, :, None]).sum(axis=1)
    rgb = _bilinear(base_px[:, :, :3], uv).astype(np.float64)
    cid, _sat, _val = classify_colours(rgb)
    names = np.array([MAT_CLASSES[int(c)] for c in cid])
    # the garment is what is NOT skin (skin classifies reliably; dark gold
    # and shaded green fall into "other"); the positive classes are reported
    garment = (~np.isin(names, P["skin_classes"]) & hit_ok).reshape(A, len(s_fine))
    positive = (np.isin(names, P["garment_classes"]) & hit_ok).reshape(A, len(s_fine))
    cls_grid = names.reshape(A, len(s_fine))
    report["sampling"] = {
        "stations": [float(s_fine[0]), float(s_fine[-1]), len(s_fine)],
        "hit_fraction_per_angle": [round(float(v), 3) for v in hit_ok.reshape(A, -1).mean(axis=1)],
        "not_skin_fraction_per_angle": [round(float(v), 3) for v in garment.mean(axis=1)],
        "garment_class_fraction_per_angle": [round(float(v), 3) for v in positive.mean(axis=1)],
        "median_radius_mm_per_angle": [round(float(np.nanmedian(r)), 2) if np.isfinite(r).any() else None
                                       for r in rad],
        "classes": {str(k): int(v) for k, v in zip(*np.unique(names[hit_ok], return_counts=True))},
        "angle0_classes_every_10mm": [str(cls_grid[0, i]) for i in range(0, len(s_fine), 20)],
    }
    try:
        bd = G.borders(s_fine, garment, rad, min_run=P["min_run_mm"],
                       step_window=P["step_window_mm"], step_drop=P["step_drop_mm"],
                       smooth_half=P["smooth_half"], close_gap=P["close_gap_mm"])
    except G.GarmentError as e:
        _refuse(report, out_dir, "source garment: %s" % e)
    report["borders_mm"] = bd.to_json()
    # A WRIST CUE on the source, reported, never used here: the station of the
    # smallest skin SECTION (mean ray radius over all angles, every hit skin)
    # within `wrist_window` distal of the garment's median distal border.
    b1m = float(np.median(bd.distal))
    ww = float(a.get("wrist_window_mm") or 30.0)
    skin_all = (~garment).all(axis=0) & np.isfinite(rad).all(axis=0)
    sel = (s_fine > b1m) & (s_fine <= b1m + ww) & skin_all
    cue = None
    if sel.any():
        mean_r = np.nanmean(rad, axis=0)
        i_min = np.flatnonzero(sel)[int(np.argmin(mean_r[sel]))]
        # the valley's extent: from the border to where the section regains
        # the border's radius -- the source's own size for "where the wrist is"
        i_b = int(np.argmin(np.abs(s_fine - b1m)))
        r_border = float(mean_r[i_b])
        after = np.flatnonzero((np.arange(len(s_fine)) > i_min) & (mean_r >= r_border))
        s_back = float(s_fine[after[0]]) if len(after) else None
        cue = {"station_mm": round(float(s_fine[i_min]), 2), "mean_radius_mm": round(float(mean_r[i_min]), 3),
               "window_mm": [round(b1m, 2), round(b1m + ww, 2)],
               "valley": {"from_border_mm": round(b1m, 2), "border_radius_mm": round(r_border, 3),
                          "regains_border_radius_at_mm": (round(s_back, 2) if s_back is not None else None),
                          "extent_mm": (round(s_back - b1m, 2) if s_back is not None else None)},
               "kind": "measured", "what": "smallest all-skin section distal of the garment on the SOURCE"}
    report["source_wrist_cue"] = cue
    report["borders_summary_mm"] = {
        "proximal": [round(float(bd.proximal.min()), 2), round(float(np.median(bd.proximal)), 2),
                     round(float(bd.proximal.max()), 2)],
        "distal": [round(float(bd.distal.min()), 2), round(float(np.median(bd.distal)), 2),
                   round(float(bd.distal.max()), 2)]}

    # --- rings --------------------------------------------------------------
    Vf = 241
    vfine = np.linspace(0.0, 1.0, Vf)
    s_of = bd.proximal[:, None] + vfine[None, :] * (bd.distal - bd.proximal)[:, None]   # (A, Vf)
    r_fine = np.stack([np.interp(s_of[i], s_fine, np.where(np.isfinite(rad[i]), rad[i],
                                                            np.nanmedian(rad[i]))) for i in range(A)])
    vr = G.ring_parameters(r_fine, P["rings"], P["uniform_share"])
    # the borders carry the finest relief (the lip bead): extra rings at even
    # spacing inside `border_zone_mm` of each end
    nb, zone = P["border_rings"], P["border_zone_mm"]
    if nb > 0:
        span = float(np.median(bd.distal - bd.proximal))
        z = min(zone / max(span, 1e-6), 0.25)
        extra = np.concatenate([np.linspace(0.0, z, nb + 2)[1:-1], 1.0 - np.linspace(0.0, z, nb + 2)[1:-1]])
        vr = np.unique(np.round(np.concatenate([vr, extra]), 6))
    K = len(vr)
    s_ring = bd.proximal[None, :] + vr[:, None] * (bd.distal - bd.proximal)[None, :]      # (K, A)
    Pout = np.empty((K, A, 3))
    for i in range(K):
        o = centre_at(s_ring[i])
        hp, ht = _ray(reg, o, dirs, P["reach_mm"] / MM)
        if not np.all(np.isfinite(hp)):
            _refuse(report, out_dir, "ring %d: a ray missed the source surface" % i)
        Pout[i] = hp
    r_out = np.linalg.norm(Pout - np.stack([centre_at(s_ring[i]) for i in range(K)]), axis=2) * MM

    # --- the closed shell: lips + inner wall (DERIVED) ------------------
    t_mm = P["thickness_mm"]
    # the minimum is taken over the outer rings nearest each inner ring only
    win = max(1, int(round(K / max(P["inner_rings"], 2) / 2.0)))
    r_in_rings = G.inner_radius(r_out, t_mm, win)                   # (K, A)
    vin = np.linspace(0.0, 1.0, P["inner_rings"])
    s_in = bd.proximal[None, :] + vin[:, None] * (bd.distal - bd.proximal)[None, :]
    r_in = np.empty((len(vin), A))
    for j in range(A):
        r_in[:, j] = np.interp(vin, vr, r_in_rings[:, j])
    Pin = np.stack([centre_at(s_in[k]) + (r_in[k][:, None] / MM) * dirs for k in range(len(vin))])
    lip = G.lip_profile(P["lip_steps"])

    def lip_rings(end):
        i_out = 0 if end == "proximal" else K - 1
        i_in = 0 if end == "proximal" else len(vin) - 1
        sgn = -1.0 if end == "proximal" else 1.0
        rings = []
        for inset, ax_f in lip:
            r = r_out[i_out] - inset * (r_out[i_out] - r_in[i_in])
            s = s_ring[i_out] + sgn * ax_f * t_mm
            rings.append(centre_at(s) + (r[:, None] / MM) * dirs)
        return rings

    lipD = lip_rings("distal")
    lipP = lip_rings("proximal")
    ring_seq = ([("outer", i, Pout[i]) for i in range(K)] +
                [("lip_d", k, r) for k, r in enumerate(lipD)] +
                [("inner", k, Pin[k]) for k in range(len(vin) - 1, -1, -1)] +
                [("lip_p", k, r) for k, r in reversed(list(enumerate(lipP)))])
    nR = len(ring_seq)
    Vc = np.concatenate([r for _k, _i, r in ring_seq])
    quads = []
    for i in range(nR):                              # closed in BOTH directions (a torus)
        i2 = (i + 1) % nR
        for j in range(A):
            j2 = (j + 1) % A
            quads.append((i * A + j, i * A + j2, i2 * A + j2, i2 * A + j))
    quads = np.array(quads)
    kinds = [k for k, _i, _r in ring_seq]
    derived_face = np.array([0 if (kinds[q // A] == "outer" and kinds[((q // A) + 1) % nR] == "outer") else 1
                             for q in range(len(quads))], dtype=np.int32)

    # --- UVs: this side's band of rows; outer island + a rim strip ---------
    TW, TH = (int(x) for x in P["tex"].lower().split("x"))
    row0, rows = P["tex_row"], P["tex_rows"]
    pad = 6
    strip_rows = max(16, rows // 12)
    outer_rows = rows - strip_rows - 3 * pad
    u0, u1 = pad / TW, (TW - pad) / TW
    # outer v by mean arc length along the profile
    seg = np.linalg.norm(np.diff(Pout, axis=0), axis=2).mean(axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    arc /= arc[-1]
    vo0 = (row0 + pad) / TH
    vo1 = (row0 + pad + outer_rows) / TH
    v_outer = vo0 + arc * (vo1 - vo0)
    vs0 = (row0 + 2 * pad + outer_rows) / TH
    vs1 = (row0 + 2 * pad + outer_rows + strip_rows) / TH
    n_strip = nR - K + 1                          # rings from outer[K-1] round to outer[0]
    ring_v = np.empty(nR)
    ring_v[:K] = v_outer
    for idx in range(K, nR):
        ring_v[idx] = vs0 + (idx - K + 1) / n_strip * (vs1 - vs0)
    loops_uv = []
    for (qa, qb, qc, qd) in quads:
        ra, ja = divmod(qa, A)
        rc, jc = divmod(qc, A)
        # column coordinate, unwrapped at the seam
        cu = [ja, (ja + 1), (ja + 1), ja]
        rr = [ra, ra, (ra + 1) % nR, (ra + 1) % nR]
        vv = []
        for r_i in rr:
            vv.append(ring_v[r_i])
        # the quad joining the last strip ring back to outer[0] belongs to the strip
        if ra == nR - 1:
            vv[2] = vv[3] = vs1
        if ra == K - 1:                                # outer[K-1] -> first lip ring: strip start
            vv[0] = vv[1] = vs0
        loops_uv.append([(u0 + (c / A) * (u1 - u0), v) for c, v in zip(cu, vv)])

    # --- the object -------------------------------------------------------
    me = bpy.data.meshes.new(a["name"])
    me.from_pydata(Vc.tolist(), [], quads.tolist())
    me.update()
    uvl = me.uv_layers.new(name="UVMap")
    flat_uv = [c for q in loops_uv for uvp in q for c in uvp]
    uvl.data.foreach_set("uv", flat_uv)
    me.shade_smooth()
    # sharp edges along the outer border rings (the rim's top edge)
    sharp = me.attributes.new("sharp_edge", "BOOLEAN", "EDGE")
    border_rings = {0, K - 1}
    ev = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", ev)
    ev = ev.reshape(-1, 2)
    sh = [(e[0] // A == e[1] // A) and (e[0] // A in border_rings) for e in ev]
    sharp.data.foreach_set("value", sh)
    der = me.attributes.new("af_derived", "INT", "FACE")
    der.data.foreach_set("value", derived_face.tolist())
    ob = bpy.data.objects.new(a["name"], me)
    bpy.context.scene.collection.objects.link(ob)
    ob["af_component"] = "limb garment sampled from the source; outer = source surface, lip/inner = derived"
    ob["af_source_sha256"] = report["inputs"]["master"]["sha256"]
    # outward orientation: the outer faces' normals must point away from the axis
    fn = np.empty(len(me.polygons) * 3)
    me.polygons.foreach_get("normal", fn)
    fn = fn.reshape(-1, 3)
    fc = np.empty(len(me.polygons) * 3)
    me.polygons.foreach_get("center", fc)
    fc = fc.reshape(-1, 3)
    radial = fc - (origin + np.outer((fc - origin) @ axis, axis))
    outer_mask = derived_face == 0
    if np.mean(np.sum(fn[outer_mask] * radial[outer_mask], axis=1) > 0) < 0.5:
        me.flip_normals()
        me.update()
        me.polygons.foreach_get("normal", fn)
        fn = fn.reshape(-1, 3)
    facing = float(np.mean(np.sum(fn[outer_mask] * radial[outer_mask], axis=1) > 0))
    report["outer_faces_facing_out"] = round(facing, 4)
    if facing < 0.98:
        _refuse(report, out_dir, "outer faces do not face outward (%.3f)" % facing)

    # --- textures: this side's rows, transferred from the source ---------
    def get_img(name, colorspace):
        img = bpy.data.images.get(name)
        if img is None or tuple(img.size) != (TW, TH):
            img = bpy.data.images.new(name, TW, TH, alpha=False, float_buffer=False)
            img.colorspace_settings.name = colorspace
            px = np.zeros((TH, TW, 4), dtype=np.float32)
            px[..., 3] = 1.0
            if name.endswith("_normal"):
                px[..., 0] = px[..., 1] = 0.5
                px[..., 2] = 1.0
            if name.endswith("_mr"):
                px[..., 1] = 0.6
            img.pixels.foreach_set(px.ravel())
        return img

    mname = P["material"]
    img_base = get_img(mname + "_base", "sRGB")
    img_mr = get_img(mname + "_mr", "Non-Color")
    img_n = get_img(mname + "_normal", "Non-Color")
    PXb = _image_pixels(img_base).copy()
    PXm = _image_pixels(img_mr).copy()
    PXn = _image_pixels(img_n).copy()

    # outer island texels
    x0, x1 = pad, TW - pad
    y0o, y1o = row0 + pad, row0 + pad + outer_rows
    uvt, pxt = G.texel_centres(x0, y0o, x1 - x0, y1o - y0o, (TW, TH))
    # outer grid in (rings, cols+1) with the seam column repeated for bilinear
    Pgrid = Pout
    pts_t, _seg = G.grid_point((u0, u1, v_outer), uvt[:, 0], uvt[:, 1], Pgrid)
    tri_t, b_t, dist_t, ok_t = _lookup(reg, pts_t)
    src_uv = (reg["UV"][tri_t] * b_t[:, :, None]).sum(axis=1)
    col = _bilinear(base_px, src_uv)
    PXb[pxt[:, 1], pxt[:, 0], :3] = col[:, :3]
    if mr_px is not None:
        PXm[pxt[:, 1], pxt[:, 0], :3] = _bilinear(mr_px, src_uv)[:, :3]
    if nrm_px is not None:
        n_ts = _bilinear(nrm_px, src_uv)[:, :3] * 2.0 - 1.0
        Tm = (reg["TAN"][tri_t] * b_t[:, :, None]).sum(axis=1)
        Nm = (reg["NRM"][tri_t] * b_t[:, :, None]).sum(axis=1)
        Nm /= np.linalg.norm(Nm, axis=1, keepdims=True) + 1e-12
        Tm = Tm - Nm * np.sum(Tm * Nm, axis=1, keepdims=True)
        Tm /= np.linalg.norm(Tm, axis=1, keepdims=True) + 1e-12
        Sm = np.sign((reg["SGN"][tri_t] * b_t).sum(axis=1))
        Sm[Sm == 0] = 1.0
        Bm = Sm[:, None] * np.cross(Nm, Tm)
        n_w = Tm * n_ts[:, :1] + Bm * n_ts[:, 1:2] + Nm * n_ts[:, 2:3]
        n_w /= np.linalg.norm(n_w, axis=1, keepdims=True) + 1e-12
        # the component's own frame at the texel: d/du (around), d/dv (along)
        eps_u = (u1 - u0) / A * 0.25
        eps_v = 0.25 / TH
        pu, _ = G.grid_point((u0, u1, v_outer), uvt[:, 0] + eps_u, uvt[:, 1], Pgrid)
        pv, _ = G.grid_point((u0, u1, v_outer), uvt[:, 0], np.minimum(uvt[:, 1] + eps_v, v_outer[-1]), Pgrid)
        pv2, _ = G.grid_point((u0, u1, v_outer), uvt[:, 0], np.maximum(uvt[:, 1] - eps_v, v_outer[0]), Pgrid)
        du = pu - pts_t
        dv = pv - pv2
        Nc = np.cross(du, dv)
        Nc /= np.linalg.norm(Nc, axis=1, keepdims=True) + 1e-12
        if np.mean(np.sum(Nc * Nm, axis=1)) < 0:
            Nc = -Nc
        Tc = du - Nc * np.sum(du * Nc, axis=1, keepdims=True)
        Tc /= np.linalg.norm(Tc, axis=1, keepdims=True) + 1e-12
        Bc = np.cross(Nc, Tc)
        if np.mean(np.sum(Bc * dv, axis=1)) < 0:
            Bc = -Bc
        n_new = np.stack([np.sum(n_w * Tc, 1), np.sum(n_w * Bc, 1), np.sum(n_w * Nc, 1)], axis=1)
        PXn[pxt[:, 1], pxt[:, 0], :3] = np.clip(n_new * 0.5 + 0.5, 0.0, 1.0)
    report["texture_transfer"] = {
        "outer_texels": int(len(pxt)),
        "nearest_source_mm": {"p50": round(float(np.median(dist_t) * MM), 4),
                              "p99": round(float(np.percentile(dist_t, 99) * MM), 4),
                              "max": round(float(dist_t.max() * MM), 4)},
        "normal": "re-expressed from the source tangent frame (MikkTSpace of the source region) into "
                  "the component's own u/v frame" if nrm_px is not None else "no source normal map"}

    # rim strip texels: sample the border ring (just inside the garment)
    y0s, y1s = row0 + 2 * pad + outer_rows, row0 + 2 * pad + outer_rows + strip_rows
    uvs, pxs = G.texel_centres(x0, y0s, x1 - x0, y1s - y0s, (TW, TH))
    w = (uvs[:, 1] - vs0) / (vs1 - vs0)
    # a few mm INSIDE the border: at the border itself some angles read the
    # skin beyond the rim, which painted a lilac fringe on the lip (c1-v4)
    vv = np.where(w < 0.5, v_outer[0] + 0.96 * (v_outer[-1] - v_outer[0]),
                  v_outer[0] + 0.04 * (v_outer[-1] - v_outer[0]))
    pts_s, _ = G.grid_point((u0, u1, v_outer), uvs[:, 0], vv, Pgrid)
    tri_s, b_s, _d, _o = _lookup(reg, pts_s)
    suv = (reg["UV"][tri_s] * b_s[:, :, None]).sum(axis=1)
    PXb[pxs[:, 1], pxs[:, 0], :3] = _bilinear(base_px, suv)[:, :3]
    if mr_px is not None:
        PXm[pxs[:, 1], pxs[:, 0], :3] = _bilinear(mr_px, suv)[:, :3]

    # gutters inside this side's rows only
    band = slice(row0, row0 + rows)
    for PX in (PXb, PXm, PXn):
        filled = np.zeros((TH, TW), dtype=bool)
        filled[pxt[:, 1], pxt[:, 0]] = True
        filled[pxs[:, 1], pxs[:, 0]] = True
        sub, _f = G.dilate_island(PX[band, :, :3].astype(np.float64), filled[band], pad - 1)
        PX[band, :, :3] = sub
    # A FRESH image per write: `pack()` on an image that is already packed
    # keeps the OLD packed bytes (found 2026-09-28: the second side's band
    # rendered black because the packed copy still held the first run's
    # image). The old datablock is remapped to the new one and removed.
    def fresh(old, PX, colorspace):
        name = old.name
        new = bpy.data.images.new(name + "__new", TW, TH, alpha=False, float_buffer=False)
        new.colorspace_settings.name = colorspace
        new.pixels.foreach_set(PX.ravel())
        new.filepath_raw = str(out_dir / (name + ".png"))
        new.file_format = "PNG"
        new.save()
        new.pack()
        old.user_remap(new)
        bpy.data.images.remove(old)
        new.name = name
        return new

    img_base = fresh(img_base, PXb, "sRGB")
    img_mr = fresh(img_mr, PXm, "Non-Color")
    img_n = fresh(img_n, PXn, "Non-Color")

    # --- the material (same wiring as the source) ------------------------
    mat = bpy.data.materials.get(mname)
    if mat is None:
        mat = bpy.data.materials.new(mname)
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        tb = nt.nodes.new("ShaderNodeTexImage")
        tb.image = img_base
        tm = nt.nodes.new("ShaderNodeTexImage")
        tm.image = img_mr
        sp = nt.nodes.new("ShaderNodeSeparateColor")
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = img_n
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(tb.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(tm.outputs["Color"], sp.inputs["Color"])
        nt.links.new(sp.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sp.outputs["Blue"], bsdf.inputs["Metallic"])
        nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    me.materials.append(mat)

    # --- proof: correspondence to the source -----------------------------
    from mathutils.bvhtree import BVHTree
    outer_faces = quads[derived_face == 0]
    fcent = Vc[outer_faces].mean(axis=1)
    _t, _b, d_fc, _ok = _lookup(reg, fcent)
    comp_bvh = BVHTree.FromPolygons(Vc.tolist(), outer_faces.tolist())
    # source garment points inside the borders -> nearest on the component
    Aidx = np.arange(A)
    src_pts = []
    for i in range(A):
        sel = (s_fine >= bd.proximal[i] + 1.0) & (s_fine <= bd.distal[i] - 1.0)
        src_pts.append(pts[i][sel])
    src_pts = np.concatenate(src_pts)
    src_pts = src_pts[np.all(np.isfinite(src_pts), axis=1)]
    d_sc = np.array([comp_bvh.find_nearest(p)[3] for p in src_pts]) * MM
    tris = int(sum(len(p.vertices) - 2 for p in me.polygons))
    report["component"] = {
        "object": ob.name, "vertices": int(len(Vc)), "faces": int(len(quads)), "triangles": tris,
        "outer_rings": K, "angles": A, "inner_rings": len(vin), "lip_steps": P["lip_steps"],
        "derived_faces": int(derived_face.sum()), "outer_faces": int((derived_face == 0).sum()),
        "ring_stations_mm_median": [round(float(np.median(s_ring[i])), 2) for i in range(K)],
        "outer_radius_mm_median": [round(float(np.median(r_out[i])), 2) for i in range(K)],
        "inner_wall_thickness_mm": t_mm,
        "correspondence_mm": {
            "outer_vertices_to_source": "0 by construction (every outer vertex is a ray hit on the source)",
            "outer_face_centres_to_source": {"p50": round(float(np.median(d_fc) * MM), 4),
                                             "p99": round(float(np.percentile(d_fc, 99) * MM), 4),
                                             "max": round(float(d_fc.max() * MM), 4)},
            "source_garment_to_component": {"samples": int(len(d_sc)),
                                            "p50": round(float(np.median(d_sc)), 4),
                                            "p99": round(float(np.percentile(d_sc, 99)), 4),
                                            "max": round(float(d_sc.max()), 4)}}}
    report["uv"] = {"texture": [TW, TH], "rows": [row0, row0 + rows], "outer_rows": outer_rows,
                    "strip_rows": strip_rows, "pad": pad}

    # remove the appended source before saving (object, mesh, and what only it used)
    src_mesh = master.data
    bpy.data.objects.remove(master)
    bpy.data.meshes.remove(src_mesh)
    bpy.data.orphans_purge(do_recursive=True)
    out_blend = out_dir / "component.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=True)
    report["output"] = {"blend": out_blend.as_posix(), "sha256": _sha(out_blend)}
    from blender_scripts.authoring import stage_report
    report["stage_report"] = str(stage_report.write_stage_report(
        out_blend, stage="limb garment_component", extra={"side": side, "garment": a["name"]}))
    report["verdict"] = "BUILT"
    report["elapsed_s"] = round(time.time() - t_start, 1)
    report["approves"] = "NOTHING: appearance is Gary's"
    (out_dir / ("garment-%s.json" % side)).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("side", "verdict", "borders_summary_mm")}, indent=1))
    print(json.dumps(report["component"]["correspondence_mm"], indent=1), report["component"]["triangles"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
