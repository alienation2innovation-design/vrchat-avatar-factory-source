"""The forearm-to-hand junction of several surfaces on ONE grid. Read-only.

Codex/Gary (2026-09-27): finish the junction on candidate 58429048 against the
bound Meshy BODY and the approved Meshy HAND in the same frame, with Sept 8 as
a historical comparison, and verify the complete wrist-to-palm profile -- not
one matching circumference.

THE GRID. One frame for every surface: the SUBJECT's rig, origin = its Hand
bone head, axis = LowerArm head -> Hand head (+ is distal), u = axis x world Z,
v = axis x u. At every station (1 mm) and every angle (5 deg) a ray is cast
INWARD from 90 mm off the axis; its first hit is the surface's outer envelope
at that angle. Only triangles within 90 mm of the axis over the station range
are in the tree, so the thigh and the torso are never hit. A ray grid does not
depend on how densely a surface is meshed, so a 1.9M-triangle source and an
8k-triangle candidate are measured the same way.

PER STATION, per surface:
  * girth (perimeter of the hit polygon), width, depth;
  * ROUGHNESS: the radius field minus a smoothed copy of itself (Gaussian,
    sigma 3 mm along the limb, 10 deg around it); p95 and max of the absolute
    residual. A ridge or a crumpled collar is short-wavelength relief; the
    source surfaces say how much of it is intended;
  * SLOPE: the largest |dr/ds| over the angles (an abrupt flare);
  * COLOUR: mean base-colour value and saturation of the hits, and the angular
    spread of value (texture detail), sampled from each hit face's image at
    its interpolated UV. A surface without an image reports none.

    blender -b --factory-startup --python blender_scripts/qa/wrist_junction_census.py -- \
        --subject <candidate.blend> --out <json> \
        --surface NAME=<file>[@<object>][~dx,dy,dz][#<registration Left json>,<registration Right json>] ...

A `#registrations` surface is a GLB in its own frame carried into the body by
each side's measured source -> body map (hand_source_registration); each side
then reads only its own mapped copy.
"""
from __future__ import annotations

import colorsys
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

STATIONS_MM = (-100.0, 70.0)
STEP_MM = 1.0
ANGLES = 72
REACH_M = 0.090


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {"surface": []}
    i = 0
    while i < len(argv) - 1:
        k = argv[i].lstrip("-").replace("-", "_")
        if k == "surface":
            out["surface"].append(argv[i + 1])
        else:
            out[k] = argv[i + 1]
        i += 2
    return out


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gaussian_smooth(field, sigma_s, sigma_t):
    """Separable Gaussian: rows are stations (edge-padded), columns are angles
    (periodic). NaNs are ignored by normalised convolution."""
    def kernel(sig):
        r = max(1, int(round(3 * sig)))
        x = np.arange(-r, r + 1)
        k = np.exp(-0.5 * (x / sig) ** 2)
        return k / k.sum(), r
    ok = np.isfinite(field)
    f = np.where(ok, field, 0.0)
    w = ok.astype(float)
    ks, rs = kernel(sigma_s)
    kt, rt = kernel(sigma_t)
    def conv_s(a):
        p = np.pad(a, ((rs, rs), (0, 0)), mode="edge")
        return sum(ks[j] * p[j:j + a.shape[0]] for j in range(len(ks)))
    def conv_t(a):
        p = np.concatenate([a[:, -rt:], a, a[:, :rt]], axis=1)
        return sum(kt[j] * p[:, j:j + a.shape[1]] for j in range(len(kt)))
    num = conv_t(conv_s(f))
    den = conv_t(conv_s(w))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 1e-6, num / den, np.nan)


def roughness(field, step_mm, angle_step_deg, sigma_s_mm=3.0, sigma_t_deg=10.0):
    smooth = gaussian_smooth(field, sigma_s_mm / step_mm, sigma_t_deg / angle_step_deg)
    return field - smooth


def polygon_perimeter(radii, thetas):
    ok = np.isfinite(radii)
    if ok.sum() < 3:
        return float("nan")
    x, y = radii[ok] * np.cos(thetas[ok]), radii[ok] * np.sin(thetas[ok])
    return float(np.hypot(np.diff(np.append(x, x[0])), np.diff(np.append(y, y[0]))).sum())


def _images(me):
    imgs = {}
    for i, mat in enumerate(me.materials):
        img = None
        if mat and mat.use_nodes:
            for l in mat.node_tree.links:
                if l.to_socket.name == "Base Color" and l.from_node.type == "TEX_IMAGE":
                    img = l.from_node.image
        if img is not None and img.size[0] > 0:
            w, h = img.size
            px = np.empty(w * h * 4, dtype=np.float32)
            img.pixels.foreach_get(px)
            imgs[i] = px.reshape(h, w, 4)
    return imgs


def load_surface(spec, subject_path):
    """-> dict(tris (n,3,3) world, uv (n,3,2) or None, mat (n,), images, path, sha)."""
    import bpy
    name, rest = spec.split("=", 1)
    regs = None
    if "#" in rest:
        rest, r = rest.split("#", 1)
        regs = dict(zip(("Left", "Right"), [json.loads(Path(x).read_text(encoding="utf-8")) for x in r.split(",")]))
    shift = np.zeros(3)
    if "~" in rest:
        # a recorded rigid translation into the body frame (e.g. the retopo's
        # s5 grounding offset, applied as body = master - offset)
        rest, t = rest.split("~", 1)
        shift = np.array([float(x) for x in t.split(",")])
    obj_name = None
    if "@" in rest:
        rest, obj_name = rest.split("@", 1)
    path = Path(rest).resolve()
    bpy.ops.wm.read_homefile(use_empty=True)
    if path.suffix.lower() in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(path))
    else:
        bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if obj_name:
        meshes = [bpy.data.objects[obj_name]]
    elif path.suffix.lower() not in (".glb", ".gltf"):
        meshes = [max(meshes, key=lambda o: len(o.data.vertices))]
    tris, uvs, mats, images = [], [], [], {}
    for o in meshes:
        me = o.data
        me.calc_loop_triangles()
        M = np.array(o.matrix_world)
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3] + shift
        n = len(me.loop_triangles)
        tv = np.empty(n * 3, dtype=np.int64)
        me.loop_triangles.foreach_get("vertices", tv)
        tris.append(co[tv.reshape(-1, 3)])
        tm = np.empty(n, dtype=np.int64)
        me.loop_triangles.foreach_get("material_index", tm)
        base = len(images)
        imgs = _images(me)
        for k, v in imgs.items():
            images[base + k] = v
        mats.append(tm + base)
        if me.uv_layers.active is not None:
            tl = np.empty(n * 3, dtype=np.int64)
            me.loop_triangles.foreach_get("loops", tl)
            luv = np.empty(len(me.loops) * 2)
            me.uv_layers.active.data.foreach_get("uv", luv)
            uvs.append(luv.reshape(-1, 2)[tl].reshape(-1, 3, 2))
        else:
            uvs.append(np.full((n, 3, 2), np.nan))
    return {"name": name, "path": path.as_posix(), "sha256": _sha(path), "object": obj_name,
            "translation_m": shift.tolist(),
            "tris": np.vstack(tris), "uv": np.vstack(uvs), "mat": np.concatenate(mats),
            "images": images, "registrations": regs}


def frame_of(subject_path, mesh_name):
    import bpy
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=str(subject_path), load_ui=False)
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    R = np.array(rig.matrix_world)
    head = {b.name: R[:3, :3] @ np.array(b.head_local) + R[:3, 3] for b in rig.data.bones}
    frames = {}
    for side in ("Left", "Right"):
        h, la = head[side + "Hand"], head[side + "LowerArm"]
        ax = (h - la) / np.linalg.norm(h - la)
        u = np.cross(ax, [0.0, 0.0, 1.0]); u /= np.linalg.norm(u)
        v = np.cross(ax, u)
        mcp = {d: round(float((head[side + d + "Proximal"] - h) @ ax) * 1000, 2)
               for d in ("Index", "Middle", "Ring", "Little") if side + d + "Proximal" in head}
        frames[side] = {"origin": h, "axis": ax, "u": u, "v": v, "mcp_station_mm": mcp}
    return frames


def census(surface, fr, side):
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    tris = surface["tris"]
    if surface["registrations"] is not None:
        reg = surface["registrations"][side]
        L_, o_ = np.array(reg["linear"]), np.array(reg["offset"])
        tris = tris @ L_.T + o_
    o, ax, u, v = fr["origin"], fr["axis"], fr["u"], fr["v"]
    cen = tris.mean(axis=1)
    st = (cen - o) @ ax
    rad = np.linalg.norm((cen - o) - np.outer(st, ax), axis=1)
    keep = np.where((st > STATIONS_MM[0] / 1000 - 0.02) & (st < STATIONS_MM[1] / 1000 + 0.02) & (rad < REACH_M))[0]
    sub = tris[keep]
    verts = sub.reshape(-1, 3)
    tree = BVHTree.FromPolygons([tuple(p) for p in verts], [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(sub))])
    stations = np.arange(STATIONS_MM[0], STATIONS_MM[1] + 1e-9, STEP_MM)
    thetas = np.linspace(-np.pi, np.pi, ANGLES, endpoint=False)
    r = np.full((len(stations), ANGLES), np.nan)
    col = np.full((len(stations), ANGLES, 3), np.nan)
    for i, s in enumerate(stations):
        a_pt = o + ax * (s / 1000.0)
        for j, th in enumerate(thetas):
            d = np.cos(th) * u + np.sin(th) * v
            start = a_pt + d * REACH_M
            loc, _n, k, dist = tree.ray_cast(Vector(start), Vector(-d), REACH_M)
            if loc is None:
                continue
            r[i, j] = REACH_M - dist
            kk = keep[k]
            m = int(surface["mat"][kk])
            img = surface["images"].get(m)
            if img is None or not np.isfinite(surface["uv"][kk]).all():
                continue
            P = np.array(loc)
            A, B, C = sub[k]
            v0, v1, v2 = B - A, C - A, P - A
            d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
            d20, d21 = v2 @ v0, v2 @ v1
            den = d00 * d11 - d01 * d01
            if abs(den) < 1e-20:
                continue
            bb = (d11 * d20 - d01 * d21) / den
            bc = (d00 * d21 - d01 * d20) / den
            uvp = (1 - bb - bc) * surface["uv"][kk][0] + bb * surface["uv"][kk][1] + bc * surface["uv"][kk][2]
            hh, ww = img.shape[:2]
            col[i, j] = img[min(hh - 1, max(0, int((uvp[1] % 1.0) * hh))), min(ww - 1, max(0, int((uvp[0] % 1.0) * ww))), :3]
    rough = roughness(r * 1000.0, STEP_MM, 360.0 / ANGLES)
    slope = np.abs(np.gradient(r * 1000.0, STEP_MM, axis=0))
    rows = []
    for i, s in enumerate(stations):
        ok = np.isfinite(r[i])
        if ok.sum() < ANGLES * 0.8:
            rows.append({"s": round(float(s), 1), "coverage": round(float(ok.mean()), 3)})
            continue
        x, y = r[i] * np.cos(thetas), r[i] * np.sin(thetas)
        pts = np.stack([x[ok], y[ok]], axis=1)
        c = pts - pts.mean(0)
        ev = np.linalg.svd(c, full_matrices=False)[2]
        ext = [float(np.ptp(c @ e)) for e in ev]
        row = {"s": round(float(s), 1), "coverage": round(float(ok.mean()), 3),
               "girth_mm": round(polygon_perimeter(r[i], thetas) * 1000, 2),
               "width_mm": round(ext[0] * 1000, 2), "depth_mm": round(ext[1] * 1000, 2),
               "rough_p95_mm": round(float(np.nanpercentile(np.abs(rough[i]), 95)), 3),
               "rough_max_mm": round(float(np.nanmax(np.abs(rough[i]))), 3),
               "slope_max": round(float(np.nanmax(slope[i])), 3)}
        cc = col[i][np.isfinite(col[i]).all(axis=1)]
        if len(cc) >= ANGLES * 0.5:
            hsv = np.array([colorsys.rgb_to_hsv(*map(float, c_)) for c_ in cc])
            row.update({"value": round(float(hsv[:, 2].mean()), 4), "saturation": round(float(hsv[:, 1].mean()), 4),
                        "hue_deg": round(float(np.degrees(np.angle(np.exp(2j * np.pi * hsv[:, 0]).mean())) % 360), 1),
                        "value_spread": round(float(hsv[:, 2].std()), 4)})
        rows.append(row)
    return {"rows": rows, "radius_mm": np.round(r * 1000.0, 3).tolist()}


def main() -> int:
    a = _args()
    subject = Path(a["subject"]).resolve()
    frames = frame_of(subject, a.get("mesh", "Beeruz_Body"))
    out = {"schema": "af-wrist-junction-census/1",
           "frame": {"subject": subject.as_posix(), "subject_sha256": _sha(subject),
                     "rule": "origin = the subject's Hand bone head; axis = LowerArm head -> Hand head; "
                             "u = axis x Z; mm; + is distal; rays inward from 90 mm; 5 deg; 1 mm stations"},
           "grid": {"stations_mm": list(STATIONS_MM), "step_mm": STEP_MM, "angles": ANGLES},
           "roughness_rule": "radius field minus its Gaussian-smoothed self (sigma 3 mm along, 10 deg around)",
           "sides": {side: {"mcp_station_mm": frames[side]["mcp_station_mm"]} for side in frames},
           "surfaces": {}}
    for spec in a["surface"]:
        surf = load_surface(spec, subject)
        entry = {"path": surf["path"], "sha256": surf["sha256"], "object": surf["object"],
                 "translation_m": surf["translation_m"],
                 "registered": surf["registrations"] is not None, "sides": {}}
        for side, fr in frames.items():
            entry["sides"][side] = census(surf, fr, side)
        out["surfaces"][surf["name"]] = entry
        print("surface", surf["name"], "done", flush=True)
    Path(a["out"]).parent.mkdir(parents=True, exist_ok=True)
    Path(a["out"]).write_text(json.dumps(out) + "\n", encoding="utf-8")
    print("<<<JUNCTION_CENSUS_OK>>>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
