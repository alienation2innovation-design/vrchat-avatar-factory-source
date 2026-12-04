"""The bracer-wrist-palm junction as ONE measured profile, per side. Read-only.

Gary rejected the assembled Replay R1 wrist (2026-09-27): the bracer sits too
far from the hand, the wrist between them looks elongated and pinched, the
transitions bulge, and the hand flares abruptly below the join. The attach had
aligned Hand-bone frames, matched palm bulk and closed a short seam -- none of
which measures WHERE the bracer, the wrist and the palm are.

Per side, along the LowerArm->Hand axis with the Hand bone head as the origin,
in 2 mm sections of the limb (vertices within `--radius-mm` of the axis):

  * width and depth (principal extents of the section) and girth (perimeter
    of its convex hull);
  * BRACER: the share of the section whose base colour is not skin (skin is
    purple/pink: hue 250-345 deg, saturation > 0.12, value > 0.15), sampled
    at each vertex's UVs; the bracer's DISTAL EDGE is the last section,
    scanning distally, where at least half the circumference is bracer;
  * ANATOMICAL WRIST: the narrowest skin section between the bracer edge and
    the palm; PALM TRANSITION: the first section distal of the wrist whose
    width exceeds the wrist's by 25%; FLARE: the largest width increase per
    mm over the next 20 mm;
  * REGIONS (when --regions gives the attach stage's socket/attached files):
    each vertex is RETAINED BODY, CONNECTOR RING or DONOR (the P-8k part and
    its forearm band) by exact coordinate match -- no later stage moves a
    vertex -- and each section reports its region shares.

    blender -b --factory-startup --python blender_scripts/qa/wrist_junction_profile.py -- \
        --subject <blend> --label NAME --out <json> \
        [--regions Left=<socket.blend>,<attached.blend>;Right=<socket.blend>,<attached.blend>]
"""
from __future__ import annotations

import colorsys
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

STEP_M = 0.002
RANGE_M = (-0.130, 0.110)


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def hull_perimeter(pts2):
    pts = sorted(set(map(tuple, np.round(pts2, 7))))
    if len(pts) < 3:
        return 0.0
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = np.array(lower[:-1] + upper[:-1])
    return float(np.linalg.norm(hull - np.roll(hull, -1, axis=0), axis=1).sum())


def _load_coords(path, mesh):
    import bpy
    with bpy.data.libraries.load(str(Path(path).resolve())) as (src, dst):
        dst.meshes = [mesh] if mesh in src.meshes else []
    if not dst.meshes:
        # the object's mesh may carry another name; take the biggest mesh
        with bpy.data.libraries.load(str(Path(path).resolve())) as (src, dst):
            dst.meshes = list(src.meshes)
        m = max((x for x in dst.meshes if x), key=lambda x: len(x.vertices))
    else:
        m = dst.meshes[0]
    co = np.empty(len(m.vertices) * 3)
    m.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def main() -> int:
    import bpy
    a = _args()
    subject = Path(a["subject"]).resolve()
    radius = float(a.get("radius_mm", 70.0)) / 1000.0
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects[a.get("mesh", "Beeruz_Body")]
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    me = body.data
    M = np.array(body.matrix_world)
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    R = np.array(rig.matrix_world)
    head = {b.name: R[:3, :3] @ np.array(b.head_local) + R[:3, 3] for b in rig.data.bones}
    edges = np.array([e.vertices[:] for e in me.edges], dtype=np.int64)

    # --- per-vertex skin / not-skin from each face's base-colour image --------
    images = {}
    for i, mat in enumerate(me.materials):
        img = None
        if mat and mat.use_nodes:
            for l in mat.node_tree.links:
                if l.to_socket.name == "Base Color" and l.from_node.type == "TEX_IMAGE":
                    img = l.from_node.image
        if img is not None and img.name not in images:
            w, h = img.size
            px = np.empty(w * h * 4, dtype=np.float32)
            img.pixels.foreach_get(px)
            images[img.name] = px.reshape(h, w, 4)
        images[i] = images.get(img.name) if img is not None else None
    uvl = me.uv_layers.active.data
    skin_votes = np.zeros(len(me.vertices))
    votes = np.zeros(len(me.vertices))
    for poly in me.polygons:
        px = images.get(poly.material_index)
        if px is None:
            continue
        hh, ww = px.shape[:2]
        for li in poly.loop_indices:
            u, v = uvl[li].uv
            r, g, b = px[min(hh - 1, max(0, int((v % 1.0) * hh))), min(ww - 1, max(0, int((u % 1.0) * ww))), :3]
            hue, sat, val = colorsys.rgb_to_hsv(float(r), float(g), float(b))
            is_skin = (250.0 <= hue * 360.0 <= 345.0) and sat > 0.12 and val > 0.15
            vi = me.loops[li].vertex_index
            skin_votes[vi] += is_skin
            votes[vi] += 1
    skin = np.where(votes > 0, skin_votes / np.maximum(votes, 1), np.nan)

    # --- regions from the attach stage's own files ----------------------------
    region = np.full(len(co), "", dtype=object)
    if a.get("regions"):
        key = lambda p: tuple(np.round(p, 6))
        lookup = {tuple(k): i for i, k in enumerate(np.round(co, 6))}
        for part in a["regions"].split(";"):
            side, files = part.split("=")
            sock, att = files.split(",")
            s_co = _load_coords(sock, me.name)
            a_co = _load_coords(att, me.name)
            n_s = len(s_co)
            for label, block in (("retained_body", a_co[:n_s]), ("donor", a_co[n_s:-24]), ("connector_ring", a_co[-24:])):
                for p in block:
                    i = lookup.get(key(p))
                    if i is not None and (region[i] == "" or label != "retained_body"):
                        region[i] = label + ":" + side
    out = {"schema": "af-wrist-junction-profile/1", "label": a.get("label", ""),
           "subject": {"path": subject.as_posix(), "sha256": _sha(subject)},
           "frame": "origin = the Hand bone head; axis = LowerArm head -> Hand head; mm; + is distal",
           "sides": {}}
    for side in ("Left", "Right"):
        h, la = head[side + "Hand"], head[side + "LowerArm"]
        ax = (h - la) / np.linalg.norm(h - la)
        rel = co - h
        st = rel @ ax
        radial = rel - np.outer(st, ax)
        rad = np.linalg.norm(radial, axis=1)
        sel = np.where((rad < radius) & (st > RANGE_M[0] - 0.01) & (st < RANGE_M[1] + 0.01))[0]
        keep = np.zeros(len(co), bool)
        keep[sel] = True
        E = edges[keep[edges[:, 0]] & keep[edges[:, 1]]]
        u = np.cross(ax, [0.0, 0.0, 1.0])
        u /= np.linalg.norm(u)
        v = np.cross(ax, u)
        rows = []
        for s0 in np.arange(RANGE_M[0], RANGE_M[1], STEP_M):
            # the SECTION: every mesh edge crossing the plane at s0, cut there
            sa, sb = st[E[:, 0]] - s0, st[E[:, 1]] - s0
            cr = E[(sa * sb) < 0]
            if len(cr) < 6:
                rows.append({"station_mm": round(s0 * 1000, 1), "n": int(len(cr))})
                continue
            ta = (st[cr[:, 0]] - s0) / (st[cr[:, 0]] - st[cr[:, 1]])
            pts = radial[cr[:, 0]] + (radial[cr[:, 1]] - radial[cr[:, 0]]) * ta[:, None]
            # the vertex nearer the plane labels the crossing
            idx = np.where(np.abs(sa[(sa * sb) < 0]) <= np.abs(sb[(sa * sb) < 0]), cr[:, 0], cr[:, 1])
            p2 = np.stack([pts @ u, pts @ v], axis=1)
            c = p2 - p2.mean(0)
            ev = np.linalg.svd(c, full_matrices=False)[2]
            ext = [float(np.ptp(c @ e)) for e in ev]
            sk = skin[idx]
            regs = {}
            for r_ in region[idx]:
                if r_:
                    regs[r_.split(":")[0]] = regs.get(r_.split(":")[0], 0) + 1
            rows.append({"station_mm": round(s0 * 1000, 1), "n": int(len(idx)),
                         "width_mm": round(ext[0] * 1000, 2), "depth_mm": round(ext[1] * 1000, 2),
                         "girth_mm": round(hull_perimeter(p2) * 1000, 2),
                         "bracer_share": round(float(np.nanmean(1.0 - sk)) if np.isfinite(sk).any() else float("nan"), 3),
                         "regions": {k: round(n / len(idx), 3) for k, n in regs.items()}})
        # MCP knuckle line: the finger Proximal bone heads, as stations
        mcp = {d: round(float((head[side + d + "Proximal"] - h) @ ax) * 1000, 2)
               for d in ("Index", "Middle", "Ring", "Little") if side + d + "Proximal" in head}
        out["sides"][side] = {"mcp_station_mm": mcp,
                              "hand_head_mm": [round(x * 1000, 2) for x in h],
                              "lowerarm_head_mm": [round(x * 1000, 2) for x in la], "sections": rows}
    Path(a["out"]).parent.mkdir(parents=True, exist_ok=True)
    Path(a["out"]).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print("<<<WRIST_PROFILE_OK>>>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
