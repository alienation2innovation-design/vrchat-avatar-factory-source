"""TAKE THE ARMS OFF THE MESHY MASTER, exactly, and take the garments off the arms.

Gary's decision (2026-09-14): rebuild both arms from the Meshy master,
the exact Meshy geometry as the sculpt authority, each side extracted
independently, the armband kept as a SEPARATE garment component with
its exact Meshy appearance, placement and material, and the torso,
vest and approved hand protected.

WHAT THIS STAGE PRODUCES, per side, in the candidate's frame (the
master translated by the recorded registration offset, nothing else):

  * `MeshyArm_<side>`   the master's arm skin between the shoulder seam
                        and the approved wrist plane, welded, with the
                        skin UNDER the armband and the cuff reconstructed
                        (below) and tagged `af_reconstructed`;
  * `MeshyBand_<side>`  the armband, as the master has it, untouched;
  * `MeshyCuff_<side>`  the forearm cuff, as the master has it, untouched.

Every face carries `af_master_face`, the index of the master face it
came from, so nothing here is more than a selection of the master plus
one declared reconstruction.

THE REGION IS THE CANDIDATE'S REGION, TRANSFERRED. The arm cut
(`lord_z_arm_region_cut`) removed a face set from the candidate body
and saved it; every master face whose nearest candidate face is one of
those is an arm face. The candidate is the master's own retopology to
within 4 mm (p50) here, so the transfer is unambiguous except along
the seam, where the largest connected component and its enclosed
islands settle it. The master patch is then bisected on the approved
hand connector's plane, exactly as the candidate was.

THE GARMENTS ARE TOLD FROM THE SKIN BY COLOUR, on this character's
own measured palette (`lb_retopo.common.classify_colours`, sampled from
the master's base colour at each face's UV centroid), cleaned by
component: the garment set is morphologically closed by
`--closing-rings` (the trim line between a garment's gold edge and its
dark cloth reads as `other` and would otherwise split one garment into
three), a garment component smaller than `--min-garment-faces` is
texture noise on skin, and a skin island enclosed by garment is a
highlight on cloth. Of what remains, the component proximal of the
source elbow is the band and the one distal of it is the cuff.

THE SKIN UNDER A GARMENT DOES NOT EXIST IN THE MASTER -- it is one
closed surface -- so it is RECONSTRUCTED, and recorded as such: each
garment is a ring with two edge loops, the axis between their centres
is its frame, and every garment vertex is re-radiused about that axis
to the radius the master's own skin has at the same angle just beyond
each edge (`--ring-mm`), interpolated along the ring's height and
blended in over `--blend-mm` from the garment's edge. The cuff runs to
the wrist cut, where the only skin is the approved hand connector's
ring, so that ring is its distal reference. Where the sculpt has the
garment pressed into the arm (the deltoid stands 18 mm proud of the
band above it), the interpolated skin would come out through the
garment; it is clamped `--inset-mm` inside the garment surface instead,
and the count is recorded. It is invisible under the garment at rest; it exists
so the garment has an arm to sit over when the arm bends. It is never
measured as source.

    python -m tools.lb_qa lord_z_arm_extract -- \
        --master <lord-beeruz-0.1.0-meshy-master.blend> \
        --socket <1.1.2-arm-region-cut/socket.blend> \
        --cut-report <1.1.2-arm-region-cut/arm_region_cut.json> \
        --connectors <1.1.2-arm-region-cut/arm-connectors.json> \
        --centreline <source-arm-centreline.json> \
        --landmarks <source-arm-landmarks.json> --out <dir> \
        [--weld-mm 0.02] [--min-garment-faces 200] [--closing-rings 3] \
        [--blend-mm 6] [--ring-mm 8] [--inset-mm 1.5]

It approves nothing.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import bmesh                                             # noqa: E402
import bpy                                               # noqa: E402
import numpy as np                                       # noqa: E402
from mathutils import Vector                             # noqa: E402
from mathutils.bvhtree import BVHTree                    # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.authoring import stage_report       # noqa: E402
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

assert_inherited_transaction("lord_z_arm_extract")

from blender_scripts.authoring.lb_retopo.common import (  # noqa: E402
    MAT_CLASSES, classify_colours)

SCHEMA = "af-arm-extract/1"
STAGE = "lord_z_arm_extract"
NEWLINE = chr(10)
GARMENT = {cid for cid, name in MAT_CLASSES.items() if name in ("cloth_green", "cloth_dark", "gold")}
SIDES = ("Left", "Right")
THETA_BINS = 36


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def _refuse(message):
    raise SystemExit("REFUSED: %s" % message)


def components(face_set, adjacency):
    """Connected components of a face set under the given adjacency."""
    seen, out = set(), []
    for start in face_set:
        if start in seen:
            continue
        comp, stack = [], [start]
        seen.add(start)
        while stack:
            f = stack.pop()
            comp.append(f)
            for g in adjacency.get(f, ()):
                if g in face_set and g not in seen:
                    seen.add(g)
                    stack.append(g)
        out.append(comp)
    return out


def face_adjacency(faces):
    """Face adjacency over shared (welded) edges. `faces` is an (F,3) int array."""
    edge_faces = {}
    for fi, tri in enumerate(faces):
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for e in ((a, b), (b, c), (c, a)):
            key = (e[0], e[1]) if e[0] < e[1] else (e[1], e[0])
            edge_faces.setdefault(key, []).append(fi)
    adjacency = {}
    for lst in edge_faces.values():
        for a in lst:
            for b in lst:
                if a != b:
                    adjacency.setdefault(a, set()).add(b)
    return adjacency, edge_faces


def dilate(face_set, adjacency, rings):
    """Every face within `rings` adjacency steps of the set."""
    out, frontier = set(face_set), set(face_set)
    for _ in range(rings):
        nxt = set()
        for f in frontier:
            for g in adjacency.get(f, ()):
                if g not in out:
                    nxt.add(g)
        out |= nxt
        frontier = nxt
    return out


def closing(face_set, universe, adjacency, rings):
    """Morphological closing: dilate then erode, both by `rings`.

    Bridges gaps narrower than 2 x rings -- the trim line the palette
    reads as `other` between a garment's gold edge and its dark cloth --
    without moving any boundary that was not a gap.
    """
    grown = dilate(face_set, adjacency, rings)
    outside = dilate(universe - grown, adjacency, rings)
    return universe - outside


def profile_at(values, theta):
    """Linear interpolation of a circular bin profile at angle `theta`."""
    n = len(values)
    x = (theta + np.pi) / (2 * np.pi) * n - 0.5
    b0 = int(np.floor(x)) % n
    frac = x - np.floor(x)
    return (1.0 - frac) * values[b0] + frac * values[(b0 + 1) % n]


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def circular_fill(values, counts):
    """Fill empty angular bins from their nearest filled neighbours (circular)."""
    n = len(values)
    filled = counts > 0
    if not filled.any():
        return None
    out = values.copy()
    idx = np.where(filled)[0]
    for k in range(n):
        if filled[k]:
            continue
        # nearest filled bins either way round
        d = (idx - k) % n
        nxt = idx[np.argmin(d)]
        d2 = (k - idx) % n
        prv = idx[np.argmin(d2)]
        w_prev, w_next = float(d[np.argmin(d)]), float(d2[np.argmin(d2)])
        total = w_prev + w_next
        out[k] = (values[prv] * w_prev + values[nxt] * w_next) / total if total > 0 else values[nxt]
    return out


def main():
    t0 = time.time()
    args = _args()
    for k in ("master", "socket", "cut_report", "connectors", "centreline", "landmarks", "out"):
        if not args.get(k):
            _refuse("--%s is required" % k)
    master = Path(args["master"]).resolve()
    socket = Path(args["socket"]).resolve()
    out_dir = Path(args["out"]).resolve()
    out_blend = out_dir / "arm-source.blend"
    if out_blend.exists():
        _refuse("%s already exists; a stage directory is written once" % out_blend)
    weld_m = float(args.get("weld_mm", 0.02)) / 1000.0
    min_garment = int(args.get("min_garment_faces", 200))
    blend_m = float(args.get("blend_mm", 6.0)) / 1000.0
    ring_m = float(args.get("ring_mm", 8.0)) / 1000.0
    closing_rings = int(args.get("closing_rings", 3))
    apron_rings = int(args.get("apron_rings", 3))
    apron_lift_m = float(args.get("apron_lift_mm", 0.4)) / 1000.0
    inset_m = float(args.get("inset_mm", 1.5)) / 1000.0
    cut_report = json.loads(Path(args["cut_report"]).read_text(encoding="utf-8"))
    connectors = json.loads(Path(args["connectors"]).read_text(encoding="utf-8"))
    if connectors.get("socket", {}).get("sha256") != cut_report["output"]["sha256"]:
        _refuse("the connectors were not recorded on the socket the cut report names")
    centreline = json.loads(Path(args["centreline"]).read_text(encoding="utf-8"))
    landmarks = json.loads(Path(args["landmarks"]).read_text(encoding="utf-8"))
    offset_m = np.array(centreline["registration"]["offset_mm"], dtype=np.float64) / 1000.0
    if str(Path(cut_report["output"]["path"]).name) != socket.name:
        _refuse("the cut report does not describe %s" % socket)
    if cut_report["output"]["sha256"] != sha256_of(socket):
        _refuse("the socket's hash does not match the cut report")

    report = {
        "schema": SCHEMA, "stage": STAGE,
        "master": {"path": str(master), "sha256": sha256_of(master)},
        "socket": {"path": str(socket), "sha256": cut_report["output"]["sha256"]},
        "evidence": {
            "cut_report": {"path": str(Path(args["cut_report"])), "sha256": sha256_of(args["cut_report"])},
            "connectors": {"path": str(Path(args["connectors"])), "sha256": sha256_of(args["connectors"])},
            "centreline": {"path": str(Path(args["centreline"])), "sha256": sha256_of(args["centreline"]),
                           "registration_offset_mm": centreline["registration"]["offset_mm"]},
            "landmarks": {"path": str(Path(args["landmarks"])), "sha256": sha256_of(args["landmarks"])},
        },
        "parameters": {"weld_mm": weld_m * 1000.0, "min_garment_faces": min_garment,
                       "blend_mm": blend_m * 1000.0, "ring_mm": ring_m * 1000.0,
                       "closing_rings": closing_rings, "inset_mm": inset_m * 1000.0,
                       "apron_rings": apron_rings, "apron_lift_mm": apron_lift_m * 1000.0,
                       "theta_bins": THETA_BINS},
        "frame": "candidate (master coordinates minus the registration offset)",
        "sides": {}, "refusals": [],
    }

    # ---- 1. the candidate's region, as a BVH tagged by side --------------
    bpy.ops.wm.open_mainfile(filepath=str(socket), load_ui=False)
    verts, polys, tag = [], [], []
    for k, name in enumerate(("Beeruz_Body", "Beeruz_ArmRemoved_Left", "Beeruz_ArmRemoved_Right")):
        ob = bpy.data.objects.get(name)
        if ob is None:
            _refuse("the socket lacks %s" % name)
        me = ob.data
        base = len(verts)
        verts.extend(tuple(v.co) for v in me.vertices)
        polys.extend([base + i for i in p.vertices] for p in me.polygons)
        tag.extend([k] * len(me.polygons))
    tag = np.array(tag, dtype=np.int32)
    bvh = BVHTree.FromPolygons([Vector(v) for v in verts], polys)
    planes = {s: (np.array(cut_report["sides"][s]["wrist_plane"]["origin_m"], dtype=np.float64),
                  np.array(cut_report["sides"][s]["wrist_plane"]["normal"], dtype=np.float64))
              for s in SIDES}

    # ---- 2. the master ------------------------------------------------------
    bpy.ops.wm.open_mainfile(filepath=str(master), load_ui=False)
    mob = bpy.data.objects.get(args.get("master_mesh", "Mesh_0"))
    if mob is None or mob.type != "MESH":
        _refuse("the master lacks the mesh object")
    if mob.matrix_world != mob.matrix_world.Identity(4):
        _refuse("the master mesh carries a non-identity world transform")
    mm = mob.data
    n_faces = len(mm.polygons)
    ltot = np.empty(n_faces, dtype=np.int32)
    mm.polygons.foreach_get("loop_total", ltot)
    if not (ltot == 3).all():
        _refuse("the master is not a triangle mesh")
    src_co = np.empty(len(mm.vertices) * 3, dtype=np.float64)
    mm.vertices.foreach_get("co", src_co)
    src_co = src_co.reshape(-1, 3) - offset_m               # candidate frame
    lstart = np.empty(n_faces, dtype=np.int32)
    mm.polygons.foreach_get("loop_start", lstart)
    loop_v = np.empty(len(mm.loops), dtype=np.int32)
    mm.loops.foreach_get("vertex_index", loop_v)
    tris = np.stack([loop_v[lstart], loop_v[lstart + 1], loop_v[lstart + 2]], axis=1)
    cent = src_co[tris].mean(axis=1)
    uv_layer = mm.uv_layers.active
    if uv_layer is None:
        _refuse("the master has no UV layer")
    uv = np.empty(len(mm.loops) * 2, dtype=np.float64)
    uv_layer.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    material = mm.materials[0] if mm.materials else None
    image = None
    if material is not None and material.use_nodes:
        for node in material.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image is not None and any(
                    link.to_socket.name == "Base Color" for link in node.outputs[0].links):
                image = node.image
    if image is None:
        _refuse("the master's material has no base colour image")
    w, h = image.size
    px = np.array(image.pixels[:], dtype=np.float32).reshape(h, w, 4)
    uvc = ((uv[lstart] + uv[lstart + 1] + uv[lstart + 2]) / 3.0) % 1.0
    xs = np.minimum(w - 1, (uvc[:, 0] * w).astype(int))
    ys = np.minimum(h - 1, (uvc[:, 1] * h).astype(int))
    classes, _sat, _val = classify_colours(px[ys, xs, :3].astype(np.float64))
    report["master_mesh"] = {"name": mob.name, "vertices": len(mm.vertices), "triangles": n_faces,
                             "basecolor_image": image.name, "basecolor_size": [w, h]}

    # ---- 3. label transfer near the arms ------------------------------------
    box = (np.abs(cent[:, 0]) > 0.12) & (cent[:, 2] > 0.85) & (cent[:, 2] < 1.45)
    label = np.zeros(n_faces, dtype=np.int8)
    dist = np.full(n_faces, np.nan)
    for i in np.where(box)[0]:
        _loc, _nor, fi, d = bvh.find_nearest(Vector(cent[i]))
        label[i] = tag[fi]
        dist[i] = d
    report["label_transfer"] = {"faces_considered": int(box.sum()), "seconds": round(time.time() - t0, 1)}

    # welded vertex ids over the whole master (by rounded candidate-frame coordinate)
    q = np.round(src_co / weld_m).astype(np.int64)
    _uniq, weld_id = np.unique(q, axis=0, return_inverse=True)
    weld_id = weld_id.reshape(-1)
    wtris = weld_id[tris]

    # station frames of the source centreline, per side
    frames = {}
    for side in SIDES:
        st = centreline["sides"][side]["stations"]
        c = (np.array([s["centre_mm"] for s in st]) - centreline["registration"]["offset_mm"]) / 1000.0
        t = np.array([s["tangent"] for s in st], dtype=np.float64)
        t /= np.linalg.norm(t, axis=1)[:, None]
        z = np.array([0.0, 0.0, 1.0])
        u = z[None, :] - (t @ z)[:, None] * t
        u /= np.linalg.norm(u, axis=1)[:, None]
        v = np.cross(t, u)
        arc = np.array([s["arc_mm"] for s in st]) / 1000.0
        frames[side] = (c, t, u, v, arc)

    def cyl(side, pts):
        c, t, u, v, arc = frames[side]
        i = np.empty(len(pts), dtype=np.int64)
        for a in range(0, len(pts), 8192):           # chunked: 125k x 261 at once is 800 MB
            d = np.linalg.norm(pts[a:a + 8192, None, :] - c[None, :, :], axis=2)
            i[a:a + 8192] = np.argmin(d, axis=1)
        rel = pts - c[i]
        along = np.einsum("ij,ij->i", rel, t[i])
        radial = rel - along[:, None] * t[i]
        r = np.linalg.norm(radial, axis=1)
        theta = np.arctan2(np.einsum("ij,ij->i", radial, v[i]), np.einsum("ij,ij->i", radial, u[i]))
        return i, arc[i] + along, r, theta, radial / np.maximum(r, 1e-12)[:, None], along

    new_objects = []
    for k, side in enumerate(SIDES, start=1):
        rec = {"label_transfer": {}, "garments": {}, "reconstruction": {}}
        in_side = np.where(label == k)[0]
        d_side = dist[in_side] * 1000.0
        rec["label_transfer"] = {"faces": int(len(in_side)),
                                 "distance_to_candidate_mm_p50_p90_max":
                                     [round(float(x), 3) for x in np.percentile(d_side, [50, 90, 100])]}
        # largest component, then enclosed islands
        side_set = set(int(i) for i in in_side)
        box_faces = np.where(box)[0]
        adjacency, edge_faces_box = face_adjacency(wtris[box_faces])
        local = {int(f): j for j, f in enumerate(box_faces)}
        adj_g = {int(box_faces[a]): {int(box_faces[b]) for b in nb} for a, nb in adjacency.items()}
        comps = sorted(components(side_set, adj_g), key=len, reverse=True)
        region = set(comps[0])
        rec["label_transfer"]["components"] = [len(c) for c in comps[:6]]
        others = set(int(f) for f in box_faces) - region
        # a face with an edge that no other box face shares sits on the
        # box border (or a real hole); a component holding one is open to
        # the outside and is never "enclosed", whatever its neighbours say
        border_faces = set()
        for key, lst in edge_faces_box.items():
            if len(lst) == 1:
                border_faces.add(int(box_faces[lst[0]]))
        filled = 0
        for comp in components(others, adj_g):
            if len(comp) > 20000:
                continue
            cs = set(comp)
            if cs & border_faces:
                continue
            touches = any(g in region for f in comp for g in adj_g.get(f, ()))
            if touches and all(all((g in region) or (g in cs) for g in adj_g.get(f, ())) for f in comp):
                region |= cs
                filled += len(comp)
        rec["label_transfer"]["islands_filled"] = filled
        rec["label_transfer"]["region_faces"] = len(region)

        # ---- the patch as a bmesh, welded, bisected at the wrist ----------
        region_list = sorted(region)
        bm = bmesh.new()
        uv_lay = bm.loops.layers.uv.new("UVMap")
        f_master = bm.faces.layers.int.new("af_master_face")
        f_class = bm.faces.layers.int.new("af_class")
        vmap = {}
        for fi in region_list:
            vs = []
            for corner in range(3):
                wid = int(wtris[fi, corner])
                if wid not in vmap:
                    vmap[wid] = bm.verts.new(src_co[tris[fi, corner]])
                vs.append(vmap[wid])
            if vs[0] is vs[1] or vs[1] is vs[2] or vs[0] is vs[2]:
                continue                                  # welded into a degenerate triangle
            try:
                face = bm.faces.new(vs)
            except ValueError:
                continue
            face[f_master] = int(fi)
            face[f_class] = int(classes[fi])
            for corner, loop in enumerate(face.loops):
                loop[uv_lay].uv = uv[lstart[fi] + corner]
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        wo, wn = planes[side]
        geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
        bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-6, plane_co=Vector(wo.tolist()),
                               plane_no=Vector(wn.tolist()), clear_outer=True, clear_inner=False)
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.verts.index_update()
        bm.faces.index_update()
        rec["after_wrist_bisect"] = {"faces": len(bm.faces), "vertices": len(bm.verts)}
        # boundary loops
        border = [e for e in bm.edges if len(e.link_faces) == 1]
        nbr = {}
        for e in border:
            a, b = e.verts
            nbr.setdefault(a.index, []).append(b.index)
            nbr.setdefault(b.index, []).append(a.index)
        loops, seen = [], set()
        for start in nbr:
            if start in seen:
                continue
            comp, stack = [], [start]
            seen.add(start)
            while stack:
                x = stack.pop()
                comp.append(x)
                for y in nbr[x]:
                    if y not in seen:
                        seen.add(y)
                        stack.append(y)
            loops.append(comp)
        loops.sort(key=len, reverse=True)
        loop_facts = []
        for comp in loops[:12]:
            pts = np.array([tuple(bm.verts[i].co) for i in comp])
            plane_d = float(np.abs((pts - wo) @ wn).max())
            on_plane = plane_d < 1e-5
            loop_facts.append({"vertices": len(comp), "max_plane_distance_mm": round(plane_d * 1000, 4),
                               "centroid_mm": [round(float(x) * 1000, 1) for x in pts.mean(axis=0)],
                               "extent_mm": [round(float(x) * 1000, 1) for x in (pts.max(axis=0) - pts.min(axis=0))],
                               "on_wrist_plane": on_plane})
        rec["boundary"] = {"open_edges": len(border), "loop_count": len(loops), "loops": loop_facts}
        if len(loops) != 2:
            report["refusals"].append("%s: the arm patch has %d boundary loops, not 2 (%s)"
                                      % (side, len(loops), [len(c) for c in loops[:8]]))

        # ---- garments by colour class, cleaned by component ---------------
        bm.faces.index_update()
        f_adj = {}
        for e in bm.edges:
            lf = e.link_faces
            for a in lf:
                for b in lf:
                    if a is not b:
                        f_adj.setdefault(a.index, set()).add(b.index)
        universe = {f.index for f in bm.faces}
        garment_faces = {f.index for f in bm.faces if f[f_class] in GARMENT}
        garment_closed = closing(garment_faces, universe, f_adj, closing_rings)
        g_comps = components(garment_closed, f_adj)
        big = [set(c) for c in g_comps if len(c) >= min_garment]
        noise = sum(len(c) for c in g_comps if len(c) < min_garment)
        garment_clean = set().union(*big) if big else set()
        skin = {f.index for f in bm.faces} - garment_clean
        holes_filled = 0
        for comp in components(skin, f_adj):
            if len(comp) >= min_garment:
                continue
            cs = set(comp)
            if all(all((g in garment_clean) or (g in cs) for g in f_adj.get(f, ())) for f in comp):
                garment_clean |= cs
                holes_filled += len(comp)
        # REGULARISE THE RIM. The colour boundary is noisy at texel scale,
        # so a garment's edge arrives as a zigzag of 2 mm spikes and
        # notches; decimated, those became the dark slivers on the band's
        # rim (2.4.x, measured in the close-ups). A face of the garment
        # with two or more edges on the boundary is a spike and goes to
        # the skin; a skin face with two or more edges against the
        # garment is a notch and joins it; repeated until stable.
        rim_passes = []
        for _pass in range(6):
            spikes, notches = [], []
            for f in garment_clean:
                if sum(1 for g in f_adj.get(f, ()) if g not in garment_clean) >= 2:
                    spikes.append(f)
            for f in universe - garment_clean:
                if sum(1 for g in f_adj.get(f, ()) if g in garment_clean) >= 2:
                    notches.append(f)
            if not spikes and not notches:
                break
            garment_clean -= set(spikes)
            garment_clean |= set(notches)
            rim_passes.append({"spikes_to_skin": len(spikes), "notches_to_garment": len(notches)})
        rec["rim_regularisation"] = rim_passes
        g_comps = sorted(components(garment_clean, f_adj), key=len, reverse=True)
        g_comps = [c for c in g_comps if len(c) >= min_garment]
        # tell band from cuff by arc position against the source elbow
        elbow_arc = landmarks[side]["elbow_waist"]["arc_mm"] / 1000.0
        f_cent = np.array([tuple(f.calc_center_median()) for f in bm.faces])
        _st, arc_f, _r, _th, _rd, _al = cyl(side, f_cent)
        garments = {}
        # THE VEST HEM STAYS IN THE SKIN PATCH. The region reaches under
        # the vest's sleeve edge (the cut's --vest-hem-mm transition
        # mask), so a garment component that touches the patch's
        # shoulder boundary is the master's vest hem: one surface with
        # the skin in the master and in the body, rebuilt with the arm,
        # tagged af_vest_hem, never separated and never reconstructed.
        vest_hem = set()
        for comp in list(g_comps):
            touches = any(len(e.link_faces) == 1
                          and float(np.abs((np.array(tuple(e.verts[0].co)) - wo) @ wn)) > 1e-4
                          for fi in comp for e in bm.faces[fi].edges)
            if touches:
                vest_hem |= set(comp)
                g_comps.remove(comp)
        for comp in g_comps:
            s_mean = float(np.mean(arc_f[list(comp)]))
            which = "band" if s_mean < elbow_arc else "cuff"
            if which in garments:
                report["refusals"].append("%s: a second garment component %s of the elbow, %d faces at arc "
                                          "%.1f mm (components %s)" % (side, "proximal" if which == "band"
                                                                        else "distal", len(comp),
                                                                        s_mean * 1000, [len(c) for c in g_comps]))
                continue
            garments[which] = set(comp)
        rec["vest_hem"] = {"faces": len(vest_hem),
                           "rule": "garment-class component touching the shoulder boundary; kept in the skin patch"}
        rec["garments"] = {
            "class_census": {MAT_CLASSES[c]: int(sum(1 for f in bm.faces if f[f_class] == c))
                             for c in sorted({f[f_class] for f in bm.faces})},
            "noise_faces_returned_to_skin": noise, "skin_islands_filled_into_garment": holes_filled,
            "components": [len(c) for c in g_comps],
            **{which: {"faces": len(fs), "arc_mm_range": [round(float(arc_f[list(fs)].min()) * 1000, 1),
                                                          round(float(arc_f[list(fs)].max()) * 1000, 1)]}
               for which, fs in garments.items()},
            "source_elbow_arc_mm": round(elbow_arc * 1000, 1),
        }
        if set(garments) != {"band", "cuff"}:
            report["refusals"].append("%s: expected a band and a cuff, found %s" % (side, sorted(garments)))

        # ---- garment objects, untouched, with a skin APRON ------------------
        #
        # The garment's colour boundary runs up and down the slope of its
        # raised lip at texel scale; a shell cut on that line has a rim
        # that decimates into spikes and shows daylight under the lip
        # (2.4.x-2.5.2, every rim treatment tried in the close-ups). So
        # the shell keeps the master's skin for --apron-rings faces
        # beyond its lip: its rim then lies on smooth skin, its texture
        # there is skin, and the lip is interior. The apron's own
        # vertices are lifted --apron-lift-mm along their normals so the
        # two skins never fight; the skin patch beneath is reconstructed
        # only under the garment proper.
        bm.verts.ensure_lookup_table()
        orig_co = np.array([tuple(v.co) for v in bm.verts])
        others = {which: fs for which, fs in garments.items()}
        for which, fs in garments.items():
            forbidden = vest_hem | set().union(*[o for w, o in others.items() if w != which]) if others else vest_hem
            shell = set(fs)
            frontier = set(fs)
            for _ring in range(apron_rings):
                nxt = set()
                for fi in frontier:
                    for g in f_adj.get(fi, ()):
                        if g not in shell and g not in forbidden:
                            nxt.add(g)
                shell |= nxt
                frontier = nxt
            apron = shell - set(fs)
            proper_verts = {v.index for fi in fs for v in bm.faces[fi].verts}
            gb = bmesh.new()
            g_uv = gb.loops.layers.uv.new("UVMap")
            g_master = gb.faces.layers.int.new("af_master_face")
            g_apron = gb.faces.layers.int.new("af_apron")
            gmap = {}
            for fi in sorted(shell):
                f = bm.faces[fi]
                vs = []
                for v in f.verts:
                    if v.index not in gmap:
                        co_v = Vector(v.co)
                        if v.index not in proper_verts:
                            co_v = co_v + v.normal * apron_lift_m
                        gmap[v.index] = gb.verts.new(co_v)
                    vs.append(gmap[v.index])
                try:
                    nf = gb.faces.new(vs)
                except ValueError:
                    continue
                nf[g_master] = f[f_master]
                nf[g_apron] = 1 if fi in apron else 0
                for lo, ln in zip(f.loops, nf.loops):
                    ln[g_uv].uv = lo[uv_lay].uv
            rec.setdefault("aprons", {})[which] = {"garment_faces": len(fs), "apron_faces": len(apron),
                                                   "rings": apron_rings, "lift_mm": apron_lift_m * 1000.0}
            me = bpy.data.meshes.new("Meshy%s_%s" % (which.capitalize(), side))
            gb.to_mesh(me)
            gb.free()
            ob = bpy.data.objects.new(me.name, me)
            bpy.context.scene.collection.objects.link(ob)
            new_objects.append(ob)

        # ---- reconstruct the skin under each garment ------------------------
        #
        # In the garment's OWN frame, not the arm centreline's: near the
        # shoulder the centreline is still turning out of the torso, and
        # its arc mislabels a 40 mm band as 120 mm of arm. Each garment
        # is a ring with two edge loops; a plane fitted to each gives the
        # ring's axis, and the skin just beyond each edge gives the
        # radius the arm has there at every angle. Where a garment runs
        # to the wrist cut there is no skin beyond it, and the approved
        # hand connector's ring IS the wrist skin, so it stands in.
        f_recon = bm.faces.layers.int.new("af_reconstructed")
        f_hem = bm.faces.layers.int.new("af_vest_hem")
        for fi in vest_hem:
            bm.faces[fi][f_hem] = 1
        recon = {}
        garment_verts_all = set()
        wrist_ring = np.array(connectors["sides"][side]["wrist"]["world_coordinates"], dtype=np.float64)
        all_verts = {v.index for v in bm.verts}
        for which, fs in garments.items():
            g_verts = {v.index for fi in fs for v in bm.faces[fi].verts}
            boundary_verts = {v.index for fi in fs for v in bm.faces[fi].verts
                              if any(lf.index not in fs for lf in v.link_faces)}
            # edge loops of the garment: skin-facing edges and patch-border edges
            g_edges = {}
            for fi in fs:
                for e in bm.faces[fi].edges:
                    if any(lf.index not in fs for lf in e.link_faces) or len(e.link_faces) == 1:
                        g_edges[e.index] = (e.verts[0].index, e.verts[1].index)
            nb = {}
            for a, b in g_edges.values():
                nb.setdefault(a, []).append(b)
                nb.setdefault(b, []).append(a)
            g_loops, seen_v = [], set()
            for start_v in nb:
                if start_v in seen_v:
                    continue
                comp, stack = [], [start_v]
                seen_v.add(start_v)
                while stack:
                    x = stack.pop()
                    comp.append(x)
                    for y in nb[x]:
                        if y not in seen_v:
                            seen_v.add(y)
                            stack.append(y)
                g_loops.append(comp)
            g_loops.sort(key=len, reverse=True)
            if len(g_loops) < 2:
                report["refusals"].append("%s %s: the garment has %d edge loops, not 2" % (side, which, len(g_loops)))
                continue
            ring_pts = [orig_co[np.array(lp)] for lp in g_loops[:2]]
            ring_c = [pts.mean(axis=0) for pts in ring_pts]
            # proximal ring is the one nearer the humeral centre (higher along the arm)
            hum = np.array(cut_report["sides"][side]["humeral_centre_m"], dtype=np.float64)
            if np.linalg.norm(ring_c[1] - hum) < np.linalg.norm(ring_c[0] - hum):
                ring_pts, ring_c = ring_pts[::-1], ring_c[::-1]
            axis = ring_c[1] - ring_c[0]
            height = float(np.linalg.norm(axis))
            axis /= height
            u_ax = np.array([0.0, 0.0, 1.0]) - axis * axis[2]
            u_ax /= np.linalg.norm(u_ax)
            v_ax = np.cross(axis, u_ax)

            def frame_of(pts):
                rel = pts - ring_c[0]
                hh = rel @ axis
                rad = rel - hh[:, None] * axis
                rr = np.linalg.norm(rad, axis=1)
                th = np.arctan2(rad @ v_ax, rad @ u_ax)
                return hh, rr, th, rad / np.maximum(rr, 1e-12)[:, None]

            h_all, r_all, th_all, rdir_all = frame_of(orig_co)
            bins_all = ((th_all + np.pi) / (2 * np.pi) * THETA_BINS).astype(int) % THETA_BINS
            hem_verts = {v.index for fi in vest_hem for v in bm.faces[fi].verts}
            skin_verts = np.array(sorted(all_verts - g_verts - hem_verts), dtype=np.int64)
            prox = skin_verts[(h_all[skin_verts] >= -ring_m) & (h_all[skin_verts] < 0.0)]
            dist_ = skin_verts[(h_all[skin_verts] > height) & (h_all[skin_verts] <= height + ring_m)]
            wrist_stand_in = False
            profiles = {}
            for name, sel in (("proximal", prox), ("distal", dist_)):
                if name == "distal" and len(sel) < THETA_BINS:
                    # the garment runs to the wrist cut: the hand connector's ring is the skin there
                    wh, wr, wth, _ = frame_of(wrist_ring)
                    wb = ((wth + np.pi) / (2 * np.pi) * THETA_BINS).astype(int) % THETA_BINS
                    src_r, src_b = wr, wb
                    wrist_stand_in = True
                else:
                    src_r, src_b = r_all[sel], bins_all[sel]
                vals = np.zeros(THETA_BINS)
                counts = np.zeros(THETA_BINS, dtype=int)
                for b in range(THETA_BINS):
                    m = src_r[src_b == b]
                    counts[b] = len(m)
                    if len(m):
                        vals[b] = float(np.median(m))
                filled_vals = circular_fill(vals, counts)
                if filled_vals is None:
                    report["refusals"].append("%s %s: no skin ring %s of the garment" % (side, which, name))
                    filled_vals = vals
                profiles[name] = (filled_vals, counts)
            interior = sorted(g_verts - boundary_verts)
            moved, clamped = [], 0
            for vi in interior:
                t = float(np.clip(h_all[vi] / max(height, 1e-9), 0.0, 1.0))
                r_target = ((1.0 - t) * profile_at(profiles["proximal"][0], th_all[vi])
                            + t * profile_at(profiles["distal"][0], th_all[vi]))
                # the sculpt has the garment pressed INTO the arm where the
                # deltoid bulges above the band: the skin it covers may not
                # come out through it, so it stays at least --inset-mm inside
                if r_target > r_all[vi] - inset_m:
                    r_target = r_all[vi] - inset_m
                    clamped += 1
                wgt = float(smoothstep(min(h_all[vi], height - h_all[vi]) / blend_m))
                r_new = (1.0 - wgt) * r_all[vi] + wgt * r_target
                p_new = ring_c[0] + h_all[vi] * axis + rdir_all[vi] * r_new
                moved.append(float(np.linalg.norm(p_new - orig_co[vi])))
                bm.verts[vi].co = Vector(p_new.tolist())
            for fi in fs:
                bm.faces[fi][f_recon] = 1
            garment_verts_all |= g_verts
            recon[which] = {
                "faces": len(fs), "interior_vertices": len(interior), "boundary_vertices": len(boundary_verts),
                "edge_loops": [len(lp) for lp in g_loops[:4]],
                "ring_frame": {"proximal_centre_mm": [round(float(x) * 1000, 2) for x in ring_c[0]],
                               "distal_centre_mm": [round(float(x) * 1000, 2) for x in ring_c[1]],
                               "axis": [round(float(x), 6) for x in axis], "height_mm": round(height * 1000, 2)},
                "skin_ring_vertices": {"proximal": int(len(prox)), "distal": int(len(dist_))},
                "distal_ring_is_the_hand_connector": wrist_stand_in,
                "skin_ring_empty_bins": {n: int((profiles[n][1] == 0).sum()) for n in profiles},
                "skin_radius_mm": {n: [round(float(x) * 1000, 2) for x in
                                       np.percentile(profiles[n][0], [0, 50, 100])] for n in profiles},
                "garment_radius_mm_p50": round(float(np.median(r_all[list(g_verts)])) * 1000, 2),
                "vertices_clamped_under_the_garment": clamped,
                "displacement_mm_p50_p95_max": [round(float(x), 3) for x in
                                                np.percentile(np.array(moved) * 1000, [50, 95, 100])]
                if moved else None,
            }
        rec["reconstruction"] = recon

        # ---- the skin patch object ----------------------------------------
        me = bpy.data.meshes.new("MeshyArm_%s" % side)
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new(me.name, me)
        bpy.context.scene.collection.objects.link(ob)
        new_objects.append(ob)
        rec["skin_patch"] = {"faces": len(me.polygons), "vertices": len(me.vertices),
                             "reconstructed_faces": int(sum(len(fs) for fs in garments.values())),
                             "reconstructed_vertices": len(garment_verts_all)}
        report["sides"][side] = rec
        print("%s done at %.1fs" % (side, time.time() - t0))

    # ---- write ---------------------------------------------------------------
    # keep only the new objects in the saved file; the master stays where it is
    for ob in list(bpy.data.objects):
        if ob not in new_objects:
            bpy.data.objects.remove(ob, do_unlink=True)
    for me in list(bpy.data.meshes):
        if me.users == 0:
            bpy.data.meshes.remove(me)
    for img in list(bpy.data.images):
        if img.users == 0:
            bpy.data.images.remove(img)
    report["objects"] = {ob.name: {"faces": len(ob.data.polygons), "vertices": len(ob.data.vertices)}
                         for ob in new_objects}
    report["seconds"] = round(time.time() - t0, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    if report["refusals"]:
        (out_dir / "arm_extract.REFUSED.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE,
            encoding="utf-8", newline="\n")
        _refuse("; ".join(report["refusals"]))
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    report["output"] = stage_report.output_record(out_blend)
    report["stage_report"] = str(stage_report.write_stage_report(
        out_blend, stage=STAGE,
        extra={"schema": SCHEMA, "master": report["master"], "socket": report["socket"],
               "objects": report["objects"], "sides": report["sides"]}))
    (out_dir / "arm_extract.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE,
        encoding="utf-8", newline="\n")
    print(json.dumps({"objects": report["objects"], "sides": report["sides"]}, indent=1,
                     sort_keys=True, default=float))
    print("<<<ARM_EXTRACT_OK>>>")


if __name__ == "__main__":
    main()
