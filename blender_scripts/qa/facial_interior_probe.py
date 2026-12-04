"""READ-ONLY probe of a source .blend's face interior (mouth bag, eye sockets) and lid closure, for a later targeted writer.

    blender --background --python blender_scripts/qa/facial_interior_probe.py --
        --source <file.blend> --spec <spec.json> --out <report.json> --authorization <authorization.json>

It opens the source, measures, and writes ONE json. It never saves a .blend, never edits a vertex, key, material, attribute or normal. Launched only by
`tools/af/facial_finish_dev.py probe` through `tools.af.lord_z_replay.run_cli_stage` (capacity-1 lease, parent/child attestation).

FRAME. Every coordinate is declared: `local` = the mesh object's own space, `world` = Blender world (Z up, -Y forward) via the object's `matrix_world`,
which is reported. Lengths are Blender units; `scale_length` is reported and `mm = unit * 1000 / scale_length`-free: this repository's rig is 1 BU = 1 m
(the report states the value it measured instead of assuming it).

REFUSES, never infers: no `lb_interior` face-int attribute; a name in the spec that is missing or ambiguous; interior components other than exactly three;
an interior boundary that is not one simple cycle per component; two eye components on the same side of the mouth; rim corners that are not unique; arcs
that do not separate in height; a missing shape key. No mirrored side, no fraction, no borrowed landmark stands in for a missing fact.

The pure functions below (components, boundary loops, arcs, pairing, ring levels, sphere fit, digests) import no bpy so the host tests exercise them.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SCHEMA = "af-facial-interior-probe/1"
REST_KEYS = ("JawOpen", "vrc.v_aa", "Blink", "EyeClosedLeft", "EyeClosedRight")


class ProbeRefused(Exception):
    """A fact the writer needs is missing or ambiguous; the probe stops with a named reason."""


def refuse(why: str):
    raise ProbeRefused(why)


# ----------------------------------------------------------------------------------------------------------- pure helpers

def digest(array) -> str:
    """sha256 of an array as little-endian float32 (positions/deltas) - deterministic across runs."""
    return hashlib.sha256(np.ascontiguousarray(np.asarray(array, dtype="<f4")).tobytes()).hexdigest()


def components(face_verts, flags):
    """Edge-connected components of the flagged faces (never across an unflagged face). Returns lists of face indices, ordered by first face index."""
    edge_faces = defaultdict(list)
    for f, vs in enumerate(face_verts):
        for k in range(len(vs)):
            a, b = vs[k], vs[(k + 1) % len(vs)]
            edge_faces[(min(a, b), max(a, b))].append(f)
    seen, out = set(), []
    for start, flag in enumerate(flags):
        if not flag or start in seen:
            continue
        stack, comp = [start], []
        seen.add(start)
        while stack:
            f = stack.pop()
            comp.append(f)
            vs = face_verts[f]
            for k in range(len(vs)):
                a, b = vs[k], vs[(k + 1) % len(vs)]
                for g in edge_faces[(min(a, b), max(a, b))]:
                    if flags[g] and g not in seen:
                        seen.add(g)
                        stack.append(g)
        out.append(sorted(comp))
    return out


def boundary_loop(face_verts, flags, comp_faces):
    """The ordered vertex cycle where this component meets UNFLAGGED faces. Refuses anything but one simple cycle."""
    comp = set(comp_faces)
    edge_faces = defaultdict(list)
    for f, vs in enumerate(face_verts):
        for k in range(len(vs)):
            a, b = vs[k], vs[(k + 1) % len(vs)]
            edge_faces[(min(a, b), max(a, b))].append(f)
    rim_edges = [e for e, fs in edge_faces.items() if any(f in comp for f in fs) and any(not flags[f] for f in fs)]
    if not rim_edges:
        refuse("a component has no boundary with exterior faces")
    adj = defaultdict(list)
    for a, b in rim_edges:
        adj[a].append(b)
        adj[b].append(a)
    bad = [v for v, n in adj.items() if len(n) != 2]
    if bad:
        refuse("interior boundary is not a simple cycle: %d vertices have degree != 2 (e.g. %d)" % (len(bad), bad[0]))
    start = min(adj)
    loop, prev, cur = [start], None, start
    while True:
        nxt = [n for n in adj[cur] if n != prev]
        nxt = nxt[0] if prev is not None else adj[cur][0]
        if nxt == start:
            break
        loop.append(nxt)
        prev, cur = cur, nxt
        if len(loop) > len(adj):
            refuse("boundary walk did not close")
    if len(loop) != len(adj):
        refuse("interior boundary has more than one cycle (%d of %d vertices in the first)" % (len(loop), len(adj)))
    return loop


def corners(points):
    """The two farthest-apart points of a loop (indices into `points`). Refuses a near-tie (ambiguous corners)."""
    pts = np.asarray(points, dtype=np.float64)
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    best = float(d.max())
    ii, jj = np.nonzero(d >= best * (1 - 1e-9))
    pairs = {(min(i, j), max(i, j)) for i, j in zip(ii, jj)}
    if len(pairs) != 1:
        refuse("rim corners are not unique (%d pairs tie for the farthest distance)" % len(pairs))
    i, j = next(iter(pairs))
    return int(i), int(j)


def arcs(loop, points):
    """Split a rim cycle (list of vertex ids, `points` = positions in the same order) into the two arcs between its corners, each ordered corner A -> corner B."""
    ca, cb = corners(points)
    n = len(loop)
    fwd = [(ca + k) % n for k in range(((cb - ca) % n) + 1)]
    back = [(ca - k) % n for k in range(((ca - cb) % n) + 1)]
    return fwd, back


def arc_params(points):
    pts = np.asarray(points, dtype=np.float64)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(seg.sum())
    if total <= 0:
        refuse("zero-length arc")
    return np.concatenate([[0.0], np.cumsum(seg)]) / total


def sample_polyline(points, params, t):
    """Point at normalised arc length t on a polyline with vertex parameters `params`."""
    pts = np.asarray(points, dtype=np.float64)
    t = min(max(t, 0.0), 1.0)
    k = int(np.searchsorted(params, t, side="right") - 1)
    k = min(max(k, 0), len(pts) - 2)
    span = params[k + 1] - params[k]
    w = 0.0 if span <= 0 else (t - params[k]) / span
    return pts[k] * (1 - w) + pts[k + 1] * w


def pair_by_arclength(upper, lower):
    """Gap from each UPPER vertex to the lower polyline at the SAME normalised arc length. Returns list of (param, gap)."""
    up, lo = np.asarray(upper, dtype=np.float64), np.asarray(lower, dtype=np.float64)
    pu, pl = arc_params(up), arc_params(lo)
    return [(float(pu[i]), float(np.linalg.norm(up[i] - sample_polyline(lo, pl, pu[i])))) for i in range(len(up))]


def ring_levels(comp_vertices, edges, rim):
    """Edge-hop distance of every component vertex from the rim (rim = level 0)."""
    cv = set(comp_vertices)
    adj = defaultdict(list)
    for a, b in edges:
        if a in cv and b in cv:
            adj[a].append(b)
            adj[b].append(a)
    level = {v: 0 for v in rim}
    frontier = list(rim)
    while frontier:
        nxt = []
        for v in frontier:
            for w in adj[v]:
                if w not in level:
                    level[w] = level[v] + 1
                    nxt.append(w)
        frontier = nxt
    missing = [v for v in cv if v not in level]
    if missing:
        refuse("%d component vertices are not reachable from the rim" % len(missing))
    return level


def sphere_fit(points):
    """Algebraic least-squares sphere. Returns centre, radius, rms and max radial residual."""
    p = np.asarray(points, dtype=np.float64)
    a = np.c_[2 * p, np.ones(len(p))]
    b = (p ** 2).sum(axis=1)
    x, *_ = np.linalg.lstsq(a, b, rcond=None)
    c = x[:3]
    r = float(np.sqrt(max(x[3] + c @ c, 0.0)))
    res = np.linalg.norm(p - c, axis=1) - r
    return c, r, float(np.sqrt((res ** 2).mean())), float(np.abs(res).max())


def stats(values):
    v = np.asarray(values, dtype=np.float64)
    if len(v) == 0:
        return None
    return {"n": int(len(v)), "min": float(v.min()), "p50": float(np.percentile(v, 50)), "mean": float(v.mean()), "p90": float(np.percentile(v, 90)), "max": float(v.max())}


def classify(centroids_world, centroids_local_x):
    """mouth = lowest world z; the other two must lie on OPPOSITE sides of x (local). Returns {name: component index}. Refuses otherwise."""
    if len(centroids_world) != 3:
        refuse("expected exactly 3 interior components (mouth + 2 eye sockets), found %d" % len(centroids_world))
    order = sorted(range(3), key=lambda i: centroids_world[i][2])
    mouth, rest = order[0], order[1:]
    if abs(centroids_world[order[0]][2] - centroids_world[order[1]][2]) < 1e-3:
        refuse("the lowest component is not clearly below the others: mouth/eye classification is ambiguous")
    xs = [centroids_local_x[i] for i in rest]
    if not (xs[0] * xs[1] < 0):
        refuse("the two eye components are on the same side (local x %.5f, %.5f): left/right is ambiguous" % tuple(xs))
    left = max(rest, key=lambda i: centroids_local_x[i])
    right = min(rest, key=lambda i: centroids_local_x[i])
    return {"mouth": mouth, "eye_left_positive_x": left, "eye_right_negative_x": right}


# ----------------------------------------------------------------------------------------------------------- Blender side

def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _unique(bpy, name, kind=None):
    found = [o for o in bpy.data.objects if o.name == name and (kind is None or o.type == kind)]
    if len(found) != 1:
        refuse("object %r: %d matches%s (need exactly one)" % (name, len(found), "" if kind is None else " of type " + kind))
    return found[0]


def _matrix(m):
    return [[float(m[r][c]) for c in range(4)] for r in range(4)]


def _shape_deltas(obj, key_names):
    keys = obj.data.shape_keys
    if keys is None:
        refuse("%s has no shape keys" % obj.name)
    blocks = {k.name: k for k in keys.key_blocks}
    n = len(obj.data.vertices)

    def coords(kb):
        a = np.empty(n * 3, dtype=np.float64)
        kb.data.foreach_get("co", a)
        return a.reshape(-1, 3)

    out, inventory = {}, []
    cache = {}

    def get(name):
        if name not in cache:
            cache[name] = coords(blocks[name])
        return cache[name]

    for kb in keys.key_blocks:
        rel = kb.relative_key.name
        d = get(kb.name) - get(rel)
        nz = np.nonzero(np.linalg.norm(d, axis=1) > 1e-9)[0]
        inventory.append({"name": kb.name, "relative_key": rel, "value": float(kb.value), "slider_min": float(kb.slider_min), "slider_max": float(kb.slider_max),
                          "mute": bool(kb.mute), "vertex_group": kb.vertex_group, "nonzero_vertices": int(len(nz)),
                          "max_delta": float(np.linalg.norm(d, axis=1).max()) if len(d) else 0.0, "delta_sha256": digest(d)})
        if kb.name in key_names:
            out[kb.name] = d
    for name in key_names:
        if name not in blocks:
            refuse("required shape key %r is missing on %s" % (name, obj.name))
    return out, inventory, keys.key_blocks[0].name, get(keys.key_blocks[0].name)


def main():
    import bpy

    from factory.supervisor.lease import assert_inherited_transaction
    assert_inherited_transaction("facial_interior_probe")
    argv = sys.argv[sys.argv.index("--") + 1:]
    a = dict(zip(argv[::2], argv[1::2]))
    source, spec_path, out, auth_path = (Path(a[k]).resolve() for k in ("--source", "--spec", "--out", "--authorization"))
    if out.exists():
        raise FileExistsError(out)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    sha = _sha_file(source)
    if sha != spec["source_sha256"]:
        refuse("source sha256 %s is not the spec's %s" % (sha, spec["source_sha256"]))
    auth = json.loads(auth_path.read_text(encoding="utf-8"))
    if auth.get("source_sha256") != sha or auth.get("iteration_id") != spec["writer_iteration"]:
        refuse("authorization is bound to different inputs")

    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)         # READ. No save call exists in this file.
    body = _unique(bpy, spec["body_object"], "MESH")
    mesh = body.data
    wm = np.array(body.matrix_world, dtype=np.float64)
    to_world = lambda pts: (np.c_[np.asarray(pts), np.ones(len(pts))] @ wm.T)[:, :3]

    report = {"schema": SCHEMA, "status": "RUNNING", "source": {"path": str(source), "sha256": sha, "blender": bpy.app.version_string},
              "frame": {"local": "mesh object space of %s" % body.name, "world": "Blender world, Z up, -Y forward, via matrix_world",
                        "matrix_world": _matrix(body.matrix_world), "scale_length": float(bpy.context.scene.unit_settings.scale_length),
                        "unit": "Blender units; 1 BU = scale_length metres (reported, not assumed)"}}
    report["objects"] = [{"name": o.name, "type": o.type, "parent": o.parent.name if o.parent else None,
                          "vertices": len(o.data.vertices) if o.type == "MESH" else None, "faces": len(o.data.polygons) if o.type == "MESH" else None,
                          "shape_keys": len(o.data.shape_keys.key_blocks) if o.type == "MESH" and o.data.shape_keys else 0,
                          "material_slots": [s.material.name if s.material else None for s in o.material_slots], "matrix_world": _matrix(o.matrix_world)} for o in bpy.data.objects]

    nv, nf = len(mesh.vertices), len(mesh.polygons)
    co = np.empty(nv * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    loop_v = np.empty(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", loop_v)
    starts = np.empty(nf, dtype=np.int64)
    totals = np.empty(nf, dtype=np.int64)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", totals)
    face_verts = [[int(x) for x in loop_v[s:s + t]] for s, t in zip(starts, totals)]
    mat_idx = np.empty(nf, dtype=np.int64)
    mesh.polygons.foreach_get("material_index", mat_idx)
    edges = np.empty(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", edges)
    edges = [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]

    attr = mesh.attributes.get("lb_interior")
    if attr is None:
        refuse("the source mesh %s carries no `lb_interior` attribute (attributes: %s)" % (body.name, sorted(a_.name for a_ in mesh.attributes)))
    if attr.domain != "FACE" or attr.data_type != "INT":
        refuse("`lb_interior` is %s/%s, expected FACE/INT" % (attr.domain, attr.data_type))
    flags = np.empty(nf, dtype=np.int64)
    attr.data.foreach_get("value", flags)
    report["lb_interior"] = {"attribute": {"domain": attr.domain, "data_type": attr.data_type}, "flag_values": {str(k): int(v) for k, v in Counter(flags.tolist()).items()},
                             "flagged_faces": int((flags != 0).sum()), "total_faces": nf}
    comps = components(face_verts, [bool(f) for f in flags])
    wc = []
    lx = []
    for comp in comps:
        vs = sorted({v for f in comp for v in face_verts[f]})
        wc.append(to_world(co[vs]).mean(axis=0).tolist())
        lx.append(float(co[vs][:, 0].mean()))
    roles = classify(wc, lx)
    role_of = {v: k for k, v in roles.items()}

    # ---- material slots, UV, normals/sharpness, per component
    report["material_slots"] = [{"index": i, "material": s.material.name if s.material else None} for i, s in enumerate(body.material_slots)]
    report["material_faces_all"] = {str(k): int(v) for k, v in Counter(mat_idx.tolist()).items()}
    uv = mesh.uv_layers.active
    uvd = None
    if uv is not None:
        uvd = np.empty(len(mesh.loops) * 2, dtype=np.float64)
        uv.data.foreach_get("uv", uvd)
        uvd = uvd.reshape(-1, 2)
    smooth = np.empty(nf, dtype=bool)
    try:
        mesh.polygons.foreach_get("use_smooth", smooth)
    except Exception:
        smooth = None                                  # reported as null (not available in this Blender), never guessed
    sharp_edge = np.empty(len(mesh.edges), dtype=bool)
    try:
        mesh.edges.foreach_get("use_edge_sharp", sharp_edge)
    except Exception:
        sharp_edge = None
    report["normals"] = {"has_custom_normals": bool(mesh.has_custom_normals), "attributes": sorted("%s/%s/%s" % (a_.name, a_.domain, a_.data_type) for a_ in mesh.attributes),
                         "uv_layers": [u.name for u in mesh.uv_layers], "active_uv": uv.name if uv else None}
    edge_set = {e: i for i, e in enumerate((min(a_, b_), max(a_, b_)) for a_, b_ in edges)}
    report["components"] = []
    comp_data = {}
    for idx, comp in enumerate(comps):
        vs = sorted({v for f in comp for v in face_verts[f]})
        loop = boundary_loop(face_verts, [bool(f) for f in flags], comp)
        wco = to_world(co[vs])
        ces = {(min(face_verts[f][k], face_verts[f][(k + 1) % len(face_verts[f])]), max(face_verts[f][k], face_verts[f][(k + 1) % len(face_verts[f])])) for f in comp for k in range(len(face_verts[f]))}
        entry = {"component": idx, "role": role_of.get(idx), "faces": len(comp), "vertices": len(vs), "rim_vertices": len(loop), "face_indices_sha256": hashlib.sha256(np.asarray(comp, dtype="<i8").tobytes()).hexdigest(),
                 "face_index_min": comp[0], "face_index_max": comp[-1], "face_vertex_counts": {str(k): int(v) for k, v in Counter(len(face_verts[f]) for f in comp).items()},
                 "material_index_faces": {str(k): int(v) for k, v in Counter(mat_idx[comp].tolist()).items()},
                 "centroid_world": wco.mean(axis=0).tolist(), "bbox_world": [wco.min(axis=0).tolist(), wco.max(axis=0).tolist()],
                 "bbox_local": [co[vs].min(axis=0).tolist(), co[vs].max(axis=0).tolist()],
                 "smooth_faces": None if smooth is None else int(np.asarray(smooth)[comp].sum()), "sharp_edges": None if sharp_edge is None else int(sum(sharp_edge[edge_set[e]] for e in ces if e in edge_set)),
                 "rim_loop_vertex_ids": loop}
        if uvd is not None:
            areas = []
            for f in comp:
                lo = list(range(int(starts[f]), int(starts[f] + totals[f])))
                p = uvd[lo]
                x, y = p[:, 0], p[:, 1]
                areas.append(0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))))
            entry["uv_area"] = stats(areas)
            entry["uv_bbox"] = [uvd[[int(starts[f]) + k for f in comp for k in range(int(totals[f]))]].min(axis=0).tolist(), uvd[[int(starts[f]) + k for f in comp for k in range(int(totals[f]))]].max(axis=0).tolist()]
        report["components"].append(entry)
        comp_data[idx] = {"faces": comp, "verts": vs, "loop": loop, "edges": ces}

    # ---- hashes: rest surface (external vs interior), every key
    interior_verts = sorted({v for c in comp_data.values() for v in c["verts"]})
    mask = np.zeros(nv, dtype=bool)
    mask[interior_verts] = True
    report["hashes"] = {"vertices_local_all": digest(co), "vertices_local_external": digest(co[~mask]), "vertices_local_interior": digest(co[mask]),
                        "external_vertex_count": int((~mask).sum()), "interior_vertex_count": int(mask.sum()),
                        "interior_vertex_ids_sha256": hashlib.sha256(np.asarray(interior_verts, dtype="<i8").tobytes()).hexdigest()}
    deltas, inventory, basis_name, basis = _shape_deltas(body, set(REST_KEYS))
    report["shape_keys"] = {"basis": basis_name, "count": len(inventory), "inventory": inventory,
                            "basis_matches_mesh_vertices": bool(np.allclose(basis, co, atol=1e-9))}

    # ---- AA cavity numerics on the MOUTH component
    mouth = comp_data[roles["mouth"]]
    aa = deltas["vrc.v_aa"]
    pos_rest, pos_aa = co, co + aa
    levels = ring_levels(mouth["verts"], mouth["edges"], mouth["loop"])
    maxlevel = max(levels.values())
    apex = [v for v, l in levels.items() if l == maxlevel]
    rim_c = pos_rest[mouth["loop"]].mean(axis=0)
    axis = (pos_rest[apex].mean(axis=0) - rim_c)
    axis = axis / np.linalg.norm(axis)
    per_level = []
    for lv in range(maxlevel + 1):
        vs = [v for v, l in levels.items() if l == lv]
        per_level.append({"level": lv, "vertices": len(vs), "mean_depth_rest": float(((pos_rest[vs] - rim_c) @ axis).mean()), "mean_depth_aa": float(((pos_aa[vs] - rim_c) @ axis).mean()),
                          "mean_radius_rest": float(np.linalg.norm((pos_rest[vs] - rim_c) - np.outer((pos_rest[vs] - rim_c) @ axis, axis), axis=1).mean()),
                          "mean_radius_aa": float(np.linalg.norm((pos_aa[vs] - rim_c) - np.outer((pos_aa[vs] - rim_c) @ axis, axis), axis=1).mean()),
                          "moved_by_aa": int((np.linalg.norm(aa[vs], axis=1) > 1e-9).sum()), "max_aa_delta": float(np.linalg.norm(aa[vs], axis=1).max())})

    def area_normal(P, vs):
        p = P[vs]
        n = np.zeros(3)
        for k in range(1, len(vs) - 1):
            n += np.cross(p[k] - p[0], p[k + 1] - p[0])
        return float(np.linalg.norm(n) / 2), n

    growth, flips, edge_growth = [], 0, []
    apex_faces = []
    for f in mouth["faces"]:
        vs = face_verts[f]
        a0, n0 = area_normal(pos_rest, vs)
        a1, n1 = area_normal(pos_aa, vs)
        growth.append(a1 / max(a0, 1e-18))
        if float(n0 @ n1) < 0:
            flips += 1
        for k in range(len(vs)):
            e0 = np.linalg.norm(pos_rest[vs[k]] - pos_rest[vs[(k + 1) % len(vs)]])
            e1 = np.linalg.norm(pos_aa[vs[k]] - pos_aa[vs[(k + 1) % len(vs)]])
            edge_growth.append(e1 / max(e0, 1e-18))
        if any(v in apex for v in vs):
            apex_faces.append(f)
    rim_rest, rim_aa = pos_rest[mouth["loop"]], pos_aa[mouth["loop"]]
    report["aa_cavity"] = {"frame": "local (body object space); depth along the cavity axis from the rim centroid", "rim_centroid_local": rim_c.tolist(), "axis_local": axis.tolist(),
                           "levels": per_level, "apex_vertex_ids": apex, "apex_fan_faces": len(apex_faces), "apex_fan_face_vertex_counts": dict(Counter(len(face_verts[f]) for f in apex_faces)),
                           "face_area_growth": stats(growth), "edge_length_growth": stats(edge_growth), "normal_flips_vs_rest": flips, "faces": len(mouth["faces"]),
                           "rim_bbox_local_rest": [rim_rest.min(axis=0).tolist(), rim_rest.max(axis=0).tolist()], "rim_bbox_local_aa": [rim_aa.min(axis=0).tolist(), rim_aa.max(axis=0).tolist()],
                           "rim_world_z_extent_rest": float(np.ptp(to_world(rim_rest)[:, 2])), "rim_world_z_extent_aa": float(np.ptp(to_world(rim_aa)[:, 2])),
                           "deltas_sha256": digest(aa), "moved_vertices": int((np.linalg.norm(aa, axis=1) > 1e-9).sum())}

    # ---- eyes: sphere + rim arcs + seam metrics at rest / EyeClosed / Blink
    eyes = {}
    for side, role, objname, bonename in (("Left", "eye_left_positive_x", spec["eye_objects"]["Left"], spec["eye_bones"]["Left"]),
                                           ("Right", "eye_right_negative_x", spec["eye_objects"]["Right"], spec["eye_bones"]["Right"])):
        eye_obj = _unique(bpy, objname, "MESH")
        ev = np.empty(len(eye_obj.data.vertices) * 3, dtype=np.float64)
        eye_obj.data.vertices.foreach_get("co", ev)
        ew = (np.c_[ev.reshape(-1, 3), np.ones(len(ev) // 3)] @ np.array(eye_obj.matrix_world, dtype=np.float64).T)[:, :3]
        centre_w, radius, rms, worst = sphere_fit(ew)
        centre_local = (np.linalg.inv(wm) @ np.r_[centre_w, 1.0])[:3]
        arm = [o for o in bpy.data.objects if o.type == "ARMATURE"]
        bone = None
        for o in arm:
            b = o.data.bones.get(bonename)
            if b is not None:
                if bone is not None:
                    refuse("eye bone %r exists in more than one armature" % bonename)
                mw = np.array(o.matrix_world, dtype=np.float64)
                bone = {"armature": o.name, "head_world": (mw @ np.r_[np.array(b.head_local), 1.0])[:3].tolist(), "tail_world": (mw @ np.r_[np.array(b.tail_local), 1.0])[:3].tolist(),
                        "matrix_local_3x3_world": (mw[:3, :3] @ np.array(b.matrix_local)[:3, :3]).tolist()}
        if bone is None:
            refuse("eye bone %r not found in any armature" % bonename)
        comp = comp_data[roles[role]]
        loop = comp["loop"]
        lw = to_world(co[loop])
        arc_a, arc_b = arcs(loop, lw)
        za, zb = float(lw[arc_a].mean(axis=0)[2]), float(lw[arc_b].mean(axis=0)[2])
        if abs(za - zb) < 2e-4:
            refuse("%s eye arcs do not separate in world z (%.6f vs %.6f)" % (side, za, zb))
        upper, lower = (arc_a, arc_b) if za > zb else (arc_b, arc_a)
        up_ids, lo_ids = [loop[i] for i in upper], [loop[i] for i in lower]
        states = {"rest": np.zeros((nv, 3))}
        for key in (f"EyeClosed{side}", "Blink"):
            states[key] = deltas[key]
        metrics = {}
        for name, d in states.items():
            P = co + d
            pw = to_world(P)
            pairs = pair_by_arclength(pw[up_ids], pw[lo_ids])
            gaps = [g for _, g in pairs]
            moved = np.nonzero(np.linalg.norm(d, axis=1) > 1e-9)[0] if name != "rest" else np.array([], dtype=int)
            clearance_rim = np.linalg.norm(pw[loop] - centre_w, axis=1) - radius
            metrics[name] = {"paired_gap": stats(gaps), "pairs": [{"upper_vertex": up_ids[i], "param": pairs[i][0], "gap": pairs[i][1]} for i in range(len(up_ids))],
                             "rim_clearance_to_eye_sphere": stats(clearance_rim),
                             "moved_vertices": int(len(moved)), "moved_min_clearance": None if not len(moved) else float((np.linalg.norm(pw[moved] - centre_w, axis=1) - radius).min()),
                             "delta_sha256": digest(d)}
        eyes[side] = {"object": objname, "eye_sphere_world": {"centre": centre_w.tolist(), "radius": radius, "rms_residual": rms, "max_residual": worst, "vertices": len(ew)},
                      "eye_sphere_local_body": {"centre": centre_local.tolist()}, "bone": bone, "component": roles[role], "rim_loop_vertex_ids": loop,
                      "corner_vertex_ids": [loop[arcs(loop, lw)[0][0]], loop[arcs(loop, lw)[0][-1]]], "upper_arc_vertex_ids": up_ids, "lower_arc_vertex_ids": lo_ids,
                      "upper_mean_world_z": max(za, zb), "lower_mean_world_z": min(za, zb), "upper_count": len(up_ids), "lower_count": len(lo_ids),
                      "rim_world": lw.tolist(), "seam": metrics}
    report["eyes"] = eyes
    report["roles"] = roles
    report["status"] = "PROBE_OK"
    report["mutations"] = "none: opened read-only, no save call, no edit"
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "components": [(c["role"], c["faces"], c["rim_vertices"]) for c in report["components"]], "out": str(out)}))


if __name__ == "__main__":
    try:
        main()
    except ProbeRefused as exc:
        sys.stderr.write("PROBE REFUSED: %s\n" % exc)
        raise SystemExit(17)
