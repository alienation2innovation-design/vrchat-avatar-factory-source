"""PUT THE REBUILT ARMS ON THE BODY: two seams per side, welded vertex i to vertex i.

The canonical-connector rule (docs/r14/CANONICAL-REGION-CONNECTORS.md):
the body defines the seam and the replacement terminates in an exact
copy of it. `lord_z_arm_region_cut` recorded each seam as an ordered
loop of the socket's own vertices; this stage makes each rebuilt arm
end in exactly those vertices and welds them.

    part boundary loop (dense: the Meshy seam, ~100-400 vertices)
      -> one survivor per socket ring vertex, in ring order: the
         MONOTONE assignment of least total distance along the contour
         (independent nearest picks share and cross; a greedy walk
         drifts); both directions round the contour are solved and the
         shorter wins, which is the winding check
      -> the spare contour vertices dissolved (never welded: a weld
         leaves spurs, a dissolve keeps the surface)
      -> each survivor moved onto its ring vertex -- the only vertices
         of the part that move, and the move is recorded
      -> the part appended to the body and survivor i welded to ring
         vertex i; the seam edges are manifold afterwards or the stage
         refuses

The shoulder seam is not a plane and its ring is 8-10 mm RMS from one;
matching by nearest point is what makes that irrelevant. Both seams
use the same rule.

WHAT ELSE HAPPENS, all of it declared:
  * the body's shape keys are restored explicitly after the bmesh
    round trip (which rewrites them by up to 3 mm otherwise), with zero
    delta on every new vertex;
  * every new vertex receives BASELINE weights copied from the nearest
    vertex of the removed old arm, so the candidate stays a rigged file
    that poses; this is a placeholder for `lord_z_arm_deformation`,
    which authors the real distribution, and it is recorded as such;
  * the band and the cuff are placed as their own objects
    (`Beeruz_ArmBand_<side>`, `Beeruz_ArmCuff_<side>`), parented to the
    armature with the same baseline weights, exactly where the master
    has them -- never joined into the skin;
  * the old arm's saved faces (`Beeruz_ArmRemoved_*`) are removed from
    the candidate so nothing exports them; they remain in the socket.
  * every OLD body vertex keeps its coordinates and its weight rows bit
    for bit, proven by comparison, hands included.

    python -m tools.lb_qa lord_z_arm_assemble -- \
        --socket <1.1.2-arm-region-cut/socket.blend> \
        --connectors <1.1.2-arm-region-cut/arm-connectors.json> \
        --retopo <1.3.x-arm-bake-dNNNN/arm-retopo-baked.blend> --out <dir>

The retopo file must be the BAKED one: the arms arrive with their own
material `LB_Beeruz_Arms` and atlas, which is appended to the body's
material list and assigned to every arm face and to the garments.

Prints ARM_ASSEMBLE_OK. It approves nothing; Gary judges the rest form.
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
from mathutils.kdtree import KDTree                      # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.authoring import stage_report       # noqa: E402
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

assert_inherited_transaction("lord_z_arm_assemble")

SCHEMA = "af-arm-assemble/1"
STAGE = "lord_z_arm_assemble"
NEWLINE = chr(10)
SIDES = ("Left", "Right")
SEAMS = ("shoulder", "wrist")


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


def ordered_boundary_loops(bm):
    """Every boundary loop of a bmesh as an ordered list of BMVerts."""
    nbr = {}
    for e in bm.edges:
        if len(e.link_faces) == 1:
            a, b = e.verts
            nbr.setdefault(a, []).append(b)
            nbr.setdefault(b, []).append(a)
    loops, seen = [], set()
    for start in nbr:
        if start in seen or len(nbr[start]) != 2:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            if len(nbr[cur]) != 2:
                break
            a, b = nbr[cur][0], nbr[cur][1]
            nxt = a if a is not prev else b
            if nxt is start or nxt in seen:
                break
            loop.append(nxt)
            seen.add(nxt)
            prev, cur = cur, nxt
        loops.append(loop)
    loops.sort(key=len, reverse=True)
    return loops, sum(1 for v, ns in nbr.items() if len(ns) != 2)


def _boundary_degrees(bm):
    nbr = {}
    for e in bm.edges:
        if len(e.link_faces) == 1:
            a, b = e.verts
            nbr.setdefault(a, []).append(b)
            nbr.setdefault(b, []).append(a)
    return nbr


def match_monotone(contour_co, ring_co, starts=12):
    """One contour survivor per ring vertex, IN ORDER, by the monotone
    assignment of least total distance (dynamic programming, both
    directions round the contour, the `starts` contour vertices nearest
    ring vertex 0 tried as origins). Independent nearest picks share
    and cross; a greedy monotone walk commits early and drifts (p50
    41 mm on the jagged shoulder seam, measured); the optimum does
    neither. The loser direction is the twisted pairing, recorded."""
    n, m = len(contour_co), len(ring_co)
    if n < m:
        return None, None, "the contour has %d vertices and cannot carry a ring of %d" % (n, m)
    d0 = np.linalg.norm(contour_co - ring_co[0], axis=1)
    origins = np.argsort(d0)[:starts]
    best = None
    totals = {"forward": [], "backward": []}
    for direction, base in (("forward", np.arange(n)), ("backward", np.arange(n)[::-1])):
        for origin in origins:
            pos = int(np.where(base == origin)[0][0])
            order = np.roll(base, -pos)
            pts = contour_co[order]
            cost = np.linalg.norm(pts[None, :, :] - ring_co[:, None, :], axis=2)   # (m, n)
            dp = np.full((m, n), np.inf)
            arg = np.zeros((m, n), dtype=np.int64)
            dp[0, 0] = cost[0, 0]
            for k in range(1, m):
                prev = dp[k - 1]
                run_min = np.minimum.accumulate(prev)
                run_arg = np.zeros(n, dtype=np.int64)
                cur = 0
                for j in range(n):
                    if prev[j] <= prev[cur]:
                        cur = j
                    run_arg[j] = cur
                dp[k, 1:] = cost[k, 1:] + run_min[:-1]
                arg[k, 1:] = run_arg[:-1]
            j_end = int(np.argmin(dp[m - 1]))
            total = float(dp[m - 1, j_end])
            totals[direction].append(round(total * 1000, 2))
            if best is None or total < best[0]:
                path = [j_end]
                for k in range(m - 1, 0, -1):
                    path.append(int(arg[k, path[-1]]))
                path = path[::-1]
                best = (total, [int(order[j]) for j in path], [float(cost[k, j]) for k, j in enumerate(path)],
                        direction, int(origin))
    total, survivors, dists, direction, origin = best
    facts = {"direction": direction, "origin_contour_vertex": origin,
             "best_total_mm": {d: (min(v) if v else None) for d, v in totals.items()}}
    return survivors, dists, facts


def main():
    t0 = time.time()
    a = _args()
    for k in ("socket", "connectors", "retopo", "out"):
        if not a.get(k):
            _refuse("--%s is required" % k)
    socket = Path(a["socket"]).resolve()
    retopo = Path(a["retopo"]).resolve()
    out_dir = Path(a["out"]).resolve()
    out_blend = out_dir / "rigged.blend"
    if out_blend.exists():
        _refuse("%s already exists; a stage directory is written once" % out_blend)
    connectors = json.loads(Path(a["connectors"]).read_text(encoding="utf-8"))
    socket_sha = sha256_of(socket)
    if connectors.get("socket", {}).get("sha256") != socket_sha:
        _refuse("the connectors were not recorded on this socket")
    report_path = retopo.parent / ("arm_bake.json" if retopo.name == "arm-retopo-baked.blend" else "arm_retopo.json")
    retopo_report = json.loads(report_path.read_text(encoding="utf-8"))
    if retopo_report["output"]["sha256"] != sha256_of(retopo):
        _refuse("the stage report beside it does not describe %s" % retopo)
    report = {"schema": SCHEMA, "stage": STAGE,
              "socket": {"path": str(socket), "sha256": socket_sha},
              "connectors": {"path": str(Path(a["connectors"])), "sha256": sha256_of(a["connectors"])},
              "retopo": {"path": str(retopo), "sha256": retopo_report["output"]["sha256"],
                         "report": str(report_path), "parameters": retopo_report.get("parameters")},
              "sides": {}, "refusals": []}

    # ---- the parts, read from the retopo file ------------------------------
    parts = {}
    with bpy.data.libraries.load(str(retopo), link=False) as (src, dst):
        wanted = [n for n in src.objects if n.startswith(("ArmRetopo_", "BandRetopo_", "CuffRetopo_"))]
        dst.objects = wanted
    for ob in dst.objects:
        if ob is not None:
            parts[ob.name] = ob
    for name in ("ArmRetopo_Left", "ArmRetopo_Right", "BandRetopo_Left", "BandRetopo_Right",
                 "CuffRetopo_Left", "CuffRetopo_Right"):
        if name not in parts:
            _refuse("the retopo file lacks %s" % name)
    if not any(m.name == "LB_Beeruz_Arms" for m in bpy.data.materials):
        _refuse("the retopo file carries no LB_Beeruz_Arms material: run lord_z_arm_bake first")
    part_data = {}
    for name, ob in parts.items():
        me = ob.data
        co = np.array([tuple(v.co) for v in me.vertices], dtype=np.float64)
        polys = [list(p.vertices) for p in me.polygons]
        uv = None
        if me.uv_layers.active is not None:
            uv = [[tuple(me.uv_layers.active.data[li].uv) for li in p.loop_indices] for p in me.polygons]
        part_data[name] = (co, polys, uv)

    # ---- the socket ---------------------------------------------------------
    bpy.ops.wm.open_mainfile(filepath=str(socket), load_ui=False)
    for ob in list(bpy.data.objects):
        if ob.name.startswith(("ArmRetopo_", "BandRetopo_", "CuffRetopo_")):
            bpy.data.objects.remove(ob, do_unlink=True)
    body = bpy.data.objects.get("Beeruz_Body")
    arm = bpy.data.objects.get("Beeruz_Armature")
    if body is None or arm is None:
        _refuse("the socket lacks the body or the armature")
    mesh = body.data
    # opening the socket dropped the retopo session; the arms' material
    # (and its images) is appended from the baked file into this one
    with bpy.data.libraries.load(str(retopo), link=False) as (src, dst):
        dst.materials = [n for n in src.materials if n == "LB_Beeruz_Arms"]
    arms_material = next((m for m in dst.materials if m is not None), None)
    if arms_material is None:
        _refuse("LB_Beeruz_Arms could not be appended from %s" % retopo)
    arms_material.name = "LB_Beeruz_Arms"
    if arms_material.name not in [m.name for m in mesh.materials if m is not None]:
        mesh.materials.append(arms_material)
    arms_slot = [m.name for m in mesh.materials].index(arms_material.name)
    n_old = len(mesh.vertices)
    old_co = np.array([tuple(v.co) for v in mesh.vertices], dtype=np.float64)
    old_rows = {v.index: tuple(sorted((g.group, round(g.weight, 9)) for g in v.groups)) for v in mesh.vertices}
    keys = []
    if mesh.shape_keys:
        basis = None
        for block in mesh.shape_keys.key_blocks:
            pts = np.empty(len(block.data) * 3, dtype=np.float64)
            block.data.foreach_get("co", pts)
            pts = pts.reshape(-1, 3)
            if basis is None:
                basis = pts
                continue
            keys.append((block.name, pts - basis))
    removed = {s: bpy.data.objects.get("Beeruz_ArmRemoved_%s" % s) for s in SIDES}
    gname = {g.index: g.name for g in body.vertex_groups}
    gindex = {g.name: g.index for g in body.vertex_groups}

    # baseline weights: nearest vertex of the removed old arm
    def baseline_weights(side):
        ob = removed[side]
        if ob is None:
            _refuse("the socket lacks Beeruz_ArmRemoved_%s" % side)
        me = ob.data
        kd = KDTree(len(me.vertices))
        for v in me.vertices:
            kd.insert(v.co, v.index)
        kd.balance()
        rg = {g.index: g.name for g in ob.vertex_groups}
        rows = [{rg[g.group]: float(g.weight) for g in v.groups} for v in me.vertices]

        def at(point):
            _co, idx, _d = kd.find(Vector(point))
            return rows[idx]
        return at

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    uv_lay = bm.loops.layers.uv.active
    dl = bm.verts.layers.deform.verify()
    old_index = bm.verts.layers.int.new("af_old_index")
    for v in bm.verts:
        v[old_index] = v.index
    new_verts_all = []
    for side in SIDES:
        rec = {"seams": {}}
        co, polys, uv = part_data["ArmRetopo_%s" % side]
        # the part as its own bmesh first: collapse the two contours there
        pb = bmesh.new()
        p_uv = pb.loops.layers.uv.new("UVMap")
        pv = [pb.verts.new(c) for c in co]
        for fi, poly in enumerate(polys):
            try:
                f = pb.faces.new([pv[i] for i in poly])
            except ValueError:
                continue
            if uv is not None:
                for lo, t in zip(f.loops, uv[fi]):
                    lo[p_uv].uv = t
        pb.verts.ensure_lookup_table()
        loops, off_degree = ordered_boundary_loops(pb)
        if off_degree or len(loops) != 2:
            odd = [(int(v.index), len(ns), [round(float(x) * 1000, 1) for x in v.co]) for v, ns in
                   ((v, ns) for v, ns in _boundary_degrees(pb).items() if len(ns) != 2)][:12]
            report["refusals"].append("%s: the part has %d boundary loops and %d off-degree boundary vertices %s"
                                      % (side, len(loops), off_degree, odd))
            report["sides"][side] = rec
            pb.free()
            continue
        # which loop is which: nearer the wrist connector origin
        w_origin = np.array(connectors["sides"][side]["wrist"]["frame"]["origin_m"], dtype=np.float64)
        cents = [np.mean([tuple(v.co) for v in lp], axis=0) for lp in loops]
        wrist_loop = 0 if np.linalg.norm(cents[0] - w_origin) < np.linalg.norm(cents[1] - w_origin) else 1
        by_seam = {"wrist": loops[wrist_loop], "shoulder": loops[1 - wrist_loop]}
        snapped = {}                      # part vert -> ring vertex index (socket)
        for seam in SEAMS:
            ring = connectors["sides"][side][seam]
            ring_co = np.array(ring["world_coordinates"], dtype=np.float64)
            ring_idx = [int(i) for i in ring["vertex_indices"]]
            contour = by_seam[seam]
            contour_co = np.array([tuple(v.co) for v in contour], dtype=np.float64)
            survivors, dists, why = match_monotone(contour_co, ring_co)
            facts = {"contour_vertices": len(contour), "ring_vertices": len(ring_co)}
            if survivors is None:
                report["refusals"].append("%s %s seam: %s" % (side, seam, why))
                rec["seams"][seam] = facts
                continue
            facts["pairing"] = why
            facts["pairing_distance_mm_p50_p95_max"] = [round(float(x) * 1000, 3) for x in
                                                        np.percentile(dists, [50, 95, 100])]
            keep = set(survivors)
            spare = [contour[j] for j in range(len(contour)) if j not in keep]
            surv_verts = [contour[j] for j in survivors]
            keep_verts = set(surv_verts)
            if spare:
                bmesh.ops.dissolve_verts(pb, verts=spare)
            fat = [f for f in pb.faces if len(f.verts) > 3]
            if fat:
                bmesh.ops.triangulate(pb, faces=fat)
            # a dissolve can leave two faces on the same corners; delete the copies
            pb.verts.index_update()
            seen_keys, dups = {}, []
            for f in pb.faces:
                key = tuple(sorted(v.index for v in f.verts))
                if key in seen_keys:
                    dups.append(f)
                else:
                    seen_keys[key] = f
            if dups:
                bmesh.ops.delete(pb, geom=dups, context="FACES")
            facts["duplicate_faces_removed"] = len(dups)
            # a vertex the dissolve declined (its faces would degenerate)
            # is still on the contour between two survivors: merge it
            # into the nearer of them, then remove what that leaves
            leftovers = 0
            for _pass in range(3):
                loops_now, _od = ordered_boundary_loops(pb)
                on_contour = [lp for lp in loops_now if any(v in keep_verts for v in lp)]
                extra = [v for lp in on_contour for v in lp if v not in keep_verts] if on_contour else []
                if not extra:
                    break
                leftovers += len(extra)
                for v in extra:
                    near = min(surv_verts, key=lambda sv: (sv.co - v.co).length)
                    bmesh.ops.pointmerge(pb, verts=[near, v], merge_co=near.co)
                bmesh.ops.dissolve_degenerate(pb, dist=1e-9, edges=pb.edges[:])
                pb.verts.index_update()
                seen_keys, dups2 = {}, []
                for f in pb.faces:
                    key = tuple(sorted(v.index for v in f.verts))
                    if key in seen_keys:
                        dups2.append(f)
                    else:
                        seen_keys[key] = f
                if dups2:
                    bmesh.ops.delete(pb, geom=dups2, context="FACES")
            facts["contour_leftovers_merged"] = leftovers
            # move each survivor onto its ring vertex
            moved = []
            for v, target in zip(surv_verts, ring_co):
                moved.append(float(np.linalg.norm(np.array(tuple(v.co)) - target)))
                v.co = Vector(target.tolist())
            facts["survivors_moved_mm_p50_p95_max"] = [round(float(x) * 1000, 3) for x in
                                                        np.percentile(moved, [50, 95, 100])]
            facts["spare_dissolved"] = len(spare)
            for v, ri in zip(surv_verts, ring_idx):
                snapped[v] = ri
            rec["seams"][seam] = facts
        if any(seam not in rec["seams"] or "survivors_moved_mm_p50_p95_max" not in rec["seams"][seam]
               for seam in SEAMS):
            report["sides"][side] = rec
            pb.free()
            continue
        # spur repair after the dissolves: a boundary vertex off degree 2
        # that is not a survivor hangs a face by one edge; drop that face
        all_survivors = set(snapped)
        spur_faces = 0
        for _pass in range(3):
            deg = _boundary_degrees(pb)
            spurs = [v for v, ns in deg.items() if len(ns) != 2 and v not in all_survivors]
            if not spurs:
                break
            doomed = set()
            for v in spurs:
                for e in v.link_edges:
                    if len(e.link_faces) == 1:
                        doomed.update(e.link_faces)
            doomed = [f for f in doomed if not any(v in all_survivors and
                                                   sum(1 for e in v.link_edges if len(e.link_faces) == 1) <= 2
                                                   for v in f.verts) or True]
            if not doomed:
                break
            bmesh.ops.delete(pb, geom=list(doomed), context="FACES")
            spur_faces += len(doomed)
            loose = [v for v in pb.verts if not v.link_faces]
            if loose:
                bmesh.ops.delete(pb, geom=loose, context="VERTS")
        rec["spur_faces_removed"] = spur_faces
        # spur / duplicate repair after the dissolves
        pb.verts.index_update()
        dup = 0
        seen_f = {}
        for f in pb.faces:
            key = tuple(sorted(v.index for v in f.verts))
            if key in seen_f:
                dup += 1
            seen_f[key] = f
        loops2, off2 = ordered_boundary_loops(pb)
        rec["part_after_collapse"] = {"faces": len(pb.faces), "vertices": len(pb.verts),
                                      "boundary_loops": [len(lp) for lp in loops2], "off_degree": off2,
                                      "duplicate_faces": dup}
        if off2 or len(loops2) != 2 or dup:
            report["refusals"].append("%s: after the collapse the part has loops %s, %d off-degree, %d duplicates"
                                      % (side, [len(lp) for lp in loops2], off2, dup))
            report["sides"][side] = rec
            pb.free()
            continue
        # ---- append to the body and weld i <-> i ---------------------------
        weights_at = baseline_weights(side)
        bm.verts.ensure_lookup_table()
        ring_bmverts = {ri: bm.verts[ri] for ri in set(snapped.values())}
        vmap = {}
        for v in pb.verts:
            if v in snapped:
                nv = ring_bmverts[snapped[v]]       # the ring vertex itself: no new vertex
                vmap[v] = nv
            else:
                nv = bm.verts.new(v.co)
                nv[old_index] = -1
                for g, w in weights_at(tuple(v.co)).items():
                    if g in gindex:
                        nv[dl][gindex[g]] = w
                vmap[v] = nv
                new_verts_all.append(nv)
        added, failed = 0, 0
        for f in pb.faces:
            try:
                nf = bm.faces.new([vmap[v] for v in f.verts])
            except ValueError:
                failed += 1
                continue
            nf.material_index = arms_slot
            nf.smooth = True                      # the body is smooth-shaded; a flat arm is a different picture
            if uv_lay is not None:
                for lo, plo in zip(nf.loops, f.loops):
                    lo[uv_lay].uv = plo[p_uv].uv
            added += 1
        pb.free()
        rec["joined"] = {"faces_added": added, "faces_failed": failed,
                         "new_vertices": sum(1 for v in vmap.values() if v[old_index] == -1)}
        report["sides"][side] = rec
        print("%s joined at %.1fs" % (side, time.time() - t0))

    if report["refusals"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "arm_assemble.REFUSED.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE,
            encoding="utf-8", newline="\n")
        _refuse("; ".join(report["refusals"]))

    bm.normal_update()
    bm.to_mesh(mesh)
    mesh.update()
    bm.free()

    # ---- shape keys: explicit restore ------------------------------------
    old_attr = mesh.attributes.get("af_old_index")
    old_idx = np.empty(len(mesh.vertices), dtype=np.int32)
    old_attr.data.foreach_get("value", old_idx)
    is_old = old_idx >= 0
    if mesh.shape_keys:
        blocks = list(mesh.shape_keys.key_blocks)
        base_pts = np.empty(len(blocks[0].data) * 3, dtype=np.float64)
        blocks[0].data.foreach_get("co", base_pts)
        base_pts = base_pts.reshape(-1, 3)
        now_co = np.array([tuple(v.co) for v in mesh.vertices], dtype=np.float64)
        if float(np.abs(base_pts - now_co).max()) > 1e-9:
            blocks[0].data.foreach_set("co", now_co.reshape(-1))
            base_pts = now_co
        for block, (name, deltas) in zip(blocks[1:], keys):
            if block.name != name:
                _refuse("shape key order changed across the assembly")
            target = base_pts.copy()
            target[is_old] += deltas[old_idx[is_old]]
            block.data.foreach_set("co", target.reshape(-1))
    mesh.update()

    # ---- prove the old body is untouched ---------------------------------
    now_co = np.array([tuple(v.co) for v in mesh.vertices], dtype=np.float64)
    coord_moved = int(np.sum(np.linalg.norm(now_co[is_old] - old_co[old_idx[is_old]], axis=1) > 1e-9))
    weight_changed = 0
    for k in np.where(is_old)[0]:
        row = tuple(sorted((g.group, round(g.weight, 9)) for g in mesh.vertices[k].groups))
        if row != old_rows[int(old_idx[k])]:
            weight_changed += 1
    open_edges = {}
    for p in mesh.polygons:
        for e in p.edge_keys:
            open_edges[e] = open_edges.get(e, 0) + 1
    n_open = sum(1 for c in open_edges.values() if c == 1)
    n_nonmanifold = sum(1 for c in open_edges.values() if c > 2)
    seam_edges_open = 0
    for side in SIDES:
        for seam in SEAMS:
            idx = [int(i) for i in connectors["sides"][side][seam]["vertex_indices"]]
            for k in range(len(idx)):
                e = tuple(sorted((idx[k], idx[(k + 1) % len(idx)])))
                if open_edges.get(e, 0) != 2:
                    seam_edges_open += 1
    report["unchanged"] = {"old_vertices": int(is_old.sum()), "old_vertices_expected": n_old,
                           "old_vertices_moved": coord_moved, "old_weight_rows_changed": weight_changed,
                           "new_vertices": int((~is_old).sum())}
    report["topology"] = {"vertices": len(mesh.vertices), "faces": len(mesh.polygons),
                          "triangles": int(sum(len(p.vertices) - 2 for p in mesh.polygons)),
                          "open_edges": n_open, "non_manifold_edges": n_nonmanifold,
                           "seam_edges_not_two_sided": seam_edges_open}
    if coord_moved or weight_changed or int(is_old.sum()) != n_old:
        report["refusals"].append("the old body changed: %d moved, %d weight rows, %d of %d kept"
                                  % (coord_moved, weight_changed, int(is_old.sum()), n_old))
    if seam_edges_open or n_nonmanifold:
        report["refusals"].append("seams: %d seam edges are not two-sided, %d non-manifold edges"
                                  % (seam_edges_open, n_nonmanifold))
    mesh.attributes.remove(old_attr)

    # ---- the garments as their own objects --------------------------------
    report["garments"] = {}
    for side in SIDES:
        weights_at = baseline_weights(side)
        for which in ("Band", "Cuff"):
            co, polys, uv = part_data["%sRetopo_%s" % (which, side)]
            me = bpy.data.meshes.new("Beeruz_Arm%s_%s" % (which, side))
            gb = bmesh.new()
            g_uv = gb.loops.layers.uv.new("UVMap")
            g_dl = gb.verts.layers.deform.verify()
            gv = [gb.verts.new(c) for c in co]
            for fi, poly in enumerate(polys):
                try:
                    f = gb.faces.new([gv[i] for i in poly])
                except ValueError:
                    continue
                f.smooth = True
                if uv is not None:
                    for lo, t in zip(f.loops, uv[fi]):
                        lo[g_uv].uv = t
            ob = bpy.data.objects.new(me.name, me)
            for g in body.vertex_groups:
                ob.vertex_groups.new(name=g.name)
            gi = {g.name: g.index for g in ob.vertex_groups}
            for v in gb.verts:
                for g, w in weights_at(tuple(v.co)).items():
                    if g in gi:
                        v[g_dl][gi[g]] = w
            gb.to_mesh(me)
            gb.free()
            bpy.context.scene.collection.objects.link(ob)
            ob.parent = arm
            mod = ob.modifiers.new("Armature", "ARMATURE")
            mod.object = arm
            me.materials.append(arms_material)
            report["garments"][ob.name] = {"faces": len(me.polygons), "vertices": len(me.vertices),
                                           "weights": "baseline copied from the removed old arm, nearest vertex"}
    for side in SIDES:
        if removed[side] is not None:
            bpy.data.objects.remove(removed[side], do_unlink=True)

    report["seconds"] = round(time.time() - t0, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    if report["refusals"]:
        (out_dir / "arm_assemble.REFUSED.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE,
            encoding="utf-8", newline="\n")
        _refuse("; ".join(report["refusals"]))
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    report["output"] = stage_report.output_record(out_blend)
    report["stage_report"] = str(stage_report.write_stage_report(
        out_blend, stage=STAGE,
        extra={"schema": SCHEMA, "socket": report["socket"], "retopo": report["retopo"],
               "sides": report["sides"], "unchanged": report["unchanged"], "topology": report["topology"],
               "garments": report["garments"],
               "weights": "BASELINE ONLY: copied from the removed old arm; not authored"}))
    (out_dir / "arm_assemble.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE,
        encoding="utf-8", newline="\n")
    print(json.dumps({"sides": report["sides"], "unchanged": report["unchanged"],
                      "topology": report["topology"]}, indent=1, sort_keys=True, default=float))
    print("<<<ARM_ASSEMBLE_OK>>>")


if __name__ == "__main__":
    main()
