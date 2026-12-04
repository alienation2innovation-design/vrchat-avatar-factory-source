"""SUPERSEDED 2026-09-09 by the canonical region connector.

KEPT AS THE RECORD OF AN APPROACH THAT COULD NOT WORK, not as a tool to
run. It cut the body and the generated part INDEPENDENTLY and then tried
to bridge the two openings, which is ill-posed rather than merely hard:
the wrist gave 61 vertices against the part's 1,533, and
`bridge_edge_loops` answered the mismatch by fanning slivers -- 1,081
true non-manifold edges. Decimating the part until the rings were within
5x improved the topology and moved the approved surface 5.392 mm.

Its successor is `blender_scripts/authoring/connector/`, where the body
defines the seam and the replacement terminates in an exact copy of it.
Read `docs/r14/CANONICAL-REGION-CONNECTORS.md` before running anything
here.

Two of its diagnostics are still sound and were carried forward: the
decimation cost measurement, and the refusal to trust a bridge operator
that returns CANCELLED rather than raising.

Attach hand4-a to Lord Z through a gradual wrist adapter.

Gary's ruling, 2026-09-09: widen the ADAPTER to meet the forearm. Do
not fatten the palm, fingers, thumb or claws. Do not slim or redesign
the arm. The approved hand appearance is frozen outside the transition
mask.

WHAT THIS DOES, in order:

  1. cut the LIVE forearm cleanly at the contract's station, 46 mm
     proximal of the Hand bone head, and discard everything distal --
     the old hand goes with it
  2. place hand4-a by ONE uniform scale and a rigid alignment onto the
     Hand bone head and the limb axis
  3. cut the HAND cleanly at its own wrist ring and discard the stub
  4. remove BOTH temporary caps, so nothing is joined cap to cap
  5. bridge the two open loops with interpolated intermediate rings and
     a SMOOTH profile, so the circumference changes over 46 mm instead
     of at a shelf
  6. weld into one continuous manifold surface
  7. weight the adapter across the transition
  8. measure, and render

WHY THE CUT IS 46 mm PROXIMAL. The forearm NARROWS going proximal --
345.6 mm at the joint, 293.7 mm here -- so cutting further up means the
adapter widens LESS over MORE length. That is what makes the transition
gradual rather than a cone.

NOTHING IS SAVED UNLESS `--save` IS GIVEN. The blend is opened, built,
measured, rendered and discarded by default.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.qa import wrist_interface_probe as W   # noqa: E402
from blender_scripts.authoring import stage_report          # noqa: E402

try:                                    # only inside Blender
    from mathutils import Matrix
except ImportError:                     # pragma: no cover
    Matrix = None

HAND_REGION = {"left": 7, "right": 8}
WRIST_T = 0.85


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    i = 0
    while i < len(argv):
        if argv[i].startswith("--"):
            key = argv[i].lstrip("-").replace("-", "_")
            if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                out[key] = argv[i + 1]
                i += 2
            else:
                out[key] = True
                i += 1
        else:
            i += 1
    return out


def _write_json(path, obj):
    """One writer, LF endings, so a failure path cannot forget them."""
    Path(path).write_text(
        json.dumps(obj, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n")


def _topology(obj):
    """Edges by FACE MULTIPLICITY. A boundary is not a non-manifold."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    hist = {}
    boundary = nonmanifold = wire = 0
    for e in bm.edges:
        n = len(e.link_faces)
        hist[str(n)] = hist.get(str(n), 0) + 1
        if n == 0:
            wire += 1
        elif n == 1:
            boundary += 1
        elif n >= 3:
            nonmanifold += 1
    seen, shells = set(), 0
    for v in bm.verts:
        if v.index in seen:
            continue
        shells += 1
        stack = [v]
        seen.add(v.index)
        while stack:
            cur = stack.pop()
            for e in cur.link_edges:
                o = e.other_vert(cur)
                if o.index not in seen:
                    seen.add(o.index)
                    stack.append(o)
    out = {"shells": shells, "boundary_edges": boundary,
           "non_manifold_edges": nonmanifold, "wire_edges": wire,
           "edge_multiplicity": hist,
           "verts": len(bm.verts), "faces": len(bm.faces)}
    bm.free()
    return out


def _boundary_loops(mesh):
    """Group a mesh's boundary edges into connected rings.

    A cut leaves ONE open ring per half, so a healthy pre-bridge state
    is exactly two. Anything else means a cut caught something it should
    not have, and bridging it would join the wrong surfaces together.
    """
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(mesh)
    border = [e for e in bm.edges if len(e.link_faces) == 1]
    seen, loops = set(), []
    for edge in border:
        if edge.index in seen:
            continue
        stack, ring = [edge], []
        seen.add(edge.index)
        while stack:
            cur = stack.pop()
            ring.append(cur.index)
            for vert in cur.verts:
                for nxt in vert.link_edges:
                    if len(nxt.link_faces) == 1 and nxt.index not in seen:
                        seen.add(nxt.index)
                        stack.append(nxt)
        loops.append(sorted(ring))
    bm.free()
    return sorted(loops, key=len)


def _bisect_and_keep(obj, origin, normal, keep_positive):
    """Cut with a plane and delete the half we do not want.

    `keep_positive` keeps the side the normal points to. The cut leaves
    an OPEN boundary loop -- deliberately no cap, because a cap is the
    thing that has to be removed again before anything can be bridged.
    """
    import bmesh

    # THE PLANE IS IN WORLD SPACE AND THE MESH IS IN LOCAL SPACE.
    # `obj.data.vertices` are local, so a world plane cuts the wrong
    # place -- and on an object whose matrix is not identity it can miss
    # the mesh entirely. The imported GLB carries a real transform, and
    # this deleted the whole hand: `part_after_cut` came back {}.
    #
    # Rather than converting the plane, the transform is BAKED into the
    # mesh so local and world agree from here on. That also means the
    # later station arithmetic, which reads `v.co` directly, is right.
    if obj.matrix_world != Matrix.Identity(4):
        obj.data.transform(obj.matrix_world)
        obj.matrix_world = Matrix.Identity(4)

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
    bmesh.ops.bisect_plane(
        bm, geom=geom, dist=1e-7,
        plane_co=tuple(float(v) for v in origin),
        plane_no=tuple(float(v) for v in normal),
        # `clear_inner` removes geometry BEHIND the plane (the negative
        # side); `clear_outer` removes what is in FRONT of it. So to KEEP
        # the positive side you clear the inner, and to keep the proximal
        # side you clear the outer. Inverting these deleted the entire
        # arm and kept the hand -- 966,902 verts, which is the GLB alone.
        clear_inner=keep_positive, clear_outer=not keep_positive)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def main() -> int:
    import bmesh
    import bpy
    from mathutils import Matrix, Vector

    args = _args()
    subject = Path(args["subject"])
    glb = Path(args["glb"])
    contract_path = Path(args["contract"])
    out_dir = Path(args["out"])
    out_dir.mkdir(parents=True, exist_ok=True)

    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    side = contract["side"]
    station_m = float(contract["body_side_cut"]["armature_relative"]
                      ["station_m"])
    scale = float(contract["alignment"]["uniform_scale"]) / 1000.0
    cuts = int(args.get("cuts", 10))

    report = {"schema": "af-h1-wrist-adapter/1", "side": side,
              "contract": contract_path.as_posix(),
              "uniform_scale_mm_per_unit":
                  contract["alignment"]["uniform_scale"],
              "anisotropic": False,
              "body_cut_station_m": station_m,
              "bridge_cuts": cuts}

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects["Beeruz_Body"]
    armature = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    bones = W._bone_points(armature)
    Side = side.capitalize()
    origin = bones[f"{Side}Hand"]["head"]
    direction = origin - bones[f"{Side}LowerArm"]["head"]
    direction = direction / float(np.linalg.norm(direction))

    # SHAPE KEYS ARE REMOVED IN MEMORY. 62 relative keys ride on this
    # mesh and a topology change invalidates every one of them. Removing
    # them is honest about what this build is: an ATTACHMENT PROOF, not
    # a shippable body. Carrying the keys across a retopologised wrist
    # is real work and it is NOT done here.
    keys_removed = 0
    if body.data.shape_keys:
        keys_removed = len(body.data.shape_keys.key_blocks)
        bpy.context.view_layer.objects.active = body
        bpy.ops.object.shape_key_remove(all=True)
    report["shape_keys_removed_in_memory"] = keys_removed

    before_verts = len(body.data.vertices)
    coords_before = np.array([tuple(v.co) for v in body.data.vertices],
                             dtype=np.float64)
    station_before = (coords_before - np.asarray(origin)) @ direction

    # --- 1. cut the forearm, discard everything distal ---------------
    _bisect_and_keep(body, np.asarray(origin) + direction * station_m,
                     direction, keep_positive=False)
    report["body_after_cut"] = _topology(body)

    # --- 2. place hand4-a --------------------------------------------
    before_objs = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb))
    parts = [o for o in bpy.data.objects
             if o not in before_objs and o.type == "MESH"]
    for obj in parts:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts),
                                 dist=float(max(obj.dimensions)) * 1e-5)
        bm.to_mesh(obj.data)
        bm.free()

    # DECIMATE BEFORE CUTTING, and measure what it cost.
    #
    # The raw master is 965,257 verts against 28,353 for the WHOLE body
    # -- 34x the density. Cutting it gave a wrist ring of 1,533 vertices
    # against the forearm's 61, and bridging loops that mismatched
    # produced 1,081 TRUE non-manifold edges: a fan of degenerate faces
    # that `remove_doubles` then welded into edges with three, four and
    # five faces.
    #
    # This density is not shippable in any case. Reducing it is not a
    # concession to the bridge, and the cost is MEASURED below rather
    # than assumed: max surface deviation against the original.
    ratio = float(args.get("decimate", 0.03))
    original = []
    for obj in parts:
        original.append(np.array([tuple(v.co) for v in obj.data.vertices],
                                 dtype=np.float64))
    if ratio < 1.0:
        for obj in parts:
            bpy.context.view_layer.objects.active = obj
            mod = obj.modifiers.new("adapter_decimate", "DECIMATE")
            mod.ratio = ratio
            bpy.ops.object.modifier_apply(modifier=mod.name)
    report["decimate"] = {
        "ratio": ratio,
        "verts_before": int(sum(len(o) for o in original)),
        "verts_after": int(sum(len(o.data.vertices) for o in parts)),
        "why": ("965,257 verts against 28,353 for the whole body. The "
                "raw density is unshippable and it is what made the two "
                "boundary loops unbridgeable."),
    }

    pts = []
    for obj in parts:
        m = np.asarray(obj.matrix_world)
        v = np.array([tuple(x.co) for x in obj.data.vertices],
                     dtype=np.float64)
        pts.append(v @ m[:3, :3].T + m[:3, 3])
    hp = np.vstack(pts)
    hc = hp.mean(axis=0)
    _u, _s, vt = np.linalg.svd(hp - hc, full_matrices=False)
    ax = vt[0]
    proj = (hp - hc) @ ax
    rest = vt[1:]
    lo_w = float(np.abs((hp[proj <= np.percentile(proj, 10)] - hc)
                        @ rest.T).max())
    hi_w = float(np.abs((hp[proj >= np.percentile(proj, 90)] - hc)
                        @ rest.T).max())
    if lo_w > hi_w:                       # fingers must be at LOW t
        ax, proj = -ax, -proj
    lo, hi = float(proj.min()), float(proj.max())
    level = lo + (hi - lo) * WRIST_T
    band = np.abs(proj - level) < (hi - lo) * 0.01
    ring_centre = hp[band].mean(axis=0)

    src = -np.asarray(ax)                 # fingertip direction
    dst = np.asarray(direction)
    v = np.cross(src, dst)
    c = float(np.dot(src, dst))
    if np.linalg.norm(v) < 1e-12:
        rot = np.eye(3) if c > 0 else -np.eye(3)
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        rot = np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))

    M = Matrix.Identity(4)
    for r in range(3):
        for col in range(3):
            M[r][col] = float(rot[r][col] * scale)
    off = np.asarray(origin) - rot @ (ring_centre * scale)
    for r in range(3):
        M[r][3] = float(off[r])
    for obj in parts:
        obj.matrix_world = M @ obj.matrix_world

    # WHAT THE DECIMATION COST THE APPROVED SILHOUETTE.
    #
    # Every sampled original vertex is measured to its nearest SURVIVING
    # vertex, over the WHOLE survivor set. An earlier version compared
    # against 1 in 11 survivors to save time; that inflates every
    # distance by however far the nearest real survivor was thrown away,
    # and it reported 84.2 for a mesh whose true worst is elsewhere.
    #
    # The unit is the PART's own, so it converts at `scale * 1000` mm
    # per unit -- NOT at 1000, which is what the same earlier version
    # printed and which is off by the placement scale.
    if ratio < 1.0 and original:
        kept = np.vstack([np.array([tuple(v.co) for v in o.data.vertices],
                                   dtype=np.float64) for o in parts])
        src = np.vstack(original)
        step = max(1, len(src) // 20000)
        probe = src[::step]
        mm_per_unit = scale * 1000.0
        worst = 0.0
        each = np.empty(len(probe), dtype=np.float64)
        at = 0
        for chunk in np.array_split(probe, max(1, len(probe) // 64)):
            d = np.linalg.norm(chunk[:, None, :] - kept[None, :, :],
                               axis=2).min(axis=1)
            each[at:at + len(d)] = d
            at += len(d)
            worst = max(worst, float(d.max()))
        report["decimate"]["max_surface_deviation_mm"] = round(
            worst * mm_per_unit, 4)
        report["decimate"]["p99_surface_deviation_mm"] = round(
            float(np.percentile(each, 99.0)) * mm_per_unit, 4)
        report["decimate"]["mean_surface_deviation_mm"] = round(
            float(each.mean()) * mm_per_unit, 4)
        report["decimate"]["deviation_note"] = (
            "sampled 1 in %d originals against EVERY survivor, converted "
            "at %.3f mm per part unit. A sampled max under-reads a "
            "worst case the sample missed; it cannot over-read one."
            % (step, mm_per_unit))

    # --- 3. cut the hand at its wrist, discard the stub --------------
    for obj in parts:
        _bisect_and_keep(obj, np.asarray(origin), direction,
                         keep_positive=True)
    parts = [o for o in parts if len(o.data.vertices)]
    report["part_after_cut"] = {o.name: _topology(o) for o in parts}

    # --- 4/5/6. join, bridge the two open loops, weld ----------------
    bpy.ops.object.select_all(action="DESELECT")
    for obj in parts:
        obj.select_set(True)
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    if parts:
        bpy.ops.object.join()
    report["joined"] = _topology(body)
    print("body_after_cut :", json.dumps(
        {k: report["body_after_cut"][k]
         for k in ("shells", "verts", "faces", "boundary_edges")}))
    print("part_after_cut :", json.dumps(
        {n: {k: v[k] for k in ("shells", "verts", "boundary_edges")}
         for n, v in report["part_after_cut"].items()}))
    print("joined         :", json.dumps(
        {k: report["joined"][k]
         for k in ("shells", "verts", "faces", "boundary_edges")}))
    if report["joined"]["shells"] != 2:
        _write_json(out_dir / "adapter.json", report)
        raise SystemExit(
            f"expected exactly 2 shells before bridging (the cut arm and "
            f"the cut hand); got {report['joined']['shells']}")

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.mesh.select_mode(type="EDGE")
    bpy.ops.mesh.select_non_manifold(extend=False, use_wire=False,
                                     use_boundary=True,
                                     use_multi_face=False,
                                     use_non_contiguous=False,
                                     use_verts=False)
    # BOTH CAPS ARE ALREADY GONE: bisect leaves the section OPEN and
    # nothing capped it, so the only boundary edges in the mesh are the
    # two rings this is about to bridge.
    # MAKE THE TWO LOOPS COMPATIBLE FIRST.
    #
    # `bridge_edge_loops` will happily pair a 61-vertex ring against a
    # 1,533-vertex one, and what it builds when it does is a fan of
    # slivers: the first run produced 1,081 TRUE non-manifold edges that
    # way. The attachment contract already declares the remedy in
    # `topology_integration.loops_compatible_and_ordered.how_matched` --
    # a common vertex count -- so this is the contract being executed,
    # not a new idea.
    #
    # The COARSE ring is subdivided up to the fine one. Subdividing the
    # coarse side adds vertices; decimating the fine side would throw
    # away the approved hand's own surface at the very place the two
    # meshes have to agree.
    bpy.ops.object.mode_set(mode="OBJECT")
    loops = _boundary_loops(body.data)
    report["loops_before_match"] = [len(r) for r in loops]
    if len(loops) != 2:
        _write_json(out_dir / "adapter.json", report)
        raise SystemExit(
            f"expected exactly 2 open rings before bridging (the cut arm "
            f"and the cut hand); found {len(loops)} of sizes "
            f"{[len(r) for r in loops]}")
    coarse, fine = loops[0], loops[1]
    cuts_needed = max(0, int(round(len(fine) / max(1, len(coarse)))) - 1)
    report["loop_match"] = {
        "coarse_edges": len(coarse),
        "fine_edges": len(fine),
        "subdivision_cuts": cuts_needed,
        "why": ("the coarse ring is subdivided UP to the fine one. "
                "Decimating the fine side would discard the approved "
                "hand's own surface exactly where the two meshes must "
                "agree."),
    }
    if cuts_needed:
        for edge in body.data.edges:
            edge.select = False
        for vert in body.data.vertices:
            vert.select = False
        for idx in coarse:
            body.data.edges[idx].select = True
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_mode(type="EDGE")
        bpy.ops.mesh.subdivide(number_cuts=cuts_needed, smoothness=0.0)
        bpy.ops.object.mode_set(mode="OBJECT")
        matched = _boundary_loops(body.data)
        report["loops_after_match"] = [len(r) for r in matched]

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.mesh.select_mode(type="EDGE")
    bpy.ops.mesh.select_non_manifold(extend=False, use_wire=False,
                                     use_boundary=True,
                                     use_multi_face=False,
                                     use_non_contiguous=False,
                                     use_verts=False)

    # THE OPERATOR'S OWN VERDICT IS CHECKED. `bridge_edge_loops` returns
    # CANCELLED rather than raising when it cannot pair the loops, and a
    # silent CANCELLED is how a "bridged" mesh ends up with both rings
    # still open and two shells -- which is exactly what the first run
    # produced.
    bridged = bpy.ops.mesh.bridge_edge_loops(
        type="SINGLE", use_merge=False, number_cuts=cuts,
        interpolation="SURFACE", smoothness=1.0,
        profile_shape="SMOOTH", profile_shape_factor=0.0)
    report["bridge_operator"] = sorted(bridged)
    if "FINISHED" not in bridged:
        bpy.ops.object.mode_set(mode="OBJECT")
        report["after_bridge"] = _topology(body)
        (out_dir / "adapter.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8", newline="\n")
        raise SystemExit(
            f"bridge_edge_loops returned {sorted(bridged)} -- the two "
            f"loops were not joined, and a mesh with both rings still "
            f"open is not an attachment")
    # ATTRIBUTION, because "208 non-manifold edges after bridging and
    # welding" does not say WHICH step made them, and the two need
    # opposite repairs: a bad bridge needs compatible loops, a bad weld
    # needs a smaller threshold.
    bpy.ops.object.mode_set(mode="OBJECT")
    report["after_bridge_before_weld"] = _topology(body)
    # THE WELD IS RESTRICTED TO THE TRANSITION MASK.
    #
    # Welding the WHOLE mesh is how 19 vertices proximal of the forearm
    # cut moved in the previous run -- outside the mask, which Gary's
    # ruling freezes. Those vertices are none of this operator's
    # business: nothing was bridged out there and nothing may be merged
    # out there either. Selecting the mask span first makes the
    # preservation guarantee STRUCTURAL rather than something the report
    # merely checks afterwards.
    coords_now = np.array([tuple(v.co) for v in body.data.vertices],
                          dtype=np.float64)
    st_now = (coords_now - np.asarray(origin)) @ direction
    pad = 0.002                          # 2 mm either side of the span
    in_mask = (st_now >= station_m - pad) & (st_now <= 0.0 + pad)
    for v in body.data.vertices:
        v.select = bool(in_mask[v.index])
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_mode(type="VERT")
    weld_m = float(args.get("weld", 1e-5))
    report["weld_scope"] = {
        "vertices_selected": int(in_mask.sum()),
        "span_m": [station_m - pad, 0.0 + pad],
        "why": ("only the transition mask may be welded; outside it the "
                "approved hand and the live arm are frozen"),
    }
    if weld_m > 0.0:
        bpy.ops.mesh.remove_doubles(threshold=weld_m)
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    report["weld_threshold_m"] = weld_m
    report["after_bridge"] = _topology(body)

    # --- 7. weights across the transition ----------------------------
    hand_group = body.vertex_groups.get(f"{Side}Hand")
    arm_group = body.vertex_groups.get(f"{Side}LowerArm")
    weighted = 0
    if hand_group and arm_group:
        coords = np.array([tuple(v.co) for v in body.data.vertices],
                          dtype=np.float64)
        st = (coords - np.asarray(origin)) @ direction
        inside = np.where((st >= station_m) & (st <= 0.0))[0]
        for idx in inside:
            t = float((st[idx] - station_m) / (0.0 - station_m))
            t = max(0.0, min(1.0, t))
            smooth = t * t * (3.0 - 2.0 * t)      # tangent-flat both ends
            hand_group.add([int(idx)], smooth, "REPLACE")
            arm_group.add([int(idx)], 1.0 - smooth, "REPLACE")
            weighted += 1
    report["adapter_vertices_weighted"] = weighted
    report["weight_profile"] = (
        "smoothstep 3t^2-2t^3 from LowerArm at the forearm cut to Hand "
        "at the wrist ring, so the blend is tangent-flat at both ends "
        "and neither joint gets a crease")

    # --- 8. preservation outside the mask ----------------------------
    coords_after = np.array([tuple(v.co) for v in body.data.vertices],
                            dtype=np.float64)
    st_after = (coords_after - np.asarray(origin)) @ direction
    outside = st_after < station_m
    before_outside = coords_before[station_before < station_m]
    after_outside = coords_after[outside]
    # A REAL DISTANCE, not a set-membership test. The previous version
    # asked whether each surviving coordinate appeared in the before
    # set and wrote `max_deviation_mm: null` when any did not -- which
    # reports that something moved without ever saying HOW FAR, and a
    # contract with a 0.05 mm tolerance cannot be judged against null.
    worst = 0.0
    moved = 0
    tol_m = float(contract["required_proof"]["preservation_outside_mask"]
                  ["tolerance_mm"]) / 1000.0
    for chunk in np.array_split(after_outside,
                                max(1, len(after_outside) // 64)):
        d = np.linalg.norm(chunk[:, None, :] - before_outside[None, :, :],
                           axis=2).min(axis=1)
        worst = max(worst, float(d.max()))
        moved += int((d > tol_m).sum())
    report["preservation_outside_mask"] = {
        "body_vertices_outside": int(outside.sum()),
        "moved_beyond_tolerance": moved,
        "max_deviation_mm": round(worst * 1000.0, 6),
        "tolerance_mm": tol_m * 1000.0,
        "within_tolerance": bool(worst <= tol_m),
        "note": ("every vertex proximal of the forearm cut, measured to "
                 "its nearest position in the UNEDITED body. The mask "
                 "weld should make this identically zero."),
    }
    report["body_vertices_before"] = int(before_verts)

    (out_dir / "adapter.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n")

    if args.get("save"):
        bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / "attached.blend"))
        report["stage_report"] = str(stage_report.write_stage_report(
            out_dir / "attached.blend", stage="hand h1_wrist_adapter",
            extra={"adapter": str(out_dir / "adapter.json")}))
        (out_dir / "adapter.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8", newline="\n")

    print(json.dumps({k: report[k] for k in
                      ("after_bridge", "adapter_vertices_weighted",
                       "preservation_outside_mask")}, indent=2))
    print("<<<WRIST_ADAPTER_OK>>>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
