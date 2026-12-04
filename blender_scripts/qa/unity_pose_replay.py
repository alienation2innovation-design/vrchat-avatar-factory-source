"""REPLAY Unity's actual poses on the exact Blender candidate. READ ONLY.

Codex (2026-09-27): "Replay the actual Unity joint transforms in Blender for
the failing gestures. Similar summed curl angles are not pose equivalence."
The motion probe (hand-plan-4) writes `<report>-pose-transforms.json`: the
WORLD position and rotation of every skinned bone, at rest and after every
sweep step and every refined pinch start. This poses the candidate the way
Unity did and measures what Blender's own skinning then shows.

THE MAPPING IS MEASURED, never assumed. Unity is left-handed Y-up, Blender
right-handed Z-up, and the FBX importer may have scaled and moved the root.
The Unity REST bone positions are fitted to the Blender rest bone heads
over all 48 signed axis permutations with a uniform scale and a translation;
the one with the least residual is used and its residual (mm) reported --
the replay refuses above 1 mm. A world rotation delta D (posed * rest^-1)
maps as P D P^T, which is a proper rotation whichever handedness P has.

POSING: bone by bone, parents first, the Blender pose bone's armature-space
matrix is set so its head sits at the mapped Unity position and its world
rotation is the mapped delta applied to the Blender rest rotation. Every
posed head is then re-read and compared with Unity's (mm) -- the replay is
only as good as that residual, and it is reported per pose.

MEASURED on the evaluated (skinned) mesh, per side:
  * WRIST SEAM GIRTH: slices of the forearm/hand along the LowerArm->Hand
    axis, membership fixed at rest; each slice's girth is its vertices' mean
    distance to their own centroid (rigid motion leaves it 1.000); the
    minimum posed/rest ratio and where;
  * HAND and ELBOW SELF-INTERSECTION: pairs of faces sharing no vertex that
    cross, each labelled by the dominant bone of its vertices, reported as
    region pairs with the total LENGTH of their intersection curves (mm) --
    a length, not a penetration depth;
  * STRETCH: edges longer than 3x rest are counted as stretched, which is
    what the arm board calls "torn"; skinning keeps connectivity, so no edge
    can open, and none is reported as an opening.
RENDERED (optional): each side's hand/forearm close-up and the full
character, clay and textured, under the review light (+1.5 EV, key/fill/rim,
mid-grey world). Materials are the candidate's own.

    blender -b --factory-startup --python blender_scripts/qa/unity_pose_replay.py -- \
        --blend <candidate.blend> --transforms <...-pose-transforms.json> --out <dir> \
        [--poses rest,arm.pronation,...,pinch:Left:0] [--render 1] [--res 1100]
        [--census <anatomy contract.json> [--census-stations 11]]
        [--rest-reference unity.rest] [--bones 1] [--frame arm]

REST REFERENCE (`--rest-reference <pose>`): a PREDICTION, labelled as one.
By default each bone's deformation is its Unity world rotation relative to
the dump's `rest` row, which is the bind the skin was weighted in. Unity's
humanoid infers twist frames from joint positions, so a Get/SetHumanPose
round trip (`unity.rest`) can return the bind with its limb bones ROLLED
about their own axes. Naming `unity.rest` here measures the skin as if the
bind's bones had been re-rolled to Unity's canonical frames -- a rig-only
change that leaves the rest surface identical. The report records the
reference; nothing it measures this way is a Unity measurement.

SECTION CENSUS (`--census`): per pose, the TRUE plane-cut sections of every
limb segment (`factory.limbs.sections`: width along the flexion axis, depth,
area, perimeter, validity with reasons) on the posed surface, framed by the
POSED bones, and their ratios to the replayed rest. MEMBERSHIP IS FIXED AT
REST: each side is cut on the faces whose every vertex's dominant bone, at
rest, belongs to that side's arm chain (shoulder, arm, hand, digits,
helpers), so a bent arm never picks up the torso and a moved vertex never
changes region.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

FIT_LIMIT_MM = 1.0
#: every deforming twist helper the influence replay measures: an aim helper
#: `Z<Bone>Twist` and a forearm chain node `Z<Bone>Twist<i>` (never an up
#: object `Z<Bone>TwistUp`)
HELPER_BONE_RE = re.compile(r"Z[A-Za-z]+Twist[0-9]*")
SLICE_MM = 4.0
STRETCH_RATIO = 3.0


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def quat_to_mat(q):
    x, y, z, w = q
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def fit_mapping(unity_pts, blender_pts):
    """(P, s, t, residuals_mm): blender ~= s * P @ unity + t over every signed
    axis permutation; least squares for s and t per candidate."""
    U = np.asarray(unity_pts, dtype=np.float64)
    B = np.asarray(blender_pts, dtype=np.float64)
    best = None
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            P = np.zeros((3, 3))
            for r, c in enumerate(perm):
                P[r, c] = signs[r]
            V = U @ P.T
            vc, bc = V - V.mean(0), B - B.mean(0)
            s = float((vc * bc).sum() / max((vc * vc).sum(), 1e-18))
            if s <= 0:
                continue
            t = B.mean(0) - s * V.mean(0)
            res = np.linalg.norm(s * V + t - B, axis=1) * 1000.0
            if best is None or res.max() < best[3].max():
                best = (P, s, t, res)
    return best


def slice_girths(points, members):
    out = []
    for m in members:
        if len(m) < 6:
            out.append(np.nan)
            continue
        q = points[m]
        out.append(float(np.linalg.norm(q - q.mean(0), axis=1).mean()))
    return np.array(out)


def main() -> int:
    import bpy
    from mathutils import Matrix, Vector
    from mathutils.bvhtree import BVHTree
    from blender_scripts.qa import elbow_cause_probe as ECP

    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}
    blend, tfile, out = Path(a["blend"]).resolve(), Path(a["transforms"]).resolve(), Path(a["out"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    doc = json.loads(tfile.read_text(encoding="utf-8"))
    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
    body = bpy.data.objects[a.get("mesh", "Beeruz_Body")]
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    A = np.array(arm.matrix_world)
    Ainv = np.linalg.inv(A)
    names = [b["name"] for b in doc["bones"]]
    rows_by_pose = []
    for p in doc["poses"]:
        label = p.get("sweep") or p.get("source")
        if p.get("source") == "pinch.refined_start":
            label = "pinch:%s:%s" % (p.get("side"), p.get("start"))
        rows_by_pose.append((label, np.asarray(p["transforms"], dtype=np.float64)))
    rest_rows = dict(rows_by_pose)["rest"]
    present = [i for i, n in enumerate(names) if n in arm.data.bones]
    report = {"schema": "af-unity-pose-replay/1",
              "blend": {"path": blend.as_posix(), "sha256": _sha(blend)},
              "transforms": {"path": tfile.as_posix(), "sha256": _sha(tfile),
                             "probe_version": doc.get("probe_version")},
              "bones_mapped": len(present), "bones_in_dump": len(names), "poses": {}, "refusals": []}

    # --- the mapping ------------------------------------------------------------
    b_rest = np.array([(A @ np.append(np.array(arm.data.bones[names[i]].head_local), 1.0))[:3] for i in present])
    P, s, t, res = fit_mapping(rest_rows[present, :3], b_rest)
    report["mapping"] = {"P": P.tolist(), "scale": s, "translation_m": t.tolist(),
                         "rest_residual_mm": {"max": round(float(res.max()), 4), "p95": round(float(np.percentile(res, 95)), 4)},
                         "handedness_flip": bool(np.linalg.det(P) < 0)}
    if res.max() > FIT_LIMIT_MM:
        report["refusals"].append("rest mapping residual %.3f mm > %.1f mm: Unity's rest is not this rig's rest"
                                  % (res.max(), FIT_LIMIT_MM))
        (out / "replay.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        print("REFUSED", report["refusals"])
        return 1
    ref_label = a.get("rest_reference", "rest")
    ref_rows = dict(rows_by_pose).get(ref_label)
    if ref_rows is None:
        raise SystemExit("--rest-reference %r is not a pose in the dump" % ref_label)
    report["rest_reference"] = {"pose": ref_label,
                                "kind": "measured bind" if ref_label == "rest" else
                                "PREDICTION: bind re-rolled to this pose's bone rotations"}
    rest_rot = {names[i]: quat_to_mat(ref_rows[i, 3:]) for i in present}
    b_rest_rot = {names[i]: (A[:3, :3] @ np.array(arm.data.bones[names[i]].matrix_local)[:3, :3]) for i in present}
    # hierarchy order, parents first
    order = []
    def visit(b):
        order.append(b.name)
        for c in b.children:
            visit(c)
    for b in arm.data.bones:
        if b.parent is None:
            visit(b)
    idx = {n: i for i, n in enumerate(names)}

    def apply_pose(rows):
        for pb in arm.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        bpy.context.view_layer.update()
        for name in order:
            i = idx.get(name)
            if i is None or name not in arm.pose.bones:
                continue
            D = P @ (quat_to_mat(rows[i, 3:]) @ rest_rot[name].T) @ P.T
            Rw = D @ b_rest_rot[name]
            # keep the rest bone scale (matrix_local may carry none; normalise columns)
            Rw = Rw / np.linalg.norm(Rw, axis=0)
            head = s * (P @ rows[i, :3]) + t
            Wm = np.eye(4)
            Wm[:3, :3] = Rw
            Wm[:3, 3] = head
            arm.pose.bones[name].matrix = Matrix((Ainv @ Wm).tolist())
            bpy.context.view_layer.update()
        heads = np.array([np.array(arm.matrix_world @ arm.pose.bones[names[i]].head) for i in present])
        want = np.array([s * (P @ rows[i, :3]) + t for i in present])
        return np.linalg.norm(heads - want, axis=1) * 1000.0

    # --- regions and rest measures -------------------------------------------------
    me = body.data
    gname = {g.index: g.name for g in body.vertex_groups}
    dom = []
    for v in me.vertices:
        g = max(v.groups, key=lambda x: x.weight) if v.groups else None
        dom.append(gname[g.group] if g is not None else "")
    dom = np.array(dom)
    Mw = np.array(body.matrix_world)
    rest_pts = np.array([np.array(v.co) for v in me.vertices]) @ Mw[:3, :3].T + Mw[:3, 3]
    polys = [tuple(p.vertices) for p in me.polygons]
    edges = np.array([e.vertices[:] for e in me.edges])
    rest_len = np.linalg.norm(rest_pts[edges[:, 0]] - rest_pts[edges[:, 1]], axis=1)
    bone_head = lambda n: (A @ np.append(np.array(arm.data.bones[n].head_local), 1.0))[:3]   # noqa: E731
    side_setup = {}
    for side in ("Left", "Right"):
        if side + "Hand" not in arm.data.bones:
            continue
        h, la = bone_head(side + "Hand"), bone_head(side + "LowerArm")
        ax = (h - la) / np.linalg.norm(h - la)
        st = (rest_pts - h) @ ax * 1000.0
        rad = np.linalg.norm((rest_pts - h) - np.outer(st / 1000.0, ax), axis=1) * 1000.0
        hand_words = (side + "Hand", side + "Thumb", side + "Index", side + "Middle", side + "Ring", side + "Little")
        in_hand = np.array([d.startswith(hand_words) for d in dom])
        in_fore = np.array([d.startswith(side + "LowerArm") for d in dom])
        stations = np.arange(-90.0, 30.0, SLICE_MM)
        members = [np.where((st >= s0) & (st < s0 + SLICE_MM) & (rad < 70.0) & (in_hand | in_fore))[0]
                   for s0 in stations]
        hand_faces = [k for k, f in enumerate(polys) if all(in_hand[v] or (in_fore[v] and st[v] > -80) for v in f)]
        e_head = bone_head(side + "LowerArm")
        near_elbow = np.linalg.norm(rest_pts - e_head, axis=1) * 1000.0 < 90.0
        elbow_faces = [k for k, f in enumerate(polys) if all(near_elbow[v] for v in f)]
        side_setup[side] = {"members": members, "stations": stations, "rest_girth": slice_girths(rest_pts, members),
                            "hand_faces": hand_faces, "elbow_faces": elbow_faces,
                            "edges": np.where(in_hand[edges[:, 0]] | in_fore[edges[:, 0]])[0]}

    def intersections(P_, faces, covered=None):
        """(total mm, by region[, covered mm]): `covered(point)` says whether a
        crossing's midpoint lies under a garment -- covered crossings are
        reported apart from the visible ones, never dropped."""
        sub = [polys[k] for k in faces]
        tree = BVHTree.FromPolygons([tuple(q) for q in P_], sub, all_triangles=False)
        by = {}
        total = 0.0
        hidden = 0.0
        for x, y in tree.overlap(tree):
            if x >= y or set(sub[x]) & set(sub[y]):
                continue
            L = ECP.tri_tri_segment(P_[list(sub[x][:3])], P_[list(sub[y][:3])]) * 1000.0
            if L <= 0.0:
                continue
            rx = max(set(dom[list(sub[x])]), key=list(dom[list(sub[x])]).count)
            ry = max(set(dom[list(sub[y])]), key=list(dom[list(sub[y])]).count)
            key = "|".join(sorted((rx, ry)))
            by[key] = round(by.get(key, 0.0) + L, 2)
            total += L
            if covered is not None:
                mid = (P_[list(sub[x])].mean(axis=0) + P_[list(sub[y])].mean(axis=0)) / 2.0
                if covered(mid):
                    hidden += L
        if covered is None:
            return round(total, 2), dict(sorted(by.items(), key=lambda kv: -kv[1])[:8])
        return round(total, 2), dict(sorted(by.items(), key=lambda kv: -kv[1])[:8]), round(hidden, 2)

    wanted = a.get("poses")
    wanted = wanted.split(",") if wanted else [lbl for lbl, _ in rows_by_pose]
    lookup = dict(rows_by_pose)
    render = a.get("render", "0") == "1"
    if render:
        scene = bpy.context.scene
        res_px = int(a.get("res", 1100))
        scene.render.resolution_x = scene.render.resolution_y = res_px
        eng = {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.exposure = 1.5
        world = scene.world or bpy.data.worlds.new("w")
        scene.world = world
        world.use_nodes = True
        world.node_tree.nodes["Background"].inputs[0].default_value = (0.22, 0.22, 0.24, 1.0)
        world.node_tree.nodes["Background"].inputs[1].default_value = 0.6
        for o in bpy.data.objects:
            if o.type == "ARMATURE":
                o.hide_render = True
        for nm, loc, en in (("key", (1.5, -2.5, 2.8), 4.0), ("fill", (-2.5, -1.5, 1.6), 1.6), ("rim", (0.0, 3.0, 2.5), 2.5)):
            ld = bpy.data.lights.new("rp_" + nm, "SUN")
            ld.energy = en
            lo = bpy.data.objects.new("rp_" + nm, ld)
            lo.location = loc
            lo.rotation_euler = (Vector((0, 0, 1.0)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
            scene.collection.objects.link(lo)
        cam_data = bpy.data.cameras.new("rp_cam")
        cam_data.type = "ORTHO"
        cam = bpy.data.objects.new("rp_cam", cam_data)
        scene.collection.objects.link(cam)
        scene.camera = cam

        rods = []

        def bone_rods():
            """BONE OVERLAY (`--bones 1`): a thin rod per arm-chain bone and per
            helper at its POSED head->tail, humanoid chain orange, helpers
            cyan, rendered only in the `bones` treatment (x-ray body)."""
            for o in rods:
                bpy.data.objects.remove(o, do_unlink=True)
            rods.clear()
            Aw = arm.matrix_world
            for pb in arm.pose.bones:
                n = pb.name
                helper = n.startswith("Z") and "Twist" in n
                if not (helper or any(n.startswith(sd + k) for sd in ("Left", "Right")
                                      for k in ("Shoulder", "UpperArm", "LowerArm", "Hand", "Thumb", "Index",
                                                "Middle", "Ring", "Little"))):
                    continue
                h, t = Aw @ pb.head, Aw @ pb.tail
                d = t - h
                if d.length < 1e-6:
                    continue
                bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.006 if not helper else 0.009,
                                                    depth=d.length, location=(h + t) / 2)
                o = bpy.context.active_object
                o.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
                o.color = (0.1, 0.9, 1.0, 1.0) if helper else (1.0, 0.55, 0.05, 1.0)
                o.hide_render = True
                o.name = "_rod_" + n
                rods.append(o)

        def shoot(name, target, direction, span, treatment):
            for o in rods:
                o.hide_render = treatment != "bones"
            scene.display.shading.show_xray = treatment == "bones"
            if treatment == "bones":
                scene.render.engine = "BLENDER_WORKBENCH"
                scene.display.shading.light = "STUDIO"
                scene.display.shading.color_type = "OBJECT"
                scene.display.shading.xray_alpha = 0.3
                scene.view_settings.exposure = 0.0
                for o in bpy.data.objects:
                    if o.type == "MESH" and not o.name.startswith("_rod_"):
                        o.color = (0.75, 0.75, 0.75, 1.0)
            elif treatment == "clay":
                scene.render.engine = "BLENDER_WORKBENCH"
                scene.display.shading.light = "STUDIO"
                scene.display.shading.color_type = "SINGLE"
                scene.display.shading.single_color = (0.72, 0.72, 0.72)
                scene.view_settings.exposure = 0.0
            else:
                scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in eng else "BLENDER_EEVEE"
                scene.view_settings.exposure = 1.5
            tv, dv = Vector(target), Vector(direction).normalized()
            cam.location = tv + dv * 5.0
            cam.rotation_euler = (tv - cam.location).to_track_quat("-Z", "Y").to_euler()
            cam_data.ortho_scale = span
            path = out / ("%s_%s.png" % (name, treatment))
            scene.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
            return path.as_posix()

    census_setup = None
    if a.get("census"):
        from factory.limbs import anatomy as LA, sections as LS
        from blender_scripts.qa import limb_section_census as LSC
        contract = json.loads(Path(a["census"]).read_text(encoding="utf-8"))
        n_st = int(a.get("census_stations", 11))
        stations = [(k + 1) / (n_st + 1) for k in range(n_st)]
        tris = []
        for poly in polys:
            for k in range(1, len(poly) - 1):
                tris.append((poly[0], poly[k], poly[k + 1]))
        tris = np.array(tris, dtype=np.int64)
        legs = ("UpperLeg", "LowerLeg", "Foot", "Toes", "Toe", "Eye")
        census_setup = {"stations": stations, "sides": {}}
        for side in ("Left", "Right"):
            chain = np.array([bool(n) and (n.startswith(side) or n.startswith("zz_" + side))
                              and not any(x in n for x in legs) for n in dom])
            F_side = tris[chain[tris].all(axis=1)]
            census_setup["sides"][side] = {"anat": LA.from_contract(contract, side), "F": F_side}
        report["census"] = {"anatomy": {"path": Path(a["census"]).as_posix(), "sha256": _sha(a["census"])},
                            "stations": stations, "membership": "faces whose every vertex's dominant bone AT REST "
                            "is in the side's arm chain (name starts with the side or zz_<side>, legs/eyes excluded)",
                            "faces_per_side": {sd: int(len(v["F"])) for sd, v in census_setup["sides"].items()}}
        census_rest = {}

    def pose_census(points_m):
        Am = np.array(arm.matrix_world)
        bones = {pb.name: (Am[:3, :3] @ np.array(pb.head) + Am[:3, 3], Am[:3, :3] @ np.array(pb.tail) + Am[:3, 3])
                 for pb in arm.pose.bones}
        out = {}
        for side, cs in census_setup["sides"].items():
            out[side] = {}
            for seg in cs["anat"].limb_segments():
                try:
                    fr = LSC._scale_frame(LSC._frame_from_rig(bones, seg, side, cs["anat"]), 1000.0)
                    out[side][seg.name] = LS.census(points_m * 1000.0, cs["F"], fr, census_setup["stations"],
                                                    "mm", LS.MIN_CROSSINGS)
                except Exception as e:  # recorded, never silently dropped
                    out[side][seg.name] = "REFUSED: %s" % e
        return out

    dg = bpy.context.evaluated_depsgraph_get
    # GARMENTS (separate objects, e.g. forearm cuffs): body<->garment crossing
    # face pairs per pose, against the same count at the bind (rest) -- the
    # rest count is the garment's border contact; only the INCREASE is a
    # collision the pose made. Pairs, not a depth.
    from mathutils.bvhtree import BVHTree as _BVH
    garments = [bpy.data.objects[n] for n in (a.get("garments") or "").split(",") if n and n in bpy.data.objects]

    def garment_crossings():
        d = dg()
        bt = _BVH.FromObject(body, d)
        return {g.name: len(bt.overlap(_BVH.FromObject(g, d))) for g in garments}

    garment_rest = garment_crossings() if garments else {}
    report["garments"] = {"objects": [g.name for g in garments], "crossing_pairs_at_bind": garment_rest,
                          "measure": "body/garment face pairs that intersect (BVH overlap), per pose; "
                                     "new_vs_bind = posed - bind"}
    # COLLISION CENSUS (`--collision 1`, factory.limbs.collision): total,
    # exposed and garment/body crossings under ONE definition for every
    # candidate -- exposure is a ray escaping the whole posed avatar, never
    # "a garment object is in the way", so a candidate without garment
    # objects is measured the same way as one with them.
    from factory.limbs import collision as COL
    collide = a.get("collision", "0") == "1"
    col_dirs = [Vector(d) for d in COL.sphere_directions()]
    arm_words = {side: tuple(side + w for w in ("UpperArm", "LowerArm", "Hand", "Thumb", "Index", "Middle",
                                                 "Ring", "Little")) for side in ("Left", "Right")}
    arm_faces = {side: [k for k, f in enumerate(polys) if all(dom[v].startswith(arm_words[side]) for v in f)]
                 for side in side_setup}
    arm_edge = [k for k in range(len(edges)) if dom[edges[k, 0]].startswith(tuple(w for s_ in arm_words
                                                                                     for w in arm_words[s_]))]
    col_start_m = COL.START_EDGE_FRACTION * float(np.median(rest_len[arm_edge])) if arm_edge else None
    col_reach_m = COL.REACH_EXTENT_MULTIPLE * float(np.linalg.norm(np.ptp(rest_pts, axis=0)))
    if collide:
        if col_start_m is None:
            report["refusals"].append("collision census: no arm edges to scale the exposure offset by")
        report["collision_definitions"] = COL.DEFINITIONS
        report["collision_arm_faces"] = {s_: len(v) for s_, v in arm_faces.items()}
        report["collision_scale"] = {"start_offset_mm": round((col_start_m or 0.0) * 1000.0, 4),
                                     "reach_m": round(col_reach_m, 4),
                                     "from": "START_EDGE_FRACTION x median rest arm edge; "
                                             "REACH_EXTENT_MULTIPLE x rest bounding-box diagonal"}

    def collision_census(P_):
        d = dg()
        gdata = []
        for g in garments:
            ge = g.evaluated_get(d)
            gm = ge.to_mesh()
            Gw = np.array(g.matrix_world)
            G = np.array([np.array(v.co) for v in gm.vertices]) @ Gw[:3, :3].T + Gw[:3, 3]
            gpolys = [tuple(q.vertices) for q in gm.polygons]
            ge.to_mesh_clear()
            gdata.append((g.name, G, gpolys))
        # the whole posed avatar, for exposure: body + every garment
        allv = [P_]
        allf = [list(q) for q in polys]
        off = len(P_)
        for _, G, gp in gdata:
            allv.append(G)
            allf.extend([[i + off for i in q] for q in gp])
            off += len(G)
        world = BVHTree.FromPolygons([tuple(v) for v in np.vstack(allv)], allf, all_triangles=False)
        eps = col_start_m

        def exposed(mid):
            m = Vector(tuple(mid))
            for dvec in col_dirs:
                if world.ray_cast(m + dvec * eps, dvec, col_reach_m)[0] is None:
                    return True
            return False

        crossings = []
        for side, faces in arm_faces.items():
            sub = [polys[k] for k in faces]
            if not sub:
                continue
            tb = BVHTree.FromPolygons([tuple(q) for q in P_], sub, all_triangles=False)
            for x, y in tb.overlap(tb):
                if x >= y or set(sub[x]) & set(sub[y]):
                    continue
                L = ECP.tri_tri_segment(P_[list(sub[x][:3])], P_[list(sub[y][:3])]) * 1000.0
                if L > 0.0:
                    mid = (P_[list(sub[x])].mean(axis=0) + P_[list(sub[y])].mean(axis=0)) / 2.0
                    crossings.append({"side": side, "kind": "body_self", "length_mm": L, "exposed": exposed(mid)})
            for gname_, G, gp in gdata:
                tg = BVHTree.FromPolygons([tuple(q) for q in G], gp, all_triangles=False)
                for x, y in tb.overlap(tg):
                    L = ECP.tri_tri_segment(P_[list(sub[x][:3])], G[list(gp[y][:3])]) * 1000.0
                    if L > 0.0:
                        mid = (P_[list(sub[x])].mean(axis=0) + G[list(gp[y])].mean(axis=0)) / 2.0
                        crossings.append({"side": side, "kind": "body_garment", "length_mm": L,
                                          "exposed": exposed(mid)})
        # garment self: each garment to the side whose LowerArm head is nearer
        Aw = np.array(arm.matrix_world)
        heads = {s_: Aw[:3, :3] @ np.array(arm.pose.bones[s_ + "LowerArm"].head) + Aw[:3, 3]
                 for s_ in arm_faces if s_ + "LowerArm" in arm.pose.bones}
        for gname_, G, gp in gdata:
            if not heads:
                break
            side = min(heads, key=lambda s_: float(np.linalg.norm(G.mean(axis=0) - heads[s_])))
            tg = BVHTree.FromPolygons([tuple(q) for q in G], gp, all_triangles=False)
            for x, y in tg.overlap(tg):
                if x >= y or set(gp[x]) & set(gp[y]):
                    continue
                L = ECP.tri_tri_segment(G[list(gp[x][:3])], G[list(gp[y][:3])]) * 1000.0
                if L > 0.0:
                    mid = (G[list(gp[x])].mean(axis=0) + G[list(gp[y])].mean(axis=0)) / 2.0
                    crossings.append({"side": side, "kind": "garment_self", "length_mm": L, "exposed": exposed(mid)})
        return COL.summarise(crossings, garment_objects=[g.name for g in garments])

    # HELPER INFLUENCE (`--helper-influence 1`): on each replayed Unity pose,
    # the skin re-evaluated with ONE helper held at its rest pose relative to
    # its (posed) parent; the displacement of that helper's weighted vertices
    # is what the constraint moved. Unity's own helper transforms are the
    # pose: this measures their effect, it never invents their motion.
    # The deforming helpers are the aim helpers `Z<Bone>Twist` AND the
    # forearm twist chain's kind-"rotation" nodes `Z<Bone>Twist<i>`
    # (factory/limbs/twist.py): a node held at rest relative to its posed
    # parent -- the elbow helper, i.e. riding it with none of its own
    # constrained twist -- is the node-at-rest control, so each node's
    # `max_influence_mm` is MEASURED, never left UNMEASURED by the gate.
    # Up objects (`...TwistUp`) do not deform and are never matched.
    infl_on = a.get("helper_influence", "0") == "1"
    infl = {}
    helper_bones = [b.name for b in arm.data.bones if HELPER_BONE_RE.fullmatch(b.name)
                    and b.use_deform] if infl_on else []
    helper_verts = {}
    for hb in helper_bones:
        g = body.vertex_groups.get(hb)
        if g is None:
            continue
        hv = [v.index for v in me.vertices if any(gg.group == g.index and gg.weight > 1e-4 for gg in v.groups)]
        helper_verts[hb] = np.array(hv, dtype=np.int64)
        infl[hb] = {"weighted_vertices": len(hv), "max_influence_mm": 0.0, "at": None, "per_pose": {}}

    for label in wanted:
        rows = lookup.get(label)
        if rows is None:
            report["poses"][label] = {"error": "not in the dump"}
            continue
        head_res = apply_pose(rows)
        ev = body.evaluated_get(dg())
        em = ev.to_mesh()
        P_ = np.array([np.array(v.co) for v in em.vertices]) @ Mw[:3, :3].T + Mw[:3, 3]
        ev.to_mesh_clear()
        if infl_on and label not in ("rest",):
            for hb, vi in helper_verts.items():
                if not len(vi):
                    continue
                pb = arm.pose.bones[hb]
                saved = pb.matrix_basis.copy()
                pb.matrix_basis = Matrix.Identity(4)
                bpy.context.view_layer.update()
                ev2 = body.evaluated_get(dg())
                em2 = ev2.to_mesh()
                Ph = np.array([np.array(em2.vertices[int(i)].co) for i in vi]) @ Mw[:3, :3].T + Mw[:3, 3]
                ev2.to_mesh_clear()
                pb.matrix_basis = saved
                bpy.context.view_layer.update()
                d = float(np.linalg.norm(Ph - P_[vi], axis=1).max()) * 1000.0
                infl[hb]["per_pose"][label] = round(d, 3)
                if d > infl[hb]["max_influence_mm"]:
                    infl[hb]["max_influence_mm"], infl[hb]["at"] = round(d, 3), label
        entry = {"posed_head_residual_mm": {"max": round(float(head_res.max()), 4),
                                            "p95": round(float(np.percentile(head_res, 95)), 4)}, "sides": {}}
        cover_fn = {}
        if garments:
            dgc = dg()
            gtrees = [_BVH.FromObject(g, dgc) for g in garments]
            Aw = np.array(arm.matrix_world)
            for side in side_setup:
                pb = arm.pose.bones.get(side + "LowerArm")
                if pb is None:
                    continue
                h0 = Aw[:3, :3] @ np.array(pb.head) + Aw[:3, 3]
                t0 = Aw[:3, :3] @ np.array(pb.tail) + Aw[:3, 3]
                axv = (t0 - h0) / np.linalg.norm(t0 - h0)

                def _cov(pt, h0=h0, axv=axv):
                    rel = np.asarray(pt) - h0
                    rad = rel - axv * (rel @ axv)
                    n = float(np.linalg.norm(rad))
                    if n < 1e-9:
                        return False
                    d = rad / n
                    return any(t.ray_cast(Vector(tuple(pt)), Vector(tuple(d)), 0.15)[0] is not None for t in gtrees)
                cover_fn[side] = _cov
        for side, su in side_setup.items():
            g = slice_girths(P_, su["members"]) / su["rest_girth"]
            k = int(np.nanargmin(g))
            cf = cover_fn.get(side)
            if cf is not None:
                tot_h, by_h, hid_h = intersections(P_, su["hand_faces"], cf)
                tot_e, by_e, hid_e = intersections(P_, su["elbow_faces"], cf)
            else:
                (tot_h, by_h), (tot_e, by_e) = intersections(P_, su["hand_faces"]), intersections(P_, su["elbow_faces"])
                hid_h = hid_e = None
            e = su["edges"]
            ratio = np.linalg.norm(P_[edges[e, 0]] - P_[edges[e, 1]], axis=1) / np.maximum(rest_len[e], 1e-12)
            entry["sides"][side] = {
                "wrist_min_girth_ratio": round(float(g[k]), 4),
                "wrist_min_at_station_mm": float(su["stations"][k]),
                "hand_intersection_length_mm": tot_h, "hand_intersection_by_region": by_h,
                "elbow_intersection_length_mm": tot_e, "elbow_intersection_by_region": by_e,
                "hand_intersection_covered_by_garment_mm": hid_h,
                "hand_intersection_visible_mm": (round(tot_h - hid_h, 2) if hid_h is not None else None),
                "elbow_intersection_covered_by_garment_mm": hid_e,
                "elbow_intersection_visible_mm": (round(tot_e - hid_e, 2) if hid_e is not None else None),
                "edges_stretched_over_3x_rest": int((ratio > STRETCH_RATIO).sum()),
                "mesh_openings": "none possible under skinning (connectivity is fixed)"}
        if garments:
            gc = garment_crossings()
            entry["garments"] = {n: {"crossing_pairs": c, "new_vs_bind": c - garment_rest.get(n, 0)}
                                 for n, c in gc.items()}
        if collide:
            cc = collision_census(P_)
            entry["collision"] = {"sides": cc["sides"], "note": cc["note"]}
        if census_setup is not None:
            cz = pose_census(P_)
            if label in ("rest", "unity.rest") and not census_rest:
                census_rest.update(cz)
            for side, segs in cz.items():
                block = {}
                for name, c in segs.items():
                    if isinstance(c, str):
                        block[name] = {"refused": c}
                        continue
                    row = {"census": c.to_json()}
                    r0 = census_rest.get(side, {}).get(name)
                    if r0 is not None and not isinstance(r0, str):
                        try:
                            row["ratios_vs_rest"] = [r.to_json() for r in LS.ratios(c, r0)]
                        except LS.SectionError as e:
                            row["ratios_vs_rest"] = {"comparable": False, "why": str(e)}
                    block[name] = row
                entry["sides"].setdefault(side, {})["sections"] = block
        if render:
            shots = {}
            treatments = ("clay", "textured") + (("bones",) if a.get("bones") == "1" else ())
            if a.get("bones") == "1":
                bone_rods()
            for side in side_setup:
                hn = side + "Hand"
                hp = np.array(arm.matrix_world @ arm.pose.bones[hn].head)
                span = 0.34
                if a.get("frame") == "arm":
                    # the whole arm, shoulder to fingertips, framed on its posed chain
                    ua = np.array(arm.matrix_world @ arm.pose.bones[side + "UpperArm"].head)
                    tip = np.array(arm.matrix_world @ arm.pose.bones[hn].tail)
                    pts = np.array([ua, hp, tip, np.array(arm.matrix_world @ arm.pose.bones[side + "LowerArm"].head)])
                    hp = (pts.min(0) + pts.max(0)) / 2.0
                    span = float(np.ptp(pts, axis=0).max()) * 1.35 + 0.12
                shots[side + "_front"] = {}
                for tr in treatments:
                    shots[side + "_front"][tr] = shoot("%s_%s_front" % (label.replace(":", "-"), side.lower()),
                                                       hp.tolist(), (0, -1, 0.15), span, tr)
                    shots.setdefault(side + "_side", {})[tr] = shoot(
                        "%s_%s_side" % (label.replace(":", "-"), side.lower()), hp.tolist(),
                        (1 if side == "Left" else -1, -0.3, 0.15), span, tr)
            c = (P_.min(0) + P_.max(0)) / 2.0
            for tr in treatments:
                shots.setdefault("full", {})[tr] = shoot("%s_full" % label.replace(":", "-"), c.tolist(),
                                                         (0, -1, 0), float(np.ptp(P_[:, 2])) * 1.08, tr)
            entry["renders"] = shots
        report["poses"][label] = entry
        print(label, json.dumps({s_: {k_: v_ for k_, v_ in d.items() if k_ in ("wrist_min_girth_ratio", "hand_intersection_length_mm",
                                                                             "elbow_intersection_length_mm", "edges_stretched_over_3x_rest", "hand_intersection_visible_mm",
              "elbow_intersection_visible_mm")}
                                 for s_, d in entry["sides"].items()}), "head_res_max", entry["posed_head_residual_mm"]["max"],
              "garments", {n: v["new_vs_bind"] for n, v in entry.get("garments", {}).items()},
              flush=True)
    worst_head = max((p.get("posed_head_residual_mm", {}).get("max", 0.0) for p in report["poses"].values()), default=0.0)
    if worst_head > FIT_LIMIT_MM:
        report["refusals"].append("a replayed pose's bone heads land %.3f mm from Unity's" % worst_head)
    if infl_on:
        report["helper_influence"] = infl
        doc = {"schema": "af-helper-influence/1", "transforms": str(tfile), "blend": str(blend),
               "measure": "max displacement (mm) of a helper's weighted vertices between the replayed Unity pose "
                          "and the same pose with that helper held at rest relative to its posed parent",
               "helpers": infl}
        target = Path(a.get("helper_influence_out") or (out / "helper-influence.json"))
        target.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    (out / "replay.json").write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    print("refusals:", report["refusals"])
    return 1 if report["refusals"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
