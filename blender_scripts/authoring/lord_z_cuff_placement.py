"""MOVE EACH FOREARM CUFF DISTALLY TO THE HAND, by the measured amount, and loft the skin it uncovers.

Gary (2026-09-15, after 4.7): "The cuff-to-hand spacing on Lord Z 4.7 is
visually wrong. Both forearm cuffs sit too far proximal, leaving too
much exposed purple wrist before the approved five-digit hands. Treat
this as a garment-fit/placement correction, not an arm or hand
redesign." Measure first, per side; then move each entire cuff
distally along its own measured forearm axis by the smallest amount
that restores the Meshy-like close cuff-to-hand relationship.

WHAT THE MEASUREMENTS SAY (4.7, FINDINGS section 22).
  * On the Meshy master the cuff's gold edge sits 12.7 / 11.7 mm proximal
    of the wrist seam and the Meshy HAND begins at that seam, so the
    exposed wrist there is about 13 mm (`2.5.3-extract/arm_extract.json`
    reconstruction.cuff.ring_frame, and the master/candidate wrist pairs).
  * On the candidate the retopologised cuff's cloth edge sits 28.9 / 27.8
    mm proximal of the seam (the extraction's rim regularisation and the
    500-650 triangle garment budget shortened the cloth by ~16 mm, and the
    apron filled the difference with copied skin); AND the approved
    hand4-a carries a 40 mm WRIST STUB distal of the seam -- rows with
    Hand mass under 0.1 up to +16 mm, the hand's own material
    (`LB_Beeruz_Hands`) beginning at about +40 mm. So the purple between
    the gold edge and the hand proper is ~68 mm against Meshy's ~13.
  * Under the cuff the body is the 2.5.3 reconstruction: the cuff's own
    surface copied 3.4 mm inward, GOLD-AND-BLACK textured. Moving the
    cuff uncovers it.

WHAT THIS STAGE DOES, per side, everything reported:
  1. measures the forearm axis as the cuff's own principal axis (signed
     by the LowerArm bone; the angle between them is reported), the
     cloth edge as the BFS ring behind the apron (three rows in), the
     hand-material start, and the Meshy gap from the extract report;
  2. TRANSLATES every cuff vertex by delta = (hand_start - meshy_gap) -
     cloth_edge along that axis -- the whole cuff; `--max-delta-mm`
     refuses anything larger than declared and `--delta-mm` overrides
     the measurement for a review variant; then REFITS it: every vertex
     keeps its own standoff over the skin (measured at its old station)
     and is set to that standoff over the skin at its new station,
     radially -- the cuff conforms to the wrist it now sits on, as the
     Meshy cuff conforms to the Meshy wrist, and no vertex is scaled,
     re-rowed or re-textured;
  3. LOFTS THE UNCOVERED SKIN: body vertices of the arm between the
     Meshy cuff's proximal edge and the moved cuff's new proximal edge
     are re-projected radially onto a per-angle linear blend between the
     real skin's radius just proximal of that zone and the reconstruction's
     radius just inside the moved cuff -- a surface, in place of the
     copy of the cuff that was never meant to be seen. Weights, hands,
     the wrist seam, every row at or past the seam, every other mesh,
     every bone: untouched and proven so. Their TEXTURE is still the
     cuff's; `lord_z_wrist_texture_repair` follows and re-bakes it, and
     this stage records the faces it must repair.

    python -m tools.lb_qa lord_z_cuff_placement -- --subject <rigged.blend> --out <dir>
        --connectors <arm-connectors.json> --extract <arm_extract.json>
        [--delta-mm Left:56.0,Right:55.0] [--max-delta-mm 60] [--meshy-gap-mm auto]
        [--objects Beeruz_ArmCuff_Left,Beeruz_ArmCuff_Right]

It approves nothing; the matched wrist sheets are the measurement.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import bpy                                               # noqa: E402
import numpy as np                                       # noqa: E402
from mathutils import Vector                             # noqa: E402
from mathutils.bvhtree import BVHTree                    # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.authoring import stage_report       # noqa: E402
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

assert_inherited_transaction("lord_z_cuff_placement")

from blender_scripts.authoring import lord_z_arm_joint_correction as joint  # noqa: E402
from blender_scripts.authoring import lord_z_shoulder_joint_correction as shoulder  # noqa: E402
from blender_scripts.authoring import lord_z_garment_rims as rims  # noqa: E402

SCHEMA = "af-cuff-placement/1"
STAGE = "lord_z_cuff_placement"
NEWLINE = chr(10)
CUFFS = {"Beeruz_ArmCuff_Left": "Left", "Beeruz_ArmCuff_Right": "Right"}
CLOTH_RING = 3          # the BFS ring behind the three apron rows
HAND_MATERIAL = "LB_Beeruz_Hands"
ARM_MATERIAL = "LB_Beeruz_Arms"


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


def world_points(ob):
    me = ob.data
    n = len(me.vertices)
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    mw = np.array(ob.matrix_world)
    return co.reshape(n, 3) @ mw[:3, :3].T + mw[:3, 3], mw


def bfs_rings(mesh, loop, depth):
    adjacency = {}
    for e in mesh.edges:
        a, b = int(e.vertices[0]), int(e.vertices[1])
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    ring = {v: 0 for v in loop}
    frontier = list(loop)
    for k in range(1, depth + 1):
        nxt = []
        for i in frontier:
            for j in adjacency.get(i, ()):
                if j not in ring:
                    ring[j] = k
                    nxt.append(j)
        frontier = nxt
    return ring


def main():
    a = _args()
    for k in ("subject", "out", "connectors", "extract"):
        if not a.get(k):
            _refuse("--%s is required" % k)
    subject = Path(a["subject"]).resolve()
    out_dir = Path(a["out"]).resolve()
    blend_out = out_dir / "rigged.blend"
    if blend_out.exists():
        _refuse("%s already exists; a stage directory is written once" % blend_out)
    connectors = json.loads(Path(a["connectors"]).read_text(encoding="utf-8"))
    extract = json.loads(Path(a["extract"]).read_text(encoding="utf-8"))
    P = {"max_delta_mm": float(a.get("max_delta_mm", 60.0)),
         "loft_margin_mm": float(a.get("loft_margin_mm", 6.0)),
         "loft_sectors": int(a.get("loft_sectors", 36)),
         "delta_override_mm": {}}
    for token in [t for t in str(a.get("delta_mm", "")).split(",") if t]:
        side, val = token.split(":")
        P["delta_override_mm"][side] = float(val)
    names = [n for n in str(a.get("objects", ",".join(CUFFS))).split(",") if n]
    subject_sha = sha256_of(subject)

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects.get("Beeruz_Body")
    arm = bpy.data.objects.get("Beeruz_Armature")
    if body is None or arm is None:
        _refuse("the subject lacks the body mesh or the armature")
    scale_mm = float(bpy.context.scene.unit_settings.scale_length or 1.0) * 1000.0
    before = {"meshes": joint.mesh_digests(), "materials": joint.material_digest(),
              "bones": joint.bone_snapshot(arm), "rows": joint.weight_rows(body)}
    body_world, body_mw = world_points(body)
    body_world0 = body_world.copy()
    body_n = len(body_world)
    mats = [m.name if m else None for m in body.data.materials]
    group_index = {g.name: g.index for g in body.vertex_groups}
    hand_groups = {gi for nm, gi in group_index.items() if nm.endswith("Hand")}
    hand_vertex = np.array([any(e.group in hand_groups and e.weight > 0.0 for e in v.groups) for v in body.data.vertices])
    report = {"schema": SCHEMA, "stage": STAGE, "subject": str(subject), "subject_sha256": subject_sha,
              "parameters": P, "connectors": {"path": a["connectors"], "sha256": sha256_of(Path(a["connectors"]))},
              "extract": {"path": a["extract"], "sha256": sha256_of(Path(a["extract"]))},
              "sides": {}, "texture_repair": {}, "refusals": []}
    loft_moved = np.zeros(body_n, dtype=bool)

    for name in names:
        ob = bpy.data.objects.get(name)
        side = CUFFS.get(name)
        if ob is None or side is None:
            _refuse("cuff %s is absent or undeclared" % name)
        mesh = ob.data
        world, mw = world_points(ob)
        n = len(world)
        # the wrist seam and the bone-signed forearm axis
        frame = connectors["sides"][side]["wrist"]["frame"]
        seam = np.array(frame["origin_m"], dtype=float)
        bone = arm.data.bones[side + "LowerArm"]
        bone_axis = np.array(arm.matrix_world @ bone.tail_local) - np.array(arm.matrix_world @ bone.head_local)
        bone_axis /= np.linalg.norm(bone_axis)
        centre = world.mean(axis=0)
        evals, evecs = np.linalg.eigh(np.cov((world - centre).T))
        best, axis = None, None
        for k in range(3):
            d = evecs[:, k]
            rel_ = world - centre
            sk = rel_ @ d
            rr = np.linalg.norm(rel_ - sk[:, None] * d, axis=1)
            score = float(rr.std() / max(rr.mean(), 1e-9))
            if best is None or score < best:
                best, axis = score, d
        if axis @ bone_axis < 0:
            axis = -axis
        axis_angle = float(np.degrees(np.arccos(np.clip(axis @ bone_axis, -1, 1))))

        def station(points):
            return (np.asarray(points) - seam) @ axis * scale_mm

        # the cloth edges: the loops' BFS ring behind the apron
        loops = [lp for lp in rims.boundary_loops(mesh) if len(lp) >= 12]
        if len(loops) != 2:
            _refuse("%s has %d boundary loops, not two rims" % (name, len(loops)))
        loop_station = [float(np.median(station(world[lp]))) for lp in loops]
        distal_loop = loops[int(np.argmax(loop_station))]
        proximal_loop = loops[int(np.argmin(loop_station))]
        rings_d = bfs_rings(mesh, distal_loop, CLOTH_RING)
        rings_p = bfs_rings(mesh, proximal_loop, CLOTH_RING)
        cloth_distal = float(np.median(station(world[[v for v, r in rings_d.items() if r == CLOTH_RING]])))
        cloth_proximal = float(np.median(station(world[[v for v, r in rings_p.items() if r == CLOTH_RING]])))
        apron_foot_distal = float(np.median(station(world[distal_loop])))

        # the hand proper: the first face carrying the hand's own material
        hand_faces = [p for p in body.data.polygons if mats[p.material_index] == HAND_MATERIAL
                      and np.linalg.norm(body_world[list(p.vertices)].mean(axis=0) - seam) < 0.12]
        if not hand_faces:
            _refuse("no %s face within 120 mm of the %s wrist seam" % (HAND_MATERIAL, side))
        hand_start = float(min(station(body_world[list(p.vertices)].mean(axis=0)) for p in hand_faces))

        # the Meshy cuff, from the extract's own ring frame (candidate coordinates)
        rf = extract["sides"][side]["reconstruction"]["cuff"]["ring_frame"]
        meshy_axis = np.array(rf["axis"], dtype=float)
        # stations, like everything else here: negative is proximal of the seam
        meshy_distal = -float((seam * scale_mm - np.array(rf["distal_centre_mm"])) @ meshy_axis)
        meshy_proximal = -float((seam * scale_mm - np.array(rf["proximal_centre_mm"])) @ meshy_axis)
        meshy_gap = -meshy_distal if a.get("meshy_gap_mm", "auto") == "auto" else float(a["meshy_gap_mm"])

        target_cloth_distal = hand_start - meshy_gap
        delta = target_cloth_distal - cloth_distal
        if side in P["delta_override_mm"]:
            delta = P["delta_override_mm"][side]
        rec = {"axis": [round(float(x), 5) for x in axis], "axis_vs_lower_arm_bone_deg": round(axis_angle, 3),
               "axis_radius_spread": round(best, 4), "seam_origin_mm": [round(float(x) * scale_mm, 2) for x in seam],
               "measured_mm": {"cloth_edge_distal_to_seam": round(-cloth_distal, 2),
                               "cloth_edge_proximal_to_seam": round(-cloth_proximal, 2),
                               "apron_foot_distal_to_seam": round(-apron_foot_distal, 2),
                               "hand_material_start_past_seam": round(hand_start, 2),
                               "meshy_cloth_edge_distal_to_seam": round(-meshy_distal, 2),
                               "meshy_cloth_edge_proximal_to_seam": round(-meshy_proximal, 2),
                               "meshy_cuff_height": rf["height_mm"],
                               "candidate_cloth_height": round(cloth_distal - cloth_proximal, 2),
                               "exposed_wrist_before": round(hand_start - cloth_distal, 2),
                               "exposed_wrist_meshy": round(meshy_gap, 2)},
               "delta_mm": round(delta, 3), "delta_source": "override" if side in P["delta_override_mm"] else "measured"}
        if abs(delta) > P["max_delta_mm"]:
            report["refusals"].append("%s: delta %.1f mm exceeds --max-delta-mm %.1f" % (name, delta, P["max_delta_mm"]))
            report["sides"][side] = rec
            continue
        if delta <= 0:
            report["refusals"].append("%s: the measured delta is %.1f mm; the cuff is not proximal of its target" % (name, delta))
            report["sides"][side] = rec
            continue

        # 2. the move, rigid, whole cuff (written back after the refit below)
        shift = axis * (delta / scale_mm)
        new_world = world + shift
        rec["moved"] = {"vertices": n, "cloth_edge_distal_to_seam_after": round(-(cloth_distal + delta), 2),
                        "cloth_edge_proximal_to_seam_after": round(-(cloth_proximal + delta), 2),
                        "apron_foot_distal_to_seam_after": round(-(apron_foot_distal + delta), 2),
                        "exposed_wrist_after": round(hand_start - (cloth_distal + delta), 2)}

        # 3. the loft of the uncovered skin
        arm_mass_ids = {gi for nm, gi in group_index.items() if nm.startswith(side)
                        and any(k in nm for k in ("Arm", "Hand", "Shoulder", "Elbow"))}
        arm_mass = np.array([sum(e.weight for e in v.groups if e.group in arm_mass_ids) for v in body.data.vertices])
        polys = [tuple(pg.vertices) for pg in body.data.polygons]
        arm_faces = [pg for pg in polys if arm_mass[list(pg)].mean() >= 0.5]
        skin_bvh = BVHTree.FromPolygons([tuple(w) for w in body_world0], arm_faces, all_triangles=False)
        ref = np.cross(axis, [0.0, 0.0, 1.0])
        ref /= np.linalg.norm(ref)
        v_axis = np.cross(axis, ref)
        zone_lo = meshy_proximal - P["loft_margin_mm"]          # the real skin starts here
        zone_hi = cloth_proximal + delta + P["loft_margin_mm"]  # inside the moved cuff
        sectors = P["loft_sectors"]

        def radius_profile(s_mm):
            """the body's radius at station s per sector, by radial rays inward"""
            out = np.full(sectors, np.nan)
            for q in range(sectors):
                th = 2.0 * np.pi * q / sectors
                direction = np.cos(th) * ref + np.sin(th) * v_axis
                origin = seam + axis * (s_mm / scale_mm) + direction * 0.12
                loc, _n, _i, _d = skin_bvh.ray_cast(Vector(origin), Vector(-direction), 0.12)
                if loc is not None:
                    out[q] = float(np.linalg.norm(np.array(loc) - (seam + axis * (s_mm / scale_mm)))) * scale_mm
            return out

        r_prox = radius_profile(zone_lo)
        r_dist = radius_profile(zone_hi)
        body_s = station(body_world)
        rel = body_world - seam
        perp = rel - ((rel @ axis)[:, None] * axis)
        body_theta = np.arctan2(perp @ v_axis, perp @ ref)
        body_r = np.linalg.norm(perp, axis=1) * scale_mm
        candidates = np.where((body_s > zone_lo) & (body_s < zone_hi) & (arm_mass >= 0.5)
                              & (body_r < 90.0) & (~hand_vertex))[0]
        moves = []
        for i in candidates:
            if body_s[i] >= -1.0:
                continue                                    # never a row at or past the seam
            t = (body_s[i] - zone_lo) / max(zone_hi - zone_lo, 1e-9)
            q = (body_theta[i] % (2 * np.pi)) / (2 * np.pi) * sectors
            q0, q1 = int(np.floor(q)) % sectors, (int(np.floor(q)) + 1) % sectors
            f = q - np.floor(q)
            rp = r_prox[q0] * (1 - f) + r_prox[q1] * f
            rd = r_dist[q0] * (1 - f) + r_dist[q1] * f
            if not (np.isfinite(rp) and np.isfinite(rd)):
                continue
            target = rp * (1 - t) + rd * t
            direction = perp[i] / max(np.linalg.norm(perp[i]), 1e-12)
            body_world[i] = body_world[i] + direction * ((target - body_r[i]) / scale_mm)
            loft_moved[i] = True
            moves.append(target - body_r[i])
        moves = np.array(moves) if moves else np.zeros(1)
        rec["loft"] = {"zone_station_mm": [round(zone_lo, 2), round(zone_hi, 2)],
                       "vertices": int(len(candidates)), "moved": int((np.abs(moves) > 1e-6).sum()),
                       "radial_move_mm": {"p50": round(float(np.median(np.abs(moves))), 3),
                                          "max": round(float(np.abs(moves).max()), 3),
                                          "inward_max": round(float(-moves.min()), 3),
                                          "outward_max": round(float(moves.max()), 3)},
                       "radius_mm_reference": {"proximal_real_skin_p50": round(float(np.nanmedian(r_prox)), 2),
                                               "inside_moved_cuff_p50": round(float(np.nanmedian(r_dist)), 2)}}
        # 4. THE REFIT. A forearm tapers and the wrist stub widens again, so a
        # cuff shaped for stations -124..-26 sits 7 mm off the skin at its
        # new proximal edge and inside the skin at its new distal edge if it
        # is only translated. Every cuff vertex keeps ITS OWN STANDOFF: its
        # radius over the skin at its old station (measured on the body as
        # it was) is re-applied over the skin at its new station (measured
        # on the body as lofted), radially about the cuff's axis. Angle,
        # station and standoff are the vertex's own; only the radius follows
        # the skin. The apron rows carry a standoff near zero and so land on
        # the new skin by the same rule.
        lofted_bvh = BVHTree.FromPolygons([tuple(w) for w in body_world], arm_faces, all_triangles=False)

        def skin_radius(bvh, s_mm, theta):
            direction = np.cos(theta) * ref + np.sin(theta) * v_axis
            base = seam + axis * (s_mm / scale_mm)
            loc, _n, _i, _d = bvh.ray_cast(Vector(base + direction * 0.12), Vector(-direction), 0.12)
            return float(np.linalg.norm(np.array(loc) - base)) * scale_mm if loc is not None else None

        rel_c = world - seam
        s_old = rel_c @ axis * scale_mm
        perp_c = rel_c - ((rel_c @ axis)[:, None] * axis)
        theta_c = np.arctan2(perp_c @ v_axis, perp_c @ ref)
        r_old = np.linalg.norm(perp_c, axis=1) * scale_mm
        standoff = np.full(n, np.nan)
        refit_moves, refit_rows = [], []
        for i in range(n):
            sk_old = skin_radius(skin_bvh, s_old[i], theta_c[i])
            sk_new = skin_radius(lofted_bvh, s_old[i] + delta, theta_c[i])
            if sk_old is None or sk_new is None:
                continue
            standoff[i] = r_old[i] - sk_old
            r_new = sk_new + standoff[i]
            direction = perp_c[i] / max(np.linalg.norm(perp_c[i]), 1e-12)
            new_world[i] = new_world[i] + direction * ((r_new - r_old[i]) / scale_mm)
            refit_moves.append(r_new - r_old[i])
            refit_rows.append((float(r_new - r_old[i]), float(s_old[i]), float(np.degrees(theta_c[i])), float(sk_old), float(sk_new), float(r_old[i])))
        refit_moves = np.array(refit_moves) if refit_moves else np.zeros(1)
        refit_rows.sort(key=lambda r: r[0])
        rec["refit_extremes"] = {"inward": [[round(x, 1) for x in r] for r in refit_rows[:6]],
                                 "outward": [[round(x, 1) for x in r] for r in refit_rows[-6:]],
                                 "columns": ["radial_change", "old_station", "theta_deg", "skin_old", "skin_new", "cuff_r_old"]}
        rec["refit"] = {"vertices_refitted": int(np.isfinite(standoff).sum()), "vertices_unmeasured": int((~np.isfinite(standoff)).sum()),
                        "standoff_mm": {"p10": round(float(np.nanpercentile(standoff, 10)), 2),
                                        "p50": round(float(np.nanpercentile(standoff, 50)), 2),
                                        "p90": round(float(np.nanpercentile(standoff, 90)), 2)},
                        "radial_change_mm": {"p50": round(float(np.median(refit_moves)), 3),
                                             "inward_max": round(float(-refit_moves.min()), 3),
                                             "outward_max": round(float(refit_moves.max()), 3)}}
        inv = np.linalg.inv(mw[:3, :3])
        local = (new_world - mw[:3, 3]) @ inv.T
        mesh.vertices.foreach_set("co", local.reshape(-1))
        if mesh.shape_keys:
            for kb in mesh.shape_keys.key_blocks:
                kb.data.foreach_set("co", local.reshape(-1))
        mesh.update()
        # the faces whose texture is the cuff's, for the repair stage: every arm-material
        # face with its centroid in the loft zone, plus the hand stub's body-material band
        repair_faces = [k for k, pg in enumerate(polys)
                        if mats[body.data.polygons[k].material_index] == ARM_MATERIAL
                        and zone_lo - 2.0 < float(station(body_world0[list(pg)].mean(axis=0))) < zone_hi + 2.0
                        and arm_mass[list(pg)].mean() >= 0.5]
        report["texture_repair"][side] = {"uncovered_cuff_copy_faces": repair_faces,
                                          "zone_station_mm": [round(zone_lo - 2.0, 2), round(zone_hi + 2.0, 2)]}
        report["sides"][side] = rec

    if loft_moved.any():
        local = (body_world - body_mw[:3, 3]) @ np.linalg.inv(body_mw[:3, :3]).T
        body.data.vertices.foreach_set("co", local.reshape(-1))
        if body.data.shape_keys:
            for kb in body.data.shape_keys.key_blocks:
                kb.data.foreach_set("co", local.reshape(-1))
        body.data.update()

    after = {"meshes": joint.mesh_digests(), "materials": joint.material_digest(), "bones": joint.bone_snapshot(arm),
             "rows": joint.weight_rows(body)}
    body_move = np.linalg.norm(body_world - body_world0, axis=1) * scale_mm
    unchanged = {"meshes": {}, "bones_changed": [], "body_rows_changed": 0,
                 "body_loft_vertices_moved": int((body_move > 1e-6).sum()),
                 "body_loft_vertices_moved_max_mm": round(float(body_move.max()), 3),
                 "hand_vertices_moved": int(((body_move > 1e-6) & hand_vertex).sum()),
                 "seam_or_stub_vertices_moved": 0}
    for side in report["sides"]:
        frame = connectors["sides"][side]["wrist"]["frame"]
        seam = np.array(frame["origin_m"], dtype=float)
        idx = connectors["sides"][side]["wrist"]["vertex_indices"]
        unchanged["seam_or_stub_vertices_moved"] += int((body_move[idx] > 1e-6).sum())
    for mname, dgs in before["meshes"].items():
        diff = [k for k, val in dgs.items() if after["meshes"].get(mname, {}).get(k) != val]
        if mname in names:
            unchanged["meshes"][mname] = "translated along its forearm axis" if set(diff) <= {"coordinates", "shape_keys"} else diff
            if not set(diff) <= {"coordinates", "shape_keys"}:
                report["refusals"].append("cuff %s changed in %s" % (mname, diff))
        elif mname == body.name and unchanged["body_loft_vertices_moved"]:
            unchanged["meshes"][mname] = "uncovered skin lofted" if set(diff) <= {"coordinates", "shape_keys"} else diff
            if not set(diff) <= {"coordinates", "shape_keys"}:
                report["refusals"].append("body changed in %s" % diff)
        else:
            unchanged["meshes"][mname] = "identical" if not diff else diff
            if diff:
                report["refusals"].append("mesh %s changed in %s" % (mname, diff))
    for bname, dgs in before["bones"].items():
        if float(np.abs(after["bones"][bname]["matrix_local"] - dgs["matrix_local"]).max()) > joint.BONE_TOLERANCE:
            unchanged["bones_changed"].append(bname)
    for i, r in before["rows"].items():
        if after["rows"][i] != r:
            unchanged["body_rows_changed"] += 1
    if unchanged["bones_changed"] or unchanged["body_rows_changed"] or before["materials"] != after["materials"] \
            or unchanged["hand_vertices_moved"] or unchanged["seam_or_stub_vertices_moved"]:
        report["refusals"].append("something outside the declared scope changed: %s" % unchanged)
    report["unchanged"] = unchanged
    provenance, unmeasured = shoulder.parent_provenance(subject)
    report["joint_provenance"] = provenance
    report["joint_provenance_inherited_unmeasured"] = sorted(unmeasured - set(provenance))
    citation = shoulder.parent_citation(subject)
    if citation:
        report["joint_provenance_citation"] = citation
    out_dir.mkdir(parents=True, exist_ok=True)
    if report["refusals"]:
        (out_dir / "cuff_placement.REFUSED.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE, encoding="utf-8", newline=NEWLINE)
        _refuse("; ".join(report["refusals"]))
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    report["output"] = stage_report.output_record(blend_out)
    report["stage_report"] = str(stage_report.write_stage_report(
        blend_out, stage=STAGE,
        extra={"schema": SCHEMA, "subject": report["subject"], "subject_sha256": subject_sha,
               "sides": report["sides"], "unchanged": unchanged, "parameters": P,
               "joint_provenance": provenance}))
    (out_dir / "cuff_placement.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE, encoding="utf-8", newline=NEWLINE)
    print(json.dumps({"sides": report["sides"], "unchanged": unchanged}, indent=1, default=float))
    print("<<<CUFF_PLACEMENT_OK>>>")


if __name__ == "__main__":
    main()
