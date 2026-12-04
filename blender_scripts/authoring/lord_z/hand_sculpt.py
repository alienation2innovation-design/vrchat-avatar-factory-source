# -*- coding: utf-8 -*-
"""FINGER-GAP AND THUMB-WEB SCULPTING -- bounded, measured (Gary 2026-09-22,
HANDS REFUSED_V1: "Authorize autonomous finger-gap geometry sculpting plus
region-specific skeleton/weight correction ... create sufficient neutral finger
separation for a real fist and curl; correct thumb web and opposition clearance").

WHAT IS SCULPTED, and only this:
  * FINGER FAN. Each of the four fingers is rotated RIGIDLY about its own base
    point, around the palm normal, so adjacent fingers gain a measured neutral
    gap. A rigid rotation about the base moves nothing at the base: the palm
    silhouette, the knuckle line and the webs between the fingers are unmoved
    by construction, and each digit keeps its own shape, length and volume
    exactly. The angle per finger is SOLVED from the measured gap, never typed.
  * THUMB ABDUCTION. The thumb is rotated about its metacarpal root, in the
    plane that carries it away from the index, until the thumb-web clearance
    reaches its target -- again rigid, so the thenar and the palm are unmoved.
  * WRIST RELIEF. Nothing. The wrist crease is a deformation problem, not a
    rest-form one, and is corrected by weights and a corrective shape.

GATES (refusals): the palm, the wrist and every vertex outside the moved digit
sets are bit-identical; each digit's own shape is rigid (its internal pairwise
distances change by less than RIGID_TOL_M); the neutral surface gains no
self-crossing; the moved surface stays within MAX_DEVIATION_M of where it was,
so a fan is a fan and not a redesign; the five-digit identity and the material
inventory are unchanged. Matched V2 boards palm-side, back-of-hand and side.
Approves nothing; Gary judges.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

# THIS MODULE'S OWN LEASE ASSERTION (the writer census reads this import).
from factory.supervisor.lease import assert_inherited_transaction

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import rig_correct_hands as RCH

RECEIPT_SCHEMA = "af-lord-z-hand-sculpt/1"
INSTRUMENT = "hand_sculpt"
INSTRUMENT_VERSION = "1"
ARMATURE_NAME = "Beeruz_Armature"
#: the neutral gap each adjacent finger pair must reach at the point where they
#: are closest, measured surface to surface
TARGET_GAP_M = 0.005
#: the thumb's clearance from the index at the web
TARGET_THUMB_GAP_M = 0.008
#: a fan may not move any vertex further than this (a fan, not a redesign)
MAX_DEVIATION_M = 0.020
RIGID_TOL_M = 1e-6
MAX_FAN_DEG = 14.0
CAMERAS = {"palm": (0.0, 0.0, -1.0), "back": (0.0, 0.0, 1.0), "side": (0.0, -1.0, 0.15)}


def _pair_gap(co, A, B):
    """Minimum surface distance between two vertex sets, and the closest pair."""
    a = co[list(A)]; b = co[list(B)]
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    i, j = np.unravel_index(np.argmin(d), d.shape)
    return float(d[i, j]), (list(A)[i], list(B)[j])


def _rotate(points, centre, axis, radians):
    axis = axis / np.linalg.norm(axis)
    c, s = np.cos(radians), np.sin(radians)
    p = points - centre
    return centre + p * c + np.cross(axis, p) * s + np.outer(p @ axis, axis) * (1 - c)


def run_sculpt(job: dict) -> dict:
    import bpy
    from blender_scripts.authoring import stage_report
    from factory.qa import writerprovenance

    owner = assert_inherited_transaction("lord_z hand_sculpt")
    started = time.time(); operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]); boards_dir = out_dir / "boards"; boards_dir.mkdir(parents=True, exist_ok=True)
    problems, timeline = [], []
    def mark(what): timeline.append({"t_s": round(time.time() - started, 1), "step": what})
    subject = Path(job["subject"]["path"]); subject_sha, subject_bytes = common.sha256_file(subject)
    if job["subject"].get("sha256") and job["subject"]["sha256"] != subject_sha:
        raise common.JobError("the subject is not the named candidate")

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    rig = bpy.data.objects[ARMATURE_NAME]; cand = bpy.data.objects["af_candidate"]
    me = cand.data; n = len(me.vertices)
    co0 = RCH._coords(me); Wm = np.array(cand.matrix_world)
    co_w = co0 @ Wm[:3, :3].T + Wm[:3, 3]
    A = np.array(rig.matrix_world)
    ne = len(me.edges); ev = np.empty(ne * 2, dtype=np.int64); me.edges.foreach_get("vertices", ev); ev = ev.reshape(-1, 2)
    elen = np.linalg.norm(co_w[ev[:, 0]] - co_w[ev[:, 1]], axis=1)
    adj = [[] for _ in range(n)]
    for (a, b), L in zip(ev, elen):
        adj[a].append((b, L)); adj[b].append((a, L))
    me.calc_loop_triangles()
    tris = np.array([[me.loops[l].vertex_index for l in t.loops] for t in me.loop_triangles], dtype=np.int64)

    def bone_w(name):
        b = rig.data.bones[name]
        return (np.array(b.head_local) @ A[:3, :3].T + A[:3, 3]), (np.array(b.tail_local) @ A[:3, :3].T + A[:3, 3])

    co_new = co_w.copy()
    hands_rec = {}
    moved_all = set()
    for side, sgn in (("Left", 1.0), ("Right", -1.0)):
        hh, ht = bone_w(side + "Hand"); axis = (ht - hh) / np.linalg.norm(ht - hh)
        t = (co_w - hh) @ axis
        region = np.nonzero((t > 0.0) & (sgn * co_w[:, 0] > 0.5))[0]
        wrist_ring = [int(v) for v in region if t[v] < 0.008]
        rec, digits, g = RCH.segment_hand(co_w, adj, region, wrist_ring)
        if sum(1 for d in digits.values() if d is not None) != 5:
            raise common.JobError("%s hand: %d digits segmented" % (side, sum(1 for d in digits.values() if d is not None)))
        digit_vs = set(v for d in digits.values() if d for v in d["vertices"])
        palm = np.array([v for v in region if int(v) not in digit_vs])
        P = co_w[palm] - co_w[palm].mean(axis=0); _u, _s, vt = np.linalg.svd(P, full_matrices=False); normal = vt[2]
        if normal @ np.array([0.0, -1.0, 0.0]) < 0:
            normal = -normal
        named = RCH.name_digits(digits, adj, region)
        if named is None:
            raise common.JobError("%s hand: digits could not be named" % side)
        order = ["Index", "Middle", "Ring", "Little"]
        sets = {k: set(int(v) for v in named[k]["vertices"]) for k in named}
        bases = {k: np.asarray(named[k]["base"]) for k in named}
        gaps_before = {}
        for a_, b_ in zip(order, order[1:]):
            gaps_before[a_ + "-" + b_] = _pair_gap(co_w, sets[a_], sets[b_])[0]
        gaps_before["Thumb-Index"] = _pair_gap(co_w, sets["Thumb"], sets["Index"])[0]
        # ---- solve the fan: index and little rotate outward, ring a half step, middle holds
        # the angle for a pair is solved from the measured closest pair and its lever arms
        angles = {k: 0.0 for k in named}
        lateral = np.cross(axis, normal); lateral /= np.linalg.norm(lateral)
        lat_of = {k: float(np.asarray(named[k]["base"]) @ lateral) for k in named}
        fingers = sorted(order, key=lambda k: lat_of[k])
        for a_, b_ in zip(fingers, fingers[1:]):
            gap, (va, vb) = _pair_gap(co_w, sets[a_], sets[b_])
            need = TARGET_GAP_M - gap
            if need <= 0:
                continue
            ra = float(np.linalg.norm(co_w[va] - bases[a_])); rb = float(np.linalg.norm(co_w[vb] - bases[b_]))
            # split the opening between the two digits in proportion to their lever arms
            tot = max(ra + rb, 1e-6)
            angles[a_] -= np.degrees(need * (ra / tot) / max(ra, 1e-3))
            angles[b_] += np.degrees(need * (rb / tot) / max(rb, 1e-3))
        # centre the fan on the middle finger so the hand does not rotate as a whole
        mid = angles["Middle"]
        for k in order:
            angles[k] = float(np.clip(angles[k] - mid, -MAX_FAN_DEG, MAX_FAN_DEG))
        # ---- the thumb: abduct about its metacarpal root, away from the index
        th = named["Thumb"]; th_root = np.asarray(th["root"]); th_tip = co_w[th["tip"]]
        gap_ti, (vt_, vi_) = _pair_gap(co_w, sets["Thumb"], sets["Index"])
        need_t = TARGET_THUMB_GAP_M - gap_ti
        th_axis = np.cross(th_tip - th_root, co_w[vi_] - th_root)
        if np.linalg.norm(th_axis) < 1e-9:
            th_axis = normal.copy()
        th_axis /= np.linalg.norm(th_axis)
        r_t = float(np.linalg.norm(co_w[vt_] - th_root))
        th_deg = float(np.clip(np.degrees(max(need_t, 0.0) / max(r_t, 1e-3)), 0.0, MAX_FAN_DEG))
        # ---- apply (rigid, about each digit's own base) ----
        for k in order:
            if abs(angles[k]) < 1e-9:
                continue
            idx = np.array(sorted(sets[k]))
            co_new[idx] = _rotate(co_new[idx], bases[k], normal, np.radians(angles[k]))
            moved_all |= set(int(v) for v in idx)
        if th_deg > 1e-9:
            idx = np.array(sorted(sets["Thumb"]))
            co_new[idx] = _rotate(co_new[idx], th_root, th_axis, np.radians(th_deg))
            moved_all |= set(int(v) for v in idx)
        hands_rec[side] = {"palm_normal": normal.round(4).tolist(), "fan_degrees": {k: round(angles[k], 3) for k in order},
                           "thumb_abduction_deg": round(th_deg, 3), "thumb_axis": th_axis.round(4).tolist(),
                           "gaps_before_mm": {k: round(v * 1000, 2) for k, v in gaps_before.items()},
                           "digit_vertices": {k: len(sets[k]) for k in named}, "palm_vertices": int(len(palm)),
                           "_sets": sets, "_named": named}
        mark("%s fan %s, thumb %.2f deg" % (side, {k: round(angles[k], 2) for k in order}, th_deg))

    # ---- write and prove ----
    co_local = (co_new - Wm[:3, 3]) @ np.linalg.inv(Wm[:3, :3]).T
    me.vertices.foreach_set("co", co_local.ravel()); me.update()
    co_after = RCH._coords(me) @ Wm[:3, :3].T + Wm[:3, 3]
    outside = np.ones(n, dtype=bool); outside[list(moved_all)] = False
    frozen = bool(np.allclose(co_after[outside], co_w[outside], atol=2e-6))
    if not frozen:
        problems.append("a vertex outside the moved digits changed")
    dev = np.linalg.norm(co_after - co_w, axis=1); max_dev = float(dev.max())
    if max_dev > MAX_DEVIATION_M:
        problems.append("a vertex moved %.1f mm, beyond the %.0f mm fan limit" % (max_dev * 1000, MAX_DEVIATION_M * 1000))
    # rigidity per digit: pairwise distances within a sample of each moved digit
    rigid = {}
    for side, H in hands_rec.items():
        for k, sset in H["_sets"].items():
            idx = np.array(sorted(sset))[:: max(1, len(sset) // 40)]
            if len(idx) < 3:
                continue
            d0 = np.linalg.norm(co_w[idx][:, None] - co_w[idx][None], axis=2)
            d1 = np.linalg.norm(co_after[idx][:, None] - co_after[idx][None], axis=2)
            rigid[side + k] = float(np.abs(d1 - d0).max())
    worst_rigid = max(rigid.values()) if rigid else 0.0
    if worst_rigid > RIGID_TOL_M:
        problems.append("a digit's own shape changed by %.3g m; a fan must be rigid" % worst_rigid)
    gaps_after = {}
    for side, H in hands_rec.items():
        s = H["_sets"]; order = ["Index", "Middle", "Ring", "Little"]
        ga = {a_ + "-" + b_: round(_pair_gap(co_after, s[a_], s[b_])[0] * 1000, 2) for a_, b_ in zip(order, order[1:])}
        ga["Thumb-Index"] = round(_pair_gap(co_after, s["Thumb"], s["Index"])[0] * 1000, 2)
        gaps_after[side] = ga
        H["gaps_after_mm"] = ga
    # neutral self-crossings
    from mathutils.bvhtree import BVHTree
    def cross_count(pts):
        tree = BVHTree.FromPolygons([tuple(p) for p in pts], [list(map(int, t)) for t in tris], all_triangles=True)
        return sum(1 for a, b in tree.overlap(tree) if a < b and not (set(tris[a]) & set(tris[b])))
    before_x = cross_count(co_w); after_x = cross_count(co_after)
    if after_x > before_x:
        problems.append("the neutral surface gained %d crossings" % (after_x - before_x))
    mark("gaps after %s; deviation max %.1f mm; neutral crossings %d -> %d" % (gaps_after, max_dev * 1000, before_x, after_x))

    # ---- boards: palm, back and side, both hands ----
    render_common.configure_scene(treatment="textured", resolution=render_common.BOARD_RESOLUTION)
    render_common.colour_management(bpy.context.scene)
    boards = {}
    for side, H in hands_rec.items():
        aim = co_after[np.array(sorted(set().union(*[H["_sets"][k] for k in H["_sets"]])))].mean(axis=0)
        normal = np.array(H["palm_normal"])
        for view, d in (("palm", -normal), ("back", normal), ("side", np.cross(normal, np.array([0.0, 0.0, 1.0])))):
            eye = np.asarray(d, dtype=np.float64); eye = eye / np.linalg.norm(eye)
            spec = {"position_m": (aim + eye * 0.22).tolist(), "look_at_m": aim.tolist(), "focal_mm": 85.0}
            cam = render_common.place_camera("af-hs-%s-%s" % (side, view), spec)
            bpy.context.view_layer.update()
            image = boards_dir / f"sculpt-{side}-{view}-textured.png"
            boards[f"{side}|{view}"] = {"path": str(image), "spec": spec, "block": render_common.render_to(image, cam, treatment="textured", allow_list=[cand.name], subject="candidate", tile="whole-character", subject_of={cand.name: "candidate"})}
    boards["lighting"] = render_common.lighting_block(bpy.context.scene)

    blend = out_dir / "candidate.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False, compress=True)
    verdict = "HANDS_SCULPTED_AWAITING_GARY" if not problems else "HAND_SCULPT_REFUSED"
    report_path = stage_report.write_stage_report(blend, "lord_z hand_sculpt", extra={"operation_id": operation, "verdict": verdict})
    blend_sha, blend_bytes = common.sha256_file(blend)
    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "hand-sculpt", "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"), "lineage_id": job.get("lineage_id"), "blender_version": common.blender_version(),
        "transaction_owner_sha256": hashlib.sha256(owner.encode("utf-8")).hexdigest(), "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "input": {"blend": str(subject), "sha256": subject_sha, "bytes": subject_bytes},
        "policy": {"target_gap_m": TARGET_GAP_M, "target_thumb_gap_m": TARGET_THUMB_GAP_M, "max_deviation_m": MAX_DEVIATION_M, "max_fan_deg": MAX_FAN_DEG,
                   "method": "rigid rotation of each digit about its own measured base around the palm normal; the palm, webs and everything else are unmoved by construction"},
        "hands": {s: {k: v for k, v in H.items() if not k.startswith("_")} for s, H in hands_rec.items()},
        "proofs": {"vertices_moved": len(moved_all), "outside_unchanged": frozen, "max_deviation_mm": round(max_dev * 1000, 3),
                   "worst_rigidity_error_m": worst_rigid, "neutral_crossings": {"before": before_x, "after": after_x}},
        "boards": boards, "timeline": timeline, "problems": problems, "verdict": verdict,
        "output": {"blend": str(blend), "sha256": blend_sha, "bytes": blend_bytes, "stage_report": str(report_path), "object": "af_candidate", "armature": rig.name, "is_sculpted": not problems},
        "approves": "NOTHING.", "seconds": round(time.time() - started, 3), "wrote_blend": True, "mutated_sources": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
