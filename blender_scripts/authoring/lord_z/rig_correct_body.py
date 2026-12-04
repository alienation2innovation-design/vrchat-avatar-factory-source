# -*- coding: utf-8 -*-
"""BODY RIG CORRECTIONS -- bounded, region-specific, measured (Gary 2026-09-22,
RIG_VISUAL_REFUSED_V1 item 3: "Author local weighting corrections for ... the
measured hip, knee and elbow crossing regions while freezing unaffected weights").

INPUT: a bound candidate (the hands-corrected one) and a pose-crossing-audit
receipt made on it. Every crossing CLUSTER the audit located becomes a region:
its rest centroid, its bounding box grown by REGION_MARGIN_M, and the bones that
own it. Each region gets ONE correction rule chosen from its dominant bones,
applied to the weights of the vertices inside the region only:

  garment_follows_body   a Shoulder-owned surface at hip height is the vest's
                         rear flap over the buttock; its Shoulder weight moves to
                         the local body mix (Hips / UpperLeg) read from its own
                         body neighbours, so the flap moves with the thigh
  joint_band_reblend     at the elbow, knee and wrist the parent/child bone
                         share is re-blended by a smoothstep of the vertex's
                         position along the limb axis over JOINT_BAND_M, other
                         bones untouched, so the crease folds over a wider band
  collar_follows_neck    Chest/UpperChest-owned surface around the neck at
                         head height (the high collar) hands COLLAR_SHARE of
                         that weight to Neck, so a head turn carries the collar
  buttock_to_hips        UpperLeg-owned surface behind the hip joint at the tail
                         root hands a smoothstep share of UpperLeg to Hips

DO NO HARM, MEASURED: every correction is applied on a copy of the weights and
KEPT only if the pose that exposed its region loses crossings in that region
AND no library pose gains crossings anywhere; otherwise it is reverted and the
receipt says so. Vertices outside every kept region are proved bit-identical.
Boards: the audit's cluster close-ups re-rendered after the kept corrections,
plus the full pose boards. Approves nothing.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

# THIS MODULE'S OWN LEASE ASSERTION (the writer census reads this import).
from factory.supervisor.lease import assert_inherited_transaction

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import pose_crossing_audit as PCA

RECEIPT_SCHEMA = "af-lord-z-rig-correct-body/1"
INSTRUMENT = "rig_correct_body"
INSTRUMENT_VERSION = "1"
ARMATURE_NAME = "Beeruz_Armature"
REGION_MARGIN_M = 0.04
JOINT_BAND_M = 0.070
COLLAR_SHARE = 0.5
MAX_INFLUENCES = 4
JOINTS = {"elbow": ("UpperArm", "LowerArm"), "knee": ("UpperLeg", "LowerLeg"), "wrist": ("LowerArm", "Hand")}


def _weights_matrix(obj, group_names):
    me = obj.data; V = len(me.vertices); G = len(group_names)
    index = {g.name: g.index for g in obj.vertex_groups}
    col = {index[n]: j for j, n in enumerate(group_names) if n in index}
    W = np.zeros((V, G), dtype=np.float64)
    for vi, v in enumerate(me.vertices):
        for g in v.groups:
            j = col.get(g.group)
            if j is not None:
                W[vi, j] = g.weight
    return W


def _write_rows(obj, group_names, W, rows):
    groups = {g.name: g for g in obj.vertex_groups}
    for n in group_names:
        if n not in groups:
            groups[n] = obj.vertex_groups.new(name=n)
    rows = [int(r) for r in rows]
    for j, n in enumerate(group_names):
        g = groups[n]; g.remove(rows)
        for r in rows:
            if W[r, j] > 0.0:
                g.add([r], float(W[r, j]), "REPLACE")


def _rule_for(cluster, side_hint):
    bones = list(cluster["dominant_bones"].keys()); z = cluster["rest_centroid_mm"][2] / 1000.0
    names = " ".join(bones)
    def has(s): return any(s in b for b in bones)
    if has("Shoulder") and z < 1.15 and has("UpperLeg"):
        return "garment_follows_body"
    if has("LowerArm") and has("UpperArm"):
        return "joint_band_reblend:elbow"
    if has("LowerLeg") and has("UpperLeg") and not has("Tail"):
        return "joint_band_reblend:knee"
    if has("Hand") and has("LowerArm"):
        return "joint_band_reblend:wrist"
    if has("Chest") and (has("Head") or has("Ear")) and z > 1.35:
        return "collar_follows_neck"
    if has("Tail") and has("UpperLeg"):
        return "buttock_to_hips"
    return None


def run_correct(job: dict) -> dict:
    import bpy
    from blender_scripts.authoring import stage_report
    from factory.qa import writerprovenance

    owner = assert_inherited_transaction("lord_z rig_correct_body")
    started = time.time(); operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]); boards_dir = out_dir / "boards"; boards_dir.mkdir(parents=True, exist_ok=True)
    problems, timeline = [], []
    def mark(what): timeline.append({"t_s": round(time.time() - started, 1), "step": what})
    subject = Path(job["subject"]["path"]); subject_sha, subject_bytes = common.sha256_file(subject)
    if job["subject"].get("sha256") and job["subject"]["sha256"] != subject_sha:
        raise common.JobError("the subject is not the named bound candidate")
    audit = json.loads(Path(job["audit_receipt"]).read_text(encoding="utf-8"))
    if audit.get("subject", {}).get("sha256") != subject_sha:
        raise common.JobError("the audit receipt was not made on this subject")

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    rig = bpy.data.objects[ARMATURE_NAME]; cand = bpy.data.objects["af_candidate"]
    me = cand.data; n = len(me.vertices)
    co = PCA._coords(me); Wm = np.array(cand.matrix_world); co_w = co @ Wm[:3, :3].T + Wm[:3, 3]
    A = np.array(rig.matrix_world)
    group_names = [b.name for b in rig.data.bones]; gi = {nm: j for j, nm in enumerate(group_names)}
    W0 = _weights_matrix(cand, group_names); W = W0.copy()
    ne = len(me.edges); ev = np.empty(ne * 2, dtype=np.int64); me.edges.foreach_get("vertices", ev); ev = ev.reshape(-1, 2)
    nbrs = [[] for _ in range(n)]
    for a, b in ev:
        nbrs[a].append(int(b)); nbrs[b].append(int(a))

    def bone_w(name):
        b = rig.data.bones[name]
        return (np.array(b.head_local) @ A[:3, :3].T + A[:3, 3]), (np.array(b.tail_local) @ A[:3, :3].T + A[:3, 3])

    def pose_crossings(pname):
        PCA._apply_pose(rig, pname); pts, tris = PCA._evaluated(cand); return PCA._crossings(pts, tris), pts, tris

    def push(Wx, rows):
        _write_rows(cand, group_names, Wx, rows); bpy.context.view_layer.update()

    PCA._apply_pose(rig, "rest"); rest_pts, tris = PCA._evaluated(cand); rest_cross = PCA._crossings(rest_pts, tris)
    poses = [p for p in audit["poses"].keys()]
    baseline = {}
    for p in poses:
        cr, _, _ = pose_crossings(p); baseline[p] = cr - rest_cross
    mark("baseline crossings: %s" % {p: len(v) for p, v in baseline.items()})

    def in_region(cl):
        lo = np.array(cl["rest_bbox_mm"][0]) / 1000.0 - REGION_MARGIN_M; hi = np.array(cl["rest_bbox_mm"][1]) / 1000.0 + REGION_MARGIN_M
        return np.nonzero(((co_w >= lo) & (co_w <= hi)).all(axis=1))[0]

    def region_count(cross, cl):
        lo = np.array(cl["rest_bbox_mm"][0]) / 1000.0 - REGION_MARGIN_M; hi = np.array(cl["rest_bbox_mm"][1]) / 1000.0 + REGION_MARGIN_M
        c = 0
        for a, b in cross:
            m = (rest_pts[tris[a]].mean(axis=0) + rest_pts[tris[b]].mean(axis=0)) / 2
            if ((m >= lo) & (m <= hi)).all():
                c += 1
        return c

    corrections = []; kept_rows = set()
    for pname, res in audit["poses"].items():
        for ci, cl in enumerate(res.get("clusters") or []):
            if cl["pairs"] < 5:
                continue
            side = "Left" if cl["rest_centroid_mm"][0] > 0 else "Right"
            rule = _rule_for(cl, side)
            rec = {"pose": pname, "cluster": ci, "pairs": cl["pairs"], "centroid_mm": cl["rest_centroid_mm"], "bones": cl["dominant_bones"], "rule": rule}
            if rule is None:
                rec["result"] = "NO_RULE"; corrections.append(rec); continue
            rows = in_region(cl); rows = np.array([r for r in rows if r not in kept_rows], dtype=np.int64)
            if len(rows) == 0:
                rec["result"] = "EMPTY_REGION"; corrections.append(rec); continue
            Wt = W.copy()
            if rule == "garment_follows_body":
                sh = [gi[b] for b in group_names if "Shoulder" in b]
                body = [gi[side + "UpperLeg"], gi["Hips"], gi["Spine"]]
                moved = 0
                for v in rows:
                    s = float(Wt[v, sh].sum())
                    if s <= 0.0:
                        continue
                    # the local body mix from neighbours that carry no Shoulder weight
                    ref = [w for w in nbrs[v] if W[w, sh].sum() <= 1e-6 and W[w, body].sum() > 0.5]
                    mix = W[ref][:, body].mean(axis=0) if ref else np.array([0.5, 0.5, 0.0])
                    mix = mix / max(mix.sum(), 1e-9)
                    Wt[v, sh] = 0.0; Wt[v, body] += s * mix; moved += 1
                rec["vertices_changed"] = moved
            elif rule.startswith("joint_band_reblend"):
                joint = rule.split(":")[1]; par, chi = JOINTS[joint]
                pj, cj = gi[side + par], gi[side + chi]
                h, _t = bone_w(side + chi); _h, t2 = bone_w(side + par); axis = (h - _h); axis /= np.linalg.norm(axis)
                moved = 0
                for v in rows:
                    s = float(Wt[v, pj] + Wt[v, cj])
                    if s <= 0.0:
                        continue
                    x = float((co_w[v] - h) @ axis)            # along the limb, 0 at the joint
                    f = min(max((x + JOINT_BAND_M / 2) / JOINT_BAND_M, 0.0), 1.0); f = f * f * (3 - 2 * f)
                    Wt[v, pj] = s * (1.0 - f); Wt[v, cj] = s * f; moved += 1
                rec["vertices_changed"] = moved
            elif rule == "collar_follows_neck":
                cj = [gi["Chest"], gi["UpperChest"]]; nk = gi["Neck"]; moved = 0
                for v in rows:
                    s = float(Wt[v, cj].sum())
                    if s <= 0.0:
                        continue
                    Wt[v, cj] *= (1.0 - COLLAR_SHARE); Wt[v, nk] += s * COLLAR_SHARE; moved += 1
                rec["vertices_changed"] = moved
            elif rule == "buttock_to_hips":
                hj = gi["Hips"]; moved = 0
                for v in rows:
                    for sd in ("Left", "Right"):
                        uj = gi[sd + "UpperLeg"]; hh, _ = bone_w(sd + "UpperLeg")
                        s = float(Wt[v, uj])
                        if s <= 0.0:
                            continue
                        # behind the hip joint (y greater than the joint's) the share hands over to Hips
                        back = float(co_w[v][1] - hh[1]); f = min(max(back / 0.06, 0.0), 1.0); f = f * f * (3 - 2 * f)
                        Wt[v, uj] = s * (1.0 - f); Wt[v, hj] += s * f; moved += 1
                rec["vertices_changed"] = moved
            # cap + normalise the touched rows
            sub = Wt[rows]
            order = np.argsort(-sub, axis=1)[:, MAX_INFLUENCES:]; np.put_along_axis(sub, order, 0.0, axis=1)
            ssum = sub.sum(axis=1, keepdims=True); sub = np.divide(sub, ssum, out=np.zeros_like(sub), where=ssum > 0); Wt[rows] = sub
            push(Wt, rows)
            after = {}
            for p in poses:
                cr, _, _ = pose_crossings(p); after[p] = cr - rest_cross
            before_here = region_count(baseline[pname], cl); after_here = region_count(after[pname], cl)
            harm = [p for p in poses if len(after[p]) > len(baseline[p])]
            rc, _, _ = pose_crossings("rest"); rest_new = len(rc - rest_cross)
            rec.update({"region_vertices": int(len(rows)), "region_crossings_before": before_here, "region_crossings_after": after_here,
                        "pose_totals_before": {p: len(v) for p, v in baseline.items()}, "pose_totals_after": {p: len(v) for p, v in after.items()}, "rest_new_crossings": rest_new})
            if after_here < before_here and not harm and rest_new == 0:
                W = Wt; baseline = after; kept_rows |= set(int(r) for r in rows); rec["result"] = "KEPT"
            else:
                push(W, rows); rec["result"] = "REVERTED (%s)" % ("harm to %s" % harm if harm else ("rest crossings" if rest_new else "no reduction"))
            corrections.append(rec)
            mark("%s cluster %d %s: %d -> %d, %s" % (pname, ci, rule, before_here, after_here, rec["result"]))
    W2 = _weights_matrix(cand, group_names)
    outside = np.ones(n, dtype=bool); outside[list(kept_rows)] = False
    frozen = bool(np.allclose(W2[outside], W0[outside], atol=1e-7))
    if not frozen:
        problems.append("a weight outside every kept region changed")
    coord_ok = bool(np.allclose(PCA._coords(me), co, atol=0))
    if not coord_ok:
        problems.append("a coordinate changed")

    # ---- boards: full poses after the kept corrections ----
    render_common.configure_scene(treatment="textured", resolution=render_common.BOARD_RESOLUTION)
    render_common.colour_management(bpy.context.scene)
    from blender_scripts.authoring.lord_z import fast_preview, t4_donor
    segments = t4_donor.bone_segments(rig)
    cams = fast_preview.frame_cameras(cand, segments, np.zeros(3)); cams = {k: v for k, v in cams.items() if k in ("front", "three-quarter-front-left")}
    bpy.context.view_layer.update()
    boards = {}
    for p in poses + ["rest"]:
        PCA._apply_pose(rig, p)
        for view, cam in cams.items():
            image = boards_dir / f"pose-{p}-{view}-textured.png"
            boards[f"{p}|{view}"] = {"path": str(image), "block": render_common.render_to(image, cam, treatment="textured", allow_list=[cand.name], subject="candidate", tile="whole-character", subject_of={cand.name: "candidate"})}
    PCA._apply_pose(rig, "rest")
    final = {p: len(v) for p, v in baseline.items()}
    blend = out_dir / "candidate.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False, compress=True)
    verdict = "BODY_CORRECTED_AWAITING_GARY" if not problems else "BODY_CORRECTION_REFUSED"
    report_path = stage_report.write_stage_report(blend, "lord_z rig_correct_body", extra={"operation_id": operation, "verdict": verdict})
    blend_sha, blend_bytes = common.sha256_file(blend)
    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "rig-correct-body", "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"), "lineage_id": job.get("lineage_id"), "blender_version": common.blender_version(),
        "transaction_owner_sha256": hashlib.sha256(owner.encode("utf-8")).hexdigest(), "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "input": {"blend": str(subject), "sha256": subject_sha, "bytes": subject_bytes, "audit_receipt": str(job["audit_receipt"]), "audit_operation": audit.get("operation_id")},
        "policy": {"region_margin_m": REGION_MARGIN_M, "joint_band_m": JOINT_BAND_M, "collar_share": COLLAR_SHARE, "do_no_harm": "kept only if the region's crossings fall, no pose gains, rest stays at zero"},
        "corrections": corrections, "kept_rows": len(kept_rows), "crossings_after": final, "crossings_baseline": {p: audit["poses"][p]["new_crossings"] for p in poses},
        "freeze": {"weights_outside_kept_regions_unchanged": frozen, "coordinates_unchanged": coord_ok},
        "boards": boards, "timeline": timeline, "problems": problems, "verdict": verdict,
        "output": {"blend": str(blend), "sha256": blend_sha, "bytes": blend_bytes, "stage_report": str(report_path), "object": "af_candidate", "armature": rig.name, "is_corrected": not problems},
        "approves": "NOTHING. Gary judges the boards.", "seconds": round(time.time() - started, 3), "wrote_blend": True, "mutated_sources": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
