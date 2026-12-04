"""Re-split a parent/child weight pair across a joint crease, chosen by what
UNITY'S ACTUAL POSES do to the surface -- weights only.

Codex (2026-09-27): replay Unity's joint transforms, localise the collisions,
try scoped weighting before any surface change. The replay of e98e90a6
(`qa/unity_pose_replay.py`, bone heads within 0.0017 mm of Unity) put every
remaining runtime collision on a joint crease: UpperArm|LowerArm at the elbow
(elbow_90 / supination, 18-45 mm of intersection curve), Hand|LowerArm and
ThumbProximal|LowerArm at the wrist (extend 70-73 mm, flex 23-27 mm), and
Proximal|Intermediate inside the finger PIP folds of the fist (up to 21 mm).
The elbow cause probe showed a smooth re-split beats the current split and
that subdivision makes it worse.

PER JOINT AND SIDE, in the joint's band (pair mass > 0.3 within the band
radius of the child's head), the pair's mass is re-split by a smoothstep of
position along the joint's axis (bisector of the two bones) for a grid of
half-widths and centre shifts; the choice minimises the summed intersection
length (mm) + folded faces over the joint's OBJECTIVE poses, each posed from
the Unity pose-transforms dump through the replay's fitted mapping and
skinned here (numpy LBS). Joints are applied in order (elbow, wrist, then
each finger's PIP), each measured on the weights the previous ones wrote.

REFUSES unless coordinates, UVs, face materials and shape keys are unchanged
(digests); weights change only inside the bands; each band vertex keeps its
pair mass (1e-6) and every other group; and, re-measured on the WRITTEN
weights, no joint's objective pose on either side has more intersection
length, more folds or more stretched edges (the digit instrument's [0.6, 1.5]
bounds at a 1 mm visible floor, and the board's 3 x) than before, and no pose
in the full check set gets worse by any of them in any measured or guard
region. The neutral mesh is
untouched, so the accepted appearance is.

    blender -b --python blender_scripts/authoring/arm/joint_weight_resplit.py -- \
        --subject <rigged.blend> --transforms <...-pose-transforms.json> --out <dir> \
        [--joints elbow,wrist,thumb_cmc,pip]
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SCHEMA = "af-joint-weight-resplit/1"
PAIR_MIN = 0.3
TOL_MM = 0.05
DIGITS = ("Index", "Middle", "Ring", "Little")
#: joint -> (parent suffix, child suffix, band radius mm, measure radius mm,
#:           half widths mm, shifts mm, objective Unity poses)
JOINTS = {
    "elbow": ("UpperArm", "LowerArm", 70.0, 90.0, (15.0, 25.0, 35.0, 40.0, 45.0, 50.0, 55.0),
              (-15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0),
              ("arm.elbow_90", "arm.supination", "arm.pronation")),
    "wrist": ("LowerArm", "Hand", 55.0, 75.0, (8.0, 14.0, 20.0, 30.0, 40.0, 47.0), (-8.0, 0.0, 8.0),
              ("wrist.flex", "wrist.extend", "wrist.lateral", "arm.pronation", "arm.supination")),
}
# the thumb's CMC: in wrist flex the thumb base meets the forearm
# (ThumbProximal|LowerArm 23-27 mm on e98e90a6's replay)
JOINTS["thumb_cmc"] = ("Hand", "ThumbProximal", 30.0, 60.0, (4.0, 7.0, 10.0, 15.0, 20.0), (-5.0, 0.0, 5.0),
                       ("wrist.flex", "hand.opposition", "hand.curl.Thumb", "hand.fist"))
PIP = (12.0, 16.0, (2.0, 3.5, 5.0, 7.0), (-2.0, 0.0, 2.0), ("hand.fist",))
#: THE MCP KNUCKLE (Hand|<Digit>Proximal). 365a8304's own fist replay put its
#: crossings on Middle/palm (67/60 mm, 50/46 exposed; e98e90a6 48/49) -- the
#: knuckle fold, a pair no earlier search covered (elbow, wrist, thumb CMC and
#: the PIPs were all KEPT on this rig). Band scaled up from the PIP's for the
#: wider knuckle; judged on the same whole-hand guard.
MCP = (18.0, 24.0, (2.0, 3.5, 5.0, 7.0, 10.0), (-3.0, 0.0, 3.0), ("hand.fist",))
#: THE ARM BOARD'S OWN POSES are CONSTRAINTS (never objectives): the first
#: certified run (deform-20260927T131717Z, 4a813b56) protected only Unity's
#: poses and the board then read new single folds at flex45 L / flex120 R and
#: roll_in L 4 -> 6. A split may improve Unity's poses only if the board's
#: flex and roll poses, posed on the board's own derived axes, are no worse.
BOARD_POSES = {"flex45": ("lower", "flex_axis", 45.0), "flex90": ("lower", "flex_axis", 90.0),
               "flex120": ("lower", "flex_axis", 120.0), "roll_in": ("lower", "roll_axis", 75.0),
               "roll_out": ("lower", "roll_axis", -75.0), "hand_roll_in": ("hand", "roll_axis", 75.0),
               "hand_roll_out": ("hand", "roll_axis", -75.0)}
JOINT_CONSTRAINTS = {"elbow": ("flex45", "flex90", "flex120", "roll_in", "roll_out"),
                     "wrist": ("roll_in", "roll_out", "hand_roll_in", "hand_roll_out"),
                     "thumb_cmc": (), "pip": (), "mcp": ()}
#: GUARD REGIONS: what the INSTRUMENTS judge, not the joint's neighbourhood.
#: The second certified run (451dff5a) measured each PIP re-split within 16 mm
#: of its knuckle and passed; the replay of Unity's fist then read the whole
#: hand's intersection length 48.2 -> 54.3 mm (L) and 48.6 -> 64.6 mm (R) --
#: the new collisions landed between fingers and against the palm. A split is
#: chosen, and the written weights accepted, only if its guard region (the
#: whole hand, or the whole arm for the elbow) is no worse under every pose.
GUARD = {"elbow": ("LowerArm", 180.0), "wrist": ("Hand", 150.0), "thumb_cmc": ("Hand", 150.0),
         "pip": ("Hand", 150.0), "mcp": ("Hand", 150.0)}
CHECK_POSES = ("arm.elbow_90", "arm.supination", "arm.pronation", "wrist.flex", "wrist.extend",
               "wrist.lateral", "hand.fist", "hand.open", "hand.point", "hand.opposition",
               "hand.curl.Thumb", "hand.curl.Index", "hand.curl.Middle", "hand.curl.Ring", "hand.curl.Little")


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def shape_key_digest(me):
    h = hashlib.sha256()
    if me.shape_keys is None:
        return "NO_SHAPE_KEYS"
    for kb in me.shape_keys.key_blocks:
        co = np.empty(len(kb.data) * 3, dtype=np.float32)
        kb.data.foreach_get("co", co)
        h.update(kb.name.encode("utf-8"))
        h.update(co.tobytes())
    return h.hexdigest()


def main() -> int:
    import bpy
    from blender_scripts.qa import elbow_cause_probe as ECP
    from blender_scripts.qa import unity_pose_replay as UPR
    from blender_scripts.authoring.hand import prune_material_slots as PMS

    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}
    subject, tfile, out = Path(a["subject"]).resolve(), Path(a["transforms"]).resolve(), Path(a["out"]).resolve()
    joints_wanted = a.get("joints", "elbow,wrist,thumb_cmc,pip").split(",")
    out.mkdir(parents=True, exist_ok=True)
    doc = json.loads(tfile.read_text(encoding="utf-8"))
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects[a.get("mesh", "Beeruz_Body")]
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    me = body.data
    before = PMS.digests(body)
    before["shape_keys"] = shape_key_digest(me)
    report = {"schema": SCHEMA, "subject": {"path": subject.as_posix(), "sha256": _sha(subject)},
              "transforms": {"path": tfile.as_posix(), "sha256": _sha(tfile), "probe_version": doc.get("probe_version")},
              "joints": {}, "refusals": []}

    # --- Unity poses -> Blender bone deformation matrices (the replay's mapping)
    A = np.array(arm.matrix_world)
    names = [b["name"] for b in doc["bones"]]
    rows = {}
    for p in doc["poses"]:
        lbl = p.get("sweep") or p.get("source")
        rows[lbl] = np.asarray(p["transforms"], dtype=np.float64)
    present = [i for i, n in enumerate(names) if n in arm.data.bones]
    b_head = np.array([(A @ np.append(np.array(arm.data.bones[names[i]].head_local), 1.0))[:3] for i in present])
    P, s, t, res = UPR.fit_mapping(rows["rest"][present, :3], b_head)
    report["mapping_rest_residual_mm"] = round(float(res.max()), 4)
    if res.max() > UPR.FIT_LIMIT_MM:
        report["refusals"].append("Unity rest does not map onto this rig (%.3f mm)" % res.max())
    rest_rows = rows["rest"]

    def mats_for(label):
        R = rows[label]
        out_m = {}
        for i in present:
            n = names[i]
            B0 = A[:3, :3] @ np.array(arm.data.bones[n].matrix_local)[:3, :3]
            B0 = B0 / np.linalg.norm(B0, axis=0)
            D = P @ (UPR.quat_to_mat(R[i, 3:]) @ UPR.quat_to_mat(rest_rows[i, 3:]).T) @ P.T
            h0 = s * (P @ rest_rows[i, :3]) + t
            h1 = s * (P @ R[i, :3]) + t
            W0, W1 = np.eye(4), np.eye(4)
            W0[:3, :3], W0[:3, 3] = B0, h0
            W1[:3, :3], W1[:3, 3] = D @ B0, h1
            out_m[n] = W1 @ np.linalg.inv(W0)
        return out_m

    all_poses = [p for p in CHECK_POSES if p in rows]
    MATS = {p: mats_for(p) for p in all_poses}
    # the arm board's poses, per side, on the board's own derived axes
    import math as _math
    from mathutils import Quaternion as _Q, Vector as _V
    sys.path.insert(0, str(REPO / "blender_scripts" / "qa"))
    import arm_deformation_board as AB
    A_ = np.array(arm.matrix_world)

    def _bone_mats_now():
        return {pb.name: A_ @ np.array(pb.matrix) @ np.linalg.inv(np.array(pb.bone.matrix_local)) @ np.linalg.inv(A_)
                for pb in arm.pose.bones}
    for side in ("Left", "Right"):
        if side + "LowerArm" not in arm.data.bones:
            continue
        bn = AB._bone_names(arm, side)
        ax = AB._derive_axes(arm, side, bn)
        for pname, (role, axis_key, deg) in BOARD_POSES.items():
            for pb in arm.pose.bones:
                pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion = _Q((1, 0, 0, 0))
            bone = bn[role]
            local = arm.data.bones[bone].matrix_local.to_3x3().inverted() @ _V(ax[axis_key])
            arm.pose.bones[bone].rotation_quaternion = _Q(local.normalized(), _math.radians(deg))
            bpy.context.view_layer.update()
            MATS["board.%s.%s" % (pname, side)] = _bone_mats_now()
    for pb in arm.pose.bones:
        pb.rotation_quaternion = _Q((1, 0, 0, 0))
    bpy.context.view_layer.update()
    all_poses += sorted(k for k in MATS if k.startswith("board."))
    Mw = np.array(body.matrix_world)
    rest = np.array([np.array(v.co) for v in me.vertices]) @ Mw[:3, :3].T + Mw[:3, 3]
    nv = len(rest)
    gname = {g.index: g.name for g in body.vertex_groups}
    W = {v.index: {gname[g.group]: g.weight for g in v.groups if g.weight > 0.0} for v in me.vertices}
    W0 = {k: dict(v) for k, v in W.items()}
    polys = [tuple(p.vertices) for p in me.polygons]
    head_of = lambda n: (A @ np.append(np.array(arm.data.bones[n].head_local), 1.0))[:3]   # noqa: E731
    tail_of = lambda n: (A @ np.append(np.array(arm.data.bones[n].tail_local), 1.0))[:3]   # noqa: E731

    # --- the joints to correct, per side ---------------------------------------------
    plan = []
    for side in ("Left", "Right"):
        for j in joints_wanted:
            if j in JOINTS:
                par, chi, band_r, meas_r, hws, shs, objs = JOINTS[j]
                plan.append((j, side, side + par, side + chi, band_r, meas_r, hws, shs, objs))
            elif j == "pip":
                for d in DIGITS:
                    band_r, meas_r, hws, shs, objs = PIP
                    plan.append(("pip." + d, side, side + d + "Proximal", side + d + "Intermediate",
                                 band_r, meas_r, hws, shs, objs))
            elif j == "mcp":
                for d in DIGITS:
                    band_r, meas_r, hws, shs, objs = MCP
                    plan.append(("mcp." + d, side, side + "Hand", side + d + "Proximal",
                                 band_r, meas_r, hws, shs, objs))

    region_cache = {}

    def region(centre, radius_mm):
        key = (tuple(np.round(centre, 6)), radius_mm)
        if key not in region_cache:
            near = np.linalg.norm(rest - centre, axis=1) * 1000.0 < radius_mm
            idx = sorted(np.where(near)[0].tolist())
            rm = {v: k for k, v in enumerate(idx)}
            nset = set(idx)
            faces = [tuple(rm[v] for v in f) for f in polys if all(v in nset for v in f)]
            region_cache[key] = (idx, faces)
        return region_cache[key]

    edge_cache = {}

    def region_edges(centre, radius_mm):
        key = (tuple(np.round(centre, 6)), radius_mm)
        if key not in edge_cache:
            idx, faces = region(centre, radius_mm)
            es = sorted({tuple(sorted((f[k], f[(k + 1) % len(f)]))) for f in faces for k in range(len(f))})
            es = np.array(es, dtype=np.int64).reshape(-1, 2)
            R0 = rest[idx]
            edge_cache[key] = (es, np.linalg.norm(R0[es[:, 0]] - R0[es[:, 1]], axis=1))
        return edge_cache[key]

    def measure(Wv, centre, radius_mm, poses):
        """per pose: folded faces, intersection length (mm), and STRETCH as the
        instruments count it -- edges outside [0.6, 1.5] x rest that moved
        >= 1 mm (the digit instrument's bounds and visible floor) and edges
        over 3 x rest (the arm board's threshold)."""
        idx, faces = region(centre, radius_mm)
        es, L0 = region_edges(centre, radius_mm)
        res_ = {}
        for p in poses:
            if p not in MATS:
                continue
            Pp = ECP.skin(rest, Wv, MATS[p], idx)
            f, c, L = ECP.defects(faces, Pp)
            L1 = np.linalg.norm(Pp[es[:, 0]] - Pp[es[:, 1]], axis=1) if len(es) else np.zeros(0)
            ratio = L1 / np.maximum(L0, 1e-12)
            visible = np.abs(L1 - L0) * 1000.0 >= 1.0
            res_[p] = {"folded": f, "intersection_length_mm": L,
                       "stretched_visible": int((((ratio > 1.5) | (ratio < 0.6)) & visible & (L0 * 1000.0 >= 0.5)).sum()),
                       "over_3x": int((ratio > 3.0).sum())}
        return res_

    def worse(m, b):
        """any pose in m worse than in b on ANY instrument's measure"""
        return any(m[p]["intersection_length_mm"] > b[p]["intersection_length_mm"] + TOL_MM
                   or m[p]["folded"] > b[p]["folded"]
                   or m[p]["stretched_visible"] > b[p]["stretched_visible"]
                   or m[p]["over_3x"] > b[p]["over_3x"] for p in m)

    score = lambda m: sum(v["intersection_length_mm"] + v["folded"] for v in m.values())   # noqa: E731
    for (jname, side, par, chi, band_r, meas_r, hws, shs, objs) in plan:
        if par not in arm.data.bones or chi not in arm.data.bones:
            report["joints"]["%s %s" % (side, jname)] = {"skipped": "no %s/%s bones" % (par, chi)}
            continue
        joint = head_of(chi)
        pd = joint - head_of(par)
        cd = tail_of(chi) - joint
        axis = pd / np.linalg.norm(pd) + cd / np.linalg.norm(cd)
        axis /= np.linalg.norm(axis)
        station = (rest - joint) @ axis * 1000.0
        dist = np.linalg.norm(rest - joint, axis=1) * 1000.0
        pair = np.array([W[i].get(par, 0.0) + W[i].get(chi, 0.0) for i in range(nv)])
        band = np.where((pair > PAIR_MIN) & (dist < band_r))[0]
        jkind = jname.split(".")[0] if jname.startswith(("pip.", "mcp.")) else jname
        cons = tuple("board.%s.%s" % (c, side) for c in JOINT_CONSTRAINTS.get(jkind, ()))
        base = measure(W, joint, meas_r, objs)
        base_c = measure(W, joint, meas_r, cons)
        g_bone, g_r = GUARD[jkind]
        g_centre = head_of(side + g_bone)
        base_g = measure(W, g_centre, g_r, objs + cons)

        def split(hw, sh):
            Wv = dict(W)
            u, l = ECP.split_weights(station[band], pair[band], hw, sh)
            for k, i in enumerate(band):
                d = dict(W[i])
                d[par], d[chi] = float(u[k]), float(l[k])
                Wv[i] = d
            return Wv

        best, best_m = None, base
        for hw in hws:
            for sh in shs:
                if sh + hw > band_r or hw - sh > band_r:
                    continue
                Wv_ = split(hw, sh)
                m = measure(Wv_, joint, meas_r, objs)
                # ONLY a split no objective pose AND no board constraint pose is
                # worse under may be chosen -- the rule the written weights and the
                # full check are held to below
                if worse(m, base):
                    continue
                mc = measure(Wv_, joint, meas_r, cons)
                if worse(mc, base_c):
                    continue
                mg = measure(Wv_, g_centre, g_r, objs + cons)
                if worse(mg, base_g):
                    continue
                if score(m) < score(best_m) - TOL_MM:
                    best, best_m = (hw, sh), m
        entry = {"band_vertices": int(len(band)), "objective_poses": list(objs),
                 "constraint_poses": list(cons), "before": base, "before_constraints": base_c}
        if best is None:
            entry["choice"] = "KEPT: no split on the grid measured better than the current weights"
        else:
            W = split(*best)
            entry.update({"half_width_mm": best[0], "shift_mm": best[1], "predicted": best_m})
        entry["centre_mm"] = [round(float(x) * 1000, 2) for x in joint]
        entry["guard_region"] = {"about": side + g_bone, "radius_mm": g_r}
        entry["_guard"] = (g_centre.tolist(), g_r)
        entry["_band"] = band.tolist()
        entry["_pair"] = (par, chi)
        entry["_measure"] = (joint.tolist(), meas_r)
        report["joints"]["%s %s" % (side, jname)] = entry
        print(side, jname, "choice", entry.get("half_width_mm"), entry.get("shift_mm"),
              "score %.2f -> %.2f" % (score(base), score(best_m)), flush=True)

    # --- write -------------------------------------------------------------------------
    changed = {i for i in range(nv) if W[i] != W0[i]}
    for i in changed:
        for g, w in W[i].items():
            if W0[i].get(g) != w:
                body.vertex_groups[g].add([i], float(w), "REPLACE")
    me.update()
    W_after = {v.index: {gname[g.group]: g.weight for g in v.groups if g.weight > 0.0} for v in me.vertices}

    # --- prove it on the WRITTEN weights ----------------------------------------------
    band_all, mass_err, other = set(), 0.0, 0
    for key, e in report["joints"].items():
        if "_band" not in e:
            continue
        par, chi = e["_pair"]
        for i in e["_band"]:
            band_all.add(i)
            m0 = W0[i].get(par, 0.0) + W0[i].get(chi, 0.0)
            m1 = W_after[i].get(par, 0.0) + W_after[i].get(chi, 0.0)
            mass_err = max(mass_err, abs(m1 - m0))
    outside = [i for i in range(nv) if i not in band_all and W_after[i] != W0[i]]
    for i in band_all:
        pairs_here = {p for e in report["joints"].values() if "_band" in e and i in e["_band"] for p in e["_pair"]}
        o0 = {g: w for g, w in W0[i].items() if g not in pairs_here}
        o1 = {g: w for g, w in W_after[i].items() if g not in pairs_here}
        other += int(o0 != o1)
    report["preservation"] = {"weights_changed_outside_bands": len(outside), "band_pair_mass_max_error": mass_err,
                              "band_other_groups_changed": other, "vertices_reweighted": len(changed)}
    if outside:
        report["refusals"].append("%d weights changed outside the bands" % len(outside))
    if mass_err > 1e-6:
        report["refusals"].append("pair mass moved by %.3g" % mass_err)
    if other:
        report["refusals"].append("%d band vertices changed another group" % other)
    for key, e in report["joints"].items():
        if "_band" not in e:
            continue
        centre, r = e["_measure"]
        written = measure(W_after, np.array(centre), r, e["objective_poses"])
        e["written"] = written
        for p, v in written.items():
            b = e["before"][p]
            if worse({p: v}, {p: b}):
                report["refusals"].append("%s %s got worse: %s -> %s" % (key, p, b, v))
    # the full check set: every joint region AND every guard region, both sides
    regions = {k: e["_measure"] for k, e in report["joints"].items() if "_measure" in e}
    for k, e in report["joints"].items():
        if "_guard" in e:
            regions["guard " + k] = e["_guard"]
    report["full_check"] = {}
    for k, (centre, r) in regions.items():
        b = measure(W0, np.array(centre), r, all_poses)
        w = measure(W_after, np.array(centre), r, all_poses)
        report["full_check"][k] = {"before": b, "after": w}
        for p in w:
            if worse({p: w[p]}, {p: b[p]}):
                report["refusals"].append("%s region under %s got worse: %s -> %s" % (k, p, b[p], w[p]))
    for e in report["joints"].values():
        for k in ("_band", "_pair", "_measure", "_guard"):
            e.pop(k, None)
    after_d = PMS.digests(body)
    after_d["shape_keys"] = shape_key_digest(me)
    report["unchanged"] = {k: before[k] == after_d[k] for k in before if k != "weights"}
    for k, same in report["unchanged"].items():
        if not same:
            report["refusals"].append("%s changed" % k)
    if not report["refusals"]:
        blend = out / "rigged.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=True)
        report["candidate"] = {"path": blend.as_posix(), "sha256": _sha(blend)}
        from blender_scripts.authoring import stage_report
        report["stage_report"] = str(stage_report.write_stage_report(
            blend, stage="arm joint_weight_resplit", extra={"report": str(out / "joint_weight_resplit.json")}))
    (out / "joint_weight_resplit.json").write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    print("refusals:", report["refusals"][:12])
    return 1 if report["refusals"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
