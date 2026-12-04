"""Compare factory.qa.pose_measure with results the in-application steps recorded earlier, WITHOUT the application (read-only on saved data).

    python -m tools.diag_measure_retained_check --session <session dir> [--out report.json]

A rest-pose snapshot of the saved candidate is assembled from files already on disk (the motion-state reference written from the saved file: rest coordinates, weights,
rest bones; the exported triangle list; the design file's original weights, which define the arm and target sets), measured with the out-of-application code, and compared
field by field with what the session's own steps reported for the same candidate at rest (measure4_*_rest.json, hand_orientation_*.jsonl line `p02_pure_neutral`).
Not available from saved data, and therefore NOT compared: garment triangles (the collar contact), bone tails (fingertip positions) and the original figure's own mesh."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory.qa import pose_measure as PM  # noqa: E402


def rest_snapshot(session: Path, version="v013", design="design_e2me_c8_full.npz") -> dict:
    C = session / "candidate"
    ref = np.load(C / ("motion_state_reference_%s.npz" % version), allow_pickle=False)
    uv = np.load(C / "deps" / version / "candidate_uv.npz", allow_pickle=True)
    Z = np.load(session.parent / "diagnosis" / design, allow_pickle=True)
    bones = [str(x) for x in ref["bone_names"]]
    M = np.asarray(ref["bone_matrix"], float)
    head = M[:, :3, 3]
    tail = head + M[:, :3, 1] * 0.05                                      # the bone direction is known, its length is not: fingertips are not compared
    quat = np.tile(np.array([1.0, 0, 0, 0]), (len(bones), 1))

    def sparse(W):
        vi, bi = np.nonzero(W > 0)
        return vi, bi, W[vi, bi]
    snap = {"figures": np.array(["original", "candidate"])}
    body = np.asarray(ref["ARM_A_Body_keys"][0], float)
    gar = np.asarray(ref["ARM_A_Garments_keys"][0], float)
    for fig, rest, W, groups, tri in (("candidate", body, np.asarray(ref["ARM_A_Body_W"], float), [str(x) for x in ref["ARM_A_Body_groups"]], np.asarray(uv["tri_vertices"], int)),
                                      ("original", np.asarray(Z["body_old"], float), np.asarray(Z["body_W_old"], float), [str(x) for x in Z["bone_names"]], np.zeros((0, 3), int))):
        vi, bi, val = sparse(W)
        gw = np.asarray(ref["ARM_A_Garments_W"], float)
        gvi, gbi, gval = sparse(gw)
        snap.update({"%s_body_rest" % fig: rest, "%s_body_posed" % fig: rest, "%s_body_tri" % fig: tri, "%s_garments_posed" % fig: gar, "%s_garments_tri" % fig: np.zeros((0, 3), int),
                     "%s_bone_names" % fig: np.array(bones), "%s_bone_parent" % fig: np.full(len(bones), -1), "%s_bone_rest_head" % fig: head, "%s_bone_rest_tail" % fig: tail,
                     "%s_bone_pose_head" % fig: head, "%s_bone_pose_tail" % fig: tail, "%s_bone_pose_quat" % fig: quat,
                     "%s_body_w_vertex" % fig: vi, "%s_body_w_bone" % fig: bi, "%s_body_w_value" % fig: val, "%s_body_groups" % fig: np.array(groups),
                     "%s_garments_w_vertex" % fig: gvi, "%s_garments_w_bone" % fig: gbi, "%s_garments_w_value" % fig: gval, "%s_garments_groups" % fig: np.array([str(x) for x in ref["ARM_A_Garments_groups"]])})
    return snap


def _close(a, b, tol):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol


def compare(session: Path, version="v013") -> dict:
    C = session / "candidate"
    snap = rest_snapshot(session, version)
    t = time.perf_counter()
    pose = PM.measure_pose(snap)
    t_pose = time.perf_counter() - t
    t = time.perf_counter()
    hands = PM.measure_hands(snap)
    t_hands = time.perf_counter() - t
    rep = {"schema": "af-pose-measure-retained-check/1", "version": version, "seconds": {"measure_pose": round(t_pose, 3), "measure_hands": round(t_hands, 3)}, "pose": [], "hands": [], "problems": []}
    kept = sorted(C.glob("measure4_%s_*rest*.json" % version))
    for kp in kept:
        old = json.loads(kp.read_text(encoding="utf-8"))
        if old.get("pose") != "neutral" or "candidate" not in old.get("figures", {}):
            continue
        o, n = old["figures"]["candidate"], pose["figures"]["candidate"]
        rows = []
        for k, tol in (("head_top_z_m", 0.0002), ("shoulder_joint_span_mm", 0.2), ("rest_shoulder_joint_span_mm", 0.2)):
            rows.append((k, o[k], n[k], _close(o[k], n[k], tol)))
        for side in ("Left", "Right"):
            a, b = o["sides"][side], n["sides"][side]
            for k, tol in (("upper_arm_elevation_from_hanging_deg", 0.15), ("upper_arm_forward_component", 0.002), ("upper_arm_outward_component", 0.002), ("elbow_angle_between_shafts_deg", 0.15),
                           ("wrist_above_head_top_mm", 0.3), ("wrist_from_midline_mm (positive = own side)", 0.2)):
                rows.append(("%s %s" % (side, k), a[k], b[k], _close(a[k], b[k], tol)))
            for k in ("shoulder_joint_xyz_m", "wrist_xyz_m"):
                rows.append(("%s %s" % (side, k), a[k], b[k], all(_close(x, y, 0.0002) for x, y in zip(a[k], b[k]))))
            for k in ("contact_of_forearm_and_hand_with_the_rest_of_the_body", "contact_of_upper_arm_with_the_rest_of_the_body", "contact_of_upper_arm_BY_GEOMETRY_with_the_rest_of_the_body"):
                rows.append(("%s %s tested" % (side, k[11:40]), a[k].get("tested"), b[k].get("tested"), a[k].get("tested") == b[k].get("tested")))
                ra, rb = a[k].get("by_nearest_region", {}), b[k].get("by_nearest_region", {})
                rows.append(("%s %s regions" % (side, k[11:40]), sorted(ra), sorted(rb), sorted(ra) == sorted(rb)))
                for reg in sorted(set(ra) & set(rb)):
                    x, y = ra[reg], rb[reg]
                    rows.append(("%s %s %s inside / deepest / clearance" % (side, k[11:40], reg), [x["inside"], x["deepest_mm"], x["min_clearance_mm"]], [y["inside"], y["deepest_mm"], y["min_clearance_mm"]],
                                 x["inside"] == y["inside"] and _close(x["deepest_mm"], y["deepest_mm"], 0.15) and _close(x["min_clearance_mm"], y["min_clearance_mm"], 0.15)))
        rep["pose"].append({"retained": kp.name, "rows": [{"field": r[0], "retained": r[1], "now": r[2], "agree": bool(r[3])} for r in rows]})
        rep["problems"] += ["%s: %s retained %s now %s" % (kp.name, r[0], r[1], r[2]) for r in rows if not r[3]]
    for hp in sorted(C.glob("hand_orientation_%s*.jsonl" % version)):
        for ln in hp.read_text(encoding="utf-8").splitlines():
            old = json.loads(ln)
            if old.get("pose") != "neutral" or "candidate" not in old.get("figures", {}):
                continue
            rows = []
            for side in ("Left", "Right"):
                a, b = old["figures"]["candidate"][side], hands["figures"]["candidate"][side]
                rows.append(("%s rest_chirality_det" % side, a["rest_chirality_det"], b["rest_chirality_det"], _close(a["rest_chirality_det"], b["rest_chirality_det"], 0.002)))
                for k in ("palm_normal", "thumb_side", "finger_direction", "forearm_direction"):
                    rows.append(("%s %s" % (side, k), a[k], b[k], all(_close(x, y, 0.002) for x, y in zip(a[k], b[k]))))
                for k in ("hand_skin_vertices", "hand_skin_on_the_wrong_side_of_the_body"):
                    rows.append(("%s %s" % (side, k), a[k], b[k], a[k] == b[k]))
                rows.append(("%s hand_skin_max_weight_on_the_other_sides_bones" % side, a["hand_skin_max_weight_on_the_other_sides_bones"], b["hand_skin_max_weight_on_the_other_sides_bones"],
                             _close(a["hand_skin_max_weight_on_the_other_sides_bones"], b["hand_skin_max_weight_on_the_other_sides_bones"], 1e-5)))
                sa, sb = a["from_posed_skin"], b["from_posed_skin"]
                rows.append(("%s skin palm_normal" % side, sa["palm_normal"], sb["palm_normal"], all(_close(x, y, 0.002) for x, y in zip(sa["palm_normal"], sb["palm_normal"]))))
                rows.append(("%s skin thumb on the palm side" % side, sa["thumb_skin_is_on_the_palm_side_of_the_knuckle_line"], sb["thumb_skin_is_on_the_palm_side_of_the_knuckle_line"],
                             sa["thumb_skin_is_on_the_palm_side_of_the_knuckle_line"] == sb["thumb_skin_is_on_the_palm_side_of_the_knuckle_line"]))
            o_m, n_m = old.get("candidate_left_against_mirrored_right", {}), hands["candidate_left_against_mirrored_right"]
            for k in ("palm_normal_angle_deg", "thumb_side_angle_deg", "finger_direction_angle_deg"):
                rows.append(("left against mirrored right %s" % k, o_m.get(k), n_m[k], _close(o_m.get(k), n_m[k], 0.15)))
            rep["hands"].append({"retained": "%s: %s" % (hp.name, old.get("label")), "rows": [{"field": r[0], "retained": r[1], "now": r[2], "agree": bool(r[3])} for r in rows]})
            rep["problems"] += ["%s %s: %s retained %s now %s" % (hp.name, old.get("label"), r[0], r[1], r[2]) for r in rows if not r[3]]
    rep["compared_fields"] = sum(len(x["rows"]) for x in rep["pose"] + rep["hands"])
    rep["verdict"] = "AGREE" if rep["compared_fields"] and not rep["problems"] else ("NOTHING TO COMPARE" if not rep["compared_fields"] else "DIFFERENCES")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--version", default="v013")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    rep = compare(Path(a.session), a.version)
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k not in ("pose", "hands")}, indent=1)[:3000])
    return 0 if rep["verdict"] == "AGREE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
